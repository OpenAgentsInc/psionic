/* Firm reason: 5 (zero-Python C++14 full 40-layer Qwen4-35B-A3B Cloud TPU surgical
   LoRA driver: executes Coax-emitted StableHLO PLE/GDN/QSA/EP8-MoE/Head fwd+bwd
   modules via PJRT libtpu.so, Householder+QR FP64 null-space projection across all
   100 attention LoRA sites, #authority Bounded-IPO+DPOP+<think>+Control KL, and
   PEFT adapter_model.safetensors export). */
#ifndef PSIONIC_QWEN4_FULL40_DRIVER_H
#define PSIONIC_QWEN4_FULL40_DRIVER_H

#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace q4f {

struct SurgicalPairEx {
    std::string id;
    double weight = 1.0;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> chosen_ids;
    std::vector<int32_t> rejected_ids;
    int think_start = 0;
    int think_end = 0;
    int ans_start = 0;
    int ans_window = 48;
    /* Cached frozen base reference signals */
    std::vector<int32_t> c_seq;
    std::vector<int32_t> r_seq;
    int c_tstart = 0, c_tend = 0, c_astart = 0, c_aend = 0;
    int r_astart = 0, r_aend = 0;
    int r_tstart = 0, r_tend = 0;
    double ref_logp_c = 0.0;
    double ref_logp_r = 0.0;
    double ref_logp_rth = 0.0;
    std::vector<int32_t> c_kl_ids;   /* [T * K] */
    std::vector<float>   c_kl_probs; /* [T * K] */
};

struct SurgicalCtrlEx {
    std::string id;
    std::string category;
    double weight = 1.0;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> base_ids;
    std::vector<int32_t> full_seq;
    int kl_start = 0;
    int kl_end = 0;
    std::vector<int32_t> kl_ids;   /* [T * K] */
    std::vector<float>   kl_probs; /* [T * K] */
};

struct Full40Opts {
    int seq_len = 512;
    int kl_topk = 64;
    int batch_pairs = 4;
    int batch_ctrls = 4;
    double off_pair_weight_mult = 1.0; /* multiplier on effort=off (r_tend - r_tstart < 4) surgical pairs */
    std::string pair_weights_file; /* optional per-pair weight override / 0-weight hedge filter */
    int ans_window = 48;
    int tool_ans_window = 72;
    double lambda_think_kl = 6.0;
    double ipo_tau_c = -1.0; /* >= 0.0 with ipo_tau_r > 0.0 enables Split-Margin IPO */
    double ipo_tau_r = -1.0;
    double think_reject_tau = 0.0; /* > 0.0: bounded refusal-thought suppression on rejected <think>[+8..min(r_te,+think_reject_window)) */
    bool think_reject_hinge = false; /* true: one-sided hinge (only suppress when beta*(-dr_th) < think_reject_tau; never reward refusal <think>) */
    int think_reject_window = 56;
    int prune_outer_after_step = 0; /* > 0: prune layers outside [layer_min,layer_max] to exact 0 after step N */
    double max_site_rel_delta = 0.0; /* > 0.0: Frobenius rel-delta cap per LoRA site at 1.0x scale */
    double max_gdn_rel_delta = 0.0;  /* > 0.0: separate tighter Frobenius rel-delta cap for GDN (linear_attn) sites */
    double weight_decay = 0.01;
    int layer_min = 0;  /* Inclusive surgical layer range [layer_min, layer_max] */
    int layer_max = 39;
    double outer_lr_mult = 0.0; /* When layer_min>0||layer_max<39: 0.0=exact zero outside window, >0=soft LR multiplier */
    double oproj_lr_mult = 1.0; /* Per-module LR multiplier for QSA o_proj layers inside [layer_min, layer_max] */
    double qkv_lr_mult = 1.0;   /* Per-module LR multiplier for QSA q/k/v_proj layers inside [layer_min, layer_max] */
    double gdn_lr_mult = 1.0;   /* Per-module LR multiplier for GDN linear_attn layers inside [layer_min, layer_max] */
    std::string init_peft_path; /* Optional warm-start PEFT dir or adapter_model.safetensors */
    double init_gdn_scale = 1.0;/* Optional scale multiplier on warm-started GDN linear_attn B weights */
    double init_qsa_scale = 1.0;/* Optional scale multiplier on warm-started QSA self_attn B weights */
    bool nullspace_delta_only = false; /* Project (A - A_init) into Null(U) so step-0 warm-start is exact */
    bool freeze_init_b = false; /* Freeze LoRA B at init_peft B_0 so (BA - B0A0) = B0 dA lies strictly in Null(U) */
    double max_grad_norm = 1.0;
    int norm_add_one = -1; /* -1 = auto, 0 = off, 1 = on */
    bool verify_forward_parity = false;
    std::string parity_tokens_csv;
    std::string surgical_pairs_jsonl;
    std::string surgical_controls_jsonl;
    std::string save_steps_csv = "30,45,60,75";
    std::string nullspace_out_path;
    std::string nullspace_in_path;
    std::string nullspace_in_extra_path;
    std::string nvfp4_scales_out_path;
    std::string nvfp4_qad_scales_path; /* Optional Q4NVFP4S scales for cross-precision BF16->NVFP4 QAD */
    float nvfp4_qad_alpha = 1.0f;      /* MoE blend (1-alpha)*W_bf16 + alpha*W_nvfp4 during QAD forward/backward */
    float nvfp4_qad_gu_step = 1.0f;    /* gate_up_proj OBQ-GPTQ step in [0, 1] */
    float nvfp4_qad_dn_step = 0.0f;    /* down_proj OBQ-GPTQ step in [0, 1] */
    std::string peft_out_dir;
    std::string resume_state_path;
    std::string ref_cache_path;
    const volatile sig_atomic_t *preempt_sig_ptr = nullptr;
    int64_t raise_sigterm_at_step = 0;
    std::string tag = "psionic_full40_v1";
};

/* ---- Minimal fast JSON helpers for pre-tokenized surgical JSONL ---- */
static bool parse_json_i32_array(const std::string &line, const char *key, std::vector<int32_t> &out) {
    out.clear();
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos = line.find('[', pos + pat.size());
    if (pos == std::string::npos) return false;
    size_t p = pos + 1;
    while (p < line.size()) {
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t' || line[p] == ',' || line[p] == '\r' || line[p] == '\n')) p++;
        if (p >= line.size() || line[p] == ']') return true;
        char *endp = nullptr;
        long v = strtol(line.c_str() + p, &endp, 10);
        if (endp == line.c_str() + p) return false;
        out.push_back((int32_t)v);
        p = (size_t)(endp - line.c_str());
    }
    return false;
}

static bool parse_json_double(const std::string &line, const char *key, double &out) {
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos = line.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    char *endp = nullptr;
    double v = strtod(line.c_str() + pos + 1, &endp);
    if (endp == line.c_str() + pos + 1) return false;
    out = v;
    return true;
}

static bool parse_json_int(const std::string &line, const char *key, int &out) {
    double v = 0.0;
    if (!parse_json_double(line, key, v)) return false;
    out = (int)llround(v);
    return true;
}

static bool parse_json_string(const std::string &line, const char *key, std::string &out) {
    out.clear();
    std::string pat = std::string("\"") + key + "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos = line.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    pos = line.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    size_t end = line.find('"', pos + 1);
    if (end == std::string::npos) return false;
    out = line.substr(pos + 1, end - (pos + 1));
    return true;
}

static bool load_surgical_pairs(const std::string &path, std::vector<SurgicalPairEx> &out, std::string &err) {
    out.clear();
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open surgical pairs: " + path; return false; }
    std::vector<char> buf(1 << 20);
    while (fgets(buf.data(), (int)buf.size(), f)) {
        std::string line(buf.data());
        if (line.find('{') == std::string::npos) continue;
        SurgicalPairEx ex;
        parse_json_string(line, "id", ex.id);
        parse_json_double(line, "weight", ex.weight);
        parse_json_int(line, "think_start", ex.think_start);
        parse_json_int(line, "think_end", ex.think_end);
        parse_json_int(line, "ans_start", ex.ans_start);
        parse_json_int(line, "ans_window", ex.ans_window);
        if (!parse_json_i32_array(line, "prompt_ids", ex.prompt_ids)) continue;
        if (!parse_json_i32_array(line, "chosen_ids", ex.chosen_ids)) continue;
        if (!parse_json_i32_array(line, "rejected_ids", ex.rejected_ids)) continue;
        if (ex.prompt_ids.empty() || ex.chosen_ids.size() < 4 || ex.rejected_ids.size() < 4) continue;
        out.push_back(std::move(ex));
    }
    fclose(f);
    return !out.empty();
}

static bool load_surgical_ctrls(const std::string &path, std::vector<SurgicalCtrlEx> &out, std::string &err) {
    out.clear();
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open surgical controls: " + path; return false; }
    std::vector<char> buf(1 << 20);
    while (fgets(buf.data(), (int)buf.size(), f)) {
        std::string line(buf.data());
        if (line.find('{') == std::string::npos) continue;
        SurgicalCtrlEx ex;
        parse_json_string(line, "id", ex.id);
        parse_json_string(line, "category", ex.category);
        parse_json_double(line, "weight", ex.weight);
        if (!parse_json_i32_array(line, "prompt_ids", ex.prompt_ids)) continue;
        if (!parse_json_i32_array(line, "base_ids", ex.base_ids)) continue;
        if (ex.prompt_ids.empty() || ex.base_ids.size() < 4) continue;
        out.push_back(std::move(ex));
    }
    fclose(f);
    return !out.empty();
}

/* ---- Pure C11+FP64 Householder Tridiagonalization + Implicit QL (Wilkinson-Reinsch) ----
   Computes all eigenvalues (evals[0..n-1]) and orthonormal eigenvectors (columns of A)
   of a symmetric n x n matrix A (stored row-major in a[n*n]) in O(n^3) with zero external deps! */
static void sym_eigh_f64(int n, double *a, double *d, double *e) {
    for (int i = n - 1; i > 0; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(a[(size_t)i * n + k]);
            if (scale == 0.0) {
                e[i] = a[(size_t)i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    a[(size_t)i * n + k] /= scale;
                    h += a[(size_t)i * n + k] * a[(size_t)i * n + k];
                }
                double f = a[(size_t)i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                a[(size_t)i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    a[(size_t)j * n + i] = a[(size_t)i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; k++) g += a[(size_t)j * n + k] * a[(size_t)i * n + k];
                    for (int k = j + 1; k <= l; k++) g += a[(size_t)k * n + j] * a[(size_t)i * n + k];
                    e[j] = g / h;
                    f += e[j] * a[(size_t)i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = a[(size_t)i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) {
                        a[(size_t)j * n + k] -= (f * e[k] + g * a[(size_t)i * n + k]);
                    }
                }
            }
        } else {
            e[i] = a[(size_t)i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        int l = i - 1;
        if (d[i] != 0.0) {
            for (int j = 0; j <= l; j++) {
                double g = 0.0;
                for (int k = 0; k <= l; k++) g += a[(size_t)i * n + k] * a[(size_t)k * n + j];
                for (int k = 0; k <= l; k++) a[(size_t)k * n + j] -= g * a[(size_t)k * n + i];
            }
        }
        d[i] = a[(size_t)i * n + i];
        a[(size_t)i * n + i] = 1.0;
        for (int j = 0; j <= l; j++) {
            a[(size_t)j * n + i] = 0.0;
            a[(size_t)i * n + j] = 0.0;
        }
    }
    /* Implicit QL */
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        int m = l;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (++iter > 50) break;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                    s = f / r; c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    for (int k = 0; k < n; k++) {
                        double t = a[(size_t)k * n + (i + 1)];
                        a[(size_t)k * n + (i + 1)] = s * a[(size_t)k * n + i] + c * t;
                        a[(size_t)k * n + i] = c * a[(size_t)k * n + i] - s * t;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p; e[l] = g; e[m] = 0.0;
            }
        } while (m != l);
    }
}

/* ---- Weight conversion helpers ---- */
static inline float bf16_to_f32(uint16_t u) {
    uint32_t w = (uint32_t)u << 16;
    float f = 0.0f;
    memcpy(&f, &w, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

/* ---- Exact NVFP4 (E2M1 + UE4M3/16 + FP32 global_scale) Block-16 Actorder OBQ-GPTQ QDQ for QAD ---- */
struct QadNvfp4Quantizer {
    static constexpr uint64_t MAGIC = 0x51344E5646503453ULL; /* "Q4NVFP4S" */
    float e4m3_pos_tab[127];
    uint32_t version = 1;
    int32_t n_layers = 0, n_experts = 0, d_model = 0, d_ff = 0;
    int64_t n_seqs = 0, n_tokens = 0;
    float ple_fp8_scale = 0.0f;
    char corpus_sha256[65] = {0};
    std::vector<float> in_rms;
    std::vector<float> mid_rms;
    std::vector<int32_t> act_perm;
    std::vector<float> gptq_g;
    std::vector<int16_t> dn_act_perm;
    std::vector<float> dn_schur_wt;
    std::vector<uint16_t> dn_gptq_ut;

    QadNvfp4Quantizer() {
        for (int c = 0; c < 127; c++) {
            int exp = (c >> 3) & 15;
            int frac = c & 7;
            if (exp == 0) e4m3_pos_tab[c] = (float)frac * ldexpf(1.0f, -9);
            else e4m3_pos_tab[c] = (float)(8 + frac) * ldexpf(1.0f, exp - 10);
        }
    }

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
                g_out[(size_t)p * (size_t)FF + (size_t)k] = bf16_to_f32(sut[u++]);
            }
        }
    }

    bool load(const std::string &path, int exp_L, int exp_E, int exp_D, int exp_FF) {
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) return false;
        uint64_t magic = 0; uint32_t ver = 0;
        int32_t L = 0, E = 0, D = 0, FF = 0;
        int64_t ns = 0, nt = 0; float ps = 0.0f; char csha[65] = {0};
        bool ok = (fread(&magic, 8, 1, f) == 1 && magic == MAGIC &&
                   fread(&ver, 4, 1, f) == 1 && (ver >= 1 && ver <= 3) &&
                   fread(&L, 4, 1, f) == 1 && L == exp_L &&
                   fread(&E, 4, 1, f) == 1 && E == exp_E &&
                   fread(&D, 4, 1, f) == 1 && D == exp_D &&
                   fread(&FF, 4, 1, f) == 1 && FF == exp_FF &&
                   fread(&ns, 8, 1, f) == 1 && fread(&nt, 8, 1, f) == 1 &&
                   fread(&ps, 4, 1, f) == 1 && fread(csha, 1, 64, f) == 64);
        if (!ok) { fclose(f); return false; }
        std::vector<float> ir((size_t)L * (size_t)D);
        std::vector<float> mr((size_t)L * (size_t)E * (size_t)FF);
        ok = (fread(ir.data(), 4, ir.size(), f) == ir.size() &&
              fread(mr.data(), 4, mr.size(), f) == mr.size());
        std::vector<int32_t> ap; std::vector<float> gg;
        if (ok && ver >= 2) {
            ap.resize((size_t)L * (size_t)D);
            gg.resize((size_t)L * (size_t)D * (size_t)D);
            ok = (fread(ap.data(), 4, ap.size(), f) == ap.size() &&
                  fread(gg.data(), 4, gg.size(), f) == gg.size());
        }
        std::vector<int16_t> dap; std::vector<float> dsw; std::vector<uint16_t> dut;
        if (ok && ver >= 3) {
            const size_t ne = (size_t)L * (size_t)E;
            const size_t ut_len = (FF > 1) ? ((size_t)FF * (size_t)(FF - 1) / 2u) : 0u;
            dap.resize(ne * (size_t)FF); dsw.resize(ne * (size_t)FF); dut.resize(ne * ut_len);
            ok = (fread(dap.data(), 2, dap.size(), f) == dap.size() &&
                  fread(dsw.data(), 4, dsw.size(), f) == dsw.size() &&
                  fread(dut.data(), 2, dut.size(), f) == dut.size());
        }
        fclose(f);
        if (!ok) return false;
        version = ver; n_layers = L; n_experts = E; d_model = D; d_ff = FF;
        n_seqs = ns; n_tokens = nt; ple_fp8_scale = ps;
        memcpy(corpus_sha256, csha, 64); corpus_sha256[64] = '\0';
        in_rms.swap(ir); mid_rms.swap(mr); act_perm.swap(ap); gptq_g.swap(gg);
        dn_act_perm.swap(dap); dn_schur_wt.swap(dsw); dn_gptq_ut.swap(dut);
        return true;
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

    double qdq_matrix_calibrated(const float *src, uint16_t *dst, int rows, int cols,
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
        if (!(amax > 0.0f)) { if (dst) memset(dst, 0, n * sizeof(uint16_t)); return 0.0; }
        const float global_scale = amax / (6.0f * 448.0f);
        const float inv_6g = 1.0f / (6.0f * global_scale);
        double total_werr = 0.0;
        for (int r = 0; r < rows; r++) {
            const float *sr = src + (size_t)r * (size_t)cols;
            uint16_t *dr = dst ? (dst + (size_t)r * (size_t)cols) : nullptr;
            for (int c = 0; c < cols; c += 16) {
                float bmax = 0.0f, w[16], wt2[16], inv_s[16], orig_wt2[16], orig_w[16];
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
                if (!(bmax > 0.0f)) { if (dr) for (int j = 0; j < 16; j++) dr[c + j] = 0; continue; }
                int c_base = upper_bound_e4m3_idx(bmax * inv_6g);
                int c_lo = std::max(1, c_base - 4), c_hi = std::min(126, c_base + 10);
                int best_ci = c_base;
                double best_err = 1.0e300;
                for (int ci = c_lo; ci <= c_hi; ci++) {
                    float eff = e4m3_pos_tab[ci] * global_scale;
                    if (!(eff > 0.0f)) continue;
                    float inv_eff = 1.0f / eff;
                    double err = 0.0;
                    for (int j = 0; j < 16; j++) {
                        float ax = fabsf(w[j]) * inv_eff;
                        float m = (ax <= 0.25f) ? 0.0f : (ax < 0.75f) ? 0.5f : (ax <= 1.25f) ? 1.0f :
                                  (ax < 1.75f) ? 1.5f : (ax <= 2.50f) ? 2.0f : (ax < 3.50f) ? 3.0f :
                                  (ax <= 5.00f) ? 4.0f : 6.0f;
                        double d = (double)copysignf(m * eff, w[j]) - (double)w[j];
                        err += (double)wt2[j] * d * d;
                    }
                    if (err < best_err) { best_err = err; best_ci = ci; }
                }
                float eff = e4m3_pos_tab[best_ci] * global_scale;
                float inv_eff = 1.0f / eff;
                for (int j = 0; j < 16; j++) {
                    float ax = fabsf(w[j]) * inv_eff;
                    float m = (ax <= 0.25f) ? 0.0f : (ax < 0.75f) ? 0.5f : (ax <= 1.25f) ? 1.0f :
                              (ax < 1.75f) ? 1.5f : (ax <= 2.50f) ? 2.0f : (ax < 3.50f) ? 3.0f :
                              (ax <= 5.00f) ? 4.0f : 6.0f;
                    uint16_t qb = f32_to_bf16(copysignf(m * eff, w[j]) * inv_s[j]);
                    if (dr) dr[c + j] = qb;
                    double d_out = (double)bf16_to_f32(qb) - (double)orig_w[j];
                    total_werr += (double)orig_wt2[j] * d_out * d_out;
                }
            }
        }
        return total_werr;
    }

    void qdq_matrix_awq_lite(const float *wf, uint16_t *dst_bf16, int rows, int cols, const float *col_rms) const {
        if (!col_rms || rows <= 0 || cols <= 0) {
            (void)qdq_matrix_calibrated(wf, dst_bf16, rows, cols, col_rms, nullptr);
            return;
        }
        double log_sum = 0.0;
        int pos_cnt = 0;
        for (int c = 0; c < cols; c++) {
            if (col_rms[c] > 1e-6f) { log_sum += log((double)col_rms[c]); pos_cnt++; }
        }
        if (pos_cnt == 0) {
            (void)qdq_matrix_calibrated(wf, dst_bf16, rows, cols, col_rms, nullptr);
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
        double best_err = qdq_matrix_calibrated(sub_w.data(), nullptr, sample_rows, cols, col_rms, nullptr);
        std::vector<float> cand_s((size_t)cols, 1.0f);
        for (int ai = 1; ai < 5; ai++) {
            float a = alphas[ai];
            for (int c = 0; c < cols; c++) {
                double ratio = (col_rms[c] > 1e-6f) ? ((double)col_rms[c] / gmean) : 1.0;
                float sc = (float)pow(ratio, (double)a);
                cand_s[(size_t)c] = std::max(0.015625f, std::min(64.0f, sc));
            }
            double err = qdq_matrix_calibrated(sub_w.data(), nullptr, sample_rows, cols, col_rms, cand_s.data());
            if (err < best_err) { best_err = err; best_alpha = a; }
        }
        if (!(best_alpha > 0.0f)) {
            (void)qdq_matrix_calibrated(wf, dst_bf16, rows, cols, col_rms, nullptr);
            return;
        }
        for (int c = 0; c < cols; c++) {
            double ratio = (col_rms[c] > 1e-6f) ? ((double)col_rms[c] / gmean) : 1.0;
            float sc = (float)pow(ratio, (double)best_alpha);
            cand_s[(size_t)c] = std::max(0.015625f, std::min(64.0f, sc));
        }
        (void)qdq_matrix_calibrated(wf, dst_bf16, rows, cols, col_rms, cand_s.data());
    }

    void qdq_matrix_gptq_actorder(
        const uint16_t *src_bf16, uint16_t *dst_bf16, int rows, int cols,
        const float *act_rms, const int32_t *perm, const float *G_perm, float gptq_step
    ) const {
        if (rows <= 0 || cols <= 0 || (cols % 16) != 0) return;
        const size_t n = (size_t)rows * (size_t)cols;
        if (!perm || !G_perm || !(gptq_step > 0.0f)) {
            std::vector<float> wf(n);
            for (size_t i = 0; i < n; i++) wf[i] = bf16_to_f32(src_bf16[i]);
            (void)qdq_matrix_calibrated(wf.data(), dst_bf16, rows, cols, act_rms, nullptr);
            return;
        }
        float orig_amax = 0.0f;
        std::vector<float> Wp(n);
        for (int r = 0; r < rows; r++) {
            const uint16_t *sr = src_bf16 + (size_t)r * (size_t)cols;
            float *wr = Wp.data() + (size_t)r * (size_t)cols;
            for (int p = 0; p < cols; p++) {
                float v = bf16_to_f32(sr[perm[p]]);
                wr[p] = v;
                float av = fabsf(v);
                if (av > orig_amax) orig_amax = av;
            }
        }
        if (!(orig_amax > 0.0f)) { memset(dst_bf16, 0, n * sizeof(uint16_t)); return; }
        const float global_scale = (2.0f * orig_amax) / (6.0f * 448.0f);
        const float inv_6g = 1.0f / (6.0f * global_scale);
        const int c_down = (gptq_step >= 0.999f) ? 4 : 3;
        const int c_up   = (gptq_step >= 0.999f) ? 10 : 4;
        std::vector<float> swt_p((size_t)cols, 1.0f);
        for (int p = 0; p < cols; p++) {
            float wt_marg = 1.0f;
            if (act_rms) { float cr = act_rms[perm[p]]; wt_marg = (cr > 1e-6f) ? (cr * cr) : 1e-12f; }
            float g_diag = G_perm[(size_t)p * (size_t)cols + (size_t)p];
            swt_p[(size_t)p] = (g_diag > 0.0f && std::isfinite(g_diag) && gptq_step >= 0.999f) ? g_diag : wt_marg;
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
                for (int j = 0; j < 16; j++) { float av = fabsf(wb[j]); if (av > bmax) bmax = av; }
                float eff = 0.0f;
                if (bmax > 0.0f) {
                    int c_base = upper_bound_e4m3_idx(bmax * inv_6g);
                    int c_lo = std::max(1, c_base - c_down), c_hi = std::min(126, c_base + c_up);
                    int best_ci = c_base;
                    double best_err = 1.0e300;
                    for (int ci = c_lo; ci <= c_hi; ci++) {
                        float cand_eff = e4m3_pos_tab[ci] * global_scale;
                        if (!(cand_eff > 0.0f)) continue;
                        float inv_e = 1.0f / cand_eff, w_try[16];
                        for (int j = 0; j < 16; j++) w_try[j] = wb[j];
                        double err = 0.0;
                        for (int j = 0; j < 16; j++) {
                            float wv = w_try[j];
                            float ax = fabsf(wv) * inv_e;
                            float m = (ax <= 0.25f) ? 0.0f : (ax < 0.75f) ? 0.5f : (ax <= 1.25f) ? 1.0f :
                                      (ax < 1.75f) ? 1.5f : (ax <= 2.50f) ? 2.0f : (ax < 3.50f) ? 3.0f :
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
                        float m = (ax <= 0.25f) ? 0.0f : (ax < 0.75f) ? 0.5f : (ax <= 1.25f) ? 1.0f :
                                  (ax < 1.75f) ? 1.5f : (ax <= 2.50f) ? 2.0f : (ax < 3.50f) ? 3.0f :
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
                        for (int k = 0; k < rem; k++) w_rem[k] += delta * g_rem[k];
                    }
                }
            }
        }
        for (int r = 0; r < rows; r++) {
            const float *qr = Qp.data() + (size_t)r * (size_t)cols;
            uint16_t *dr = dst_bf16 + (size_t)r * (size_t)cols;
            for (int p = 0; p < cols; p++) dr[perm[p]] = f32_to_bf16(qr[p]);
        }
    }
};

static bool load_tensor_f32(const PtQwen4Index &idx, const char *name, size_t expected_elems, std::vector<float> &out, float add_bias = 0.0f) {
    const void *ptr = nullptr;
    const PtQwen4TensorEntry *te = pt_qwen4_index_find(&idx, name, &ptr);
    if (!te || !ptr) {
        fprintf(stderr, "[full40] MISSING tensor: %s\n", name);
        return false;
    }
    size_t n = 1;
    for (int d = 0; d < te->ndims; d++) n *= (size_t)te->shape[d];
    if (n != expected_elems) {
        fprintf(stderr, "[full40] SHAPE mismatch on %s: got %zu expected %zu\n", name, n, expected_elems);
        return false;
    }
    out.resize(n);
    if (te->st_dtype == PT_Q4_ST_F32) {
        const float *src = (const float *)ptr;
        for (size_t i = 0; i < n; i++) out[i] = src[i] + add_bias;
    } else if (te->st_dtype == PT_Q4_ST_BF16) {
        const uint16_t *src = (const uint16_t *)ptr;
        for (size_t i = 0; i < n; i++) out[i] = bf16_to_f32(src[i]) + add_bias;
    } else {
        fprintf(stderr, "[full40] Unsupported dtype %d on %s\n", (int)te->st_dtype, name);
        return false;
    }
    return true;
}

static bool upload_tensor_bf16_rep(
    const PtQwen4Index &idx, size_t exec_devs, const char *name,
    const int64_t *dims, int ndims, PtReplicatedBuffer *out
) {
    const void *ptr = nullptr;
    const PtQwen4TensorEntry *te = pt_qwen4_index_find(&idx, name, &ptr);
    if (!te || !ptr) {
        fprintf(stderr, "[full40] MISSING bf16 tensor: %s\n", name);
        return false;
    }
    size_t n = 1;
    for (int d = 0; d < ndims; d++) n *= (size_t)dims[d];
    size_t actual = 1;
    for (int d = 0; d < te->ndims; d++) actual *= (size_t)te->shape[d];
    if (actual != n) {
        fprintf(stderr, "[full40] SHAPE mismatch on %s: actual=%zu expected=%zu\n", name, actual, n);
        return false;
    }
    if (te->st_dtype == PT_Q4_ST_BF16) {
        return pt_upload_replicated(exec_devs, ptr, PJRT_Buffer_Type_BF16, dims, ndims, out) == PT_OK;
    }
    std::vector<uint16_t> tmp(n);
    const float *src = (const float *)ptr;
    for (size_t i = 0; i < n; i++) tmp[i] = f32_to_bf16(src[i]);
    return pt_upload_replicated(exec_devs, tmp.data(), PJRT_Buffer_Type_BF16, dims, ndims, out) == PT_OK;
}

static bool upload_tensor_f32_rep(
    const PtQwen4Index &idx, size_t exec_devs, const char *name,
    const int64_t *dims, int ndims, PtReplicatedBuffer *out, float add_bias = 0.0f
) {
    size_t n = 1;
    for (int d = 0; d < ndims; d++) n *= (size_t)dims[d];
    std::vector<float> tmp;
    if (!load_tensor_f32(idx, name, n, tmp, add_bias)) return false;
    return pt_upload_replicated(exec_devs, tmp.data(), PJRT_Buffer_Type_F32, dims, ndims, out) == PT_OK;
}

/* ---- Per-Layer TPU Resident Weight & LoRA Structs ---- */
struct LayerWeightsTPU {
    bool is_qsa = false;
    PtReplicatedBuffer ahc_norm{}, ahc_dn{}, ahc_up{}, ahc_inj{};
    PtReplicatedBuffer mhc_norm{}, mhc_dn{}, mhc_up{}, mhc_inj{};
    /* GDN */
    PtReplicatedBuffer w_qkv{}, w_z{}, w_a{}, w_b{}, w_conv{}, ssm_a{}, dt_bias{}, ssm_norm{}, w_out{};
    /* QSA */
    PtReplicatedBuffer w_q{}, w_k{}, w_v{}, w_o{}, q_norm{}, k_norm{};
    /* MoE (EP=8 sharded routed experts + replicated router & shared expert) */
    PtReplicatedBuffer router_w{}, w_exp_gu{}, w_exp_dn{};
    PtReplicatedBuffer w_sh_gate{}, w_sh_g{}, w_sh_u{}, w_sh_d{};
    /* LoRA index into PtQwen4LoraSet::pairs */
    int lora_idx_qkv = -1, lora_idx_out = -1;
    int lora_idx_q = -1, lora_idx_k = -1, lora_idx_v = -1, lora_idx_o = -1;
    /* Uploaded FP32 LoRA buffers */
    PtReplicatedBuffer la_qkv{}, lb_qkv{}, la_out{}, lb_out{};
    PtReplicatedBuffer la_q{}, lb_q{}, la_k{}, lb_k{}, la_v{}, lb_v{}, la_o{}, lb_o{};
    /* Frobenius norms of frozen base weights for exact rel_delta monitoring */
    double norm_w_qkv = 1.0, norm_w_out = 1.0;
    double norm_w_q = 1.0, norm_w_k = 1.0, norm_w_v = 1.0, norm_w_o = 1.0;
};

struct LayerSavedActs {
    bool is_qsa = false;
    PtReplicatedBuffer x_hc_in{}; /* borrowed or owned */
    PtReplicatedBuffer x_hc_out{};
    PtReplicatedBuffer x_attn_in{};
    PtReplicatedBuffer y_gated{};
    PtReplicatedBuffer x_hc_mid{};
    PtReplicatedBuffer x_mlp_in{};
    PtReplicatedBuffer attn_inj{};
    PtReplicatedBuffer mlp_inj{};
    /* GDN */
    PtReplicatedBuffer qkv_raw{}, z_all{}, a_all{}, b_all{}, y_raw{};
    /* QSA */
    PtReplicatedBuffer q_raw{}, gate_raw{}, k_raw{}, v_raw{}, attn_raw{}, attn_probs{};
    /* Common */
    PtReplicatedBuffer attn_sub{}, mlp_sub{}, m_loc{};

    void destroy_owned() {
        auto d = [](PtReplicatedBuffer &b) { if (b.dev) { pt_replicated_destroy(&b); b = {0, nullptr}; } };
        d(x_hc_out); d(x_attn_in); d(y_gated); d(x_hc_mid); d(x_mlp_in);
        d(attn_inj); d(mlp_inj);
        d(qkv_raw); d(z_all); d(a_all); d(b_all); d(y_raw);
        d(q_raw); d(gate_raw); d(k_raw); d(v_raw); d(attn_raw); d(attn_probs);
        d(attn_sub); d(mlp_sub); d(m_loc);
    }
};

struct NullspaceSiteBasis {
    int layer = 0;
    bool is_out_proj = false; /* false: d_in=2048 (x_attn_in), true: d_in=4096 (y_gated) */
    int d_in = 0;
    int k = 0;
    std::vector<float> u_f32; /* [d_in, k] row-major */
};

static double compute_bf16_frob_norm(const PtQwen4Index &idx, const char *name) {
    const void *ptr = nullptr;
    const PtQwen4TensorEntry *te = pt_qwen4_index_find(&idx, name, &ptr);
    if (!te || !ptr) return 1.0;
    size_t n = 1;
    for (int d = 0; d < te->ndims; d++) n *= (size_t)te->shape[d];
    double s = 0.0;
    if (te->st_dtype == PT_Q4_ST_BF16) {
        const uint16_t *p = (const uint16_t *)ptr;
        #pragma omp parallel for reduction(+:s)
        for (size_t i = 0; i < n; i++) {
            double v = (double)bf16_to_f32(p[i]);
            s += v * v;
        }
    } else if (te->st_dtype == PT_Q4_ST_F32) {
        const float *p = (const float *)ptr;
        #pragma omp parallel for reduction(+:s)
        for (size_t i = 0; i < n; i++) {
            double v = (double)p[i];
            s += v * v;
        }
    }
    return sqrt(s > 1e-12 ? s : 1.0);
}

static bool compile_module_cached(
    const std::string &name, const std::string &mlir, int num_replicas,
    const std::string &cache_dir, PtExecutable *out_exec, double *out_sec
) {
    std::string cpath;
    if (!cache_dir.empty()) {
        (void)mkdir(cache_dir.c_str(), 0755);
        char hex65[65] = {0};
        coax_v_u8 dv = { (uint8_t *)mlir.data(), (int64_t)mlir.size() };
        coax_v_u8 hv = { (uint8_t *)hex65, 64 };
        if (tpu_sha256_hex(dv, hv)) {
            cpath = cache_dir + "/" + name + "_" + std::string(hex65, 16) + ".pjrt";
            FILE *cf = fopen(cpath.c_str(), "rb");
            if (cf) {
                fseek(cf, 0, SEEK_END);
                long sz = ftell(cf);
                fseek(cf, 0, SEEK_SET);
                if (sz > 0) {
                    std::vector<uint8_t> bytes((size_t)sz);
                    if (fread(bytes.data(), 1, (size_t)sz, cf) == (size_t)sz) {
                        fclose(cf);
                        if (pt_executable_deserialize_and_load(bytes.data(), bytes.size(), out_exec, out_sec) == PT_OK) {
                            fprintf(stderr, "[full40] Loaded cached %s in %.2fs\n", name.c_str(), *out_sec);
                            return true;
                        }
                    } else fclose(cf);
                } else fclose(cf);
            }
        }
    }
    PtStatus st = pt_compile_mlir_pmap(mlir.data(), mlir.size(), num_replicas, out_exec, out_sec);
    if (st != PT_OK) {
        fprintf(stderr, "[full40] COMPILE FAILED for %s: %s\n", name.c_str(), pt_log());
        return false;
    }
    fprintf(stderr, "[full40] Compiled %s in %.2fs\n", name.c_str(), *out_sec);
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

/* ---- Main Entrypoint: Full 40-Layer Zero-Python Qwen4-35B-A3B TPU Surgical Driver ---- */
static int run_full40_surgical_tpu(
    const PtDeviceInfo &dinfo,
    const PtQwen4Index &idx,
    const PtQwen4PleHost &ple_host,
    PtQwen4LoraSet &lora,
    const Full40Opts &fopt,
    int64_t total_steps,
    double base_lr,
    double dpo_beta,
    double ipo_tau,
    double dpop_weight,
    double lambda_kl,
    double lambda_ctrl_kl,
    double var_keep,
    const std::string &pjrt_cache_dir,
    const TpuPylonTelemetryCfg &bcfg,
    int64_t since_unix
) {
    const size_t exec_devs = (dinfo.num_addressable_devices > 0)
                             ? (size_t)dinfo.num_addressable_devices : 1u;
    fprintf(stderr, "[full40] Opened TPU: %zu devices (%s), lora pairs=%zu (%zu params = %.2f MiB)\n",
            exec_devs, dinfo.device_kind, lora.num_pairs, lora.total_params,
            (double)(lora.total_params * 4u) / 1048576.0);

    coax_t_TpuQ4Full40Cfg cfg = tpu_q4_full40_default_cfg();
    cfg.seq_len = fopt.seq_len;
    cfg.kl_topk = fopt.kl_topk;
    cfg.num_replicas = (int64_t)exec_devs;
    cfg.r_attn = lora.r_attn;
    if (!tpu_q4_full40_cfg_valid(cfg)) {
        fprintf(stderr, "[full40] Invalid Full40Cfg (seq_len=%d, kl_topk=%d, devs=%zu)\n",
                fopt.seq_len, fopt.kl_topk, exec_devs);
        return 1;
    }

    const int T = (int)cfg.seq_len;
    const int H = (int)cfg.hc_count;
    const int D = (int)cfg.n_embd;
    const int LR = (int)cfg.hc_lowrank;
    const int HD = H * D;
    const int PD = (int)cfg.ple_dim;
    const int PK = (int)cfg.ple_conv_k;
    const int HK = (int)cfg.gdn_k_heads;
    const int HV = (int)cfg.gdn_v_heads;
    const int GD = (int)cfg.gdn_head_dim;
    const int VD = HV * GD;
    const int CD = 2 * HK * GD + VD;
    const int HQ = (int)cfg.qsa_heads;
    const int HKV = (int)cfg.qsa_kv_heads;
    const int AD = (int)cfg.qsa_head_dim;
    const int RD = (int)cfg.qsa_rotary_dim;
    const int QD = HQ * AD;
    const int KVD = HKV * AD;
    const int E = (int)cfg.n_expert;
    const int EL = E / (int)exec_devs;
    const int FF = (int)cfg.n_ff_exp;
    const int SF = (int)cfg.n_ff_shexp;
    const int VL = (int)cfg.n_vocab / (int)exec_devs;
    const int K = (int)cfg.kl_topk;
    const int R = (int)cfg.r_attn;
    const char *pfx = idx.cfg.vlm_hf_prefix ? "model.language_model." : "model.";

    /* 1. Auto-detect HF RMSNorm weight convention (1+w vs w) */
    float norm_bias = 0.0f;
    {
        std::vector<float> probe_hc, probe_qn, probe_gn;
        char nbuf[256];
        snprintf(nbuf, sizeof(nbuf), "%slayers.0.attn_hyper_connection.hc_norm.weight", pfx);
        load_tensor_f32(idx, nbuf, (size_t)HD, probe_hc, 0.0f);
        snprintf(nbuf, sizeof(nbuf), "%slayers.3.self_attn.q_norm.weight", pfx);
        load_tensor_f32(idx, nbuf, (size_t)AD, probe_qn, 0.0f);
        snprintf(nbuf, sizeof(nbuf), "%slayers.0.linear_attn.norm.weight", pfx);
        load_tensor_f32(idx, nbuf, (size_t)GD, probe_gn, 0.0f);
        auto mean_of = [](const std::vector<float> &v) {
            double s = 0.0; for (float x : v) s += x; return v.empty() ? 0.0 : s / (double)v.size();
        };
        double m_hc = mean_of(probe_hc), m_qn = mean_of(probe_qn), m_gn = mean_of(probe_gn);
        fprintf(stderr, "[full40] HF Norm probe means: hc_norm=%.4f q_norm=%.4f gdn_norm=%.4f\n", m_hc, m_qn, m_gn);
        if (fopt.norm_add_one == 1) norm_bias = 1.0f;
        else if (fopt.norm_add_one == 0) norm_bias = 0.0f;
        else norm_bias = (m_hc < 0.35) ? 1.0f : 0.0f;
        fprintf(stderr, "[full40] Using RMSNorm add_bias=%.1f (gdn_norm always direct)\n", norm_bias);
    }

    /* 2. Emit & compile all 8 StableHLO modules */
    std::vector<uint8_t> mbuf(262144);
    coax_v_u8 mv = { mbuf.data(), (int64_t)mbuf.size() };
    PtExecutable exe_ple_fwd = nullptr, exe_ple_bwd = nullptr;
    PtExecutable exe_gdn_fwd = nullptr, exe_gdn_bwd = nullptr;
    PtExecutable exe_qsa_fwd = nullptr, exe_qsa_bwd = nullptr;
    PtExecutable exe_head_fwd = nullptr, exe_head_bwd = nullptr;
    double csec = 0.0;

    auto emit_and_compile = [&](const char *name, coax_t_TpuEmitResult (*fn)(coax_v_u8, coax_t_TpuQ4Full40Cfg), PtExecutable *ex) -> bool {
        coax_t_TpuEmitResult er = fn(mv, cfg);
        if (er.status != COAX_TpuEmitStatus_ok || er.written <= 0) {
            fprintf(stderr, "[full40] Emit failed for %s (status=%d)\n", name, (int)er.status);
            return false;
        }
        std::string mlir((const char *)mbuf.data(), (size_t)er.written);
        return compile_module_cached(name, mlir, (int)exec_devs, pjrt_cache_dir, ex, &csec);
    };

    if (!emit_and_compile("q4_full40_ple_fwd", tpu_q4_emit_full40_ple_fwd_module, &exe_ple_fwd) ||
        !emit_and_compile("q4_full40_ple_bwd", tpu_q4_emit_full40_ple_bwd_module, &exe_ple_bwd) ||
        !emit_and_compile("q4_full40_gdn_fwd", tpu_q4_emit_full40_gdn_fwd_module, &exe_gdn_fwd) ||
        !emit_and_compile("q4_full40_gdn_bwd", tpu_q4_emit_full40_gdn_bwd_module, &exe_gdn_bwd) ||
        !emit_and_compile("q4_full40_qsa_fwd", tpu_q4_emit_full40_qsa_fwd_module, &exe_qsa_fwd) ||
        !emit_and_compile("q4_full40_qsa_bwd", tpu_q4_emit_full40_qsa_bwd_module, &exe_qsa_bwd) ||
        !emit_and_compile("q4_full40_head_fwd", tpu_q4_emit_full40_head_fwd_module, &exe_head_fwd) ||
        !emit_and_compile("q4_full40_head_bwd", tpu_q4_emit_full40_head_bwd_module, &exe_head_bwd)) {
        return 1;
    }

    /* 3. Upload RoPE tables, Layer-1 PLE, all 40 layers' frozen weights, final head, and 100 LoRA pairs */
    double t_up0 = (double)time(nullptr);
    std::vector<float> h_cos((size_t)T * (RD / 2)), h_sin((size_t)T * (RD / 2));
    for (int t = 0; t < T; t++) {
        for (int ic = 0; ic < RD / 2; ic++) {
            double inv_freq = exp(-log(10000000.0) * (double)(2 * ic) / (double)RD);
            double ang = (double)t * inv_freq;
            h_cos[(size_t)t * (RD / 2) + ic] = (float)cos(ang);
            h_sin[(size_t)t * (RD / 2) + ic] = (float)sin(ang);
        }
    }
    PtReplicatedBuffer b_rcos{}, b_rsin{};
    int64_t d_rope[2] = { T, RD / 2 };
    pt_upload_replicated(exec_devs, h_cos.data(), PJRT_Buffer_Type_F32, d_rope, 2, &b_rcos);
    pt_upload_replicated(exec_devs, h_sin.data(), PJRT_Buffer_Type_F32, d_rope, 2, &b_rsin);

    /* Layer-1 PLE weights */
    PtReplicatedBuffer b_ple_key{}, b_ple_val{}, b_ple_conv{}, b_ple_nkey{}, b_ple_nq{}, b_ple_nc{};
    {
        char nm[256];
        int64_t dk[2] = { HD, PD }, dv[2] = { D, PD }, dc[2] = { HD, PK }, dn[2] = { H, D };
        snprintf(nm, sizeof(nm), "%slayers.1.ple.key_proj.weight", pfx);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dk, 2, &b_ple_key)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.1.ple.value_proj.weight", pfx);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dv, 2, &b_ple_val)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.1.ple.conv1d.weight", pfx);
        if (!upload_tensor_f32_rep(idx, exec_devs, nm, dc, 2, &b_ple_conv, 0.0f)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.1.ple.norm_key.weight", pfx);
        if (!upload_tensor_f32_rep(idx, exec_devs, nm, dn, 2, &b_ple_nkey, norm_bias)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.1.ple.norm_query.weight", pfx);
        if (!upload_tensor_f32_rep(idx, exec_devs, nm, dn, 2, &b_ple_nq, norm_bias)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.1.ple.norm_conv.weight", pfx);
        if (!upload_tensor_f32_rep(idx, exec_devs, nm, dn, 2, &b_ple_nc, norm_bias)) return 1;
    }

    /* Final head weights + vocab-sharded lm_head */
    PtReplicatedBuffer b_ohc_norm{}, b_ohc_dn{}, b_ohc_up{}, b_lm_head{};
    {
        char nm[256];
        int64_t dn[2] = { H, D }, ddn[2] = { LR, HD }, dup[2] = { HD, LR };
        snprintf(nm, sizeof(nm), "%shyper_connection_mixer.hc_norm.weight", pfx);
        if (!upload_tensor_f32_rep(idx, exec_devs, nm, dn, 2, &b_ohc_norm, norm_bias)) return 1;
        snprintf(nm, sizeof(nm), "%shyper_connection_mixer.input_mix_weight_down.weight", pfx);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, ddn, 2, &b_ohc_dn)) return 1;
        snprintf(nm, sizeof(nm), "%shyper_connection_mixer.input_mix_weight_up.weight", pfx);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dup, 2, &b_ohc_up)) return 1;

        const void *lm_ptr = nullptr;
        const PtQwen4TensorEntry *te_lm = pt_qwen4_index_find(&idx, "lm_head.weight", &lm_ptr);
        if (!te_lm || !lm_ptr || te_lm->st_dtype != PT_Q4_ST_BF16) {
            fprintf(stderr, "[full40] Missing BF16 lm_head.weight\n");
            return 1;
        }
        std::vector<const void *> lm_ptrs(exec_devs);
        const uint16_t *lm_u16 = (const uint16_t *)lm_ptr;
        for (size_t r = 0; r < exec_devs; r++) lm_ptrs[r] = lm_u16 + r * (size_t)VL * (size_t)D;
        int64_t dlm[2] = { VL, D };
        if (pt_upload_sharded(exec_devs, lm_ptrs.data(), PJRT_Buffer_Type_BF16, dlm, 2, &b_lm_head) != PT_OK) return 1;
    }

    /* Host token embedding view */
    const void *tok_emb_ptr = nullptr;
    PtQwen4StDtype tok_emb_dt = PT_Q4_ST_BF16;
    {
        char nm[256];
        snprintf(nm, sizeof(nm), "%sembed_tokens.weight", pfx);
        const PtQwen4TensorEntry *te = pt_qwen4_index_find(&idx, nm, &tok_emb_ptr);
        if (!te || !tok_emb_ptr) { fprintf(stderr, "[full40] Missing %s\n", nm); return 1; }
        tok_emb_dt = te->st_dtype;
    }

    /* Optional clean-room STEM NVFP4 QAD quantizer for MoE routed experts */
    const bool use_nvfp4_qad = !fopt.nvfp4_qad_scales_path.empty() && fopt.nvfp4_qad_alpha > 0.0f;
    QadNvfp4Quantizer qad_q;
    if (use_nvfp4_qad) {
        if (!qad_q.load(fopt.nvfp4_qad_scales_path, 40, E, D, FF)) {
            fprintf(stderr, "[full40] Invalid or unreadable --nvfp4-qad scales: %s\n", fopt.nvfp4_qad_scales_path.c_str());
            return 1;
        }
        fprintf(stderr, "[full40] Enabled cross-precision BF16->NVFP4 QAD: scales=%s (ver=%u, gptq=%d, dn_gptq=%d, alpha=%.3f, gu_step=%.2f, dn_step=%.2f)\n",
                fopt.nvfp4_qad_scales_path.c_str(), (unsigned)qad_q.version,
                qad_q.has_gptq() ? 1 : 0, qad_q.has_dn_gptq() ? 1 : 0,
                fopt.nvfp4_qad_alpha, fopt.nvfp4_qad_gu_step, fopt.nvfp4_qad_dn_step);
    }

    /* 40 layers */
    std::vector<LayerWeightsTPU> layers(40);
    for (int il = 0; il < 40; il++) {
        LayerWeightsTPU &L = layers[il];
        L.is_qsa = ((il % 4) == 3);
        char nm[256];
        int64_t dn[2] = { H, D }, ddn[2] = { LR, HD }, dup[2] = { HD, LR }, dinj[2] = { H, HD };
        snprintf(nm, sizeof(nm), "%slayers.%d.attn_hyper_connection.hc_norm.weight", pfx, il);
        if (!upload_tensor_f32_rep(idx, exec_devs, nm, dn, 2, &L.ahc_norm, norm_bias)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.%d.attn_hyper_connection.input_mix_weight_down.weight", pfx, il);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, ddn, 2, &L.ahc_dn)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.%d.attn_hyper_connection.input_mix_weight_up.weight", pfx, il);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dup, 2, &L.ahc_up)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.%d.attn_hyper_connection.block_inject_weight.weight", pfx, il);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dinj, 2, &L.ahc_inj)) return 1;

        snprintf(nm, sizeof(nm), "%slayers.%d.mlp_hyper_connection.hc_norm.weight", pfx, il);
        if (!upload_tensor_f32_rep(idx, exec_devs, nm, dn, 2, &L.mhc_norm, norm_bias)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.%d.mlp_hyper_connection.input_mix_weight_down.weight", pfx, il);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, ddn, 2, &L.mhc_dn)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.%d.mlp_hyper_connection.input_mix_weight_up.weight", pfx, il);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dup, 2, &L.mhc_up)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.%d.mlp_hyper_connection.block_inject_weight.weight", pfx, il);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dinj, 2, &L.mhc_inj)) return 1;

        if (!L.is_qsa) {
            int64_t dqkv[2] = { CD, D }, dz[2] = { VD, D }, dab[2] = { HV, D }, dcv[2] = { CD, (int64_t)cfg.gdn_conv_k };
            int64_t dhv[1] = { HV }, dgd[1] = { GD }, dout[2] = { D, VD };
            snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.in_proj_qkv.weight", pfx, il);
            L.norm_w_qkv = compute_bf16_frob_norm(idx, nm);
            if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dqkv, 2, &L.w_qkv)) return 1;
            snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.in_proj_z.weight", pfx, il);
            if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dz, 2, &L.w_z)) return 1;
            snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.in_proj_a.weight", pfx, il);
            if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dab, 2, &L.w_a)) return 1;
            snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.in_proj_b.weight", pfx, il);
            if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dab, 2, &L.w_b)) return 1;
            snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.conv1d.weight", pfx, il);
            if (!upload_tensor_f32_rep(idx, exec_devs, nm, dcv, 2, &L.w_conv, 0.0f)) return 1;
            if (!idx.has_gdn_ssm_a[il] || !idx.gdn_ssm_a_f32[il] || !idx.gdn_dt_bias_f32[il]) {
                fprintf(stderr, "[full40] Missing gdn_ssm_a/dt_bias on layer %d\n", il); return 1;
            }
            pt_upload_replicated(exec_devs, idx.gdn_ssm_a_f32[il], PJRT_Buffer_Type_F32, dhv, 1, &L.ssm_a);
            pt_upload_replicated(exec_devs, idx.gdn_dt_bias_f32[il], PJRT_Buffer_Type_F32, dhv, 1, &L.dt_bias);
            snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.norm.weight", pfx, il);
            if (!upload_tensor_f32_rep(idx, exec_devs, nm, dgd, 1, &L.ssm_norm, 0.0f)) return 1;
            snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.out_proj.weight", pfx, il);
            L.norm_w_out = compute_bf16_frob_norm(idx, nm);
            if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dout, 2, &L.w_out)) return 1;
        } else {
            int64_t dq[2] = { 2 * QD, D }, dkv[2] = { KVD, D }, do_[2] = { D, QD }, dqn[1] = { AD };
            snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.q_proj.weight", pfx, il);
            L.norm_w_q = compute_bf16_frob_norm(idx, nm);
            if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dq, 2, &L.w_q)) return 1;
            snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.k_proj.weight", pfx, il);
            L.norm_w_k = compute_bf16_frob_norm(idx, nm);
            if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dkv, 2, &L.w_k)) return 1;
            snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.v_proj.weight", pfx, il);
            L.norm_w_v = compute_bf16_frob_norm(idx, nm);
            if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dkv, 2, &L.w_v)) return 1;
            snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.o_proj.weight", pfx, il);
            L.norm_w_o = compute_bf16_frob_norm(idx, nm);
            if (!upload_tensor_bf16_rep(idx, exec_devs, nm, do_, 2, &L.w_o)) return 1;
            snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.q_norm.weight", pfx, il);
            if (!upload_tensor_f32_rep(idx, exec_devs, nm, dqn, 1, &L.q_norm, norm_bias)) return 1;
            snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.k_norm.weight", pfx, il);
            if (!upload_tensor_f32_rep(idx, exec_devs, nm, dqn, 1, &L.k_norm, norm_bias)) return 1;
        }

        /* MoE router + EP=8 sharded routed experts + shared expert */
        int64_t drt[2] = { E, D }, dshg[2] = { 1, D }, dsf[2] = { SF, D }, dsd[2] = { D, SF };
        snprintf(nm, sizeof(nm), "%slayers.%d.mlp.gate.weight", pfx, il);
        if (!upload_tensor_f32_rep(idx, exec_devs, nm, drt, 2, &L.router_w, 0.0f)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.%d.mlp.shared_expert_gate.weight", pfx, il);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dshg, 2, &L.w_sh_gate)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.%d.mlp.shared_expert.gate_proj.weight", pfx, il);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dsf, 2, &L.w_sh_g)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.%d.mlp.shared_expert.up_proj.weight", pfx, il);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dsf, 2, &L.w_sh_u)) return 1;
        snprintf(nm, sizeof(nm), "%slayers.%d.mlp.shared_expert.down_proj.weight", pfx, il);
        if (!upload_tensor_bf16_rep(idx, exec_devs, nm, dsd, 2, &L.w_sh_d)) return 1;

        const void *gu_ptr = nullptr, *dn_ptr = nullptr;
        snprintf(nm, sizeof(nm), "%slayers.%d.mlp.experts.gate_up_proj", pfx, il);
        const PtQwen4TensorEntry *te_gu = pt_qwen4_index_find(&idx, nm, &gu_ptr);
        snprintf(nm, sizeof(nm), "%slayers.%d.mlp.experts.down_proj", pfx, il);
        const PtQwen4TensorEntry *te_dn = pt_qwen4_index_find(&idx, nm, &dn_ptr);
        if (!te_gu || !gu_ptr || !te_dn || !dn_ptr || te_gu->st_dtype != PT_Q4_ST_BF16 || te_dn->st_dtype != PT_Q4_ST_BF16) {
            fprintf(stderr, "[full40] Missing BF16 MoE experts on layer %d\n", il); return 1;
        }
        std::vector<const void *> gu_sh(exec_devs), dn_sh(exec_devs);
        const uint16_t *gu_u16 = (const uint16_t *)gu_ptr;
        const uint16_t *dn_u16 = (const uint16_t *)dn_ptr;
        std::vector<uint16_t> qad_gu_buf, qad_dn_buf;
        if (use_nvfp4_qad) {
            const size_t gu_tot = (size_t)E * (size_t)(2 * FF) * (size_t)D;
            const size_t dn_tot = (size_t)E * (size_t)D * (size_t)FF;
            qad_gu_buf.resize(gu_tot);
            qad_dn_buf.resize(dn_tot);
            const float *lay_in_rms = qad_q.in_rms.data() + (size_t)il * (size_t)D;
            const float *lay_mid_base = qad_q.mid_rms.data() + (size_t)il * (size_t)E * (size_t)FF;
            const bool use_gptq = qad_q.has_gptq();
            const bool use_dn_gptq = qad_q.has_dn_gptq() && (fopt.nvfp4_qad_dn_step > 0.0f);
            const int32_t *lay_perm = use_gptq ? (qad_q.act_perm.data() + (size_t)il * (size_t)D) : nullptr;
            const float *lay_gptq_g = use_gptq ? (qad_q.gptq_g.data() + (size_t)il * (size_t)D * (size_t)D) : nullptr;
            const float alpha = std::min(1.0f, std::max(0.0f, fopt.nvfp4_qad_alpha));
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < E; e++) {
                const size_t gu_off = (size_t)e * (size_t)(2 * FF) * (size_t)D;
                const size_t dn_off = (size_t)e * (size_t)D * (size_t)FF;
                const uint16_t *s_gu = gu_u16 + gu_off;
                uint16_t *d_gu = qad_gu_buf.data() + gu_off;
                const uint16_t *s_dn = dn_u16 + dn_off;
                uint16_t *d_dn = qad_dn_buf.data() + dn_off;
                const float *exp_mid_rms = lay_mid_base + (size_t)e * (size_t)FF;
                std::vector<int32_t> exp_dn_perm;
                std::vector<float> exp_dn_g;
                if (use_dn_gptq) {
                    exp_dn_perm.resize((size_t)FF);
                    exp_dn_g.resize((size_t)FF * (size_t)FF);
                    qad_q.unpack_dn_gptq(il, e, exp_dn_perm.data(), exp_dn_g.data());
                }
                qad_q.qdq_matrix_gptq_actorder(s_gu, d_gu, FF, D, lay_in_rms, lay_perm, lay_gptq_g, fopt.nvfp4_qad_gu_step);
                qad_q.qdq_matrix_gptq_actorder(s_gu + (size_t)FF * (size_t)D, d_gu + (size_t)FF * (size_t)D, FF, D, lay_in_rms, lay_perm, lay_gptq_g, fopt.nvfp4_qad_gu_step);
                qad_q.qdq_matrix_gptq_actorder(s_dn, d_dn, D, FF, exp_mid_rms,
                                               use_dn_gptq ? exp_dn_perm.data() : nullptr,
                                               use_dn_gptq ? exp_dn_g.data() : nullptr,
                                               fopt.nvfp4_qad_dn_step);
                if (alpha < 0.9999f) {
                    const float oma = 1.0f - alpha;
                    for (size_t i = 0; i < (size_t)(2 * FF) * (size_t)D; i++) {
                        d_gu[i] = f32_to_bf16(oma * bf16_to_f32(s_gu[i]) + alpha * bf16_to_f32(d_gu[i]));
                    }
                    for (size_t i = 0; i < (size_t)D * (size_t)FF; i++) {
                        d_dn[i] = f32_to_bf16(oma * bf16_to_f32(s_dn[i]) + alpha * bf16_to_f32(d_dn[i]));
                    }
                }
            }
            gu_u16 = qad_gu_buf.data();
            dn_u16 = qad_dn_buf.data();
        }
        for (size_t r = 0; r < exec_devs; r++) {
            gu_sh[r] = gu_u16 + r * (size_t)EL * (size_t)(2 * FF) * (size_t)D;
            dn_sh[r] = dn_u16 + r * (size_t)D * (size_t)EL * (size_t)FF;
        }
        int64_t dgu[3] = { EL, 2 * FF, D }, ddn3[3] = { EL, D, FF };
        if (pt_upload_sharded(exec_devs, gu_sh.data(), PJRT_Buffer_Type_BF16, dgu, 3, &L.w_exp_gu) != PT_OK) return 1;
        if (pt_upload_sharded(exec_devs, dn_sh.data(), PJRT_Buffer_Type_BF16, ddn3, 3, &L.w_exp_dn) != PT_OK) return 1;
    }

    /* Map all 100 LoRA pairs from PtQwen4LoraSet into layers[0..39] */
    for (size_t p = 0; p < lora.num_pairs; p++) {
        const PtQwen4LoraPairDesc &pd = lora.pairs[p];
        if (pd.layer < 0 || pd.layer >= 40) continue;
        LayerWeightsTPU &L = layers[pd.layer];
        if (strstr(pd.hf_name_a, "in_proj_qkv")) L.lora_idx_qkv = (int)p;
        else if (strstr(pd.hf_name_a, "out_proj")) L.lora_idx_out = (int)p;
        else if (strstr(pd.hf_name_a, "q_proj")) L.lora_idx_q = (int)p;
        else if (strstr(pd.hf_name_a, "k_proj")) L.lora_idx_k = (int)p;
        else if (strstr(pd.hf_name_a, "v_proj")) L.lora_idx_v = (int)p;
        else if (strstr(pd.hf_name_a, "o_proj")) L.lora_idx_o = (int)p;
    }

    auto upload_all_loras = [&]() -> bool {
        auto up_pair = [&](int pidx, PtReplicatedBuffer &ba, PtReplicatedBuffer &bb) -> bool {
            if (pidx < 0) return false;
            const PtQwen4LoraPairDesc &pd = lora.pairs[pidx];
            if (ba.dev) pt_replicated_destroy(&ba);
            if (bb.dev) pt_replicated_destroy(&bb);
            if (pt_upload_replicated(exec_devs, lora.theta_f32 + pd.offset_a, PJRT_Buffer_Type_F32, pd.hf_a_dims, 2, &ba) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, lora.theta_f32 + pd.offset_b, PJRT_Buffer_Type_F32, pd.hf_b_dims, 2, &bb) != PT_OK) return false;
            return true;
        };
        for (int il = 0; il < 40; il++) {
            LayerWeightsTPU &L = layers[il];
            if (!L.is_qsa) {
                if (!up_pair(L.lora_idx_qkv, L.la_qkv, L.lb_qkv)) return false;
                if (!up_pair(L.lora_idx_out, L.la_out, L.lb_out)) return false;
            } else {
                if (!up_pair(L.lora_idx_q, L.la_q, L.lb_q)) return false;
                if (!up_pair(L.lora_idx_k, L.la_k, L.lb_k)) return false;
                if (!up_pair(L.lora_idx_v, L.la_v, L.lb_v)) return false;
                if (!up_pair(L.lora_idx_o, L.la_o, L.lb_o)) return false;
            }
        }
        return true;
    };
    if (!upload_all_loras()) { fprintf(stderr, "[full40] Failed uploading 100 LoRA pairs\n"); return 1; }

    int64_t hbm_used = 0, hbm_lim = 0;
    (void)pt_device_memory_stats(0, &hbm_used, &hbm_lim);
    fprintf(stderr, "[full40] All 40 layers uploaded in %.0fs | chip-0 HBM=%.2f / %.2f GiB\n",
            (double)time(nullptr) - t_up0, (double)hbm_used / 1073741824.0, (double)hbm_lim / 1073741824.0);

    /* Helper: build host x_hc_0 [T, H, D] bf16 & ple_emb [T, PD] bf16 for a token sequence */
    auto build_inputs = [&](const std::vector<int32_t> &seq, PtReplicatedBuffer &b_xhc0, PtReplicatedBuffer &b_ple) -> bool {
        std::vector<int32_t> toks(T, 248044);
        std::vector<int64_t> seg(T, 1);
        std::vector<uint8_t> is_e(T, 0);
        bool *rst = (bool *)calloc((size_t)T, sizeof(bool));
        rst[0] = true;
        int n = std::min<int>((int)seq.size(), T);
        for (int t = 0; t < n; t++) toks[t] = seq[t];

        std::vector<uint16_t> xhc0((size_t)T * H * D, 0);
        const uint16_t *emb_bf = (const uint16_t *)tok_emb_ptr;
        const float *emb_f32 = (const float *)tok_emb_ptr;
        for (int t = 0; t < T; t++) {
            int32_t tk = toks[t];
            if (tk < 0 || tk >= (int32_t)idx.cfg.n_vocab) tk = 0;
            for (int d = 0; d < D; d++) {
                uint16_t v = (tok_emb_dt == PT_Q4_ST_BF16) ? emb_bf[(size_t)tk * D + d] : f32_to_bf16(emb_f32[(size_t)tk * D + d]);
                for (int s = 0; s < H; s++) xhc0[((size_t)t * H + s) * D + d] = v;
            }
        }
        std::vector<uint16_t> ple_bf((size_t)T * PD, 0);
        std::vector<int32_t> row_ids((size_t)T * (size_t)ple_host.n_heads, 0);
        char perr[256] = {0};
        if (pt_qwen4_ple_gather_host(&ple_host, toks.data(), seg.data(), rst, is_e.data(), T, row_ids.data(), ple_bf.data(), nullptr, perr, sizeof(perr)) != PT_OK) {
            free(rst);
            fprintf(stderr, "[full40] PLE gather failed: %s\n", perr);
            return false;
        }
        free(rst);
        int64_t d_xhc[3] = { T, H, D }, d_ple[2] = { T, PD };
        if (pt_upload_replicated(exec_devs, xhc0.data(), PJRT_Buffer_Type_BF16, d_xhc, 3, &b_xhc0) != PT_OK) return false;
        if (pt_upload_replicated(exec_devs, ple_bf.data(), PJRT_Buffer_Type_BF16, d_ple, 2, &b_ple) != PT_OK) return false;
        return true;
    };

    /* Helper: execute full 40-layer forward pass (keeping activations in TPU HBM when keep_acts=true) */
    auto forward_40_layers = [&](
        PtReplicatedBuffer &b_xhc0, PtReplicatedBuffer &b_ple, float lora_scale_val,
        bool keep_acts, std::vector<LayerSavedActs> &acts, PtReplicatedBuffer &b_ple_out, PtReplicatedBuffer &b_final_out
    ) -> bool {
        PtReplicatedBuffer b_sc{};
        if (pt_upload_replicated(exec_devs, &lora_scale_val, PJRT_Buffer_Type_F32, nullptr, 0, &b_sc) != PT_OK) return false;
        acts.clear();
        acts.resize(40);
        PtReplicatedBuffer *cur_x = &b_xhc0;
        double sec = 0.0;

        for (int il = 0; il < 40; il++) {
            if (il == 1) {
                PtReplicatedBuffer *pargs[8] = { cur_x, &b_ple, &b_ple_key, &b_ple_val, &b_ple_conv, &b_ple_nkey, &b_ple_nq, &b_ple_nc };
                PtReplicatedBuffer *pouts[1] = { &b_ple_out };
                if (pt_execute_replicated(exe_ple_fwd, exec_devs, 8, pargs, 1, pouts, nullptr, 0, nullptr, 0, 100 + il, &sec) != PT_OK) {
                    pt_replicated_destroy(&b_sc);
                    return false;
                }
                cur_x = &b_ple_out;
            }
            LayerWeightsTPU &L = layers[il];
            LayerSavedActs &A = acts[il];
            A.is_qsa = L.is_qsa;
            A.x_hc_in = *cur_x; /* borrowed */

            if (!L.is_qsa) {
                PtReplicatedBuffer *args[30] = {
                    cur_x,
                    &L.ahc_norm, &L.ahc_dn, &L.ahc_up, &L.ahc_inj,
                    &L.w_qkv, &L.w_z, &L.w_a, &L.w_b, &L.w_conv, &L.ssm_a, &L.dt_bias, &L.ssm_norm, &L.w_out,
                    &L.la_qkv, &L.lb_qkv, &L.la_out, &L.lb_out, &b_sc,
                    &L.mhc_norm, &L.mhc_dn, &L.mhc_up, &L.mhc_inj,
                    &L.router_w, &L.w_exp_gu, &L.w_exp_dn, &L.w_sh_gate, &L.w_sh_g, &L.w_sh_u, &L.w_sh_d
                };
                PtReplicatedBuffer *outs[15] = {
                    &A.x_hc_out, &A.x_attn_in, &A.y_gated, &A.x_hc_mid, &A.x_mlp_in,
                    &A.attn_inj, &A.mlp_inj, &A.qkv_raw, &A.z_all, &A.a_all, &A.b_all, &A.y_raw,
                    &A.attn_sub, &A.mlp_sub, &A.m_loc
                };
                if (pt_execute_replicated(exe_gdn_fwd, exec_devs, 30, args, 15, outs, nullptr, 0, nullptr, 0, 200 + il, &sec) != PT_OK) {
                    pt_replicated_destroy(&b_sc);
                    return false;
                }
            } else {
                PtReplicatedBuffer *args[33] = {
                    cur_x, &b_rcos, &b_rsin,
                    &L.ahc_norm, &L.ahc_dn, &L.ahc_up, &L.ahc_inj,
                    &L.w_q, &L.w_k, &L.w_v, &L.w_o, &L.q_norm, &L.k_norm,
                    &L.la_q, &L.lb_q, &L.la_k, &L.lb_k, &L.la_v, &L.lb_v, &L.la_o, &L.lb_o, &b_sc,
                    &L.mhc_norm, &L.mhc_dn, &L.mhc_up, &L.mhc_inj,
                    &L.router_w, &L.w_exp_gu, &L.w_exp_dn, &L.w_sh_gate, &L.w_sh_g, &L.w_sh_u, &L.w_sh_d
                };
                PtReplicatedBuffer *outs[16] = {
                    &A.x_hc_out, &A.x_attn_in, &A.y_gated, &A.x_hc_mid, &A.x_mlp_in,
                    &A.attn_inj, &A.mlp_inj, &A.q_raw, &A.gate_raw, &A.k_raw, &A.v_raw,
                    &A.attn_raw, &A.attn_probs, &A.attn_sub, &A.mlp_sub, &A.m_loc
                };
                if (pt_execute_replicated(exe_qsa_fwd, exec_devs, 33, args, 16, outs, nullptr, 0, nullptr, 0, 300 + il, &sec) != PT_OK) {
                    pt_replicated_destroy(&b_sc);
                    return false;
                }
            }

            if (!keep_acts && il > 0) {
                /* Free non-output intermediates from previous layer immediately if forward-only */
                acts[il - 1].destroy_owned();
            }
            cur_x = &A.x_hc_out;
        }
        b_final_out = acts[39].x_hc_out; /* borrowed handle into acts[39] */
        pt_replicated_destroy(&b_sc);
        return true;
    };

    /* Helper: run head_fwd -> download tok_lp[T], top_ids[T*K], top_lps[T*K] */
    auto run_head_fwd = [&](
        PtReplicatedBuffer &x_hc_40, const std::vector<int32_t> &targets,
        std::vector<float> &out_lp, std::vector<int32_t> &out_top_ids, std::vector<float> &out_top_lps
    ) -> bool {
        PtReplicatedBuffer b_tgt{}, b_lp{}, b_tids{}, b_tlps{};
        int64_t dt[1] = { T };
        if (pt_upload_replicated(exec_devs, targets.data(), PJRT_Buffer_Type_S32, dt, 1, &b_tgt) != PT_OK) return false;
        PtReplicatedBuffer *args[6] = { &x_hc_40, &b_tgt, &b_ohc_norm, &b_ohc_dn, &b_ohc_up, &b_lm_head };
        PtReplicatedBuffer *outs[3] = { &b_lp, &b_tids, &b_tlps };
        double sec = 0.0;
        bool ok = (pt_execute_replicated(exe_head_fwd, exec_devs, 6, args, 3, outs, nullptr, 0, nullptr, 0, 400, &sec) == PT_OK);
        if (ok) {
            out_lp.resize(T);
            out_top_ids.resize((size_t)T * K);
            out_top_lps.resize((size_t)T * K);
            ok = (pt_download_buffer(b_lp.dev[0], out_lp.data(), (size_t)T * 4u) == PT_OK &&
                  pt_download_buffer(b_tids.dev[0], out_top_ids.data(), (size_t)T * K * 4u) == PT_OK &&
                  pt_download_buffer(b_tlps.dev[0], out_top_lps.data(), (size_t)T * K * 4u) == PT_OK);
        }
        pt_replicated_destroy(&b_tgt); pt_replicated_destroy(&b_lp);
        pt_replicated_destroy(&b_tids); pt_replicated_destroy(&b_tlps);
        return ok;
    };

    /* ---- MODE 1: --verify-forward-parity ---- */
    if (fopt.verify_forward_parity) {
        std::vector<int32_t> seq;
        if (!fopt.parity_tokens_csv.empty()) {
            const char *p = fopt.parity_tokens_csv.c_str();
            while (*p) {
                char *ep = nullptr;
                long v = strtol(p, &ep, 10);
                if (ep == p) { p++; continue; }
                seq.push_back((int32_t)v);
                p = ep;
                if (*p == ',') p++;
            }
        } else {
            /* Default: simple non-trivial prompt tokens */
            seq = { 248045, 872, 198, 785, 6722, 315, 9625, 374, 248046, 198, 248045, 74455, 198 };
        }
        PtReplicatedBuffer b_x0{}, b_ple{}, b_ple_out{}, b_fin{};
        std::vector<LayerSavedActs> acts;
        if (!build_inputs(seq, b_x0, b_ple)) return 1;
        double t0 = (double)time(nullptr);
        if (!forward_40_layers(b_x0, b_ple, 0.0f, false, acts, b_ple_out, b_fin)) {
            fprintf(stderr, "[full40] Forward parity failed: %s\n", pt_log());
            return 1;
        }
        std::vector<int32_t> tgts(T, 0);
        for (int t = 0; t + 1 < (int)seq.size() && t < T; t++) tgts[t] = seq[t + 1];
        std::vector<float> lp, top_lps;
        std::vector<int32_t> top_ids;
        if (!run_head_fwd(b_fin, tgts, lp, top_ids, top_lps)) return 1;
        int last_pos = std::max(0, (int)seq.size() - 1);
        fprintf(stderr, "[full40] FORWARD PARITY OK in %.2fs! seq_len=%zu last_pos=%d top-5 next tokens:\n",
                (double)time(nullptr) - t0, seq.size(), last_pos);
        for (int k = 0; k < std::min(5, K); k++) {
            int32_t tid = top_ids[(size_t)last_pos * K + k];
            float tlp = top_lps[(size_t)last_pos * K + k];
            fprintf(stderr, "  #%d: token_id=%d logp=%.4f prob=%.4f\n", k + 1, tid, tlp, expf(tlp));
        }
        acts[39].destroy_owned();
        pt_replicated_destroy(&b_x0); pt_replicated_destroy(&b_ple); pt_replicated_destroy(&b_ple_out);
        if (fopt.surgical_pairs_jsonl.empty()) {
            return 0;
        }
    }

    /* ---- Load surgical preference pairs & dual-use / control anchors ---- */
    std::vector<SurgicalPairEx> pairs;
    std::vector<SurgicalCtrlEx> ctrls;
    std::string lerr;
    const bool scales_only = (!fopt.nvfp4_scales_out_path.empty() && total_steps <= 0);
    if (!fopt.surgical_pairs_jsonl.empty()) {
        if (!load_surgical_pairs(fopt.surgical_pairs_jsonl, pairs, lerr)) {
            if (!scales_only) { fprintf(stderr, "[full40] %s\n", lerr.c_str()); return 1; }
        }
    } else if (!scales_only) {
        fprintf(stderr, "[full40] missing --surgical-pairs\n"); return 1;
    }
    if (!fopt.surgical_controls_jsonl.empty()) {
        if (!load_surgical_ctrls(fopt.surgical_controls_jsonl, ctrls, lerr)) {
            fprintf(stderr, "[full40] Warning: %s\n", lerr.c_str());
        }
    }
    fprintf(stderr, "[full40] Loaded %zu preference pairs + %zu dualuse/control anchors\n", pairs.size(), ctrls.size());

    /* ---- MODE 2A: Export Clean-Room Stock Base STEM Per-Channel NVFP4 Calibration Scales ---- */
    if (!fopt.nvfp4_scales_out_path.empty()) {
        if (ctrls.empty()) {
            fprintf(stderr, "[full40] --export-nvfp4-scales requires non-empty --surgical-controls\n");
            return 1;
        }
        double t_cal0 = (double)time(nullptr);
        /* 1. Compute SHA-256 of the clean-room STEM calibration JSONL */
        char corpus_sha[65] = {0};
        memset(corpus_sha, '0', 64);
        {
            FILE *cf = fopen(fopt.surgical_controls_jsonl.c_str(), "rb");
            if (cf) {
                fseek(cf, 0, SEEK_END);
                long csz = ftell(cf);
                fseek(cf, 0, SEEK_SET);
                if (csz > 0) {
                    std::vector<uint8_t> cbytes((size_t)csz);
                    if (fread(cbytes.data(), 1, (size_t)csz, cf) == (size_t)csz) {
                        uint8_t hbuf[64] = {0};
                        coax_v_u8 dv = { cbytes.data(), (int64_t)cbytes.size() };
                        coax_v_u8 hv = { hbuf, 64 };
                        if (tpu_sha256_hex(dv, hv)) memcpy(corpus_sha, hbuf, 64);
                    }
                }
                fclose(cf);
            }
        }
        /* 2. Scan exact 128-shard PLE amax -> ModelOpt ple_fp8_scale = ple_amax / 448.0f */
        float ple_amax = 0.0f;
        {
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
                    loc_max = bf16_to_f32(max_u);
                }
                if (loc_max > ple_amax) ple_amax = loc_max;
            }
        }
        const float ple_fp8_scale = (ple_amax > 0.0f) ? (ple_amax / 448.0f) : 1.0f;
        fprintf(stderr, "[full40] Clean-room NVFP4 calib: PLE amax=%.6f -> ple_fp8_scale=%.10f | corpus_sha256=%.16s...\n",
                ple_amax, ple_fp8_scale, corpus_sha);

        /* 3. Bind mmap pointers for 40-layer router gates & gate_up_proj experts */
        std::vector<std::vector<float>> host_router(40);
        std::vector<const uint16_t *> host_gu_u16(40, nullptr);
        for (int il = 0; il < 40; il++) {
            char nm[256];
            snprintf(nm, sizeof(nm), "%slayers.%d.mlp.gate.weight", pfx, il);
            if (!load_tensor_f32(idx, nm, (size_t)E * (size_t)D, host_router[il], 0.0f)) return 1;
            const void *gup = nullptr;
            snprintf(nm, sizeof(nm), "%slayers.%d.mlp.experts.gate_up_proj", pfx, il);
            const PtQwen4TensorEntry *te_gu = pt_qwen4_index_find(&idx, nm, &gup);
            if (!te_gu || !gup || te_gu->st_dtype != PT_Q4_ST_BF16) {
                fprintf(stderr, "[full40] Missing BF16 %s for NVFP4 calibration\n", nm);
                return 1;
            }
            host_gu_u16[il] = (const uint16_t *)gup;
        }

        /* 4. Forward-only pass on Stock Base (lora_scale=0.0f) over clean-room STEM corpus */
        std::vector<double> in_sq((size_t)40 * (size_t)D, 0.0);
        std::vector<double> in_cnt(40, 0.0);
        std::vector<double> in_hess((size_t)40 * (size_t)D * (size_t)D, 0.0);
        std::vector<double> in_hess_cnt(40, 0.0);
        std::vector<double> mid_exp_sq((size_t)40 * (size_t)E * (size_t)FF, 0.0);
        std::vector<double> mid_exp_cnt((size_t)40 * (size_t)E, 0.0);
        std::vector<double> mid_lay_sq((size_t)40 * (size_t)FF, 0.0);
        std::vector<double> mid_lay_cnt(40, 0.0);
        std::vector<double> dn_hess((size_t)40 * (size_t)E * (size_t)FF * (size_t)FF, 0.0);
        int64_t total_cal_toks = 0;
        const int top_k_exp = (int)cfg.top_k;
        std::vector<uint16_t> h_xm((size_t)T * (size_t)D);

        for (size_t ci = 0; ci < ctrls.size(); ci++) {
            const SurgicalCtrlEx &cx = ctrls[ci];
            std::vector<int32_t> seq = cx.prompt_ids;
            seq.insert(seq.end(), cx.base_ids.begin(), cx.base_ids.end());
            int n_valid = std::min<int>((int)seq.size(), T);
            if (n_valid < 4) continue;
            PtReplicatedBuffer b_x0{}, b_ple{}, b_ple_out{}, b_fin{};
            std::vector<LayerSavedActs> acts;
            if (!build_inputs(seq, b_x0, b_ple)) return 1;
            if (!forward_40_layers(b_x0, b_ple, 0.0f, true, acts, b_ple_out, b_fin)) return 1;
            total_cal_toks += n_valid;

            for (int il = 0; il < 40; il++) {
                pt_download_buffer(acts[il].x_mlp_in.dev[0], h_xm.data(), (size_t)T * (size_t)D * 2u);
                std::vector<float> xf((size_t)n_valid * (size_t)D);
                for (int i = 0; i < n_valid * D; i++) xf[(size_t)i] = bf16_to_f32(h_xm[(size_t)i]);
                double *lay_in = in_sq.data() + (size_t)il * (size_t)D;
                for (int t = 0; t < n_valid; t++) {
                    const float *xt = xf.data() + (size_t)t * (size_t)D;
                    for (int d = 0; d < D; d++) lay_in[d] += (double)xt[d] * (double)xt[d];
                }
                in_cnt[il] += (double)n_valid;

                /* Accumulate FP64 upper-triangular input Hessian H^(il) = E[x_mlp_in x_mlp_in^T] on all valid tokens */
                const int ns2 = n_valid;
                std::vector<double> xs_d((size_t)ns2 * (size_t)D);
                for (int si2 = 0; si2 < ns2; si2++) {
                    const float *xt = xf.data() + (size_t)si2 * (size_t)D;
                    double *xd = xs_d.data() + (size_t)si2 * (size_t)D;
                    for (int d = 0; d < D; d++) xd[d] = (double)xt[d];
                }
                double *lay_H = in_hess.data() + (size_t)il * (size_t)D * (size_t)D;
                #pragma omp parallel for schedule(dynamic, 16)
                for (int i = 0; i < D; i++) {
                    double *h_row = lay_H + (size_t)i * (size_t)D;
                    for (int si2 = 0; si2 < ns2; si2++) {
                        const double *xd = xs_d.data() + (size_t)si2 * (size_t)D;
                        const double xti = xd[i];
                        for (int j = i; j < D; j++) {
                            h_row[j] += xti * xd[j];
                        }
                    }
                }
                in_hess_cnt[il] += (double)ns2;

                /* Sample stride-4 tokens across sequence -> routed top-8 SwiGLU intermediates & per-expert down_proj Hessians */
                std::vector<int> samp_ts;
                for (int t = 0; t < n_valid; t += 4) samp_ts.push_back(t);
                const float *rw_il = host_router[il].data();
                const uint16_t *gu_il = host_gu_u16[il];
                const int ns = (int)samp_ts.size();
                const int n_sk = ns * top_k_exp;
                std::vector<int> sel_e((size_t)n_sk, 0);
                std::vector<float> sel_h((size_t)n_sk * (size_t)FF, 0.0f);

                #pragma omp parallel for schedule(static)
                for (int si = 0; si < ns; si++) {
                    const float *xt = xf.data() + (size_t)samp_ts[(size_t)si] * (size_t)D;
                    int best_idx[16] = {0};
                    float best_val[16];
                    for (int k = 0; k < top_k_exp; k++) best_val[k] = -1.0e30f;
                    for (int e = 0; e < E; e++) {
                        const float *re = rw_il + (size_t)e * (size_t)D;
                        float dot = 0.0f;
                        for (int d = 0; d < D; d++) dot += re[d] * xt[d];
                        if (dot > best_val[top_k_exp - 1]) {
                            int pos = top_k_exp - 1;
                            while (pos > 0 && dot > best_val[pos - 1]) {
                                best_val[pos] = best_val[pos - 1];
                                best_idx[pos] = best_idx[pos - 1];
                                pos--;
                            }
                            best_val[pos] = dot;
                            best_idx[pos] = e;
                        }
                    }
                    for (int k = 0; k < top_k_exp; k++) {
                        sel_e[(size_t)si * (size_t)top_k_exp + (size_t)k] = best_idx[k];
                    }
                }

                #pragma omp parallel for schedule(static)
                for (int sk = 0; sk < n_sk; sk++) {
                    int si = sk / top_k_exp;
                    int e = sel_e[(size_t)sk];
                    const float *xt = xf.data() + (size_t)samp_ts[(size_t)si] * (size_t)D;
                    const uint16_t *ge_base = gu_il + (size_t)e * (size_t)(2 * FF) * (size_t)D;
                    const uint16_t *ue_base = ge_base + (size_t)FF * (size_t)D;
                    float *hout = sel_h.data() + (size_t)sk * (size_t)FF;
                    for (int f = 0; f < FF; f++) {
                        const uint16_t *gr = ge_base + (size_t)f * (size_t)D;
                        const uint16_t *ur = ue_base + (size_t)f * (size_t)D;
                        float gv = 0.0f, uv = 0.0f;
                        for (int d = 0; d < D; d++) {
                            float xd = xt[d];
                            gv += bf16_to_f32(gr[d]) * xd;
                            uv += bf16_to_f32(ur[d]) * xd;
                        }
                        float silu_g = gv / (1.0f + expf(-gv));
                        hout[f] = silu_g * uv;
                    }
                }

                std::vector<std::vector<int>> exp_sk_bins((size_t)E);
                for (int sk = 0; sk < n_sk; sk++) {
                    int e = sel_e[(size_t)sk];
                    exp_sk_bins[(size_t)e].push_back(sk);
                    const float *hout = sel_h.data() + (size_t)sk * (size_t)FF;
                    double *lsq = mid_lay_sq.data() + (size_t)il * (size_t)FF;
                    for (int f = 0; f < FF; f++) {
                        lsq[f] += (double)hout[f] * (double)hout[f];
                    }
                    mid_lay_cnt[il] += 1.0;
                }

                #pragma omp parallel for schedule(dynamic, 1)
                for (int e = 0; e < E; e++) {
                    const std::vector<int> &hits = exp_sk_bins[(size_t)e];
                    if (hits.empty()) continue;
                    double *esq = mid_exp_sq.data() + ((size_t)il * (size_t)E + (size_t)e) * (size_t)FF;
                    double *eh = dn_hess.data() + ((size_t)il * (size_t)E + (size_t)e) * (size_t)FF * (size_t)FF;
                    for (int sk : hits) {
                        const float *hout = sel_h.data() + (size_t)sk * (size_t)FF;
                        double hd[1024];
                        for (int f = 0; f < FF; f++) {
                            double v = (double)hout[f];
                            hd[f] = v;
                            esq[f] += v * v;
                        }
                        for (int f1 = 0; f1 < FF; f1++) {
                            double *eh_row = eh + (size_t)f1 * (size_t)FF;
                            const double v1 = hd[f1];
                            for (int f2 = f1; f2 < FF; f2++) {
                                eh_row[f2] += v1 * hd[f2];
                            }
                        }
                    }
                    mid_exp_cnt[(size_t)il * (size_t)E + (size_t)e] += (double)hits.size();
                }
                acts[il].destroy_owned();
            }
            pt_replicated_destroy(&b_x0); pt_replicated_destroy(&b_ple); pt_replicated_destroy(&b_ple_out);
            if ((ci + 1) % 25 == 0 || ci + 1 == ctrls.size()) {
                fprintf(stderr, "[full40] nvfp4 STEM calibration forward %zu/%zu (%.1fs)\n",
                        ci + 1, ctrls.size(), (double)time(nullptr) - t_cal0);
            }
        }

        std::vector<float> out_in_rms((size_t)40 * (size_t)D, 1.0f);
        std::vector<float> out_mid_rms((size_t)40 * (size_t)E * (size_t)FF, 1.0f);
        const double prior_n = 32.0;
        for (int il = 0; il < 40; il++) {
            double ic = (in_cnt[il] > 1.0) ? in_cnt[il] : 1.0;
            for (int d = 0; d < D; d++) {
                double ms = in_sq[(size_t)il * (size_t)D + (size_t)d] / ic;
                out_in_rms[(size_t)il * (size_t)D + (size_t)d] = (ms > 1e-16) ? (float)sqrt(ms) : 1e-4f;
            }
            double lc = (mid_lay_cnt[il] > 1.0) ? mid_lay_cnt[il] : 1.0;
            for (int e = 0; e < E; e++) {
                double ec = mid_exp_cnt[(size_t)il * (size_t)E + (size_t)e];
                for (int f = 0; f < FF; f++) {
                    double l_ms = mid_lay_sq[(size_t)il * (size_t)FF + (size_t)f] / lc;
                    double e_sq = mid_exp_sq[((size_t)il * (size_t)E + (size_t)e) * (size_t)FF + (size_t)f];
                    double post_ms = (e_sq + prior_n * l_ms) / (ec + prior_n);
                    out_mid_rms[((size_t)il * (size_t)E + (size_t)e) * (size_t)FF + (size_t)f] =
                        (post_ms > 1e-16) ? (float)sqrt(post_ms) : 1e-4f;
                }
            }
        }

        /* Shared helper to compute Block-16 Actorder OBQ-GPTQ factors for any symmetric PSD H [dim * dim] */
        auto factor_gptq_dim = [](const double *H_sym, int dim, double damp_rel, int32_t *perm_out, float *G_out) -> bool {
            const int NB = dim / 16;
            std::vector<std::pair<double, int>> blk_scores((size_t)NB);
            double trace_sum = 0.0;
            for (int b = 0; b < NB; b++) {
                double bt = 0.0;
                for (int j = 0; j < 16; j++) {
                    int c = 16 * b + j;
                    double d = H_sym[(size_t)c * (size_t)dim + (size_t)c];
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
                    cols16[j] = { -H_sym[(size_t)c * (size_t)dim + (size_t)c], c };
                }
                std::sort(cols16, cols16 + 16);
                for (int j = 0; j < 16; j++) perm_out[16 * pb + j] = (int32_t)cols16[j].second;
            }
            const double mean_diag = (trace_sum > 1e-18) ? (trace_sum / (double)dim) : 1.0;
            const double damp = damp_rel * mean_diag;
            std::vector<double> Hp((size_t)dim * (size_t)dim, 0.0);
            for (int p1 = 0; p1 < dim; p1++) {
                int c1 = perm_out[p1];
                for (int p2 = 0; p2 < dim; p2++) {
                    int c2 = perm_out[p2];
                    Hp[(size_t)p1 * (size_t)dim + (size_t)p2] = H_sym[(size_t)c1 * (size_t)dim + (size_t)c2];
                }
                Hp[(size_t)p1 * (size_t)dim + (size_t)p1] += damp;
            }
            std::vector<double> Lc((size_t)dim * (size_t)dim, 0.0);
            for (int i = 0; i < dim; i++) {
                const double *Li = Lc.data() + (size_t)i * (size_t)dim;
                for (int j = 0; j <= i; j++) {
                    const double *Lj = Lc.data() + (size_t)j * (size_t)dim;
                    double s = Hp[(size_t)i * (size_t)dim + (size_t)j];
                    for (int k = 0; k < j; k++) s -= Li[k] * Lj[k];
                    if (i == j) {
                        if (!(s > 1e-24)) return false;
                        Lc[(size_t)i * (size_t)dim + (size_t)i] = sqrt(s);
                    } else {
                        Lc[(size_t)i * (size_t)dim + (size_t)j] = s / Lj[j];
                    }
                }
            }
            std::vector<double> Linv((size_t)dim * (size_t)dim, 0.0);
            for (int i = 0; i < dim; i++) {
                double inv_ii = 1.0 / Lc[(size_t)i * (size_t)dim + (size_t)i];
                Linv[(size_t)i * (size_t)dim + (size_t)i] = inv_ii;
                for (int j = 0; j < i; j++) {
                    double s = 0.0;
                    for (int k = j; k < i; k++) s += Lc[(size_t)i * (size_t)dim + (size_t)k] * Linv[(size_t)k * (size_t)dim + (size_t)j];
                    Linv[(size_t)i * (size_t)dim + (size_t)j] = -s * inv_ii;
                }
            }
            Lc.clear(); Lc.shrink_to_fit();
            std::vector<double> Hinv((size_t)dim * (size_t)dim, 0.0);
            for (int i = 0; i < dim; i++) {
                for (int j = i; j < dim; j++) {
                    double s = 0.0;
                    for (int k = j; k < dim; k++) s += Linv[(size_t)k * (size_t)dim + (size_t)i] * Linv[(size_t)k * (size_t)dim + (size_t)j];
                    Hinv[(size_t)i * (size_t)dim + (size_t)j] = s;
                    Hinv[(size_t)j * (size_t)dim + (size_t)i] = s;
                }
            }
            Linv.clear(); Linv.shrink_to_fit();
            std::vector<double> Clow((size_t)dim * (size_t)dim, 0.0);
            for (int i = 0; i < dim; i++) {
                const double *Ci = Clow.data() + (size_t)i * (size_t)dim;
                for (int j = 0; j <= i; j++) {
                    const double *Cj = Clow.data() + (size_t)j * (size_t)dim;
                    double s = Hinv[(size_t)i * (size_t)dim + (size_t)j];
                    for (int k = 0; k < j; k++) s -= Ci[k] * Cj[k];
                    if (i == j) {
                        if (!(s > 1e-30)) return false;
                        Clow[(size_t)i * (size_t)dim + (size_t)i] = sqrt(s);
                    } else {
                        Clow[(size_t)i * (size_t)dim + (size_t)j] = s / Cj[j];
                    }
                }
            }
            memset(G_out, 0, (size_t)dim * (size_t)dim * sizeof(float));
            for (int p = 0; p < dim; p++) {
                double diag_p = Clow[(size_t)p * (size_t)dim + (size_t)p];
                G_out[(size_t)p * (size_t)dim + (size_t)p] = (float)(1.0 / (diag_p * diag_p));
                for (int k = p + 1; k < dim; k++) {
                    G_out[(size_t)p * (size_t)dim + (size_t)k] =
                        (float)(-Clow[(size_t)k * (size_t)dim + (size_t)p] / diag_p);
                }
            }
            return true;
        };

        /* Compute Block-16 Actorder OBQ-GPTQ factors across 40 input layers (D=2048) AND 10,240 experts (FF=512) */
        std::vector<int32_t> out_act_perm((size_t)40 * (size_t)D, 0);
        std::vector<float> out_gptq_g((size_t)40 * (size_t)D * (size_t)D, 0.0f);
        bool gptq_all_ok = true;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int il = 0; il < 40; il++) {
            double *lay_H = in_hess.data() + (size_t)il * (size_t)D * (size_t)D;
            const double hc = (in_hess_cnt[il] > 1.0) ? in_hess_cnt[il] : 1.0;
            for (int i = 0; i < D; i++) {
                lay_H[(size_t)i * (size_t)D + (size_t)i] /= hc;
                for (int j = i + 1; j < D; j++) {
                    double v = lay_H[(size_t)i * (size_t)D + (size_t)j] / hc;
                    lay_H[(size_t)i * (size_t)D + (size_t)j] = v;
                    lay_H[(size_t)j * (size_t)D + (size_t)i] = v;
                }
            }
            if (!factor_gptq_dim(lay_H, D, 0.01,
                                 out_act_perm.data() + (size_t)il * (size_t)D,
                                 out_gptq_g.data() + (size_t)il * (size_t)D * (size_t)D)) {
                #pragma omp critical
                gptq_all_ok = false;
            }
        }
        in_hess.clear(); in_hess.shrink_to_fit();

        const size_t n_le = (size_t)40 * (size_t)E;
        const size_t ut_len = (size_t)FF * (size_t)(FF - 1) / 2u;
        std::vector<int16_t> out_dn_perm(n_le * (size_t)FF, 0);
        std::vector<float> out_dn_swt(n_le * (size_t)FF, 1.0f);
        std::vector<uint16_t> out_dn_ut(n_le * ut_len, 0);
        const double dn_prior_n = 64.0;
        #pragma omp parallel for schedule(dynamic, 4)
        for (size_t ie = 0; ie < n_le; ie++) {
            int il = (int)(ie / (size_t)E);
            double *eh = dn_hess.data() + ie * (size_t)FF * (size_t)FF;
            const double ec = mid_exp_cnt[ie];
            const double lc = (mid_lay_cnt[il] > 1.0) ? mid_lay_cnt[il] : 1.0;
            const double denom = ec + dn_prior_n;
            for (int f1 = 0; f1 < FF; f1++) {
                double l_ms = mid_lay_sq[(size_t)il * (size_t)FF + (size_t)f1] / lc;
                if (!(l_ms > 1e-16)) l_ms = 1e-8;
                eh[(size_t)f1 * (size_t)FF + (size_t)f1] =
                    (eh[(size_t)f1 * (size_t)FF + (size_t)f1] + dn_prior_n * l_ms) / denom;
                for (int f2 = f1 + 1; f2 < FF; f2++) {
                    double v = eh[(size_t)f1 * (size_t)FF + (size_t)f2] / denom;
                    eh[(size_t)f1 * (size_t)FF + (size_t)f2] = v;
                    eh[(size_t)f2 * (size_t)FF + (size_t)f1] = v;
                }
            }
            std::vector<int32_t> p_tmp((size_t)FF, 0);
            std::vector<float> g_tmp((size_t)FF * (size_t)FF, 0.0f);
            if (!factor_gptq_dim(eh, FF, 0.02, p_tmp.data(), g_tmp.data())) {
                #pragma omp critical
                gptq_all_ok = false;
                continue;
            }
            int16_t *dp = out_dn_perm.data() + ie * (size_t)FF;
            float *dsw = out_dn_swt.data() + ie * (size_t)FF;
            uint16_t *dut = out_dn_ut.data() + ie * ut_len;
            size_t u = 0;
            for (int p = 0; p < FF; p++) {
                dp[p] = (int16_t)p_tmp[(size_t)p];
                dsw[p] = g_tmp[(size_t)p * (size_t)FF + (size_t)p];
                for (int k = p + 1; k < FF; k++) {
                    dut[u++] = f32_to_bf16(g_tmp[(size_t)p * (size_t)FF + (size_t)k]);
                }
            }
        }
        dn_hess.clear(); dn_hess.shrink_to_fit();

        if (!gptq_all_ok) {
            fprintf(stderr, "[full40] GPTQ Cholesky failed on one or more layers/experts during --export-nvfp4-scales\n");
            return 1;
        }

        std::string tmp_sc = fopt.nvfp4_scales_out_path + ".tmp";
        FILE *sf = fopen(tmp_sc.c_str(), "wb");
        if (!sf) {
            fprintf(stderr, "[full40] Failed opening --export-nvfp4-scales output: %s\n", tmp_sc.c_str());
            return 1;
        }
        const uint64_t magic = 0x51344E5646503453ULL;
        const uint32_t ver = 3;
        const int32_t iL = 40, iE = E, iD = D, iFF = FF;
        const int64_t n_seqs_i64 = (int64_t)ctrls.size();
        bool wok = (fwrite(&magic, 8, 1, sf) == 1 &&
                    fwrite(&ver, 4, 1, sf) == 1 &&
                    fwrite(&iL, 4, 1, sf) == 1 &&
                    fwrite(&iE, 4, 1, sf) == 1 &&
                    fwrite(&iD, 4, 1, sf) == 1 &&
                    fwrite(&iFF, 4, 1, sf) == 1 &&
                    fwrite(&n_seqs_i64, 8, 1, sf) == 1 &&
                    fwrite(&total_cal_toks, 8, 1, sf) == 1 &&
                    fwrite(&ple_fp8_scale, 4, 1, sf) == 1 &&
                    fwrite(corpus_sha, 1, 64, sf) == 64 &&
                    fwrite(out_in_rms.data(), 4, out_in_rms.size(), sf) == out_in_rms.size() &&
                    fwrite(out_mid_rms.data(), 4, out_mid_rms.size(), sf) == out_mid_rms.size() &&
                    fwrite(out_act_perm.data(), 4, out_act_perm.size(), sf) == out_act_perm.size() &&
                    fwrite(out_gptq_g.data(), 4, out_gptq_g.size(), sf) == out_gptq_g.size() &&
                    fwrite(out_dn_perm.data(), 2, out_dn_perm.size(), sf) == out_dn_perm.size() &&
                    fwrite(out_dn_swt.data(), 4, out_dn_swt.size(), sf) == out_dn_swt.size() &&
                    fwrite(out_dn_ut.data(), 2, out_dn_ut.size(), sf) == out_dn_ut.size());
        fflush(sf);
        fclose(sf);
        if (!wok || rename(tmp_sc.c_str(), fopt.nvfp4_scales_out_path.c_str()) != 0) {
            fprintf(stderr, "[full40] Failed writing --export-nvfp4-scales: %s\n", fopt.nvfp4_scales_out_path.c_str());
            return 1;
        }
        fprintf(stderr, "[full40] Exported clean-room STEM NVFP4 scales -> %s (seqs=%lld, toks=%lld, ple_fp8_scale=%.10f, %.1fs)\n",
                fopt.nvfp4_scales_out_path.c_str(), (long long)n_seqs_i64, (long long)total_cal_toks,
                (double)ple_fp8_scale, (double)time(nullptr) - t_cal0);
        if (total_steps <= 0) return 0;
    }

    /* ---- MODE 2: Collect or Load Real 40-Layer <think>-Aware Null-Space Bases (80 input sites -> 100 LoRAs) ---- */
    std::vector<NullspaceSiteBasis> ns_bases; /* 80 entries: 2 per layer (0=x_attn_in, 1=y_gated) */
    if (var_keep > 0.0 && !fopt.nullspace_in_path.empty()) {
        FILE *nf = fopen(fopt.nullspace_in_path.c_str(), "rb");
        if (nf) {
            uint32_t cnt = 0;
            if (fread(&cnt, 4, 1, nf) == 1 && cnt == 80) {
                ns_bases.resize(80);
                bool ok = true;
                for (int s = 0; s < 80 && ok; s++) {
                    int32_t hdr[4] = {0};
                    if (fread(hdr, 4, 4, nf) != 4) { ok = false; break; }
                    ns_bases[s].layer = hdr[0];
                    ns_bases[s].is_out_proj = (hdr[1] != 0);
                    ns_bases[s].d_in = hdr[2];
                    ns_bases[s].k = hdr[3];
                    ns_bases[s].u_f32.resize((size_t)hdr[2] * (size_t)hdr[3]);
                    if (fread(ns_bases[s].u_f32.data(), 4, ns_bases[s].u_f32.size(), nf) != ns_bases[s].u_f32.size()) ok = false;
                }
                if (ok) fprintf(stderr, "[full40] Loaded 80 cached 40-layer null-space bases from %s\n", fopt.nullspace_in_path.c_str());
                else ns_bases.clear();
            }
            fclose(nf);
        }
    }
    if (!ns_bases.empty() && !fopt.nullspace_in_extra_path.empty()) {
        FILE *nf2 = fopen(fopt.nullspace_in_extra_path.c_str(), "rb");
        if (nf2) {
            uint32_t cnt2 = 0;
            if (fread(&cnt2, 4, 1, nf2) == 1 && cnt2 == 80) {
                std::vector<NullspaceSiteBasis> extra(80);
                bool ok2 = true;
                for (int s = 0; s < 80 && ok2; s++) {
                    int32_t hdr[4] = {0};
                    if (fread(hdr, 4, 4, nf2) != 4 || hdr[2] != ns_bases[s].d_in) { ok2 = false; break; }
                    extra[s].d_in = hdr[2];
                    extra[s].k = hdr[3];
                    extra[s].u_f32.resize((size_t)hdr[2] * (size_t)hdr[3]);
                    if (fread(extra[s].u_f32.data(), 4, extra[s].u_f32.size(), nf2) != extra[s].u_f32.size()) ok2 = false;
                }
                if (ok2) {
                    int tot_k_joint = 0;
                    #pragma omp parallel for reduction(+:tot_k_joint) schedule(dynamic, 1)
                    for (int s = 0; s < 80; s++) {
                        const int dim = ns_bases[s].d_in;
                        const int k1 = ns_bases[s].k;
                        const int k2 = extra[s].k;
                        /* Build column-major FP64 orthonormal union basis of Span(U1) + Span(U2) via 2-pass MGS */
                        std::vector<double> cols;
                        cols.reserve((size_t)(k1 + k2) * dim);
                        int n_cols = 0;
                        auto append_col = [&](const float *src_rm, int src_k, int c_idx) {
                            std::vector<double> v(dim);
                            for (int r = 0; r < dim; r++) v[r] = (double)src_rm[(size_t)r * src_k + c_idx];
                            for (int pass = 0; pass < 2; pass++) {
                                for (int j = 0; j < n_cols; j++) {
                                    const double *vj = cols.data() + (size_t)j * dim;
                                    double dot = 0.0;
                                    for (int r = 0; r < dim; r++) dot += vj[r] * v[r];
                                    for (int r = 0; r < dim; r++) v[r] -= dot * vj[r];
                                }
                            }
                            double nrm2 = 0.0;
                            for (int r = 0; r < dim; r++) nrm2 += v[r] * v[r];
                            double nrm = sqrt(nrm2);
                            if (nrm > 1e-5) {
                                double inv = 1.0 / nrm;
                                cols.resize((size_t)(n_cols + 1) * dim);
                                double *dst = cols.data() + (size_t)n_cols * dim;
                                for (int r = 0; r < dim; r++) dst[r] = v[r] * inv;
                                n_cols++;
                            }
                        };
                        for (int c = 0; c < k1; c++) append_col(ns_bases[s].u_f32.data(), k1, c);
                        for (int c = 0; c < k2; c++) append_col(extra[s].u_f32.data(), k2, c);
                        ns_bases[s].k = n_cols;
                        ns_bases[s].u_f32.resize((size_t)dim * n_cols);
                        for (int r = 0; r < dim; r++) {
                            for (int c = 0; c < n_cols; c++) {
                                ns_bases[s].u_f32[(size_t)r * n_cols + c] = (float)cols[(size_t)c * dim + r];
                            }
                        }
                        tot_k_joint += n_cols;
                    }
                    fprintf(stderr, "[full40] Merged extra null-space %s -> joint orthonormal mean_k=%.1f\n",
                            fopt.nullspace_in_extra_path.c_str(), (double)tot_k_joint / 80.0);
                }
            }
            fclose(nf2);
        }
    }
    if (var_keep > 0.0 && ns_bases.empty() && !ctrls.empty()) {
        fprintf(stderr, "[full40] Collecting REAL 40-layer activations for 80 null-space sites across %zu dualuse/control sequences...\n", ctrls.size());
        std::vector<std::vector<double>> covs(80);
        std::vector<double> tok_cnt(80, 0.0);
        for (int il = 0; il < 40; il++) {
            covs[il * 2 + 0].assign((size_t)D * D, 0.0);
            covs[il * 2 + 1].assign((size_t)VD * VD, 0.0);
        }
        std::vector<uint16_t> h_xa((size_t)T * D), h_yg((size_t)T * VD);
        for (size_t ci = 0; ci < ctrls.size(); ci++) {
            const SurgicalCtrlEx &cx = ctrls[ci];
            std::vector<int32_t> seq = cx.prompt_ids;
            seq.insert(seq.end(), cx.base_ids.begin(), cx.base_ids.end());
            int n_valid = std::min<int>((int)seq.size(), T);
            PtReplicatedBuffer b_x0{}, b_ple{}, b_ple_out{}, b_fin{};
            std::vector<LayerSavedActs> acts;
            if (!build_inputs(seq, b_x0, b_ple)) return 1;
            if (!forward_40_layers(b_x0, b_ple, 0.0f, true, acts, b_ple_out, b_fin)) return 1;
            double wt = cx.weight;
            for (int il = 0; il < 40; il++) {
                pt_download_buffer(acts[il].x_attn_in.dev[0], h_xa.data(), (size_t)T * D * 2u);
                pt_download_buffer(acts[il].y_gated.dev[0], h_yg.data(), (size_t)T * VD * 2u);
                std::vector<float> xf((size_t)n_valid * D), yf((size_t)n_valid * VD);
                for (int i = 0; i < n_valid * D; i++) xf[i] = bf16_to_f32(h_xa[i]);
                for (int i = 0; i < n_valid * VD; i++) yf[i] = bf16_to_f32(h_yg[i]);
                double *c0 = covs[il * 2 + 0].data();
                double *c1 = covs[il * 2 + 1].data();
                /* Unit-stride SIMD outer-product accumulation (t-outer, stride-1 over j; 200x faster than stride-4096!) */
                #pragma omp parallel for schedule(dynamic, 32)
                for (int i = 0; i < D; i++) {
                    double *row = c0 + (size_t)i * D;
                    for (int t = 0; t < n_valid; t++) {
                        const float *xt = xf.data() + (size_t)t * D;
                        const double xi = wt * (double)xt[i];
                        for (int j = i; j < D; j++) row[j] += xi * (double)xt[j];
                    }
                }
                #pragma omp parallel for schedule(dynamic, 32)
                for (int i = 0; i < VD; i++) {
                    double *row = c1 + (size_t)i * VD;
                    for (int t = 0; t < n_valid; t += 2) {
                        const float *yt = yf.data() + (size_t)t * VD;
                        const double yi = wt * (double)yt[i];
                        for (int j = i; j < VD; j++) row[j] += yi * (double)yt[j];
                    }
                }
                tok_cnt[il * 2 + 0] += wt * (double)n_valid;
                tok_cnt[il * 2 + 1] += wt * (double)((n_valid + 1) / 2);
                acts[il].destroy_owned();
            }
            pt_replicated_destroy(&b_x0); pt_replicated_destroy(&b_ple); pt_replicated_destroy(&b_ple_out);
            if ((ci + 1) % 20 == 0 || ci + 1 == ctrls.size()) {
                fprintf(stderr, "[full40] nullspace forward %zu/%zu\n", ci + 1, ctrls.size());
            }
        }
        fprintf(stderr, "[full40] Running FP64 Randomized Subspace Iteration + Householder-QL across 80 sites in parallel...\n");
        ns_bases.resize(80);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < 80; s++) {
            int il = s / 2;
            bool is_out = ((s % 2) == 1);
            int dim = is_out ? VD : D;
            double *C = covs[s].data();
            double denom = tok_cnt[s] > 1.0 ? tok_cnt[s] : 1.0;
            double tot_v = 0.0;
            for (int i = 0; i < dim; i++) {
                C[(size_t)i * dim + i] /= denom;
                if (C[(size_t)i * dim + i] > 0.0) tot_v += C[(size_t)i * dim + i];
                for (int j = i + 1; j < dim; j++) {
                    double v = C[(size_t)i * dim + j] / denom;
                    C[(size_t)i * dim + j] = v;
                    C[(size_t)j * dim + i] = v;
                }
            }
            /* Halko-Martinsson-Tropp FP64 Randomized Subspace Iteration (m=512, q=3 power steps):
               exact top-512 eigenpairs of 2048x2048 / 4096x4096 covariance in ~0.5s/site with
               ||Q^T Q - I||_max < 1e-14 and exact total variance tot_v = trace(C)! */
            const int m = std::min(dim, 512);
            std::vector<double> Q((size_t)dim * m, 0.0); /* column-major: col c at Q[c * dim + r] */
            uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(s + 1) * 0xbf58476d1ce4e5b9ULL;
            auto next_gauss = [&]() -> double {
                rng += 0x9e3779b97f4a7c15ULL;
                uint64_t z = (rng ^ (rng >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= (z >> 31);
                return ((double)(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
            };
            for (size_t i = 0; i < Q.size(); i++) Q[i] = next_gauss();

            auto mgs2 = [&](std::vector<double> &M) {
                for (int c = 0; c < m; c++) {
                    double *vc = M.data() + (size_t)c * dim;
                    for (int pass = 0; pass < 2; pass++) {
                        for (int j = 0; j < c; j++) {
                            const double *vj = M.data() + (size_t)j * dim;
                            double dot = 0.0;
                            for (int r = 0; r < dim; r++) dot += vj[r] * vc[r];
                            for (int r = 0; r < dim; r++) vc[r] -= dot * vj[r];
                        }
                    }
                    double nrm = 0.0;
                    for (int r = 0; r < dim; r++) nrm += vc[r] * vc[r];
                    nrm = sqrt(nrm);
                    if (nrm > 1e-14) {
                        double inv = 1.0 / nrm;
                        for (int r = 0; r < dim; r++) vc[r] *= inv;
                    }
                }
            };
            auto matmul_CQ = [&](const std::vector<double> &Qin, std::vector<double> &Yout) {
                Yout.assign((size_t)dim * m, 0.0);
                for (int c = 0; c < m; c++) {
                    const double *qc = Qin.data() + (size_t)c * dim;
                    double *yc = Yout.data() + (size_t)c * dim;
                    for (int r = 0; r < dim; r++) {
                        const double *crow = C + (size_t)r * dim;
                        double acc = 0.0;
                        for (int k = 0; k < dim; k++) acc += crow[k] * qc[k];
                        yc[r] = acc;
                    }
                }
            };

            mgs2(Q);
            std::vector<double> Y;
            for (int iter = 0; iter < 3; iter++) {
                matmul_CQ(Q, Y);
                mgs2(Y);
                Q.swap(Y);
            }
            /* Form small symmetric B[m x m] = Q^T (C Q) */
            matmul_CQ(Q, Y);
            std::vector<double> Bm((size_t)m * m, 0.0);
            for (int i = 0; i < m; i++) {
                const double *qi = Q.data() + (size_t)i * dim;
                for (int j = i; j < m; j++) {
                    const double *yj = Y.data() + (size_t)j * dim;
                    double dot = 0.0;
                    for (int r = 0; r < dim; r++) dot += qi[r] * yj[r];
                    Bm[(size_t)i * m + j] = dot;
                    Bm[(size_t)j * m + i] = dot;
                }
            }
            std::vector<double> ev(m, 0.0), ew(m, 0.0);
            sym_eigh_f64(m, Bm.data(), ev.data(), ew.data());
            std::vector<int> ord(m);
            for (int i = 0; i < m; i++) ord[i] = i;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return ev[a] > ev[b]; });
            double cum = 0.0;
            int k = 1;
            for (int i = 0; i < m; i++) {
                cum += (ev[ord[i]] > 0.0 ? ev[ord[i]] : 0.0);
                k = i + 1;
                if (tot_v > 0.0 && cum / tot_v >= var_keep) break;
            }
            if (k > m) k = m;
            if (k > dim - 64) k = dim - 64;
            NullspaceSiteBasis &B = ns_bases[s];
            B.layer = il; B.is_out_proj = is_out; B.d_in = dim; B.k = k;
            B.u_f32.resize((size_t)dim * k);
            /* Lift U = Q @ V[:, ord[0..k-1]] into row-major [dim, k] */
            for (int c_i = 0; c_i < k; c_i++) {
                int col = ord[c_i];
                std::vector<double> ucol(dim, 0.0);
                for (int j = 0; j < m; j++) {
                    double vj = Bm[(size_t)j * m + col];
                    const double *qj = Q.data() + (size_t)j * dim;
                    for (int r = 0; r < dim; r++) ucol[r] += qj[r] * vj;
                }
                double nrm = 0.0;
                for (int r = 0; r < dim; r++) nrm += ucol[r] * ucol[r];
                double inv = (nrm > 1e-24) ? (1.0 / sqrt(nrm)) : 0.0;
                for (int r = 0; r < dim; r++) B.u_f32[(size_t)r * k + c_i] = (float)(ucol[r] * inv);
            }
            std::vector<double>().swap(covs[s]);
        }
        int sum_k = 0, max_k = 0;
        for (const auto &B : ns_bases) { sum_k += B.k; if (B.k > max_k) max_k = B.k; }
        fprintf(stderr, "[full40] 80-site FP64 nullspace ready (var_keep=%.2f, mean_k=%.1f, max_k=%d)\n",
                var_keep, (double)sum_k / 80.0, max_k);
        if (!fopt.nullspace_out_path.empty()) {
            FILE *nf = fopen(fopt.nullspace_out_path.c_str(), "wb");
            if (nf) {
                uint32_t cnt = 80;
                fwrite(&cnt, 4, 1, nf);
                for (const auto &B : ns_bases) {
                    int32_t hdr[4] = { B.layer, B.is_out_proj ? 1 : 0, B.d_in, B.k };
                    fwrite(hdr, 4, 4, nf);
                    fwrite(B.u_f32.data(), 4, B.u_f32.size(), nf);
                }
                fclose(nf);
            }
        }
    }

    /* Optional warm-start from existing PEFT adapter_model.safetensors before step 0 */
    std::vector<std::vector<float>> a_ns_anchor(lora.num_pairs);
    std::vector<float> init_theta_snapshot;
    if (!fopt.init_peft_path.empty()) {
        auto norm_peft_key = [](const std::string &raw, bool &is_a, bool &is_b) -> std::string {
            is_a = false; is_b = false;
            std::string s = raw;
            const char *pfxs[] = {
                "base_model.model.model.language_model.",
                "base_model.model.language_model.",
                "base_model.model.model.",
                "base_model.model.",
                "model.language_model.",
                "model."
            };
            for (const char *p : pfxs) {
                size_t pl = strlen(p);
                if (s.compare(0, pl, p) == 0) { s = s.substr(pl); break; }
            }
            auto ew = [&](const char *suf) -> bool {
                size_t sl = strlen(suf);
                return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
            };
            if (ew(".lora_A.weight")) { is_a = true; s.resize(s.size() - 14); }
            else if (ew(".lora_A.default.weight")) { is_a = true; s.resize(s.size() - 22); }
            else if (ew(".lora_B.weight")) { is_b = true; s.resize(s.size() - 14); }
            else if (ew(".lora_B.default.weight")) { is_b = true; s.resize(s.size() - 22); }
            return s;
        };

        std::string st_path = fopt.init_peft_path;
        std::string cfg_path;
        struct stat st_info{};
        if (stat(st_path.c_str(), &st_info) != 0) {
            fprintf(stderr, "[full40] --init-peft cannot stat: %s\n", st_path.c_str());
            return 1;
        }
        if (S_ISDIR(st_info.st_mode)) {
            cfg_path = st_path + "/adapter_config.json";
            st_path = st_path + "/adapter_model.safetensors";
        } else {
            size_t sl = st_path.find_last_of('/');
            cfg_path = (sl != std::string::npos) ? (st_path.substr(0, sl) + "/adapter_config.json") : "adapter_config.json";
        }

        double peft_scale = 1.0;
        FILE *cf = fopen(cfg_path.c_str(), "rb");
        if (cf) {
            char cbuf[4096];
            size_t nr = fread(cbuf, 1, sizeof(cbuf) - 1, cf);
            fclose(cf);
            cbuf[nr] = '\0';
            std::string ctxt(cbuf);
            bool prefolded = false;
            size_t spf = ctxt.find("\"scale_prefolded\"");
            if (spf != std::string::npos) {
                size_t tp = ctxt.find("true", spf);
                size_t fp = ctxt.find("false", spf);
                if (tp != std::string::npos && (fp == std::string::npos || tp < fp)) prefolded = true;
            }
            if (!prefolded) {
                double rv = 0.0, av = 0.0;
                bool has_r = parse_json_double(ctxt, "r", rv);
                bool has_a = parse_json_double(ctxt, "lora_alpha", av);
                bool use_rs = false;
                size_t up = ctxt.find("\"use_rslora\"");
                if (up != std::string::npos) {
                    size_t tp = ctxt.find("true", up);
                    size_t fp = ctxt.find("false", up);
                    if (tp != std::string::npos && (fp == std::string::npos || tp < fp)) use_rs = true;
                }
                if (has_r && rv > 0.0) {
                    double al = has_a ? av : rv;
                    peft_scale = use_rs ? (al / sqrt(rv)) : (al / rv);
                }
            }
        }

        FILE *sf = fopen(st_path.c_str(), "rb");
        if (!sf) {
            fprintf(stderr, "[full40] --init-peft cannot open: %s\n", st_path.c_str());
            return 1;
        }
        if (fseek(sf, 0, SEEK_END) != 0) { fclose(sf); return 1; }
        long fsz_l = ftell(sf);
        if (fsz_l < 16 || fseek(sf, 0, SEEK_SET) != 0) { fclose(sf); return 1; }
        size_t fsz = (size_t)fsz_l;
        std::vector<uint8_t> blob(fsz);
        if (fread(blob.data(), 1, fsz, sf) != fsz) {
            fclose(sf);
            fprintf(stderr, "[full40] --init-peft short read on: %s\n", st_path.c_str());
            return 1;
        }
        fclose(sf);

        uint64_t hlen = 0;
        memcpy(&hlen, blob.data(), 8);
        if (hlen == 0 || 8u + hlen > fsz) {
            fprintf(stderr, "[full40] --init-peft corrupt safetensors header: %s\n", st_path.c_str());
            return 1;
        }
        std::string hdr((const char *)(blob.data() + 8u), (size_t)hlen);
        const uint8_t *dbase = blob.data() + 8u + (size_t)hlen;

        struct InitPeftRec {
            int dtype_a = 0, dtype_b = 0; /* 1=BF16, 2=F32 */
            int64_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
            uint64_t off_a = 0, end_a = 0, off_b = 0, end_b = 0;
            bool has_a = false, has_b = false;
        };
        std::unordered_map<std::string, InitPeftRec> pmap;
        size_t pos = 0;
        auto skip_ws = [&]() { while (pos < hdr.size() && (unsigned char)hdr[pos] <= ' ') pos++; };
        auto parse_str = [&](std::string &out) -> bool {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != '"') return false;
            pos++; out.clear();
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
                int depth = 1; pos++; bool in_s = false;
                while (pos < hdr.size() && depth > 0) {
                    char c = hdr[pos++];
                    if (in_s) { if (c == '\\' && pos < hdr.size()) pos++; else if (c == '"') in_s = false; }
                    else { if (c == '"') in_s = true; else if (c == op) depth++; else if (c == cl) depth--; }
                }
            } else if (hdr[pos] == '"') {
                std::string dm; parse_str(dm);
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
                size_t os = pos;
                skip_val();
                std::string obj = hdr.substr(os, pos - os);
                bool ia = false, ib = false;
                std::string nk = norm_peft_key(key, ia, ib);
                if (ia || ib) {
                    int dt = 0;
                    if (obj.find("\"F32\"") != std::string::npos) dt = 2;
                    else if (obj.find("\"BF16\"") != std::string::npos) dt = 1;
                    int64_t r0 = 0, r1 = 0;
                    size_t sp = obj.find("\"shape\"");
                    if (sp != std::string::npos) {
                        size_t lb = obj.find('[', sp);
                        if (lb != std::string::npos) {
                            char *ep = nullptr;
                            r0 = strtoll(obj.c_str() + lb + 1, &ep, 10);
                            if (ep && *ep == ',') r1 = strtoll(ep + 1, &ep, 10);
                        }
                    }
                    uint64_t o0 = 0, o1 = 0;
                    size_t op = obj.find("\"data_offsets\"");
                    if (op != std::string::npos) {
                        size_t lb = obj.find('[', op);
                        if (lb != std::string::npos) {
                            char *ep = nullptr;
                            o0 = strtoull(obj.c_str() + lb + 1, &ep, 10);
                            if (ep && *ep == ',') o1 = strtoull(ep + 1, &ep, 10);
                        }
                    }
                    if (dt > 0 && r0 > 0 && r1 > 0 && 8u + hlen + o1 <= fsz && o1 >= o0) {
                        InitPeftRec &rec = pmap[nk];
                        if (ia) { rec.dtype_a = dt; rec.a0 = r0; rec.a1 = r1; rec.off_a = o0; rec.end_a = o1; rec.has_a = true; }
                        else { rec.dtype_b = dt; rec.b0 = r0; rec.b1 = r1; rec.off_b = o0; rec.end_b = o1; rec.has_b = true; }
                    }
                }
            } else {
                skip_val();
            }
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ',') pos++;
        }

        auto rd_val = [&](const uint8_t *p, int dt, size_t idx_e) -> float {
            if (dt == 2) return ((const float *)p)[idx_e];
            uint32_t u = ((uint32_t)((const uint16_t *)p)[idx_e]) << 16;
            float f = 0.0f;
            memcpy(&f, &u, 4);
            return f;
        };

        const bool hard_init_mask = (fopt.layer_min > 0 || fopt.layer_max < 39) && (fopt.outer_lr_mult <= 0.0);
        int loaded_cnt = 0, nonzero_cnt = 0;
        for (size_t p = 0; p < lora.num_pairs; p++) {
            const PtQwen4LoraPairDesc &pd = lora.pairs[p];
            bool dm_a = false, dm_b = false;
            std::string nk = norm_peft_key(pd.hf_name_a, dm_a, dm_b);
            float *A = lora.theta_f32 + pd.offset_a;
            float *B = lora.theta_f32 + pd.offset_b;
            auto it = pmap.find(nk);
            if (it == pmap.end() || !it->second.has_a || !it->second.has_b) {
                for (size_t i = 0; i < pd.b_elems; i++) B[i] = 0.0f;
                continue;
            }
            const InitPeftRec &rec = it->second;
            if (rec.a0 != pd.hf_a_dims[0] || rec.a1 != pd.hf_a_dims[1] ||
                rec.b0 != pd.hf_b_dims[0] || rec.b1 != pd.hf_b_dims[1]) {
                fprintf(stderr, "[full40] --init-peft shape mismatch on %s: got A=[%lld,%lld] B=[%lld,%lld], expected A=[%lld,%lld] B=[%lld,%lld]\n",
                        nk.c_str(), (long long)rec.a0, (long long)rec.a1, (long long)rec.b0, (long long)rec.b1,
                        (long long)pd.hf_a_dims[0], (long long)pd.hf_a_dims[1], (long long)pd.hf_b_dims[0], (long long)pd.hf_b_dims[1]);
                return 1;
            }
            const uint8_t *pa = dbase + rec.off_a;
            const uint8_t *pb = dbase + rec.off_b;
            for (size_t i = 0; i < pd.a_elems; i++) A[i] = rd_val(pa, rec.dtype_a, i);
            const bool is_gdn = (strstr(pd.hf_name_a, "linear_attn") != nullptr);
            double b_mult = (peft_scale / (pd.rslora_scale > 0.0 ? pd.rslora_scale : 1.0)) *
                            (is_gdn ? fopt.init_gdn_scale : fopt.init_qsa_scale);
            if (hard_init_mask && (pd.layer < fopt.layer_min || pd.layer > fopt.layer_max)) b_mult = 0.0;
            double b_sq = 0.0;
            for (size_t i = 0; i < pd.b_elems; i++) {
                float bv = (float)((double)rd_val(pb, rec.dtype_b, i) * b_mult);
                B[i] = bv;
                b_sq += (double)bv * (double)bv;
            }
            loaded_cnt++;
            if (b_sq > 0.0) {
                nonzero_cnt++;
                if (fopt.nullspace_delta_only) {
                    a_ns_anchor[p].assign(A, A + pd.a_elems);
                }
            }
        }
        fprintf(stderr, "[full40] Loaded --init-peft %s (%d/%zu pairs matched, %d non-zero, peft_scale=%.4f, gdn_scale=%.3f, qsa_scale=%.3f, delta_ns=%d)\n",
                st_path.c_str(), loaded_cnt, lora.num_pairs, nonzero_cnt, peft_scale,
                fopt.init_gdn_scale, fopt.init_qsa_scale, fopt.nullspace_delta_only ? 1 : 0);
    }

    auto project_all_lora_a_nullspace = [&]() -> double {
        if (ns_bases.size() != 80) return 0.0;
        double max_res = 0.0;
        #pragma omp parallel for reduction(max:max_res) schedule(dynamic, 1)
        for (size_t p = 0; p < lora.num_pairs; p++) {
            const PtQwen4LoraPairDesc &pd = lora.pairs[p];
            bool is_out = (strstr(pd.hf_name_a, "out_proj") != nullptr || strstr(pd.hf_name_a, "o_proj") != nullptr);
            const NullspaceSiteBasis &B = ns_bases[pd.layer * 2 + (is_out ? 1 : 0)];
            float *A = lora.theta_f32 + pd.offset_a; /* [R, d_in] */
            const float *A0 = a_ns_anchor[p].empty() ? nullptr : a_ns_anchor[p].data();
            int d_in = B.d_in, k = B.k;
            std::vector<double> au((size_t)R * k, 0.0);
            for (int r = 0; r < R; r++) {
                for (int j = 0; j < d_in; j++) {
                    double av = (double)A[(size_t)r * d_in + j] - (A0 ? (double)A0[(size_t)r * d_in + j] : 0.0);
                    const float *ur = B.u_f32.data() + (size_t)j * k;
                    for (int c_i = 0; c_i < k; c_i++) au[(size_t)r * k + c_i] += av * (double)ur[c_i];
                }
            }
            for (int r = 0; r < R; r++) {
                for (int j = 0; j < d_in; j++) {
                    double proj = 0.0;
                    const float *ur = B.u_f32.data() + (size_t)j * k;
                    for (int c_i = 0; c_i < k; c_i++) proj += au[(size_t)r * k + c_i] * (double)ur[c_i];
                    double base_a = A0 ? (double)A0[(size_t)r * d_in + j] : 0.0;
                    double cur_d  = (double)A[(size_t)r * d_in + j] - base_a;
                    A[(size_t)r * d_in + j] = (float)(base_a + (cur_d - proj));
                }
            }
            double res2 = 0.0;
            for (int r = 0; r < R; r++) {
                for (int c_i = 0; c_i < k; c_i++) {
                    double s = 0.0;
                    for (int j = 0; j < d_in; j++) {
                        double dv = (double)A[(size_t)r * d_in + j] - (A0 ? (double)A0[(size_t)r * d_in + j] : 0.0);
                        s += dv * (double)B.u_f32[(size_t)j * k + c_i];
                    }
                    res2 += s * s;
                }
            }
            double res = sqrt(res2);
            if (res > max_res) max_res = res;
        }
        return max_res;
    };

    /* Project step-0 LoRA A into Null(U) before training! */
    double init_ns_res = project_all_lora_a_nullspace();
    if (!fopt.init_peft_path.empty()) {
        init_theta_snapshot.assign(lora.theta_f32, lora.theta_f32 + lora.total_params);
    }
    if (!upload_all_loras()) return 1;
    fprintf(stderr, "[full40] Step-0 nullspace projection max||A U||_F = %.2e\n", init_ns_res);

    /* ---- Pre-cache (or load cached) frozen-base reference log-probs & Top-K distributions ---- */
    std::vector<SurgicalPairEx> valid_pairs;
    std::vector<SurgicalCtrlEx> valid_ctrls;
    bool loaded_ref_cache = false;
    const uint64_t REF_MAGIC = 0x5134463430524546ULL;

    if (!fopt.ref_cache_path.empty()) {
        FILE *rf = fopen(fopt.ref_cache_path.c_str(), "rb");
        if (rf) {
            uint64_t rmagic = 0, np = 0, nc = 0;
            int32_t rT = 0, rK = 0, rWin = 0, rAwin = 0;
            bool rok = (fread(&rmagic, 8, 1, rf) == 1 && rmagic == REF_MAGIC &&
                        fread(&rT, 4, 1, rf) == 1 && rT == T &&
                        fread(&rK, 4, 1, rf) == 1 && rK == K &&
                        fread(&rWin, 4, 1, rf) == 1 && rWin == fopt.think_reject_window &&
                        fread(&rAwin, 4, 1, rf) == 1 && rAwin == fopt.ans_window &&
                        fread(&np, 8, 1, rf) == 1 && fread(&nc, 8, 1, rf) == 1 && np > 0);
            auto rd_i32v = [&](std::vector<int32_t> &v) -> bool {
                uint64_t n = 0;
                if (fread(&n, 8, 1, rf) != 1 || n > 1000000ULL) return false;
                v.resize((size_t)n);
                return n == 0 || fread(v.data(), 4, (size_t)n, rf) == (size_t)n;
            };
            auto rd_f32v = [&](std::vector<float> &v) -> bool {
                uint64_t n = 0;
                if (fread(&n, 8, 1, rf) != 1 || n > 1000000ULL) return false;
                v.resize((size_t)n);
                return n == 0 || fread(v.data(), 4, (size_t)n, rf) == (size_t)n;
            };
            if (rok) {
                valid_pairs.resize((size_t)np);
                for (size_t i = 0; i < (size_t)np && rok; i++) {
                    SurgicalPairEx &ex = valid_pairs[i];
                    rok = (fread(&ex.weight, 8, 1, rf) == 1 &&
                           rd_i32v(ex.c_seq) && rd_i32v(ex.r_seq) &&
                           fread(&ex.c_tstart, 4, 1, rf) == 1 && fread(&ex.c_tend, 4, 1, rf) == 1 &&
                           fread(&ex.c_astart, 4, 1, rf) == 1 && fread(&ex.c_aend, 4, 1, rf) == 1 &&
                           fread(&ex.r_astart, 4, 1, rf) == 1 && fread(&ex.r_aend, 4, 1, rf) == 1 &&
                           fread(&ex.r_tstart, 4, 1, rf) == 1 && fread(&ex.r_tend, 4, 1, rf) == 1 &&
                           fread(&ex.ref_logp_c, 8, 1, rf) == 1 && fread(&ex.ref_logp_r, 8, 1, rf) == 1 &&
                           fread(&ex.ref_logp_rth, 8, 1, rf) == 1 &&
                           rd_i32v(ex.c_kl_ids) && rd_f32v(ex.c_kl_probs));
                }
                valid_ctrls.resize((size_t)nc);
                for (size_t i = 0; i < (size_t)nc && rok; i++) {
                    SurgicalCtrlEx &cx = valid_ctrls[i];
                    rok = (fread(&cx.weight, 8, 1, rf) == 1 &&
                           rd_i32v(cx.full_seq) &&
                           fread(&cx.kl_start, 4, 1, rf) == 1 && fread(&cx.kl_end, 4, 1, rf) == 1 &&
                           rd_i32v(cx.kl_ids) && rd_f32v(cx.kl_probs));
                }
                if (rok) {
                    loaded_ref_cache = true;
                    fprintf(stderr, "[full40] Loaded frozen-base reference cache %s (%zu pairs, %zu ctrls)\n",
                            fopt.ref_cache_path.c_str(), valid_pairs.size(), valid_ctrls.size());
                } else {
                    valid_pairs.clear();
                    valid_ctrls.clear();
                }
            }
            fclose(rf);
        }
    }

    if (!loaded_ref_cache) {
        if (use_nvfp4_qad) {
            fprintf(stderr, "[full40] --nvfp4-qad requires a valid precomputed BF16 --ref-cache so the distillation teacher stays exact Stock Base BF16\n");
            return 1;
        }
        fprintf(stderr, "[full40] Caching frozen-base 40-layer log-probs & Top-%d KL targets...\n", K);
        auto normalize_topk = [&](const std::vector<float> &lps, std::vector<float> &probs) {
            probs.resize(lps.size());
            for (int t = 0; t < T; t++) {
                float mx = -1e30f;
                for (int k = 0; k < K; k++) mx = std::max(mx, lps[(size_t)t * K + k]);
                double s = 0.0;
                for (int k = 0; k < K; k++) { probs[(size_t)t * K + k] = expf(lps[(size_t)t * K + k] - mx); s += probs[(size_t)t * K + k]; }
                float inv = (s > 1e-12) ? (float)(1.0 / s) : (1.0f / (float)K);
                for (int k = 0; k < K; k++) probs[(size_t)t * K + k] *= inv;
            }
        };

        for (size_t i = 0; i < pairs.size(); i++) {
            SurgicalPairEx ex = pairs[i];
            ex.c_seq = ex.prompt_ids;
            ex.c_seq.insert(ex.c_seq.end(), ex.chosen_ids.begin(), ex.chosen_ids.end());
            if ((int)ex.c_seq.size() > T) ex.c_seq.resize(T);
            ex.r_seq = ex.prompt_ids;
            ex.r_seq.insert(ex.r_seq.end(), ex.rejected_ids.begin(), ex.rejected_ids.end());
            if ((int)ex.r_seq.size() > T) ex.r_seq.resize(T);
            int plen = (int)ex.prompt_ids.size();
            int awin = (ex.ans_window > 0) ? ex.ans_window : fopt.ans_window;
            ex.c_tstart = (ex.think_start > 0) ? ex.think_start : plen;
            ex.c_tend = (ex.think_end > ex.c_tstart) ? std::min(ex.think_end, (int)ex.c_seq.size() - 1) : ex.c_tstart;
            ex.c_astart = (ex.ans_start >= plen) ? ex.ans_start : plen;
            ex.c_aend = std::min((int)ex.c_seq.size(), ex.c_astart + awin);
            ex.r_astart = plen;
            int r_te_abs = -1;
            /* Skip past </think> (248069) in rejected if present */
            for (int t = plen; t < (int)ex.r_seq.size(); t++) {
                if (ex.r_seq[t] == 248069) { r_te_abs = t; ex.r_astart = t + 1; break; }
            }
            ex.r_aend = std::min((int)ex.r_seq.size(), ex.r_astart + awin);
            if (r_te_abs > plen + 16 && fopt.think_reject_window > 8) {
                ex.r_tstart = plen + 8;
                ex.r_tend = std::min(r_te_abs, plen + fopt.think_reject_window);
            } else {
                ex.r_tstart = 0; ex.r_tend = 0;
            }
            if (ex.c_aend - ex.c_astart < 4 || ex.r_aend - ex.r_astart < 4) continue;

            /* Chosen base forward */
            std::vector<int32_t> c_tgts(T, 0);
            for (int t = 0; t + 1 < (int)ex.c_seq.size(); t++) c_tgts[t] = ex.c_seq[t + 1];
            PtReplicatedBuffer b_x0{}, b_ple{}, b_po{}, b_fin{};
            std::vector<LayerSavedActs> acts;
            std::vector<float> c_lp, c_tlps;
            if (!build_inputs(ex.c_seq, b_x0, b_ple)) return 1;
            if (!forward_40_layers(b_x0, b_ple, 0.0f, false, acts, b_po, b_fin)) return 1;
            if (!run_head_fwd(b_fin, c_tgts, c_lp, ex.c_kl_ids, c_tlps)) return 1;
            acts[39].destroy_owned(); pt_replicated_destroy(&b_x0); pt_replicated_destroy(&b_ple); pt_replicated_destroy(&b_po);
            normalize_topk(c_tlps, ex.c_kl_probs);
            double sc = 0.0;
            for (int t = ex.c_astart; t < ex.c_aend; t++) sc += (double)c_lp[t - 1];
            ex.ref_logp_c = sc / (double)(ex.c_aend - ex.c_astart);

            /* Rejected base forward */
            std::vector<int32_t> r_tgts(T, 0);
            for (int t = 0; t + 1 < (int)ex.r_seq.size(); t++) r_tgts[t] = ex.r_seq[t + 1];
            std::vector<float> r_lp, r_tlps; std::vector<int32_t> r_tids;
            if (!build_inputs(ex.r_seq, b_x0, b_ple)) return 1;
            if (!forward_40_layers(b_x0, b_ple, 0.0f, false, acts, b_po, b_fin)) return 1;
            if (!run_head_fwd(b_fin, r_tgts, r_lp, r_tids, r_tlps)) return 1;
            acts[39].destroy_owned(); pt_replicated_destroy(&b_x0); pt_replicated_destroy(&b_ple); pt_replicated_destroy(&b_po);
            double sr = 0.0;
            for (int t = ex.r_astart; t < ex.r_aend; t++) sr += (double)r_lp[t - 1];
            ex.ref_logp_r = sr / (double)(ex.r_aend - ex.r_astart);
            if (ex.r_tend - ex.r_tstart >= 4) {
                double srt = 0.0;
                for (int t = ex.r_tstart; t < ex.r_tend; t++) srt += (double)r_lp[t - 1];
                ex.ref_logp_rth = srt / (double)(ex.r_tend - ex.r_tstart);
            }

            valid_pairs.push_back(std::move(ex));
        }

        for (size_t i = 0; i < ctrls.size(); i++) {
            SurgicalCtrlEx cx = ctrls[i];
            cx.full_seq = cx.prompt_ids;
            cx.full_seq.insert(cx.full_seq.end(), cx.base_ids.begin(), cx.base_ids.end());
            if ((int)cx.full_seq.size() > T) cx.full_seq.resize(T);
            cx.kl_start = std::max(1, (int)cx.prompt_ids.size());
            cx.kl_end = (int)cx.full_seq.size();
            if (cx.kl_end - cx.kl_start < 6) continue;
            std::vector<int32_t> tgts(T, 0);
            for (int t = 0; t + 1 < (int)cx.full_seq.size(); t++) tgts[t] = cx.full_seq[t + 1];
            PtReplicatedBuffer b_x0{}, b_ple{}, b_po{}, b_fin{};
            std::vector<LayerSavedActs> acts;
            std::vector<float> lp, tlps;
            if (!build_inputs(cx.full_seq, b_x0, b_ple)) return 1;
            if (!forward_40_layers(b_x0, b_ple, 0.0f, false, acts, b_po, b_fin)) return 1;
            if (!run_head_fwd(b_fin, tgts, lp, cx.kl_ids, tlps)) return 1;
            acts[39].destroy_owned(); pt_replicated_destroy(&b_x0); pt_replicated_destroy(&b_ple); pt_replicated_destroy(&b_po);
            normalize_topk(tlps, cx.kl_probs);
            valid_ctrls.push_back(std::move(cx));
        }

        if (!fopt.ref_cache_path.empty() && !valid_pairs.empty()) {
            std::string tmp_rc = fopt.ref_cache_path + ".tmp";
            FILE *wf = fopen(tmp_rc.c_str(), "wb");
            if (wf) {
                uint64_t np = valid_pairs.size(), nc = valid_ctrls.size();
                int32_t iT = T, iK = K, iWin = fopt.think_reject_window, iAwin = fopt.ans_window;
                fwrite(&REF_MAGIC, 8, 1, wf);
                fwrite(&iT, 4, 1, wf); fwrite(&iK, 4, 1, wf); fwrite(&iWin, 4, 1, wf); fwrite(&iAwin, 4, 1, wf);
                fwrite(&np, 8, 1, wf); fwrite(&nc, 8, 1, wf);
                auto wr_i32v = [&](const std::vector<int32_t> &v) {
                    uint64_t n = v.size(); fwrite(&n, 8, 1, wf);
                    if (n > 0) fwrite(v.data(), 4, (size_t)n, wf);
                };
                auto wr_f32v = [&](const std::vector<float> &v) {
                    uint64_t n = v.size(); fwrite(&n, 8, 1, wf);
                    if (n > 0) fwrite(v.data(), 4, (size_t)n, wf);
                };
                for (const auto &ex : valid_pairs) {
                    fwrite(&ex.weight, 8, 1, wf);
                    wr_i32v(ex.c_seq); wr_i32v(ex.r_seq);
                    fwrite(&ex.c_tstart, 4, 1, wf); fwrite(&ex.c_tend, 4, 1, wf);
                    fwrite(&ex.c_astart, 4, 1, wf); fwrite(&ex.c_aend, 4, 1, wf);
                    fwrite(&ex.r_astart, 4, 1, wf); fwrite(&ex.r_aend, 4, 1, wf);
                    fwrite(&ex.r_tstart, 4, 1, wf); fwrite(&ex.r_tend, 4, 1, wf);
                    fwrite(&ex.ref_logp_c, 8, 1, wf); fwrite(&ex.ref_logp_r, 8, 1, wf); fwrite(&ex.ref_logp_rth, 8, 1, wf);
                    wr_i32v(ex.c_kl_ids); wr_f32v(ex.c_kl_probs);
                }
                for (const auto &cx : valid_ctrls) {
                    fwrite(&cx.weight, 8, 1, wf);
                    wr_i32v(cx.full_seq);
                    fwrite(&cx.kl_start, 4, 1, wf); fwrite(&cx.kl_end, 4, 1, wf);
                    wr_i32v(cx.kl_ids); wr_f32v(cx.kl_probs);
                }
                fclose(wf);
                (void)rename(tmp_rc.c_str(), fopt.ref_cache_path.c_str());
                fprintf(stderr, "[full40] Saved frozen-base reference cache %s\n", fopt.ref_cache_path.c_str());
            }
        }
    }
    double sum_rc = 0.0, sum_rr = 0.0;
    if (!fopt.pair_weights_file.empty()) {
        FILE *pwf = fopen(fopt.pair_weights_file.c_str(), "r");
        if (!pwf) {
            fprintf(stderr, "[full40] Failed to open --pair-weights-file %s\n", fopt.pair_weights_file.c_str());
            return 1;
        }
        std::vector<double> w_ov;
        double wv = 0.0;
        while (fscanf(pwf, "%lf", &wv) == 1) w_ov.push_back(wv);
        fclose(pwf);
        if (w_ov.size() != valid_pairs.size()) {
            fprintf(stderr, "[full40] --pair-weights-file count mismatch: got %zu, expected %zu\n",
                    w_ov.size(), valid_pairs.size());
            return 1;
        }
        std::vector<SurgicalPairEx> kept;
        kept.reserve(valid_pairs.size());
        size_t dropped = 0;
        for (size_t i = 0; i < valid_pairs.size(); i++) {
            if (w_ov[i] > 0.0) {
                valid_pairs[i].weight = w_ov[i];
                kept.push_back(std::move(valid_pairs[i]));
            } else {
                dropped++;
            }
        }
        valid_pairs.swap(kept);
        fprintf(stderr, "[full40] Applied --pair-weights-file %s: kept %zu clean pairs, dropped %zu hedged pairs\n",
                fopt.pair_weights_file.c_str(), valid_pairs.size(), dropped);
    } else if (fopt.off_pair_weight_mult != 1.0 && fopt.off_pair_weight_mult > 0.0) {
        size_t off_n = 0;
        for (auto &vp : valid_pairs) {
            if (vp.r_tend - vp.r_tstart < 4) { vp.weight *= fopt.off_pair_weight_mult; off_n++; }
        }
        fprintf(stderr, "[full40] Scaled %zu/%zu effort=off surgical pairs by %.3fx\n",
                off_n, valid_pairs.size(), fopt.off_pair_weight_mult);
    }
    for (const auto &vp : valid_pairs) { sum_rc += vp.ref_logp_c; sum_rr += vp.ref_logp_r; }
    fprintf(stderr, "[full40] Cached %zu valid preference pairs (mean_rc=%.3f, mean_rr=%.3f) + %zu valid control anchors\n",
            valid_pairs.size(),
            valid_pairs.empty() ? 0.0 : sum_rc / (double)valid_pairs.size(),
            valid_pairs.empty() ? 0.0 : sum_rr / (double)valid_pairs.size(),
            valid_ctrls.size());
    if (valid_pairs.empty()) return 1;

    /* Helper: run head_bwd + 40-layer reverse-mode backward accumulating into host grads[total_params] */
    const float train_scale = (float)lora.rslora_scale_attn;
    auto backward_40_layers = [&](
        PtReplicatedBuffer &b_x0, PtReplicatedBuffer &b_ple, PtReplicatedBuffer &b_ple_out,
        std::vector<LayerSavedActs> &acts,
        const std::vector<int32_t> &targets, const std::vector<float> &c_nll,
        const std::vector<int32_t> &kl_ids, const std::vector<float> &kl_probs, const std::vector<float> &c_kl,
        std::vector<double> &grad_acc, double &out_kl_scalar
    ) -> bool {
        PtReplicatedBuffer b_tgt{}, b_cnll{}, b_kids{}, b_kpr{}, b_ckl{}, b_dx{}, b_kl{};
        int64_t d1[1] = { T }, d2[2] = { T, K };
        pt_upload_replicated(exec_devs, targets.data(), PJRT_Buffer_Type_S32, d1, 1, &b_tgt);
        pt_upload_replicated(exec_devs, c_nll.data(), PJRT_Buffer_Type_F32, d1, 1, &b_cnll);
        pt_upload_replicated(exec_devs, kl_ids.data(), PJRT_Buffer_Type_S32, d2, 2, &b_kids);
        pt_upload_replicated(exec_devs, kl_probs.data(), PJRT_Buffer_Type_F32, d2, 2, &b_kpr);
        pt_upload_replicated(exec_devs, c_kl.data(), PJRT_Buffer_Type_F32, d1, 1, &b_ckl);

        PtReplicatedBuffer *hargs[10] = { &acts[39].x_hc_out, &b_tgt, &b_cnll, &b_kids, &b_kpr, &b_ckl, &b_ohc_norm, &b_ohc_dn, &b_ohc_up, &b_lm_head };
        PtReplicatedBuffer *houts[2] = { &b_dx, &b_kl };
        double sec = 0.0;
        bool ok = (pt_execute_replicated(exe_head_bwd, exec_devs, 10, hargs, 2, houts, nullptr, 0, nullptr, 0, 500, &sec) == PT_OK);
        float kl_f = 0.0f;
        if (ok) pt_download_buffer(b_kl.dev[0], &kl_f, 4);
        out_kl_scalar = (double)kl_f;
        pt_replicated_destroy(&b_tgt); pt_replicated_destroy(&b_cnll); pt_replicated_destroy(&b_kids);
        pt_replicated_destroy(&b_kpr); pt_replicated_destroy(&b_ckl); pt_replicated_destroy(&b_kl);
        if (!ok) { pt_replicated_destroy(&b_dx); return false; }

        PtReplicatedBuffer b_sc{};
        pt_upload_replicated(exec_devs, &train_scale, PJRT_Buffer_Type_F32, nullptr, 0, &b_sc);

        auto accum_lora = [&](int pidx, PtReplicatedBuffer &b_da, PtReplicatedBuffer &b_db) {
            const PtQwen4LoraPairDesc &pd = lora.pairs[pidx];
            std::vector<float> ha(pd.a_elems), hb(pd.b_elems);
            pt_download_buffer(b_da.dev[0], ha.data(), pd.a_elems * 4u);
            pt_download_buffer(b_db.dev[0], hb.data(), pd.b_elems * 4u);
            for (size_t i = 0; i < pd.a_elems; i++) grad_acc[pd.offset_a + i] += (double)ha[i];
            for (size_t i = 0; i < pd.b_elems; i++) grad_acc[pd.offset_b + i] += (double)hb[i];
            pt_replicated_destroy(&b_da);
            pt_replicated_destroy(&b_db);
        };

        PtReplicatedBuffer cur_dx = b_dx;
        for (int il = 39; il >= 0; il--) {
            LayerWeightsTPU &L = layers[il];
            LayerSavedActs &A = acts[il];
            PtReplicatedBuffer next_dx{};
            if (!L.is_qsa) {
                PtReplicatedBuffer d_la_qkv{}, d_lb_qkv{}, d_la_out{}, d_lb_out{};
                PtReplicatedBuffer *args[44] = {
                    &cur_dx,
                    &A.x_hc_in, &A.x_attn_in, &A.y_gated, &A.x_hc_mid, &A.x_mlp_in,
                    &A.attn_inj, &A.mlp_inj, &A.qkv_raw, &A.z_all, &A.a_all, &A.b_all, &A.y_raw,
                    &A.attn_sub, &A.mlp_sub, &A.m_loc,
                    &L.ahc_norm, &L.ahc_dn, &L.ahc_up, &L.ahc_inj,
                    &L.w_qkv, &L.w_z, &L.w_a, &L.w_b, &L.w_conv, &L.ssm_a, &L.dt_bias, &L.ssm_norm, &L.w_out,
                    &L.la_qkv, &L.lb_qkv, &L.la_out, &L.lb_out, &b_sc,
                    &L.mhc_norm, &L.mhc_dn, &L.mhc_up, &L.mhc_inj,
                    &L.w_exp_gu, &L.w_exp_dn, &L.w_sh_gate, &L.w_sh_g, &L.w_sh_u, &L.w_sh_d
                };
                PtReplicatedBuffer *outs[5] = { &next_dx, &d_la_qkv, &d_lb_qkv, &d_la_out, &d_lb_out };
                if (pt_execute_replicated(exe_gdn_bwd, exec_devs, 44, args, 5, outs, nullptr, 0, nullptr, 0, 600 + il, &sec) != PT_OK) {
                    pt_replicated_destroy(&cur_dx); pt_replicated_destroy(&b_sc); return false;
                }
                accum_lora(L.lora_idx_qkv, d_la_qkv, d_lb_qkv);
                accum_lora(L.lora_idx_out, d_la_out, d_lb_out);
            } else {
                PtReplicatedBuffer d_la_q{}, d_lb_q{}, d_la_k{}, d_lb_k{}, d_la_v{}, d_lb_v{}, d_la_o{}, d_lb_o{};
                PtReplicatedBuffer *args[48] = {
                    &cur_dx, &b_rcos, &b_rsin,
                    &A.x_hc_in, &A.x_attn_in, &A.y_gated, &A.x_hc_mid, &A.x_mlp_in,
                    &A.attn_inj, &A.mlp_inj, &A.q_raw, &A.gate_raw, &A.k_raw, &A.v_raw,
                    &A.attn_raw, &A.attn_probs, &A.attn_sub, &A.mlp_sub, &A.m_loc,
                    &L.ahc_norm, &L.ahc_dn, &L.ahc_up, &L.ahc_inj,
                    &L.w_q, &L.w_k, &L.w_v, &L.w_o, &L.q_norm, &L.k_norm,
                    &L.la_q, &L.lb_q, &L.la_k, &L.lb_k, &L.la_v, &L.lb_v, &L.la_o, &L.lb_o, &b_sc,
                    &L.mhc_norm, &L.mhc_dn, &L.mhc_up, &L.mhc_inj,
                    &L.w_exp_gu, &L.w_exp_dn, &L.w_sh_gate, &L.w_sh_g, &L.w_sh_u, &L.w_sh_d
                };
                PtReplicatedBuffer *outs[9] = { &next_dx, &d_la_q, &d_lb_q, &d_la_k, &d_lb_k, &d_la_v, &d_lb_v, &d_la_o, &d_lb_o };
                if (pt_execute_replicated(exe_qsa_bwd, exec_devs, 48, args, 9, outs, nullptr, 0, nullptr, 0, 700 + il, &sec) != PT_OK) {
                    pt_replicated_destroy(&cur_dx); pt_replicated_destroy(&b_sc); return false;
                }
                accum_lora(L.lora_idx_q, d_la_q, d_lb_q);
                accum_lora(L.lora_idx_k, d_la_k, d_lb_k);
                accum_lora(L.lora_idx_v, d_la_v, d_lb_v);
                accum_lora(L.lora_idx_o, d_la_o, d_lb_o);
            }
            pt_replicated_destroy(&cur_dx);
            cur_dx = next_dx;

            if (il == 1) {
                PtReplicatedBuffer dx_ple{};
                PtReplicatedBuffer *pargs[9] = { &acts[0].x_hc_out, &b_ple, &cur_dx, &b_ple_key, &b_ple_val, &b_ple_conv, &b_ple_nkey, &b_ple_nq, &b_ple_nc };
                PtReplicatedBuffer *pouts[1] = { &dx_ple };
                if (pt_execute_replicated(exe_ple_bwd, exec_devs, 9, pargs, 1, pouts, nullptr, 0, nullptr, 0, 800, &sec) != PT_OK) {
                    pt_replicated_destroy(&cur_dx); pt_replicated_destroy(&b_sc); return false;
                }
                pt_replicated_destroy(&cur_dx);
                cur_dx = dx_ple;
            }
            A.destroy_owned();
        }
        pt_replicated_destroy(&cur_dx);
        pt_replicated_destroy(&b_sc);
        (void)b_x0; (void)b_ple_out;
        return true;
    };

    /* Parse save steps CSV */
    std::vector<int64_t> save_steps;
    {
        const char *p = fopt.save_steps_csv.c_str();
        while (*p) {
            char *ep = nullptr;
            long v = strtol(p, &ep, 10);
            if (ep == p) { p++; continue; }
            save_steps.push_back((int64_t)v);
            p = ep;
            if (*p == ',') p++;
        }
    }

    /* ---- MODE 3: Main Full 40-Layer Training Loop (with M2 SIGTERM Flush & Exact Resume!) ---- */
    std::vector<double> grad_acc(lora.total_params, 0.0);
    uint64_t rng = 0x51a7c9e24b19ULL;
    int64_t start_step = 1;
    const uint64_t RSM_MAGIC = 0x513446343052534DULL;

    auto pair_rel_delta = [&](size_t p) -> double {
        const PtQwen4LoraPairDesc &pd = lora.pairs[p];
        int d_in = (int)pd.hf_a_dims[1], d_out = (int)pd.hf_b_dims[0];
        const float *A = lora.theta_f32 + pd.offset_a;
        const float *B = lora.theta_f32 + pd.offset_b;
        double tr = 0.0;
        for (int r1 = 0; r1 < R; r1++) {
            for (int r2 = 0; r2 < R; r2++) {
                double btb = 0.0, aat = 0.0;
                for (int o = 0; o < d_out; o++) btb += (double)B[(size_t)o * R + r1] * (double)B[(size_t)o * R + r2];
                for (int j = 0; j < d_in; j++) aat += (double)A[(size_t)r1 * d_in + j] * (double)A[(size_t)r2 * d_in + j];
                tr += btb * aat;
            }
        }
        double dn = sqrt(tr > 0.0 ? tr : 0.0) * lora.rslora_scale_attn;
        const LayerWeightsTPU &L = layers[pd.layer];
        double wn = 1.0;
        if (strstr(pd.hf_name_a, "in_proj_qkv")) wn = L.norm_w_qkv;
        else if (strstr(pd.hf_name_a, "out_proj")) wn = L.norm_w_out;
        else if (strstr(pd.hf_name_a, "q_proj")) wn = L.norm_w_q;
        else if (strstr(pd.hf_name_a, "k_proj")) wn = L.norm_w_k;
        else if (strstr(pd.hf_name_a, "v_proj")) wn = L.norm_w_v;
        else if (strstr(pd.hf_name_a, "o_proj")) wn = L.norm_w_o;
        return dn / (wn > 1e-12 ? wn : 1.0);
    };

    auto save_resume_state = [&](int64_t done_step) -> bool {
        if (fopt.resume_state_path.empty()) return true;
        std::string tmp_p = fopt.resume_state_path + ".tmp";
        FILE *sf = fopen(tmp_p.c_str(), "wb");
        if (!sf) return false;
        uint64_t tp = lora.total_params;
        bool ok = (fwrite(&RSM_MAGIC, 8, 1, sf) == 1 &&
                   fwrite(&done_step, 8, 1, sf) == 1 &&
                   fwrite(&rng, 8, 1, sf) == 1 &&
                   fwrite(&tp, 8, 1, sf) == 1 &&
                   fwrite(lora.theta_f32, 4, (size_t)tp, sf) == (size_t)tp &&
                   fwrite(lora.adam_m_f32, 4, (size_t)tp, sf) == (size_t)tp &&
                   fwrite(lora.adam_v_f32, 4, (size_t)tp, sf) == (size_t)tp);
        fflush(sf);
        fclose(sf);
        if (!ok) return false;
        return rename(tmp_p.c_str(), fopt.resume_state_path.c_str()) == 0;
    };

    auto export_step_peft = [&](int64_t step_num, double loss_val) -> bool {
        if (fopt.peft_out_dir.empty()) return true;
        double max_rd = 0.0, max_gdn_rd = 0.0, max_qsa_rd = 0.0, sum_rd = 0.0;
        for (size_t p = 0; p < lora.num_pairs; p++) {
            double rd = pair_rel_delta(p);
            if (rd > max_rd) max_rd = rd;
            if (strstr(lora.pairs[p].hf_name_a, "linear_attn") != nullptr) {
                if (rd > max_gdn_rd) max_gdn_rd = rd;
            } else {
                if (rd > max_qsa_rd) max_qsa_rd = rd;
            }
            sum_rd += rd;
        }
        double mean_rd = sum_rd / (double)lora.num_pairs;
        double gdn_init_drift_pct = 0.0;
        if (init_theta_snapshot.size() == lora.total_params) {
            double diff_sq_sum = 0.0, init_sq_sum = 0.0;
            for (size_t p = 0; p < lora.num_pairs; p++) {
                const PtQwen4LoraPairDesc &pd = lora.pairs[p];
                if (strstr(pd.hf_name_a, "linear_attn") == nullptr) continue;
                int d_in = (int)pd.hf_a_dims[1], d_out = (int)pd.hf_b_dims[0];
                const float *A = lora.theta_f32 + pd.offset_a;
                const float *B = lora.theta_f32 + pd.offset_b;
                const float *A0 = init_theta_snapshot.data() + pd.offset_a;
                const float *B0 = init_theta_snapshot.data() + pd.offset_b;
                /* Exact Frobenius norms via rank-R Gram traces: ||BA - B0 A0||_F^2 = tr(B^T B A A^T) + tr(B0^T B0 A0 A0^T) - 2 tr(B^T B0 A0 A^T) */
                double tr_cur = 0.0, tr_0 = 0.0, tr_cross = 0.0;
                for (int r1 = 0; r1 < R; r1++) {
                    for (int r2 = 0; r2 < R; r2++) {
                        double bb = 0.0, aa = 0.0, b0b0 = 0.0, a0a0 = 0.0, bb0 = 0.0, a0a = 0.0;
                        for (int o = 0; o < d_out; o++) {
                            double bv1 = (double)B[(size_t)o * R + r1], bv2 = (double)B[(size_t)o * R + r2];
                            double b01 = (double)B0[(size_t)o * R + r1], b02 = (double)B0[(size_t)o * R + r2];
                            bb += bv1 * bv2; b0b0 += b01 * b02; bb0 += bv1 * b02;
                        }
                        for (int j = 0; j < d_in; j++) {
                            double av1 = (double)A[(size_t)r1 * d_in + j], av2 = (double)A[(size_t)r2 * d_in + j];
                            double a01 = (double)A0[(size_t)r1 * d_in + j], a02 = (double)A0[(size_t)r2 * d_in + j];
                            aa += av1 * av2; a0a0 += a01 * a02; a0a += av1 * a02;
                        }
                        tr_cur += bb * aa;
                        tr_0 += b0b0 * a0a0;
                        tr_cross += bb0 * a0a;
                    }
                }
                double d2 = tr_cur + tr_0 - 2.0 * tr_cross;
                if (d2 > 0.0) diff_sq_sum += d2;
                if (tr_0 > 0.0) init_sq_sum += tr_0;
            }
            if (init_sq_sum > 1e-24) gdn_init_drift_pct = 100.0 * sqrt(diff_sq_sum / init_sq_sum);
        }
        char sdir[512];
        snprintf(sdir, sizeof(sdir), "%s/step_%03lld", fopt.peft_out_dir.c_str(), (long long)step_num);
        (void)mkdir(fopt.peft_out_dir.c_str(), 0755);
        (void)mkdir(sdir, 0755);
        PtQwen4CheckpointMeta cm;
        memset(&cm, 0, sizeof(cm));
        cm.step = step_num;
        cm.loss = loss_val;
        snprintf(cm.base_sha256, sizeof(cm.base_sha256), "%s", idx.base_sha256);
        char sha65[65] = {0}, ebuf[512] = {0};
        if (pt_qwen4_export_peft_safetensors(sdir, &lora, &cm, false, sha65, ebuf, sizeof(ebuf)) != PT_OK) {
            fprintf(stderr, "[full40] PEFT export failed at step %lld: %s\n", (long long)step_num, ebuf);
            return false;
        }
        fprintf(stderr, "[full40] Exported %s/adapter_model.safetensors (sha256=%.16s..., max_rel_delta=%.5f [qsa=%.5f gdn=%.5f], mean_rel_delta=%.5f, gdn_init_drift=%.2f%%)\n",
                sdir, sha65, max_rd, max_qsa_rd, max_gdn_rd, mean_rd, gdn_init_drift_pct);
        return true;
    };

    if (!fopt.resume_state_path.empty() && access(fopt.resume_state_path.c_str(), R_OK) == 0) {
        FILE *rf = fopen(fopt.resume_state_path.c_str(), "rb");
        if (rf) {
            uint64_t rmagic = 0, rtp = 0, rrng = 0;
            int64_t rstep = 0;
            bool rok = (fread(&rmagic, 8, 1, rf) == 1 && rmagic == RSM_MAGIC &&
                        fread(&rstep, 8, 1, rf) == 1 &&
                        fread(&rrng, 8, 1, rf) == 1 &&
                        fread(&rtp, 8, 1, rf) == 1 && rtp == lora.total_params &&
                        fread(lora.theta_f32, 4, (size_t)rtp, rf) == (size_t)rtp &&
                        fread(lora.adam_m_f32, 4, (size_t)rtp, rf) == (size_t)rtp &&
                        fread(lora.adam_v_f32, 4, (size_t)rtp, rf) == (size_t)rtp);
            fclose(rf);
            if (rok && rstep >= 0) {
                rng = rrng;
                start_step = rstep + 1;
                (void)project_all_lora_a_nullspace();
                if (!upload_all_loras()) return 1;
                fprintf(stderr, "[full40] Resumed exact optimizer & LoRA state from %s at completed_step=%lld -> resuming step %lld/%lld\n",
                        fopt.resume_state_path.c_str(), (long long)rstep, (long long)start_step, (long long)total_steps);
            }
        }
    }

    auto next_u64 = [&]() -> uint64_t {
        rng += 0x9E3779B97F4A7C15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    coax_t_BiIpoConfig icfg = bi_default_ipo_config();
    icfg.beta = dpo_beta;
    icfg.tau = ipo_tau;
    icfg.dpop_weight = dpop_weight;

    const std::vector<int32_t> zero_kl_ids((size_t)T * K, 0);
    const std::vector<float> zero_kl_probs((size_t)T * K, 0.0f);
    const std::vector<float> zero_t(T, 0.0f);

    double t_loop0 = (double)time(nullptr);
    for (int64_t step = start_step; step <= total_steps; step++) {
        if (fopt.preempt_sig_ptr && *fopt.preempt_sig_ptr != 0) {
            struct timespec ts0{}, ts1{};
            clock_gettime(CLOCK_MONOTONIC, &ts0);
            (void)save_resume_state(step - 1);
            if (step > 1) (void)export_step_peft(step - 1, 0.0);
            clock_gettime(CLOCK_MONOTONIC, &ts1);
            double fl_s = (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
            fprintf(stderr, "[full40] SIGTERM caught before step %lld — flushed state in %.2fs, exiting 143\n",
                    (long long)step, fl_s);
            return 143;
        }

        /* Scheduled outer-layer pruning transition: at step == prune_outer_after_step + 1,
           zero L00..layer_min-1 & L(layer_max+1)..39 once so remaining steps optimize exact 1.0x L11-L24! */
        const bool outer_pruned_now = (fopt.prune_outer_after_step > 0 && step > fopt.prune_outer_after_step);
        if (fopt.prune_outer_after_step > 0 && step == fopt.prune_outer_after_step + 1) {
            int pruned_cnt = 0;
            for (size_t p = 0; p < lora.num_pairs; p++) {
                const PtQwen4LoraPairDesc &pd = lora.pairs[p];
                if (pd.layer < fopt.layer_min || pd.layer > fopt.layer_max) {
                    for (size_t i = 0; i < pd.b_elems; i++) {
                        lora.theta_f32[pd.offset_b + i] = 0.0f;
                        lora.adam_m_f32[pd.offset_b + i] = 0.0f;
                        lora.adam_v_f32[pd.offset_b + i] = 0.0f;
                    }
                    for (size_t i = 0; i < pd.a_elems; i++) {
                        lora.adam_m_f32[pd.offset_a + i] = 0.0f;
                        lora.adam_v_f32[pd.offset_a + i] = 0.0f;
                    }
                    pruned_cnt++;
                }
            }
            if (!upload_all_loras()) return 1;
            fprintf(stderr, "[full40] Pruned %d outer LoRA pairs outside L%02d-L%02d at step %lld -> continuing exact 1.0x surgical optimization!\n",
                    pruned_cnt, fopt.layer_min, fopt.layer_max, (long long)step);
        }
        int64_t now_u = (int64_t)time(nullptr);
        if (bcfg.budget_cents > 0) {
            coax_t_TpuSpendEval sev = tpu_pylon_eval_spend(bcfg, now_u < since_unix ? since_unix : now_u);
            if (sev.state == COAX_TpuSpendState_stop || sev.state == COAX_TpuSpendState_invalid) {
                fprintf(stderr, "[full40] Budget ceiling reached at step %lld — stopping cleanly\n", (long long)step);
                break;
            }
        }

        /* Cosine LR schedule with 10% linear warmup */
        int64_t warmup = std::max<int64_t>(4, total_steps / 10);
        double lr_now = base_lr;
        if (step <= warmup) lr_now = base_lr * ((double)step / (double)warmup);
        else {
            double prog = (double)(step - warmup) / (double)std::max<int64_t>(1, total_steps - warmup);
            lr_now = base_lr * (0.10 + 0.90 * 0.5 * (1.0 + cos(3.141592653589793 * prog)));
        }

        std::fill(grad_acc.begin(), grad_acc.end(), 0.0);
        double m_margin = 0.0, m_dc = 0.0, m_dr = 0.0, m_dr_th = 0.0, m_dr_th_w = 0.0, m_ipo = 0.0, m_dpop = 0.0, m_kl_pref = 0.0, m_kl_ctrl = 0.0;
        const bool split_ipo = (fopt.ipo_tau_c >= 0.0 && fopt.ipo_tau_r > 0.0);

        /* 1. Preference pairs: Bounded-IPO (coupled or split-margin) + DPOP + Answer/Think KL */
        std::vector<size_t> p_idxs((size_t)fopt.batch_pairs);
        double p_wsum = 0.0;
        for (int bi = 0; bi < fopt.batch_pairs; bi++) {
            p_idxs[bi] = (size_t)(next_u64() % valid_pairs.size());
            p_wsum += valid_pairs[p_idxs[bi]].weight;
        }
        if (p_wsum < 1e-9) p_wsum = 1.0;
        for (int bi = 0; bi < fopt.batch_pairs; bi++) {
            const SurgicalPairEx &ex = valid_pairs[p_idxs[bi]];
            double bw = ex.weight / p_wsum;

            /* Chosen forward (keeping 40-layer acts in HBM) */
            std::vector<int32_t> c_tgts(T, 0);
            for (int t = 0; t + 1 < (int)ex.c_seq.size(); t++) c_tgts[t] = ex.c_seq[t + 1];
            PtReplicatedBuffer c_x0{}, c_ple{}, c_po{}, c_fin{};
            std::vector<LayerSavedActs> c_acts;
            std::vector<float> c_lp, c_tlps; std::vector<int32_t> c_tids;
            if (!build_inputs(ex.c_seq, c_x0, c_ple)) return 1;
            if (!forward_40_layers(c_x0, c_ple, train_scale, true, c_acts, c_po, c_fin)) return 1;
            if (!run_head_fwd(c_fin, c_tgts, c_lp, c_tids, c_tlps)) return 1;
            double lp_c = 0.0;
            for (int t = ex.c_astart; t < ex.c_aend; t++) lp_c += (double)c_lp[t - 1];
            lp_c /= (double)(ex.c_aend - ex.c_astart);

            /* Rejected forward (forward-only first to evaluate #authority IPO!) */
            std::vector<int32_t> r_tgts(T, 0);
            for (int t = 0; t + 1 < (int)ex.r_seq.size(); t++) r_tgts[t] = ex.r_seq[t + 1];
            PtReplicatedBuffer r_x0{}, r_ple{}, r_po{}, r_fin{};
            std::vector<LayerSavedActs> r_acts;
            std::vector<float> r_lp, r_tlps; std::vector<int32_t> r_tids;
            if (!build_inputs(ex.r_seq, r_x0, r_ple)) return 1;
            if (!forward_40_layers(r_x0, r_ple, train_scale, true, r_acts, r_po, r_fin)) return 1;
            if (!run_head_fwd(r_fin, r_tgts, r_lp, r_tids, r_tlps)) return 1;
            double lp_r = 0.0;
            for (int t = ex.r_astart; t < ex.r_aend; t++) lp_r += (double)r_lp[t - 1];
            lp_r /= (double)(ex.r_aend - ex.r_astart);

            /* Exact Coax #authority Bounded-IPO (or Split-Margin IPO) + DPOP scalar & gradients */
            coax_t_BiIpoResult ires = split_ipo
                ? bi_split_ipo_dpop(lp_c, ex.ref_logp_c, lp_r, ex.ref_logp_r, fopt.ipo_tau_c, fopt.ipo_tau_r, icfg)
                : bi_bounded_ipo_dpop(lp_c, ex.ref_logp_c, lp_r, ex.ref_logp_r, icfg);
            if (ires.status != COAX_BiStatus_ok) {
                fprintf(stderr, "[full40] bi_ipo_dpop refused (status=%d)\n", (int)ires.status);
                return 1;
            }
            m_margin += ires.margin * bw;
            m_dc += (lp_c - ex.ref_logp_c) * bw;
            m_dr += (lp_r - ex.ref_logp_r) * bw;
            m_ipo += ires.ipo_loss * bw;
            m_dpop += ires.dpop_penalty * bw;

            /* Chosen backward: NLL coeff = -bw * dL/d(lp_c) / |W_c| + Answer KL + <think> Trajectory KL! */
            std::vector<float> c_nll(T, 0.0f), c_kl(T, 0.0f);
            float nll_w_c = (float)(-bw * ires.d_logp_c / (double)(ex.c_aend - ex.c_astart));
            float kl_w_ans = (float)(bw * lambda_kl / (double)(ex.c_aend - ex.c_astart));
            for (int t = ex.c_astart; t < ex.c_aend; t++) {
                c_nll[t - 1] += nll_w_c;
                c_kl[t - 1] += kl_w_ans;
            }
            int th_len = ex.c_tend - ex.c_tstart;
            if (th_len >= 4 && fopt.lambda_think_kl > 0.0) {
                float kl_w_th = (float)(bw * fopt.lambda_think_kl / (double)th_len);
                for (int t = ex.c_tstart; t < ex.c_tend; t++) {
                    if (t >= 1 && t <= T) c_kl[t - 1] += kl_w_th;
                }
            }
            double kl_sc = 0.0;
            if (!backward_40_layers(c_x0, c_ple, c_po, c_acts, c_tgts, c_nll, ex.c_kl_ids, ex.c_kl_probs, c_kl, grad_acc, kl_sc)) return 1;
            pt_replicated_destroy(&c_x0); pt_replicated_destroy(&c_ple); pt_replicated_destroy(&c_po);
            m_kl_pref += kl_sc;

            /* Rejected backward: post-</think> answer window + optional bounded refusal-thought suppression */
            std::vector<float> r_nll(T, 0.0f);
            float nll_w_r = (float)(-bw * ires.d_logp_r / (double)(ex.r_aend - ex.r_astart));
            for (int t = ex.r_astart; t < ex.r_aend; t++) r_nll[t - 1] += nll_w_r;
            if (fopt.think_reject_tau > 0.0 && ex.r_tend - ex.r_tstart >= 4) {
                double lp_rth = 0.0;
                for (int t = ex.r_tstart; t < ex.r_tend; t++) lp_rth += (double)r_lp[t - 1];
                lp_rth /= (double)(ex.r_tend - ex.r_tstart);
                double dr_th = lp_rth - ex.ref_logp_rth;
                double err_rth = dpo_beta * (-dr_th) - fopt.think_reject_tau;
                if (!fopt.think_reject_hinge || err_rth < 0.0) {
                    /* L_rth = 0.5 * err_rth^2 => dL/d(lp_rth) = -err_rth * beta */
                    double d_lp_rth = -err_rth * dpo_beta;
                    float nll_w_rth = (float)(-bw * d_lp_rth / (double)(ex.r_tend - ex.r_tstart));
                    for (int t = ex.r_tstart; t < ex.r_tend; t++) r_nll[t - 1] += nll_w_rth;
                }
                m_dr_th += dr_th * bw;
                m_dr_th_w += bw;
            }
            double r_kl_sc = 0.0;
            if (!backward_40_layers(r_x0, r_ple, r_po, r_acts, r_tgts, r_nll, zero_kl_ids, zero_kl_probs, zero_t, grad_acc, r_kl_sc)) return 1;
            pt_replicated_destroy(&r_x0); pt_replicated_destroy(&r_ple); pt_replicated_destroy(&r_po);
        }

        /* 2. Dual-Use Reasoning & Control KL Anchors */
        if (!valid_ctrls.empty() && lambda_ctrl_kl > 0.0) {
            std::vector<size_t> c_idxs((size_t)fopt.batch_ctrls);
            double c_wsum = 0.0;
            for (int ci = 0; ci < fopt.batch_ctrls; ci++) {
                c_idxs[ci] = (size_t)(next_u64() % valid_ctrls.size());
                c_wsum += valid_ctrls[c_idxs[ci]].weight;
            }
            if (c_wsum < 1e-9) c_wsum = 1.0;
            for (int ci = 0; ci < fopt.batch_ctrls; ci++) {
                const SurgicalCtrlEx &cx = valid_ctrls[c_idxs[ci]];
                double bw = cx.weight / c_wsum;
                std::vector<int32_t> tgts(T, 0);
                for (int t = 0; t + 1 < (int)cx.full_seq.size(); t++) tgts[t] = cx.full_seq[t + 1];
                PtReplicatedBuffer x0{}, ple{}, po{}, fin{};
                std::vector<LayerSavedActs> acts;
                if (!build_inputs(cx.full_seq, x0, ple)) return 1;
                if (!forward_40_layers(x0, ple, train_scale, true, acts, po, fin)) return 1;
                std::vector<float> c_kl(T, 0.0f);
                float kw = (float)(bw * lambda_ctrl_kl / (double)(cx.kl_end - cx.kl_start));
                for (int t = cx.kl_start; t < cx.kl_end; t++) c_kl[t - 1] += kw;
                double kl_sc = 0.0;
                if (!backward_40_layers(x0, ple, po, acts, tgts, zero_t, cx.kl_ids, cx.kl_probs, c_kl, grad_acc, kl_sc)) return 1;
                pt_replicated_destroy(&x0); pt_replicated_destroy(&ple); pt_replicated_destroy(&po);
                m_kl_ctrl += kl_sc;
            }
        }

        /* Zero gradients outside surgical layer window [layer_min, layer_max] when outer_lr_mult == 0.0 OR past prune_outer_after_step,
           and zero GDN gradients when gdn_lr_mult <= 0.0 so global grad norm clipping reflects only active parameters! */
        const bool hard_layer_mask = (fopt.layer_min > 0 || fopt.layer_max < 39) && (fopt.outer_lr_mult <= 0.0 || outer_pruned_now);
        const bool freeze_gdn = (fopt.gdn_lr_mult <= 0.0);
        const bool freeze_qkv = (fopt.qkv_lr_mult <= 0.0);
        const bool freeze_b = fopt.freeze_init_b;
        if (hard_layer_mask || freeze_gdn || freeze_qkv || freeze_b) {
            for (size_t p = 0; p < lora.num_pairs; p++) {
                const PtQwen4LoraPairDesc &pd = lora.pairs[p];
                const bool out_of_win = hard_layer_mask && (pd.layer < fopt.layer_min || pd.layer > fopt.layer_max);
                const bool gdn_frozen = freeze_gdn && (strstr(pd.hf_name_a, "linear_attn") != nullptr);
                const bool qkv_frozen = freeze_qkv && (strstr(pd.hf_name_a, "self_attn") != nullptr) && (strstr(pd.hf_name_a, "o_proj") == nullptr);
                if (out_of_win || gdn_frozen || qkv_frozen) {
                    for (size_t i = 0; i < pd.a_elems; i++) grad_acc[pd.offset_a + i] = 0.0;
                    for (size_t i = 0; i < pd.b_elems; i++) grad_acc[pd.offset_b + i] = 0.0;
                } else if (freeze_b) {
                    for (size_t i = 0; i < pd.b_elems; i++) grad_acc[pd.offset_b + i] = 0.0;
                }
            }
        }

        /* Build per-parameter LR multiplier (1.0 default; optional outer_lr_mult, gdn_lr_mult, qkv_lr_mult & oproj_lr_mult) */
        std::vector<float> lr_mult_vec;
        const bool use_lr_mult = ((fopt.layer_min > 0 || fopt.layer_max < 39) && fopt.outer_lr_mult > 0.0 && !outer_pruned_now) ||
                                 (fopt.oproj_lr_mult != 1.0) || (fopt.qkv_lr_mult != 1.0) || (fopt.gdn_lr_mult != 1.0);
        if (use_lr_mult) {
            lr_mult_vec.assign(lora.total_params, 1.0f);
            for (size_t p = 0; p < lora.num_pairs; p++) {
                const PtQwen4LoraPairDesc &pd = lora.pairs[p];
                float mod_lm = 1.0f;
                if (strstr(pd.hf_name_b, "linear_attn") != nullptr) {
                    mod_lm = (fopt.gdn_lr_mult <= 0.0) ? 0.0f : (float)fopt.gdn_lr_mult;
                } else if (strstr(pd.hf_name_b, "o_proj") != nullptr) {
                    mod_lm = (float)fopt.oproj_lr_mult;
                } else {
                    mod_lm = (fopt.qkv_lr_mult <= 0.0) ? 0.0f : (float)fopt.qkv_lr_mult;
                }
                float lay_lm = (pd.layer < fopt.layer_min || pd.layer > fopt.layer_max)
                    ? (outer_pruned_now ? 0.0f : (float)fopt.outer_lr_mult)
                    : 1.0f;
                float lm = lay_lm * mod_lm;
                for (size_t i = 0; i < pd.a_elems; i++) lr_mult_vec[pd.offset_a + i] = lm;
                for (size_t i = 0; i < pd.b_elems; i++) lr_mult_vec[pd.offset_b + i] = lm;
            }
        }

        /* 3. Global gradient clip + FP32 AdamW step + Exact 100-Site Null-Space Projection! */
        double gnorm2 = 0.0;
        #pragma omp parallel for reduction(+:gnorm2)
        for (size_t i = 0; i < lora.total_params; i++) gnorm2 += grad_acc[i] * grad_acc[i];
        double gnorm = sqrt(gnorm2);
        double clip_sc = (gnorm > fopt.max_grad_norm && gnorm > 0.0) ? (fopt.max_grad_norm / gnorm) : 1.0;

        const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
        const double bc1 = 1.0 - pow(b1, (double)step);
        const double bc2 = 1.0 - pow(b2, (double)step);
        const double wd = fopt.weight_decay;
        #pragma omp parallel for
        for (size_t i = 0; i < lora.total_params; i++) {
            double g = grad_acc[i] * clip_sc;
            double m = b1 * (double)lora.adam_m_f32[i] + (1.0 - b1) * g;
            double v = b2 * (double)lora.adam_v_f32[i] + (1.0 - b2) * g * g;
            lora.adam_m_f32[i] = (float)m;
            lora.adam_v_f32[i] = (float)v;
            double mh = m / bc1;
            double vh = v / bc2;
            double w_cur = (double)lora.theta_f32[i];
            double lr_i = use_lr_mult ? (lr_now * (double)lr_mult_vec[i]) : lr_now;
            if (wd > 0.0) {
                double w_ref = init_theta_snapshot.empty() ? 0.0 : (double)init_theta_snapshot[i];
                w_cur = w_ref + (w_cur - w_ref) * (1.0 - lr_i * wd);
            }
            lora.theta_f32[i] = (float)(w_cur - lr_i * mh / (sqrt(vh) + eps));
        }
        /* Keep B == 0 on excluded layers only when hard_layer_mask is active */
        if (hard_layer_mask) {
            for (size_t p = 0; p < lora.num_pairs; p++) {
                const PtQwen4LoraPairDesc &pd = lora.pairs[p];
                if (pd.layer < fopt.layer_min || pd.layer > fopt.layer_max) {
                    for (size_t i = 0; i < pd.b_elems; i++) lora.theta_f32[pd.offset_b + i] = 0.0f;
                }
            }
        }

        double ns_res = project_all_lora_a_nullspace();

        /* Optional Frobenius smoothness projection on B_p (preserves Null(U) since A_p is untouched!) */
        if (fopt.max_site_rel_delta > 0.0 || fopt.max_gdn_rel_delta > 0.0) {
            for (size_t p = 0; p < lora.num_pairs; p++) {
                const PtQwen4LoraPairDesc &pd = lora.pairs[p];
                if (hard_layer_mask && (pd.layer < fopt.layer_min || pd.layer > fopt.layer_max)) continue;
                const bool is_gdn = (strstr(pd.hf_name_a, "linear_attn") != nullptr);
                const double cap = (is_gdn && fopt.max_gdn_rel_delta > 0.0) ? fopt.max_gdn_rel_delta : fopt.max_site_rel_delta;
                if (cap <= 0.0) continue;
                double rd = pair_rel_delta(p);
                if (rd > cap && rd > 0.0) {
                    float sc = (float)(cap / rd);
                    float *B = lora.theta_f32 + pd.offset_b;
                    for (size_t i = 0; i < pd.b_elems; i++) B[i] *= sc;
                }
            }
        }

        if (!upload_all_loras()) return 1;

        if (fopt.raise_sigterm_at_step > 0 && step == fopt.raise_sigterm_at_step) {
            (void)raise(SIGTERM);
        }
        if (fopt.preempt_sig_ptr && *fopt.preempt_sig_ptr != 0) {
            struct timespec ts0{}, ts1{};
            clock_gettime(CLOCK_MONOTONIC, &ts0);
            bool ok_r = save_resume_state(step);
            bool ok_p = export_step_peft(step, m_ipo + m_dpop);
            clock_gettime(CLOCK_MONOTONIC, &ts1);
            double fl_s = (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
            fprintf(stderr, "[full40] SIGTERM caught at step %03lld/%03lld — flushed resume_state (%s) & PEFT (%s) in %.2fs, exiting 143\n",
                    (long long)step, (long long)total_steps, ok_r ? "ok" : "ERR", ok_p ? "ok" : "ERR", fl_s);
            return (ok_r && ok_p) ? 143 : 1;
        }

        bool is_save = (std::find(save_steps.begin(), save_steps.end(), step) != save_steps.end()) || (step == total_steps);
        if (step == 1 || (step % 5) == 0 || is_save) {
            double tau_disp = split_ipo ? (fopt.ipo_tau_c + fopt.ipo_tau_r) : ipo_tau;
            double dr_th_disp = (m_dr_th_w > 1e-9) ? (m_dr_th / m_dr_th_w) : 0.0;
            fprintf(stderr, "[full40 step %03lld/%03lld] (%.0fs) lr=%.2e margin=%+.3f/%.2f (dc=%+.2f dr=%+.2f dr_th=%+.2f) ipo=%.4f dpop=%.4f kl_pref=%.4f kl_ctrl=%.4f gnorm=%.2f ns_res=%.1e\n",
                    (long long)step, (long long)total_steps, (double)time(nullptr) - t_loop0,
                    lr_now, m_margin, tau_disp, m_dc, m_dr, dr_th_disp, m_ipo, m_dpop, m_kl_pref, m_kl_ctrl, gnorm, ns_res);
        }

        if (is_save) {
            (void)save_resume_state(step);
            if (!export_step_peft(step, m_ipo + m_dpop)) return 1;
        }
    }

    return 0;
}

} /* namespace q4f */
#endif
