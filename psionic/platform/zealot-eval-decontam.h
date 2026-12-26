/* Firm reason: 5 (zero-Python C++14 CPU/TPU MLM UTF-8 BPB evaluator, T_cutoff chronological
   shard metadata, dynamic checkpoint-jump trajectory quarantine, and 95% repository-cluster
   bootstrap CIs for zealot-base-96m, Issue #1301 / ZP-03; delegates all #authority policy &
   statistical gates to contaminate.coax via zealot-train-coax.h). */
#ifndef PSIONIC_ZEALOT_EVAL_DECONTAM_H_
#define PSIONIC_ZEALOT_EVAL_DECONTAM_H_

#include "zealot-train-coax.h"
#include "engram-cartridge-coax.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <algorithm>
#include <map>
#include <string>
#include <thread>
#include <vector>

#pragma pack(push, 1)
struct ZbinBinMeta {
    uint32_t utf8_bytes;      /* exact pre-tokenization UTF-8 byte count of content tokens in bin */
    uint32_t repo_id;         /* repository cluster id for 95% repo-bootstrap CIs */
    uint32_t category_id;     /* domain/language category id for checkpoint-jump median */
    uint32_t content_tokens;  /* maskable content token count (< 32736) */
    int64_t  min_commit_ts;   /* minimum source commit timestamp (epoch s) in bin */
    int64_t  max_commit_ts;   /* maximum source commit timestamp (epoch s) in bin */
};
#pragma pack(pop)
static_assert(sizeof(ZbinBinMeta) == 32, "ZbinBinMeta must be 32 bytes");

struct ZedShardEvalVector {
    int64_t step = 0;
    uint32_t seq_len = 0;
    std::vector<double>   bin_nats;
    std::vector<int64_t>  bin_utf8_bytes;
    std::vector<int64_t>  bin_masked_tokens;
    std::vector<int32_t>  bin_repo_ids;
    std::vector<int32_t>  bin_categories;
    std::vector<int64_t>  bin_min_ts;
    std::vector<int64_t>  bin_max_ts;
    double mean_nll = 0.0;
    double ppl = 0.0;
    double exact_utf8_bpb = 0.0;
    double exit_code_acc = 0.0;
    double diag_acc = 0.0;
    int64_t total_masked_tokens = 0;
    int64_t total_utf8_bytes = 0;
};

struct ZedDecontamSummary {
    bool ok = false;
    int64_t num_checkpoints = 0;
    int64_t total_bins = 0;
    int64_t quarantined_bins = 0;
    int64_t repo_count = 0;
    int64_t min_commit_ts = 0;
    int64_t max_commit_ts = 0;
    double mean_nll = 0.0;
    double ppl = 0.0;
    double unfiltered_bpb = 0.0;
    double unfiltered_ci95_lo = 0.0;
    double unfiltered_ci95_hi = 0.0;
    double decontaminated_bpb = 0.0;
    double decontaminated_ci95_lo = 0.0;
    double decontaminated_ci95_hi = 0.0;
    double exit_code_acc = 0.0;
    double diag_acc = 0.0;
    std::vector<uint8_t> quarantined_mask;
    std::vector<double>  min_exp_delta;
};

/* Load per-file latest commit timestamps (`epoch s`) from `git log` when `<dir>/.git` exists. */
static inline void zed_load_git_timestamps(const std::string &dir, std::map<std::string, int64_t> &out_ts) {
    struct stat st{};
    if (stat((dir + "/.git").c_str(), &st) != 0) return;
    std::string cmd = "git -C \"" + dir + "\" log --format=\"COMMIT_TS:%ct\" --name-only 2>/dev/null";
    FILE *pp = popen(cmd.c_str(), "r");
    if (!pp) return;
    char line[4096];
    int64_t cur_ts = 0;
    while (fgets(line, sizeof(line), pp) != NULL) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (strncmp(line, "COMMIT_TS:", 10) == 0) {
            cur_ts = atoll(line + 10);
        } else if (cur_ts > 0) {
            std::string full = dir + "/" + std::string(line, len);
            if (out_ts.find(full) == out_ts.end()) {
                out_ts[full] = cur_ts; /* first occurrence in git log is latest commit touching file */
            }
        }
    }
    pclose(pp);
}

static inline int64_t zed_resolve_file_commit_ts(
    const std::string &full_path,
    const struct stat &st,
    const std::map<std::string, int64_t> &git_ts
) {
    FILE *sfp = fopen((full_path + ".commit_ts").c_str(), "rb");
    if (sfp) {
        char buf[64] = {};
        size_t n = fread(buf, 1, sizeof(buf) - 1, sfp);
        fclose(sfp);
        if (n > 0) {
            int64_t v = atoll(buf);
            if (v > 0) return v;
        }
    }
    std::map<std::string, int64_t>::const_iterator it = git_ts.find(full_path);
    if (it != git_ts.end() && it->second > 0) return it->second;
    return (int64_t)((st.st_mtime > 0) ? st.st_mtime : 1);
}

static inline void zed_rmsnorm_f32(const float *x, const float *g, int64_t d, float *out) {
    double ss = 0.0;
    for (int64_t i = 0; i < d; i++) ss += (double)x[i] * (double)x[i];
    float inv = (float)(1.0 / sqrt(ss / (double)d + 1.0e-6));
    for (int64_t i = 0; i < d; i++) out[i] = x[i] * inv * g[i];
}

static inline float zed_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static inline float zed_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* Score masked positions `mp[0..<mu)` against `w_mlm [V, D]` given `x_fin [S_stride, D]`,
   returning pure cross-entropy nats sum (without training z-loss penalty) and updating tag accuracies. */
static inline double zed_score_mlm_positions(
    const float *x_fin,
    const float *w_mlm,
    int64_t V,
    int64_t D,
    const int32_t *mp,
    const int32_t *mt,
    const uint16_t *mtag,
    int64_t mu,
    int64_t *ec_tot,
    int64_t *ec_hit,
    int64_t *dg_tot,
    int64_t *dg_hit
) {
    double nats_sum = 0.0;
    std::vector<float> logits((size_t)V);
    for (int64_t m = 0; m < mu; m++) {
        const float *hvec = x_fin + (size_t)mp[m] * (size_t)D;
        float lmax = -1.0e30f;
        int32_t best_v = 0;
        for (int64_t v = 0; v < V; v++) {
            const float *wv = w_mlm + (size_t)v * (size_t)D;
            float dot = 0.0f;
            for (int64_t c = 0; c < D; c++) dot += hvec[c] * wv[c];
            logits[(size_t)v] = dot;
            if (dot > lmax) { lmax = dot; best_v = (int32_t)v; }
        }
        double esum = 0.0;
        for (int64_t v = 0; v < V; v++) {
            esum += exp((double)logits[(size_t)v] - (double)lmax);
        }
        double lse = (double)lmax + log(esum);
        int32_t tgt = mt[m];
        double nll = (tgt >= 0 && tgt < V) ? (lse - (double)logits[(size_t)tgt]) : lse;
        if (nll < 1.0e-12) nll = 1.0e-12;
        nats_sum += nll;
        if (mtag) {
            if (mtag[m] == 1) { (*ec_tot)++; if (best_v == tgt) (*ec_hit)++; }
            if (mtag[m] == 2) { (*dg_tot)++; if (best_v == tgt) (*dg_hit)++; }
        }
    }
    return nats_sum;
}

/* Single-sequence exact CPU `f32` forward pass for `zealot-base-96m` (`@psionic_zealot_eval_step` 1:1):
   `QK-RMSNorm`, adjacent-pair 1D `RoPE`, `x0` value skip, `cu_seqlens` + `3:1` local/global mask,
   per-head Sigmoid Attention Output Gate, and `SwiGLU` FFN -> `x_fin [S, D]`. */
static inline void zed_cpu_forward_seq_tier(
    const coax_t_TpuZealotTrainCfg &cfg,
    const float *w_tr,
    const float *w_hd,
    const int32_t *tok,
    const int32_t *doc,
    const int32_t *pos,
    int64_t S,
    int64_t window,
    int64_t rope_theta,
    int64_t eval_ff_width,
    int64_t eval_k_loop,
    float *x_fin_out
) {
    const int64_t V = cfg.vocab_size, D = cfg.d_model, L = cfg.n_layers;
    const int64_t H = cfg.n_heads, HKV = cfg.n_kv_heads, HD = cfg.d_head;
    const int64_t KVD = HKV * HD, F = cfg.d_ff, HALF = HD / 2;
    const int64_t F_use = (eval_ff_width > 0 && eval_ff_width <= F) ? eval_ff_width : F;
    const int64_t G = H / HKV;
    const int64_t PL = tpu_zealot_layer_param_count(cfg);
    const float *w_emb  = w_hd;
    const float *f_norm = w_hd + (size_t)(V * D);

    /* Active token prefix (`doc[s] > 0`); trailing `doc[s] == 0` pad tokens never attend or get masked! */
    int64_t S_act = 0;
    for (int64_t s = 0; s < S; s++) {
        if (doc[s] > 0) S_act = s + 1;
    }
    if (S_act == 0) {
        memset(x_fin_out, 0, (size_t)(S * D) * sizeof(float));
        return;
    }

    std::vector<float> x_cur((size_t)(S_act * D), 0.0f);
    std::vector<float> x_nxt((size_t)(S_act * D), 0.0f);
    std::vector<float> x0_kv((size_t)(S_act * KVD), 0.0f);
    std::vector<float> r_cos((size_t)(S_act * HALF), 1.0f);
    std::vector<float> r_sin((size_t)(S_act * HALF), 0.0f);
    std::vector<float> inv_freq((size_t)HALF, 1.0f);

    for (int64_t k = 0; k < HALF; k++) {
        inv_freq[(size_t)k] = (float)(1.0 / pow((double)rope_theta, (2.0 * (double)k) / (double)HD));
    }
    for (int64_t s = 0; s < S_act; s++) {
        int32_t tid = tok[s];
        if (tid < 0 || tid >= V) tid = 0;
        memcpy(x_cur.data() + (size_t)(s * D), w_emb + (size_t)tid * (size_t)D, (size_t)D * sizeof(float));
        memcpy(x0_kv.data() + (size_t)(s * KVD), x_cur.data() + (size_t)(s * D), (size_t)KVD * sizeof(float));
        float pf = (float)pos[s];
        for (int64_t k = 0; k < HALF; k++) {
            float ang = pf * inv_freq[(size_t)k];
            r_cos[(size_t)(s * HALF + k)] = cosf(ang);
            r_sin[(size_t)(s * HALF + k)] = sinf(ang);
        }
    }

    std::vector<float> x_emb = x_cur;
    std::vector<float> hn((size_t)(S_act * D));
    std::vector<float> q_buf((size_t)(S_act * D));
    std::vector<float> k_buf((size_t)(S_act * KVD));
    std::vector<float> v_buf((size_t)(S_act * KVD));
    std::vector<float> g_buf((size_t)(S_act * H));
    std::vector<float> att_cat((size_t)(S_act * D));
    std::vector<float> scores((size_t)S_act);
    std::vector<uint8_t> keep((size_t)S_act);
    std::vector<float> hd_tmp((size_t)HD);
    std::vector<float> x_mid((size_t)D), ff_n((size_t)D), ff_act((size_t)F);
    const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);

    const int64_t L_s = cfg.loop_start_layer, L_e = cfg.loop_end_layer;
    const bool use_k2 = (eval_k_loop == 2 && cfg.max_loops >= 2 && L_s >= 0 && L_e > L_s && L_e <= L);
    std::vector<int64_t> l_sched;
    std::vector<uint8_t> l_inject;
    for (int64_t l = 0; l < (use_k2 ? L_e : L); l++) { l_sched.push_back(l); l_inject.push_back(0); }
    if (use_k2) {
        for (int64_t l = L_s; l < L_e; l++) { l_sched.push_back(l); l_inject.push_back(l == L_s ? 1 : 0); }
        for (int64_t l = L_e; l < L; l++)   { l_sched.push_back(l); l_inject.push_back(0); }
    }
    const float loop_inj_scale = use_k2
        ? (w_tr[(size_t)(L_s * PL + 2 * D + 2 * HD + 1)] / (float)(L + (L_e - L_s)))
        : 0.0f;

    for (size_t step_i = 0; step_i < l_sched.size(); step_i++) {
        const int64_t l = l_sched[step_i];
        if (l_inject[step_i]) {
            for (size_t idx = 0; idx < x_cur.size(); idx++) {
                x_cur[idx] += loop_inj_scale * x_emb[idx];
            }
        }
        const float *wl = w_tr + (size_t)(l * PL);
        int64_t o = 0;
        const float *rms_a = wl + o; o += D;
        const float *rms_f = wl + o; o += D;
        const float *rms_q = wl + o; o += HD;
        const float *rms_k = wl + o; o += HD;
        const float x0_alpha = wl[o]; o += 2;
        const float *wq    = wl + o; o += D * D;
        const float *wk    = wl + o; o += KVD * D;
        const float *wv    = wl + o; o += KVD * D;
        const float *wo    = wl + o; o += D * D;
        const float *wgate = wl + o; o += H * D;
        const float *wfg   = wl + o; o += F * D;
        const float *wfu   = wl + o; o += F * D;
        const float *wfd   = wl + o;
        const bool is_glb  = tpu_zealot_is_global_layer(l);
        const int64_t wlim = is_glb ? S : window;

        for (int64_t i = 0; i < S_act; i++) {
            const float *xi = x_cur.data() + (size_t)(i * D);
            float *hni = hn.data() + (size_t)(i * D);
            zed_rmsnorm_f32(xi, rms_a, D, hni);

            float *qi = q_buf.data() + (size_t)(i * D);
            for (int64_t r = 0; r < D; r++) {
                const float *wr = wq + (size_t)(r * D);
                float acc = 0.0f;
                for (int64_t c = 0; c < D; c++) acc += wr[c] * hni[c];
                qi[r] = acc;
            }
            float *ki = k_buf.data() + (size_t)(i * KVD);
            float *vi = v_buf.data() + (size_t)(i * KVD);
            const float *x0i = x0_kv.data() + (size_t)(i * KVD);
            for (int64_t r = 0; r < KVD; r++) {
                const float *wkr = wk + (size_t)(r * D);
                const float *wvr = wv + (size_t)(r * D);
                float ak = 0.0f, av = 0.0f;
                for (int64_t c = 0; c < D; c++) {
                    float hv = hni[c];
                    ak += wkr[c] * hv;
                    av += wvr[c] * hv;
                }
                ki[r] = ak;
                vi[r] = av + x0_alpha * x0i[r];
            }
            float *gi = g_buf.data() + (size_t)(i * H);
            for (int64_t h = 0; h < H; h++) {
                const float *wgr = wgate + (size_t)(h * D);
                float ag = 0.0f;
                for (int64_t c = 0; c < D; c++) ag += wgr[c] * hni[c];
                gi[h] = zed_sigmoid_f32(ag);
            }

            const float *cs = r_cos.data() + (size_t)(i * HALF);
            const float *sn = r_sin.data() + (size_t)(i * HALF);
            for (int64_t h = 0; h < H; h++) {
                float *qh = qi + (size_t)(h * HD);
                zed_rmsnorm_f32(qh, rms_q, HD, hd_tmp.data());
                for (int64_t k = 0; k < HALF; k++) {
                    float s0 = hd_tmp[(size_t)(2 * k)];
                    float s1 = hd_tmp[(size_t)(2 * k + 1)];
                    qh[2 * k]     = s0 * cs[k] - s1 * sn[k];
                    qh[2 * k + 1] = s0 * sn[k] + s1 * cs[k];
                }
            }
            for (int64_t kh = 0; kh < HKV; kh++) {
                float *khp = ki + (size_t)(kh * HD);
                zed_rmsnorm_f32(khp, rms_k, HD, hd_tmp.data());
                for (int64_t k = 0; k < HALF; k++) {
                    float s0 = hd_tmp[(size_t)(2 * k)];
                    float s1 = hd_tmp[(size_t)(2 * k + 1)];
                    khp[2 * k]     = s0 * cs[k] - s1 * sn[k];
                    khp[2 * k + 1] = s0 * sn[k] + s1 * cs[k];
                }
            }
        }

        for (int64_t i = 0; i < S_act; i++) {
            if (doc[i] <= 0) {
                memset(att_cat.data() + (size_t)(i * D), 0, (size_t)D * sizeof(float));
                continue;
            }
            for (int64_t j = 0; j < S_act; j++) {
                int64_t pdiff = (int64_t)pos[i] - (int64_t)pos[j];
                if (pdiff < 0) pdiff = -pdiff;
                keep[(size_t)j] = (doc[j] == doc[i] && pdiff <= wlim) ? 1 : 0;
            }
            for (int64_t h = 0; h < H; h++) {
                int64_t kh = h / G;
                const float *qih = q_buf.data() + (size_t)(i * D + h * HD);
                float smax = -1.0e30f;
                for (int64_t j = 0; j < S_act; j++) {
                    if (!keep[(size_t)j]) continue;
                    const float *kjh = k_buf.data() + (size_t)(j * KVD + kh * HD);
                    float dot = 0.0f;
                    for (int64_t c = 0; c < HD; c++) dot += qih[c] * kjh[c];
                    float sc = dot * inv_sqrt_hd;
                    scores[(size_t)j] = sc;
                    if (sc > smax) smax = sc;
                }
                float denom = 0.0f;
                for (int64_t j = 0; j < S_act; j++) {
                    if (!keep[(size_t)j]) continue;
                    float e = expf(scores[(size_t)j] - smax);
                    scores[(size_t)j] = e;
                    denom += e;
                }
                float gate_scale = g_buf[(size_t)(i * H + h)] / std::max(1.0e-20f, denom);
                float *outh = att_cat.data() + (size_t)(i * D + h * HD);
                for (int64_t c = 0; c < HD; c++) outh[c] = 0.0f;
                for (int64_t j = 0; j < S_act; j++) {
                    if (!keep[(size_t)j]) continue;
                    float w = scores[(size_t)j] * gate_scale;
                    const float *vjh = v_buf.data() + (size_t)(j * KVD + kh * HD);
                    for (int64_t c = 0; c < HD; c++) outh[c] += w * vjh[c];
                }
            }
        }

        for (int64_t i = 0; i < S_act; i++) {
            const float *xi  = x_cur.data() + (size_t)(i * D);
            const float *aci = att_cat.data() + (size_t)(i * D);
            for (int64_t r = 0; r < D; r++) {
                const float *wor = wo + (size_t)(r * D);
                float ao = 0.0f;
                for (int64_t c = 0; c < D; c++) ao += wor[c] * aci[c];
                x_mid[(size_t)r] = xi[r] + ao;
            }
            zed_rmsnorm_f32(x_mid.data(), rms_f, D, ff_n.data());
            for (int64_t f = 0; f < F_use; f++) {
                const float *wfgr = wfg + (size_t)(f * D);
                const float *wfur = wfu + (size_t)(f * D);
                float ag = 0.0f, au = 0.0f;
                for (int64_t c = 0; c < D; c++) {
                    float fn = ff_n[(size_t)c];
                    ag += wfgr[c] * fn;
                    au += wfur[c] * fn;
                }
                ff_act[(size_t)f] = zed_silu_f32(ag) * au;
            }
            float *xo = x_nxt.data() + (size_t)(i * D);
            for (int64_t r = 0; r < D; r++) {
                const float *wfdr = wfd + (size_t)(r * F);
                float ad = 0.0f;
                for (int64_t f = 0; f < F_use; f++) ad += wfdr[f] * ff_act[(size_t)f];
                xo[r] = x_mid[(size_t)r] + ad;
            }
        }
        x_cur.swap(x_nxt);

        /* ZP-06 (`psionic#1303`): Layer-2 prime-hashed `(2, 3)`-gram Engram conditional memory fusion
           (`@zealot_engram_l2_fwd` 1:1, clamping `t-1`/`t-2` across `doc_id` and `<|cand|>` boundaries). */
        if (cfg.enable_engram_layer2 && l == 2 && step_i == 2) {
            const int64_t K_eng = cfg.engram_n_heads;
            const int64_t E_eng = cfg.engram_d_emb;
            const int64_t R_eng = tpu_zealot_engram_rows(cfg);
            size_t eng_off = (size_t)(2 * V * D + D);
            const float *w_eng_tab = w_hd + eng_off; eng_off += (size_t)(R_eng * E_eng);
            const float *eng_rh    = w_hd + eng_off; eng_off += (size_t)D;
            const float *eng_rk    = w_hd + eng_off; eng_off += (size_t)D;
            const float *eng_wk    = w_hd + eng_off; eng_off += (size_t)(D * E_eng);
            const float *eng_wv    = w_hd + eng_off; eng_off += (size_t)(D * E_eng);
            const float *eng_wo    = w_hd + eng_off;

            std::vector<int32_t> eng_rows((size_t)(S_act * 2 * K_eng), 0);
            int64_t mod_arr[8] = {};
            for (int h = 0; h < 8; h++) mod_arr[h] = cfg.engram_moduli.e[h];
            (void)zeg_hash_packed_tokens(
                coax_v_s32{(int32_t *)tok, S_act},
                coax_v_s32{(int32_t *)doc, S_act},
                coax_v_s64{mod_arr, K_eng},
                coax_v_s32{eng_rows.data(), (int64_t)eng_rows.size()}
            );

            std::vector<float> mem_i((size_t)E_eng, 0.0f);
            std::vector<float> hn_i((size_t)D), kpre_i((size_t)D), kn_i((size_t)D), vg_i((size_t)D);
            const float inv_sqrt_d = 1.0f / sqrtf((float)D);
            for (int64_t i = 0; i < S_act; i++) {
                std::fill(mem_i.begin(), mem_i.end(), 0.0f);
                if (doc[i] > 0) {
                    const int32_t *rptr = eng_rows.data() + (size_t)(i * 2 * K_eng);
                    for (int64_t j = 0; j < 2 * K_eng; j++) {
                        int64_t ridx = (int64_t)rptr[j];
                        if (ridx >= 0 && ridx < R_eng) {
                            const float *erow = w_eng_tab + (size_t)(ridx * E_eng);
                            for (int64_t e = 0; e < E_eng; e++) mem_i[(size_t)e] += erow[e];
                        }
                    }
                }
                float *hi = x_cur.data() + (size_t)(i * D);
                zed_rmsnorm_f32(hi, eng_rh, D, hn_i.data());
                for (int64_t r = 0; r < D; r++) {
                    const float *wkr = eng_wk + (size_t)(r * E_eng);
                    float ak = 0.0f;
                    for (int64_t e = 0; e < E_eng; e++) ak += wkr[e] * mem_i[(size_t)e];
                    kpre_i[(size_t)r] = ak;
                }
                zed_rmsnorm_f32(kpre_i.data(), eng_rk, D, kn_i.data());
                float dot_hk = 0.0f;
                for (int64_t r = 0; r < D; r++) dot_hk += hn_i[(size_t)r] * kn_i[(size_t)r];
                float alpha = zed_sigmoid_f32(dot_hk * inv_sqrt_d);
                for (int64_t r = 0; r < D; r++) {
                    const float *wvr = eng_wv + (size_t)(r * E_eng);
                    float av = 0.0f;
                    for (int64_t e = 0; e < E_eng; e++) av += wvr[e] * mem_i[(size_t)e];
                    vg_i[(size_t)r] = alpha * av;
                }
                for (int64_t r = 0; r < D; r++) {
                    const float *wor = eng_wo + (size_t)(r * D);
                    float del = 0.0f;
                    for (int64_t c = 0; c < D; c++) del += wor[c] * vg_i[(size_t)c];
                    hi[r] += del;
                }
            }
        }
    }

    for (int64_t i = 0; i < S_act; i++) {
        zed_rmsnorm_f32(x_cur.data() + (size_t)(i * D), f_norm, D, x_fin_out + (size_t)(i * D));
    }
    if (S_act < S) {
        memset(x_fin_out + (size_t)(S_act * D), 0, (size_t)((S - S_act) * D) * sizeof(float));
    }
}

static inline void zed_cpu_forward_seq(
    const coax_t_TpuZealotTrainCfg &cfg,
    const float *w_tr,
    const float *w_hd,
    const int32_t *tok,
    const int32_t *doc,
    const int32_t *pos,
    int64_t S,
    int64_t window,
    int64_t rope_theta,
    float *x_fin_out
) {
    zed_cpu_forward_seq_tier(cfg, w_tr, w_hd, tok, doc, pos, S, window, rope_theta, cfg.d_ff, 1, x_fin_out);
}

/* Aggregate `K >= 1` checkpoint `ZedShardEvalVector` evaluations into `#authority`
   `ct_checkpoint_jump_quarantine` (`>= 5.0%` category-relative single-interval drop -> quarantine)
   and `ct_repo_bootstrap_bpb` (`95%` repository-cluster bootstrap CIs on `unfiltered_bpb` & `decontaminated_bpb`). */
static inline bool zed_compute_decontam_bpb(
    const std::vector<ZedShardEvalVector> &traj,
    uint64_t bootstrap_seed,
    ZedDecontamSummary &out
) {
    out = ZedDecontamSummary{};
    if (traj.empty()) return false;
    const ZedShardEvalVector &fin = traj.back();
    const size_t N = fin.bin_nats.size();
    if (N == 0 || fin.bin_utf8_bytes.size() != N || fin.bin_repo_ids.size() != N || fin.bin_categories.size() != N) {
        return false;
    }
    for (size_t k = 0; k < traj.size(); k++) {
        if (traj[k].bin_nats.size() != N || traj[k].bin_utf8_bytes.size() != N) return false;
    }

    /* Compact arbitrary repo_ids to dense `0 .. repo_count - 1` clusters with >= 1 byte each. */
    std::map<int32_t, int32_t> repo_remap;
    std::vector<int32_t> dense_repos(N, 0);
    for (size_t i = 0; i < N; i++) {
        int32_t raw_r = fin.bin_repo_ids[i];
        std::map<int32_t, int32_t>::iterator it = repo_remap.find(raw_r);
        if (it == repo_remap.end()) {
            int32_t nid = (int32_t)repo_remap.size();
            repo_remap[raw_r] = nid;
            dense_repos[i] = nid;
        } else {
            dense_repos[i] = it->second;
        }
    }
    const int64_t repo_count = (int64_t)repo_remap.size();

    out.quarantined_mask.assign(N, 0);
    out.min_exp_delta.assign(N, 1.0);
    int64_t q_cnt = 0;

    if (traj.size() >= 2) {
        const size_t K = traj.size();
        std::vector<double> loss_mat(K * N, 0.0);
        for (size_t k = 0; k < K; k++) {
            for (size_t i = 0; i < N; i++) {
                double bpb_ik = ct_utf8_bpb(traj[k].bin_nats[i], fin.bin_utf8_bytes[i]);
                loss_mat[k * N + i] = (bpb_ik > 1.0e-9) ? bpb_ik : 1.0e-9;
            }
        }
        std::vector<double> s_rat(N, 0.0), s_cat(N, 0.0);
        q_cnt = ct_checkpoint_jump_quarantine(
            coax_rv_f64{loss_mat.data(), (int64_t)loss_mat.size()},
            (int64_t)K,
            (int64_t)N,
            coax_rv_s32{fin.bin_categories.data(), (int64_t)N},
            coax_v_f64{s_rat.data(), (int64_t)N},
            coax_v_f64{s_cat.data(), (int64_t)N},
            coax_v_u8{out.quarantined_mask.data(), (int64_t)N},
            coax_v_f64{out.min_exp_delta.data(), (int64_t)N}
        );
        if (q_cnt < 0) return false;
        /* Guard extreme degenerate case where 100% of bins were quarantined */
        if ((size_t)q_cnt == N) {
            out.quarantined_mask.assign(N, 0);
            q_cnt = 0;
        }
    }

    const int64_t num_resamples = 1000;
    std::vector<double>  r_f64((size_t)(2 * repo_count), 0.0);
    std::vector<int64_t> r_i64((size_t)(2 * repo_count), 0);
    std::vector<double>  b_unf((size_t)num_resamples, 0.0);
    std::vector<double>  b_dec((size_t)num_resamples, 0.0);

    coax_t_CtDecontamBpbReport rep = ct_repo_bootstrap_bpb(
        coax_rv_f64{fin.bin_nats.data(), (int64_t)N},
        coax_rv_s64{fin.bin_utf8_bytes.data(), (int64_t)N},
        coax_rv_s32{dense_repos.data(), (int64_t)N},
        coax_rv_u8{out.quarantined_mask.data(), (int64_t)N},
        repo_count,
        num_resamples,
        bootstrap_seed,
        coax_v_f64{r_f64.data(), (int64_t)r_f64.size()},
        coax_v_s64{r_i64.data(), (int64_t)r_i64.size()},
        coax_v_f64{b_unf.data(), num_resamples},
        coax_v_f64{b_dec.data(), num_resamples}
    );
    if (!rep.ok) return false;

    int64_t min_ts = 0, max_ts = 0;
    for (size_t i = 0; i < fin.bin_min_ts.size(); i++) {
        if (fin.bin_min_ts[i] > 0 && (min_ts == 0 || fin.bin_min_ts[i] < min_ts)) min_ts = fin.bin_min_ts[i];
        if (fin.bin_max_ts[i] > max_ts) max_ts = fin.bin_max_ts[i];
    }

    out.ok = true;
    out.num_checkpoints = (int64_t)traj.size();
    out.total_bins = rep.total_items;
    out.quarantined_bins = rep.quarantined_items;
    out.repo_count = rep.repo_count;
    out.min_commit_ts = min_ts;
    out.max_commit_ts = max_ts;
    out.mean_nll = fin.mean_nll;
    out.ppl = fin.ppl;
    out.unfiltered_bpb = rep.unfiltered_bpb;
    out.unfiltered_ci95_lo = rep.unfiltered_ci95_lo;
    out.unfiltered_ci95_hi = rep.unfiltered_ci95_hi;
    out.decontaminated_bpb = rep.decontaminated_bpb;
    out.decontaminated_ci95_lo = rep.decontaminated_ci95_lo;
    out.decontaminated_ci95_hi = rep.decontaminated_ci95_hi;
    out.exit_code_acc = fin.exit_code_acc;
    out.diag_acc = fin.diag_acc;
    return true;
}

#endif /* PSIONIC_ZEALOT_EVAL_DECONTAM_H_ */
