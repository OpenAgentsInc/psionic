/* SYB-01 (`psionic#1282`): Device-fingerprinted roofline microprobe cache
   (`~/.openagents/cache/psionic-roofline.json` or `PSIONIC_ROOFLINE_CACHE_PATH`)
   and `/server_info` JSON formatter bridging `#authority` `roofline-ceiling.coax`. */
#ifndef PSIONIC_ROOFLINE_CACHE_H
#define PSIONIC_ROOFLINE_CACHE_H

#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#include <process.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

typedef struct {
    int     valid;
    char    source[32];         /* "probed", "cached", or "fallback" */
    char    backend[32];        /* "psionic-metal" or "psionic-cuda" */
    char    device_name[128];
    char    gemm_source[32];
    int64_t copy_bytes;
    int64_t usable_gpu_bytes;
    double  bandwidth_gbs;
    double  peak_tflops_4k;
    double  sustained_tflops_8k;
    double  probe_ms;
} PsionicRooflineHwProfile;

typedef struct {
    int64_t dense_trunk_bytes;
    int64_t target_lm_head_bytes;
    int64_t routed_expert_bytes;
    int64_t n_experts;
    int64_t top_k;
    int64_t kv_bytes_per_token;
    int64_t recurrent_gdn_state_bytes;
    int64_t draft_layer_bytes;
    int64_t draft_vocab_head_bytes;
    int64_t active_linear_params;
    int64_t n_qsa_layers;
    int64_t n_heads;
    int64_t head_dim;
    int64_t wy64_gdn_flops_per_token;
    int64_t static_gpu_weights_bytes;
    int64_t full_ctx_tokens;
} PsionicRooflineModelIn;

typedef struct {
    int     ok;
    int64_t moe_union_ppb;
    int64_t verify_bytes;
    int64_t draft_bytes;
    int64_t step_bytes;
    int64_t c1_step_bytes;
    int64_t ceiling_c1_milli_tok_s;
    int64_t ceiling_cn_milli_tok_s;
    int64_t flops_per_tok_4k;
    int64_t flops_per_tok_32k;
    int64_t ceiling_prefill_4k_tok_s;
    int64_t ceiling_prefill_32k_tok_s;
    int64_t ttft_floor_short_us;
    int64_t warm_startup_floor_ms;
    int64_t per_slot_state_bytes;
    int64_t max_full_ctx_slots;
    int64_t pct_of_c1_ceiling_permille;
} PsionicRooflineComputed;

static inline void ps_rc_mkdir_one(const char *p) {
#ifdef _WIN32
    (void)_mkdir(p);
#else
    (void)mkdir(p, 0700);
#endif
}

/* Heap-allocated path resolver (keeps caller stack frames tiny for check_stack_bounds.sh). */
static inline char *ps_rc_resolve_cache_path(int ensure_dirs) {
    const char *ov = getenv("PSIONIC_ROOFLINE_CACHE_PATH");
    if (ov && ov[0]) {
        size_t n = strlen(ov);
        char *dup = (char *)malloc(n + 1u);
        if (dup) memcpy(dup, ov, n + 1u);
        return dup;
    }
#ifdef _WIN32
    const char *home = getenv("USERPROFILE");
    if (!home || !home[0]) home = getenv("LOCALAPPDATA");
    const char sep = '\\';
#else
    const char *home = getenv("HOME");
    const char sep = '/';
#endif
    if (!home || !home[0]) return NULL;
    size_t hlen = strlen(home);
    char *buf = (char *)malloc(hlen + 64u);
    if (!buf) return NULL;
    if (ensure_dirs) {
        snprintf(buf, hlen + 64u, "%s%c.openagents", home, sep);
        ps_rc_mkdir_one(buf);
        snprintf(buf, hlen + 64u, "%s%c.openagents%ccache", home, sep, sep);
        ps_rc_mkdir_one(buf);
    }
    snprintf(buf, hlen + 64u, "%s%c.openagents%ccache%cpsionic-roofline.json", home, sep, sep, sep);
    return buf;
}

static inline int ps_rc_json_extract_str(const char *json, const char *key, char *out, size_t cap) {
    if (!json || !key || !out || cap == 0) return 0;
    out[0] = '\0';
    char pat[64];
    int pn = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return 0;
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += pn;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '"') return 0;
    p++;
    size_t w = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (w + 1u < cap) out[w++] = *p;
        p++;
    }
    out[w] = '\0';
    return *p == '"' ? 1 : 0;
}

static inline int ps_rc_json_extract_num(const char *json, const char *key, double *out) {
    if (!json || !key || !out) return 0;
    char pat[64];
    int pn = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return 0;
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += pn;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    char *ep = NULL;
    double v = strtod(p, &ep);
    if (!ep || ep == p || !isfinite(v)) return 0;
    *out = v;
    return 1;
}

static inline void ps_rc_append_escaped(char *dst, size_t cap, size_t *pos, const char *s) {
    if (!dst || cap == 0 || !pos) return;
    if (*pos + 2u >= cap) return;
    dst[(*pos)++] = '"';
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            if (*pos + 8u >= cap) break;
            unsigned char c = *p;
            if (c == '"' || c == '\\') {
                dst[(*pos)++] = '\\';
                dst[(*pos)++] = (char)c;
            } else if (c >= 0x20u) {
                dst[(*pos)++] = (char)c;
            }
        }
    }
    if (*pos + 1u < cap) dst[(*pos)++] = '"';
    dst[*pos] = '\0';
}

static inline int psionic_roofline_cache_read(const char *backend, const char *device_name,
                                              PsionicRooflineHwProfile *out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    char *path = ps_rc_resolve_cache_path(0);
    if (!path) return 0;
    FILE *f = fopen(path, "rb");
    free(path);
    if (!f) return 0;
    char *raw = (char *)calloc(1, 8192u);
    if (!raw) { fclose(f); return 0; }
    size_t n = fread(raw, 1, 8191u, f);
    fclose(f);
    raw[n] = '\0';

    char c_bn[32] = {0}, c_dev[128] = {0}, c_gs[32] = {0};
    double bw = 0.0, pk4 = 0.0, sus8 = 0.0, cp_b = 0.0, ug_b = 0.0, p_ms = 0.0;
    int ok = ps_rc_json_extract_str(raw, "backend", c_bn, sizeof(c_bn)) &&
             ps_rc_json_extract_str(raw, "device_name", c_dev, sizeof(c_dev)) &&
             ps_rc_json_extract_num(raw, "bandwidth_gbs", &bw) &&
             ps_rc_json_extract_num(raw, "peak_tflops_4k", &pk4) &&
             ps_rc_json_extract_num(raw, "sustained_tflops_8k", &sus8);
    (void)ps_rc_json_extract_str(raw, "gemm_source", c_gs, sizeof(c_gs));
    (void)ps_rc_json_extract_num(raw, "copy_bytes", &cp_b);
    (void)ps_rc_json_extract_num(raw, "usable_gpu_bytes", &ug_b);
    (void)ps_rc_json_extract_num(raw, "probe_ms", &p_ms);
    free(raw);

    if (!ok || !(bw > 0.0) || !(sus8 > 0.0)) return 0;
    if (backend && backend[0] && strcmp(c_bn, backend) != 0) return 0;
    if (device_name && device_name[0] && strcmp(c_dev, device_name) != 0) return 0;

    out->valid = 1;
    snprintf(out->source, sizeof(out->source), "cached");
    snprintf(out->backend, sizeof(out->backend), "%s", c_bn);
    snprintf(out->device_name, sizeof(out->device_name), "%s", c_dev);
    snprintf(out->gemm_source, sizeof(out->gemm_source), "%s", c_gs[0] ? c_gs : "cached");
    out->copy_bytes          = (cp_b > 0.0) ? (int64_t)cp_b : 1073741824LL;
    out->usable_gpu_bytes    = (ug_b > 0.0) ? (int64_t)ug_b : 0;
    out->bandwidth_gbs       = bw;
    out->peak_tflops_4k      = pk4 > 0.0 ? pk4 : sus8;
    out->sustained_tflops_8k = sus8;
    out->probe_ms            = p_ms > 0.0 ? p_ms : 0.0;
    return 1;
}

static inline int psionic_roofline_cache_write(const PsionicRooflineHwProfile *prof) {
    if (!prof || !prof->valid || !(prof->bandwidth_gbs > 0.0) || !(prof->sustained_tflops_8k > 0.0)) return -1;
    char *path = ps_rc_resolve_cache_path(1);
    if (!path) return -1;
    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + 32u);
    char *json = (char *)malloc(2048u);
    if (!tmp || !json) {
        free(path); free(tmp); free(json);
        return -1;
    }
#ifdef _WIN32
    unsigned long pid = (unsigned long)_getpid();
#else
    unsigned long pid = (unsigned long)getpid();
#endif
    snprintf(tmp, plen + 32u, "%s.tmp.%lu", path, pid);

    size_t pos = 0;
    int n0 = snprintf(json, 2048u, "{\"schema_version\":1,\"backend\":");
    if (n0 > 0) pos = (size_t)n0;
    ps_rc_append_escaped(json, 2048u, &pos, prof->backend);
    pos += (size_t)snprintf(json + pos, 2048u - pos, ",\"device_name\":");
    ps_rc_append_escaped(json, 2048u, &pos, prof->device_name);
    pos += (size_t)snprintf(json + pos, 2048u - pos, ",\"gemm_source\":");
    ps_rc_append_escaped(json, 2048u, &pos, prof->gemm_source);
    pos += (size_t)snprintf(json + pos, 2048u - pos,
                            ",\"copy_bytes\":%" PRId64 ",\"usable_gpu_bytes\":%" PRId64
                            ",\"bandwidth_gbs\":%.3f,\"peak_tflops_4k\":%.3f"
                            ",\"sustained_tflops_8k\":%.3f,\"probe_ms\":%.2f}\n",
                            prof->copy_bytes, prof->usable_gpu_bytes,
                            prof->bandwidth_gbs, prof->peak_tflops_4k,
                            prof->sustained_tflops_8k, prof->probe_ms);

    int rc = -1;
    FILE *f = fopen(tmp, "wb");
    if (f) {
        if (fwrite(json, 1, pos, f) == pos && fclose(f) == 0) {
#ifdef _WIN32
            (void)remove(path);
#endif
            if (rename(tmp, path) == 0) rc = 0;
            else (void)remove(tmp);
        } else {
            fclose(f);
            (void)remove(tmp);
        }
    }
    free(path);
    free(tmp);
    free(json);
    return rc;
}

static inline void psionic_roofline_fill_fallback_hw(const char *backend, const char *device_name,
                                                     int apple_family, int sm_major, int sm_minor,
                                                     int64_t usable_gpu_bytes,
                                                     PsionicRooflineHwProfile *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->valid = 1;
    snprintf(out->source, sizeof(out->source), "fallback");
    snprintf(out->backend, sizeof(out->backend), "%s", (backend && backend[0]) ? backend : "unknown");
    snprintf(out->device_name, sizeof(out->device_name), "%s", (device_name && device_name[0]) ? device_name : "unknown");
    snprintf(out->gemm_source, sizeof(out->gemm_source), "arch_estimate");
    out->usable_gpu_bytes = usable_gpu_bytes > 0 ? usable_gpu_bytes : (int64_t)17179869184LL;
    int64_t gib = out->usable_gpu_bytes / 1073741824LL;
    if (backend && strstr(backend, "metal") != NULL) {
        if (apple_family >= 10) {
            out->bandwidth_gbs       = (gib >= 64) ? 614.0 : ((gib >= 32) ? 307.0 : 153.0);
            out->peak_tflops_4k      = (gib >= 64) ? 50.0  : ((gib >= 32) ? 28.0  : 16.0);
            out->sustained_tflops_8k = (gib >= 64) ? 26.0  : ((gib >= 32) ? 18.0  : 12.0);
        } else {
            out->bandwidth_gbs       = (gib >= 64) ? 546.0 : ((gib >= 32) ? 273.0 : 120.0);
            out->peak_tflops_4k      = (gib >= 64) ? 28.0  : ((gib >= 32) ? 16.0  : 10.0);
            out->sustained_tflops_8k = (gib >= 64) ? 22.0  : ((gib >= 32) ? 14.0  : 8.0);
        }
    } else {
        if (sm_major == 9) {
            out->bandwidth_gbs       = 2977.0;
            out->peak_tflops_4k      = 780.0;
            out->sustained_tflops_8k = 680.0;
        } else if (sm_major >= 10) {
            out->bandwidth_gbs       = (gib >= 80) ? 1790.0 : 1200.0;
            out->peak_tflops_4k      = (gib >= 80) ? 450.0  : 280.0;
            out->sustained_tflops_8k = (gib >= 80) ? 380.0  : 240.0;
        } else if (sm_major == 8 && sm_minor == 0) {
            out->bandwidth_gbs       = 1935.0;
            out->peak_tflops_4k      = 312.0;
            out->sustained_tflops_8k = 275.0;
        } else if (sm_major == 8 && sm_minor == 9) {
            out->bandwidth_gbs       = (gib >= 40) ? 860.0 : 716.0;
            out->peak_tflops_4k      = 190.0;
            out->sustained_tflops_8k = 165.0;
        } else {
            out->bandwidth_gbs       = 500.0;
            out->peak_tflops_4k      = 90.0;
            out->sustained_tflops_8k = 75.0;
        }
    }
}

static inline PsionicRooflineComputed psionic_roofline_compute(const PsionicRooflineModelIn *m,
                                                               const PsionicRooflineHwProfile *hw,
                                                               int fast_int8_prefill,
                                                               int draft_k,
                                                               int n_slots,
                                                               int ctx_tokens,
                                                               int expected_accept_milli,
                                                               int64_t observed_c1_milli_tok_s) {
    PsionicRooflineComputed out;
    memset(&out, 0, sizeof(out));
    if (!m || !hw || !hw->valid) return out;
    int64_t bw_mbs = (int64_t)llround(hw->bandwidth_gbs * 1000.0);
    int64_t pk_gf  = (int64_t)llround(hw->peak_tflops_4k * 1000.0);
    int64_t sus_gf = (int64_t)llround(hw->sustained_tflops_8k * 1000.0);
    if (bw_mbs < 1) bw_mbs = 1;
    if (pk_gf < 1)  pk_gf  = 1;
    if (sus_gf < 1) sus_gf = 1;
    int64_t ug = hw->usable_gpu_bytes > 0 ? hw->usable_gpu_bytes : (m->static_gpu_weights_bytes + 4294967296LL);
    if (draft_k < 0) draft_k = 0;
    if (draft_k > 64) draft_k = 64;
    if (n_slots < 1) n_slots = 1;
    if (n_slots > 1024) n_slots = 1024;
    if (ctx_tokens < 0) ctx_tokens = 0;
    int max_acc = (draft_k + 1) * 1000;
    if (expected_accept_milli < 1000) expected_accept_milli = 1000;
    if (expected_accept_milli > max_acc) expected_accept_milli = max_acc;
    if (observed_c1_milli_tok_s < 0) observed_c1_milli_tok_s = 0;

#if defined(QWEN4_HAS_COAX_BUNDLE) || defined(PSIONIC_HAS_ROOFLINE_COAX)
    coax_t_RcModelSpec cm;
    memset(&cm, 0, sizeof(cm));
    cm.dense_trunk_bytes         = m->dense_trunk_bytes;
    cm.target_lm_head_bytes      = m->target_lm_head_bytes;
    cm.routed_expert_bytes       = m->routed_expert_bytes;
    cm.n_experts                 = m->n_experts;
    cm.top_k                     = m->top_k;
    cm.kv_bytes_per_token        = m->kv_bytes_per_token;
    cm.recurrent_gdn_state_bytes = m->recurrent_gdn_state_bytes;
    cm.draft_layer_bytes         = m->draft_layer_bytes;
    cm.draft_vocab_head_bytes    = m->draft_vocab_head_bytes;
    cm.active_linear_params      = m->active_linear_params;
    cm.n_qsa_layers              = m->n_qsa_layers;
    cm.n_heads                   = m->n_heads;
    cm.head_dim                  = m->head_dim;
    cm.wy64_gdn_flops_per_token  = m->wy64_gdn_flops_per_token;
    cm.static_gpu_weights_bytes  = m->static_gpu_weights_bytes;
    cm.full_ctx_tokens           = m->full_ctx_tokens;

    coax_t_RcHardwareSpec chw;
    memset(&chw, 0, sizeof(chw));
    chw.measured_bw_mbs             = bw_mbs;
    chw.measured_peak_gflops_4k     = pk_gf;
    chw.measured_sustained_gflops_8k= sus_gf;
    chw.usable_gpu_bytes            = ug;
    chw.fast_int8_prefill           = fast_int8_prefill != 0;

    coax_t_RcEvalSpec cev;
    memset(&cev, 0, sizeof(cev));
    cev.draft_k                 = (int64_t)draft_k;
    cev.n_slots                 = (int64_t)n_slots;
    cev.ctx_tokens              = (int64_t)ctx_tokens;
    cev.expected_accept_milli   = (int64_t)expected_accept_milli;
    cev.observed_c1_milli_tok_s = observed_c1_milli_tok_s;

    coax_t_RcReport r = rc_compute_ceilings(cm, chw, cev);
    if (r.status == 0) {
        out.ok                         = 1;
        out.moe_union_ppb              = r.moe_union_ppb;
        out.verify_bytes               = r.verify_bytes;
        out.draft_bytes                = r.draft_bytes;
        out.step_bytes                 = r.step_bytes;
        out.c1_step_bytes              = r.c1_step_bytes;
        out.ceiling_c1_milli_tok_s     = r.ceiling_c1_milli_tok_s;
        out.ceiling_cn_milli_tok_s     = r.ceiling_cn_milli_tok_s;
        out.flops_per_tok_4k           = r.flops_per_tok_4k;
        out.flops_per_tok_32k          = r.flops_per_tok_32k;
        out.ceiling_prefill_4k_tok_s   = r.ceiling_prefill_4k_tok_s;
        out.ceiling_prefill_32k_tok_s  = r.ceiling_prefill_32k_tok_s;
        out.ttft_floor_short_us        = r.ttft_floor_short_us;
        out.warm_startup_floor_ms      = r.warm_startup_floor_ms;
        out.per_slot_state_bytes       = r.per_slot_state_bytes;
        out.max_full_ctx_slots         = r.max_full_ctx_slots;
        out.pct_of_c1_ceiling_permille = r.pct_of_c1_ceiling_permille;
    }
#else
    /* Standalone C unit-test fallback when compiled without Coax bundle. */
    double u_cn = (m->n_experts > 0 && m->top_k > 0)
                      ? (1.0 - pow(1.0 - (double)m->top_k / (double)m->n_experts, (double)((draft_k + 1) * n_slots)))
                      : 0.0;
    double u_c1 = (m->n_experts > 0 && m->top_k > 0)
                      ? (1.0 - pow(1.0 - (double)m->top_k / (double)m->n_experts, (double)(draft_k + 1)))
                      : 0.0;
    int64_t st_one = m->kv_bytes_per_token * (int64_t)ctx_tokens + 2LL * m->recurrent_gdn_state_bytes;
    int64_t d_one  = m->draft_layer_bytes + m->draft_vocab_head_bytes;
    int64_t ver_cn = m->dense_trunk_bytes + m->target_lm_head_bytes + (int64_t)(u_cn * (double)m->routed_expert_bytes) + (int64_t)n_slots * st_one;
    int64_t drf_cn = (int64_t)(draft_k * n_slots) * d_one;
    int64_t stp_cn = ver_cn + drf_cn;
    int64_t ver_c1 = m->dense_trunk_bytes + m->target_lm_head_bytes + (int64_t)(u_c1 * (double)m->routed_expert_bytes) + st_one;
    int64_t stp_c1 = ver_c1 + (int64_t)draft_k * d_one;
    if (stp_c1 <= 0) stp_c1 = 1;
    if (stp_cn <= 0) stp_cn = 1;
    double bw_bs = (double)bw_mbs * 1e6;
    out.ok                        = 1;
    out.moe_union_ppb             = (int64_t)(u_cn * 1e9);
    out.verify_bytes              = ver_cn;
    out.draft_bytes               = drf_cn;
    out.step_bytes                = stp_cn;
    out.c1_step_bytes             = stp_c1;
    out.ceiling_c1_milli_tok_s    = (int64_t)((bw_bs * (double)expected_accept_milli) / (double)stp_c1);
    out.ceiling_cn_milli_tok_s    = (int64_t)((bw_bs * (double)(expected_accept_milli * n_slots)) / (double)stp_cn);
    int64_t attn_base = m->n_qsa_layers * m->n_heads * m->head_dim;
    out.flops_per_tok_4k          = 2LL * m->active_linear_params + attn_base * 8192LL  + m->wy64_gdn_flops_per_token;
    out.flops_per_tok_32k         = 2LL * m->active_linear_params + attn_base * 65536LL + m->wy64_gdn_flops_per_token;
    int64_t f64                   = 2LL * m->active_linear_params + attn_base * 128LL   + m->wy64_gdn_flops_per_token;
    double tc = fast_int8_prefill ? 1e9 : 5e8;
    out.ceiling_prefill_4k_tok_s  = out.flops_per_tok_4k  > 0 ? (int64_t)(((double)sus_gf * tc) / (double)out.flops_per_tok_4k)  : 0;
    out.ceiling_prefill_32k_tok_s = out.flops_per_tok_32k > 0 ? (int64_t)(((double)sus_gf * tc) / (double)out.flops_per_tok_32k) : 0;
    double eff_mf = (double)sus_gf * (fast_int8_prefill ? 1000.0 : 500.0);
    out.ttft_floor_short_us       = (eff_mf > 0.0 ? (int64_t)((64.0 * (double)f64) / eff_mf) : 0) + (stp_c1 / bw_mbs);
    out.warm_startup_floor_ms     = m->static_gpu_weights_bytes / (bw_mbs * 1000LL);
    out.per_slot_state_bytes      = m->kv_bytes_per_token * m->full_ctx_tokens + m->recurrent_gdn_state_bytes;
    out.max_full_ctx_slots        = (ug > m->static_gpu_weights_bytes && out.per_slot_state_bytes > 0)
                                        ? ((ug - m->static_gpu_weights_bytes) / out.per_slot_state_bytes)
                                        : 0;
    if (out.max_full_ctx_slots > 1024) out.max_full_ctx_slots = 1024;
    out.pct_of_c1_ceiling_permille = (out.ceiling_c1_milli_tok_s > 0)
                                         ? ((observed_c1_milli_tok_s * 1000LL) / out.ceiling_c1_milli_tok_s)
                                         : 0;
#endif
    return out;
}

static inline size_t psionic_roofline_format_json_obj(char *dst, size_t cap,
                                                      const PsionicRooflineHwProfile *hw,
                                                      const PsionicRooflineComputed *rc,
                                                      int64_t observed_c1_milli_tok_s) {
    if (!dst || cap == 0) return 0;
    if (!hw || !hw->valid || !rc || !rc->ok) {
        int n = snprintf(dst, cap, "null");
        return (n > 0 && (size_t)n < cap) ? (size_t)n : 0;
    }
    size_t pos = 0;
    pos += (size_t)snprintf(dst + pos, cap - pos, "{\"source\":");
    ps_rc_append_escaped(dst, cap, &pos, hw->source);
    pos += (size_t)snprintf(dst + pos, cap - pos, ",\"gemm_source\":");
    ps_rc_append_escaped(dst, cap, &pos, hw->gemm_source);
    double obs_c1 = observed_c1_milli_tok_s > 0 ? ((double)observed_c1_milli_tok_s / 1000.0) : 0.0;
    double pct = (double)rc->pct_of_c1_ceiling_permille / 10.0;
    pos += (size_t)snprintf(
        dst + pos, cap - pos,
        ",\"bandwidth_gbs\":%.2f,\"peak_tflops_4k\":%.2f,\"sustained_tflops\":%.2f,\"sustained_tflops_8k\":%.2f"
        ",\"moe_union\":%.6f,\"verify_bytes\":%" PRId64 ",\"draft_bytes\":%" PRId64
        ",\"step_bytes\":%" PRId64 ",\"c1_step_bytes\":%" PRId64
        ",\"ceiling_c1_tok_s\":%.2f,\"ceiling_cN_tok_s\":%.2f"
        ",\"ceiling_prefill_4k_tok_s\":%" PRId64 ",\"ceiling_prefill_32k_tok_s\":%" PRId64
        ",\"ttft_floor_short_ms\":%.3f,\"warm_startup_floor_ms\":%" PRId64
        ",\"per_slot_state_bytes\":%" PRId64 ",\"max_full_ctx_slots\":%" PRId64
        ",\"last_c1_tok_s\":%.2f,\"pct_of_c1_ceiling\":%.1f,\"pct_of_ceiling\":%.1f}",
        hw->bandwidth_gbs, hw->peak_tflops_4k, hw->sustained_tflops_8k, hw->sustained_tflops_8k,
        (double)rc->moe_union_ppb / 1e9, rc->verify_bytes, rc->draft_bytes,
        rc->step_bytes, rc->c1_step_bytes,
        (double)rc->ceiling_c1_milli_tok_s / 1000.0, (double)rc->ceiling_cn_milli_tok_s / 1000.0,
        rc->ceiling_prefill_4k_tok_s, rc->ceiling_prefill_32k_tok_s,
        (double)rc->ttft_floor_short_us / 1000.0, rc->warm_startup_floor_ms,
        rc->per_slot_state_bytes, rc->max_full_ctx_slots,
        obs_c1, pct, pct);
    return pos < cap ? pos : (cap - 1u);
}

#endif /* PSIONIC_ROOFLINE_CACHE_H */
