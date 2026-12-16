/* Firm reason: 5 (pure-C11 model.safetensors.index.json + multi-shard safetensors header
   parser, exact F8_E4M3/UE8M0/FP4/BF16/F32 tensor validator, and zero-copy mmap Host 4-Gram
   Engram gather routine for deepseek-ai/DeepSeek-V4.1-Flash-1214 (and 1017); zero Python). */
#define _POSIX_C_SOURCE 200809L
#include "tpu-deepseek-loader.h"
#include "tpu-gcs-peer.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Pinned DeepSeek-V4.1-Flash-1214 Engram hash multipliers (from inference/engram.py &
   psionic/fixtures/deepseek/engram-constants.coax for layers {1, 14}, compressed_vocab=99092). */
static const uint64_t kV41EngramMult[2][4] = {
    {76632096046245ULL, 4839876093313ULL, 35959672319349ULL, 73987337458391ULL},
    {67716810739261ULL, 51510806800915ULL, 30921347202721ULL, 82619226485591ULL}
};

static const float kFp4E2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/* Precomputed 65,536-entry (ue8m0_scale << 8 | f8_e4m3_code) -> BF16 LUT (192 KiB total, L2-resident). */
static pthread_once_t g_engram_lut_once = PTHREAD_ONCE_INIT;
static uint16_t g_f8_ue8m0_bf16[65536];
static uint8_t g_f8_ue8m0_bad[65536];
static uint8_t g_fp4_bias6_f8[256][16];
static uint8_t g_fp4_bias6_ovf[256][16];

static void ds_loader_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool ds_f32_to_bf16_rne(float x, uint16_t *out_bits) {
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) >= 0x7F800000u) return false;
    uint64_t rounded = ((uint64_t)bits + 32767ULL + (uint64_t)((bits >> 16) & 1u)) >> 16;
    if ((rounded & 0x7FFFu) >= 0x7F80u) return false;
    *out_bits = (uint16_t)rounded;
    return true;
}

static double ds_ue8m0_to_f64(uint8_t scale, bool *ok) {
    if (scale == 255u) {
        *ok = false;
        return 0.0;
    }
    *ok = true;
    uint64_t exp_bits = ((uint64_t)scale + 896ULL) << 52;
    double d = 0.0;
    memcpy(&d, &exp_bits, sizeof(d));
    return d;
}

static double ds_e4m3_mag_f64(uint8_t code7) {
    int exp = (int)(code7 >> 3);
    int frac = (int)(code7 & 7u);
    if (exp == 0) {
        return (double)frac / 512.0;
    }
    uint64_t pow2_bits = ((uint64_t)exp + 1016ULL) << 52;
    double p2 = 0.0;
    memcpy(&p2, &pow2_bits, sizeof(p2));
    return (1.0 + (double)frac / 8.0) * p2;
}

bool pt_deepseek_f8e4m3_ue8m0_to_bf16(uint8_t f8_code, uint8_t ue8m0_scale, uint16_t *out_bf16) {
    if (!out_bf16) return false;
    bool sc_ok = false;
    double sc = ds_ue8m0_to_f64(ue8m0_scale, &sc_ok);
    if (!sc_ok) return false;
    uint8_t mag_code = (uint8_t)(f8_code & 0x7Fu);
    if (mag_code == 0x7Fu) return false; /* IEEE / FN E4M3 NaN */
    double val = ds_e4m3_mag_f64(mag_code) * sc;
    if (val >= 3.402823669209385e38) return false; /* >= 2^128 overflows F32 */
    if ((f8_code & 0x80u) != 0) val = -val;
    return ds_f32_to_bf16_rne((float)val, out_bf16);
}

bool pt_deepseek_fp4e2m1_ue8m0_to_f32(uint8_t nibble, uint8_t ue8m0_scale, float *out_f32) {
    if (!out_f32 || nibble >= 16u) return false;
    bool sc_ok = false;
    double sc = ds_ue8m0_to_f64(ue8m0_scale, &sc_ok);
    if (!sc_ok) return false;
    double mag = fabs((double)kFp4E2M1Lut[nibble]) * sc;
    if (mag >= 3.402823669209385e38) return false;
    float res = (float)mag;
    if ((nibble & 8u) != 0) res = -res;
    *out_f32 = res;
    return true;
}

static uint8_t ds_mxfp4_to_f8e5m2_bias6(uint8_t nibble, uint8_t ue8m0_scale, uint8_t *ovf) {
    static const int8_t de_tab[8] = {0, -1, 0, 0, 1, 1, 2, 2};
    static const uint8_t m_tab[8] = {0,  0, 0, 2, 0, 2, 0, 2};
    uint8_t mag = nibble & 7u;
    if (mag == 0u || ue8m0_scale == 0u) return 0u;
    uint8_t sign = (uint8_t)((nibble & 8u) << 4);
    int be = (int)ue8m0_scale - 106 + (int)de_tab[mag];
    uint8_t m = m_tab[mag];
    if (be >= 1 && be <= 30) return (uint8_t)(sign | ((uint8_t)be << 2) | m);
    if (be == 0) return (uint8_t)(sign | (m == 0u ? 2u : 3u));
    if (be == -1) return (uint8_t)(sign | (m == 0u ? 1u : 2u));
    if (be < -1) return 0u;
    if (ovf) *ovf = 1u;
    return (uint8_t)(sign | (30u << 2) | 3u);
}

static void init_engram_lut_once(void) {
    for (uint32_t sc = 0; sc < 256u; sc++) {
        for (uint32_t c = 0; c < 256u; c++) {
            uint32_t idx = (sc << 8) | c;
            uint16_t bf = 0;
            if (pt_deepseek_f8e4m3_ue8m0_to_bf16((uint8_t)c, (uint8_t)sc, &bf)) {
                g_f8_ue8m0_bf16[idx] = bf;
                g_f8_ue8m0_bad[idx] = 0u;
            } else {
                g_f8_ue8m0_bf16[idx] = 0u;
                g_f8_ue8m0_bad[idx] = 1u;
            }
        }
        for (uint32_t n = 0; n < 16u; n++) {
            uint8_t ov = 0u;
            g_fp4_bias6_f8[sc][n] = ds_mxfp4_to_f8e5m2_bias6((uint8_t)n, (uint8_t)sc, &ov);
            g_fp4_bias6_ovf[sc][n] = ov;
        }
    }
}

void pt_deepseek_v41_default_config(PtDeepseekLoaderConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->vocab = 129280;
    cfg->hidden = 5120;
    cfg->n_layers = 40;
    cfg->q_heads = 64;
    cfg->kv_heads = 1;
    cfg->head_dim = 512;
    cfg->qk_rope_dim = 64;
    cfg->q_lora = 1280;
    cfg->o_lora = 1024;
    cfg->o_groups = 8;
    cfg->experts = 384;
    cfg->top_k = 6;
    cfg->moe_inter = 2304;
    cfg->hc_mult = 4;
    cfg->index_heads = 32;
    cfg->index_dim = 128;
    cfg->engram_layers[0] = 1;
    cfg->engram_layers[1] = 14;
    cfg->engram_rows[0] = 384006168LL;
    cfg->engram_rows[1] = 384016682LL;
    cfg->engram_vocab_size = 16000000LL;
    cfg->engram_compressed_vocab = 99092LL;
    cfg->engram_max_ngram = 4;
    cfg->engram_heads = 8;
    cfg->engram_dim = 256;
    cfg->engram_pad_id = 2;
    cfg->dspark_layers = 3;
    cfg->dspark_experts = 128;
    cfg->dspark_top_k = 3;
    cfg->dspark_targets = 3;
    cfg->dspark_markov_rank = 256;
    cfg->quant_block = 32;
    cfg->require_complete_backbone = true;
}

static bool ds_is_prime_i64(int64_t n) {
    if (n < 2) return false;
    if ((n & 1) == 0) return n == 2;
    for (int64_t d = 3; d <= n / d; d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

static bool ds_prime_seen(const int64_t *seen, int count, int64_t p) {
    for (int i = 0; i < count; i++) {
        if (seen[i] == p) return true;
    }
    return false;
}

PtStatus pt_deepseek_engram_derive_layout(const PtDeepseekLoaderConfig *cfg,
                                          int64_t out_primes[2][24],
                                          int64_t out_offsets[2][24],
                                          int64_t out_rows[2]) {
    if (!cfg || !out_primes || !out_offsets || !out_rows) return PT_ARGUMENT;
    if (cfg->engram_max_ngram != 4 || cfg->engram_heads != 8 || cfg->engram_vocab_size < 2) {
        return PT_ARGUMENT;
    }
    int64_t seen[48];
    int seen_n = 0;
    for (int l = 0; l < 2; l++) {
        int64_t cum = 0;
        for (int ord = 0; ord < 3; ord++) {
            int64_t cur = cfg->engram_vocab_size - 1;
            for (int h = 0; h < 8; h++) {
                int64_t cand = cur + 1;
                while (!ds_is_prime_i64(cand) || ds_prime_seen(seen, seen_n, cand)) {
                    cand++;
                }
                cur = cand;
                seen[seen_n++] = cand;
                int slot = ord * 8 + h;
                out_primes[l][slot] = cand;
                out_offsets[l][slot] = cum;
                cum += cand;
            }
        }
        out_rows[l] = cum;
    }
    return PT_OK;
}

/* ---- Minimal Zero-Allocation JSON Scanner for Index & Safetensors Headers ---- */

typedef struct {
    const char *s;
    size_t n;
    size_t p;
} DsScan;

static void scan_ws(DsScan *sc) {
    while (sc->p < sc->n) {
        char c = sc->s[sc->p];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') sc->p++;
        else break;
    }
}

static bool scan_str(DsScan *sc, char *out, size_t cap) {
    scan_ws(sc);
    if (sc->p >= sc->n || sc->s[sc->p] != '"') return false;
    sc->p++;
    size_t w = 0;
    while (sc->p < sc->n) {
        char c = sc->s[sc->p++];
        if (c == '"') {
            if (out && cap > 0) out[w < cap ? w : (cap - 1)] = '\0';
            return out == NULL || w < cap;
        }
        if (c == '\\') {
            if (sc->p >= sc->n) return false;
            char e = sc->s[sc->p++];
            if (e == 'u') {
                if (sc->p + 4 > sc->n) return false;
                sc->p += 4;
                c = '?';
            } else {
                switch (e) {
                    case '"': c = '"'; break;
                    case '\\': c = '\\'; break;
                    case '/': c = '/'; break;
                    case 'n': c = '\n'; break;
                    case 'r': c = '\r'; break;
                    case 't': c = '\t'; break;
                    default: c = e; break;
                }
            }
        }
        if (out && w + 1 < cap) out[w] = c;
        w++;
    }
    return false;
}

static bool scan_u64(DsScan *sc, uint64_t *out) {
    scan_ws(sc);
    if (sc->p >= sc->n || sc->s[sc->p] < '0' || sc->s[sc->p] > '9') return false;
    uint64_t v = 0;
    while (sc->p < sc->n && sc->s[sc->p] >= '0' && sc->s[sc->p] <= '9') {
        uint64_t d = (uint64_t)(sc->s[sc->p] - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return false;
        v = v * 10ULL + d;
        sc->p++;
    }
    *out = v;
    return true;
}

static bool scan_skip_value(DsScan *sc, int depth) {
    if (depth > 64) return false;
    scan_ws(sc);
    if (sc->p >= sc->n) return false;
    char c = sc->s[sc->p];
    if (c == '"') return scan_str(sc, NULL, 0);
    if (c == '{') {
        sc->p++;
        scan_ws(sc);
        if (sc->p < sc->n && sc->s[sc->p] == '}') { sc->p++; return true; }
        while (sc->p < sc->n) {
            if (!scan_str(sc, NULL, 0)) return false;
            scan_ws(sc);
            if (sc->p >= sc->n || sc->s[sc->p] != ':') return false;
            sc->p++;
            if (!scan_skip_value(sc, depth + 1)) return false;
            scan_ws(sc);
            if (sc->p < sc->n && sc->s[sc->p] == ',') { sc->p++; continue; }
            if (sc->p < sc->n && sc->s[sc->p] == '}') { sc->p++; return true; }
            return false;
        }
        return false;
    }
    if (c == '[') {
        sc->p++;
        scan_ws(sc);
        if (sc->p < sc->n && sc->s[sc->p] == ']') { sc->p++; return true; }
        while (sc->p < sc->n) {
            if (!scan_skip_value(sc, depth + 1)) return false;
            scan_ws(sc);
            if (sc->p < sc->n && sc->s[sc->p] == ',') { sc->p++; continue; }
            if (sc->p < sc->n && sc->s[sc->p] == ']') { sc->p++; return true; }
            return false;
        }
        return false;
    }
    size_t start = sc->p;
    while (sc->p < sc->n) {
        char ch = sc->s[sc->p];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') break;
        sc->p++;
    }
    return sc->p > start;
}

/* ---- Dtype Helpers & Name Hash Table ---- */

static PtDeepseekStDtype parse_st_dtype(const char *s) {
    if (strcmp(s, "F32") == 0)     return PT_DS_DTYPE_F32;
    if (strcmp(s, "BF16") == 0)    return PT_DS_DTYPE_BF16;
    if (strcmp(s, "F8_E4M3") == 0) return PT_DS_DTYPE_F8_E4M3;
    if (strcmp(s, "F8_E8M0") == 0) return PT_DS_DTYPE_F8_E8M0;
    if (strcmp(s, "U8") == 0)      return PT_DS_DTYPE_U8;
    if (strcmp(s, "I8") == 0)      return PT_DS_DTYPE_I8;
    return PT_DS_DTYPE_UNKNOWN;
}

static uint64_t dtype_elem_bytes(PtDeepseekStDtype dt) {
    switch (dt) {
        case PT_DS_DTYPE_F32:     return 4ULL;
        case PT_DS_DTYPE_BF16:    return 2ULL;
        case PT_DS_DTYPE_F8_E4M3: return 1ULL;
        case PT_DS_DTYPE_F8_E8M0: return 1ULL;
        case PT_DS_DTYPE_U8:      return 1ULL;
        case PT_DS_DTYPE_I8:      return 1ULL;
        default:                  return 0ULL;
    }
}

static bool is_ue8m0_dtype(PtDeepseekStDtype dt) {
    return dt == PT_DS_DTYPE_F8_E8M0 || dt == PT_DS_DTYPE_U8;
}

static bool is_fp4_packed_dtype(PtDeepseekStDtype dt) {
    return dt == PT_DS_DTYPE_I8 || dt == PT_DS_DTYPE_U8;
}

static bool is_norm_dtype(PtDeepseekStDtype dt) {
    return dt == PT_DS_DTYPE_BF16 || dt == PT_DS_DTYPE_F32;
}

static const char *strip_model_prefix(const char *name) {
    if (strncmp(name, "model.", 6) == 0) return name + 6;
    return name;
}

static uint64_t fnv1a_cstr(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= (uint8_t)(*s++);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

typedef struct {
    uint64_t *hashes;
    int32_t *indices;
    size_t mask;
} DsNameMap;

static bool name_map_build(DsNameMap *m, const PtDeepseekTensorDesc *tensors, size_t count) {
    size_t cap = 16;
    while (cap < count * 2 + 16) cap <<= 1;
    m->hashes = (uint64_t *)calloc(cap, sizeof(uint64_t));
    m->indices = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!m->hashes || !m->indices) {
        free(m->hashes);
        free(m->indices);
        memset(m, 0, sizeof(*m));
        return false;
    }
    for (size_t i = 0; i < cap; i++) m->indices[i] = -1;
    m->mask = cap - 1;
    for (size_t i = 0; i < count; i++) {
        uint64_t h = fnv1a_cstr(tensors[i].name);
        size_t slot = (size_t)h & m->mask;
        while (m->indices[slot] >= 0) {
            if (m->hashes[slot] == h && strcmp(tensors[m->indices[slot]].name, tensors[i].name) == 0) {
                free(m->hashes);
                free(m->indices);
                memset(m, 0, sizeof(*m));
                return false; /* duplicate tensor name */
            }
            slot = (slot + 1) & m->mask;
        }
        m->hashes[slot] = h;
        m->indices[slot] = (int32_t)i;
    }
    return true;
}

static int32_t name_map_find(const DsNameMap *m, const PtDeepseekTensorDesc *tensors, const char *name) {
    if (!m->indices) return -1;
    uint64_t h = fnv1a_cstr(name);
    size_t slot = (size_t)h & m->mask;
    for (;;) {
        int32_t idx = m->indices[slot];
        if (idx < 0) return -1;
        if (m->hashes[slot] == h && strcmp(tensors[idx].name, name) == 0) return idx;
        slot = (slot + 1) & m->mask;
    }
}

static void name_map_free(DsNameMap *m) {
    free(m->hashes);
    free(m->indices);
    memset(m, 0, sizeof(*m));
}

/* ---- Exact DeepSeek-V4.1-Flash-1017 Tensor Shape & Dtype Validator ---- */

static bool check_1d(const PtDeepseekTensorDesc *t, int64_t d0) {
    return t->ndims == 1 && t->shape[0] == d0;
}

static bool check_2d(const PtDeepseekTensorDesc *t, int64_t d0, int64_t d1) {
    return t->ndims == 2 && t->shape[0] == d0 && t->shape[1] == d1;
}

static bool parse_nonneg_int_prefix(const char *s, int64_t *out_val, const char **out_rest) {
    if (!s || *s < '0' || *s > '9') return false;
    int64_t v = 0;
    const char *p = s;
    while (*p >= '0' && *p <= '9') {
        v = v * 10 + (int64_t)(*p - '0');
        if (v > 1000000) return false;
        p++;
    }
    if (*p != '.') return false;
    *out_val = v;
    *out_rest = p + 1;
    return true;
}

static bool validate_fp8_or_scale(PtDeepseekTensorDesc *t, int64_t rows, int64_t cols,
                                  int64_t block, bool is_scale,
                                  char *err, size_t err_cap) {
    if (rows <= 0 || cols <= 0 || block <= 0 || rows % block != 0 || cols % block != 0) {
        ds_loader_err(err, err_cap, "FP8 dims [%lld, %lld] not divisible by block=%lld for %s",
                      (long long)rows, (long long)cols, (long long)block, t->name);
        return false;
    }
    if (!is_scale) {
        if (t->dtype != PT_DS_DTYPE_F8_E4M3 || !check_2d(t, rows, cols)) {
            ds_loader_err(err, err_cap, "expected F8_E4M3 [%lld, %lld] for %s",
                          (long long)rows, (long long)cols, t->name);
            return false;
        }
        t->role = PT_DS_ROLE_FP8_WEIGHT;
    } else {
        if (!is_ue8m0_dtype(t->dtype) || !check_2d(t, rows / block, cols / block)) {
            ds_loader_err(err, err_cap, "expected UE8M0 [%lld, %lld] scale for %s",
                          (long long)(rows / block), (long long)(cols / block), t->name);
            return false;
        }
        t->role = PT_DS_ROLE_FP8_SCALE;
    }
    return true;
}

static bool validate_fp4_expert_or_scale(PtDeepseekTensorDesc *t, int64_t out_dim, int64_t in_dim,
                                         int64_t block, bool is_scale,
                                         char *err, size_t err_cap) {
    if (out_dim <= 0 || in_dim <= 0 || (in_dim % 2) != 0 || (in_dim % block) != 0) {
        ds_loader_err(err, err_cap, "invalid expert dims [%lld, %lld] for %s",
                      (long long)out_dim, (long long)in_dim, t->name);
        return false;
    }
    if (!is_scale) {
        if (!is_fp4_packed_dtype(t->dtype) || !check_2d(t, out_dim, in_dim / 2)) {
            ds_loader_err(err, err_cap, "expected packed I8/U8 FP4 [%lld, %lld] for %s",
                          (long long)out_dim, (long long)(in_dim / 2), t->name);
            return false;
        }
        t->role = PT_DS_ROLE_EXPERT_FP4_WEIGHT;
    } else {
        if (!is_ue8m0_dtype(t->dtype) || !check_2d(t, out_dim, in_dim / block)) {
            ds_loader_err(err, err_cap, "expected UE8M0 [%lld, %lld] expert scale for %s",
                          (long long)out_dim, (long long)(in_dim / block), t->name);
            return false;
        }
        t->role = PT_DS_ROLE_EXPERT_FP4_SCALE;
    }
    return true;
}

static bool validate_layer_tensor(PtDeepseekTensorDesc *t, const PtDeepseekLoaderConfig *cfg,
                                  const int64_t engram_rows[2], bool is_mtp, int64_t layer_id,
                                  const char *sub, char *err, size_t err_cap) {
    const int64_t H = cfg->hidden;
    const int64_t Q = cfg->q_heads * cfg->head_dim;
    const int64_t KV = cfg->kv_heads * cfg->head_dim;
    const int64_t O = cfg->o_groups * cfg->o_lora;
    const int64_t B = cfg->quant_block;
    const int64_t E = is_mtp ? cfg->dspark_experts : cfg->experts;
    const int64_t M = cfg->moe_inter;
    const int64_t mix = (2 + cfg->hc_mult) * cfg->hc_mult;

    /* Norms & attention sink */
    if (strcmp(sub, "attn.attn_sink") == 0) {
        if (t->dtype != PT_DS_DTYPE_F32 || !check_1d(t, cfg->q_heads)) {
            ds_loader_err(err, err_cap, "expected F32 [%lld] for %s", (long long)cfg->q_heads, t->name);
            return false;
        }
        t->role = PT_DS_ROLE_NORM_OR_SINK;
        return true;
    }
    if (strcmp(sub, "attn.kv_norm.weight") == 0) {
        if (!is_norm_dtype(t->dtype) || !check_1d(t, KV)) {
            ds_loader_err(err, err_cap, "expected BF16/F32 [%lld] for %s", (long long)KV, t->name);
            return false;
        }
        t->role = PT_DS_ROLE_NORM_OR_SINK;
        return true;
    }
    if (strcmp(sub, "attn.q_norm.weight") == 0) {
        if (!is_norm_dtype(t->dtype) || !check_1d(t, cfg->q_lora)) {
            ds_loader_err(err, err_cap, "expected BF16/F32 [%lld] for %s", (long long)cfg->q_lora, t->name);
            return false;
        }
        t->role = PT_DS_ROLE_NORM_OR_SINK;
        return true;
    }
    if (strcmp(sub, "attn_norm.weight") == 0 || strcmp(sub, "ffn_norm.weight") == 0) {
        if (!is_norm_dtype(t->dtype) || !check_1d(t, H)) {
            ds_loader_err(err, err_cap, "expected BF16/F32 [%lld] for %s", (long long)H, t->name);
            return false;
        }
        t->role = PT_DS_ROLE_NORM_OR_SINK;
        return true;
    }

    /* Core FP8 + [32,32] UE8M0 attention & shared expert projections */
    if (strcmp(sub, "attn.wkv.weight") == 0)  return validate_fp8_or_scale(t, KV, H, B, false, err, err_cap);
    if (strcmp(sub, "attn.wkv.scale") == 0)   return validate_fp8_or_scale(t, KV, H, B, true, err, err_cap);
    if (strcmp(sub, "attn.wq_a.weight") == 0) return validate_fp8_or_scale(t, cfg->q_lora, H, B, false, err, err_cap);
    if (strcmp(sub, "attn.wq_a.scale") == 0)  return validate_fp8_or_scale(t, cfg->q_lora, H, B, true, err, err_cap);
    if (strcmp(sub, "attn.wq_b.weight") == 0) return validate_fp8_or_scale(t, Q, cfg->q_lora, B, false, err, err_cap);
    if (strcmp(sub, "attn.wq_b.scale") == 0)  return validate_fp8_or_scale(t, Q, cfg->q_lora, B, true, err, err_cap);
    if (strcmp(sub, "attn.wo_a.weight") == 0) return validate_fp8_or_scale(t, O, Q / cfg->o_groups, B, false, err, err_cap);
    if (strcmp(sub, "attn.wo_a.scale") == 0)  return validate_fp8_or_scale(t, O, Q / cfg->o_groups, B, true, err, err_cap);
    if (strcmp(sub, "attn.wo_b.weight") == 0) return validate_fp8_or_scale(t, H, O, B, false, err, err_cap);
    if (strcmp(sub, "attn.wo_b.scale") == 0)  return validate_fp8_or_scale(t, H, O, B, true, err, err_cap);

    if (strcmp(sub, "ffn.shared_experts.w1.weight") == 0 || strcmp(sub, "ffn.shared_experts.w3.weight") == 0) {
        return validate_fp8_or_scale(t, M, H, B, false, err, err_cap);
    }
    if (strcmp(sub, "ffn.shared_experts.w1.scale") == 0 || strcmp(sub, "ffn.shared_experts.w3.scale") == 0) {
        return validate_fp8_or_scale(t, M, H, B, true, err, err_cap);
    }
    if (strcmp(sub, "ffn.shared_experts.w2.weight") == 0) {
        return validate_fp8_or_scale(t, H, M, B, false, err, err_cap);
    }
    if (strcmp(sub, "ffn.shared_experts.w2.scale") == 0) {
        return validate_fp8_or_scale(t, H, M, B, true, err, err_cap);
    }

    /* Router gate + biases */
    if (strcmp(sub, "ffn.gate.weight") == 0) {
        if (t->dtype != PT_DS_DTYPE_BF16 || !check_2d(t, E, H)) {
            ds_loader_err(err, err_cap, "expected BF16 [%lld, %lld] for %s", (long long)E, (long long)H, t->name);
            return false;
        }
        t->role = PT_DS_ROLE_ROUTER_GATE;
        return true;
    }
    if (strcmp(sub, "ffn.gate.bias") == 0 || strcmp(sub, "ffn.gate.bias_vl") == 0) {
        if (t->dtype != PT_DS_DTYPE_F32 || !check_1d(t, E)) {
            ds_loader_err(err, err_cap, "expected F32 [%lld] for %s", (long long)E, t->name);
            return false;
        }
        t->role = PT_DS_ROLE_ROUTER_GATE;
        return true;
    }

    /* Hyper-Connections (F32) */
    if (strcmp(sub, "hc_attn_base") == 0 || strcmp(sub, "hc_ffn_base") == 0) {
        if (t->dtype != PT_DS_DTYPE_F32 || !check_1d(t, mix)) {
            ds_loader_err(err, err_cap, "expected F32 [%lld] for %s", (long long)mix, t->name);
            return false;
        }
        t->role = PT_DS_ROLE_HYPER_CONN;
        return true;
    }
    if (strcmp(sub, "hc_attn_fn") == 0 || strcmp(sub, "hc_ffn_fn") == 0) {
        if (t->dtype != PT_DS_DTYPE_F32 || !check_2d(t, mix, cfg->hc_mult * H)) {
            ds_loader_err(err, err_cap, "expected F32 [%lld, %lld] for %s",
                          (long long)mix, (long long)(cfg->hc_mult * H), t->name);
            return false;
        }
        t->role = PT_DS_ROLE_HYPER_CONN;
        return true;
    }
    if (strcmp(sub, "hc_attn_scale") == 0 || strcmp(sub, "hc_ffn_scale") == 0) {
        if (t->dtype != PT_DS_DTYPE_F32 || !check_1d(t, 3)) {
            ds_loader_err(err, err_cap, "expected F32 [3] for %s", t->name);
            return false;
        }
        t->role = PT_DS_ROLE_HYPER_CONN;
        return true;
    }

    /* Routed FP4 experts: ffn.experts.<E>.w{1,2,3}.{weight,scale} */
    if (strncmp(sub, "ffn.experts.", 12) == 0) {
        int64_t exp_id = -1;
        const char *erest = NULL;
        if (!parse_nonneg_int_prefix(sub + 12, &exp_id, &erest) || exp_id < 0 || exp_id >= E) {
            ds_loader_err(err, err_cap, "expert index out of range [0, %lld) in %s", (long long)E, t->name);
            return false;
        }
        if (strcmp(erest, "w1.weight") == 0 || strcmp(erest, "w3.weight") == 0) {
            return validate_fp4_expert_or_scale(t, M, H, B, false, err, err_cap);
        }
        if (strcmp(erest, "w1.scale") == 0 || strcmp(erest, "w3.scale") == 0) {
            return validate_fp4_expert_or_scale(t, M, H, B, true, err, err_cap);
        }
        if (strcmp(erest, "w2.weight") == 0) {
            return validate_fp4_expert_or_scale(t, H, M, B, false, err, err_cap);
        }
        if (strcmp(erest, "w2.scale") == 0) {
            return validate_fp4_expert_or_scale(t, H, M, B, true, err, err_cap);
        }
        ds_loader_err(err, err_cap, "unknown expert tensor suffix '%s' in %s", erest, t->name);
        return false;
    }

    /* Backbone sparse compressor, indexer, and Engram tensors */
    if (!is_mtp) {
        if (strcmp(sub, "attn.compressor.norm.weight") == 0) {
            if (!is_norm_dtype(t->dtype) || !check_1d(t, cfg->head_dim)) {
                ds_loader_err(err, err_cap, "expected BF16/F32 [%lld] for %s", (long long)cfg->head_dim, t->name);
                return false;
            }
            t->role = PT_DS_ROLE_NORM_OR_SINK;
            return true;
        }
        if (strcmp(sub, "attn.compressor.wkv.weight") == 0 || strcmp(sub, "attn.compressor.wgate.weight") == 0) {
            if (t->dtype != PT_DS_DTYPE_BF16 || !check_2d(t, cfg->head_dim, H)) {
                ds_loader_err(err, err_cap, "expected BF16 [%lld, %lld] for %s",
                              (long long)cfg->head_dim, (long long)H, t->name);
                return false;
            }
            t->role = PT_DS_ROLE_SPARSE_BF16;
            return true;
        }
        if (strcmp(sub, "attn.indexer.k_norm.weight") == 0) {
            if (!is_norm_dtype(t->dtype) || !check_1d(t, cfg->index_dim)) {
                ds_loader_err(err, err_cap, "expected BF16/F32 [%lld] for %s", (long long)cfg->index_dim, t->name);
                return false;
            }
            t->role = PT_DS_ROLE_NORM_OR_SINK;
            return true;
        }
        if (strcmp(sub, "attn.indexer.wk.weight") == 0) {
            if (t->dtype != PT_DS_DTYPE_BF16 || !check_2d(t, cfg->index_dim, cfg->head_dim)) {
                ds_loader_err(err, err_cap, "expected BF16 [%lld, %lld] for %s",
                              (long long)cfg->index_dim, (long long)cfg->head_dim, t->name);
                return false;
            }
            t->role = PT_DS_ROLE_SPARSE_BF16;
            return true;
        }
        if (strcmp(sub, "attn.indexer.weights_proj.weight") == 0) {
            if (t->dtype != PT_DS_DTYPE_BF16 || !check_2d(t, cfg->index_heads, H)) {
                ds_loader_err(err, err_cap, "expected BF16 [%lld, %lld] for %s",
                              (long long)cfg->index_heads, (long long)H, t->name);
                return false;
            }
            t->role = PT_DS_ROLE_SPARSE_BF16;
            return true;
        }
        if (strcmp(sub, "attn.indexer.wq_b.weight") == 0) {
            return validate_fp8_or_scale(t, cfg->index_heads * cfg->index_dim, cfg->q_lora, B, false, err, err_cap);
        }
        if (strcmp(sub, "attn.indexer.wq_b.scale") == 0) {
            return validate_fp8_or_scale(t, cfg->index_heads * cfg->index_dim, cfg->q_lora, B, true, err, err_cap);
        }

        if (strncmp(sub, "engram.", 7) == 0) {
            int slot = -1;
            if (layer_id == cfg->engram_layers[0]) slot = 0;
            else if (layer_id == cfg->engram_layers[1]) slot = 1;
            if (slot < 0) {
                ds_loader_err(err, err_cap, "engram tensor on non-engram layer %lld: %s",
                              (long long)layer_id, t->name);
                return false;
            }
            int64_t erows = engram_rows[slot];
            int64_t edim = cfg->engram_dim;
            int64_t wkv_rows = (cfg->hc_mult + 1) * H;
            int64_t wkv_cols = (cfg->engram_max_ngram - 1) * cfg->engram_heads * edim;
            if (strcmp(sub, "engram.embed.weight") == 0) {
                if (t->dtype != PT_DS_DTYPE_F8_E4M3 || !check_2d(t, erows, edim)) {
                    ds_loader_err(err, err_cap, "expected F8_E4M3 [%lld, %lld] for %s",
                                  (long long)erows, (long long)edim, t->name);
                    return false;
                }
                t->role = PT_DS_ROLE_ENGRAM_WEIGHT;
                return true;
            }
            if (strcmp(sub, "engram.embed.scale") == 0) {
                if (!is_ue8m0_dtype(t->dtype) || !check_2d(t, erows, edim / B)) {
                    ds_loader_err(err, err_cap, "expected UE8M0 [%lld, %lld] for %s",
                                  (long long)erows, (long long)(edim / B), t->name);
                    return false;
                }
                t->role = PT_DS_ROLE_ENGRAM_SCALE;
                return true;
            }
            if (strcmp(sub, "engram.q_weight") == 0 || strcmp(sub, "engram.k_weight") == 0) {
                if (t->dtype != PT_DS_DTYPE_BF16 || !check_2d(t, cfg->hc_mult, H)) {
                    ds_loader_err(err, err_cap, "expected BF16 [%lld, %lld] for %s",
                                  (long long)cfg->hc_mult, (long long)H, t->name);
                    return false;
                }
                t->role = PT_DS_ROLE_SPARSE_BF16;
                return true;
            }
            if (strcmp(sub, "engram.wkv.weight") == 0) {
                return validate_fp8_or_scale(t, wkv_rows, wkv_cols, B, false, err, err_cap);
            }
            if (strcmp(sub, "engram.wkv.scale") == 0) {
                return validate_fp8_or_scale(t, wkv_rows, wkv_cols, B, true, err, err_cap);
            }
        }
    } else {
        /* MTP / DSpark stage-0 and final-stage heads */
        if (layer_id == 0 && strcmp(sub, "main_norm.weight") == 0) {
            if (!is_norm_dtype(t->dtype) || !check_1d(t, H)) {
                ds_loader_err(err, err_cap, "expected BF16/F32 [%lld] for %s", (long long)H, t->name);
                return false;
            }
            t->role = PT_DS_ROLE_NORM_OR_SINK;
            return true;
        }
        if (layer_id == 0 && strcmp(sub, "main_proj.weight") == 0) {
            return validate_fp8_or_scale(t, H, cfg->dspark_targets * H, B, false, err, err_cap);
        }
        if (layer_id == 0 && strcmp(sub, "main_proj.scale") == 0) {
            return validate_fp8_or_scale(t, H, cfg->dspark_targets * H, B, true, err, err_cap);
        }
        if (layer_id == cfg->dspark_layers - 1) {
            if (strcmp(sub, "norm.weight") == 0) {
                if (!is_norm_dtype(t->dtype) || !check_1d(t, H)) {
                    ds_loader_err(err, err_cap, "expected BF16/F32 [%lld] for %s", (long long)H, t->name);
                    return false;
                }
                t->role = PT_DS_ROLE_NORM_OR_SINK;
                return true;
            }
            if (strcmp(sub, "confidence_head.proj.weight") == 0) {
                if (t->dtype != PT_DS_DTYPE_BF16 || !check_2d(t, 1, H + cfg->dspark_markov_rank)) {
                    ds_loader_err(err, err_cap, "expected BF16 [1, %lld] for %s",
                                  (long long)(H + cfg->dspark_markov_rank), t->name);
                    return false;
                }
                t->role = PT_DS_ROLE_SPARSE_BF16;
                return true;
            }
            if (strcmp(sub, "markov_head.embed.weight") == 0 || strcmp(sub, "markov_head.head.weight") == 0) {
                if (t->dtype != PT_DS_DTYPE_BF16 || !check_2d(t, cfg->vocab, cfg->dspark_markov_rank)) {
                    ds_loader_err(err, err_cap, "expected BF16 [%lld, %lld] for %s",
                                  (long long)cfg->vocab, (long long)cfg->dspark_markov_rank, t->name);
                    return false;
                }
                t->role = PT_DS_ROLE_SPARSE_BF16;
                return true;
            }
        }
    }

    ds_loader_err(err, err_cap, "unrecognized layer tensor '%s'", t->name);
    return false;
}

static bool validate_deepseek_tensor(PtDeepseekTensorDesc *t, const PtDeepseekLoaderConfig *cfg,
                                     const int64_t engram_rows[2], char *err, size_t err_cap) {
    if (strcmp(t->name, "embed.weight") == 0 || strcmp(t->name, "head.weight") == 0) {
        if (t->dtype != PT_DS_DTYPE_BF16 || !check_2d(t, cfg->vocab, cfg->hidden)) {
            ds_loader_err(err, err_cap, "expected BF16 [%lld, %lld] for %s",
                          (long long)cfg->vocab, (long long)cfg->hidden, t->name);
            return false;
        }
        t->role = PT_DS_ROLE_EMBED_HEAD;
        return true;
    }
    if (strcmp(t->name, "norm.weight") == 0) {
        if (!is_norm_dtype(t->dtype) || !check_1d(t, cfg->hidden)) {
            ds_loader_err(err, err_cap, "expected BF16/F32 [%lld] for norm.weight", (long long)cfg->hidden);
            return false;
        }
        t->role = PT_DS_ROLE_EMBED_HEAD;
        return true;
    }
    if (strncmp(t->name, "layers.", 7) == 0) {
        int64_t lid = -1;
        const char *rest = NULL;
        if (!parse_nonneg_int_prefix(t->name + 7, &lid, &rest) || lid < 0 || lid >= cfg->n_layers) {
            ds_loader_err(err, err_cap, "backbone layer index out of range [0, %lld) in %s",
                          (long long)cfg->n_layers, t->name);
            return false;
        }
        return validate_layer_tensor(t, cfg, engram_rows, false, lid, rest, err, err_cap);
    }
    if (strncmp(t->name, "mtp.", 4) == 0) {
        int64_t mid = -1;
        const char *rest = NULL;
        if (!parse_nonneg_int_prefix(t->name + 4, &mid, &rest) || mid < 0 || mid >= cfg->dspark_layers) {
            ds_loader_err(err, err_cap, "MTP layer index out of range [0, %lld) in %s",
                          (long long)cfg->dspark_layers, t->name);
            return false;
        }
        return validate_layer_tensor(t, cfg, engram_rows, true, mid, rest, err, err_cap);
    }
    if (strcmp(t->name, "image_start") == 0 ||
        strcmp(t->name, "image_end") == 0 ||
        strcmp(t->name, "image_newline") == 0) {
        if (t->dtype != PT_DS_DTYPE_BF16 || !check_1d(t, cfg->hidden)) {
            ds_loader_err(err, err_cap, "expected BF16 [%lld] for %s", (long long)cfg->hidden, t->name);
            return false;
        }
        t->role = PT_DS_ROLE_VISION;
        return true;
    }
    if (strncmp(t->name, "vision.", 7) == 0 || strncmp(t->name, "aligner.", 8) == 0) {
        if (t->dtype != PT_DS_DTYPE_BF16 || (t->ndims != 1 && t->ndims != 2)) {
            ds_loader_err(err, err_cap, "expected 1D/2D BF16 vision tensor for %s", t->name);
            return false;
        }
        t->role = PT_DS_ROLE_VISION;
        return true;
    }

    ds_loader_err(err, err_cap, "unknown tensor '%s' in checkpoint", t->name);
    return false;
}

/* ---- Shard mmap + Index / Header Parsing ---- */

static bool open_shard_mmap(PtDeepseekShardMap *sh, const char *model_dir, const char *filename,
                            char *err, size_t err_cap) {
    memset(sh, 0, sizeof(*sh));
    sh->fd = -1;
    if (!filename[0] || strstr(filename, "..") != NULL || strchr(filename, '/') != NULL) {
        ds_loader_err(err, err_cap, "unsafe shard filename '%s'", filename);
        return false;
    }
    snprintf(sh->filename, sizeof(sh->filename), "%s", filename);
    int pn = snprintf(sh->full_path, sizeof(sh->full_path), "%s/%s", model_dir, filename);
    if (pn <= 0 || (size_t)pn >= sizeof(sh->full_path)) {
        ds_loader_err(err, err_cap, "shard path too long: %s/%s", model_dir, filename);
        return false;
    }
    sh->fd = open(sh->full_path, O_RDONLY);
    if (sh->fd < 0) {
        ds_loader_err(err, err_cap, "open(%s) failed: %s", sh->full_path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(sh->fd, &st) < 0 || st.st_size < 10) {
        ds_loader_err(err, err_cap, "invalid safetensors file size for %s", sh->full_path);
        close(sh->fd);
        sh->fd = -1;
        return false;
    }
    sh->file_size = (size_t)st.st_size;
    void *base = mmap(NULL, sh->file_size, PROT_READ, MAP_PRIVATE, sh->fd, 0);
    if (base == MAP_FAILED) {
        ds_loader_err(err, err_cap, "mmap(%s) failed: %s", sh->full_path, strerror(errno));
        close(sh->fd);
        sh->fd = -1;
        return false;
    }
    sh->mmap_base = (const uint8_t *)base;
    uint64_t hlen = 0;
    memcpy(&hlen, sh->mmap_base, 8);
    if (hlen == 0 || hlen > (uint64_t)(sh->file_size - 8) || hlen > (128ULL * 1024ULL * 1024ULL)) {
        ds_loader_err(err, err_cap, "corrupt safetensors header length %llu in %s",
                      (unsigned long long)hlen, sh->full_path);
        munmap((void *)sh->mmap_base, sh->file_size);
        close(sh->fd);
        memset(sh, 0, sizeof(*sh));
        sh->fd = -1;
        return false;
    }
    sh->header_json = (char *)malloc((size_t)hlen + 1);
    if (!sh->header_json) {
        ds_loader_err(err, err_cap, "oom allocating header buffer for %s", sh->full_path);
        munmap((void *)sh->mmap_base, sh->file_size);
        close(sh->fd);
        memset(sh, 0, sizeof(*sh));
        sh->fd = -1;
        return false;
    }
    memcpy(sh->header_json, sh->mmap_base + 8, (size_t)hlen);
    sh->header_json[hlen] = '\0';
    sh->header_len = (size_t)hlen;
    sh->data_base = sh->mmap_base + 8 + (size_t)hlen;
    sh->data_size = sh->file_size - 8 - (size_t)hlen;
    return true;
}

static void close_shard_mmap(PtDeepseekShardMap *sh) {
    if (sh->mmap_base) {
        if (sh->fd == -2) free((void *)sh->mmap_base);
        else munmap((void *)sh->mmap_base, sh->file_size);
    }
    if (sh->fd >= 0) close(sh->fd);
    free(sh->header_json);
    memset(sh, 0, sizeof(*sh));
    sh->fd = -1;
}

static bool parse_shard_header_into_index(int shard_idx, const PtDeepseekShardMap *sh,
                                          PtDeepseekTensorDesc *tensors, size_t num_tensors,
                                          const DsNameMap *nmap, bool *seen_flags,
                                          char *err, size_t err_cap) {
    DsScan sc = {sh->header_json, sh->header_len, 0};
    scan_ws(&sc);
    if (sc.p >= sc.n || sc.s[sc.p] != '{') {
        ds_loader_err(err, err_cap, "safetensors header not JSON object in %s", sh->filename);
        return false;
    }
    sc.p++;
    scan_ws(&sc);
    if (sc.p < sc.n && sc.s[sc.p] == '}') return true;

    while (sc.p < sc.n) {
        char raw_key[192];
        if (!scan_str(&sc, raw_key, sizeof(raw_key))) {
            ds_loader_err(err, err_cap, "malformed tensor key in %s", sh->filename);
            return false;
        }
        scan_ws(&sc);
        if (sc.p >= sc.n || sc.s[sc.p] != ':') {
            ds_loader_err(err, err_cap, "expected ':' after key '%s' in %s", raw_key, sh->filename);
            return false;
        }
        sc.p++;
        scan_ws(&sc);

        if (strcmp(raw_key, "__metadata__") == 0) {
            if (!scan_skip_value(&sc, 0)) {
                ds_loader_err(err, err_cap, "malformed __metadata__ in %s", sh->filename);
                return false;
            }
        } else {
            const char *canon = strip_model_prefix(raw_key);
            int32_t tidx = name_map_find(nmap, tensors, canon);
            if (tidx < 0 || (size_t)tidx >= num_tensors) {
                ds_loader_err(err, err_cap, "shard %s contains tensor '%s' absent from index.json",
                              sh->filename, canon);
                return false;
            }
            PtDeepseekTensorDesc *td = &tensors[tidx];
            if (td->shard_index != shard_idx) {
                ds_loader_err(err, err_cap, "tensor '%s' found in %s, index.json mapped to shard #%d",
                              canon, sh->filename, td->shard_index);
                return false;
            }
            if (seen_flags[tidx]) {
                ds_loader_err(err, err_cap, "duplicate tensor '%s' in %s", canon, sh->filename);
                return false;
            }

            if (sc.p >= sc.n || sc.s[sc.p] != '{') {
                ds_loader_err(err, err_cap, "expected '{' for tensor '%s' in %s", canon, sh->filename);
                return false;
            }
            sc.p++;
            bool got_dtype = false, got_shape = false, got_offsets = false;
            char dt_str[32] = {0};
            int ndims = 0;
            int64_t shape[4] = {0, 0, 0, 0};
            uint64_t off0 = 0, off1 = 0;

            scan_ws(&sc);
            if (sc.p < sc.n && sc.s[sc.p] == '}') {
                ds_loader_err(err, err_cap, "empty descriptor for '%s' in %s", canon, sh->filename);
                return false;
            }
            while (sc.p < sc.n) {
                char fkey[64];
                if (!scan_str(&sc, fkey, sizeof(fkey))) return false;
                scan_ws(&sc);
                if (sc.p >= sc.n || sc.s[sc.p] != ':') return false;
                sc.p++;
                scan_ws(&sc);

                if (strcmp(fkey, "dtype") == 0) {
                    if (!scan_str(&sc, dt_str, sizeof(dt_str))) return false;
                    got_dtype = true;
                } else if (strcmp(fkey, "shape") == 0) {
                    if (sc.p >= sc.n || sc.s[sc.p] != '[') return false;
                    sc.p++;
                    scan_ws(&sc);
                    ndims = 0;
                    if (sc.p < sc.n && sc.s[sc.p] == ']') {
                        sc.p++;
                    } else {
                        while (sc.p < sc.n) {
                            if (ndims >= 4) {
                                ds_loader_err(err, err_cap, "tensor '%s' exceeds 4 dims", canon);
                                return false;
                            }
                            uint64_t dval = 0;
                            if (!scan_u64(&sc, &dval) || dval == 0 || dval > (uint64_t)INT64_MAX) {
                                ds_loader_err(err, err_cap, "invalid shape dim in '%s'", canon);
                                return false;
                            }
                            shape[ndims++] = (int64_t)dval;
                            scan_ws(&sc);
                            if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                            if (sc.p < sc.n && sc.s[sc.p] == ']') { sc.p++; break; }
                            return false;
                        }
                    }
                    got_shape = true;
                } else if (strcmp(fkey, "data_offsets") == 0) {
                    if (sc.p >= sc.n || sc.s[sc.p] != '[') return false;
                    sc.p++;
                    if (!scan_u64(&sc, &off0)) return false;
                    scan_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ',') return false;
                    sc.p++;
                    if (!scan_u64(&sc, &off1)) return false;
                    scan_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ']') return false;
                    sc.p++;
                    got_offsets = true;
                } else {
                    if (!scan_skip_value(&sc, 0)) return false;
                }

                scan_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                return false;
            }

            if (!got_dtype || !got_shape || !got_offsets) {
                ds_loader_err(err, err_cap, "incomplete metadata for '%s' in %s", canon, sh->filename);
                return false;
            }
            PtDeepseekStDtype dt = parse_st_dtype(dt_str);
            uint64_t ebytes = dtype_elem_bytes(dt);
            if (dt == PT_DS_DTYPE_UNKNOWN || ebytes == 0) {
                ds_loader_err(err, err_cap, "unsupported dtype '%s' on '%s'", dt_str, canon);
                return false;
            }
            uint64_t expected_bytes = ebytes;
            for (int d = 0; d < ndims; d++) {
                uint64_t dim_u = (uint64_t)shape[d];
                if (expected_bytes > UINT64_MAX / dim_u) {
                    ds_loader_err(err, err_cap, "byte size overflow on '%s'", canon);
                    return false;
                }
                expected_bytes *= dim_u;
            }
            if (off1 < off0 || off1 > (uint64_t)sh->data_size) {
                ds_loader_err(err, err_cap, "data_offsets [%llu, %llu] out of bounds (data_size=%zu) for '%s'",
                              (unsigned long long)off0, (unsigned long long)off1, sh->data_size, canon);
                return false;
            }
            uint64_t actual_bytes = off1 - off0;
            if (actual_bytes != expected_bytes) {
                ds_loader_err(err, err_cap, "byte count mismatch on '%s': offsets=%llu vs shape*dtype=%llu",
                              canon, (unsigned long long)actual_bytes, (unsigned long long)expected_bytes);
                return false;
            }

            td->dtype = dt;
            td->ndims = ndims;
            for (int d = 0; d < 4; d++) td->shape[d] = shape[d];
            td->data_offset_start = off0;
            td->data_offset_end = off1;
            td->num_bytes = actual_bytes;
            seen_flags[tidx] = true;
        }

        scan_ws(&sc);
        if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
        if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
        ds_loader_err(err, err_cap, "malformed JSON separator in %s", sh->filename);
        return false;
    }
    return true;
}

static bool require_tensor_present(const DsNameMap *nmap, const PtDeepseekTensorDesc *tensors,
                                   const char *name, char *err, size_t err_cap) {
    if (name_map_find(nmap, tensors, name) < 0) {
        ds_loader_err(err, err_cap, "missing required tensor '%s' in checkpoint", name);
        return false;
    }
    return true;
}

void pt_deepseek_index_close(PtDeepseekIndex *idx) {
    if (!idx) return;
    if (idx->shards) {
        for (size_t i = 0; i < idx->num_shards; i++) {
            close_shard_mmap(&idx->shards[i]);
        }
        free(idx->shards);
    }
    free(idx->tensors);
    memset(idx, 0, sizeof(*idx));
}

PtStatus pt_deepseek_index_open(const char *model_dir, const PtDeepseekLoaderConfig *cfg,
                                PtDeepseekIndex *out_idx, char *err_buf, size_t err_cap) {
    if (!out_idx) return PT_ARGUMENT;
    memset(out_idx, 0, sizeof(*out_idx));
    if (!model_dir || !model_dir[0] || !cfg) {
        ds_loader_err(err_buf, err_cap, "NULL model_dir or config");
        return PT_ARGUMENT;
    }
    if (cfg->vocab < 1 || cfg->hidden < 32 || (cfg->hidden % cfg->quant_block) != 0 ||
        cfg->n_layers < 2 || cfg->q_heads < 1 || cfg->kv_heads < 1 || cfg->head_dim < 2 ||
        cfg->o_groups < 1 || (cfg->q_heads % cfg->o_groups) != 0 ||
        cfg->experts < 1 || cfg->moe_inter < 32 || (cfg->moe_inter % cfg->quant_block) != 0 ||
        cfg->hc_mult < 1 || cfg->engram_dim < 32 || (cfg->engram_dim % cfg->quant_block) != 0 ||
        cfg->engram_layers[0] < 0 || cfg->engram_layers[1] <= cfg->engram_layers[0] ||
        cfg->engram_layers[1] >= cfg->n_layers) {
        ds_loader_err(err_buf, err_cap, "invalid PtDeepseekLoaderConfig dimensions");
        return PT_ARGUMENT;
    }

    int64_t engram_rows[2] = {cfg->engram_rows[0], cfg->engram_rows[1]};
    if (engram_rows[0] <= 0 || engram_rows[1] <= 0) {
        int64_t tmp_primes[2][24];
        int64_t tmp_offsets[2][24];
        if (pt_deepseek_engram_derive_layout(cfg, tmp_primes, tmp_offsets, engram_rows) != PT_OK) {
            ds_loader_err(err_buf, err_cap, "failed to derive Engram prime row counts");
            return PT_ARGUMENT;
        }
    }

    char idx_path[1024];
    int ipn = snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_dir);
    if (ipn <= 0 || (size_t)ipn >= sizeof(idx_path)) {
        ds_loader_err(err_buf, err_cap, "model_dir path too long");
        return PT_ARGUMENT;
    }

    FILE *fp = fopen(idx_path, "rb");
    if (!fp) {
        ds_loader_err(err_buf, err_cap, "fopen(%s) failed: %s", idx_path, strerror(errno));
        return PT_ARGUMENT;
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return PT_ARGUMENT; }
    long idx_sz = ftell(fp);
    if (idx_sz <= 0 || idx_sz > 64L * 1024L * 1024L) {
        fclose(fp);
        ds_loader_err(err_buf, err_cap, "invalid index.json size %ld", idx_sz);
        return PT_ARGUMENT;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return PT_ARGUMENT; }
    char *idx_json = (char *)malloc((size_t)idx_sz + 1);
    if (!idx_json) { fclose(fp); return PT_MEMORY; }
    if (fread(idx_json, 1, (size_t)idx_sz, fp) != (size_t)idx_sz) {
        free(idx_json);
        fclose(fp);
        return PT_ARGUMENT;
    }
    fclose(fp);
    idx_json[idx_sz] = '\0';

    /* Parse metadata.total_size (optional) and weight_map { tensor_name: shard_file }. */
    uint64_t declared_total = 0;
    size_t t_cap = 256, t_cnt = 0;
    PtDeepseekTensorDesc *tensors = (PtDeepseekTensorDesc *)calloc(t_cap, sizeof(PtDeepseekTensorDesc));
    size_t s_cap = 16, s_cnt = 0;
    char (*shard_names)[256] = (char (*)[256])calloc(s_cap, sizeof(*shard_names));
    if (!tensors || !shard_names) {
        free(idx_json);
        free(tensors);
        free(shard_names);
        return PT_MEMORY;
    }

    bool ok_index = true;
    bool found_weight_map = false;
    DsScan sc = {idx_json, (size_t)idx_sz, 0};
    scan_ws(&sc);
    if (sc.p >= sc.n || sc.s[sc.p] != '{') {
        ok_index = false;
    } else {
        sc.p++;
        while (sc.p < sc.n) {
            scan_ws(&sc);
            if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
            char top_key[64];
            if (!scan_str(&sc, top_key, sizeof(top_key))) { ok_index = false; break; }
            scan_ws(&sc);
            if (sc.p >= sc.n || sc.s[sc.p] != ':') { ok_index = false; break; }
            sc.p++;
            scan_ws(&sc);

            if (strcmp(top_key, "metadata") == 0) {
                if (sc.p >= sc.n || sc.s[sc.p] != '{') { ok_index = false; break; }
                sc.p++;
                scan_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == '}') {
                    sc.p++;
                } else {
                    while (sc.p < sc.n) {
                        char mkey[64];
                        if (!scan_str(&sc, mkey, sizeof(mkey))) { ok_index = false; break; }
                        scan_ws(&sc);
                        if (sc.p >= sc.n || sc.s[sc.p] != ':') { ok_index = false; break; }
                        sc.p++;
                        if (strcmp(mkey, "total_size") == 0) {
                            if (!scan_u64(&sc, &declared_total)) { ok_index = false; break; }
                        } else {
                            if (!scan_skip_value(&sc, 0)) { ok_index = false; break; }
                        }
                        scan_ws(&sc);
                        if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                        if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                        ok_index = false;
                        break;
                    }
                }
            } else if (strcmp(top_key, "weight_map") == 0) {
                found_weight_map = true;
                if (sc.p >= sc.n || sc.s[sc.p] != '{') { ok_index = false; break; }
                sc.p++;
                scan_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == '}') {
                    sc.p++;
                } else {
                    while (sc.p < sc.n) {
                        char raw_tname[192];
                        char sfile[256];
                        if (!scan_str(&sc, raw_tname, sizeof(raw_tname))) { ok_index = false; break; }
                        scan_ws(&sc);
                        if (sc.p >= sc.n || sc.s[sc.p] != ':') { ok_index = false; break; }
                        sc.p++;
                        if (!scan_str(&sc, sfile, sizeof(sfile))) { ok_index = false; break; }

                        const char *canon = strip_model_prefix(raw_tname);
                        if (strlen(canon) >= sizeof(tensors[0].name)) { ok_index = false; break; }

                        int sidx = -1;
                        for (size_t si = 0; si < s_cnt; si++) {
                            if (strcmp(shard_names[si], sfile) == 0) { sidx = (int)si; break; }
                        }
                        if (sidx < 0) {
                            if (s_cnt == s_cap) {
                                size_t ncap = s_cap * 2;
                                char (* grown)[256] = (char (*)[256])realloc(shard_names, ncap * sizeof(*shard_names));
                                if (!grown) { ok_index = false; break; }
                                shard_names = grown;
                                s_cap = ncap;
                            }
                            snprintf(shard_names[s_cnt], sizeof(shard_names[s_cnt]), "%s", sfile);
                            sidx = (int)s_cnt++;
                        }

                        if (t_cnt == t_cap) {
                            size_t ncap = t_cap * 2;
                            PtDeepseekTensorDesc *grown = (PtDeepseekTensorDesc *)realloc(
                                tensors, ncap * sizeof(PtDeepseekTensorDesc));
                            if (!grown) { ok_index = false; break; }
                            memset(grown + t_cap, 0, (ncap - t_cap) * sizeof(PtDeepseekTensorDesc));
                            tensors = grown;
                            t_cap = ncap;
                        }
                        snprintf(tensors[t_cnt].name, sizeof(tensors[t_cnt].name), "%s", canon);
                        tensors[t_cnt].shard_index = sidx;
                        t_cnt++;

                        scan_ws(&sc);
                        if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                        if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                        ok_index = false;
                        break;
                    }
                }
            } else {
                if (!scan_skip_value(&sc, 0)) { ok_index = false; break; }
            }
            if (!ok_index) break;
            scan_ws(&sc);
            if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
            if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
            ok_index = false;
            break;
        }
    }
    free(idx_json);

    if (!ok_index || !found_weight_map || t_cnt == 0 || s_cnt == 0) {
        free(tensors);
        free(shard_names);
        ds_loader_err(err_buf, err_cap, "malformed or empty weight_map in %s", idx_path);
        return PT_ARGUMENT;
    }

    DsNameMap nmap = {0};
    if (!name_map_build(&nmap, tensors, t_cnt)) {
        free(tensors);
        free(shard_names);
        ds_loader_err(err_buf, err_cap, "duplicate tensor name or OOM building index lookup");
        return PT_ARGUMENT;
    }

    PtDeepseekShardMap *shards = (PtDeepseekShardMap *)calloc(s_cnt, sizeof(PtDeepseekShardMap));
    bool *seen = (bool *)calloc(t_cnt, sizeof(bool));
    if (!shards || !seen) {
        free(shards);
        free(seen);
        name_map_free(&nmap);
        free(tensors);
        free(shard_names);
        return PT_MEMORY;
    }
    for (size_t si = 0; si < s_cnt; si++) shards[si].fd = -1;

    for (size_t si = 0; si < s_cnt; si++) {
        if (!open_shard_mmap(&shards[si], model_dir, shard_names[si], err_buf, err_cap)) {
            for (size_t j = 0; j < si; j++) close_shard_mmap(&shards[j]);
            free(shards);
            free(seen);
            name_map_free(&nmap);
            free(tensors);
            free(shard_names);
            return PT_ARGUMENT;
        }
        if (!parse_shard_header_into_index((int)si, &shards[si], tensors, t_cnt, &nmap, seen, err_buf, err_cap)) {
            for (size_t j = 0; j <= si; j++) close_shard_mmap(&shards[j]);
            free(shards);
            free(seen);
            name_map_free(&nmap);
            free(tensors);
            free(shard_names);
            return PT_ARGUMENT;
        }
    }
    free(shard_names);

    /* Ensure every weight_map entry was found in its shard and passes exact V4.1 validation. */
    uint64_t obs_total = 0, routed_bytes = 0, engram_bytes = 0;
    for (size_t ti = 0; ti < t_cnt; ti++) {
        if (!seen[ti]) {
            ds_loader_err(err_buf, err_cap, "tensor '%s' listed in index.json missing from shard %s",
                          tensors[ti].name, shards[tensors[ti].shard_index].filename);
            goto fail_validation;
        }
        if (!validate_deepseek_tensor(&tensors[ti], cfg, engram_rows, err_buf, err_cap)) {
            goto fail_validation;
        }
        obs_total += tensors[ti].num_bytes;
        if (strncmp(tensors[ti].name, "layers.", 7) == 0 &&
            (tensors[ti].role == PT_DS_ROLE_EXPERT_FP4_WEIGHT ||
             tensors[ti].role == PT_DS_ROLE_EXPERT_FP4_SCALE)) {
            routed_bytes += tensors[ti].num_bytes;
        }
        if (tensors[ti].role == PT_DS_ROLE_ENGRAM_WEIGHT ||
            tensors[ti].role == PT_DS_ROLE_ENGRAM_SCALE) {
            engram_bytes += tensors[ti].num_bytes;
        }

        /* Enforce weight <-> scale pairing for every quantized FP8, FP4, and Engram tensor. */
        if (tensors[ti].role == PT_DS_ROLE_FP8_WEIGHT ||
            tensors[ti].role == PT_DS_ROLE_EXPERT_FP4_WEIGHT ||
            tensors[ti].role == PT_DS_ROLE_ENGRAM_WEIGHT) {
            size_t nlen = strlen(tensors[ti].name);
            if (nlen < 8 || strcmp(tensors[ti].name + nlen - 7, ".weight") != 0) {
                ds_loader_err(err_buf, err_cap, "quantized weight '%s' lacks .weight suffix", tensors[ti].name);
                goto fail_validation;
            }
            char scale_name[160];
            memcpy(scale_name, tensors[ti].name, nlen - 7);
            memcpy(scale_name + (nlen - 7), ".scale", 7);
            if (name_map_find(&nmap, tensors, scale_name) < 0) {
                ds_loader_err(err_buf, err_cap, "missing companion scale tensor '%s'", scale_name);
                goto fail_validation;
            }
        }
    }

    if (declared_total > 0 && obs_total != declared_total) {
        ds_loader_err(err_buf, err_cap,
                      "metadata.total_size mismatch: declared %llu vs observed %llu",
                      (unsigned long long)declared_total, (unsigned long long)obs_total);
        goto fail_validation;
    }

    if (cfg->require_complete_backbone) {
        if (!require_tensor_present(&nmap, tensors, "embed.weight", err_buf, err_cap) ||
            !require_tensor_present(&nmap, tensors, "head.weight", err_buf, err_cap) ||
            !require_tensor_present(&nmap, tensors, "norm.weight", err_buf, err_cap)) {
            goto fail_validation;
        }
        static const char *const kReqLayerSuffixes[] = {
            "attn_norm.weight", "ffn_norm.weight", "attn.attn_sink",
            "attn.q_norm.weight", "attn.kv_norm.weight",
            "attn.wq_a.weight", "attn.wq_b.weight", "attn.wkv.weight",
            "attn.wo_a.weight", "attn.wo_b.weight",
            "ffn.gate.weight", "ffn.gate.bias",
            "ffn.shared_experts.w1.weight", "ffn.shared_experts.w2.weight", "ffn.shared_experts.w3.weight",
            "hc_attn_base", "hc_attn_fn", "hc_attn_scale",
            "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"
        };
        for (int64_t l = 0; l < cfg->n_layers; l++) {
            char tname[160];
            for (size_t si = 0; si < sizeof(kReqLayerSuffixes) / sizeof(kReqLayerSuffixes[0]); si++) {
                snprintf(tname, sizeof(tname), "layers.%lld.%s", (long long)l, kReqLayerSuffixes[si]);
                if (!require_tensor_present(&nmap, tensors, tname, err_buf, err_cap)) goto fail_validation;
            }
            for (int64_t e = 0; e < cfg->experts; e++) {
                snprintf(tname, sizeof(tname), "layers.%lld.ffn.experts.%lld.w1.weight", (long long)l, (long long)e);
                if (!require_tensor_present(&nmap, tensors, tname, err_buf, err_cap)) goto fail_validation;
                snprintf(tname, sizeof(tname), "layers.%lld.ffn.experts.%lld.w2.weight", (long long)l, (long long)e);
                if (!require_tensor_present(&nmap, tensors, tname, err_buf, err_cap)) goto fail_validation;
                snprintf(tname, sizeof(tname), "layers.%lld.ffn.experts.%lld.w3.weight", (long long)l, (long long)e);
                if (!require_tensor_present(&nmap, tensors, tname, err_buf, err_cap)) goto fail_validation;
            }
        }
        for (int i = 0; i < 2; i++) {
            char tname[160];
            int64_t el = cfg->engram_layers[i];
            snprintf(tname, sizeof(tname), "layers.%lld.engram.embed.weight", (long long)el);
            if (!require_tensor_present(&nmap, tensors, tname, err_buf, err_cap)) goto fail_validation;
            snprintf(tname, sizeof(tname), "layers.%lld.engram.wkv.weight", (long long)el);
            if (!require_tensor_present(&nmap, tensors, tname, err_buf, err_cap)) goto fail_validation;
            snprintf(tname, sizeof(tname), "layers.%lld.engram.q_weight", (long long)el);
            if (!require_tensor_present(&nmap, tensors, tname, err_buf, err_cap)) goto fail_validation;
            snprintf(tname, sizeof(tname), "layers.%lld.engram.k_weight", (long long)el);
            if (!require_tensor_present(&nmap, tensors, tname, err_buf, err_cap)) goto fail_validation;
        }
    }

    free(seen);
    name_map_free(&nmap);

    out_idx->cfg = *cfg;
    out_idx->cfg.engram_rows[0] = engram_rows[0];
    out_idx->cfg.engram_rows[1] = engram_rows[1];
    out_idx->declared_total_bytes = declared_total;
    out_idx->observed_total_bytes = obs_total;
    out_idx->routed_expert_bytes = routed_bytes;
    out_idx->engram_embed_bytes = engram_bytes;
    out_idx->non_engram_bytes = obs_total - engram_bytes;
    out_idx->num_shards = s_cnt;
    out_idx->shards = shards;
    out_idx->num_tensors = t_cnt;
    out_idx->tensors = tensors;
    return PT_OK;

fail_validation:
    for (size_t si = 0; si < s_cnt; si++) close_shard_mmap(&shards[si]);
    free(shards);
    free(seen);
    name_map_free(&nmap);
    free(tensors);
    return PT_ARGUMENT;
}

const PtDeepseekTensorDesc *pt_deepseek_index_find(const PtDeepseekIndex *idx,
                                                   const char *name,
                                                   const void **out_mmap_ptr) {
    if (out_mmap_ptr) *out_mmap_ptr = NULL;
    if (!idx || !name) return NULL;
    const char *canon = strip_model_prefix(name);
    for (size_t i = 0; i < idx->num_tensors; i++) {
        if (strcmp(idx->tensors[i].name, canon) == 0) {
            if (out_mmap_ptr) {
                const PtDeepseekShardMap *sh = &idx->shards[idx->tensors[i].shard_index];
                *out_mmap_ptr = sh->data_base + idx->tensors[i].data_offset_start;
            }
            return &idx->tensors[i];
        }
    }
    return NULL;
}

/* ---- Zero-Copy mmap Host 4-Gram Engram Gather (Layers 1 and 14) ---- */

void pt_deepseek_engram_close(PtDeepseekEngramHost *eng) {
    if (!eng) return;
    for (int i = 0; i < 4; i++) {
        free(eng->owned_bucket_allocs[i]);
    }
    free(eng->owned_token_map);
    memset(eng, 0, sizeof(*eng));
}

PtStatus pt_deepseek_engram_set_token_map(PtDeepseekEngramHost *eng,
                                          const uint32_t *token_map,
                                          size_t count) {
    if (!eng || !token_map || (int64_t)count != eng->vocab) return PT_ARGUMENT;
    for (size_t i = 0; i < count; i++) {
        if ((int64_t)token_map[i] >= eng->compressed_vocab) return PT_ARGUMENT;
    }
    uint32_t *copy = (uint32_t *)malloc(count * sizeof(uint32_t));
    if (!copy) return PT_MEMORY;
    memcpy(copy, token_map, count * sizeof(uint32_t));
    free(eng->owned_token_map);
    eng->owned_token_map = copy;
    eng->token_map = copy;
    if (eng->pad_id >= 0 && eng->pad_id < eng->vocab) {
        eng->pad_id = (int32_t)copy[eng->pad_id];
    }
    return PT_OK;
}

PtStatus pt_deepseek_engram_bind_index(const PtDeepseekIndex *idx,
                                       const uint32_t *optional_token_map,
                                       PtDeepseekEngramHost *out_eng,
                                       char *err_buf, size_t err_cap) {
    if (!out_eng) return PT_ARGUMENT;
    memset(out_eng, 0, sizeof(*out_eng));
    if (!idx) {
        ds_loader_err(err_buf, err_cap, "NULL PtDeepseekIndex");
        return PT_ARGUMENT;
    }
    if (idx->cfg.engram_dim != 256 || idx->cfg.engram_heads != 8 || idx->cfg.engram_max_ngram != 4) {
        ds_loader_err(err_buf, err_cap, "Host Engram gather requires max_ngram=4, heads=8, dim=256");
        return PT_ARGUMENT;
    }

    pthread_once(&g_engram_lut_once, init_engram_lut_once);

    int64_t derived_rows[2] = {0, 0};
    PtStatus lst = pt_deepseek_engram_derive_layout(&idx->cfg, out_eng->primes, out_eng->offsets, derived_rows);
    if (lst != PT_OK) {
        ds_loader_err(err_buf, err_cap, "failed to derive Engram bucket primes");
        return lst;
    }
    if (derived_rows[0] != idx->cfg.engram_rows[0] || derived_rows[1] != idx->cfg.engram_rows[1]) {
        ds_loader_err(err_buf, err_cap,
                      "Engram prime sum [%lld, %lld] != configured rows [%lld, %lld]",
                      (long long)derived_rows[0], (long long)derived_rows[1],
                      (long long)idx->cfg.engram_rows[0], (long long)idx->cfg.engram_rows[1]);
        return PT_ARGUMENT;
    }

    for (int slot = 0; slot < 2; slot++) {
        int64_t lid = idx->cfg.engram_layers[slot];
        out_eng->layer_ids[slot] = lid;
        out_eng->rows[slot] = derived_rows[slot];
        for (int k = 0; k < 4; k++) {
            out_eng->multipliers[slot][k] = kV41EngramMult[slot][k];
        }

        char wname[128], sname[128];
        snprintf(wname, sizeof(wname), "layers.%lld.engram.embed.weight", (long long)lid);
        snprintf(sname, sizeof(sname), "layers.%lld.engram.embed.scale", (long long)lid);
        const void *wptr = NULL;
        const void *sptr = NULL;
        const PtDeepseekTensorDesc *wd = pt_deepseek_index_find(idx, wname, &wptr);
        const PtDeepseekTensorDesc *sd = pt_deepseek_index_find(idx, sname, &sptr);
        if (!wd || !sd || !wptr || !sptr) {
            ds_loader_err(err_buf, err_cap, "missing mmap Engram tensors for layer %lld", (long long)lid);
            memset(out_eng, 0, sizeof(*out_eng));
            return PT_ARGUMENT;
        }
        out_eng->f8_weight[slot] = (const uint8_t *)wptr;
        out_eng->ue8m0_scale[slot] = (const uint8_t *)sptr;
    }

    out_eng->heads = 8;
    out_eng->head_dim = 256;
    out_eng->vocab = idx->cfg.vocab;
    out_eng->compressed_vocab = (idx->cfg.engram_compressed_vocab > 0)
                                    ? idx->cfg.engram_compressed_vocab
                                    : idx->cfg.vocab;
    out_eng->pad_id = (int32_t)idx->cfg.engram_pad_id;
    if (out_eng->pad_id < 0 || out_eng->pad_id >= out_eng->vocab) {
        memset(out_eng, 0, sizeof(*out_eng));
        ds_loader_err(err_buf, err_cap, "invalid engram_pad_id");
        return PT_ARGUMENT;
    }
    if (optional_token_map) {
        PtStatus mst = pt_deepseek_engram_set_token_map(out_eng, optional_token_map, (size_t)out_eng->vocab);
        if (mst != PT_OK) {
            memset(out_eng, 0, sizeof(*out_eng));
            ds_loader_err(err_buf, err_cap, "invalid optional_token_map");
            return mst;
        }
    }
    return PT_OK;
}

static bool resolve_lookback_4(const PtDeepseekEngramHost *eng,
                               const int32_t tok4[4],
                               uint64_t out_look[4]) {
    bool blocked = false;
    for (int j = 0; j < 4; j++) {
        int32_t raw = tok4[j];
        if (raw < 0) {
            if (raw < -1) return false;
            blocked = true;
        } else {
            if ((int64_t)raw >= eng->vocab) return false;
        }
        if (blocked) {
            out_look[j] = (uint64_t)(uint32_t)eng->pad_id;
        } else {
            uint32_t cid = eng->token_map ? eng->token_map[raw] : (uint32_t)raw;
            if ((int64_t)cid >= eng->compressed_vocab) return false;
            out_look[j] = (uint64_t)cid;
        }
    }
    return true;
}

static uint8_t decode_engram_row_256(const uint8_t *row_f8, const uint8_t *row_sc, uint16_t *dst_bf16) {
    uint8_t bad = 0u;
    for (int blk = 0; blk < 8; blk++) {
        uint16_t hi = (uint16_t)(((uint16_t)row_sc[blk]) << 8);
        const uint8_t *src = row_f8 + blk * 32;
        uint16_t *dst = dst_bf16 + blk * 32;
        for (int j = 0; j < 32; j++) {
            uint16_t lut_idx = (uint16_t)(hi | src[j]);
            bad |= g_f8_ue8m0_bad[lut_idx];
            dst[j] = g_f8_ue8m0_bf16[lut_idx];
        }
    }
    return bad;
}

static PtStatus gather_engram_impl(const PtDeepseekEngramHost *eng,
                                   int64_t layer_id,
                                   const int32_t *ngram_tokens_b4,
                                   int64_t batch_size,
                                   bool four_gram_only,
                                   int64_t *out_row_ids,
                                   uint16_t *out_bf16) {
    if (!eng || !ngram_tokens_b4 || !out_bf16 || batch_size < 1 || batch_size > 65536) {
        return PT_ARGUMENT;
    }
    int slot = -1;
    if (layer_id == eng->layer_ids[0]) slot = 0;
    else if (layer_id == eng->layer_ids[1]) slot = 1;
    if (slot < 0) {
        return PT_ARGUMENT;
    }
    const bool is_sharded = eng->sharded_mode[slot];
    if (!is_sharded && (!eng->f8_weight[slot] || !eng->ue8m0_scale[slot])) {
        return PT_ARGUMENT;
    }

    pthread_once(&g_engram_lut_once, init_engram_lut_once);

    const int64_t cols_per_tok = four_gram_only ? 8 : 24;
    const size_t total_rows = (size_t)batch_size * (size_t)cols_per_tok;
    const size_t total_bf16 = total_rows * 256u;

    /* Fast stack staging for decode/speculative batches (B <= 8); heap staging for large prefill B. */
    int64_t stack_ids[8 * 24];
    uint16_t stack_bf16[8 * 24 * 256];
    int64_t *stage_ids = stack_ids;
    uint16_t *stage_bf16 = stack_bf16;
    bool heap_staged = false;
    if (batch_size > 8) {
        stage_ids = (int64_t *)malloc(total_rows * sizeof(int64_t));
        stage_bf16 = (uint16_t *)malloc(total_bf16 * sizeof(uint16_t));
        if (!stage_ids || !stage_bf16) {
            free(stage_ids);
            free(stage_bf16);
            return PT_MEMORY;
        }
        heap_staged = true;
    }

    const uint64_t *mult = eng->multipliers[slot];
    const int64_t *primes = eng->primes[slot];
    const int64_t *offsets = eng->offsets[slot];
    const int64_t max_rows = eng->rows[slot];
    const uint8_t *w_base = eng->f8_weight[slot];
    const uint8_t *s_base = eng->ue8m0_scale[slot];
    const uint32_t bmask = eng->bucket_mask[slot];

    uint8_t any_bad = 0u;
    for (int64_t b = 0; b < batch_size; b++) {
        uint64_t look[4];
        if (!resolve_lookback_4(eng, ngram_tokens_b4 + b * 4, look)) {
            if (heap_staged) { free(stage_ids); free(stage_bf16); }
            return PT_ARGUMENT;
        }

        uint64_t r0 = look[0] * mult[0];
        uint64_t r2 = r0 ^ (look[1] * mult[1]);
        uint64_t r3 = r2 ^ (look[2] * mult[2]);
        uint64_t r4 = r3 ^ (look[3] * mult[3]);

        if (four_gram_only) {
            for (int h = 0; h < 8; h++) {
                int p_idx = 16 + h; /* 4-gram order = index 2 -> buckets 16..23 */
                int64_t local_row = (int64_t)(r4 % (uint64_t)primes[p_idx]);
                int64_t rid = local_row + offsets[p_idx];
                if (rid < 0 || rid >= max_rows) {
                    if (heap_staged) { free(stage_ids); free(stage_bf16); }
                    return PT_ARGUMENT;
                }
                size_t out_r = (size_t)b * 8u + (size_t)h;
                stage_ids[out_r] = rid;
                if (is_sharded) {
                    if ((bmask & (1u << p_idx)) != 0u) {
                        const uint8_t *bw = eng->bucket_f8[slot][p_idx];
                        const uint8_t *bs = eng->bucket_sc[slot][p_idx];
                        if (!bw || !bs) {
                            if (heap_staged) { free(stage_ids); free(stage_bf16); }
                            return PT_ARGUMENT;
                        }
                        any_bad |= decode_engram_row_256(
                            bw + (uint64_t)local_row * 256ULL,
                            bs + (uint64_t)local_row * 8ULL,
                            stage_bf16 + out_r * 256u
                        );
                    } else {
                        memset(stage_bf16 + out_r * 256u, 0, 256u * sizeof(uint16_t));
                    }
                } else {
                    any_bad |= decode_engram_row_256(
                        w_base + (uint64_t)rid * 256ULL,
                        s_base + (uint64_t)rid * 8ULL,
                        stage_bf16 + out_r * 256u
                    );
                }
            }
        } else {
            uint64_t rollings[3] = {r2, r3, r4};
            for (int ord = 0; ord < 3; ord++) {
                for (int h = 0; h < 8; h++) {
                    int p_idx = ord * 8 + h;
                    int64_t local_row = (int64_t)(rollings[ord] % (uint64_t)primes[p_idx]);
                    int64_t rid = local_row + offsets[p_idx];
                    if (rid < 0 || rid >= max_rows) {
                        if (heap_staged) { free(stage_ids); free(stage_bf16); }
                        return PT_ARGUMENT;
                    }
                    size_t out_r = (size_t)b * 24u + (size_t)p_idx;
                    stage_ids[out_r] = rid;
                    if (is_sharded) {
                        if ((bmask & (1u << p_idx)) != 0u) {
                            const uint8_t *bw = eng->bucket_f8[slot][p_idx];
                            const uint8_t *bs = eng->bucket_sc[slot][p_idx];
                            if (!bw || !bs) {
                                if (heap_staged) { free(stage_ids); free(stage_bf16); }
                                return PT_ARGUMENT;
                            }
                            any_bad |= decode_engram_row_256(
                                bw + (uint64_t)local_row * 256ULL,
                                bs + (uint64_t)local_row * 8ULL,
                                stage_bf16 + out_r * 256u
                            );
                        } else {
                            memset(stage_bf16 + out_r * 256u, 0, 256u * sizeof(uint16_t));
                        }
                    } else {
                        any_bad |= decode_engram_row_256(
                            w_base + (uint64_t)rid * 256ULL,
                            s_base + (uint64_t)rid * 8ULL,
                            stage_bf16 + out_r * 256u
                        );
                    }
                }
            }
        }
    }

    if (any_bad != 0u) {
        if (heap_staged) { free(stage_ids); free(stage_bf16); }
        return PT_ARGUMENT; /* atomic refusal: NaN E4M3/UE8M0 or BF16 overflow in table */
    }

    if (out_row_ids) {
        memcpy(out_row_ids, stage_ids, total_rows * sizeof(int64_t));
    }
    memcpy(out_bf16, stage_bf16, total_bf16 * sizeof(uint16_t));

    if (heap_staged) {
        free(stage_ids);
        free(stage_bf16);
    }
    return PT_OK;
}

PtStatus pt_deepseek_engram_gather_host(const PtDeepseekEngramHost *eng,
                                        int64_t layer_id,
                                        const int32_t *ngram_tokens_b4,
                                        int64_t batch_size,
                                        int64_t *out_row_ids_b8,
                                        uint16_t *out_bf16_b_8_256) {
    return gather_engram_impl(eng, layer_id, ngram_tokens_b4, batch_size,
                              true, out_row_ids_b8, out_bf16_b_8_256);
}

PtStatus pt_deepseek_engram_gather_all_orders_host(const PtDeepseekEngramHost *eng,
                                                   int64_t layer_id,
                                                   const int32_t *ngram_tokens_b4,
                                                   int64_t batch_size,
                                                   int64_t *out_row_ids_b24,
                                                   uint16_t *out_bf16_b_24_256) {
    return gather_engram_impl(eng, layer_id, ngram_tokens_b4, batch_size,
                              false, out_row_ids_b24, out_bf16_b_24_256);
}

/* ---- Token Map Loader & Single-Shard Host Engram Opener ---- */

static bool ds_env_flag(const char *name) {
    const char *v = getenv(name);
    return v && v[0] == '1' && v[1] == '\0';
}

static bool open_shard_fullpath(PtDeepseekShardMap *sh, const char *full_path, bool allow_wait,
                                char *err, size_t err_cap) {
    memset(sh, 0, sizeof(*sh));
    sh->fd = -1;
    if (!full_path || !full_path[0]) {
        ds_loader_err(err, err_cap, "empty shard path");
        return false;
    }
    const char *slash = strrchr(full_path, '/');
    const char *base_fn = slash ? (slash + 1) : full_path;
    snprintf(sh->filename, sizeof(sh->filename), "%.*s", (int)(sizeof(sh->filename) - 1u), base_fn);
    snprintf(sh->full_path, sizeof(sh->full_path), "%.*s", (int)(sizeof(sh->full_path) - 1u), full_path);

    sh->fd = open(full_path, O_RDONLY);
    if (sh->fd < 0 && errno == ENOENT && allow_wait && ds_env_flag("OA_WAIT_FOR_SHARD")) {
        for (int w = 0; w < 18000; w++) { /* up to 900s for sliding /dev/shm prefetcher */
            struct timespec ts = {0, 50000000L};
            nanosleep(&ts, NULL);
            sh->fd = open(full_path, O_RDONLY);
            if (sh->fd >= 0 || errno != ENOENT) break;
        }
    }
    if (sh->fd < 0) {
        ds_loader_err(err, err_cap, "open(%s) failed: %s", full_path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(sh->fd, &st) < 0 || st.st_size < 10) {
        ds_loader_err(err, err_cap, "invalid safetensors file size for %s", full_path);
        close(sh->fd);
        sh->fd = -1;
        return false;
    }
    sh->file_size = (size_t)st.st_size;
    void *base = mmap(NULL, sh->file_size, PROT_READ, MAP_PRIVATE, sh->fd, 0);
    if (base == MAP_FAILED) {
        ds_loader_err(err, err_cap, "mmap(%s) failed: %s", full_path, strerror(errno));
        close(sh->fd);
        sh->fd = -1;
        return false;
    }
    sh->mmap_base = (const uint8_t *)base;
    (void)posix_madvise(base, sh->file_size, POSIX_MADV_SEQUENTIAL);
    uint64_t hlen = 0;
    memcpy(&hlen, sh->mmap_base, 8);
    if (hlen == 0 || hlen > (uint64_t)(sh->file_size - 8) || hlen > (128ULL * 1024ULL * 1024ULL)) {
        ds_loader_err(err, err_cap, "corrupt safetensors header length %llu in %s",
                      (unsigned long long)hlen, full_path);
        munmap((void *)sh->mmap_base, sh->file_size);
        close(sh->fd);
        memset(sh, 0, sizeof(*sh));
        sh->fd = -1;
        return false;
    }
    sh->header_json = (char *)malloc((size_t)hlen + 1);
    if (!sh->header_json) {
        ds_loader_err(err, err_cap, "oom allocating header buffer for %s", full_path);
        munmap((void *)sh->mmap_base, sh->file_size);
        close(sh->fd);
        memset(sh, 0, sizeof(*sh));
        sh->fd = -1;
        return false;
    }
    memcpy(sh->header_json, sh->mmap_base + 8, (size_t)hlen);
    sh->header_json[hlen] = '\0';
    sh->header_len = (size_t)hlen;
    sh->data_base = sh->mmap_base + 8 + (size_t)hlen;
    sh->data_size = sh->file_size - 8 - (size_t)hlen;
    return true;
}

static void close_shard_stream(PtDeepseekShardMap *sh, bool allow_delete) {
    char saved[1024];
    saved[0] = '\0';
    if (allow_delete && sh->full_path[0] && ds_env_flag("OA_DELETE_SHARD_AFTER_READ")) {
        snprintf(saved, sizeof(saved), "%s", sh->full_path);
    }
    if (sh->mmap_base) {
        if (sh->fd == -2) {
            free((void *)sh->mmap_base);
        } else {
            if (allow_delete) (void)posix_madvise((void *)sh->mmap_base, sh->file_size, POSIX_MADV_DONTNEED);
            munmap((void *)sh->mmap_base, sh->file_size);
        }
    }
    if (sh->fd >= 0) close(sh->fd);
    free(sh->header_json);
    memset(sh, 0, sizeof(*sh));
    sh->fd = -1;
    if (saved[0]) (void)unlink(saved);
}

void pt_deepseek_shard_close(PtDeepseekShardMap *shard) {
    if (shard) close_shard_mmap(shard);
}

static bool find_tensor_in_shard(const PtDeepseekShardMap *sh, const char *want_canon,
                                 PtDeepseekTensorDesc *out_td, const uint8_t **out_ptr,
                                 char *err, size_t err_cap) {
    DsScan sc = {sh->header_json, sh->header_len, 0};
    scan_ws(&sc);
    if (sc.p >= sc.n || sc.s[sc.p] != '{') return false;
    sc.p++;
    scan_ws(&sc);
    if (sc.p < sc.n && sc.s[sc.p] == '}') return false;

    while (sc.p < sc.n) {
        char raw_key[192];
        if (!scan_str(&sc, raw_key, sizeof(raw_key))) return false;
        scan_ws(&sc);
        if (sc.p >= sc.n || sc.s[sc.p] != ':') return false;
        sc.p++;
        scan_ws(&sc);

        const char *canon = strip_model_prefix(raw_key);
        if (strcmp(raw_key, "__metadata__") == 0 || strcmp(canon, want_canon) != 0) {
            if (!scan_skip_value(&sc, 0)) return false;
        } else {
            if (sc.p >= sc.n || sc.s[sc.p] != '{') return false;
            sc.p++;
            char dt_str[32] = {0};
            int ndims = 0;
            int64_t shape[4] = {0, 0, 0, 0};
            uint64_t off0 = 0, off1 = 0;
            bool got_dt = false, got_sh = false, got_off = false;
            while (sc.p < sc.n) {
                char fk[64];
                if (!scan_str(&sc, fk, sizeof(fk))) return false;
                scan_ws(&sc);
                if (sc.p >= sc.n || sc.s[sc.p] != ':') return false;
                sc.p++;
                scan_ws(&sc);
                if (strcmp(fk, "dtype") == 0) {
                    if (!scan_str(&sc, dt_str, sizeof(dt_str))) return false;
                    got_dt = true;
                } else if (strcmp(fk, "shape") == 0) {
                    if (sc.p >= sc.n || sc.s[sc.p] != '[') return false;
                    sc.p++;
                    scan_ws(&sc);
                    if (sc.p < sc.n && sc.s[sc.p] == ']') { sc.p++; }
                    else {
                        while (sc.p < sc.n) {
                            uint64_t dv = 0;
                            if (ndims >= 4 || !scan_u64(&sc, &dv) || dv == 0) return false;
                            shape[ndims++] = (int64_t)dv;
                            scan_ws(&sc);
                            if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                            if (sc.p < sc.n && sc.s[sc.p] == ']') { sc.p++; break; }
                            return false;
                        }
                    }
                    got_sh = true;
                } else if (strcmp(fk, "data_offsets") == 0) {
                    if (sc.p >= sc.n || sc.s[sc.p] != '[') return false;
                    sc.p++;
                    if (!scan_u64(&sc, &off0)) return false;
                    scan_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ',') return false;
                    sc.p++;
                    if (!scan_u64(&sc, &off1)) return false;
                    scan_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ']') return false;
                    sc.p++;
                    got_off = true;
                } else {
                    if (!scan_skip_value(&sc, 0)) return false;
                }
                scan_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                return false;
            }
            if (!got_dt || !got_sh || !got_off || off1 < off0 || off1 > (uint64_t)sh->data_size) {
                ds_loader_err(err, err_cap, "invalid metadata for '%s' in %s", want_canon, sh->filename);
                return false;
            }
            memset(out_td, 0, sizeof(*out_td));
            snprintf(out_td->name, sizeof(out_td->name), "%s", want_canon);
            out_td->dtype = parse_st_dtype(dt_str);
            out_td->ndims = ndims;
            for (int d = 0; d < 4; d++) out_td->shape[d] = shape[d];
            out_td->data_offset_start = off0;
            out_td->data_offset_end = off1;
            out_td->num_bytes = off1 - off0;
            *out_ptr = sh->data_base ? (sh->data_base + off0) : NULL;
            return true;
        }
        scan_ws(&sc);
        if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
        if (sc.p < sc.n && sc.s[sc.p] == '}') break;
        return false;
    }
    ds_loader_err(err, err_cap, "missing tensor '%s' in %s", want_canon, sh->filename);
    return false;
}

PtStatus pt_deepseek_load_token_map_file(const char *path, size_t expected_vocab,
                                         uint32_t **out_map, char *err_buf, size_t err_cap) {
    if (!path || !out_map || expected_vocab == 0) return PT_ARGUMENT;
    *out_map = NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        ds_loader_err(err_buf, err_cap, "fopen(%s) failed: %s", path, strerror(errno));
        return PT_ARGUMENT;
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return PT_ARGUMENT; }
    long sz = ftell(fp);
    if (sz < 0 || (size_t)sz != expected_vocab * sizeof(uint32_t)) {
        fclose(fp);
        ds_loader_err(err_buf, err_cap, "token map size %ld != expected %zu bytes (%s)",
                      sz, expected_vocab * sizeof(uint32_t), path);
        return PT_ARGUMENT;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return PT_ARGUMENT; }
    uint32_t *buf = (uint32_t *)malloc(expected_vocab * sizeof(uint32_t));
    if (!buf) { fclose(fp); return PT_MEMORY; }
    if (fread(buf, sizeof(uint32_t), expected_vocab, fp) != expected_vocab) {
        free(buf);
        fclose(fp);
        ds_loader_err(err_buf, err_cap, "short read on token map %s", path);
        return PT_ARGUMENT;
    }
    fclose(fp);
    *out_map = buf;
    return PT_OK;
}

PtStatus pt_deepseek_engram_open_single_shard(const char *shard_path,
                                              const PtDeepseekLoaderConfig *cfg,
                                              int slot,
                                              const uint32_t *optional_token_map,
                                              PtDeepseekShardMap *out_shard,
                                              PtDeepseekEngramHost *out_eng,
                                              char *err_buf, size_t err_cap) {
    if (!shard_path || !cfg || (slot != 0 && slot != 1) || !out_shard || !out_eng) {
        return PT_ARGUMENT;
    }
    /* Initialize layout on out_eng if not yet initialized (layer_ids[0]==0 && layer_ids[1]==0). */
    if (out_eng->heads != 8 || out_eng->head_dim != 256) {
        memset(out_eng, 0, sizeof(*out_eng));
        out_eng->layer_ids[0] = cfg->engram_layers[0];
        out_eng->layer_ids[1] = cfg->engram_layers[1];
        out_eng->heads = cfg->engram_heads;
        out_eng->head_dim = cfg->engram_dim;
        out_eng->vocab = cfg->vocab;
        out_eng->compressed_vocab = (cfg->engram_compressed_vocab > 0)
                                    ? cfg->engram_compressed_vocab : cfg->vocab;
        out_eng->pad_id = (int32_t)cfg->engram_pad_id;
        memcpy(out_eng->multipliers, kV41EngramMult, sizeof(kV41EngramMult));
        PtStatus lst = pt_deepseek_engram_derive_layout(cfg, out_eng->primes,
                                                        out_eng->offsets, out_eng->rows);
        if (lst != PT_OK) {
            ds_loader_err(err_buf, err_cap, "failed to derive Engram prime layout");
            return lst;
        }
    }
    if (optional_token_map) {
        for (int64_t v = 0; v < out_eng->vocab; v++) {
            if ((int64_t)optional_token_map[v] >= out_eng->compressed_vocab) {
                ds_loader_err(err_buf, err_cap, "token_map[%lld]=%u >= compressed_vocab %lld",
                              (long long)v, optional_token_map[v], (long long)out_eng->compressed_vocab);
                return PT_ARGUMENT;
            }
        }
        out_eng->token_map = optional_token_map;
        if (out_eng->pad_id >= 0 && out_eng->pad_id < out_eng->vocab) {
            out_eng->pad_id = (int32_t)optional_token_map[out_eng->pad_id];
        }
    }

    if (!open_shard_fullpath(out_shard, shard_path, true, err_buf, err_cap)) {
        return PT_ARGUMENT;
    }
    (void)posix_madvise((void *)out_shard->mmap_base, out_shard->file_size, POSIX_MADV_RANDOM);

    char wname[128], sname[128];
    snprintf(wname, sizeof(wname), "layers.%lld.engram.embed.weight", (long long)cfg->engram_layers[slot]);
    snprintf(sname, sizeof(sname), "layers.%lld.engram.embed.scale", (long long)cfg->engram_layers[slot]);
    PtDeepseekTensorDesc wtd, std_desc;
    const uint8_t *wptr = NULL, *sptr = NULL;
    if (!find_tensor_in_shard(out_shard, wname, &wtd, &wptr, err_buf, err_cap) ||
        !find_tensor_in_shard(out_shard, sname, &std_desc, &sptr, err_buf, err_cap)) {
        close_shard_mmap(out_shard);
        return PT_ARGUMENT;
    }
    if (wtd.ndims != 2 || wtd.shape[0] != out_eng->rows[slot] || wtd.shape[1] != 256 ||
        std_desc.ndims != 2 || std_desc.shape[0] != out_eng->rows[slot] || std_desc.shape[1] != 8) {
        ds_loader_err(err_buf, err_cap, "Engram shard shape mismatch in %s (got [%lld,%lld], want [%lld,256])",
                      shard_path, (long long)wtd.shape[0], (long long)wtd.shape[1],
                      (long long)out_eng->rows[slot]);
        close_shard_mmap(out_shard);
        return PT_ARGUMENT;
    }
    out_eng->f8_weight[slot] = wptr;
    out_eng->ue8m0_scale[slot] = sptr;
    pthread_once(&g_engram_lut_once, init_engram_lut_once);
    return PT_OK;
}

/* ---- Remote / Local Range I/O & Sharded Host Engram Loader (IR2 / #1194) ---- */

static PtStatus ds_stat_size_any(const char *uri_or_path, const char *bearer_token,
                                 uint64_t *out_size, char *err, size_t err_cap) {
    if (!uri_or_path || !uri_or_path[0] || !out_size) return PT_ARGUMENT;
    if (pt_gcs_is_remote_uri(uri_or_path)) {
        return pt_gcs_stat_size(uri_or_path, bearer_token, out_size, err, err_cap);
    }
    struct stat st;
    if (stat(uri_or_path, &st) != 0 || st.st_size < 0) {
        ds_loader_err(err, err_cap, "stat(%s) failed: %s", uri_or_path, strerror(errno));
        return PT_ARGUMENT;
    }
    *out_size = (uint64_t)st.st_size;
    return PT_OK;
}

static PtStatus ds_read_range_any(const char *uri_or_path, const char *bearer_token,
                                  uint64_t offset, uint64_t num_bytes, int io_threads,
                                  uint8_t *dst, uint8_t *out_sha32,
                                  char *err, size_t err_cap) {
    if (num_bytes == 0) {
        if (out_sha32) memset(out_sha32, 0, 32);
        return PT_OK;
    }
    if (!uri_or_path || !dst) return PT_ARGUMENT;
    if (pt_gcs_is_remote_uri(uri_or_path)) {
        return pt_gcs_fetch_range_parallel(uri_or_path, bearer_token, offset, num_bytes,
                                           io_threads > 0 ? io_threads : 32,
                                           dst, out_sha32, err, err_cap);
    }
    int fd = open(uri_or_path, O_RDONLY);
    if (fd < 0) {
        ds_loader_err(err, err_cap, "open(%s) failed: %s", uri_or_path, strerror(errno));
        return PT_ARGUMENT;
    }
    uint64_t done = 0;
    while (done < num_bytes) {
        size_t want = (num_bytes - done > (64ULL << 20)) ? (size_t)(64ULL << 20) : (size_t)(num_bytes - done);
        ssize_t n = pread(fd, dst + done, want, (off_t)(offset + done));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            ds_loader_err(err, err_cap, "short pread(%s) at +%llu/%llu",
                          uri_or_path, (unsigned long long)(offset + done), (unsigned long long)num_bytes);
            close(fd);
            return PT_ARGUMENT;
        }
        done += (uint64_t)n;
    }
    close(fd);
    if (out_sha32) pt_sha256_bytes(dst, (size_t)num_bytes, out_sha32);
    return PT_OK;
}

static PtStatus ds_read_shard_header_only(const char *uri_or_path, const char *bearer_token,
                                          int io_threads, PtDeepseekShardMap *out_hdr_sh,
                                          char *err, size_t err_cap) {
    memset(out_hdr_sh, 0, sizeof(*out_hdr_sh));
    out_hdr_sh->fd = -1;
    uint64_t fsz = 0;
    PtStatus st = ds_stat_size_any(uri_or_path, bearer_token, &fsz, err, err_cap);
    if (st != PT_OK) return st;
    if (fsz < 16) {
        ds_loader_err(err, err_cap, "truncated safetensors (%llu B): %s",
                      (unsigned long long)fsz, uri_or_path);
        return PT_ARGUMENT;
    }
    uint8_t hbuf[8];
    st = ds_read_range_any(uri_or_path, bearer_token, 0, 8, 1, hbuf, NULL, err, err_cap);
    if (st != PT_OK) return st;
    uint64_t hlen = 0;
    memcpy(&hlen, hbuf, 8);
    if (hlen == 0 || hlen > fsz - 8ULL || hlen > (64ULL << 20)) {
        ds_loader_err(err, err_cap, "corrupt safetensors header length %llu in %s",
                      (unsigned long long)hlen, uri_or_path);
        return PT_ARGUMENT;
    }
    char *hjson = (char *)malloc((size_t)hlen + 1u);
    if (!hjson) return PT_MEMORY;
    st = ds_read_range_any(uri_or_path, bearer_token, 8ULL, hlen,
                           io_threads > 4 ? 4 : io_threads, (uint8_t *)hjson, NULL, err, err_cap);
    if (st != PT_OK) {
        free(hjson);
        return st;
    }
    hjson[hlen] = '\0';
    const char *slash = strrchr(uri_or_path, '/');
    const char *base_fn = slash ? (slash + 1) : uri_or_path;
    snprintf(out_hdr_sh->filename, sizeof(out_hdr_sh->filename), "%.*s",
             (int)(sizeof(out_hdr_sh->filename) - 1u), base_fn);
    snprintf(out_hdr_sh->full_path, sizeof(out_hdr_sh->full_path), "%.*s",
             (int)(sizeof(out_hdr_sh->full_path) - 1u), uri_or_path);
    out_hdr_sh->file_size = (size_t)fsz;
    out_hdr_sh->header_len = (size_t)hlen;
    out_hdr_sh->header_json = hjson;
    out_hdr_sh->data_size = (size_t)(fsz - 8ULL - hlen);
    out_hdr_sh->data_base = NULL;
    return PT_OK;
}

static const char *ds_dtype_name_str(PtDeepseekStDtype dt) {
    switch (dt) {
        case PT_DS_DTYPE_F32:     return "F32";
        case PT_DS_DTYPE_BF16:    return "BF16";
        case PT_DS_DTYPE_F8_E4M3: return "F8_E4M3";
        case PT_DS_DTYPE_F8_E8M0: return "F8_E8M0";
        case PT_DS_DTYPE_U8:      return "U8";
        case PT_DS_DTYPE_I8:      return "I8";
        default:                  return "U8";
    }
}

/* Range-fetch ONLY the 4 compact Engram projection tensors (`q_weight`, `k_weight`,
   `wkv.weight`, `wkv.scale` ~150 MiB) from a 101.5 GB Engram shard into a self-contained
   in-memory `fd = -2` PtDeepseekShardMap, while still validating all header data_offsets! */
static PtStatus ds_extract_engram_proj_from_hdr(const char *uri_or_path,
                                                const char *bearer_token,
                                                const PtDeepseekShardMap *hdr_sh,
                                                int64_t engram_layer,
                                                int io_threads,
                                                PtDeepseekShardMap *out_proj,
                                                char *err, size_t err_cap) {
    memset(out_proj, 0, sizeof(*out_proj));
    out_proj->fd = -1;

    /* Validate every descriptor in hdr_sh has in-bounds data_offsets <= data_size. */
    {
        DsScan vsc = {hdr_sh->header_json, hdr_sh->header_len, 0};
        scan_ws(&vsc);
        if (vsc.p >= vsc.n || vsc.s[vsc.p] != '{') return PT_ARGUMENT;
        vsc.p++;
        scan_ws(&vsc);
        while (vsc.p < vsc.n && vsc.s[vsc.p] != '}') {
            char rk[192];
            if (!scan_str(&vsc, rk, sizeof(rk))) return PT_ARGUMENT;
            scan_ws(&vsc);
            if (vsc.p >= vsc.n || vsc.s[vsc.p] != ':') return PT_ARGUMENT;
            vsc.p++;
            scan_ws(&vsc);
            if (strcmp(rk, "__metadata__") == 0) {
                if (!scan_skip_value(&vsc, 0)) return PT_ARGUMENT;
            } else {
                if (vsc.p >= vsc.n || vsc.s[vsc.p] != '{') return PT_ARGUMENT;
                vsc.p++;
                uint64_t o0 = 0, o1 = 0;
                bool got = false;
                while (vsc.p < vsc.n) {
                    char fk[64];
                    if (!scan_str(&vsc, fk, sizeof(fk))) return PT_ARGUMENT;
                    scan_ws(&vsc);
                    if (vsc.p >= vsc.n || vsc.s[vsc.p] != ':') return PT_ARGUMENT;
                    vsc.p++;
                    scan_ws(&vsc);
                    if (strcmp(fk, "data_offsets") == 0) {
                        if (vsc.p >= vsc.n || vsc.s[vsc.p] != '[') return PT_ARGUMENT;
                        vsc.p++;
                        if (!scan_u64(&vsc, &o0)) return PT_ARGUMENT;
                        scan_ws(&vsc);
                        if (vsc.p >= vsc.n || vsc.s[vsc.p] != ',') return PT_ARGUMENT;
                        vsc.p++;
                        if (!scan_u64(&vsc, &o1)) return PT_ARGUMENT;
                        scan_ws(&vsc);
                        if (vsc.p >= vsc.n || vsc.s[vsc.p] != ']') return PT_ARGUMENT;
                        vsc.p++;
                        got = true;
                    } else {
                        if (!scan_skip_value(&vsc, 0)) return PT_ARGUMENT;
                    }
                    scan_ws(&vsc);
                    if (vsc.p < vsc.n && vsc.s[vsc.p] == ',') { vsc.p++; continue; }
                    if (vsc.p < vsc.n && vsc.s[vsc.p] == '}') { vsc.p++; break; }
                    return PT_ARGUMENT;
                }
                if (!got || o1 < o0 || o1 > (uint64_t)hdr_sh->data_size) {
                    ds_loader_err(err, err_cap, "truncated or out-of-bounds tensor '%s' in %s", rk, hdr_sh->filename);
                    return PT_ARGUMENT;
                }
            }
            scan_ws(&vsc);
            if (vsc.p < vsc.n && vsc.s[vsc.p] == ',') { vsc.p++; continue; }
            if (vsc.p < vsc.n && vsc.s[vsc.p] == '}') break;
            return PT_ARGUMENT;
        }
    }

    static const char *const kProjSuf[4] = {
        "engram.q_weight", "engram.k_weight", "engram.wkv.weight", "engram.wkv.scale"
    };
    PtDeepseekTensorDesc tds[4];
    size_t total_pay = 0;
    for (int i = 0; i < 4; i++) {
        char cname[160];
        snprintf(cname, sizeof(cname), "layers.%lld.%s", (long long)engram_layer, kProjSuf[i]);
        const uint8_t *dummy = NULL;
        if (!find_tensor_in_shard(hdr_sh, cname, &tds[i], &dummy, err, err_cap)) {
            return PT_ARGUMENT;
        }
        total_pay += (size_t)tds[i].num_bytes;
    }

    char jhdr[2048];
    size_t jlen = 0;
    jlen += (size_t)snprintf(jhdr + jlen, sizeof(jhdr) - jlen, "{");
    size_t cur_off = 0;
    for (int i = 0; i < 4; i++) {
        jlen += (size_t)snprintf(
            jhdr + jlen, sizeof(jhdr) - jlen,
            "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%lld,%lld],\"data_offsets\":[%zu,%zu]}",
            i ? "," : "", tds[i].name, ds_dtype_name_str(tds[i].dtype),
            (long long)tds[i].shape[0], (long long)tds[i].shape[1],
            cur_off, cur_off + (size_t)tds[i].num_bytes);
        cur_off += (size_t)tds[i].num_bytes;
    }
    jlen += (size_t)snprintf(jhdr + jlen, sizeof(jhdr) - jlen, "}");
    while ((jlen & 7u) != 0u && jlen + 1 < sizeof(jhdr)) jhdr[jlen++] = ' ';
    jhdr[jlen] = '\0';

    size_t blob_sz = 8u + jlen + total_pay;
    uint8_t *blob = (uint8_t *)malloc(blob_sz);
    char *hcopy = (char *)malloc(jlen + 1u);
    if (!blob || !hcopy) {
        free(blob);
        free(hcopy);
        return PT_MEMORY;
    }
    uint64_t hlen64 = (uint64_t)jlen;
    memcpy(blob, &hlen64, 8u);
    memcpy(blob + 8u, jhdr, jlen);
    memcpy(hcopy, jhdr, jlen + 1u);

    uint64_t data_file_off = 8ULL + (uint64_t)hdr_sh->header_len;
    uint8_t *pay_dst = blob + 8u + jlen;
    size_t pay_pos = 0;
    for (int i = 0; i < 4; i++) {
        PtStatus rst = ds_read_range_any(
            uri_or_path, bearer_token,
            data_file_off + tds[i].data_offset_start, tds[i].num_bytes,
            io_threads, pay_dst + pay_pos, NULL, err, err_cap);
        if (rst != PT_OK) {
            free(blob);
            free(hcopy);
            return rst;
        }
        pay_pos += (size_t)tds[i].num_bytes;
    }

    snprintf(out_proj->filename, sizeof(out_proj->filename), "%s", hdr_sh->filename);
    snprintf(out_proj->full_path, sizeof(out_proj->full_path), "%s", hdr_sh->full_path);
    out_proj->fd = -2;
    out_proj->file_size = blob_sz;
    out_proj->header_len = jlen;
    out_proj->header_json = hcopy;
    out_proj->mmap_base = blob;
    out_proj->data_base = blob + 8u + jlen;
    out_proj->data_size = total_pay;
    return PT_OK;
}

PtStatus pt_deepseek_engram_stream_bucket_subset(const char *shard_uri_or_path,
                                                 const char *bearer_token,
                                                 const PtDeepseekLoaderConfig *cfg,
                                                 int slot,
                                                 uint32_t bucket_mask,
                                                 int io_threads,
                                                 const uint32_t *optional_token_map,
                                                 PtDeepseekEngramHost *out_eng,
                                                 PtDeepseekShardMap *out_proj_shard,
                                                 char *err_buf, size_t err_cap) {
    if (!shard_uri_or_path || !cfg || (slot != 0 && slot != 1) || !out_eng) {
        return PT_ARGUMENT;
    }
    if ((bucket_mask & ~0x00FFFFFFu) != 0u) {
        ds_loader_err(err_buf, err_cap, "invalid Engram bucket_mask 0x%08x", bucket_mask);
        return PT_ARGUMENT;
    }
    if (out_proj_shard) {
        memset(out_proj_shard, 0, sizeof(*out_proj_shard));
        out_proj_shard->fd = -1;
    }

    if (out_eng->heads != 8 || out_eng->head_dim != 256) {
        memset(out_eng, 0, sizeof(*out_eng));
        out_eng->layer_ids[0] = cfg->engram_layers[0];
        out_eng->layer_ids[1] = cfg->engram_layers[1];
        out_eng->heads = cfg->engram_heads;
        out_eng->head_dim = cfg->engram_dim;
        out_eng->vocab = cfg->vocab;
        out_eng->compressed_vocab = (cfg->engram_compressed_vocab > 0)
                                    ? cfg->engram_compressed_vocab : cfg->vocab;
        out_eng->pad_id = (int32_t)cfg->engram_pad_id;
        memcpy(out_eng->multipliers, kV41EngramMult, sizeof(kV41EngramMult));
        PtStatus lst = pt_deepseek_engram_derive_layout(cfg, out_eng->primes,
                                                        out_eng->offsets, out_eng->rows);
        if (lst != PT_OK) {
            ds_loader_err(err_buf, err_cap, "failed to derive Engram prime layout");
            return lst;
        }
    }
    if (optional_token_map && !out_eng->token_map) {
        for (int64_t v = 0; v < out_eng->vocab; v++) {
            if ((int64_t)optional_token_map[v] >= out_eng->compressed_vocab) {
                ds_loader_err(err_buf, err_cap, "token_map[%lld]=%u >= compressed_vocab %lld",
                              (long long)v, optional_token_map[v], (long long)out_eng->compressed_vocab);
                return PT_ARGUMENT;
            }
        }
        out_eng->token_map = optional_token_map;
        if (out_eng->pad_id >= 0 && out_eng->pad_id < out_eng->vocab) {
            out_eng->pad_id = (int32_t)optional_token_map[out_eng->pad_id];
        }
    }

    char auto_tok[2048] = {0};
    const char *eff_tok = bearer_token;
    if ((!eff_tok || !eff_tok[0]) && strncmp(shard_uri_or_path, "gs://", 5) == 0) {
        PtStatus tst = pt_gcs_fetch_access_token(auto_tok, sizeof(auto_tok), err_buf, err_cap);
        if (tst != PT_OK) return tst;
        eff_tok = auto_tok;
    }

    PtDeepseekShardMap hdr_sh;
    PtStatus st = ds_read_shard_header_only(shard_uri_or_path, eff_tok, io_threads, &hdr_sh, err_buf, err_cap);
    if (st != PT_OK) return st;

    char wname[128], sname[128];
    snprintf(wname, sizeof(wname), "layers.%lld.engram.embed.weight", (long long)cfg->engram_layers[slot]);
    snprintf(sname, sizeof(sname), "layers.%lld.engram.embed.scale", (long long)cfg->engram_layers[slot]);
    PtDeepseekTensorDesc wtd, std_desc;
    const uint8_t *dummy_w = NULL, *dummy_s = NULL;
    if (!find_tensor_in_shard(&hdr_sh, wname, &wtd, &dummy_w, err_buf, err_cap) ||
        !find_tensor_in_shard(&hdr_sh, sname, &std_desc, &dummy_s, err_buf, err_cap)) {
        close_shard_mmap(&hdr_sh);
        return PT_ARGUMENT;
    }
    if (wtd.ndims != 2 || wtd.shape[0] != out_eng->rows[slot] || wtd.shape[1] != 256 ||
        std_desc.ndims != 2 || std_desc.shape[0] != out_eng->rows[slot] || std_desc.shape[1] != 8) {
        ds_loader_err(err_buf, err_cap, "Engram shard shape mismatch in %s", shard_uri_or_path);
        close_shard_mmap(&hdr_sh);
        return PT_ARGUMENT;
    }

    if (out_proj_shard) {
        st = ds_extract_engram_proj_from_hdr(shard_uri_or_path, eff_tok, &hdr_sh,
                                             cfg->engram_layers[slot], io_threads,
                                             out_proj_shard, err_buf, err_cap);
        if (st != PT_OK) {
            close_shard_mmap(&hdr_sh);
            return st;
        }
    }

    uint64_t owned_rows = 0;
    for (int b = 0; b < 24; b++) {
        if ((bucket_mask & (1u << b)) != 0u) owned_rows += (uint64_t)out_eng->primes[slot][b];
    }

    free(out_eng->owned_bucket_allocs[slot * 2 + 0]);
    free(out_eng->owned_bucket_allocs[slot * 2 + 1]);
    out_eng->owned_bucket_allocs[slot * 2 + 0] = NULL;
    out_eng->owned_bucket_allocs[slot * 2 + 1] = NULL;
    for (int b = 0; b < 24; b++) {
        out_eng->bucket_f8[slot][b] = NULL;
        out_eng->bucket_sc[slot][b] = NULL;
    }

    if (owned_rows > 0) {
        uint8_t *f8_buf = (uint8_t *)malloc((size_t)(owned_rows * 256ULL));
        uint8_t *sc_buf = (uint8_t *)malloc((size_t)(owned_rows * 8ULL));
        if (!f8_buf || !sc_buf) {
            free(f8_buf);
            free(sc_buf);
            if (out_proj_shard) close_shard_mmap(out_proj_shard);
            close_shard_mmap(&hdr_sh);
            return PT_MEMORY;
        }
        out_eng->owned_bucket_allocs[slot * 2 + 0] = f8_buf;
        out_eng->owned_bucket_allocs[slot * 2 + 1] = sc_buf;

        const uint64_t data_off = 8ULL + (uint64_t)hdr_sh.header_len;
        uint64_t packed_row_cur = 0;
        int b = 0;
        while (b < 24) {
            if ((bucket_mask & (1u << b)) == 0u) { b++; continue; }
            int b_lo = b;
            uint64_t run_rows = 0;
            while (b < 24 && (bucket_mask & (1u << b)) != 0u) {
                out_eng->bucket_f8[slot][b] = f8_buf + (packed_row_cur + run_rows) * 256ULL;
                out_eng->bucket_sc[slot][b] = sc_buf + (packed_row_cur + run_rows) * 8ULL;
                run_rows += (uint64_t)out_eng->primes[slot][b];
                b++;
            }
            uint64_t src_row0 = (uint64_t)out_eng->offsets[slot][b_lo];
            st = ds_read_range_any(shard_uri_or_path, eff_tok,
                                   data_off + wtd.data_offset_start + src_row0 * 256ULL,
                                   run_rows * 256ULL, io_threads,
                                   f8_buf + packed_row_cur * 256ULL, NULL, err_buf, err_cap);
            if (st == PT_OK) {
                st = ds_read_range_any(shard_uri_or_path, eff_tok,
                                       data_off + std_desc.data_offset_start + src_row0 * 8ULL,
                                       run_rows * 8ULL, io_threads > 8 ? 8 : io_threads,
                                       sc_buf + packed_row_cur * 8ULL, NULL, err_buf, err_cap);
            }
            if (st != PT_OK) {
                free(out_eng->owned_bucket_allocs[slot * 2 + 0]);
                free(out_eng->owned_bucket_allocs[slot * 2 + 1]);
                out_eng->owned_bucket_allocs[slot * 2 + 0] = NULL;
                out_eng->owned_bucket_allocs[slot * 2 + 1] = NULL;
                if (out_proj_shard) close_shard_mmap(out_proj_shard);
                close_shard_mmap(&hdr_sh);
                return st;
            }
            packed_row_cur += run_rows;
        }
    }

    close_shard_mmap(&hdr_sh);
    out_eng->sharded_mode[slot] = true;
    out_eng->bucket_mask[slot] = bucket_mask;
    pthread_once(&g_engram_lut_once, init_engram_lut_once);
    return PT_OK;
}
/* ---- Streaming Hybrid TPxEP PJRT Weight Uploader ---- */

static void ds_bf16_to_f32_vec(const uint8_t *src_bf16, float *dst_f32, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint16_t bf = 0;
        memcpy(&bf, src_bf16 + i * 2u, 2u);
        uint32_t bits = ((uint32_t)bf) << 16;
        memcpy(&dst_f32[i], &bits, 4u);
    }
}

static void ds_mul_bf16_into_f32(const uint8_t *src_bf16, float *acc_f32, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint16_t bf = 0;
        memcpy(&bf, src_bf16 + i * 2u, 2u);
        uint32_t bits = ((uint32_t)bf) << 16;
        float v = 0.0f;
        memcpy(&v, &bits, 4u);
        acc_f32[i] *= v;
    }
}

static void ds_precompute_yarn_rope_c(bool compressed, int64_t rope_dim, int64_t max_seq, float *out_cs) {
    int64_t hd = rope_dim / 2;
    double base = compressed ? 160000.0 : 10000.0;
    const double pi = 3.141592653589793;
    double low = floor((double)rope_dim * log(65536.0 / (32.0 * 2.0 * pi)) / (2.0 * log(160000.0)));
    if (low < 0.0) low = 0.0;
    double high = -floor(-(double)rope_dim * log(65536.0 / (1.0 * 2.0 * pi)) / (2.0 * log(160000.0)));
    if (high > (double)(rope_dim - 1)) high = (double)(rope_dim - 1);
    double span = (high - low > 0.001) ? (high - low) : 0.001;

    float freqs[128];
    for (int64_t j = 0; j < hd; j++) {
        double exponent = (double)(2 * j) / (double)rope_dim;
        float freq = (float)(1.0 / pow(base, exponent));
        if (compressed) {
            double raw_r = ((double)j - low) / span;
            double ramp = (raw_r < 0.0) ? 0.0 : ((raw_r > 1.0) ? 1.0 : raw_r);
            float smooth = (float)(1.0 - ramp);
            freq = (freq / 16.0f) * (1.0f - smooth) + freq * smooth;
        }
        freqs[j] = freq;
    }
    for (int64_t p = 0; p < max_seq; p++) {
        float *row = out_cs + (size_t)p * (size_t)rope_dim;
        for (int64_t j = 0; j < hd; j++) {
            double ang = (double)((float)p * freqs[j]);
            row[j] = (float)cos(ang);
            row[hd + j] = (float)sin(ang);
        }
    }
}

static void ds_precompute_rope_freqs_c(bool compressed, int64_t rope_dim, float *out_row) {
    int64_t hd = rope_dim / 2;
    double base = compressed ? 160000.0 : 10000.0;
    const double pi = 3.141592653589793;
    double low = floor((double)rope_dim * log(65536.0 / (32.0 * 2.0 * pi)) / (2.0 * log(160000.0)));
    if (low < 0.0) low = 0.0;
    double high = -floor(-(double)rope_dim * log(65536.0 / (1.0 * 2.0 * pi)) / (2.0 * log(160000.0)));
    if (high > (double)(rope_dim - 1)) high = (double)(rope_dim - 1);
    double span = (high - low > 0.001) ? (high - low) : 0.001;
    for (int64_t j = 0; j < hd; j++) {
        double exponent = (double)(2 * j) / (double)rope_dim;
        float freq = (float)(1.0 / pow(base, exponent));
        if (compressed) {
            double raw_r = ((double)j - low) / span;
            double ramp = (raw_r < 0.0) ? 0.0 : ((raw_r > 1.0) ? 1.0 : raw_r);
            float smooth = (float)(1.0 - ramp);
            freq = (freq / 16.0f) * (1.0f - smooth) + freq * smooth;
        }
        out_row[j] = freq;
        out_row[hd + j] = freq;
    }
}

static const PtMemoryLayout *ds_opt_layout(const PtMemoryLayout *layouts, size_t n_layouts, int slot) {
    if (!layouts || slot < 0 || (size_t)slot >= n_layouts) return NULL;
    return layouts[slot].valid ? &layouts[slot] : NULL;
}

PtStatus pt_deepseek_tpu_reset_kv_caches(PtDeepseekTpuWeights *w) {
    if (!w || w->num_local_devs == 0) return PT_ARGUMENT;
    const PtDeepseekLoaderConfig *c = &w->cfg;
    size_t n_local = w->num_local_devs;
    int64_t L = c->n_layers;
    int64_t b = w->kv_batch > 0 ? w->kv_batch : 1;
    int64_t W = w->sliding_window > 0 ? w->sliding_window : 128;
    int64_t C_glob = w->max_comp_seq > 0 ? w->max_comp_seq : 2048;
    int64_t C = (w->tp_shard_comp_kv && w->tp_ways > 1) ? (C_glob / w->tp_ways) : C_glob;
    int64_t d = c->head_dim;
    int64_t idim = c->index_dim;

    int64_t d_win[4]   = {L, b, W, d};
    int64_t d_comp[4]  = {4, b, C, d};
    int64_t d_idxk[4]  = {4, b, C, idim};
    int64_t d_carry[4] = {3, b, 2, d};

    size_t sz_win   = (size_t)L * (size_t)b * (size_t)W * (size_t)d * 2u;
    size_t sz_comp  = 4u * (size_t)b * (size_t)C * (size_t)d * 2u;
    size_t sz_idxk  = 4u * (size_t)b * (size_t)C * (size_t)idim * 2u;
    size_t sz_carry = 3u * (size_t)b * 2u * (size_t)d * 4u;
    size_t max_sz = sz_win;
    if (sz_comp > max_sz) max_sz = sz_comp;
    if (sz_idxk > max_sz) max_sz = sz_idxk;
    if (sz_carry > max_sz) max_sz = sz_carry;

    void *zeros = calloc(1, max_sz ? max_sz : 1u);
    if (!zeros) return PT_MEMORY;

    for (int s = PT_DS41_ARG_WIN_KV; s <= PT_DS41_ARG_COMP_CARRY; s++) {
        (void)pt_replicated_destroy(&w->slots[s]);
    }
    const PtMemoryLayout *l0 = w->kv_layouts[0].valid ? &w->kv_layouts[0] : NULL;
    const PtMemoryLayout *l1 = w->kv_layouts[1].valid ? &w->kv_layouts[1] : NULL;
    const PtMemoryLayout *l2 = w->kv_layouts[2].valid ? &w->kv_layouts[2] : NULL;
    const PtMemoryLayout *l3 = w->kv_layouts[3].valid ? &w->kv_layouts[3] : NULL;

    PtStatus st = pt_upload_replicated_with_layout(n_local, zeros, PJRT_Buffer_Type_BF16, d_win, 4, l0, &w->slots[PT_DS41_ARG_WIN_KV]);
    if (st == PT_OK) st = pt_upload_replicated_with_layout(n_local, zeros, PJRT_Buffer_Type_BF16, d_comp, 4, l1, &w->slots[PT_DS41_ARG_COMP_KV]);
    if (st == PT_OK) st = pt_upload_replicated_with_layout(n_local, zeros, PJRT_Buffer_Type_BF16, d_idxk, 4, l2, &w->slots[PT_DS41_ARG_IDX_K]);
    if (st == PT_OK) st = pt_upload_replicated_with_layout(n_local, zeros, PJRT_Buffer_Type_F32, d_carry, 4, l3, &w->slots[PT_DS41_ARG_COMP_CARRY]);
    free(zeros);
    return st;
}

PtStatus pt_deepseek_tpu_reset_dspark_kv(PtDeepseekTpuWeights *w) {
    if (!w || w->num_local_devs == 0) return PT_ARGUMENT;
    if (!w->has_dspark) return PT_OK;
    int64_t DL = w->cfg.dspark_layers > 0 ? w->cfg.dspark_layers : 3;
    int64_t W = w->sliding_window > 0 ? w->sliding_window : 128;
    int64_t d = w->cfg.head_dim;
    int64_t d_win[4] = {DL, 1, W, d};
    size_t sz = (size_t)DL * (size_t)W * (size_t)d * 2u;
    void *zeros = calloc(1, sz ? sz : 1u);
    if (!zeros) return PT_MEMORY;
    (void)pt_replicated_destroy(&w->dspark_slots[PT_DS41_DSPARK_ARG_MTP_WIN_KV]);
    PtStatus st = pt_upload_replicated_with_layout(
        w->num_local_devs, zeros, PJRT_Buffer_Type_BF16, d_win, 4, NULL,
        &w->dspark_slots[PT_DS41_DSPARK_ARG_MTP_WIN_KV]);
    free(zeros);
    return st;
}

PtStatus pt_deepseek_tpu_weights_destroy(PtDeepseekTpuWeights *w) {
    if (!w) return PT_OK;
    PtStatus first = PT_OK;
    for (int i = 0; i < PT_DS41_DECODE_NUM_ARGS; i++) {
        PtStatus st = pt_replicated_destroy(&w->slots[i]);
        if (first == PT_OK && st != PT_OK) first = st;
    }
    for (int i = 0; i < PT_DS41_DSPARK_NUM_ARGS; i++) {
        if (i == PT_DS41_DSPARK_ARG_TOK_EMB ||
            i == PT_DS41_DSPARK_ARG_ROPE_WIN_CS ||
            i == PT_DS41_DSPARK_ARG_LM_HEAD) {
            memset(&w->dspark_slots[i], 0, sizeof(w->dspark_slots[i]));
            continue;
        }
        PtStatus st = pt_replicated_destroy(&w->dspark_slots[i]);
        if (first == PT_OK && st != PT_OK) first = st;
    }
    memset(w, 0, sizeof(*w));
    return first;
}

typedef struct {
    const PtDeepseekLoaderConfig *cfg;
    int tp_ways;
    int ep_ways;
    int num_replicas;
    size_t n_local;
    int reps[64];
    int tp_ranks[64];
    /* Unique TP ranks present on this host (at most 64): */
    int uniq_tp[64];
    int dev_to_utp[64];
    size_t n_utp;

    /* Derived dimensions */
    int64_t L, h, hc, hcd, mix_n, d, rd, ql, ol, E;
    int64_t vl, qh_loc, q_dim_loc, q_blk, g_loc, g_dim, o_loc, ol_blk;
    int64_t ih_loc, idim, iq_loc, iq_blk, e_slot, mi_slot, mi_sh, sh_blk;
    int64_t h_blk, ql_blk, d_blk, eflat, ekv_out, ekv_blk, ef_blk;

    /* Replicated staging buffers (1 copy per host) */
    uint8_t *eng_wkv_f8, *eng_wkv_sc;
    float   *eng_qkw;
    float   *hc_attn_fn, *hc_attn_scale, *hc_attn_base;
    float   *hc_ffn_fn, *hc_ffn_scale, *hc_ffn_base;
    float   *attn_norm_w, *q_norm_w, *kv_norm_w, *ffn_norm_w;
    uint8_t *wq_a_f8, *wq_a_sc, *wkv_f8, *wkv_sc;
    uint16_t *comp_wkv_bf, *comp_wgate_bf, *idx_wk_bf, *moe_gate_w;
    float   *comp_norm_w, *idx_knorm_w, *moe_gate_b;

    /* TP-sharded staging buffers [n_utp] */
    uint8_t  *wq_b_f8[64], *wq_b_sc[64];
    uint8_t  *idx_wqb_f8[64], *idx_wqb_sc[64];
    uint16_t *idx_wproj_bf[64];
    float    *attn_sink[64];
    uint16_t *wo_a_bf[64];
    uint8_t  *wo_b_f8[64], *wo_b_sc[64];
    uint8_t  *sh_w1_f8[64], *sh_w1_sc[64], *sh_w3_f8[64], *sh_w3_sc[64], *sh_w2_f8[64], *sh_w2_sc[64];

    /* Per-local-device routed expert staging buffers [n_local] */
    uint8_t  *moe_w1_p[64], *moe_w1_s[64], *moe_w3_p[64], *moe_w3_s[64], *moe_w2_p[64], *moe_w2_s[64];

    /* Completion tracking */
    bool seen_embed, seen_norm, seen_head;
    bool seen_eng_wkv[2], seen_eng_sc[2], seen_eng_q[2], seen_eng_k[2];
    uint32_t seen_layer_dense[64]; /* bitmask of 18 per-layer dense tensors */
    uint32_t seen_layer_exp_w1[64], seen_layer_exp_w2[64], seen_layer_exp_w3[64];

    /* Optional 3-layer DSpark MTP staging (allocated iff load_dspark == true) */
    bool load_dspark;
    int64_t DL, DE, de_slot, mr, h3, h3_blk;
    uint8_t  *d_main_proj_f8, *d_main_proj_sc;
    float    *d_main_norm_w, *d_mtp_norm_w, *d_conf_w;
    float    *d_hc_attn_fn, *d_hc_attn_scale, *d_hc_attn_base;
    float    *d_hc_ffn_fn, *d_hc_ffn_scale, *d_hc_ffn_base;
    float    *d_attn_norm_w, *d_q_norm_w, *d_kv_norm_w, *d_ffn_norm_w;
    uint8_t  *d_wq_a_f8, *d_wq_a_sc, *d_wkv_f8, *d_wkv_sc;
    uint16_t *d_moe_gate_w;
    float    *d_moe_gate_b;
    uint8_t  *d_wq_b_f8[64], *d_wq_b_sc[64];
    float    *d_attn_sink[64];
    uint16_t *d_wo_a_bf[64];
    uint8_t  *d_wo_b_f8[64], *d_wo_b_sc[64];
    uint8_t  *d_sh_w1_f8[64], *d_sh_w1_sc[64], *d_sh_w3_f8[64], *d_sh_w3_sc[64], *d_sh_w2_f8[64], *d_sh_w2_sc[64];
    uint8_t  *d_moe_w1_p[64], *d_moe_w1_s[64], *d_moe_w3_p[64], *d_moe_w3_s[64], *d_moe_w2_p[64], *d_moe_w2_s[64];
    bool     seen_d_main_proj_w, seen_d_main_proj_s, seen_d_main_norm;
    bool     seen_d_mtp_norm, seen_d_conf, seen_d_markov_emb, seen_d_markov_head;
    uint32_t seen_d_dense[8];
    uint32_t seen_d_exp_w1[8], seen_d_exp_w2[8], seen_d_exp_w3[8];
} DsStreamStage;

static void ds_copy_col_slice(const uint8_t *src, uint8_t *dst, int64_t rows,
                              int64_t full_cols, int64_t col_off, int64_t slice_cols) {
    for (int64_t r = 0; r < rows; r++) {
        memcpy(dst + (size_t)r * (size_t)slice_cols,
               src + (size_t)r * (size_t)full_cols + (size_t)col_off,
               (size_t)slice_cols);
    }
}

static int ds_kv_source_slot_c(int64_t l) {
    if (l == 2) return 0;
    if (l == 8) return 1;
    if (l == 14) return 2;
    if (l == 20) return 3;
    return -1;
}

static int ds_idx_source_slot_c(int64_t l) {
    static const int64_t kOwners[8] = {2, 8, 14, 20, 24, 28, 32, 36};
    for (int i = 0; i < 8; i++) {
        if (kOwners[i] == l) return i;
    }
    return -1;
}
static void ds_free_stage(DsStreamStage *s) {
    if (!s) return;
    free(s->eng_wkv_f8); free(s->eng_wkv_sc); free(s->eng_qkw);
    free(s->hc_attn_fn); free(s->hc_attn_scale); free(s->hc_attn_base);
    free(s->hc_ffn_fn); free(s->hc_ffn_scale); free(s->hc_ffn_base);
    free(s->attn_norm_w); free(s->q_norm_w); free(s->kv_norm_w); free(s->ffn_norm_w);
    free(s->wq_a_f8); free(s->wq_a_sc); free(s->wkv_f8); free(s->wkv_sc);
    free(s->comp_wkv_bf); free(s->comp_wgate_bf); free(s->idx_wk_bf); free(s->moe_gate_w);
    free(s->comp_norm_w); free(s->idx_knorm_w); free(s->moe_gate_b);
    for (size_t u = 0; u < s->n_utp; u++) {
        free(s->wq_b_f8[u]); free(s->wq_b_sc[u]);
        free(s->idx_wqb_f8[u]); free(s->idx_wqb_sc[u]); free(s->idx_wproj_bf[u]);
        free(s->attn_sink[u]); free(s->wo_a_bf[u]); free(s->wo_b_f8[u]); free(s->wo_b_sc[u]);
        free(s->sh_w1_f8[u]); free(s->sh_w1_sc[u]); free(s->sh_w3_f8[u]);
        free(s->sh_w3_sc[u]); free(s->sh_w2_f8[u]); free(s->sh_w2_sc[u]);
    }
    for (size_t d = 0; d < s->n_local; d++) {
        free(s->moe_w1_p[d]); free(s->moe_w1_s[d]);
        free(s->moe_w3_p[d]); free(s->moe_w3_s[d]);
        free(s->moe_w2_p[d]); free(s->moe_w2_s[d]);
    }
    free(s->d_main_proj_f8); free(s->d_main_proj_sc);
    free(s->d_main_norm_w); free(s->d_mtp_norm_w); free(s->d_conf_w);
    free(s->d_hc_attn_fn); free(s->d_hc_attn_scale); free(s->d_hc_attn_base);
    free(s->d_hc_ffn_fn); free(s->d_hc_ffn_scale); free(s->d_hc_ffn_base);
    free(s->d_attn_norm_w); free(s->d_q_norm_w); free(s->d_kv_norm_w); free(s->d_ffn_norm_w);
    free(s->d_wq_a_f8); free(s->d_wq_a_sc); free(s->d_wkv_f8); free(s->d_wkv_sc);
    free(s->d_moe_gate_w); free(s->d_moe_gate_b);
    for (size_t u = 0; u < s->n_utp; u++) {
        free(s->d_wq_b_f8[u]); free(s->d_wq_b_sc[u]);
        free(s->d_attn_sink[u]); free(s->d_wo_a_bf[u]); free(s->d_wo_b_f8[u]); free(s->d_wo_b_sc[u]);
        free(s->d_sh_w1_f8[u]); free(s->d_sh_w1_sc[u]); free(s->d_sh_w3_f8[u]);
        free(s->d_sh_w3_sc[u]); free(s->d_sh_w2_f8[u]); free(s->d_sh_w2_sc[u]);
    }
    for (size_t d = 0; d < s->n_local; d++) {
        free(s->d_moe_w1_p[d]); free(s->d_moe_w1_s[d]);
        free(s->d_moe_w3_p[d]); free(s->d_moe_w3_s[d]);
        free(s->d_moe_w2_p[d]); free(s->d_moe_w2_s[d]);
    }
}

static bool ds_alloc_stage(DsStreamStage *s) {
    const size_t L = (size_t)s->L, h = (size_t)s->h, hc = (size_t)s->hc;
    const size_t hcd = (size_t)s->hcd, mix_n = (size_t)s->mix_n, d = (size_t)s->d;
    const size_t ql = (size_t)s->ql, E = (size_t)s->E;
    const size_t idim = (size_t)s->idim;

    s->eng_wkv_f8   = (uint8_t *)calloc(2u * (size_t)s->ekv_out * (size_t)s->eflat, 1u);
    s->eng_wkv_sc   = (uint8_t *)calloc(2u * (size_t)s->ekv_blk * (size_t)s->ef_blk, 1u);
    s->eng_qkw      = (float *)calloc(2u * hc * h, sizeof(float));
    s->hc_attn_fn   = (float *)calloc(L * mix_n * hcd, sizeof(float));
    s->hc_attn_scale= (float *)calloc(L * 3u, sizeof(float));
    s->hc_attn_base = (float *)calloc(L * mix_n, sizeof(float));
    s->hc_ffn_fn    = (float *)calloc(L * mix_n * hcd, sizeof(float));
    s->hc_ffn_scale = (float *)calloc(L * 3u, sizeof(float));
    s->hc_ffn_base  = (float *)calloc(L * mix_n, sizeof(float));
    s->attn_norm_w  = (float *)calloc(L * h, sizeof(float));
    s->wq_a_f8      = (uint8_t *)calloc(L * ql * h, 1u);
    s->wq_a_sc      = (uint8_t *)calloc(L * (size_t)s->ql_blk * (size_t)s->h_blk, 1u);
    s->q_norm_w     = (float *)calloc(L * ql, sizeof(float));
    s->wkv_f8       = (uint8_t *)calloc(L * d * h, 1u);
    s->wkv_sc       = (uint8_t *)calloc(L * (size_t)s->d_blk * (size_t)s->h_blk, 1u);
    s->kv_norm_w    = (float *)calloc(L * d, sizeof(float));
    s->comp_wkv_bf  = (uint16_t *)calloc(4u * d * h, sizeof(uint16_t));
    s->comp_wgate_bf= (uint16_t *)calloc(3u * d * h, sizeof(uint16_t));
    s->comp_norm_w  = (float *)calloc(4u * d, sizeof(float));
    s->idx_wk_bf    = (uint16_t *)calloc(4u * idim * d, sizeof(uint16_t));
    s->idx_knorm_w  = (float *)calloc(4u * idim, sizeof(float));
    s->ffn_norm_w   = (float *)calloc(L * h, sizeof(float));
    s->moe_gate_w   = (uint16_t *)calloc(L * E * h, sizeof(uint16_t));
    s->moe_gate_b   = (float *)calloc(L * E, sizeof(float));

    if (!s->eng_wkv_f8 || !s->eng_wkv_sc || !s->eng_qkw || !s->hc_attn_fn || !s->hc_attn_scale ||
        !s->hc_attn_base || !s->hc_ffn_fn || !s->hc_ffn_scale || !s->hc_ffn_base || !s->attn_norm_w ||
        !s->wq_a_f8 || !s->wq_a_sc || !s->q_norm_w || !s->wkv_f8 || !s->wkv_sc || !s->kv_norm_w ||
        !s->comp_wkv_bf || !s->comp_wgate_bf || !s->comp_norm_w || !s->idx_wk_bf || !s->idx_knorm_w ||
        !s->ffn_norm_w || !s->moe_gate_w || !s->moe_gate_b) {
        return false;
    }
    for (size_t i = 0; i < 2u * hc * h; i++) s->eng_qkw[i] = 1.0f;
    for (size_t i = 0; i < 2u * (size_t)s->ekv_blk * (size_t)s->ef_blk; i++) s->eng_wkv_sc[i] = 127u;
    for (size_t i = 0; i < 4u * d; i++) s->comp_norm_w[i] = 1.0f;
    for (size_t i = 0; i < 4u * idim; i++) s->idx_knorm_w[i] = 1.0f;

    for (size_t u = 0; u < s->n_utp; u++) {
        s->wq_b_f8[u]     = (uint8_t *)calloc(L * (size_t)s->q_dim_loc * ql, 1u);
        s->wq_b_sc[u]     = (uint8_t *)calloc(L * (size_t)s->q_blk * (size_t)s->ql_blk, 1u);
        s->idx_wqb_f8[u]  = (uint8_t *)calloc(8u * (size_t)s->iq_loc * ql, 1u);
        s->idx_wqb_sc[u]  = (uint8_t *)calloc(8u * (size_t)s->iq_blk * (size_t)s->ql_blk, 1u);
        s->idx_wproj_bf[u]= (uint16_t *)calloc(8u * (size_t)s->ih_loc * h, sizeof(uint16_t));
        s->attn_sink[u]   = (float *)calloc(L * (size_t)s->qh_loc, sizeof(float));
        s->wo_a_bf[u]     = (uint16_t *)calloc(L * (size_t)s->o_loc * (size_t)s->g_dim, sizeof(uint16_t));
        s->wo_b_f8[u]     = (uint8_t *)calloc(L * h * (size_t)s->o_loc, 1u);
        s->wo_b_sc[u]     = (uint8_t *)calloc(L * (size_t)s->h_blk * (size_t)s->ol_blk, 1u);
        s->sh_w1_f8[u]    = (uint8_t *)calloc(L * (size_t)s->mi_sh * h, 1u);
        s->sh_w1_sc[u]    = (uint8_t *)calloc(L * (size_t)s->sh_blk * (size_t)s->h_blk, 1u);
        s->sh_w3_f8[u]    = (uint8_t *)calloc(L * (size_t)s->mi_sh * h, 1u);
        s->sh_w3_sc[u]    = (uint8_t *)calloc(L * (size_t)s->sh_blk * (size_t)s->h_blk, 1u);
        s->sh_w2_f8[u]    = (uint8_t *)calloc(L * h * (size_t)s->mi_sh, 1u);
        s->sh_w2_sc[u]    = (uint8_t *)calloc(L * (size_t)s->h_blk * ((size_t)s->mi_sh / 32u), 1u);
        if (!s->wq_b_f8[u] || !s->wq_b_sc[u] || !s->idx_wqb_f8[u] || !s->idx_wqb_sc[u] ||
            !s->idx_wproj_bf[u] || !s->attn_sink[u] || !s->wo_a_bf[u] || !s->wo_b_f8[u] ||
            !s->wo_b_sc[u] || !s->sh_w1_f8[u] || !s->sh_w1_sc[u] || !s->sh_w3_f8[u] ||
            !s->sh_w3_sc[u] || !s->sh_w2_f8[u] || !s->sh_w2_sc[u]) {
            return false;
        }
        memset(s->idx_wqb_sc[u], 127, 8u * (size_t)s->iq_blk * (size_t)s->ql_blk);
    }

    const size_t es = (size_t)s->e_slot, ms = (size_t)s->mi_slot;
    for (size_t d_i = 0; d_i < s->n_local; d_i++) {
        s->moe_w1_p[d_i] = (uint8_t *)calloc(L * es * ms * (h / 2u), 1u);
        s->moe_w1_s[d_i] = (uint8_t *)calloc(L * es * ms * (h / 32u), 1u);
        s->moe_w3_p[d_i] = (uint8_t *)calloc(L * es * ms * (h / 2u), 1u);
        s->moe_w3_s[d_i] = (uint8_t *)calloc(L * es * ms * (h / 32u), 1u);
        s->moe_w2_p[d_i] = (uint8_t *)calloc(L * es * h * (ms / 2u), 1u);
        s->moe_w2_s[d_i] = (uint8_t *)calloc(L * es * h * (ms / 32u), 1u);
        if (!s->moe_w1_p[d_i] || !s->moe_w1_s[d_i] || !s->moe_w3_p[d_i] ||
            !s->moe_w3_s[d_i] || !s->moe_w2_p[d_i] || !s->moe_w2_s[d_i]) {
            return false;
        }
    }
    if (s->load_dspark) {
        const size_t DL = (size_t)s->DL, DE = (size_t)s->DE, des = (size_t)s->de_slot;
        const size_t h3 = (size_t)s->h3, mr = (size_t)s->mr;
        s->d_main_proj_f8  = (uint8_t *)calloc(h * h3, 1u);
        s->d_main_proj_sc  = (uint8_t *)calloc((size_t)s->h_blk * (size_t)s->h3_blk, 1u);
        s->d_main_norm_w   = (float *)calloc(h, sizeof(float));
        s->d_mtp_norm_w    = (float *)calloc(h, sizeof(float));
        s->d_conf_w        = (float *)calloc(h + mr, sizeof(float));
        s->d_hc_attn_fn    = (float *)calloc(DL * mix_n * hcd, sizeof(float));
        s->d_hc_attn_scale = (float *)calloc(DL * 3u, sizeof(float));
        s->d_hc_attn_base  = (float *)calloc(DL * mix_n, sizeof(float));
        s->d_hc_ffn_fn     = (float *)calloc(DL * mix_n * hcd, sizeof(float));
        s->d_hc_ffn_scale  = (float *)calloc(DL * 3u, sizeof(float));
        s->d_hc_ffn_base   = (float *)calloc(DL * mix_n, sizeof(float));
        s->d_attn_norm_w   = (float *)calloc(DL * h, sizeof(float));
        s->d_wq_a_f8       = (uint8_t *)calloc(DL * ql * h, 1u);
        s->d_wq_a_sc       = (uint8_t *)calloc(DL * (size_t)s->ql_blk * (size_t)s->h_blk, 1u);
        s->d_q_norm_w      = (float *)calloc(DL * ql, sizeof(float));
        s->d_wkv_f8        = (uint8_t *)calloc(DL * d * h, 1u);
        s->d_wkv_sc        = (uint8_t *)calloc(DL * (size_t)s->d_blk * (size_t)s->h_blk, 1u);
        s->d_kv_norm_w     = (float *)calloc(DL * d, sizeof(float));
        s->d_ffn_norm_w    = (float *)calloc(DL * h, sizeof(float));
        s->d_moe_gate_w    = (uint16_t *)calloc(DL * DE * h, sizeof(uint16_t));
        s->d_moe_gate_b    = (float *)calloc(DL * DE, sizeof(float));
        if (!s->d_main_proj_f8 || !s->d_main_proj_sc || !s->d_main_norm_w || !s->d_mtp_norm_w || !s->d_conf_w ||
            !s->d_hc_attn_fn || !s->d_hc_attn_scale || !s->d_hc_attn_base || !s->d_hc_ffn_fn || !s->d_hc_ffn_scale ||
            !s->d_hc_ffn_base || !s->d_attn_norm_w || !s->d_wq_a_f8 || !s->d_wq_a_sc || !s->d_q_norm_w ||
            !s->d_wkv_f8 || !s->d_wkv_sc || !s->d_kv_norm_w || !s->d_ffn_norm_w || !s->d_moe_gate_w || !s->d_moe_gate_b) {
            return false;
        }
        for (size_t u = 0; u < s->n_utp; u++) {
            s->d_wq_b_f8[u]   = (uint8_t *)calloc(DL * (size_t)s->q_dim_loc * ql, 1u);
            s->d_wq_b_sc[u]   = (uint8_t *)calloc(DL * (size_t)s->q_blk * (size_t)s->ql_blk, 1u);
            s->d_attn_sink[u] = (float *)calloc(DL * (size_t)s->qh_loc, sizeof(float));
            s->d_wo_a_bf[u]   = (uint16_t *)calloc(DL * (size_t)s->o_loc * (size_t)s->g_dim, sizeof(uint16_t));
            s->d_wo_b_f8[u]   = (uint8_t *)calloc(DL * h * (size_t)s->o_loc, 1u);
            s->d_wo_b_sc[u]   = (uint8_t *)calloc(DL * (size_t)s->h_blk * (size_t)s->ol_blk, 1u);
            s->d_sh_w1_f8[u]  = (uint8_t *)calloc(DL * (size_t)s->mi_sh * h, 1u);
            s->d_sh_w1_sc[u]  = (uint8_t *)calloc(DL * (size_t)s->sh_blk * (size_t)s->h_blk, 1u);
            s->d_sh_w3_f8[u]  = (uint8_t *)calloc(DL * (size_t)s->mi_sh * h, 1u);
            s->d_sh_w3_sc[u]  = (uint8_t *)calloc(DL * (size_t)s->sh_blk * (size_t)s->h_blk, 1u);
            s->d_sh_w2_f8[u]  = (uint8_t *)calloc(DL * h * (size_t)s->mi_sh, 1u);
            s->d_sh_w2_sc[u]  = (uint8_t *)calloc(DL * (size_t)s->h_blk * ((size_t)s->mi_sh / 32u), 1u);
            if (!s->d_wq_b_f8[u] || !s->d_wq_b_sc[u] || !s->d_attn_sink[u] || !s->d_wo_a_bf[u] ||
                !s->d_wo_b_f8[u] || !s->d_wo_b_sc[u] || !s->d_sh_w1_f8[u] || !s->d_sh_w1_sc[u] ||
                !s->d_sh_w3_f8[u] || !s->d_sh_w3_sc[u] || !s->d_sh_w2_f8[u] || !s->d_sh_w2_sc[u]) {
                return false;
            }
        }
        for (size_t d_i = 0; d_i < s->n_local; d_i++) {
            s->d_moe_w1_p[d_i] = (uint8_t *)calloc(DL * des * ms * (h / 2u), 1u);
            s->d_moe_w1_s[d_i] = (uint8_t *)calloc(DL * des * ms * (h / 32u), 1u);
            s->d_moe_w3_p[d_i] = (uint8_t *)calloc(DL * des * ms * (h / 2u), 1u);
            s->d_moe_w3_s[d_i] = (uint8_t *)calloc(DL * des * ms * (h / 32u), 1u);
            s->d_moe_w2_p[d_i] = (uint8_t *)calloc(DL * des * h * (ms / 2u), 1u);
            s->d_moe_w2_s[d_i] = (uint8_t *)calloc(DL * des * h * (ms / 32u), 1u);
            if (!s->d_moe_w1_p[d_i] || !s->d_moe_w1_s[d_i] || !s->d_moe_w3_p[d_i] ||
                !s->d_moe_w3_s[d_i] || !s->d_moe_w2_p[d_i] || !s->d_moe_w2_s[d_i]) {
                return false;
            }
        }
    }
    return true;
}

static PtStatus ds_process_stream_shard(const PtDeepseekShardMap *sh, DsStreamStage *stg,
                                        PtDeepseekTpuWeights *out_w,
                                        const PtDeepseekTpuLoadOptions *opts,
                                        char *err, size_t err_cap) {
    pthread_once(&g_engram_lut_once, init_engram_lut_once);
    const uint8_t *wo_a_w[64] = {0};
    const uint8_t *wo_a_s[64] = {0};
    bool wo_a_bf16[64] = {0};
    const uint8_t *d_wo_a_w[8] = {0};
    const uint8_t *d_wo_a_s[8] = {0};
    bool d_wo_a_bf16[8] = {0};

    DsScan sc = {sh->header_json, sh->header_len, 0};
    scan_ws(&sc);
    if (sc.p >= sc.n || sc.s[sc.p] != '{') return PT_ARGUMENT;
    sc.p++;
    scan_ws(&sc);
    if (sc.p < sc.n && sc.s[sc.p] == '}') return PT_OK;

    while (sc.p < sc.n) {
        char raw_key[192];
        if (!scan_str(&sc, raw_key, sizeof(raw_key))) return PT_ARGUMENT;
        scan_ws(&sc);
        if (sc.p >= sc.n || sc.s[sc.p] != ':') return PT_ARGUMENT;
        sc.p++;
        scan_ws(&sc);

        if (strcmp(raw_key, "__metadata__") == 0) {
            if (!scan_skip_value(&sc, 0)) return PT_ARGUMENT;
        } else {
            if (sc.p >= sc.n || sc.s[sc.p] != '{') return PT_ARGUMENT;
            sc.p++;
            char dt_str[32] = {0};
            uint64_t off0 = 0, off1 = 0;
            bool got_dt = false, got_off = false;
            while (sc.p < sc.n) {
                char fk[64];
                if (!scan_str(&sc, fk, sizeof(fk))) return PT_ARGUMENT;
                scan_ws(&sc);
                if (sc.p >= sc.n || sc.s[sc.p] != ':') return PT_ARGUMENT;
                sc.p++;
                scan_ws(&sc);
                if (strcmp(fk, "dtype") == 0) {
                    if (!scan_str(&sc, dt_str, sizeof(dt_str))) return PT_ARGUMENT;
                    got_dt = true;
                } else if (strcmp(fk, "data_offsets") == 0) {
                    if (sc.p >= sc.n || sc.s[sc.p] != '[') return PT_ARGUMENT;
                    sc.p++;
                    if (!scan_u64(&sc, &off0)) return PT_ARGUMENT;
                    scan_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ',') return PT_ARGUMENT;
                    sc.p++;
                    if (!scan_u64(&sc, &off1)) return PT_ARGUMENT;
                    scan_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ']') return PT_ARGUMENT;
                    sc.p++;
                    got_off = true;
                } else {
                    if (!scan_skip_value(&sc, 0)) return PT_ARGUMENT;
                }
                scan_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                return PT_ARGUMENT;
            }
            if (!got_dt || !got_off || off1 < off0 || off1 > (uint64_t)sh->data_size) {
                ds_loader_err(err, err_cap, "corrupt descriptor for '%s' in %s", raw_key, sh->filename);
                return PT_ARGUMENT;
            }

            const char *canon = strip_model_prefix(raw_key);
            const uint8_t *ptr = sh->data_base + off0;
            const size_t nbytes = (size_t)(off1 - off0);
            const size_t h = (size_t)stg->h, d = (size_t)stg->d, ql = (size_t)stg->ql;

            if (strcmp(canon, "embed.weight") == 0) {
                size_t slice_elems = (size_t)stg->vl * h;
                void *sh_ptrs[64] = {0};
                for (size_t di = 0; di < stg->n_local; di++) {
                    sh_ptrs[di] = malloc(slice_elems * sizeof(float));
                    if (!sh_ptrs[di]) {
                        for (size_t j = 0; j < di; j++) free(sh_ptrs[j]);
                        return PT_MEMORY;
                    }
                    const uint8_t *row_p = ptr + (size_t)stg->reps[di] * slice_elems * 2u;
                    ds_bf16_to_f32_vec(row_p, (float *)sh_ptrs[di], slice_elems);
                }
                int64_t dims2[2] = {stg->vl, stg->h};
                const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->param_layouts, opts->num_param_layouts, PT_DS41_ARG_TOK_EMB) : NULL;
                PtStatus ust = pt_upload_sharded_with_layout(stg->n_local, (const void *const *)sh_ptrs,
                                                             PJRT_Buffer_Type_F32, dims2, 2, lay,
                                                             &out_w->slots[PT_DS41_ARG_TOK_EMB]);
                for (size_t di = 0; di < stg->n_local; di++) free(sh_ptrs[di]);
                if (ust != PT_OK) { ds_loader_err(err, err_cap, "upload embed.weight failed: %s", pt_log()); return ust; }
                out_w->bytes_per_device += slice_elems * sizeof(float);
                stg->seen_embed = true;
            } else if (strcmp(canon, "norm.weight") == 0) {
                float *tmp = (float *)malloc(h * sizeof(float));
                if (!tmp) return PT_MEMORY;
                ds_bf16_to_f32_vec(ptr, tmp, h);
                int64_t dims1[1] = {stg->h};
                const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->param_layouts, opts->num_param_layouts, PT_DS41_ARG_FINAL_NORM_W) : NULL;
                PtStatus ust = pt_upload_replicated_with_layout(stg->n_local, tmp, PJRT_Buffer_Type_F32,
                                                                dims1, 1, lay, &out_w->slots[PT_DS41_ARG_FINAL_NORM_W]);
                free(tmp);
                if (ust != PT_OK) { ds_loader_err(err, err_cap, "upload norm.weight failed: %s", pt_log()); return ust; }
                out_w->bytes_per_device += h * sizeof(float);
                stg->seen_norm = true;
            } else if (strcmp(canon, "head.weight") == 0) {
                size_t slice_b = (size_t)stg->vl * h * 2u;
                const void *sh_ptrs[64];
                for (size_t di = 0; di < stg->n_local; di++) {
                    sh_ptrs[di] = ptr + (size_t)stg->reps[di] * slice_b;
                }
                int64_t dims2[2] = {stg->vl, stg->h};
                const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->param_layouts, opts->num_param_layouts, PT_DS41_ARG_LM_HEAD) : NULL;
                PtStatus ust = pt_upload_sharded_with_layout(stg->n_local, sh_ptrs, PJRT_Buffer_Type_BF16,
                                                             dims2, 2, lay, &out_w->slots[PT_DS41_ARG_LM_HEAD]);
                if (ust != PT_OK) { ds_loader_err(err, err_cap, "upload head.weight failed: %s", pt_log()); return ust; }
                out_w->bytes_per_device += slice_b;
                stg->seen_head = true;
            } else if (strncmp(canon, "layers.", 7) == 0) {
                char *endp = NULL;
                long l = strtol(canon + 7, &endp, 10);
                if (endp && *endp == '.' && l >= 0 && l < stg->L) {
                    const char *rest = endp + 1;
                    const size_t li = (size_t)l;
                    const size_t mix_n = (size_t)stg->mix_n, hcd = (size_t)stg->hcd;
                    const size_t E = (size_t)stg->E, idim = (size_t)stg->idim;
                    if (strcmp(rest, "hc_attn_fn") == 0) {
                        memcpy(stg->hc_attn_fn + li * mix_n * hcd, ptr, mix_n * hcd * 4u);
                        stg->seen_layer_dense[l] |= (1u << 0);
                    } else if (strcmp(rest, "hc_attn_scale") == 0) {
                        memcpy(stg->hc_attn_scale + li * 3u, ptr, 3u * 4u);
                        stg->seen_layer_dense[l] |= (1u << 1);
                    } else if (strcmp(rest, "hc_attn_base") == 0) {
                        memcpy(stg->hc_attn_base + li * mix_n, ptr, mix_n * 4u);
                        stg->seen_layer_dense[l] |= (1u << 2);
                    } else if (strcmp(rest, "hc_ffn_fn") == 0) {
                        memcpy(stg->hc_ffn_fn + li * mix_n * hcd, ptr, mix_n * hcd * 4u);
                        stg->seen_layer_dense[l] |= (1u << 3);
                    } else if (strcmp(rest, "hc_ffn_scale") == 0) {
                        memcpy(stg->hc_ffn_scale + li * 3u, ptr, 3u * 4u);
                        stg->seen_layer_dense[l] |= (1u << 4);
                    } else if (strcmp(rest, "hc_ffn_base") == 0) {
                        memcpy(stg->hc_ffn_base + li * mix_n, ptr, mix_n * 4u);
                        stg->seen_layer_dense[l] |= (1u << 5);
                    } else if (strcmp(rest, "attn_norm.weight") == 0) {
                        ds_bf16_to_f32_vec(ptr, stg->attn_norm_w + li * h, h);
                        stg->seen_layer_dense[l] |= (1u << 6);
                    } else if (strcmp(rest, "attn.wq_a.weight") == 0) {
                        memcpy(stg->wq_a_f8 + li * ql * h, ptr, ql * h);
                        stg->seen_layer_dense[l] |= (1u << 7);
                    } else if (strcmp(rest, "attn.wq_a.scale") == 0) {
                        size_t sb = (size_t)stg->ql_blk * (size_t)stg->h_blk;
                        memcpy(stg->wq_a_sc + li * sb, ptr, sb);
                        stg->seen_layer_dense[l] |= (1u << 8);
                    } else if (strcmp(rest, "attn.q_norm.weight") == 0) {
                        ds_bf16_to_f32_vec(ptr, stg->q_norm_w + li * ql, ql);
                        stg->seen_layer_dense[l] |= (1u << 9);
                    } else if (strcmp(rest, "attn.wq_b.weight") == 0) {
                        size_t sl_b = (size_t)stg->q_dim_loc * ql;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            memcpy(stg->wq_b_f8[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        }
                        stg->seen_layer_dense[l] |= (1u << 10);
                    } else if (strcmp(rest, "attn.wq_b.scale") == 0) {
                        size_t sl_b = (size_t)stg->q_blk * (size_t)stg->ql_blk;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            memcpy(stg->wq_b_sc[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        }
                        stg->seen_layer_dense[l] |= (1u << 11);
                    } else if (strcmp(rest, "attn.wkv.weight") == 0) {
                        memcpy(stg->wkv_f8 + li * d * h, ptr, d * h);
                        stg->seen_layer_dense[l] |= (1u << 12);
                    } else if (strcmp(rest, "attn.wkv.scale") == 0) {
                        size_t sb = (size_t)stg->d_blk * (size_t)stg->h_blk;
                        memcpy(stg->wkv_sc + li * sb, ptr, sb);
                        stg->seen_layer_dense[l] |= (1u << 13);
                    } else if (strcmp(rest, "attn.kv_norm.weight") == 0) {
                        ds_bf16_to_f32_vec(ptr, stg->kv_norm_w + li * d, d);
                        stg->seen_layer_dense[l] |= (1u << 14);
                    } else if (strcmp(rest, "attn.attn_sink") == 0) {
                        size_t qhl = (size_t)stg->qh_loc;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            memcpy(stg->attn_sink[u] + li * qhl, ptr + (size_t)stg->uniq_tp[u] * qhl * 4u, qhl * 4u);
                        }
                        stg->seen_layer_dense[l] |= (1u << 15);
                    } else if (strcmp(rest, "attn.wo_a.weight") == 0) {
                        wo_a_w[l] = ptr;
                        wo_a_bf16[l] = (strcmp(dt_str, "BF16") == 0);
                    } else if (strcmp(rest, "attn.wo_a.scale") == 0) {
                        wo_a_s[l] = ptr;
                    } else if (strcmp(rest, "attn.wo_b.weight") == 0) {
                        int64_t full_c = stg->cfg->o_groups * stg->ol;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            ds_copy_col_slice(ptr, stg->wo_b_f8[u] + li * h * (size_t)stg->o_loc,
                                              stg->h, full_c, (int64_t)stg->uniq_tp[u] * stg->o_loc, stg->o_loc);
                        }
                        stg->seen_layer_dense[l] |= (1u << 17);
                    } else if (strcmp(rest, "attn.wo_b.scale") == 0) {
                        int64_t full_c = (stg->cfg->o_groups * stg->ol) / 32;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            ds_copy_col_slice(ptr, stg->wo_b_sc[u] + li * (size_t)stg->h_blk * (size_t)stg->ol_blk,
                                              stg->h_blk, full_c, (int64_t)stg->uniq_tp[u] * stg->ol_blk, stg->ol_blk);
                        }
                        stg->seen_layer_dense[l] |= (1u << 18);
                    } else if (strcmp(rest, "ffn_norm.weight") == 0) {
                        ds_bf16_to_f32_vec(ptr, stg->ffn_norm_w + li * h, h);
                        stg->seen_layer_dense[l] |= (1u << 19);
                    } else if (strcmp(rest, "ffn.gate.weight") == 0) {
                        memcpy(stg->moe_gate_w + li * E * h, ptr, E * h * 2u);
                        stg->seen_layer_dense[l] |= (1u << 20);
                    } else if (strcmp(rest, "ffn.gate.bias") == 0) {
                        memcpy(stg->moe_gate_b + li * E, ptr, E * 4u);
                        stg->seen_layer_dense[l] |= (1u << 21);
                    } else if (strcmp(rest, "ffn.shared_experts.w1.weight") == 0) {
                        size_t sl_b = (size_t)stg->mi_sh * h;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            memcpy(stg->sh_w1_f8[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        }
                        stg->seen_layer_dense[l] |= (1u << 22);
                    } else if (strcmp(rest, "ffn.shared_experts.w1.scale") == 0) {
                        size_t sl_b = (size_t)stg->sh_blk * (size_t)stg->h_blk;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            memcpy(stg->sh_w1_sc[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        }
                        stg->seen_layer_dense[l] |= (1u << 23);
                    } else if (strcmp(rest, "ffn.shared_experts.w3.weight") == 0) {
                        size_t sl_b = (size_t)stg->mi_sh * h;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            memcpy(stg->sh_w3_f8[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        }
                        stg->seen_layer_dense[l] |= (1u << 24);
                    } else if (strcmp(rest, "ffn.shared_experts.w3.scale") == 0) {
                        size_t sl_b = (size_t)stg->sh_blk * (size_t)stg->h_blk;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            memcpy(stg->sh_w3_sc[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        }
                        stg->seen_layer_dense[l] |= (1u << 25);
                    } else if (strcmp(rest, "ffn.shared_experts.w2.weight") == 0) {
                        int64_t full_c = stg->cfg->moe_inter;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            ds_copy_col_slice(ptr, stg->sh_w2_f8[u] + li * h * (size_t)stg->mi_sh,
                                              stg->h, full_c, (int64_t)stg->uniq_tp[u] * stg->mi_sh, stg->mi_sh);
                        }
                        stg->seen_layer_dense[l] |= (1u << 26);
                    } else if (strcmp(rest, "ffn.shared_experts.w2.scale") == 0) {
                        int64_t full_c = stg->cfg->moe_inter / 32;
                        int64_t sl_c = stg->mi_sh / 32;
                        for (size_t u = 0; u < stg->n_utp; u++) {
                            ds_copy_col_slice(ptr, stg->sh_w2_sc[u] + li * (size_t)stg->h_blk * (size_t)sl_c,
                                              stg->h_blk, full_c, (int64_t)stg->uniq_tp[u] * sl_c, sl_c);
                        }
                        stg->seen_layer_dense[l] |= (1u << 27);
                    } else if (strcmp(rest, "attn.compressor.wkv.weight") == 0) {
                        int ks = ds_kv_source_slot_c(l);
                        if (ks >= 0) memcpy(stg->comp_wkv_bf + (size_t)ks * d * h, ptr, d * h * 2u);
                    } else if (strcmp(rest, "attn.compressor.wgate.weight") == 0) {
                        int ks = ds_kv_source_slot_c(l);
                        if (ks >= 0 && ks < 3) memcpy(stg->comp_wgate_bf + (size_t)ks * d * h, ptr, d * h * 2u);
                    } else if (strcmp(rest, "attn.compressor.norm.weight") == 0) {
                        int ks = ds_kv_source_slot_c(l);
                        if (ks >= 0) ds_bf16_to_f32_vec(ptr, stg->comp_norm_w + (size_t)ks * d, d);
                    } else if (strcmp(rest, "attn.indexer.wk.weight") == 0) {
                        int ks = ds_kv_source_slot_c(l);
                        if (ks >= 0) memcpy(stg->idx_wk_bf + (size_t)ks * idim * d, ptr, idim * d * 2u);
                    } else if (strcmp(rest, "attn.indexer.k_norm.weight") == 0) {
                        int ks = ds_kv_source_slot_c(l);
                        if (ks >= 0) ds_bf16_to_f32_vec(ptr, stg->idx_knorm_w + (size_t)ks * idim, idim);
                    } else if (strcmp(rest, "attn.indexer.wq_b.weight") == 0) {
                        int is = ds_idx_source_slot_c(l);
                        if (is >= 0) {
                            size_t sl_b = (size_t)stg->iq_loc * ql;
                            for (size_t u = 0; u < stg->n_utp; u++) {
                                memcpy(stg->idx_wqb_f8[u] + (size_t)is * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                            }
                        }
                    } else if (strcmp(rest, "attn.indexer.wq_b.scale") == 0) {
                        int is = ds_idx_source_slot_c(l);
                        if (is >= 0) {
                            size_t sl_b = (size_t)stg->iq_blk * (size_t)stg->ql_blk;
                            for (size_t u = 0; u < stg->n_utp; u++) {
                                memcpy(stg->idx_wqb_sc[u] + (size_t)is * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                            }
                        }
                    } else if (strcmp(rest, "attn.indexer.weights_proj.weight") == 0) {
                        int is = ds_idx_source_slot_c(l);
                        if (is >= 0) {
                            size_t sl_el = (size_t)stg->ih_loc * h;
                            for (size_t u = 0; u < stg->n_utp; u++) {
                                memcpy(stg->idx_wproj_bf[u] + (size_t)is * sl_el,
                                       ptr + (size_t)stg->uniq_tp[u] * sl_el * 2u, sl_el * 2u);
                            }
                        }
                    } else if (strncmp(rest, "engram.", 7) == 0) {
                        int es = (l == stg->cfg->engram_layers[0]) ? 0 : ((l == stg->cfg->engram_layers[1]) ? 1 : -1);
                        if (es >= 0) {
                            if (strcmp(rest, "engram.wkv.weight") == 0) {
                                size_t eb = (size_t)stg->ekv_out * (size_t)stg->eflat;
                                memcpy(stg->eng_wkv_f8 + (size_t)es * eb, ptr, eb);
                                stg->seen_eng_wkv[es] = true;
                            } else if (strcmp(rest, "engram.wkv.scale") == 0) {
                                size_t eb = (size_t)stg->ekv_blk * (size_t)stg->ef_blk;
                                memcpy(stg->eng_wkv_sc + (size_t)es * eb, ptr, eb);
                                stg->seen_eng_sc[es] = true;
                            } else if (strcmp(rest, "engram.q_weight") == 0) {
                                ds_mul_bf16_into_f32(ptr, stg->eng_qkw + (size_t)es * (size_t)stg->hc * h, (size_t)stg->hc * h);
                                stg->seen_eng_q[es] = true;
                            } else if (strcmp(rest, "engram.k_weight") == 0) {
                                ds_mul_bf16_into_f32(ptr, stg->eng_qkw + (size_t)es * (size_t)stg->hc * h, (size_t)stg->hc * h);
                                stg->seen_eng_k[es] = true;
                            }
                        }
                    } else if (strncmp(rest, "ffn.experts.", 12) == 0) {
                        char *eend = NULL;
                        long e = strtol(rest + 12, &eend, 10);
                        if (eend && *eend == '.' && e >= 0 && e < stg->E) {
                            const char *er = eend + 1;
                            const size_t es = (size_t)stg->e_slot, ms = (size_t)stg->mi_slot;
                            if (stg->ep_ways > 1) {
                                int owner_rep = (int)(e / stg->e_slot);
                                size_t loc_e = (size_t)(e % stg->e_slot);
                                for (size_t di = 0; di < stg->n_local; di++) {
                                    if (stg->reps[di] != owner_rep) continue;
                                    if (strcmp(er, "w1.weight") == 0) {
                                        size_t eb = ms * (h / 2u);
                                        memcpy(stg->moe_w1_p[di] + (li * es + loc_e) * eb, ptr, eb);
                                    } else if (strcmp(er, "w1.scale") == 0) {
                                        size_t eb = ms * (h / 32u);
                                        memcpy(stg->moe_w1_s[di] + (li * es + loc_e) * eb, ptr, eb);
                                    } else if (strcmp(er, "w3.weight") == 0) {
                                        size_t eb = ms * (h / 2u);
                                        memcpy(stg->moe_w3_p[di] + (li * es + loc_e) * eb, ptr, eb);
                                    } else if (strcmp(er, "w3.scale") == 0) {
                                        size_t eb = ms * (h / 32u);
                                        memcpy(stg->moe_w3_s[di] + (li * es + loc_e) * eb, ptr, eb);
                                    } else if (strcmp(er, "w2.weight") == 0) {
                                        size_t eb = h * (ms / 2u);
                                        memcpy(stg->moe_w2_p[di] + (li * es + loc_e) * eb, ptr, eb);
                                    } else if (strcmp(er, "w2.scale") == 0) {
                                        size_t eb = h * (ms / 32u);
                                        memcpy(stg->moe_w2_s[di] + (li * es + loc_e) * eb, ptr, eb);
                                    }
                                }
                            } else {
                                size_t loc_e = (size_t)e;
                                for (size_t di = 0; di < stg->n_local; di++) {
                                    int tp = stg->tp_ranks[di];
                                    if (strcmp(er, "w1.weight") == 0) {
                                        size_t eb = ms * (h / 2u);
                                        memcpy(stg->moe_w1_p[di] + (li * es + loc_e) * eb, ptr + (size_t)tp * eb, eb);
                                    } else if (strcmp(er, "w1.scale") == 0) {
                                        size_t eb = ms * (h / 32u);
                                        memcpy(stg->moe_w1_s[di] + (li * es + loc_e) * eb, ptr + (size_t)tp * eb, eb);
                                    } else if (strcmp(er, "w3.weight") == 0) {
                                        size_t eb = ms * (h / 2u);
                                        memcpy(stg->moe_w3_p[di] + (li * es + loc_e) * eb, ptr + (size_t)tp * eb, eb);
                                    } else if (strcmp(er, "w3.scale") == 0) {
                                        size_t eb = ms * (h / 32u);
                                        memcpy(stg->moe_w3_s[di] + (li * es + loc_e) * eb, ptr + (size_t)tp * eb, eb);
                                    } else if (strcmp(er, "w2.weight") == 0) {
                                        size_t eb = h * (ms / 2u);
                                        ds_copy_col_slice(ptr, stg->moe_w2_p[di] + (li * es + loc_e) * eb,
                                                          stg->h, stg->cfg->moe_inter / 2, (int64_t)tp * (stg->mi_slot / 2), stg->mi_slot / 2);
                                    } else if (strcmp(er, "w2.scale") == 0) {
                                        size_t eb = h * (ms / 32u);
                                        ds_copy_col_slice(ptr, stg->moe_w2_s[di] + (li * es + loc_e) * eb,
                                                          stg->h, stg->cfg->moe_inter / 32, (int64_t)tp * (stg->mi_slot / 32), stg->mi_slot / 32);
                                    }
                                }
                            }
                            if (strcmp(er, "w1.weight") == 0) stg->seen_layer_exp_w1[l]++;
                            else if (strcmp(er, "w2.weight") == 0) stg->seen_layer_exp_w2[l]++;
                            else if (strcmp(er, "w3.weight") == 0) stg->seen_layer_exp_w3[l]++;
                        }
                    }
                    (void)nbytes;
                }
            } else if (stg->load_dspark && strncmp(canon, "mtp.", 4) == 0) {
                char *endp = NULL;
                long ml = strtol(canon + 4, &endp, 10);
                if (endp && *endp == '.' && ml >= 0 && ml < stg->DL) {
                    const char *rest = endp + 1;
                    const size_t li = (size_t)ml;
                    const size_t mix_n = (size_t)stg->mix_n, hcd = (size_t)stg->hcd;
                    const size_t DE = (size_t)stg->DE, mr = (size_t)stg->mr;
                    if (ml == 0 && strcmp(rest, "main_proj.weight") == 0) {
                        memcpy(stg->d_main_proj_f8, ptr, h * (size_t)stg->h3);
                        stg->seen_d_main_proj_w = true;
                    } else if (ml == 0 && strcmp(rest, "main_proj.scale") == 0) {
                        memcpy(stg->d_main_proj_sc, ptr, (size_t)stg->h_blk * (size_t)stg->h3_blk);
                        stg->seen_d_main_proj_s = true;
                    } else if (ml == 0 && strcmp(rest, "main_norm.weight") == 0) {
                        if (strcmp(dt_str, "F32") == 0) memcpy(stg->d_main_norm_w, ptr, h * 4u);
                        else ds_bf16_to_f32_vec(ptr, stg->d_main_norm_w, h);
                        stg->seen_d_main_norm = true;
                    } else if (ml == stg->DL - 1 && strcmp(rest, "norm.weight") == 0) {
                        if (strcmp(dt_str, "F32") == 0) memcpy(stg->d_mtp_norm_w, ptr, h * 4u);
                        else ds_bf16_to_f32_vec(ptr, stg->d_mtp_norm_w, h);
                        stg->seen_d_mtp_norm = true;
                    } else if (ml == stg->DL - 1 && strcmp(rest, "confidence_head.proj.weight") == 0) {
                        if (strcmp(dt_str, "F32") == 0) memcpy(stg->d_conf_w, ptr, (h + mr) * 4u);
                        else ds_bf16_to_f32_vec(ptr, stg->d_conf_w, h + mr);
                        stg->seen_d_conf = true;
                    } else if (ml == stg->DL - 1 && strcmp(rest, "markov_head.embed.weight") == 0) {
                        size_t slice_elems = (size_t)stg->vl * mr;
                        void *sh_ptrs[64] = {0};
                        for (size_t di = 0; di < stg->n_local; di++) {
                            sh_ptrs[di] = malloc(slice_elems * sizeof(float));
                            if (!sh_ptrs[di]) { for (size_t j = 0; j < di; j++) free(sh_ptrs[j]); return PT_MEMORY; }
                            ds_bf16_to_f32_vec(ptr + (size_t)stg->reps[di] * slice_elems * 2u, (float *)sh_ptrs[di], slice_elems);
                        }
                        int64_t dims2[2] = {stg->vl, stg->mr};
                        const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->dspark_param_layouts, opts->num_dspark_param_layouts, PT_DS41_DSPARK_ARG_MARKOV_EMB) : NULL;
                        PtStatus ust = pt_upload_sharded_with_layout(stg->n_local, (const void *const *)sh_ptrs, PJRT_Buffer_Type_F32, dims2, 2, lay, &out_w->dspark_slots[PT_DS41_DSPARK_ARG_MARKOV_EMB]);
                        for (size_t di = 0; di < stg->n_local; di++) free(sh_ptrs[di]);
                        if (ust != PT_OK) { ds_loader_err(err, err_cap, "upload markov_head.embed failed: %s", pt_log()); return ust; }
                        out_w->bytes_per_device += slice_elems * sizeof(float);
                        stg->seen_d_markov_emb = true;
                    } else if (ml == stg->DL - 1 && strcmp(rest, "markov_head.head.weight") == 0) {
                        size_t slice_b = (size_t)stg->vl * mr * 2u;
                        const void *sh_ptrs[64];
                        for (size_t di = 0; di < stg->n_local; di++) sh_ptrs[di] = ptr + (size_t)stg->reps[di] * slice_b;
                        int64_t dims2[2] = {stg->vl, stg->mr};
                        const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->dspark_param_layouts, opts->num_dspark_param_layouts, PT_DS41_DSPARK_ARG_MARKOV_HEAD) : NULL;
                        PtStatus ust = pt_upload_sharded_with_layout(stg->n_local, sh_ptrs, PJRT_Buffer_Type_BF16, dims2, 2, lay, &out_w->dspark_slots[PT_DS41_DSPARK_ARG_MARKOV_HEAD]);
                        if (ust != PT_OK) { ds_loader_err(err, err_cap, "upload markov_head.head failed: %s", pt_log()); return ust; }
                        out_w->bytes_per_device += slice_b;
                        stg->seen_d_markov_head = true;
                    } else if (strcmp(rest, "hc_attn_fn") == 0) {
                        memcpy(stg->d_hc_attn_fn + li * mix_n * hcd, ptr, mix_n * hcd * 4u); stg->seen_d_dense[ml] |= (1u << 0);
                    } else if (strcmp(rest, "hc_attn_scale") == 0) {
                        memcpy(stg->d_hc_attn_scale + li * 3u, ptr, 3u * 4u); stg->seen_d_dense[ml] |= (1u << 1);
                    } else if (strcmp(rest, "hc_attn_base") == 0) {
                        memcpy(stg->d_hc_attn_base + li * mix_n, ptr, mix_n * 4u); stg->seen_d_dense[ml] |= (1u << 2);
                    } else if (strcmp(rest, "hc_ffn_fn") == 0) {
                        memcpy(stg->d_hc_ffn_fn + li * mix_n * hcd, ptr, mix_n * hcd * 4u); stg->seen_d_dense[ml] |= (1u << 3);
                    } else if (strcmp(rest, "hc_ffn_scale") == 0) {
                        memcpy(stg->d_hc_ffn_scale + li * 3u, ptr, 3u * 4u); stg->seen_d_dense[ml] |= (1u << 4);
                    } else if (strcmp(rest, "hc_ffn_base") == 0) {
                        memcpy(stg->d_hc_ffn_base + li * mix_n, ptr, mix_n * 4u); stg->seen_d_dense[ml] |= (1u << 5);
                    } else if (strcmp(rest, "attn_norm.weight") == 0) {
                        ds_bf16_to_f32_vec(ptr, stg->d_attn_norm_w + li * h, h); stg->seen_d_dense[ml] |= (1u << 6);
                    } else if (strcmp(rest, "attn.wq_a.weight") == 0) {
                        memcpy(stg->d_wq_a_f8 + li * ql * h, ptr, ql * h); stg->seen_d_dense[ml] |= (1u << 7);
                    } else if (strcmp(rest, "attn.wq_a.scale") == 0) {
                        size_t sb = (size_t)stg->ql_blk * (size_t)stg->h_blk; memcpy(stg->d_wq_a_sc + li * sb, ptr, sb); stg->seen_d_dense[ml] |= (1u << 8);
                    } else if (strcmp(rest, "attn.q_norm.weight") == 0) {
                        ds_bf16_to_f32_vec(ptr, stg->d_q_norm_w + li * ql, ql); stg->seen_d_dense[ml] |= (1u << 9);
                    } else if (strcmp(rest, "attn.wq_b.weight") == 0) {
                        size_t sl_b = (size_t)stg->q_dim_loc * ql;
                        for (size_t u = 0; u < stg->n_utp; u++) memcpy(stg->d_wq_b_f8[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        stg->seen_d_dense[ml] |= (1u << 10);
                    } else if (strcmp(rest, "attn.wq_b.scale") == 0) {
                        size_t sl_b = (size_t)stg->q_blk * (size_t)stg->ql_blk;
                        for (size_t u = 0; u < stg->n_utp; u++) memcpy(stg->d_wq_b_sc[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        stg->seen_d_dense[ml] |= (1u << 11);
                    } else if (strcmp(rest, "attn.wkv.weight") == 0) {
                        memcpy(stg->d_wkv_f8 + li * d * h, ptr, d * h); stg->seen_d_dense[ml] |= (1u << 12);
                    } else if (strcmp(rest, "attn.wkv.scale") == 0) {
                        size_t sb = (size_t)stg->d_blk * (size_t)stg->h_blk; memcpy(stg->d_wkv_sc + li * sb, ptr, sb); stg->seen_d_dense[ml] |= (1u << 13);
                    } else if (strcmp(rest, "attn.kv_norm.weight") == 0) {
                        ds_bf16_to_f32_vec(ptr, stg->d_kv_norm_w + li * d, d); stg->seen_d_dense[ml] |= (1u << 14);
                    } else if (strcmp(rest, "attn.attn_sink") == 0) {
                        size_t qhl = (size_t)stg->qh_loc;
                        for (size_t u = 0; u < stg->n_utp; u++) memcpy(stg->d_attn_sink[u] + li * qhl, ptr + (size_t)stg->uniq_tp[u] * qhl * 4u, qhl * 4u);
                        stg->seen_d_dense[ml] |= (1u << 15);
                    } else if (strcmp(rest, "attn.wo_a.weight") == 0) {
                        d_wo_a_w[ml] = ptr; d_wo_a_bf16[ml] = (strcmp(dt_str, "BF16") == 0);
                    } else if (strcmp(rest, "attn.wo_a.scale") == 0) {
                        d_wo_a_s[ml] = ptr;
                    } else if (strcmp(rest, "attn.wo_b.weight") == 0) {
                        int64_t full_c = stg->cfg->o_groups * stg->ol;
                        for (size_t u = 0; u < stg->n_utp; u++) ds_copy_col_slice(ptr, stg->d_wo_b_f8[u] + li * h * (size_t)stg->o_loc, stg->h, full_c, (int64_t)stg->uniq_tp[u] * stg->o_loc, stg->o_loc);
                        stg->seen_d_dense[ml] |= (1u << 17);
                    } else if (strcmp(rest, "attn.wo_b.scale") == 0) {
                        int64_t full_c = (stg->cfg->o_groups * stg->ol) / 32;
                        for (size_t u = 0; u < stg->n_utp; u++) ds_copy_col_slice(ptr, stg->d_wo_b_sc[u] + li * (size_t)stg->h_blk * (size_t)stg->ol_blk, stg->h_blk, full_c, (int64_t)stg->uniq_tp[u] * stg->ol_blk, stg->ol_blk);
                        stg->seen_d_dense[ml] |= (1u << 18);
                    } else if (strcmp(rest, "ffn_norm.weight") == 0) {
                        ds_bf16_to_f32_vec(ptr, stg->d_ffn_norm_w + li * h, h); stg->seen_d_dense[ml] |= (1u << 19);
                    } else if (strcmp(rest, "ffn.gate.weight") == 0) {
                        memcpy(stg->d_moe_gate_w + li * DE * h, ptr, DE * h * 2u); stg->seen_d_dense[ml] |= (1u << 20);
                    } else if (strcmp(rest, "ffn.gate.bias") == 0) {
                        memcpy(stg->d_moe_gate_b + li * DE, ptr, DE * 4u); stg->seen_d_dense[ml] |= (1u << 21);
                    } else if (strcmp(rest, "ffn.shared_experts.w1.weight") == 0) {
                        size_t sl_b = (size_t)stg->mi_sh * h;
                        for (size_t u = 0; u < stg->n_utp; u++) memcpy(stg->d_sh_w1_f8[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        stg->seen_d_dense[ml] |= (1u << 22);
                    } else if (strcmp(rest, "ffn.shared_experts.w1.scale") == 0) {
                        size_t sl_b = (size_t)stg->sh_blk * (size_t)stg->h_blk;
                        for (size_t u = 0; u < stg->n_utp; u++) memcpy(stg->d_sh_w1_sc[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        stg->seen_d_dense[ml] |= (1u << 23);
                    } else if (strcmp(rest, "ffn.shared_experts.w3.weight") == 0) {
                        size_t sl_b = (size_t)stg->mi_sh * h;
                        for (size_t u = 0; u < stg->n_utp; u++) memcpy(stg->d_sh_w3_f8[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        stg->seen_d_dense[ml] |= (1u << 24);
                    } else if (strcmp(rest, "ffn.shared_experts.w3.scale") == 0) {
                        size_t sl_b = (size_t)stg->sh_blk * (size_t)stg->h_blk;
                        for (size_t u = 0; u < stg->n_utp; u++) memcpy(stg->d_sh_w3_sc[u] + li * sl_b, ptr + (size_t)stg->uniq_tp[u] * sl_b, sl_b);
                        stg->seen_d_dense[ml] |= (1u << 25);
                    } else if (strcmp(rest, "ffn.shared_experts.w2.weight") == 0) {
                        int64_t full_c = stg->cfg->moe_inter;
                        for (size_t u = 0; u < stg->n_utp; u++) ds_copy_col_slice(ptr, stg->d_sh_w2_f8[u] + li * h * (size_t)stg->mi_sh, stg->h, full_c, (int64_t)stg->uniq_tp[u] * stg->mi_sh, stg->mi_sh);
                        stg->seen_d_dense[ml] |= (1u << 26);
                    } else if (strcmp(rest, "ffn.shared_experts.w2.scale") == 0) {
                        int64_t full_c = stg->cfg->moe_inter / 32;
                        int64_t sl_c = stg->mi_sh / 32;
                        for (size_t u = 0; u < stg->n_utp; u++) ds_copy_col_slice(ptr, stg->d_sh_w2_sc[u] + li * (size_t)stg->h_blk * (size_t)sl_c, stg->h_blk, full_c, (int64_t)stg->uniq_tp[u] * sl_c, sl_c);
                        stg->seen_d_dense[ml] |= (1u << 27);
                    } else if (strncmp(rest, "ffn.experts.", 12) == 0) {
                        char *eend = NULL;
                        long e = strtol(rest + 12, &eend, 10);
                        if (eend && *eend == '.' && e >= 0 && e < stg->DE) {
                            const char *er = eend + 1;
                            const size_t es = (size_t)stg->de_slot, ms = (size_t)stg->mi_slot;
                            if (stg->ep_ways > 1) {
                                int owner_rep = (int)(e / stg->de_slot);
                                size_t loc_e = (size_t)(e % stg->de_slot);
                                for (size_t di = 0; di < stg->n_local; di++) {
                                    if (stg->reps[di] != owner_rep) continue;
                                    if (strcmp(er, "w1.weight") == 0)      memcpy(stg->d_moe_w1_p[di] + (li * es + loc_e) * (ms * (h / 2u)), ptr, ms * (h / 2u));
                                    else if (strcmp(er, "w1.scale") == 0)  memcpy(stg->d_moe_w1_s[di] + (li * es + loc_e) * (ms * (h / 32u)), ptr, ms * (h / 32u));
                                    else if (strcmp(er, "w3.weight") == 0) memcpy(stg->d_moe_w3_p[di] + (li * es + loc_e) * (ms * (h / 2u)), ptr, ms * (h / 2u));
                                    else if (strcmp(er, "w3.scale") == 0)  memcpy(stg->d_moe_w3_s[di] + (li * es + loc_e) * (ms * (h / 32u)), ptr, ms * (h / 32u));
                                    else if (strcmp(er, "w2.weight") == 0) memcpy(stg->d_moe_w2_p[di] + (li * es + loc_e) * (h * (ms / 2u)), ptr, h * (ms / 2u));
                                    else if (strcmp(er, "w2.scale") == 0)  memcpy(stg->d_moe_w2_s[di] + (li * es + loc_e) * (h * (ms / 32u)), ptr, h * (ms / 32u));
                                }
                            } else {
                                size_t loc_e = (size_t)e;
                                for (size_t di = 0; di < stg->n_local; di++) {
                                    int tp = stg->tp_ranks[di];
                                    if (strcmp(er, "w1.weight") == 0)      memcpy(stg->d_moe_w1_p[di] + (li * es + loc_e) * (ms * (h / 2u)), ptr + (size_t)tp * ms * (h / 2u), ms * (h / 2u));
                                    else if (strcmp(er, "w1.scale") == 0)  memcpy(stg->d_moe_w1_s[di] + (li * es + loc_e) * (ms * (h / 32u)), ptr + (size_t)tp * ms * (h / 32u), ms * (h / 32u));
                                    else if (strcmp(er, "w3.weight") == 0) memcpy(stg->d_moe_w3_p[di] + (li * es + loc_e) * (ms * (h / 2u)), ptr + (size_t)tp * ms * (h / 2u), ms * (h / 2u));
                                    else if (strcmp(er, "w3.scale") == 0)  memcpy(stg->d_moe_w3_s[di] + (li * es + loc_e) * (ms * (h / 32u)), ptr + (size_t)tp * ms * (h / 32u), ms * (h / 32u));
                                    else if (strcmp(er, "w2.weight") == 0) ds_copy_col_slice(ptr, stg->d_moe_w2_p[di] + (li * es + loc_e) * (h * (ms / 2u)), stg->h, stg->cfg->moe_inter / 2, (int64_t)tp * (stg->mi_slot / 2), stg->mi_slot / 2);
                                    else if (strcmp(er, "w2.scale") == 0)  ds_copy_col_slice(ptr, stg->d_moe_w2_s[di] + (li * es + loc_e) * (h * (ms / 32u)), stg->h, stg->cfg->moe_inter / 32, (int64_t)tp * (stg->mi_slot / 32), stg->mi_slot / 32);
                                }
                            }
                            if (strcmp(er, "w1.weight") == 0) stg->seen_d_exp_w1[ml]++;
                            else if (strcmp(er, "w2.weight") == 0) stg->seen_d_exp_w2[ml]++;
                            else if (strcmp(er, "w3.weight") == 0) stg->seen_d_exp_w3[ml]++;
                        }
                    }
                    (void)nbytes;
                }
            }
        }
        scan_ws(&sc);
        if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
        if (sc.p < sc.n && sc.s[sc.p] == '}') break;
        return PT_ARGUMENT;
    }

    for (int64_t l = 0; l < stg->L; l++) {
        if (!wo_a_w[l]) continue;
        if (!wo_a_bf16[l] && !wo_a_s[l]) {
            ds_loader_err(err, err_cap, "missing layers.%lld.attn.wo_a.scale in %s", (long long)l, sh->filename);
            return PT_ARGUMENT;
        }
        const int64_t o_loc = stg->o_loc;
        const int64_t g_dim = stg->g_dim;
        const int64_t s_cols = g_dim / 32;
        for (size_t u = 0; u < stg->n_utp; u++) {
            int tp = stg->uniq_tp[u];
            int64_t r0 = (int64_t)tp * o_loc;
            uint16_t *dst = stg->wo_a_bf[u] + (size_t)l * (size_t)o_loc * (size_t)g_dim;
            if (wo_a_bf16[l]) {
                memcpy(dst, wo_a_w[l] + (size_t)r0 * (size_t)g_dim * 2u, (size_t)o_loc * (size_t)g_dim * 2u);
            } else {
                for (int64_t dr = 0; dr < o_loc; dr++) {
                    int64_t r = r0 + dr;
                    const uint8_t *w_row = wo_a_w[l] + (size_t)r * (size_t)g_dim;
                    const uint8_t *s_row = wo_a_s[l] + (size_t)(r / 32) * (size_t)s_cols;
                    uint16_t *d_row = dst + (size_t)dr * (size_t)g_dim;
                    for (int64_t bc = 0; bc < s_cols; bc++) {
                        uint16_t sc_hi = ((uint16_t)s_row[bc]) << 8;
                        const uint8_t *wp = w_row + bc * 32;
                        uint16_t *dp = d_row + bc * 32;
                        for (int k = 0; k < 32; k++) {
                            dp[k] = g_f8_ue8m0_bf16[sc_hi | wp[k]];
                        }
                    }
                }
            }
        }
        stg->seen_layer_dense[l] |= (1u << 16);
    }
    if (stg->load_dspark) {
        for (int64_t ml = 0; ml < stg->DL; ml++) {
            if (!d_wo_a_w[ml]) continue;
            if (!d_wo_a_bf16[ml] && !d_wo_a_s[ml]) {
                ds_loader_err(err, err_cap, "missing mtp.%lld.attn.wo_a.scale in %s", (long long)ml, sh->filename);
                return PT_ARGUMENT;
            }
            const int64_t o_loc = stg->o_loc, g_dim = stg->g_dim, s_cols = g_dim / 32;
            for (size_t u = 0; u < stg->n_utp; u++) {
                int tp = stg->uniq_tp[u];
                int64_t r0 = (int64_t)tp * o_loc;
                uint16_t *dst = stg->d_wo_a_bf[u] + (size_t)ml * (size_t)o_loc * (size_t)g_dim;
                if (d_wo_a_bf16[ml]) {
                    memcpy(dst, d_wo_a_w[ml] + (size_t)r0 * (size_t)g_dim * 2u, (size_t)o_loc * (size_t)g_dim * 2u);
                } else {
                    for (int64_t dr = 0; dr < o_loc; dr++) {
                        int64_t r = r0 + dr;
                        const uint8_t *w_row = d_wo_a_w[ml] + (size_t)r * (size_t)g_dim;
                        const uint8_t *s_row = d_wo_a_s[ml] + (size_t)(r / 32) * (size_t)s_cols;
                        uint16_t *d_row = dst + (size_t)dr * (size_t)g_dim;
                        for (int64_t bc = 0; bc < s_cols; bc++) {
                            uint16_t sc_hi = ((uint16_t)s_row[bc]) << 8;
                            const uint8_t *wp = w_row + bc * 32;
                            uint16_t *dp = d_row + bc * 32;
                            for (int k = 0; k < 32; k++) dp[k] = g_f8_ue8m0_bf16[sc_hi | wp[k]];
                        }
                    }
                }
            }
            stg->seen_d_dense[ml] |= (1u << 16);
        }
    }
    return PT_OK;
}
static bool ds_tensor_needed_from_index(const char *canon, int64_t n_layers, int64_t dspark_layers,
                                        bool skip_eng_proj, bool load_dspark) {
    if (strcmp(canon, "embed.weight") == 0 || strcmp(canon, "norm.weight") == 0 || strcmp(canon, "head.weight") == 0) {
        return true;
    }
    if (load_dspark && strncmp(canon, "mtp.", 4) == 0) {
        char *endp = NULL;
        long ml = strtol(canon + 4, &endp, 10);
        return (endp && *endp == '.' && ml >= 0 && ml < dspark_layers);
    }
    if (strncmp(canon, "layers.", 7) != 0) return false;
    char *endp = NULL;
    long l = strtol(canon + 7, &endp, 10);
    if (!endp || *endp != '.' || l < 0 || l >= n_layers) return false;
    const char *rest = endp + 1;
    if (strncmp(rest, "engram.embed.", 13) == 0) return false;
    if (skip_eng_proj && strncmp(rest, "engram.", 7) == 0) return false;
    return true;
}

static PtStatus ds_upload_rep_slot(PtDeepseekTpuWeights *w, int slot, const void *buf,
                                   PJRT_Buffer_Type dt, const int64_t *dims, size_t ndims,
                                   size_t elem_b, const PtDeepseekTpuLoadOptions *opts,
                                   char *err, size_t err_cap) {
    const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->param_layouts, opts->num_param_layouts, slot) : NULL;
    PtStatus st = pt_upload_replicated_with_layout(w->num_local_devs, buf, dt, dims, ndims, lay, &w->slots[slot]);
    if (st != PT_OK) {
        ds_loader_err(err, err_cap, "upload replicated slot %d failed: %s", slot, pt_log());
        return st;
    }
    size_t sz = elem_b;
    for (size_t i = 0; i < ndims; i++) sz *= (size_t)dims[i];
    w->bytes_per_device += sz;
    return PT_OK;
}

static PtStatus ds_upload_tp_slot(PtDeepseekTpuWeights *w, const DsStreamStage *stg, int slot,
                                  void *const *utp_bufs, PJRT_Buffer_Type dt,
                                  const int64_t *dims, size_t ndims, size_t elem_b,
                                  const PtDeepseekTpuLoadOptions *opts, char *err, size_t err_cap) {
    const void *dev_ptrs[64];
    for (size_t d = 0; d < stg->n_local; d++) {
        dev_ptrs[d] = utp_bufs[stg->dev_to_utp[d]];
    }
    const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->param_layouts, opts->num_param_layouts, slot) : NULL;
    PtStatus st = pt_upload_sharded_with_layout(stg->n_local, dev_ptrs, dt, dims, ndims, lay, &w->slots[slot]);
    if (st != PT_OK) {
        ds_loader_err(err, err_cap, "upload TP-sharded slot %d failed: %s", slot, pt_log());
        return st;
    }
    size_t sz = elem_b;
    for (size_t i = 0; i < ndims; i++) sz *= (size_t)dims[i];
    w->bytes_per_device += sz;
    return PT_OK;
}

static PtStatus ds_upload_ep_slot(PtDeepseekTpuWeights *w, const DsStreamStage *stg, int slot,
                                  uint8_t **dev_bufs, const int64_t *dims, size_t ndims,
                                  const PtDeepseekTpuLoadOptions *opts, char *err, size_t err_cap) {
    const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->param_layouts, opts->num_param_layouts, slot) : NULL;
    PtStatus st = pt_upload_sharded_with_layout(stg->n_local, (const void *const *)dev_bufs,
                                                PJRT_Buffer_Type_U8, dims, ndims, lay, &w->slots[slot]);
    for (size_t d = 0; d < stg->n_local; d++) {
        free(dev_bufs[d]);
        dev_bufs[d] = NULL;
    }
    if (st != PT_OK) {
        ds_loader_err(err, err_cap, "upload EP-sharded slot %d failed: %s", slot, pt_log());
        return st;
    }
    size_t sz = 1u;
    for (size_t i = 0; i < ndims; i++) sz *= (size_t)dims[i];
    w->bytes_per_device += sz;
    return PT_OK;
}

typedef struct {
    const uint8_t *f8;
    const uint8_t *sc;
    size_t s_begin;
    size_t s_end;
    size_t r_sz;
    size_t c_sz;
    size_t sr_sz;
    size_t sc_sz;
    uint16_t *out_bf16;
} DsDequantSliceTask;

static void *ds_dequant_f8_slice_worker(void *varg) {
    const DsDequantSliceTask *t = (const DsDequantSliceTask *)varg;
    const size_t r_sz = t->r_sz, c_sz = t->c_sz;
    const size_t sr_sz = t->sr_sz, sc_sz = t->sc_sz;
    for (size_t s = t->s_begin; s < t->s_end; s++) {
        const uint8_t *f8_s = t->f8 + s * r_sz * c_sz;
        const uint8_t *sc_s = t->sc + s * sr_sz * sc_sz;
        uint16_t *dst_s = t->out_bf16 + s * r_sz * c_sz;
        for (size_t r = 0; r < r_sz; r++) {
            const uint8_t *f8_r = f8_s + r * c_sz;
            const uint8_t *sc_r = sc_s + (r / 32u) * sc_sz;
            uint16_t *dst_r = dst_s + r * c_sz;
            for (size_t bc = 0; bc < c_sz / 32u; bc++) {
                const uint32_t sc_hi = ((uint32_t)sc_r[bc]) << 8;
                const uint8_t *wp = f8_r + bc * 32u;
                uint16_t *dp = dst_r + bc * 32u;
                for (size_t k = 0; k < 32u; k++) {
                    dp[k] = g_f8_ue8m0_bf16[sc_hi | wp[k]];
                }
            }
            for (size_t c = (c_sz / 32u) * 32u; c < c_sz; c++) {
                dst_r[c] = g_f8_ue8m0_bf16[(((uint32_t)sc_r[c / 32u]) << 8) | f8_r[c]];
            }
        }
    }
    return NULL;
}

static void ds_dequant_f8_3d_to_bf16(const uint8_t *f8, const uint8_t *sc,
                                     int64_t n_slices, int64_t rows, int64_t cols,
                                     uint16_t *out_bf16) {
    pthread_once(&g_engram_lut_once, init_engram_lut_once);
    const size_t ns = (size_t)n_slices;
    const size_t r_sz = (size_t)rows, c_sz = (size_t)cols;
    const size_t sr_sz = (size_t)((rows + 31) / 32);
    const size_t sc_sz = (size_t)((cols + 31) / 32);
    if (ns >= 4u && r_sz * c_sz >= 65536u) {
        size_t n_thr = ns < 8u ? ns : 8u;
        pthread_t ths[8];
        DsDequantSliceTask tasks[8];
        size_t started = 0;
        for (size_t ti = 0; ti < n_thr; ti++) {
            size_t s0 = (ti * ns) / n_thr;
            size_t s1 = ((ti + 1u) * ns) / n_thr;
            tasks[ti] = (DsDequantSliceTask){f8, sc, s0, s1, r_sz, c_sz, sr_sz, sc_sz, out_bf16};
            if (ti + 1u == n_thr) {
                (void)ds_dequant_f8_slice_worker(&tasks[ti]);
            } else if (pthread_create(&ths[ti], NULL, ds_dequant_f8_slice_worker, &tasks[ti]) == 0) {
                started = ti + 1u;
            } else {
                tasks[ti].s_end = ns;
                (void)ds_dequant_f8_slice_worker(&tasks[ti]);
                break;
            }
        }
        for (size_t ti = 0; ti < started; ti++) {
            (void)pthread_join(ths[ti], NULL);
        }
        return;
    }
    DsDequantSliceTask single = {f8, sc, 0u, ns, r_sz, c_sz, sr_sz, sc_sz, out_bf16};
    (void)ds_dequant_f8_slice_worker(&single);
}

/* ---- PEFT Attention LoRA Safetensors Parser & Bit-Exact FP64->BF16 Merge ---- */

enum {
    DS_LORA_MOD_WQ_A = 0,
    DS_LORA_MOD_WQ_B = 1,
    DS_LORA_MOD_WKV  = 2,
    DS_LORA_MOD_WO_B = 3,
    DS_LORA_NUM_MODS = 4,
    DS_LORA_MAX_LAYERS = 64,
    DS_LORA_MAX_RANK   = 256
};

struct PtDeepseekAttnLora {
    int64_t n_layers;
    int64_t full_rows[DS_LORA_NUM_MODS];
    int64_t full_cols[DS_LORA_NUM_MODS];
    int rank[DS_LORA_MAX_LAYERS][DS_LORA_NUM_MODS];
    bool has_a[DS_LORA_MAX_LAYERS][DS_LORA_NUM_MODS];
    bool has_b[DS_LORA_MAX_LAYERS][DS_LORA_NUM_MODS];
    float *lora_a[DS_LORA_MAX_LAYERS][DS_LORA_NUM_MODS]; /* [rank, full_cols] */
    float *lora_b[DS_LORA_MAX_LAYERS][DS_LORA_NUM_MODS]; /* [full_rows, rank] */
    int num_pairs;
    char sha256_hex[65];
};

static int ds_lora_mod_index(const char *mod_name) {
    if (!mod_name) return -1;
    if (strcmp(mod_name, "wq_a") == 0) return DS_LORA_MOD_WQ_A;
    if (strcmp(mod_name, "wq_b") == 0) return DS_LORA_MOD_WQ_B;
    if (strcmp(mod_name, "wkv") == 0)  return DS_LORA_MOD_WKV;
    if (strcmp(mod_name, "wo_b") == 0) return DS_LORA_MOD_WO_B;
    return -1;
}

static const char *ds_strip_lora_prefix(const char *name) {
    static const char *const kPrefixes[] = {
        "base_model.model.language_model.model.",
        "base_model.model.language_model.",
        "base_model.model.model.",
        "base_model.model.",
        "base_model.",
        "language_model.model.",
        "language_model.",
        "model."
    };
    for (size_t i = 0; i < sizeof(kPrefixes) / sizeof(kPrefixes[0]); i++) {
        size_t plen = strlen(kPrefixes[i]);
        if (strncmp(name, kPrefixes[i], plen) == 0) {
            return name + plen;
        }
    }
    return name;
}

static bool ds_f64_to_bf16_rne(double x, uint16_t *out_bits) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    uint16_t sign = (uint16_t)((u >> 48) & 0x8000u);
    int exp = (int)((u >> 52) & 0x7FFu);
    uint64_t man = u & 0x000FFFFFFFFFFFFFULL;
    if (exp == 0x7FF) return false; /* NaN / Inf */
    if (exp == 0 && man == 0) {
        *out_bits = sign;
        return true;
    }
    if (exp == 0) {
        /* binary64 subnormal (< 2^-1022) underflows to signed zero in BF16 */
        *out_bits = sign;
        return true;
    }
    int exp_bf = exp - 1023 + 127;
    if (exp_bf > 254) return false; /* BF16 overflow */
    if (exp_bf >= 1) {
        uint32_t top7 = (uint32_t)(man >> 45);
        uint64_t rem = man & ((1ULL << 45) - 1ULL);
        uint64_t half = 1ULL << 44;
        uint32_t inc = (rem > half || (rem == half && (top7 & 1u) != 0u)) ? 1u : 0u;
        uint32_t bf = ((uint32_t)sign) | ((uint32_t)exp_bf << 7) | top7;
        bf += inc;
        if ((bf & 0x7F80u) == 0x7F80u) return false;
        *out_bits = (uint16_t)bf;
        return true;
    }
    if (exp_bf < -7) {
        *out_bits = sign;
        return true;
    }
    uint64_t sig = (1ULL << 52) | man;
    int shift = 45 + (1 - exp_bf); /* in 46..52 */
    uint64_t q = sig >> shift;
    uint64_t rem = sig & ((1ULL << shift) - 1ULL);
    uint64_t half = 1ULL << (shift - 1);
    uint32_t inc = (rem > half || (rem == half && (q & 1ULL) != 0ULL)) ? 1u : 0u;
    *out_bits = (uint16_t)(sign | (uint16_t)(q + inc));
    return true;
}

static inline double ds_bf16_bits_to_f64(uint16_t bf) {
    uint32_t f32_bits = ((uint32_t)bf) << 16;
    float fv = 0.0f;
    memcpy(&fv, &f32_bits, sizeof(fv));
    return (double)fv;
}

void pt_deepseek_attn_lora_close(PtDeepseekAttnLora *lora) {
    if (!lora) return;
    for (int l = 0; l < DS_LORA_MAX_LAYERS; l++) {
        for (int m = 0; m < DS_LORA_NUM_MODS; m++) {
            free(lora->lora_a[l][m]);
            free(lora->lora_b[l][m]);
        }
    }
    free(lora);
}

PtStatus pt_deepseek_attn_lora_open(const char *uri_or_path,
                                    const char *bearer_token,
                                    int io_threads,
                                    const PtDeepseekLoaderConfig *cfg,
                                    PtDeepseekAttnLora **out_lora,
                                    char out_sha256_hex[65],
                                    char *err_buf, size_t err_cap) {
    if (out_lora) *out_lora = NULL;
    if (out_sha256_hex) out_sha256_hex[0] = '\0';
    if (!uri_or_path || !uri_or_path[0] || !cfg || !out_lora) {
        ds_loader_err(err_buf, err_cap, "NULL LoRA URI/path, config, or out_lora");
        return PT_ARGUMENT;
    }
    if (cfg->n_layers < 1 || cfg->n_layers > DS_LORA_MAX_LAYERS) {
        ds_loader_err(err_buf, err_cap, "invalid n_layers=%lld for attention LoRA", (long long)cfg->n_layers);
        return PT_ARGUMENT;
    }

    uint64_t fsz = 0;
    PtStatus st = ds_stat_size_any(uri_or_path, bearer_token, &fsz, err_buf, err_cap);
    if (st != PT_OK) return st;
    if (fsz < 16ULL || fsz > (2ULL << 30)) {
        ds_loader_err(err_buf, err_cap, "invalid LoRA safetensors size %llu B in %s",
                      (unsigned long long)fsz, uri_or_path);
        return PT_ARGUMENT;
    }

    uint8_t *raw = (uint8_t *)malloc((size_t)fsz);
    if (!raw) {
        ds_loader_err(err_buf, err_cap, "OOM allocating %llu B for LoRA safetensors", (unsigned long long)fsz);
        return PT_MEMORY;
    }
    uint8_t sha32[32] = {0};
    st = ds_read_range_any(uri_or_path, bearer_token, 0ULL, fsz,
                           io_threads > 0 ? io_threads : 16, raw, sha32, err_buf, err_cap);
    if (st != PT_OK) {
        free(raw);
        return st;
    }

    uint64_t hlen = 0;
    memcpy(&hlen, raw, 8);
    if (hlen == 0 || hlen > fsz - 8ULL || hlen > (64ULL << 20)) {
        free(raw);
        ds_loader_err(err_buf, err_cap, "corrupt LoRA safetensors header length %llu in %s",
                      (unsigned long long)hlen, uri_or_path);
        return PT_ARGUMENT;
    }

    PtDeepseekAttnLora *lora = (PtDeepseekAttnLora *)calloc(1, sizeof(PtDeepseekAttnLora));
    if (!lora) {
        free(raw);
        return PT_MEMORY;
    }
    lora->n_layers = cfg->n_layers;
    lora->full_rows[DS_LORA_MOD_WQ_A] = cfg->q_lora;
    lora->full_cols[DS_LORA_MOD_WQ_A] = cfg->hidden;
    lora->full_rows[DS_LORA_MOD_WQ_B] = cfg->q_heads * cfg->head_dim;
    lora->full_cols[DS_LORA_MOD_WQ_B] = cfg->q_lora;
    lora->full_rows[DS_LORA_MOD_WKV]  = cfg->kv_heads * cfg->head_dim;
    lora->full_cols[DS_LORA_MOD_WKV]  = cfg->hidden;
    lora->full_rows[DS_LORA_MOD_WO_B] = cfg->hidden;
    lora->full_cols[DS_LORA_MOD_WO_B] = cfg->o_groups * cfg->o_lora;

    for (int i = 0; i < 32; i++) {
        snprintf(lora->sha256_hex + i * 2, 3, "%02x", sha32[i]);
    }
    lora->sha256_hex[64] = '\0';

    const uint8_t *data_base = raw + 8ULL + hlen;
    const uint64_t data_cap = fsz - 8ULL - hlen;
    DsScan sc = {(const char *)(raw + 8ULL), (size_t)hlen, 0};
    scan_ws(&sc);
    if (sc.p >= sc.n || sc.s[sc.p] != '{') {
        free(raw);
        pt_deepseek_attn_lora_close(lora);
        ds_loader_err(err_buf, err_cap, "malformed JSON header in LoRA %s", uri_or_path);
        return PT_ARGUMENT;
    }
    sc.p++;
    scan_ws(&sc);
    if (sc.p < sc.n && sc.s[sc.p] == '}') {
        free(raw);
        pt_deepseek_attn_lora_close(lora);
        ds_loader_err(err_buf, err_cap, "empty LoRA safetensors %s", uri_or_path);
        return PT_ARGUMENT;
    }

    while (sc.p < sc.n) {
        char raw_key[256];
        if (!scan_str(&sc, raw_key, sizeof(raw_key))) goto fail_parse;
        scan_ws(&sc);
        if (sc.p >= sc.n || sc.s[sc.p] != ':') goto fail_parse;
        sc.p++;
        scan_ws(&sc);

        if (strcmp(raw_key, "__metadata__") == 0) {
            if (!scan_skip_value(&sc, 0)) goto fail_parse;
        } else {
            if (sc.p >= sc.n || sc.s[sc.p] != '{') goto fail_parse;
            sc.p++;
            char dt_str[32] = {0};
            int64_t shape[4] = {0};
            int ndims = 0;
            uint64_t off0 = 0, off1 = 0;
            bool got_dt = false, got_sh = false, got_off = false;
            while (sc.p < sc.n) {
                char fk[64];
                if (!scan_str(&sc, fk, sizeof(fk))) goto fail_parse;
                scan_ws(&sc);
                if (sc.p >= sc.n || sc.s[sc.p] != ':') goto fail_parse;
                sc.p++;
                scan_ws(&sc);
                if (strcmp(fk, "dtype") == 0) {
                    if (!scan_str(&sc, dt_str, sizeof(dt_str))) goto fail_parse;
                    got_dt = true;
                } else if (strcmp(fk, "shape") == 0) {
                    if (sc.p >= sc.n || sc.s[sc.p] != '[') goto fail_parse;
                    sc.p++;
                    scan_ws(&sc);
                    if (sc.p < sc.n && sc.s[sc.p] == ']') { sc.p++; got_sh = true; }
                    else {
                        while (sc.p < sc.n) {
                            uint64_t dv = 0;
                            if (ndims >= 4 || !scan_u64(&sc, &dv) || dv == 0 || dv > (1ULL << 30)) goto fail_parse;
                            shape[ndims++] = (int64_t)dv;
                            scan_ws(&sc);
                            if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                            if (sc.p < sc.n && sc.s[sc.p] == ']') { sc.p++; break; }
                            goto fail_parse;
                        }
                        got_sh = true;
                    }
                } else if (strcmp(fk, "data_offsets") == 0) {
                    if (sc.p >= sc.n || sc.s[sc.p] != '[') goto fail_parse;
                    sc.p++;
                    if (!scan_u64(&sc, &off0)) goto fail_parse;
                    scan_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ',') goto fail_parse;
                    sc.p++;
                    if (!scan_u64(&sc, &off1)) goto fail_parse;
                    scan_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ']') goto fail_parse;
                    sc.p++;
                    got_off = true;
                } else {
                    if (!scan_skip_value(&sc, 0)) goto fail_parse;
                }
                scan_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                goto fail_parse;
            }
            if (!got_dt || !got_sh || !got_off || ndims != 2 || off1 < off0 || off1 > data_cap) {
                ds_loader_err(err_buf, err_cap, "invalid LoRA tensor descriptor '%s'", raw_key);
                free(raw);
                pt_deepseek_attn_lora_close(lora);
                return PT_ARGUMENT;
            }

            const char *canon = ds_strip_lora_prefix(raw_key);
            int64_t lay = -1;
            const char *after_lay = NULL;
            if (strncmp(canon, "layers.", 7) != 0 ||
                !parse_nonneg_int_prefix(canon + 7, &lay, &after_lay) ||
                lay < 0 || lay >= cfg->n_layers ||
                strncmp(after_lay, "attn.", 5) != 0) {
                ds_loader_err(err_buf, err_cap, "forbidden non-attention or out-of-range LoRA tensor '%s'", raw_key);
                free(raw);
                pt_deepseek_attn_lora_close(lora);
                return PT_ARGUMENT;
            }

            const char *msuf = after_lay + 5;
            const char *dot = strchr(msuf, '.');
            if (!dot || (size_t)(dot - msuf) >= 16u) {
                ds_loader_err(err_buf, err_cap, "unrecognized LoRA attention target '%s'", raw_key);
                free(raw);
                pt_deepseek_attn_lora_close(lora);
                return PT_ARGUMENT;
            }
            char mname[16] = {0};
            memcpy(mname, msuf, (size_t)(dot - msuf));
            int midx = ds_lora_mod_index(mname);
            const char *lora_tail = dot + 1;
            bool is_a = (strcmp(lora_tail, "lora_A.weight") == 0);
            bool is_b = (strcmp(lora_tail, "lora_B.weight") == 0);
            if (midx < 0 || (!is_a && !is_b)) {
                ds_loader_err(err_buf, err_cap, "unsupported LoRA module/leaf '%s' (expected attn.{wq_a,wq_b,wkv,wo_b}.lora_{A,B}.weight)", raw_key);
                free(raw);
                pt_deepseek_attn_lora_close(lora);
                return PT_ARGUMENT;
            }

            int r = is_a ? (int)shape[0] : (int)shape[1];
            int64_t check_dim = is_a ? shape[1] : shape[0];
            int64_t want_dim = is_a ? lora->full_cols[midx] : lora->full_rows[midx];
            if (r < 1 || r > DS_LORA_MAX_RANK || check_dim != want_dim) {
                ds_loader_err(err_buf, err_cap, "LoRA shape [%lld, %lld] mismatch on '%s' (expected dim=%lld, rank=1..%d)",
                              (long long)shape[0], (long long)shape[1], raw_key, (long long)want_dim, (int)DS_LORA_MAX_RANK);
                free(raw);
                pt_deepseek_attn_lora_close(lora);
                return PT_ARGUMENT;
            }
            if (lora->rank[lay][midx] != 0 && lora->rank[lay][midx] != r) {
                ds_loader_err(err_buf, err_cap, "mismatched lora_A/lora_B rank (%d vs %d) on layer %lld %s",
                              lora->rank[lay][midx], r, (long long)lay, mname);
                free(raw);
                pt_deepseek_attn_lora_close(lora);
                return PT_ARGUMENT;
            }
            if ((is_a && lora->has_a[lay][midx]) || (is_b && lora->has_b[lay][midx])) {
                ds_loader_err(err_buf, err_cap, "duplicate LoRA tensor '%s'", raw_key);
                free(raw);
                pt_deepseek_attn_lora_close(lora);
                return PT_ARGUMENT;
            }

            size_t nelem = (size_t)shape[0] * (size_t)shape[1];
            bool dt_f32 = (strcmp(dt_str, "F32") == 0);
            bool dt_bf16 = (strcmp(dt_str, "BF16") == 0);
            uint64_t elem_b = dt_f32 ? 4ULL : (dt_bf16 ? 2ULL : 0ULL);
            if (elem_b == 0ULL || (off1 - off0) != (uint64_t)nelem * elem_b) {
                ds_loader_err(err_buf, err_cap, "unsupported dtype '%s' or byte count on '%s'", dt_str, raw_key);
                free(raw);
                pt_deepseek_attn_lora_close(lora);
                return PT_ARGUMENT;
            }

            float *fbuf = (float *)malloc(nelem * sizeof(float));
            if (!fbuf) {
                free(raw);
                pt_deepseek_attn_lora_close(lora);
                return PT_MEMORY;
            }
            if (dt_f32) {
                memcpy(fbuf, data_base + off0, nelem * sizeof(float));
            } else {
                ds_bf16_to_f32_vec(data_base + off0, fbuf, nelem);
            }
            for (size_t ei = 0; ei < nelem; ei++) {
                if (!isfinite(fbuf[ei])) {
                    free(fbuf);
                    free(raw);
                    pt_deepseek_attn_lora_close(lora);
                    ds_loader_err(err_buf, err_cap, "non-finite weight in LoRA tensor '%s'", raw_key);
                    return PT_ARGUMENT;
                }
            }

            lora->rank[lay][midx] = r;
            if (is_a) {
                lora->lora_a[lay][midx] = fbuf;
                lora->has_a[lay][midx] = true;
            } else {
                lora->lora_b[lay][midx] = fbuf;
                lora->has_b[lay][midx] = true;
            }
        }

        scan_ws(&sc);
        if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
        if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
        goto fail_parse;
    }

    free(raw);

    for (int64_t l = 0; l < cfg->n_layers; l++) {
        for (int m = 0; m < DS_LORA_NUM_MODS; m++) {
            if (lora->has_a[l][m] != lora->has_b[l][m]) {
                ds_loader_err(err_buf, err_cap, "unpaired lora_A/lora_B on layer %lld mod %d", (long long)l, m);
                pt_deepseek_attn_lora_close(lora);
                return PT_ARGUMENT;
            }
            if (lora->has_a[l][m]) lora->num_pairs++;
        }
    }
    if (lora->num_pairs == 0) {
        ds_loader_err(err_buf, err_cap, "LoRA safetensors %s contained 0 valid attention pairs", uri_or_path);
        pt_deepseek_attn_lora_close(lora);
        return PT_ARGUMENT;
    }

    if (out_sha256_hex) memcpy(out_sha256_hex, lora->sha256_hex, 65);
    *out_lora = lora;
    return PT_OK;

fail_parse:
    free(raw);
    pt_deepseek_attn_lora_close(lora);
    ds_loader_err(err_buf, err_cap, "malformed JSON header in LoRA safetensors %s", uri_or_path);
    return PT_ARGUMENT;
}

typedef struct {
    const PtDeepseekAttnLora *lora;
    int midx;
    double scale;
    int64_t full_cols;
    int64_t row_off;
    int64_t slice_rows;
    int64_t col_off;
    int64_t slice_cols;
    uint16_t *bf16_buf;
    size_t work_start;
    size_t work_end;
    int failed;
} DsLoraMergeTask;

static void *ds_lora_merge_worker(void *arg) {
    DsLoraMergeTask *t = (DsLoraMergeTask *)arg;
    const size_t sr = (size_t)t->slice_rows;
    const size_t sc = (size_t)t->slice_cols;
    const size_t fc = (size_t)t->full_cols;
    for (size_t w = t->work_start; w < t->work_end; w++) {
        const size_t lay = w / sr;
        const size_t r_loc = w % sr;
        if (!t->lora->has_a[lay][t->midx]) continue;
        const int rank = t->lora->rank[lay][t->midx];
        const float *A = t->lora->lora_a[lay][t->midx];
        const float *B_row = t->lora->lora_b[lay][t->midx] +
                             ((size_t)t->row_off + r_loc) * (size_t)rank;
        uint16_t *dst_row = t->bf16_buf + (lay * sr + r_loc) * sc;

        for (size_t c0 = 0; c0 < sc; c0 += 256u) {
            const size_t blk = (sc - c0 > 256u) ? 256u : (sc - c0);
            double dot[256];
            memset(dot, 0, blk * sizeof(double));
            for (int k = 0; k < rank; k++) {
                const double b_rk = (double)B_row[k];
                const float *a_kc = A + (size_t)k * fc + (size_t)t->col_off + c0;
                for (size_t j = 0; j < blk; j++) {
                    dot[j] += b_rk * (double)a_kc[j];
                }
            }
            for (size_t j = 0; j < blk; j++) {
                const double w0 = ds_bf16_bits_to_f64(dst_row[c0 + j]);
                uint16_t merged = 0;
                if (!ds_f64_to_bf16_rne(w0 + t->scale * dot[j], &merged)) {
                    t->failed = 1;
                    return NULL;
                }
                dst_row[c0 + j] = merged;
            }
        }
    }
    return NULL;
}

PtStatus pt_deepseek_attn_lora_apply_bf16(const PtDeepseekAttnLora *lora,
                                          const char *mod_name,
                                          double scale,
                                          int64_t n_layers,
                                          int64_t full_rows, int64_t full_cols,
                                          int64_t row_off, int64_t slice_rows,
                                          int64_t col_off, int64_t slice_cols,
                                          uint16_t *bf16_buf,
                                          char *err_buf, size_t err_cap) {
    if (!lora || !bf16_buf || !isfinite(scale)) {
        ds_loader_err(err_buf, err_cap, "NULL lora/bf16_buf or non-finite LoRA scale");
        return PT_ARGUMENT;
    }
    int midx = ds_lora_mod_index(mod_name);
    if (midx < 0 || n_layers != lora->n_layers ||
        full_rows != lora->full_rows[midx] || full_cols != lora->full_cols[midx] ||
        row_off < 0 || slice_rows < 0 || row_off + slice_rows > full_rows ||
        col_off < 0 || slice_cols < 0 || col_off + slice_cols > full_cols) {
        ds_loader_err(err_buf, err_cap, "invalid LoRA slice bounds for '%s'", mod_name ? mod_name : "(null)");
        return PT_ARGUMENT;
    }
    if (slice_rows == 0 || slice_cols == 0) return PT_OK;

    const size_t total_rows = (size_t)n_layers * (size_t)slice_rows;
    size_t n_thr = (total_rows >= 64u && (size_t)slice_cols >= 256u) ? 8u : 1u;
    if (n_thr > total_rows) n_thr = total_rows;

    pthread_t ths[8];
    DsLoraMergeTask tasks[8];
    size_t started = 0;
    for (size_t ti = 0; ti < n_thr; ti++) {
        size_t w0 = (ti * total_rows) / n_thr;
        size_t w1 = ((ti + 1u) * total_rows) / n_thr;
        tasks[ti] = (DsLoraMergeTask){
            lora, midx, scale, full_cols, row_off, slice_rows, col_off, slice_cols,
            bf16_buf, w0, w1, 0
        };
        if (ti + 1u == n_thr) {
            (void)ds_lora_merge_worker(&tasks[ti]);
        } else if (pthread_create(&ths[ti], NULL, ds_lora_merge_worker, &tasks[ti]) == 0) {
            started = ti + 1u;
        } else {
            tasks[ti].work_end = total_rows;
            (void)ds_lora_merge_worker(&tasks[ti]);
            break;
        }
    }
    int any_failed = tasks[n_thr - 1u].failed;
    for (size_t ti = 0; ti < started; ti++) {
        (void)pthread_join(ths[ti], NULL);
        any_failed |= tasks[ti].failed;
    }
    if (any_failed) {
        ds_loader_err(err_buf, err_cap, "BF16 overflow during FP64 LoRA merge on '%s'", mod_name);
        return PT_ARGUMENT;
    }
    return PT_OK;
}

static PtStatus ds_upload_rep_f8_pair_lora(PtDeepseekTpuWeights *w, int slot_f8, int slot_sc,
                                           uint8_t **f8_ptr, uint8_t **sc_ptr,
                                           const int64_t d_f8[3], const int64_t d_sc[3],
                                           const PtDeepseekAttnLora *lora,
                                           const char *lora_mod, double lora_scale,
                                           const PtDeepseekTpuLoadOptions *opts,
                                           char *err, size_t err_cap) {
    if (opts && opts->bf16_dense) {
        size_t nelem = (size_t)d_f8[0] * (size_t)d_f8[1] * (size_t)d_f8[2];
        uint16_t *bf = (uint16_t *)malloc(nelem * sizeof(uint16_t));
        if (!bf) return PT_MEMORY;
        ds_dequant_f8_3d_to_bf16(*f8_ptr, *sc_ptr, d_f8[0], d_f8[1], d_f8[2], bf);
        free(*f8_ptr); *f8_ptr = NULL;
        free(*sc_ptr); *sc_ptr = NULL;
        if (lora && lora_mod) {
            PtStatus lst = pt_deepseek_attn_lora_apply_bf16(
                lora, lora_mod, lora_scale, d_f8[0],
                d_f8[1], d_f8[2], 0, d_f8[1], 0, d_f8[2], bf, err, err_cap);
            if (lst != PT_OK) { free(bf); return lst; }
        }
        PtStatus st = ds_upload_rep_slot(w, slot_f8, bf, PJRT_Buffer_Type_BF16, d_f8, 3, 2, opts, err, err_cap);
        free(bf);
        if (st != PT_OK) return st;
        uint8_t z = 0;
        int64_t d1[1] = {1};
        return ds_upload_rep_slot(w, slot_sc, &z, PJRT_Buffer_Type_U8, d1, 1, 1, opts, err, err_cap);
    }
    if (lora && lora_mod) {
        ds_loader_err(err, err_cap, "--lora-safetensors requires --bf16-dense on Cloud TPU");
        return PT_ARGUMENT;
    }
    PtStatus st = ds_upload_rep_slot(w, slot_f8, *f8_ptr, PJRT_Buffer_Type_F8E4M3FN, d_f8, 3, 1, opts, err, err_cap);
    free(*f8_ptr); *f8_ptr = NULL;
    if (st == PT_OK) {
        st = ds_upload_rep_slot(w, slot_sc, *sc_ptr, PJRT_Buffer_Type_U8, d_sc, 3, 1, opts, err, err_cap);
    }
    free(*sc_ptr); *sc_ptr = NULL;
    return st;
}

static PtStatus ds_upload_rep_f8_pair(PtDeepseekTpuWeights *w, int slot_f8, int slot_sc,
                                      uint8_t **f8_ptr, uint8_t **sc_ptr,
                                      const int64_t d_f8[3], const int64_t d_sc[3],
                                      const PtDeepseekTpuLoadOptions *opts,
                                      char *err, size_t err_cap) {
    return ds_upload_rep_f8_pair_lora(w, slot_f8, slot_sc, f8_ptr, sc_ptr, d_f8, d_sc,
                                      NULL, NULL, 1.0, opts, err, err_cap);
}

static PtStatus ds_upload_tp_f8_pair_lora(PtDeepseekTpuWeights *w, const DsStreamStage *stg,
                                          int slot_f8, int slot_sc,
                                          uint8_t **f8_arr, uint8_t **sc_arr,
                                          const int64_t d_f8[3], const int64_t d_sc[3],
                                          const PtDeepseekAttnLora *lora,
                                          const char *lora_mod, double lora_scale,
                                          bool shard_rows, int64_t full_rows, int64_t full_cols,
                                          const PtDeepseekTpuLoadOptions *opts,
                                          char *err, size_t err_cap) {
    if (opts && opts->bf16_dense) {
        size_t nelem = (size_t)d_f8[0] * (size_t)d_f8[1] * (size_t)d_f8[2];
        uint16_t *bf_arr[64] = {0};
        for (size_t u = 0; u < stg->n_utp; u++) {
            bf_arr[u] = (uint16_t *)malloc(nelem * sizeof(uint16_t));
            if (!bf_arr[u]) {
                for (size_t j = 0; j < u; j++) free(bf_arr[j]);
                return PT_MEMORY;
            }
            ds_dequant_f8_3d_to_bf16(f8_arr[u], sc_arr[u], d_f8[0], d_f8[1], d_f8[2], bf_arr[u]);
            free(f8_arr[u]); f8_arr[u] = NULL;
            free(sc_arr[u]); sc_arr[u] = NULL;
            if (lora && lora_mod) {
                int64_t tp_r = (int64_t)stg->uniq_tp[u];
                int64_t r_off = shard_rows ? (tp_r * d_f8[1]) : 0;
                int64_t c_off = shard_rows ? 0 : (tp_r * d_f8[2]);
                PtStatus lst = pt_deepseek_attn_lora_apply_bf16(
                    lora, lora_mod, lora_scale, d_f8[0],
                    full_rows, full_cols, r_off, d_f8[1], c_off, d_f8[2],
                    bf_arr[u], err, err_cap);
                if (lst != PT_OK) {
                    for (size_t j = 0; j <= u; j++) free(bf_arr[j]);
                    return lst;
                }
            }
        }
        PtStatus st = ds_upload_tp_slot(w, stg, slot_f8, (void *const *)bf_arr, PJRT_Buffer_Type_BF16, d_f8, 3, 2, opts, err, err_cap);
        for (size_t u = 0; u < stg->n_utp; u++) free(bf_arr[u]);
        if (st != PT_OK) return st;
        uint8_t z = 0;
        int64_t d1[1] = {1};
        return ds_upload_rep_slot(w, slot_sc, &z, PJRT_Buffer_Type_U8, d1, 1, 1, opts, err, err_cap);
    }
    if (lora && lora_mod) {
        ds_loader_err(err, err_cap, "--lora-safetensors requires --bf16-dense on Cloud TPU");
        return PT_ARGUMENT;
    }
    PtStatus st = ds_upload_tp_slot(w, stg, slot_f8, (void *const *)f8_arr, PJRT_Buffer_Type_F8E4M3FN, d_f8, 3, 1, opts, err, err_cap);
    for (size_t u = 0; u < stg->n_utp; u++) { free(f8_arr[u]); f8_arr[u] = NULL; }
    if (st == PT_OK) {
        st = ds_upload_tp_slot(w, stg, slot_sc, (void *const *)sc_arr, PJRT_Buffer_Type_U8, d_sc, 3, 1, opts, err, err_cap);
    }
    for (size_t u = 0; u < stg->n_utp; u++) { free(sc_arr[u]); sc_arr[u] = NULL; }
    return st;
}

static PtStatus ds_upload_tp_f8_pair(PtDeepseekTpuWeights *w, const DsStreamStage *stg,
                                     int slot_f8, int slot_sc,
                                     uint8_t **f8_arr, uint8_t **sc_arr,
                                     const int64_t d_f8[3], const int64_t d_sc[3],
                                     const PtDeepseekTpuLoadOptions *opts,
                                     char *err, size_t err_cap) {
    return ds_upload_tp_f8_pair_lora(w, stg, slot_f8, slot_sc, f8_arr, sc_arr, d_f8, d_sc,
                                     NULL, NULL, 1.0, false, 0, 0, opts, err, err_cap);
}

static PtStatus ds_upload_dspark_rep(PtDeepseekTpuWeights *w, int slot, const void *buf,
                                     PJRT_Buffer_Type dt, const int64_t *dims, size_t ndims,
                                     size_t elem_b, const PtDeepseekTpuLoadOptions *opts,
                                     char *err, size_t err_cap) {
    const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->dspark_param_layouts, opts->num_dspark_param_layouts, slot) : NULL;
    PtStatus st = pt_upload_replicated_with_layout(w->num_local_devs, buf, dt, dims, ndims, lay, &w->dspark_slots[slot]);
    if (st != PT_OK) { ds_loader_err(err, err_cap, "upload dspark rep slot %d failed: %s", slot, pt_log()); return st; }
    size_t sz = elem_b;
    for (size_t i = 0; i < ndims; i++) sz *= (size_t)dims[i];
    w->bytes_per_device += sz;
    return PT_OK;
}

static PtStatus ds_upload_dspark_tp(PtDeepseekTpuWeights *w, const DsStreamStage *stg, int slot,
                                    void *const *utp_bufs, PJRT_Buffer_Type dt,
                                    const int64_t *dims, size_t ndims, size_t elem_b,
                                    const PtDeepseekTpuLoadOptions *opts, char *err, size_t err_cap) {
    const void *dev_ptrs[64];
    for (size_t d = 0; d < stg->n_local; d++) dev_ptrs[d] = utp_bufs[stg->dev_to_utp[d]];
    const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->dspark_param_layouts, opts->num_dspark_param_layouts, slot) : NULL;
    PtStatus st = pt_upload_sharded_with_layout(stg->n_local, dev_ptrs, dt, dims, ndims, lay, &w->dspark_slots[slot]);
    if (st != PT_OK) { ds_loader_err(err, err_cap, "upload dspark TP slot %d failed: %s", slot, pt_log()); return st; }
    size_t sz = elem_b;
    for (size_t i = 0; i < ndims; i++) sz *= (size_t)dims[i];
    w->bytes_per_device += sz;
    return PT_OK;
}

static PtStatus ds_upload_dspark_ep(PtDeepseekTpuWeights *w, const DsStreamStage *stg, int slot,
                                    uint8_t **dev_bufs, const int64_t *dims, size_t ndims,
                                    const PtDeepseekTpuLoadOptions *opts, char *err, size_t err_cap) {
    const PtMemoryLayout *lay = opts ? ds_opt_layout(opts->dspark_param_layouts, opts->num_dspark_param_layouts, slot) : NULL;
    PtStatus st = pt_upload_sharded_with_layout(stg->n_local, (const void *const *)dev_bufs,
                                                PJRT_Buffer_Type_U8, dims, ndims, lay, &w->dspark_slots[slot]);
    for (size_t d = 0; d < stg->n_local; d++) { free(dev_bufs[d]); dev_bufs[d] = NULL; }
    if (st != PT_OK) { ds_loader_err(err, err_cap, "upload dspark EP slot %d failed: %s", slot, pt_log()); return st; }
    size_t sz = 1u;
    for (size_t i = 0; i < ndims; i++) sz *= (size_t)dims[i];
    w->bytes_per_device += sz;
    return PT_OK;
}

static PtStatus ds_upload_dspark_rep_f8_pair(PtDeepseekTpuWeights *w, int slot_f8, int slot_sc,
                                             uint8_t **f8_ptr, uint8_t **sc_ptr,
                                             const int64_t *d_f8, const int64_t *d_sc, size_t ndims,
                                             const PtDeepseekTpuLoadOptions *opts,
                                             char *err, size_t err_cap) {
    if (opts && opts->bf16_dense) {
        int64_t n_sl = (ndims == 3) ? d_f8[0] : 1;
        int64_t rows = (ndims == 3) ? d_f8[1] : d_f8[0];
        int64_t cols = (ndims == 3) ? d_f8[2] : d_f8[1];
        size_t nelem = (size_t)n_sl * (size_t)rows * (size_t)cols;
        uint16_t *bf = (uint16_t *)malloc(nelem * sizeof(uint16_t));
        if (!bf) return PT_MEMORY;
        ds_dequant_f8_3d_to_bf16(*f8_ptr, *sc_ptr, n_sl, rows, cols, bf);
        free(*f8_ptr); *f8_ptr = NULL;
        free(*sc_ptr); *sc_ptr = NULL;
        PtStatus st = ds_upload_dspark_rep(w, slot_f8, bf, PJRT_Buffer_Type_BF16, d_f8, ndims, 2, opts, err, err_cap);
        free(bf);
        if (st != PT_OK) return st;
        uint8_t z = 0;
        int64_t d1[1] = {1};
        return ds_upload_dspark_rep(w, slot_sc, &z, PJRT_Buffer_Type_U8, d1, 1, 1, opts, err, err_cap);
    }
    PtStatus st = ds_upload_dspark_rep(w, slot_f8, *f8_ptr, PJRT_Buffer_Type_F8E4M3FN, d_f8, ndims, 1, opts, err, err_cap);
    free(*f8_ptr); *f8_ptr = NULL;
    if (st == PT_OK) st = ds_upload_dspark_rep(w, slot_sc, *sc_ptr, PJRT_Buffer_Type_U8, d_sc, ndims, 1, opts, err, err_cap);
    free(*sc_ptr); *sc_ptr = NULL;
    return st;
}

static PtStatus ds_upload_dspark_tp_f8_pair(PtDeepseekTpuWeights *w, const DsStreamStage *stg,
                                            int slot_f8, int slot_sc,
                                            uint8_t **f8_arr, uint8_t **sc_arr,
                                            const int64_t d_f8[3], const int64_t d_sc[3],
                                            const PtDeepseekTpuLoadOptions *opts,
                                            char *err, size_t err_cap) {
    if (opts && opts->bf16_dense) {
        size_t nelem = (size_t)d_f8[0] * (size_t)d_f8[1] * (size_t)d_f8[2];
        uint16_t *bf_arr[64] = {0};
        for (size_t u = 0; u < stg->n_utp; u++) {
            bf_arr[u] = (uint16_t *)malloc(nelem * sizeof(uint16_t));
            if (!bf_arr[u]) { for (size_t j = 0; j < u; j++) free(bf_arr[j]); return PT_MEMORY; }
            ds_dequant_f8_3d_to_bf16(f8_arr[u], sc_arr[u], d_f8[0], d_f8[1], d_f8[2], bf_arr[u]);
            free(f8_arr[u]); f8_arr[u] = NULL;
            free(sc_arr[u]); sc_arr[u] = NULL;
        }
        PtStatus st = ds_upload_dspark_tp(w, stg, slot_f8, (void *const *)bf_arr, PJRT_Buffer_Type_BF16, d_f8, 3, 2, opts, err, err_cap);
        for (size_t u = 0; u < stg->n_utp; u++) free(bf_arr[u]);
        if (st != PT_OK) return st;
        uint8_t z = 0;
        int64_t d1[1] = {1};
        return ds_upload_dspark_rep(w, slot_sc, &z, PJRT_Buffer_Type_U8, d1, 1, 1, opts, err, err_cap);
    }
    PtStatus st = ds_upload_dspark_tp(w, stg, slot_f8, (void *const *)f8_arr, PJRT_Buffer_Type_F8E4M3FN, d_f8, 3, 1, opts, err, err_cap);
    for (size_t u = 0; u < stg->n_utp; u++) { free(f8_arr[u]); f8_arr[u] = NULL; }
    if (st == PT_OK) st = ds_upload_dspark_tp(w, stg, slot_sc, (void *const *)sc_arr, PJRT_Buffer_Type_U8, d_sc, 3, 1, opts, err, err_cap);
    for (size_t u = 0; u < stg->n_utp; u++) { free(sc_arr[u]); sc_arr[u] = NULL; }
    return st;
}

typedef struct {
    const uint8_t *packed;
    const uint8_t *scales;
    uint8_t *out_f8;
    size_t r_begin;
    size_t r_end;
    size_t cols;
    uint64_t ovf;
} DsFp4ToF8Task;

static void *ds_fp4_to_f8_worker(void *varg) {
    DsFp4ToF8Task *t = (DsFp4ToF8Task *)varg;
    const size_t p_stride = t->cols / 2u;
    const size_t s_stride = t->cols / 32u;
    uint64_t ovf = 0u;
    for (size_t r = t->r_begin; r < t->r_end; r++) {
        const uint8_t *pr = t->packed + r * p_stride;
        const uint8_t *sr = t->scales + r * s_stride;
        uint8_t *dr = t->out_f8 + r * t->cols;
        for (size_t b = 0; b < s_stride; b++) {
            const uint8_t sc = sr[b];
            const uint8_t *lut = g_fp4_bias6_f8[sc];
            const uint8_t *ov = g_fp4_bias6_ovf[sc];
            const uint8_t *pb = pr + b * 16u;
            uint8_t *db = dr + b * 32u;
            for (size_t k = 0; k < 16u; k++) {
                uint8_t byte = pb[k];
                uint8_t lo = byte & 0x0Fu;
                uint8_t hi = (uint8_t)(byte >> 4);
                db[2u * k + 0u] = lut[lo];
                db[2u * k + 1u] = lut[hi];
                ovf += (uint64_t)ov[lo] + (uint64_t)ov[hi];
            }
        }
    }
    t->ovf = ovf;
    return NULL;
}

static uint64_t ds_dequant_fp4_to_f8e5m2_bias6(const uint8_t *packed, const uint8_t *scales,
                                               size_t total_rows, size_t cols, uint8_t *out_f8) {
    pthread_once(&g_engram_lut_once, init_engram_lut_once);
    if (total_rows >= 64u) {
        size_t n_thr = 8u;
        pthread_t ths[8];
        DsFp4ToF8Task tasks[8];
        size_t started = 0u;
        for (size_t ti = 0; ti < n_thr; ti++) {
            size_t r0 = (ti * total_rows) / n_thr;
            size_t r1 = ((ti + 1u) * total_rows) / n_thr;
            tasks[ti] = (DsFp4ToF8Task){packed, scales, out_f8, r0, r1, cols, 0u};
            if (ti + 1u == n_thr) {
                (void)ds_fp4_to_f8_worker(&tasks[ti]);
            } else if (pthread_create(&ths[ti], NULL, ds_fp4_to_f8_worker, &tasks[ti]) == 0) {
                started = ti + 1u;
            } else {
                tasks[ti].r_end = total_rows;
                (void)ds_fp4_to_f8_worker(&tasks[ti]);
                break;
            }
        }
        uint64_t ovf = tasks[started].ovf;
        for (size_t ti = 0; ti < started; ti++) {
            (void)pthread_join(ths[ti], NULL);
            ovf += tasks[ti].ovf;
        }
        return ovf;
    }
    DsFp4ToF8Task single = {packed, scales, out_f8, 0u, total_rows, cols, 0u};
    (void)ds_fp4_to_f8_worker(&single);
    return single.ovf;
}

static PtStatus ds_upload_ep_moe_pair(PtDeepseekTpuWeights *w, const DsStreamStage *stg,
                                      int slot_p, int slot_s,
                                      uint8_t **p_bufs, uint8_t **s_bufs,
                                      const int64_t dims_p[4], const int64_t dims_s[4],
                                      bool is_dspark, const PtDeepseekTpuLoadOptions *opts,
                                      char *err, size_t err_cap) {
    PtReplicatedBuffer *dst_slots = is_dspark ? w->dspark_slots : w->slots;
    const PtMemoryLayout *lays = opts ? (is_dspark ? opts->dspark_param_layouts : opts->param_layouts) : NULL;
    size_t n_lays = opts ? (is_dspark ? opts->num_dspark_param_layouts : opts->num_param_layouts) : 0u;
    if (opts && opts->fp8_moe) {
        int64_t dims_f8[4] = {dims_p[0], dims_p[1], dims_p[2], dims_p[3] * 2};
        size_t total_rows = (size_t)dims_p[0] * (size_t)dims_p[1] * (size_t)dims_p[2];
        size_t cols = (size_t)dims_f8[3];
        size_t nelem = total_rows * cols;
        uint8_t *f8_bufs[64] = {0};
        for (size_t d = 0; d < stg->n_local; d++) {
            f8_bufs[d] = (uint8_t *)malloc(nelem);
            if (!f8_bufs[d]) {
                for (size_t j = 0; j < d; j++) free(f8_bufs[j]);
                return PT_MEMORY;
            }
            w->fp8_moe_ovf += ds_dequant_fp4_to_f8e5m2_bias6(p_bufs[d], s_bufs[d], total_rows, cols, f8_bufs[d]);
            free(p_bufs[d]); p_bufs[d] = NULL;
            free(s_bufs[d]); s_bufs[d] = NULL;
        }
        const PtMemoryLayout *lay_p = ds_opt_layout(lays, n_lays, slot_p);
        PtStatus st = pt_upload_sharded_with_layout(stg->n_local, (const void *const *)f8_bufs,
                                                    PJRT_Buffer_Type_F8E5M2, dims_f8, 4, lay_p, &dst_slots[slot_p]);
        for (size_t d = 0; d < stg->n_local; d++) free(f8_bufs[d]);
        if (st != PT_OK) {
            ds_loader_err(err, err_cap, "upload FP8 MoE slot %d failed: %s", slot_p, pt_log());
            return st;
        }
        uint8_t z = 0u;
        int64_t d1[1] = {1};
        st = pt_upload_replicated_with_layout(stg->n_local, &z, PJRT_Buffer_Type_U8, d1, 1, NULL, &dst_slots[slot_s]);
        if (st != PT_OK) {
            ds_loader_err(err, err_cap, "upload FP8 MoE dummy scale slot %d failed: %s", slot_s, pt_log());
            return st;
        }
        w->bytes_per_device += nelem + 1u;
        return PT_OK;
    }
    if (is_dspark) {
        PtStatus st = ds_upload_dspark_ep(w, stg, slot_p, p_bufs, dims_p, 4, opts, err, err_cap);
        if (st == PT_OK) st = ds_upload_dspark_ep(w, stg, slot_s, s_bufs, dims_s, 4, opts, err, err_cap);
        else for (size_t d = 0; d < stg->n_local; d++) { free(s_bufs[d]); s_bufs[d] = NULL; }
        return st;
    }
    PtStatus st = ds_upload_ep_slot(w, stg, slot_p, p_bufs, dims_p, 4, opts, err, err_cap);
    if (st == PT_OK) st = ds_upload_ep_slot(w, stg, slot_s, s_bufs, dims_s, 4, opts, err, err_cap);
    else for (size_t d = 0; d < stg->n_local; d++) { free(s_bufs[d]); s_bufs[d] = NULL; }
    return st;
}

static PtStatus ds_upload_dspark_staged_slots(DsStreamStage *stg,
                                              PtDeepseekTpuWeights *out_w,
                                              const PtDeepseekTpuLoadOptions *opts,
                                              char *err_buf, size_t err_cap) {
    if (!stg->load_dspark) return PT_OK;
    PtStatus st = PT_OK;
    int64_t DL = stg->DL;
    int64_t d_mp[2]  = {stg->h, stg->h3};
    int64_t d_mps[2] = {stg->h_blk, stg->h3_blk};
    int64_t d_h[1]   = {stg->h};
    int64_t d_cf[2]  = {1, stg->h + stg->mr};
    int64_t d_hcf[3] = {DL, stg->mix_n, stg->hcd};
    int64_t d_hcs[2] = {DL, 3};
    int64_t d_hcb[2] = {DL, stg->mix_n};
    int64_t d_an[2]  = {DL, stg->h};
    int64_t d_wqa[3] = {DL, stg->ql, stg->h};
    int64_t d_wqas[3]= {DL, stg->ql_blk, stg->h_blk};
    int64_t d_qn[2]  = {DL, stg->ql};
    int64_t d_wqb[3] = {DL, stg->q_dim_loc, stg->ql};
    int64_t d_wqbs[3]= {DL, stg->q_blk, stg->ql_blk};
    int64_t d_wkv[3] = {DL, stg->d, stg->h};
    int64_t d_wkvs[3]= {DL, stg->d_blk, stg->h_blk};
    int64_t d_kvn[2] = {DL, stg->d};
    int64_t d_snk[2] = {DL, stg->qh_loc};
    int64_t d_woa[4] = {DL, stg->g_loc, stg->ol, stg->g_dim};
    int64_t d_wob[3] = {DL, stg->h, stg->o_loc};
    int64_t d_wobs[3]= {DL, stg->h_blk, stg->ol_blk};
    int64_t d_mgw[3] = {DL, stg->DE, stg->h};
    int64_t d_mgb[2] = {DL, stg->DE};
    int64_t d_mw1p[4]= {DL, stg->de_slot, stg->mi_slot, stg->h / 2};
    int64_t d_mw1s[4]= {DL, stg->de_slot, stg->mi_slot, stg->h / 32};
    int64_t d_mw2p[4]= {DL, stg->de_slot, stg->h, stg->mi_slot / 2};
    int64_t d_mw2s[4]= {DL, stg->de_slot, stg->h, stg->mi_slot / 32};
    int64_t d_sh1[3] = {DL, stg->mi_sh, stg->h};
    int64_t d_sh1s[3]= {DL, stg->sh_blk, stg->h_blk};
    int64_t d_sh2[3] = {DL, stg->h, stg->mi_sh};
    int64_t d_sh2s[3]= {DL, stg->h_blk, stg->mi_sh / 32};

    st = ds_upload_dspark_rep_f8_pair(out_w, PT_DS41_DSPARK_ARG_MAIN_PROJ_F8, PT_DS41_DSPARK_ARG_MAIN_PROJ_SC, &stg->d_main_proj_f8, &stg->d_main_proj_sc, d_mp, d_mps, 2, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_MAIN_NORM_W, stg->d_main_norm_w, PJRT_Buffer_Type_F32, d_h, 1, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_HC_ATTN_FN, stg->d_hc_attn_fn, PJRT_Buffer_Type_F32, d_hcf, 3, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_HC_ATTN_SCALE, stg->d_hc_attn_scale, PJRT_Buffer_Type_F32, d_hcs, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_HC_ATTN_BASE, stg->d_hc_attn_base, PJRT_Buffer_Type_F32, d_hcb, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_HC_FFN_FN, stg->d_hc_ffn_fn, PJRT_Buffer_Type_F32, d_hcf, 3, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_HC_FFN_SCALE, stg->d_hc_ffn_scale, PJRT_Buffer_Type_F32, d_hcs, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_HC_FFN_BASE, stg->d_hc_ffn_base, PJRT_Buffer_Type_F32, d_hcb, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_ATTN_NORM_W, stg->d_attn_norm_w, PJRT_Buffer_Type_F32, d_an, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep_f8_pair(out_w, PT_DS41_DSPARK_ARG_WQ_A_F8, PT_DS41_DSPARK_ARG_WQ_A_SC, &stg->d_wq_a_f8, &stg->d_wq_a_sc, d_wqa, d_wqas, 3, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_Q_NORM_W, stg->d_q_norm_w, PJRT_Buffer_Type_F32, d_qn, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_tp_f8_pair(out_w, stg, PT_DS41_DSPARK_ARG_WQ_B_F8, PT_DS41_DSPARK_ARG_WQ_B_SC, stg->d_wq_b_f8, stg->d_wq_b_sc, d_wqb, d_wqbs, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep_f8_pair(out_w, PT_DS41_DSPARK_ARG_WKV_F8, PT_DS41_DSPARK_ARG_WKV_SC, &stg->d_wkv_f8, &stg->d_wkv_sc, d_wkv, d_wkvs, 3, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_KV_NORM_W, stg->d_kv_norm_w, PJRT_Buffer_Type_F32, d_kvn, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_tp(out_w, stg, PT_DS41_DSPARK_ARG_ATTN_SINK, (void *const *)stg->d_attn_sink, PJRT_Buffer_Type_F32, d_snk, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_tp(out_w, stg, PT_DS41_DSPARK_ARG_WO_A_BF, (void *const *)stg->d_wo_a_bf, PJRT_Buffer_Type_BF16, d_woa, 4, 2, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_tp_f8_pair(out_w, stg, PT_DS41_DSPARK_ARG_WO_B_F8, PT_DS41_DSPARK_ARG_WO_B_SC, stg->d_wo_b_f8, stg->d_wo_b_sc, d_wob, d_wobs, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_FFN_NORM_W, stg->d_ffn_norm_w, PJRT_Buffer_Type_F32, d_an, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_MOE_GATE_W, stg->d_moe_gate_w, PJRT_Buffer_Type_BF16, d_mgw, 3, 2, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_MOE_GATE_B, stg->d_moe_gate_b, PJRT_Buffer_Type_F32, d_mgb, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_ep_moe_pair(out_w, stg, PT_DS41_DSPARK_ARG_MOE_W1_P, PT_DS41_DSPARK_ARG_MOE_W1_S, stg->d_moe_w1_p, stg->d_moe_w1_s, d_mw1p, d_mw1s, true, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_ep_moe_pair(out_w, stg, PT_DS41_DSPARK_ARG_MOE_W3_P, PT_DS41_DSPARK_ARG_MOE_W3_S, stg->d_moe_w3_p, stg->d_moe_w3_s, d_mw1p, d_mw1s, true, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_ep_moe_pair(out_w, stg, PT_DS41_DSPARK_ARG_MOE_W2_P, PT_DS41_DSPARK_ARG_MOE_W2_S, stg->d_moe_w2_p, stg->d_moe_w2_s, d_mw2p, d_mw2s, true, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_tp_f8_pair(out_w, stg, PT_DS41_DSPARK_ARG_SH_W1_F8, PT_DS41_DSPARK_ARG_SH_W1_SC, stg->d_sh_w1_f8, stg->d_sh_w1_sc, d_sh1, d_sh1s, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_tp_f8_pair(out_w, stg, PT_DS41_DSPARK_ARG_SH_W3_F8, PT_DS41_DSPARK_ARG_SH_W3_SC, stg->d_sh_w3_f8, stg->d_sh_w3_sc, d_sh1, d_sh1s, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_tp_f8_pair(out_w, stg, PT_DS41_DSPARK_ARG_SH_W2_F8, PT_DS41_DSPARK_ARG_SH_W2_SC, stg->d_sh_w2_f8, stg->d_sh_w2_sc, d_sh2, d_sh2s, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_MTP_NORM_W, stg->d_mtp_norm_w, PJRT_Buffer_Type_F32, d_h, 1, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_dspark_rep(out_w, PT_DS41_DSPARK_ARG_CONF_W, stg->d_conf_w, PJRT_Buffer_Type_F32, d_cf, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) {
        out_w->dspark_slots[PT_DS41_DSPARK_ARG_TOK_EMB]     = out_w->slots[PT_DS41_ARG_TOK_EMB];
        out_w->dspark_slots[PT_DS41_DSPARK_ARG_ROPE_WIN_CS] = out_w->slots[PT_DS41_ARG_ROPE_WIN_CS];
        out_w->dspark_slots[PT_DS41_DSPARK_ARG_LM_HEAD]     = out_w->slots[PT_DS41_ARG_LM_HEAD];
        out_w->has_dspark = true;
        st = pt_deepseek_tpu_reset_dspark_kv(out_w);
    }
    return st;
}

static PtStatus ds_upload_all_staged_slots(DsStreamStage *stg,
                                           PtDeepseekTpuWeights *out_w,
                                           const PtDeepseekTpuLoadOptions *opts,
                                           char *err_buf, size_t err_cap) {
    PtStatus st = PT_OK;
    if (out_w->tp_shard_comp_kv) {
        float r_win[256] = {0};
        float r_yrn[256] = {0};
        ds_precompute_rope_freqs_c(false, stg->rd, r_win);
        ds_precompute_rope_freqs_c(true, stg->rd, r_yrn);
        int64_t d_rp[2] = {1, stg->rd};
        st = ds_upload_rep_slot(out_w, PT_DS41_ARG_ROPE_WIN_CS, r_win, PJRT_Buffer_Type_F32, d_rp, 2, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_ROPE_YARN_CS, r_yrn, PJRT_Buffer_Type_F32, d_rp, 2, 4, opts, err_buf, err_cap);
        if (st != PT_OK) return st;
    } else {
        size_t rcnt = (size_t)out_w->max_seq * (size_t)stg->rd;
        float *r_win = (float *)malloc(rcnt * sizeof(float));
        float *r_yrn = (float *)malloc(rcnt * sizeof(float));
        if (!r_win || !r_yrn) {
            free(r_win);
            free(r_yrn);
            return PT_MEMORY;
        }
        ds_precompute_yarn_rope_c(false, stg->rd, out_w->max_seq, r_win);
        ds_precompute_yarn_rope_c(true, stg->rd, out_w->max_seq, r_yrn);
        int64_t d_rp[2] = {out_w->max_seq, stg->rd};
        st = ds_upload_rep_slot(out_w, PT_DS41_ARG_ROPE_WIN_CS, r_win, PJRT_Buffer_Type_F32, d_rp, 2, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_ROPE_YARN_CS, r_yrn, PJRT_Buffer_Type_F32, d_rp, 2, 4, opts, err_buf, err_cap);
        free(r_win);
        free(r_yrn);
        if (st != PT_OK) return st;
    }

    int64_t d10[3] = {2, stg->ekv_out, stg->eflat};
    int64_t d11[3] = {2, stg->ekv_blk, stg->ef_blk};
    int64_t d12[3] = {2, stg->hc, stg->h};
    int64_t d13[3] = {stg->L, stg->mix_n, stg->hcd};
    int64_t d14[2] = {stg->L, 3};
    int64_t d15[2] = {stg->L, stg->mix_n};
    int64_t d19[2] = {stg->L, stg->h};
    int64_t d20[3] = {stg->L, stg->ql, stg->h};
    int64_t d21[3] = {stg->L, stg->ql_blk, stg->h_blk};
    int64_t d22[2] = {stg->L, stg->ql};
    int64_t d23[3] = {stg->L, stg->q_dim_loc, stg->ql};
    int64_t d24[3] = {stg->L, stg->q_blk, stg->ql_blk};
    int64_t d25[3] = {stg->L, stg->d, stg->h};
    int64_t d26[3] = {stg->L, stg->d_blk, stg->h_blk};
    int64_t d27[2] = {stg->L, stg->d};
    int64_t d28[3] = {4, stg->d, stg->h};
    int64_t d29[3] = {3, stg->d, stg->h};
    int64_t d30[2] = {4, stg->d};
    int64_t d31[3] = {4, stg->idim, stg->d};
    int64_t d32[2] = {4, stg->idim};
    int64_t d33[3] = {8, stg->iq_loc, stg->ql};
    int64_t d34[3] = {8, stg->iq_blk, stg->ql_blk};
    int64_t d35[3] = {8, stg->ih_loc, stg->h};
    int64_t d36[2] = {stg->L, stg->qh_loc};
    int64_t d37[4] = {stg->L, stg->g_loc, stg->ol, stg->g_dim};
    int64_t d38[3] = {stg->L, stg->h, stg->o_loc};
    int64_t d39[3] = {stg->L, stg->h_blk, stg->ol_blk};
    int64_t d41[3] = {stg->L, stg->E, stg->h};
    int64_t d42[2] = {stg->L, stg->E};
    int64_t d43[4] = {stg->L, stg->e_slot, stg->mi_slot, stg->h / 2};
    int64_t d44[4] = {stg->L, stg->e_slot, stg->mi_slot, stg->h / 32};
    int64_t d47[4] = {stg->L, stg->e_slot, stg->h, stg->mi_slot / 2};
    int64_t d48[4] = {stg->L, stg->e_slot, stg->h, stg->mi_slot / 32};
    int64_t d49[3] = {stg->L, stg->mi_sh, stg->h};
    int64_t d50[3] = {stg->L, stg->sh_blk, stg->h_blk};
    int64_t d53[3] = {stg->L, stg->h, stg->mi_sh};
    int64_t d54[3] = {stg->L, stg->h_blk, stg->mi_sh / 32};

    PtDeepseekAttnLora *lora = NULL;
    double lora_scale = 1.0;
    if (opts && opts->lora_safetensors_path && opts->lora_safetensors_path[0]) {
        if (!opts->bf16_dense) {
            ds_loader_err(err_buf, err_cap, "--lora-safetensors requires --bf16-dense on Cloud TPU");
            return PT_ARGUMENT;
        }
        lora_scale = (opts->lora_scale != 0.0) ? opts->lora_scale : 1.0;
        st = pt_deepseek_attn_lora_open(opts->lora_safetensors_path, opts->bearer_token,
                                        opts->io_threads, stg->cfg, &lora,
                                        out_w->lora_sha256, err_buf, err_cap);
        if (st != PT_OK) return st;
        out_w->has_lora = true;
        if (opts->node_id == 0) {
            fprintf(stderr,
                    "[tpu-deepseek-loader] loaded attention LoRA (%d pairs, scale=%.4f, sha256=%.16s...) from %s\n",
                    lora->num_pairs, lora_scale, out_w->lora_sha256, opts->lora_safetensors_path);
            fflush(stderr);
        }
    }

    const int64_t full_q_rows = stg->cfg->q_heads * stg->d;
    const int64_t full_o_cols = stg->cfg->o_groups * stg->ol;

    if (st == PT_OK) st = ds_upload_rep_f8_pair(out_w, PT_DS41_ARG_ENG_WKV_F8, PT_DS41_ARG_ENG_WKV_SC, &stg->eng_wkv_f8, &stg->eng_wkv_sc, d10, d11, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_ENG_QKW, stg->eng_qkw, PJRT_Buffer_Type_F32, d12, 3, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_ATTN_FN, stg->hc_attn_fn, PJRT_Buffer_Type_F32, d13, 3, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_ATTN_SCALE, stg->hc_attn_scale, PJRT_Buffer_Type_F32, d14, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_ATTN_BASE, stg->hc_attn_base, PJRT_Buffer_Type_F32, d15, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_FFN_FN, stg->hc_ffn_fn, PJRT_Buffer_Type_F32, d13, 3, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_FFN_SCALE, stg->hc_ffn_scale, PJRT_Buffer_Type_F32, d14, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_FFN_BASE, stg->hc_ffn_base, PJRT_Buffer_Type_F32, d15, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_ATTN_NORM_W, stg->attn_norm_w, PJRT_Buffer_Type_F32, d19, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_f8_pair_lora(out_w, PT_DS41_ARG_WQ_A_F8, PT_DS41_ARG_WQ_A_SC, &stg->wq_a_f8, &stg->wq_a_sc, d20, d21, lora, "wq_a", lora_scale, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_Q_NORM_W, stg->q_norm_w, PJRT_Buffer_Type_F32, d22, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_tp_f8_pair_lora(out_w, stg, PT_DS41_ARG_WQ_B_F8, PT_DS41_ARG_WQ_B_SC, stg->wq_b_f8, stg->wq_b_sc, d23, d24, lora, "wq_b", lora_scale, true, full_q_rows, stg->ql, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_f8_pair_lora(out_w, PT_DS41_ARG_WKV_F8, PT_DS41_ARG_WKV_SC, &stg->wkv_f8, &stg->wkv_sc, d25, d26, lora, "wkv", lora_scale, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_KV_NORM_W, stg->kv_norm_w, PJRT_Buffer_Type_F32, d27, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_COMP_WKV_BF, stg->comp_wkv_bf, PJRT_Buffer_Type_BF16, d28, 3, 2, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_COMP_WGATE_BF, stg->comp_wgate_bf, PJRT_Buffer_Type_BF16, d29, 3, 2, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_COMP_NORM_W, stg->comp_norm_w, PJRT_Buffer_Type_F32, d30, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_IDX_WK_BF, stg->idx_wk_bf, PJRT_Buffer_Type_BF16, d31, 3, 2, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_IDX_KNORM_W, stg->idx_knorm_w, PJRT_Buffer_Type_F32, d32, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_tp_f8_pair(out_w, stg, PT_DS41_ARG_IDX_WQB_F8, PT_DS41_ARG_IDX_WQB_SC, stg->idx_wqb_f8, stg->idx_wqb_sc, d33, d34, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_tp_slot(out_w, stg, PT_DS41_ARG_IDX_WPROJ_BF, (void *const *)stg->idx_wproj_bf, PJRT_Buffer_Type_BF16, d35, 3, 2, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_tp_slot(out_w, stg, PT_DS41_ARG_ATTN_SINK, (void *const *)stg->attn_sink, PJRT_Buffer_Type_F32, d36, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_tp_slot(out_w, stg, PT_DS41_ARG_WO_A_BF, (void *const *)stg->wo_a_bf, PJRT_Buffer_Type_BF16, d37, 4, 2, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_tp_f8_pair_lora(out_w, stg, PT_DS41_ARG_WO_B_F8, PT_DS41_ARG_WO_B_SC, stg->wo_b_f8, stg->wo_b_sc, d38, d39, lora, "wo_b", lora_scale, false, stg->h, full_o_cols, opts, err_buf, err_cap);
    pt_deepseek_attn_lora_close(lora);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_FFN_NORM_W, stg->ffn_norm_w, PJRT_Buffer_Type_F32, d19, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_MOE_GATE_W, stg->moe_gate_w, PJRT_Buffer_Type_BF16, d41, 3, 2, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_MOE_GATE_B, stg->moe_gate_b, PJRT_Buffer_Type_F32, d42, 2, 4, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_ep_moe_pair(out_w, stg, PT_DS41_ARG_MOE_W1_P, PT_DS41_ARG_MOE_W1_S, stg->moe_w1_p, stg->moe_w1_s, d43, d44, false, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_ep_moe_pair(out_w, stg, PT_DS41_ARG_MOE_W3_P, PT_DS41_ARG_MOE_W3_S, stg->moe_w3_p, stg->moe_w3_s, d43, d44, false, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_ep_moe_pair(out_w, stg, PT_DS41_ARG_MOE_W2_P, PT_DS41_ARG_MOE_W2_S, stg->moe_w2_p, stg->moe_w2_s, d47, d48, false, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_tp_f8_pair(out_w, stg, PT_DS41_ARG_SH_W1_F8, PT_DS41_ARG_SH_W1_SC, stg->sh_w1_f8, stg->sh_w1_sc, d49, d50, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_tp_f8_pair(out_w, stg, PT_DS41_ARG_SH_W3_F8, PT_DS41_ARG_SH_W3_SC, stg->sh_w3_f8, stg->sh_w3_sc, d49, d50, opts, err_buf, err_cap);
    if (st == PT_OK) st = ds_upload_tp_f8_pair(out_w, stg, PT_DS41_ARG_SH_W2_F8, PT_DS41_ARG_SH_W2_SC, stg->sh_w2_f8, stg->sh_w2_sc, d53, d54, opts, err_buf, err_cap);
    if (st == PT_OK) st = pt_deepseek_tpu_reset_kv_caches(out_w);
    if (st == PT_OK && stg->load_dspark) st = ds_upload_dspark_staged_slots(stg, out_w, opts, err_buf, err_cap);
    return st;
}

/* ---- IR2 (#1194) Disjoint Multi-Host Shard Partitioning + TPU ICI Collective Loader ---- */

typedef enum {
    DS_REC_EMBED_BF16    = 1,
    DS_REC_HEAD_BF16     = 2,
    DS_REC_WQ_B_F8       = 3,
    DS_REC_WQ_B_SC       = 4,
    DS_REC_ATTN_SINK     = 5,
    DS_REC_WO_A_BF16     = 6,
    DS_REC_WO_A_F8       = 7,
    DS_REC_WO_A_SC       = 8,
    DS_REC_WO_B_F8       = 9,
    DS_REC_WO_B_SC       = 10,
    DS_REC_SH_W1_F8      = 11,
    DS_REC_SH_W1_SC      = 12,
    DS_REC_SH_W3_F8      = 13,
    DS_REC_SH_W3_SC      = 14,
    DS_REC_SH_W2_F8      = 15,
    DS_REC_SH_W2_SC      = 16,
    DS_REC_IDX_WQB_F8    = 17,
    DS_REC_IDX_WQB_SC    = 18,
    DS_REC_IDX_WPROJ_BF  = 19,
    DS_REC_MOE_W1_P      = 20,
    DS_REC_MOE_W1_S      = 21,
    DS_REC_MOE_W3_P      = 22,
    DS_REC_MOE_W3_S      = 23,
    DS_REC_MOE_W2_P      = 24,
    DS_REC_MOE_W2_S      = 25,
    DS_REC_DSP_MKV_EMB   = 26,
    DS_REC_DSP_MKV_HEAD  = 27,
    DS_REC_DSP_WQ_B_F8   = 28,
    DS_REC_DSP_WQ_B_SC   = 29,
    DS_REC_DSP_ATTN_SINK = 30,
    DS_REC_DSP_WO_A_BF16 = 31,
    DS_REC_DSP_WO_A_F8   = 32,
    DS_REC_DSP_WO_A_SC   = 33,
    DS_REC_DSP_WO_B_F8   = 34,
    DS_REC_DSP_WO_B_SC   = 35,
    DS_REC_DSP_SH_W1_F8  = 36,
    DS_REC_DSP_SH_W1_SC  = 37,
    DS_REC_DSP_SH_W3_F8  = 38,
    DS_REC_DSP_SH_W3_SC  = 39,
    DS_REC_DSP_SH_W2_F8  = 40,
    DS_REC_DSP_SH_W2_SC  = 41,
    DS_REC_DSP_MOE_W1_P  = 42,
    DS_REC_DSP_MOE_W1_S  = 43,
    DS_REC_DSP_MOE_W3_P  = 44,
    DS_REC_DSP_MOE_W3_S  = 45,
    DS_REC_DSP_MOE_W2_P  = 46,
    DS_REC_DSP_MOE_W2_S  = 47
} DsDistRecKind;

typedef struct {
    uint16_t kind;
    uint16_t slot_or_lay;
    uint32_t loc_e;
    uint32_t byte_off;
    uint32_t chunk_len;
} DsDistRecHdr;

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
    size_t cursor;
} DsByteStream;

enum {
    DS_REP_META_EMBED_CNT       = 0,
    DS_REP_META_NORM_CNT        = 1,
    DS_REP_META_HEAD_CNT        = 2,
    DS_REP_META_ENG_WKV0        = 3,
    DS_REP_META_ENG_WKV1        = 4,
    DS_REP_META_ENG_SC0         = 5,
    DS_REP_META_ENG_SC1         = 6,
    DS_REP_META_ENG_Q0          = 7,
    DS_REP_META_ENG_Q1          = 8,
    DS_REP_META_ENG_K0          = 9,
    DS_REP_META_ENG_K1          = 10,
    DS_REP_META_COMP_NORM_MASK  = 11,
    DS_REP_META_IDX_KNORM_MASK  = 12,
    DS_REP_META_IDX_WQB_SC_MASK = 13,
    DS_REP_META_DENSE_MASK_0    = 16,  /* [64] */
    DS_REP_META_DENSE_CNT_0     = 80,  /* [64] */
    DS_REP_META_WOA_W_0         = 144, /* [64] */
    DS_REP_META_WOA_S_0         = 208, /* [64] */
    DS_REP_META_WOA_BF16_0      = 272, /* [64] */
    DS_REP_META_EXP_W1_0        = 336, /* [64] */
    DS_REP_META_EXP_W2_0        = 400, /* [64] */
    DS_REP_META_EXP_W3_0        = 464, /* [64] */
    DS_REP_META_DSP_MAIN_PW     = 528,
    DS_REP_META_DSP_MAIN_PS     = 529,
    DS_REP_META_DSP_MAIN_NORM   = 530,
    DS_REP_META_DSP_MTP_NORM    = 531,
    DS_REP_META_DSP_CONF        = 532,
    DS_REP_META_DSP_MKV_EMB     = 533,
    DS_REP_META_DSP_MKV_HEAD    = 534,
    DS_REP_META_DSP_DENSE_MASK0 = 536, /* [8] */
    DS_REP_META_DSP_DENSE_CNT0  = 544, /* [8] */
    DS_REP_META_DSP_WOA_W0      = 552, /* [8] */
    DS_REP_META_DSP_WOA_S0      = 560, /* [8] */
    DS_REP_META_DSP_WOA_BF16_0  = 568, /* [8] */
    DS_REP_META_DSP_EXP_W1_0    = 576, /* [8] */
    DS_REP_META_DSP_EXP_W2_0    = 584, /* [8] */
    DS_REP_META_DSP_EXP_W3_0    = 592, /* [8] */
    DS_REP_META_WORDS           = 600
};

typedef struct {
    int32_t *words;
    size_t n_words;
    int32_t *meta;
    float   *norm_w;
    uint8_t *eng_wkv_f8, *eng_wkv_sc;
    float   *eng_q_f32, *eng_k_f32;
    float   *hc_attn_fn, *hc_attn_scale, *hc_attn_base;
    float   *hc_ffn_fn, *hc_ffn_scale, *hc_ffn_base;
    float   *attn_norm_w, *q_norm_w, *kv_norm_w, *ffn_norm_w;
    uint8_t *wq_a_f8, *wq_a_sc, *wkv_f8, *wkv_sc;
    uint16_t *comp_wkv_bf, *comp_wgate_bf, *idx_wk_bf, *moe_gate_w;
    float   *comp_norm_w, *idx_knorm_w, *moe_gate_b;
    /* Optional DSpark replicated tensors (allocated iff s->load_dspark) */
    uint8_t  *d_main_proj_f8, *d_main_proj_sc;
    float    *d_main_norm_w, *d_mtp_norm_w, *d_conf_w;
    float    *d_hc_attn_fn, *d_hc_attn_scale, *d_hc_attn_base;
    float    *d_hc_ffn_fn, *d_hc_ffn_scale, *d_hc_ffn_base;
    float    *d_attn_norm_w, *d_q_norm_w, *d_kv_norm_w, *d_ffn_norm_w;
    uint8_t  *d_wq_a_f8, *d_wq_a_sc, *d_wkv_f8, *d_wkv_sc;
    uint16_t *d_moe_gate_w;
    float    *d_moe_gate_b;
} DsRepSlab;

static size_t ds_bump_words(size_t *cur, size_t nbytes) {
    size_t off = *cur;
    *cur += (nbytes + 3u) / 4u;
    return off;
}

static bool ds_rep_slab_init(DsRepSlab *r, const DsStreamStage *s, bool alloc_mem) {
    const size_t L = (size_t)s->L, h = (size_t)s->h, hc = (size_t)s->hc;
    const size_t hcd = (size_t)s->hcd, mix_n = (size_t)s->mix_n, d = (size_t)s->d;
    const size_t ql = (size_t)s->ql, E = (size_t)s->E, idim = (size_t)s->idim;

    size_t cur = 0;
    size_t o_meta       = ds_bump_words(&cur, (size_t)DS_REP_META_WORDS * 4u);
    size_t o_norm       = ds_bump_words(&cur, h * 4u);
    size_t o_ewkv_f8    = ds_bump_words(&cur, 2u * (size_t)s->ekv_out * (size_t)s->eflat);
    size_t o_ewkv_sc    = ds_bump_words(&cur, 2u * (size_t)s->ekv_blk * (size_t)s->ef_blk);
    size_t o_eq         = ds_bump_words(&cur, 2u * hc * h * 4u);
    size_t o_ek         = ds_bump_words(&cur, 2u * hc * h * 4u);
    size_t o_hca_fn     = ds_bump_words(&cur, L * mix_n * hcd * 4u);
    size_t o_hca_sc     = ds_bump_words(&cur, L * 3u * 4u);
    size_t o_hca_bs     = ds_bump_words(&cur, L * mix_n * 4u);
    size_t o_hcf_fn     = ds_bump_words(&cur, L * mix_n * hcd * 4u);
    size_t o_hcf_sc     = ds_bump_words(&cur, L * 3u * 4u);
    size_t o_hcf_bs     = ds_bump_words(&cur, L * mix_n * 4u);
    size_t o_anorm      = ds_bump_words(&cur, L * h * 4u);
    size_t o_wqa_f8     = ds_bump_words(&cur, L * ql * h);
    size_t o_wqa_sc     = ds_bump_words(&cur, L * (size_t)s->ql_blk * (size_t)s->h_blk);
    size_t o_qnorm      = ds_bump_words(&cur, L * ql * 4u);
    size_t o_wkv_f8     = ds_bump_words(&cur, L * d * h);
    size_t o_wkv_sc     = ds_bump_words(&cur, L * (size_t)s->d_blk * (size_t)s->h_blk);
    size_t o_kvnorm     = ds_bump_words(&cur, L * d * 4u);
    size_t o_cwkv       = ds_bump_words(&cur, 4u * d * h * 2u);
    size_t o_cwgate     = ds_bump_words(&cur, 3u * d * h * 2u);
    size_t o_cnorm      = ds_bump_words(&cur, 4u * d * 4u);
    size_t o_iwk        = ds_bump_words(&cur, 4u * idim * d * 2u);
    size_t o_iknorm     = ds_bump_words(&cur, 4u * idim * 4u);
    size_t o_fnorm      = ds_bump_words(&cur, L * h * 4u);
    size_t o_mgw        = ds_bump_words(&cur, L * E * h * 2u);
    size_t o_mgb        = ds_bump_words(&cur, L * E * 4u);
    size_t o_dmp_f8 = 0, o_dmp_sc = 0, o_dmn = 0, o_dmtn = 0, o_dcf = 0;
    size_t o_dhca_fn = 0, o_dhca_sc = 0, o_dhca_bs = 0, o_dhcf_fn = 0, o_dhcf_sc = 0, o_dhcf_bs = 0;
    size_t o_dan = 0, o_dwqa_f8 = 0, o_dwqa_sc = 0, o_dqn = 0, o_dwkv_f8 = 0, o_dwkv_sc = 0, o_dkvn = 0;
    size_t o_dfn = 0, o_dmgw = 0, o_dmgb = 0;
    if (s->load_dspark) {
        const size_t DL = (size_t)s->DL, DE = (size_t)s->DE;
        o_dmp_f8  = ds_bump_words(&cur, h * (size_t)s->h3);
        o_dmp_sc  = ds_bump_words(&cur, (size_t)s->h_blk * (size_t)s->h3_blk);
        o_dmn     = ds_bump_words(&cur, h * 4u);
        o_dmtn    = ds_bump_words(&cur, h * 4u);
        o_dcf     = ds_bump_words(&cur, (h + (size_t)s->mr) * 4u);
        o_dhca_fn = ds_bump_words(&cur, DL * mix_n * hcd * 4u);
        o_dhca_sc = ds_bump_words(&cur, DL * 3u * 4u);
        o_dhca_bs = ds_bump_words(&cur, DL * mix_n * 4u);
        o_dhcf_fn = ds_bump_words(&cur, DL * mix_n * hcd * 4u);
        o_dhcf_sc = ds_bump_words(&cur, DL * 3u * 4u);
        o_dhcf_bs = ds_bump_words(&cur, DL * mix_n * 4u);
        o_dan     = ds_bump_words(&cur, DL * h * 4u);
        o_dwqa_f8 = ds_bump_words(&cur, DL * ql * h);
        o_dwqa_sc = ds_bump_words(&cur, DL * (size_t)s->ql_blk * (size_t)s->h_blk);
        o_dqn     = ds_bump_words(&cur, DL * ql * 4u);
        o_dwkv_f8 = ds_bump_words(&cur, DL * d * h);
        o_dwkv_sc = ds_bump_words(&cur, DL * (size_t)s->d_blk * (size_t)s->h_blk);
        o_dkvn    = ds_bump_words(&cur, DL * d * 4u);
        o_dfn     = ds_bump_words(&cur, DL * h * 4u);
        o_dmgw    = ds_bump_words(&cur, DL * DE * h * 2u);
        o_dmgb    = ds_bump_words(&cur, DL * DE * 4u);
    }

    if (alloc_mem) {
        memset(r, 0, sizeof(*r));
        r->words = (int32_t *)calloc(cur ? cur : 1u, sizeof(int32_t));
        if (!r->words) return false;
    }
    r->n_words        = cur;
    r->meta           = r->words + o_meta;
    r->norm_w         = (float *)(r->words + o_norm);
    r->eng_wkv_f8     = (uint8_t *)(r->words + o_ewkv_f8);
    r->eng_wkv_sc     = (uint8_t *)(r->words + o_ewkv_sc);
    r->eng_q_f32      = (float *)(r->words + o_eq);
    r->eng_k_f32      = (float *)(r->words + o_ek);
    r->hc_attn_fn     = (float *)(r->words + o_hca_fn);
    r->hc_attn_scale  = (float *)(r->words + o_hca_sc);
    r->hc_attn_base   = (float *)(r->words + o_hca_bs);
    r->hc_ffn_fn      = (float *)(r->words + o_hcf_fn);
    r->hc_ffn_scale   = (float *)(r->words + o_hcf_sc);
    r->hc_ffn_base    = (float *)(r->words + o_hcf_bs);
    r->attn_norm_w    = (float *)(r->words + o_anorm);
    r->wq_a_f8        = (uint8_t *)(r->words + o_wqa_f8);
    r->wq_a_sc        = (uint8_t *)(r->words + o_wqa_sc);
    r->q_norm_w       = (float *)(r->words + o_qnorm);
    r->wkv_f8         = (uint8_t *)(r->words + o_wkv_f8);
    r->wkv_sc         = (uint8_t *)(r->words + o_wkv_sc);
    r->kv_norm_w      = (float *)(r->words + o_kvnorm);
    r->comp_wkv_bf    = (uint16_t *)(r->words + o_cwkv);
    r->comp_wgate_bf  = (uint16_t *)(r->words + o_cwgate);
    r->comp_norm_w    = (float *)(r->words + o_cnorm);
    r->idx_wk_bf      = (uint16_t *)(r->words + o_iwk);
    r->idx_knorm_w    = (float *)(r->words + o_iknorm);
    r->ffn_norm_w     = (float *)(r->words + o_fnorm);
    r->moe_gate_w     = (uint16_t *)(r->words + o_mgw);
    r->moe_gate_b     = (float *)(r->words + o_mgb);
    if (s->load_dspark) {
        r->d_main_proj_f8  = (uint8_t *)(r->words + o_dmp_f8);
        r->d_main_proj_sc  = (uint8_t *)(r->words + o_dmp_sc);
        r->d_main_norm_w   = (float *)(r->words + o_dmn);
        r->d_mtp_norm_w    = (float *)(r->words + o_dmtn);
        r->d_conf_w        = (float *)(r->words + o_dcf);
        r->d_hc_attn_fn    = (float *)(r->words + o_dhca_fn);
        r->d_hc_attn_scale = (float *)(r->words + o_dhca_sc);
        r->d_hc_attn_base  = (float *)(r->words + o_dhca_bs);
        r->d_hc_ffn_fn     = (float *)(r->words + o_dhcf_fn);
        r->d_hc_ffn_scale  = (float *)(r->words + o_dhcf_sc);
        r->d_hc_ffn_base   = (float *)(r->words + o_dhcf_bs);
        r->d_attn_norm_w   = (float *)(r->words + o_dan);
        r->d_wq_a_f8       = (uint8_t *)(r->words + o_dwqa_f8);
        r->d_wq_a_sc       = (uint8_t *)(r->words + o_dwqa_sc);
        r->d_q_norm_w      = (float *)(r->words + o_dqn);
        r->d_wkv_f8        = (uint8_t *)(r->words + o_dwkv_f8);
        r->d_wkv_sc        = (uint8_t *)(r->words + o_dwkv_sc);
        r->d_kv_norm_w     = (float *)(r->words + o_dkvn);
        r->d_ffn_norm_w    = (float *)(r->words + o_dfn);
        r->d_moe_gate_w    = (uint16_t *)(r->words + o_dmgw);
        r->d_moe_gate_b    = (float *)(r->words + o_dmgb);
    }
    return true;
}

typedef struct {
    int local_dev_of_rep[64];
    int utp_primary_dev[64];
    size_t max_rec_payload;
    size_t rr_dev_cursor;
    size_t woa_sc_rows_per_layer;
    uint8_t *embed_bf16[64];
    uint8_t *head_bf16[64];
    uint8_t *wo_a_f8[64];
    uint8_t *wo_a_sc[64];
    uint8_t *d_markov_emb_bf16[64];
    uint8_t *d_markov_head_bf16[64];
    uint8_t *d_wo_a_f8[64];
    uint8_t *d_wo_a_sc[64];
    DsByteStream *tx_streams; /* [n_local * num_replicas] */
} DsDistAux;

static void ds_dist_aux_free(DsDistAux *a, size_t n_local, size_t n_utp, int reps) {
    if (!a) return;
    for (size_t d = 0; d < n_local; d++) {
        free(a->embed_bf16[d]);
        free(a->head_bf16[d]);
        free(a->d_markov_emb_bf16[d]);
        free(a->d_markov_head_bf16[d]);
    }
    for (size_t u = 0; u < n_utp; u++) {
        free(a->wo_a_f8[u]);
        free(a->wo_a_sc[u]);
        free(a->d_wo_a_f8[u]);
        free(a->d_wo_a_sc[u]);
    }
    if (a->tx_streams) {
        size_t tot = n_local * (size_t)reps;
        for (size_t i = 0; i < tot; i++) free(a->tx_streams[i].data);
        free(a->tx_streams);
    }
    memset(a, 0, sizeof(*a));
}

static bool ds_dist_aux_init(DsDistAux *a, const DsStreamStage *s, size_t elems_per_peer) {
    memset(a, 0, sizeof(*a));
    for (int r = 0; r < 64; r++) a->local_dev_of_rep[r] = -1;
    for (size_t u = 0; u < 64; u++) a->utp_primary_dev[u] = -1;
    for (size_t d = 0; d < s->n_local; d++) {
        a->local_dev_of_rep[s->reps[d]] = (int)d;
        int u = s->dev_to_utp[d];
        if (a->utp_primary_dev[u] < 0) a->utp_primary_dev[u] = (int)d;
    }
    size_t pkt_bytes = elems_per_peer * 4u;
    if (pkt_bytes < 64u) return false;
    a->max_rec_payload = (pkt_bytes - 4u - sizeof(DsDistRecHdr)) & ~3u;
    if (a->max_rec_payload < 16u) return false;

    /* Scale rows needed per layer for an o_loc row slice even if o_loc < 32: */
    a->woa_sc_rows_per_layer = (size_t)((s->o_loc + 31) / 32) + 1u;

    size_t emb_b = (size_t)s->vl * (size_t)s->h * 2u;
    for (size_t d = 0; d < s->n_local; d++) {
        a->embed_bf16[d] = (uint8_t *)calloc(emb_b ? emb_b : 1u, 1u);
        a->head_bf16[d]  = (uint8_t *)calloc(emb_b ? emb_b : 1u, 1u);
        if (!a->embed_bf16[d] || !a->head_bf16[d]) return false;
    }
    size_t woa_f8_b = (size_t)s->L * (size_t)s->o_loc * (size_t)s->g_dim;
    size_t woa_sc_b = (size_t)s->L * a->woa_sc_rows_per_layer * (size_t)(s->g_dim / 32);
    for (size_t u = 0; u < s->n_utp; u++) {
        a->wo_a_f8[u] = (uint8_t *)calloc(woa_f8_b ? woa_f8_b : 1u, 1u);
        a->wo_a_sc[u] = (uint8_t *)calloc(woa_sc_b ? woa_sc_b : 1u, 1u);
        if (!a->wo_a_f8[u] || !a->wo_a_sc[u]) return false;
    }
    if (s->load_dspark) {
        size_t mk_b = (size_t)s->vl * (size_t)s->mr * 2u;
        for (size_t d = 0; d < s->n_local; d++) {
            a->d_markov_emb_bf16[d]  = (uint8_t *)calloc(mk_b ? mk_b : 1u, 1u);
            a->d_markov_head_bf16[d] = (uint8_t *)calloc(mk_b ? mk_b : 1u, 1u);
            if (!a->d_markov_emb_bf16[d] || !a->d_markov_head_bf16[d]) return false;
        }
        size_t d_woa_f8_b = (size_t)s->DL * (size_t)s->o_loc * (size_t)s->g_dim;
        size_t d_woa_sc_b = (size_t)s->DL * a->woa_sc_rows_per_layer * (size_t)(s->g_dim / 32);
        for (size_t u = 0; u < s->n_utp; u++) {
            a->d_wo_a_f8[u] = (uint8_t *)calloc(d_woa_f8_b ? d_woa_f8_b : 1u, 1u);
            a->d_wo_a_sc[u] = (uint8_t *)calloc(d_woa_sc_b ? d_woa_sc_b : 1u, 1u);
            if (!a->d_wo_a_f8[u] || !a->d_wo_a_sc[u]) return false;
        }
    }
    a->tx_streams = (DsByteStream *)calloc(s->n_local * (size_t)s->num_replicas, sizeof(DsByteStream));
    return a->tx_streams != NULL;
}

static bool ds_apply_dist_record(DsStreamStage *stg, DsDistAux *aux, size_t local_di,
                                 const DsDistRecHdr *hdr, const uint8_t *pay) {
    if (local_di >= stg->n_local || hdr->chunk_len == 0) return false;
    const size_t h = (size_t)stg->h, ql = (size_t)stg->ql;
    const size_t es = (size_t)stg->e_slot, ms = (size_t)stg->mi_slot;
    const size_t li = (size_t)hdr->slot_or_lay;
    const int u = stg->dev_to_utp[local_di];
    const bool is_tp_primary = (aux->utp_primary_dev[u] == (int)local_di);

    uint8_t *dst_base = NULL;
    size_t dst_cap = 0;

    switch ((DsDistRecKind)hdr->kind) {
        case DS_REC_EMBED_BF16:
            dst_base = aux->embed_bf16[local_di];
            dst_cap = (size_t)stg->vl * h * 2u;
            break;
        case DS_REC_HEAD_BF16:
            dst_base = aux->head_bf16[local_di];
            dst_cap = (size_t)stg->vl * h * 2u;
            break;
        case DS_REC_WQ_B_F8:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->q_dim_loc * ql;
            dst_base = stg->wq_b_f8[u] + li * dst_cap;
            break;
        case DS_REC_WQ_B_SC:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->q_blk * (size_t)stg->ql_blk;
            dst_base = stg->wq_b_sc[u] + li * dst_cap;
            break;
        case DS_REC_ATTN_SINK:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->qh_loc * 4u;
            dst_base = (uint8_t *)(stg->attn_sink[u] + li * (size_t)stg->qh_loc);
            break;
        case DS_REC_WO_A_BF16:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->o_loc * (size_t)stg->g_dim * 2u;
            dst_base = (uint8_t *)(stg->wo_a_bf[u] + li * (size_t)stg->o_loc * (size_t)stg->g_dim);
            break;
        case DS_REC_WO_A_F8:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->o_loc * (size_t)stg->g_dim;
            dst_base = aux->wo_a_f8[u] + li * dst_cap;
            break;
        case DS_REC_WO_A_SC:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = aux->woa_sc_rows_per_layer * (size_t)(stg->g_dim / 32);
            dst_base = aux->wo_a_sc[u] + li * dst_cap;
            break;
        case DS_REC_WO_B_F8:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = h * (size_t)stg->o_loc;
            dst_base = stg->wo_b_f8[u] + li * dst_cap;
            break;
        case DS_REC_WO_B_SC:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->h_blk * (size_t)stg->ol_blk;
            dst_base = stg->wo_b_sc[u] + li * dst_cap;
            break;
        case DS_REC_SH_W1_F8:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->mi_sh * h;
            dst_base = stg->sh_w1_f8[u] + li * dst_cap;
            break;
        case DS_REC_SH_W1_SC:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->sh_blk * (size_t)stg->h_blk;
            dst_base = stg->sh_w1_sc[u] + li * dst_cap;
            break;
        case DS_REC_SH_W3_F8:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->mi_sh * h;
            dst_base = stg->sh_w3_f8[u] + li * dst_cap;
            break;
        case DS_REC_SH_W3_SC:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->sh_blk * (size_t)stg->h_blk;
            dst_base = stg->sh_w3_sc[u] + li * dst_cap;
            break;
        case DS_REC_SH_W2_F8:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = h * (size_t)stg->mi_sh;
            dst_base = stg->sh_w2_f8[u] + li * dst_cap;
            break;
        case DS_REC_SH_W2_SC:
            if (li >= (size_t)stg->L) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->h_blk * ((size_t)stg->mi_sh / 32u);
            dst_base = stg->sh_w2_sc[u] + li * dst_cap;
            break;
        case DS_REC_IDX_WQB_F8:
            if (li >= 8u) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->iq_loc * ql;
            dst_base = stg->idx_wqb_f8[u] + li * dst_cap;
            break;
        case DS_REC_IDX_WQB_SC:
            if (li >= 8u) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->iq_blk * (size_t)stg->ql_blk;
            dst_base = stg->idx_wqb_sc[u] + li * dst_cap;
            break;
        case DS_REC_IDX_WPROJ_BF:
            if (li >= 8u) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->ih_loc * h * 2u;
            dst_base = (uint8_t *)(stg->idx_wproj_bf[u] + li * (size_t)stg->ih_loc * h);
            break;
        case DS_REC_MOE_W1_P:
            if (li >= (size_t)stg->L || hdr->loc_e >= es) return false;
            dst_cap = ms * (h / 2u);
            dst_base = stg->moe_w1_p[local_di] + (li * es + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_MOE_W1_S:
            if (li >= (size_t)stg->L || hdr->loc_e >= es) return false;
            dst_cap = ms * (h / 32u);
            dst_base = stg->moe_w1_s[local_di] + (li * es + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_MOE_W3_P:
            if (li >= (size_t)stg->L || hdr->loc_e >= es) return false;
            dst_cap = ms * (h / 2u);
            dst_base = stg->moe_w3_p[local_di] + (li * es + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_MOE_W3_S:
            if (li >= (size_t)stg->L || hdr->loc_e >= es) return false;
            dst_cap = ms * (h / 32u);
            dst_base = stg->moe_w3_s[local_di] + (li * es + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_MOE_W2_P:
            if (li >= (size_t)stg->L || hdr->loc_e >= es) return false;
            dst_cap = h * (ms / 2u);
            dst_base = stg->moe_w2_p[local_di] + (li * es + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_MOE_W2_S:
            if (li >= (size_t)stg->L || hdr->loc_e >= es) return false;
            dst_cap = h * (ms / 32u);
            dst_base = stg->moe_w2_s[local_di] + (li * es + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_DSP_MKV_EMB:
            if (!stg->load_dspark) return false;
            dst_cap = (size_t)stg->vl * (size_t)stg->mr * 2u;
            dst_base = aux->d_markov_emb_bf16[local_di];
            break;
        case DS_REC_DSP_MKV_HEAD:
            if (!stg->load_dspark) return false;
            dst_cap = (size_t)stg->vl * (size_t)stg->mr * 2u;
            dst_base = aux->d_markov_head_bf16[local_di];
            break;
        case DS_REC_DSP_WQ_B_F8:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->q_dim_loc * ql;
            dst_base = stg->d_wq_b_f8[u] + li * dst_cap;
            break;
        case DS_REC_DSP_WQ_B_SC:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->q_blk * (size_t)stg->ql_blk;
            dst_base = stg->d_wq_b_sc[u] + li * dst_cap;
            break;
        case DS_REC_DSP_ATTN_SINK:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->qh_loc * 4u;
            dst_base = (uint8_t *)(stg->d_attn_sink[u] + li * (size_t)stg->qh_loc);
            break;
        case DS_REC_DSP_WO_A_BF16:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->o_loc * (size_t)stg->g_dim * 2u;
            dst_base = (uint8_t *)(stg->d_wo_a_bf[u] + li * (size_t)stg->o_loc * (size_t)stg->g_dim);
            break;
        case DS_REC_DSP_WO_A_F8:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->o_loc * (size_t)stg->g_dim;
            dst_base = aux->d_wo_a_f8[u] + li * dst_cap;
            break;
        case DS_REC_DSP_WO_A_SC:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = aux->woa_sc_rows_per_layer * (size_t)(stg->g_dim / 32);
            dst_base = aux->d_wo_a_sc[u] + li * dst_cap;
            break;
        case DS_REC_DSP_WO_B_F8:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = h * (size_t)stg->o_loc;
            dst_base = stg->d_wo_b_f8[u] + li * dst_cap;
            break;
        case DS_REC_DSP_WO_B_SC:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->h_blk * (size_t)stg->ol_blk;
            dst_base = stg->d_wo_b_sc[u] + li * dst_cap;
            break;
        case DS_REC_DSP_SH_W1_F8:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->mi_sh * h;
            dst_base = stg->d_sh_w1_f8[u] + li * dst_cap;
            break;
        case DS_REC_DSP_SH_W1_SC:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->sh_blk * (size_t)stg->h_blk;
            dst_base = stg->d_sh_w1_sc[u] + li * dst_cap;
            break;
        case DS_REC_DSP_SH_W3_F8:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->mi_sh * h;
            dst_base = stg->d_sh_w3_f8[u] + li * dst_cap;
            break;
        case DS_REC_DSP_SH_W3_SC:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->sh_blk * (size_t)stg->h_blk;
            dst_base = stg->d_sh_w3_sc[u] + li * dst_cap;
            break;
        case DS_REC_DSP_SH_W2_F8:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = h * (size_t)stg->mi_sh;
            dst_base = stg->d_sh_w2_f8[u] + li * dst_cap;
            break;
        case DS_REC_DSP_SH_W2_SC:
            if (!stg->load_dspark || li >= (size_t)stg->DL) return false;
            if (!is_tp_primary) return true;
            dst_cap = (size_t)stg->h_blk * ((size_t)stg->mi_sh / 32u);
            dst_base = stg->d_sh_w2_sc[u] + li * dst_cap;
            break;
        case DS_REC_DSP_MOE_W1_P:
            if (!stg->load_dspark || li >= (size_t)stg->DL || hdr->loc_e >= (size_t)stg->de_slot) return false;
            dst_cap = ms * (h / 2u);
            dst_base = stg->d_moe_w1_p[local_di] + (li * (size_t)stg->de_slot + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_DSP_MOE_W1_S:
            if (!stg->load_dspark || li >= (size_t)stg->DL || hdr->loc_e >= (size_t)stg->de_slot) return false;
            dst_cap = ms * (h / 32u);
            dst_base = stg->d_moe_w1_s[local_di] + (li * (size_t)stg->de_slot + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_DSP_MOE_W3_P:
            if (!stg->load_dspark || li >= (size_t)stg->DL || hdr->loc_e >= (size_t)stg->de_slot) return false;
            dst_cap = ms * (h / 2u);
            dst_base = stg->d_moe_w3_p[local_di] + (li * (size_t)stg->de_slot + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_DSP_MOE_W3_S:
            if (!stg->load_dspark || li >= (size_t)stg->DL || hdr->loc_e >= (size_t)stg->de_slot) return false;
            dst_cap = ms * (h / 32u);
            dst_base = stg->d_moe_w3_s[local_di] + (li * (size_t)stg->de_slot + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_DSP_MOE_W2_P:
            if (!stg->load_dspark || li >= (size_t)stg->DL || hdr->loc_e >= (size_t)stg->de_slot) return false;
            dst_cap = h * (ms / 2u);
            dst_base = stg->d_moe_w2_p[local_di] + (li * (size_t)stg->de_slot + (size_t)hdr->loc_e) * dst_cap;
            break;
        case DS_REC_DSP_MOE_W2_S:
            if (!stg->load_dspark || li >= (size_t)stg->DL || hdr->loc_e >= (size_t)stg->de_slot) return false;
            dst_cap = h * (ms / 32u);
            dst_base = stg->d_moe_w2_s[local_di] + (li * (size_t)stg->de_slot + (size_t)hdr->loc_e) * dst_cap;
            break;
        default:
            return false;
    }

    if ((size_t)hdr->byte_off > dst_cap || (size_t)hdr->chunk_len > dst_cap - (size_t)hdr->byte_off) {
        return false;
    }
    memcpy(dst_base + hdr->byte_off, pay, hdr->chunk_len);
    return true;
}

static bool ds_emit_slice_to_rep(DsStreamStage *stg, DsDistAux *aux, int dst_r,
                                 DsDistRecKind kind, uint16_t slot_or_lay, uint32_t loc_e,
                                 const uint8_t *src, size_t nbytes) {
    if (dst_r < 0 || dst_r >= stg->num_replicas || nbytes == 0) return false;
    int ldev = aux->local_dev_of_rep[dst_r];
    if (ldev >= 0) {
        DsDistRecHdr hdr = {(uint16_t)kind, slot_or_lay, loc_e, 0u, (uint32_t)nbytes};
        return ds_apply_dist_record(stg, aux, (size_t)ldev, &hdr, src);
    }

    size_t off = 0;
    while (off < nbytes) {
        size_t chunk = (nbytes - off > aux->max_rec_payload) ? aux->max_rec_payload : (nbytes - off);
        size_t pad_chunk = (chunk + 3u) & ~3u;
        size_t wire = sizeof(DsDistRecHdr) + pad_chunk;
        size_t sender_d = (aux->rr_dev_cursor++) % stg->n_local;
        DsByteStream *bs = &aux->tx_streams[sender_d * (size_t)stg->num_replicas + (size_t)dst_r];
        if (bs->len + wire > bs->cap) {
            size_t ncap = bs->cap ? bs->cap * 2u : (wire < 65536u ? 65536u : wire * 2u);
            while (ncap < bs->len + wire) ncap *= 2u;
            uint8_t *nbuf = (uint8_t *)realloc(bs->data, ncap);
            if (!nbuf) return false;
            bs->data = nbuf;
            bs->cap = ncap;
        }
        DsDistRecHdr hdr = {(uint16_t)kind, slot_or_lay, loc_e, (uint32_t)off, (uint32_t)chunk};
        memcpy(bs->data + bs->len, &hdr, sizeof(hdr));
        memcpy(bs->data + bs->len + sizeof(hdr), src + off, chunk);
        if (pad_chunk > chunk) memset(bs->data + bs->len + sizeof(hdr) + chunk, 0, pad_chunk - chunk);
        bs->len += wire;
        off += chunk;
    }
    return true;
}

static bool ds_emit_tp_slice_all(DsStreamStage *stg, DsDistAux *aux, int tp_rank,
                                 DsDistRecKind kind, uint16_t slot_or_lay,
                                 const uint8_t *src, size_t nbytes) {
    for (int dst_r = tp_rank; dst_r < stg->num_replicas; dst_r += stg->tp_ways) {
        if (!ds_emit_slice_to_rep(stg, aux, dst_r, kind, slot_or_lay, 0u, src, nbytes)) {
            return false;
        }
    }
    return true;
}

static PtStatus ds_process_dist_shard(const PtDeepseekShardMap *sh, DsStreamStage *stg,
                                      DsRepSlab *rep, DsDistAux *aux,
                                      char *err, size_t err_cap) {
    DsScan sc = {sh->header_json, sh->header_len, 0};
    scan_ws(&sc);
    if (sc.p >= sc.n || sc.s[sc.p] != '{') return PT_ARGUMENT;
    sc.p++;
    scan_ws(&sc);
    if (sc.p < sc.n && sc.s[sc.p] == '}') return PT_OK;

    uint8_t *col_tmp = NULL;
    size_t col_tmp_cap = 0;

    while (sc.p < sc.n) {
        char raw_key[192];
        if (!scan_str(&sc, raw_key, sizeof(raw_key))) { free(col_tmp); return PT_ARGUMENT; }
        scan_ws(&sc);
        if (sc.p >= sc.n || sc.s[sc.p] != ':') { free(col_tmp); return PT_ARGUMENT; }
        sc.p++;
        scan_ws(&sc);

        if (strcmp(raw_key, "__metadata__") == 0) {
            if (!scan_skip_value(&sc, 0)) { free(col_tmp); return PT_ARGUMENT; }
        } else {
            if (sc.p >= sc.n || sc.s[sc.p] != '{') { free(col_tmp); return PT_ARGUMENT; }
            sc.p++;
            char dt_str[32] = {0};
            uint64_t off0 = 0, off1 = 0;
            bool got_dt = false, got_off = false;
            while (sc.p < sc.n) {
                char fk[64];
                if (!scan_str(&sc, fk, sizeof(fk))) { free(col_tmp); return PT_ARGUMENT; }
                scan_ws(&sc);
                if (sc.p >= sc.n || sc.s[sc.p] != ':') { free(col_tmp); return PT_ARGUMENT; }
                sc.p++;
                scan_ws(&sc);
                if (strcmp(fk, "dtype") == 0) {
                    if (!scan_str(&sc, dt_str, sizeof(dt_str))) { free(col_tmp); return PT_ARGUMENT; }
                    got_dt = true;
                } else if (strcmp(fk, "data_offsets") == 0) {
                    if (sc.p >= sc.n || sc.s[sc.p] != '[') { free(col_tmp); return PT_ARGUMENT; }
                    sc.p++;
                    if (!scan_u64(&sc, &off0)) { free(col_tmp); return PT_ARGUMENT; }
                    scan_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ',') { free(col_tmp); return PT_ARGUMENT; }
                    sc.p++;
                    if (!scan_u64(&sc, &off1)) { free(col_tmp); return PT_ARGUMENT; }
                    scan_ws(&sc);
                    if (sc.p >= sc.n || sc.s[sc.p] != ']') { free(col_tmp); return PT_ARGUMENT; }
                    sc.p++;
                    got_off = true;
                } else {
                    if (!scan_skip_value(&sc, 0)) { free(col_tmp); return PT_ARGUMENT; }
                }
                scan_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                free(col_tmp);
                return PT_ARGUMENT;
            }
            if (!got_dt || !got_off || off1 < off0 || off1 > (uint64_t)sh->data_size) {
                ds_loader_err(err, err_cap, "corrupt descriptor for '%s' in %s", raw_key, sh->filename);
                free(col_tmp);
                return PT_ARGUMENT;
            }

            const char *canon = strip_model_prefix(raw_key);
            const uint8_t *ptr = sh->data_base + off0;
            const size_t nbytes = (size_t)(off1 - off0);
            const size_t h = (size_t)stg->h, d = (size_t)stg->d, ql = (size_t)stg->ql;

            #define DS_NEED_BYTES(want) do { \
                if (nbytes != (size_t)(want)) { \
                    ds_loader_err(err, err_cap, "size mismatch on '%s' (%zu vs %zu)", canon, nbytes, (size_t)(want)); \
                    free(col_tmp); \
                    return PT_ARGUMENT; \
                } \
            } while (0)

            #define DS_ENSURE_TMP(want) do { \
                if ((size_t)(want) > col_tmp_cap) { \
                    uint8_t *nt = (uint8_t *)realloc(col_tmp, (size_t)(want)); \
                    if (!nt) { free(col_tmp); return PT_MEMORY; } \
                    col_tmp = nt; \
                    col_tmp_cap = (size_t)(want); \
                } \
            } while (0)

            if (strcmp(canon, "embed.weight") == 0) {
                size_t sl_b = (size_t)stg->vl * h * 2u;
                DS_NEED_BYTES((size_t)stg->num_replicas * sl_b);
                for (int r = 0; r < stg->num_replicas; r++) {
                    if (!ds_emit_slice_to_rep(stg, aux, r, DS_REC_EMBED_BF16, 0, 0, ptr + (size_t)r * sl_b, sl_b)) {
                        free(col_tmp); return PT_MEMORY;
                    }
                }
                rep->meta[DS_REP_META_EMBED_CNT] += 1;
            } else if (strcmp(canon, "norm.weight") == 0) {
                DS_NEED_BYTES(h * 2u);
                ds_bf16_to_f32_vec(ptr, rep->norm_w, h);
                rep->meta[DS_REP_META_NORM_CNT] += 1;
            } else if (strcmp(canon, "head.weight") == 0) {
                size_t sl_b = (size_t)stg->vl * h * 2u;
                DS_NEED_BYTES((size_t)stg->num_replicas * sl_b);
                for (int r = 0; r < stg->num_replicas; r++) {
                    if (!ds_emit_slice_to_rep(stg, aux, r, DS_REC_HEAD_BF16, 0, 0, ptr + (size_t)r * sl_b, sl_b)) {
                        free(col_tmp); return PT_MEMORY;
                    }
                }
                rep->meta[DS_REP_META_HEAD_CNT] += 1;
            } else if (strncmp(canon, "layers.", 7) == 0) {
                char *endp = NULL;
                long l = strtol(canon + 7, &endp, 10);
                if (endp && *endp == '.' && l >= 0 && l < stg->L) {
                    const char *rest = endp + 1;
                    const size_t li = (size_t)l;
                    const size_t mix_n = (size_t)stg->mix_n, hcd = (size_t)stg->hcd;
                    const size_t E = (size_t)stg->E, idim = (size_t)stg->idim;
                    const int tp = stg->tp_ways;

                    if (strcmp(rest, "hc_attn_fn") == 0) {
                        DS_NEED_BYTES(mix_n * hcd * 4u);
                        memcpy(rep->hc_attn_fn + li * mix_n * hcd, ptr, mix_n * hcd * 4u);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 0);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "hc_attn_scale") == 0) {
                        DS_NEED_BYTES(3u * 4u);
                        memcpy(rep->hc_attn_scale + li * 3u, ptr, 3u * 4u);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 1);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "hc_attn_base") == 0) {
                        DS_NEED_BYTES(mix_n * 4u);
                        memcpy(rep->hc_attn_base + li * mix_n, ptr, mix_n * 4u);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 2);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "hc_ffn_fn") == 0) {
                        DS_NEED_BYTES(mix_n * hcd * 4u);
                        memcpy(rep->hc_ffn_fn + li * mix_n * hcd, ptr, mix_n * hcd * 4u);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 3);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "hc_ffn_scale") == 0) {
                        DS_NEED_BYTES(3u * 4u);
                        memcpy(rep->hc_ffn_scale + li * 3u, ptr, 3u * 4u);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 4);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "hc_ffn_base") == 0) {
                        DS_NEED_BYTES(mix_n * 4u);
                        memcpy(rep->hc_ffn_base + li * mix_n, ptr, mix_n * 4u);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 5);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn_norm.weight") == 0) {
                        DS_NEED_BYTES(h * 2u);
                        ds_bf16_to_f32_vec(ptr, rep->attn_norm_w + li * h, h);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 6);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.wq_a.weight") == 0) {
                        DS_NEED_BYTES(ql * h);
                        memcpy(rep->wq_a_f8 + li * ql * h, ptr, ql * h);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 7);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.wq_a.scale") == 0) {
                        size_t sb = (size_t)stg->ql_blk * (size_t)stg->h_blk;
                        DS_NEED_BYTES(sb);
                        memcpy(rep->wq_a_sc + li * sb, ptr, sb);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 8);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.q_norm.weight") == 0) {
                        DS_NEED_BYTES(ql * 2u);
                        ds_bf16_to_f32_vec(ptr, rep->q_norm_w + li * ql, ql);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 9);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.wq_b.weight") == 0) {
                        size_t sl_b = (size_t)stg->q_dim_loc * ql;
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) {
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_WQ_B_F8, (uint16_t)l, ptr + (size_t)t * sl_b, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 10);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.wq_b.scale") == 0) {
                        size_t sl_b = (size_t)stg->q_blk * (size_t)stg->ql_blk;
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) {
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_WQ_B_SC, (uint16_t)l, ptr + (size_t)t * sl_b, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 11);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.wkv.weight") == 0) {
                        DS_NEED_BYTES(d * h);
                        memcpy(rep->wkv_f8 + li * d * h, ptr, d * h);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 12);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.wkv.scale") == 0) {
                        size_t sb = (size_t)stg->d_blk * (size_t)stg->h_blk;
                        DS_NEED_BYTES(sb);
                        memcpy(rep->wkv_sc + li * sb, ptr, sb);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 13);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.kv_norm.weight") == 0) {
                        DS_NEED_BYTES(d * 2u);
                        ds_bf16_to_f32_vec(ptr, rep->kv_norm_w + li * d, d);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 14);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.attn_sink") == 0) {
                        size_t sl_b = (size_t)stg->qh_loc * 4u;
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) {
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_ATTN_SINK, (uint16_t)l, ptr + (size_t)t * sl_b, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 15);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.wo_a.weight") == 0) {
                        bool is_bf = (strcmp(dt_str, "BF16") == 0);
                        size_t sl_b = (size_t)stg->o_loc * (size_t)stg->g_dim * (is_bf ? 2u : 1u);
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) {
                            if (!ds_emit_tp_slice_all(stg, aux, t, is_bf ? DS_REC_WO_A_BF16 : DS_REC_WO_A_F8,
                                                      (uint16_t)l, ptr + (size_t)t * sl_b, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_WOA_W_0 + l] += 1;
                        if (is_bf) rep->meta[DS_REP_META_WOA_BF16_0 + l] += 1;
                    } else if (strcmp(rest, "attn.wo_a.scale") == 0) {
                        size_t s_cols = (size_t)(stg->g_dim / 32);
                        size_t full_sr = (size_t)((tp * stg->o_loc) / 32);
                        DS_NEED_BYTES(full_sr * s_cols);
                        for (int t = 0; t < tp; t++) {
                            size_t r0 = (size_t)t * (size_t)stg->o_loc;
                            size_t sr0 = r0 / 32u;
                            size_t sr1 = (r0 + (size_t)stg->o_loc - 1u) / 32u;
                            size_t n_sr = sr1 - sr0 + 1u;
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_WO_A_SC, (uint16_t)l,
                                                      ptr + sr0 * s_cols, n_sr * s_cols)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_WOA_S_0 + l] += 1;
                    } else if (strcmp(rest, "attn.wo_b.weight") == 0) {
                        int64_t full_c = stg->cfg->o_groups * stg->ol;
                        size_t sl_b = h * (size_t)stg->o_loc;
                        DS_NEED_BYTES(h * (size_t)full_c);
                        DS_ENSURE_TMP(sl_b);
                        for (int t = 0; t < tp; t++) {
                            ds_copy_col_slice(ptr, col_tmp, stg->h, full_c, (int64_t)t * stg->o_loc, stg->o_loc);
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_WO_B_F8, (uint16_t)l, col_tmp, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 17);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.wo_b.scale") == 0) {
                        int64_t full_c = (stg->cfg->o_groups * stg->ol) / 32;
                        size_t sl_b = (size_t)stg->h_blk * (size_t)stg->ol_blk;
                        DS_NEED_BYTES((size_t)stg->h_blk * (size_t)full_c);
                        DS_ENSURE_TMP(sl_b);
                        for (int t = 0; t < tp; t++) {
                            ds_copy_col_slice(ptr, col_tmp, stg->h_blk, full_c, (int64_t)t * stg->ol_blk, stg->ol_blk);
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_WO_B_SC, (uint16_t)l, col_tmp, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 18);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "ffn_norm.weight") == 0) {
                        DS_NEED_BYTES(h * 2u);
                        ds_bf16_to_f32_vec(ptr, rep->ffn_norm_w + li * h, h);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 19);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "ffn.gate.weight") == 0) {
                        DS_NEED_BYTES(E * h * 2u);
                        memcpy(rep->moe_gate_w + li * E * h, ptr, E * h * 2u);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 20);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "ffn.gate.bias") == 0) {
                        DS_NEED_BYTES(E * 4u);
                        memcpy(rep->moe_gate_b + li * E, ptr, E * 4u);
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 21);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w1.weight") == 0) {
                        size_t sl_b = (size_t)stg->mi_sh * h;
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) {
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_SH_W1_F8, (uint16_t)l, ptr + (size_t)t * sl_b, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 22);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w1.scale") == 0) {
                        size_t sl_b = (size_t)stg->sh_blk * (size_t)stg->h_blk;
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) {
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_SH_W1_SC, (uint16_t)l, ptr + (size_t)t * sl_b, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 23);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w3.weight") == 0) {
                        size_t sl_b = (size_t)stg->mi_sh * h;
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) {
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_SH_W3_F8, (uint16_t)l, ptr + (size_t)t * sl_b, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 24);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w3.scale") == 0) {
                        size_t sl_b = (size_t)stg->sh_blk * (size_t)stg->h_blk;
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) {
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_SH_W3_SC, (uint16_t)l, ptr + (size_t)t * sl_b, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 25);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w2.weight") == 0) {
                        int64_t full_c = stg->cfg->moe_inter;
                        size_t sl_b = h * (size_t)stg->mi_sh;
                        DS_NEED_BYTES(h * (size_t)full_c);
                        DS_ENSURE_TMP(sl_b);
                        for (int t = 0; t < tp; t++) {
                            ds_copy_col_slice(ptr, col_tmp, stg->h, full_c, (int64_t)t * stg->mi_sh, stg->mi_sh);
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_SH_W2_F8, (uint16_t)l, col_tmp, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 26);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w2.scale") == 0) {
                        int64_t full_c = stg->cfg->moe_inter / 32;
                        int64_t sl_c = stg->mi_sh / 32;
                        size_t sl_b = (size_t)stg->h_blk * (size_t)sl_c;
                        DS_NEED_BYTES((size_t)stg->h_blk * (size_t)full_c);
                        DS_ENSURE_TMP(sl_b);
                        for (int t = 0; t < tp; t++) {
                            ds_copy_col_slice(ptr, col_tmp, stg->h_blk, full_c, (int64_t)t * sl_c, sl_c);
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_SH_W2_SC, (uint16_t)l, col_tmp, sl_b)) {
                                free(col_tmp); return PT_MEMORY;
                            }
                        }
                        rep->meta[DS_REP_META_DENSE_MASK_0 + l] += (1 << 27);
                        rep->meta[DS_REP_META_DENSE_CNT_0 + l] += 1;
                    } else if (strcmp(rest, "attn.compressor.wkv.weight") == 0) {
                        DS_NEED_BYTES(d * h * 2u);
                        int ks = ds_kv_source_slot_c(l);
                        if (ks >= 0) memcpy(rep->comp_wkv_bf + (size_t)ks * d * h, ptr, d * h * 2u);
                    } else if (strcmp(rest, "attn.compressor.wgate.weight") == 0) {
                        DS_NEED_BYTES(d * h * 2u);
                        int ks = ds_kv_source_slot_c(l);
                        if (ks >= 0 && ks < 3) memcpy(rep->comp_wgate_bf + (size_t)ks * d * h, ptr, d * h * 2u);
                    } else if (strcmp(rest, "attn.compressor.norm.weight") == 0) {
                        DS_NEED_BYTES(d * 2u);
                        int ks = ds_kv_source_slot_c(l);
                        if (ks >= 0) {
                            ds_bf16_to_f32_vec(ptr, rep->comp_norm_w + (size_t)ks * d, d);
                            rep->meta[DS_REP_META_COMP_NORM_MASK] += (1 << ks);
                        }
                    } else if (strcmp(rest, "attn.indexer.wk.weight") == 0) {
                        DS_NEED_BYTES(idim * d * 2u);
                        int ks = ds_kv_source_slot_c(l);
                        if (ks >= 0) memcpy(rep->idx_wk_bf + (size_t)ks * idim * d, ptr, idim * d * 2u);
                    } else if (strcmp(rest, "attn.indexer.k_norm.weight") == 0) {
                        DS_NEED_BYTES(idim * 2u);
                        int ks = ds_kv_source_slot_c(l);
                        if (ks >= 0) {
                            ds_bf16_to_f32_vec(ptr, rep->idx_knorm_w + (size_t)ks * idim, idim);
                            rep->meta[DS_REP_META_IDX_KNORM_MASK] += (1 << ks);
                        }
                    } else if (strcmp(rest, "attn.indexer.wq_b.weight") == 0) {
                        size_t sl_b = (size_t)stg->iq_loc * ql;
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        int is = ds_idx_source_slot_c(l);
                        if (is >= 0) {
                            for (int t = 0; t < tp; t++) {
                                if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_IDX_WQB_F8, (uint16_t)is, ptr + (size_t)t * sl_b, sl_b)) {
                                    free(col_tmp); return PT_MEMORY;
                                }
                            }
                        }
                    } else if (strcmp(rest, "attn.indexer.wq_b.scale") == 0) {
                        size_t sl_b = (size_t)stg->iq_blk * (size_t)stg->ql_blk;
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        int is = ds_idx_source_slot_c(l);
                        if (is >= 0) {
                            for (int t = 0; t < tp; t++) {
                                if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_IDX_WQB_SC, (uint16_t)is, ptr + (size_t)t * sl_b, sl_b)) {
                                    free(col_tmp); return PT_MEMORY;
                                }
                            }
                            rep->meta[DS_REP_META_IDX_WQB_SC_MASK] += (1 << is);
                        }
                    } else if (strcmp(rest, "attn.indexer.weights_proj.weight") == 0) {
                        size_t sl_b = (size_t)stg->ih_loc * h * 2u;
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        int is = ds_idx_source_slot_c(l);
                        if (is >= 0) {
                            for (int t = 0; t < tp; t++) {
                                if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_IDX_WPROJ_BF, (uint16_t)is, ptr + (size_t)t * sl_b, sl_b)) {
                                    free(col_tmp); return PT_MEMORY;
                                }
                            }
                        }
                    } else if (strncmp(rest, "engram.", 7) == 0) {
                        int es = (l == stg->cfg->engram_layers[0]) ? 0 : ((l == stg->cfg->engram_layers[1]) ? 1 : -1);
                        if (es >= 0) {
                            if (strcmp(rest, "engram.wkv.weight") == 0) {
                                size_t eb = (size_t)stg->ekv_out * (size_t)stg->eflat;
                                DS_NEED_BYTES(eb);
                                memcpy(rep->eng_wkv_f8 + (size_t)es * eb, ptr, eb);
                                rep->meta[DS_REP_META_ENG_WKV0 + es] += 1;
                            } else if (strcmp(rest, "engram.wkv.scale") == 0) {
                                size_t eb = (size_t)stg->ekv_blk * (size_t)stg->ef_blk;
                                DS_NEED_BYTES(eb);
                                memcpy(rep->eng_wkv_sc + (size_t)es * eb, ptr, eb);
                                rep->meta[DS_REP_META_ENG_SC0 + es] += 1;
                            } else if (strcmp(rest, "engram.q_weight") == 0) {
                                size_t ne = (size_t)stg->hc * h;
                                DS_NEED_BYTES(ne * 2u);
                                ds_bf16_to_f32_vec(ptr, rep->eng_q_f32 + (size_t)es * ne, ne);
                                rep->meta[DS_REP_META_ENG_Q0 + es] += 1;
                            } else if (strcmp(rest, "engram.k_weight") == 0) {
                                size_t ne = (size_t)stg->hc * h;
                                DS_NEED_BYTES(ne * 2u);
                                ds_bf16_to_f32_vec(ptr, rep->eng_k_f32 + (size_t)es * ne, ne);
                                rep->meta[DS_REP_META_ENG_K0 + es] += 1;
                            }
                        }
                    } else if (strncmp(rest, "ffn.experts.", 12) == 0) {
                        char *eend = NULL;
                        long e = strtol(rest + 12, &eend, 10);
                        if (eend && *eend == '.' && e >= 0 && e < stg->E) {
                            const char *er = eend + 1;
                            const size_t ms = (size_t)stg->mi_slot;
                            if (stg->ep_ways > 1) {
                                int owner_rep = (int)(e / stg->e_slot);
                                uint32_t loc_e = (uint32_t)(e % stg->e_slot);
                                DsDistRecKind rk = (DsDistRecKind)0;
                                size_t eb = 0;
                                if (strcmp(er, "w1.weight") == 0)      { rk = DS_REC_MOE_W1_P; eb = ms * (h / 2u);  rep->meta[DS_REP_META_EXP_W1_0 + l] += 1; }
                                else if (strcmp(er, "w1.scale") == 0)  { rk = DS_REC_MOE_W1_S; eb = ms * (h / 32u); }
                                else if (strcmp(er, "w3.weight") == 0) { rk = DS_REC_MOE_W3_P; eb = ms * (h / 2u);  rep->meta[DS_REP_META_EXP_W3_0 + l] += 1; }
                                else if (strcmp(er, "w3.scale") == 0)  { rk = DS_REC_MOE_W3_S; eb = ms * (h / 32u); }
                                else if (strcmp(er, "w2.weight") == 0) { rk = DS_REC_MOE_W2_P; eb = h * (ms / 2u);  rep->meta[DS_REP_META_EXP_W2_0 + l] += 1; }
                                else if (strcmp(er, "w2.scale") == 0)  { rk = DS_REC_MOE_W2_S; eb = h * (ms / 32u); }
                                if (rk != 0) {
                                    DS_NEED_BYTES(eb);
                                    if (!ds_emit_slice_to_rep(stg, aux, owner_rep, rk, (uint16_t)l, loc_e, ptr, eb)) {
                                        free(col_tmp); return PT_MEMORY;
                                    }
                                }
                            } else {
                                uint32_t loc_e = (uint32_t)e;
                                if (strcmp(er, "w1.weight") == 0 || strcmp(er, "w3.weight") == 0) {
                                    DsDistRecKind rk = (er[1] == '1') ? DS_REC_MOE_W1_P : DS_REC_MOE_W3_P;
                                    size_t eb = ms * (h / 2u);
                                    DS_NEED_BYTES((size_t)tp * eb);
                                    for (int r = 0; r < stg->num_replicas; r++) {
                                        if (!ds_emit_slice_to_rep(stg, aux, r, rk, (uint16_t)l, loc_e, ptr + (size_t)(r % tp) * eb, eb)) {
                                            free(col_tmp); return PT_MEMORY;
                                        }
                                    }
                                    if (er[1] == '1') rep->meta[DS_REP_META_EXP_W1_0 + l] += 1;
                                    else rep->meta[DS_REP_META_EXP_W3_0 + l] += 1;
                                } else if (strcmp(er, "w1.scale") == 0 || strcmp(er, "w3.scale") == 0) {
                                    DsDistRecKind rk = (er[1] == '1') ? DS_REC_MOE_W1_S : DS_REC_MOE_W3_S;
                                    size_t eb = ms * (h / 32u);
                                    DS_NEED_BYTES((size_t)tp * eb);
                                    for (int r = 0; r < stg->num_replicas; r++) {
                                        if (!ds_emit_slice_to_rep(stg, aux, r, rk, (uint16_t)l, loc_e, ptr + (size_t)(r % tp) * eb, eb)) {
                                            free(col_tmp); return PT_MEMORY;
                                        }
                                    }
                                } else if (strcmp(er, "w2.weight") == 0) {
                                    size_t eb = h * (ms / 2u);
                                    DS_NEED_BYTES(h * (size_t)(stg->cfg->moe_inter / 2));
                                    DS_ENSURE_TMP(eb);
                                    for (int t = 0; t < tp; t++) {
                                        ds_copy_col_slice(ptr, col_tmp, stg->h, stg->cfg->moe_inter / 2,
                                                          (int64_t)t * (stg->mi_slot / 2), stg->mi_slot / 2);
                                        for (int r = t; r < stg->num_replicas; r += tp) {
                                            if (!ds_emit_slice_to_rep(stg, aux, r, DS_REC_MOE_W2_P, (uint16_t)l, loc_e, col_tmp, eb)) {
                                                free(col_tmp); return PT_MEMORY;
                                            }
                                        }
                                    }
                                    rep->meta[DS_REP_META_EXP_W2_0 + l] += 1;
                                } else if (strcmp(er, "w2.scale") == 0) {
                                    size_t eb = h * (ms / 32u);
                                    DS_NEED_BYTES(h * (size_t)(stg->cfg->moe_inter / 32));
                                    DS_ENSURE_TMP(eb);
                                    for (int t = 0; t < tp; t++) {
                                        ds_copy_col_slice(ptr, col_tmp, stg->h, stg->cfg->moe_inter / 32,
                                                          (int64_t)t * (stg->mi_slot / 32), stg->mi_slot / 32);
                                        for (int r = t; r < stg->num_replicas; r += tp) {
                                            if (!ds_emit_slice_to_rep(stg, aux, r, DS_REC_MOE_W2_S, (uint16_t)l, loc_e, col_tmp, eb)) {
                                                free(col_tmp); return PT_MEMORY;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (stg->load_dspark && strncmp(canon, "mtp.", 4) == 0) {
                char *endp = NULL;
                long ml = strtol(canon + 4, &endp, 10);
                if (endp && *endp == '.' && ml >= 0 && ml < stg->DL) {
                    const char *rest = endp + 1;
                    const size_t li = (size_t)ml;
                    const size_t mix_n = (size_t)stg->mix_n, hcd = (size_t)stg->hcd;
                    const size_t DE = (size_t)stg->DE, mr = (size_t)stg->mr;
                    const int tp = stg->tp_ways;

                    if (ml == 0 && strcmp(rest, "main_proj.weight") == 0) {
                        DS_NEED_BYTES(h * (size_t)stg->h3);
                        memcpy(rep->d_main_proj_f8, ptr, h * (size_t)stg->h3);
                        rep->meta[DS_REP_META_DSP_MAIN_PW] += 1;
                    } else if (ml == 0 && strcmp(rest, "main_proj.scale") == 0) {
                        size_t sb = (size_t)stg->h_blk * (size_t)stg->h3_blk;
                        DS_NEED_BYTES(sb);
                        memcpy(rep->d_main_proj_sc, ptr, sb);
                        rep->meta[DS_REP_META_DSP_MAIN_PS] += 1;
                    } else if (ml == 0 && strcmp(rest, "main_norm.weight") == 0) {
                        if (strcmp(dt_str, "F32") == 0) { DS_NEED_BYTES(h * 4u); memcpy(rep->d_main_norm_w, ptr, h * 4u); }
                        else { DS_NEED_BYTES(h * 2u); ds_bf16_to_f32_vec(ptr, rep->d_main_norm_w, h); }
                        rep->meta[DS_REP_META_DSP_MAIN_NORM] += 1;
                    } else if (ml == stg->DL - 1 && strcmp(rest, "norm.weight") == 0) {
                        if (strcmp(dt_str, "F32") == 0) { DS_NEED_BYTES(h * 4u); memcpy(rep->d_mtp_norm_w, ptr, h * 4u); }
                        else { DS_NEED_BYTES(h * 2u); ds_bf16_to_f32_vec(ptr, rep->d_mtp_norm_w, h); }
                        rep->meta[DS_REP_META_DSP_MTP_NORM] += 1;
                    } else if (ml == stg->DL - 1 && strcmp(rest, "confidence_head.proj.weight") == 0) {
                        if (strcmp(dt_str, "F32") == 0) { DS_NEED_BYTES((h + mr) * 4u); memcpy(rep->d_conf_w, ptr, (h + mr) * 4u); }
                        else { DS_NEED_BYTES((h + mr) * 2u); ds_bf16_to_f32_vec(ptr, rep->d_conf_w, h + mr); }
                        rep->meta[DS_REP_META_DSP_CONF] += 1;
                    } else if (ml == stg->DL - 1 && strcmp(rest, "markov_head.embed.weight") == 0) {
                        size_t sl_b = (size_t)stg->vl * mr * 2u;
                        DS_NEED_BYTES((size_t)stg->num_replicas * sl_b);
                        for (int r = 0; r < stg->num_replicas; r++) {
                            if (!ds_emit_slice_to_rep(stg, aux, r, DS_REC_DSP_MKV_EMB, 0, 0, ptr + (size_t)r * sl_b, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        }
                        rep->meta[DS_REP_META_DSP_MKV_EMB] += 1;
                    } else if (ml == stg->DL - 1 && strcmp(rest, "markov_head.head.weight") == 0) {
                        size_t sl_b = (size_t)stg->vl * mr * 2u;
                        DS_NEED_BYTES((size_t)stg->num_replicas * sl_b);
                        for (int r = 0; r < stg->num_replicas; r++) {
                            if (!ds_emit_slice_to_rep(stg, aux, r, DS_REC_DSP_MKV_HEAD, 0, 0, ptr + (size_t)r * sl_b, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        }
                        rep->meta[DS_REP_META_DSP_MKV_HEAD] += 1;
                    } else if (strcmp(rest, "hc_attn_fn") == 0) {
                        DS_NEED_BYTES(mix_n * hcd * 4u); memcpy(rep->d_hc_attn_fn + li * mix_n * hcd, ptr, mix_n * hcd * 4u);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 0); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "hc_attn_scale") == 0) {
                        DS_NEED_BYTES(3u * 4u); memcpy(rep->d_hc_attn_scale + li * 3u, ptr, 3u * 4u);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 1); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "hc_attn_base") == 0) {
                        DS_NEED_BYTES(mix_n * 4u); memcpy(rep->d_hc_attn_base + li * mix_n, ptr, mix_n * 4u);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 2); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "hc_ffn_fn") == 0) {
                        DS_NEED_BYTES(mix_n * hcd * 4u); memcpy(rep->d_hc_ffn_fn + li * mix_n * hcd, ptr, mix_n * hcd * 4u);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 3); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "hc_ffn_scale") == 0) {
                        DS_NEED_BYTES(3u * 4u); memcpy(rep->d_hc_ffn_scale + li * 3u, ptr, 3u * 4u);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 4); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "hc_ffn_base") == 0) {
                        DS_NEED_BYTES(mix_n * 4u); memcpy(rep->d_hc_ffn_base + li * mix_n, ptr, mix_n * 4u);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 5); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn_norm.weight") == 0) {
                        DS_NEED_BYTES(h * 2u); ds_bf16_to_f32_vec(ptr, rep->d_attn_norm_w + li * h, h);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 6); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.wq_a.weight") == 0) {
                        DS_NEED_BYTES(ql * h); memcpy(rep->d_wq_a_f8 + li * ql * h, ptr, ql * h);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 7); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.wq_a.scale") == 0) {
                        size_t sb = (size_t)stg->ql_blk * (size_t)stg->h_blk; DS_NEED_BYTES(sb); memcpy(rep->d_wq_a_sc + li * sb, ptr, sb);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 8); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.q_norm.weight") == 0) {
                        DS_NEED_BYTES(ql * 2u); ds_bf16_to_f32_vec(ptr, rep->d_q_norm_w + li * ql, ql);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 9); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.wq_b.weight") == 0) {
                        size_t sl_b = (size_t)stg->q_dim_loc * ql; DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_WQ_B_F8, (uint16_t)ml, ptr + (size_t)t * sl_b, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 10); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.wq_b.scale") == 0) {
                        size_t sl_b = (size_t)stg->q_blk * (size_t)stg->ql_blk; DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_WQ_B_SC, (uint16_t)ml, ptr + (size_t)t * sl_b, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 11); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.wkv.weight") == 0) {
                        DS_NEED_BYTES(d * h); memcpy(rep->d_wkv_f8 + li * d * h, ptr, d * h);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 12); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.wkv.scale") == 0) {
                        size_t sb = (size_t)stg->d_blk * (size_t)stg->h_blk; DS_NEED_BYTES(sb); memcpy(rep->d_wkv_sc + li * sb, ptr, sb);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 13); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.kv_norm.weight") == 0) {
                        DS_NEED_BYTES(d * 2u); ds_bf16_to_f32_vec(ptr, rep->d_kv_norm_w + li * d, d);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 14); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.attn_sink") == 0) {
                        size_t sl_b = (size_t)stg->qh_loc * 4u; DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_ATTN_SINK, (uint16_t)ml, ptr + (size_t)t * sl_b, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 15); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.wo_a.weight") == 0) {
                        bool is_bf = (strcmp(dt_str, "BF16") == 0);
                        size_t sl_b = (size_t)stg->o_loc * (size_t)stg->g_dim * (is_bf ? 2u : 1u);
                        DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) if (!ds_emit_tp_slice_all(stg, aux, t, is_bf ? DS_REC_DSP_WO_A_BF16 : DS_REC_DSP_WO_A_F8, (uint16_t)ml, ptr + (size_t)t * sl_b, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        rep->meta[DS_REP_META_DSP_WOA_W0 + ml] += 1;
                        if (is_bf) rep->meta[DS_REP_META_DSP_WOA_BF16_0 + ml] += 1;
                    } else if (strcmp(rest, "attn.wo_a.scale") == 0) {
                        size_t s_cols = (size_t)(stg->g_dim / 32), full_sr = (size_t)((tp * stg->o_loc) / 32);
                        DS_NEED_BYTES(full_sr * s_cols);
                        for (int t = 0; t < tp; t++) {
                            size_t r0 = (size_t)t * (size_t)stg->o_loc, sr0 = r0 / 32u, sr1 = (r0 + (size_t)stg->o_loc - 1u) / 32u;
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_WO_A_SC, (uint16_t)ml, ptr + sr0 * s_cols, (sr1 - sr0 + 1u) * s_cols)) { free(col_tmp); return PT_MEMORY; }
                        }
                        rep->meta[DS_REP_META_DSP_WOA_S0 + ml] += 1;
                    } else if (strcmp(rest, "attn.wo_b.weight") == 0) {
                        int64_t full_c = stg->cfg->o_groups * stg->ol; size_t sl_b = h * (size_t)stg->o_loc;
                        DS_NEED_BYTES(h * (size_t)full_c); DS_ENSURE_TMP(sl_b);
                        for (int t = 0; t < tp; t++) {
                            ds_copy_col_slice(ptr, col_tmp, stg->h, full_c, (int64_t)t * stg->o_loc, stg->o_loc);
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_WO_B_F8, (uint16_t)ml, col_tmp, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 17); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "attn.wo_b.scale") == 0) {
                        int64_t full_c = (stg->cfg->o_groups * stg->ol) / 32; size_t sl_b = (size_t)stg->h_blk * (size_t)stg->ol_blk;
                        DS_NEED_BYTES((size_t)stg->h_blk * (size_t)full_c); DS_ENSURE_TMP(sl_b);
                        for (int t = 0; t < tp; t++) {
                            ds_copy_col_slice(ptr, col_tmp, stg->h_blk, full_c, (int64_t)t * stg->ol_blk, stg->ol_blk);
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_WO_B_SC, (uint16_t)ml, col_tmp, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 18); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "ffn_norm.weight") == 0) {
                        DS_NEED_BYTES(h * 2u); ds_bf16_to_f32_vec(ptr, rep->d_ffn_norm_w + li * h, h);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 19); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "ffn.gate.weight") == 0) {
                        DS_NEED_BYTES(DE * h * 2u); memcpy(rep->d_moe_gate_w + li * DE * h, ptr, DE * h * 2u);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 20); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "ffn.gate.bias") == 0) {
                        DS_NEED_BYTES(DE * 4u); memcpy(rep->d_moe_gate_b + li * DE, ptr, DE * 4u);
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 21); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w1.weight") == 0) {
                        size_t sl_b = (size_t)stg->mi_sh * h; DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_SH_W1_F8, (uint16_t)ml, ptr + (size_t)t * sl_b, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 22); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w1.scale") == 0) {
                        size_t sl_b = (size_t)stg->sh_blk * (size_t)stg->h_blk; DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_SH_W1_SC, (uint16_t)ml, ptr + (size_t)t * sl_b, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 23); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w3.weight") == 0) {
                        size_t sl_b = (size_t)stg->mi_sh * h; DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_SH_W3_F8, (uint16_t)ml, ptr + (size_t)t * sl_b, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 24); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w3.scale") == 0) {
                        size_t sl_b = (size_t)stg->sh_blk * (size_t)stg->h_blk; DS_NEED_BYTES((size_t)tp * sl_b);
                        for (int t = 0; t < tp; t++) if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_SH_W3_SC, (uint16_t)ml, ptr + (size_t)t * sl_b, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 25); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w2.weight") == 0) {
                        int64_t full_c = stg->cfg->moe_inter; size_t sl_b = h * (size_t)stg->mi_sh;
                        DS_NEED_BYTES(h * (size_t)full_c); DS_ENSURE_TMP(sl_b);
                        for (int t = 0; t < tp; t++) {
                            ds_copy_col_slice(ptr, col_tmp, stg->h, full_c, (int64_t)t * stg->mi_sh, stg->mi_sh);
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_SH_W2_F8, (uint16_t)ml, col_tmp, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 26); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strcmp(rest, "ffn.shared_experts.w2.scale") == 0) {
                        int64_t full_c = stg->cfg->moe_inter / 32, sl_c = stg->mi_sh / 32; size_t sl_b = (size_t)stg->h_blk * (size_t)sl_c;
                        DS_NEED_BYTES((size_t)stg->h_blk * (size_t)full_c); DS_ENSURE_TMP(sl_b);
                        for (int t = 0; t < tp; t++) {
                            ds_copy_col_slice(ptr, col_tmp, stg->h_blk, full_c, (int64_t)t * sl_c, sl_c);
                            if (!ds_emit_tp_slice_all(stg, aux, t, DS_REC_DSP_SH_W2_SC, (uint16_t)ml, col_tmp, sl_b)) { free(col_tmp); return PT_MEMORY; }
                        }
                        rep->meta[DS_REP_META_DSP_DENSE_MASK0 + ml] += (1 << 27); rep->meta[DS_REP_META_DSP_DENSE_CNT0 + ml] += 1;
                    } else if (strncmp(rest, "ffn.experts.", 12) == 0) {
                        char *eend = NULL;
                        long e = strtol(rest + 12, &eend, 10);
                        if (eend && *eend == '.' && e >= 0 && e < stg->DE) {
                            const char *er = eend + 1;
                            const size_t ms = (size_t)stg->mi_slot;
                            if (stg->ep_ways > 1) {
                                int owner_rep = (int)(e / stg->de_slot);
                                uint32_t loc_e = (uint32_t)(e % stg->de_slot);
                                DsDistRecKind rk = (DsDistRecKind)0;
                                size_t eb = 0;
                                if (strcmp(er, "w1.weight") == 0)      { rk = DS_REC_DSP_MOE_W1_P; eb = ms * (h / 2u);  rep->meta[DS_REP_META_DSP_EXP_W1_0 + ml] += 1; }
                                else if (strcmp(er, "w1.scale") == 0)  { rk = DS_REC_DSP_MOE_W1_S; eb = ms * (h / 32u); }
                                else if (strcmp(er, "w3.weight") == 0) { rk = DS_REC_DSP_MOE_W3_P; eb = ms * (h / 2u);  rep->meta[DS_REP_META_DSP_EXP_W3_0 + ml] += 1; }
                                else if (strcmp(er, "w3.scale") == 0)  { rk = DS_REC_DSP_MOE_W3_S; eb = ms * (h / 32u); }
                                else if (strcmp(er, "w2.weight") == 0) { rk = DS_REC_DSP_MOE_W2_P; eb = h * (ms / 2u);  rep->meta[DS_REP_META_DSP_EXP_W2_0 + ml] += 1; }
                                else if (strcmp(er, "w2.scale") == 0)  { rk = DS_REC_DSP_MOE_W2_S; eb = h * (ms / 32u); }
                                if (rk != 0) {
                                    DS_NEED_BYTES(eb);
                                    if (!ds_emit_slice_to_rep(stg, aux, owner_rep, rk, (uint16_t)ml, loc_e, ptr, eb)) { free(col_tmp); return PT_MEMORY; }
                                }
                            } else {
                                uint32_t loc_e = (uint32_t)e;
                                if (strcmp(er, "w1.weight") == 0 || strcmp(er, "w3.weight") == 0) {
                                    DsDistRecKind rk = (er[1] == '1') ? DS_REC_DSP_MOE_W1_P : DS_REC_DSP_MOE_W3_P;
                                    size_t eb = ms * (h / 2u); DS_NEED_BYTES((size_t)tp * eb);
                                    for (int r = 0; r < stg->num_replicas; r++) if (!ds_emit_slice_to_rep(stg, aux, r, rk, (uint16_t)ml, loc_e, ptr + (size_t)(r % tp) * eb, eb)) { free(col_tmp); return PT_MEMORY; }
                                    if (er[1] == '1') rep->meta[DS_REP_META_DSP_EXP_W1_0 + ml] += 1;
                                    else rep->meta[DS_REP_META_DSP_EXP_W3_0 + ml] += 1;
                                } else if (strcmp(er, "w1.scale") == 0 || strcmp(er, "w3.scale") == 0) {
                                    DsDistRecKind rk = (er[1] == '1') ? DS_REC_DSP_MOE_W1_S : DS_REC_DSP_MOE_W3_S;
                                    size_t eb = ms * (h / 32u); DS_NEED_BYTES((size_t)tp * eb);
                                    for (int r = 0; r < stg->num_replicas; r++) if (!ds_emit_slice_to_rep(stg, aux, r, rk, (uint16_t)ml, loc_e, ptr + (size_t)(r % tp) * eb, eb)) { free(col_tmp); return PT_MEMORY; }
                                } else if (strcmp(er, "w2.weight") == 0) {
                                    size_t eb = h * (ms / 2u); DS_NEED_BYTES(h * (size_t)(stg->cfg->moe_inter / 2)); DS_ENSURE_TMP(eb);
                                    for (int t = 0; t < tp; t++) {
                                        ds_copy_col_slice(ptr, col_tmp, stg->h, stg->cfg->moe_inter / 2, (int64_t)t * (stg->mi_slot / 2), stg->mi_slot / 2);
                                        for (int r = t; r < stg->num_replicas; r += tp) if (!ds_emit_slice_to_rep(stg, aux, r, DS_REC_DSP_MOE_W2_P, (uint16_t)ml, loc_e, col_tmp, eb)) { free(col_tmp); return PT_MEMORY; }
                                    }
                                    rep->meta[DS_REP_META_DSP_EXP_W2_0 + ml] += 1;
                                } else if (strcmp(er, "w2.scale") == 0) {
                                    size_t eb = h * (ms / 32u); DS_NEED_BYTES(h * (size_t)(stg->cfg->moe_inter / 32)); DS_ENSURE_TMP(eb);
                                    for (int t = 0; t < tp; t++) {
                                        ds_copy_col_slice(ptr, col_tmp, stg->h, stg->cfg->moe_inter / 32, (int64_t)t * (stg->mi_slot / 32), stg->mi_slot / 32);
                                        for (int r = t; r < stg->num_replicas; r += tp) if (!ds_emit_slice_to_rep(stg, aux, r, DS_REC_DSP_MOE_W2_S, (uint16_t)ml, loc_e, col_tmp, eb)) { free(col_tmp); return PT_MEMORY; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            #undef DS_NEED_BYTES
            #undef DS_ENSURE_TMP
        }
        scan_ws(&sc);
        if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
        if (sc.p < sc.n && sc.s[sc.p] == '}') break;
        free(col_tmp);
        return PT_ARGUMENT;
    }
    free(col_tmp);
    return PT_OK;
}

typedef struct {
    const PtDeepseekDistCoaxOps *coax_ops;
    size_t n_local;
    int num_replicas;
    size_t bcast_chunk_words;
    size_t elems_per_peer;
    PtExecutable exec_bcast;
    PtExecutable exec_a2a;
    PtReplicatedBuffer is_sender_buf;
    PtBuffer zero_chunk_dev[64];
    int launch_seq;
} DsPjrtIciCtx;

static void ds_pjrt_ici_destroy(DsPjrtIciCtx *c) {
    if (!c) return;
    for (size_t d = 1; d < c->n_local; d++) {
        if (c->zero_chunk_dev[d]) (void)pt_buffer_destroy(c->zero_chunk_dev[d]);
    }
    (void)pt_replicated_destroy(&c->is_sender_buf);
    if (c->exec_bcast) (void)pt_executable_destroy(c->exec_bcast);
    if (c->exec_a2a)   (void)pt_executable_destroy(c->exec_a2a);
    memset(c, 0, sizeof(*c));
}

static PtStatus ds_pjrt_sum_replicated_i32(void *vctx, const int32_t *host_contrib_words,
                                           int32_t *out_summed_words, size_t n_words,
                                           int32_t local_err, int32_t *out_global_err) {
    DsPjrtIciCtx *c = (DsPjrtIciCtx *)vctx;
    if (!c || !c->exec_bcast || !out_global_err) return PT_ARGUMENT;
    const size_t cw = c->bcast_chunk_words;
    int32_t *pad_in = (int32_t *)calloc(cw, sizeof(int32_t));
    int32_t *pad_out = (int32_t *)malloc(cw * sizeof(int32_t));
    if (!pad_in || !pad_out) { free(pad_in); free(pad_out); return PT_MEMORY; }

    const int64_t d_chunk[1] = {(int64_t)cw};
    const int64_t d_err[1] = {1};
    const int64_t non_don[3] = {0, 1, 2};
    size_t total = n_words > 0 ? n_words : 1u;

    for (size_t off = 0; off < total; off += cw) {
        size_t take = (n_words > off) ? ((n_words - off > cw) ? cw : (n_words - off)) : 0u;
        if (take > 0 && host_contrib_words) {
            memcpy(pad_in, host_contrib_words + off, take * sizeof(int32_t));
        }
        if (take < cw) memset(pad_in + take, 0, (cw - take) * sizeof(int32_t));

        PtReplicatedBuffer b_chunk_in, b_err_in, b_chunk_out, b_err_out;
        memset(&b_chunk_in, 0, sizeof(b_chunk_in));
        memset(&b_err_in, 0, sizeof(b_err_in));
        memset(&b_chunk_out, 0, sizeof(b_chunk_out));
        memset(&b_err_out, 0, sizeof(b_err_out));

        PtStatus st = pt_replicated_alloc(c->n_local, &b_chunk_in);
        if (st == PT_OK) st = pt_upload_buffer(0, pad_in, PJRT_Buffer_Type_S32, d_chunk, 1, &b_chunk_in.dev[0]);
        for (size_t d = 1; st == PT_OK && d < c->n_local; d++) {
            b_chunk_in.dev[d] = c->zero_chunk_dev[d];
        }
        if (st == PT_OK) st = pt_upload_replicated(c->n_local, &local_err, PJRT_Buffer_Type_S32, d_err, 1, &b_err_in);
        if (st == PT_OK) st = pt_replicated_alloc(c->n_local, &b_chunk_out);
        if (st == PT_OK) st = pt_replicated_alloc(c->n_local, &b_err_out);

        if (st == PT_OK) {
            PtReplicatedBuffer *args[3] = {&b_chunk_in, &c->is_sender_buf, &b_err_in};
            PtReplicatedBuffer *outs[2] = {&b_chunk_out, &b_err_out};
            double sec = 0.0;
            st = pt_execute_replicated(c->exec_bcast, c->n_local, 3, args, 2, outs,
                                       NULL, 0, non_don, 3, ++c->launch_seq, &sec);
        }
        int32_t gerr = 1;
        if (st == PT_OK) st = pt_download_buffer(b_err_out.dev[0], &gerr, sizeof(int32_t));
        if (st == PT_OK && gerr == 0 && take > 0 && out_summed_words) {
            st = pt_download_buffer(b_chunk_out.dev[0], pad_out, cw * sizeof(int32_t));
            if (st == PT_OK) memcpy(out_summed_words + off, pad_out, take * sizeof(int32_t));
        }

        if (b_chunk_in.dev) {
            if (b_chunk_in.dev[0]) (void)pt_buffer_destroy(b_chunk_in.dev[0]);
            free(b_chunk_in.dev);
        }
        (void)pt_replicated_destroy(&b_err_in);
        (void)pt_replicated_destroy(&b_chunk_out);
        (void)pt_replicated_destroy(&b_err_out);

        if (st != PT_OK) { free(pad_in); free(pad_out); return st; }
        *out_global_err = gerr;
        if (gerr != 0) break;
    }

    free(pad_in);
    free(pad_out);
    return PT_OK;
}

typedef struct {
    int dev_idx;
    bool is_upload;
    const void *src;
    void *dst;
    size_t nbytes;
    const int64_t *dims;
    size_t ndims;
    PtBuffer *io_buf;
    PtStatus status;
} DsPjrtDevXferTask;

static void *ds_pjrt_dev_xfer_worker(void *varg) {
    DsPjrtDevXferTask *t = (DsPjrtDevXferTask *)varg;
    if (t->is_upload) {
        t->status = pt_upload_buffer(t->dev_idx, t->src, PJRT_Buffer_Type_S32,
                                     t->dims, t->ndims, t->io_buf);
    } else {
        t->status = pt_download_buffer(*t->io_buf, t->dst, t->nbytes);
    }
    return NULL;
}

static PtStatus ds_pjrt_all_to_all_i32(void *vctx, const int32_t *const *send_per_local_dev,
                                       int32_t *const *recv_per_local_dev, size_t elems_per_peer,
                                       const int32_t local_ctrl[2], int32_t out_global_ctrl[2]) {
    DsPjrtIciCtx *c = (DsPjrtIciCtx *)vctx;
    if (!c || !c->exec_a2a || elems_per_peer != c->elems_per_peer) return PT_ARGUMENT;

    const int64_t d_pack[2] = {(int64_t)c->num_replicas, (int64_t)elems_per_peer};
    const int64_t d_ctrl[1] = {2};
    const int64_t non_don[2] = {0, 1};

    PtReplicatedBuffer b_pack_in, b_ctrl_in, b_pack_out, b_err_out;
    memset(&b_pack_in, 0, sizeof(b_pack_in));
    memset(&b_ctrl_in, 0, sizeof(b_ctrl_in));
    memset(&b_pack_out, 0, sizeof(b_pack_out));
    memset(&b_err_out, 0, sizeof(b_err_out));

    PtStatus st = pt_replicated_alloc(c->n_local, &b_pack_in);
    if (st == PT_OK) {
        if (c->n_local > 1 && c->n_local <= 16) {
            pthread_t ths[16];
            bool started[16] = {false};
            DsPjrtDevXferTask tasks[16];
            for (size_t d = 0; d < c->n_local; d++) {
                tasks[d] = (DsPjrtDevXferTask){(int)d, true, send_per_local_dev[d], NULL, 0,
                                               d_pack, 2, &b_pack_in.dev[d], PT_OK};
                if (d + 1u == c->n_local) {
                    (void)ds_pjrt_dev_xfer_worker(&tasks[d]);
                } else if (pthread_create(&ths[d], NULL, ds_pjrt_dev_xfer_worker, &tasks[d]) == 0) {
                    started[d] = true;
                } else {
                    (void)ds_pjrt_dev_xfer_worker(&tasks[d]);
                }
            }
            for (size_t d = 0; d < c->n_local; d++) {
                if (started[d]) (void)pthread_join(ths[d], NULL);
                if (st == PT_OK && tasks[d].status != PT_OK) st = tasks[d].status;
            }
        } else {
            for (size_t d = 0; st == PT_OK && d < c->n_local; d++) {
                st = pt_upload_buffer((int)d, send_per_local_dev[d], PJRT_Buffer_Type_S32,
                                      d_pack, 2, &b_pack_in.dev[d]);
            }
        }
    }
    if (st == PT_OK) st = pt_upload_replicated(c->n_local, local_ctrl, PJRT_Buffer_Type_S32, d_ctrl, 1, &b_ctrl_in);
    if (st == PT_OK) st = pt_replicated_alloc(c->n_local, &b_pack_out);
    if (st == PT_OK) st = pt_replicated_alloc(c->n_local, &b_err_out);

    if (st == PT_OK) {
        PtReplicatedBuffer *args[2] = {&b_pack_in, &b_ctrl_in};
        PtReplicatedBuffer *outs[2] = {&b_pack_out, &b_err_out};
        double sec = 0.0;
        st = pt_execute_replicated(c->exec_a2a, c->n_local, 2, args, 2, outs,
                                   NULL, 0, non_don, 2, ++c->launch_seq, &sec);
    }
    if (st == PT_OK) st = pt_download_buffer(b_err_out.dev[0], out_global_ctrl, 2u * sizeof(int32_t));
    if (st == PT_OK && out_global_ctrl[0] == 0) {
        size_t pbytes = (size_t)c->num_replicas * elems_per_peer * sizeof(int32_t);
        if (c->n_local > 1 && c->n_local <= 16) {
            pthread_t ths[16];
            bool started[16] = {false};
            DsPjrtDevXferTask tasks[16];
            for (size_t d = 0; d < c->n_local; d++) {
                tasks[d] = (DsPjrtDevXferTask){(int)d, false, NULL, recv_per_local_dev[d], pbytes,
                                               NULL, 0, &b_pack_out.dev[d], PT_OK};
                if (d + 1u == c->n_local) {
                    (void)ds_pjrt_dev_xfer_worker(&tasks[d]);
                } else if (pthread_create(&ths[d], NULL, ds_pjrt_dev_xfer_worker, &tasks[d]) == 0) {
                    started[d] = true;
                } else {
                    (void)ds_pjrt_dev_xfer_worker(&tasks[d]);
                }
            }
            for (size_t d = 0; d < c->n_local; d++) {
                if (started[d]) (void)pthread_join(ths[d], NULL);
                if (st == PT_OK && tasks[d].status != PT_OK) st = tasks[d].status;
            }
        } else {
            for (size_t d = 0; st == PT_OK && d < c->n_local; d++) {
                st = pt_download_buffer(b_pack_out.dev[d], recv_per_local_dev[d], pbytes);
            }
        }
    }

    (void)pt_replicated_destroy(&b_pack_in);
    (void)pt_replicated_destroy(&b_ctrl_in);
    (void)pt_replicated_destroy(&b_pack_out);
    (void)pt_replicated_destroy(&b_err_out);
    return st;
}

static PtStatus ds_pjrt_ici_init(DsPjrtIciCtx *c, const PtDeepseekDistCoaxOps *coax_ops,
                                 size_t n_local, int num_replicas,
                                 size_t rep_words, size_t elems_per_peer,
                                 char *err, size_t err_cap) {
    memset(c, 0, sizeof(*c));
    if (!coax_ops || !coax_ops->emit_ici_bcast || !coax_ops->emit_ici_all_to_all) {
        ds_loader_err(err, err_cap, "missing coax_ops StableHLO ICI emitters for distributed load");
        return PT_ARGUMENT;
    }
    c->coax_ops = coax_ops;
    c->n_local = n_local;
    c->num_replicas = num_replicas;
    c->elems_per_peer = elems_per_peer;

    size_t cw = 16777216u; /* 64 MiB default broadcast chunk */
    if (rep_words < cw) {
        cw = (rep_words + 1023u) & ~1023u;
        if (cw < 1024u) cw = 1024u;
    }
    c->bcast_chunk_words = cw;

    size_t mcap = 262144u;
    uint8_t *mbuf = (uint8_t *)malloc(mcap);
    if (!mbuf) return PT_MEMORY;

    size_t blen = coax_ops->emit_ici_bcast(mbuf, mcap, num_replicas, (int)cw);
    if (blen == 0) {
        free(mbuf);
        ds_loader_err(err, err_cap, "emit_ici_bcast failed (reps=%d, chunk=%zu)", num_replicas, cw);
        return PT_COMPILE;
    }
    double sec = 0.0;
    PtStatus st = (coax_ops->device_ids && coax_ops->num_device_ids > 0)
        ? pt_compile_mlir_pmap_ordered((const char *)mbuf, blen, num_replicas,
                                       coax_ops->device_ids, coax_ops->num_device_ids, &c->exec_bcast, &sec)
        : pt_compile_mlir_pmap((const char *)mbuf, blen, num_replicas, &c->exec_bcast, &sec);
    if (st != PT_OK) {
        free(mbuf);
        ds_loader_err(err, err_cap, "compile ici_bcast failed: %s", pt_log());
        ds_pjrt_ici_destroy(c);
        return st;
    }

    size_t alen = coax_ops->emit_ici_all_to_all(mbuf, mcap, num_replicas, (int)elems_per_peer);
    if (alen == 0) {
        free(mbuf);
        ds_loader_err(err, err_cap, "emit_ici_all_to_all failed (reps=%d, elems=%zu)", num_replicas, elems_per_peer);
        ds_pjrt_ici_destroy(c);
        return PT_COMPILE;
    }
    st = (coax_ops->device_ids && coax_ops->num_device_ids > 0)
        ? pt_compile_mlir_pmap_ordered((const char *)mbuf, alen, num_replicas,
                                       coax_ops->device_ids, coax_ops->num_device_ids, &c->exec_a2a, &sec)
        : pt_compile_mlir_pmap((const char *)mbuf, alen, num_replicas, &c->exec_a2a, &sec);
    free(mbuf);
    if (st != PT_OK) {
        ds_loader_err(err, err_cap, "compile ici_all_to_all failed: %s", pt_log());
        ds_pjrt_ici_destroy(c);
        return st;
    }

    int32_t sflags[64] = {0};
    const void *sptrs[64];
    sflags[0] = 1;
    for (size_t d = 0; d < n_local; d++) sptrs[d] = &sflags[d];
    st = pt_upload_sharded(n_local, sptrs, PJRT_Buffer_Type_S32, NULL, 0, &c->is_sender_buf);
    if (st != PT_OK) {
        ds_pjrt_ici_destroy(c);
        return st;
    }
    if (n_local > 1) {
        int32_t *z = (int32_t *)calloc(cw, sizeof(int32_t));
        if (!z) { ds_pjrt_ici_destroy(c); return PT_MEMORY; }
        int64_t dc[1] = {(int64_t)cw};
        for (size_t d = 1; st == PT_OK && d < n_local; d++) {
            st = pt_upload_buffer((int)d, z, PJRT_Buffer_Type_S32, dc, 1, &c->zero_chunk_dev[d]);
        }
        free(z);
        if (st != PT_OK) { ds_pjrt_ici_destroy(c); return st; }
    }
    return PT_OK;
}

static PtStatus ds_open_remote_or_local_shard(const char *suri, const char *bearer,
                                              uint64_t expected_size, int io_threads,
                                              PtDeepseekShardMap *out_sh,
                                              char *err, size_t err_cap) {
    if (!pt_gcs_is_remote_uri(suri)) {
        if (!open_shard_fullpath(out_sh, suri, true, err, err_cap)) return PT_ARGUMENT;
        if (expected_size > 0 && (uint64_t)out_sh->file_size != expected_size) {
            ds_loader_err(err, err_cap, "shard size mismatch on %s (%zu vs %llu)",
                          suri, out_sh->file_size, (unsigned long long)expected_size);
            close_shard_mmap(out_sh);
            return PT_ARGUMENT;
        }
        return PT_OK;
    }

    memset(out_sh, 0, sizeof(*out_sh));
    out_sh->fd = -1;
    if (expected_size < 16) {
        ds_loader_err(err, err_cap, "invalid remote shard size %llu for %s",
                      (unsigned long long)expected_size, suri);
        return PT_ARGUMENT;
    }
    uint8_t *raw = (uint8_t *)malloc((size_t)expected_size);
    if (!raw) return PT_MEMORY;
    PtStatus fst = pt_gcs_fetch_range_parallel(suri, bearer, 0, expected_size,
                                               io_threads > 0 ? io_threads : 32,
                                               raw, NULL, err, err_cap);
    if (fst != PT_OK) {
        free(raw);
        return fst;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, raw, 8u);
    if (hlen == 0 || hlen > expected_size - 8ULL || hlen > (128ULL << 20)) {
        ds_loader_err(err, err_cap, "corrupt safetensors header length %llu in %s",
                      (unsigned long long)hlen, suri);
        free(raw);
        return PT_ARGUMENT;
    }
    char *hjson = (char *)malloc((size_t)hlen + 1u);
    if (!hjson) { free(raw); return PT_MEMORY; }
    memcpy(hjson, raw + 8u, (size_t)hlen);
    hjson[hlen] = '\0';

    const char *slash = strrchr(suri, '/');
    const char *base_fn = slash ? (slash + 1) : suri;
    snprintf(out_sh->filename, sizeof(out_sh->filename), "%.*s",
             (int)(sizeof(out_sh->filename) - 1u), base_fn);
    snprintf(out_sh->full_path, sizeof(out_sh->full_path), "%.*s",
             (int)(sizeof(out_sh->full_path) - 1u), suri);
    out_sh->fd = -2;
    out_sh->file_size = (size_t)expected_size;
    out_sh->header_len = (size_t)hlen;
    out_sh->header_json = hjson;
    out_sh->mmap_base = raw;
    out_sh->data_base = raw + 8u + (size_t)hlen;
    out_sh->data_size = (size_t)(expected_size - 8ULL - hlen);
    return PT_OK;
}

typedef struct {
    const char *base_dir;
    const char *bearer;
    const char (*shard_files)[256];
    const bool *has_bb_needed;
    const int *eng_proj_slot;
    bool skip_eng_proj_shards;
    size_t s_cnt;
    uint64_t *raw_sizes;
    pthread_mutex_t mu;
    size_t next_si;
    int32_t failed;
    char *err_buf;
    size_t err_cap;
} DsStatBatchCtx;

static void *ds_stat_batch_worker(void *varg) {
    DsStatBatchCtx *ctx = (DsStatBatchCtx *)varg;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        if (ctx->failed || ctx->next_si >= ctx->s_cnt) {
            pthread_mutex_unlock(&ctx->mu);
            break;
        }
        size_t si = ctx->next_si++;
        pthread_mutex_unlock(&ctx->mu);

        bool needed = ctx->has_bb_needed[si] || (!ctx->skip_eng_proj_shards && ctx->eng_proj_slot[si] >= 0);
        if (!needed) {
            ctx->raw_sizes[si] = 1ULL;
            continue;
        }
        char suri[1280];
        snprintf(suri, sizeof(suri), "%s/%s", ctx->base_dir, ctx->shard_files[si]);
        char lerr[256] = {0};
        if (ds_stat_size_any(suri, ctx->bearer, &ctx->raw_sizes[si], lerr, sizeof(lerr)) != PT_OK) {
            pthread_mutex_lock(&ctx->mu);
            if (!ctx->failed) {
                ctx->failed = 1;
                if (ctx->err_buf && ctx->err_cap > 0) {
                    snprintf(ctx->err_buf, ctx->err_cap, "%.*s", (int)(ctx->err_cap - 1u), lerr);
                }
            }
            pthread_mutex_unlock(&ctx->mu);
            break;
        }
    }
    return NULL;
}

static int32_t ds_stat_shards_parallel(const char *base_dir, const char *bearer,
                                       const char (*shard_files)[256], const bool *has_bb_needed,
                                       const int *eng_proj_slot, bool skip_eng_proj_shards,
                                       size_t s_cnt, int n_thr, uint64_t *raw_sizes,
                                       char *err_buf, size_t err_cap) {
    DsStatBatchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.base_dir = base_dir;
    ctx.bearer = bearer;
    ctx.shard_files = shard_files;
    ctx.has_bb_needed = has_bb_needed;
    ctx.eng_proj_slot = eng_proj_slot;
    ctx.skip_eng_proj_shards = skip_eng_proj_shards;
    ctx.s_cnt = s_cnt;
    ctx.raw_sizes = raw_sizes;
    ctx.err_buf = err_buf;
    ctx.err_cap = err_cap;
    pthread_mutex_init(&ctx.mu, NULL);

    int eff_thr = n_thr > 16 ? 16 : (n_thr < 1 ? 1 : n_thr);
    if ((size_t)eff_thr > s_cnt) eff_thr = (int)s_cnt;
    pthread_t ths[16];
    bool started[16] = {false};
    for (int t = 0; t + 1 < eff_thr; t++) {
        if (pthread_create(&ths[t], NULL, ds_stat_batch_worker, &ctx) == 0) {
            started[t] = true;
        }
    }
    (void)ds_stat_batch_worker(&ctx);
    for (int t = 0; t + 1 < eff_thr; t++) {
        if (started[t]) (void)pthread_join(ths[t], NULL);
    }
    pthread_mutex_destroy(&ctx.mu);
    return ctx.failed;
}

typedef struct {
    char suri[1280];
    const char *bearer;
    uint64_t expected_size;
    int io_threads;
    bool is_eng_proj_only;
    int64_t engram_layer_id;
    PtDeepseekShardMap sh;
    bool sh_opened;
    PtStatus status;
    char err[256];
} DsOwnedShardFetchTask;

static void *ds_owned_shard_fetch_worker(void *varg) {
    DsOwnedShardFetchTask *t = (DsOwnedShardFetchTask *)varg;
    t->err[0] = '\0';
    t->sh_opened = false;
    if (t->is_eng_proj_only) {
        PtDeepseekShardMap hdr_sh;
        t->status = ds_read_shard_header_only(t->suri, t->bearer, t->io_threads,
                                              &hdr_sh, t->err, sizeof(t->err));
        if (t->status != PT_OK) return NULL;
        t->status = ds_extract_engram_proj_from_hdr(t->suri, t->bearer, &hdr_sh,
                                                    t->engram_layer_id, t->io_threads,
                                                    &t->sh, t->err, sizeof(t->err));
        close_shard_mmap(&hdr_sh);
        if (t->status == PT_OK) t->sh_opened = true;
    } else {
        t->status = ds_open_remote_or_local_shard(t->suri, t->bearer, t->expected_size,
                                                  t->io_threads, &t->sh, t->err, sizeof(t->err));
        if (t->status == PT_OK) t->sh_opened = true;
    }
    return NULL;
}

static PtStatus ds_stream_load_distributed(const char *model_dir,
                                           const PtDeepseekLoaderConfig *cfg,
                                           const PtDeepseekTpuLoadOptions *opts,
                                           DsStreamStage *stg,
                                           PtDeepseekTpuWeights *out_w,
                                           struct timespec t0,
                                           char *err_buf, size_t err_cap) {
    const int eff_nodes = (opts->num_nodes > 1) ? opts->num_nodes : 1;
    const int eff_node  = opts->node_id;
    const int io_thr    = opts->io_threads > 0 ? opts->io_threads : 48;
    const size_t pkt_w  = opts->ici_pkt_words > 0 ? opts->ici_pkt_words : 8388608u; /* 32 MiB/peer */

    if (eff_node < 0 || eff_node >= eff_nodes || !opts->coax_ops || !opts->coax_ops->plan_shards) {
        ds_loader_err(err_buf, err_cap, "invalid node_id=%d/%d or NULL coax_ops->plan_shards", eff_node, eff_nodes);
        return PT_ARGUMENT;
    }

    char base_dir[1024];
    snprintf(base_dir, sizeof(base_dir), "%s", model_dir);
    size_t blen = strlen(base_dir);
    while (blen > 1 && base_dir[blen - 1] == '/') base_dir[--blen] = '\0';

    char auto_tok[2048] = {0};
    const char *bearer = opts->bearer_token;
    if ((!bearer || !bearer[0]) && strncmp(base_dir, "gs://", 5) == 0) {
        PtStatus tst = pt_gcs_fetch_access_token(auto_tok, sizeof(auto_tok), err_buf, err_cap);
        if (tst != PT_OK) return tst;
        bearer = auto_tok;
    }

    /* 1. Fetch or read model.safetensors.index.json */
    char idx_uri[1152];
    snprintf(idx_uri, sizeof(idx_uri), "%s/model.safetensors.index.json", base_dir);
    char *idx_json = NULL;
    size_t idx_sz = 0;
    if (pt_gcs_is_remote_uri(idx_uri)) {
        uint8_t *ibuf = NULL;
        PtStatus ist = pt_gcs_fetch_object_alloc(idx_uri, bearer, 4, &ibuf, &idx_sz, err_buf, err_cap);
        if (ist != PT_OK) return ist;
        idx_json = (char *)realloc(ibuf, idx_sz + 1u);
        if (!idx_json) { free(ibuf); return PT_MEMORY; }
        idx_json[idx_sz] = '\0';
    } else {
        FILE *fp = fopen(idx_uri, "rb");
        if (!fp) {
            ds_loader_err(err_buf, err_cap, "fopen(%s) failed: %s", idx_uri, strerror(errno));
            return PT_ARGUMENT;
        }
        if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return PT_ARGUMENT; }
        long fsz = ftell(fp);
        if (fsz <= 0 || fsz > 64L * 1024L * 1024L || fseek(fp, 0, SEEK_SET) != 0) {
            fclose(fp); return PT_ARGUMENT;
        }
        idx_sz = (size_t)fsz;
        idx_json = (char *)malloc(idx_sz + 1u);
        if (!idx_json || fread(idx_json, 1, idx_sz, fp) != idx_sz) {
            free(idx_json); fclose(fp); return PT_ARGUMENT;
        }
        fclose(fp);
        idx_json[idx_sz] = '\0';
    }

    char (*shard_files)[256] = (char (*)[256])calloc(128, sizeof(*shard_files));
    bool *has_bb_needed = (bool *)calloc(128, sizeof(bool));
    int  *eng_proj_slot = (int *)malloc(128 * sizeof(int));
    if (!shard_files || !has_bb_needed || !eng_proj_slot) {
        free(idx_json); free(shard_files); free(has_bb_needed); free(eng_proj_slot);
        return PT_MEMORY;
    }
    for (int i = 0; i < 128; i++) eng_proj_slot[i] = -1;

    size_t s_cnt = 0;
    bool parse_ok = true;
    DsScan sc = {idx_json, idx_sz, 0};
    scan_ws(&sc);
    if (sc.p >= sc.n || sc.s[sc.p] != '{') parse_ok = false;
    else {
        sc.p++;
        while (sc.p < sc.n) {
            scan_ws(&sc);
            if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
            char tk[64];
            if (!scan_str(&sc, tk, sizeof(tk))) { parse_ok = false; break; }
            scan_ws(&sc);
            if (sc.p >= sc.n || sc.s[sc.p] != ':') { parse_ok = false; break; }
            sc.p++;
            scan_ws(&sc);
            if (strcmp(tk, "weight_map") == 0) {
                if (sc.p >= sc.n || sc.s[sc.p] != '{') { parse_ok = false; break; }
                sc.p++;
                scan_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == '}') sc.p++;
                else {
                    while (sc.p < sc.n) {
                        char tname[192], sfile[256];
                        if (!scan_str(&sc, tname, sizeof(tname))) { parse_ok = false; break; }
                        scan_ws(&sc);
                        if (sc.p >= sc.n || sc.s[sc.p] != ':') { parse_ok = false; break; }
                        sc.p++;
                        if (!scan_str(&sc, sfile, sizeof(sfile))) { parse_ok = false; break; }
                        const char *canon = strip_model_prefix(tname);
                        int si = -1;
                        for (size_t k = 0; k < s_cnt; k++) {
                            if (strcmp(shard_files[k], sfile) == 0) { si = (int)k; break; }
                        }
                        if (si < 0) {
                            if (s_cnt >= 128) { parse_ok = false; break; }
                            snprintf(shard_files[s_cnt], sizeof(shard_files[s_cnt]), "%s", sfile);
                            si = (int)s_cnt++;
                        }
                        if (ds_tensor_needed_from_index(canon, stg->L, stg->DL, false, stg->load_dspark)) {
                            bool is_eng = false;
                            if (strncmp(canon, "layers.", 7) == 0) {
                                char *ep = NULL;
                                long lid = strtol(canon + 7, &ep, 10);
                                if (ep && strncmp(ep, ".engram.", 8) == 0) {
                                    is_eng = true;
                                    if (lid == cfg->engram_layers[0]) eng_proj_slot[si] = 0;
                                    else if (lid == cfg->engram_layers[1]) eng_proj_slot[si] = 1;
                                }
                            }
                            if (!is_eng) has_bb_needed[si] = true;
                        }
                        scan_ws(&sc);
                        if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                        if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                        parse_ok = false; break;
                    }
                }
            } else {
                if (!scan_skip_value(&sc, 0)) { parse_ok = false; break; }
            }
            scan_ws(&sc);
            if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
            if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
            parse_ok = false; break;
        }
    }
    free(idx_json);
    if (!parse_ok || s_cnt == 0) {
        free(shard_files); free(has_bb_needed); free(eng_proj_slot);
        ds_loader_err(err_buf, err_cap, "malformed index.json in %s", base_dir);
        return PT_ARGUMENT;
    }

    /* Sort shard table lexicographically so all hosts agree on indices 0..s_cnt-1. */
    for (size_t i = 1; i < s_cnt; i++) {
        char tf[256];
        memcpy(tf, shard_files[i], sizeof(tf));
        bool tb = has_bb_needed[i];
        int  te = eng_proj_slot[i];
        size_t j = i;
        while (j > 0 && strcmp(shard_files[j - 1], tf) > 0) {
            memcpy(shard_files[j], shard_files[j - 1], sizeof(tf));
            has_bb_needed[j] = has_bb_needed[j - 1];
            eng_proj_slot[j] = eng_proj_slot[j - 1];
            j--;
        }
        memcpy(shard_files[j], tf, sizeof(tf));
        has_bb_needed[j] = tb;
        eng_proj_slot[j] = te;
    }

    /* 2. Query shard byte sizes (Node 0 stats & broadcasts on multi-host remote PJRT). */
    uint64_t raw_sizes[128] = {0};
    int32_t local_err = 0;
    const bool skip_eng_proj_shards =
        opts->has_preloaded_eng_proj ||
        (opts->eng_proj_shard_path && opts->eng_proj_shard_path[0]);

    if (pt_gcs_is_remote_uri(base_dir) && eff_nodes > 1 && opts->ici_ops == NULL) {
        if (eff_node == 0) {
            local_err = ds_stat_shards_parallel(
                base_dir, bearer, (const char (*)[256])shard_files, has_bb_needed,
                eng_proj_slot, skip_eng_proj_shards, s_cnt, 16, raw_sizes, err_buf, err_cap);
            uint64_t pkt[129] = {0};
            pkt[0] = (local_err == 0) ? 0ULL : 1ULL;
            for (size_t si = 0; si < s_cnt; si++) pkt[1 + si] = raw_sizes[si];
            (void)pt_coord_put("ds41_ir2_shard_sizes", pkt, (1u + s_cnt) * sizeof(uint64_t));
        } else {
            void *val = NULL;
            size_t vlen = 0;
            if (pt_coord_get("ds41_ir2_shard_sizes", 600000, &val, &vlen) != PT_OK ||
                !val || vlen != (1u + s_cnt) * sizeof(uint64_t)) {
                free(val);
                local_err = 1;
            } else {
                const uint64_t *pkt = (const uint64_t *)val;
                if (pkt[0] != 0ULL) local_err = 1;
                for (size_t si = 0; si < s_cnt; si++) raw_sizes[si] = pkt[1 + si];
                free(val);
            }
        }
    } else if (pt_gcs_is_remote_uri(base_dir)) {
        local_err = ds_stat_shards_parallel(
            base_dir, bearer, (const char (*)[256])shard_files, has_bb_needed,
            eng_proj_slot, skip_eng_proj_shards, s_cnt, io_thr < 8 ? io_thr : 8,
            raw_sizes, err_buf, err_cap);
    } else {
        for (size_t si = 0; si < s_cnt; si++) {
            bool needed = has_bb_needed[si] || (!skip_eng_proj_shards && eng_proj_slot[si] >= 0);
            if (!needed) { raw_sizes[si] = 1ULL; continue; }
            char suri[1280];
            snprintf(suri, sizeof(suri), "%s/%s", base_dir, shard_files[si]);
            if (ds_stat_size_any(suri, bearer, &raw_sizes[si], err_buf, err_cap) != PT_OK) {
                local_err = 1;
                break;
            }
        }
    }

    int64_t plan_bytes[128] = {0};
    uint8_t plan_roles[128] = {0};
    int64_t shard_owners[128];
    int64_t host_planned_bytes[64] = {0};
    for (size_t i = 0; i < 128; i++) shard_owners[i] = -1;

    if (local_err == 0) {
        for (size_t si = 0; si < s_cnt; si++) {
            if (has_bb_needed[si]) {
                plan_roles[si] = 1u; /* SpShardRole.backbone */
                plan_bytes[si] = (int64_t)raw_sizes[si];
            } else if (!skip_eng_proj_shards && eng_proj_slot[si] >= 0) {
                plan_roles[si] = 1u; /* Range-fetch ~150 MiB Engram proj tensors */
                uint64_t est = 160ULL * 1024ULL * 1024ULL;
                plan_bytes[si] = (int64_t)((raw_sizes[si] < est) ? raw_sizes[si] : est);
            } else {
                plan_roles[si] = 0u; /* SpShardRole.skip */
                plan_bytes[si] = (raw_sizes[si] > 0) ? (int64_t)raw_sizes[si] : 1;
            }
        }
        int64_t zero_seed[64] = {0};
        const int64_t *seed_ptr = opts->seed_host_bytes ? opts->seed_host_bytes : zero_seed;
        PtStatus pst = opts->coax_ops->plan_shards(
            eff_nodes, (int)stg->n_local, stg->tp_ways, stg->ep_ways,
            plan_bytes, plan_roles, seed_ptr, s_cnt,
            shard_owners, host_planned_bytes);
        if (pst != PT_OK) {
            ds_loader_err(err_buf, err_cap, "sp_plan_shards failed (%d)", (int)pst);
            local_err = 1;
        }
    }

    /* 3. Allocate replicated slab + sharded stream buffers + ICI runtime */
    DsRepSlab rep_in, rep_out;
    memset(&rep_in, 0, sizeof(rep_in));
    memset(&rep_out, 0, sizeof(rep_out));
    DsDistAux aux;
    memset(&aux, 0, sizeof(aux));
    if (!ds_rep_slab_init(&rep_in, stg, true) ||
        !ds_rep_slab_init(&rep_out, stg, true) ||
        !ds_dist_aux_init(&aux, stg, pkt_w)) {
        free(rep_in.words); free(rep_out.words);
        ds_dist_aux_free(&aux, stg->n_local, stg->n_utp, stg->num_replicas);
        free(shard_files); free(has_bb_needed); free(eng_proj_slot);
        return PT_MEMORY;
    }

    DsPjrtIciCtx pjrt_ici;
    memset(&pjrt_ici, 0, sizeof(pjrt_ici));
    PtDeepseekIciOps default_ici;
    const PtDeepseekIciOps *ici = opts->ici_ops;
    if (!ici) {
        PtStatus ist = ds_pjrt_ici_init(&pjrt_ici, opts->coax_ops, stg->n_local,
                                        stg->num_replicas, rep_in.n_words, pkt_w,
                                        err_buf, err_cap);
        if (ist != PT_OK) {
            free(rep_in.words); free(rep_out.words);
            ds_dist_aux_free(&aux, stg->n_local, stg->n_utp, stg->num_replicas);
            free(shard_files); free(has_bb_needed); free(eng_proj_slot);
            return ist;
        }
        default_ici.ctx = &pjrt_ici;
        default_ici.sum_replicated_i32 = ds_pjrt_sum_replicated_i32;
        default_ici.all_to_all_i32 = ds_pjrt_all_to_all_i32;
        ici = &default_ici;
    }

    /* 4. Stream ONLY shards owned by `eff_node`! */
    size_t owned_cnt = 0;
    uint64_t owned_bytes = 0;
    size_t owned_si[128];
    size_t n_owned = 0;
    if (local_err == 0) {
        for (size_t si = 0; si < s_cnt; si++) {
            if (shard_owners[si] == (int64_t)eff_node) owned_si[n_owned++] = si;
        }
    }

    if (local_err == 0 && pt_gcs_is_remote_uri(base_dir) && n_owned > 1 && n_owned <= 8) {
        DsOwnedShardFetchTask *ftasks = (DsOwnedShardFetchTask *)calloc(n_owned, sizeof(*ftasks));
        if (!ftasks) {
            local_err = 1;
        } else {
            int per_thr = io_thr / (int)n_owned;
            if (per_thr < 1) per_thr = 1;
            pthread_t fths[8];
            bool fstarted[8] = {false};
            for (size_t k = 0; k < n_owned; k++) {
                size_t si = owned_si[k];
                snprintf(ftasks[k].suri, sizeof(ftasks[k].suri), "%s/%s", base_dir, shard_files[si]);
                ftasks[k].bearer = bearer;
                ftasks[k].expected_size = raw_sizes[si];
                ftasks[k].io_threads = per_thr;
                ftasks[k].is_eng_proj_only = (!has_bb_needed[si] && eng_proj_slot[si] >= 0);
                ftasks[k].engram_layer_id = (eng_proj_slot[si] >= 0) ? cfg->engram_layers[eng_proj_slot[si]] : -1;
                ftasks[k].status = PT_OK;
                if (k + 1u == n_owned) {
                    (void)ds_owned_shard_fetch_worker(&ftasks[k]);
                } else if (pthread_create(&fths[k], NULL, ds_owned_shard_fetch_worker, &ftasks[k]) == 0) {
                    fstarted[k] = true;
                } else {
                    (void)ds_owned_shard_fetch_worker(&ftasks[k]);
                }
            }
            for (size_t k = 0; k < n_owned; k++) {
                if (fstarted[k]) (void)pthread_join(fths[k], NULL);
            }
            for (size_t k = 0; k < n_owned; k++) {
                if (local_err == 0 && ftasks[k].status != PT_OK) {
                    local_err = 1;
                    if (err_buf && err_cap > 0 && err_buf[0] == '\0') {
                        snprintf(err_buf, err_cap, "%.*s", (int)(err_cap - 1u), ftasks[k].err);
                    }
                }
                if (ftasks[k].sh_opened) {
                    if (local_err == 0) {
                        owned_bytes += ftasks[k].sh.file_size;
                        if (ds_process_dist_shard(&ftasks[k].sh, stg, &rep_in, &aux, err_buf, err_cap) != PT_OK) {
                            local_err = 1;
                        } else {
                            owned_cnt++;
                        }
                    }
                    if (ftasks[k].is_eng_proj_only) {
                        close_shard_mmap(&ftasks[k].sh);
                    } else {
                        close_shard_stream(&ftasks[k].sh, true);
                    }
                    ftasks[k].sh_opened = false;
                }
            }
            free(ftasks);
        }
    } else {
        for (size_t k = 0; local_err == 0 && k < n_owned; k++) {
            size_t si = owned_si[k];
            char suri[1280];
            snprintf(suri, sizeof(suri), "%s/%s", base_dir, shard_files[si]);
            if (!has_bb_needed[si] && eng_proj_slot[si] >= 0) {
                PtDeepseekShardMap hdr_sh, proj_sh;
                if (ds_read_shard_header_only(suri, bearer, io_thr, &hdr_sh, err_buf, err_cap) != PT_OK) {
                    local_err = 1; break;
                }
                PtStatus est = ds_extract_engram_proj_from_hdr(
                    suri, bearer, &hdr_sh, cfg->engram_layers[eng_proj_slot[si]],
                    io_thr, &proj_sh, err_buf, err_cap);
                close_shard_mmap(&hdr_sh);
                if (est != PT_OK) { local_err = 1; break; }
                owned_bytes += proj_sh.file_size;
                est = ds_process_dist_shard(&proj_sh, stg, &rep_in, &aux, err_buf, err_cap);
                close_shard_mmap(&proj_sh);
                if (est != PT_OK) { local_err = 1; break; }
            } else {
                PtDeepseekShardMap sh;
                if (ds_open_remote_or_local_shard(suri, bearer, raw_sizes[si], io_thr, &sh, err_buf, err_cap) != PT_OK) {
                    local_err = 1; break;
                }
                owned_bytes += sh.file_size;
                PtStatus pst = ds_process_dist_shard(&sh, stg, &rep_in, &aux, err_buf, err_cap);
                close_shard_stream(&sh, true);
                if (pst != PT_OK) { local_err = 1; break; }
            }
            owned_cnt++;
        }
    }

    /* Also stage any preloaded compact Engram projection shard owned by this node. */
    for (int s = 0; local_err == 0 && s < 2; s++) {
        if (opts->preloaded_eng_proj[s]) {
            if (ds_process_dist_shard(opts->preloaded_eng_proj[s], stg, &rep_in, &aux, err_buf, err_cap) != PT_OK) {
                local_err = 1;
            }
        }
    }
    if (local_err == 0 && opts->eng_proj_shard_path && opts->eng_proj_shard_path[0] && eff_node == 0) {
        uint64_t esz = 0;
        if (ds_stat_size_any(opts->eng_proj_shard_path, bearer, &esz, err_buf, err_cap) != PT_OK) {
            local_err = 1;
        } else {
            PtDeepseekShardMap esh;
            if (ds_open_remote_or_local_shard(opts->eng_proj_shard_path, bearer, esz, io_thr, &esh, err_buf, err_cap) != PT_OK) {
                local_err = 1;
            } else {
                if (ds_process_dist_shard(&esh, stg, &rep_in, &aux, err_buf, err_cap) != PT_OK) local_err = 1;
                close_shard_stream(&esh, false);
            }
        }
    }

    free(shard_files);
    free(has_bb_needed);
    free(eng_proj_slot);

    struct timespec t_dl;
    clock_gettime(CLOCK_MONOTONIC, &t_dl);
    if (s_cnt >= 8 && (eff_node == 0 || eff_node == eff_nodes - 1)) {
        fprintf(stderr, "[tpu-deepseek-loader] node %d/%d fetched %zu disjoint shards (%.2f GiB) in %.2fs\n",
                eff_node, eff_nodes, owned_cnt,
                (double)owned_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)(t_dl.tv_sec - t0.tv_sec) + (double)(t_dl.tv_nsec - t0.tv_nsec) * 1e-9);
        fflush(stderr);
    }

    /* 5. ICI Collective Phase 1: Replicated Slab Sum + Atomic Error All-Reduce */
    int32_t global_err = 0;
    PtStatus cst = ici->sum_replicated_i32(ici->ctx, rep_in.words, rep_out.words,
                                           rep_in.n_words, local_err, &global_err);
    free(rep_in.words);
    rep_in.words = NULL;

    if (cst != PT_OK || global_err != 0) {
        if (err_buf && err_cap > 0 && err_buf[0] == '\0') {
            ds_loader_err(err_buf, err_cap, "distributed shard load aborted (global_err=%d, cst=%d)",
                          (int)global_err, (int)cst);
        }
        free(rep_out.words);
        ds_dist_aux_free(&aux, stg->n_local, stg->n_utp, stg->num_replicas);
        ds_pjrt_ici_destroy(&pjrt_ici);
        return (cst != PT_OK) ? cst : PT_ARGUMENT;
    }

    /* Validate global tensor completeness across all hosts before all_to_all! */
    if (rep_out.meta[DS_REP_META_EMBED_CNT] != 1 ||
        rep_out.meta[DS_REP_META_NORM_CNT] != 1 ||
        rep_out.meta[DS_REP_META_HEAD_CNT] != 1) {
        ds_loader_err(err_buf, err_cap, "global embed/norm/head count invalid (%d/%d/%d)",
                      (int)rep_out.meta[DS_REP_META_EMBED_CNT],
                      (int)rep_out.meta[DS_REP_META_NORM_CNT],
                      (int)rep_out.meta[DS_REP_META_HEAD_CNT]);
        local_err = 2;
    }
    for (int64_t l = 0; local_err == 0 && l < stg->L; l++) {
        int32_t woa_w = rep_out.meta[DS_REP_META_WOA_W_0 + l];
        int32_t woa_s = rep_out.meta[DS_REP_META_WOA_S_0 + l];
        int32_t woa_bf = rep_out.meta[DS_REP_META_WOA_BF16_0 + l];
        bool woa_ok = (woa_w == 1) && ((woa_bf == 1 && woa_s == 0) || (woa_bf == 0 && woa_s == 1));
        uint32_t dmask = (uint32_t)rep_out.meta[DS_REP_META_DENSE_MASK_0 + l] | (woa_ok ? (1u << 16) : 0u);
        if (!woa_ok || rep_out.meta[DS_REP_META_DENSE_CNT_0 + l] != 27 || dmask != 0x0FFFFFFFu) {
            ds_loader_err(err_buf, err_cap, "incomplete global dense tensors on layer %lld (mask=0x%08x, cnt=%d)",
                          (long long)l, dmask, (int)rep_out.meta[DS_REP_META_DENSE_CNT_0 + l]);
            local_err = 2;
        } else if (rep_out.meta[DS_REP_META_EXP_W1_0 + l] != (int32_t)stg->E ||
                   rep_out.meta[DS_REP_META_EXP_W2_0 + l] != (int32_t)stg->E ||
                   rep_out.meta[DS_REP_META_EXP_W3_0 + l] != (int32_t)stg->E) {
            ds_loader_err(err_buf, err_cap, "incomplete global routed experts on layer %lld", (long long)l);
            local_err = 2;
        }
    }
    if (local_err == 0 && stg->load_dspark) {
        if (rep_out.meta[DS_REP_META_DSP_MAIN_PW] != 1 || rep_out.meta[DS_REP_META_DSP_MAIN_PS] != 1 ||
            rep_out.meta[DS_REP_META_DSP_MAIN_NORM] != 1 || rep_out.meta[DS_REP_META_DSP_MTP_NORM] != 1 ||
            rep_out.meta[DS_REP_META_DSP_CONF] != 1 || rep_out.meta[DS_REP_META_DSP_MKV_EMB] != 1 ||
            rep_out.meta[DS_REP_META_DSP_MKV_HEAD] != 1) {
            ds_loader_err(err_buf, err_cap, "incomplete global DSpark MTP head tensors (%d/%d/%d/%d/%d/%d/%d)",
                          (int)rep_out.meta[DS_REP_META_DSP_MAIN_PW], (int)rep_out.meta[DS_REP_META_DSP_MAIN_PS],
                          (int)rep_out.meta[DS_REP_META_DSP_MAIN_NORM], (int)rep_out.meta[DS_REP_META_DSP_MTP_NORM],
                          (int)rep_out.meta[DS_REP_META_DSP_CONF], (int)rep_out.meta[DS_REP_META_DSP_MKV_EMB],
                          (int)rep_out.meta[DS_REP_META_DSP_MKV_HEAD]);
            local_err = 2;
        }
        for (int64_t ml = 0; local_err == 0 && ml < stg->DL; ml++) {
            int32_t woa_w = rep_out.meta[DS_REP_META_DSP_WOA_W0 + ml];
            int32_t woa_s = rep_out.meta[DS_REP_META_DSP_WOA_S0 + ml];
            int32_t woa_bf = rep_out.meta[DS_REP_META_DSP_WOA_BF16_0 + ml];
            bool woa_ok = (woa_w == 1) && ((woa_bf == 1 && woa_s == 0) || (woa_bf == 0 && woa_s == 1));
            uint32_t dmask = (uint32_t)rep_out.meta[DS_REP_META_DSP_DENSE_MASK0 + ml] | (woa_ok ? (1u << 16) : 0u);
            if (!woa_ok || rep_out.meta[DS_REP_META_DSP_DENSE_CNT0 + ml] != 27 || dmask != 0x0FFFFFFFu) {
                ds_loader_err(err_buf, err_cap, "incomplete global DSpark dense tensors on mtp.%lld (mask=0x%08x, cnt=%d)",
                              (long long)ml, dmask, (int)rep_out.meta[DS_REP_META_DSP_DENSE_CNT0 + ml]);
                local_err = 2;
            } else if (rep_out.meta[DS_REP_META_DSP_EXP_W1_0 + ml] != (int32_t)stg->DE ||
                       rep_out.meta[DS_REP_META_DSP_EXP_W2_0 + ml] != (int32_t)stg->DE ||
                       rep_out.meta[DS_REP_META_DSP_EXP_W3_0 + ml] != (int32_t)stg->DE) {
                ds_loader_err(err_buf, err_cap, "incomplete global DSpark experts on mtp.%lld", (long long)ml);
                local_err = 2;
            }
        }
    }
    for (int es = 0; local_err == 0 && es < 2; es++) {
        if (cfg->engram_layers[es] >= 0 && cfg->engram_layers[es] < stg->L) {
            if (rep_out.meta[DS_REP_META_ENG_WKV0 + es] != 1 ||
                rep_out.meta[DS_REP_META_ENG_SC0 + es] != 1 ||
                rep_out.meta[DS_REP_META_ENG_Q0 + es] != 1 ||
                rep_out.meta[DS_REP_META_ENG_K0 + es] != 1) {
                ds_loader_err(err_buf, err_cap, "missing global Engram projection weights for layer %lld",
                              (long long)cfg->engram_layers[es]);
                local_err = 2;
            }
        }
    }

    /* 6. ICI Collective Phase 2: Multi-round `all_to_all` over TP & EP slices */
    const size_t dev_pkt_words = (size_t)stg->num_replicas * pkt_w;
    const size_t pkt_cap_bytes = pkt_w * 4u;
    int32_t *send_bufs[64] = {0};
    int32_t *recv_bufs[64] = {0};
    bool alloc_ok = true;
    for (size_t d = 0; d < stg->n_local; d++) {
        send_bufs[d] = (int32_t *)calloc(dev_pkt_words, sizeof(int32_t));
        recv_bufs[d] = (int32_t *)calloc(dev_pkt_words, sizeof(int32_t));
        if (!send_bufs[d] || !recv_bufs[d]) alloc_ok = false;
    }
    if (!alloc_ok) local_err = 3;

    for (;;) {
        int32_t has_more = 0;
        if (local_err == 0) {
            for (size_t d = 0; d < stg->n_local; d++) {
                for (int dst_r = 0; dst_r < stg->num_replicas; dst_r++) {
                    int32_t *pkt = send_bufs[d] + (size_t)dst_r * pkt_w;
                    DsByteStream *bs = &aux.tx_streams[d * (size_t)stg->num_replicas + (size_t)dst_r];
                    size_t avail = pkt_cap_bytes - 4u;
                    size_t used = 0;
                    while (bs->cursor < bs->len) {
                        DsDistRecHdr hdr;
                        memcpy(&hdr, bs->data + bs->cursor, sizeof(hdr));
                        size_t wire = sizeof(hdr) + (((size_t)hdr.chunk_len + 3u) & ~3u);
                        if (used + wire > avail) break;
                        memcpy((uint8_t *)(pkt + 1) + used, bs->data + bs->cursor, wire);
                        used += wire;
                        bs->cursor += wire;
                    }
                    pkt[0] = (int32_t)(uint32_t)used;
                    if (bs->cursor < bs->len) {
                        has_more = 1;
                    } else if (bs->data) {
                        free(bs->data);
                        bs->data = NULL;
                        bs->len = bs->cap = bs->cursor = 0;
                    }
                }
            }
        }

        int32_t lctrl[2] = {local_err, (local_err == 0) ? has_more : 0};
        int32_t gctrl[2] = {0, 0};
        cst = ici->all_to_all_i32(ici->ctx, (const int32_t *const *)send_bufs,
                                  recv_bufs, pkt_w, lctrl, gctrl);
        if (cst != PT_OK || gctrl[0] != 0) {
            if (err_buf && err_cap > 0 && err_buf[0] == '\0') {
                ds_loader_err(err_buf, err_cap, "all_to_all weight exchange aborted (err=%d, cst=%d)",
                              (int)gctrl[0], (int)cst);
            }
            for (size_t d = 0; d < stg->n_local; d++) { free(send_bufs[d]); free(recv_bufs[d]); }
            free(rep_out.words);
            ds_dist_aux_free(&aux, stg->n_local, stg->n_utp, stg->num_replicas);
            ds_pjrt_ici_destroy(&pjrt_ici);
            return (cst != PT_OK) ? cst : PT_ARGUMENT;
        }

        for (size_t d = 0; local_err == 0 && d < stg->n_local; d++) {
            for (int src_r = 0; src_r < stg->num_replicas; src_r++) {
                const int32_t *pkt = recv_bufs[d] + (size_t)src_r * pkt_w;
                uint32_t used = (uint32_t)pkt[0];
                if (used == 0) continue;
                if (used > pkt_cap_bytes - 4u || (used & 3u) != 0u) {
                    local_err = 4;
                    break;
                }
                const uint8_t *p = (const uint8_t *)(pkt + 1);
                size_t pos = 0;
                while (pos < (size_t)used) {
                    if (pos + sizeof(DsDistRecHdr) > (size_t)used) { local_err = 4; break; }
                    DsDistRecHdr hdr;
                    memcpy(&hdr, p + pos, sizeof(hdr));
                    size_t pad_len = ((size_t)hdr.chunk_len + 3u) & ~3u;
                    if (pad_len > (size_t)used - pos - sizeof(hdr)) { local_err = 4; break; }
                    if (!ds_apply_dist_record(stg, &aux, d, &hdr, p + pos + sizeof(hdr))) {
                        local_err = 4;
                        break;
                    }
                    pos += sizeof(hdr) + pad_len;
                }
                if (local_err != 0) break;
            }
        }

        if (gctrl[1] == 0) break;
    }

    for (size_t d = 0; d < stg->n_local; d++) {
        free(send_bufs[d]);
        free(recv_bufs[d]);
    }
    /* Release ICI collective executables BEFORE uploading model weights so steady-state HBM overhead is 0 B! */
    ds_pjrt_ici_destroy(&pjrt_ici);

    if (local_err != 0) {
        free(rep_out.words);
        ds_dist_aux_free(&aux, stg->n_local, stg->n_utp, stg->num_replicas);
        ds_loader_err(err_buf, err_cap, "corrupt ICI weight packet unpacked (err=%d)", (int)local_err);
        return PT_ARGUMENT;
    }

    /* 7. Finalize replicated & TP staging buffers identically to serial ds_process_stream_shard */
    const size_t L = (size_t)stg->L, h = (size_t)stg->h, hc = (size_t)stg->hc;
    const size_t hcd = (size_t)stg->hcd, mix_n = (size_t)stg->mix_n, d = (size_t)stg->d;
    const size_t ql = (size_t)stg->ql, E = (size_t)stg->E, idim = (size_t)stg->idim;

    memcpy(stg->eng_wkv_f8, rep_out.eng_wkv_f8, 2u * (size_t)stg->ekv_out * (size_t)stg->eflat);
    for (int es = 0; es < 2; es++) {
        size_t esb = (size_t)stg->ekv_blk * (size_t)stg->ef_blk;
        if (rep_out.meta[DS_REP_META_ENG_SC0 + es]) {
            memcpy(stg->eng_wkv_sc + (size_t)es * esb, rep_out.eng_wkv_sc + (size_t)es * esb, esb);
        } else {
            memset(stg->eng_wkv_sc + (size_t)es * esb, 127, esb);
        }
        size_t eq_n = hc * h;
        for (size_t i = 0; i < eq_n; i++) {
            float v = 1.0f;
            if (rep_out.meta[DS_REP_META_ENG_Q0 + es]) v *= rep_out.eng_q_f32[(size_t)es * eq_n + i];
            if (rep_out.meta[DS_REP_META_ENG_K0 + es]) v *= rep_out.eng_k_f32[(size_t)es * eq_n + i];
            stg->eng_qkw[(size_t)es * eq_n + i] = v;
        }
    }
    memcpy(stg->hc_attn_fn,    rep_out.hc_attn_fn,    L * mix_n * hcd * 4u);
    memcpy(stg->hc_attn_scale, rep_out.hc_attn_scale, L * 3u * 4u);
    memcpy(stg->hc_attn_base,  rep_out.hc_attn_base,  L * mix_n * 4u);
    memcpy(stg->hc_ffn_fn,     rep_out.hc_ffn_fn,     L * mix_n * hcd * 4u);
    memcpy(stg->hc_ffn_scale,  rep_out.hc_ffn_scale,  L * 3u * 4u);
    memcpy(stg->hc_ffn_base,   rep_out.hc_ffn_base,   L * mix_n * 4u);
    memcpy(stg->attn_norm_w,   rep_out.attn_norm_w,   L * h * 4u);
    memcpy(stg->wq_a_f8,       rep_out.wq_a_f8,       L * ql * h);
    memcpy(stg->wq_a_sc,       rep_out.wq_a_sc,       L * (size_t)stg->ql_blk * (size_t)stg->h_blk);
    memcpy(stg->q_norm_w,      rep_out.q_norm_w,      L * ql * 4u);
    memcpy(stg->wkv_f8,        rep_out.wkv_f8,        L * d * h);
    memcpy(stg->wkv_sc,        rep_out.wkv_sc,        L * (size_t)stg->d_blk * (size_t)stg->h_blk);
    memcpy(stg->kv_norm_w,     rep_out.kv_norm_w,     L * d * 4u);
    memcpy(stg->comp_wkv_bf,   rep_out.comp_wkv_bf,   4u * d * h * 2u);
    memcpy(stg->comp_wgate_bf, rep_out.comp_wgate_bf, 3u * d * h * 2u);
    for (int ks = 0; ks < 4; ks++) {
        if ((rep_out.meta[DS_REP_META_COMP_NORM_MASK] & (1 << ks)) != 0) {
            memcpy(stg->comp_norm_w + (size_t)ks * d, rep_out.comp_norm_w + (size_t)ks * d, d * 4u);
        }
        if ((rep_out.meta[DS_REP_META_IDX_KNORM_MASK] & (1 << ks)) != 0) {
            memcpy(stg->idx_knorm_w + (size_t)ks * idim, rep_out.idx_knorm_w + (size_t)ks * idim, idim * 4u);
        }
    }
    memcpy(stg->idx_wk_bf,     rep_out.idx_wk_bf,     4u * idim * d * 2u);
    memcpy(stg->ffn_norm_w,    rep_out.ffn_norm_w,    L * h * 4u);
    memcpy(stg->moe_gate_w,    rep_out.moe_gate_w,    L * E * h * 2u);
    memcpy(stg->moe_gate_b,    rep_out.moe_gate_b,    L * E * 4u);
    if (stg->load_dspark) {
        const size_t DL = (size_t)stg->DL, DE = (size_t)stg->DE;
        memcpy(stg->d_main_proj_f8,  rep_out.d_main_proj_f8,  h * (size_t)stg->h3);
        memcpy(stg->d_main_proj_sc,  rep_out.d_main_proj_sc,  (size_t)stg->h_blk * (size_t)stg->h3_blk);
        memcpy(stg->d_main_norm_w,   rep_out.d_main_norm_w,   h * 4u);
        memcpy(stg->d_mtp_norm_w,    rep_out.d_mtp_norm_w,    h * 4u);
        memcpy(stg->d_conf_w,        rep_out.d_conf_w,        (h + (size_t)stg->mr) * 4u);
        memcpy(stg->d_hc_attn_fn,    rep_out.d_hc_attn_fn,    DL * mix_n * hcd * 4u);
        memcpy(stg->d_hc_attn_scale, rep_out.d_hc_attn_scale, DL * 3u * 4u);
        memcpy(stg->d_hc_attn_base,  rep_out.d_hc_attn_base,  DL * mix_n * 4u);
        memcpy(stg->d_hc_ffn_fn,     rep_out.d_hc_ffn_fn,     DL * mix_n * hcd * 4u);
        memcpy(stg->d_hc_ffn_scale,  rep_out.d_hc_ffn_scale,  DL * 3u * 4u);
        memcpy(stg->d_hc_ffn_base,   rep_out.d_hc_ffn_base,   DL * mix_n * 4u);
        memcpy(stg->d_attn_norm_w,   rep_out.d_attn_norm_w,   DL * h * 4u);
        memcpy(stg->d_wq_a_f8,       rep_out.d_wq_a_f8,       DL * ql * h);
        memcpy(stg->d_wq_a_sc,       rep_out.d_wq_a_sc,       DL * (size_t)stg->ql_blk * (size_t)stg->h_blk);
        memcpy(stg->d_q_norm_w,      rep_out.d_q_norm_w,      DL * ql * 4u);
        memcpy(stg->d_wkv_f8,        rep_out.d_wkv_f8,        DL * d * h);
        memcpy(stg->d_wkv_sc,        rep_out.d_wkv_sc,        DL * (size_t)stg->d_blk * (size_t)stg->h_blk);
        memcpy(stg->d_kv_norm_w,     rep_out.d_kv_norm_w,     DL * d * 4u);
        memcpy(stg->d_ffn_norm_w,    rep_out.d_ffn_norm_w,    DL * h * 4u);
        memcpy(stg->d_moe_gate_w,    rep_out.d_moe_gate_w,    DL * DE * h * 2u);
        memcpy(stg->d_moe_gate_b,    rep_out.d_moe_gate_b,    DL * DE * 4u);
    }

    for (int is = 0; is < 8; is++) {
        if ((rep_out.meta[DS_REP_META_IDX_WQB_SC_MASK] & (1 << is)) == 0) {
            size_t sl_b = (size_t)stg->iq_blk * (size_t)stg->ql_blk;
            for (size_t u = 0; u < stg->n_utp; u++) {
                memset(stg->idx_wqb_sc[u] + (size_t)is * sl_b, 127, sl_b);
            }
        }
    }

    pthread_once(&g_engram_lut_once, init_engram_lut_once);
    for (int64_t l = 0; l < stg->L; l++) {
        if (rep_out.meta[DS_REP_META_WOA_BF16_0 + l]) continue;
        const size_t o_loc = (size_t)stg->o_loc;
        const size_t g_dim = (size_t)stg->g_dim;
        const size_t s_cols = g_dim / 32u;
        for (size_t u = 0; u < stg->n_utp; u++) {
            size_t r0 = (size_t)stg->uniq_tp[u] * o_loc;
            size_t sr0 = r0 / 32u;
            const uint8_t *w_base = aux.wo_a_f8[u] + (size_t)l * o_loc * g_dim;
            const uint8_t *s_base = aux.wo_a_sc[u] + (size_t)l * aux.woa_sc_rows_per_layer * s_cols;
            uint16_t *dst = stg->wo_a_bf[u] + (size_t)l * o_loc * g_dim;
            for (size_t dr = 0; dr < o_loc; dr++) {
                const uint8_t *w_row = w_base + dr * g_dim;
                const uint8_t *s_row = s_base + (((r0 + dr) / 32u) - sr0) * s_cols;
                uint16_t *d_row = dst + dr * g_dim;
                for (size_t bc = 0; bc < s_cols; bc++) {
                    uint16_t sc_hi = ((uint16_t)s_row[bc]) << 8;
                    const uint8_t *wp = w_row + bc * 32u;
                    uint16_t *dp = d_row + bc * 32u;
                    for (int k = 0; k < 32; k++) {
                        dp[k] = g_f8_ue8m0_bf16[sc_hi | wp[k]];
                    }
                }
            }
        }
    }
    if (stg->load_dspark) {
        for (int64_t ml = 0; ml < stg->DL; ml++) {
            if (rep_out.meta[DS_REP_META_DSP_WOA_BF16_0 + ml]) continue;
            const size_t o_loc = (size_t)stg->o_loc, g_dim = (size_t)stg->g_dim, s_cols = g_dim / 32u;
            for (size_t u = 0; u < stg->n_utp; u++) {
                size_t r0 = (size_t)stg->uniq_tp[u] * o_loc, sr0 = r0 / 32u;
                const uint8_t *w_base = aux.d_wo_a_f8[u] + (size_t)ml * o_loc * g_dim;
                const uint8_t *s_base = aux.d_wo_a_sc[u] + (size_t)ml * aux.woa_sc_rows_per_layer * s_cols;
                uint16_t *dst = stg->d_wo_a_bf[u] + (size_t)ml * o_loc * g_dim;
                for (size_t dr = 0; dr < o_loc; dr++) {
                    const uint8_t *w_row = w_base + dr * g_dim;
                    const uint8_t *s_row = s_base + (((r0 + dr) / 32u) - sr0) * s_cols;
                    uint16_t *d_row = dst + dr * g_dim;
                    for (size_t bc = 0; bc < s_cols; bc++) {
                        uint16_t sc_hi = ((uint16_t)s_row[bc]) << 8;
                        const uint8_t *wp = w_row + bc * 32u;
                        uint16_t *dp = d_row + bc * 32u;
                        for (int k = 0; k < 32; k++) dp[k] = g_f8_ue8m0_bf16[sc_hi | wp[k]];
                    }
                }
            }
        }
    }

    /* 8. Upload TOK_EMB, FINAL_NORM_W, LM_HEAD + all staged slots */
    PtStatus st = PT_OK;
    {
        size_t slice_elems = (size_t)stg->vl * h;
        void *emb_f32[64] = {0};
        for (size_t di = 0; di < stg->n_local; di++) {
            emb_f32[di] = malloc(slice_elems * sizeof(float));
            if (!emb_f32[di]) { st = PT_MEMORY; break; }
            ds_bf16_to_f32_vec(aux.embed_bf16[di], (float *)emb_f32[di], slice_elems);
        }
        if (st == PT_OK) {
            int64_t dims2[2] = {stg->vl, stg->h};
            const PtMemoryLayout *lay = ds_opt_layout(opts->param_layouts, opts->num_param_layouts, PT_DS41_ARG_TOK_EMB);
            st = pt_upload_sharded_with_layout(stg->n_local, (const void *const *)emb_f32,
                                               PJRT_Buffer_Type_F32, dims2, 2, lay,
                                               &out_w->slots[PT_DS41_ARG_TOK_EMB]);
            if (st == PT_OK) out_w->bytes_per_device += slice_elems * sizeof(float);
        }
        for (size_t di = 0; di < stg->n_local; di++) free(emb_f32[di]);
    }
    if (st == PT_OK) {
        int64_t dims1[1] = {stg->h};
        st = ds_upload_rep_slot(out_w, PT_DS41_ARG_FINAL_NORM_W, rep_out.norm_w,
                                PJRT_Buffer_Type_F32, dims1, 1, 4, opts, err_buf, err_cap);
    }
    if (st == PT_OK) {
        int64_t dims2[2] = {stg->vl, stg->h};
        const void *hptrs[64];
        for (size_t di = 0; di < stg->n_local; di++) hptrs[di] = aux.head_bf16[di];
        const PtMemoryLayout *lay = ds_opt_layout(opts->param_layouts, opts->num_param_layouts, PT_DS41_ARG_LM_HEAD);
        st = pt_upload_sharded_with_layout(stg->n_local, hptrs, PJRT_Buffer_Type_BF16,
                                           dims2, 2, lay, &out_w->slots[PT_DS41_ARG_LM_HEAD]);
        if (st == PT_OK) out_w->bytes_per_device += (size_t)stg->vl * h * 2u;
    }
    if (st == PT_OK && stg->load_dspark) {
        size_t slice_elems = (size_t)stg->vl * (size_t)stg->mr;
        void *mk_f32[64] = {0};
        for (size_t di = 0; di < stg->n_local; di++) {
            mk_f32[di] = malloc(slice_elems * sizeof(float));
            if (!mk_f32[di]) { st = PT_MEMORY; break; }
            ds_bf16_to_f32_vec(aux.d_markov_emb_bf16[di], (float *)mk_f32[di], slice_elems);
        }
        if (st == PT_OK) {
            int64_t dims2[2] = {stg->vl, stg->mr};
            const PtMemoryLayout *lay = ds_opt_layout(opts->dspark_param_layouts, opts->num_dspark_param_layouts, PT_DS41_DSPARK_ARG_MARKOV_EMB);
            st = pt_upload_sharded_with_layout(stg->n_local, (const void *const *)mk_f32, PJRT_Buffer_Type_F32, dims2, 2, lay, &out_w->dspark_slots[PT_DS41_DSPARK_ARG_MARKOV_EMB]);
            if (st == PT_OK) out_w->bytes_per_device += slice_elems * sizeof(float);
        }
        for (size_t di = 0; di < stg->n_local; di++) free(mk_f32[di]);
        if (st == PT_OK) {
            int64_t dims2[2] = {stg->vl, stg->mr};
            const void *mh_ptrs[64];
            for (size_t di = 0; di < stg->n_local; di++) mh_ptrs[di] = aux.d_markov_head_bf16[di];
            const PtMemoryLayout *lay = ds_opt_layout(opts->dspark_param_layouts, opts->num_dspark_param_layouts, PT_DS41_DSPARK_ARG_MARKOV_HEAD);
            st = pt_upload_sharded_with_layout(stg->n_local, mh_ptrs, PJRT_Buffer_Type_BF16, dims2, 2, lay, &out_w->dspark_slots[PT_DS41_DSPARK_ARG_MARKOV_HEAD]);
            if (st == PT_OK) out_w->bytes_per_device += slice_elems * 2u;
        }
    }

    free(rep_out.words);
    ds_dist_aux_free(&aux, stg->n_local, stg->n_utp, stg->num_replicas);

    if (st == PT_OK) {
        st = ds_upload_all_staged_slots(stg, out_w, opts, err_buf, err_cap);
    }
    return st;
}

PtStatus pt_deepseek_tpu_stream_load(const char *model_dir,
                                     const PtDeepseekLoaderConfig *cfg,
                                     const PtDeepseekTpuLoadOptions *opts,
                                     PtDeepseekTpuWeights *out_w,
                                     char *err_buf, size_t err_cap) {
    if (!out_w) return PT_ARGUMENT;
    memset(out_w, 0, sizeof(*out_w));
    if (!model_dir || !model_dir[0] || !cfg || !opts) {
        ds_loader_err(err_buf, err_cap, "NULL model_dir, cfg, or opts");
        return PT_ARGUMENT;
    }
    int n_addr = pt_addressable_device_count();
    if (n_addr <= 0 || n_addr > 64) {
        ds_loader_err(err_buf, err_cap, "invalid addressable TPU device count %d", n_addr);
        return (n_addr <= 0) ? PT_ABSENT : PT_ARGUMENT;
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int tp = opts->tp_ways > 0 ? opts->tp_ways : 1;
    int ep = opts->ep_ways > 1 ? opts->ep_ways : 1;
    int reps = (ep > 1) ? ep : tp;
    if (cfg->vocab % reps != 0 || cfg->q_heads % tp != 0 || cfg->o_groups % tp != 0 ||
        cfg->index_heads % tp != 0 || cfg->hidden % tp != 0 || cfg->moe_inter % tp != 0 ||
        (ep > 1 && (ep % tp != 0 || cfg->experts % ep != 0)) ||
        (opts->load_dspark && ep > 1 && (cfg->dspark_experts % ep != 0))) {
        ds_loader_err(err_buf, err_cap, "incompatible TP=%d / EP=%d sharding for DeepSeek-V4.1 dims", tp, ep);
        return PT_ARGUMENT;
    }

    DsStreamStage *stg = (DsStreamStage *)calloc(1, sizeof(DsStreamStage));
    if (!stg) return PT_MEMORY;
    stg->cfg = cfg;
    stg->tp_ways = tp;
    stg->ep_ways = ep;
    stg->num_replicas = reps;
    stg->n_local = (opts->replica_map && opts->num_replica_map > 0 && opts->num_replica_map <= (size_t)n_addr)
                       ? opts->num_replica_map
                       : (size_t)n_addr;
    for (size_t d = 0; d < stg->n_local; d++) {
        int r = (opts->replica_map && d < opts->num_replica_map) ? opts->replica_map[d] : (int)d;
        if (r < 0 || r >= reps) { free(stg); return PT_ARGUMENT; }
        stg->reps[d] = r;
        stg->tp_ranks[d] = r % tp;
        int found = -1;
        for (size_t u = 0; u < stg->n_utp; u++) {
            if (stg->uniq_tp[u] == stg->tp_ranks[d]) { found = (int)u; break; }
        }
        if (found < 0) {
            found = (int)stg->n_utp++;
            stg->uniq_tp[found] = stg->tp_ranks[d];
        }
        stg->dev_to_utp[d] = found;
    }

    stg->L = cfg->n_layers;
    stg->h = cfg->hidden;
    stg->hc = cfg->hc_mult;
    stg->hcd = stg->hc * stg->h;
    stg->mix_n = (2 + stg->hc) * stg->hc;
    stg->d = cfg->head_dim;
    stg->rd = cfg->qk_rope_dim;
    stg->ql = cfg->q_lora;
    stg->ol = cfg->o_lora;
    stg->E = cfg->experts;
    stg->vl = cfg->vocab / reps;
    stg->qh_loc = cfg->q_heads / tp;
    stg->q_dim_loc = stg->qh_loc * stg->d;
    stg->q_blk = (stg->q_dim_loc + 31) / 32;
    stg->g_loc = cfg->o_groups / tp;
    stg->g_dim = (stg->qh_loc / stg->g_loc) * stg->d;
    stg->o_loc = stg->g_loc * stg->ol;
    stg->ol_blk = stg->o_loc / 32;
    stg->ih_loc = cfg->index_heads / tp;
    stg->idim = cfg->index_dim;
    stg->iq_loc = stg->ih_loc * stg->idim;
    stg->iq_blk = (stg->iq_loc + 31) / 32;
    stg->e_slot = (ep > 1) ? (stg->E / ep) : stg->E;
    stg->mi_slot = (ep > 1) ? cfg->moe_inter : (cfg->moe_inter / tp);
    stg->mi_sh = cfg->moe_inter / tp;
    stg->sh_blk = (stg->mi_sh + 31) / 32;
    stg->h_blk = stg->h / 32;
    stg->ql_blk = stg->ql / 32;
    stg->d_blk = stg->d / 32;
    stg->eflat = 3 * cfg->engram_heads * cfg->engram_dim;
    stg->ekv_out = (stg->hc + 1) * stg->h;
    stg->ekv_blk = (stg->ekv_out + 31) / 32;
    stg->ef_blk = stg->eflat / 32;
    stg->load_dspark = opts->load_dspark;
    stg->DL = cfg->dspark_layers > 0 ? cfg->dspark_layers : 3;
    stg->DE = cfg->dspark_experts > 0 ? cfg->dspark_experts : 128;
    stg->de_slot = (ep > 1) ? (stg->DE / ep) : stg->DE;
    stg->mr = cfg->dspark_markov_rank > 0 ? cfg->dspark_markov_rank : 256;
    stg->h3 = (cfg->dspark_targets > 0 ? cfg->dspark_targets : 3) * stg->h;
    stg->h3_blk = stg->h3 / 32;

    if (!ds_alloc_stage(stg)) {
        ds_free_stage(stg);
        free(stg);
        ds_loader_err(err_buf, err_cap, "OOM allocating host staging buffers for DeepSeek-V4.1");
        return PT_MEMORY;
    }

    out_w->cfg = *cfg;
    out_w->tp_ways = tp;
    out_w->ep_ways = ep;
    out_w->num_replicas = reps;
    out_w->bf16_dense = opts->bf16_dense;
    out_w->fp8_moe = opts->fp8_moe;
    out_w->tp_shard_comp_kv = opts->tp_shard_comp_kv;
    out_w->fp8_moe_ovf = 0u;
    out_w->kv_batch = opts->kv_batch > 0 ? opts->kv_batch : 1;
    out_w->sliding_window = opts->sliding_window > 0 ? opts->sliding_window : 128;
    out_w->max_comp_seq = opts->max_comp_seq > 0 ? opts->max_comp_seq : 2048;
    out_w->max_seq = opts->max_seq > 0 ? opts->max_seq : 8192;
    if (out_w->tp_shard_comp_kv &&
        (tp < 2 || (out_w->max_comp_seq % ((int64_t)tp * 8)) != 0 || (out_w->max_comp_seq / tp) < 512)) {
        ds_free_stage(stg);
        free(stg);
        ds_loader_err(err_buf, err_cap, "invalid tp_shard_comp_kv for tp=%d max_comp_seq=%lld",
                      tp, (long long)out_w->max_comp_seq);
        return PT_ARGUMENT;
    }
    out_w->num_local_devs = stg->n_local;
    for (int k = 0; k < 4; k++) {
        const PtMemoryLayout *kl = ds_opt_layout(opts->param_layouts, opts->num_param_layouts, PT_DS41_ARG_WIN_KV + k);
        if (kl) out_w->kv_layouts[k] = *kl;
    }

    if (opts->num_nodes > 1 || opts->ici_ops != NULL || pt_gcs_is_remote_uri(model_dir)) {
        PtStatus dst = ds_stream_load_distributed(model_dir, cfg, opts, stg, out_w, t0, err_buf, err_cap);
        ds_free_stage(stg);
        free(stg);
        if (dst != PT_OK) {
            pt_deepseek_tpu_weights_destroy(out_w);
            return dst;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        out_w->load_seconds = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
        return PT_OK;
    }

    /* Parse index.json to collect unique needed shards without mmap'ing all shards at once. */
    char idx_path[1024];
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_dir);
    FILE *fp = fopen(idx_path, "rb");
    if (!fp) {
        ds_free_stage(stg); free(stg);
        ds_loader_err(err_buf, err_cap, "fopen(%s) failed: %s", idx_path, strerror(errno));
        return PT_ARGUMENT;
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); ds_free_stage(stg); free(stg); return PT_ARGUMENT; }
    long idx_sz = ftell(fp);
    if (idx_sz <= 0 || idx_sz > 64L * 1024L * 1024L || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp); ds_free_stage(stg); free(stg); return PT_ARGUMENT;
    }
    char *idx_json = (char *)malloc((size_t)idx_sz + 1);
    if (!idx_json || fread(idx_json, 1, (size_t)idx_sz, fp) != (size_t)idx_sz) {
        free(idx_json); fclose(fp); ds_free_stage(stg); free(stg); return PT_ARGUMENT;
    }
    fclose(fp);
    idx_json[idx_sz] = '\0';

    char (*shard_files)[256] = (char (*)[256])calloc(128, sizeof(*shard_files));
    bool *shard_needed = (bool *)calloc(128, sizeof(bool));
    size_t s_cnt = 0;
    bool skip_eng_proj = (opts->eng_proj_shard_path && opts->eng_proj_shard_path[0]);
    bool parse_ok = true;

    DsScan sc = {idx_json, (size_t)idx_sz, 0};
    scan_ws(&sc);
    if (sc.p >= sc.n || sc.s[sc.p] != '{') parse_ok = false;
    else {
        sc.p++;
        while (sc.p < sc.n) {
            scan_ws(&sc);
            if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
            char tk[64];
            if (!scan_str(&sc, tk, sizeof(tk))) { parse_ok = false; break; }
            scan_ws(&sc);
            if (sc.p >= sc.n || sc.s[sc.p] != ':') { parse_ok = false; break; }
            sc.p++;
            scan_ws(&sc);
            if (strcmp(tk, "weight_map") == 0) {
                if (sc.p >= sc.n || sc.s[sc.p] != '{') { parse_ok = false; break; }
                sc.p++;
                scan_ws(&sc);
                if (sc.p < sc.n && sc.s[sc.p] == '}') sc.p++;
                else {
                    while (sc.p < sc.n) {
                        char tname[192], sfile[256];
                        if (!scan_str(&sc, tname, sizeof(tname))) { parse_ok = false; break; }
                        scan_ws(&sc);
                        if (sc.p >= sc.n || sc.s[sc.p] != ':') { parse_ok = false; break; }
                        sc.p++;
                        if (!scan_str(&sc, sfile, sizeof(sfile))) { parse_ok = false; break; }
                        const char *canon = strip_model_prefix(tname);
                        int si = -1;
                        for (size_t k = 0; k < s_cnt; k++) {
                            if (strcmp(shard_files[k], sfile) == 0) { si = (int)k; break; }
                        }
                        if (si < 0 && s_cnt < 128) {
                            snprintf(shard_files[s_cnt], sizeof(shard_files[s_cnt]), "%s", sfile);
                            si = (int)s_cnt++;
                        }
                        if (si >= 0 && ds_tensor_needed_from_index(canon, stg->L, stg->DL, skip_eng_proj, stg->load_dspark)) {
                            shard_needed[si] = true;
                        }
                        scan_ws(&sc);
                        if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
                        if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
                        parse_ok = false; break;
                    }
                }
            } else {
                if (!scan_skip_value(&sc, 0)) { parse_ok = false; break; }
            }
            scan_ws(&sc);
            if (sc.p < sc.n && sc.s[sc.p] == ',') { sc.p++; continue; }
            if (sc.p < sc.n && sc.s[sc.p] == '}') { sc.p++; break; }
            parse_ok = false; break;
        }
    }
    free(idx_json);
    if (!parse_ok || s_cnt == 0) {
        free(shard_files); free(shard_needed); ds_free_stage(stg); free(stg);
        ds_loader_err(err_buf, err_cap, "malformed index.json in %s", model_dir);
        return PT_ARGUMENT;
    }

    /* Sort (shard_files, shard_needed) lexicographically so streaming matches 00001..00048 order. */
    for (size_t i = 1; i < s_cnt; i++) {
        char tmp_f[256];
        memcpy(tmp_f, shard_files[i], sizeof(tmp_f));
        bool tmp_n = shard_needed[i];
        size_t j = i;
        while (j > 0 && strcmp(shard_files[j - 1], tmp_f) > 0) {
            memcpy(shard_files[j], shard_files[j - 1], sizeof(tmp_f));
            shard_needed[j] = shard_needed[j - 1];
            j--;
        }
        memcpy(shard_files[j], tmp_f, sizeof(tmp_f));
        shard_needed[j] = tmp_n;
    }

    PtStatus st = PT_OK;
    for (size_t si = 0; si < s_cnt; si++) {
        if (!shard_needed[si]) continue;
        char spath[1024];
        snprintf(spath, sizeof(spath), "%s/%s", model_dir, shard_files[si]);
        PtDeepseekShardMap sh;
        if (!open_shard_fullpath(&sh, spath, true, err_buf, err_cap)) {
            st = PT_ARGUMENT; break;
        }
        st = ds_process_stream_shard(&sh, stg, out_w, opts, err_buf, err_cap);
        close_shard_stream(&sh, true);
        if (st != PT_OK) break;
        if (s_cnt >= 8 && ((si % 8) == 0 || si + 1 == s_cnt)) {
            fprintf(stderr, "[tpu-deepseek-loader] streamed shard %zu/%zu (%s)\n",
                    si + 1, s_cnt, shard_files[si]);
            fflush(stderr);
        }
    }
    if (st == PT_OK && skip_eng_proj) {
        PtDeepseekShardMap esh;
        if (!open_shard_fullpath(&esh, opts->eng_proj_shard_path, true, err_buf, err_cap)) {
            st = PT_ARGUMENT;
        } else {
            st = ds_process_stream_shard(&esh, stg, out_w, opts, err_buf, err_cap);
            close_shard_stream(&esh, false);
        }
    }
    free(shard_files);
    free(shard_needed);

    if (st == PT_OK) {
        if (!stg->seen_embed || !stg->seen_norm || !stg->seen_head) {
            ds_loader_err(err_buf, err_cap, "missing embed.weight (%d), norm.weight (%d), or head.weight (%d)",
                          (int)stg->seen_embed, (int)stg->seen_norm, (int)stg->seen_head);
            st = PT_ARGUMENT;
        }
        for (int64_t l = 0; st == PT_OK && l < stg->L; l++) {
            if (stg->seen_layer_dense[l] != 0x0FFFFFFFu) {
                ds_loader_err(err_buf, err_cap, "incomplete dense tensors on layer %lld (mask=0x%08x)",
                              (long long)l, stg->seen_layer_dense[l]);
                st = PT_ARGUMENT;
            } else if ((int64_t)stg->seen_layer_exp_w1[l] != stg->E ||
                       (int64_t)stg->seen_layer_exp_w2[l] != stg->E ||
                       (int64_t)stg->seen_layer_exp_w3[l] != stg->E) {
                ds_loader_err(err_buf, err_cap, "incomplete routed experts on layer %lld (%u/%u/%u vs %lld)",
                              (long long)l, stg->seen_layer_exp_w1[l], stg->seen_layer_exp_w2[l],
                              stg->seen_layer_exp_w3[l], (long long)stg->E);
                st = PT_ARGUMENT;
            }
        }
        for (int es = 0; st == PT_OK && es < 2; es++) {
            if (cfg->engram_layers[es] >= 0 && cfg->engram_layers[es] < stg->L) {
                if (!stg->seen_eng_wkv[es] || !stg->seen_eng_sc[es] || !stg->seen_eng_q[es] || !stg->seen_eng_k[es]) {
                    ds_loader_err(err_buf, err_cap, "missing Engram projection weights for layer %lld",
                                  (long long)cfg->engram_layers[es]);
                    st = PT_ARGUMENT;
                }
            }
        }
        if (st == PT_OK && stg->load_dspark) {
            if (!stg->seen_d_main_proj_w || !stg->seen_d_main_proj_s || !stg->seen_d_main_norm ||
                !stg->seen_d_mtp_norm || !stg->seen_d_conf || !stg->seen_d_markov_emb || !stg->seen_d_markov_head) {
                ds_loader_err(err_buf, err_cap, "missing DSpark MTP head tensors (%d/%d/%d/%d/%d/%d/%d)",
                              (int)stg->seen_d_main_proj_w, (int)stg->seen_d_main_proj_s, (int)stg->seen_d_main_norm,
                              (int)stg->seen_d_mtp_norm, (int)stg->seen_d_conf, (int)stg->seen_d_markov_emb,
                              (int)stg->seen_d_markov_head);
                st = PT_ARGUMENT;
            }
            for (int64_t ml = 0; st == PT_OK && ml < stg->DL; ml++) {
                if (stg->seen_d_dense[ml] != 0x0FFFFFFFu) {
                    ds_loader_err(err_buf, err_cap, "incomplete DSpark dense tensors on mtp.%lld (mask=0x%08x)",
                                  (long long)ml, stg->seen_d_dense[ml]);
                    st = PT_ARGUMENT;
                } else if ((int64_t)stg->seen_d_exp_w1[ml] != stg->DE ||
                           (int64_t)stg->seen_d_exp_w2[ml] != stg->DE ||
                           (int64_t)stg->seen_d_exp_w3[ml] != stg->DE) {
                    ds_loader_err(err_buf, err_cap, "incomplete DSpark routed experts on mtp.%lld (%u/%u/%u vs %lld)",
                                  (long long)ml, stg->seen_d_exp_w1[ml], stg->seen_d_exp_w2[ml],
                                  stg->seen_d_exp_w3[ml], (long long)stg->DE);
                    st = PT_ARGUMENT;
                }
            }
        }
    }

    /* Upload RoPE tables + all staged replicated / TP / EP slots + zeroed KV caches */
    if (st == PT_OK) {
        st = ds_upload_all_staged_slots(stg, out_w, opts, err_buf, err_cap);
    }
    ds_free_stage(stg);
    free(stg);
    if (st != PT_OK) {
        pt_deepseek_tpu_weights_destroy(out_w);
        return st;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    out_w->load_seconds = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    return PT_OK;
}
