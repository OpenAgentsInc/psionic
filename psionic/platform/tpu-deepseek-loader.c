/* Firm reason: 5 (pure-C11 model.safetensors.index.json + multi-shard safetensors header
   parser, exact F8_E4M3/UE8M0/FP4/BF16/F32 tensor validator, and zero-copy mmap Host 4-Gram
   Engram gather routine for deepseek-ai/DeepSeek-V4.1-Flash-1017; zero Python). */
#define _POSIX_C_SOURCE 200809L
#include "tpu-deepseek-loader.h"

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

/* Pinned DeepSeek-V4.1-Flash-1017 Engram hash multipliers (from inference/engram.py &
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
    if (sh->mmap_base) munmap((void *)sh->mmap_base, sh->file_size);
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
    if (slot < 0 || !eng->f8_weight[slot] || !eng->ue8m0_scale[slot]) {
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
                int64_t rid = (int64_t)(r4 % (uint64_t)primes[p_idx]) + offsets[p_idx];
                if (rid < 0 || rid >= max_rows) {
                    if (heap_staged) { free(stage_ids); free(stage_bf16); }
                    return PT_ARGUMENT;
                }
                size_t out_r = (size_t)b * 8u + (size_t)h;
                stage_ids[out_r] = rid;
                any_bad |= decode_engram_row_256(
                    w_base + (uint64_t)rid * 256ULL,
                    s_base + (uint64_t)rid * 8ULL,
                    stage_bf16 + out_r * 256u
                );
            }
        } else {
            uint64_t rollings[3] = {r2, r3, r4};
            for (int ord = 0; ord < 3; ord++) {
                for (int h = 0; h < 8; h++) {
                    int p_idx = ord * 8 + h;
                    int64_t rid = (int64_t)(rollings[ord] % (uint64_t)primes[p_idx]) + offsets[p_idx];
                    if (rid < 0 || rid >= max_rows) {
                        if (heap_staged) { free(stage_ids); free(stage_bf16); }
                        return PT_ARGUMENT;
                    }
                    size_t out_r = (size_t)b * 24u + (size_t)p_idx;
                    stage_ids[out_r] = rid;
                    any_bad |= decode_engram_row_256(
                        w_base + (uint64_t)rid * 256ULL,
                        s_base + (uint64_t)rid * 8ULL,
                        stage_bf16 + out_r * 256u
                    );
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
    snprintf(sh->filename, sizeof(sh->filename), "%s", slash ? (slash + 1) : full_path);
    snprintf(sh->full_path, sizeof(sh->full_path), "%s", full_path);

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
        if (allow_delete) (void)posix_madvise((void *)sh->mmap_base, sh->file_size, POSIX_MADV_DONTNEED);
        munmap((void *)sh->mmap_base, sh->file_size);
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
            *out_ptr = sh->data_base + off0;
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
    int64_t C = w->max_comp_seq > 0 ? w->max_comp_seq : 2048;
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

PtStatus pt_deepseek_tpu_weights_destroy(PtDeepseekTpuWeights *w) {
    if (!w) return PT_OK;
    PtStatus first = PT_OK;
    for (int i = 0; i < PT_DS41_DECODE_NUM_ARGS; i++) {
        PtStatus st = pt_replicated_destroy(&w->slots[i]);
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
    return PT_OK;
}
static bool ds_tensor_needed_from_index(const char *canon, int64_t n_layers, bool skip_eng_proj) {
    if (strcmp(canon, "embed.weight") == 0 || strcmp(canon, "norm.weight") == 0 || strcmp(canon, "head.weight") == 0) {
        return true;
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

static void ds_dequant_f8_3d_to_bf16(const uint8_t *f8, const uint8_t *sc,
                                     int64_t n_slices, int64_t rows, int64_t cols,
                                     uint16_t *out_bf16) {
    pthread_once(&g_engram_lut_once, init_engram_lut_once);
    const size_t r_sz = (size_t)rows, c_sz = (size_t)cols;
    const size_t sr_sz = (size_t)((rows + 31) / 32);
    const size_t sc_sz = (size_t)((cols + 31) / 32);
    for (size_t s = 0; s < (size_t)n_slices; s++) {
        const uint8_t *f8_s = f8 + s * r_sz * c_sz;
        const uint8_t *sc_s = sc + s * sr_sz * sc_sz;
        uint16_t *dst_s = out_bf16 + s * r_sz * c_sz;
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
}

static PtStatus ds_upload_rep_f8_pair(PtDeepseekTpuWeights *w, int slot_f8, int slot_sc,
                                      uint8_t **f8_ptr, uint8_t **sc_ptr,
                                      const int64_t d_f8[3], const int64_t d_sc[3],
                                      const PtDeepseekTpuLoadOptions *opts,
                                      char *err, size_t err_cap) {
    if (opts && opts->bf16_dense) {
        size_t nelem = (size_t)d_f8[0] * (size_t)d_f8[1] * (size_t)d_f8[2];
        uint16_t *bf = (uint16_t *)malloc(nelem * sizeof(uint16_t));
        if (!bf) return PT_MEMORY;
        ds_dequant_f8_3d_to_bf16(*f8_ptr, *sc_ptr, d_f8[0], d_f8[1], d_f8[2], bf);
        free(*f8_ptr); *f8_ptr = NULL;
        free(*sc_ptr); *sc_ptr = NULL;
        PtStatus st = ds_upload_rep_slot(w, slot_f8, bf, PJRT_Buffer_Type_BF16, d_f8, 3, 2, opts, err, err_cap);
        free(bf);
        if (st != PT_OK) return st;
        uint8_t z = 0;
        int64_t d1[1] = {1};
        return ds_upload_rep_slot(w, slot_sc, &z, PJRT_Buffer_Type_U8, d1, 1, 1, opts, err, err_cap);
    }
    PtStatus st = ds_upload_rep_slot(w, slot_f8, *f8_ptr, PJRT_Buffer_Type_F8E4M3FN, d_f8, 3, 1, opts, err, err_cap);
    free(*f8_ptr); *f8_ptr = NULL;
    if (st == PT_OK) {
        st = ds_upload_rep_slot(w, slot_sc, *sc_ptr, PJRT_Buffer_Type_U8, d_sc, 3, 1, opts, err, err_cap);
    }
    free(*sc_ptr); *sc_ptr = NULL;
    return st;
}

static PtStatus ds_upload_tp_f8_pair(PtDeepseekTpuWeights *w, const DsStreamStage *stg,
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
            if (!bf_arr[u]) {
                for (size_t j = 0; j < u; j++) free(bf_arr[j]);
                return PT_MEMORY;
            }
            ds_dequant_f8_3d_to_bf16(f8_arr[u], sc_arr[u], d_f8[0], d_f8[1], d_f8[2], bf_arr[u]);
            free(f8_arr[u]); f8_arr[u] = NULL;
            free(sc_arr[u]); sc_arr[u] = NULL;
        }
        PtStatus st = ds_upload_tp_slot(w, stg, slot_f8, (void *const *)bf_arr, PJRT_Buffer_Type_BF16, d_f8, 3, 2, opts, err, err_cap);
        for (size_t u = 0; u < stg->n_utp; u++) free(bf_arr[u]);
        if (st != PT_OK) return st;
        uint8_t z = 0;
        int64_t d1[1] = {1};
        return ds_upload_rep_slot(w, slot_sc, &z, PJRT_Buffer_Type_U8, d1, 1, 1, opts, err, err_cap);
    }
    PtStatus st = ds_upload_tp_slot(w, stg, slot_f8, (void *const *)f8_arr, PJRT_Buffer_Type_F8E4M3FN, d_f8, 3, 1, opts, err, err_cap);
    for (size_t u = 0; u < stg->n_utp; u++) { free(f8_arr[u]); f8_arr[u] = NULL; }
    if (st == PT_OK) {
        st = ds_upload_tp_slot(w, stg, slot_sc, (void *const *)sc_arr, PJRT_Buffer_Type_U8, d_sc, 3, 1, opts, err, err_cap);
    }
    for (size_t u = 0; u < stg->n_utp; u++) { free(sc_arr[u]); sc_arr[u] = NULL; }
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
        (ep > 1 && (ep % tp != 0 || cfg->experts % ep != 0))) {
        ds_loader_err(err_buf, err_cap, "incompatible TP=%d / EP=%d sharding for DeepSeek-V4.1 dims", tp, ep);
        return PT_ARGUMENT;
    }

    DsStreamStage *stg = (DsStreamStage *)calloc(1, sizeof(DsStreamStage));
    if (!stg) return PT_MEMORY;
    stg->cfg = cfg;
    stg->tp_ways = tp;
    stg->ep_ways = ep;
    stg->num_replicas = reps;
    stg->n_local = (size_t)n_addr;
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
    out_w->kv_batch = opts->kv_batch > 0 ? opts->kv_batch : 1;
    out_w->sliding_window = opts->sliding_window > 0 ? opts->sliding_window : 128;
    out_w->max_comp_seq = opts->max_comp_seq > 0 ? opts->max_comp_seq : 2048;
    out_w->max_seq = opts->max_seq > 0 ? opts->max_seq : 8192;
    out_w->num_local_devs = stg->n_local;
    for (int k = 0; k < 4; k++) {
        const PtMemoryLayout *kl = ds_opt_layout(opts->param_layouts, opts->num_param_layouts, PT_DS41_ARG_WIN_KV + k);
        if (kl) out_w->kv_layouts[k] = *kl;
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
                        if (si >= 0 && ds_tensor_needed_from_index(canon, stg->L, skip_eng_proj)) {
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
    }

    /* Upload RoPE tables + all staged replicated / TP / EP slots + zeroed KV caches */
    if (st == PT_OK) {
        size_t rcnt = (size_t)out_w->max_seq * (size_t)stg->rd;
        float *r_win = (float *)malloc(rcnt * sizeof(float));
        float *r_yrn = (float *)malloc(rcnt * sizeof(float));
        if (!r_win || !r_yrn) {
            free(r_win); free(r_yrn);
            st = PT_MEMORY;
        } else {
            ds_precompute_yarn_rope_c(false, stg->rd, out_w->max_seq, r_win);
            ds_precompute_yarn_rope_c(true, stg->rd, out_w->max_seq, r_yrn);
            int64_t d_rp[2] = {out_w->max_seq, stg->rd};
            st = ds_upload_rep_slot(out_w, PT_DS41_ARG_ROPE_WIN_CS, r_win, PJRT_Buffer_Type_F32, d_rp, 2, 4, opts, err_buf, err_cap);
            if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_ROPE_YARN_CS, r_yrn, PJRT_Buffer_Type_F32, d_rp, 2, 4, opts, err_buf, err_cap);
            free(r_win); free(r_yrn);
        }
    }
    if (st == PT_OK) {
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

        if (st == PT_OK) st = ds_upload_rep_f8_pair(out_w, PT_DS41_ARG_ENG_WKV_F8, PT_DS41_ARG_ENG_WKV_SC, &stg->eng_wkv_f8, &stg->eng_wkv_sc, d10, d11, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_ENG_QKW, stg->eng_qkw, PJRT_Buffer_Type_F32, d12, 3, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_ATTN_FN, stg->hc_attn_fn, PJRT_Buffer_Type_F32, d13, 3, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_ATTN_SCALE, stg->hc_attn_scale, PJRT_Buffer_Type_F32, d14, 2, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_ATTN_BASE, stg->hc_attn_base, PJRT_Buffer_Type_F32, d15, 2, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_FFN_FN, stg->hc_ffn_fn, PJRT_Buffer_Type_F32, d13, 3, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_FFN_SCALE, stg->hc_ffn_scale, PJRT_Buffer_Type_F32, d14, 2, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_HC_FFN_BASE, stg->hc_ffn_base, PJRT_Buffer_Type_F32, d15, 2, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_ATTN_NORM_W, stg->attn_norm_w, PJRT_Buffer_Type_F32, d19, 2, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_f8_pair(out_w, PT_DS41_ARG_WQ_A_F8, PT_DS41_ARG_WQ_A_SC, &stg->wq_a_f8, &stg->wq_a_sc, d20, d21, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_Q_NORM_W, stg->q_norm_w, PJRT_Buffer_Type_F32, d22, 2, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_tp_f8_pair(out_w, stg, PT_DS41_ARG_WQ_B_F8, PT_DS41_ARG_WQ_B_SC, stg->wq_b_f8, stg->wq_b_sc, d23, d24, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_f8_pair(out_w, PT_DS41_ARG_WKV_F8, PT_DS41_ARG_WKV_SC, &stg->wkv_f8, &stg->wkv_sc, d25, d26, opts, err_buf, err_cap);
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
        if (st == PT_OK) st = ds_upload_tp_f8_pair(out_w, stg, PT_DS41_ARG_WO_B_F8, PT_DS41_ARG_WO_B_SC, stg->wo_b_f8, stg->wo_b_sc, d38, d39, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_FFN_NORM_W, stg->ffn_norm_w, PJRT_Buffer_Type_F32, d19, 2, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_MOE_GATE_W, stg->moe_gate_w, PJRT_Buffer_Type_BF16, d41, 3, 2, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_rep_slot(out_w, PT_DS41_ARG_MOE_GATE_B, stg->moe_gate_b, PJRT_Buffer_Type_F32, d42, 2, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_ep_slot(out_w, stg, PT_DS41_ARG_MOE_W1_P, stg->moe_w1_p, d43, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_ep_slot(out_w, stg, PT_DS41_ARG_MOE_W1_S, stg->moe_w1_s, d44, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_ep_slot(out_w, stg, PT_DS41_ARG_MOE_W3_P, stg->moe_w3_p, d43, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_ep_slot(out_w, stg, PT_DS41_ARG_MOE_W3_S, stg->moe_w3_s, d44, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_ep_slot(out_w, stg, PT_DS41_ARG_MOE_W2_P, stg->moe_w2_p, d47, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_ep_slot(out_w, stg, PT_DS41_ARG_MOE_W2_S, stg->moe_w2_s, d48, 4, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_tp_f8_pair(out_w, stg, PT_DS41_ARG_SH_W1_F8, PT_DS41_ARG_SH_W1_SC, stg->sh_w1_f8, stg->sh_w1_sc, d49, d50, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_tp_f8_pair(out_w, stg, PT_DS41_ARG_SH_W3_F8, PT_DS41_ARG_SH_W3_SC, stg->sh_w3_f8, stg->sh_w3_sc, d49, d50, opts, err_buf, err_cap);
        if (st == PT_OK) st = ds_upload_tp_f8_pair(out_w, stg, PT_DS41_ARG_SH_W2_F8, PT_DS41_ARG_SH_W2_SC, stg->sh_w2_f8, stg->sh_w2_sc, d53, d54, opts, err_buf, err_cap);
        if (st == PT_OK) st = pt_deepseek_tpu_reset_kv_caches(out_w);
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
