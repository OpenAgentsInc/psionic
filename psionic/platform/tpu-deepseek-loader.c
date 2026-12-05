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
