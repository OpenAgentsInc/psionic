/* Firm reason: 5 (shared C11 multi-LoRA LRU adapter pool, PEFT Safetensors + GGUF LoRA parser, CUDA-Graph-safe PsSlotLoraDesc/PsSlotLoraTable descriptors, and CPU SGMV reference for Qwen4 and Inkling). */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "psionic-sgmv-lora.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

/* ---- Mutex helpers ---- */

static inline void pool_lock(PsLoraAdapterPool *p) {
#ifdef _WIN32
    EnterCriticalSection(&p->lock);
#else
    pthread_mutex_lock(&p->lock);
#endif
}

static inline void pool_unlock(PsLoraAdapterPool *p) {
#ifdef _WIN32
    LeaveCriticalSection(&p->lock);
#else
    pthread_mutex_unlock(&p->lock);
#endif
}

/* ---- Portable file read / mmap helpers ---- */

static uint8_t *read_file_bytes(const char *path, size_t *out_len, char *err, size_t err_cap) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (err && err_cap) snprintf(err, err_cap, "cannot open %s: %s", path, strerror(errno));
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        if (err && err_cap) snprintf(err, err_cap, "fseek failed on %s", path);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0) {
        fclose(f);
        if (err && err_cap) snprintf(err, err_cap, "ftell failed on %s", path);
        return NULL;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(f);
        if (err && err_cap) snprintf(err, err_cap, "oom reading %s (%ld bytes)", path, sz);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        if (err && err_cap) snprintf(err, err_cap, "short read on %s", path);
        return NULL;
    }
    buf[sz] = 0;
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static uint64_t fnv1a_fingerprint(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)len;
    h *= 1099511628211ULL;
    size_t head = len < 65536u ? len : 65536u;
    for (size_t i = 0; i < head; i++) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    for (size_t i = head; i < len; i += 4096u) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

/* ---- Scalar float conversion helpers (F16, BF16, F32, Q8_0) ---- */

static inline uint16_t rd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t rd_le64(const uint8_t *p) {
    return (uint64_t)rd_le32(p) | ((uint64_t)rd_le32(p + 4) << 32);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f = 0.0f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            float v = (float)mant * (1.0f / 16777216.0f); /* 2^-24 */
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, 4);
    return f;
}

/* ---- Key normalization & site classification ---- */

static int ends_with_str(const char *s, size_t slen, const char *suf) {
    size_t flen = strlen(suf);
    return slen >= flen && memcmp(s + slen - flen, suf, flen) == 0;
}

static void normalize_lora_key(const char *raw, char *out_key, size_t out_cap,
                               int *is_a, int *is_b) {
    *is_a = 0;
    *is_b = 0;
    const char *p = raw;
    static const char *const prefixes[] = {
        "base_model.model.model.language_model.",
        "base_model.model.language_model.",
        "base_model.model.model.",
        "base_model.model.",
        "model.language_model.",
        "model."
    };
    for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); i++) {
        size_t plen = strlen(prefixes[i]);
        if (strncmp(p, prefixes[i], plen) == 0) {
            p += plen;
            break;
        }
    }
    size_t len = strlen(p);
    if (ends_with_str(p, len, ".lora_A.default.weight"))      { *is_a = 1; len -= 22; }
    else if (ends_with_str(p, len, ".lora_A.weight"))         { *is_a = 1; len -= 14; }
    else if (ends_with_str(p, len, ".weight.lora_a"))         { *is_a = 1; len -= 14; }
    else if (ends_with_str(p, len, ".lora_a"))                { *is_a = 1; len -= 7; }
    else if (ends_with_str(p, len, ".lora_B.default.weight")) { *is_b = 1; len -= 22; }
    else if (ends_with_str(p, len, ".lora_B.weight"))         { *is_b = 1; len -= 14; }
    else if (ends_with_str(p, len, ".weight.lora_b"))         { *is_b = 1; len -= 14; }
    else if (ends_with_str(p, len, ".lora_b"))                { *is_b = 1; len -= 7; }

    if (len >= out_cap) len = out_cap - 1;
    memcpy(out_key, p, len);
    out_key[len] = '\0';
}

static void classify_lora_key(const char *key, int32_t *out_layer, PsLoraSite *out_site) {
    *out_layer = -1;
    *out_site  = PS_LORA_SITE_UNKNOWN;

    /* Extract layer index from "layers.<N>." or "blk.<N>." */
    const char *lp = NULL;
    if (strncmp(key, "layers.", 7) == 0) lp = key + 7;
    else if (strncmp(key, "blk.", 4) == 0) lp = key + 4;
    else {
        const char *f1 = strstr(key, ".layers.");
        if (f1) lp = f1 + 8;
    }
    if (lp && isdigit((unsigned char)*lp)) {
        char *ep = NULL;
        long idx = strtol(lp, &ep, 10);
        if (ep != lp && idx >= 0 && idx < 256) *out_layer = (int32_t)idx;
    }

    /* Classify target projection site (Inkling + Qwen4) */
    if (strstr(key, "token_embd") || strstr(key, "embed_tokens") || strcmp(key, "embed") == 0) {
        *out_site = PS_LORA_SITE_TOKEN_EMBD;
    } else if (strcmp(key, "output") == 0 || strstr(key, "lm_head") || strstr(key, "unembed")) {
        *out_site = PS_LORA_SITE_OUTPUT;
    } else if (strstr(key, "in_proj_qkv") || strstr(key, "attn_qkv")) {
        *out_site = PS_LORA_SITE_GDN_QKV;
    } else if ((strstr(key, "out_proj") && strstr(key, "linear_attn")) || strstr(key, "ssm_out")) {
        *out_site = PS_LORA_SITE_GDN_OUT;
    } else if (strstr(key, "in_proj_z") || strstr(key, "attn_gate") || strstr(key, "gate_attn")) {
        *out_site = PS_LORA_SITE_ATTN_GATE;
    } else if (strstr(key, "attn_q") || strstr(key, "q_proj")) {
        *out_site = PS_LORA_SITE_ATTN_Q;
    } else if (strstr(key, "attn_k") || strstr(key, "k_proj")) {
        *out_site = PS_LORA_SITE_ATTN_K;
    } else if (strstr(key, "attn_v") || strstr(key, "v_proj")) {
        *out_site = PS_LORA_SITE_ATTN_V;
    } else if (strstr(key, "attn_r") || strstr(key, "r_proj") || strstr(key, "attn_rel")) {
        *out_site = PS_LORA_SITE_ATTN_R;
    } else if (strstr(key, "attn_output") || strstr(key, "o_proj")) {
        *out_site = PS_LORA_SITE_ATTN_OUTPUT;
    } else if (strstr(key, "ffn_gate_up_exps") || strstr(key, "w13_weight") || strstr(key, "gate_up_proj")) {
        *out_site = PS_LORA_SITE_FFN_GATE_UP_EXPS;
    } else if (strstr(key, "ffn_down_exps") || strstr(key, "w2_weight") || strstr(key, "down_proj")) {
        *out_site = PS_LORA_SITE_FFN_DOWN_EXPS;
    } else if (strstr(key, "attn_res") || strstr(key, "middle_cycle_cross_pass")) {
        *out_site = PS_LORA_SITE_ATTN_RES;
    }
}

/* ---- Lightweight JSON helpers for adapter_config.json & safetensors header ---- */

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *parse_json_string(const char *p, const char *end, char *dst, size_t dst_cap) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t out = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) {
            char e = *p++;
            switch (e) {
                case '"':  c = '"';  break;
                case '\\': c = '\\'; break;
                case '/':  c = '/';  break;
                case 'n':  c = '\n'; break;
                case 'r':  c = '\r'; break;
                case 't':  c = '\t'; break;
                default:   c = e;    break;
            }
        }
        if (dst && dst_cap > 0 && out + 1 < dst_cap) dst[out++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (dst && dst_cap > 0) dst[out] = '\0';
    return p + 1;
}

static const char *skip_json_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return parse_json_string(p, end, NULL, 0);
    if (*p == '{' || *p == '[') {
        char open_c = *p++, close_c = (open_c == '{') ? '}' : ']';
        int depth = 1;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = parse_json_string(p, end, NULL, 0);
                if (!p) return NULL;
                continue;
            }
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static int json_find_number_field(const char *json, const char *key, double *out) {
    char pat[96];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    char *ep = NULL;
    double v = strtod(p, &ep);
    if (ep == p) return 0;
    *out = v;
    return 1;
}

static int json_find_bool_field(const char *json, const char *key, int *out) {
    char pat[96];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != ':') return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (strncmp(p, "true", 4) == 0) { *out = 1; return 1; }
    if (strncmp(p, "false", 5) == 0) { *out = 0; return 1; }
    return 0;
}

/* ---- Adapter memory cleanup ---- */

static void free_adapter_contents(PsLoraAdapter *a) {
    if (!a) return;
    if (a->pairs) {
        for (int i = 0; i < a->n_pairs; i++) {
            free(a->pairs[i].a_f32);
            free(a->pairs[i].b_f32);
        }
        free(a->pairs);
    }
    memset(a, 0, sizeof *a);
}

/* ---- Pair staging helper ---- */

typedef struct {
    char       key[PS_LORA_KEY_MAX];
    int32_t    layer_idx;
    PsLoraSite site;
    int        has_a;
    int        has_b;
    int32_t    a_ndims;
    int64_t    a_shape[4];
    float     *a_f32;
    int32_t    b_ndims;
    int64_t    b_shape[4];
    float     *b_f32;
} StagedPair;

static StagedPair *find_or_add_pair(StagedPair **arr, int *count, int *cap, const char *key) {
    for (int i = 0; i < *count; i++) {
        if (strcmp((*arr)[i].key, key) == 0) return &(*arr)[i];
    }
    if (*count >= *cap) {
        int ncap = (*cap == 0) ? 32 : (*cap * 2);
        StagedPair *na = (StagedPair *)realloc(*arr, (size_t)ncap * sizeof(StagedPair));
        if (!na) return NULL;
        *arr = na;
        *cap = ncap;
    }
    StagedPair *sp = &(*arr)[(*count)++];
    memset(sp, 0, sizeof *sp);
    snprintf(sp->key, sizeof sp->key, "%s", key);
    classify_lora_key(key, &sp->layer_idx, &sp->site);
    return sp;
}

static void free_staged_pairs(StagedPair *arr, int count) {
    if (!arr) return;
    for (int i = 0; i < count; i++) {
        free(arr[i].a_f32);
        free(arr[i].b_f32);
    }
    free(arr);
}

static int finalize_staged_pairs(StagedPair *staged, int n_staged, PsLoraAdapter *out,
                                 char *err, size_t err_cap) {
    int valid = 0;
    for (int i = 0; i < n_staged; i++) {
        if (staged[i].has_a && staged[i].has_b) valid++;
    }
    if (valid == 0) {
        if (err && err_cap) snprintf(err, err_cap, "no complete LoRA (A,B) tensor pairs found");
        return 1;
    }
    out->pairs = (PsLoraPair *)calloc((size_t)valid, sizeof(PsLoraPair));
    if (!out->pairs) {
        if (err && err_cap) snprintf(err, err_cap, "oom allocating LoRA pairs");
        return 1;
    }
    int idx = 0;
    size_t total_b = 0;
    for (int i = 0; i < n_staged; i++) {
        StagedPair *sp = &staged[i];
        if (!sp->has_a || !sp->has_b) continue;
        int32_t n_exp = 1, rank = 0, in_dim = 0, out_dim = 0;
        if (sp->a_ndims == 2 && sp->b_ndims == 2) {
            /* Standard PEFT/Safetensors: A = [rank, in_dim], B = [out_dim, rank] */
            rank    = (int32_t)sp->a_shape[0];
            in_dim  = (int32_t)sp->a_shape[1];
            out_dim = (int32_t)sp->b_shape[0];
            if ((int32_t)sp->b_shape[1] != rank) {
                /* Fallback for transposed GGUF convention: A=[in_dim, rank], B=[rank, out_dim] */
                if ((int32_t)sp->a_shape[1] == (int32_t)sp->b_shape[0]) {
                    rank    = (int32_t)sp->a_shape[1];
                    in_dim  = (int32_t)sp->a_shape[0];
                    out_dim = (int32_t)sp->b_shape[1];
                } else {
                    if (err && err_cap) {
                        snprintf(err, err_cap, "LoRA rank mismatch for %s: A[%lld,%lld] vs B[%lld,%lld]",
                                 sp->key, (long long)sp->a_shape[0], (long long)sp->a_shape[1],
                                 (long long)sp->b_shape[0], (long long)sp->b_shape[1]);
                    }
                    return 1;
                }
            }
        } else if (sp->a_ndims == 3 && sp->b_ndims == 3) {
            /* Batched 3D MoE LoRA: A = [n_experts, rank, in_dim], B = [n_experts, out_dim, rank] */
            if (sp->a_shape[0] != sp->b_shape[0] || sp->a_shape[1] != sp->b_shape[2]) {
                if (err && err_cap) {
                    snprintf(err, err_cap, "3D MoE LoRA shape mismatch for %s", sp->key);
                }
                return 1;
            }
            n_exp   = (int32_t)sp->a_shape[0];
            rank    = (int32_t)sp->a_shape[1];
            in_dim  = (int32_t)sp->a_shape[2];
            out_dim = (int32_t)sp->b_shape[1];
        } else {
            if (err && err_cap) {
                snprintf(err, err_cap, "unsupported LoRA tensor rank (%d/%d) for %s",
                         sp->a_ndims, sp->b_ndims, sp->key);
            }
            return 1;
        }
        if (rank <= 0 || in_dim <= 0 || out_dim <= 0 || n_exp <= 0) {
            if (err && err_cap) snprintf(err, err_cap, "non-positive LoRA dims for %s", sp->key);
            return 1;
        }
        PsLoraPair *dst = &out->pairs[idx++];
        snprintf(dst->key, sizeof dst->key, "%s", sp->key);
        dst->layer_idx = sp->layer_idx;
        dst->site      = sp->site;
        dst->rank      = rank;
        dst->in_dim    = in_dim;
        dst->out_dim   = out_dim;
        dst->n_experts = n_exp;
        dst->a_f32     = sp->a_f32;
        dst->b_f32     = sp->b_f32;
        sp->a_f32      = NULL;
        sp->b_f32      = NULL;
        size_t nb = ((size_t)n_exp * (size_t)rank * (size_t)in_dim +
                     (size_t)n_exp * (size_t)out_dim * (size_t)rank) * sizeof(float);
        dst->bytes = nb;
        total_b += nb;
        if (out->rank == 0) out->rank = rank;
    }
    out->n_pairs     = idx;
    out->total_bytes = total_b;
    return 0;
}

/* ---- PEFT Safetensors LoRA loader ---- */

static int decode_st_tensor_f32(const char *dtype, const uint8_t *src, size_t nbytes,
                                uint64_t nelems, float **out_f32, char *err, size_t err_cap) {
    size_t elem_sz = 0;
    int kind = 0; /* 1=F32, 2=F16, 3=BF16 */
    if (strcmp(dtype, "F32") == 0)       { elem_sz = 4; kind = 1; }
    else if (strcmp(dtype, "F16") == 0)  { elem_sz = 2; kind = 2; }
    else if (strcmp(dtype, "BF16") == 0) { elem_sz = 2; kind = 3; }
    else {
        if (err && err_cap) snprintf(err, err_cap, "unsupported LoRA safetensors dtype: %s", dtype);
        return 1;
    }
    if (nelems == 0 || (uint64_t)nbytes != nelems * elem_sz) {
        if (err && err_cap) snprintf(err, err_cap, "LoRA tensor byte size mismatch (%zu vs %llu)", nbytes, (unsigned long long)(nelems * elem_sz));
        return 1;
    }
    float *buf = (float *)malloc((size_t)nelems * sizeof(float));
    if (!buf) {
        if (err && err_cap) snprintf(err, err_cap, "oom decoding LoRA tensor");
        return 1;
    }
    if (kind == 1) {
        memcpy(buf, src, nbytes);
    } else if (kind == 2) {
        for (uint64_t i = 0; i < nelems; i++) buf[i] = f16_to_f32(rd_le16(src + i * 2));
    } else {
        for (uint64_t i = 0; i < nelems; i++) buf[i] = bf16_to_f32(rd_le16(src + i * 2));
    }
    *out_f32 = buf;
    return 0;
}

static int load_peft_safetensors(const char *st_path, const char *cfg_path,
                                 PsLoraAdapter *out, char *err, size_t err_cap) {
    out->format     = PS_LORA_FMT_PEFT_SAFETENSORS;
    out->lora_alpha = 0.0f;
    out->rank       = 0;
    out->use_rslora = 0;
    out->base_scale = 1.0f;

    /* 1. Optional adapter_config.json (mirrors qwen4-tpu-serve.cc PeftLoraBundle) */
    if (cfg_path && cfg_path[0]) {
        size_t cfg_len = 0;
        uint8_t *cfg_buf = read_file_bytes(cfg_path, &cfg_len, NULL, 0);
        if (cfg_buf) {
            const char *js = (const char *)cfg_buf;
            double rv = 0.0, av = 0.0;
            int has_r = json_find_number_field(js, "r", &rv);
            int has_a = json_find_number_field(js, "lora_alpha", &av);
            int rs = 0, prefolded = 0;
            if (json_find_bool_field(js, "use_rslora", &rs)) out->use_rslora = rs;
            (void)json_find_bool_field(js, "scale_prefolded", &prefolded);
            if (has_r && rv > 0.0) {
                out->rank = (int32_t)llround(rv);
                out->lora_alpha = (float)(has_a ? av : rv);
                out->base_scale = prefolded
                    ? 1.0f
                    : (out->use_rslora
                        ? (float)((double)out->lora_alpha / sqrt((double)out->rank))
                        : (float)((double)out->lora_alpha / (double)out->rank));
            }
            free(cfg_buf);
        }
    }

    /* 2. Read & validate Safetensors file */
    size_t flen = 0;
    uint8_t *fbuf = read_file_bytes(st_path, &flen, err, err_cap);
    if (!fbuf) return 1;
    if (flen < 16u) {
        free(fbuf);
        if (err && err_cap) snprintf(err, err_cap, "truncated safetensors file: %s", st_path);
        return 1;
    }
    uint64_t hlen = rd_le64(fbuf);
    if (hlen == 0 || hlen > (64ULL * 1024ULL * 1024ULL) || 8ULL + hlen > (uint64_t)flen) {
        free(fbuf);
        if (err && err_cap) snprintf(err, err_cap, "invalid safetensors header length in %s", st_path);
        return 1;
    }
    out->fingerprint = fnv1a_fingerprint(fbuf, flen);
    const uint8_t *data_base = fbuf + 8u + hlen;
    size_t data_avail = flen - (size_t)(8u + hlen);

    const char *p = (const char *)(fbuf + 8u);
    const char *end = p + hlen;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') {
        free(fbuf);
        if (err && err_cap) snprintf(err, err_cap, "malformed safetensors JSON header");
        return 1;
    }
    p++;

    StagedPair *staged = NULL;
    int n_staged = 0, cap_staged = 0;
    int rc = 0;

    while (p < end) {
        p = skip_ws(p, end);
        if (p < end && *p == ',') { p++; continue; }
        if (p < end && *p == '}') { p++; break; }
        char tname[256];
        p = parse_json_string(p, end, tname, sizeof tname);
        if (!p) { rc = 1; break; }
        p = skip_ws(p, end);
        if (p >= end || *p != ':') { rc = 1; break; }
        p = skip_ws(p + 1, end);

        if (strcmp(tname, "__metadata__") == 0) {
            p = skip_json_value(p, end);
            if (!p) { rc = 1; break; }
            continue;
        }
        if (p >= end || *p != '{') { rc = 1; break; }
        p++;

        char dtype[32] = "";
        int64_t shape[4] = {0, 0, 0, 0};
        int ndims = 0;
        uint64_t off0 = 0, off1 = 0;
        int has_dtype = 0, has_shape = 0, has_offs = 0;

        while (p < end) {
            p = skip_ws(p, end);
            if (p < end && *p == ',') { p++; continue; }
            if (p < end && *p == '}') { p++; break; }
            char field[64];
            p = parse_json_string(p, end, field, sizeof field);
            if (!p) { rc = 1; break; }
            p = skip_ws(p, end);
            if (p >= end || *p != ':') { rc = 1; break; }
            p = skip_ws(p + 1, end);

            if (strcmp(field, "dtype") == 0) {
                p = parse_json_string(p, end, dtype, sizeof dtype);
                if (!p) { rc = 1; break; }
                has_dtype = 1;
            } else if (strcmp(field, "shape") == 0) {
                if (p >= end || *p != '[') { rc = 1; break; }
                p++;
                while (p < end) {
                    p = skip_ws(p, end);
                    if (p < end && *p == ',') { p++; continue; }
                    if (p < end && *p == ']') { p++; break; }
                    char *ep = NULL;
                    long long d = strtoll(p, &ep, 10);
                    if (ep == p || d <= 0 || ndims >= 4) { rc = 1; break; }
                    shape[ndims++] = (int64_t)d;
                    p = ep;
                }
                if (rc) break;
                has_shape = 1;
            } else if (strcmp(field, "data_offsets") == 0) {
                if (p >= end || *p != '[') { rc = 1; break; }
                p = skip_ws(p + 1, end);
                char *ep0 = NULL;
                unsigned long long v0 = strtoull(p, &ep0, 10);
                if (ep0 == p) { rc = 1; break; }
                p = skip_ws(ep0, end);
                if (p >= end || *p != ',') { rc = 1; break; }
                p = skip_ws(p + 1, end);
                char *ep1 = NULL;
                unsigned long long v1 = strtoull(p, &ep1, 10);
                if (ep1 == p) { rc = 1; break; }
                p = skip_ws(ep1, end);
                if (p >= end || *p != ']') { rc = 1; break; }
                p++;
                off0 = (uint64_t)v0;
                off1 = (uint64_t)v1;
                has_offs = 1;
            } else {
                p = skip_json_value(p, end);
                if (!p) { rc = 1; break; }
            }
        }
        if (rc) break;
        if (!has_dtype || !has_shape || !has_offs || off0 > off1 || off1 > (uint64_t)data_avail) {
            if (err && err_cap) snprintf(err, err_cap, "invalid safetensors entry for %s", tname);
            rc = 1;
            break;
        }

        int is_a = 0, is_b = 0;
        char norm[PS_LORA_KEY_MAX];
        normalize_lora_key(tname, norm, sizeof norm, &is_a, &is_b);
        if (!is_a && !is_b) continue;

        uint64_t nelems = 1;
        for (int d = 0; d < ndims; d++) nelems *= (uint64_t)shape[d];
        float *vals = NULL;
        if (decode_st_tensor_f32(dtype, data_base + off0, (size_t)(off1 - off0), nelems, &vals, err, err_cap) != 0) {
            rc = 1;
            break;
        }
        StagedPair *sp = find_or_add_pair(&staged, &n_staged, &cap_staged, norm);
        if (!sp) { free(vals); rc = 1; break; }
        if (is_a) {
            free(sp->a_f32);
            sp->a_f32 = vals;
            sp->a_ndims = ndims;
            memcpy(sp->a_shape, shape, sizeof shape);
            sp->has_a = 1;
        } else {
            free(sp->b_f32);
            sp->b_f32 = vals;
            sp->b_ndims = ndims;
            memcpy(sp->b_shape, shape, sizeof shape);
            sp->has_b = 1;
        }
    }

    free(fbuf);
    if (rc == 0) {
        rc = finalize_staged_pairs(staged, n_staged, out, err, err_cap);
    }
    free_staged_pairs(staged, n_staged);
    if (rc == 0 && out->lora_alpha <= 0.0f && out->rank > 0) {
        /* If no adapter_config.json was present, default alpha = rank => scale = 1.0 */
        out->lora_alpha = (float)out->rank;
        out->base_scale = 1.0f;
    }
    return rc;
}

/* ---- Minimal self-contained GGUF v2/v3 LoRA loader (F32 / F16 / BF16 / Q8_0) ---- */

typedef struct { const uint8_t *p; const uint8_t *end; } GgufR;

static int gr_u32(GgufR *r, uint32_t *v) {
    if ((size_t)(r->end - r->p) < 4) return 1;
    *v = rd_le32(r->p); r->p += 4; return 0;
}
static int gr_u64(GgufR *r, uint64_t *v) {
    if ((size_t)(r->end - r->p) < 8) return 1;
    *v = rd_le64(r->p); r->p += 8; return 0;
}
static int gr_str(GgufR *r, const char **s, uint64_t *len) {
    if (gr_u64(r, len) || *len > (uint64_t)(r->end - r->p)) return 1;
    *s = (const char *)r->p; r->p += *len; return 0;
}
static int gr_skip_val(GgufR *r, uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: if (r->end - r->p < 1) return 1; r->p += 1; return 0;
        case 2: case 3:         if (r->end - r->p < 2) return 1; r->p += 2; return 0;
        case 4: case 5: case 6: if (r->end - r->p < 4) return 1; r->p += 4; return 0;
        case 10: case 11: case 12: if (r->end - r->p < 8) return 1; r->p += 8; return 0;
        case 8: { const char *s; uint64_t n; return gr_str(r, &s, &n); }
        case 9: {
            uint32_t et = 0; uint64_t cnt = 0;
            if (gr_u32(r, &et) || gr_u64(r, &cnt)) return 1;
            for (uint64_t i = 0; i < cnt; i++) if (gr_skip_val(r, et)) return 1;
            return 0;
        }
        default: return 1;
    }
}

static int decode_gguf_lora_tensor(uint32_t gtype, const uint8_t *src, size_t avail,
                                   uint64_t nelems, float **out_f32, char *err, size_t err_cap) {
    float *buf = (float *)malloc((size_t)nelems * sizeof(float));
    if (!buf) {
        if (err && err_cap) snprintf(err, err_cap, "oom decoding GGUF LoRA tensor");
        return 1;
    }
    if (gtype == 0u) { /* F32 */
        if (nelems * 4u > avail) { free(buf); return 1; }
        memcpy(buf, src, (size_t)(nelems * 4u));
    } else if (gtype == 1u) { /* F16 */
        if (nelems * 2u > avail) { free(buf); return 1; }
        for (uint64_t i = 0; i < nelems; i++) buf[i] = f16_to_f32(rd_le16(src + i * 2));
    } else if (gtype == 30u) { /* BF16 */
        if (nelems * 2u > avail) { free(buf); return 1; }
        for (uint64_t i = 0; i < nelems; i++) buf[i] = bf16_to_f32(rd_le16(src + i * 2));
    } else if (gtype == 8u) { /* Q8_0 */
        if ((nelems % 32u) != 0 || (nelems / 32u) * 34u > avail) { free(buf); return 1; }
        uint64_t nb = nelems / 32u;
        for (uint64_t b = 0; b < nb; b++) {
            const uint8_t *blk = src + b * 34u;
            float d = f16_to_f32(rd_le16(blk));
            for (int j = 0; j < 32; j++) buf[b * 32u + (uint64_t)j] = d * (float)(int8_t)blk[2 + j];
        }
    } else {
        free(buf);
        if (err && err_cap) snprintf(err, err_cap, "unsupported GGUF LoRA tensor type %u", gtype);
        return 1;
    }
    *out_f32 = buf;
    return 0;
}

static int load_gguf_lora(const char *path, PsLoraAdapter *out, char *err, size_t err_cap) {
    out->format     = PS_LORA_FMT_GGUF;
    out->lora_alpha = 1.0f;
    out->rank       = 0;
    out->use_rslora = 0;
    out->base_scale = 1.0f;

    size_t flen = 0;
    uint8_t *fbuf = read_file_bytes(path, &flen, err, err_cap);
    if (!fbuf) return 1;
    out->fingerprint = fnv1a_fingerprint(fbuf, flen);

    GgufR r = { fbuf, fbuf + flen };
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (gr_u32(&r, &magic) || magic != 0x46554747u || gr_u32(&r, &ver) || (ver != 2 && ver != 3) ||
        gr_u64(&r, &n_tensors) || gr_u64(&r, &n_kv)) {
        free(fbuf);
        if (err && err_cap) snprintf(err, err_cap, "invalid GGUF LoRA header: %s", path);
        return 1;
    }

    uint64_t alignment = 32;
    int has_alpha = 0;
    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k = NULL; uint64_t kl = 0; uint32_t vt = 0;
        if (gr_str(&r, &k, &kl) || gr_u32(&r, &vt)) { free(fbuf); return 1; }
        if (kl == 17 && memcmp(k, "general.alignment", 17) == 0 && (vt == 4 || vt == 5)) {
            uint32_t a = 32; if (gr_u32(&r, &a)) { free(fbuf); return 1; }
            if (a > 0) alignment = a;
        } else if (kl == 18 && memcmp(k, "adapter.lora_alpha", 18) == 0 && vt == 6) {
            uint32_t bits = 0; if (gr_u32(&r, &bits)) { free(fbuf); return 1; }
            memcpy(&out->lora_alpha, &bits, 4);
            has_alpha = 1;
        } else {
            if (gr_skip_val(&r, vt)) { free(fbuf); return 1; }
        }
    }

    typedef struct { char name[256]; uint32_t nd, tt; uint64_t dims[4], off; } GgufTInfo;
    GgufTInfo *tinfo = (GgufTInfo *)calloc((size_t)n_tensors, sizeof(GgufTInfo));
    if (!tinfo) { free(fbuf); return 1; }
    for (uint64_t i = 0; i < n_tensors; i++) {
        const char *nm = NULL; uint64_t nl = 0;
        if (gr_str(&r, &nm, &nl) || gr_u32(&r, &tinfo[i].nd) || tinfo[i].nd > 4) {
            free(tinfo); free(fbuf); return 1;
        }
        size_t cp = nl < sizeof(tinfo[i].name) - 1 ? (size_t)nl : sizeof(tinfo[i].name) - 1;
        memcpy(tinfo[i].name, nm, cp);
        tinfo[i].name[cp] = '\0';
        for (uint32_t d = 0; d < tinfo[i].nd; d++) {
            if (gr_u64(&r, &tinfo[i].dims[d])) { free(tinfo); free(fbuf); return 1; }
        }
        if (gr_u32(&r, &tinfo[i].tt) || gr_u64(&r, &tinfo[i].off)) {
            free(tinfo); free(fbuf); return 1;
        }
    }
    uint64_t pos = (uint64_t)(r.p - fbuf);
    uint64_t data_off = (pos + alignment - 1u) & ~(alignment - 1u);

    StagedPair *staged = NULL;
    int n_staged = 0, cap_staged = 0;
    int rc = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        int is_a = 0, is_b = 0;
        char norm[PS_LORA_KEY_MAX];
        normalize_lora_key(tinfo[i].name, norm, sizeof norm, &is_a, &is_b);
        if (!is_a && !is_b) continue;
        uint64_t abs_off = data_off + tinfo[i].off;
        if (abs_off >= (uint64_t)flen) { rc = 1; break; }
        uint64_t nelems = 1;
        for (uint32_t d = 0; d < tinfo[i].nd; d++) nelems *= tinfo[i].dims[d];
        float *vals = NULL;
        if (decode_gguf_lora_tensor(tinfo[i].tt, fbuf + abs_off, flen - (size_t)abs_off,
                                    nelems, &vals, err, err_cap) != 0) {
            rc = 1; break;
        }
        StagedPair *sp = find_or_add_pair(&staged, &n_staged, &cap_staged, norm);
        if (!sp) { free(vals); rc = 1; break; }
        /* GGUF stores dims reversed (ne[0] fastest); reverse to row-major [outer, inner] */
        int64_t shape_rm[4] = {0, 0, 0, 0};
        for (uint32_t d = 0; d < tinfo[i].nd; d++) {
            shape_rm[d] = (int64_t)tinfo[i].dims[tinfo[i].nd - 1 - d];
        }
        if (is_a) {
            free(sp->a_f32);
            sp->a_f32 = vals;
            sp->a_ndims = (int32_t)tinfo[i].nd;
            memcpy(sp->a_shape, shape_rm, sizeof shape_rm);
            sp->has_a = 1;
        } else {
            free(sp->b_f32);
            sp->b_f32 = vals;
            sp->b_ndims = (int32_t)tinfo[i].nd;
            memcpy(sp->b_shape, shape_rm, sizeof shape_rm);
            sp->has_b = 1;
        }
    }
    free(tinfo);
    free(fbuf);
    if (rc == 0) {
        rc = finalize_staged_pairs(staged, n_staged, out, err, err_cap);
    }
    free_staged_pairs(staged, n_staged);
    if (rc == 0 && out->rank > 0) {
        out->base_scale = has_alpha ? (out->lora_alpha / (float)out->rank) : 1.0f;
    }
    return rc;
}

/* ---- Public Pool API ---- */

int ps_lora_pool_init(PsLoraAdapterPool *pool, size_t budget_bytes) {
    if (!pool) return 1;
    memset(pool, 0, sizeof *pool);
#ifdef _WIN32
    InitializeCriticalSection(&pool->lock);
#else
    if (pthread_mutex_init(&pool->lock, NULL) != 0) return 1;
#endif
    pool->budget_bytes = budget_bytes;
    for (int i = 0; i < PS_BATCH_MAX_SLOTS; i++) {
        pool->slot_adapter_idx[i] = -1;
        pool->slot_scale_mult[i]  = 1.0f;
    }
    pool->initialized = 1;
    return 0;
}

void ps_lora_pool_destroy(PsLoraAdapterPool *pool) {
    if (!pool || !pool->initialized) return;
    pool_lock(pool);
    for (int i = 0; i < PS_LORA_POOL_MAX; i++) {
        if (pool->entries[i].active) {
            if (pool->on_adapter_free) pool->on_adapter_free(&pool->entries[i], pool->on_adapter_free_ctx);
            free_adapter_contents(&pool->entries[i]);
        }
    }
    pool->used_bytes = 0;
    pool->initialized = 0;
    pool_unlock(pool);
#ifdef _WIN32
    DeleteCriticalSection(&pool->lock);
#else
    pthread_mutex_destroy(&pool->lock);
#endif
}

static int find_locked(PsLoraAdapterPool *pool, const char *adapter_id) {
    if (!adapter_id || !adapter_id[0]) return -1;
    for (int i = 0; i < PS_LORA_POOL_MAX; i++) {
        if (pool->entries[i].active && strcmp(pool->entries[i].id, adapter_id) == 0) {
            return i;
        }
    }
    return -1;
}

static int evict_one_lru_locked(PsLoraAdapterPool *pool) {
    int best = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < PS_LORA_POOL_MAX; i++) {
        if (pool->entries[i].active && pool->entries[i].ref_count == 0) {
            if (pool->entries[i].last_used_tick < oldest) {
                oldest = pool->entries[i].last_used_tick;
                best = i;
            }
        }
    }
    if (best < 0) return -1;
    size_t freed = pool->entries[best].total_bytes;
    if (pool->on_adapter_free) pool->on_adapter_free(&pool->entries[best], pool->on_adapter_free_ctx);
    free_adapter_contents(&pool->entries[best]);
    if (pool->used_bytes >= freed) pool->used_bytes -= freed;
    else pool->used_bytes = 0;
    pool->evictions++;
    return best;
}

int ps_lora_pool_load(PsLoraAdapterPool *pool, const char *adapter_id, const char *path,
                      int *out_pool_idx, char *err, size_t err_cap) {
    if (out_pool_idx) *out_pool_idx = -1;
    if (!pool || !pool->initialized || !adapter_id || !adapter_id[0] || !path || !path[0]) {
        if (err && err_cap) snprintf(err, err_cap, "invalid arguments to ps_lora_pool_load");
        return 1;
    }

    /* Fast path: check if already loaded under lock */
    pool_lock(pool);
    int existing = find_locked(pool, adapter_id);
    if (existing >= 0) {
        pool->entries[existing].last_used_tick = ++pool->tick;
        pool->cache_hits++;
        if (out_pool_idx) *out_pool_idx = existing;
        pool_unlock(pool);
        return 0;
    }
    pool->cache_misses++;
    pool_unlock(pool);

    /* Parse outside lock so active inference batches never stall on disk I/O */
    struct stat st;
    if (stat(path, &st) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "cannot stat LoRA path %s", path);
        return 1;
    }
    char data_path[PS_LORA_PATH_MAX + 64];
    char cfg_path[PS_LORA_PATH_MAX + 64];
    cfg_path[0] = '\0';
    int is_gguf = 0;

    if (S_ISDIR(st.st_mode)) {
        snprintf(data_path, sizeof data_path, "%s/adapter_model.safetensors", path);
        snprintf(cfg_path, sizeof cfg_path, "%s/adapter_config.json", path);
    } else {
        snprintf(data_path, sizeof data_path, "%s", path);
        /* Sniff GGUF magic vs Safetensors */
        FILE *f = fopen(path, "rb");
        uint8_t magic[4] = {0, 0, 0, 0};
        if (f) {
            if (fread(magic, 1, 4, f) == 4 && memcmp(magic, "GGUF", 4) == 0) is_gguf = 1;
            fclose(f);
        }
        if (!is_gguf) {
            const char *sl = strrchr(path, '/');
            if (sl) {
                size_t dlen = (size_t)(sl - path);
                if (dlen + 22 < sizeof cfg_path) {
                    memcpy(cfg_path, path, dlen);
                    snprintf(cfg_path + dlen, sizeof cfg_path - dlen, "/adapter_config.json");
                }
            } else {
                snprintf(cfg_path, sizeof cfg_path, "adapter_config.json");
            }
        }
    }

    PsLoraAdapter loaded;
    memset(&loaded, 0, sizeof loaded);
    int rc = is_gguf
        ? load_gguf_lora(data_path, &loaded, err, err_cap)
        : load_peft_safetensors(data_path, cfg_path, &loaded, err, err_cap);
    if (rc != 0) {
        free_adapter_contents(&loaded);
        return 1;
    }
    snprintf(loaded.id, sizeof loaded.id, "%s", adapter_id);
    snprintf(loaded.path, sizeof loaded.path, "%s", path);
    loaded.active = 1;

    /* Commit to pool with LRU eviction under lock */
    pool_lock(pool);
    existing = find_locked(pool, adapter_id);
    if (existing >= 0) {
        free_adapter_contents(&loaded);
        pool->entries[existing].last_used_tick = ++pool->tick;
        if (out_pool_idx) *out_pool_idx = existing;
        pool_unlock(pool);
        return 0;
    }
    if (pool->budget_bytes > 0 && loaded.total_bytes > pool->budget_bytes) {
        pool_unlock(pool);
        if (err && err_cap) {
            snprintf(err, err_cap, "LoRA %s (%zu bytes) exceeds pool budget (%zu bytes)",
                     adapter_id, loaded.total_bytes, pool->budget_bytes);
        }
        free_adapter_contents(&loaded);
        return 1;
    }
    while (pool->budget_bytes > 0 && pool->used_bytes + loaded.total_bytes > pool->budget_bytes) {
        if (evict_one_lru_locked(pool) < 0) {
            pool_unlock(pool);
            if (err && err_cap) {
                snprintf(err, err_cap, "LoRA pool budget exhausted and all resident adapters are pinned");
            }
            free_adapter_contents(&loaded);
            return 1;
        }
    }
    int free_idx = -1;
    for (int i = 0; i < PS_LORA_POOL_MAX; i++) {
        if (!pool->entries[i].active) { free_idx = i; break; }
    }
    if (free_idx < 0) {
        free_idx = evict_one_lru_locked(pool);
        if (free_idx < 0) {
            pool_unlock(pool);
            if (err && err_cap) snprintf(err, err_cap, "LoRA pool full (%d) and all entries pinned", PS_LORA_POOL_MAX);
            free_adapter_contents(&loaded);
            return 1;
        }
    }
    loaded.last_used_tick = ++pool->tick;
    pool->entries[free_idx] = loaded;
    pool->used_bytes += loaded.total_bytes;
    if (out_pool_idx) *out_pool_idx = free_idx;
    pool_unlock(pool);
    return 0;
}

int ps_lora_pool_unload(PsLoraAdapterPool *pool, const char *adapter_id) {
    if (!pool || !pool->initialized || !adapter_id || !adapter_id[0]) return 1;
    pool_lock(pool);
    int idx = find_locked(pool, adapter_id);
    if (idx < 0) {
        pool_unlock(pool);
        return 1;
    }
    if (pool->entries[idx].ref_count > 0) {
        pool_unlock(pool);
        return 2; /* Pinned by active batch slot */
    }
    size_t freed = pool->entries[idx].total_bytes;
    if (pool->on_adapter_free) pool->on_adapter_free(&pool->entries[idx], pool->on_adapter_free_ctx);
    free_adapter_contents(&pool->entries[idx]);
    if (pool->used_bytes >= freed) pool->used_bytes -= freed;
    else pool->used_bytes = 0;
    pool_unlock(pool);
    return 0;
}

int ps_lora_pool_find(PsLoraAdapterPool *pool, const char *adapter_id) {
    if (!pool || !pool->initialized || !adapter_id || !adapter_id[0]) return -1;
    pool_lock(pool);
    int idx = find_locked(pool, adapter_id);
    if (idx >= 0) pool->entries[idx].last_used_tick = ++pool->tick;
    pool_unlock(pool);
    return idx;
}

int ps_lora_pool_list_warm(PsLoraAdapterPool *pool, char (*out_ids)[PS_LORA_ID_MAX], int max_out) {
    if (!pool || !pool->initialized || max_out < 0) return 0;
    pool_lock(pool);
    int n = 0;
    for (int i = 0; i < PS_LORA_POOL_MAX; i++) {
        if (pool->entries[i].active) {
            if (out_ids && n < max_out) {
                snprintf(out_ids[n], PS_LORA_ID_MAX, "%s", pool->entries[i].id);
            }
            n++;
        }
    }
    pool_unlock(pool);
    return (out_ids && n > max_out) ? max_out : n;
}

int ps_lora_pool_pin_slot(PsLoraAdapterPool *pool, int batch_slot,
                          const char *adapter_id, float scale_mult) {
    if (!pool || !pool->initialized || batch_slot < 0 || batch_slot >= PS_BATCH_MAX_SLOTS) return 1;
    pool_lock(pool);
    int prev = pool->slot_adapter_idx[batch_slot];
    if (prev >= 0 && prev < PS_LORA_POOL_MAX && pool->entries[prev].active && pool->entries[prev].ref_count > 0) {
        pool->entries[prev].ref_count--;
    }
    pool->slot_adapter_idx[batch_slot] = -1;
    pool->slot_scale_mult[batch_slot]  = 1.0f;

    if (adapter_id && adapter_id[0]) {
        int idx = find_locked(pool, adapter_id);
        if (idx < 0) {
            pool_unlock(pool);
            return 1;
        }
        pool->entries[idx].ref_count++;
        pool->entries[idx].last_used_tick  = ++pool->tick;
        pool->slot_adapter_idx[batch_slot] = idx;
        pool->slot_scale_mult[batch_slot]  = (scale_mult > 0.0f) ? scale_mult : 1.0f;
    }
    pool_unlock(pool);
    return 0;
}

static void populate_desc_from_pair(PsSlotLoraDesc *d, const PsLoraPair *pr,
                                    float scale, int use_device_ptrs) {
    if (use_device_ptrs && (pr->a_dev_ptr == 0 || pr->b_dev_ptr == 0)) {
        memset(d, 0, sizeof *d);
        return;
    }
    d->a_ptr   = use_device_ptrs ? pr->a_dev_ptr : (uint64_t)(uintptr_t)pr->a_f32;
    d->b_ptr   = use_device_ptrs ? pr->b_dev_ptr : (uint64_t)(uintptr_t)pr->b_f32;
    d->rank    = pr->rank;
    d->in_dim  = pr->in_dim;
    d->out_dim = pr->out_dim;
    d->scale   = scale;
}

int ps_lora_pool_build_slot_table(PsLoraAdapterPool *pool, int layer_idx, PsLoraSite site,
                                  int n_slots, int use_device_ptrs, PsSlotLoraTable *out_table) {
    if (!pool || !pool->initialized || !out_table || n_slots < 0 || n_slots > PS_BATCH_MAX_SLOTS) return 1;
    memset(out_table, 0, sizeof *out_table);
    out_table->n_slots = n_slots;
    pool_lock(pool);
    for (int s = 0; s < n_slots; s++) {
        int aidx = pool->slot_adapter_idx[s];
        if (aidx < 0 || aidx >= PS_LORA_POOL_MAX || !pool->entries[aidx].active) continue;
        const PsLoraAdapter *ad = &pool->entries[aidx];
        float eff_scale = ad->base_scale * pool->slot_scale_mult[s];
        if (eff_scale == 0.0f) continue;
        for (int p = 0; p < ad->n_pairs; p++) {
            if (ad->pairs[p].layer_idx == layer_idx && ad->pairs[p].site == site) {
                populate_desc_from_pair(&out_table->slots[s], &ad->pairs[p], eff_scale, use_device_ptrs);
                break;
            }
        }
    }
    pool_unlock(pool);
    return 0;
}

int ps_lora_pool_build_slot_table_by_key(PsLoraAdapterPool *pool, const char *norm_key,
                                         int n_slots, int use_device_ptrs, PsSlotLoraTable *out_table) {
    if (!pool || !pool->initialized || !norm_key || !out_table || n_slots < 0 || n_slots > PS_BATCH_MAX_SLOTS) return 1;
    memset(out_table, 0, sizeof *out_table);
    out_table->n_slots = n_slots;
    pool_lock(pool);
    for (int s = 0; s < n_slots; s++) {
        int aidx = pool->slot_adapter_idx[s];
        if (aidx < 0 || aidx >= PS_LORA_POOL_MAX || !pool->entries[aidx].active) continue;
        const PsLoraAdapter *ad = &pool->entries[aidx];
        float eff_scale = ad->base_scale * pool->slot_scale_mult[s];
        if (eff_scale == 0.0f) continue;
        for (int p = 0; p < ad->n_pairs; p++) {
            if (strcmp(ad->pairs[p].key, norm_key) == 0) {
                populate_desc_from_pair(&out_table->slots[s], &ad->pairs[p], eff_scale, use_device_ptrs);
                break;
            }
        }
    }
    pool_unlock(pool);
    return 0;
}

int ps_lora_pool_build_table_for_ids(PsLoraAdapterPool *pool, int layer_idx, PsLoraSite site,
                                     const char *const *slot_adapter_ids,
                                     const float *slot_scale_mults,
                                     int n_slots, int use_device_ptrs,
                                     PsSlotLoraTable *out_table) {
    if (!pool || !pool->initialized || !out_table || n_slots < 0 || n_slots > PS_BATCH_MAX_SLOTS) return 1;
    memset(out_table, 0, sizeof *out_table);
    out_table->n_slots = n_slots;
    if (!slot_adapter_ids || n_slots == 0) return 0;
    pool_lock(pool);
    for (int s = 0; s < n_slots; s++) {
        const char *aid = slot_adapter_ids[s];
        if (!aid || !aid[0]) continue;
        int aidx = find_locked(pool, aid);
        if (aidx < 0 || aidx >= PS_LORA_POOL_MAX || !pool->entries[aidx].active) continue;
        const PsLoraAdapter *ad = &pool->entries[aidx];
        float mult = (slot_scale_mults && slot_scale_mults[s] > 0.0f) ? slot_scale_mults[s] : 1.0f;
        float eff_scale = ad->base_scale * mult;
        if (eff_scale == 0.0f) continue;
        for (int p = 0; p < ad->n_pairs; p++) {
            if (ad->pairs[p].layer_idx == layer_idx && ad->pairs[p].site == site) {
                populate_desc_from_pair(&out_table->slots[s], &ad->pairs[p], eff_scale, use_device_ptrs);
                break;
            }
        }
    }
    pool_unlock(pool);
    return 0;
}

/* ---- Exact CPU Reference SGMV ---- */

int ps_sgmv_lora_apply_cpu(const PsSlotLoraTable *table, const float *x, float *y,
                           int n_slots, int in_dim, int out_dim) {
    if (!table || !x || !y || n_slots < 0 || n_slots > PS_BATCH_MAX_SLOTS || in_dim <= 0 || out_dim <= 0) {
        return 1;
    }
    double h_stack[256];
    for (int s = 0; s < n_slots; s++) {
        const PsSlotLoraDesc *d = &table->slots[s];
        /* Zero-op fast path: base model slot or inactive site */
        if (d->scale == 0.0f || d->rank <= 0 || d->a_ptr == 0 || d->b_ptr == 0) continue;
        if (d->in_dim != in_dim || d->out_dim != out_dim) return 1;

        const float *A = (const float *)(uintptr_t)d->a_ptr;
        const float *B = (const float *)(uintptr_t)d->b_ptr;
        const float *xs = x + (size_t)s * (size_t)in_dim;
        float       *ys = y + (size_t)s * (size_t)out_dim;
        int r = d->rank;
        double *h = (r <= 256) ? h_stack : (double *)malloc((size_t)r * sizeof(double));
        if (!h) return 1;

        /* h[k] = sum_i A[k, i] * x[s, i] */
        for (int k = 0; k < r; k++) {
            const float *arow = A + (size_t)k * (size_t)in_dim;
            double acc = 0.0;
            for (int i = 0; i < in_dim; i++) {
                acc += (double)arow[i] * (double)xs[i];
            }
            h[k] = acc;
        }
        /* y[s, o] += scale * sum_k B[o, k] * h[k] */
        double sc = (double)d->scale;
        for (int o = 0; o < out_dim; o++) {
            const float *brow = B + (size_t)o * (size_t)r;
            double acc = 0.0;
            for (int k = 0; k < r; k++) {
                acc += (double)brow[k] * h[k];
            }
            ys[o] = (float)((double)ys[o] + sc * acc);
        }
        if (h != h_stack) free(h);
    }
    return 0;
}
