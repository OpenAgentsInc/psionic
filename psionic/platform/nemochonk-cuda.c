/* Firm reason: 5 (NVIDIA CUDA + hybrid AVX-VNNI/AVX2 DDR5 safetensors runtime for Mistral 5 NemoChonk;
   compute kernels emitted from psionic/lib/nemochonk/cuda-kernels.coax, #authority pattern/budget in config.coax) */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include "nemochonk-metal.h"

#ifndef NC_METAL_SERVE_ONLY

#include "cuda-host.h"
#include "cuda-cc-worker.h"
#include "nemochonk-config-gen.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#define NC_MAX_SHARDS    32
#define NC_MAX_EXPERTS   512
#define NC_MAX_BLOCKS    128
#define NC_ARGMAX_BLOCKS 128
#define NC_MQA_SPLITS    32
#define NC_MAX_WORKERS   64

typedef coax_t_NcBlock        NcBlock;
typedef coax_t_NcPattern      NcPattern;
typedef coax_t_NcConfig       NcConfig;
typedef coax_t_NcMemoryBudget NcMemoryBudget;

enum {
    NK_QUANT_BF16_Q8S = 0,
    NK_QUANT_BF16_Q4S,
    NK_QUANT_BF16_IQ4S,
    NK_QUANT_MXFP4_IQ4S,
    NK_QUANT_ACT_Q8_STRIDED,
    NK_PACK_BF16_U32,
    NK_Q8S_PROJ_NB,
    NK_Q4S_PROJ_NB,
    NK_IQ4S_PROJ_NB,
    NK_MMA_32X64,
    NK_EMBED_BF16,
    NK_WIDE_READ_RMSNORM_EX,
    NK_WIDE_WRITE_EX,
    NK_WIDE_WRITE_READ_EX,
    NK_WIDE_READOUT_RAW,
    NK_CLAMPED_RELU2,
    NK_COPY_F32,
    NK_RMSNORM_BF16,
    NK_MTP_FUSE_IN,
    NK_ADD_RMSNORM_BF16,
    NK_ADD2_RMSNORM_BF16,
    NK_GDP_CONV_SILU_STRIDED,
    NK_GDP_RECUR_STRIDED,
    NK_GDP_OUT_NORM_STRIDED,
    NK_GDP_RESTORE_VRING,
    NK_LAYERNORM_STRIDED,
    NK_MQA_KV_STORE_BF16,
    NK_DSA_SCORES_WARP,
    NK_DSA_TOPK,
    NK_MQA_ATTN_SPLIT,
    NK_MQA_ATTN_REDUCE,
    NK_MOE_ROUTE_PLAN_NB,
    NK_MOE_IQ4S_DP4A_NB,
    NK_MOE_COMBINE_RMSNORM,
    NK_MOE_PREFILL_PLAN,
    NK_MM_MOE_IQ4S_GROUPED,
    NK_ARGMAX_S1,
    NK_ARGMAX_S2,
    NK_COUNT
};

static const char *const G_NK_NAMES[NK_COUNT] = {
    "nc_quant_bf16_q8s",
    "nc_quant_bf16_q4s",
    "nc_quant_bf16_iq4s",
    "nc_quant_mxfp4_iq4s",
    "nc_quant_act_q8_strided",
    "nc_pack_bf16_u32",
    "nc_q8s_proj_nb",
    "nc_q4s_proj_nb",
    "nc_iq4s_proj_nb",
    "nc_mma_32x64",
    "nc_embed_bf16",
    "nc_wide_read_rmsnorm_ex",
    "nc_wide_write_ex",
    "nc_wide_write_read_ex",
    "nc_wide_readout_raw",
    "nc_clamped_relu2_inplace",
    "nc_copy_f32",
    "nc_rmsnorm_bf16",
    "nc_mtp_fuse_in",
    "nc_add_rmsnorm_bf16",
    "nc_add2_rmsnorm_bf16",
    "nc_gdp_conv_silu_strided",
    "nc_gdp_recur_strided",
    "nc_gdp_out_norm_strided",
    "nc_gdp_restore_vring",
    "nc_layernorm_strided",
    "nc_mqa_kv_store_bf16",
    "nc_dsa_scores_warp",
    "nc_dsa_topk",
    "nc_mqa_attn_split",
    "nc_mqa_attn_reduce",
    "nc_moe_route_plan_nb",
    "nc_moe_iq4s_dp4a_nb",
    "nc_moe_combine_rmsnorm",
    "nc_moe_prefill_plan",
    "nc_mm_moe_iq4s_grouped",
    "nc_argmax_s1",
    "nc_argmax_s2"
};

/* ---- Lightweight Safetensors Tensor Table ---- */
typedef struct {
    char   *name;
    int     shard;
    int64_t byte_off;
    int64_t byte_len;
    int64_t dims[4];
    int     ndims;
    int     dtype; /* 0=BF16, 1=F32, 2=U8, 3=other */
} NcTensor;

typedef struct {
    NcTensor *items;
    int       count;
    int       cap;
    int      *ht_slots;
    int       ht_mask;
} NcTensorMap;

static uint64_t nc_fnv1a(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (; *s; s++) {
        h ^= (uint8_t)*s;
        h *= 1099511628211ULL;
    }
    return h;
}

static void nc_tmap_free(NcTensorMap *m) {
    if (!m) return;
    for (int i = 0; i < m->count; i++) free(m->items[i].name);
    free(m->items);
    free(m->ht_slots);
    memset(m, 0, sizeof(*m));
}

static int nc_tmap_rebuild_ht(NcTensorMap *m, int new_size) {
    int sz = 1024;
    while (sz < new_size * 2) sz <<= 1;
    int *slots = (int *)calloc((size_t)sz, sizeof(int));
    if (!slots) return -1;
    int mask = sz - 1;
    for (int i = 0; i < m->count; i++) {
        uint64_t h = nc_fnv1a(m->items[i].name) & (uint64_t)mask;
        while (slots[h]) h = (h + 1) & (uint64_t)mask;
        slots[h] = i + 1;
    }
    free(m->ht_slots);
    m->ht_slots = slots;
    m->ht_mask = mask;
    return 0;
}

static int nc_tmap_add(NcTensorMap *m, const NcTensor *t) {
    if (m->count >= m->cap) {
        int ncap = m->cap ? m->cap * 2 : 8192;
        NcTensor *ni = (NcTensor *)realloc(m->items, (size_t)ncap * sizeof(NcTensor));
        if (!ni) return -1;
        m->items = ni;
        m->cap = ncap;
    }
    m->items[m->count++] = *t;
    return 0;
}

static const NcTensor *nc_tmap_find(const NcTensorMap *m, const char *name) {
    if (!m->ht_slots) return NULL;
    uint64_t h = nc_fnv1a(name) & (uint64_t)m->ht_mask;
    while (m->ht_slots[h]) {
        int idx = m->ht_slots[h] - 1;
        if (strcmp(m->items[idx].name, name) == 0) return &m->items[idx];
        h = (h + 1) & (uint64_t)m->ht_mask;
    }
    return NULL;
}

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *parse_json_str(const char *p, const char *end, char *out, size_t cap) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) c = *p++;
        if (out && n + 1 < cap) out[n++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (out && cap > 0) out[n] = '\0';
    return p + 1;
}

static const char *skip_json_val(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return parse_json_str(p, end, NULL, 0);
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = parse_json_str(p, end, NULL, 0);
                if (!p) return NULL;
                continue;
            }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
    return p;
}

static const char *parse_i64(const char *p, const char *end, int64_t *out) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    char *ep = NULL;
    long long v = strtoll(p, &ep, 10);
    if (ep == p || ep > end) return NULL;
    *out = (int64_t)v;
    return ep;
}

static int parse_safetensors_header(const uint8_t *base, size_t file_size, int shard_idx,
                                    NcTensorMap *tmap, char *err, size_t err_cap) {
    if (file_size < 16) {
        if (err) snprintf(err, err_cap, "safetensors shard %d too small", shard_idx);
        return -1;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, base, 8);
    if (hlen == 0 || 8 + hlen > file_size) {
        if (err) snprintf(err, err_cap, "safetensors shard %d invalid header length %llu", shard_idx, (unsigned long long)hlen);
        return -1;
    }
    const char *p = (const char *)(base + 8);
    const char *end = p + hlen;
    int64_t data_base = (int64_t)(8 + hlen);

    p = skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;
    char key[256], fkey[64], dstr[32];
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { p++; continue; }
        p = parse_json_str(p, end, key, sizeof(key));
        if (!p) return -1;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return -1;
        p++;
        p = skip_ws(p, end);
        if (strcmp(key, "__metadata__") == 0) {
            p = skip_json_val(p, end);
            if (!p) return -1;
            continue;
        }
        if (p >= end || *p != '{') return -1;
        p++;
        NcTensor t;
        memset(&t, 0, sizeof(t));
        t.shard = shard_idx;
        t.dtype = 3;
        int64_t off0 = -1, off1 = -1;
        while (p < end) {
            p = skip_ws(p, end);
            if (p >= end) return -1;
            if (*p == '}') { p++; break; }
            if (*p == ',') { p++; continue; }
            p = parse_json_str(p, end, fkey, sizeof(fkey));
            if (!p) return -1;
            p = skip_ws(p, end);
            if (p >= end || *p != ':') return -1;
            p++;
            p = skip_ws(p, end);
            if (strcmp(fkey, "dtype") == 0) {
                p = parse_json_str(p, end, dstr, sizeof(dstr));
                if (!p) return -1;
                if (strcmp(dstr, "BF16") == 0) t.dtype = 0;
                else if (strcmp(dstr, "F32") == 0) t.dtype = 1;
                else if (strcmp(dstr, "U8") == 0) t.dtype = 2;
                else t.dtype = 3;
            } else if (strcmp(fkey, "shape") == 0) {
                if (p >= end || *p != '[') return -1;
                p++;
                while (p < end) {
                    p = skip_ws(p, end);
                    if (*p == ']') { p++; break; }
                    if (*p == ',') { p++; continue; }
                    int64_t dv = 0;
                    p = parse_i64(p, end, &dv);
                    if (!p) return -1;
                    if (t.ndims < 4) t.dims[t.ndims++] = dv;
                }
            } else if (strcmp(fkey, "data_offsets") == 0) {
                if (p >= end || *p != '[') return -1;
                p++;
                p = parse_i64(p, end, &off0); if (!p) return -1;
                p = skip_ws(p, end); if (p < end && *p == ',') p++;
                p = parse_i64(p, end, &off1); if (!p) return -1;
                p = skip_ws(p, end);
                if (p >= end || *p != ']') return -1;
                p++;
            } else {
                p = skip_json_val(p, end);
                if (!p) return -1;
            }
        }
        if (off0 >= 0 && off1 >= off0) {
            t.byte_off = data_base + off0;
            t.byte_len = off1 - off0;
            t.name = strdup(key);
            if (!t.name || nc_tmap_add(tmap, &t) != 0) return -1;
        }
    }
    return 0;
}

static char *read_whole_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (len_out) *len_out = got;
    return buf;
}

static int json_find_str(const char *json, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == ':' || *p == '\n' || *p == '\r')) p++;
    if (*p != '"') return -1;
    p++;
    size_t n = 0;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\' && *p) c = *p++;
        if (n + 1 < cap) out[n++] = c;
    }
    out[n] = '\0';
    return 0;
}

static int json_find_num(const char *json, const char *key, double *out) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == ':' || *p == '\n' || *p == '\r')) p++;
    char *ep = NULL;
    double v = strtod(p, &ep);
    if (ep == p) return -1;
    *out = v;
    return 0;
}

/* ---- OCP MXFP4 Scale LUT & Multi-Threaded AVX-VNNI DDR5 Expert Pool ---- */
static float G_UE8M0_HALF[256];
static int   G_HAS_AVXVNNI = 0;

static void init_mxfp4_tables(void) {
    union { uint32_t u; float f; } cv;
    cv.u = 0x00200000u;
    G_UE8M0_HALF[0] = cv.f;
    for (uint32_t e = 1; e < 255; e++) {
        cv.u = e << 23;
        G_UE8M0_HALF[e] = 0.5f * cv.f;
    }
    G_UE8M0_HALF[255] = 0.0f;
#if defined(__x86_64__) && defined(__GNUC__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("avxvnni")) {
        G_HAS_AVXVNNI = 1;
    }
#endif
}

static inline float cpu_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float z = x / clamp_scale;
    float t;
    if (z > 10.0f) t = 1.0f;
    else if (z < -10.0f) t = -1.0f;
    else {
        float e2 = expf(2.0f * z);
        t = (e2 - 1.0f) / (e2 + 1.0f);
    }
    float c = clamp_scale * t;
    return c * c;
}

static inline void quantize_block32_deint(const float *src, int8_t *dst_q8, int32_t *dst_sum12, float *dst_sc) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    float sc = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t s = 0;
    for (int j = 0; j < 16; j++) {
        float v0 = src[2 * j] * inv;
        float v1 = src[2 * j + 1] * inv;
        int q0 = (v0 >= 0.0f) ? (int)(v0 + 0.5f) : -(int)(-v0 + 0.5f);
        int q1 = (v1 >= 0.0f) ? (int)(v1 + 0.5f) : -(int)(-v1 + 0.5f);
        if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
        dst_q8[j]      = (int8_t)q0;
        dst_q8[16 + j] = (int8_t)q1;
        s += q0 + q1;
    }
    *dst_sum12 = s * 12;
    *dst_sc    = sc;
}

static void mxfp4_dot_multi_scalar(const uint8_t *w_row, const uint8_t *s_row, int cols,
                                   int n_vec, const int8_t *const *xq_ptrs,
                                   const int32_t *const *xsum12_ptrs, const float *const *xsc_ptrs,
                                   float *out_vals) {
    static const int E2M1_X2[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
    int n_blk = cols >> 5;
    for (int v = 0; v < n_vec; v++) out_vals[v] = 0.0f;
    for (int b = 0; b < n_blk; b++) {
        float wsc = G_UE8M0_HALF[s_row[b]];
        const uint8_t *wb = w_row + (size_t)b * 16u;
        for (int v = 0; v < n_vec; v++) {
            const int8_t *xq = xq_ptrs[v] + (size_t)b * 32u;
            int32_t dot = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t byte = wb[j];
                dot += E2M1_X2[byte & 15] * (int32_t)xq[j];
                dot += E2M1_X2[byte >> 4] * (int32_t)xq[16 + j];
            }
            (void)xsum12_ptrs;
            out_vals[v] += (float)dot * wsc * xsc_ptrs[v][b];
        }
    }
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma,avxvnni")))
static void mxfp4_dot_multi_vnni(const uint8_t *w_row, const uint8_t *s_row, int cols,
                                 int n_vec, const int8_t *const *xq_ptrs,
                                 const int32_t *const *xsum12_ptrs, const float *const *xsc_ptrs,
                                 float *out_vals) {
    const __m256i lut = _mm256_setr_epi8(
        12,13,14,15,16,18,20,24, 12,11,10,9,8,6,4,0,
        12,13,14,15,16,18,20,24, 12,11,10,9,8,6,4,0);
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m256i zero   = _mm256_setzero_si256();
    int n_blk4 = cols >> 7; /* cols / 128 */

    if (n_vec == 1) {
        const int8_t  *xq0  = xq_ptrs[0];
        const int32_t *xs12 = xsum12_ptrs[0];
        const float   *xsc0 = xsc_ptrs[0];
        __m128 facc0 = _mm_setzero_ps();
        for (int g = 0; g < n_blk4; g++) {
            int b = g * 4;
            const uint8_t *wb = w_row + (size_t)b * 16u;
            __m128i r0 = _mm_loadu_si128((const __m128i *)(wb + 0));
            __m128i r1 = _mm_loadu_si128((const __m128i *)(wb + 16));
            __m128i r2 = _mm_loadu_si128((const __m128i *)(wb + 32));
            __m128i r3 = _mm_loadu_si128((const __m128i *)(wb + 48));
            __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), mask0f));
            __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), mask0f));
            __m256i w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), mask0f));
            __m256i w3 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), mask0f));

            const int8_t *xp = xq0 + (size_t)b * 32u;
            __m256i p0 = _mm256_dpbusd_avx_epi32(zero, w0, _mm256_loadu_si256((const __m256i *)(xp + 0)));
            __m256i p1 = _mm256_dpbusd_avx_epi32(zero, w1, _mm256_loadu_si256((const __m256i *)(xp + 32)));
            __m256i p2 = _mm256_dpbusd_avx_epi32(zero, w2, _mm256_loadu_si256((const __m256i *)(xp + 64)));
            __m256i p3 = _mm256_dpbusd_avx_epi32(zero, w3, _mm256_loadu_si256((const __m256i *)(xp + 96)));
            __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
            __m128i sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            __m128i dots4 = _mm_sub_epi32(sums4, _mm_loadu_si128((const __m128i *)(xs12 + b)));
            __m128  ws4   = _mm_set_ps(G_UE8M0_HALF[s_row[b + 3]], G_UE8M0_HALF[s_row[b + 2]],
                                       G_UE8M0_HALF[s_row[b + 1]], G_UE8M0_HALF[s_row[b + 0]]);
            facc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(ws4, _mm_loadu_ps(xsc0 + b)), facc0);
        }
        __m128 shuf = _mm_movehdup_ps(facc0);
        __m128 sums = _mm_add_ps(facc0, shuf);
        sums = _mm_add_ss(sums, _mm_movehl_ps(shuf, sums));
        out_vals[0] = _mm_cvtss_f32(sums);
        return;
    }

    __m128 facc[8];
    for (int v = 0; v < n_vec; v++) facc[v] = _mm_setzero_ps();
    for (int g = 0; g < n_blk4; g++) {
        int b = g * 4;
        const uint8_t *wb = w_row + (size_t)b * 16u;
        __m128i r0 = _mm_loadu_si128((const __m128i *)(wb + 0));
        __m128i r1 = _mm_loadu_si128((const __m128i *)(wb + 16));
        __m128i r2 = _mm_loadu_si128((const __m128i *)(wb + 32));
        __m128i r3 = _mm_loadu_si128((const __m128i *)(wb + 48));
        __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), mask0f));
        __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), mask0f));
        __m256i w2 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), mask0f));
        __m256i w3 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), mask0f));
        __m128 ws4 = _mm_set_ps(G_UE8M0_HALF[s_row[b + 3]], G_UE8M0_HALF[s_row[b + 2]],
                                G_UE8M0_HALF[s_row[b + 1]], G_UE8M0_HALF[s_row[b + 0]]);

        for (int v = 0; v < n_vec; v++) {
            const int8_t *xp = xq_ptrs[v] + (size_t)b * 32u;
            __m256i p0 = _mm256_dpbusd_avx_epi32(zero, w0, _mm256_loadu_si256((const __m256i *)(xp + 0)));
            __m256i p1 = _mm256_dpbusd_avx_epi32(zero, w1, _mm256_loadu_si256((const __m256i *)(xp + 32)));
            __m256i p2 = _mm256_dpbusd_avx_epi32(zero, w2, _mm256_loadu_si256((const __m256i *)(xp + 64)));
            __m256i p3 = _mm256_dpbusd_avx_epi32(zero, w3, _mm256_loadu_si256((const __m256i *)(xp + 96)));
            __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
            __m128i sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            __m128i dots4 = _mm_sub_epi32(sums4, _mm_loadu_si128((const __m128i *)(xsum12_ptrs[v] + b)));
            facc[v] = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(ws4, _mm_loadu_ps(xsc_ptrs[v] + b)), facc[v]);
        }
    }
    for (int v = 0; v < n_vec; v++) {
        __m128 shuf = _mm_movehdup_ps(facc[v]);
        __m128 sums = _mm_add_ps(facc[v], shuf);
        sums = _mm_add_ss(sums, _mm_movehl_ps(shuf, sums));
        out_vals[v] = _mm_cvtss_f32(sums);
    }
}

__attribute__((target("avx2,fma,avxvnni")))
static void mxfp4_dot_2rows_1vec_vnni(const uint8_t *w_row0, const uint8_t *s_row0,
                                      const uint8_t *w_row1, const uint8_t *s_row1,
                                      int cols, const int8_t *xq0, const int32_t *xs12,
                                      const float *xsc0, float *out0, float *out1) {
    const __m256i lut = _mm256_setr_epi8(
        12,13,14,15,16,18,20,24, 12,11,10,9,8,6,4,0,
        12,13,14,15,16,18,20,24, 12,11,10,9,8,6,4,0);
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m256i zero   = _mm256_setzero_si256();
    int n_blk4 = cols >> 7;
    __m128 facc0 = _mm_setzero_ps();
    __m128 facc1 = _mm_setzero_ps();

    for (int g = 0; g < n_blk4; g++) {
        int b = g * 4;
        const int8_t *xp = xq0 + (size_t)b * 32u;
        __m256i xp0 = _mm256_loadu_si256((const __m256i *)(xp + 0));
        __m256i xp1 = _mm256_loadu_si256((const __m256i *)(xp + 32));
        __m256i xp2 = _mm256_loadu_si256((const __m256i *)(xp + 64));
        __m256i xp3 = _mm256_loadu_si256((const __m256i *)(xp + 96));
        __m128i xs4 = _mm_loadu_si128((const __m128i *)(xs12 + b));
        __m128  xc4 = _mm_loadu_ps(xsc0 + b);

        {
            const uint8_t *wb = w_row0 + (size_t)b * 16u;
            __m128i r0 = _mm_loadu_si128((const __m128i *)(wb + 0));
            __m128i r1 = _mm_loadu_si128((const __m128i *)(wb + 16));
            __m128i r2 = _mm_loadu_si128((const __m128i *)(wb + 32));
            __m128i r3 = _mm_loadu_si128((const __m128i *)(wb + 48));
            __m256i p0 = _mm256_dpbusd_avx_epi32(zero, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), mask0f)), xp0);
            __m256i p1 = _mm256_dpbusd_avx_epi32(zero, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), mask0f)), xp1);
            __m256i p2 = _mm256_dpbusd_avx_epi32(zero, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), mask0f)), xp2);
            __m256i p3 = _mm256_dpbusd_avx_epi32(zero, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), mask0f)), xp3);
            __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
            __m128i sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            __m128i dots4 = _mm_sub_epi32(sums4, xs4);
            __m128  ws4   = _mm_set_ps(G_UE8M0_HALF[s_row0[b + 3]], G_UE8M0_HALF[s_row0[b + 2]],
                                       G_UE8M0_HALF[s_row0[b + 1]], G_UE8M0_HALF[s_row0[b + 0]]);
            facc0 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(ws4, xc4), facc0);
        }
        {
            const uint8_t *wb = w_row1 + (size_t)b * 16u;
            __m128i r0 = _mm_loadu_si128((const __m128i *)(wb + 0));
            __m128i r1 = _mm_loadu_si128((const __m128i *)(wb + 16));
            __m128i r2 = _mm_loadu_si128((const __m128i *)(wb + 32));
            __m128i r3 = _mm_loadu_si128((const __m128i *)(wb + 48));
            __m256i p0 = _mm256_dpbusd_avx_epi32(zero, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r0, 4), r0), mask0f)), xp0);
            __m256i p1 = _mm256_dpbusd_avx_epi32(zero, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r1, 4), r1), mask0f)), xp1);
            __m256i p2 = _mm256_dpbusd_avx_epi32(zero, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r2, 4), r2), mask0f)), xp2);
            __m256i p3 = _mm256_dpbusd_avx_epi32(zero, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(r3, 4), r3), mask0f)), xp3);
            __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
            __m128i sums4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            __m128i dots4 = _mm_sub_epi32(sums4, xs4);
            __m128  ws4   = _mm_set_ps(G_UE8M0_HALF[s_row1[b + 3]], G_UE8M0_HALF[s_row1[b + 2]],
                                       G_UE8M0_HALF[s_row1[b + 1]], G_UE8M0_HALF[s_row1[b + 0]]);
            facc1 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), _mm_mul_ps(ws4, xc4), facc1);
        }
    }
    {
        __m128 shuf0 = _mm_movehdup_ps(facc0);
        __m128 sums0 = _mm_add_ps(facc0, shuf0);
        sums0 = _mm_add_ss(sums0, _mm_movehl_ps(shuf0, sums0));
        *out0 = _mm_cvtss_f32(sums0);

        __m128 shuf1 = _mm_movehdup_ps(facc1);
        __m128 sums1 = _mm_add_ps(facc1, shuf1);
        sums1 = _mm_add_ss(sums1, _mm_movehl_ps(shuf1, sums1));
        *out1 = _mm_cvtss_f32(sums1);
    }
}
#endif

static inline void mxfp4_dot_multi(const uint8_t *w_row, const uint8_t *s_row, int cols,
                                   int n_vec, const int8_t *const *xq_ptrs,
                                   const int32_t *const *xsum12_ptrs, const float *const *xsc_ptrs,
                                   float *out_vals) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (G_HAS_AVXVNNI && (cols & 127) == 0) {
        mxfp4_dot_multi_vnni(w_row, s_row, cols, n_vec, xq_ptrs, xsum12_ptrs, xsc_ptrs, out_vals);
        return;
    }
#endif
    mxfp4_dot_multi_scalar(w_row, s_row, cols, n_vec, xq_ptrs, xsum12_ptrs, xsc_ptrs, out_vals);
}

static inline void mxfp4_dot_2rows_1vec(const uint8_t *w_row0, const uint8_t *s_row0,
                                        const uint8_t *w_row1, const uint8_t *s_row1,
                                        int cols, const int8_t *xq0, const int32_t *xs12,
                                        const float *xsc0, float *out0, float *out1) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (G_HAS_AVXVNNI && (cols & 127) == 0) {
        mxfp4_dot_2rows_1vec_vnni(w_row0, s_row0, w_row1, s_row1, cols, xq0, xs12, xsc0, out0, out1);
        return;
    }
#endif
    mxfp4_dot_multi_scalar(w_row0, s_row0, cols, 1, &xq0, &xs12, &xsc0, out0);
    mxfp4_dot_multi_scalar(w_row1, s_row1, cols, 1, &xq0, &xs12, &xsc0, out1);
}

typedef struct {
    const uint8_t *w1;
    const uint8_t *s1;
    const uint8_t *w2;
    const uint8_t *s2;
} NcHostExp;

typedef struct NcCpuPool NcCpuPool;

typedef struct {
    NcCpuPool *pool;
    int        worker_idx;
} NcWorkerArg;

struct NcCpuPool {
    int            n_workers;
    int            worker_cpus[NC_MAX_WORKERS];
    NcWorkerArg    worker_args[NC_MAX_WORKERS];
    pthread_t      threads[NC_MAX_WORKERS];
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    atomic_int     shutdown;
    atomic_int     sleeping;
    atomic_uint    gen;
    atomic_int     next_idx;
    atomic_int     done_cnt;
    int            n_tasks;
    int            phase; /* 1 = W1+ReLU2+Q8, 2 = W2 */

    /* Current layer job parameters */
    const NcHostExp *exps;
    int            e_lat;
    int            e_hid;
    float          clamp_scale;
    int            n_active;
    const int     *act_eid;     /* [n_active] */
    const int     *act_off;     /* [n_active] offset into slot_tok / slot_idx */
    const int     *act_cnt;     /* [n_active] */
    const int     *slot_tok;    /* [total_slots] token index 0..n_tok-1 */
    const int     *slot_idx;    /* [total_slots] global slot 0..n_tok*tk-1 */

    int8_t        *x_q8;        /* [n_tok * e_lat] de-interleaved */
    int32_t       *x_sum12;     /* [n_tok * (e_lat / 32)] */
    float         *x_sc;        /* [n_tok * (e_lat / 32)] */

    int8_t        *h_q8;        /* [total_slots * e_hid] de-interleaved */
    int32_t       *h_sum12;     /* [total_slots * (e_hid / 32)] */
    float         *h_sc;        /* [total_slots * (e_hid / 32)] */
    float         *slot_out;    /* [total_slots * e_lat] */
};

#ifdef __linux__
static int detect_physical_cpus(int *out_cpus, int max_cpus) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return 0;
    uint8_t core_claimed[1024];
    memset(core_claimed, 0, sizeof(core_claimed));
    int count = 0;
    for (int c = 0; c < CPU_SETSIZE && c < 1024 && count < max_cpus; c++) {
        if (!CPU_ISSET(c, &allowed)) continue;
        char path[128], buf[64];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        int fd = open(path, O_RDONLY);
        int first_sib = c;
        if (fd >= 0) {
            ssize_t n = read(fd, buf, sizeof(buf) - 1);
            close(fd);
            if (n > 0) {
                buf[n] = '\0';
                first_sib = atoi(buf);
                if (first_sib < 0 || first_sib >= 1024) first_sib = c;
            }
        }
        if (!core_claimed[first_sib]) {
            core_claimed[first_sib] = 1;
            out_cpus[count++] = c;
        }
    }
    return count;
}

static void pin_current_thread_to_cpu(int cpu_id) {
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_id, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}
#endif

static void cpu_run_job_tasks(NcCpuPool *p) {
    int e_lat = p->e_lat;
    int e_hid = p->e_hid;
    int lat_blk = e_lat >> 5;
    int hid_blk = e_hid >> 5;

    if (p->phase == 1) {
        /* 1 task = 1 active expert x 128 rows (4 blocks of 32) of W1 */
        int chunks_per_exp = (e_hid + 127) >> 7;
        for (;;) {
            int tid = atomic_fetch_add_explicit(&p->next_idx, 1, memory_order_relaxed);
            if (tid >= p->n_tasks) break;
            int u = tid / chunks_per_exp;
            int ch = tid - u * chunks_per_exp;
            int r0 = ch * 128;
            int r1 = r0 + 128;
            if (r1 > e_hid) r1 = e_hid;

            int eid = p->act_eid[u];
            int cnt = p->act_cnt[u];
            int off = p->act_off[u];
            const NcHostExp *ex = &p->exps[eid];
            size_t w1_rbytes = (size_t)(e_lat >> 1);
            size_t s1_rbytes = (size_t)lat_blk;

            int pos = 0;
            while (pos < cnt) {
                int batch = cnt - pos;
                if (batch > 8) batch = 8;
                const int8_t  *xq_p[8];
                const int32_t *xs12_p[8];
                const float   *xsc_p[8];
                for (int v = 0; v < batch; v++) {
                    int tok = p->slot_tok[off + pos + v];
                    xq_p[v]   = p->x_q8    + (size_t)tok * (size_t)e_lat;
                    xs12_p[v] = p->x_sum12 + (size_t)tok * (size_t)lat_blk;
                    xsc_p[v]  = p->x_sc    + (size_t)tok * (size_t)lat_blk;
                }
                float h_buf[8][32];
                for (int b = r0 >> 5; b < (r1 >> 5); b++) {
                    int rb = b * 32;
                    if (batch == 1) {
                        for (int ri = 0; ri < 32; ri += 2) {
                            int r = rb + ri;
                            float v0, v1;
                            mxfp4_dot_2rows_1vec(ex->w1 + (size_t)r * w1_rbytes,
                                                 ex->s1 + (size_t)r * s1_rbytes,
                                                 ex->w1 + (size_t)(r + 1) * w1_rbytes,
                                                 ex->s1 + (size_t)(r + 1) * s1_rbytes,
                                                 e_lat, xq_p[0], xs12_p[0], xsc_p[0], &v0, &v1);
                            h_buf[0][ri]     = cpu_clamped_relu2(v0, p->clamp_scale);
                            h_buf[0][ri + 1] = cpu_clamped_relu2(v1, p->clamp_scale);
                        }
                    } else {
                        for (int ri = 0; ri < 32; ri++) {
                            int r = rb + ri;
                            float vals[8];
                            mxfp4_dot_multi(ex->w1 + (size_t)r * w1_rbytes,
                                            ex->s1 + (size_t)r * s1_rbytes,
                                            e_lat, batch, xq_p, xs12_p, xsc_p, vals);
                            for (int v = 0; v < batch; v++) {
                                h_buf[v][ri] = cpu_clamped_relu2(vals[v], p->clamp_scale);
                            }
                        }
                    }
                    for (int v = 0; v < batch; v++) {
                        int g_ord = off + pos + v;
                        quantize_block32_deint(h_buf[v],
                                               p->h_q8    + ((size_t)g_ord * (size_t)hid_blk + (size_t)b) * 32u,
                                               p->h_sum12 +  (size_t)g_ord * (size_t)hid_blk + (size_t)b,
                                               p->h_sc    +  (size_t)g_ord * (size_t)hid_blk + (size_t)b);
                    }
                }
                pos += batch;
            }
        }
    } else {
        /* Phase 2: 1 task = 1 active expert x 64 rows of W2 */
        int chunks_per_exp = (e_lat + 63) >> 6;
        for (;;) {
            int tid = atomic_fetch_add_explicit(&p->next_idx, 1, memory_order_relaxed);
            if (tid >= p->n_tasks) break;
            int u = tid / chunks_per_exp;
            int ch = tid - u * chunks_per_exp;
            int r0 = ch * 64;
            int r1 = r0 + 64;
            if (r1 > e_lat) r1 = e_lat;

            int eid = p->act_eid[u];
            int cnt = p->act_cnt[u];
            int off = p->act_off[u];
            const NcHostExp *ex = &p->exps[eid];
            size_t w2_rbytes = (size_t)(e_hid >> 1);
            size_t s2_rbytes = (size_t)hid_blk;

            int pos = 0;
            while (pos < cnt) {
                int batch = cnt - pos;
                if (batch > 8) batch = 8;
                const int8_t  *hq_p[8];
                const int32_t *hs12_p[8];
                const float   *hsc_p[8];
                int            sl_dst[8];
                for (int v = 0; v < batch; v++) {
                    int g_ord = off + pos + v;
                    hq_p[v]   = p->h_q8    + (size_t)g_ord * (size_t)e_hid;
                    hs12_p[v] = p->h_sum12 + (size_t)g_ord * (size_t)hid_blk;
                    hsc_p[v]  = p->h_sc    + (size_t)g_ord * (size_t)hid_blk;
                    sl_dst[v] = p->slot_idx[g_ord];
                }
                if (batch == 1 && ((r1 - r0) & 1) == 0) {
                    float *dst0 = p->slot_out + (size_t)sl_dst[0] * (size_t)e_lat;
                    for (int r = r0; r < r1; r += 2) {
                        float v0, v1;
                        mxfp4_dot_2rows_1vec(ex->w2 + (size_t)r * w2_rbytes,
                                             ex->s2 + (size_t)r * s2_rbytes,
                                             ex->w2 + (size_t)(r + 1) * w2_rbytes,
                                             ex->s2 + (size_t)(r + 1) * s2_rbytes,
                                             e_hid, hq_p[0], hs12_p[0], hsc_p[0], &v0, &v1);
                        dst0[r]     = v0;
                        dst0[r + 1] = v1;
                    }
                } else {
                    for (int r = r0; r < r1; r++) {
                        float vals[8];
                        mxfp4_dot_multi(ex->w2 + (size_t)r * w2_rbytes,
                                        ex->s2 + (size_t)r * s2_rbytes,
                                        e_hid, batch, hq_p, hs12_p, hsc_p, vals);
                        for (int v = 0; v < batch; v++) {
                            p->slot_out[(size_t)sl_dst[v] * (size_t)e_lat + (size_t)r] = vals[v];
                        }
                    }
                }
                pos += batch;
            }
        }
    }
}

static void *cpu_worker_main(void *arg) {
    NcWorkerArg *wa = (NcWorkerArg *)arg;
    NcCpuPool *p = wa->pool;
#ifdef __linux__
    pin_current_thread_to_cpu(p->worker_cpus[wa->worker_idx]);
#endif
    unsigned last_gen = 0;
    for (;;) {
        unsigned g = atomic_load_explicit(&p->gen, memory_order_acquire);
        if (g == last_gen) {
            int spun = 0;
            while (spun < 200000) {
                if (atomic_load_explicit(&p->shutdown, memory_order_relaxed)) return NULL;
                g = atomic_load_explicit(&p->gen, memory_order_acquire);
                if (g != last_gen) break;
#if defined(__x86_64__)
                _mm_pause();
#endif
                spun++;
            }
            if (g == last_gen) {
                pthread_mutex_lock(&p->mu);
                atomic_fetch_add_explicit(&p->sleeping, 1, memory_order_seq_cst);
                while (!atomic_load_explicit(&p->shutdown, memory_order_relaxed) &&
                       (g = atomic_load_explicit(&p->gen, memory_order_seq_cst)) == last_gen) {
                    pthread_cond_wait(&p->cv, &p->mu);
                }
                atomic_fetch_sub_explicit(&p->sleeping, 1, memory_order_relaxed);
                pthread_mutex_unlock(&p->mu);
                if (atomic_load_explicit(&p->shutdown, memory_order_relaxed)) return NULL;
            }
        }
        last_gen = g;
        cpu_run_job_tasks(p);
        atomic_fetch_add_explicit(&p->done_cnt, 1, memory_order_release);
    }
}

static void cpu_pool_dispatch(NcCpuPool *p, int phase, int n_tasks) {
    if (n_tasks <= 0) return;
    p->phase = phase;
    p->n_tasks = n_tasks;
    atomic_store_explicit(&p->next_idx, 0, memory_order_relaxed);
    atomic_store_explicit(&p->done_cnt, 0, memory_order_relaxed);
    if (p->n_workers > 1) {
        atomic_fetch_add_explicit(&p->gen, 1u, memory_order_seq_cst);
        if (atomic_load_explicit(&p->sleeping, memory_order_seq_cst) > 0) {
            pthread_mutex_lock(&p->mu);
            pthread_cond_broadcast(&p->cv);
            pthread_mutex_unlock(&p->mu);
        }
    }
    cpu_run_job_tasks(p);
    if (p->n_workers > 1) {
        int want = p->n_workers - 1;
        while (atomic_load_explicit(&p->done_cnt, memory_order_acquire) < want) {
#if defined(__x86_64__)
            _mm_pause();
#endif
        }
    }
}

/* ---- Weight Descriptors & Block Runtime ---- */
typedef struct {
    int     shard;
    int64_t byte_off;
    int64_t byte_len;
    int64_t rows;
    int64_t cols;
} NcW;

typedef struct {
    int64_t blk_off;
    int     rows;
    int     cols;
    int     is_iq4; /* 0 = Q8S, 1 = IQ4S, 2 = Q4S */
} NcQMat;

typedef struct {
    NcBlock   spec;
    NcW       attn_read_logit;
    NcW       attn_write_logit;
    NcW       attn_ret_logit;
    NcW       attn_norm;
    NcW       wq, wk, wv, wo;
    NcQMat    q_wo;

    /* GDP */
    NcW       wo_gate, w_decay, w_beta;
    NcW       q_conv1d, k_conv1d, v_conv1d;
    NcW       a_log, dt_bias, o_norm;
    NcQMat    q_gdp_proj;
    NcQMat    q_gdp_ab;
    int64_t   conv_w_u16_off;
    PcBuffer  gdp_state;
    PcBuffer  gdp_vring;
    PcBuffer  qkv_conv_state;
    PcBuffer  qkv_conv_vring;

    /* Sparse MQA + DSA */
    NcW       idx_wk, idx_k_norm_w, idx_k_norm_b;
    NcW       idx_wq_b, idx_q_norm_w, idx_q_norm_b;
    NcW       idx_weights_proj;
    NcQMat    q_mqa_in;
    NcQMat    q_idx_wq_b;
    PcBuffer  k_cache, v_cache, k_idx_cache;

    /* FFN */
    NcW       ffn_read_logit;
    NcW       ffn_write_logit;
    NcW       ffn_ret_logit;
    NcW       ffn_norm;
    NcW       dense_w1, dense_w2;
    NcQMat    q_dense_w1, q_dense_w2;

    /* Shortcut MoE (VRAM IQ4S when host_offload == 0, DDR5 AVX-VNNI MXFP4 when host_offload == 1) */
    NcW       sc_read_logit, sc_pre_norm;
    NcW       gate_w, router_biases;
    NcW       exp_down, exp_norm, exp_up;
    NcW       shared_w1, shared_w2;
    NcQMat    q_gate_down;
    NcQMat    q_shared_w1, q_shared_w2, q_exp_up;

    int       host_offload;
    int       exp_sh0, exp_sh1;
    int64_t   exp_sh0_off, exp_sh0_u16;
    int64_t   exp_sh1_off, exp_sh1_u16;
    uint32_t *h_exp_desc;
    NcHostExp host_exps[NC_MAX_EXPERTS];
    PcBuffer  w1_qs_buf, w1_ds_buf;
    PcBuffer  w2_qs_buf, w2_ds_buf;
} NcBlockRuntime;

typedef struct {
    int            present;
    NcW            norm_e;
    NcW            norm_h;
    NcW            norm_out;
    NcW            linear;
    NcQMat         q_linear;
    NcBlockRuntime blk;
} NcMtpRuntime;

typedef struct {
    void  *base;
    size_t file_size;
    size_t map_size;
    int    fd;
} NcShard;

struct NcMetalEngine {
    NcConfig       cfg;
    NcPattern      pat;
    float          rms_eps;
    float          dsa_norm_eps;
    float          clamp_scale;
    float          routed_scale;
    float          max_forget;
    int            max_seq;
    int            prefill_chunk;
    int            pos;
    int            mtp_pos;
    int            mtp_depth;
    int            mtp_post_norm;
    int            verbose;
    int64_t        weights_bytes;
    int64_t        state_bytes;
    int            n_gpu_moe;
    int            n_host_moe;

    int            pending_vring_slot;
    int            pending_mtp_catchup;
    int            pending_h_slot;
    uint32_t       catchup_toks[8];

    PcDeviceInfo   dev;
    PcModule       mod;
    PcKernel       k[NK_COUNT];
    PcStream       s_main;
    PcStream       s_moe;
    PcEvent        ev_sc_ready;
    PcEvent        ev_moe_done;

    int            n_shards;
    NcShard        shards[NC_MAX_SHARDS];
    NcTensorMap    tmap;

    int64_t        q8_total_blocks;
    PcBuffer       q8_qs_buf, q8_ds_buf;
    int64_t        iq4_total_blocks;
    PcBuffer       iq4_qs_buf, iq4_ds_buf;
    PcBuffer       gdp_conv_w_buf;
    PcBuffer       const_buf;

    NcW            tok_emb;
    NcW            final_read_logit;
    NcW            final_norm;
    NcW            lm_head;
    NcQMat         q_lm_head;
    NcQMat         q_draft_lm_head;
    NcBlockRuntime blocks[NC_MAX_BLOCKS];
    NcMtpRuntime   mtp;

    /* GPU scratch buffers */
    PcBuffer       tok_buf;
    PcBuffer       draft_tok_buf;
    PcBuffer       catchup_tok_buf;
    PcBuffer       streams;
    PcBuffer       streams_pre;
    PcBuffer       x_mix;
    PcBuffer       u_mix;
    PcBuffer       x_bf16_a;      /* u32 pairs */
    PcBuffer       x_bf16_b;      /* u32 pairs */
    PcBuffer       xq_qs_a, xq_ds_a;
    PcBuffer       xq_qs_b, xq_ds_b;
    PcBuffer       gdp_in;
    PcBuffer       gdp_ab;
    PcBuffer       qkv_tilde;
    PcBuffer       o_gdp;
    PcBuffer       u_gdp;
    PcBuffer       mqa_in;
    PcBuffer       q_in_ln;
    PcBuffer       q_idx;
    PcBuffer       dsa_scores;
    PcBuffer       dsa_topk_idx;
    PcBuffer       mqa_split_ml;
    PcBuffer       mqa_split_acc;
    PcBuffer       attn_out;
    PcBuffer       x_ffn;
    PcBuffer       x_sc;
    PcBuffer       dense_h;
    PcBuffer       u_ffn;
    PcBuffer       u_shared;
    PcBuffer       gate_down;
    PcBuffer       topk_idx;
    PcBuffer       topk_w;
    PcBuffer       u_eids;
    PcBuffer       u_mask;
    PcBuffer       u_slot;
    PcBuffer       u_cnt;
    PcBuffer       exp_off;
    PcBuffer       exp_cnt;
    PcBuffer       gather_tok;
    PcBuffer       scatter_slot;
    PcBuffer       tile_pack;
    PcBuffer       x_lat_buf;     /* [C * e_lat] f32 */
    PcBuffer       h_exp;         /* [C * tk * e_hid] f32 */
    PcBuffer       slot_out;      /* [C * tk * e_lat] f32 */
    PcBuffer       z_norm;        /* [C * e_lat] f32 */
    PcBuffer       h_sh;          /* [C * e_hid] f32 */
    PcBuffer       h_raw_buf;
    PcBuffer       h_final;
    PcBuffer       mtp_h_last;
    PcBuffer       mtp_h_in;
    PcBuffer       mtp_eh;
    PcBuffer       mtp_x;
    PcBuffer       mtp_normed;
    PcBuffer       draft_logits;
    PcBuffer       logits;
    PcBuffer       argmax_val;
    PcBuffer       argmax_idx;

    /* Pinned host buffers for zero-copy async DMA + logits readback */
    uint32_t      *h_tok_pinned;      /* [C + 32] */
    float         *h_logits_pinned;   /* [8 * vocab_size] */
    uint32_t      *h_topk_idx_pinned; /* [C * tk] */
    float         *h_topk_w_pinned;   /* [C * tk] */
    float         *h_x_lat_pinned;    /* [C * e_lat] */
    float         *h_z_lat_pinned;    /* [C * e_lat] */

    /* CPU DDR5 MoE pool & workspace */
    NcCpuPool      pool;
    int           *cpu_exp_cnt;
    int           *cpu_exp_cur;
    int           *cpu_act_eid;
    int           *cpu_act_off;
    int           *cpu_act_cnt;
    int           *cpu_slot_tok;
    int           *cpu_slot_idx;

    int            logits_row_off;
    int            gpu_argmax_valid;
    int            host_logits_valid;
    int            cc_mode;
    PcAsyncD2HWorker *cc_d2h_worker;
};

static int bind_w(const NcTensorMap *m, const char *name, NcW *out, char *err, size_t err_cap) {
    const NcTensor *t = nc_tmap_find(m, name);
    if (!t) {
        if (err) snprintf(err, err_cap, "missing required tensor: %s", name);
        return -1;
    }
    out->shard = t->shard;
    out->byte_off = t->byte_off;
    out->byte_len = t->byte_len;
    out->rows = (t->ndims >= 1) ? t->dims[0] : 1;
    out->cols = (t->ndims >= 2) ? t->dims[1] : 1;
    return 0;
}

static int bind_w_fmt(const NcTensorMap *m, NcW *out, char *err, size_t err_cap, const char *fmt, int layer_idx) {
    char name[192];
    snprintf(name, sizeof(name), fmt, layer_idx);
    return bind_w(m, name, out, err, err_cap);
}

static PcArg arg_int(int64_t v) { PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_INT; a.i = v; return a; }
static PcArg arg_f32(float v)   { PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_F32; a.f = (double)v; return a; }
static PcArg arg_buf(PcBuffer b, int64_t byte_off, int64_t count) {
    PcArg a;
    memset(&a, 0, sizeof(a));
    a.kind  = PC_ARG_VIEW;
    a.data  = b + (PcBuffer)byte_off;
    a.count = count;
    return a;
}
static PcArg arg_w_u16(const NcMetalEngine *e, const NcW *w) {
    return arg_buf(e->const_buf, w->byte_off, w->byte_len / 2);
}
static PcArg arg_w_f32(const NcMetalEngine *e, const NcW *w) {
    return arg_buf(e->const_buf, w->byte_off, w->byte_len / 4);
}

static int alloc_gpu_zero(size_t bytes, PcBuffer *out, PcStream st, char *err, size_t err_cap, const char *label) {
    size_t sz = (bytes > 0) ? ((bytes + 255u) & ~255u) : 256u;
    if (pc_alloc(sz, out) != PC_OK) {
        if (err) snprintf(err, err_cap, "pc_alloc(%s, %zu bytes) failed: %s", label, sz, pc_log());
        return -1;
    }
    if (pc_fill(*out, 0u, sz / 4u, st) != PC_OK) {
        if (err) snprintf(err, err_cap, "pc_fill(%s) failed: %s", label, pc_log());
        return -1;
    }
    return 0;
}

static int alloc_gpu_unset(size_t bytes, PcBuffer *out, char *err, size_t err_cap, const char *label) {
    size_t sz = (bytes > 0) ? ((bytes + 255u) & ~255u) : 256u;
    if (pc_alloc(sz, out) != PC_OK) {
        if (err) snprintf(err, err_cap, "pc_alloc(%s, %zu bytes) failed: %s", label, sz, pc_log());
        return -1;
    }
    return 0;
}


typedef struct {
    PcBuffer dev_buf;
    size_t   cap;
    size_t   off;
} NcQuantStage;

static int flush_quant_stage(NcMetalEngine *e, NcQuantStage *st) {
    if (st->off == 0) return 0;
    if (pc_sync_stream(e->s_main) != PC_OK) return -1;
    st->off = 0;
    return 0;
}

static int encode_quant_concat(NcMetalEngine *e, NcQuantStage *st, const NcW *parts, int n_parts,
                               int qmode, int64_t *q8_cur, int64_t *iq4_cur, NcQMat *out) {
    int cols = (int)parts[0].cols;
    int bpr = cols / 32;
    int total_rows = 0;
    int64_t *cursor = (qmode != 0) ? iq4_cur : q8_cur;
    PcBuffer qs_b = (qmode != 0) ? e->iq4_qs_buf : e->q8_qs_buf;
    PcBuffer ds_b = (qmode != 0) ? e->iq4_ds_buf : e->q8_ds_buf;
    int64_t u32_per_blk = (qmode != 0) ? 4 : 8;
    PcKernel kn = e->k[(qmode == 2) ? NK_QUANT_BF16_Q4S : ((qmode == 1) ? NK_QUANT_BF16_IQ4S : NK_QUANT_BF16_Q8S)];

    out->blk_off = *cursor;
    out->cols = cols;
    out->is_iq4 = qmode;
    for (int i = 0; i < n_parts; i++) {
        const NcW *w = &parts[i];
        size_t w_bytes = (size_t)w->byte_len;
        if (w_bytes > st->cap) return -1;
        if (st->off + w_bytes > st->cap) {
            if (flush_quant_stage(e, st) != 0) return -1;
        }
        const NcShard *sh = &e->shards[w->shard];
        const uint8_t *src = (const uint8_t *)sh->base + w->byte_off;
        if (pc_upload(st->dev_buf + (PcBuffer)st->off, src, w_bytes, e->s_main) != PC_OK) return -1;

        int64_t n_blk = w->rows * (int64_t)bpr;
        int64_t cur = *cursor;
        PcArg args[6] = {
            arg_int(n_blk), arg_int(0), arg_int(0),
            arg_buf(st->dev_buf, (int64_t)st->off, w->rows * w->cols),
            arg_buf(qs_b, cur * u32_per_blk * (int64_t)sizeof(uint32_t), n_blk * u32_per_blk),
            arg_buf(ds_b, cur * (int64_t)sizeof(uint16_t), n_blk)
        };
        if (pc_launch_warps(kn, n_blk, 128, args, 6, e->s_main) != PC_OK) return -1;
        st->off = (st->off + w_bytes + 255u) & ~255u;
        *cursor += n_blk;
        total_rows += (int)w->rows;
    }
    out->rows = total_rows;
    return 0;
}

static void rehome_const_w(const NcMetalEngine *e, NcW *w, uint8_t *dst_base, size_t *cur_off) {
    if (!w || w->byte_len <= 0) return;
    size_t off = (*cur_off + 255u) & ~255u;
    if (dst_base && w->shard >= 0) {
        const NcShard *sh = &e->shards[w->shard];
        memcpy(dst_base + off, (const uint8_t *)sh->base + w->byte_off, (size_t)w->byte_len);
        w->shard = -1;
        w->byte_off = (int64_t)off;
    }
    *cur_off = off + (size_t)w->byte_len;
}

static size_t rehome_all_consts(NcMetalEngine *e, uint8_t *dst_base) {
    size_t cur = 0;
    rehome_const_w(e, &e->tok_emb,          dst_base, &cur);
    rehome_const_w(e, &e->final_read_logit, dst_base, &cur);
    rehome_const_w(e, &e->final_norm,       dst_base, &cur);
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        rehome_const_w(e, &br->attn_read_logit,  dst_base, &cur);
        rehome_const_w(e, &br->attn_write_logit, dst_base, &cur);
        rehome_const_w(e, &br->attn_ret_logit,   dst_base, &cur);
        rehome_const_w(e, &br->attn_norm,        dst_base, &cur);
        if (br->spec.mixer_kind == 0) {
            rehome_const_w(e, &br->a_log,   dst_base, &cur);
            rehome_const_w(e, &br->dt_bias, dst_base, &cur);
            rehome_const_w(e, &br->o_norm,  dst_base, &cur);
        } else {
            rehome_const_w(e, &br->idx_k_norm_w, dst_base, &cur);
            rehome_const_w(e, &br->idx_k_norm_b, dst_base, &cur);
            rehome_const_w(e, &br->idx_q_norm_w, dst_base, &cur);
            rehome_const_w(e, &br->idx_q_norm_b, dst_base, &cur);
        }
        if (br->spec.ffn_kind != 0) {
            rehome_const_w(e, &br->ffn_read_logit,  dst_base, &cur);
            rehome_const_w(e, &br->ffn_write_logit, dst_base, &cur);
            rehome_const_w(e, &br->ffn_ret_logit,   dst_base, &cur);
            rehome_const_w(e, &br->ffn_norm,        dst_base, &cur);
            if (br->spec.ffn_kind == 2) {
                rehome_const_w(e, &br->sc_read_logit, dst_base, &cur);
                rehome_const_w(e, &br->sc_pre_norm,   dst_base, &cur);
                rehome_const_w(e, &br->router_biases, dst_base, &cur);
                rehome_const_w(e, &br->exp_norm,      dst_base, &cur);
            }
        }
    }
    if (e->mtp.present) {
        NcMtpRuntime *mt = &e->mtp;
        NcBlockRuntime *mb = &mt->blk;
        rehome_const_w(e, &mt->norm_e,        dst_base, &cur);
        rehome_const_w(e, &mt->norm_h,        dst_base, &cur);
        rehome_const_w(e, &mt->norm_out,      dst_base, &cur);
        rehome_const_w(e, &mb->attn_norm,     dst_base, &cur);
        rehome_const_w(e, &mb->idx_k_norm_w,  dst_base, &cur);
        rehome_const_w(e, &mb->idx_k_norm_b,  dst_base, &cur);
        rehome_const_w(e, &mb->idx_q_norm_w,  dst_base, &cur);
        rehome_const_w(e, &mb->idx_q_norm_b,  dst_base, &cur);
        rehome_const_w(e, &mb->ffn_norm,      dst_base, &cur);
        rehome_const_w(e, &mb->sc_pre_norm,   dst_base, &cur);
        rehome_const_w(e, &mb->router_biases, dst_base, &cur);
        rehome_const_w(e, &mb->exp_norm,      dst_base, &cur);
    }
    return (cur > 0) ? cur : 256u;
}

static int quant_one_moe_iq4s(NcMetalEngine *e, PcBuffer stage_buf, uint8_t *h_stage, size_t stage_cap,
                              NcBlockRuntime *br, char *err, size_t err_cap) {
    int ne    = (int)e->cfg.moe_num_experts;
    int e_lat = (int)e->cfg.moe_latent_dim;
    int e_hid = (int)e->cfg.moe_exp_hidden;
    int64_t w1_ew = (int64_t)e_hid * (e_lat / 32);
    int64_t w2_ew = (int64_t)e_lat * (e_hid / 32);
    int64_t w1_blks = (int64_t)ne * w1_ew;
    int64_t w2_blks = (int64_t)ne * w2_ew;
    size_t w1_bytes = (size_t)e_hid * (size_t)(e_lat / 2);
    size_t s1_bytes = (size_t)e_hid * (size_t)(e_lat / 32);
    size_t w2_bytes = (size_t)e_lat * (size_t)(e_hid / 2);
    size_t s2_bytes = (size_t)e_lat * (size_t)(e_hid / 32);
    size_t exp_bytes = ((w1_bytes + s1_bytes + w2_bytes + s2_bytes + 15u) & ~15u);

    PcBuffer desc_dev = 0;
    enum { BATCH_NE = 64 };
    uint32_t h_desc[BATCH_NE * 5];
    if (BATCH_NE * exp_bytes > stage_cap) {
        if (err) snprintf(err, err_cap, "moe mini-batch stage buffer too small (%zu > %zu)", BATCH_NE * exp_bytes, stage_cap);
        return -1;
    }
    if (alloc_gpu_unset((size_t)w1_blks * 4u * sizeof(uint32_t), &br->w1_qs_buf, err, err_cap, "w1_qs") != 0 ||
        alloc_gpu_unset((size_t)w1_blks * sizeof(uint16_t),      &br->w1_ds_buf, err, err_cap, "w1_ds") != 0 ||
        alloc_gpu_unset((size_t)w2_blks * 4u * sizeof(uint32_t), &br->w2_qs_buf, err, err_cap, "w2_qs") != 0 ||
        alloc_gpu_unset((size_t)w2_blks * sizeof(uint16_t),      &br->w2_ds_buf, err, err_cap, "w2_ds") != 0 ||
        alloc_gpu_unset(sizeof(h_desc),                          &desc_dev,      err, err_cap, "exp_desc") != 0) {
        if (desc_dev) pc_free(desc_dev);
        return -1;
    }

    for (int e0 = 0; e0 < ne; e0 += BATCH_NE) {
        int cur_ne = (e0 + BATCH_NE <= ne) ? BATCH_NE : (ne - e0);
        size_t cur_bytes = 0;
        for (int k = 0; k < cur_ne; k++) {
            const NcHostExp *hx = &br->host_exps[e0 + k];
            size_t o_w1 = cur_bytes; memcpy(h_stage + o_w1, hx->w1, w1_bytes); cur_bytes += w1_bytes;
            size_t o_s1 = cur_bytes; memcpy(h_stage + o_s1, hx->s1, s1_bytes); cur_bytes += s1_bytes;
            size_t o_w2 = cur_bytes; memcpy(h_stage + o_w2, hx->w2, w2_bytes); cur_bytes += w2_bytes;
            size_t o_s2 = cur_bytes; memcpy(h_stage + o_s2, hx->s2, s2_bytes); cur_bytes += s2_bytes;
            cur_bytes = (cur_bytes + 15u) & ~15u;
            h_desc[k * 5 + 0] = 0u;
            h_desc[k * 5 + 1] = (uint32_t)(o_w1 >> 1);
            h_desc[k * 5 + 2] = (uint32_t)(o_s1 >> 1);
            h_desc[k * 5 + 3] = (uint32_t)(o_w2 >> 1);
            h_desc[k * 5 + 4] = (uint32_t)(o_s2 >> 1);
        }
        int64_t b_w1 = (int64_t)cur_ne * w1_ew;
        int64_t b_w2 = (int64_t)cur_ne * w2_ew;
        int64_t o_w1_blk = (int64_t)e0 * w1_ew;
        int64_t o_w2_blk = (int64_t)e0 * w2_ew;
        if (pc_upload(desc_dev,  h_desc,  (size_t)cur_ne * 5u * sizeof(uint32_t), e->s_main) != PC_OK ||
            pc_upload(stage_buf, h_stage, cur_bytes, e->s_main) != PC_OK) {
            pc_free(desc_dev);
            if (err) snprintf(err, err_cap, "pc_upload(moe_batch) failed: %s", pc_log());
            return -1;
        }
        PcArg sh_a = arg_buf(stage_buf, 0, (int64_t)(cur_bytes / 2u));
        PcArg a1[9] = {
            arg_int(cur_ne), arg_int(e_hid), arg_int(e_lat), arg_int(1),
            arg_buf(desc_dev, 0, (int64_t)cur_ne * 5),
            sh_a, sh_a,
            arg_buf(br->w1_qs_buf, o_w1_blk * 4 * (int64_t)sizeof(uint32_t), b_w1 * 4),
            arg_buf(br->w1_ds_buf, o_w1_blk * (int64_t)sizeof(uint16_t),     b_w1)
        };
        PcArg a2[9] = {
            arg_int(cur_ne), arg_int(e_lat), arg_int(e_hid), arg_int(0),
            arg_buf(desc_dev, 0, (int64_t)cur_ne * 5),
            sh_a, sh_a,
            arg_buf(br->w2_qs_buf, o_w2_blk * 4 * (int64_t)sizeof(uint32_t), b_w2 * 4),
            arg_buf(br->w2_ds_buf, o_w2_blk * (int64_t)sizeof(uint16_t),     b_w2)
        };
        if (pc_launch_warps(e->k[NK_QUANT_MXFP4_IQ4S], b_w1, 128, a1, 9, e->s_main) != PC_OK ||
            pc_launch_warps(e->k[NK_QUANT_MXFP4_IQ4S], b_w2, 128, a2, 9, e->s_main) != PC_OK ||
            pc_sync_stream(e->s_main) != PC_OK) {
            pc_free(desc_dev);
            if (err) snprintf(err, err_cap, "nc_quant_mxfp4_iq4s failed: %s", pc_log());
            return -1;
        }
    }
    pc_free(desc_dev);
    free(br->h_exp_desc);
    br->h_exp_desc = NULL;
    br->host_offload = 0;
    return 0;
}

static int launch_pack_bf16(NcMetalEngine *e, PcStream st, PcBuffer x_f32, int64_t x_off_bytes,
                            PcBuffer out_bf16_u32, int64_t n_elems) {
    int64_t n_pairs = n_elems / 2;
    PcArg args[3] = {
        arg_int(n_pairs),
        arg_buf(x_f32, x_off_bytes, n_elems),
        arg_buf(out_bf16_u32, 0, n_pairs)
    };
    return (pc_launch(e->k[NK_PACK_BF16_U32], n_pairs, 256, args, 3, st) == PC_OK) ? 0 : -1;
}

static int launch_qmat_stream(NcMetalEngine *e, PcStream st, const NcQMat *m,
                              PcBuffer x_buf, int64_t x_off_bytes,
                              PcBuffer x_bf16_buf, int x_bf16_ready,
                              PcBuffer xq_qs_buf, PcBuffer xq_ds_buf,
                              PcBuffer out_buf, int64_t out_off_bytes, int n_tok) {
    int rows = m->rows, cols = m->cols;
    int bpr = cols / 32;
    int64_t n_blk = (int64_t)rows * bpr;
    PcArg qs_a = (m->is_iq4 != 0)
        ? arg_buf(e->iq4_qs_buf, m->blk_off * 4 * (int64_t)sizeof(uint32_t), n_blk * 4)
        : arg_buf(e->q8_qs_buf,  m->blk_off * 8 * (int64_t)sizeof(uint32_t), n_blk * 8);
    PcArg ds_a = (m->is_iq4 != 0)
        ? arg_buf(e->iq4_ds_buf, m->blk_off * (int64_t)sizeof(uint16_t), n_blk)
        : arg_buf(e->q8_ds_buf,  m->blk_off * (int64_t)sizeof(uint16_t), n_blk);

    if (n_tok <= 8) {
        int64_t act_blks = (int64_t)n_tok * bpr;
        PcArg qa[7] = {
            arg_int(n_tok), arg_int(cols), arg_int(cols), arg_int(0),
            arg_buf(x_buf, x_off_bytes, (int64_t)n_tok * cols),
            arg_buf(xq_qs_buf, 0, act_blks * 8),
            arg_buf(xq_ds_buf, 0, act_blks)
        };
        if (pc_launch_warps(e->k[NK_QUANT_ACT_Q8_STRIDED], act_blks, 128, qa, 7, st) != PC_OK) return -1;

        PcArg pa[8] = {
            arg_int(rows), arg_int(cols), arg_int(n_tok),
            qs_a, ds_a,
            arg_buf(xq_qs_buf, 0, act_blks * 8),
            arg_buf(xq_ds_buf, 0, act_blks),
            arg_buf(out_buf, out_off_bytes, (int64_t)n_tok * rows)
        };
        PcKernel kn = e->k[(m->is_iq4 == 2) ? NK_Q4S_PROJ_NB : ((m->is_iq4 == 1) ? NK_IQ4S_PROJ_NB : NK_Q8S_PROJ_NB)];
        int64_t warps = (n_tok <= 4) ? ((rows + 1) / 2) : rows;
        return (pc_launch_warps(kn, warps, 128, pa, 8, st) == PC_OK) ? 0 : -1;
    }

    if (!x_bf16_ready) {
        if (launch_pack_bf16(e, st, x_buf, x_off_bytes, x_bf16_buf, (int64_t)n_tok * cols) != 0) return -1;
    }
    int64_t r_tiles = (rows + 31) / 32;
    int64_t t_tiles = (n_tok + 63) / 64;
    PcArg ma[8] = {
        arg_int(rows), arg_int(cols), arg_int(n_tok), arg_int(m->is_iq4),
        qs_a, ds_a,
        arg_buf(x_bf16_buf, 0, ((int64_t)n_tok * cols) / 2),
        arg_buf(out_buf, out_off_bytes, (int64_t)n_tok * rows)
    };
    return (pc_launch_groups(e->k[NK_MMA_32X64], r_tiles * t_tiles, 128, ma, 8, st) == PC_OK) ? 0 : -1;
}

static int launch_qmat(NcMetalEngine *e, const NcQMat *m,
                       PcBuffer x_buf, int64_t x_off_bytes,
                       PcBuffer x_bf16_buf, int x_bf16_ready,
                       PcBuffer out_buf, int64_t out_off_bytes, int n_tok) {
    return launch_qmat_stream(e, e->s_main, m, x_buf, x_off_bytes, x_bf16_buf, x_bf16_ready,
                              e->xq_qs_a, e->xq_ds_a, out_buf, out_off_bytes, n_tok);
}

static int launch_argmax(NcMetalEngine *e, PcBuffer logits_buf, int64_t logits_off_bytes,
                         int n_rows, int out_off) {
    int V = (int)e->cfg.vocab_size;
    PcArg s1[6] = {
        arg_int(n_rows), arg_int(V), arg_int(NC_ARGMAX_BLOCKS),
        arg_buf(logits_buf, logits_off_bytes, (int64_t)n_rows * V),
        arg_buf(e->argmax_val, 0, (int64_t)n_rows * NC_ARGMAX_BLOCKS),
        arg_buf(e->argmax_idx, 0, (int64_t)n_rows * NC_ARGMAX_BLOCKS)
    };
    if (pc_launch_groups(e->k[NK_ARGMAX_S1], (int64_t)n_rows * NC_ARGMAX_BLOCKS, 256, s1, 6, e->s_main) != PC_OK) return -1;
    PcArg s2[7] = {
        arg_int(n_rows), arg_int(V), arg_int(NC_ARGMAX_BLOCKS), arg_int(out_off),
        arg_buf(e->argmax_val, 0, (int64_t)n_rows * NC_ARGMAX_BLOCKS),
        arg_buf(e->argmax_idx, 0, (int64_t)n_rows * NC_ARGMAX_BLOCKS),
        arg_buf(e->draft_tok_buf, 0, 16)
    };
    return (pc_launch_groups(e->k[NK_ARGMAX_S2], n_rows, 256, s2, 7, e->s_main) == PC_OK) ? 0 : -1;
}

static int bind_experts_rebased(NcMetalEngine *e, const char *prefix, NcBlockRuntime *br, char *err, size_t err_cap) {
    int ne = (int)e->cfg.moe_num_experts;
    br->h_exp_desc = (uint32_t *)calloc((size_t)ne * 5u, sizeof(uint32_t));
    int64_t *raw_off = (int64_t *)calloc((size_t)ne * 5u, sizeof(int64_t));
    if (!br->h_exp_desc || !raw_off) { free(raw_off); return -1; }
    br->exp_sh0 = -1;
    br->exp_sh1 = -1;
    int64_t min0 = INT64_MAX, max0 = 0, min1 = INT64_MAX, max1 = 0;
    char tname[192];

    for (int eid = 0; eid < ne; eid++) {
        NcW w1, s1, w2, s2;
        snprintf(tname, sizeof(tname), "%s.experts.%d.w1.weight", prefix, eid);
        if (bind_w(&e->tmap, tname, &w1, err, err_cap) != 0) { free(raw_off); return -1; }
        snprintf(tname, sizeof(tname), "%s.experts.%d.w1.weight_scale", prefix, eid);
        if (bind_w(&e->tmap, tname, &s1, err, err_cap) != 0) { free(raw_off); return -1; }
        snprintf(tname, sizeof(tname), "%s.experts.%d.w2.weight", prefix, eid);
        if (bind_w(&e->tmap, tname, &w2, err, err_cap) != 0) { free(raw_off); return -1; }
        snprintf(tname, sizeof(tname), "%s.experts.%d.w2.weight_scale", prefix, eid);
        if (bind_w(&e->tmap, tname, &s2, err, err_cap) != 0) { free(raw_off); return -1; }
        if (w1.shard != s1.shard || w1.shard != w2.shard || w1.shard != s2.shard) {
            if (err) snprintf(err, err_cap, "%s.experts.%d spans multiple shards internally", prefix, eid);
            free(raw_off);
            return -1;
        }
        const uint8_t *sh_base = (const uint8_t *)e->shards[w1.shard].base;
        br->host_exps[eid].w1 = sh_base + w1.byte_off;
        br->host_exps[eid].s1 = sh_base + s1.byte_off;
        br->host_exps[eid].w2 = sh_base + w2.byte_off;
        br->host_exps[eid].s2 = sh_base + s2.byte_off;

        int bid = 0;
        if (br->exp_sh0 < 0 || br->exp_sh0 == w1.shard) {
            br->exp_sh0 = w1.shard;
            bid = 0;
        } else if (br->exp_sh1 < 0 || br->exp_sh1 == w1.shard) {
            br->exp_sh1 = w1.shard;
            bid = 1;
        } else {
            if (err) snprintf(err, err_cap, "%s experts span >2 shards", prefix);
            free(raw_off);
            return -1;
        }
        const NcW *ws[4] = { &w1, &s1, &w2, &s2 };
        for (int j = 0; j < 4; j++) {
            int64_t lo = ws[j]->byte_off, hi = lo + ws[j]->byte_len;
            if ((lo & 1LL) != 0) {
                if (err) snprintf(err, err_cap, "%s.experts.%d odd byte offset", prefix, eid);
                free(raw_off);
                return -1;
            }
            if (bid == 0) { if (lo < min0) min0 = lo; if (hi > max0) max0 = hi; }
            else          { if (lo < min1) min1 = lo; if (hi > max1) max1 = hi; }
        }
        raw_off[eid * 5 + 0] = bid;
        raw_off[eid * 5 + 1] = w1.byte_off;
        raw_off[eid * 5 + 2] = s1.byte_off;
        raw_off[eid * 5 + 3] = w2.byte_off;
        raw_off[eid * 5 + 4] = s2.byte_off;
    }
    int64_t pmask = ~((int64_t)sysconf(_SC_PAGESIZE) - 1LL);
    br->exp_sh0_off = min0 & pmask;
    br->exp_sh0_u16 = (max0 - br->exp_sh0_off + 1) / 2;
    if (br->exp_sh1 < 0) {
        br->exp_sh1 = br->exp_sh0;
        br->exp_sh1_off = br->exp_sh0_off;
        br->exp_sh1_u16 = br->exp_sh0_u16;
    } else {
        br->exp_sh1_off = min1 & pmask;
        br->exp_sh1_u16 = (max1 - br->exp_sh1_off + 1) / 2;
    }
    for (int eid = 0; eid < ne; eid++) {
        int64_t base = (raw_off[eid * 5] == 0) ? br->exp_sh0_off : br->exp_sh1_off;
        br->h_exp_desc[eid * 5 + 0] = (uint32_t)raw_off[eid * 5 + 0];
        br->h_exp_desc[eid * 5 + 1] = (uint32_t)((raw_off[eid * 5 + 1] - base) >> 1);
        br->h_exp_desc[eid * 5 + 2] = (uint32_t)((raw_off[eid * 5 + 2] - base) >> 1);
        br->h_exp_desc[eid * 5 + 3] = (uint32_t)((raw_off[eid * 5 + 3] - base) >> 1);
        br->h_exp_desc[eid * 5 + 4] = (uint32_t)((raw_off[eid * 5 + 4] - base) >> 1);
    }
    free(raw_off);
    return 0;
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int ends_with(const char *s, const char *suf) {
    size_t ls = strlen(s), lf = strlen(suf);
    return (ls >= lf && strcmp(s + ls - lf, suf) == 0);
}

static int find_kernels_file(const char *override_path, char *out, size_t cap) {
    if (override_path && override_path[0] && !ends_with(override_path, ".metal") && access(override_path, R_OK) == 0) {
        snprintf(out, cap, "%s", override_path);
        return 0;
    }
    const char *env_p = getenv("PSIONIC_NEMOCHONK_KERNELS");
    if (env_p && env_p[0] && !ends_with(env_p, ".metal") && access(env_p, R_OK) == 0) {
        snprintf(out, cap, "%s", env_p);
        return 0;
    }
    char exe_dir[512] = {0};
    ssize_t rl = readlink("/proc/self/exe", exe_dir, sizeof(exe_dir) - 1);
    if (rl > 0) {
        exe_dir[rl] = '\0';
        char *sl = strrchr(exe_dir, '/');
        if (sl) *sl = '\0';
        else exe_dir[0] = '\0';
    }
    const char *home = getenv("HOME");
    char c0[640], c1[640], c2[640], c3[640];
    const char *cands[10];
    int nc = 0;
    if (exe_dir[0]) {
        snprintf(c0, sizeof(c0), "%s/nemochonk-kernels-cuda.ptxb", exe_dir);
        snprintf(c1, sizeof(c1), "%s/nemochonk-kernels-cuda.cu", exe_dir);
        cands[nc++] = c0;
        cands[nc++] = c1;
    }
    if (home && home[0]) {
        snprintf(c2, sizeof(c2), "%s/.openagents/bin/nemochonk-kernels-cuda.ptxb", home);
        snprintf(c3, sizeof(c3), "%s/.openagents/bin/nemochonk-kernels-cuda.cu", home);
        cands[nc++] = c2;
        cands[nc++] = c3;
    }
    cands[nc++] = "./nemochonk-kernels-cuda.ptxb";
    cands[nc++] = "./nemochonk-kernels-cuda.cu";
    cands[nc++] = "./psionic/build-nemochonk/nemochonk-kernels-cuda.ptxb";
    cands[nc++] = "./psionic/build-nemochonk/nemochonk-kernels-cuda.cu";
    for (int i = 0; i < nc; i++) {
        if (access(cands[i], R_OK) == 0) {
            snprintf(out, cap, "%s", cands[i]);
            return 0;
        }
    }
    return -1;
}

static int64_t count_q8_blocks(const NcW *w) {
    return w->rows * (w->cols / 32);
}

static void add_q_blocks(const NcW *w, int is_iq4, int64_t *q8_blk, int64_t *iq4_blk) {
    int64_t nb = count_q8_blocks(w);
    if (is_iq4) *iq4_blk += nb;
    else        *q8_blk  += nb;
}

typedef struct {
    const uint8_t *base;
    size_t         len;
    uint64_t       sink;
} NcWarmJob;

static void *warm_pages_worker(void *arg) {
    NcWarmJob *j = (NcWarmJob *)arg;
    uint64_t acc = 0;
    for (size_t off = 0; off < j->len; off += 4096u) {
        acc += j->base[off];
    }
    j->sink = acc;
    return NULL;
}

static void warm_mmap_region(const void *ptr, size_t len) {
    if (!ptr || len == 0) return;
#ifdef MADV_WILLNEED
    (void)madvise((void *)(uintptr_t)ptr, len, MADV_WILLNEED);
#endif
    enum { NW = 8 };
    pthread_t th[NW];
    NcWarmJob jobs[NW];
    size_t chunk = ((len / NW) + 4095u) & ~4095u;
    int n = 0;
    size_t pos = 0;
    while (pos < len && n < NW) {
        size_t cur = (n == NW - 1 || pos + chunk > len) ? (len - pos) : chunk;
        jobs[n].base = (const uint8_t *)ptr + pos;
        jobs[n].len  = cur;
        jobs[n].sink = 0;
        pos += cur;
        n++;
    }
    for (int i = 1; i < n; i++) pthread_create(&th[i], NULL, warm_pages_worker, &jobs[i]);
    (void)warm_pages_worker(&jobs[0]);
    volatile uint64_t sink = jobs[0].sink;
    for (int i = 1; i < n; i++) {
        pthread_join(th[i], NULL);
        sink += jobs[i].sink;
    }
    (void)sink;
}

NcMetalEngine *nc_metal_open(const NcMetalConfig *cfg, char *err, size_t err_cap) {
    if (!cfg || !cfg->model_dir || !cfg->model_dir[0]) {
        if (err) snprintf(err, err_cap, "model_dir is required");
        return NULL;
    }
    init_mxfp4_tables();

    NcMetalEngine *e = (NcMetalEngine *)calloc(1, sizeof(*e));
    if (!e) return NULL;
    for (int i = 0; i < NC_MAX_SHARDS; i++) e->shards[i].fd = -1;
    e->pending_vring_slot = -1;
    e->pending_h_slot = -1;

    e->cfg = nc_nano_config();
    e->rms_eps = 1.0e-5f;
    e->dsa_norm_eps = 1.0e-6f;
    e->clamp_scale = 16.0f;
    e->routed_scale = 3.16f;
    e->max_forget = 0.1f;
    e->max_seq = cfg->max_seq > 0 ? cfg->max_seq : 32768;
    e->verbose = cfg->verbose;
    const char *post_env = getenv("NC_MTP_POST_NORM");
    e->mtp_post_norm = (post_env && post_env[0] == '0') ? 0 : 1;

    /* 1. Read params.json */
    char ppath[1024];
    snprintf(ppath, sizeof(ppath), "%s/params.json", cfg->model_dir);
    char *pjson = read_whole_file(ppath, NULL);
    if (!pjson) {
        if (err) snprintf(err, err_cap, "failed to read %s", ppath);
        nc_metal_close(e);
        return NULL;
    }
    char pattern_str[256] = {0};
    if (json_find_str(pjson, "hybrid_layer_pattern", pattern_str, sizeof(pattern_str)) != 0) {
        snprintf(pattern_str, sizeof(pattern_str),
                 "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-");
    }
    double dv = 0;
    if (json_find_num(pjson, "dim", &dv) == 0) e->cfg.dim = (int)dv;
    if (json_find_num(pjson, "hidden_dim", &dv) == 0) e->cfg.hidden_dim = (int)dv;
    if (json_find_num(pjson, "n_heads", &dv) == 0) e->cfg.n_heads = (int)dv;
    if (json_find_num(pjson, "n_kv_heads", &dv) == 0) e->cfg.n_kv_heads = (int)dv;
    if (json_find_num(pjson, "head_dim", &dv) == 0) e->cfg.head_dim = (int)dv;
    if (json_find_num(pjson, "vocab_size", &dv) == 0) e->cfg.vocab_size = (int)dv;
    if (json_find_num(pjson, "norm_eps", &dv) == 0) e->rms_eps = (float)dv;
    if (json_find_num(pjson, "routed_scale", &dv) == 0) e->routed_scale = (float)dv;
    if (json_find_num(pjson, "squared_relu_tanh_clamp_scale", &dv) == 0) e->clamp_scale = (float)dv;
    if (json_find_num(pjson, "max_forget", &dv) == 0) e->max_forget = (float)dv;
    if (json_find_num(pjson, "topk", &dv) == 0) e->cfg.dsa_topk = (int)dv;
    free(pjson);

    coax_string pat_slice = { pattern_str, (int64_t)strlen(pattern_str) };
    e->pat = nc_parse_pattern(pat_slice);
    if (e->pat.status != 0 || !nc_config_valid(e->cfg)) {
        if (err) snprintf(err, err_cap, "invalid NemoChonk config/pattern");
        nc_metal_close(e);
        return NULL;
    }
    NcMemoryBudget bud = nc_state_budget(e->cfg, e->pat.n_gdp, e->pat.n_mqa, e->max_seq);
    if (bud.status != 0) {
        if (err) snprintf(err, err_cap, "invalid state budget");
        nc_metal_close(e);
        return NULL;
    }
    e->state_bytes = bud.total_state_bytes;

    /* 2. Open CUDA device & load .ptxb / .cu module */
    if (pc_open(&e->dev) != PC_OK) {
        if (err) snprintf(err, err_cap, "pc_open failed: %s", pc_log());
        nc_metal_close(e);
        return NULL;
    }
    if (pc_stream(&e->s_main) != PC_OK || pc_stream(&e->s_moe) != PC_OK ||
        pc_event(&e->ev_sc_ready) != PC_OK || pc_event(&e->ev_moe_done) != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA stream/event init failed: %s", pc_log());
        nc_metal_close(e);
        return NULL;
    }
    e->cc_mode = pc_is_confidential_compute();
    if (e->cc_mode && pc_cc_worker_create(0, &e->cc_d2h_worker) != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA CC AsyncD2HWorker init failed: %s", pc_log());
        nc_metal_close(e);
        return NULL;
    }
    int def_chunk = (e->dev.total_bytes <= (24ULL << 30)) ? 256 : 512;
    e->prefill_chunk = cfg->prefill_chunk > 0 ? cfg->prefill_chunk : def_chunk;
    if (e->prefill_chunk < 8) e->prefill_chunk = 8;
    if (e->prefill_chunk > 512) e->prefill_chunk = 512;

    char kpath[1024];
    if (find_kernels_file(cfg->kernels_path, kpath, sizeof(kpath)) != 0) {
        if (err) snprintf(err, err_cap, "nemochonk-kernels-cuda.ptxb/.cu not found (set --kernels or PSIONIC_NEMOCHONK_KERNELS)");
        nc_metal_close(e);
        return NULL;
    }
    size_t klen = 0;
    char *ksrc = read_whole_file(kpath, &klen);
    if (!ksrc) {
        if (err) snprintf(err, err_cap, "failed to read %s", kpath);
        nc_metal_close(e);
        return NULL;
    }
    double compile_s = 0.0;
    PcStatus cst = pc_compile_bytes(ksrc, klen, "nemochonk-kernels-cuda", &e->mod, &compile_s);
    free(ksrc);
    if (cst != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA module load failed: %s", pc_log());
        nc_metal_close(e);
        return NULL;
    }
    if (pc_verify_no_ptx_jit() != PC_OK) {
        if (err) snprintf(err, err_cap, "CUDA PTX JIT guard failed: %s", pc_log());
        nc_metal_close(e);
        return NULL;
    }
    for (int ki = 0; ki < NK_COUNT; ki++) {
        if (pc_kernel(e->mod, G_NK_NAMES[ki], &e->k[ki]) != PC_OK) {
            if (err) snprintf(err, err_cap, "missing CUDA kernel %s: %s", G_NK_NAMES[ki], pc_log());
            nc_metal_close(e);
            return NULL;
        }
    }
    if (e->verbose) {
        fprintf(stderr, "[nemochonk] CUDA device: %s (sm_%d%d, %d SMs, %.2f GiB VRAM), loaded %d kernels in %.2fs (avx_vnni=%d)\n",
                e->dev.name, e->dev.major, e->dev.minor, e->dev.sms,
                (double)e->dev.total_bytes / (double)(1ULL << 30), NK_COUNT, compile_s, G_HAS_AVXVNNI);
    }

    /* 3. Discover & mmap safetensors shards */
    DIR *dp = opendir(cfg->model_dir);
    if (!dp) {
        if (err) snprintf(err, err_cap, "cannot open dir %s", cfg->model_dir);
        nc_metal_close(e);
        return NULL;
    }
    char *shard_names[NC_MAX_SHARDS];
    int ns = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        size_t ln = strlen(de->d_name);
        if (ln > 12 && strcmp(de->d_name + ln - 12, ".safetensors") == 0) {
            if (ns < NC_MAX_SHARDS) shard_names[ns++] = strdup(de->d_name);
        }
    }
    closedir(dp);
    if (ns == 0) {
        if (err) snprintf(err, err_cap, "no .safetensors shards in %s", cfg->model_dir);
        nc_metal_close(e);
        return NULL;
    }
    qsort(shard_names, (size_t)ns, sizeof(char *), cmp_str_ptr);

    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    for (int s = 0; s < ns; s++) {
        char spath[1024];
        snprintf(spath, sizeof(spath), "%s/%s", cfg->model_dir, shard_names[s]);
        free(shard_names[s]);
        int fd = open(spath, O_RDONLY);
        if (fd < 0) {
            if (err) snprintf(err, err_cap, "open(%s) failed: %s", spath, strerror(errno));
            nc_metal_close(e);
            return NULL;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close(fd);
            if (err) snprintf(err, err_cap, "fstat(%s) failed", spath);
            nc_metal_close(e);
            return NULL;
        }
        size_t fsz = (size_t)st.st_size;
        size_t msz = (fsz + page - 1) & ~(page - 1);
        void *addr = mmap(NULL, msz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) {
            close(fd);
            if (err) snprintf(err, err_cap, "mmap(%s, %zu) failed: %s", spath, msz, strerror(errno));
            nc_metal_close(e);
            return NULL;
        }
        e->shards[s].fd = fd;
        e->shards[s].base = addr;
        e->shards[s].file_size = fsz;
        e->shards[s].map_size = msz;
        e->n_shards = s + 1;
        e->weights_bytes += (int64_t)fsz;
        if (parse_safetensors_header((const uint8_t *)addr, fsz, s, &e->tmap, err, err_cap) != 0) {
            nc_metal_close(e);
            return NULL;
        }
    }
    if (nc_tmap_rebuild_ht(&e->tmap, e->tmap.count) != 0) {
        if (err) snprintf(err, err_cap, "oom building tensor hash table");
        nc_metal_close(e);
        return NULL;
    }
    if (e->verbose) {
        fprintf(stderr, "[nemochonk] mapped %d shards (%.2f GiB, %d tensors)\n",
                e->n_shards, (double)e->weights_bytes / (double)(1ULL << 30), e->tmap.count);
    }

    /* 4. Bind global & block tensors, allocate states & KV caches */
    if (bind_w(&e->tmap, "tok_embeddings.weight", &e->tok_emb, err, err_cap) != 0 ||
        bind_w(&e->tmap, "wide_residual_readout.read_logit", &e->final_read_logit, err, err_cap) != 0 ||
        bind_w(&e->tmap, "norm.weight", &e->final_norm, err, err_cap) != 0 ||
        bind_w(&e->tmap, "output.weight", &e->lm_head, err, err_cap) != 0) {
        nc_metal_close(e);
        return NULL;
    }

    int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
    int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
    int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
    int d_o = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_v_head_dim);
    int d_conv = d_q + d_k + d_v;
    int conv_tail = (int)(e->cfg.gdp_conv_k - 1);

    const char *q8_trunk_env  = getenv("NC_TRUNK_Q8");
    const char *iq4_trunk_env = getenv("NC_TRUNK_IQ4");
    const char *q8_head_env   = getenv("NC_LM_HEAD_Q8");
    const char *iq4_head_env  = getenv("NC_LM_HEAD_IQ4");
    int use_iq4_trunk = (q8_trunk_env && q8_trunk_env[0] == '1') ? 0 : ((iq4_trunk_env && iq4_trunk_env[0] == '1') ? 1 : 2);
    int use_iq4_head  = (q8_head_env  && q8_head_env[0]  == '1') ? 0 : ((iq4_head_env  && iq4_head_env[0]  == '1') ? 1 : 2);
    int64_t total_q8_blk = 0, total_iq4_blk = 0;
    add_q_blocks(&e->lm_head, use_iq4_head, &total_q8_blk, &total_iq4_blk);

    size_t conv_all_bytes = (size_t)e->pat.n_gdp * (size_t)d_conv * 4u * sizeof(uint16_t);
    uint16_t *h_conv_all = NULL;
    if (e->pat.n_gdp > 0) {
        h_conv_all = (uint16_t *)malloc(conv_all_bytes);
        if (!h_conv_all || alloc_gpu_unset(conv_all_bytes, &e->gdp_conv_w_buf, err, err_cap, "gdp_conv_w") != 0) {
            free(h_conv_all);
            nc_metal_close(e);
            return NULL;
        }
    }
    int gdp_ord = 0;

    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        br->spec = e->pat.blocks.e[bi];
        int ml = (int)br->spec.mixer_layer_idx;

        if (bind_w_fmt(&e->tmap, &br->attn_read_logit, err, err_cap, "layers.%d.attention_connection.reader.read_logit", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->attn_write_logit, err, err_cap, "layers.%d.attention_connection.writer.write_logit", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->attn_ret_logit, err, err_cap, "layers.%d.attention_connection.writer.discount.retention_logit", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->attn_norm, err, err_cap, "layers.%d.attention_norm.weight", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->wq, err, err_cap, "layers.%d.attention.wq.weight", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->wk, err, err_cap, "layers.%d.attention.wk.weight", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->wv, err, err_cap, "layers.%d.attention.wv.weight", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->wo, err, err_cap, "layers.%d.attention.wo.weight", ml) != 0) {
            free(h_conv_all);
            nc_metal_close(e);
            return NULL;
        }
        add_q_blocks(&br->wo, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);

        if (br->spec.mixer_kind == 0) {
            if (bind_w_fmt(&e->tmap, &br->wo_gate, err, err_cap, "layers.%d.attention.wo_gate.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->w_decay, err, err_cap, "layers.%d.attention.w_decay.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->w_beta, err, err_cap, "layers.%d.attention.w_beta.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->q_conv1d, err, err_cap, "layers.%d.attention.q_conv1d.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->k_conv1d, err, err_cap, "layers.%d.attention.k_conv1d.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->v_conv1d, err, err_cap, "layers.%d.attention.v_conv1d.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->a_log, err, err_cap, "layers.%d.attention.decay.A_log", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->dt_bias, err, err_cap, "layers.%d.attention.decay.dt_bias", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->o_norm, err, err_cap, "layers.%d.attention.o_norm.weight", ml) != 0) {
                free(h_conv_all);
                nc_metal_close(e);
                return NULL;
            }
            add_q_blocks(&br->wq,      use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->wk,      use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->wv,      use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->wo_gate, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->w_decay, 0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->w_beta,  0,             &total_q8_blk, &total_iq4_blk);

            br->conv_w_u16_off = (int64_t)gdp_ord * (int64_t)d_conv * 4;
            uint16_t *cdst = h_conv_all + br->conv_w_u16_off;
            memcpy(cdst, (const uint8_t *)e->shards[br->q_conv1d.shard].base + br->q_conv1d.byte_off, (size_t)br->q_conv1d.byte_len);
            memcpy(cdst + d_q * 4, (const uint8_t *)e->shards[br->k_conv1d.shard].base + br->k_conv1d.byte_off, (size_t)br->k_conv1d.byte_len);
            memcpy(cdst + (d_q + d_k) * 4, (const uint8_t *)e->shards[br->v_conv1d.shard].base + br->v_conv1d.byte_off, (size_t)br->v_conv1d.byte_len);
            gdp_ord++;

            size_t st_b = (size_t)e->cfg.gdp_n_heads * (size_t)e->cfg.gdp_v_head_dim * (size_t)e->cfg.gdp_qk_head_dim * sizeof(float);
            size_t cv_b = (size_t)d_conv * (size_t)conv_tail * sizeof(float);
            if (alloc_gpu_zero(st_b, &br->gdp_state, e->s_main, err, err_cap, "gdp_state") != 0 ||
                alloc_gpu_unset(8u * st_b, &br->gdp_vring, err, err_cap, "gdp_vring") != 0 ||
                alloc_gpu_zero(cv_b, &br->qkv_conv_state, e->s_main, err, err_cap, "qkv_conv") != 0 ||
                alloc_gpu_unset(8u * cv_b, &br->qkv_conv_vring, err, err_cap, "qkv_conv_vring") != 0) {
                free(h_conv_all);
                nc_metal_close(e);
                return NULL;
            }
        } else {
            if (bind_w_fmt(&e->tmap, &br->idx_wk, err, err_cap, "layers.%d.attention.indexer.wk.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_k_norm_w, err, err_cap, "layers.%d.attention.indexer.k_norm.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_k_norm_b, err, err_cap, "layers.%d.attention.indexer.k_norm.bias", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_wq_b, err, err_cap, "layers.%d.attention.indexer.wq_b.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_q_norm_w, err, err_cap, "layers.%d.attention.indexer.q_input_norm.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_q_norm_b, err, err_cap, "layers.%d.attention.indexer.q_input_norm.bias", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_weights_proj, err, err_cap, "layers.%d.attention.indexer.weights_proj.weight", ml) != 0) {
                free(h_conv_all);
                nc_metal_close(e);
                return NULL;
            }
            add_q_blocks(&br->wq,               0, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->wk,               0, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->wv,               0, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->idx_wk,           0, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->idx_wq_b,         0, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->idx_weights_proj, 0, &total_q8_blk, &total_iq4_blk);

            size_t kv_b = (size_t)e->max_seq * (size_t)e->cfg.n_kv_heads * (size_t)e->cfg.head_dim * sizeof(uint16_t);
            size_t ki_b = (size_t)e->max_seq * (size_t)e->cfg.dsa_head_dim * sizeof(uint16_t);
            if (alloc_gpu_unset(kv_b, &br->k_cache, err, err_cap, "k_cache") != 0 ||
                alloc_gpu_unset(kv_b, &br->v_cache, err, err_cap, "v_cache") != 0 ||
                alloc_gpu_unset(ki_b, &br->k_idx_cache, err, err_cap, "k_idx_cache") != 0) {
                free(h_conv_all);
                nc_metal_close(e);
                return NULL;
            }
        }

        if (br->spec.ffn_kind != 0) {
            int fl = (int)br->spec.ffn_layer_idx;
            if (bind_w_fmt(&e->tmap, &br->ffn_read_logit, err, err_cap, "layers.%d.ffn_connection.reader.read_logit", fl) != 0 ||
                bind_w_fmt(&e->tmap, &br->ffn_write_logit, err, err_cap, "layers.%d.ffn_connection.writer.write_logit", fl) != 0 ||
                bind_w_fmt(&e->tmap, &br->ffn_ret_logit, err, err_cap, "layers.%d.ffn_connection.writer.discount.retention_logit", fl) != 0 ||
                bind_w_fmt(&e->tmap, &br->ffn_norm, err, err_cap, "layers.%d.ffn_norm.weight", fl) != 0) {
                free(h_conv_all);
                nc_metal_close(e);
                return NULL;
            }
            if (br->spec.ffn_kind == 1) {
                if (bind_w_fmt(&e->tmap, &br->dense_w1, err, err_cap, "layers.%d.ffn.ffn.w1.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->dense_w2, err, err_cap, "layers.%d.ffn.ffn.w2.weight", fl) != 0) {
                    free(h_conv_all);
                    nc_metal_close(e);
                    return NULL;
                }
                add_q_blocks(&br->dense_w1, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
                add_q_blocks(&br->dense_w2, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            } else {
                char pfx[64];
                snprintf(pfx, sizeof(pfx), "layers.%d", fl);
                if (bind_w_fmt(&e->tmap, &br->sc_read_logit, err, err_cap, "layers.%d.shortcut_moe_reader.read_logit", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->sc_pre_norm, err, err_cap, "layers.%d.shortcut_moe_pre_norm.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->gate_w, err, err_cap, "layers.%d.gate.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->router_biases, err, err_cap, "layers.%d.router_biases", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->exp_down, err, err_cap, "layers.%d.routed_expert_down_proj.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->exp_norm, err, err_cap, "layers.%d.routed_expert_norm.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->exp_up, err, err_cap, "layers.%d.routed_expert_up_proj.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->shared_w1, err, err_cap, "layers.%d.shared_experts.w1.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->shared_w2, err, err_cap, "layers.%d.shared_experts.w2.weight", fl) != 0 ||
                    bind_experts_rebased(e, pfx, br, err, err_cap) != 0) {
                    free(h_conv_all);
                    nc_metal_close(e);
                    return NULL;
                }
                add_q_blocks(&br->gate_w,    0,             &total_q8_blk, &total_iq4_blk);
                add_q_blocks(&br->exp_down,  0,             &total_q8_blk, &total_iq4_blk);
                add_q_blocks(&br->exp_up,    0,             &total_q8_blk, &total_iq4_blk);
                add_q_blocks(&br->shared_w1, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
                add_q_blocks(&br->shared_w2, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            }
        }
    }
    if (h_conv_all) {
        if (pc_upload(e->gdp_conv_w_buf, h_conv_all, conv_all_bytes, e->s_main) != PC_OK ||
            pc_sync_stream(e->s_main) != PC_OK) {
            free(h_conv_all);
            if (err) snprintf(err, err_cap, "pc_upload(gdp_conv_w) failed");
            nc_metal_close(e);
            return NULL;
        }
        free(h_conv_all);
    }

    /* 5b. Bind built-in mtp_layers.0 draft head (depth=2 for hybrid DDR5 offload, depth=3 for full VRAM) */
    int def_mtp = (e->dev.total_bytes < (48ULL << 30)) ? 2 : 3;
    int want_mtp = (cfg->mtp_depth < 0) ? def_mtp : cfg->mtp_depth;
    if (want_mtp > 7) want_mtp = 7;
    if (want_mtp > 0 && nc_tmap_find(&e->tmap, "mtp_linear.weight") != NULL) {
        NcMtpRuntime *mt = &e->mtp;
        NcBlockRuntime *mb = &mt->blk;
        if (bind_w(&e->tmap, "mtp_norm_e.weight", &mt->norm_e, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_norm_h.weight", &mt->norm_h, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_norm.weight", &mt->norm_out, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_linear.weight", &mt->linear, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention_norm.weight", &mb->attn_norm, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.wq.weight", &mb->wq, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.wk.weight", &mb->wk, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.wv.weight", &mb->wv, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.wo.weight", &mb->wo, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.wk.weight", &mb->idx_wk, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.k_norm.weight", &mb->idx_k_norm_w, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.k_norm.bias", &mb->idx_k_norm_b, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.wq_b.weight", &mb->idx_wq_b, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.q_input_norm.weight", &mb->idx_q_norm_w, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.q_input_norm.bias", &mb->idx_q_norm_b, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.weights_proj.weight", &mb->idx_weights_proj, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.ffn_norm.weight", &mb->ffn_norm, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.shortcut_moe_pre_norm.weight", &mb->sc_pre_norm, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.gate.weight", &mb->gate_w, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.router_biases", &mb->router_biases, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.routed_expert_down_proj.weight", &mb->exp_down, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.routed_expert_norm.weight", &mb->exp_norm, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.routed_expert_up_proj.weight", &mb->exp_up, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.shared_experts.w1.weight", &mb->shared_w1, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.shared_experts.w2.weight", &mb->shared_w2, err, err_cap) == 0 &&
            bind_experts_rebased(e, "mtp_layers.0", mb, err, err_cap) == 0) {

            size_t kv_b = (size_t)e->max_seq * (size_t)e->cfg.n_kv_heads * (size_t)e->cfg.head_dim * sizeof(uint16_t);
            size_t ki_b = (size_t)e->max_seq * (size_t)e->cfg.dsa_head_dim * sizeof(uint16_t);
            if (alloc_gpu_unset(kv_b, &mb->k_cache, err, err_cap, "mtp_k_cache") != 0 ||
                alloc_gpu_unset(kv_b, &mb->v_cache, err, err_cap, "mtp_v_cache") != 0 ||
                alloc_gpu_unset(ki_b, &mb->k_idx_cache, err, err_cap, "mtp_k_idx_cache") != 0) {
                nc_metal_close(e);
                return NULL;
            }
            mt->present = 1;
            e->mtp_depth = want_mtp;
            add_q_blocks(&mt->linear,           use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->wq,               0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->wk,               0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->wv,               0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->idx_wk,           0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->idx_wq_b,         0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->idx_weights_proj, 0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->wo,               use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->gate_w,           0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->exp_down,         0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->exp_up,           0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->shared_w1,        use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->shared_w2,        use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            if (!use_iq4_head) add_q_blocks(&e->lm_head, 2, &total_q8_blk, &total_iq4_blk);
        }
    }

    /* 6. Allocate scratch & pinned host buffers BEFORE MoE VRAM budgeting */
    size_t C        = (size_t)e->prefill_chunk;
    size_t D        = (size_t)e->cfg.dim;
    size_t S        = (size_t)e->cfg.n_streams;
    size_t H        = (size_t)e->cfg.n_heads;
    size_t HD       = (size_t)e->cfg.head_dim;
    size_t dsa_H    = (size_t)e->cfg.dsa_n_heads;
    size_t dsa_D    = (size_t)e->cfg.dsa_head_dim;
    size_t ne       = (size_t)e->cfg.moe_num_experts;
    size_t tk       = (size_t)e->cfg.moe_top_k;
    size_t e_lat    = (size_t)e->cfg.moe_latent_dim;
    size_t e_hid    = (size_t)e->cfg.moe_exp_hidden;
    size_t f_hid    = (size_t)e->cfg.hidden_dim;
    size_t V        = (size_t)e->cfg.vocab_size;
    size_t gdp_proj_str = (size_t)(d_q + d_k + d_v + d_o);
    size_t gdp_ab_str   = (size_t)(e->cfg.gdp_n_heads + e->cfg.gdp_n_heads * e->cfg.gdp_num_hh);
    size_t mqa_str  = H * HD + 2u * HD + dsa_D + dsa_H;
    size_t max_cols = f_hid;
    if (2u * D > max_cols) max_cols = 2u * D;
    if (H * HD > max_cols) max_cols = H * HD;
    if (e_hid > max_cols)  max_cols = e_hid;
    size_t max_act_vecs = (8u * tk > 8u) ? (8u * tk) : 8u; /* <= 80 slots for W2 dp4a */
    size_t max_act_blks = max_act_vecs * (max_cols / 32u);

    if (alloc_gpu_unset(C * sizeof(uint32_t),                   &e->tok_buf,         err, err_cap, "tok_buf") != 0 ||
        alloc_gpu_zero(16u * sizeof(uint32_t),                  &e->draft_tok_buf,   e->s_main, err, err_cap, "draft_tok_buf") != 0 ||
        alloc_gpu_unset(8u * sizeof(uint32_t),                  &e->catchup_tok_buf, err, err_cap, "catchup_tok_buf") != 0 ||
        alloc_gpu_unset(C * S * D * sizeof(float),              &e->streams,         err, err_cap, "streams") != 0 ||
        alloc_gpu_unset(C * S * D * sizeof(float),              &e->streams_pre,     err, err_cap, "streams_pre") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->x_mix,           err, err_cap, "x_mix") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->u_mix,           err, err_cap, "u_mix") != 0 ||
        alloc_gpu_unset((C * max_cols / 2u) * sizeof(uint32_t), &e->x_bf16_a,        err, err_cap, "x_bf16_a") != 0 ||
        alloc_gpu_unset((C * D / 2u) * sizeof(uint32_t),        &e->x_bf16_b,        err, err_cap, "x_bf16_b") != 0 ||
        alloc_gpu_unset(max_act_blks * 8u * sizeof(uint32_t),   &e->xq_qs_a,         err, err_cap, "xq_qs_a") != 0 ||
        alloc_gpu_unset(max_act_blks * sizeof(float),           &e->xq_ds_a,         err, err_cap, "xq_ds_a") != 0 ||
        alloc_gpu_unset(max_act_blks * 8u * sizeof(uint32_t),   &e->xq_qs_b,         err, err_cap, "xq_qs_b") != 0 ||
        alloc_gpu_unset(max_act_blks * sizeof(float),           &e->xq_ds_b,         err, err_cap, "xq_ds_b") != 0 ||
        alloc_gpu_unset(C * gdp_proj_str * sizeof(float),       &e->gdp_in,          err, err_cap, "gdp_in") != 0 ||
        alloc_gpu_unset(C * gdp_ab_str * sizeof(float),         &e->gdp_ab,          err, err_cap, "gdp_ab") != 0 ||
        alloc_gpu_unset(C * (size_t)d_conv * sizeof(float),     &e->qkv_tilde,       err, err_cap, "qkv_tilde") != 0 ||
        alloc_gpu_unset(C * (size_t)d_o * sizeof(float),        &e->o_gdp,           err, err_cap, "o_gdp") != 0 ||
        alloc_gpu_unset(C * (size_t)d_o * sizeof(float),        &e->u_gdp,           err, err_cap, "u_gdp") != 0 ||
        alloc_gpu_unset(C * mqa_str * sizeof(float),            &e->mqa_in,          err, err_cap, "mqa_in") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->q_in_ln,         err, err_cap, "q_in_ln") != 0 ||
        alloc_gpu_unset(C * dsa_H * dsa_D * sizeof(float),      &e->q_idx,           err, err_cap, "q_idx") != 0 ||
        alloc_gpu_unset(C * (size_t)e->max_seq * sizeof(float), &e->dsa_scores,      err, err_cap, "dsa_scores") != 0 ||
        alloc_gpu_unset(C * (size_t)e->cfg.dsa_topk * sizeof(uint32_t), &e->dsa_topk_idx, err, err_cap, "dsa_topk_idx") != 0 ||
        alloc_gpu_unset(8u * H * NC_MQA_SPLITS * 2u * sizeof(float),    &e->mqa_split_ml,  err, err_cap, "mqa_split_ml") != 0 ||
        alloc_gpu_unset(8u * H * NC_MQA_SPLITS * HD * sizeof(float),    &e->mqa_split_acc, err, err_cap, "mqa_split_acc") != 0 ||
        alloc_gpu_unset(C * H * HD * sizeof(float),             &e->attn_out,        err, err_cap, "attn_out") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->x_ffn,           err, err_cap, "x_ffn") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->x_sc,            err, err_cap, "x_sc") != 0 ||
        alloc_gpu_unset(C * f_hid * sizeof(float),              &e->dense_h,         err, err_cap, "dense_h") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->u_ffn,           err, err_cap, "u_ffn") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->u_shared,        err, err_cap, "u_shared") != 0 ||
        alloc_gpu_unset(C * (ne + e_lat) * sizeof(float),       &e->gate_down,       err, err_cap, "gate_down") != 0 ||
        alloc_gpu_unset(C * tk * sizeof(uint32_t),              &e->topk_idx,        err, err_cap, "topk_idx") != 0 ||
        alloc_gpu_unset(C * tk * sizeof(float),                 &e->topk_w,          err, err_cap, "topk_w") != 0 ||
        alloc_gpu_unset(NC_MAX_EXPERTS * sizeof(uint32_t),      &e->u_eids,          err, err_cap, "u_eids") != 0 ||
        alloc_gpu_unset(NC_MAX_EXPERTS * sizeof(uint32_t),      &e->u_mask,          err, err_cap, "u_mask") != 0 ||
        alloc_gpu_unset(NC_MAX_EXPERTS * 8u * sizeof(uint32_t), &e->u_slot,          err, err_cap, "u_slot") != 0 ||
        alloc_gpu_zero(16u * sizeof(uint32_t),                  &e->u_cnt,           e->s_main, err, err_cap, "u_cnt") != 0 ||
        alloc_gpu_unset(NC_MAX_EXPERTS * sizeof(uint32_t),      &e->exp_off,         err, err_cap, "exp_off") != 0 ||
        alloc_gpu_unset(NC_MAX_EXPERTS * sizeof(uint32_t),      &e->exp_cnt,         err, err_cap, "exp_cnt") != 0 ||
        alloc_gpu_unset(C * tk * sizeof(uint32_t),              &e->gather_tok,      err, err_cap, "gather_tok") != 0 ||
        alloc_gpu_unset(C * tk * sizeof(uint32_t),              &e->scatter_slot,    err, err_cap, "scatter_slot") != 0 ||
        alloc_gpu_unset(4096u * sizeof(uint32_t),               &e->tile_pack,       err, err_cap, "tile_pack") != 0 ||
        alloc_gpu_unset(C * e_lat * sizeof(float),              &e->x_lat_buf,       err, err_cap, "x_lat_buf") != 0 ||
        alloc_gpu_unset(C * tk * e_hid * sizeof(float),         &e->h_exp,           err, err_cap, "h_exp") != 0 ||
        alloc_gpu_unset(C * tk * e_lat * sizeof(float),         &e->slot_out,        err, err_cap, "slot_out") != 0 ||
        alloc_gpu_unset(C * e_lat * sizeof(float),              &e->z_norm,          err, err_cap, "z_norm") != 0 ||
        alloc_gpu_unset(C * e_hid * sizeof(float),              &e->h_sh,            err, err_cap, "h_sh") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->h_raw_buf,       err, err_cap, "h_raw_buf") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->h_final,         err, err_cap, "h_final") != 0 ||
        alloc_gpu_zero(D * sizeof(float),                       &e->mtp_h_last,      e->s_main, err, err_cap, "mtp_h_last") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->mtp_h_in,        err, err_cap, "mtp_h_in") != 0 ||
        alloc_gpu_unset(C * 2u * D * sizeof(float),             &e->mtp_eh,          err, err_cap, "mtp_eh") != 0 ||
        alloc_gpu_unset(C * D * sizeof(float),                  &e->mtp_x,           err, err_cap, "mtp_x") != 0 ||
        alloc_gpu_unset(D * sizeof(float),                      &e->mtp_normed,      err, err_cap, "mtp_normed") != 0 ||
        alloc_gpu_unset(V * sizeof(float),                      &e->draft_logits,    err, err_cap, "draft_logits") != 0 ||
        alloc_gpu_unset(8u * V * sizeof(float),                 &e->logits,          err, err_cap, "logits") != 0 ||
        alloc_gpu_unset(8u * NC_ARGMAX_BLOCKS * sizeof(float),  &e->argmax_val,      err, err_cap, "argmax_val") != 0 ||
        alloc_gpu_unset(8u * NC_ARGMAX_BLOCKS * sizeof(uint32_t), &e->argmax_idx,    err, err_cap, "argmax_idx") != 0) {
        nc_metal_close(e);
        return NULL;
    }

    if (pc_host_alloc((C + 32u) * sizeof(uint32_t), (void **)&e->h_tok_pinned) != PC_OK ||
        pc_host_alloc(8u * V * sizeof(float),       (void **)&e->h_logits_pinned) != PC_OK ||
        pc_host_alloc(C * tk * sizeof(uint32_t),    (void **)&e->h_topk_idx_pinned) != PC_OK ||
        pc_host_alloc(C * tk * sizeof(float),       (void **)&e->h_topk_w_pinned) != PC_OK ||
        pc_host_alloc(C * (ne + e_lat) * sizeof(float), (void **)&e->h_x_lat_pinned) != PC_OK ||
        pc_host_alloc(C * e_lat * sizeof(float),    (void **)&e->h_z_lat_pinned) != PC_OK) {
        if (err) snprintf(err, err_cap, "pc_host_alloc failed: %s", pc_log());
        nc_metal_close(e);
        return NULL;
    }

    /* 7. Quantize trunk & upload const_buf, then dynamically fill remaining VRAM with IQ4S MoE layers */
    e->q8_total_blocks  = total_q8_blk;
    e->iq4_total_blocks = total_iq4_blk;
    size_t q8_alloc_blk  = total_q8_blk  > 0 ? (size_t)total_q8_blk  : 1u;
    size_t iq4_alloc_blk = total_iq4_blk > 0 ? (size_t)total_iq4_blk : 1u;
    if (alloc_gpu_unset(q8_alloc_blk  * 8u * sizeof(uint32_t), &e->q8_qs_buf,  err, err_cap, "q8_qs") != 0 ||
        alloc_gpu_unset(q8_alloc_blk  * sizeof(uint16_t),      &e->q8_ds_buf,  err, err_cap, "q8_ds") != 0 ||
        alloc_gpu_unset(iq4_alloc_blk * 4u * sizeof(uint32_t), &e->iq4_qs_buf, err, err_cap, "iq4_qs") != 0 ||
        alloc_gpu_unset(iq4_alloc_blk * sizeof(uint16_t),      &e->iq4_ds_buf, err, err_cap, "iq4_ds") != 0) {
        nc_metal_close(e);
        return NULL;
    }

    size_t const_bytes = rehome_all_consts(e, NULL);
    if (alloc_gpu_unset(const_bytes, &e->const_buf, err, err_cap, "const_buf") != 0) {
        nc_metal_close(e);
        return NULL;
    }
    {
        uint8_t *h_consts = (uint8_t *)malloc(const_bytes);
        if (!h_consts) { nc_metal_close(e); return NULL; }
        (void)rehome_all_consts(e, h_consts);
        if (pc_upload(e->const_buf, h_consts, const_bytes, e->s_main) != PC_OK ||
            pc_sync_stream(e->s_main) != PC_OK) {
            free(h_consts);
            if (err) snprintf(err, err_cap, "pc_upload(const_buf) failed: %s", pc_log());
            nc_metal_close(e);
            return NULL;
        }
        free(h_consts);
    }

    {
        double t_q0 = pc_seconds();
        NcQuantStage st;
        memset(&st, 0, sizeof(st));
        st.cap = 1744830464u; /* 1.625 GiB reusable GPU staging buffer */
        if (alloc_gpu_unset(st.cap, &st.dev_buf, err, err_cap, "quant_stage") != 0) {
            nc_metal_close(e);
            return NULL;
        }
        int64_t q8_cur = 0, iq4_cur = 0;
        int qerr = encode_quant_concat(e, &st, &e->lm_head, 1, use_iq4_head, &q8_cur, &iq4_cur, &e->q_lm_head);
        e->q_draft_lm_head = e->q_lm_head;
        for (int bi = 0; bi < (int)e->pat.n_blocks && qerr == 0; bi++) {
            NcBlockRuntime *br = &e->blocks[bi];
            qerr |= encode_quant_concat(e, &st, &br->wo, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_wo);
            if (br->spec.mixer_kind == 0) {
                NcW gdp_proj_parts[4] = { br->wq, br->wk, br->wv, br->wo_gate };
                NcW gdp_ab_parts[2]   = { br->w_decay, br->w_beta };
                qerr |= encode_quant_concat(e, &st, gdp_proj_parts, 4, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_gdp_proj);
                qerr |= encode_quant_concat(e, &st, gdp_ab_parts,   2, 0,             &q8_cur, &iq4_cur, &br->q_gdp_ab);
            } else {
                NcW mqa_parts[5] = { br->wq, br->wk, br->wv, br->idx_wk, br->idx_weights_proj };
                qerr |= encode_quant_concat(e, &st, mqa_parts,   5, 0, &q8_cur, &iq4_cur, &br->q_mqa_in);
                qerr |= encode_quant_concat(e, &st, &br->idx_wq_b, 1, 0, &q8_cur, &iq4_cur, &br->q_idx_wq_b);
            }
            if (br->spec.ffn_kind == 1) {
                qerr |= encode_quant_concat(e, &st, &br->dense_w1, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_dense_w1);
                qerr |= encode_quant_concat(e, &st, &br->dense_w2, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_dense_w2);
            } else if (br->spec.ffn_kind == 2) {
                NcW gd_parts[2] = { br->gate_w, br->exp_down };
                qerr |= encode_quant_concat(e, &st, gd_parts,      2, 0,             &q8_cur, &iq4_cur, &br->q_gate_down);
                qerr |= encode_quant_concat(e, &st, &br->shared_w1, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_shared_w1);
                qerr |= encode_quant_concat(e, &st, &br->shared_w2, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_shared_w2);
                qerr |= encode_quant_concat(e, &st, &br->exp_up,    1, 0,             &q8_cur, &iq4_cur, &br->q_exp_up);
            }
        }
        if (e->mtp.present && qerr == 0) {
            NcMtpRuntime *mt = &e->mtp;
            NcBlockRuntime *mb = &mt->blk;
            NcW mqa_parts[5] = { mb->wq, mb->wk, mb->wv, mb->idx_wk, mb->idx_weights_proj };
            NcW gd_parts[2]  = { mb->gate_w, mb->exp_down };
            qerr |= encode_quant_concat(e, &st, &mt->linear,   1, use_iq4_trunk, &q8_cur, &iq4_cur, &mt->q_linear);
            qerr |= encode_quant_concat(e, &st, mqa_parts,     5, 0,             &q8_cur, &iq4_cur, &mb->q_mqa_in);
            qerr |= encode_quant_concat(e, &st, &mb->idx_wq_b, 1, 0,             &q8_cur, &iq4_cur, &mb->q_idx_wq_b);
            qerr |= encode_quant_concat(e, &st, &mb->wo,       1, use_iq4_trunk, &q8_cur, &iq4_cur, &mb->q_wo);
            qerr |= encode_quant_concat(e, &st, gd_parts,      2, 0,             &q8_cur, &iq4_cur, &mb->q_gate_down);
            qerr |= encode_quant_concat(e, &st, &mb->shared_w1, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &mb->q_shared_w1);
            qerr |= encode_quant_concat(e, &st, &mb->shared_w2, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &mb->q_shared_w2);
            qerr |= encode_quant_concat(e, &st, &mb->exp_up,    1, 0,             &q8_cur, &iq4_cur, &mb->q_exp_up);
            if (!use_iq4_head) {
                qerr |= encode_quant_concat(e, &st, &e->lm_head, 1, 2, &q8_cur, &iq4_cur, &e->q_draft_lm_head);
            }
        }
        if (qerr != 0 || flush_quant_stage(e, &st) != 0 || q8_cur != total_q8_blk || iq4_cur != total_iq4_blk) {
            pc_free(st.dev_buf);
            if (err) snprintf(err, err_cap, "GPU trunk quantization failed: %s", pc_log());
            nc_metal_close(e);
            return NULL;
        }
        double q_sec = pc_seconds() - t_q0;
        pc_free(st.dev_buf);
        st.dev_buf = 0;

        /* Pin mtp_layers.0 in VRAM FIRST so speculative drafting runs 100% on GPU,
           then pin as many trunk MoE layers as fit cleanly in VRAM using a compact
           168 MiB mini-batch staging buffer (frees 1.46 GiB for +1..2 extra GPU MoE layers)! */
        double t_e0 = pc_seconds();
        size_t per_moe_bytes = (size_t)ne * (size_t)e_hid * (size_t)(e_lat / 32u) * 2u * 18u;
        int max_gpu_moe_env = -1;
        const char *gmoe_env = getenv("NC_CUDA_GPU_MOE_LAYERS");
        if (gmoe_env && gmoe_env[0]) max_gpu_moe_env = atoi(gmoe_env);

        size_t one_exp_raw = (((size_t)e_hid * (size_t)(e_lat / 2u) * 2u +
                               (size_t)e_hid * (size_t)(e_lat / 32u) * 2u + 15u) & ~15u);
        size_t moe_stage_cap = 64u * one_exp_raw + 4096u; /* ~204 MiB (holds 64 MXFP4 experts) */
        PcBuffer moe_stage_dev = 0;
        uint8_t *h_moe_stage = (uint8_t *)malloc(moe_stage_cap);
        if (!h_moe_stage || alloc_gpu_unset(moe_stage_cap, &moe_stage_dev, err, err_cap, "moe_stage") != 0) {
            free(h_moe_stage);
            if (moe_stage_dev) pc_free(moe_stage_dev);
            nc_metal_close(e);
            return NULL;
        }

        if (e->mtp.present) {
            size_t fv = 0, tv = 0;
            pc_memory(&fv, &tv);
            if (fv >= per_moe_bytes + (256ULL << 20) && (max_gpu_moe_env < 0 || e->n_gpu_moe < max_gpu_moe_env)) {
                if (quant_one_moe_iq4s(e, moe_stage_dev, h_moe_stage, moe_stage_cap, &e->mtp.blk, err, err_cap) != 0) {
                    free(h_moe_stage);
                    pc_free(moe_stage_dev);
                    nc_metal_close(e);
                    return NULL;
                }
                e->n_gpu_moe++;
            } else {
                e->mtp.blk.host_offload = 1;
                free(e->mtp.blk.h_exp_desc); e->mtp.blk.h_exp_desc = NULL;
                e->n_host_moe++;
            }
        }

        for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
            NcBlockRuntime *br = &e->blocks[bi];
            if (br->spec.ffn_kind != 2) continue;
            size_t fv = 0, tv = 0;
            pc_memory(&fv, &tv);
            if (fv >= per_moe_bytes + (384ULL << 20) && (max_gpu_moe_env < 0 || e->n_gpu_moe < max_gpu_moe_env)) {
                if (quant_one_moe_iq4s(e, moe_stage_dev, h_moe_stage, moe_stage_cap, br, err, err_cap) != 0) {
                    free(h_moe_stage);
                    pc_free(moe_stage_dev);
                    nc_metal_close(e);
                    return NULL;
                }
                e->n_gpu_moe++;
            } else {
                br->host_offload = 1;
                free(br->h_exp_desc); br->h_exp_desc = NULL;
                e->n_host_moe++;
            }
        }
        free(h_moe_stage);
        pc_free(moe_stage_dev);
        double exp_q_sec = pc_seconds() - t_e0;

        if (e->n_host_moe == 0) {
            for (int s = 0; s < e->n_shards; s++) {
                if (e->shards[s].base && e->shards[s].base != MAP_FAILED) {
                    munmap(e->shards[s].base, e->shards[s].map_size);
                    e->shards[s].base = NULL;
                }
                if (e->shards[s].fd >= 0) { close(e->shards[s].fd); e->shards[s].fd = -1; }
            }
        } else {
            /* Warm offloaded MXFP4 expert pages into DDR5 RAM & start persistent AVX-VNNI worker pool */
            double t_w0 = pc_seconds();
            for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
                NcBlockRuntime *br = &e->blocks[bi];
                if (br->spec.ffn_kind == 2 && br->host_offload) {
                    warm_mmap_region((const uint8_t *)e->shards[br->exp_sh0].base + br->exp_sh0_off, (size_t)br->exp_sh0_u16 * 2u);
                    if (br->exp_sh1 != br->exp_sh0 || br->exp_sh1_off != br->exp_sh0_off) {
                        warm_mmap_region((const uint8_t *)e->shards[br->exp_sh1].base + br->exp_sh1_off, (size_t)br->exp_sh1_u16 * 2u);
                    }
                }
            }
            double warm_sec = pc_seconds() - t_w0;

            size_t tot_slots = C * tk;
            size_t lat_blk = e_lat / 32u;
            size_t hid_blk = e_hid / 32u;
            e->pool.e_lat = (int)e_lat;
            e->pool.e_hid = (int)e_hid;
            e->pool.clamp_scale = e->clamp_scale;
            if (posix_memalign((void **)&e->pool.x_q8,    64u, C * e_lat) != 0 ||
                posix_memalign((void **)&e->pool.x_sum12, 64u, C * lat_blk * sizeof(int32_t)) != 0 ||
                posix_memalign((void **)&e->pool.x_sc,    64u, C * lat_blk * sizeof(float)) != 0 ||
                posix_memalign((void **)&e->pool.h_q8,    64u, tot_slots * e_hid) != 0 ||
                posix_memalign((void **)&e->pool.h_sum12, 64u, tot_slots * hid_blk * sizeof(int32_t)) != 0 ||
                posix_memalign((void **)&e->pool.h_sc,    64u, tot_slots * hid_blk * sizeof(float)) != 0 ||
                posix_memalign((void **)&e->pool.slot_out, 64u, tot_slots * e_lat * sizeof(float)) != 0) {
                if (err) snprintf(err, err_cap, "oom allocating CPU MoE workspace");
                nc_metal_close(e);
                return NULL;
            }
            e->cpu_exp_cnt  = (int *)calloc(ne, sizeof(int));
            e->cpu_exp_cur  = (int *)calloc(ne, sizeof(int));
            e->cpu_act_eid  = (int *)calloc(ne, sizeof(int));
            e->cpu_act_off  = (int *)calloc(ne, sizeof(int));
            e->cpu_act_cnt  = (int *)calloc(ne, sizeof(int));
            e->cpu_slot_tok = (int *)calloc(tot_slots, sizeof(int));
            e->cpu_slot_idx = (int *)calloc(tot_slots, sizeof(int));

            for (int i = 0; i < NC_MAX_WORKERS; i++) e->pool.worker_cpus[i] = -1;
            int n_phys = 0;
#ifdef __linux__
            n_phys = detect_physical_cpus(e->pool.worker_cpus, NC_MAX_WORKERS);
#endif
            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            int nw = (ncpu > 2) ? (int)(ncpu - 2) : 1;
            const char *th_env = getenv("NC_CPU_THREADS");
            if (th_env && atoi(th_env) > 0) nw = atoi(th_env);
            if (nw > NC_MAX_WORKERS) nw = NC_MAX_WORKERS;
            e->pool.n_workers = nw;
            pthread_mutex_init(&e->pool.mu, NULL);
            pthread_cond_init(&e->pool.cv, NULL);
#ifdef __linux__
            const char *pin_env = getenv("NC_PIN_CPU");
            if (pin_env && pin_env[0] == '1' && n_phys > 0 && nw <= n_phys) {
                pin_current_thread_to_cpu(e->pool.worker_cpus[0]);
            } else {
                for (int i = 0; i < NC_MAX_WORKERS; i++) e->pool.worker_cpus[i] = -1;
            }
#endif
            for (int i = 1; i < nw; i++) {
                e->pool.worker_args[i].pool = &e->pool;
                e->pool.worker_args[i].worker_idx = i;
                pthread_create(&e->pool.threads[i], NULL, cpu_worker_main, &e->pool.worker_args[i]);
            }
            if (e->verbose) {
                fprintf(stderr, "[nemochonk] hybrid MoE: %d layers in VRAM (IQ4S) + %d layers in DDR5 (MXFP4, warmed in %.2fs, %d AVX-VNNI threads, phys_cores=%d)\n",
                        e->n_gpu_moe, e->n_host_moe, warm_sec, nw, n_phys);
            }
        }

        if (e->verbose) {
            size_t fv = 0, tv = 0;
            pc_memory(&fv, &tv);
            double q_gib = (double)(total_q8_blk * 34LL + total_iq4_blk * 18LL) / (double)(1ULL << 30);
            fprintf(stderr, "[nemochonk] quantized trunk (%.2f GiB in %.1f ms) + %d GPU MoE layers (%.1f ms); free_vram=%.2f GiB (mtp=%d, depth=%d)\n",
                    q_gib, q_sec * 1e3, e->n_gpu_moe, exp_q_sec * 1e3,
                    (double)fv / (double)(1ULL << 30), e->mtp.present, e->mtp_depth);
        }
    }

    nc_metal_reset(e);
    return e;
}

static void free_block_runtime(NcBlockRuntime *br) {
    if (br->gdp_state)      pc_free(br->gdp_state);
    if (br->gdp_vring)      pc_free(br->gdp_vring);
    if (br->qkv_conv_state) pc_free(br->qkv_conv_state);
    if (br->qkv_conv_vring) pc_free(br->qkv_conv_vring);
    if (br->k_cache)        pc_free(br->k_cache);
    if (br->v_cache)        pc_free(br->v_cache);
    if (br->k_idx_cache)    pc_free(br->k_idx_cache);
    if (br->w1_qs_buf)      pc_free(br->w1_qs_buf);
    if (br->w1_ds_buf)      pc_free(br->w1_ds_buf);
    if (br->w2_qs_buf)      pc_free(br->w2_qs_buf);
    if (br->w2_ds_buf)      pc_free(br->w2_ds_buf);
    free(br->h_exp_desc);
}

void nc_metal_close(NcMetalEngine *e) {
    if (!e) return;
    if (e->pool.n_workers > 1) {
        pthread_mutex_lock(&e->pool.mu);
        atomic_store_explicit(&e->pool.shutdown, 1, memory_order_release);
        pthread_cond_broadcast(&e->pool.cv);
        pthread_mutex_unlock(&e->pool.mu);
        for (int i = 1; i < e->pool.n_workers; i++) {
            if (e->pool.threads[i]) pthread_join(e->pool.threads[i], NULL);
        }
        pthread_mutex_destroy(&e->pool.mu);
        pthread_cond_destroy(&e->pool.cv);
    }
    free(e->pool.x_q8);    free(e->pool.x_sum12);  free(e->pool.x_sc);
    free(e->pool.h_q8);    free(e->pool.h_sum12);  free(e->pool.h_sc);
    free(e->pool.slot_out);
    free(e->cpu_exp_cnt);  free(e->cpu_exp_cur);
    free(e->cpu_act_eid);  free(e->cpu_act_off);   free(e->cpu_act_cnt);
    free(e->cpu_slot_tok); free(e->cpu_slot_idx);

    if (e->s_main) pc_sync_stream(e->s_main);
    if (e->s_moe)  pc_sync_stream(e->s_moe);
    if (e->cc_d2h_worker) {
        pc_cc_worker_destroy(e->cc_d2h_worker);
        e->cc_d2h_worker = NULL;
    }

    for (int bi = 0; bi < NC_MAX_BLOCKS; bi++) free_block_runtime(&e->blocks[bi]);
    free_block_runtime(&e->mtp.blk);

    PcBuffer *bufs[] = {
        &e->q8_qs_buf, &e->q8_ds_buf, &e->iq4_qs_buf, &e->iq4_ds_buf,
        &e->gdp_conv_w_buf, &e->const_buf,
        &e->tok_buf, &e->draft_tok_buf, &e->catchup_tok_buf,
        &e->streams, &e->streams_pre, &e->x_mix, &e->u_mix,
        &e->x_bf16_a, &e->x_bf16_b, &e->xq_qs_a, &e->xq_ds_a, &e->xq_qs_b, &e->xq_ds_b,
        &e->gdp_in, &e->gdp_ab, &e->qkv_tilde, &e->o_gdp, &e->u_gdp,
        &e->mqa_in, &e->q_in_ln, &e->q_idx, &e->dsa_scores, &e->dsa_topk_idx,
        &e->mqa_split_ml, &e->mqa_split_acc, &e->attn_out,
        &e->x_ffn, &e->x_sc, &e->dense_h, &e->u_ffn, &e->u_shared,
        &e->gate_down, &e->topk_idx, &e->topk_w,
        &e->u_eids, &e->u_mask, &e->u_slot, &e->u_cnt,
        &e->exp_off, &e->exp_cnt, &e->gather_tok, &e->scatter_slot, &e->tile_pack,
        &e->x_lat_buf, &e->h_exp, &e->slot_out, &e->z_norm, &e->h_sh,
        &e->h_raw_buf, &e->h_final, &e->mtp_h_last, &e->mtp_h_in, &e->mtp_eh,
        &e->mtp_x, &e->mtp_normed, &e->draft_logits, &e->logits, &e->argmax_val, &e->argmax_idx
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) {
        if (*bufs[i]) pc_free(*bufs[i]);
    }
    if (e->h_tok_pinned)      pc_host_free(e->h_tok_pinned);
    if (e->h_logits_pinned)   pc_host_free(e->h_logits_pinned);
    if (e->h_topk_idx_pinned) pc_host_free(e->h_topk_idx_pinned);
    if (e->h_topk_w_pinned)   pc_host_free(e->h_topk_w_pinned);
    if (e->h_x_lat_pinned)    pc_host_free(e->h_x_lat_pinned);
    if (e->h_z_lat_pinned)    pc_host_free(e->h_z_lat_pinned);

    if (e->ev_sc_ready) pc_destroy_event(e->ev_sc_ready);
    if (e->ev_moe_done) pc_destroy_event(e->ev_moe_done);
    if (e->s_main)      pc_destroy_stream(e->s_main);
    if (e->s_moe)       pc_destroy_stream(e->s_moe);
    if (e->mod)         pc_unload(e->mod);

    for (int s = 0; s < e->n_shards; s++) {
        if (e->shards[s].base && e->shards[s].base != MAP_FAILED) munmap(e->shards[s].base, e->shards[s].map_size);
        if (e->shards[s].fd >= 0) close(e->shards[s].fd);
    }
    nc_tmap_free(&e->tmap);
    free(e);
}

void nc_metal_info(const NcMetalEngine *e, NcMetalInfo *out) {
    if (!e || !out) return;
    memset(out, 0, sizeof(*out));
    out->dim           = (int)e->cfg.dim;
    out->n_blocks      = (int)e->pat.n_blocks;
    out->n_gdp         = (int)e->pat.n_gdp;
    out->n_mqa         = (int)e->pat.n_mqa;
    out->n_dense       = (int)e->pat.n_dense;
    out->n_moe         = (int)e->pat.n_moe;
    out->vocab_size    = (int)e->cfg.vocab_size;
    out->max_seq       = e->max_seq;
    out->pos           = e->pos;
    out->dsa_topk      = (int)e->cfg.dsa_topk;
    out->mtp_ready     = e->mtp.present;
    out->mtp_depth     = e->mtp.present ? e->mtp_depth : 0;
    out->weights_bytes = e->weights_bytes;
    out->state_bytes   = e->state_bytes;
}

int nc_metal_pos(const NcMetalEngine *e) {
    return e ? e->pos : 0;
}

void nc_metal_reset(NcMetalEngine *e) {
    if (!e) return;
    int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
    int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
    int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
    size_t st_w = (size_t)e->cfg.gdp_n_heads * (size_t)e->cfg.gdp_v_head_dim * (size_t)e->cfg.gdp_qk_head_dim;
    size_t cv_w = (size_t)(d_q + d_k + d_v) * (size_t)(e->cfg.gdp_conv_k - 1);
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        if (br->spec.mixer_kind == 0) {
            pc_fill(br->gdp_state, 0u, st_w, e->s_main);
            pc_fill(br->qkv_conv_state, 0u, cv_w, e->s_main);
        }
    }
    pc_fill(e->mtp_h_last, 0u, (size_t)e->cfg.dim, e->s_main);
    pc_sync_stream(e->s_main);
    e->pos = 0;
    e->mtp_pos = 0;
    e->pending_vring_slot = -1;
    e->pending_mtp_catchup = 0;
    e->pending_h_slot = -1;
    e->logits_row_off = 0;
    e->gpu_argmax_valid = 0;
    e->host_logits_valid = 0;
}

/* ---- Sublayer & Hybrid Block Execution ---- */
static void eval_host_moe_cpu(NcMetalEngine *e, const NcBlockRuntime *br, int n_tok,
                              const float *x_in, int x_stride, int x_off) {
    int ne    = (int)e->cfg.moe_num_experts;
    int tk    = (int)e->cfg.moe_top_k;
    int e_lat = (int)e->cfg.moe_latent_dim;
    int e_hid = (int)e->cfg.moe_exp_hidden;
    int lat_blk = e_lat >> 5;
    int total_slots = n_tok * tk;

    /* 1. Quantize n_tok input latent vectors [n_tok, e_lat] into de-interleaved Q8 */
    for (int t = 0; t < n_tok; t++) {
        const float *xt = x_in + (size_t)t * (size_t)x_stride + (size_t)x_off;
        for (int b = 0; b < lat_blk; b++) {
            quantize_block32_deint(xt + (size_t)b * 32u,
                                   e->pool.x_q8    + ((size_t)t * (size_t)lat_blk + (size_t)b) * 32u,
                                   e->pool.x_sum12 +  (size_t)t * (size_t)lat_blk + (size_t)b,
                                   e->pool.x_sc    +  (size_t)t * (size_t)lat_blk + (size_t)b);
        }
    }

    /* 2. Group active (token, slot) pairs by expert_id */
    memset(e->cpu_exp_cnt, 0, (size_t)ne * sizeof(int));
    for (int s = 0; s < total_slots; s++) {
        uint32_t eid = e->h_topk_idx_pinned[s];
        if ((int)eid < ne) e->cpu_exp_cnt[eid]++;
    }
    int n_act = 0, cur = 0;
    for (int eid = 0; eid < ne; eid++) {
        int c = e->cpu_exp_cnt[eid];
        if (c > 0) {
            e->cpu_act_eid[n_act] = eid;
            e->cpu_act_off[n_act] = cur;
            e->cpu_act_cnt[n_act] = c;
            e->cpu_exp_cur[eid]   = cur;
            cur += c;
            n_act++;
        }
    }
    for (int s = 0; s < total_slots; s++) {
        int eid = (int)e->h_topk_idx_pinned[s];
        if (eid >= 0 && eid < ne) {
            int pos = e->cpu_exp_cur[eid]++;
            e->cpu_slot_tok[pos] = s / tk;
            e->cpu_slot_idx[pos] = s;
        }
    }

    /* 3. Dispatch 2-pass fine-grained AVX-VNNI job across persistent worker pool */
    e->pool.exps     = br->host_exps;
    e->pool.n_active = n_act;
    e->pool.act_eid  = e->cpu_act_eid;
    e->pool.act_off  = e->cpu_act_off;
    e->pool.act_cnt  = e->cpu_act_cnt;
    e->pool.slot_tok = e->cpu_slot_tok;
    e->pool.slot_idx = e->cpu_slot_idx;

    int w1_chunks = (e_hid + 127) >> 7;
    int w2_chunks = (e_lat + 63) >> 6;
    cpu_pool_dispatch(&e->pool, 1, n_act * w1_chunks);
    cpu_pool_dispatch(&e->pool, 2, n_act * w2_chunks);

    /* 4. Weighted combine [n_tok, tk, e_lat] -> h_z_lat_pinned [n_tok, e_lat] */
    for (int t = 0; t < n_tok; t++) {
        float *zdst = e->h_z_lat_pinned + (size_t)t * (size_t)e_lat;
        memset(zdst, 0, (size_t)e_lat * sizeof(float));
        const float *tw = e->h_topk_w_pinned + (size_t)t * (size_t)tk;
        const float *sb = e->pool.slot_out + (size_t)t * (size_t)tk * (size_t)e_lat;
        for (int k = 0; k < tk; k++) {
            float wk = tw[k];
            const float *sk = sb + (size_t)k * (size_t)e_lat;
            for (int c = 0; c < e_lat; c++) zdst[c] += wk * sk[c];
        }
    }
}

static int encode_mqa_sublayer(NcMetalEngine *e, NcBlockRuntime *br, int past_len, int n_tok, int launch_sc_read) {
    int D = (int)e->cfg.dim;
    int S = (int)e->cfg.n_streams;
    int H = (int)e->cfg.n_heads;
    int HD = (int)e->cfg.head_dim;
    int dsa_H = (int)e->cfg.dsa_n_heads;
    int dsa_D = (int)e->cfg.dsa_head_dim;
    int topk_dsa = (int)e->cfg.dsa_topk;
    int mqa_str = H * HD + 2 * HD + dsa_D + dsa_H;
    int k_off  = H * HD;
    int v_off  = k_off + HD;
    int ik_off = v_off + HD;
    int iw_off = ik_off + dsa_D;
    int kv_total = past_len + n_tok;
    int need_dsa = (kv_total > topk_dsa);

    if (n_tok > 8) {
        if (launch_pack_bf16(e, e->s_main, e->x_mix, 0, e->x_bf16_a, (int64_t)n_tok * D) != 0) return -1;
        if (need_dsa) {
            PcArg qln[8] = {
                arg_int(D), arg_int(D), arg_int(0), arg_f32(e->dsa_norm_eps),
                arg_buf(e->x_mix, 0, (int64_t)n_tok * D),
                arg_w_u16(e, &br->idx_q_norm_w), arg_w_u16(e, &br->idx_q_norm_b),
                arg_buf(e->q_in_ln, 0, (int64_t)n_tok * D)
            };
            if (pc_launch_groups(e->k[NK_LAYERNORM_STRIDED], n_tok, 128, qln, 8, e->s_main) != PC_OK) return -1;
        }
        if (launch_qmat(e, &br->q_mqa_in, e->x_mix, 0, e->x_bf16_a, 1, e->mqa_in, 0, n_tok) != 0) return -1;
        if (need_dsa) {
            if (launch_pack_bf16(e, e->s_main, e->q_in_ln, 0, e->x_bf16_b, (int64_t)n_tok * D) != 0) return -1;
        }
    } else {
        if (launch_qmat(e, &br->q_mqa_in, e->x_mix, 0, e->x_bf16_a, 0, e->mqa_in, 0, n_tok) != 0) return -1;
        if (need_dsa) {
            PcArg qln[8] = {
                arg_int(D), arg_int(D), arg_int(0), arg_f32(e->dsa_norm_eps),
                arg_buf(e->x_mix, 0, (int64_t)n_tok * D),
                arg_w_u16(e, &br->idx_q_norm_w), arg_w_u16(e, &br->idx_q_norm_b),
                arg_buf(e->q_in_ln, 0, (int64_t)n_tok * D)
            };
            if (pc_launch_groups(e->k[NK_LAYERNORM_STRIDED], n_tok, 128, qln, 8, e->s_main) != PC_OK) return -1;
        }
    }

    {
        PcArg kvs[14] = {
            arg_int(past_len), arg_int(HD), arg_int(dsa_D), arg_int(mqa_str),
            arg_int(k_off), arg_int(v_off), arg_int(ik_off), arg_f32(e->dsa_norm_eps),
            arg_buf(e->mqa_in, 0, (int64_t)n_tok * mqa_str),
            arg_w_u16(e, &br->idx_k_norm_w), arg_w_u16(e, &br->idx_k_norm_b),
            arg_buf(br->k_cache, 0, (int64_t)e->max_seq * HD),
            arg_buf(br->v_cache, 0, (int64_t)e->max_seq * HD),
            arg_buf(br->k_idx_cache, 0, (int64_t)e->max_seq * dsa_D)
        };
        if (pc_launch_groups(e->k[NK_MQA_KV_STORE_BF16], n_tok, 256, kvs, 14, e->s_main) != PC_OK) return -1;
        if (need_dsa) {
            if (launch_qmat(e, &br->q_idx_wq_b, e->q_in_ln, 0, e->x_bf16_b, (n_tok > 8), e->q_idx, 0, n_tok) != 0) return -1;
        }
    }

    if (need_dsa) {
        float wsc = 1.0f / sqrtf((float)(dsa_H * dsa_D));
        int64_t chunks = (kv_total + 63) / 64;
        int64_t dsa_items = (n_tok <= 4) ? chunks : ((int64_t)n_tok * chunks);
        PcArg da[10] = {
            arg_int(n_tok), arg_int(past_len), arg_int(kv_total),
            arg_int(mqa_str), arg_int(iw_off), arg_f32(wsc),
            arg_buf(e->q_idx, 0, (int64_t)n_tok * dsa_H * dsa_D),
            arg_buf(e->mqa_in, 0, (int64_t)n_tok * mqa_str),
            arg_buf(br->k_idx_cache, 0, (int64_t)e->max_seq * (dsa_D / 2)),
            arg_buf(e->dsa_scores, 0, (int64_t)n_tok * kv_total)
        };
        if (pc_launch_groups(e->k[NK_DSA_SCORES_WARP], dsa_items, 128, da, 10, e->s_main) != PC_OK) return -1;

        PcArg ta[5] = {
            arg_int(past_len), arg_int(kv_total), arg_int(topk_dsa),
            arg_buf(e->dsa_scores, 0, (int64_t)n_tok * kv_total),
            arg_buf(e->dsa_topk_idx, 0, (int64_t)n_tok * topk_dsa)
        };
        if (pc_launch_groups(e->k[NK_DSA_TOPK], n_tok, 256, ta, 5, e->s_main) != PC_OK) return -1;
    }

    {
        int n_splits = (n_tok <= 8 && kv_total >= 64) ? NC_MQA_SPLITS : 1;
        int sp_h_groups = (H + 15) / 16;
        int rd_h_groups = (H + 7) / 8;
        PcArg aa[14] = {
            arg_int(past_len), arg_int(H), arg_int(HD), arg_int(mqa_str),
            arg_int(topk_dsa), arg_int(need_dsa ? 1 : 0), arg_int(n_splits),
            arg_buf(e->mqa_in, 0, (int64_t)n_tok * mqa_str),
            arg_buf(br->k_cache, 0, (int64_t)e->max_seq * (HD / 2)),
            arg_buf(br->v_cache, 0, (int64_t)e->max_seq * (HD / 2)),
            arg_buf(e->dsa_topk_idx, 0, (int64_t)n_tok * topk_dsa),
            arg_buf(e->mqa_split_ml, 0, 8 * H * NC_MQA_SPLITS * 2),
            arg_buf(e->mqa_split_acc, 0, 8 * H * NC_MQA_SPLITS * HD),
            arg_buf(e->attn_out, 0, (int64_t)n_tok * H * HD)
        };
        if (pc_launch_groups(e->k[NK_MQA_ATTN_SPLIT], (int64_t)n_tok * sp_h_groups * n_splits, 256, aa, 14, e->s_main) != PC_OK) return -1;
        if (n_splits > 1) {
            PcArg ra[6] = {
                arg_int(H), arg_int(HD), arg_int(n_splits),
                arg_buf(e->mqa_split_ml, 0, 8 * H * NC_MQA_SPLITS * 2),
                arg_buf(e->mqa_split_acc, 0, 8 * H * NC_MQA_SPLITS * HD),
                arg_buf(e->attn_out, 0, (int64_t)n_tok * H * HD)
            };
            if (pc_launch_groups(e->k[NK_MQA_ATTN_REDUCE], (int64_t)n_tok * rd_h_groups, 256, ra, 6, e->s_main) != PC_OK) return -1;
        }
    }

    if (n_tok > 8) {
        if (launch_pack_bf16(e, e->s_main, e->attn_out, 0, e->x_bf16_a, (int64_t)n_tok * H * HD) != 0) return -1;
    }
    if (launch_qmat(e, &br->q_wo, e->attn_out, 0, e->x_bf16_a, (n_tok > 8), e->u_mix, 0, n_tok) != 0) return -1;
    if (launch_sc_read) {
        PcArg sca[9] = {
            arg_int(D), arg_int(S), arg_int(0), arg_f32(e->rms_eps),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_w_u16(e, &br->sc_read_logit),
            arg_w_u16(e, &br->sc_pre_norm),
            arg_buf(e->x_sc,        0, (int64_t)n_tok * D)
        };
        if (pc_launch_groups(e->k[NK_WIDE_READ_RMSNORM_EX], n_tok, 256, sca, 9, e->s_main) != PC_OK) return -1;
    }
    return 0;
}

static int encode_moe_sublayer_vram(NcMetalEngine *e, NcBlockRuntime *br, int n_tok) {
    int D = (int)e->cfg.dim;
    int ne = (int)e->cfg.moe_num_experts;
    int tk = (int)e->cfg.moe_top_k;
    int e_lat = (int)e->cfg.moe_latent_dim;
    int e_hid = (int)e->cfg.moe_exp_hidden;
    int gd_str = ne + e_lat;
    int64_t w1_blks = (int64_t)ne * e_hid * (e_lat / 32);
    int64_t w2_blks = (int64_t)ne * e_lat * (e_hid / 32);
    int64_t h_sh_elems = (int64_t)n_tok * e_hid;

    if (n_tok > 8) {
        if (launch_pack_bf16(e, e->s_main, e->x_sc,  0, e->x_bf16_a, (int64_t)n_tok * D) != 0) return -1;
        if (launch_pack_bf16(e, e->s_main, e->x_ffn, 0, e->x_bf16_b, (int64_t)n_tok * D) != 0) return -1;
        if (launch_qmat(e, &br->q_shared_w1, e->x_ffn, 0, e->x_bf16_b, 1, e->h_sh,      0, n_tok) != 0) return -1;
        if (launch_qmat(e, &br->q_gate_down, e->x_sc,  0, e->x_bf16_a, 1, e->gate_down, 0, n_tok) != 0) return -1;
    } else {
        if (launch_qmat(e, &br->q_shared_w1, e->x_ffn, 0, e->x_bf16_b, 0, e->h_sh,      0, n_tok) != 0) return -1;
        if (launch_qmat(e, &br->q_gate_down, e->x_sc,  0, e->x_bf16_a, 0, e->gate_down, 0, n_tok) != 0) return -1;
    }

    if (n_tok <= 8) {
        int max_u = n_tok * tk;
        if (max_u > ne) max_u = ne;
        int64_t w1_slot_elems = (int64_t)n_tok * tk * e_lat;
        int64_t h_exp_elems   = (int64_t)n_tok * tk * e_hid;

        PcArg cr_a[3] = { arg_int(h_sh_elems), arg_f32(e->clamp_scale), arg_buf(e->h_sh, 0, h_sh_elems) };
        PcArg rt_a[16] = {
            arg_int(ne), arg_int(tk), arg_int(n_tok), arg_int(gd_str),
            arg_int(1), arg_int(1), arg_f32(e->routed_scale),
            arg_buf(e->gate_down, 0, (int64_t)n_tok * gd_str),
            arg_w_f32(e, &br->router_biases),
            arg_buf(e->topk_idx,  0, (int64_t)n_tok * tk),
            arg_buf(e->topk_w,    0, (int64_t)n_tok * tk),
            arg_buf(e->u_eids,    0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask,    0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot,    0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,     0, 16),
            arg_buf(e->x_lat_buf, 0, (int64_t)n_tok * e_lat)
        };
        if (pc_launch_groups(e->k[NK_CLAMPED_RELU2], (h_sh_elems + 255) / 256, 256, cr_a, 3, e->s_main) != PC_OK) return -1;
        if (pc_launch_groups(e->k[NK_MOE_ROUTE_PLAN_NB], 1 + n_tok, 256, rt_a, 16, e->s_main) != PC_OK) return -1;
        if (launch_qmat(e, &br->q_shared_w2, e->h_sh, 0, e->x_bf16_a, 0, e->u_shared, 0, n_tok) != 0) return -1;

        /* Quantize x_lat_buf [n_tok, e_lat] -> xq_qs_b/ds_b & run W1 dp4a */
        int64_t q1_blks = (int64_t)n_tok * (e_lat / 32);
        PcArg q1_a[7] = {
            arg_int(n_tok), arg_int(e_lat), arg_int(e_lat), arg_int(0),
            arg_buf(e->x_lat_buf, 0, (int64_t)n_tok * e_lat),
            arg_buf(e->xq_qs_b, 0, q1_blks * 8),
            arg_buf(e->xq_ds_b, 0, q1_blks)
        };
        if (pc_launch_warps(e->k[NK_QUANT_ACT_Q8_STRIDED], q1_blks, 128, q1_a, 7, e->s_main) != PC_OK) return -1;

        PcArg w1_a[14] = {
            arg_int(e_hid), arg_int(e_lat), arg_int(n_tok), arg_int(tk), arg_int(0),
            arg_buf(br->w1_qs_buf, 0, w1_blks * 4),
            arg_buf(br->w1_ds_buf, 0, w1_blks),
            arg_buf(e->xq_qs_b, 0, q1_blks * 8),
            arg_buf(e->xq_ds_b, 0, q1_blks),
            arg_buf(e->u_eids, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot, 0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,  0, 16),
            arg_buf(e->h_exp,  0, h_exp_elems)
        };
        if (pc_launch_warps(e->k[NK_MOE_IQ4S_DP4A_NB], (int64_t)max_u * ((e_hid + 1) / 2), 128, w1_a, 14, e->s_main) != PC_OK) return -1;

        PcArg cr_exp[3] = { arg_int(h_exp_elems), arg_f32(e->clamp_scale), arg_buf(e->h_exp, 0, h_exp_elems) };
        if (pc_launch_groups(e->k[NK_CLAMPED_RELU2], (h_exp_elems + 255) / 256, 256, cr_exp, 3, e->s_main) != PC_OK) return -1;

        /* Quantize h_exp [n_tok * tk, e_hid] -> xq_qs_b/ds_b & run W2 dp4a */
        int64_t q2_blks = (int64_t)(n_tok * tk) * (e_hid / 32);
        PcArg q2_a[7] = {
            arg_int(n_tok * tk), arg_int(e_hid), arg_int(e_hid), arg_int(0),
            arg_buf(e->h_exp, 0, h_exp_elems),
            arg_buf(e->xq_qs_b, 0, q2_blks * 8),
            arg_buf(e->xq_ds_b, 0, q2_blks)
        };
        if (pc_launch_warps(e->k[NK_QUANT_ACT_Q8_STRIDED], q2_blks, 128, q2_a, 7, e->s_main) != PC_OK) return -1;

        PcArg w2_a[14] = {
            arg_int(e_lat), arg_int(e_hid), arg_int(n_tok), arg_int(tk), arg_int(1),
            arg_buf(br->w2_qs_buf, 0, w2_blks * 4),
            arg_buf(br->w2_ds_buf, 0, w2_blks),
            arg_buf(e->xq_qs_b,  0, q2_blks * 8),
            arg_buf(e->xq_ds_b,  0, q2_blks),
            arg_buf(e->u_eids,   0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask,   0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot,   0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,    0, 16),
            arg_buf(e->slot_out, 0, w1_slot_elems)
        };
        if (pc_launch_warps(e->k[NK_MOE_IQ4S_DP4A_NB], (int64_t)max_u * ((e_lat + 1) / 2), 128, w2_a, 14, e->s_main) != PC_OK) return -1;
    } else {
        int total_slots = n_tok * tk;
        int up_r_tiles  = (e_hid + 31) / 32;
        int dn_r_tiles  = (e_lat + 31) / 32;
        int max_tiles   = NC_MAX_EXPERTS + (total_slots / 32) + 1;

        PcArg cr_a[3] = { arg_int(h_sh_elems), arg_f32(e->clamp_scale), arg_buf(e->h_sh, 0, h_sh_elems) };
        PcArg rt_a[16] = {
            arg_int(ne), arg_int(tk), arg_int(n_tok), arg_int(gd_str),
            arg_int(0), arg_int(0), arg_f32(e->routed_scale),
            arg_buf(e->gate_down, 0, (int64_t)n_tok * gd_str),
            arg_w_f32(e, &br->router_biases),
            arg_buf(e->topk_idx, 0, total_slots),
            arg_buf(e->topk_w,   0, total_slots),
            arg_buf(e->u_eids, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot, 0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,  0, 16),
            arg_buf(e->x_lat_buf, 0, 1)
        };
        if (pc_launch_groups(e->k[NK_CLAMPED_RELU2], (h_sh_elems + 255) / 256, 256, cr_a, 3, e->s_main) != PC_OK) return -1;
        if (pc_launch_groups(e->k[NK_MOE_ROUTE_PLAN_NB], (n_tok + 7) / 8, 256, rt_a, 16, e->s_main) != PC_OK) return -1;

        PcArg pl_a[12] = {
            arg_int(ne), arg_int(tk), arg_int(total_slots), arg_int(up_r_tiles), arg_int(dn_r_tiles),
            arg_buf(e->topk_idx,     0, total_slots),
            arg_buf(e->exp_off,      0, NC_MAX_EXPERTS),
            arg_buf(e->exp_cnt,      0, NC_MAX_EXPERTS),
            arg_buf(e->gather_tok,   0, total_slots),
            arg_buf(e->scatter_slot, 0, total_slots),
            arg_buf(e->tile_pack,    0, 4096),
            arg_buf(e->u_cnt,        0, 16)
        };
        if (pc_launch_groups(e->k[NK_MOE_PREFILL_PLAN], 1, 256, pl_a, 12, e->s_main) != PC_OK) return -1;
        if (launch_pack_bf16(e, e->s_main, e->h_sh, 0, e->x_bf16_a, h_sh_elems) != 0) return -1;
        if (launch_qmat(e, &br->q_shared_w2, e->h_sh, 0, e->x_bf16_a, 1, e->u_shared, 0, n_tok) != 0) return -1;

        PcArg g1_a[17] = {
            arg_int(e_hid), arg_int(e_lat), arg_int(ne), arg_int(1),
            arg_int(gd_str), arg_int(ne), arg_f32(e->clamp_scale),
            arg_buf(br->w1_qs_buf,   0, w1_blks * 4),
            arg_buf(br->w1_ds_buf,   0, w1_blks),
            arg_buf(e->gate_down,    0, (int64_t)n_tok * gd_str),
            arg_buf(e->exp_off,      0, NC_MAX_EXPERTS),
            arg_buf(e->exp_cnt,      0, NC_MAX_EXPERTS),
            arg_buf(e->gather_tok,   0, total_slots),
            arg_buf(e->scatter_slot, 0, total_slots),
            arg_buf(e->tile_pack,    0, 4096),
            arg_buf(e->u_cnt,        0, 16),
            arg_buf(e->h_exp,        0, (int64_t)total_slots * e_hid)
        };
        if (pc_launch_groups(e->k[NK_MM_MOE_IQ4S_GROUPED], (int64_t)max_tiles * up_r_tiles, 128, g1_a, 17, e->s_main) != PC_OK) return -1;

        PcArg g2_a[17] = {
            arg_int(e_lat), arg_int(e_hid), arg_int(ne), arg_int(0),
            arg_int(e_hid), arg_int(0), arg_f32(e->clamp_scale),
            arg_buf(br->w2_qs_buf,   0, w2_blks * 4),
            arg_buf(br->w2_ds_buf,   0, w2_blks),
            arg_buf(e->h_exp,        0, (int64_t)total_slots * e_hid),
            arg_buf(e->exp_off,      0, NC_MAX_EXPERTS),
            arg_buf(e->exp_cnt,      0, NC_MAX_EXPERTS),
            arg_buf(e->gather_tok,   0, total_slots),
            arg_buf(e->scatter_slot, 0, total_slots),
            arg_buf(e->tile_pack,    0, 4096),
            arg_buf(e->u_cnt,        0, 16),
            arg_buf(e->slot_out,     0, (int64_t)total_slots * e_lat)
        };
        if (pc_launch_groups(e->k[NK_MM_MOE_IQ4S_GROUPED], (int64_t)max_tiles * dn_r_tiles, 128, g2_a, 17, e->s_main) != PC_OK) return -1;
    }

    {
        PcArg cb_a[7] = {
            arg_int(tk), arg_int(e_lat), arg_f32(e->rms_eps),
            arg_buf(e->topk_w,   0, (int64_t)n_tok * tk),
            arg_buf(e->slot_out, 0, (int64_t)n_tok * tk * e_lat),
            arg_w_u16(e, &br->exp_norm),
            arg_buf(e->z_norm,   0, (int64_t)n_tok * e_lat)
        };
        if (pc_launch_groups(e->k[NK_MOE_COMBINE_RMSNORM], n_tok, 256, cb_a, 7, e->s_main) != PC_OK) return -1;
    }
    return launch_qmat(e, &br->q_exp_up, e->z_norm, 0, e->x_bf16_a, 0, e->u_ffn, 0, n_tok);
}

static int encode_gdp_mixer_only(NcMetalEngine *e, NcBlockRuntime *br, int n_tok, int save_vring) {
    int D      = (int)e->cfg.dim;
    int gdp_H  = (int)e->cfg.gdp_n_heads;
    int gdp_P  = (int)e->cfg.gdp_num_hh;
    int gdp_Dk = (int)e->cfg.gdp_qk_head_dim;
    int gdp_Dv = (int)e->cfg.gdp_v_head_dim;
    int d_q    = gdp_H * gdp_Dk;
    int d_k    = gdp_H * gdp_P * gdp_Dk;
    int d_v    = gdp_H * gdp_P * gdp_Dv;
    int d_o    = gdp_H * gdp_Dv;
    int d_conv = d_q + d_k + d_v;
    int gdp_proj_str = d_conv + d_o;
    int gdp_ab_str   = gdp_H + gdp_H * gdp_P;
    int z_off  = d_conv;
    int64_t st_el = (int64_t)gdp_H * gdp_Dv * gdp_Dk;
    int64_t cv_el = (int64_t)d_conv * (e->cfg.gdp_conv_k - 1);

    if (n_tok > 8) {
        if (launch_pack_bf16(e, e->s_main, e->x_mix, 0, e->x_bf16_a, (int64_t)n_tok * D) != 0) return -1;
        if (launch_qmat(e, &br->q_gdp_proj, e->x_mix, 0, e->x_bf16_a, 1, e->gdp_in, 0, n_tok) != 0) return -1;
        if (launch_qmat(e, &br->q_gdp_ab,   e->x_mix, 0, e->x_bf16_a, 1, e->gdp_ab, 0, n_tok) != 0) return -1;
    } else {
        if (launch_qmat(e, &br->q_gdp_proj, e->x_mix, 0, e->x_bf16_a, 0, e->gdp_in, 0, n_tok) != 0) return -1;
        if (launch_qmat(e, &br->q_gdp_ab,   e->x_mix, 0, e->x_bf16_a, 0, e->gdp_ab, 0, n_tok) != 0) return -1;
    }

    PcArg ca[9] = {
        arg_int(n_tok), arg_int(d_conv), arg_int(gdp_proj_str), arg_int(save_vring),
        arg_buf(e->gdp_in, 0, (int64_t)n_tok * gdp_proj_str),
        arg_buf(e->gdp_conv_w_buf, br->conv_w_u16_off * (int64_t)sizeof(uint16_t), (int64_t)d_conv * 4),
        arg_buf(br->qkv_conv_state, 0, cv_el),
        arg_buf(br->qkv_conv_vring, 0, 8 * cv_el),
        arg_buf(e->qkv_tilde, 0, (int64_t)n_tok * d_conv)
    };
    if (pc_launch_groups(e->k[NK_GDP_CONV_SILU_STRIDED], (d_conv + 127) / 128, 128, ca, 9, e->s_main) != PC_OK) return -1;

    PcArg ga[16] = {
        arg_int(n_tok), arg_int(gdp_H), arg_int(gdp_P), arg_int(gdp_Dk), arg_int(gdp_Dv),
        arg_int(gdp_ab_str), arg_int(0), arg_int(gdp_H), arg_int(save_vring),
        arg_buf(e->qkv_tilde, 0, (int64_t)n_tok * d_conv),
        arg_buf(e->gdp_ab,    0, (int64_t)n_tok * gdp_ab_str),
        arg_w_u16(e, &br->a_log),
        arg_w_u16(e, &br->dt_bias),
        arg_buf(br->gdp_state, 0, st_el),
        arg_buf(br->gdp_vring, 0, 8 * st_el),
        arg_buf(e->o_gdp,     0, (int64_t)n_tok * d_o)
    };
    if (pc_launch_groups(e->k[NK_GDP_RECUR_STRIDED], (int64_t)gdp_H * (gdp_Dv / 4), 128, ga, 16, e->s_main) != PC_OK) return -1;

    PcArg na[9] = {
        arg_int(gdp_H), arg_int(gdp_Dv), arg_int(gdp_proj_str), arg_int(z_off), arg_f32(e->rms_eps),
        arg_buf(e->o_gdp,  0, (int64_t)n_tok * d_o),
        arg_buf(e->gdp_in, 0, (int64_t)n_tok * gdp_proj_str),
        arg_w_u16(e, &br->o_norm),
        arg_buf(e->u_gdp,  0, (int64_t)n_tok * d_o)
    };
    if (pc_launch_groups(e->k[NK_GDP_OUT_NORM_STRIDED], (int64_t)n_tok * gdp_H, 64, na, 9, e->s_main) != PC_OK) return -1;

    if (n_tok > 8) {
        if (launch_pack_bf16(e, e->s_main, e->u_gdp, 0, e->x_bf16_a, (int64_t)n_tok * d_o) != 0) return -1;
    }
    return launch_qmat(e, &br->q_wo, e->u_gdp, 0, e->x_bf16_a, (n_tok > 8), e->u_mix, 0, n_tok);
}

static int launch_wide_write_or_fuse(NcMetalEngine *e, int n_tok,
                                     int has_aux, PcBuffer upd_buf, PcBuffer aux_buf,
                                     const NcW *write_logit, const NcW *ret_logit,
                                     const NcW *next_read_logit, const NcW *next_norm_w,
                                     PcBuffer next_out_buf, int next_save_pre) {
    int D = (int)e->cfg.dim;
    int S = (int)e->cfg.n_streams;
    if (next_out_buf) {
        PcArg fa[15] = {
            arg_int(D), arg_int(S), arg_int(has_aux), arg_int(next_save_pre),
            arg_f32(e->max_forget), arg_f32(e->rms_eps),
            arg_buf(e->streams,     0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_buf(upd_buf,        0, (int64_t)n_tok * D),
            arg_buf(aux_buf,        0, (int64_t)n_tok * D),
            arg_w_u16(e, write_logit),
            arg_w_u16(e, ret_logit),
            arg_w_u16(e, next_read_logit),
            arg_w_u16(e, next_norm_w),
            arg_buf(next_out_buf,   0, (int64_t)n_tok * D)
        };
        return (pc_launch_groups(e->k[NK_WIDE_WRITE_READ_EX], n_tok, 256, fa, 15, e->s_main) == PC_OK) ? 0 : -1;
    }
    PcArg wa[9] = {
        arg_int(D), arg_int(S), arg_int(has_aux), arg_f32(e->max_forget),
        arg_buf(e->streams, 0, (int64_t)n_tok * S * D),
        arg_buf(upd_buf,    0, (int64_t)n_tok * D),
        arg_buf(aux_buf,    0, (int64_t)n_tok * D),
        arg_w_u16(e, write_logit),
        arg_w_u16(e, ret_logit)
    };
    return (pc_launch_groups(e->k[NK_WIDE_WRITE_EX], n_tok, 256, wa, 9, e->s_main) == PC_OK) ? 0 : -1;
}

/* Overlapped Hybrid Block: launches Shortcut MoE router first, kicks off async DtoH on s_moe,
   enqueues the ENTIRE GPU Mixer + shared_experts on s_main, runs 26-thread AVX-VNNI DDR5 MoE
   in parallel on CPU, uploads 12 KB z_lat on s_moe, and merges u_ffn + u_shared on s_main! */
static int run_hybrid_host_moe_block(NcMetalEngine *e, NcBlockRuntime *br, NcBlockRuntime *nbr,
                                     int past_len, int n_tok, int save_vring, int next_save_pre, int is_mtp) {
    int D = (int)e->cfg.dim;
    int S = (int)e->cfg.n_streams;
    int ne = (int)e->cfg.moe_num_experts;
    int tk = (int)e->cfg.moe_top_k;
    int e_lat = (int)e->cfg.moe_latent_dim;
    int e_hid = (int)e->cfg.moe_exp_hidden;
    int gd_str = ne + e_lat;
    int total_slots = n_tok * tk;
    int64_t h_sh_elems = (int64_t)n_tok * e_hid;

    /* 1. Compute x_sc -> gate_down -> route_plan on s_main (~0.025 ms for B=4) */
    if (!is_mtp) {
        PcArg sca[9] = {
            arg_int(D), arg_int(S), arg_int(0), arg_f32(e->rms_eps),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_w_u16(e, &br->sc_read_logit),
            arg_w_u16(e, &br->sc_pre_norm),
            arg_buf(e->x_sc,        0, (int64_t)n_tok * D)
        };
        if (pc_launch_groups(e->k[NK_WIDE_READ_RMSNORM_EX], n_tok, 256, sca, 9, e->s_main) != PC_OK) return -1;
    }
    if (launch_qmat(e, &br->q_gate_down, e->x_sc, 0, e->x_bf16_a, 0, e->gate_down, 0, n_tok) != 0) return -1;
    {
        int is_small = (n_tok <= 8);
        PcArg rt_a[16] = {
            arg_int(ne), arg_int(tk), arg_int(n_tok), arg_int(gd_str),
            arg_int(is_small ? 1 : 0), arg_int(is_small ? 1 : 0), arg_f32(e->routed_scale),
            arg_buf(e->gate_down, 0, (int64_t)n_tok * gd_str),
            arg_w_f32(e, &br->router_biases),
            arg_buf(e->topk_idx,  0, total_slots),
            arg_buf(e->topk_w,    0, total_slots),
            arg_buf(e->u_eids,    0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask,    0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot,    0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,     0, 16),
            arg_buf(e->x_lat_buf, 0, is_small ? ((int64_t)n_tok * e_lat) : 1)
        };
        int64_t rt_grps = is_small ? (1 + n_tok) : ((n_tok + 7) / 8);
        if (pc_launch_groups(e->k[NK_MOE_ROUTE_PLAN_NB], rt_grps, 256, rt_a, 16, e->s_main) != PC_OK) return -1;
    }
    if (pc_record(e->ev_sc_ready, e->s_main) != PC_OK ||
        pc_wait(e->s_moe, e->ev_sc_ready) != PC_OK) return -1;

    /* 2. Kick off async DtoH of routing + latent activations (via PcAsyncD2HWorker under CC so
          encrypted bounce-buffer copies do not stall s_main kernel submission in Step 3!) */
    PcCopyDone *moe_cc_done = NULL;
    if (e->cc_d2h_worker) {
        PcCcD2HSlice moe_sl[3] = {
            { e->h_topk_idx_pinned, e->topk_idx, (size_t)total_slots * sizeof(uint32_t) },
            { e->h_topk_w_pinned,   e->topk_w,   (size_t)total_slots * sizeof(float) },
            { e->h_x_lat_pinned,
              (n_tok <= 8) ? e->x_lat_buf : e->gate_down,
              (size_t)n_tok * (size_t)((n_tok <= 8) ? e_lat : gd_str) * sizeof(float) }
        };
        if (pc_cc_worker_submit_d2h_batch(e->cc_d2h_worker, e->s_main, moe_sl, 3u, &moe_cc_done) != PC_OK) return -1;
    } else {
        if (pc_download(e->h_topk_idx_pinned, e->topk_idx, (size_t)total_slots * sizeof(uint32_t), e->s_moe) != PC_OK ||
            pc_download(e->h_topk_w_pinned,   e->topk_w,   (size_t)total_slots * sizeof(float),    e->s_moe) != PC_OK) return -1;
        if (n_tok <= 8) {
            if (pc_download(e->h_x_lat_pinned, e->x_lat_buf, (size_t)n_tok * (size_t)e_lat * sizeof(float), e->s_moe) != PC_OK) return -1;
        } else {
            if (pc_download(e->h_x_lat_pinned, e->gate_down, (size_t)n_tok * (size_t)gd_str * sizeof(float), e->s_moe) != PC_OK) return -1;
        }
    }

    /* 3. Enqueue ENTIRE GPU Mixer + FFN pre-norm + shared_experts onto s_main BEFORE syncing s_moe! */
    int step3_err = 0;
    if (br->spec.mixer_kind == 0) {
        if (encode_gdp_mixer_only(e, br, n_tok, save_vring) != 0) step3_err = -1;
    } else {
        if (encode_mqa_sublayer(e, br, past_len, n_tok, 0) != 0) step3_err = -1;
    }
    if (!step3_err) {
        if (is_mtp) {
            PcArg fn[6] = {
                arg_int(D), arg_f32(e->rms_eps),
                arg_buf(e->mtp_x, 0, (int64_t)n_tok * D),
                arg_buf(e->u_mix, 0, (int64_t)n_tok * D),
                arg_w_u16(e, &br->ffn_norm),
                arg_buf(e->x_ffn, 0, (int64_t)n_tok * D)
            };
            if (pc_launch_groups(e->k[NK_ADD_RMSNORM_BF16], n_tok, 256, fn, 6, e->s_main) != PC_OK) step3_err = -1;
        } else {
            if (launch_wide_write_or_fuse(e, n_tok, 0, e->u_mix, e->u_mix,
                                          &br->attn_write_logit, &br->attn_ret_logit,
                                          &br->ffn_read_logit, &br->ffn_norm,
                                          e->x_ffn, 0) != 0) step3_err = -1;
        }
    }
    if (!step3_err && launch_qmat(e, &br->q_shared_w1, e->x_ffn, 0, e->x_bf16_a, 0, e->h_sh, 0, n_tok) != 0) step3_err = -1;
    if (!step3_err) {
        PcArg cr_a[3] = { arg_int(h_sh_elems), arg_f32(e->clamp_scale), arg_buf(e->h_sh, 0, h_sh_elems) };
        if (pc_launch_groups(e->k[NK_CLAMPED_RELU2], (h_sh_elems + 255) / 256, 256, cr_a, 3, e->s_main) != PC_OK) step3_err = -1;
    }
    if (!step3_err && launch_qmat(e, &br->q_shared_w2, e->h_sh, 0, e->x_bf16_a, 0, e->u_shared, 0, n_tok) != 0) step3_err = -1;
    if (step3_err) {
        if (moe_cc_done) (void)pc_cc_done_wait_and_release(moe_cc_done);
        return -1;
    }

    /* 4. Run 26-thread AVX-VNNI DDR5 MoE on CPU concurrently while GPU executes Step 3! */
    if (moe_cc_done) {
        if (pc_cc_done_wait_and_release(moe_cc_done) != PC_OK) return -1;
    } else {
        if (pc_sync_stream(e->s_moe) != PC_OK) return -1;
    }
    if (n_tok <= 8) {
        eval_host_moe_cpu(e, br, n_tok, e->h_x_lat_pinned, e_lat, 0);
    } else {
        eval_host_moe_cpu(e, br, n_tok, e->h_x_lat_pinned, gd_str, ne);
    }

    /* 5. Upload combined z_lat [n_tok, e_lat] on s_moe, join to s_main, norm + exp_up + wide_write */
    if (pc_upload(e->slot_out, e->h_z_lat_pinned, (size_t)n_tok * (size_t)e_lat * sizeof(float), e->s_moe) != PC_OK ||
        pc_record(e->ev_moe_done, e->s_moe) != PC_OK ||
        pc_wait(e->s_main, e->ev_moe_done) != PC_OK) return -1;
    {
        PcArg rn_a[5] = {
            arg_int(e_lat), arg_f32(e->rms_eps),
            arg_buf(e->slot_out, 0, (int64_t)n_tok * e_lat),
            arg_w_u16(e, &br->exp_norm),
            arg_buf(e->z_norm,   0, (int64_t)n_tok * e_lat)
        };
        if (pc_launch_groups(e->k[NK_RMSNORM_BF16], n_tok, 256, rn_a, 5, e->s_main) != PC_OK) return -1;
    }
    if (launch_qmat(e, &br->q_exp_up, e->z_norm, 0, e->x_bf16_a, 0, e->u_ffn, 0, n_tok) != 0) return -1;

    if (!is_mtp) {
        if (launch_wide_write_or_fuse(e, n_tok, 1, e->u_ffn, e->u_shared,
                                      &br->ffn_write_logit, &br->ffn_ret_logit,
                                      nbr ? &nbr->attn_read_logit : NULL,
                                      nbr ? &nbr->attn_norm : NULL,
                                      nbr ? e->x_mix : (PcBuffer)0, next_save_pre) != 0) return -1;
    }
    return 0;
}

static int encode_mtp_forward(NcMetalEngine *e, PcBuffer tok_buf, int tok_off_elems,
                              PcBuffer h_buf, int h_off_elems, int n_tok, int want_draft_out_slot) {
    if (!e->mtp.present || n_tok <= 0) return 0;
    if (e->mtp_pos + n_tok > e->max_seq) return -1;
    NcMtpRuntime *mt = &e->mtp;
    NcBlockRuntime *mb = &mt->blk;
    int D = (int)e->cfg.dim;

    {
        PcArg fa[9] = {
            arg_int(n_tok), arg_int(D), arg_f32(e->rms_eps),
            arg_buf(tok_buf, (int64_t)tok_off_elems * (int64_t)sizeof(uint32_t), n_tok),
            arg_w_u16(e, &e->tok_emb),
            arg_buf(h_buf, (int64_t)h_off_elems * D * (int64_t)sizeof(float), (int64_t)n_tok * D),
            arg_w_u16(e, &mt->norm_e),
            arg_w_u16(e, &mt->norm_h),
            arg_buf(e->mtp_eh, 0, (int64_t)n_tok * 2 * D)
        };
        if (pc_launch_groups(e->k[NK_MTP_FUSE_IN], n_tok, 256, fa, 9, e->s_main) != PC_OK) return -1;
    }
    if (launch_qmat(e, &mt->q_linear, e->mtp_eh, 0, e->x_bf16_a, 0, e->mtp_x, 0, n_tok) != 0) return -1;

    {
        PcArg an[5] = { arg_int(D), arg_f32(e->rms_eps), arg_buf(e->mtp_x, 0, (int64_t)n_tok * D), arg_w_u16(e, &mb->attn_norm),   arg_buf(e->x_mix, 0, (int64_t)n_tok * D) };
        PcArg sn[5] = { arg_int(D), arg_f32(e->rms_eps), arg_buf(e->mtp_x, 0, (int64_t)n_tok * D), arg_w_u16(e, &mb->sc_pre_norm), arg_buf(e->x_sc,  0, (int64_t)n_tok * D) };
        if (pc_launch_groups(e->k[NK_RMSNORM_BF16], n_tok, 256, an, 5, e->s_main) != PC_OK ||
            pc_launch_groups(e->k[NK_RMSNORM_BF16], n_tok, 256, sn, 5, e->s_main) != PC_OK) return -1;
    }

    if (mb->host_offload) {
        if (run_hybrid_host_moe_block(e, mb, NULL, e->mtp_pos, n_tok, 0, 0, 1) != 0) return -1;
    } else {
        if (encode_mqa_sublayer(e, mb, e->mtp_pos, n_tok, 0) != 0) return -1;
        PcArg fn[6] = {
            arg_int(D), arg_f32(e->rms_eps),
            arg_buf(e->mtp_x, 0, (int64_t)n_tok * D),
            arg_buf(e->u_mix, 0, (int64_t)n_tok * D),
            arg_w_u16(e, &mb->ffn_norm),
            arg_buf(e->x_ffn, 0, (int64_t)n_tok * D)
        };
        if (pc_launch_groups(e->k[NK_ADD_RMSNORM_BF16], n_tok, 256, fn, 6, e->s_main) != PC_OK) return -1;
        if (encode_moe_sublayer_vram(e, mb, n_tok) != 0) return -1;
    }

    {
        int do_norm = (want_draft_out_slot >= 0) ? 1 : 0;
        PcArg on[8] = {
            arg_int(D), arg_int(do_norm), arg_f32(e->rms_eps),
            arg_buf(e->mtp_x,      0, (int64_t)n_tok * D),
            arg_buf(e->u_ffn,      0, (int64_t)n_tok * D),
            arg_buf(e->u_shared,   0, (int64_t)n_tok * D),
            arg_w_u16(e, &mt->norm_out),
            arg_buf(e->mtp_normed, 0, D)
        };
        if (pc_launch_groups(e->k[NK_ADD2_RMSNORM_BF16], n_tok, 256, on, 8, e->s_main) != PC_OK) return -1;
    }

    if (want_draft_out_slot >= 0) {
        if (launch_qmat(e, &e->q_draft_lm_head, e->mtp_normed, 0, e->x_bf16_a, 0, e->draft_logits, 0, 1) != 0) return -1;
        if (launch_argmax(e, e->draft_logits, 0, 1, want_draft_out_slot) != 0) return -1;
    }
    e->mtp_pos += n_tok;
    return 0;
}

static int flush_pending_gpu_state(NcMetalEngine *e) {
    int D = (int)e->cfg.dim;
    if (e->pending_vring_slot >= 0) {
        int slot = e->pending_vring_slot;
        int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
        int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
        int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
        int64_t st_el = e->cfg.gdp_n_heads * e->cfg.gdp_v_head_dim * e->cfg.gdp_qk_head_dim;
        int64_t cv_el = (int64_t)(d_q + d_k + d_v) * (e->cfg.gdp_conv_k - 1);
        for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
            NcBlockRuntime *br = &e->blocks[bi];
            if (br->spec.mixer_kind == 0) {
                PcArg sa[4] = { arg_int(st_el), arg_int(slot), arg_buf(br->gdp_vring, 0, 8 * st_el), arg_buf(br->gdp_state, 0, st_el) };
                PcArg ca[4] = { arg_int(cv_el), arg_int(slot), arg_buf(br->qkv_conv_vring, 0, 8 * cv_el), arg_buf(br->qkv_conv_state, 0, cv_el) };
                if (pc_launch_groups(e->k[NK_GDP_RESTORE_VRING], (st_el + 255) / 256, 256, sa, 4, e->s_main) != PC_OK ||
                    pc_launch_groups(e->k[NK_GDP_RESTORE_VRING], (cv_el + 255) / 256, 256, ca, 4, e->s_main) != PC_OK) return -1;
            }
        }
        e->pending_vring_slot = -1;
    }

    if (e->pending_h_slot >= 0) {
        PcBuffer h_src = e->mtp_post_norm ? e->h_final : e->h_raw_buf;
        PcArg ha[3] = {
            arg_int(D),
            arg_buf(h_src, (int64_t)e->pending_h_slot * D * (int64_t)sizeof(float), D),
            arg_buf(e->mtp_h_last, 0, D)
        };
        if (pc_launch_groups(e->k[NK_COPY_F32], (D + 255) / 256, 256, ha, 3, e->s_main) != PC_OK) return -1;
        e->pending_h_slot = -1;
    }

    if (e->pending_mtp_catchup > 0) {
        int n_cu = e->pending_mtp_catchup;
        e->pending_mtp_catchup = 0;
        memcpy(e->h_tok_pinned + 24, e->catchup_toks, (size_t)n_cu * sizeof(uint32_t));
        if (pc_upload(e->catchup_tok_buf, e->h_tok_pinned + 24, (size_t)n_cu * sizeof(uint32_t), e->s_main) != PC_OK) return -1;
        PcBuffer h_src = e->mtp_post_norm ? e->h_final : e->h_raw_buf;
        if (encode_mtp_forward(e, e->catchup_tok_buf, 0, h_src, 0, n_cu, -1) != 0) return -1;
    }
    return 0;
}

struct NcStateSnap {
    int      pos;
    int      mtp_pos;
    int      n_gdp;
    size_t   gdp_bytes;
    size_t   conv_bytes;
    size_t   mtp_h_bytes;
    uint8_t *data;
};

NcStateSnap *nc_metal_snap_save(NcMetalEngine *e) {
    if (!e) return NULL;
    if (e->pending_vring_slot >= 0 || e->pending_h_slot >= 0 || e->pending_mtp_catchup > 0) {
        if (flush_pending_gpu_state(e) != 0 || pc_sync_stream(e->s_main) != PC_OK) return NULL;
    }
    NcStateSnap *s = (NcStateSnap *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
    int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
    int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
    s->pos = e->pos;
    s->mtp_pos = e->mtp_pos;
    s->n_gdp = (int)e->pat.n_gdp;
    s->gdp_bytes   = (size_t)e->cfg.gdp_n_heads * (size_t)e->cfg.gdp_v_head_dim * (size_t)e->cfg.gdp_qk_head_dim * sizeof(float);
    s->conv_bytes  = (size_t)(d_q + d_k + d_v) * (size_t)(e->cfg.gdp_conv_k - 1) * sizeof(float);
    s->mtp_h_bytes = (size_t)e->cfg.dim * sizeof(float);
    size_t total   = (size_t)s->n_gdp * (s->gdp_bytes + s->conv_bytes) + s->mtp_h_bytes;
    s->data = (uint8_t *)malloc(total);
    if (!s->data) { free(s); return NULL; }
    uint8_t *p = s->data;
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        const NcBlockRuntime *br = &e->blocks[bi];
        if (br->spec.mixer_kind == 0) {
            if (pc_download(p, br->gdp_state, s->gdp_bytes, e->s_main) != PC_OK)       { free(s->data); free(s); return NULL; }
            p += s->gdp_bytes;
            if (pc_download(p, br->qkv_conv_state, s->conv_bytes, e->s_main) != PC_OK) { free(s->data); free(s); return NULL; }
            p += s->conv_bytes;
        }
    }
    if (pc_download(p, e->mtp_h_last, s->mtp_h_bytes, e->s_main) != PC_OK ||
        pc_sync_stream(e->s_main) != PC_OK) {
        free(s->data); free(s); return NULL;
    }
    return s;
}

int nc_metal_snap_restore(NcMetalEngine *e, const NcStateSnap *s) {
    if (!e || !s || !s->data || s->n_gdp != (int)e->pat.n_gdp) return -1;
    const uint8_t *p = s->data;
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        if (br->spec.mixer_kind == 0) {
            if (pc_upload(br->gdp_state, p, s->gdp_bytes, e->s_main) != PC_OK) return -1;
            p += s->gdp_bytes;
            if (pc_upload(br->qkv_conv_state, p, s->conv_bytes, e->s_main) != PC_OK) return -1;
            p += s->conv_bytes;
        }
    }
    if (pc_upload(e->mtp_h_last, p, s->mtp_h_bytes, e->s_main) != PC_OK ||
        pc_sync_stream(e->s_main) != PC_OK) return -1;
    e->pos = s->pos;
    e->mtp_pos = s->mtp_pos;
    e->pending_vring_slot = -1;
    e->pending_mtp_catchup = 0;
    e->pending_h_slot = -1;
    e->gpu_argmax_valid = 0;
    e->host_logits_valid = 0;
    return 0;
}

void nc_metal_snap_free(NcStateSnap *s) {
    if (!s) return;
    free(s->data);
    free(s);
}

static int encode_trunk_blocks(NcMetalEngine *e, PcBuffer tok_in_buf,
                               int past_len, int n_tok, int save_vring, int readout_mode) {
    int D = (int)e->cfg.dim;
    int S = (int)e->cfg.n_streams;
    int n_blocks = (int)e->pat.n_blocks;
    int f_hid = (int)e->cfg.hidden_dim;

    {
        PcArg ea[6] = {
            arg_int(n_tok), arg_int(D), arg_int(S),
            arg_buf(tok_in_buf, 0, n_tok),
            arg_w_u16(e, &e->tok_emb),
            arg_buf(e->streams, 0, (int64_t)n_tok * S * D)
        };
        if (pc_launch_groups(e->k[NK_EMBED_BF16], n_tok, 256, ea, 6, e->s_main) != PC_OK) return -1;
    }

    if (n_blocks > 0) {
        NcBlockRuntime *br0 = &e->blocks[0];
        int save_pre0 = (br0->spec.ffn_kind == 2) ? 1 : 0;
        PcArg ra[9] = {
            arg_int(D), arg_int(S), arg_int(save_pre0), arg_f32(e->rms_eps),
            arg_buf(e->streams,     0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_w_u16(e, &br0->attn_read_logit),
            arg_w_u16(e, &br0->attn_norm),
            arg_buf(e->x_mix,       0, (int64_t)n_tok * D)
        };
        if (pc_launch_groups(e->k[NK_WIDE_READ_RMSNORM_EX], n_tok, 256, ra, 9, e->s_main) != PC_OK) return -1;
    }

    for (int bi = 0; bi < n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        NcBlockRuntime *nbr = (bi + 1 < n_blocks) ? &e->blocks[bi + 1] : NULL;
        int next_save_pre = (nbr && nbr->spec.ffn_kind == 2) ? 1 : 0;

        if (br->spec.ffn_kind == 2 && br->host_offload) {
            if (run_hybrid_host_moe_block(e, br, nbr, past_len, n_tok, save_vring, next_save_pre, 0) != 0) return -1;
            continue;
        }

        if (br->spec.mixer_kind == 0) {
            if (encode_gdp_mixer_only(e, br, n_tok, save_vring) != 0) return -1;
            if (br->spec.ffn_kind == 2) {
                PcArg sca[9] = {
                    arg_int(D), arg_int(S), arg_int(0), arg_f32(e->rms_eps),
                    arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
                    arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
                    arg_w_u16(e, &br->sc_read_logit),
                    arg_w_u16(e, &br->sc_pre_norm),
                    arg_buf(e->x_sc,        0, (int64_t)n_tok * D)
                };
                if (pc_launch_groups(e->k[NK_WIDE_READ_RMSNORM_EX], n_tok, 256, sca, 9, e->s_main) != PC_OK) return -1;
            }
        } else {
            if (encode_mqa_sublayer(e, br, past_len, n_tok, (br->spec.ffn_kind == 2)) != 0) return -1;
        }

        if (br->spec.ffn_kind == 0) {
            if (launch_wide_write_or_fuse(e, n_tok, 0, e->u_mix, e->u_mix,
                                          &br->attn_write_logit, &br->attn_ret_logit,
                                          nbr ? &nbr->attn_read_logit : NULL,
                                          nbr ? &nbr->attn_norm : NULL,
                                          nbr ? e->x_mix : (PcBuffer)0, next_save_pre) != 0) return -1;
            continue;
        }

        if (launch_wide_write_or_fuse(e, n_tok, 0, e->u_mix, e->u_mix,
                                      &br->attn_write_logit, &br->attn_ret_logit,
                                      &br->ffn_read_logit, &br->ffn_norm,
                                      e->x_ffn, 0) != 0) return -1;

        if (br->spec.ffn_kind == 1) {
            if (launch_qmat(e, &br->q_dense_w1, e->x_ffn, 0, e->x_bf16_a, 0, e->dense_h, 0, n_tok) != 0) return -1;
            int64_t dh_el = (int64_t)n_tok * f_hid;
            PcArg cra[3] = { arg_int(dh_el), arg_f32(e->clamp_scale), arg_buf(e->dense_h, 0, dh_el) };
            if (pc_launch_groups(e->k[NK_CLAMPED_RELU2], (dh_el + 255) / 256, 256, cra, 3, e->s_main) != PC_OK) return -1;
            if (launch_qmat(e, &br->q_dense_w2, e->dense_h, 0, e->x_bf16_a, 0, e->u_ffn, 0, n_tok) != 0) return -1;
            if (launch_wide_write_or_fuse(e, n_tok, 0, e->u_ffn, e->u_ffn,
                                          &br->ffn_write_logit, &br->ffn_ret_logit,
                                          nbr ? &nbr->attn_read_logit : NULL,
                                          nbr ? &nbr->attn_norm : NULL,
                                          nbr ? e->x_mix : (PcBuffer)0, next_save_pre) != 0) return -1;
        } else {
            if (encode_moe_sublayer_vram(e, br, n_tok) != 0) return -1;
            if (launch_wide_write_or_fuse(e, n_tok, 1, e->u_ffn, e->u_shared,
                                          &br->ffn_write_logit, &br->ffn_ret_logit,
                                          nbr ? &nbr->attn_read_logit : NULL,
                                          nbr ? &nbr->attn_norm : NULL,
                                          nbr ? e->x_mix : (PcBuffer)0, next_save_pre) != 0) return -1;
        }
    }

    if (readout_mode == 2) {
        PcArg ro[8] = {
            arg_int(D), arg_int(S), arg_f32(e->rms_eps),
            arg_buf(e->streams,   0, (int64_t)n_tok * S * D),
            arg_w_u16(e, &e->final_read_logit),
            arg_w_u16(e, &e->final_norm),
            arg_buf(e->h_raw_buf, 0, (int64_t)n_tok * D),
            arg_buf(e->h_final,   0, (int64_t)n_tok * D)
        };
        if (pc_launch_groups(e->k[NK_WIDE_READOUT_RAW], n_tok, 256, ro, 8, e->s_main) != PC_OK) return -1;
    } else if (readout_mode == 1) {
        int64_t st_off = (int64_t)(n_tok - 1) * S * D * (int64_t)sizeof(float);
        PcArg ro[8] = {
            arg_int(D), arg_int(S), arg_f32(e->rms_eps),
            arg_buf(e->streams,   st_off, (int64_t)S * D),
            arg_w_u16(e, &e->final_read_logit),
            arg_w_u16(e, &e->final_norm),
            arg_buf(e->h_raw_buf, 0, D),
            arg_buf(e->h_final,   0, D)
        };
        if (pc_launch_groups(e->k[NK_WIDE_READOUT_RAW], 1, 256, ro, 8, e->s_main) != PC_OK) return -1;
    }
    return 0;
}

static int forward_chunk(NcMetalEngine *e, const uint32_t *toks, int n_tok,
                         int want_logits, double *gpu_sec_out, char *err, size_t err_cap) {
    if (e->pos + n_tok > e->max_seq) {
        if (err) snprintf(err, err_cap, "context overflow: pos=%d + n_tok=%d > max_seq=%d", e->pos, n_tok, e->max_seq);
        return -1;
    }
    double t0 = pc_seconds();
    int D = (int)e->cfg.dim;
    int past_len = e->pos;
    int keep_mtp = e->mtp.present ? 1 : 0;
    int readout_mode = keep_mtp ? 2 : (want_logits ? 1 : 0);

    if (flush_pending_gpu_state(e) != 0) goto fail_chunk;
    memcpy(e->h_tok_pinned, toks, (size_t)n_tok * sizeof(uint32_t));
    if (pc_upload(e->tok_buf, e->h_tok_pinned, (size_t)n_tok * sizeof(uint32_t), e->s_main) != PC_OK) goto fail_chunk;

    if (encode_trunk_blocks(e, e->tok_buf, past_len, n_tok, 0, readout_mode) != 0) goto fail_chunk;

    if (keep_mtp) {
        PcBuffer h_src = e->mtp_post_norm ? e->h_final : e->h_raw_buf;
        if (past_len == 0) {
            if (n_tok > 1) {
                if (encode_mtp_forward(e, e->tok_buf, 1, h_src, 0, n_tok - 1, -1) != 0) goto fail_chunk;
            }
        } else {
            PcArg c0[3] = { arg_int(D), arg_buf(e->mtp_h_last, 0, D), arg_buf(e->mtp_h_in, 0, D) };
            if (pc_launch_groups(e->k[NK_COPY_F32], (D + 255) / 256, 256, c0, 3, e->s_main) != PC_OK) goto fail_chunk;
            if (n_tok > 1) {
                int64_t rest = (int64_t)(n_tok - 1) * D;
                PcArg cr[3] = { arg_int(rest), arg_buf(h_src, 0, rest), arg_buf(e->mtp_h_in, (int64_t)D * (int64_t)sizeof(float), rest) };
                if (pc_launch_groups(e->k[NK_COPY_F32], (rest + 255) / 256, 256, cr, 3, e->s_main) != PC_OK) goto fail_chunk;
            }
            if (encode_mtp_forward(e, e->tok_buf, 0, e->mtp_h_in, 0, n_tok, -1) != 0) goto fail_chunk;
        }
        PcArg cl[3] = {
            arg_int(D),
            arg_buf(h_src, (int64_t)(n_tok - 1) * D * (int64_t)sizeof(float), D),
            arg_buf(e->mtp_h_last, 0, D)
        };
        if (pc_launch_groups(e->k[NK_COPY_F32], (D + 255) / 256, 256, cl, 3, e->s_main) != PC_OK) goto fail_chunk;
    }

    PcCopyDone *tok_cc_done = NULL;
    if (want_logits) {
        int64_t hf_off = keep_mtp ? ((int64_t)(n_tok - 1) * D * (int64_t)sizeof(float)) : 0;
        if (launch_qmat(e, &e->q_lm_head, e->h_final, hf_off, e->x_bf16_a, 0, e->logits, 0, 1) != 0) goto fail_chunk;
        if (launch_argmax(e, e->logits, 0, 1, 8) != 0) goto fail_chunk;
        if (e->cc_d2h_worker) {
            if (pc_cc_worker_submit_d2h(e->cc_d2h_worker, e->s_main, e->h_tok_pinned + 8, e->draft_tok_buf, 16u * sizeof(uint32_t), &tok_cc_done) != PC_OK) goto fail_chunk;
        } else {
            if (pc_download(e->h_tok_pinned + 8, e->draft_tok_buf, 16u * sizeof(uint32_t), e->s_main) != PC_OK) goto fail_chunk;
        }
        e->logits_row_off = 0;
        e->gpu_argmax_valid = 1;
        e->host_logits_valid = 0;
    } else {
        e->gpu_argmax_valid = 0;
        e->host_logits_valid = 0;
    }

    if (pc_sync_stream(e->s_main) != PC_OK) {
        if (tok_cc_done) (void)pc_cc_done_wait_and_release(tok_cc_done);
        goto fail_chunk;
    }
    if (tok_cc_done && pc_cc_done_wait_and_release(tok_cc_done) != PC_OK) goto fail_chunk;
    if (gpu_sec_out) *gpu_sec_out += (pc_seconds() - t0);
    e->pos += n_tok;
    return 0;

fail_chunk:
    if (err) snprintf(err, err_cap, "CUDA forward launch failed: %s", pc_log());
    return -1;
}

int nc_metal_forward_cb(NcMetalEngine *e, const uint32_t *toks, int n_tok,
                        int want_logits, NcProgressCb cb, void *cb_ctx,
                        double *gpu_sec_out, char *err, size_t err_cap) {
    if (!e || !toks || n_tok <= 0) return -1;
    if (gpu_sec_out) *gpu_sec_out = 0.0;
    int off = 0;
    while (off < n_tok) {
        int ch = n_tok - off;
        if (ch > e->prefill_chunk) ch = e->prefill_chunk;
        int is_last = (off + ch == n_tok);
        if (forward_chunk(e, toks + off, ch, (want_logits && is_last) ? 1 : 0,
                          gpu_sec_out, err, err_cap) != 0) {
            return -1;
        }
        off += ch;
        if (cb && !is_last) {
            if (cb(off, n_tok, cb_ctx) != 0) return -2;
        }
    }
    return 0;
}

int nc_metal_forward(NcMetalEngine *e, const uint32_t *toks, int n_tok,
                     int want_logits, double *gpu_sec_out, char *err, size_t err_cap) {
    return nc_metal_forward_cb(e, toks, n_tok, want_logits, NULL, NULL, gpu_sec_out, err, err_cap);
}

const float *nc_metal_logits(const NcMetalEngine *e) {
    if (!e || !e->logits) return NULL;
    if (!e->host_logits_valid) {
        NcMetalEngine *me = (NcMetalEngine *)(uintptr_t)e;
        size_t V = (size_t)e->cfg.vocab_size;
        size_t off_b = (size_t)e->logits_row_off * V * sizeof(float);
        if (me->cc_d2h_worker) {
            if (pc_cc_worker_d2h_sync(me->cc_d2h_worker, e->s_main,
                                      me->h_logits_pinned + (size_t)e->logits_row_off * V,
                                      e->logits + (PcBuffer)off_b, V * sizeof(float)) != PC_OK ||
                pc_sync_stream(e->s_main) != PC_OK) {
                return NULL;
            }
        } else if (pc_download(me->h_logits_pinned + (size_t)e->logits_row_off * V,
                               e->logits + (PcBuffer)off_b, V * sizeof(float), e->s_main) != PC_OK ||
                   pc_sync_stream(e->s_main) != PC_OK) {
            return NULL;
        }
        me->host_logits_valid = 1;
    }
    return e->h_logits_pinned + (size_t)e->logits_row_off * (size_t)e->cfg.vocab_size;
}

/* ---- Sampling & Lossless Speculative MTP Verification ---- */
static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = (s && *s) ? *s : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    if (s) *s = x;
    return x * 2685821657736338717ULL;
}

static double rand_u01(uint64_t *s) {
    return (double)(xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct { float p; uint32_t id; } NcProb;
static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const NcProb *)a)->p, pb = ((const NcProb *)b)->p;
    if (pb != pa) return (pb > pa) - (pb < pa);
    uint32_t ia = ((const NcProb *)a)->id, ib = ((const NcProb *)b)->id;
    return (ia > ib) - (ia < ib);
}

static uint32_t sample_logits_stochastic(const float *logits, int V, float temperature,
                                         float top_p, float min_p, uint64_t *rng_state,
                                         int draft_tok, int *accepted_draft) {
    if (accepted_draft) *accepted_draft = 0;
    float max_l = -1.0e30f;
    uint32_t best = 0;
    for (int i = 0; i < V; i++) {
        if (logits[i] > max_l) { max_l = logits[i]; best = (uint32_t)i; }
    }
    if (temperature <= 1.0e-5f) {
        if (draft_tok >= 0 && (uint32_t)draft_tok == best && accepted_draft) *accepted_draft = 1;
        return best;
    }

    float inv_t = 1.0f / temperature;
    float eff_min_p = (min_p > 0.0f) ? min_p : 1.0e-7f;
    float min_logit = max_l + logf(eff_min_p) / inv_t;
    int cap = 8192;
    NcProb *cand = (NcProb *)malloc((size_t)cap * sizeof(NcProb));
    if (!cand) return best;
    int nc = 0;
    double sum_all = 0.0;
    for (int i = 0; i < V; i++) {
        float l = logits[i];
        if (l >= min_logit) {
            if (nc >= cap) {
                int ncap = cap * 2;
                NcProb *ni = (NcProb *)realloc(cand, (size_t)ncap * sizeof(NcProb));
                if (!ni) break;
                cand = ni;
                cap = ncap;
            }
            float pr = expf((l - max_l) * inv_t);
            cand[nc].p = pr;
            cand[nc].id = (uint32_t)i;
            nc++;
            sum_all += pr;
        }
    }
    if (nc == 0 || sum_all <= 0.0) { free(cand); return best; }
    qsort(cand, (size_t)nc, sizeof(NcProb), cmp_prob_desc);

    double keep_sum = 0.0;
    int keep = nc;
    double target_mass = (top_p > 0.0f && top_p < 1.0f) ? (double)top_p * sum_all : sum_all;
    for (int i = 0; i < nc; i++) {
        keep_sum += cand[i].p;
        if (keep_sum >= target_mass) { keep = i + 1; break; }
    }

    if (draft_tok >= 0) {
        double m_d = 0.0;
        int d_idx = -1;
        for (int i = 0; i < keep; i++) {
            if (cand[i].id == (uint32_t)draft_tok) { m_d = cand[i].p; d_idx = i; break; }
        }
        double p_d = (keep_sum > 0.0) ? (m_d / keep_sum) : 0.0;
        if (rand_u01(rng_state) < p_d) {
            if (accepted_draft) *accepted_draft = 1;
            free(cand);
            return (uint32_t)draft_tok;
        }
        if (d_idx >= 0) {
            keep_sum -= cand[d_idx].p;
            cand[d_idx].p = 0.0f;
        }
        if (keep_sum <= 0.0) {
            free(cand);
            if (accepted_draft) *accepted_draft = 1;
            return (uint32_t)draft_tok;
        }
    }

    double r = rand_u01(rng_state) * keep_sum;
    double acc = 0.0;
    uint32_t chosen = cand[0].id;
    for (int i = 0; i < keep; i++) {
        if (cand[i].p <= 0.0f) continue;
        acc += cand[i].p;
        if (acc >= r) { chosen = cand[i].id; break; }
    }
    free(cand);
    return chosen;
}

uint32_t nc_metal_sample(const NcMetalEngine *e, float temperature, float top_p,
                         float min_p, uint64_t *rng_state) {
    if (!e) return 0;
    if (temperature <= 1.0e-5f && e->gpu_argmax_valid) {
        const uint32_t *dt = e->h_tok_pinned + 8;
        return dt[8 + e->logits_row_off];
    }
    return sample_logits_stochastic(nc_metal_logits(e), (int)e->cfg.vocab_size,
                                    temperature, top_p, min_p, rng_state, -1, NULL);
}

int nc_metal_step_spec(NcMetalEngine *e, uint32_t in_tok, int max_new_toks,
                       float temperature, float top_p, float min_p, uint64_t *rng_state,
                       uint32_t *out_toks, int *accepted_out,
                       double *gpu_sec_out, char *err, size_t err_cap) {
    if (!e || !out_toks || max_new_toks <= 0) return -1;
    if (accepted_out) *accepted_out = 0;

    int depth = (e->mtp.present && e->mtp_depth > 0 && e->pos > 0) ? e->mtp_depth : 0;
    if (max_new_toks - 1 < depth) depth = max_new_toks - 1;
    if (e->pos + 1 + depth > e->max_seq) depth = e->max_seq - 1 - e->pos;
    if (depth < 0) {
        if (err) snprintf(err, err_cap, "context overflow at pos=%d (max_seq=%d)", e->pos, e->max_seq);
        return -1;
    }

    if (depth == 0) {
        double gs = 0;
        if (nc_metal_forward(e, &in_tok, 1, 1, &gs, err, err_cap) != 0) return -1;
        if (gpu_sec_out) *gpu_sec_out = gs;
        out_toks[0] = nc_metal_sample(e, temperature, top_p, min_p, rng_state);
        return 1;
    }

    double t0 = pc_seconds();
    int B = 1 + depth;
    int V = (int)e->cfg.vocab_size;
    int greedy = (temperature <= 1.0e-5f) ? 1 : 0;

    if (flush_pending_gpu_state(e) != 0) goto fail_spec;

    e->h_tok_pinned[0] = in_tok;
    if (pc_upload(e->draft_tok_buf, e->h_tok_pinned, sizeof(uint32_t), e->s_main) != PC_OK) goto fail_spec;
    int base_mtp_pos = e->mtp_pos;

    for (int d = 0; d < depth; d++) {
        PcBuffer h_in = (d == 0) ? e->mtp_h_last : (e->mtp_post_norm ? e->mtp_normed : e->mtp_x);
        if (encode_mtp_forward(e, e->draft_tok_buf, d, h_in, 0, 1, 1 + d) != 0) goto fail_spec;
    }
    e->mtp_pos = base_mtp_pos + 1;

    if (encode_trunk_blocks(e, e->draft_tok_buf, e->pos, B, 1, 2) != 0) goto fail_spec;
    if (launch_qmat(e, &e->q_lm_head, e->h_final, 0, e->x_bf16_a, 0, e->logits, 0, B) != 0) goto fail_spec;

    uint32_t *dt_ptr = e->h_tok_pinned + 8;
    PcCopyDone *spec_cc_done = NULL;
    if (greedy) {
        if (launch_argmax(e, e->logits, 0, B, 8) != 0) goto fail_spec;
        if (e->cc_d2h_worker) {
            if (pc_cc_worker_submit_d2h(e->cc_d2h_worker, e->s_main, dt_ptr, e->draft_tok_buf, 16u * sizeof(uint32_t), &spec_cc_done) != PC_OK) goto fail_spec;
        } else {
            if (pc_download(dt_ptr, e->draft_tok_buf, 16u * sizeof(uint32_t), e->s_main) != PC_OK) goto fail_spec;
        }
        e->host_logits_valid = 0;
    } else {
        if (e->cc_d2h_worker) {
            PcCcD2HSlice sp_sl[2] = {
                { dt_ptr, e->draft_tok_buf, 16u * sizeof(uint32_t) },
                { e->h_logits_pinned, e->logits, (size_t)B * (size_t)V * sizeof(float) }
            };
            if (pc_cc_worker_submit_d2h_batch(e->cc_d2h_worker, e->s_main, sp_sl, 2u, &spec_cc_done) != PC_OK) goto fail_spec;
        } else {
            if (pc_download(dt_ptr, e->draft_tok_buf, 16u * sizeof(uint32_t), e->s_main) != PC_OK ||
                pc_download(e->h_logits_pinned, e->logits, (size_t)B * (size_t)V * sizeof(float), e->s_main) != PC_OK) goto fail_spec;
        }
        e->host_logits_valid = 1;
    }
    if (pc_sync_stream(e->s_main) != PC_OK) {
        if (spec_cc_done) (void)pc_cc_done_wait_and_release(spec_cc_done);
        goto fail_spec;
    }
    if (spec_cc_done && pc_cc_done_wait_and_release(spec_cc_done) != PC_OK) goto fail_spec;
    if (gpu_sec_out) *gpu_sec_out = (pc_seconds() - t0);

    int a = 0;
    uint32_t bonus_tok = 0;
    if (greedy) {
        for (int k = 0; k < depth; k++) {
            uint32_t d_tok = dt_ptr[1 + k];
            uint32_t t_tok = dt_ptr[8 + k];
            if (t_tok == d_tok) {
                out_toks[a++] = d_tok;
            } else {
                bonus_tok = t_tok;
                break;
            }
        }
        if (a == depth) bonus_tok = dt_ptr[8 + depth];
    } else {
        const float *log_base = e->h_logits_pinned;
        for (int k = 0; k < depth; k++) {
            uint32_t d_tok = dt_ptr[1 + k];
            int acc_k = 0;
            uint32_t s_tok = sample_logits_stochastic(log_base + (size_t)k * (size_t)V, V,
                                                      temperature, top_p, min_p, rng_state,
                                                      (int)d_tok, &acc_k);
            if (acc_k) {
                out_toks[a++] = d_tok;
            } else {
                bonus_tok = s_tok;
                break;
            }
        }
        if (a == depth) {
            bonus_tok = sample_logits_stochastic(log_base + (size_t)depth * (size_t)V, V,
                                                 temperature, top_p, min_p, rng_state, -1, NULL);
        }
    }
    out_toks[a] = bonus_tok;

    e->pending_vring_slot = (a < depth) ? a : -1;
    e->pending_mtp_catchup = a;
    for (int i = 0; i < a; i++) e->catchup_toks[i] = out_toks[i];
    e->pending_h_slot = a;
    e->pos += 1 + a;
    e->logits_row_off = a;
    e->gpu_argmax_valid = greedy;
    if (accepted_out) *accepted_out = a;
    return 1 + a;

fail_spec:
    if (err) snprintf(err, err_cap, "CUDA spec launch failed: %s", pc_log());
    return -1;
}

void nc_metal_trim_spec(NcMetalEngine *e, int keep_accepted) {
    if (!e || keep_accepted < 0 || keep_accepted >= e->pending_h_slot) return;
    int drop = e->pending_h_slot - keep_accepted;
    e->pos -= drop;
    e->pending_vring_slot = keep_accepted;
    e->pending_mtp_catchup = keep_accepted;
    e->pending_h_slot = keep_accepted;
    e->logits_row_off = keep_accepted;
}

#else /* NC_METAL_SERVE_ONLY: C++17 CLI + OpenAI HTTP SSE Server */

#include "nemochonk-serve.h"

#endif
