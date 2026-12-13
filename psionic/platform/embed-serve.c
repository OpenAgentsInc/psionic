/* Firm reason: 5 (zero-Python C11 + CUDA/Accelerate runtime and OpenAI-compatible HTTP server for Psionic FP8 E4M3 + Matryoshka embeddings). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif
#define _POSIX_C_SOURCE 200809L

#include "matryoshka-embed-coax.h"
#if defined(PSIONIC_EMBED_CUDA)
#include "cuda-host.h"
#endif

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#if !defined(__APPLE__)
#include <dlfcn.h>
#endif
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

/* ---- Public C API (also linked via libpsionic-embed.a for unit tests) ---- */

typedef struct PsionicEmbedEngine PsionicEmbedEngine;

typedef struct {
    char model_name[128];
    char arch[32];
    char backend[32];
    char device_name[128];
    char dtype[16];
    int hidden_size;
    int num_layers;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int intermediate_size;
    int vocab_size;
    int cuda_sm;
    int fp8_tensor_core;
    size_t weight_bytes;
    size_t vram_bytes;
} PsionicEmbedInfo;

PsionicEmbedEngine *psionic_embed_open(
    const char *model_dir,
    int use_fp8,
    int init_mrl_fixture_layers,
    char *err,
    size_t errcap
);
void psionic_embed_close(PsionicEmbedEngine *eng);
void psionic_embed_get_info(const PsionicEmbedEngine *eng, PsionicEmbedInfo *out_info);
int psionic_embed_encode_texts(
    PsionicEmbedEngine *eng,
    const char *const *texts,
    int n_texts,
    int target_dim,
    int use_fp8_override, /* -1 = engine default, 0 = bf16_f32_oracle, 1 = fp8_e4m3 */
    float *out_vecs,      /* [n_texts * target_dim] */
    int *out_total_tokens,
    char *err,
    size_t errcap
);

/* ---- Timing & Error Helpers ---- */

static double emb_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void emb_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

/* ---- Exact IEEE/OCP FP8 E4M3FN Conversion (matches psionic/lib/fp8.coax) ---- */

static float g_e4m3_lut[256];
static pthread_once_t g_e4m3_once = PTHREAD_ONCE_INIT;

static void init_e4m3_lut(void) {
    for (int code = 0; code < 256; code++) {
        uint32_t sign = (code & 0x80) ? 1u : 0u;
        int exp = (code >> 3) & 0x0f;
        int man = code & 0x07;
        float mag = 0.0f;
        if (exp == 15 && man == 7) {
            mag = 448.0f; /* clamp NaN code 0x7f/0xff to finite max if ever encountered */
        } else if (exp == 0) {
            mag = ldexpf((float)man, -9);
        } else {
            mag = ldexpf((float)(8 + man), exp - 10);
        }
        g_e4m3_lut[code] = sign ? -mag : mag;
    }
}

static inline void ensure_e4m3_lut(void) {
    pthread_once(&g_e4m3_once, init_e4m3_lut);
}

static inline uint8_t f32_to_fp8_e4m3(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint8_t sign = (bits >> 31) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7eu); /* max finite E4M3FN = 448.0 */
    if (ax < 0.0009765625f) return sign;
    if (ax < 0.015625f) {
        float scaled = ax * 512.0f;
        int m = (int)floorf(scaled);
        float frac = scaled - (float)m;
        if (frac > 0.5f || (frac == 0.5f && (m & 1))) m++;
        if (m <= 0) return sign;
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)m);
    }
    uint32_t abits = bits & 0x7fffffffu;
    int fexp = (int)(abits >> 23) - 127;
    int e4 = fexp + 7;
    uint32_t mant23 = abits & 0x7fffffu;
    uint32_t m3 = mant23 >> 20;
    uint32_t rem = mant23 & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3 += 1u;
        if (m3 == 8u) { m3 = 0u; e4 += 1; }
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) return (uint8_t)(sign | 0x7eu);
    return (uint8_t)(sign | ((uint8_t)e4 << 3) | (uint8_t)m3);
}

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

static inline float bf16_to_f32_exact(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float f16_to_f32_exact(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x03ffu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {
            exp = 1;
            while ((man & 0x0400u) == 0) { man <<= 1; exp--; }
            man &= 0x03ffu;
            u = sign | ((exp + 127 - 15) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (man << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Quantize [rows, cols] (cols % 128 == 0) into row-major FP8 E4M3 codes + per-128 F32 scales */
static void quantize_rows_fp8_e4m3(
    const float *src,
    int rows,
    int cols,
    uint8_t *dst_codes,
    float *dst_scales
) {
    ensure_e4m3_lut();
    int groups = cols / 128;
    for (int r = 0; r < rows; r++) {
        const float *sr = src + (size_t)r * (size_t)cols;
        uint8_t *dr = dst_codes + (size_t)r * (size_t)cols;
        float *ds = dst_scales + (size_t)r * (size_t)groups;
        for (int g = 0; g < groups; g++) {
            const float *sg = sr + g * 128;
            float amax = 0.0f;
            for (int i = 0; i < 128; i++) {
                float a = fabsf(sg[i]);
                if (a > amax) amax = a;
            }
            float sc = amax / 448.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            ds[g] = sc;
            uint8_t *dg = dr + g * 128;
            for (int i = 0; i < 128; i++) {
                dg[i] = f32_to_fp8_e4m3(sg[i] * inv);
            }
        }
    }
}

/* ---- Minimal SafeTensors Reader (supports single & sharded .safetensors) ---- */

#define EMB_ST_F32  0
#define EMB_ST_F16  1
#define EMB_ST_BF16 2
#define EMB_ST_F8   3

typedef struct {
    char name[192];
    int shard_idx;
    int dtype;
    int ndim;
    int64_t shape[4];
    size_t data_offset;
    size_t byte_len;
} EmbStTensor;

typedef struct {
    int fd;
    uint8_t *mapped;
    size_t file_size;
} EmbStShard;

typedef struct {
    EmbStShard shards[8];
    int num_shards;
    EmbStTensor *tensors;
    int count;
    int cap;
} EmbStBundle;

static const char *st_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *st_str(const char *p, const char *end, char *out, size_t cap) {
    p = st_ws(p, end);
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

static const char *st_skip(const char *p, const char *end) {
    p = st_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return st_str(p, end, NULL, 0);
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = st_str(p, end, NULL, 0);
                if (!p) return NULL;
                continue;
            }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return p;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static const char *st_i64(const char *p, const char *end, int64_t *out) {
    p = st_ws(p, end);
    if (p >= end) return NULL;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    if (p >= end || *p < '0' || *p > '9') return NULL;
    int64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; }
    *out = neg ? -v : v;
    return p;
}

static void emb_st_close(EmbStBundle *b) {
    if (!b) return;
    for (int i = 0; i < b->num_shards; i++) {
        if (b->shards[i].mapped) munmap(b->shards[i].mapped, b->shards[i].file_size);
        if (b->shards[i].fd >= 0) close(b->shards[i].fd);
    }
    free(b->tensors);
    memset(b, 0, sizeof(*b));
}

static int emb_st_add_file(EmbStBundle *b, const char *path, char *err, size_t errcap) {
    if (b->num_shards >= 8) { emb_set_err(err, errcap, "too many safetensors shards"); return -1; }
    int fd = open(path, O_RDONLY);
    if (fd < 0) { emb_set_err(err, errcap, "open %s: %s", path, strerror(errno)); return -1; }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 16) {
        close(fd);
        emb_set_err(err, errcap, "invalid safetensors file %s", path);
        return -1;
    }
    size_t fsz = (size_t)sb.st_size;
    uint8_t *mp = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED) {
        close(fd);
        emb_set_err(err, errcap, "mmap %s failed", path);
        return -1;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, mp, 8);
    if (hlen < 2 || 8 + hlen > fsz) {
        munmap(mp, fsz);
        close(fd);
        emb_set_err(err, errcap, "corrupt safetensors header in %s", path);
        return -1;
    }
    int sidx = b->num_shards++;
    b->shards[sidx].fd = fd;
    b->shards[sidx].mapped = mp;
    b->shards[sidx].file_size = fsz;

    size_t data_base = 8 + (size_t)hlen;
    const char *p = (const char *)(mp + 8);
    const char *end = p + hlen;
    p = st_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p = st_ws(p + 1, end);

    if (!b->tensors) {
        b->cap = 512;
        b->tensors = (EmbStTensor *)calloc((size_t)b->cap, sizeof(EmbStTensor));
    }

    while (p < end && *p != '}') {
        char key[192];
        p = st_str(p, end, key, sizeof(key));
        if (!p) return -1;
        p = st_ws(p, end);
        if (p >= end || *p != ':') return -1;
        p = st_ws(p + 1, end);
        if (strcmp(key, "__metadata__") == 0) {
            p = st_skip(p, end);
            if (!p) return -1;
        } else {
            if (p >= end || *p != '{') return -1;
            p = st_ws(p + 1, end);
            EmbStTensor t;
            memset(&t, 0, sizeof(t));
            snprintf(t.name, sizeof(t.name), "%s", key);
            t.shard_idx = sidx;
            int64_t off0 = 0, off1 = 0;
            while (p < end && *p != '}') {
                char fk[64];
                p = st_str(p, end, fk, sizeof(fk));
                if (!p) return -1;
                p = st_ws(p, end);
                if (p >= end || *p != ':') return -1;
                p = st_ws(p + 1, end);
                if (strcmp(fk, "dtype") == 0) {
                    char dt[32];
                    p = st_str(p, end, dt, sizeof(dt));
                    if (!p) return -1;
                    if (strcmp(dt, "F32") == 0) t.dtype = EMB_ST_F32;
                    else if (strcmp(dt, "F16") == 0) t.dtype = EMB_ST_F16;
                    else if (strcmp(dt, "BF16") == 0) t.dtype = EMB_ST_BF16;
                    else if (strcmp(dt, "F8_E4M3") == 0) t.dtype = EMB_ST_F8;
                    else t.dtype = -1;
                } else if (strcmp(fk, "shape") == 0) {
                    if (*p != '[') return -1;
                    p = st_ws(p + 1, end);
                    while (p < end && *p != ']') {
                        int64_t d = 0;
                        p = st_i64(p, end, &d);
                        if (!p) return -1;
                        if (t.ndim < 4) t.shape[t.ndim++] = d;
                        p = st_ws(p, end);
                        if (p < end && *p == ',') p = st_ws(p + 1, end);
                    }
                    if (p < end && *p == ']') p++;
                } else if (strcmp(fk, "data_offsets") == 0) {
                    if (*p != '[') return -1;
                    p = st_i64(p + 1, end, &off0);
                    if (!p) return -1;
                    p = st_ws(p, end);
                    if (p < end && *p == ',') p++;
                    p = st_i64(p, end, &off1);
                    if (!p) return -1;
                    p = st_ws(p, end);
                    if (p < end && *p == ']') p++;
                } else {
                    p = st_skip(p, end);
                    if (!p) return -1;
                }
                p = st_ws(p, end);
                if (p < end && *p == ',') p = st_ws(p + 1, end);
            }
            if (p < end && *p == '}') p++;
            t.data_offset = data_base + (size_t)off0;
            t.byte_len = (size_t)(off1 - off0);
            if (t.dtype >= 0 && t.data_offset + t.byte_len <= fsz) {
                if (b->count >= b->cap) {
                    b->cap *= 2;
                    b->tensors = (EmbStTensor *)realloc(b->tensors, (size_t)b->cap * sizeof(EmbStTensor));
                }
                b->tensors[b->count++] = t;
            }
        }
        p = st_ws(p, end);
        if (p < end && *p == ',') p = st_ws(p + 1, end);
    }
    return 0;
}

static int emb_st_open_dir(EmbStBundle *b, const char *dir_path, char *err, size_t errcap) {
    memset(b, 0, sizeof(*b));
    char single[1024];
    struct stat sb;
    if (stat(dir_path, &sb) == 0 && S_ISREG(sb.st_mode)) {
        return emb_st_add_file(b, dir_path, err, errcap);
    }
    snprintf(single, sizeof(single), "%s/model.safetensors", dir_path);
    if (stat(single, &sb) == 0 && S_ISREG(sb.st_mode)) {
        return emb_st_add_file(b, single, err, errcap);
    }
    DIR *d = opendir(dir_path);
    if (!d) { emb_set_err(err, errcap, "cannot open model dir %s", dir_path); return -1; }
    char shard_paths[8][1024];
    int n_found = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && n_found < 8) {
        size_t nl = strlen(de->d_name);
        if (nl > 12 && strcmp(de->d_name + nl - 12, ".safetensors") == 0) {
            snprintf(shard_paths[n_found++], 1024, "%s/%s", dir_path, de->d_name);
        }
    }
    closedir(d);
    if (n_found == 0) { emb_set_err(err, errcap, "no .safetensors found in %s", dir_path); return -1; }
    for (int i = 0; i < n_found; i++) {
        for (int j = i + 1; j < n_found; j++) {
            if (strcmp(shard_paths[j], shard_paths[i]) < 0) {
                char tmp[1024];
                memcpy(tmp, shard_paths[i], 1024);
                memcpy(shard_paths[i], shard_paths[j], 1024);
                memcpy(shard_paths[j], tmp, 1024);
            }
        }
        if (emb_st_add_file(b, shard_paths[i], err, errcap) != 0) {
            emb_st_close(b);
            return -1;
        }
    }
    return 0;
}

static const EmbStTensor *emb_st_find(const EmbStBundle *b, const char *name) {
    for (int i = 0; i < b->count; i++) {
        if (strcmp(b->tensors[i].name, name) == 0) return &b->tensors[i];
    }
    return NULL;
}

static int emb_st_read_f32(const EmbStBundle *b, const EmbStTensor *t, float *dst, size_t elems) {
    if (!b || !t || !dst) return -1;
    const uint8_t *src = b->shards[t->shard_idx].mapped + t->data_offset;
    if (t->dtype == EMB_ST_F32) {
        if (t->byte_len < elems * 4u) return -1;
        memcpy(dst, src, elems * 4u);
        return 0;
    }
    if (t->dtype == EMB_ST_BF16) {
        if (t->byte_len < elems * 2u) return -1;
        for (size_t i = 0; i < elems; i++) {
            uint16_t hv;
            memcpy(&hv, src + i * 2u, 2u);
            dst[i] = bf16_to_f32_exact(hv);
        }
        return 0;
    }
    if (t->dtype == EMB_ST_F16) {
        if (t->byte_len < elems * 2u) return -1;
        for (size_t i = 0; i < elems; i++) {
            uint16_t hv;
            memcpy(&hv, src + i * 2u, 2u);
            dst[i] = f16_to_f32_exact(hv);
        }
        return 0;
    }
    if (t->dtype == EMB_ST_F8) {
        ensure_e4m3_lut();
        if (t->byte_len < elems) return -1;
        for (size_t i = 0; i < elems; i++) dst[i] = g_e4m3_lut[src[i]];
        return 0;
    }
    return -1;
}

/* ---- Lightweight JSON Helpers ---- */

static uint8_t *read_file_bytes(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[got] = 0;
    if (out_len) *out_len = got;
    return buf;
}

static char *json_decode_str(const char *p, const char *end, const char **next_out) {
    p = st_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t cap = 64, len = 0;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    while (p < end && *p != '"') {
        if (len + 8 >= cap) {
            cap *= 2;
            char *nb = (char *)realloc(out, cap);
            if (!nb) { free(out); return NULL; }
            out = nb;
        }
        char c = *p++;
        if (c == '\\' && p < end) {
            char e = *p++;
            if (e == 'n') out[len++] = '\n';
            else if (e == 'r') out[len++] = '\r';
            else if (e == 't') out[len++] = '\t';
            else if (e == '"' || e == '\\' || e == '/') out[len++] = e;
            else if (e == 'u' && p + 4 <= end) {
                unsigned cp = 0;
                for (int i = 0; i < 4; i++) {
                    char h = p[i];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                }
                p += 4;
                if (cp < 0x80) out[len++] = (char)cp;
                else if (cp < 0x800) {
                    out[len++] = (char)(0xC0 | (cp >> 6));
                    out[len++] = (char)(0x80 | (cp & 0x3F));
                } else {
                    out[len++] = (char)(0xE0 | (cp >> 12));
                    out[len++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    out[len++] = (char)(0x80 | (cp & 0x3F));
                }
            } else {
                out[len++] = e;
            }
        } else {
            out[len++] = c;
        }
    }
    if (p < end && *p == '"') p++;
    out[len] = '\0';
    if (next_out) *next_out = p;
    return out;
}

static int json_obj_get(const char *obj, const char *end, const char *key, const char **v0, const char **v1) {
    const char *p = st_ws(obj, end);
    if (p >= end || *p != '{') return 0;
    p = st_ws(p + 1, end);
    while (p < end && *p != '}') {
        const char *after_k = NULL;
        char *k = json_decode_str(p, end, &after_k);
        if (!k) return 0;
        p = st_ws(after_k, end);
        if (p >= end || *p != ':') { free(k); return 0; }
        p = st_ws(p + 1, end);
        const char *vs = p;
        const char *ve = st_skip(p, end);
        if (!ve) { free(k); return 0; }
        int hit = (strcmp(k, key) == 0);
        free(k);
        if (hit) { *v0 = vs; *v1 = ve; return 1; }
        p = st_ws(ve, end);
        if (p < end && *p == ',') p = st_ws(p + 1, end);
    }
    return 0;
}

static double json_get_num(const char *obj, const char *end, const char *key, double def) {
    const char *v0 = NULL, *v1 = NULL;
    if (!json_obj_get(obj, end, key, &v0, &v1) || v0 >= v1) return def;
    if (*v0 == '-' || (*v0 >= '0' && *v0 <= '9')) return strtod(v0, NULL);
    return def;
}

static char *json_get_str(const char *obj, const char *end, const char *key) {
    const char *v0 = NULL, *v1 = NULL;
    if (!json_obj_get(obj, end, key, &v0, &v1) || v0 >= v1 || *v0 != '"') return NULL;
    return json_decode_str(v0, v1, NULL);
}

/* ---- Zero-Python ByteLevel BPE Tokenizer (`tokenizer.json` + Fallback) ---- */

typedef struct {
    char *key;
    uint32_t len;
    int32_t val;
    uint64_t hash;
} EmbTokEntry;

typedef struct {
    EmbTokEntry *entries;
    size_t cap;
    size_t count;
} EmbTokMap;

typedef struct {
    EmbTokMap vocab;
    EmbTokMap merges;
    char byte_str[256][4];
    int byte_len[256];
    int32_t eos_id;
    int32_t bos_id;
    int vocab_size;
    int loaded_from_json;
} EmbTokenizer;

static uint64_t emb_fnv1a(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static int emb_tokmap_init(EmbTokMap *m, size_t cap) {
    size_t p2 = 1024;
    while (p2 < cap) p2 <<= 1;
    m->entries = (EmbTokEntry *)calloc(p2, sizeof(EmbTokEntry));
    if (!m->entries) return -1;
    m->cap = p2;
    m->count = 0;
    return 0;
}

static void emb_tokmap_free(EmbTokMap *m) {
    if (!m || !m->entries) return;
    for (size_t i = 0; i < m->cap; i++) free(m->entries[i].key);
    free(m->entries);
    memset(m, 0, sizeof(*m));
}

static int emb_tokmap_put(EmbTokMap *m, const char *key, size_t len, int32_t val) {
    if (m->count * 10 >= m->cap * 7) {
        size_t ncap = m->cap * 2;
        EmbTokEntry *ne = (EmbTokEntry *)calloc(ncap, sizeof(EmbTokEntry));
        if (!ne) return -1;
        for (size_t i = 0; i < m->cap; i++) {
            if (m->entries[i].key) {
                size_t idx = (size_t)(m->entries[i].hash & (ncap - 1));
                while (ne[idx].key) idx = (idx + 1) & (ncap - 1);
                ne[idx] = m->entries[i];
            }
        }
        free(m->entries);
        m->entries = ne;
        m->cap = ncap;
    }
    uint64_t h = emb_fnv1a(key, len);
    size_t idx = (size_t)(h & (m->cap - 1));
    while (m->entries[idx].key) {
        if (m->entries[idx].hash == h && m->entries[idx].len == len && memcmp(m->entries[idx].key, key, len) == 0) {
            m->entries[idx].val = val;
            return 0;
        }
        idx = (idx + 1) & (m->cap - 1);
    }
    char *cp = (char *)malloc(len + 1);
    if (!cp) return -1;
    memcpy(cp, key, len);
    cp[len] = '\0';
    m->entries[idx].key = cp;
    m->entries[idx].len = (uint32_t)len;
    m->entries[idx].val = val;
    m->entries[idx].hash = h;
    m->count++;
    return 0;
}

static int32_t emb_tokmap_get(const EmbTokMap *m, const char *key, size_t len) {
    if (!m || !m->entries || m->cap == 0) return -1;
    uint64_t h = emb_fnv1a(key, len);
    size_t idx = (size_t)(h & (m->cap - 1));
    while (m->entries[idx].key) {
        if (m->entries[idx].hash == h && m->entries[idx].len == len && memcmp(m->entries[idx].key, key, len) == 0) {
            return m->entries[idx].val;
        }
        idx = (idx + 1) & (m->cap - 1);
    }
    return -1;
}

static void init_gpt2_byte_table(EmbTokenizer *t) {
    int n = 0;
    int cp_map[256];
    for (int b = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp_map[b] = b;
        } else {
            cp_map[b] = 256 + n++;
        }
    }
    for (int b = 0; b < 256; b++) {
        int cp = cp_map[b];
        if (cp < 0x80) {
            t->byte_str[b][0] = (char)cp;
            t->byte_str[b][1] = '\0';
            t->byte_len[b] = 1;
        } else {
            t->byte_str[b][0] = (char)(0xC0 | (cp >> 6));
            t->byte_str[b][1] = (char)(0x80 | (cp & 0x3F));
            t->byte_str[b][2] = '\0';
            t->byte_len[b] = 2;
        }
    }
}

static void emb_tok_free(EmbTokenizer *t) {
    if (!t) return;
    emb_tokmap_free(&t->vocab);
    emb_tokmap_free(&t->merges);
    free(t);
}

static EmbTokenizer *emb_tok_load(const char *model_dir, int vocab_size) {
    EmbTokenizer *t = (EmbTokenizer *)calloc(1, sizeof(EmbTokenizer));
    if (!t) return NULL;
    init_gpt2_byte_table(t);
    t->vocab_size = vocab_size > 0 ? vocab_size : 151669;
    t->eos_id = 151643;
    t->bos_id = -1;

    if (!model_dir || !model_dir[0]) return t;
    char path[1024];
    snprintf(path, sizeof(path), "%s/tokenizer.json", model_dir);
    size_t jlen = 0;
    uint8_t *raw = read_file_bytes(path, &jlen);
    if (!raw) return t;

    const char *root = (const char *)raw;
    const char *end = root + jlen;
    const char *m0 = NULL, *m1 = NULL;
    if (json_obj_get(root, end, "model", &m0, &m1)) {
        const char *v0 = NULL, *v1 = NULL;
        if (json_obj_get(m0, m1, "vocab", &v0, &v1)) {
            emb_tokmap_init(&t->vocab, 262144);
            const char *p = st_ws(v0, v1);
            if (p < v1 && *p == '{') {
                p = st_ws(p + 1, v1);
                while (p < v1 && *p != '}') {
                    const char *ak = NULL;
                    char *tok_s = json_decode_str(p, v1, &ak);
                    if (!tok_s) break;
                    p = st_ws(ak, v1);
                    if (p >= v1 || *p != ':') { free(tok_s); break; }
                    int64_t tid = 0;
                    p = st_i64(p + 1, v1, &tid);
                    if (!p) { free(tok_s); break; }
                    emb_tokmap_put(&t->vocab, tok_s, strlen(tok_s), (int32_t)tid);
                    free(tok_s);
                    p = st_ws(p, v1);
                    if (p < v1 && *p == ',') p = st_ws(p + 1, v1);
                }
            }
        }
        const char *mg0 = NULL, *mg1 = NULL;
        if (json_obj_get(m0, m1, "merges", &mg0, &mg1)) {
            emb_tokmap_init(&t->merges, 262144);
            const char *p = st_ws(mg0, mg1);
            int32_t rank = 0;
            if (p < mg1 && *p == '[') {
                p = st_ws(p + 1, mg1);
                while (p < mg1 && *p != ']') {
                    if (*p == '"') {
                        const char *nx = NULL;
                        char *ms = json_decode_str(p, mg1, &nx);
                        if (!ms) break;
                        emb_tokmap_put(&t->merges, ms, strlen(ms), rank++);
                        free(ms);
                        p = nx;
                    } else if (*p == '[') {
                        /* HuggingFace v0.20+ array-pair merge format ["a", "b"] */
                        const char *nx1 = NULL, *nx2 = NULL;
                        char *a = json_decode_str(p + 1, mg1, &nx1);
                        if (!a) { p = st_skip(p, mg1); if (!p) break; }
                        else {
                            const char *cma = st_ws(nx1, mg1);
                            if (cma < mg1 && *cma == ',') cma++;
                            char *b = json_decode_str(cma, mg1, &nx2);
                            if (b) {
                                size_t la = strlen(a), lb = strlen(b);
                                char *comb = (char *)malloc(la + 1 + lb + 1);
                                if (comb) {
                                    memcpy(comb, a, la);
                                    comb[la] = ' ';
                                    memcpy(comb + la + 1, b, lb);
                                    comb[la + 1 + lb] = '\0';
                                    emb_tokmap_put(&t->merges, comb, la + 1 + lb, rank++);
                                    free(comb);
                                }
                                free(b);
                                const char *cl = st_ws(nx2, mg1);
                                p = (cl < mg1 && *cl == ']') ? (cl + 1) : st_skip(p, mg1);
                            } else {
                                p = st_skip(p, mg1);
                            }
                            free(a);
                        }
                    } else {
                        p = st_skip(p, mg1);
                        if (!p) break;
                    }
                    p = st_ws(p, mg1);
                    if (p < mg1 && *p == ',') p = st_ws(p + 1, mg1);
                }
            }
        }
    }
    /* Discover added_tokens (<|endoftext|>, [CLS], [SEP]) */
    const char *at0 = NULL, *at1 = NULL;
    if (json_obj_get(root, end, "added_tokens", &at0, &at1)) {
        const char *p = st_ws(at0, at1);
        if (p < at1 && *p == '[') {
            p = st_ws(p + 1, at1);
            while (p < at1 && *p != ']') {
                const char *obj_end = st_skip(p, at1);
                if (!obj_end) break;
                char *cnt = json_get_str(p, obj_end, "content");
                int32_t id = (int32_t)json_get_num(p, obj_end, "id", -1.0);
                if (cnt && id >= 0) {
                    if (strcmp(cnt, "<|endoftext|>") == 0 || strcmp(cnt, "</s>") == 0 || strcmp(cnt, "[SEP]") == 0) {
                        t->eos_id = id;
                    } else if (strcmp(cnt, "[CLS]") == 0 || strcmp(cnt, "<s>") == 0) {
                        t->bos_id = id;
                    }
                    if (t->vocab.entries) emb_tokmap_put(&t->vocab, cnt, strlen(cnt), id);
                }
                free(cnt);
                p = st_ws(obj_end, at1);
                if (p < at1 && *p == ',') p = st_ws(p + 1, at1);
            }
        }
    }
    if (t->vocab.count > 0) t->loaded_from_json = 1;
    free(raw);
    return t;
}

typedef struct {
    const void *tok_ptr;
    uint64_t hash;
    uint8_t  len;
    uint8_t  n_ids;
    uint8_t  key[62];
    int32_t  ids[16];
} EmbWordCacheSlot;

static _Thread_local EmbWordCacheSlot g_tls_wcache[4096];

static int emb_bpe_word(const EmbTokenizer *t, const uint8_t *bytes, size_t n, int32_t *out_ids, int max_ids) {
    if (n == 0 || max_ids <= 0) return 0;
    if (n > 256) n = 256;

    /* 1. Thread-local O(1) word cache lookup (eliminates 95%+ of repeated BPE merges in repo indexing) */
    uint64_t h = 0;
    EmbWordCacheSlot *slot = NULL;
    if (n <= 62 && max_ids >= 16) {
        h = emb_fnv1a((const char *)bytes, n);
        slot = &g_tls_wcache[h & 4095u];
        if (slot->tok_ptr == (const void *)t && slot->hash == h && slot->len == (uint8_t)n &&
            memcmp(slot->key, bytes, n) == 0) {
            memcpy(out_ids, slot->ids, (size_t)slot->n_ids * sizeof(int32_t));
            return (int)slot->n_ids;
        }
    }

    /* 2. Direct O(1) whole-word ByteLevel vocab lookup before running iterative BPE merges */
    char sym_arena[8192];
    size_t arena_pos = 0;
    char *parts[256];
    int lens[256];
    int cnt = (int)n;
    char whole_word[768];
    size_t ww_len = 0;
    for (int i = 0; i < cnt; i++) {
        uint8_t b = bytes[i];
        int bl = t->byte_len[b];
        lens[i] = bl;
        parts[i] = sym_arena + arena_pos;
        memcpy(parts[i], t->byte_str[b], (size_t)bl + 1);
        arena_pos += (size_t)bl + 1;
        if (ww_len + (size_t)bl < sizeof(whole_word)) {
            memcpy(whole_word + ww_len, t->byte_str[b], (size_t)bl);
            ww_len += (size_t)bl;
        } else {
            ww_len = sizeof(whole_word);
        }
    }
    if (ww_len < sizeof(whole_word)) {
        int32_t direct_id = emb_tokmap_get(&t->vocab, whole_word, ww_len);
        if (direct_id >= 0) {
            out_ids[0] = direct_id;
            if (slot) {
                slot->tok_ptr = (const void *)t;
                slot->hash = h;
                slot->len = (uint8_t)n;
                slot->n_ids = 1;
                memcpy(slot->key, bytes, n);
                slot->ids[0] = direct_id;
            }
            return 1;
        }
    }

    /* 3. Zero-malloc stack-arena BPE merge loop */
    while (cnt > 1 && t->merges.count > 0) {
        int best_i = -1;
        int32_t best_rank = 0x7fffffff;
        char pair_buf[1024];
        for (int i = 0; i + 1 < cnt; i++) {
            int l0 = lens[i], l1 = lens[i + 1];
            if (l0 + 1 + l1 >= (int)sizeof(pair_buf)) continue;
            memcpy(pair_buf, parts[i], (size_t)l0);
            pair_buf[l0] = ' ';
            memcpy(pair_buf + l0 + 1, parts[i + 1], (size_t)l1);
            int32_t r = emb_tokmap_get(&t->merges, pair_buf, (size_t)(l0 + 1 + l1));
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        int nl = lens[best_i] + lens[best_i + 1];
        if (arena_pos + (size_t)nl + 1 > sizeof(sym_arena)) break;
        char *merged = sym_arena + arena_pos;
        arena_pos += (size_t)nl + 1;
        memcpy(merged, parts[best_i], (size_t)lens[best_i]);
        memcpy(merged + lens[best_i], parts[best_i + 1], (size_t)lens[best_i + 1]);
        merged[nl] = '\0';
        parts[best_i] = merged;
        lens[best_i] = nl;
        for (int j = best_i + 1; j + 1 < cnt; j++) {
            parts[j] = parts[j + 1];
            lens[j] = lens[j + 1];
        }
        cnt--;
    }
    int emitted = 0;
    for (int i = 0; i < cnt && emitted < max_ids; i++) {
        int32_t tid = emb_tokmap_get(&t->vocab, parts[i], (size_t)lens[i]);
        if (tid < 0) tid = (int32_t)((uint8_t)parts[i][0] % (t->vocab_size > 256 ? 256 : t->vocab_size));
        out_ids[emitted++] = tid;
    }
    if (slot && emitted > 0 && emitted <= 16) {
        slot->tok_ptr = (const void *)t;
        slot->hash = h;
        slot->len = (uint8_t)n;
        slot->n_ids = (uint8_t)emitted;
        memcpy(slot->key, bytes, n);
        memcpy(slot->ids, out_ids, (size_t)emitted * sizeof(int32_t));
    }
    return emitted;
}

static int emb_tokenize(const EmbTokenizer *t, const char *text, int append_eos, int32_t *out_ids, int max_ids) {
    if (!text || max_ids <= 0) return 0;
    int reserve_eos = (append_eos && t->eos_id >= 0 && t->eos_id < t->vocab_size) ? 1 : 0;
    int cap = max_ids - reserve_eos;
    if (cap < 1) cap = 1;
    int n_out = 0;

    if (t->bos_id >= 0 && t->bos_id < t->vocab_size && n_out < cap) {
        out_ids[n_out++] = t->bos_id;
    }

    if (!t->loaded_from_json) {
        /* Deterministic word+subword hashing tokenizer for synthetic MRL unit-test fixtures */
        const unsigned char *p = (const unsigned char *)text;
        while (*p && n_out < cap) {
            while (*p && isspace(*p)) p++;
            if (!*p) break;
            const unsigned char *s = p;
            if (isalnum(*p) || *p == '_') {
                while (isalnum(*p) || *p == '_') p++;
            } else {
                p++;
            }
            uint64_t h = emb_fnv1a((const char *)s, (size_t)(p - s));
            int vmax = t->vocab_size > 4 ? (t->vocab_size - 2) : t->vocab_size;
            out_ids[n_out++] = (int32_t)(1 + (h % (uint64_t)(vmax > 1 ? vmax - 1 : 1)));
        }
    } else {
        const uint8_t *p = (const uint8_t *)text;
        size_t slen = strlen(text);
        size_t pos = 0;
        while (pos < slen && n_out < cap) {
            size_t start = pos;
            if (p[pos] == ' ') pos++;
            if (pos < slen && (isalnum(p[pos]) || p[pos] >= 0x80)) {
                while (pos < slen && (isalnum(p[pos]) || p[pos] >= 0x80)) pos++;
            } else if (pos == start) {
                pos++;
            }
            n_out += emb_bpe_word(t, p + start, pos - start, out_ids + n_out, cap - n_out);
        }
    }

    if (n_out == 0) out_ids[n_out++] = 1;
    if (reserve_eos && n_out < max_ids) {
        out_ids[n_out++] = t->eos_id;
    }
    return n_out;
}

/* ---- Linear Matrix Container (BF16 Oracle + FP8 E4M3 Host + GPU) ---- */

typedef struct {
    int rows;
    int cols;
    uint16_t *bf16_w;     /* [rows, cols] for exact BF16 oracle verification */
    uint8_t  *fp8_codes;  /* [rows, cols] E4M3FN */
    float    *fp8_scales; /* [rows, cols/128] */
    float    *amx_fp8_w;  /* pre-unpacked [rows, cols] FP8 E4M3 values for BLAS cblas_sgemm */
    float    *amx_bf16_w; /* pre-unpacked [rows, cols] BF16 values for BLAS cblas_sgemm */
#if defined(PSIONIC_EMBED_CUDA)
    PcBuffer d_fp8;       /* [rows, cols] u8 (4B aligned) */
    PcBuffer d_scales;    /* [rows, cols/128] f32 */
#endif
} EmbLinearW;

typedef struct {
    float *ln1_w;
    float *ln1_b;
    float *ln2_w;
    float *ln2_b;
    float *q_norm_w;
    float *k_norm_w;
    EmbLinearW q, k, v, o;
    EmbLinearW gate, up, down;
#if defined(PSIONIC_EMBED_CUDA)
    PcBuffer d_ln1_w, d_ln2_w, d_q_norm_w, d_k_norm_w;
#endif
} EmbLayer;

#define EMB_MAX_LAYERS 48
#define EMB_CUDA_MAX_TOK 32768
#define EMB_CUDA_MAX_BATCH 512

struct PsionicEmbedEngine {
    char model_name[128];
    char arch[32];        /* "qwen3" or "bert" */
    int is_causal;        /* 1 for qwen3, 0 for bert */
    int pool_last;        /* 1 for qwen3 EOS/last-token, 0 for mean pool */
    int use_fp8;
    int hidden_size;
    int num_layers;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int q_dim;
    int kv_dim;
    int intermediate_size;
    int vocab_size;
    float norm_eps;
    float rope_theta;

    uint16_t *tok_emb_bf16; /* [vocab_size, hidden_size] */
    float *pos_emb_f32;     /* optional [max_pos, hidden_size] for BERT */
    int max_pos_emb;
    float *emb_ln_w;
    float *emb_ln_b;
    EmbLayer layers[EMB_MAX_LAYERS];
    float *final_norm_w;
    float *final_norm_b;

    float *rope_cos;        /* [8192, head_dim/2] */
    float *rope_sin;

    EmbTokenizer *tok;
    size_t weight_bytes;
    size_t vram_bytes;
    char backend[32];
    char device_name[128];
    int cuda_ready;
    int cuda_sm;
    int fp8_tensor_core;
    pthread_mutex_t gpu_mu;

#if defined(PSIONIC_EMBED_CUDA)
    PcModule cu_mod;
    PcKernel k_gather_bf16;
    PcKernel k_rmsnorm_quant_fp8;
    PcKernel k_fp8_gemm;
    PcKernel k_fp8_gemv;
    PcKernel k_fp8_gate_up_swiglu;
    PcKernel k_qk_norm_rope;
    PcKernel k_ragged_gqa;
    PcKernel k_swiglu_quant_fp8;
    PcKernel k_compact_last_tok;
    PcKernel k_pool_last_rmsnorm;
    PcStream stream_interactive;
    PcStream stream_batch;

    PcBuffer d_tok_emb_bf16;
    PcBuffer d_final_norm_w;
    PcBuffer d_rope_cos;
    PcBuffer d_rope_sin;

    /* Workspace for up to EMB_CUDA_MAX_TOK packed tokens (BF16 Q/K/V intermediates + FP8 MLP + FP32 residual) */
    PcBuffer d_ids;         /* [MAX_TOK] i32 */
    PcBuffer d_pos;         /* [MAX_TOK] i32 */
    PcBuffer d_seq_offs;    /* [MAX_BATCH + 1] i32 */
    PcBuffer d_x;           /* [MAX_TOK, D] f32 */
    PcBuffer d_x_fp8;       /* [MAX_TOK, max(D, q_dim, inter)/4] u32 */
    PcBuffer d_x_scales;    /* [MAX_TOK, max(D, q_dim, inter)/128] f32 */
    PcBuffer d_mlp_fp8;     /* [MAX_TOK, inter/4] u32 */
    PcBuffer d_mlp_scales;  /* [MAX_TOK, inter/128] f32 */
    PcBuffer d_q;           /* [MAX_TOK, q_dim] u16 (BF16) */
    PcBuffer d_k;           /* [MAX_TOK, kv_dim] u16 (BF16) */
    PcBuffer d_v;           /* [MAX_TOK, kv_dim] u16 (BF16) */
    PcBuffer d_gate;        /* [64, inter] u16 (BF16, small-batch path only) */
    PcBuffer d_up;          /* [64, inter] u16 (BF16, small-batch path only) */
    PcBuffer d_pooled;      /* [MAX_BATCH, D] f32 */
#endif
};

#if defined(PSIONIC_EMBED_CUDA)
/* ---- Zero-Header NVRTC CUDA C Kernels (Ada sm_89 / Hopper sm_90 / Blackwell sm_120 Native FP8 E4M3 MMA) ---- */

static const char *g_embed_cuda_src =
"typedef unsigned char u8;\n"
"typedef unsigned short u16;\n"
"typedef unsigned int u32;\n"
"typedef long long i64;\n"
"struct V_i32 { int *data; i64 count; };\n"
"struct V_u16 { u16 *data; i64 count; };\n"
"struct V_u32 { u32 *data; i64 count; };\n"
"struct V_f32 { float *data; i64 count; };\n"
"\n"
"__device__ __forceinline__ u16 d_f32_to_bf16(float x) {\n"
"    u32 u = __float_as_uint(x);\n"
"    u32 lsb = (u >> 16) & 1u;\n"
"    return (u16)((u + 0x7fffu + lsb) >> 16);\n"
"}\n"
"\n"
"__device__ __forceinline__ float d_bf16_to_f32(u16 h) {\n"
"    return __uint_as_float(((u32)h) << 16);\n"
"}\n"
"\n"
"__device__ __forceinline__ float d_e4m3_to_f32(u32 byte_v) {\n"
"    u32 c = byte_v & 0xffu;\n"
"    u32 sign = (c & 0x80u) << 24;\n"
"    u32 exp = (c >> 3) & 0x0fu;\n"
"    u32 man = c & 0x07u;\n"
"    if (exp == 0u) {\n"
"        if (man == 0u) return __uint_as_float(sign);\n"
"        float m = (float)man * 0.001953125f;\n"
"        return sign ? -m : m;\n"
"    }\n"
"    if (exp == 15u && man == 7u) return sign ? -448.0f : 448.0f;\n"
"    u32 fbits = sign | ((exp + 120u) << 23) | (man << 20);\n"
"    return __uint_as_float(fbits);\n"
"}\n"
"\n"
"__device__ __forceinline__ u32 d_f32_to_e4m3(float x) {\n"
"    u32 bits = __float_as_uint(x);\n"
"    u32 sign = (bits >> 24) & 0x80u;\n"
"    float ax = fabsf(x);\n"
"    if (!(ax > 0.0f)) return sign;\n"
"    if (ax >= 448.0f) return sign | 0x7eu;\n"
"    if (ax < 0.0009765625f) return sign;\n"
"    if (ax < 0.015625f) {\n"
"        int m = __float2int_rn(ax * 512.0f);\n"
"        if (m <= 0) return sign;\n"
"        if (m >= 8) return sign | 0x08u;\n"
"        return sign | (u32)m;\n"
"    }\n"
"    u32 abits = bits & 0x7fffffffu;\n"
"    int fexp = (int)(abits >> 23) - 127;\n"
"    int e4 = fexp + 7;\n"
"    u32 mant23 = abits & 0x7fffffu;\n"
"    u32 m3 = mant23 >> 20;\n"
"    u32 rem = mant23 & 0xfffffu;\n"
"    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {\n"
"        m3 += 1u;\n"
"        if (m3 == 8u) { m3 = 0u; e4 += 1; }\n"
"    }\n"
"    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) return sign | 0x7eu;\n"
"    return sign | ((u32)e4 << 3) | m3;\n"
"}\n"
"\n"
"extern \"C\" __global__ void emb_gather_bf16(\n"
"    i64 n_items, i64 dim, V_i32 ids, V_u16 table, V_u16 out\n"
") {\n"
"    i64 idx = (i64)blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (idx >= n_items) return;\n"
"    i64 t = idx / dim;\n"
"    i64 d = idx % dim;\n"
"    int tok = ids.data[t];\n"
"    out.data[idx] = table.data[(i64)tok * dim + d];\n"
"}\n"
"\n"
"/* Fused RMSNorm + per-128 dynamic FP8 E4M3 activation quantization: 1 block (256 threads) per token */\n"
"extern \"C\" __global__ void emb_rmsnorm_quant_fp8(\n"
"    i64 n_tok, i64 dim, float eps, V_u16 x, V_f32 w_ln, V_u32 out_fp8, V_f32 out_scales\n"
") {\n"
"    i64 t = blockIdx.x;\n"
"    if (t >= n_tok) return;\n"
"    int tid = threadIdx.x;\n"
"    __shared__ float s_sum[8];\n"
"    const u16 *xr = x.data + t * dim;\n"
"    if (dim == 1024) {\n"
"        uint2 ux = reinterpret_cast<const uint2 *>(xr)[tid];\n"
"        float4 vw = reinterpret_cast<const float4 *>(w_ln.data)[tid];\n"
"        float x0 = d_bf16_to_f32((u16)(ux.x & 0xffffu));\n"
"        float x1 = d_bf16_to_f32((u16)(ux.x >> 16));\n"
"        float x2 = d_bf16_to_f32((u16)(ux.y & 0xffffu));\n"
"        float x3 = d_bf16_to_f32((u16)(ux.y >> 16));\n"
"        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;\n"
"        for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);\n"
"        if ((tid & 31) == 0) s_sum[tid >> 5] = ss;\n"
"        __syncthreads();\n"
"        if (tid < 32) {\n"
"            float v = (tid < 8) ? s_sum[tid] : 0.0f;\n"
"            for (int m = 4; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);\n"
"            if (tid == 0) s_sum[0] = rsqrtf(v * 0.0009765625f + eps);\n"
"        }\n"
"        __syncthreads();\n"
"        float inv_rms = s_sum[0];\n"
"        float v0 = x0 * inv_rms * vw.x, v1 = x1 * inv_rms * vw.y;\n"
"        float v2 = x2 * inv_rms * vw.z, v3 = x3 * inv_rms * vw.w;\n"
"        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));\n"
"        for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));\n"
"        float sc = amax / 448.0f;\n"
"        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
"        if ((tid & 31) == 0) out_scales.data[t * 8 + (tid >> 5)] = sc;\n"
"        out_fp8.data[t * 256 + tid] =\n"
"            d_f32_to_e4m3(v0 * inv) | (d_f32_to_e4m3(v1 * inv) << 8) |\n"
"            (d_f32_to_e4m3(v2 * inv) << 16) | (d_f32_to_e4m3(v3 * inv) << 24);\n"
"        return;\n"
"    }\n"
"    __shared__ float s_norm[4096];\n"
"    float ss = 0.0f;\n"
"    for (int d = tid; d < (int)dim; d += 256) {\n"
"        float v = d_bf16_to_f32(xr[d]);\n"
"        ss += v * v;\n"
"    }\n"
"    for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);\n"
"    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;\n"
"    __syncthreads();\n"
"    if (tid < 32) {\n"
"        float v = (tid < 8) ? s_sum[tid] : 0.0f;\n"
"        for (int m = 4; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);\n"
"        if (tid == 0) s_sum[0] = rsqrtf(v / (float)dim + eps);\n"
"    }\n"
"    __syncthreads();\n"
"    float inv_rms = s_sum[0];\n"
"    for (int d = tid; d < (int)dim; d += 256) {\n"
"        s_norm[d] = d_bf16_to_f32(xr[d]) * inv_rms * w_ln.data[d];\n"
"    }\n"
"    __syncthreads();\n"
"    /* Each warp (32 lanes) quantizes one 128-element group (4 values per lane) */\n"
"    int n_groups = (int)(dim >> 7);\n"
"    int warp_id = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    for (int g = warp_id; g < n_groups; g += 8) {\n"
"        int base = g * 128 + lane * 4;\n"
"        float v0 = s_norm[base + 0], v1 = s_norm[base + 1], v2 = s_norm[base + 2], v3 = s_norm[base + 3];\n"
"        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));\n"
"        for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));\n"
"        float sc = amax / 448.0f;\n"
"        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
"        if (lane == 0) out_scales.data[t * n_groups + g] = sc;\n"
"        u32 p = d_f32_to_e4m3(v0 * inv) | (d_f32_to_e4m3(v1 * inv) << 8) |\n"
"                (d_f32_to_e4m3(v2 * inv) << 16) | (d_f32_to_e4m3(v3 * inv) << 24);\n"
"        out_fp8.data[t * (dim >> 2) + g * 32 + lane] = p;\n"
"    }\n"
"}\n"
"\n"
"/* Fast low-latency 32x64 Tensor Core FP8 E4M3 GEMM for interactive_rag (n_tok <= 64, 128 threads = 4 warps) */\n"
"extern \"C\" __global__ __launch_bounds__(128, 4) void emb_fp8_gemv(\n"
"    i64 n_tiles, i64 rows, i64 cols, i64 n_tok, i64 add,\n"
"    V_u32 w_fp8, V_f32 w_scales, V_u32 x_fp8, V_f32 x_scales, V_u16 out_bf16\n"
") {\n"
"    i64 tile_idx = blockIdx.x;\n"
"    if (tile_idx >= n_tiles) return;\n"
"    i64 n_blocks = (rows + 63) >> 6;\n"
"    i64 m0 = (tile_idx / n_blocks) * 32;\n"
"    i64 n0 = (tile_idx % n_blocks) * 64;\n"
"    int tid = threadIdx.x;\n"
"    int warp_id = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int warp_m = (warp_id >> 1) * 16; /* 2 warp rows x 16 = 32 */\n"
"    int warp_n = (warp_id & 1) * 32;  /* 2 warp cols x 32 = 64 */\n"
"    int gid = lane >> 2;\n"
"    int tig = lane & 3;\n"
"\n"
"    __shared__ u32 sm_a[32][36];\n"
"    __shared__ u32 sm_b[64][36];\n"
"    __shared__ float sm_as[32];\n"
"    __shared__ float sm_bs[64];\n"
"\n"
"    float total[4][4];\n"
"    #pragma unroll\n"
"    for (int ni = 0; ni < 4; ni++)\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 4; k++) total[ni][k] = 0.0f;\n"
"\n"
"    int k_groups = (int)(cols >> 7);\n"
"    int qwords = (int)(cols >> 2);\n"
"\n"
"    for (int g = 0; g < k_groups; g++) {\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 2; u++) {\n"
"            int idx = tid + u * 128;\n"
"            int r = idx >> 3;\n"
"            int c4 = (idx & 7) << 2;\n"
"            i64 gm = m0 + r;\n"
"            uint4 va = (gm < n_tok) ? *reinterpret_cast<const uint4 *>(x_fp8.data + gm * qwords + g * 32 + c4)\n"
"                                    : make_uint4(0u, 0u, 0u, 0u);\n"
"            *reinterpret_cast<uint4 *>(&sm_a[r][c4]) = va;\n"
"        }\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 4; u++) {\n"
"            int idx = tid + u * 128;\n"
"            int r = idx >> 3;\n"
"            int c4 = (idx & 7) << 2;\n"
"            i64 gn = n0 + r;\n"
"            uint4 vb = (gn < rows) ? *reinterpret_cast<const uint4 *>(w_fp8.data + gn * qwords + g * 32 + c4)\n"
"                                   : make_uint4(0u, 0u, 0u, 0u);\n"
"            *reinterpret_cast<uint4 *>(&sm_b[r][c4]) = vb;\n"
"        }\n"
"        if (tid < 32) {\n"
"            i64 gm = m0 + tid;\n"
"            sm_as[tid] = (gm < n_tok) ? x_scales.data[gm * k_groups + g] : 0.0f;\n"
"        }\n"
"        if (tid < 64) {\n"
"            i64 gn = n0 + tid;\n"
"            sm_bs[tid] = (gn < rows) ? w_scales.data[gn * k_groups + g] : 0.0f;\n"
"        }\n"
"        __syncthreads();\n"
"\n"
"#if __CUDA_ARCH__ >= 890\n"
"        float sub[4][4];\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 4; ni++) {\n"
"            sub[ni][0] = 0.0f; sub[ni][1] = 0.0f; sub[ni][2] = 0.0f; sub[ni][3] = 0.0f;\n"
"        }\n"
"        #pragma unroll\n"
"        for (int ks = 0; ks < 4; ks++) {\n"
"            int c_off = ks * 8;\n"
"            u32 a0 = sm_a[warp_m + gid][c_off + tig],     a1 = sm_a[warp_m + gid + 8][c_off + tig];\n"
"            u32 a2 = sm_a[warp_m + gid][c_off + 4 + tig], a3 = sm_a[warp_m + gid + 8][c_off + 4 + tig];\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 4; ni++) {\n"
"                int nb = warp_n + ni * 8 + gid;\n"
"                u32 b0 = sm_b[nb][c_off + tig], b1 = sm_b[nb][c_off + 4 + tig];\n"
"                asm volatile(\n"
"                    \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 \"\n"
"                    \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\"\n"
"                    : \"+f\"(sub[ni][0]), \"+f\"(sub[ni][1]), \"+f\"(sub[ni][2]), \"+f\"(sub[ni][3])\n"
"                    : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)\n"
"                );\n"
"            }\n"
"        }\n"
"        float sa0 = sm_as[warp_m + gid], sa1 = sm_as[warp_m + gid + 8];\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 4; ni++) {\n"
"            int nc0 = warp_n + ni * 8 + tig * 2;\n"
"            float sb0 = sm_bs[nc0], sb1 = sm_bs[nc0 + 1];\n"
"            total[ni][0] += sub[ni][0] * (sa0 * sb0); total[ni][1] += sub[ni][1] * (sa0 * sb1);\n"
"            total[ni][2] += sub[ni][2] * (sa1 * sb0); total[ni][3] += sub[ni][3] * (sa1 * sb1);\n"
"        }\n"
"#else\n"
"        int rm0 = warp_m + gid, rm1 = rm0 + 8;\n"
"        float sa0 = sm_as[rm0], sa1 = sm_as[rm1];\n"
"        for (int ni = 0; ni < 4; ni++) {\n"
"            int nc0 = warp_n + ni * 8 + tig * 2;\n"
"            float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;\n"
"            for (int c = 0; c < 32; c++) {\n"
"                u32 aw0 = sm_a[rm0][c], aw1 = sm_a[rm1][c];\n"
"                u32 bw0 = sm_b[nc0][c], bw1 = sm_b[nc0 + 1][c];\n"
"                for (int b = 0; b < 32; b += 8) {\n"
"                    float x0 = d_e4m3_to_f32(aw0 >> b), x1 = d_e4m3_to_f32(aw1 >> b);\n"
"                    float w0 = d_e4m3_to_f32(bw0 >> b), w1 = d_e4m3_to_f32(bw1 >> b);\n"
"                    s00 += x0 * w0; s01 += x0 * w1; s10 += x1 * w0; s11 += x1 * w1;\n"
"                }\n"
"            }\n"
"            float sb0 = sm_bs[nc0], sb1 = sm_bs[nc0 + 1];\n"
"            total[ni][0] += s00 * (sa0 * sb0); total[ni][1] += s01 * (sa0 * sb1);\n"
"            total[ni][2] += s10 * (sa1 * sb0); total[ni][3] += s11 * (sa1 * sb1);\n"
"        }\n"
"#endif\n"
"        __syncthreads();\n"
"    }\n"
"\n"
"    i64 r0 = m0 + warp_m + gid, r1 = r0 + 8;\n"
"    if (add) {\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 4; ni++) {\n"
"            i64 c0 = n0 + warp_n + ni * 8 + tig * 2;\n"
"            if (r0 < n_tok && c0 + 1 < rows) {\n"
"                u32 prev = *reinterpret_cast<const u32 *>(&out_bf16.data[r0 * rows + c0]);\n"
"                float y0 = d_bf16_to_f32((u16)(prev & 0xffffu)) + total[ni][0];\n"
"                float y1 = d_bf16_to_f32((u16)(prev >> 16))      + total[ni][1];\n"
"                *reinterpret_cast<u32 *>(&out_bf16.data[r0 * rows + c0]) =\n"
"                    (u32)d_f32_to_bf16(y0) | ((u32)d_f32_to_bf16(y1) << 16);\n"
"            }\n"
"            if (r1 < n_tok && c0 + 1 < rows) {\n"
"                u32 prev = *reinterpret_cast<const u32 *>(&out_bf16.data[r1 * rows + c0]);\n"
"                float y0 = d_bf16_to_f32((u16)(prev & 0xffffu)) + total[ni][2];\n"
"                float y1 = d_bf16_to_f32((u16)(prev >> 16))      + total[ni][3];\n"
"                *reinterpret_cast<u32 *>(&out_bf16.data[r1 * rows + c0]) =\n"
"                    (u32)d_f32_to_bf16(y0) | ((u32)d_f32_to_bf16(y1) << 16);\n"
"            }\n"
"        }\n"
"    } else {\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 4; ni++) {\n"
"            i64 c0 = n0 + warp_n + ni * 8 + tig * 2;\n"
"            if (r0 < n_tok && c0 + 1 < rows) {\n"
"                u32 p0 = (u32)d_f32_to_bf16(total[ni][0]) | ((u32)d_f32_to_bf16(total[ni][1]) << 16);\n"
"                *reinterpret_cast<u32 *>(&out_bf16.data[r0 * rows + c0]) = p0;\n"
"            }\n"
"            if (r1 < n_tok && c0 + 1 < rows) {\n"
"                u32 p1 = (u32)d_f32_to_bf16(total[ni][2]) | ((u32)d_f32_to_bf16(total[ni][3]) << 16);\n"
"                *reinterpret_cast<u32 *>(&out_bf16.data[r1 * rows + c0]) = p1;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Spill-free 128x128 CTA Vectorized uint4 FP8 E4M3 Tensor Core GEMM (256 threads = 8 warps, 0 register spills)\n"
"   Supports add==0 (BF16 out), add==1 (L2-resident BF16 residual add), and add==2 (fused Q+K+V + QK-Norm + NeoX RoPE)! */\n"
"extern \"C\" __global__ __launch_bounds__(256, 1) void emb_fp8_gemm(\n"
"    i64 n_tiles, i64 rows, i64 cols, i64 n_tok, i64 add, i64 q_dim, i64 hd, i64 qk_flags, float eps,\n"
"    V_u32 w_fp8, V_f32 w_scales, V_u32 wk_fp8, V_f32 wk_scales, V_u32 wv_fp8, V_f32 wv_scales,\n"
"    V_u32 x_fp8, V_f32 x_scales, V_u16 out_bf16, V_u16 out_k, V_u16 out_v,\n"
"    V_f32 q_norm_w, V_f32 k_norm_w, V_i32 pos_arr, V_f32 rope_cos, V_f32 rope_sin\n"
") {\n"
"    i64 tile_idx = blockIdx.x;\n"
"    if (tile_idx >= n_tiles) return;\n"
"    i64 n_blocks = (rows + 127) >> 7;\n"
"    i64 m0 = (tile_idx / n_blocks) * 128;\n"
"    i64 n0 = (tile_idx % n_blocks) * 128;\n"
"    const u32 *w_ptr = w_fp8.data;\n"
"    const float *ws_ptr = w_scales.data;\n"
"    u16 *out_b_ptr = out_bf16.data;\n"
"    i64 local_n0 = n0;\n"
"    i64 out_rows = rows;\n"
"    i64 kv_dim = (rows - q_dim) >> 1;\n"
"    if (add == 2) {\n"
"        if (n0 < q_dim) {\n"
"            local_n0 = n0; out_rows = q_dim; out_b_ptr = out_bf16.data;\n"
"        } else if (n0 < q_dim + kv_dim) {\n"
"            local_n0 = n0 - q_dim; out_rows = kv_dim; w_ptr = wk_fp8.data; ws_ptr = wk_scales.data; out_b_ptr = out_k.data;\n"
"        } else {\n"
"            local_n0 = n0 - q_dim - kv_dim; out_rows = kv_dim; w_ptr = wv_fp8.data; ws_ptr = wv_scales.data; out_b_ptr = out_v.data;\n"
"        }\n"
"    }\n"
"    int tid = threadIdx.x;\n"
"    int warp_id = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int warp_m = (warp_id >> 1) * 32; /* 4 warp rows x 32 = 128 */\n"
"    int warp_n = (warp_id & 1) * 64;  /* 2 warp cols x 64 = 128 */\n"
"    int gid = lane >> 2;              /* 0..7 */\n"
"    int tig = lane & 3;               /* 0..3 */\n"
"\n"
"    __shared__ u32 sm_ab[256][36]; /* [0..127]=A (18 KiB), [128..255]=B (18 KiB); reused for fused QK-Norm+RoPE */\n"
"    __shared__ float sm_as[128];\n"
"    __shared__ float sm_bs[128];\n"
"\n"
"    float total[2][8][4];\n"
"    #pragma unroll\n"
"    for (int mi = 0; mi < 2; mi++)\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 8; ni++)\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 4; k++) total[mi][ni][k] = 0.0f;\n"
"\n"
"    int k_groups = (int)(cols >> 7);\n"
"    int qwords = (int)(cols >> 2);\n"
"\n"
"    for (int g = 0; g < k_groups; g++) {\n"
"        uint4 va_reg[4], vb_reg[4];\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 4; u++) {\n"
"            int idx = tid + u * 256;\n"
"            int r = idx >> 3;\n"
"            int c4 = (idx & 7) << 2;\n"
"            i64 gm = m0 + r, gn = local_n0 + r;\n"
"            va_reg[u] = (gm < n_tok) ? *reinterpret_cast<const uint4 *>(x_fp8.data + gm * qwords + g * 32 + c4)\n"
"                                     : make_uint4(0u, 0u, 0u, 0u);\n"
"            vb_reg[u] = (gn < out_rows) ? *reinterpret_cast<const uint4 *>(w_ptr + gn * qwords + g * 32 + c4)\n"
"                                        : make_uint4(0u, 0u, 0u, 0u);\n"
"        }\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 4; u++) {\n"
"            int idx = tid + u * 256;\n"
"            int r = idx >> 3;\n"
"            int c4 = (idx & 7) << 2;\n"
"            *reinterpret_cast<uint4 *>(&sm_ab[r][c4]) = va_reg[u];\n"
"            *reinterpret_cast<uint4 *>(&sm_ab[128 + r][c4]) = vb_reg[u];\n"
"        }\n"
"        if (tid < 128) {\n"
"            i64 gm = m0 + tid, gn = local_n0 + tid;\n"
"            sm_as[tid] = (gm < n_tok)    ? x_scales.data[gm * k_groups + g] : 0.0f;\n"
"            sm_bs[tid] = (gn < out_rows) ? ws_ptr[gn * k_groups + g]        : 0.0f;\n"
"        }\n"
"        __syncthreads();\n"
"\n"
"#if __CUDA_ARCH__ >= 890\n"
"        float sa00 = sm_as[warp_m + gid],      sa01 = sm_as[warp_m + gid + 8];\n"
"        float sa10 = sm_as[warp_m + 16 + gid], sa11 = sm_as[warp_m + 24 + gid];\n"
"        u32 a_r0[4][4], a_r1[4][4];\n"
"        #pragma unroll\n"
"        for (int ks = 0; ks < 4; ks++) {\n"
"            int c_off = ks * 8;\n"
"            a_r0[ks][0] = sm_ab[warp_m + gid][c_off + tig];      a_r0[ks][1] = sm_ab[warp_m + gid + 8][c_off + tig];\n"
"            a_r0[ks][2] = sm_ab[warp_m + gid][c_off + 4 + tig];  a_r0[ks][3] = sm_ab[warp_m + gid + 8][c_off + 4 + tig];\n"
"            a_r1[ks][0] = sm_ab[warp_m + 16 + gid][c_off + tig];     a_r1[ks][1] = sm_ab[warp_m + 24 + gid][c_off + tig];\n"
"            a_r1[ks][2] = sm_ab[warp_m + 16 + gid][c_off + 4 + tig], a_r1[ks][3] = sm_ab[warp_m + 24 + gid][c_off + 4 + tig];\n"
"        }\n"
"        #pragma unroll\n"
"        for (int np = 0; np < 4; np++) {\n"
"            float sub[2][2][4];\n"
"            #pragma unroll\n"
"            for (int mi = 0; mi < 2; mi++)\n"
"                #pragma unroll\n"
"                for (int pi = 0; pi < 2; pi++) {\n"
"                    sub[mi][pi][0] = 0.0f; sub[mi][pi][1] = 0.0f;\n"
"                    sub[mi][pi][2] = 0.0f; sub[mi][pi][3] = 0.0f;\n"
"                }\n"
"            #pragma unroll\n"
"            for (int ks = 0; ks < 4; ks++) {\n"
"                int c_off = ks * 8;\n"
"                #pragma unroll\n"
"                for (int pi = 0; pi < 2; pi++) {\n"
"                    int nb = 128 + warp_n + (np * 2 + pi) * 8 + gid;\n"
"                    u32 b0 = sm_ab[nb][c_off + tig], b1 = sm_ab[nb][c_off + 4 + tig];\n"
"                    asm volatile(\n"
"                        \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 \"\n"
"                        \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\"\n"
"                        : \"+f\"(sub[0][pi][0]), \"+f\"(sub[0][pi][1]), \"+f\"(sub[0][pi][2]), \"+f\"(sub[0][pi][3])\n"
"                        : \"r\"(a_r0[ks][0]), \"r\"(a_r0[ks][1]), \"r\"(a_r0[ks][2]), \"r\"(a_r0[ks][3]), \"r\"(b0), \"r\"(b1)\n"
"                    );\n"
"                    asm volatile(\n"
"                        \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 \"\n"
"                        \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\"\n"
"                        : \"+f\"(sub[1][pi][0]), \"+f\"(sub[1][pi][1]), \"+f\"(sub[1][pi][2]), \"+f\"(sub[1][pi][3])\n"
"                        : \"r\"(a_r1[ks][0]), \"r\"(a_r1[ks][1]), \"r\"(a_r1[ks][2]), \"r\"(a_r1[ks][3]), \"r\"(b0), \"r\"(b1)\n"
"                    );\n"
"                }\n"
"            }\n"
"            #pragma unroll\n"
"            for (int pi = 0; pi < 2; pi++) {\n"
"                int ni = np * 2 + pi;\n"
"                int nc0 = warp_n + ni * 8 + tig * 2;\n"
"                float sb0 = sm_bs[nc0], sb1 = sm_bs[nc0 + 1];\n"
"                total[0][ni][0] += sub[0][pi][0] * (sa00 * sb0); total[0][ni][1] += sub[0][pi][1] * (sa00 * sb1);\n"
"                total[0][ni][2] += sub[0][pi][2] * (sa01 * sb0); total[0][ni][3] += sub[0][pi][3] * (sa01 * sb1);\n"
"                total[1][ni][0] += sub[1][pi][0] * (sa10 * sb0); total[1][ni][1] += sub[1][pi][1] * (sa10 * sb1);\n"
"                total[1][ni][2] += sub[1][pi][2] * (sa11 * sb0); total[1][ni][3] += sub[1][pi][3] * (sa11 * sb1);\n"
"            }\n"
"        }\n"
"#else\n"
"        for (int mi = 0; mi < 2; mi++) {\n"
"            int rm0 = warp_m + mi * 16 + gid, rm1 = rm0 + 8;\n"
"            float sa0 = sm_as[rm0], sa1 = sm_as[rm1];\n"
"            for (int ni = 0; ni < 8; ni++) {\n"
"                int nc0 = warp_n + ni * 8 + tig * 2;\n"
"                float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;\n"
"                for (int c = 0; c < 32; c++) {\n"
"                    u32 aw0 = sm_ab[rm0][c], aw1 = sm_ab[rm1][c];\n"
"                    u32 bw0 = sm_ab[128 + nc0][c], bw1 = sm_ab[128 + nc0 + 1][c];\n"
"                    for (int b = 0; b < 32; b += 8) {\n"
"                        float x0 = d_e4m3_to_f32(aw0 >> b), x1 = d_e4m3_to_f32(aw1 >> b);\n"
"                        float w0 = d_e4m3_to_f32(bw0 >> b), w1 = d_e4m3_to_f32(bw1 >> b);\n"
"                        s00 += x0 * w0; s01 += x0 * w1;\n"
"                        s10 += x1 * w0; s11 += x1 * w1;\n"
"                    }\n"
"                }\n"
"                float sb0 = sm_bs[nc0], sb1 = sm_bs[nc0 + 1];\n"
"                total[mi][ni][0] += s00 * (sa0 * sb0); total[mi][ni][1] += s01 * (sa0 * sb1);\n"
"                total[mi][ni][2] += s10 * (sa1 * sb0); total[mi][ni][3] += s11 * (sa1 * sb1);\n"
"            }\n"
"        }\n"
"#endif\n"
"        __syncthreads();\n"
"    }\n"
"\n"
"    if (add == 2 && hd == 128 && n0 < q_dim + kv_dim) {\n"
"        int do_norm = (n0 < q_dim) ? (int)(qk_flags & 1) : (int)((qk_flags >> 1) & 1);\n"
"        int do_rope = (int)((qk_flags >> 2) & 1);\n"
"        const float *norm_ptr = (n0 < q_dim) ? q_norm_w.data : k_norm_w.data;\n"
"        float (*sm_out)[136] = reinterpret_cast<float (*)[136]>(&sm_ab[0][0]);\n"
"        for (int half_m = 0; half_m < 2; half_m++) {\n"
"            if ((warp_id >> 1) >= half_m * 2 && (warp_id >> 1) < half_m * 2 + 2) {\n"
"                int base_r = warp_m - half_m * 64;\n"
"                #pragma unroll\n"
"                for (int mi = 0; mi < 2; mi++) {\n"
"                    int lr0 = base_r + mi * 16 + gid, lr1 = lr0 + 8;\n"
"                    #pragma unroll\n"
"                    for (int ni = 0; ni < 8; ni++) {\n"
"                        int lc0 = warp_n + ni * 8 + tig * 2;\n"
"                        sm_out[lr0][lc0 + 0] = total[mi][ni][0];\n"
"                        sm_out[lr0][lc0 + 1] = total[mi][ni][1];\n"
"                        sm_out[lr1][lc0 + 0] = total[mi][ni][2];\n"
"                        sm_out[lr1][lc0 + 1] = total[mi][ni][3];\n"
"                    }\n"
"                }\n"
"            }\n"
"            __syncthreads();\n"
"            for (int r = warp_id; r < 64; r += 8) {\n"
"                i64 gm = m0 + half_m * 64 + r;\n"
"                if (gm < n_tok) {\n"
"                    float v0 = sm_out[r][lane],      v1 = sm_out[r][lane + 32];\n"
"                    float v2 = sm_out[r][lane + 64], v3 = sm_out[r][lane + 96];\n"
"                    if (do_norm) {\n"
"                        float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;\n"
"                        for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);\n"
"                        float inv = rsqrtf(ss * 0.0078125f + eps);\n"
"                        v0 = v0 * inv * norm_ptr[lane];      v1 = v1 * inv * norm_ptr[lane + 32];\n"
"                        v2 = v2 * inv * norm_ptr[lane + 64]; v3 = v3 * inv * norm_ptr[lane + 96];\n"
"                    }\n"
"                    if (do_rope) {\n"
"                        int pos = pos_arr.data[gm];\n"
"                        if (pos > 8191) pos = 8191;\n"
"                        const float *cs = rope_cos.data + (i64)pos * 64;\n"
"                        const float *sn = rope_sin.data + (i64)pos * 64;\n"
"                        float c0 = cs[lane], s0 = sn[lane], c1 = cs[lane + 32], s1 = sn[lane + 32];\n"
"                        float r0v = v0 * c0 - v2 * s0, r2v = v2 * c0 + v0 * s0;\n"
"                        float r1v = v1 * c1 - v3 * s1, r3v = v3 * c1 + v1 * s1;\n"
"                        v0 = r0v; v2 = r2v; v1 = r1v; v3 = r3v;\n"
"                    }\n"
"                    u16 *dst = out_b_ptr + gm * out_rows + local_n0;\n"
"                    dst[lane]      = d_f32_to_bf16(v0);\n"
"                    dst[lane + 32] = d_f32_to_bf16(v1);\n"
"                    dst[lane + 64] = d_f32_to_bf16(v2);\n"
"                    dst[lane + 96] = d_f32_to_bf16(v3);\n"
"                }\n"
"            }\n"
"            __syncthreads();\n"
"        }\n"
"        return;\n"
"    }\n"
"\n"
"    if (add == 1) {\n"
"        #pragma unroll\n"
"        for (int mi = 0; mi < 2; mi++) {\n"
"            i64 r0 = m0 + warp_m + mi * 16 + gid;\n"
"            i64 r1 = r0 + 8;\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 8; ni++) {\n"
"                i64 c0 = n0 + warp_n + ni * 8 + tig * 2;\n"
"                if (r0 < n_tok && c0 + 1 < out_rows) {\n"
"                    u32 prev = *reinterpret_cast<const u32 *>(&out_b_ptr[r0 * out_rows + c0]);\n"
"                    float y0 = d_bf16_to_f32((u16)(prev & 0xffffu)) + total[mi][ni][0];\n"
"                    float y1 = d_bf16_to_f32((u16)(prev >> 16))      + total[mi][ni][1];\n"
"                    *reinterpret_cast<u32 *>(&out_b_ptr[r0 * out_rows + c0]) =\n"
"                        (u32)d_f32_to_bf16(y0) | ((u32)d_f32_to_bf16(y1) << 16);\n"
"                }\n"
"                if (r1 < n_tok && c0 + 1 < out_rows) {\n"
"                    u32 prev = *reinterpret_cast<const u32 *>(&out_b_ptr[r1 * out_rows + c0]);\n"
"                    float y0 = d_bf16_to_f32((u16)(prev & 0xffffu)) + total[mi][ni][2];\n"
"                    float y1 = d_bf16_to_f32((u16)(prev >> 16))      + total[mi][ni][3];\n"
"                    *reinterpret_cast<u32 *>(&out_b_ptr[r1 * out_rows + c0]) =\n"
"                        (u32)d_f32_to_bf16(y0) | ((u32)d_f32_to_bf16(y1) << 16);\n"
"                }\n"
"            }\n"
"        }\n"
"    } else {\n"
"        #pragma unroll\n"
"        for (int mi = 0; mi < 2; mi++) {\n"
"            i64 r0 = m0 + warp_m + mi * 16 + gid;\n"
"            i64 r1 = r0 + 8;\n"
"            #pragma unroll\n"
"            for (int ni = 0; ni < 8; ni++) {\n"
"                i64 c0 = local_n0 + warp_n + ni * 8 + tig * 2;\n"
"                if (r0 < n_tok && c0 + 1 < out_rows) {\n"
"                    u32 p0 = (u32)d_f32_to_bf16(total[mi][ni][0]) | ((u32)d_f32_to_bf16(total[mi][ni][1]) << 16);\n"
"                    *reinterpret_cast<u32 *>(&out_b_ptr[r0 * out_rows + c0]) = p0;\n"
"                }\n"
"                if (r1 < n_tok && c0 + 1 < out_rows) {\n"
"                    u32 p1 = (u32)d_f32_to_bf16(total[mi][ni][2]) | ((u32)d_f32_to_bf16(total[mi][ni][3]) << 16);\n"
"                    *reinterpret_cast<u32 *>(&out_b_ptr[r1 * out_rows + c0]) = p1;\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Single-pass BF16 Q/K RMSNorm + NeoX half-rotated RoPE (1 warp per token-head, register-resident for hd=128) */\n"
"extern \"C\" __global__ void emb_qk_norm_rope(\n"
"    i64 n_tok_heads, i64 n_heads, i64 hd, i64 has_norm, float eps,\n"
"    V_u16 qk, V_f32 norm_w, V_i32 pos_arr, V_f32 rope_cos, V_f32 rope_sin\n"
") {\n"
"    i64 w_idx = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    if (w_idx >= n_tok_heads) return;\n"
"    i64 t = w_idx / n_heads;\n"
"    u16 *vec = qk.data + w_idx * hd;\n"
"    int pos = pos_arr.data[t];\n"
"    if (pos > 8191) pos = 8191;\n"
"    if (hd == 128) {\n"
"        float v0 = d_bf16_to_f32(vec[lane]),      v1 = d_bf16_to_f32(vec[lane + 32]);\n"
"        float v2 = d_bf16_to_f32(vec[lane + 64]), v3 = d_bf16_to_f32(vec[lane + 96]);\n"
"        if (has_norm) {\n"
"            float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;\n"
"            for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);\n"
"            float inv = rsqrtf(ss * 0.0078125f + eps);\n"
"            v0 = v0 * inv * norm_w.data[lane];      v1 = v1 * inv * norm_w.data[lane + 32];\n"
"            v2 = v2 * inv * norm_w.data[lane + 64]; v3 = v3 * inv * norm_w.data[lane + 96];\n"
"        }\n"
"        const float *cs = rope_cos.data + (i64)pos * 64;\n"
"        const float *sn = rope_sin.data + (i64)pos * 64;\n"
"        float c0 = cs[lane], s0 = sn[lane], c1 = cs[lane + 32], s1 = sn[lane + 32];\n"
"        vec[lane]      = d_f32_to_bf16(v0 * c0 - v2 * s0);\n"
"        vec[lane + 64] = d_f32_to_bf16(v2 * c0 + v0 * s0);\n"
"        vec[lane + 32] = d_f32_to_bf16(v1 * c1 - v3 * s1);\n"
"        vec[lane + 96] = d_f32_to_bf16(v3 * c1 + v1 * s1);\n"
"        return;\n"
"    }\n"
"    if (has_norm) {\n"
"        float ss = 0.0f;\n"
"        for (int i = lane; i < (int)hd; i += 32) { float v = d_bf16_to_f32(vec[i]); ss += v * v; }\n"
"        for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);\n"
"        float inv = rsqrtf(ss / (float)hd + eps);\n"
"        for (int i = lane; i < (int)hd; i += 32) vec[i] = d_f32_to_bf16(d_bf16_to_f32(vec[i]) * inv * norm_w.data[i]);\n"
"    }\n"
"    int half = (int)(hd >> 1);\n"
"    const float *cs = rope_cos.data + (i64)pos * half;\n"
"    const float *sn = rope_sin.data + (i64)pos * half;\n"
"    for (int j = lane; j < half; j += 32) {\n"
"        float x0 = d_bf16_to_f32(vec[j]), x1 = d_bf16_to_f32(vec[j + half]);\n"
"        float c = cs[j], s = sn[j];\n"
"        vec[j]        = d_f32_to_bf16(x0 * c - x1 * s);\n"
"        vec[j + half] = d_f32_to_bf16(x1 * c + x0 * s);\n"
"    }\n"
"}\n"
"\n"
"/* Fused 128x128 FP8 E4M3 Gate+Up Tensor Core GEMM + SwiGLU + Per-128 Dynamic FP8 Quantization\n"
"   Halves weight DRAM bandwidth (2x larger M-tile = 128), loads x_fp8 ONCE, and emits FP8 directly! */\n"
"extern \"C\" __global__ __launch_bounds__(256, 1) void emb_fp8_gate_up_swiglu(\n"
"    i64 n_tiles, i64 rows, i64 cols, i64 n_tok,\n"
"    V_u32 wg_fp8, V_f32 wg_scales, V_u32 wu_fp8, V_f32 wu_scales,\n"
"    V_u32 x_fp8, V_f32 x_scales, V_u32 out_fp8, V_f32 out_scales\n"
") {\n"
"    i64 tile_idx = blockIdx.x;\n"
"    if (tile_idx >= n_tiles) return;\n"
"    i64 n_blocks = rows >> 7;\n"
"    i64 m0 = (tile_idx / n_blocks) * 128;\n"
"    i64 n0 = (tile_idx % n_blocks) * 128;\n"
"    int tid = threadIdx.x;\n"
"    int warp_id = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    int warp_m = (warp_id >> 1) * 32; /* 4 warp rows x 32 = 128 */\n"
"    int warp_n = (warp_id & 1) * 64;  /* 2 warp cols x 64 = 128 */\n"
"    int gid = lane >> 2;\n"
"    int tig = lane & 3;\n"
"\n"
"    __shared__ u32 sm_ab[256][36]; /* [0..127]=A, [128..255]=B (36 KiB; reused as float[64][128] in epilogue) */\n"
"    __shared__ float sm_as[128];\n"
"    __shared__ float sm_bs[128];\n"
"\n"
"    float tot_g[2][8][4], tot_u[2][8][4];\n"
"    #pragma unroll\n"
"    for (int mi = 0; mi < 2; mi++)\n"
"        #pragma unroll\n"
"        for (int ni = 0; ni < 8; ni++)\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 4; k++) { tot_g[mi][ni][k] = 0.0f; tot_u[mi][ni][k] = 0.0f; }\n"
"\n"
"    int k_groups = (int)(cols >> 7);\n"
"    int qwords = (int)(cols >> 2);\n"
"\n"
"    for (int g = 0; g < k_groups; g++) {\n"
"        uint4 va_r[4], vb_r[4];\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 4; u++) {\n"
"            int idx = tid + u * 256;\n"
"            int r = idx >> 3, c4 = (idx & 7) << 2;\n"
"            i64 gm = m0 + r, gn = n0 + r;\n"
"            va_r[u] = (gm < n_tok) ? *reinterpret_cast<const uint4 *>(x_fp8.data + gm * qwords + g * 32 + c4)\n"
"                                   : make_uint4(0u, 0u, 0u, 0u);\n"
"            vb_r[u] = (gn < rows)  ? *reinterpret_cast<const uint4 *>(wg_fp8.data + gn * qwords + g * 32 + c4)\n"
"                                   : make_uint4(0u, 0u, 0u, 0u);\n"
"        }\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 4; u++) {\n"
"            int idx = tid + u * 256;\n"
"            int r = idx >> 3, c4 = (idx & 7) << 2;\n"
"            *reinterpret_cast<uint4 *>(&sm_ab[r][c4]) = va_r[u];\n"
"            *reinterpret_cast<uint4 *>(&sm_ab[128 + r][c4]) = vb_r[u];\n"
"        }\n"
"        if (tid < 128) {\n"
"            i64 gm = m0 + tid, gn = n0 + tid;\n"
"            sm_as[tid] = (gm < n_tok) ? x_scales.data[gm * k_groups + g] : 0.0f;\n"
"            sm_bs[tid] = (gn < rows)  ? wg_scales.data[gn * k_groups + g] : 0.0f;\n"
"        }\n"
"        __syncthreads();\n"
"\n"
"        float sa00 = sm_as[warp_m + gid],      sa01 = sm_as[warp_m + gid + 8];\n"
"        float sa10 = sm_as[warp_m + 16 + gid], sa11 = sm_as[warp_m + 24 + gid];\n"
"#if __CUDA_ARCH__ >= 890\n"
"        #pragma unroll\n"
"        for (int np = 0; np < 4; np++) {\n"
"            float sub[2][2][4];\n"
"            #pragma unroll\n"
"            for (int mi = 0; mi < 2; mi++)\n"
"                #pragma unroll\n"
"                for (int pi = 0; pi < 2; pi++) {\n"
"                    sub[mi][pi][0] = 0.0f; sub[mi][pi][1] = 0.0f; sub[mi][pi][2] = 0.0f; sub[mi][pi][3] = 0.0f;\n"
"                }\n"
"            #pragma unroll\n"
"            for (int ks = 0; ks < 4; ks++) {\n"
"                int c_off = ks * 8;\n"
"                u32 a00 = sm_ab[warp_m + gid][c_off + tig],      a01 = sm_ab[warp_m + gid + 8][c_off + tig];\n"
"                u32 a02 = sm_ab[warp_m + gid][c_off + 4 + tig],  a03 = sm_ab[warp_m + gid + 8][c_off + 4 + tig];\n"
"                u32 a10 = sm_ab[warp_m + 16 + gid][c_off + tig],     a11 = sm_ab[warp_m + 24 + gid][c_off + tig];\n"
"                u32 a12 = sm_ab[warp_m + 16 + gid][c_off + 4 + tig], a13 = sm_ab[warp_m + 24 + gid][c_off + 4 + tig];\n"
"                #pragma unroll\n"
"                for (int pi = 0; pi < 2; pi++) {\n"
"                    int nb = 128 + warp_n + (np * 2 + pi) * 8 + gid;\n"
"                    u32 b0 = sm_ab[nb][c_off + tig], b1 = sm_ab[nb][c_off + 4 + tig];\n"
"                    asm volatile(\n"
"                        \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 \"\n"
"                        \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\"\n"
"                        : \"+f\"(sub[0][pi][0]), \"+f\"(sub[0][pi][1]), \"+f\"(sub[0][pi][2]), \"+f\"(sub[0][pi][3])\n"
"                        : \"r\"(a00), \"r\"(a01), \"r\"(a02), \"r\"(a03), \"r\"(b0), \"r\"(b1)\n"
"                    );\n"
"                    asm volatile(\n"
"                        \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 \"\n"
"                        \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\"\n"
"                        : \"+f\"(sub[1][pi][0]), \"+f\"(sub[1][pi][1]), \"+f\"(sub[1][pi][2]), \"+f\"(sub[1][pi][3])\n"
"                        : \"r\"(a10), \"r\"(a11), \"r\"(a12), \"r\"(a13), \"r\"(b0), \"r\"(b1)\n"
"                    );\n"
"                }\n"
"            }\n"
"            #pragma unroll\n"
"            for (int pi = 0; pi < 2; pi++) {\n"
"                int ni = np * 2 + pi;\n"
"                int nc0 = warp_n + ni * 8 + tig * 2;\n"
"                float sb0 = sm_bs[nc0], sb1 = sm_bs[nc0 + 1];\n"
"                tot_g[0][ni][0] += sub[0][pi][0] * (sa00 * sb0); tot_g[0][ni][1] += sub[0][pi][1] * (sa00 * sb1);\n"
"                tot_g[0][ni][2] += sub[0][pi][2] * (sa01 * sb0); tot_g[0][ni][3] += sub[0][pi][3] * (sa01 * sb1);\n"
"                tot_g[1][ni][0] += sub[1][pi][0] * (sa10 * sb0); tot_g[1][ni][1] += sub[1][pi][1] * (sa10 * sb1);\n"
"                tot_g[1][ni][2] += sub[1][pi][2] * (sa11 * sb0); tot_g[1][ni][3] += sub[1][pi][3] * (sa11 * sb1);\n"
"            }\n"
"        }\n"
"#else\n"
"        for (int mi = 0; mi < 2; mi++) {\n"
"            int rm0 = warp_m + mi * 16 + gid, rm1 = rm0 + 8;\n"
"            float sa0 = sm_as[rm0], sa1 = sm_as[rm1];\n"
"            for (int ni = 0; ni < 8; ni++) {\n"
"                int nc0 = warp_n + ni * 8 + tig * 2;\n"
"                float g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;\n"
"                for (int c = 0; c < 32; c++) {\n"
"                    u32 aw0 = sm_ab[rm0][c], aw1 = sm_ab[rm1][c];\n"
"                    u32 gw0 = sm_ab[128 + nc0][c], gw1 = sm_ab[128 + nc0 + 1][c];\n"
"                    for (int b = 0; b < 32; b += 8) {\n"
"                        float x0 = d_e4m3_to_f32(aw0 >> b), x1 = d_e4m3_to_f32(aw1 >> b);\n"
"                        float wg0 = d_e4m3_to_f32(gw0 >> b), wg1 = d_e4m3_to_f32(gw1 >> b);\n"
"                        g00 += x0 * wg0; g01 += x0 * wg1; g10 += x1 * wg0; g11 += x1 * wg1;\n"
"                    }\n"
"                }\n"
"                tot_g[mi][ni][0] += g00 * (sa0 * sm_bs[nc0]); tot_g[mi][ni][1] += g01 * (sa0 * sm_bs[nc0 + 1]);\n"
"                tot_g[mi][ni][2] += g10 * (sa1 * sm_bs[nc0]); tot_g[mi][ni][3] += g11 * (sa1 * sm_bs[nc0 + 1]);\n"
"            }\n"
"        }\n"
"#endif\n"
"        __syncthreads();\n"
"\n"
"        /* Stage 2: load wu_fp8 into sm_ab[128..255] while keeping sm_ab[0..127] (x_fp8) resident! */\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 4; u++) {\n"
"            int idx = tid + u * 256;\n"
"            int r = idx >> 3, c4 = (idx & 7) << 2;\n"
"            i64 gn = n0 + r;\n"
"            vb_r[u] = (gn < rows) ? *reinterpret_cast<const uint4 *>(wu_fp8.data + gn * qwords + g * 32 + c4)\n"
"                                  : make_uint4(0u, 0u, 0u, 0u);\n"
"        }\n"
"        #pragma unroll\n"
"        for (int u = 0; u < 4; u++) {\n"
"            int idx = tid + u * 256;\n"
"            *reinterpret_cast<uint4 *>(&sm_ab[128 + (idx >> 3)][(idx & 7) << 2]) = vb_r[u];\n"
"        }\n"
"        if (tid < 128) {\n"
"            i64 gn = n0 + tid;\n"
"            sm_bs[tid] = (gn < rows) ? wu_scales.data[gn * k_groups + g] : 0.0f;\n"
"        }\n"
"        __syncthreads();\n"
"\n"
"#if __CUDA_ARCH__ >= 890\n"
"        #pragma unroll\n"
"        for (int np = 0; np < 4; np++) {\n"
"            float sub[2][2][4];\n"
"            #pragma unroll\n"
"            for (int mi = 0; mi < 2; mi++)\n"
"                #pragma unroll\n"
"                for (int pi = 0; pi < 2; pi++) {\n"
"                    sub[mi][pi][0] = 0.0f; sub[mi][pi][1] = 0.0f; sub[mi][pi][2] = 0.0f; sub[mi][pi][3] = 0.0f;\n"
"                }\n"
"            #pragma unroll\n"
"            for (int ks = 0; ks < 4; ks++) {\n"
"                int c_off = ks * 8;\n"
"                u32 a00 = sm_ab[warp_m + gid][c_off + tig],      a01 = sm_ab[warp_m + gid + 8][c_off + tig];\n"
"                u32 a02 = sm_ab[warp_m + gid][c_off + 4 + tig],  a03 = sm_ab[warp_m + gid + 8][c_off + 4 + tig];\n"
"                u32 a10 = sm_ab[warp_m + 16 + gid][c_off + tig],     a11 = sm_ab[warp_m + 24 + gid][c_off + tig];\n"
"                u32 a12 = sm_ab[warp_m + 16 + gid][c_off + 4 + tig], a13 = sm_ab[warp_m + 24 + gid][c_off + 4 + tig];\n"
"                #pragma unroll\n"
"                for (int pi = 0; pi < 2; pi++) {\n"
"                    int nb = 128 + warp_n + (np * 2 + pi) * 8 + gid;\n"
"                    u32 b0 = sm_ab[nb][c_off + tig], b1 = sm_ab[nb][c_off + 4 + tig];\n"
"                    asm volatile(\n"
"                        \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 \"\n"
"                        \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\"\n"
"                        : \"+f\"(sub[0][pi][0]), \"+f\"(sub[0][pi][1]), \"+f\"(sub[0][pi][2]), \"+f\"(sub[0][pi][3])\n"
"                        : \"r\"(a00), \"r\"(a01), \"r\"(a02), \"r\"(a03), \"r\"(b0), \"r\"(b1)\n"
"                    );\n"
"                    asm volatile(\n"
"                        \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 \"\n"
"                        \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\"\n"
"                        : \"+f\"(sub[1][pi][0]), \"+f\"(sub[1][pi][1]), \"+f\"(sub[1][pi][2]), \"+f\"(sub[1][pi][3])\n"
"                        : \"r\"(a10), \"r\"(a11), \"r\"(a12), \"r\"(a13), \"r\"(b0), \"r\"(b1)\n"
"                    );\n"
"                }\n"
"            }\n"
"            #pragma unroll\n"
"            for (int pi = 0; pi < 2; pi++) {\n"
"                int ni = np * 2 + pi;\n"
"                int nc0 = warp_n + ni * 8 + tig * 2;\n"
"                float sb0 = sm_bs[nc0], sb1 = sm_bs[nc0 + 1];\n"
"                tot_u[0][ni][0] += sub[0][pi][0] * (sa00 * sb0); tot_u[0][ni][1] += sub[0][pi][1] * (sa00 * sb1);\n"
"                tot_u[0][ni][2] += sub[0][pi][2] * (sa01 * sb0); tot_u[0][ni][3] += sub[0][pi][3] * (sa01 * sb1);\n"
"                tot_u[1][ni][0] += sub[1][pi][0] * (sa10 * sb0); tot_u[1][ni][1] += sub[1][pi][1] * (sa10 * sb1);\n"
"                tot_u[1][ni][2] += sub[1][pi][2] * (sa11 * sb0); tot_u[1][ni][3] += sub[1][pi][3] * (sa11 * sb1);\n"
"            }\n"
"        }\n"
"#else\n"
"        for (int mi = 0; mi < 2; mi++) {\n"
"            int rm0 = warp_m + mi * 16 + gid, rm1 = rm0 + 8;\n"
"            float sa0 = sm_as[rm0], sa1 = sm_as[rm1];\n"
"            for (int ni = 0; ni < 8; ni++) {\n"
"                int nc0 = warp_n + ni * 8 + tig * 2;\n"
"                float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;\n"
"                for (int c = 0; c < 32; c++) {\n"
"                    u32 aw0 = sm_ab[rm0][c], aw1 = sm_ab[rm1][c];\n"
"                    u32 uw0 = sm_ab[128 + nc0][c], uw1 = sm_ab[128 + nc0 + 1][c];\n"
"                    for (int b = 0; b < 32; b += 8) {\n"
"                        float x0 = d_e4m3_to_f32(aw0 >> b), x1 = d_e4m3_to_f32(aw1 >> b);\n"
"                        float wu0 = d_e4m3_to_f32(uw0 >> b), wu1 = d_e4m3_to_f32(uw1 >> b);\n"
"                        u00 += x0 * wu0; u01 += x0 * wu1; u10 += x1 * wu0; u11 += x1 * wu1;\n"
"                    }\n"
"                }\n"
"                tot_u[mi][ni][0] += u00 * (sa0 * sm_bs[nc0]); tot_u[mi][ni][1] += u01 * (sa0 * sm_bs[nc0 + 1]);\n"
"                tot_u[mi][ni][2] += u10 * (sa1 * sm_bs[nc0]); tot_u[mi][ni][3] += u11 * (sa1 * sm_bs[nc0 + 1]);\n"
"            }\n"
"        }\n"
"#endif\n"
"        __syncthreads();\n"
"    }\n"
"\n"
"    float (*sm_out)[128] = reinterpret_cast<float (*)[128]>(&sm_ab[0][0]);\n"
"    i64 groups_per_tok = rows >> 7;\n"
"    i64 g_col = n0 >> 7;\n"
"    for (int half_m = 0; half_m < 2; half_m++) {\n"
"        if ((warp_id >> 1) >= half_m * 2 && (warp_id >> 1) < half_m * 2 + 2) {\n"
"            int base_r = warp_m - half_m * 64;\n"
"            #pragma unroll\n"
"            for (int mi = 0; mi < 2; mi++) {\n"
"                int lr0 = base_r + mi * 16 + gid, lr1 = lr0 + 8;\n"
"                #pragma unroll\n"
"                for (int ni = 0; ni < 8; ni++) {\n"
"                    int lc0 = warp_n + ni * 8 + tig * 2;\n"
"                    float g0 = tot_g[mi][ni][0], g1 = tot_g[mi][ni][1], g2 = tot_g[mi][ni][2], g3 = tot_g[mi][ni][3];\n"
"                    sm_out[lr0][lc0 + 0] = (g0 / (1.0f + __expf(-g0))) * tot_u[mi][ni][0];\n"
"                    sm_out[lr0][lc0 + 1] = (g1 / (1.0f + __expf(-g1))) * tot_u[mi][ni][1];\n"
"                    sm_out[lr1][lc0 + 0] = (g2 / (1.0f + __expf(-g2))) * tot_u[mi][ni][2];\n"
"                    sm_out[lr1][lc0 + 1] = (g3 / (1.0f + __expf(-g3))) * tot_u[mi][ni][3];\n"
"                }\n"
"            }\n"
"        }\n"
"        __syncthreads();\n"
"        for (int r = warp_id; r < 64; r += 8) {\n"
"            i64 gm = m0 + half_m * 64 + r;\n"
"            if (gm < n_tok) {\n"
"                int c = lane * 4;\n"
"                float v0 = sm_out[r][c + 0], v1 = sm_out[r][c + 1], v2 = sm_out[r][c + 2], v3 = sm_out[r][c + 3];\n"
"                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));\n"
"                for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));\n"
"                float sc = amax / 448.0f;\n"
"                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
"                i64 g_idx = gm * groups_per_tok + g_col;\n"
"                if (lane == 0) out_scales.data[g_idx] = sc;\n"
"                out_fp8.data[g_idx * 32 + lane] =\n"
"                    d_f32_to_e4m3(v0 * inv) | (d_f32_to_e4m3(v1 * inv) << 8) |\n"
"                    (d_f32_to_e4m3(v2 * inv) << 16) | (d_f32_to_e4m3(v3 * inv) << 24);\n"
"            }\n"
"        }\n"
"        if (half_m == 0) __syncthreads();\n"
"    }\n"
"}\n"
"\n"
"/* FlashAttention-2 BF16 Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) Ragged GQA +\n"
"   Fused Per-128 FP8 E4M3 Output Quantization: 128 threads (4 warps) = 64 query rows sharing 1 KV head! */\n"
"extern \"C\" __global__ __launch_bounds__(128, 2) void emb_ragged_gqa(\n"
"    i64 n_ctas, i64 total_tok, i64 n_seqs, i64 n_heads, i64 n_kv, i64 hd, i64 is_causal,\n"
"    V_i32 seq_offs, V_u16 q_buf, V_u16 k_buf, V_u16 v_buf, V_u32 out_fp8, V_f32 out_scales\n"
") {\n"
"    i64 cta = blockIdx.x;\n"
"    if (cta >= n_ctas) return;\n"
"    int gqa = (int)(n_heads / n_kv);\n"
"    int tid = threadIdx.x;\n"
"    int warp_id = tid >> 5;\n"
"    int lane = tid & 31;\n"
"    i64 q_dim = n_heads * hd;\n"
"    i64 kv_dim = n_kv * hd;\n"
"    float scale = rsqrtf((float)hd);\n"
"\n"
"#if __CUDA_ARCH__ >= 800\n"
"    if (hd == 128 && (64 % gqa) == 0) {\n"
"        int t_step = 64 / gqa;\n"
"        i64 tb = cta / n_kv;\n"
"        int kvh = (int)(cta % n_kv);\n"
"        int t_tile0 = (int)(tb * t_step);\n"
"        int t_last_cta = t_tile0 + t_step - 1;\n"
"        if (t_last_cta >= (int)total_tok) t_last_cta = (int)total_tok - 1;\n"
"\n"
"        int lo0 = 0, hi0 = (int)n_seqs - 1;\n"
"        while (lo0 < hi0) {\n"
"            int mid = (lo0 + hi0 + 1) >> 1;\n"
"            if (seq_offs.data[mid] <= t_tile0) lo0 = mid;\n"
"            else hi0 = mid - 1;\n"
"        }\n"
"        int lo1 = lo0, hi1 = (int)n_seqs - 1;\n"
"        while (lo1 < hi1) {\n"
"            int mid = (lo1 + hi1 + 1) >> 1;\n"
"            if (seq_offs.data[mid] <= t_last_cta) lo1 = mid;\n"
"            else hi1 = mid - 1;\n"
"        }\n"
"        int cta_j_beg = seq_offs.data[lo0];\n"
"        int cta_j_end = is_causal ? (t_last_cta + 1) : seq_offs.data[lo1 + 1];\n"
"\n"
"        int gid = lane >> 2;\n"
"        int tig = lane & 3;\n"
"        int row0 = warp_id * 16 + gid;\n"
"        int row1 = row0 + 8;\n"
"        int t0 = t_tile0 + (row0 / gqa), h0 = kvh * gqa + (row0 % gqa);\n"
"        int t1 = t_tile0 + (row1 / gqa), h1 = kvh * gqa + (row1 % gqa);\n"
"        int valid0 = (t0 < (int)total_tok), valid1 = (t1 < (int)total_tok);\n"
"        int beg0 = 1, end0 = 0, beg1 = 1, end1 = 0;\n"
"\n"
"        u32 q_frag[8][4];\n"
"        const u32 *qp0 = valid0 ? reinterpret_cast<const u32 *>(q_buf.data + (i64)t0 * q_dim + (i64)h0 * 128) : NULL;\n"
"        const u32 *qp1 = valid1 ? reinterpret_cast<const u32 *>(q_buf.data + (i64)t1 * q_dim + (i64)h1 * 128) : NULL;\n"
"        if (valid0) {\n"
"            int s = lo0;\n"
"            while (s < lo1 && seq_offs.data[s + 1] <= t0) s++;\n"
"            beg0 = seq_offs.data[s];\n"
"            end0 = is_causal ? (t0 + 1) : seq_offs.data[s + 1];\n"
"        }\n"
"        if (valid1) {\n"
"            int s = lo0;\n"
"            while (s < lo1 && seq_offs.data[s + 1] <= t1) s++;\n"
"            beg1 = seq_offs.data[s];\n"
"            end1 = is_causal ? (t1 + 1) : seq_offs.data[s + 1];\n"
"        }\n"
"        #pragma unroll\n"
"        for (int ks = 0; ks < 8; ks++) {\n"
"            q_frag[ks][0] = valid0 ? qp0[ks * 8 + tig]     : 0u;\n"
"            q_frag[ks][1] = valid1 ? qp1[ks * 8 + tig]     : 0u;\n"
"            q_frag[ks][2] = valid0 ? qp0[ks * 8 + 4 + tig] : 0u;\n"
"            q_frag[ks][3] = valid1 ? qp1[ks * 8 + 4 + tig] : 0u;\n"
"        }\n"
"\n"
"        float o_acc[16][4];\n"
"        #pragma unroll\n"
"        for (int di = 0; di < 16; di++) {\n"
"            o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;\n"
"        }\n"
"        float m_prev0 = -1e30f, l_prev0 = 0.0f;\n"
"        float m_prev1 = -1e30f, l_prev1 = 0.0f;\n"
"\n"
"        __shared__ u32 sm_k[32][68];\n"
"        __shared__ u16 sm_vt[128][36];\n"
"\n"
"        for (int jb = cta_j_beg; jb < cta_j_end; jb += 32) {\n"
"            int tile_n = cta_j_end - jb;\n"
"            if (tile_n > 32) tile_n = 32;\n"
"            #pragma unroll\n"
"            for (int u = 0; u < 4; u++) {\n"
"                int idx = tid + u * 128;\n"
"                int r = idx >> 4;\n"
"                int c16 = idx & 15;\n"
"                uint4 kw = make_uint4(0u, 0u, 0u, 0u);\n"
"                uint4 vw = make_uint4(0u, 0u, 0u, 0u);\n"
"                if (r < tile_n) {\n"
"                    i64 kj = (i64)(jb + r) * kv_dim + (i64)kvh * 128 + c16 * 8;\n"
"                    kw = *reinterpret_cast<const uint4 *>(k_buf.data + kj);\n"
"                    vw = *reinterpret_cast<const uint4 *>(v_buf.data + kj);\n"
"                }\n"
"                *reinterpret_cast<uint4 *>(&sm_k[r][c16 * 4]) = kw;\n"
"                int d8 = c16 * 8;\n"
"                sm_vt[d8 + 0][r] = (u16)(vw.x & 0xffffu); sm_vt[d8 + 1][r] = (u16)(vw.x >> 16);\n"
"                sm_vt[d8 + 2][r] = (u16)(vw.y & 0xffffu); sm_vt[d8 + 3][r] = (u16)(vw.y >> 16);\n"
"                sm_vt[d8 + 4][r] = (u16)(vw.z & 0xffffu); sm_vt[d8 + 5][r] = (u16)(vw.z >> 16);\n"
"                sm_vt[d8 + 6][r] = (u16)(vw.w & 0xffffu); sm_vt[d8 + 7][r] = (u16)(vw.w >> 16);\n"
"            }\n"
"            __syncthreads();\n"
"\n"
"            int active0 = valid0 && (beg0 < jb + tile_n) && (end0 > jb);\n"
"            int active1 = valid1 && (beg1 < jb + tile_n) && (end1 > jb);\n"
"            if (__any_sync(0xffffffffu, active0 || active1)) {\n"
"                float s_acc[4][4];\n"
"                #pragma unroll\n"
"                for (int ni = 0; ni < 4; ni++) {\n"
"                    s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n"
"                }\n"
"                #pragma unroll\n"
"                for (int ks = 0; ks < 8; ks++) {\n"
"                    #pragma unroll\n"
"                    for (int ni = 0; ni < 4; ni++) {\n"
"                        int kr = ni * 8 + gid;\n"
"                        u32 b0 = sm_k[kr][ks * 8 + tig];\n"
"                        u32 b1 = sm_k[kr][ks * 8 + 4 + tig];\n"
"                        asm volatile(\n"
"                            \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n"
"                            \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\"\n"
"                            : \"+f\"(s_acc[ni][0]), \"+f\"(s_acc[ni][1]), \"+f\"(s_acc[ni][2]), \"+f\"(s_acc[ni][3])\n"
"                            : \"r\"(q_frag[ks][0]), \"r\"(q_frag[ks][1]), \"r\"(q_frag[ks][2]), \"r\"(q_frag[ks][3]),\n"
"                              \"r\"(b0), \"r\"(b1)\n"
"                        );\n"
"                    }\n"
"                }\n"
"                float rmax0 = -1e30f, rmax1 = -1e30f;\n"
"                #pragma unroll\n"
"                for (int ni = 0; ni < 4; ni++) {\n"
"                    int kc0 = jb + ni * 8 + tig * 2;\n"
"                    int kc1 = kc0 + 1;\n"
"                    s_acc[ni][0] = (active0 && kc0 < jb + tile_n && kc0 >= beg0 && kc0 < end0) ? (s_acc[ni][0] * scale) : -1e30f;\n"
"                    s_acc[ni][1] = (active0 && kc1 < jb + tile_n && kc1 >= beg0 && kc1 < end0) ? (s_acc[ni][1] * scale) : -1e30f;\n"
"                    s_acc[ni][2] = (active1 && kc0 < jb + tile_n && kc0 >= beg1 && kc0 < end1) ? (s_acc[ni][2] * scale) : -1e30f;\n"
"                    s_acc[ni][3] = (active1 && kc1 < jb + tile_n && kc1 >= beg1 && kc1 < end1) ? (s_acc[ni][3] * scale) : -1e30f;\n"
"                    rmax0 = fmaxf(rmax0, fmaxf(s_acc[ni][0], s_acc[ni][1]));\n"
"                    rmax1 = fmaxf(rmax1, fmaxf(s_acc[ni][2], s_acc[ni][3]));\n"
"                }\n"
"                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));\n"
"                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));\n"
"                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));\n"
"                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));\n"
"\n"
"                float alpha0 = 1.0f, alpha1 = 1.0f;\n"
"                if (rmax0 > -1e29f) { float mn = fmaxf(m_prev0, rmax0); alpha0 = __expf(m_prev0 - mn); m_prev0 = mn; }\n"
"                if (rmax1 > -1e29f) { float mn = fmaxf(m_prev1, rmax1); alpha1 = __expf(m_prev1 - mn); m_prev1 = mn; }\n"
"\n"
"                float psum0 = 0.0f, psum1 = 0.0f;\n"
"                #pragma unroll\n"
"                for (int ni = 0; ni < 4; ni++) {\n"
"                    s_acc[ni][0] = (s_acc[ni][0] > -1e29f) ? __expf(s_acc[ni][0] - m_prev0) : 0.0f;\n"
"                    s_acc[ni][1] = (s_acc[ni][1] > -1e29f) ? __expf(s_acc[ni][1] - m_prev0) : 0.0f;\n"
"                    s_acc[ni][2] = (s_acc[ni][2] > -1e29f) ? __expf(s_acc[ni][2] - m_prev1) : 0.0f;\n"
"                    s_acc[ni][3] = (s_acc[ni][3] > -1e29f) ? __expf(s_acc[ni][3] - m_prev1) : 0.0f;\n"
"                    psum0 += s_acc[ni][0] + s_acc[ni][1];\n"
"                    psum1 += s_acc[ni][2] + s_acc[ni][3];\n"
"                }\n"
"                psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);\n"
"                psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);\n"
"                psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);\n"
"                psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);\n"
"                l_prev0 = l_prev0 * alpha0 + psum0;\n"
"                l_prev1 = l_prev1 * alpha1 + psum1;\n"
"\n"
"                #pragma unroll\n"
"                for (int di = 0; di < 16; di++) {\n"
"                    o_acc[di][0] *= alpha0; o_acc[di][1] *= alpha0;\n"
"                    o_acc[di][2] *= alpha1; o_acc[di][3] *= alpha1;\n"
"                }\n"
"                u32 p_frag[2][4];\n"
"                p_frag[0][0] = (u32)d_f32_to_bf16(s_acc[0][0]) | ((u32)d_f32_to_bf16(s_acc[0][1]) << 16);\n"
"                p_frag[0][1] = (u32)d_f32_to_bf16(s_acc[0][2]) | ((u32)d_f32_to_bf16(s_acc[0][3]) << 16);\n"
"                p_frag[0][2] = (u32)d_f32_to_bf16(s_acc[1][0]) | ((u32)d_f32_to_bf16(s_acc[1][1]) << 16);\n"
"                p_frag[0][3] = (u32)d_f32_to_bf16(s_acc[1][2]) | ((u32)d_f32_to_bf16(s_acc[1][3]) << 16);\n"
"                p_frag[1][0] = (u32)d_f32_to_bf16(s_acc[2][0]) | ((u32)d_f32_to_bf16(s_acc[2][1]) << 16);\n"
"                p_frag[1][1] = (u32)d_f32_to_bf16(s_acc[2][2]) | ((u32)d_f32_to_bf16(s_acc[2][3]) << 16);\n"
"                p_frag[1][2] = (u32)d_f32_to_bf16(s_acc[3][0]) | ((u32)d_f32_to_bf16(s_acc[3][1]) << 16);\n"
"                p_frag[1][3] = (u32)d_f32_to_bf16(s_acc[3][2]) | ((u32)d_f32_to_bf16(s_acc[3][3]) << 16);\n"
"\n"
"                #pragma unroll\n"
"                for (int kp = 0; kp < 2; kp++) {\n"
"                    int k_row0 = kp * 16 + tig * 2;\n"
"                    #pragma unroll\n"
"                    for (int di = 0; di < 16; di++) {\n"
"                        int d_col = di * 8 + gid;\n"
"                        u32 vb0 = *reinterpret_cast<const u32 *>(&sm_vt[d_col][k_row0]);\n"
"                        u32 vb1 = *reinterpret_cast<const u32 *>(&sm_vt[d_col][k_row0 + 8]);\n"
"                        asm volatile(\n"
"                            \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n"
"                            \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\"\n"
"                            : \"+f\"(o_acc[di][0]), \"+f\"(o_acc[di][1]), \"+f\"(o_acc[di][2]), \"+f\"(o_acc[di][3])\n"
"                            : \"r\"(p_frag[kp][0]), \"r\"(p_frag[kp][1]), \"r\"(p_frag[kp][2]), \"r\"(p_frag[kp][3]),\n"
"                              \"r\"(vb0), \"r\"(vb1)\n"
"                        );\n"
"                    }\n"
"                }\n"
"            }\n"
"            __syncthreads();\n"
"        }\n"
"\n"
"        float inv_l0 = (l_prev0 > 0.0f) ? (1.0f / l_prev0) : 0.0f;\n"
"        float inv_l1 = (l_prev1 > 0.0f) ? (1.0f / l_prev1) : 0.0f;\n"
"        float amax0 = 0.0f, amax1 = 0.0f;\n"
"        #pragma unroll\n"
"        for (int di = 0; di < 16; di++) {\n"
"            o_acc[di][0] *= inv_l0; o_acc[di][1] *= inv_l0;\n"
"            o_acc[di][2] *= inv_l1; o_acc[di][3] *= inv_l1;\n"
"            amax0 = fmaxf(amax0, fmaxf(fabsf(o_acc[di][0]), fabsf(o_acc[di][1])));\n"
"            amax1 = fmaxf(amax1, fmaxf(fabsf(o_acc[di][2]), fabsf(o_acc[di][3])));\n"
"        }\n"
"        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));\n"
"        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));\n"
"        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));\n"
"        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));\n"
"\n"
"        float sc0 = amax0 / 448.0f, inv_sc0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;\n"
"        float sc1 = amax1 / 448.0f, inv_sc1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;\n"
"        i64 g0 = (i64)t0 * n_heads + h0;\n"
"        i64 g1 = (i64)t1 * n_heads + h1;\n"
"        if (valid0 && tig == 0) out_scales.data[g0] = sc0;\n"
"        if (valid1 && tig == 0) out_scales.data[g1] = sc1;\n"
"        #pragma unroll\n"
"        for (int di = 0; di < 16; di++) {\n"
"            u32 pair0 = d_f32_to_e4m3(o_acc[di][0] * inv_sc0) | (d_f32_to_e4m3(o_acc[di][1] * inv_sc0) << 8);\n"
"            u32 mate0 = __shfl_down_sync(0xffffffffu, pair0, 1);\n"
"            if (valid0 && (tig & 1) == 0) out_fp8.data[g0 * 32 + di * 2 + (tig >> 1)] = pair0 | (mate0 << 16);\n"
"\n"
"            u32 pair1 = d_f32_to_e4m3(o_acc[di][2] * inv_sc1) | (d_f32_to_e4m3(o_acc[di][3] * inv_sc1) << 8);\n"
"            u32 mate1 = __shfl_down_sync(0xffffffffu, pair1, 1);\n"
"            if (valid1 && (tig & 1) == 0) out_fp8.data[g1 * 32 + di * 2 + (tig >> 1)] = pair1 | (mate1 << 16);\n"
"        }\n"
"        return;\n"
"    }\n"
"#endif\n"
"    /* Fallback for hd != 128 or sm < 80: 1 warp per (token, head) */\n"
"    i64 w_idx = cta * 4 + warp_id;\n"
"    if (w_idx >= total_tok * n_heads) return;\n"
"    int t = (int)(w_idx / n_heads);\n"
"    int h = (int)(w_idx % n_heads);\n"
"    int kvh = (h * (int)n_kv) / (int)n_heads;\n"
"    int lo = 0, hi = (int)n_seqs - 1;\n"
"    while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (seq_offs.data[mid] <= t) lo = mid; else hi = mid - 1; }\n"
"    int sb = seq_offs.data[lo], se = is_causal ? (t + 1) : seq_offs.data[lo + 1];\n"
"    int db = lane * 4;\n"
"    float q0 = (db < hd) ? d_bf16_to_f32(q_buf.data[(i64)t * q_dim + h * hd + db + 0]) * scale : 0.0f;\n"
"    float q1 = (db + 1 < hd) ? d_bf16_to_f32(q_buf.data[(i64)t * q_dim + h * hd + db + 1]) * scale : 0.0f;\n"
"    float q2 = (db + 2 < hd) ? d_bf16_to_f32(q_buf.data[(i64)t * q_dim + h * hd + db + 2]) * scale : 0.0f;\n"
"    float q3 = (db + 3 < hd) ? d_bf16_to_f32(q_buf.data[(i64)t * q_dim + h * hd + db + 3]) * scale : 0.0f;\n"
"    float mp = -1e30f, lp = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n"
"    for (int j = sb; j < se; j++) {\n"
"        const u16 *kp = k_buf.data + (i64)j * kv_dim + kvh * hd + db;\n"
"        float dot = ((db < hd) ? q0 * d_bf16_to_f32(kp[0]) : 0.0f) + ((db+1 < hd) ? q1 * d_bf16_to_f32(kp[1]) : 0.0f) +\n"
"                    ((db+2 < hd) ? q2 * d_bf16_to_f32(kp[2]) : 0.0f) + ((db+3 < hd) ? q3 * d_bf16_to_f32(kp[3]) : 0.0f);\n"
"        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);\n"
"        float mn = fmaxf(mp, dot), al = __expf(mp - mn), p = __expf(dot - mn);\n"
"        lp = lp * al + p; mp = mn;\n"
"        const u16 *vp = v_buf.data + (i64)j * kv_dim + kvh * hd + db;\n"
"        if (db < hd) o0 = o0 * al + p * d_bf16_to_f32(vp[0]);\n"
"        if (db+1 < hd) o1 = o1 * al + p * d_bf16_to_f32(vp[1]);\n"
"        if (db+2 < hd) o2 = o2 * al + p * d_bf16_to_f32(vp[2]);\n"
"        if (db+3 < hd) o3 = o3 * al + p * d_bf16_to_f32(vp[3]);\n"
"    }\n"
"    float inv_l = (lp > 0.0f) ? (1.0f / lp) : 0.0f;\n"
"    o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;\n"
"    int n_grp = (int)(hd >> 7);\n"
"    if (n_grp == 1) {\n"
"        float amax = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));\n"
"        for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));\n"
"        float sc = amax / 448.0f, inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
"        i64 gi = (i64)t * n_heads + h;\n"
"        if (lane == 0) out_scales.data[gi] = sc;\n"
"        out_fp8.data[gi * 32 + lane] = d_f32_to_e4m3(o0*inv) | (d_f32_to_e4m3(o1*inv)<<8) | (d_f32_to_e4m3(o2*inv)<<16) | (d_f32_to_e4m3(o3*inv)<<24);\n"
"    }\n"
"}\n"
"\n"
"/* Fused BF16 SwiGLU + per-128 dynamic FP8 E4M3 quantization: 1 block (256 threads = 8 warps) */\n"
"extern \"C\" __global__ void emb_swiglu_quant_fp8(\n"
"    i64 n_groups_total, i64 inter_dim, V_u16 gate, V_u16 up, V_u32 out_fp8, V_f32 out_scales\n"
") {\n"
"    int warp_id = threadIdx.x >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    i64 g_idx = (i64)blockIdx.x * 8 + warp_id;\n"
"    if (g_idx >= n_groups_total) return;\n"
"    i64 base = g_idx * 128 + lane * 4;\n"
"    uint2 gw = *reinterpret_cast<const uint2 *>(gate.data + base);\n"
"    uint2 uw = *reinterpret_cast<const uint2 *>(up.data + base);\n"
"    float g0 = d_bf16_to_f32((u16)(gw.x & 0xffffu)), g1 = d_bf16_to_f32((u16)(gw.x >> 16));\n"
"    float g2 = d_bf16_to_f32((u16)(gw.y & 0xffffu)), g3 = d_bf16_to_f32((u16)(gw.y >> 16));\n"
"    float u0 = d_bf16_to_f32((u16)(uw.x & 0xffffu)), u1 = d_bf16_to_f32((u16)(uw.x >> 16));\n"
"    float u2 = d_bf16_to_f32((u16)(uw.y & 0xffffu)), u3 = d_bf16_to_f32((u16)(uw.y >> 16));\n"
"    float v0 = (g0 / (1.0f + __expf(-g0))) * u0;\n"
"    float v1 = (g1 / (1.0f + __expf(-g1))) * u1;\n"
"    float v2 = (g2 / (1.0f + __expf(-g2))) * u2;\n"
"    float v3 = (g3 / (1.0f + __expf(-g3))) * u3;\n"
"    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));\n"
"    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));\n"
"    float sc = amax / 448.0f;\n"
"    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
"    if (lane == 0) out_scales.data[g_idx] = sc;\n"
"    out_fp8.data[g_idx * 32 + lane] =\n"
"        d_f32_to_e4m3(v0 * inv) | (d_f32_to_e4m3(v1 * inv) << 8) |\n"
"        (d_f32_to_e4m3(v2 * inv) << 16) | (d_f32_to_e4m3(v3 * inv) << 24);\n"
"}\n"
"\n"
"/* Compact only the n_seqs sequence-final tokens on the last transformer layer when pool_last==1 */\n"
"extern \"C\" __global__ void emb_compact_last_tok(\n"
"    i64 n_seqs, i64 dim, i64 q_dim, V_i32 seq_offs,\n"
"    V_u16 src_x, V_u32 src_fp8, V_f32 src_sc,\n"
"    V_u16 dst_x, V_u32 dst_fp8, V_f32 dst_sc\n"
") {\n"
"    i64 s = blockIdx.x;\n"
"    if (s >= n_seqs) return;\n"
"    int tid = threadIdx.x;\n"
"    i64 lt = (i64)(seq_offs.data[s + 1] - 1);\n"
"    for (int d = tid; d < (int)dim; d += 256) dst_x.data[s * dim + d] = src_x.data[lt * dim + d];\n"
"    int qw = (int)(q_dim >> 2);\n"
"    for (int q = tid; q < qw; q += 256) dst_fp8.data[s * qw + q] = src_fp8.data[lt * qw + q];\n"
"    int gr = (int)(q_dim >> 7);\n"
"    for (int g = tid; g < gr; g += 256) dst_sc.data[s * gr + g] = src_sc.data[lt * gr + g];\n"
"}\n"
"\n"
"/* Final RMSNorm + sequence pooling (last-token or mean-pool): 1 block (256 threads) per sequence */\n"
"extern \"C\" __global__ void emb_pool_last_rmsnorm(\n"
"    i64 n_seqs, i64 dim, i64 pool_last, float eps,\n"
"    V_i32 seq_offs, V_u16 x, V_f32 w_norm, V_f32 out_pooled\n"
") {\n"
"    i64 s = blockIdx.x;\n"
"    if (s >= n_seqs) return;\n"
"    int tid = threadIdx.x;\n"
"    int beg = seq_offs.data[s];\n"
"    int end = seq_offs.data[s + 1];\n"
"    __shared__ float s_sum[8];\n"
"    if (pool_last) {\n"
"        int last_t = (pool_last == 2) ? (int)s : (end - 1);\n"
"        const u16 *xr = x.data + (i64)last_t * dim;\n"
"        float ss = 0.0f;\n"
"        for (int d = tid; d < (int)dim; d += 256) { float v = d_bf16_to_f32(xr[d]); ss += v * v; }\n"
"        for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);\n"
"        if ((tid & 31) == 0) s_sum[tid >> 5] = ss;\n"
"        __syncthreads();\n"
"        if (tid < 32) {\n"
"            float v = (tid < 8) ? s_sum[tid] : 0.0f;\n"
"            for (int m = 4; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);\n"
"            if (tid == 0) s_sum[0] = rsqrtf(v / (float)dim + eps);\n"
"        }\n"
"        __syncthreads();\n"
"        float inv = s_sum[0];\n"
"        float *dst = out_pooled.data + s * dim;\n"
"        for (int d = tid; d < (int)dim; d += 256) dst[d] = d_bf16_to_f32(xr[d]) * inv * w_norm.data[d];\n"
"    } else {\n"
"        float *dst = out_pooled.data + s * dim;\n"
"        for (int d = tid; d < (int)dim; d += 256) dst[d] = 0.0f;\n"
"        __syncthreads();\n"
"        for (int t = beg; t < end; t++) {\n"
"            const u16 *xr = x.data + (i64)t * dim;\n"
"            float ss = 0.0f;\n"
"            for (int d = tid; d < (int)dim; d += 256) { float v = d_bf16_to_f32(xr[d]); ss += v * v; }\n"
"            for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);\n"
"            if ((tid & 31) == 0) s_sum[tid >> 5] = ss;\n"
"            __syncthreads();\n"
"            if (tid < 32) {\n"
"                float v = (tid < 8) ? s_sum[tid] : 0.0f;\n"
"                for (int m = 4; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);\n"
"                if (tid == 0) s_sum[0] = rsqrtf(v / (float)dim + eps);\n"
"            }\n"
"            __syncthreads();\n"
"            float inv = s_sum[0];\n"
"            for (int d = tid; d < (int)dim; d += 256) dst[d] += d_bf16_to_f32(xr[d]) * inv * w_norm.data[d];\n"
"            __syncthreads();\n"
"        }\n"
"        float inv_len = 1.0f / (float)(end - beg > 0 ? (end - beg) : 1);\n"
"        for (int d = tid; d < (int)dim; d += 256) dst[d] *= inv_len;\n"
"    }\n"
"}\n";

static inline PcArg ea_int(int64_t v) { PcArg a = {0}; a.kind = PC_ARG_INT; a.i = v; return a; }
static inline PcArg ea_f32(float v) { PcArg a = {0}; a.kind = PC_ARG_F32; a.f = (double)v; return a; }
static inline PcArg ea_view(PcBuffer b, int64_t count) { PcArg a = {0}; a.kind = PC_ARG_VIEW; a.data = b; a.count = count; return a; }
#endif

/* ---- CPU Forward Pass (FP8 E4M3 or BF16 Oracle, Accelerate SIMD on macOS) ---- */

static void cpu_rmsnorm(const float *x, const float *w, int n_tok, int dim, float eps, float *out) {
    for (int t = 0; t < n_tok; t++) {
        const float *xr = x + (size_t)t * (size_t)dim;
        float *orow = out + (size_t)t * (size_t)dim;
        double ss = 0.0;
        for (int d = 0; d < dim; d++) ss += (double)xr[d] * (double)xr[d];
        float inv = 1.0f / sqrtf((float)(ss / (double)dim) + eps);
        for (int d = 0; d < dim; d++) orow[d] = xr[d] * inv * w[d];
    }
}

static void cpu_layernorm(const float *x, const float *w, const float *b, int n_tok, int dim, float eps, float *out) {
    for (int t = 0; t < n_tok; t++) {
        const float *xr = x + (size_t)t * (size_t)dim;
        float *orow = out + (size_t)t * (size_t)dim;
        double mean = 0.0;
        for (int d = 0; d < dim; d++) mean += (double)xr[d];
        mean /= (double)dim;
        double var = 0.0;
        for (int d = 0; d < dim; d++) {
            double dv = (double)xr[d] - mean;
            var += dv * dv;
        }
        float inv = 1.0f / sqrtf((float)(var / (double)dim) + eps);
        for (int d = 0; d < dim; d++) {
            float v = (xr[d] - (float)mean) * inv * w[d];
            orow[d] = b ? (v + b[d]) : v;
        }
    }
}

#if !defined(__APPLE__)
typedef void (*EmbSysSgemmFn)(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);
static EmbSysSgemmFn g_emb_sgemm = NULL;
static pthread_once_t g_emb_blas_once = PTHREAD_ONCE_INIT;

static void init_emb_sys_blas(void) {
    const char *libs[] = {"libopenblas.so.0", "libblas.so.3", "libopenblas.so", NULL};
    for (int i = 0; libs[i]; i++) {
        void *h = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            void *sym = dlsym(h, "cblas_sgemm");
            if (sym) {
                memcpy(&g_emb_sgemm, &sym, sizeof(sym));
                return;
            }
        }
    }
}
#endif

static void cpu_linear_exec(
    const EmbLinearW *w,
    const float *x,
    int n_tok,
    int use_fp8,
    int add,
    float *out
) {
    ensure_e4m3_lut();
    int R = w->rows, C = w->cols;
    int groups = C / 128;

#if defined(__APPLE__)
    const int have_blas = (w->amx_fp8_w && w->amx_bf16_w);
#else
    pthread_once(&g_emb_blas_once, init_emb_sys_blas);
    const int have_blas = (g_emb_sgemm != NULL && w->amx_fp8_w && w->amx_bf16_w);
#endif
    if (have_blas) {
        if (use_fp8) {
            float *a_mat = (float *)malloc((size_t)n_tok * (size_t)C * sizeof(float));
            uint8_t *xc = (uint8_t *)malloc((size_t)n_tok * (size_t)C);
            float *xs = (float *)malloc((size_t)n_tok * (size_t)groups * sizeof(float));
            quantize_rows_fp8_e4m3(x, n_tok, C, xc, xs);
            for (int t = 0; t < n_tok; t++) {
                for (int g = 0; g < groups; g++) {
                    float sc = xs[t * groups + g];
                    const uint8_t *xg = xc + t * C + g * 128;
                    float *ag = a_mat + t * C + g * 128;
                    for (int i = 0; i < 128; i++) ag[i] = g_e4m3_lut[xg[i]] * sc;
                }
            }
#if defined(__APPLE__)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        n_tok, R, C, 1.0f, a_mat, C, w->amx_fp8_w, C, add ? 1.0f : 0.0f, out, R);
#else
            g_emb_sgemm(101, 111, 112, n_tok, R, C, 1.0f, a_mat, C, w->amx_fp8_w, C, add ? 1.0f : 0.0f, out, R);
#endif
            free(a_mat); free(xc); free(xs);
        } else {
#if defined(__APPLE__)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        n_tok, R, C, 1.0f, x, C, w->amx_bf16_w, C, add ? 1.0f : 0.0f, out, R);
#else
            g_emb_sgemm(101, 111, 112, n_tok, R, C, 1.0f, x, C, w->amx_bf16_w, C, add ? 1.0f : 0.0f, out, R);
#endif
        }
        return;
    }

    if (use_fp8) {
        uint8_t *xc = (uint8_t *)malloc((size_t)n_tok * (size_t)C);
        float *xs = (float *)malloc((size_t)n_tok * (size_t)groups * sizeof(float));
        quantize_rows_fp8_e4m3(x, n_tok, C, xc, xs);
        for (int t = 0; t < n_tok; t++) {
            const uint8_t *xt = xc + (size_t)t * (size_t)C;
            const float *xst = xs + (size_t)t * (size_t)groups;
            for (int r = 0; r < R; r++) {
                const uint8_t *wr = w->fp8_codes + (size_t)r * (size_t)C;
                const float *wsr = w->fp8_scales + (size_t)r * (size_t)groups;
                float sum = 0.0f;
                for (int g = 0; g < groups; g++) {
                    float block_dot = 0.0f;
                    const uint8_t *xg = xt + g * 128;
                    const uint8_t *wg = wr + g * 128;
                    for (int i = 0; i < 128; i++) {
                        block_dot += g_e4m3_lut[xg[i]] * g_e4m3_lut[wg[i]];
                    }
                    sum += block_dot * (xst[g] * wsr[g]);
                }
                out[(size_t)t * (size_t)R + (size_t)r] = add ? (out[(size_t)t * (size_t)R + (size_t)r] + sum) : sum;
            }
        }
        free(xc);
        free(xs);
    } else {
        for (int t = 0; t < n_tok; t++) {
            const float *xt = x + (size_t)t * (size_t)C;
            for (int r = 0; r < R; r++) {
                const uint16_t *wr = w->bf16_w + (size_t)r * (size_t)C;
                float sum = 0.0f;
                for (int c = 0; c < C; c++) sum += xt[c] * bf16_to_f32_exact(wr[c]);
                out[(size_t)t * (size_t)R + (size_t)r] = add ? (out[(size_t)t * (size_t)R + (size_t)r] + sum) : sum;
            }
        }
    }
}

static int run_cpu_forward(
    const PsionicEmbedEngine *eng,
    const int32_t *flat_ids,
    const int32_t *flat_pos,
    const int32_t *seq_offs,
    int n_seqs,
    int total_tok,
    int use_fp8,
    float *out_full /* [n_seqs, D] */
) {
    int D = eng->hidden_size;
    int QD = eng->q_dim;
    int KVD = eng->kv_dim;
    int HD = eng->head_dim;
    int H = eng->num_heads;
    int KVH = eng->num_kv_heads;
    int FFN = eng->intermediate_size;
    int half = HD / 2;

    float *x = (float *)malloc((size_t)total_tok * (size_t)D * sizeof(float));
    float *xn = (float *)malloc((size_t)total_tok * (size_t)D * sizeof(float));
    float *q = (float *)malloc((size_t)total_tok * (size_t)QD * sizeof(float));
    float *k = (float *)malloc((size_t)total_tok * (size_t)KVD * sizeof(float));
    float *v = (float *)malloc((size_t)total_tok * (size_t)KVD * sizeof(float));
    float *at = (float *)malloc((size_t)total_tok * (size_t)QD * sizeof(float));
    float *gate = (float *)malloc((size_t)total_tok * (size_t)FFN * sizeof(float));
    float *up = (float *)malloc((size_t)total_tok * (size_t)FFN * sizeof(float));
    if (!x || !xn || !q || !k || !v || !at || !gate || !up) {
        free(x); free(xn); free(q); free(k); free(v); free(at); free(gate); free(up);
        return -1;
    }

    for (int t = 0; t < total_tok; t++) {
        int tid = flat_ids[t];
        if (tid < 0 || tid >= eng->vocab_size) tid = 0;
        const uint16_t *er = eng->tok_emb_bf16 + (size_t)tid * (size_t)D;
        float *xr = x + (size_t)t * (size_t)D;
        for (int d = 0; d < D; d++) xr[d] = bf16_to_f32_exact(er[d]);
        if (eng->pos_emb_f32 && flat_pos[t] < eng->max_pos_emb) {
            const float *pe = eng->pos_emb_f32 + (size_t)flat_pos[t] * (size_t)D;
            for (int d = 0; d < D; d++) xr[d] += pe[d];
        }
    }
    if (eng->emb_ln_w) cpu_layernorm(x, eng->emb_ln_w, eng->emb_ln_b, total_tok, D, eng->norm_eps, x);

    for (int l = 0; l < eng->num_layers; l++) {
        const EmbLayer *ly = &eng->layers[l];
        if (ly->ln1_b) cpu_layernorm(x, ly->ln1_w, ly->ln1_b, total_tok, D, eng->norm_eps, xn);
        else cpu_rmsnorm(x, ly->ln1_w, total_tok, D, eng->norm_eps, xn);

        cpu_linear_exec(&ly->q, xn, total_tok, use_fp8, 0, q);
        cpu_linear_exec(&ly->k, xn, total_tok, use_fp8, 0, k);
        cpu_linear_exec(&ly->v, xn, total_tok, use_fp8, 0, v);

        if (eng->rope_cos) {
            for (int t = 0; t < total_tok; t++) {
                int pos = flat_pos[t] < 8192 ? flat_pos[t] : 8191;
                const float *cs = eng->rope_cos + (size_t)pos * (size_t)half;
                const float *sn = eng->rope_sin + (size_t)pos * (size_t)half;
                for (int h = 0; h < H; h++) {
                    float *qh = q + (size_t)t * (size_t)QD + (size_t)h * (size_t)HD;
                    if (ly->q_norm_w) cpu_rmsnorm(qh, ly->q_norm_w, 1, HD, eng->norm_eps, qh);
                    for (int j = 0; j < half; j++) {
                        float x0 = qh[j], x1 = qh[j + half];
                        qh[j] = x0 * cs[j] - x1 * sn[j];
                        qh[j + half] = x1 * cs[j] + x0 * sn[j];
                    }
                }
                for (int h = 0; h < KVH; h++) {
                    float *kh = k + (size_t)t * (size_t)KVD + (size_t)h * (size_t)HD;
                    if (ly->k_norm_w) cpu_rmsnorm(kh, ly->k_norm_w, 1, HD, eng->norm_eps, kh);
                    for (int j = 0; j < half; j++) {
                        float x0 = kh[j], x1 = kh[j + half];
                        kh[j] = x0 * cs[j] - x1 * sn[j];
                        kh[j + half] = x1 * cs[j] + x0 * sn[j];
                    }
                }
            }
        }

        float scale = 1.0f / sqrtf((float)HD);
        for (int s = 0; s < n_seqs; s++) {
            int sb = seq_offs[s], se = seq_offs[s + 1];
            int slen = se - sb;
            float *scores = (float *)malloc((size_t)slen * sizeof(float));
            for (int t = sb; t < se; t++) {
                int j_end = eng->is_causal ? (t + 1) : se;
                for (int h = 0; h < H; h++) {
                    int kvh = (h * KVH) / H;
                    const float *qh = q + (size_t)t * (size_t)QD + (size_t)h * (size_t)HD;
                    float mx = -1e30f;
                    for (int j = sb; j < j_end; j++) {
                        const float *kh = k + (size_t)j * (size_t)KVD + (size_t)kvh * (size_t)HD;
                        float dot = 0.0f;
                        for (int d = 0; d < HD; d++) dot += qh[d] * kh[d];
                        scores[j - sb] = dot * scale;
                        if (scores[j - sb] > mx) mx = scores[j - sb];
                    }
                    float sw = 0.0f;
                    for (int j = sb; j < j_end; j++) {
                        scores[j - sb] = expf(scores[j - sb] - mx);
                        sw += scores[j - sb];
                    }
                    float inv_sw = 1.0f / sw;
                    float *oh = at + (size_t)t * (size_t)QD + (size_t)h * (size_t)HD;
                    memset(oh, 0, (size_t)HD * sizeof(float));
                    for (int j = sb; j < j_end; j++) {
                        float p = scores[j - sb] * inv_sw;
                        const float *vh = v + (size_t)j * (size_t)KVD + (size_t)kvh * (size_t)HD;
                        for (int d = 0; d < HD; d++) oh[d] += p * vh[d];
                    }
                }
            }
            free(scores);
        }

        cpu_linear_exec(&ly->o, at, total_tok, use_fp8, 1, x);

        if (ly->ln2_b) cpu_layernorm(x, ly->ln2_w, ly->ln2_b, total_tok, D, eng->norm_eps, xn);
        else cpu_rmsnorm(x, ly->ln2_w, total_tok, D, eng->norm_eps, xn);

        cpu_linear_exec(&ly->gate, xn, total_tok, use_fp8, 0, gate);
        if (ly->up.bf16_w) {
            cpu_linear_exec(&ly->up, xn, total_tok, use_fp8, 0, up);
            for (size_t i = 0; i < (size_t)total_tok * (size_t)FFN; i++) {
                float g = gate[i];
                gate[i] = (g / (1.0f + expf(-g))) * up[i];
            }
        } else {
            /* GELU MLP (BERT family) */
            for (size_t i = 0; i < (size_t)total_tok * (size_t)FFN; i++) {
                float g = gate[i];
                gate[i] = 0.5f * g * (1.0f + erff(g * 0.70710678f));
            }
        }
        cpu_linear_exec(&ly->down, gate, total_tok, use_fp8, 1, x);
    }

    if (eng->final_norm_w) {
        if (eng->final_norm_b) cpu_layernorm(x, eng->final_norm_w, eng->final_norm_b, total_tok, D, eng->norm_eps, x);
        else cpu_rmsnorm(x, eng->final_norm_w, total_tok, D, eng->norm_eps, x);
    }

    for (int s = 0; s < n_seqs; s++) {
        int sb = seq_offs[s], se = seq_offs[s + 1];
        float *dst = out_full + (size_t)s * (size_t)D;
        if (eng->pool_last) {
            memcpy(dst, x + (size_t)(se - 1) * (size_t)D, (size_t)D * sizeof(float));
        } else {
            memset(dst, 0, (size_t)D * sizeof(float));
            for (int t = sb; t < se; t++) {
                const float *xr = x + (size_t)t * (size_t)D;
                for (int d = 0; d < D; d++) dst[d] += xr[d];
            }
            float inv = 1.0f / (float)(se - sb > 0 ? (se - sb) : 1);
            for (int d = 0; d < D; d++) dst[d] *= inv;
        }
    }

    free(x); free(xn); free(q); free(k); free(v); free(at); free(gate); free(up);
    return 0;
}

#if defined(PSIONIC_EMBED_CUDA)
static void cuda_launch_fp8_linear_ex(
    PsionicEmbedEngine *eng,
    PcStream stream,
    const EmbLinearW *w,
    PcBuffer x_fp8_buf,
    PcBuffer x_scales_buf,
    int n_tok,
    int add,
    PcBuffer out_buf
) {
    int R = w->rows, C = w->cols;
    int qwords = C / 4;
    int groups = C / 128;
    if (n_tok <= 64) {
        int64_t m_tiles = (n_tok + 31) / 32;
        int64_t n_tiles = (R + 63) / 64;
        int64_t cta_cnt = m_tiles * n_tiles;
        PcArg args[] = {
            ea_int(R), ea_int(C), ea_int(n_tok), ea_int(add),
            ea_view(w->d_fp8, (int64_t)R * qwords),
            ea_view(w->d_scales, (int64_t)R * groups),
            ea_view(x_fp8_buf, (int64_t)n_tok * qwords),
            ea_view(x_scales_buf, (int64_t)n_tok * groups),
            ea_view(out_buf, (int64_t)n_tok * R)
        };
        pc_launch_groups(eng->k_fp8_gemv, cta_cnt, 128, args, (int)(sizeof(args) / sizeof(args[0])), stream);
    } else {
        int64_t m_tiles = (n_tok + 127) / 128;
        int64_t n_tiles = (R + 127) / 128;
        int64_t total_tiles = m_tiles * n_tiles;
        PcBuffer dummy_vec = eng->d_final_norm_w;
        PcArg args[] = {
            ea_int(R), ea_int(C), ea_int(n_tok), ea_int(add), ea_int(0), ea_int(0), ea_int(0), ea_f32(eng->norm_eps),
            ea_view(w->d_fp8, (int64_t)R * qwords),
            ea_view(w->d_scales, (int64_t)R * groups),
            ea_view(w->d_fp8, 1), ea_view(w->d_scales, 1),
            ea_view(w->d_fp8, 1), ea_view(w->d_scales, 1),
            ea_view(x_fp8_buf, (int64_t)n_tok * qwords),
            ea_view(x_scales_buf, (int64_t)n_tok * groups),
            ea_view(out_buf, (int64_t)n_tok * R),
            ea_view(eng->d_k, 1), ea_view(eng->d_v, 1),
            ea_view(dummy_vec, 1), ea_view(dummy_vec, 1),
            ea_view(eng->d_pos, 1), ea_view(dummy_vec, 1), ea_view(dummy_vec, 1)
        };
        pc_launch_groups(eng->k_fp8_gemm, total_tiles, 256, args, (int)(sizeof(args) / sizeof(args[0])), stream);
    }
}

static void cuda_launch_fp8_linear(
    PsionicEmbedEngine *eng,
    PcStream stream,
    const EmbLinearW *w,
    int n_tok,
    int add,
    PcBuffer out_buf
) {
    cuda_launch_fp8_linear_ex(eng, stream, w, eng->d_x_fp8, eng->d_x_scales, n_tok, add, out_buf);
}

static int run_cuda_fp8_forward(
    PsionicEmbedEngine *eng,
    PcStream stream,
    const int32_t *flat_ids,
    const int32_t *flat_pos,
    const int32_t *seq_offs,
    int n_seqs,
    int total_tok,
    float *out_full
) {
    if (total_tok > EMB_CUDA_MAX_TOK || n_seqs > EMB_CUDA_MAX_BATCH) return -1;
    int D = eng->hidden_size;
    int QD = eng->q_dim;
    int KVD = eng->kv_dim;
    int HD = eng->head_dim;
    int H = eng->num_heads;
    int KVH = eng->num_kv_heads;
    int FFN = eng->intermediate_size;

    pthread_mutex_lock(&eng->gpu_mu);
    pc_upload(eng->d_ids, flat_ids, (size_t)total_tok * sizeof(int32_t), stream);
    pc_upload(eng->d_pos, flat_pos, (size_t)total_tok * sizeof(int32_t), stream);
    pc_upload(eng->d_seq_offs, seq_offs, (size_t)(n_seqs + 1) * sizeof(int32_t), stream);

    /* 1. Gather BF16 token embeddings -> d_x */
    {
        PcArg ga[] = {
            ea_int(D),
            ea_view(eng->d_ids, total_tok),
            ea_view(eng->d_tok_emb_bf16, (int64_t)eng->vocab_size * D),
            ea_view(eng->d_x, (int64_t)total_tok * D)
        };
        pc_launch(eng->k_gather_bf16, (int64_t)total_tok * D, 256, ga, 4, stream);
    }

    for (int l = 0; l < eng->num_layers; l++) {
        const EmbLayer *ly = &eng->layers[l];
        /* Fused ln1 + FP8 E4M3 dynamic activation quant */
        {
            PcArg ra[] = {
                ea_int(D), ea_f32(eng->norm_eps),
                ea_view(eng->d_x, (int64_t)total_tok * D),
                ea_view(ly->d_ln1_w, D),
                ea_view(eng->d_x_fp8, (int64_t)total_tok * (D / 4)),
                ea_view(eng->d_x_scales, (int64_t)total_tok * (D / 128))
            };
            pc_launch_groups(eng->k_rmsnorm_quant_fp8, total_tok, 256, ra, 6, stream);
        }
        if (total_tok <= 64) {
            cuda_launch_fp8_linear(eng, stream, &ly->q, total_tok, 0, eng->d_q);
            cuda_launch_fp8_linear(eng, stream, &ly->k, total_tok, 0, eng->d_k);
            cuda_launch_fp8_linear(eng, stream, &ly->v, total_tok, 0, eng->d_v);
        } else {
            int qkv_rows = QD + 2 * KVD;
            int64_t m_tiles = (total_tok + 127) / 128;
            int64_t n_tiles = qkv_rows / 128;
            int qk_flags = (ly->d_q_norm_w ? 1 : 0) | (ly->d_k_norm_w ? 2 : 0) | (eng->d_rope_cos ? 4 : 0);
            PcArg qkva[] = {
                ea_int(qkv_rows), ea_int(D), ea_int(total_tok), ea_int(2), ea_int(QD),
                ea_int(HD), ea_int(qk_flags), ea_f32(eng->norm_eps),
                ea_view(ly->q.d_fp8, (int64_t)QD * (D / 4)),
                ea_view(ly->q.d_scales, (int64_t)QD * (D / 128)),
                ea_view(ly->k.d_fp8, (int64_t)KVD * (D / 4)),
                ea_view(ly->k.d_scales, (int64_t)KVD * (D / 128)),
                ea_view(ly->v.d_fp8, (int64_t)KVD * (D / 4)),
                ea_view(ly->v.d_scales, (int64_t)KVD * (D / 128)),
                ea_view(eng->d_x_fp8, (int64_t)total_tok * (D / 4)),
                ea_view(eng->d_x_scales, (int64_t)total_tok * (D / 128)),
                ea_view(eng->d_q, (int64_t)total_tok * QD),
                ea_view(eng->d_k, (int64_t)total_tok * KVD),
                ea_view(eng->d_v, (int64_t)total_tok * KVD),
                ea_view(ly->d_q_norm_w ? ly->d_q_norm_w : ly->d_ln1_w, HD),
                ea_view(ly->d_k_norm_w ? ly->d_k_norm_w : ly->d_ln1_w, HD),
                ea_view(eng->d_pos, total_tok),
                ea_view(eng->d_rope_cos ? eng->d_rope_cos : ly->d_ln1_w, eng->d_rope_cos ? (8192 * (HD / 2)) : 1),
                ea_view(eng->d_rope_sin ? eng->d_rope_sin : ly->d_ln1_w, eng->d_rope_sin ? (8192 * (HD / 2)) : 1)
            };
            pc_launch_groups(eng->k_fp8_gemm, m_tiles * n_tiles, 256, qkva, (int)(sizeof(qkva) / sizeof(qkva[0])), stream);
        }

        /* QK-Norm + NeoX RoPE (fused inside k_fp8_gemm when total_tok > 64 && HD == 128) */
        if (total_tok <= 64 || HD != 128) {
            PcArg qa[] = {
                ea_int(H), ea_int(HD), ea_int(ly->d_q_norm_w ? 1 : 0), ea_f32(eng->norm_eps),
                ea_view(eng->d_q, (int64_t)total_tok * QD),
                ea_view(ly->d_q_norm_w ? ly->d_q_norm_w : ly->d_ln1_w, HD),
                ea_view(eng->d_pos, total_tok),
                ea_view(eng->d_rope_cos ? eng->d_rope_cos : ly->d_ln1_w, eng->d_rope_cos ? (8192 * (HD / 2)) : 1),
                ea_view(eng->d_rope_sin ? eng->d_rope_sin : ly->d_ln1_w, eng->d_rope_sin ? (8192 * (HD / 2)) : 1)
            };
            pc_launch_warps(eng->k_qk_norm_rope, (int64_t)total_tok * H, 256, qa, 9, stream);

            PcArg ka[] = {
                ea_int(KVH), ea_int(HD), ea_int(ly->d_k_norm_w ? 1 : 0), ea_f32(eng->norm_eps),
                ea_view(eng->d_k, (int64_t)total_tok * KVD),
                ea_view(ly->d_k_norm_w ? ly->d_k_norm_w : ly->d_ln1_w, HD),
                ea_view(eng->d_pos, total_tok),
                ea_view(eng->d_rope_cos ? eng->d_rope_cos : ly->d_ln1_w, eng->d_rope_cos ? (8192 * (HD / 2)) : 1),
                ea_view(eng->d_rope_sin ? eng->d_rope_sin : ly->d_ln1_w, eng->d_rope_sin ? (8192 * (HD / 2)) : 1)
            };
            pc_launch_warps(eng->k_qk_norm_rope, (int64_t)total_tok * KVH, 256, ka, 9, stream);
        }

        /* FlashAttention-2 BF16 Tensor Core Ragged GQA + Fused Per-128 FP8 E4M3 Output Quantization */
        {
            int gqa = H / KVH;
            int64_t gqa_ctas;
            if (HD == 128 && (64 % gqa) == 0 && eng->cuda_sm >= 80) {
                int t_step = 64 / gqa;
                int64_t t_blocks = (total_tok + t_step - 1) / t_step;
                gqa_ctas = t_blocks * (int64_t)KVH;
            } else {
                gqa_ctas = ((int64_t)total_tok * H + 3) / 4;
            }
            PcArg aa[] = {
                ea_int(total_tok), ea_int(n_seqs), ea_int(H), ea_int(KVH), ea_int(HD), ea_int(eng->is_causal),
                ea_view(eng->d_seq_offs, n_seqs + 1),
                ea_view(eng->d_q, (int64_t)total_tok * QD),
                ea_view(eng->d_k, (int64_t)total_tok * KVD),
                ea_view(eng->d_v, (int64_t)total_tok * KVD),
                ea_view(eng->d_x_fp8, (int64_t)total_tok * (QD / 4)),
                ea_view(eng->d_x_scales, (int64_t)total_tok * (QD / 128))
            };
            pc_launch_groups(eng->k_ragged_gqa, gqa_ctas, 128, aa, 12, stream);
        }

        int cur_tok = total_tok;
        PcBuffer cur_x = eng->d_x;
        PcBuffer attn_fp8 = eng->d_x_fp8;
        PcBuffer attn_sc = eng->d_x_scales;
        if (l == eng->num_layers - 1 && eng->pool_last && total_tok > 64 && n_seqs < total_tok && FFN >= QD && QD >= D) {
            PcArg ca[] = {
                ea_int(D), ea_int(QD),
                ea_view(eng->d_seq_offs, n_seqs + 1),
                ea_view(eng->d_x, (int64_t)total_tok * D),
                ea_view(eng->d_x_fp8, (int64_t)total_tok * (QD / 4)),
                ea_view(eng->d_x_scales, (int64_t)total_tok * (QD / 128)),
                ea_view(eng->d_q, (int64_t)n_seqs * D),
                ea_view(eng->d_mlp_fp8, (int64_t)n_seqs * (QD / 4)),
                ea_view(eng->d_mlp_scales, (int64_t)n_seqs * (QD / 128))
            };
            pc_launch_groups(eng->k_compact_last_tok, n_seqs, 256, ca, (int)(sizeof(ca) / sizeof(ca[0])), stream);
            cur_tok = n_seqs;
            cur_x = eng->d_q;
            attn_fp8 = eng->d_mlp_fp8;
            attn_sc = eng->d_mlp_scales;
        }
        cuda_launch_fp8_linear_ex(eng, stream, &ly->o, attn_fp8, attn_sc, cur_tok, 1, cur_x);

        /* Fused ln2 + FP8 E4M3 dynamic activation quant */
        {
            PcArg ra[] = {
                ea_int(D), ea_f32(eng->norm_eps),
                ea_view(cur_x, (int64_t)cur_tok * D),
                ea_view(ly->d_ln2_w, D),
                ea_view(eng->d_x_fp8, (int64_t)cur_tok * (D / 4)),
                ea_view(eng->d_x_scales, (int64_t)cur_tok * (D / 128))
            };
            pc_launch_groups(eng->k_rmsnorm_quant_fp8, cur_tok, 256, ra, 6, stream);
        }
        if (cur_tok <= 64) {
            cuda_launch_fp8_linear(eng, stream, &ly->gate, cur_tok, 0, eng->d_gate);
            cuda_launch_fp8_linear(eng, stream, &ly->up, cur_tok, 0, eng->d_up);
            int64_t ffn_groups = (int64_t)cur_tok * (FFN / 128);
            PcArg sa[] = {
                ea_int(FFN),
                ea_view(eng->d_gate, (int64_t)cur_tok * FFN),
                ea_view(eng->d_up, (int64_t)cur_tok * FFN),
                ea_view(eng->d_x_fp8, (int64_t)cur_tok * (FFN / 4)),
                ea_view(eng->d_x_scales, ffn_groups)
            };
            pc_launch_warps(eng->k_swiglu_quant_fp8, ffn_groups, 256, sa, 5, stream);
            cuda_launch_fp8_linear(eng, stream, &ly->down, cur_tok, 1, cur_x);
        } else {
            int64_t m_tiles = (cur_tok + 127) / 128;
            int64_t n_tiles = FFN / 128;
            int64_t gu_tiles = m_tiles * n_tiles;
            PcArg gua[] = {
                ea_int(FFN), ea_int(D), ea_int(cur_tok),
                ea_view(ly->gate.d_fp8, (int64_t)FFN * (D / 4)),
                ea_view(ly->gate.d_scales, (int64_t)FFN * (D / 128)),
                ea_view(ly->up.d_fp8, (int64_t)FFN * (D / 4)),
                ea_view(ly->up.d_scales, (int64_t)FFN * (D / 128)),
                ea_view(eng->d_x_fp8, (int64_t)cur_tok * (D / 4)),
                ea_view(eng->d_x_scales, (int64_t)cur_tok * (D / 128)),
                ea_view(eng->d_mlp_fp8, (int64_t)cur_tok * (FFN / 4)),
                ea_view(eng->d_mlp_scales, (int64_t)cur_tok * (FFN / 128))
            };
            pc_launch_groups(eng->k_fp8_gate_up_swiglu, gu_tiles, 256, gua, 11, stream);
            cuda_launch_fp8_linear_ex(eng, stream, &ly->down, eng->d_mlp_fp8, eng->d_mlp_scales, cur_tok, 1, cur_x);
        }
    }

    /* Final RMSNorm + sequence pooling -> d_pooled [n_seqs, D] */
    {
        int compacted_last = (eng->num_layers > 0 && eng->pool_last && total_tok > 64 && n_seqs < total_tok && FFN >= QD && QD >= D);
        PcBuffer final_x = compacted_last ? eng->d_q : eng->d_x;
        int final_tok = compacted_last ? n_seqs : total_tok;
        int pool_mode = compacted_last ? 2 : eng->pool_last;
        PcArg pa[] = {
            ea_int(D), ea_int(pool_mode), ea_f32(eng->norm_eps),
            ea_view(eng->d_seq_offs, n_seqs + 1),
            ea_view(final_x, (int64_t)final_tok * D),
            ea_view(eng->d_final_norm_w, D),
            ea_view(eng->d_pooled, (int64_t)n_seqs * D)
        };
        pc_launch_groups(eng->k_pool_last_rmsnorm, n_seqs, 256, pa, 7, stream);
    }

    pc_download(out_full, eng->d_pooled, (size_t)n_seqs * (size_t)D * sizeof(float), stream);
    PcStatus st = pc_sync_stream(stream);
    pthread_mutex_unlock(&eng->gpu_mu);
    return (st == PC_OK) ? 0 : -1;
}
#endif


/* ---- Model Initialization, Weight Quantization & CUDA Upload ---- */

static int init_linear_from_f32(EmbLinearW *w, const float *src, int rows, int cols, size_t *weight_bytes) {
    if (rows <= 0 || cols <= 0 || (cols % 128) != 0) return -1;
    w->rows = rows;
    w->cols = cols;
    size_t elems = (size_t)rows * (size_t)cols;
    size_t groups = (size_t)rows * (size_t)(cols / 128);
    w->bf16_w = (uint16_t *)malloc(elems * sizeof(uint16_t));
    w->fp8_codes = (uint8_t *)malloc(elems);
    w->fp8_scales = (float *)malloc(groups * sizeof(float));
    if (!w->bf16_w || !w->fp8_codes || !w->fp8_scales) return -1;

    float *bf16_f32 = (float *)malloc(elems * sizeof(float));
    if (!bf16_f32) return -1;
    for (size_t i = 0; i < elems; i++) {
        uint16_t bh = f32_to_bf16_rne(src[i]);
        w->bf16_w[i] = bh;
        bf16_f32[i] = bf16_to_f32_exact(bh);
    }
    quantize_rows_fp8_e4m3(bf16_f32, rows, cols, w->fp8_codes, w->fp8_scales);
    w->amx_bf16_w = bf16_f32;
    w->amx_fp8_w = (float *)malloc(elems * sizeof(float));
    if (w->amx_fp8_w) {
        int ng = cols / 128;
        for (int r = 0; r < rows; r++) {
            for (int g = 0; g < ng; g++) {
                float sc = w->fp8_scales[r * ng + g];
                const uint8_t *wc = w->fp8_codes + (size_t)r * (size_t)cols + (size_t)g * 128u;
                float *dst = w->amx_fp8_w + (size_t)r * (size_t)cols + (size_t)g * 128u;
                for (int i = 0; i < 128; i++) dst[i] = g_e4m3_lut[wc[i]] * sc;
            }
        }
    }
    if (weight_bytes) *weight_bytes += elems + groups * sizeof(float);
    return 0;
}

static void free_linear_w(EmbLinearW *w) {
    if (!w) return;
    free(w->bf16_w);
    free(w->fp8_codes);
    free(w->fp8_scales);
    free(w->amx_fp8_w);
    free(w->amx_bf16_w);
#if defined(PSIONIC_EMBED_CUDA)
    if (w->d_fp8) pc_free(w->d_fp8);
    if (w->d_scales) pc_free(w->d_scales);
#endif
    memset(w, 0, sizeof(*w));
}

static int load_st_linear(
    const EmbStBundle *st,
    const char *name,
    EmbLinearW *out,
    size_t *weight_bytes,
    char *err,
    size_t errcap
) {
    const EmbStTensor *t = emb_st_find(st, name);
    if (!t || t->ndim != 2) {
        emb_set_err(err, errcap, "missing 2D tensor %s", name);
        return -1;
    }
    int rows = (int)t->shape[0];
    int cols = (int)t->shape[1];
    size_t elems = (size_t)rows * (size_t)cols;
    float *tmp = (float *)malloc(elems * sizeof(float));
    if (!tmp) return -1;
    if (emb_st_read_f32(st, t, tmp, elems) != 0) {
        free(tmp);
        emb_set_err(err, errcap, "failed reading tensor %s", name);
        return -1;
    }
    int rc = init_linear_from_f32(out, tmp, rows, cols, weight_bytes);
    free(tmp);
    return rc;
}

static float *load_st_vec_opt(const EmbStBundle *st, const char *name, int expected_len) {
    const EmbStTensor *t = emb_st_find(st, name);
    if (!t || t->ndim != 1 || (int)t->shape[0] != expected_len) return NULL;
    float *v = (float *)malloc((size_t)expected_len * sizeof(float));
    if (!v) return NULL;
    if (emb_st_read_f32(st, t, v, (size_t)expected_len) != 0) {
        free(v);
        return NULL;
    }
    return v;
}

static void build_neox_rope(float *cos_out, float *sin_out, int max_seq, int hd, float theta) {
    int half = hd / 2;
    for (int pos = 0; pos < max_seq; pos++) {
        for (int j = 0; j < half; j++) {
            double freq = 1.0 / pow((double)theta, (double)(2 * j) / (double)hd);
            double ang = (double)pos * freq;
            cos_out[(size_t)pos * (size_t)half + (size_t)j] = (float)cos(ang);
            sin_out[(size_t)pos * (size_t)half + (size_t)j] = (float)sin(ang);
        }
    }
}

#if defined(PSIONIC_EMBED_CUDA)
static int upload_linear_cuda(EmbLinearW *w, size_t *vram_bytes) {
    size_t cb = (size_t)w->rows * (size_t)w->cols;
    size_t sb = (size_t)w->rows * (size_t)(w->cols / 128) * sizeof(float);
    if (pc_alloc(cb, &w->d_fp8) != PC_OK) return -1;
    if (pc_alloc(sb, &w->d_scales) != PC_OK) return -1;
    if (pc_upload(w->d_fp8, w->fp8_codes, cb, NULL) != PC_OK) return -1;
    if (pc_upload(w->d_scales, w->fp8_scales, sb, NULL) != PC_OK) return -1;
    if (vram_bytes) *vram_bytes += cb + sb;
    return 0;
}

static int upload_vec_cuda(const float *src, int n, PcBuffer *out, size_t *vram_bytes) {
    if (!src) { *out = 0; return 0; }
    size_t b = (size_t)n * sizeof(float);
    if (pc_alloc(b, out) != PC_OK) return -1;
    if (pc_upload(*out, src, b, NULL) != PC_OK) return -1;
    if (vram_bytes) *vram_bytes += b;
    return 0;
}

static int init_cuda_backend(PsionicEmbedEngine *eng, char *err, size_t errcap) {
    PcDeviceInfo dev;
    if (pc_open(&dev) != PC_OK) return -1;
    snprintf(eng->backend, sizeof(eng->backend), "cuda");
    snprintf(eng->device_name, sizeof(eng->device_name), "%s", dev.name);
    eng->cuda_sm = dev.major * 10 + dev.minor;
    eng->fp8_tensor_core = (eng->cuda_sm >= 89) ? 1 : 0;

    double comp_s = 0.0;
    if (pc_compile(g_embed_cuda_src, strlen(g_embed_cuda_src), "psionic_embed_fp8", &eng->cu_mod, &comp_s) != PC_OK) {
        emb_set_err(err, errcap, "CUDA NVRTC compile failed: %s", pc_log());
        return -1;
    }
    if (pc_kernel(eng->cu_mod, "emb_gather_bf16", &eng->k_gather_bf16) != PC_OK ||
        pc_kernel(eng->cu_mod, "emb_rmsnorm_quant_fp8", &eng->k_rmsnorm_quant_fp8) != PC_OK ||
        pc_kernel(eng->cu_mod, "emb_fp8_gemm", &eng->k_fp8_gemm) != PC_OK ||
        pc_kernel(eng->cu_mod, "emb_fp8_gemv", &eng->k_fp8_gemv) != PC_OK ||
        pc_kernel(eng->cu_mod, "emb_fp8_gate_up_swiglu", &eng->k_fp8_gate_up_swiglu) != PC_OK ||
        pc_kernel(eng->cu_mod, "emb_qk_norm_rope", &eng->k_qk_norm_rope) != PC_OK ||
        pc_kernel(eng->cu_mod, "emb_ragged_gqa", &eng->k_ragged_gqa) != PC_OK ||
        pc_kernel(eng->cu_mod, "emb_swiglu_quant_fp8", &eng->k_swiglu_quant_fp8) != PC_OK ||
        pc_kernel(eng->cu_mod, "emb_compact_last_tok", &eng->k_compact_last_tok) != PC_OK ||
        pc_kernel(eng->cu_mod, "emb_pool_last_rmsnorm", &eng->k_pool_last_rmsnorm) != PC_OK) {
        emb_set_err(err, errcap, "CUDA kernel lookup failed: %s", pc_log());
        return -1;
    }
    if (pc_stream(&eng->stream_interactive) != PC_OK || pc_stream(&eng->stream_batch) != PC_OK) {
        emb_set_err(err, errcap, "CUDA stream create failed");
        return -1;
    }

    size_t vram = 0;
    size_t emb_bytes = (size_t)eng->vocab_size * (size_t)eng->hidden_size * sizeof(uint16_t);
    if (pc_alloc(emb_bytes, &eng->d_tok_emb_bf16) != PC_OK ||
        pc_upload(eng->d_tok_emb_bf16, eng->tok_emb_bf16, emb_bytes, NULL) != PC_OK) {
        emb_set_err(err, errcap, "CUDA upload token embeddings failed");
        return -1;
    }
    vram += emb_bytes;

    if (upload_vec_cuda(eng->final_norm_w, eng->hidden_size, &eng->d_final_norm_w, &vram) != 0 ||
        upload_vec_cuda(eng->rope_cos, 8192 * (eng->head_dim / 2), &eng->d_rope_cos, &vram) != 0 ||
        upload_vec_cuda(eng->rope_sin, 8192 * (eng->head_dim / 2), &eng->d_rope_sin, &vram) != 0) {
        emb_set_err(err, errcap, "CUDA upload norm/rope failed");
        return -1;
    }

    for (int l = 0; l < eng->num_layers; l++) {
        EmbLayer *ly = &eng->layers[l];
        if (upload_vec_cuda(ly->ln1_w, eng->hidden_size, &ly->d_ln1_w, &vram) != 0 ||
            upload_vec_cuda(ly->ln2_w, eng->hidden_size, &ly->d_ln2_w, &vram) != 0 ||
            upload_vec_cuda(ly->q_norm_w, eng->head_dim, &ly->d_q_norm_w, &vram) != 0 ||
            upload_vec_cuda(ly->k_norm_w, eng->head_dim, &ly->d_k_norm_w, &vram) != 0 ||
            upload_linear_cuda(&ly->q, &vram) != 0 ||
            upload_linear_cuda(&ly->k, &vram) != 0 ||
            upload_linear_cuda(&ly->v, &vram) != 0 ||
            upload_linear_cuda(&ly->o, &vram) != 0 ||
            upload_linear_cuda(&ly->gate, &vram) != 0 ||
            upload_linear_cuda(&ly->up, &vram) != 0 ||
            upload_linear_cuda(&ly->down, &vram) != 0) {
            emb_set_err(err, errcap, "CUDA upload layer %d failed", l);
            return -1;
        }
    }

    int max_act_dim = eng->intermediate_size > eng->q_dim ? eng->intermediate_size : eng->q_dim;
    if (eng->hidden_size > max_act_dim) max_act_dim = eng->hidden_size;

    if (pc_alloc((size_t)EMB_CUDA_MAX_TOK * sizeof(int32_t), &eng->d_ids) != PC_OK ||
        pc_alloc((size_t)EMB_CUDA_MAX_TOK * sizeof(int32_t), &eng->d_pos) != PC_OK ||
        pc_alloc((size_t)(EMB_CUDA_MAX_BATCH + 1) * sizeof(int32_t), &eng->d_seq_offs) != PC_OK ||
        pc_alloc((size_t)EMB_CUDA_MAX_TOK * (size_t)eng->hidden_size * sizeof(uint16_t), &eng->d_x) != PC_OK ||
        pc_alloc((size_t)EMB_CUDA_MAX_TOK * (size_t)max_act_dim, &eng->d_x_fp8) != PC_OK ||
        pc_alloc((size_t)EMB_CUDA_MAX_TOK * (size_t)(max_act_dim / 128) * sizeof(float), &eng->d_x_scales) != PC_OK ||
        pc_alloc((size_t)EMB_CUDA_MAX_TOK * (size_t)eng->intermediate_size, &eng->d_mlp_fp8) != PC_OK ||
        pc_alloc((size_t)EMB_CUDA_MAX_TOK * (size_t)(eng->intermediate_size / 128) * sizeof(float), &eng->d_mlp_scales) != PC_OK ||
        pc_alloc((size_t)EMB_CUDA_MAX_TOK * (size_t)eng->q_dim * sizeof(uint16_t), &eng->d_q) != PC_OK ||
        pc_alloc((size_t)EMB_CUDA_MAX_TOK * (size_t)eng->kv_dim * sizeof(uint16_t), &eng->d_k) != PC_OK ||
        pc_alloc((size_t)EMB_CUDA_MAX_TOK * (size_t)eng->kv_dim * sizeof(uint16_t), &eng->d_v) != PC_OK ||
        pc_alloc(64u * (size_t)eng->intermediate_size * sizeof(uint16_t), &eng->d_gate) != PC_OK ||
        pc_alloc(64u * (size_t)eng->intermediate_size * sizeof(uint16_t), &eng->d_up) != PC_OK ||
        pc_alloc((size_t)EMB_CUDA_MAX_BATCH * (size_t)eng->hidden_size * sizeof(float), &eng->d_pooled) != PC_OK) {
        emb_set_err(err, errcap, "CUDA workspace allocation failed");
        return -1;
    }
    pc_sync();

    /* Numerical self-test:
       1) Verify 32x64 Tensor Core m16n8k32.e4m3 small-batch kernel (n_tok = 8) >= 0.980 vs CPU FP8.
       2) Verify 128x128 Tensor Core m16n8k32.e4m3 large-batch kernel (n_tok = 72 > 64) >= 0.980 vs CPU FP8. */
    {
        int32_t test_ids[72], test_pos[72], offs8[2] = {0, 8}, offs72[2] = {0, 72};
        for (int i = 0; i < 72; i++) { test_ids[i] = (i * 13 + 7) % eng->vocab_size; test_pos[i] = i; }
        float *gpu_out = (float *)calloc((size_t)eng->hidden_size, sizeof(float));
        float *cpu_out = (float *)calloc((size_t)eng->hidden_size, sizeof(float));
        eng->cuda_ready = 1;
        if (run_cuda_fp8_forward(eng, eng->stream_batch, test_ids, test_pos, offs8, 1, 8, gpu_out) != 0 ||
            run_cpu_forward(eng, test_ids, test_pos, offs8, 1, 8, 1, cpu_out) != 0) {
            free(gpu_out); free(cpu_out);
            eng->cuda_ready = 0;
            emb_set_err(err, errcap, "CUDA FP8 32x64 Tensor Core startup self-test launch failed");
            return -1;
        }
        coax_v_f32 vg8 = { gpu_out, eng->hidden_size };
        coax_v_f32 vc8 = { cpu_out, eng->hidden_size };
        double cos_gemv = me_cosine_f32(vg8, vc8, eng->hidden_size);
        if (cos_gemv < 0.980) {
            free(gpu_out); free(cpu_out);
            eng->cuda_ready = 0;
            emb_set_err(err, errcap, "CUDA FP8 32x64 Tensor Core self-test cosine %.6f < 0.980 vs CPU FP8", cos_gemv);
            return -1;
        }
        if (run_cuda_fp8_forward(eng, eng->stream_batch, test_ids, test_pos, offs72, 1, 72, gpu_out) != 0 ||
            run_cpu_forward(eng, test_ids, test_pos, offs72, 1, 72, 1, cpu_out) != 0) {
            free(gpu_out); free(cpu_out);
            eng->cuda_ready = 0;
            emb_set_err(err, errcap, "CUDA FP8 Tensor Core GEMM startup self-test launch failed");
            return -1;
        }
        coax_v_f32 vg72 = { gpu_out, eng->hidden_size };
        coax_v_f32 vc72 = { cpu_out, eng->hidden_size };
        double cos_tc = me_cosine_f32(vg72, vc72, eng->hidden_size);
        free(gpu_out);
        free(cpu_out);
        if (cos_tc < 0.980) {
            eng->cuda_ready = 0;
            emb_set_err(err, errcap, "CUDA FP8 Tensor Core self-test cosine %.6f < 0.980 vs CPU FP8", cos_tc);
            return -1;
        }
    }

    eng->vram_bytes = vram;
    return 0;
}
#endif

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rand_sym(uint64_t *st, float scale) {
    double u = (double)(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)((u * 2.0 - 1.0) * (double)scale);
}

static float mrl_band_gain(int d) {
    if (d < 128) return 1.0f;
    if (d < 256) return 0.32f;
    if (d < 512) return 0.14f;
    return 0.06f;
}

static int init_synthetic_mrl_fixture(PsionicEmbedEngine *eng, int n_layers, char *err, size_t errcap) {
    if (n_layers < 1) n_layers = 2;
    if (n_layers > 12) n_layers = 12;
    snprintf(eng->model_name, sizeof(eng->model_name), "psionic-fp8-matryoshka-fixture-%dl", n_layers);
    snprintf(eng->arch, sizeof(eng->arch), "qwen3");
    eng->is_causal = 1;
    eng->pool_last = 0; /* mean pool so multi-token queries separate cleanly in fixture */
    eng->hidden_size = 1024;
    eng->num_layers = n_layers;
    eng->num_heads = 8;
    eng->num_kv_heads = 4;
    eng->head_dim = 128;
    eng->q_dim = 1024;
    eng->kv_dim = 512;
    eng->intermediate_size = 2048;
    eng->vocab_size = 4096;
    eng->norm_eps = 1e-6f;
    eng->rope_theta = 1000000.0f;

    uint64_t rng = 0x51021c12000042ULL;
    size_t emb_elems = (size_t)eng->vocab_size * (size_t)eng->hidden_size;
    eng->tok_emb_bf16 = (uint16_t *)malloc(emb_elems * sizeof(uint16_t));
    if (!eng->tok_emb_bf16) { emb_set_err(err, errcap, "OOM fixture embeddings"); return -1; }
    float topics[16][1024];
    for (int tp = 0; tp < 16; tp++) {
        for (int d = 0; d < 1024; d++) topics[tp][d] = rand_sym(&rng, mrl_band_gain(d));
    }
    for (int v = 0; v < eng->vocab_size; v++) {
        int t0 = v & 15;
        int t1 = (v >> 4) & 15;
        float w1 = 0.25f + 0.05f * (float)(v % 7);
        for (int d = 0; d < eng->hidden_size; d++) {
            float g = mrl_band_gain(d);
            float val = 0.70f * topics[t0][d] + w1 * topics[t1][d] + rand_sym(&rng, 0.20f * g);
            eng->tok_emb_bf16[(size_t)v * 1024u + (size_t)d] = f32_to_bf16_rne(val);
        }
    }
    eng->weight_bytes += emb_elems * sizeof(uint16_t);

    eng->final_norm_w = (float *)malloc(1024u * sizeof(float));
    for (int d = 0; d < 1024; d++) eng->final_norm_w[d] = mrl_band_gain(d);

    eng->rope_cos = (float *)malloc(8192u * 64u * sizeof(float));
    eng->rope_sin = (float *)malloc(8192u * 64u * sizeof(float));
    build_neox_rope(eng->rope_cos, eng->rope_sin, 8192, 128, eng->rope_theta);

    float *buf = (float *)malloc(2048u * 1024u * sizeof(float));
    for (int l = 0; l < n_layers; l++) {
        EmbLayer *ly = &eng->layers[l];
        ly->ln1_w = (float *)malloc(1024u * sizeof(float));
        ly->ln2_w = (float *)malloc(1024u * sizeof(float));
        ly->q_norm_w = (float *)malloc(128u * sizeof(float));
        ly->k_norm_w = (float *)malloc(128u * sizeof(float));
        for (int d = 0; d < 1024; d++) { ly->ln1_w[d] = 1.0f; ly->ln2_w[d] = 1.0f; }
        for (int d = 0; d < 128; d++) { ly->q_norm_w[d] = 1.0f; ly->k_norm_w[d] = 1.0f; }

        float sc_attn = 0.025f;
        for (size_t i = 0; i < 1024u * 1024u; i++) buf[i] = rand_sym(&rng, sc_attn);
        init_linear_from_f32(&ly->q, buf, 1024, 1024, &eng->weight_bytes);
        for (size_t i = 0; i < 512u * 1024u; i++) buf[i] = rand_sym(&rng, sc_attn);
        init_linear_from_f32(&ly->k, buf, 512, 1024, &eng->weight_bytes);
        for (size_t i = 0; i < 512u * 1024u; i++) buf[i] = rand_sym(&rng, sc_attn);
        init_linear_from_f32(&ly->v, buf, 512, 1024, &eng->weight_bytes);
        for (int r = 0; r < 1024; r++) {
            float rg = sc_attn * mrl_band_gain(r);
            for (int c = 0; c < 1024; c++) buf[r * 1024 + c] = rand_sym(&rng, rg);
        }
        init_linear_from_f32(&ly->o, buf, 1024, 1024, &eng->weight_bytes);

        for (size_t i = 0; i < 2048u * 1024u; i++) buf[i] = rand_sym(&rng, 0.03f);
        init_linear_from_f32(&ly->gate, buf, 2048, 1024, &eng->weight_bytes);
        for (size_t i = 0; i < 2048u * 1024u; i++) buf[i] = rand_sym(&rng, 0.03f);
        init_linear_from_f32(&ly->up, buf, 2048, 1024, &eng->weight_bytes);
        for (int r = 0; r < 1024; r++) {
            float rg = 0.025f * mrl_band_gain(r);
            for (int c = 0; c < 2048; c++) buf[r * 2048 + c] = rand_sym(&rng, rg);
        }
        init_linear_from_f32(&ly->down, buf, 1024, 2048, &eng->weight_bytes);
    }
    free(buf);
    eng->tok = emb_tok_load(NULL, eng->vocab_size);
    return 0;
}

PsionicEmbedEngine *psionic_embed_open(
    const char *model_dir,
    int use_fp8,
    int init_mrl_fixture_layers,
    char *err,
    size_t errcap
) {
    ensure_e4m3_lut();
    PsionicEmbedEngine *eng = (PsionicEmbedEngine *)calloc(1, sizeof(PsionicEmbedEngine));
    if (!eng) return NULL;
    pthread_mutex_init(&eng->gpu_mu, NULL);
    eng->use_fp8 = use_fp8 ? 1 : 0;
#if defined(__APPLE__)
    snprintf(eng->backend, sizeof(eng->backend), "accelerate-cpu");
    snprintf(eng->device_name, sizeof(eng->device_name), "Apple Silicon AMX");
#else
    snprintf(eng->backend, sizeof(eng->backend), "cpu");
    snprintf(eng->device_name, sizeof(eng->device_name), "Host CPU");
#endif

    if (init_mrl_fixture_layers > 0 && (!model_dir || !model_dir[0])) {
        if (init_synthetic_mrl_fixture(eng, init_mrl_fixture_layers, err, errcap) != 0) {
            psionic_embed_close(eng);
            return NULL;
        }
#if defined(PSIONIC_EMBED_CUDA)
        char cu_err[256] = {0};
        (void)init_cuda_backend(eng, cu_err, sizeof(cu_err));
#endif
        return eng;
    }

    if (!model_dir || !model_dir[0]) {
        emb_set_err(err, errcap, "model_dir required (or pass --init-mrl-fixture)");
        psionic_embed_close(eng);
        return NULL;
    }

    char cfg_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
    size_t clen = 0;
    uint8_t *craw = read_file_bytes(cfg_path, &clen);
    if (!craw) {
        emb_set_err(err, errcap, "missing %s", cfg_path);
        psionic_embed_close(eng);
        return NULL;
    }
    const char *cs = (const char *)craw, *ce = cs + clen;
    char *mtype = json_get_str(cs, ce, "model_type");
    snprintf(eng->arch, sizeof(eng->arch), "%s", mtype ? mtype : "qwen3");
    free(mtype);

    const char *slash = strrchr(model_dir, '/');
    snprintf(eng->model_name, sizeof(eng->model_name), "%s", (slash && slash[1]) ? (slash + 1) : model_dir);

    eng->hidden_size = (int)json_get_num(cs, ce, "hidden_size", 1024.0);
    eng->num_layers = (int)json_get_num(cs, ce, "num_hidden_layers", 28.0);
    eng->num_heads = (int)json_get_num(cs, ce, "num_attention_heads", 16.0);
    eng->num_kv_heads = (int)json_get_num(cs, ce, "num_key_value_heads", (double)eng->num_heads);
    eng->head_dim = (int)json_get_num(cs, ce, "head_dim", (double)(eng->hidden_size / eng->num_heads));
    eng->intermediate_size = (int)json_get_num(cs, ce, "intermediate_size", (double)(eng->hidden_size * 3));
    eng->vocab_size = (int)json_get_num(cs, ce, "vocab_size", 151669.0);
    eng->norm_eps = (float)json_get_num(cs, ce, "rms_norm_eps", json_get_num(cs, ce, "layer_norm_eps", 1e-6));
    eng->rope_theta = (float)json_get_num(cs, ce, "rope_theta", 1000000.0);
    eng->is_causal = (strcmp(eng->arch, "bert") == 0 || strcmp(eng->arch, "xlm-roberta") == 0) ? 0 : 1;
    eng->pool_last = eng->is_causal ? 1 : 0;
    free(craw);

    if (eng->num_layers <= 0 || eng->num_layers > EMB_MAX_LAYERS || (eng->hidden_size % 128) != 0) {
        emb_set_err(err, errcap, "unsupported shape layers=%d hidden=%d", eng->num_layers, eng->hidden_size);
        psionic_embed_close(eng);
        return NULL;
    }

    EmbStBundle st;
    if (emb_st_open_dir(&st, model_dir, err, errcap) != 0) {
        psionic_embed_close(eng);
        return NULL;
    }

    const EmbStTensor *te = emb_st_find(&st, "model.embed_tokens.weight");
    if (!te) te = emb_st_find(&st, "embed_tokens.weight");
    if (!te) te = emb_st_find(&st, "embeddings.word_embeddings.weight");
    if (!te) te = emb_st_find(&st, "bert.embeddings.word_embeddings.weight");
    if (!te || te->ndim != 2) {
        emb_st_close(&st);
        emb_set_err(err, errcap, "missing token embeddings tensor");
        psionic_embed_close(eng);
        return NULL;
    }
    eng->vocab_size = (int)te->shape[0];
    eng->hidden_size = (int)te->shape[1];
    size_t te_elems = (size_t)eng->vocab_size * (size_t)eng->hidden_size;
    eng->tok_emb_bf16 = (uint16_t *)malloc(te_elems * sizeof(uint16_t));
    if (te->dtype == EMB_ST_BF16) {
        memcpy(eng->tok_emb_bf16, st.shards[te->shard_idx].mapped + te->data_offset, te_elems * sizeof(uint16_t));
    } else {
        float *tmp = (float *)malloc(te_elems * sizeof(float));
        emb_st_read_f32(&st, te, tmp, te_elems);
        for (size_t i = 0; i < te_elems; i++) eng->tok_emb_bf16[i] = f32_to_bf16_rne(tmp[i]);
        free(tmp);
    }
    eng->weight_bytes += te_elems * sizeof(uint16_t);

    /* Inspect layer 0 q_proj / k_proj shapes for exact q_dim, kv_dim, head_dim */
    const EmbStTensor *tq0 = emb_st_find(&st, "model.layers.0.self_attn.q_proj.weight");
    const char *pfx = "model.layers";
    if (!tq0) { tq0 = emb_st_find(&st, "layers.0.self_attn.q_proj.weight"); pfx = "layers"; }
    if (!tq0 || tq0->ndim != 2) {
        emb_st_close(&st);
        emb_set_err(err, errcap, "missing self_attn.q_proj.weight");
        psionic_embed_close(eng);
        return NULL;
    }
    eng->q_dim = (int)tq0->shape[0];
    eng->head_dim = eng->q_dim / eng->num_heads;
    char nm[192];
    snprintf(nm, sizeof(nm), "%s.0.self_attn.k_proj.weight", pfx);
    const EmbStTensor *tk0 = emb_st_find(&st, nm);
    if (!tk0) { emb_st_close(&st); psionic_embed_close(eng); return NULL; }
    eng->kv_dim = (int)tk0->shape[0];
    eng->num_kv_heads = eng->kv_dim / eng->head_dim;

    snprintf(nm, sizeof(nm), "%s.0.mlp.gate_proj.weight", pfx);
    const EmbStTensor *tg0 = emb_st_find(&st, nm);
    if (tg0 && tg0->ndim == 2) eng->intermediate_size = (int)tg0->shape[0];

    eng->rope_cos = (float *)malloc(8192u * (size_t)(eng->head_dim / 2) * sizeof(float));
    eng->rope_sin = (float *)malloc(8192u * (size_t)(eng->head_dim / 2) * sizeof(float));
    build_neox_rope(eng->rope_cos, eng->rope_sin, 8192, eng->head_dim, eng->rope_theta);

    for (int l = 0; l < eng->num_layers; l++) {
        EmbLayer *ly = &eng->layers[l];
        snprintf(nm, sizeof(nm), "%s.%d.input_layernorm.weight", pfx, l);
        ly->ln1_w = load_st_vec_opt(&st, nm, eng->hidden_size);
        snprintf(nm, sizeof(nm), "%s.%d.post_attention_layernorm.weight", pfx, l);
        ly->ln2_w = load_st_vec_opt(&st, nm, eng->hidden_size);
        snprintf(nm, sizeof(nm), "%s.%d.self_attn.q_norm.weight", pfx, l);
        ly->q_norm_w = load_st_vec_opt(&st, nm, eng->head_dim);
        snprintf(nm, sizeof(nm), "%s.%d.self_attn.k_norm.weight", pfx, l);
        ly->k_norm_w = load_st_vec_opt(&st, nm, eng->head_dim);

        snprintf(nm, sizeof(nm), "%s.%d.self_attn.q_proj.weight", pfx, l);
        if (load_st_linear(&st, nm, &ly->q, &eng->weight_bytes, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "%s.%d.self_attn.k_proj.weight", pfx, l);
        if (load_st_linear(&st, nm, &ly->k, &eng->weight_bytes, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "%s.%d.self_attn.v_proj.weight", pfx, l);
        if (load_st_linear(&st, nm, &ly->v, &eng->weight_bytes, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "%s.%d.self_attn.o_proj.weight", pfx, l);
        if (load_st_linear(&st, nm, &ly->o, &eng->weight_bytes, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "%s.%d.mlp.gate_proj.weight", pfx, l);
        if (load_st_linear(&st, nm, &ly->gate, &eng->weight_bytes, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "%s.%d.mlp.up_proj.weight", pfx, l);
        if (load_st_linear(&st, nm, &ly->up, &eng->weight_bytes, err, errcap) != 0) goto fail_st;
        snprintf(nm, sizeof(nm), "%s.%d.mlp.down_proj.weight", pfx, l);
        if (load_st_linear(&st, nm, &ly->down, &eng->weight_bytes, err, errcap) != 0) goto fail_st;
    }

    eng->final_norm_w = load_st_vec_opt(&st, "model.norm.weight", eng->hidden_size);
    if (!eng->final_norm_w) eng->final_norm_w = load_st_vec_opt(&st, "norm.weight", eng->hidden_size);
    emb_st_close(&st);

    eng->tok = emb_tok_load(model_dir, eng->vocab_size);

#if defined(PSIONIC_EMBED_CUDA)
    if (eng->use_fp8) {
        char cu_err[256] = {0};
        if (init_cuda_backend(eng, cu_err, sizeof(cu_err)) != 0) {
            fprintf(stderr, "psionic-embed-serve: CUDA init note (%s); using CPU FP8 fallback\n", cu_err);
        }
    }
#endif
    return eng;

fail_st:
    emb_st_close(&st);
    psionic_embed_close(eng);
    return NULL;
}

void psionic_embed_close(PsionicEmbedEngine *eng) {
    if (!eng) return;
#if defined(PSIONIC_EMBED_CUDA)
    if (eng->d_tok_emb_bf16) pc_free(eng->d_tok_emb_bf16);
    if (eng->d_final_norm_w) pc_free(eng->d_final_norm_w);
    if (eng->d_rope_cos) pc_free(eng->d_rope_cos);
    if (eng->d_rope_sin) pc_free(eng->d_rope_sin);
    if (eng->d_ids) pc_free(eng->d_ids);
    if (eng->d_pos) pc_free(eng->d_pos);
    if (eng->d_seq_offs) pc_free(eng->d_seq_offs);
    if (eng->d_x) pc_free(eng->d_x);
    if (eng->d_x_fp8) pc_free(eng->d_x_fp8);
    if (eng->d_x_scales) pc_free(eng->d_x_scales);
    if (eng->d_mlp_fp8) pc_free(eng->d_mlp_fp8);
    if (eng->d_mlp_scales) pc_free(eng->d_mlp_scales);
    if (eng->d_q) pc_free(eng->d_q);
    if (eng->d_k) pc_free(eng->d_k);
    if (eng->d_v) pc_free(eng->d_v);
    if (eng->d_gate) pc_free(eng->d_gate);
    if (eng->d_up) pc_free(eng->d_up);
    if (eng->d_pooled) pc_free(eng->d_pooled);
    for (int l = 0; l < eng->num_layers; l++) {
        EmbLayer *ly = &eng->layers[l];
        if (ly->d_ln1_w) pc_free(ly->d_ln1_w);
        if (ly->d_ln2_w) pc_free(ly->d_ln2_w);
        if (ly->d_q_norm_w) pc_free(ly->d_q_norm_w);
        if (ly->d_k_norm_w) pc_free(ly->d_k_norm_w);
    }
    if (eng->stream_interactive) pc_destroy_stream(eng->stream_interactive);
    if (eng->stream_batch) pc_destroy_stream(eng->stream_batch);
    if (eng->cu_mod) pc_unload(eng->cu_mod);
#endif
    for (int l = 0; l < eng->num_layers; l++) {
        EmbLayer *ly = &eng->layers[l];
        free(ly->ln1_w); free(ly->ln1_b); free(ly->ln2_w); free(ly->ln2_b);
        free(ly->q_norm_w); free(ly->k_norm_w);
        free_linear_w(&ly->q); free_linear_w(&ly->k); free_linear_w(&ly->v); free_linear_w(&ly->o);
        free_linear_w(&ly->gate); free_linear_w(&ly->up); free_linear_w(&ly->down);
    }
    free(eng->tok_emb_bf16);
    free(eng->pos_emb_f32);
    free(eng->emb_ln_w);
    free(eng->emb_ln_b);
    free(eng->final_norm_w);
    free(eng->final_norm_b);
    free(eng->rope_cos);
    free(eng->rope_sin);
    emb_tok_free(eng->tok);
    pthread_mutex_destroy(&eng->gpu_mu);
    free(eng);
}

void psionic_embed_get_info(const PsionicEmbedEngine *eng, PsionicEmbedInfo *out_info) {
    memset(out_info, 0, sizeof(*out_info));
    if (!eng) return;
    snprintf(out_info->model_name, sizeof(out_info->model_name), "%s", eng->model_name);
    snprintf(out_info->arch, sizeof(out_info->arch), "%s", eng->arch);
    snprintf(out_info->backend, sizeof(out_info->backend), "%s", eng->backend);
    snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", eng->device_name);
    snprintf(out_info->dtype, sizeof(out_info->dtype), "%s", eng->use_fp8 ? "fp8_e4m3" : "bf16");
    out_info->hidden_size = eng->hidden_size;
    out_info->num_layers = eng->num_layers;
    out_info->num_heads = eng->num_heads;
    out_info->num_kv_heads = eng->num_kv_heads;
    out_info->head_dim = eng->head_dim;
    out_info->intermediate_size = eng->intermediate_size;
    out_info->vocab_size = eng->vocab_size;
    out_info->cuda_sm = eng->cuda_sm;
    out_info->fp8_tensor_core = eng->fp8_tensor_core;
    out_info->weight_bytes = eng->weight_bytes;
    out_info->vram_bytes = eng->vram_bytes;
}

static int encode_packed_internal(
    PsionicEmbedEngine *eng,
    const int32_t *flat_ids,
    const int32_t *flat_pos,
    const int32_t *seq_offs,
    int n_seqs,
    int total_tok,
    int target_dim,
    int use_fp8,
    int interactive_stream,
    float *out_vecs,
    char *err,
    size_t errcap
) {
    if (!me_valid_dim(target_dim, eng->hidden_size)) {
        emb_set_err(err, errcap, "unsupported Matryoshka dimension %d (must be 128, 256, 512, or 1024 <= %d)",
                    target_dim, eng->hidden_size);
        return -1;
    }
    float *full_vecs = (float *)malloc((size_t)n_seqs * (size_t)eng->hidden_size * sizeof(float));
    if (!full_vecs) return -1;

    int rc = -1;
#if defined(PSIONIC_EMBED_CUDA)
    if (eng->cuda_ready && use_fp8 && total_tok <= EMB_CUDA_MAX_TOK) {
        PcStream st = interactive_stream ? eng->stream_interactive : eng->stream_batch;
        rc = run_cuda_fp8_forward(eng, st, flat_ids, flat_pos, seq_offs, n_seqs, total_tok, full_vecs);
    }
#else
    (void)interactive_stream;
#endif
    if (rc != 0) {
        rc = run_cpu_forward(eng, flat_ids, flat_pos, seq_offs, n_seqs, total_tok, use_fp8, full_vecs);
    }
    if (rc != 0) {
        free(full_vecs);
        emb_set_err(err, errcap, "encoder forward pass failed");
        return -1;
    }

    coax_v_f32 v_src = { full_vecs, (int64_t)n_seqs * eng->hidden_size };
    coax_v_f32 v_dst = { out_vecs, (int64_t)n_seqs * target_dim };
    int64_t mrc = me_truncate_l2_norm_f32(v_src, n_seqs, eng->hidden_size, target_dim, v_dst, 0);
    free(full_vecs);
    if (mrc != 0) {
        emb_set_err(err, errcap, "#authority me_truncate_l2_norm_f32 refused output (code %lld)", (long long)mrc);
        return -1;
    }
    return 0;
}

int psionic_embed_encode_texts(
    PsionicEmbedEngine *eng,
    const char *const *texts,
    int n_texts,
    int target_dim,
    int use_fp8_override,
    float *out_vecs,
    int *out_total_tokens,
    char *err,
    size_t errcap
) {
    if (!eng || !texts || n_texts < 1 || n_texts > 512 || !out_vecs) {
        emb_set_err(err, errcap, "invalid encode arguments");
        return -1;
    }
    int use_fp8 = (use_fp8_override >= 0) ? (use_fp8_override ? 1 : 0) : eng->use_fp8;
    int max_per_seq = 2048;
    size_t cap_tok = (size_t)n_texts * (size_t)max_per_seq;
    if (cap_tok < 4096u) cap_tok = 4096u;
    int32_t *flat_ids = (int32_t *)malloc(cap_tok * sizeof(int32_t));
    int32_t *flat_pos = (int32_t *)malloc(cap_tok * sizeof(int32_t));
    int32_t *seq_offs = (int32_t *)malloc((size_t)(n_texts + 1) * sizeof(int32_t));
    int32_t *tmp_ids = (int32_t *)malloc((size_t)max_per_seq * sizeof(int32_t));
    if (!flat_ids || !flat_pos || !seq_offs || !tmp_ids) {
        free(flat_ids); free(flat_pos); free(seq_offs); free(tmp_ids);
        return -1;
    }

    int total_tok = 0;
    seq_offs[0] = 0;
    for (int i = 0; i < n_texts; i++) {
        int n = emb_tokenize(eng->tok, texts[i] ? texts[i] : "", eng->pool_last, tmp_ids, max_per_seq);
        if (n < 0) n = 0;
        if (n > max_per_seq) n = max_per_seq;
        memcpy(flat_ids + total_tok, tmp_ids, (size_t)n * sizeof(int32_t));
        for (int j = 0; j < n; j++) {
            flat_pos[total_tok + j] = j;
        }
        total_tok += n;
        seq_offs[i + 1] = total_tok;
    }
    free(tmp_ids);
    if (out_total_tokens) *out_total_tokens = total_tok;

    /* Chunk into <= EMB_CUDA_MAX_TOK waves if total_tok is huge */
    int rc = 0;
    int s_cur = 0;
    while (s_cur < n_texts) {
        int s_end = s_cur;
        while (s_end < n_texts && (seq_offs[s_end + 1] - seq_offs[s_cur]) <= EMB_CUDA_MAX_TOK) {
            s_end++;
        }
        if (s_end == s_cur) s_end = s_cur + 1;
        int sub_n = s_end - s_cur;
        int base_tok = seq_offs[s_cur];
        int sub_tok = seq_offs[s_end] - base_tok;
        int32_t sub_offs[513];
        for (int k = 0; k <= sub_n; k++) sub_offs[k] = seq_offs[s_cur + k] - base_tok;
        rc = encode_packed_internal(
            eng,
            flat_ids + base_tok,
            flat_pos + base_tok,
            sub_offs,
            sub_n,
            sub_tok,
            target_dim,
            use_fp8,
            (n_texts <= 8 && total_tok <= 2048) ? 1 : 0,
            out_vecs + (size_t)s_cur * (size_t)target_dim,
            err,
            errcap
        );
        if (rc != 0) break;
        s_cur = s_end;
    }

    free(flat_ids);
    free(flat_pos);
    free(seq_offs);
    return rc;
}

#ifndef PSIONIC_EMBED_LIB_ONLY
/* ============================================================================
 * Resident Dual-Queue OpenAI-Compatible HTTP Server + --eval-parity CLI
 * ============================================================================ */

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int sig) { (void)sig; g_stop = 1; }

typedef struct EmbedJob {
    int32_t *ids;
    int32_t *pos;
    int32_t *seq_offs;
    int n_seqs;
    int total_tok;
    int target_dim;
    float *out_vecs;
    int status;
    char err[256];
    int done;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    struct EmbedJob *next;
} EmbedJob;

typedef struct {
    PsionicEmbedEngine *eng;
    pthread_mutex_t q_mu;
    pthread_cond_t cv_interactive;
    pthread_cond_t cv_batch;
    EmbedJob *int_head, *int_tail;
    int int_depth;
    EmbedJob *bat_head, *bat_tail;
    int bat_depth;

    pthread_mutex_t stats_mu;
    uint64_t interactive_reqs;
    uint64_t interactive_tokens;
    uint64_t batch_reqs;
    uint64_t batch_tokens;
    double interactive_lat_ring[256];
    int interactive_lat_cnt;
    int interactive_lat_pos;
    double last_batch_tok_per_sec;
    double peak_batch_tok_per_sec;
} EmbedServerState;

static int cmp_dbl_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double calc_ring_percentile(const double *ring, int cnt, double pct) {
    if (cnt <= 0) return 0.0;
    double tmp[256];
    int n = cnt > 256 ? 256 : cnt;
    memcpy(tmp, ring, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_dbl_asc);
    double rank = (pct / 100.0) * (double)(n - 1);
    int lo = (int)floor(rank);
    int hi = (int)ceil(rank);
    double w = rank - (double)lo;
    return tmp[lo] * (1.0 - w) + tmp[hi] * w;
}

static void *interactive_worker_main(void *arg) {
    EmbedServerState *st = (EmbedServerState *)arg;
    while (!g_stop) {
        pthread_mutex_lock(&st->q_mu);
        while (!st->int_head && !g_stop) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 50 * 1000 * 1000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            pthread_cond_timedwait(&st->cv_interactive, &st->q_mu, &ts);
        }
        EmbedJob *job = st->int_head;
        if (job) {
            st->int_head = job->next;
            if (!st->int_head) st->int_tail = NULL;
            st->int_depth--;
        }
        pthread_mutex_unlock(&st->q_mu);
        if (!job) continue;

        double t0 = emb_now_ms();
        job->status = encode_packed_internal(
            st->eng, job->ids, job->pos, job->seq_offs,
            job->n_seqs, job->total_tok, job->target_dim,
            st->eng->use_fp8, 1, job->out_vecs, job->err, sizeof(job->err)
        );
        double dt = emb_now_ms() - t0;

        pthread_mutex_lock(&st->stats_mu);
        st->interactive_reqs++;
        st->interactive_tokens += (uint64_t)job->total_tok;
        st->interactive_lat_ring[st->interactive_lat_pos] = dt;
        st->interactive_lat_pos = (st->interactive_lat_pos + 1) & 255;
        if (st->interactive_lat_cnt < 256) st->interactive_lat_cnt++;
        pthread_mutex_unlock(&st->stats_mu);

        pthread_mutex_lock(&job->mu);
        job->done = 1;
        pthread_cond_signal(&job->cv);
        pthread_mutex_unlock(&job->mu);
    }
    return NULL;
}

static void *batch_worker_main(void *arg) {
    EmbedServerState *st = (EmbedServerState *)arg;
    while (!g_stop) {
        pthread_mutex_lock(&st->q_mu);
        while (!st->bat_head && !g_stop) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 50 * 1000 * 1000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            pthread_cond_timedwait(&st->cv_batch, &st->q_mu, &ts);
        }
        /* Yield immediately if interactive_rag has queued work so interactive P95 never stalls! */
        while (st->int_head && !g_stop) {
            pthread_mutex_unlock(&st->q_mu);
            struct timespec yts = { 0, 200 * 1000L }; /* 0.2 ms yield */
            nanosleep(&yts, NULL);
            pthread_mutex_lock(&st->q_mu);
        }
        /* Coalesce up to 64 queued batch jobs (<= EMB_CUDA_MAX_TOK total tokens) */
        EmbedJob *jobs[64];
        int nj = 0;
        int coalesced_toks = 0;
        int coalesced_seqs = 0;
        int common_dim = st->bat_head ? st->bat_head->target_dim : 1024;
        while (st->bat_head && nj < 64) {
            EmbedJob *cand = st->bat_head;
            if (nj > 0 && (cand->target_dim != common_dim ||
                coalesced_toks + cand->total_tok > EMB_CUDA_MAX_TOK ||
                coalesced_seqs + cand->n_seqs > EMB_CUDA_MAX_BATCH)) {
                break;
            }
            st->bat_head = cand->next;
            if (!st->bat_head) st->bat_tail = NULL;
            st->bat_depth--;
            jobs[nj++] = cand;
            coalesced_toks += cand->total_tok;
            coalesced_seqs += cand->n_seqs;
        }
        pthread_mutex_unlock(&st->q_mu);
        if (nj == 0) continue;

        double t0 = emb_now_ms();
        if (nj == 1 && jobs[0]->total_tok <= EMB_CUDA_MAX_TOK) {
            jobs[0]->status = encode_packed_internal(
                st->eng, jobs[0]->ids, jobs[0]->pos, jobs[0]->seq_offs,
                jobs[0]->n_seqs, jobs[0]->total_tok, jobs[0]->target_dim,
                st->eng->use_fp8, 0, jobs[0]->out_vecs, jobs[0]->err, sizeof(jobs[0]->err)
            );
        } else if (coalesced_toks <= EMB_CUDA_MAX_TOK) {
            int32_t *c_ids = (int32_t *)malloc((size_t)coalesced_toks * sizeof(int32_t));
            int32_t *c_pos = (int32_t *)malloc((size_t)coalesced_toks * sizeof(int32_t));
            int32_t *c_offs = (int32_t *)malloc((size_t)(coalesced_seqs + 1) * sizeof(int32_t));
            float *c_out = (float *)malloc((size_t)coalesced_seqs * (size_t)common_dim * sizeof(float));
            int tok_cur = 0, seq_cur = 0;
            c_offs[0] = 0;
            for (int j = 0; j < nj; j++) {
                memcpy(c_ids + tok_cur, jobs[j]->ids, (size_t)jobs[j]->total_tok * sizeof(int32_t));
                memcpy(c_pos + tok_cur, jobs[j]->pos, (size_t)jobs[j]->total_tok * sizeof(int32_t));
                for (int s = 0; s < jobs[j]->n_seqs; s++) {
                    seq_cur++;
                    c_offs[seq_cur] = tok_cur + jobs[j]->seq_offs[s + 1];
                }
                tok_cur += jobs[j]->total_tok;
            }
            char cerr[256] = {0};
            int crc = encode_packed_internal(
                st->eng, c_ids, c_pos, c_offs, coalesced_seqs, coalesced_toks,
                common_dim, st->eng->use_fp8, 0, c_out, cerr, sizeof(cerr)
            );
            int out_seq = 0;
            for (int j = 0; j < nj; j++) {
                jobs[j]->status = crc;
                if (crc == 0) {
                    memcpy(jobs[j]->out_vecs, c_out + (size_t)out_seq * (size_t)common_dim,
                           (size_t)jobs[j]->n_seqs * (size_t)common_dim * sizeof(float));
                } else {
                    snprintf(jobs[j]->err, sizeof(jobs[j]->err), "%s", cerr);
                }
                out_seq += jobs[j]->n_seqs;
            }
            free(c_ids); free(c_pos); free(c_offs); free(c_out);
        } else {
            /* Oversized single job: chunk into <= EMB_CUDA_MAX_TOK sub-batches, yielding to interactive between chunks */
            EmbedJob *jb = jobs[0];
            jb->status = 0;
            int s_cur = 0;
            while (s_cur < jb->n_seqs) {
                pthread_mutex_lock(&st->q_mu);
                int has_int = (st->int_head != NULL);
                pthread_mutex_unlock(&st->q_mu);
                if (has_int) {
                    struct timespec yts = { 0, 200 * 1000L };
                    nanosleep(&yts, NULL);
                }
                int s_end = s_cur;
                while (s_end < jb->n_seqs && (jb->seq_offs[s_end + 1] - jb->seq_offs[s_cur]) <= EMB_CUDA_MAX_TOK) s_end++;
                if (s_end == s_cur) s_end = s_cur + 1;
                int sub_n = s_end - s_cur;
                int base_tok = jb->seq_offs[s_cur];
                int sub_tok = jb->seq_offs[s_end] - base_tok;
                int32_t sub_offs[513];
                for (int k = 0; k <= sub_n; k++) sub_offs[k] = jb->seq_offs[s_cur + k] - base_tok;
                if (encode_packed_internal(
                        st->eng, jb->ids + base_tok, jb->pos + base_tok, sub_offs,
                        sub_n, sub_tok, jb->target_dim, st->eng->use_fp8, 0,
                        jb->out_vecs + (size_t)s_cur * (size_t)jb->target_dim, jb->err, sizeof(jb->err)) != 0) {
                    jb->status = -1;
                    break;
                }
                s_cur = s_end;
            }
        }
        double dt_sec = (emb_now_ms() - t0) / 1000.0;
        if (dt_sec < 1e-6) dt_sec = 1e-6;
        double tps = (double)coalesced_toks / dt_sec;

        pthread_mutex_lock(&st->stats_mu);
        st->batch_reqs += (uint64_t)nj;
        st->batch_tokens += (uint64_t)coalesced_toks;
        st->last_batch_tok_per_sec = tps;
        if (tps > st->peak_batch_tok_per_sec) st->peak_batch_tok_per_sec = tps;
        pthread_mutex_unlock(&st->stats_mu);

        for (int j = 0; j < nj; j++) {
            pthread_mutex_lock(&jobs[j]->mu);
            jobs[j]->done = 1;
            pthread_cond_signal(&jobs[j]->cv);
            pthread_mutex_unlock(&jobs[j]->mu);
        }
    }
    return NULL;
}

/* ---- HTTP Socket & Base64 Helpers ---- */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} EmbStrBuf;

static void esb_append(EmbStrBuf *b, const char *s, size_t n) {
    if (b->len + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 4096;
        while (nc < b->len + n + 1) nc *= 2;
        b->data = (char *)realloc(b->data, nc);
        b->cap = nc;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void esb_addf(EmbStrBuf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need > 0) {
        if (b->len + (size_t)need + 1 > b->cap) {
            size_t nc = b->cap ? b->cap * 2 : 4096;
            while (nc < b->len + (size_t)need + 1) nc *= 2;
            b->data = (char *)realloc(b->data, nc);
            b->cap = nc;
        }
        vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap2);
        b->len += (size_t)need;
    }
    va_end(ap2);
}

static void esb_b64_f32(EmbStrBuf *b, const float *vals, int count) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const uint8_t *src = (const uint8_t *)vals;
    size_t len = (size_t)count * sizeof(float);
    size_t out_len = ((len + 2) / 3) * 4;
    if (b->len + out_len + 4 > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 4096;
        while (nc < b->len + out_len + 4) nc *= 2;
        b->data = (char *)realloc(b->data, nc);
        b->cap = nc;
    }
    char *dst = b->data + b->len;
    size_t j = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t a = src[i];
        uint32_t c = (i + 1 < len) ? src[i + 1] : 0;
        uint32_t d = (i + 2 < len) ? src[i + 2] : 0;
        uint32_t t = (a << 16) | (c << 8) | d;
        dst[j++] = tbl[(t >> 18) & 63];
        dst[j++] = tbl[(t >> 12) & 63];
        dst[j++] = (i + 1 < len) ? tbl[(t >> 6) & 63] : '=';
        dst[j++] = (i + 2 < len) ? tbl[t & 63] : '=';
    }
    b->len += j;
    b->data[b->len] = '\0';
}

static int write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t w = send(fd, p + off, len - off, 0);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static void send_http_resp(int fd, int code, const char *status, const char *ctype, const char *extra_hdrs, const char *body, size_t blen) {
    char hdr[1024];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "%s"
        "Connection: close\r\n\r\n",
        code, status, ctype, blen, extra_hdrs ? extra_hdrs : "");
    if (write_all_fd(fd, hdr, (size_t)hlen) == 0 && blen > 0) {
        write_all_fd(fd, body, blen);
    }
}

static void send_json_err(int fd, int code, const char *status, const char *err_code, const char *msg) {
    EmbStrBuf sb = {0};
    esb_addf(&sb, "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\",\"code\":\"%s\"}}", msg, err_code);
    send_http_resp(fd, code, status, "application/json", NULL, sb.data, sb.len);
    free(sb.data);
}

static const char *find_header_ci(const char *hdrs, size_t hdr_len, const char *name) {
    size_t nlen = strlen(name);
    for (size_t i = 0; i + nlen + 2 <= hdr_len; i++) {
        if (hdrs[i] == '\n') {
            size_t s = i + 1;
            int match = 1;
            for (size_t k = 0; k < nlen; k++) {
                if (tolower((unsigned char)hdrs[s + k]) != tolower((unsigned char)name[k])) {
                    match = 0;
                    break;
                }
            }
            if (match && hdrs[s + nlen] == ':') {
                const char *v = hdrs + s + nlen + 1;
                while (*v == ' ' || *v == '\t') v++;
                return v;
            }
        }
    }
    return NULL;
}

static void handle_embed_post(EmbedServerState *st, int fd, const char *hdrs, size_t hdr_len, const char *body, size_t blen) {
    double t_req = emb_now_ms();
    const char *end = body + blen;
    const char *in0 = NULL, *in1 = NULL;
    if (!json_obj_get(body, end, "input", &in0, &in1) || in0 >= in1) {
        send_json_err(fd, 400, "Bad Request", "missing_input", "input field is required");
        return;
    }

    int target_dim = (int)json_get_num(body, end, "dimensions", (double)st->eng->hidden_size);
    if (!me_valid_dim(target_dim, st->eng->hidden_size)) {
        send_json_err(fd, 400, "Bad Request", "invalid_dimensions",
                      "dimensions must be one of {128, 256, 512, 1024} within model hidden_size");
        return;
    }

    char *enc_fmt = json_get_str(body, end, "encoding_format");
    int use_b64 = (enc_fmt && strcmp(enc_fmt, "base64") == 0) ? 1 : 0;
    if (enc_fmt && strcmp(enc_fmt, "float") != 0 && strcmp(enc_fmt, "base64") != 0) {
        free(enc_fmt);
        send_json_err(fd, 400, "Bad Request", "invalid_encoding_format", "encoding_format must be float or base64");
        return;
    }
    free(enc_fmt);

    char *req_model = json_get_str(body, end, "model");
    char *q_str = json_get_str(body, end, "queue");
    int req_q = 0; /* ME_QUEUE_AUTO */
    if (q_str) {
        if (strcmp(q_str, "interactive_rag") == 0) req_q = 1;
        else if (strcmp(q_str, "repo_index_batch") == 0) req_q = 2;
        else {
            free(q_str); free(req_model);
            send_json_err(fd, 400, "Bad Request", "invalid_queue", "queue must be interactive_rag or repo_index_batch");
            return;
        }
        free(q_str);
    } else {
        const char *qh = find_header_ci(hdrs, hdr_len, "X-OpenAgents-Embed-Queue");
        if (!qh) qh = find_header_ci(hdrs, hdr_len, "X-Psionic-Queue");
        if (qh) {
            if (strncasecmp(qh, "interactive_rag", 15) == 0) req_q = 1;
            else if (strncasecmp(qh, "repo_index_batch", 16) == 0) req_q = 2;
        }
    }

    char **texts = NULL;
    int n_texts = 0;
    int cap_texts = 16;
    texts = (char **)calloc((size_t)cap_texts, sizeof(char *));
    const char *p = st_ws(in0, in1);
    if (p < in1 && *p == '"') {
        char *s = json_decode_str(p, in1, NULL);
        if (!s) { free(texts); free(req_model); send_json_err(fd, 400, "Bad Request", "invalid_input", "malformed string input"); return; }
        texts[n_texts++] = s;
    } else if (p < in1 && *p == '[') {
        p = st_ws(p + 1, in1);
        while (p < in1 && *p != ']') {
            if (*p != '"') {
                for (int i = 0; i < n_texts; i++) free(texts[i]);
                free(texts); free(req_model);
                send_json_err(fd, 400, "Bad Request", "invalid_input", "input array elements must be non-empty strings");
                return;
            }
            const char *nx = NULL;
            char *s = json_decode_str(p, in1, &nx);
            if (!s) break;
            if (n_texts >= 512) {
                free(s);
                for (int i = 0; i < n_texts; i++) free(texts[i]);
                free(texts); free(req_model);
                send_json_err(fd, 400, "Bad Request", "batch_too_large", "input batch exceeds maximum 512 items");
                return;
            }
            if (n_texts >= cap_texts) {
                cap_texts *= 2;
                texts = (char **)realloc(texts, (size_t)cap_texts * sizeof(char *));
            }
            texts[n_texts++] = s;
            p = st_ws(nx, in1);
            if (p < in1 && *p == ',') p = st_ws(p + 1, in1);
        }
    } else {
        free(texts); free(req_model);
        send_json_err(fd, 400, "Bad Request", "invalid_input", "input must be a string or array of strings");
        return;
    }

    if (n_texts <= 0) {
        free(texts); free(req_model);
        send_json_err(fd, 400, "Bad Request", "empty_input", "input array must contain at least 1 string");
        return;
    }

    /* Tokenize upfront */
    size_t cap_tok = (size_t)n_texts * 256u + 1024u;
    int32_t *flat_ids = (int32_t *)malloc(cap_tok * sizeof(int32_t));
    int32_t *flat_pos = (int32_t *)malloc(cap_tok * sizeof(int32_t));
    int32_t *seq_offs = (int32_t *)malloc((size_t)(n_texts + 1) * sizeof(int32_t));
    int32_t *tmp_ids = (int32_t *)malloc(2048u * sizeof(int32_t));
    int total_tok = 0;
    seq_offs[0] = 0;
    for (int i = 0; i < n_texts; i++) {
        int n = emb_tokenize(st->eng->tok, texts[i], st->eng->pool_last, tmp_ids, 2048);
        if ((size_t)(total_tok + n) > cap_tok) {
            cap_tok = (size_t)(total_tok + n) * 2u;
            flat_ids = (int32_t *)realloc(flat_ids, cap_tok * sizeof(int32_t));
            flat_pos = (int32_t *)realloc(flat_pos, cap_tok * sizeof(int32_t));
        }
        for (int j = 0; j < n; j++) {
            flat_ids[total_tok + j] = tmp_ids[j];
            flat_pos[total_tok + j] = j;
        }
        total_tok += n;
        seq_offs[i + 1] = total_tok;
        free(texts[i]);
    }
    free(texts);
    free(tmp_ids);

    int64_t q_class = me_classify_queue(req_q, n_texts, total_tok);
    if (q_class < 0) {
        free(flat_ids); free(flat_pos); free(seq_offs); free(req_model);
        send_json_err(fd, 400, "Bad Request", "token_budget_exceeded", "request exceeds 65536 token batch limit");
        return;
    }

    EmbedJob job;
    memset(&job, 0, sizeof(job));
    job.ids = flat_ids;
    job.pos = flat_pos;
    job.seq_offs = seq_offs;
    job.n_seqs = n_texts;
    job.total_tok = total_tok;
    job.target_dim = target_dim;
    job.out_vecs = (float *)malloc((size_t)n_texts * (size_t)target_dim * sizeof(float));
    pthread_mutex_init(&job.mu, NULL);
    pthread_cond_init(&job.cv, NULL);

    pthread_mutex_lock(&st->q_mu);
    if (q_class == 1) {
        if (st->int_tail) st->int_tail->next = &job;
        else st->int_head = &job;
        st->int_tail = &job;
        st->int_depth++;
        pthread_cond_signal(&st->cv_interactive);
    } else {
        if (st->bat_tail) st->bat_tail->next = &job;
        else st->bat_head = &job;
        st->bat_tail = &job;
        st->bat_depth++;
        pthread_cond_signal(&st->cv_batch);
    }
    pthread_mutex_unlock(&st->q_mu);

    pthread_mutex_lock(&job.mu);
    while (!job.done) pthread_cond_wait(&job.cv, &job.mu);
    pthread_mutex_unlock(&job.mu);
    pthread_mutex_destroy(&job.mu);
    pthread_cond_destroy(&job.cv);

    free(flat_ids);
    free(flat_pos);
    free(seq_offs);

    if (job.status != 0) {
        free(job.out_vecs);
        free(req_model);
        send_json_err(fd, 500, "Internal Server Error", "embed_failed", job.err[0] ? job.err : "forward failed");
        return;
    }

    double lat_ms = emb_now_ms() - t_req;
    const char *q_label = (q_class == 1) ? "interactive_rag" : "repo_index_batch";
    const char *dtype_label = st->eng->use_fp8 ? "fp8_e4m3" : "bf16";
    const char *m_label = (req_model && req_model[0]) ? req_model : st->eng->model_name;

    EmbStrBuf sb = {0};
    esb_addf(&sb, "{\"object\":\"list\",\"data\":[");
    for (int i = 0; i < n_texts; i++) {
        if (i > 0) esb_append(&sb, ",", 1);
        esb_addf(&sb, "{\"object\":\"embedding\",\"index\":%d,\"embedding\":", i);
        const float *vec = job.out_vecs + (size_t)i * (size_t)target_dim;
        if (use_b64) {
            esb_append(&sb, "\"", 1);
            esb_b64_f32(&sb, vec, target_dim);
            esb_append(&sb, "\"", 1);
        } else {
            size_t need = sb.len + (size_t)target_dim * 20u + 8u;
            if (need > sb.cap) {
                size_t nc = sb.cap ? sb.cap * 2u : 4096u;
                while (nc < need) nc *= 2u;
                sb.data = (char *)realloc(sb.data, nc);
                sb.cap = nc;
            }
            sb.data[sb.len++] = '[';
            for (int d = 0; d < target_dim; d++) {
                if (d > 0) sb.data[sb.len++] = ',';
                int n = snprintf(sb.data + sb.len, 20u, "%.7g", (double)vec[d]);
                if (n > 0) sb.len += (size_t)(n < 20 ? n : 19);
            }
            sb.data[sb.len++] = ']';
            sb.data[sb.len] = '\0';
        }
        esb_append(&sb, "}", 1);
    }
    esb_addf(&sb,
        "],\"model\":\"%s\",\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d},"
        "\"psionic\":{\"dtype\":\"%s\",\"dimensions\":%d,\"queue\":\"%s\",\"latency_ms\":%.3f}}",
        m_label, total_tok, total_tok, dtype_label, target_dim, q_label, lat_ms);

    char xhdr[256];
    snprintf(xhdr, sizeof(xhdr),
        "X-Psionic-Queue: %s\r\n"
        "X-Psionic-Dtype: %s\r\n"
        "X-Psionic-Dimensions: %d\r\n"
        "X-Psionic-Latency-Ms: %.3f\r\n",
        q_label, dtype_label, target_dim, lat_ms);

    send_http_resp(fd, 200, "OK", "application/json", xhdr, sb.data, sb.len);
    free(sb.data);
    free(job.out_vecs);
    free(req_model);
}

static void handle_embed_health(EmbedServerState *st, int fd) {
    PsionicEmbedInfo info;
    psionic_embed_get_info(st->eng, &info);
    pthread_mutex_lock(&st->stats_mu);
    double p50 = calc_ring_percentile(st->interactive_lat_ring, st->interactive_lat_cnt, 50.0);
    double p95 = calc_ring_percentile(st->interactive_lat_ring, st->interactive_lat_cnt, 95.0);
    uint64_t ir = st->interactive_reqs, br = st->batch_reqs;
    double btps = st->peak_batch_tok_per_sec;
    pthread_mutex_unlock(&st->stats_mu);

    pthread_mutex_lock(&st->q_mu);
    int idp = st->int_depth, bdp = st->bat_depth;
    pthread_mutex_unlock(&st->q_mu);

    EmbStrBuf sb = {0};
    esb_addf(&sb,
        "{\"ok\":true,\"status\":\"ready\",\"model\":\"%s\",\"arch\":\"%s\","
        "\"backend\":\"%s\",\"device\":\"%s\",\"dtype\":\"%s\","
        "\"fp8_tensor_core\":%s,\"hidden_size\":%d,\"supported_dimensions\":[128,256,512,1024],"
        "\"queues\":{\"interactive_rag\":{\"depth\":%d,\"requests\":%llu,\"p50_ms\":%.3f,\"p95_ms\":%.3f},"
        "\"repo_index_batch\":{\"depth\":%d,\"requests\":%llu,\"peak_tok_per_sec\":%.1f}},"
        "\"weight_bytes\":%zu,\"vram_bytes\":%zu}",
        info.model_name, info.arch, info.backend, info.device_name, info.dtype,
        info.fp8_tensor_core ? "true" : "false", info.hidden_size,
        idp, (unsigned long long)ir, p50, p95,
        bdp, (unsigned long long)br, btps,
        info.weight_bytes, info.vram_bytes);
    send_http_resp(fd, 200, "OK", "application/json", NULL, sb.data, sb.len);
    free(sb.data);
}

static void handle_embed_metrics(EmbedServerState *st, int fd) {
    pthread_mutex_lock(&st->stats_mu);
    double p95 = calc_ring_percentile(st->interactive_lat_ring, st->interactive_lat_cnt, 95.0);
    uint64_t ir = st->interactive_reqs, it = st->interactive_tokens;
    uint64_t br = st->batch_reqs, bt = st->batch_tokens;
    double btps = st->peak_batch_tok_per_sec;
    pthread_mutex_unlock(&st->stats_mu);

    EmbStrBuf sb = {0};
    esb_addf(&sb,
        "# HELP psionic_embed_requests_total Total embedding requests by queue\n"
        "# TYPE psionic_embed_requests_total counter\n"
        "psionic_embed_requests_total{queue=\"interactive_rag\"} %llu\n"
        "psionic_embed_requests_total{queue=\"repo_index_batch\"} %llu\n"
        "# HELP psionic_embed_tokens_total Total embedded tokens by queue\n"
        "# TYPE psionic_embed_tokens_total counter\n"
        "psionic_embed_tokens_total{queue=\"interactive_rag\"} %llu\n"
        "psionic_embed_tokens_total{queue=\"repo_index_batch\"} %llu\n"
        "# HELP psionic_embed_interactive_p95_ms Rolling P95 latency for interactive_rag queue in ms\n"
        "# TYPE psionic_embed_interactive_p95_ms gauge\n"
        "psionic_embed_interactive_p95_ms %.3f\n"
        "# HELP psionic_embed_batch_peak_tok_per_sec Peak repo_index_batch throughput in tok/s\n"
        "# TYPE psionic_embed_batch_peak_tok_per_sec gauge\n"
        "psionic_embed_batch_peak_tok_per_sec %.1f\n"
        "# HELP psionic_embed_fp8_active Whether FP8 E4M3 weights and dynamic activations are active\n"
        "# TYPE psionic_embed_fp8_active gauge\n"
        "psionic_embed_fp8_active %d\n",
        (unsigned long long)ir, (unsigned long long)br,
        (unsigned long long)it, (unsigned long long)bt,
        p95, btps, st->eng->use_fp8);
    send_http_resp(fd, 200, "OK", "text/plain; version=0.0.4", NULL, sb.data, sb.len);
    free(sb.data);
}

typedef struct {
    EmbedServerState *st;
    int fd;
} EmbedClientArg;

static void *embed_client_thread(void *arg) {
    EmbedClientArg *ca = (EmbedClientArg *)arg;
    int fd = ca->fd;
    EmbedServerState *st = ca->st;
    free(ca);

    struct timeval tv = { 30, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    size_t cap = 65536, len = 0, hdr_off = 0, clen = 0;
    int has_hdr = 0;
    char *req = (char *)malloc(cap);
    if (!req) { close(fd); return NULL; }

    while (len < 16 * 1024 * 1024) {
        if (len + 8192 > cap) {
            cap *= 2;
            req = (char *)realloc(req, cap);
            if (!req) { close(fd); return NULL; }
        }
        ssize_t r = recv(fd, req + len, cap - len - 1, 0);
        if (r <= 0) break;
        len += (size_t)r;
        req[len] = '\0';
        if (!has_hdr) {
            const char *he = strstr(req, "\r\n\r\n");
            if (he) {
                hdr_off = (size_t)(he - req) + 4;
                const char *cl = find_header_ci(req, hdr_off, "Content-Length");
                if (cl) clen = (size_t)strtoull(cl, NULL, 10);
                has_hdr = 1;
            }
        }
        if (has_hdr && (len - hdr_off) >= clen) break;
    }

    if (has_hdr) {
        char method[16] = {0}, path[256] = {0};
        sscanf(req, "%15s %255s", method, path);
        char *q = strchr(path, '?');
        if (q) *q = '\0';
        if (strcmp(method, "OPTIONS") == 0) {
            send_http_resp(fd, 204, "No Content", "text/plain",
                           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                           "Access-Control-Allow-Headers: Content-Type, Authorization, X-OpenAgents-Embed-Queue\r\n",
                           "", 0);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
            handle_embed_health(st, fd);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
            handle_embed_metrics(st, fd);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/embeddings") == 0) {
            handle_embed_post(st, fd, req, hdr_off, req + hdr_off, len - hdr_off);
        } else {
            send_json_err(fd, 404, "Not Found", "not_found", "unknown endpoint");
        }
    }
    free(req);
    close(fd);
    return NULL;
}

/* ---- Built-in Live Parity & Throughput Benchmark (`--eval-parity`) ---- */

static const char *g_eval_corpus[32] = {
    "export const acquireSlot = (cap: number) => Effect.acquireUseRelease(Ref.updateAndGet(ref, n => n + 1), runTask, () => Ref.update(ref, n => n - 1));",
    "Effect.gen and Schema.TaggedError compose structured fiber concurrency with typed HTTP error boundaries in TypeScript.",
    "SELECT account_id, SUM(amount_usd_cents) AS balance FROM ledger_entries WHERE created_at >= NOW() - INTERVAL '7 days' GROUP BY account_id;",
    "PostgreSQL B-tree composite indexes and partial WHERE predicates eliminate sequential table scans on multi-tenant billing queries.",
    "Preheat the Dutch oven to 450F, score the sourdough boule deeply with a razor lame, and bake covered with steam for twenty minutes.",
    "Caramelize finely diced shallots in unsalted butter, deglaze the pan with dry white wine, and whisk in cold Dijon mustard.",
    "Acute ST-elevation myocardial infarction requires immediate twelve-lead electrocardiogram triage and percutaneous coronary intervention.",
    "Ventricular tachycardia and atrial fibrillation alter cardiac output and require beta-blocker rate control or synchronized cardioversion.",
    "The James Webb Space Telescope observes high-redshift Lyman-break galaxies in the mid-infrared spectrum behind gravitational lenses.",
    "Core-collapse Type II supernovae synthesize heavy iron-group elements and leave behind rapidly rotating magnetized neutron stars.",
    "Under Delaware corporate law, directors owe fiduciary duties of care and loyalty evaluated under the business judgment rule.",
    "Force majeure clauses excuse contractual non-performance only when an unforeseeable catastrophe renders performance impossible.",
    "METAR KJFK 121851Z 31018G26KT 10SM FEW045 BKN220 M02/M14 A3028 RMK AO2 PK WND 31029/1812 SLP254.",
    "Strong northwest crosswinds with gusts to twenty-six knots require crab-to-sideslip flare correction on Runway 31L.",
    "Shall I compare thee to a summer's day? Thou art more lovely and more temperate: rough winds do shake the darling buds of May.",
    "Iambic pentameter alternates five unstressed and stressed syllables per line across three quatrains and a closing rhyming couplet.",
    "__global__ void fp8_gemm_tc(const uint32_t *a, const uint32_t *b, float *c) { asm volatile(\"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32\"); }",
    "NVIDIA Ada and Hopper Tensor Cores execute native FP8 E4M3 matrix multiply-accumulate instructions with per-128 group scaling.",
    "Cast on ninety-six stitches on US size 6 circular needles and work in k2, p2 rib in the round for two inches before the cable chart.",
    "Block the finished merino wool cardigan flat on foam mats after soaking gently in lukewarm water for fifteen minutes.",
    " A dominant seventh chord resolves downward by a perfect fifth to the tonic triad as the leading tone ascends a semitone.",
    "Dorian mode raises the sixth scale degree relative to natural minor, lending jazz improvisation a bright minor tonality.",
    "2 H2(g) + O2(g) -> 2 H2O(l), delta H = -571.6 kJ/mol; exothermic combustion releases Gibbs free energy across the Pt catalyst.",
    "Titrating weak acetic acid with strong sodium hydroxide reaches an alkaline equivalence point buffered near pKa 4.76.",
    "Bottom of the ninth, bases loaded, two outs, full count: the left-handed closer throws a ninety-nine mph four-seam fastball.",
    "Pick-and-roll drop coverage concedes the pull-up midrange jumper while protecting the restricted area against lob dunks.",
    "Consolidated cash flow from operating activities reconciles net income for non-cash depreciation, stock compensation, and working capital.",
    "Discounted cash flow valuation discounts projected unlevered free cash flows by the weighted average cost of capital.",
    "In 1215 at Runnymede, King John affixed the Great Seal to Magna Carta under pressure from rebellious English feudal barons.",
    "Byzantine Emperor Justinian codified Roman civil jurisprudence in the Corpus Juris Civilis and built Hagia Sophia in Constantinople.",
    "git worktree add ../oa-feature origin/main && git rebase origin/main && git push origin HEAD:main",
    "Isolated Git worktrees allow parallel developers and autonomous agents to build and test independent branches without index locks."
};

static const char *g_parity_corpus[4] = {
    "Effect.acquireUseRelease(acquireSlot, dispatchFp8Embed, releaseSlot) bounds fiber concurrency for /v1/embeddings interactive_rag and repo_index_batch HTTP routes in TypeScript.",
    "Effect.acquireUseRelease(acquireSlot, dispatchFp8Embed, releaseSlot) bounds fiber concurrency for /v1/embeddings interactive_rag HTTP routes with Schema validation in TypeScript.",
    "The TypeScript /v1/embeddings HTTP gateway routes interactive_rag queries to the C11 CUDA FP8 E4M3 Matryoshka Tensor Core server.",
    "The C11 CUDA FP8 E4M3 Matryoshka Tensor Core server executes m16n8k32 matrix multiply-accumulate kernels with per-128 dynamic scaling on NVIDIA GPUs."
};

static int run_eval_parity(PsionicEmbedEngine *eng, const char *out_json_path) {
    PsionicEmbedInfo info;
    psionic_embed_get_info(eng, &info);
    const int N = 4;
    const int full_dim = eng->hidden_size;
    float *bf16_full = (float *)calloc((size_t)N * (size_t)full_dim, sizeof(float));
    char err[256] = {0};
    int tok_cnt = 0;

    if (psionic_embed_encode_texts(eng, g_parity_corpus, N, full_dim, 0, bf16_full, &tok_cnt, err, sizeof(err)) != 0) {
        fprintf(stderr, "eval-parity: BF16 oracle failed: %s\n", err);
        free(bf16_full);
        return 1;
    }

    const int dims[4] = {128, 256, 512, 1024};
    double mean_cos[4] = {0};
    int64_t rank_bps[4] = {0};
    int all_parity_ok = 1;

    for (int di = 0; di < 4; di++) {
        int d = dims[di];
        if (d > full_dim) continue;
        float *bf16_d = (float *)calloc((size_t)N * (size_t)d, sizeof(float));
        float *fp8_d = (float *)calloc((size_t)N * (size_t)d, sizeof(float));
        coax_v_f32 v_bf_src = { bf16_full, (int64_t)N * full_dim };
        coax_v_f32 v_bf_d = { bf16_d, (int64_t)N * d };
        me_truncate_l2_norm_f32(v_bf_src, N, full_dim, d, v_bf_d, 0);

        for (int q = 0; q < N; q++) {
            const char *one_q = g_parity_corpus[q];
            if (psionic_embed_encode_texts(eng, &one_q, 1, d, 1, fp8_d + (size_t)q * (size_t)d, NULL, err, sizeof(err)) != 0) {
                fprintf(stderr, "eval-parity: FP8 dim=%d failed: %s\n", d, err);
                free(bf16_d); free(fp8_d); free(bf16_full);
                return 1;
            }
        }
        double csum = 0.0;
        for (int i = 0; i < N; i++) {
            coax_v_f32 va = { bf16_d + (size_t)i * (size_t)d, d };
            coax_v_f32 vb = { fp8_d + (size_t)i * (size_t)d, d };
            csum += me_cosine_f32(va, vb, d);
        }
        mean_cos[di] = csum / (double)N;
        /* Pairwise cosine rank concordance of FP8 at dim d vs BF16 reference at dim d (and full-dim check) */
        coax_v_f32 v_fp8_d = { fp8_d, (int64_t)N * d };
        rank_bps[di] = me_pairwise_rank_preservation_bps(v_bf_d, v_fp8_d, N, d, d);
        int64_t cos_bps = (int64_t)llround(mean_cos[di] * 10000.0);
        if (cos_bps > 10000) cos_bps = 10000;
        if (me_verify_parity_gate(cos_bps, rank_bps[di]) != 0) {
            all_parity_ok = 0;
        }
        free(bf16_d);
        free(fp8_d);
    }
    free(bf16_full);

    /* Warmup + 64 single-query interactive_rag latency measurements */
    float *single_out = (float *)malloc(1024u * sizeof(float));
    for (int w = 0; w < 4; w++) {
        const char *q1 = g_eval_corpus[w];
        psionic_embed_encode_texts(eng, &q1, 1, 1024, 1, single_out, NULL, err, sizeof(err));
    }
    double lats[64];
    for (int i = 0; i < 64; i++) {
        const char *q1 = g_eval_corpus[i & 31];
        double t0 = emb_now_ms();
        psionic_embed_encode_texts(eng, &q1, 1, 512, 1, single_out, NULL, err, sizeof(err));
        lats[i] = emb_now_ms() - t0;
    }
    free(single_out);
    double p50_ms = calc_ring_percentile(lats, 64, 50.0);
    double p95_ms = calc_ring_percentile(lats, 64, 95.0);
    double p99_ms = calc_ring_percentile(lats, 64, 99.0);

    /* High-throughput repo_index_batch benchmark (128 long repo chunks on CUDA, 32 on host CPU) */
    const int B = eng->cuda_ready ? 128 : 32;
    char **batch_docs = (char **)malloc((size_t)B * sizeof(char *));
    for (int i = 0; i < B; i++) {
        batch_docs[i] = (char *)malloc(1024);
        snprintf(batch_docs[i], 1024, "%s %s %s %s [chunk_%d]",
                 g_eval_corpus[i & 31], g_eval_corpus[(i + 5) & 31],
                 g_eval_corpus[(i + 11) & 31], g_eval_corpus[(i + 19) & 31], i);
    }
    float *batch_out = (float *)malloc((size_t)B * 256u * sizeof(float));
    int batch_toks = 0;
    /* Warmup 1 batch */
    psionic_embed_encode_texts(eng, (const char *const *)batch_docs, B, 256, 1, batch_out, &batch_toks, err, sizeof(err));
    double tb0 = emb_now_ms();
    int iters = eng->cuda_ready ? 4 : 1;
    for (int it = 0; it < iters; it++) {
        psionic_embed_encode_texts(eng, (const char *const *)batch_docs, B, 256, 1, batch_out, &batch_toks, err, sizeof(err));
    }
    double tb_sec = (emb_now_ms() - tb0) / 1000.0;
    double batch_tps = ((double)batch_toks * (double)iters) / (tb_sec > 1e-6 ? tb_sec : 1e-6);
    for (int i = 0; i < B; i++) free(batch_docs[i]);
    free(batch_docs);
    free(batch_out);

    int64_t p95_us = (int64_t)llround(p95_ms * 1000.0);
    if (p95_us < 1) p95_us = 1;
    int64_t tps_i = (int64_t)llround(batch_tps);
    int sla_int_ok = (me_verify_queue_sla(1, p95_us, tps_i) == 0);
    int sla_bat_ok = (me_verify_queue_sla(2, p95_us, tps_i) == 0);

    EmbStrBuf jb = {0};
    esb_addf(&jb,
        "{\n"
        "  \"report_kind\": \"psionic-embed-fp8-matryoshka-receipt\",\n"
        "  \"model\": \"%s\",\n"
        "  \"backend\": \"%s\",\n"
        "  \"device\": \"%s\",\n"
        "  \"fp8_tensor_core\": %s,\n"
        "  \"vram_bytes\": %zu,\n"
        "  \"dimensions\": {\n"
        "    \"128\":  { \"mean_cosine_vs_bf16\": %.6f, \"pairwise_rank_bps\": %lld },\n"
        "    \"256\":  { \"mean_cosine_vs_bf16\": %.6f, \"pairwise_rank_bps\": %lld },\n"
        "    \"512\":  { \"mean_cosine_vs_bf16\": %.6f, \"pairwise_rank_bps\": %lld },\n"
        "    \"1024\": { \"mean_cosine_vs_bf16\": %.6f, \"pairwise_rank_bps\": %lld }\n"
        "  },\n"
        "  \"interactive_rag\": { \"p50_ms\": %.3f, \"p95_ms\": %.3f, \"p99_ms\": %.3f, \"sla_lt_12ms\": %s },\n"
        "  \"repo_index_batch\": { \"batch_size\": %d, \"tokens_per_batch\": %d, \"tok_per_sec\": %.1f, \"sla_ge_50k_tps\": %s },\n"
        "  \"parity_gate_ge_99pct\": %s\n"
        "}\n",
        info.model_name, info.backend, info.device_name, info.fp8_tensor_core ? "true" : "false", info.vram_bytes,
        mean_cos[0], (long long)rank_bps[0],
        mean_cos[1], (long long)rank_bps[1],
        mean_cos[2], (long long)rank_bps[2],
        mean_cos[3], (long long)rank_bps[3],
        p50_ms, p95_ms, p99_ms, sla_int_ok ? "true" : "false",
        B, batch_toks, batch_tps, sla_bat_ok ? "true" : "false",
        all_parity_ok ? "true" : "false");

    printf("%s", jb.data);
    if (out_json_path && out_json_path[0]) {
        FILE *fp = fopen(out_json_path, "wb");
        if (fp) { fwrite(jb.data, 1, jb.len, fp); fclose(fp); }
    }
    free(jb.data);
    return all_parity_ok ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *host = "127.0.0.1";
    int port = 8097;
    const char *model_dir = NULL;
    int use_fp8 = 1;
    int fixture_layers = 0;
    int eval_parity = 0;
    const char *out_json = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--dtype") == 0 && i + 1 < argc) {
            const char *dt = argv[++i];
            use_fp8 = (strcmp(dt, "bf16") == 0) ? 0 : 1;
        }
        else if (strcmp(argv[i], "--init-mrl-fixture") == 0 && i + 1 < argc) fixture_layers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eval-parity") == 0) eval_parity = 1;
        else if (strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) out_json = argv[++i];
    }

    double t0 = emb_now_ms();
    char err[512] = {0};
    PsionicEmbedEngine *eng = psionic_embed_open(model_dir, use_fp8, fixture_layers, err, sizeof(err));
    if (!eng) {
        fprintf(stderr, "psionic-embed-serve: failed to open engine: %s\n", err);
        return 1;
    }

    PsionicEmbedInfo info;
    psionic_embed_get_info(eng, &info);
    fprintf(stderr, "psionic-embed-serve: loaded %s (%s, %s, fp8_tc=%d) on %s in %.1f ms (weights %.1f MB, VRAM %.1f MB)\n",
            info.model_name, info.arch, info.dtype, info.fp8_tensor_core, info.device_name,
            emb_now_ms() - t0, (double)info.weight_bytes / (1024.0 * 1024.0), (double)info.vram_bytes / (1024.0 * 1024.0));

    if (eval_parity) {
        int rc = run_eval_parity(eng, out_json);
        psionic_embed_close(eng);
        return rc;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sig;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    EmbedServerState st;
    memset(&st, 0, sizeof(st));
    st.eng = eng;
    pthread_mutex_init(&st.q_mu, NULL);
    pthread_cond_init(&st.cv_interactive, NULL);
    pthread_cond_init(&st.cv_batch, NULL);
    pthread_mutex_init(&st.stats_mu, NULL);

    pthread_t tid_int, tid_bat;
    pthread_create(&tid_int, NULL, interactive_worker_main, &st);
    pthread_create(&tid_bat, NULL, batch_worker_main, &st);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); g_stop = 1; goto out_shutdown; }
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1 ||
        bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
        listen(srv, 128) != 0) {
        fprintf(stderr, "psionic-embed-serve: bind/listen %s:%d failed: %s\n", host, port, strerror(errno));
        close(srv);
        g_stop = 1;
        goto out_shutdown;
    }
    fprintf(stderr, "psionic-embed-serve: listening on http://%s:%d\n", host, port);
    fflush(stderr);

    while (!g_stop) {
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int cfd = accept(srv, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        EmbedClientArg *ca = (EmbedClientArg *)malloc(sizeof(EmbedClientArg));
        ca->st = &st;
        ca->fd = cfd;
        pthread_t ctid;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&ctid, &attr, embed_client_thread, ca) != 0) {
            close(cfd);
            free(ca);
        }
        pthread_attr_destroy(&attr);
    }
    close(srv);

out_shutdown:
    g_stop = 1;
    pthread_cond_broadcast(&st.cv_interactive);
    pthread_cond_broadcast(&st.cv_batch);
    pthread_join(tid_int, NULL);
    pthread_join(tid_bat, NULL);
    pthread_mutex_destroy(&st.q_mu);
    pthread_cond_destroy(&st.cv_interactive);
    pthread_cond_destroy(&st.cv_batch);
    pthread_mutex_destroy(&st.stats_mu);
    psionic_embed_close(eng);
    return 0;
}
#endif
