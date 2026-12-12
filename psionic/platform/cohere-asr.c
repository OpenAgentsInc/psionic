/* Firm reason: 5 (C11 host runtime bridging pure-Coax Cohere Transcribe 2 frontend/alignment and
   Coax-generated Metal/CUDA kernels: safetensors mmap/validation, SentencePiece BPE tokenizer,
   WAV decoding, BatchNorm folding, Q8_0/FP8 weight packing, and GPU dispatch). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif
#define _POSIX_C_SOURCE 200809L

#include "cohere-asr.h"
#include "cohere-asr-coax.h"

#ifdef PSIONIC_COHERE_CUDA
#include "cuda-host.h"
#else
#include "metal-host.h"
#endif

#include <ctype.h>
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

#define COA_MAX_TENSORS     2048
#define COA_MAX_ENC_LAYERS  64
#define COA_MAX_DEC_LAYERS  16
#define COA_MAX_MEL_FRAMES  3505
#define COA_MAX_ENC_FRAMES  512
#define COA_MAX_DEC_STEPS   512
#define COA_VOCAB_SIZE      16384
#define COA_ALIGN_VOCAB     14965
#define COA_ALIGN_BLANK     14964

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_f16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t man = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | (man >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    uint32_t h = ((uint32_t)exp << 10) | (man >> 13);
    if ((man & 0x1fffu) > 0x1000u || ((man & 0x1fffu) == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

/* ---- Minimal SafeTensors parser ---- */

typedef struct {
    char name[160];
    int dtype;           /* 0=F32, 1=F16, 2=BF16, 3=I64, 4=F8_E4M3 */
    int ndim;
    int64_t shape[4];
    size_t data_offset;  /* relative to start of mapped file */
    size_t byte_len;
} StTensor;

typedef struct {
    int fd;
    uint8_t *mapped;
    size_t file_size;
    size_t mapped_len;
    size_t data_base;
    StTensor *tensors;
    int count;
} StFile;

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *parse_json_str(const char *p, const char *end, char *out, size_t cap) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) {
            char e = *p++;
            if (e == 'n') c = '\n';
            else if (e == 't') c = '\t';
            else if (e == 'r') c = '\r';
            else if (e == '"' || e == '\\' || e == '/') c = e;
            else if (e == 'u' && p + 4 <= end) {
                unsigned code = 0;
                for (int i = 0; i < 4; i++) {
                    char h = p[i];
                    code <<= 4;
                    if (h >= '0' && h <= '9') code |= (unsigned)(h - '0');
                    else if (h >= 'a' && h <= 'f') code |= (unsigned)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') code |= (unsigned)(h - 'A' + 10);
                }
                p += 4;
                if (code < 0x80) {
                    if (out && n + 1 < cap) out[n++] = (char)code;
                } else if (code < 0x800) {
                    if (out && n + 2 < cap) {
                        out[n++] = (char)(0xC0 | (code >> 6));
                        out[n++] = (char)(0x80 | (code & 0x3F));
                    }
                } else {
                    if (out && n + 3 < cap) {
                        out[n++] = (char)(0xE0 | (code >> 12));
                        out[n++] = (char)(0x80 | ((code >> 6) & 0x3F));
                        out[n++] = (char)(0x80 | (code & 0x3F));
                    }
                }
                continue;
            } else {
                c = e;
            }
        }
        if (out && n + 1 < cap) out[n++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (out && cap > 0) out[n] = '\0';
    return p + 1;
}

static const char *skip_json_val(const char *p, const char *end);

static const char *skip_json_val(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return parse_json_str(p, end, NULL, 0);
    if (*p == '{') {
        p++;
        p = skip_ws(p, end);
        if (p < end && *p == '}') return p + 1;
        while (p < end) {
            p = parse_json_str(p, end, NULL, 0);
            if (!p) return NULL;
            p = skip_ws(p, end);
            if (p >= end || *p != ':') return NULL;
            p = skip_json_val(p + 1, end);
            if (!p) return NULL;
            p = skip_ws(p, end);
            if (p < end && *p == ',') { p++; continue; }
            if (p < end && *p == '}') return p + 1;
            return NULL;
        }
        return NULL;
    }
    if (*p == '[') {
        p++;
        p = skip_ws(p, end);
        if (p < end && *p == ']') return p + 1;
        while (p < end) {
            p = skip_json_val(p, end);
            if (!p) return NULL;
            p = skip_ws(p, end);
            if (p < end && *p == ',') { p++; continue; }
            if (p < end && *p == ']') return p + 1;
            return NULL;
        }
        return NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
    return p;
}

static const char *parse_json_int64(const char *p, const char *end, int64_t *out) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    if (p >= end || !isdigit((unsigned char)*p)) return NULL;
    int64_t v = 0;
    while (p < end && isdigit((unsigned char)*p)) {
        v = v * 10 + (*p - '0');
        p++;
    }
    *out = neg ? -v : v;
    return p;
}

static void st_close(StFile *sf) {
    if (!sf) return;
    if (sf->mapped && sf->mapped != MAP_FAILED) munmap(sf->mapped, sf->mapped_len);
    if (sf->fd >= 0) close(sf->fd);
    free(sf->tensors);
    memset(sf, 0, sizeof(*sf));
    sf->fd = -1;
}

static int st_open(StFile *sf, const char *path, char *err, size_t errcap) {
    memset(sf, 0, sizeof(*sf));
    sf->fd = open(path, O_RDONLY);
    if (sf->fd < 0) {
        set_err(err, errcap, "open %s: %s", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(sf->fd, &st) != 0 || st.st_size < 16) {
        set_err(err, errcap, "invalid safetensors file: %s", path);
        st_close(sf);
        return -1;
    }
    sf->file_size = (size_t)st.st_size;
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    sf->mapped_len = ((sf->file_size + page - 1) / page) * page;
    sf->mapped = (uint8_t *)mmap(NULL, sf->file_size, PROT_READ, MAP_PRIVATE, sf->fd, 0);
    if (sf->mapped == MAP_FAILED) {
        set_err(err, errcap, "mmap %s failed: %s", path, strerror(errno));
        sf->mapped = NULL;
        st_close(sf);
        return -1;
    }
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, sf->mapped, 8);
    if (hdr_len == 0 || 8 + hdr_len > sf->file_size) {
        set_err(err, errcap, "corrupt safetensors header length in %s", path);
        st_close(sf);
        return -1;
    }
    sf->data_base = (size_t)(8 + hdr_len);
    sf->tensors = (StTensor *)calloc(COA_MAX_TENSORS, sizeof(StTensor));
    if (!sf->tensors) {
        set_err(err, errcap, "oom allocating tensor table");
        st_close(sf);
        return -1;
    }

    const char *p = (const char *)(sf->mapped + 8);
    const char *end = p + hdr_len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') { st_close(sf); set_err(err, errcap, "bad safetensors json"); return -1; }
    p++;
    while (p < end) {
        p = skip_ws(p, end);
        if (p < end && *p == '}') break;
        char key[160];
        p = parse_json_str(p, end, key, sizeof(key));
        if (!p) { st_close(sf); set_err(err, errcap, "bad safetensors key"); return -1; }
        p = skip_ws(p, end);
        if (p >= end || *p != ':') { st_close(sf); return -1; }
        p++;
        if (strcmp(key, "__metadata__") == 0) {
            p = skip_json_val(p, end);
            if (!p) { st_close(sf); return -1; }
        } else {
            if (sf->count >= COA_MAX_TENSORS) { st_close(sf); set_err(err, errcap, "too many tensors"); return -1; }
            StTensor *t = &sf->tensors[sf->count];
            memset(t, 0, sizeof(*t));
            snprintf(t->name, sizeof(t->name), "%s", key);
            t->dtype = -1;
            p = skip_ws(p, end);
            if (p >= end || *p != '{') { st_close(sf); return -1; }
            p++;
            int64_t off0 = -1, off1 = -1;
            while (p < end) {
                p = skip_ws(p, end);
                if (p < end && *p == '}') { p++; break; }
                char fk[32];
                p = parse_json_str(p, end, fk, sizeof(fk));
                if (!p) { st_close(sf); return -1; }
                p = skip_ws(p, end);
                if (p >= end || *p != ':') { st_close(sf); return -1; }
                p++;
                if (strcmp(fk, "dtype") == 0) {
                    char dt[16];
                    p = parse_json_str(p, end, dt, sizeof(dt));
                    if (!p) { st_close(sf); return -1; }
                    if (strcmp(dt, "F32") == 0) t->dtype = 0;
                    else if (strcmp(dt, "F16") == 0) t->dtype = 1;
                    else if (strcmp(dt, "BF16") == 0) t->dtype = 2;
                    else if (strcmp(dt, "I64") == 0) t->dtype = 3;
                    else if (strcmp(dt, "F8_E4M3") == 0) t->dtype = 4;
                } else if (strcmp(fk, "shape") == 0) {
                    p = skip_ws(p, end);
                    if (p >= end || *p != '[') { st_close(sf); return -1; }
                    p++;
                    while (p < end) {
                        p = skip_ws(p, end);
                        if (p < end && *p == ']') { p++; break; }
                        int64_t dim = 0;
                        p = parse_json_int64(p, end, &dim);
                        if (!p) { st_close(sf); return -1; }
                        if (t->ndim < 4) t->shape[t->ndim++] = dim;
                        p = skip_ws(p, end);
                        if (p < end && *p == ',') p++;
                    }
                } else if (strcmp(fk, "data_offsets") == 0) {
                    p = skip_ws(p, end);
                    if (p >= end || *p != '[') { st_close(sf); return -1; }
                    p++;
                    p = parse_json_int64(p, end, &off0);
                    if (!p) { st_close(sf); return -1; }
                    p = skip_ws(p, end);
                    if (p >= end || *p != ',') { st_close(sf); return -1; }
                    p++;
                    p = parse_json_int64(p, end, &off1);
                    if (!p) { st_close(sf); return -1; }
                    p = skip_ws(p, end);
                    if (p >= end || *p != ']') { st_close(sf); return -1; }
                    p++;
                } else {
                    p = skip_json_val(p, end);
                    if (!p) { st_close(sf); return -1; }
                }
                p = skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            if (off0 < 0 || off1 < off0 || sf->data_base + (size_t)off1 > sf->file_size) {
                set_err(err, errcap, "tensor %s out-of-bounds data_offsets", t->name);
                st_close(sf);
                return -1;
            }
            t->data_offset = sf->data_base + (size_t)off0;
            t->byte_len = (size_t)(off1 - off0);
            sf->count++;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    return 0;
}

static const StTensor *st_find(const StFile *sf, const char *name) {
    for (int i = 0; i < sf->count; i++) {
        if (strcmp(sf->tensors[i].name, name) == 0) return &sf->tensors[i];
    }
    return NULL;
}

/* ---- Tokenizer (SentencePiece BPE from HuggingFace tokenizer.json) ---- */

typedef struct {
    char **pieces;       /* vocab[id] -> UTF-8 piece string */
    int vocab_size;
    int *is_special;     /* 1 if special token to skip in text decode */
    /* Hash table for alignment tokenizer piece -> id lookup */
    int *ht_keys;
    int ht_cap;
} CoaTokenizer;

static uint32_t fnv1a_str(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static void tok_free(CoaTokenizer *t) {
    if (!t) return;
    if (t->pieces) {
        for (int i = 0; i < t->vocab_size; i++) free(t->pieces[i]);
        free(t->pieces);
    }
    free(t->is_special);
    free(t->ht_keys);
    memset(t, 0, sizeof(*t));
}

static int tok_load(CoaTokenizer *t, const char *path, int max_vocab, char *err, size_t errcap) {
    memset(t, 0, sizeof(*t));
    FILE *fp = fopen(path, "rb");
    if (!fp) { set_err(err, errcap, "open tokenizer %s: %s", path, strerror(errno)); return -1; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 64 * 1024 * 1024) { fclose(fp); set_err(err, errcap, "bad tokenizer size"); return -1; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf); fclose(fp); set_err(err, errcap, "read tokenizer failed"); return -1;
    }
    buf[sz] = '\0';
    fclose(fp);

    t->vocab_size = max_vocab;
    t->pieces = (char **)calloc((size_t)max_vocab, sizeof(char *));
    t->is_special = (int *)calloc((size_t)max_vocab, sizeof(int));
    if (!t->pieces || !t->is_special) { free(buf); tok_free(t); return -1; }

    const char *end = buf + sz;

    /* Parse added_tokens to mark special tokens and ensure their IDs are populated */
    const char *at = strstr(buf, "\"added_tokens\"");
    if (at) {
        const char *p = strchr(at, '[');
        if (p) {
            p++;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end || *p == ']') break;
                if (*p != '{') break;
                p++;
                int64_t tid = -1;
                int special = 0;
                char content[128] = {0};
                while (p < end) {
                    p = skip_ws(p, end);
                    if (p < end && *p == '}') { p++; break; }
                    char fk[32];
                    p = parse_json_str(p, end, fk, sizeof(fk));
                    if (!p) break;
                    p = skip_ws(p, end);
                    if (p >= end || *p != ':') break;
                    p++;
                    if (strcmp(fk, "id") == 0) {
                        p = parse_json_int64(p, end, &tid);
                    } else if (strcmp(fk, "content") == 0) {
                        p = parse_json_str(p, end, content, sizeof(content));
                    } else if (strcmp(fk, "special") == 0) {
                        p = skip_ws(p, end);
                        if (p + 4 <= end && memcmp(p, "true", 4) == 0) { special = 1; p += 4; }
                        else p = skip_json_val(p, end);
                    } else {
                        p = skip_json_val(p, end);
                    }
                    if (!p) break;
                    p = skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                }
                if (tid >= 0 && tid < max_vocab) {
                    if (content[0] && !t->pieces[tid]) t->pieces[tid] = strdup(content);
                    if (special) t->is_special[tid] = 1;
                }
                p = skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
        }
    }

    /* Parse "model": { ... "vocab": { "piece": id, ... } } */
    const char *vp = strstr(buf, "\"vocab\"");
    if (!vp) { free(buf); tok_free(t); set_err(err, errcap, "tokenizer missing vocab"); return -1; }
    const char *p = strchr(vp, '{');
    if (!p) { free(buf); tok_free(t); set_err(err, errcap, "tokenizer vocab not object"); return -1; }
    p++;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        char piece[256];
        p = parse_json_str(p, end, piece, sizeof(piece));
        if (!p) break;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p++;
        int64_t id = -1;
        p = parse_json_int64(p, end, &id);
        if (!p) break;
        if (id >= 0 && id < max_vocab) {
            free(t->pieces[id]);
            t->pieces[id] = strdup(piece);
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    free(buf);

    /* Build piece -> id hash table */
    t->ht_cap = 1;
    while (t->ht_cap < max_vocab * 2) t->ht_cap <<= 1;
    t->ht_keys = (int *)malloc((size_t)t->ht_cap * sizeof(int));
    if (!t->ht_keys) { tok_free(t); return -1; }
    for (int i = 0; i < t->ht_cap; i++) t->ht_keys[i] = -1;
    uint32_t mask = (uint32_t)(t->ht_cap - 1);
    for (int i = 0; i < max_vocab; i++) {
        if (!t->pieces[i]) continue;
        uint32_t slot = fnv1a_str(t->pieces[i], strlen(t->pieces[i])) & mask;
        while (t->ht_keys[slot] != -1) slot = (slot + 1) & mask;
        t->ht_keys[slot] = i;
    }
    return 0;
}

static int tok_lookup(const CoaTokenizer *t, const char *piece, size_t len) {
    if (!t || !t->ht_keys || len == 0) return -1;
    uint32_t mask = (uint32_t)(t->ht_cap - 1);
    uint32_t slot = fnv1a_str(piece, len) & mask;
    while (t->ht_keys[slot] != -1) {
        int id = t->ht_keys[slot];
        if (t->pieces[id] && strlen(t->pieces[id]) == len && memcmp(t->pieces[id], piece, len) == 0) {
            return id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

/* Decode generated token IDs (excluding prompt tokens) to UTF-8 text.
   Implements SentencePiece Sequence decoder: Replace("▁"->" "), ByteFallback (<0xXX>), Fuse, Strip leading/trailing whitespace. */
static char *tok_decode(const CoaTokenizer *t, const int *ids, int count) {
    size_t cap = 4096;
    size_t len = 0;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    for (int i = 0; i < count; i++) {
        int id = ids[i];
        if (id < 0 || id >= t->vocab_size) continue;
        if (t->is_special[id]) continue;
        const char *pc = t->pieces[id];
        if (!pc || !pc[0]) continue;
        /* Check <0xXX> byte fallback */
        if (strlen(pc) == 6 && pc[0] == '<' && pc[1] == '0' && pc[2] == 'x' && pc[5] == '>') {
            unsigned byte_val = 0;
            if (sscanf(pc + 3, "%2x", &byte_val) == 1) {
                if (len + 2 >= cap) { cap *= 2; out = (char *)realloc(out, cap); }
                out[len++] = (char)(byte_val & 0xffu);
                continue;
            }
        }
        const unsigned char *s = (const unsigned char *)pc;
        while (*s) {
            if (len + 8 >= cap) { cap *= 2; out = (char *)realloc(out, cap); }
            /* UTF-8 U+2581 '▁' = E2 96 81 -> ' ' */
            if (s[0] == 0xE2 && s[1] == 0x96 && s[2] == 0x81) {
                out[len++] = ' ';
                s += 3;
            } else {
                out[len++] = (char)*s++;
            }
        }
    }
    out[len] = '\0';
    /* Trim leading and trailing ASCII whitespace */
    size_t start = 0;
    while (start < len && (out[start] == ' ' || out[start] == '\t' || out[start] == '\n' || out[start] == '\r')) start++;
    while (len > start && (out[len - 1] == ' ' || out[len - 1] == '\t' || out[len - 1] == '\n' || out[len - 1] == '\r')) len--;
    if (start > 0) memmove(out, out + start, len - start);
    out[len - start] = '\0';
    return out;
}

/* Greedy longest-match subword encoder for alignment_tokenizer on a normalized word. */
static int tok_encode_align_word(const CoaTokenizer *atok, const char *word, int *out_ids, int max_ids) {
    /* Lowercase ASCII and strip punctuation (keeping decimal point between digits) */
    char norm[256];
    size_t n = 0;
    size_t wlen = strlen(word);
    /* Prepend ▁ (E2 96 81) */
    norm[n++] = (char)0xE2;
    norm[n++] = (char)0x96;
    norm[n++] = (char)0x81;
    for (size_t i = 0; i < wlen && n + 4 < sizeof(norm); i++) {
        unsigned char c = (unsigned char)word[i];
        if (c < 0x80) {
            if (isalnum(c)) {
                norm[n++] = (char)tolower(c);
            } else if (c == '.' && i > 0 && i + 1 < wlen &&
                       isdigit((unsigned char)word[i - 1]) && isdigit((unsigned char)word[i + 1])) {
                norm[n++] = '.';
            } else if (c == '\'') {
                norm[n++] = '\'';
            }
        } else {
            /* Keep UTF-8 non-ASCII characters (multilingual scripts) */
            norm[n++] = (char)c;
        }
    }
    norm[n] = '\0';
    if (n <= 3) return 0; /* punctuation-only word */

    int count = 0;
    size_t pos = 0;
    while (pos < n && count < max_ids) {
        int best_id = -1;
        size_t best_len = 0;
        size_t max_try = n - pos;
        if (max_try > 48) max_try = 48;
        for (size_t try_len = max_try; try_len >= 1; try_len--) {
            /* Only cut on UTF-8 char boundaries */
            if (pos + try_len < n && (((unsigned char)norm[pos + try_len]) & 0xC0) == 0x80) continue;
            int id = tok_lookup(atok, norm + pos, try_len);
            if (id >= 0 && id != COA_ALIGN_BLANK) {
                best_id = id;
                best_len = try_len;
                break;
            }
        }
        if (best_id >= 0) {
            out_ids[count++] = best_id;
            pos += best_len;
        } else {
            /* Advance one UTF-8 codepoint */
            pos++;
            while (pos < n && (((unsigned char)norm[pos]) & 0xC0) == 0x80) pos++;
        }
    }
    return count;
}

/* ---- WAV Decoder (PCM 8/16/24/32 & IEEE F32 -> 16 kHz mono f32) ---- */

static uint16_t rd_u16_le(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int cohere_asr_decode_wav(
    const uint8_t *wav_bytes,
    size_t wav_len,
    float **out_samples,
    size_t *out_count,
    char *err,
    size_t errcap
) {
    if (!wav_bytes || wav_len < 44 || !out_samples || !out_count) {
        set_err(err, errcap, "invalid WAV buffer");
        return -1;
    }
    if (memcmp(wav_bytes, "RIFF", 4) != 0 || memcmp(wav_bytes + 8, "WAVE", 4) != 0) {
        set_err(err, errcap, "not a RIFF/WAVE file");
        return -1;
    }
    uint16_t fmt_tag = 0, channels = 0, bits = 0;
    uint32_t sample_rate = 0;
    const uint8_t *data_ptr = NULL;
    size_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= wav_len) {
        const uint8_t *ch = wav_bytes + pos;
        uint32_t csz = rd_u32_le(ch + 4);
        size_t payload = pos + 8;
        if (payload + csz > wav_len) csz = (uint32_t)(wav_len - payload);
        if (memcmp(ch, "fmt ", 4) == 0 && csz >= 16) {
            fmt_tag = rd_u16_le(wav_bytes + payload);
            channels = rd_u16_le(wav_bytes + payload + 2);
            sample_rate = rd_u32_le(wav_bytes + payload + 4);
            bits = rd_u16_le(wav_bytes + payload + 14);
            if (fmt_tag == 0xFFFE && csz >= 40) {
                fmt_tag = rd_u16_le(wav_bytes + payload + 24);
            }
        } else if (memcmp(ch, "data", 4) == 0) {
            data_ptr = wav_bytes + payload;
            data_size = csz;
        }
        pos = payload + csz + (csz & 1u);
    }
    if (!data_ptr || channels == 0 || sample_rate == 0 || (fmt_tag != 1 && fmt_tag != 3)) {
        set_err(err, errcap, "unsupported WAV format (tag=%u ch=%u sr=%u bits=%u)", fmt_tag, channels, sample_rate, bits);
        return -1;
    }
    size_t bytes_per_sample = bits / 8;
    if (bytes_per_sample == 0 || (fmt_tag == 3 && bits != 32) || (fmt_tag == 1 && bits != 8 && bits != 16 && bits != 24 && bits != 32)) {
        set_err(err, errcap, "unsupported WAV bit depth %u", bits);
        return -1;
    }
    size_t frame_bytes = bytes_per_sample * channels;
    size_t n_frames = data_size / frame_bytes;
    if (n_frames == 0) {
        set_err(err, errcap, "empty WAV audio");
        return -1;
    }
    float *mono = (float *)malloc(n_frames * sizeof(float));
    if (!mono) { set_err(err, errcap, "oom decoding WAV"); return -1; }

    float inv_ch = 1.0f / (float)channels;
    for (size_t i = 0; i < n_frames; i++) {
        float acc = 0.0f;
        const uint8_t *fp = data_ptr + i * frame_bytes;
        for (uint16_t c = 0; c < channels; c++) {
            const uint8_t *sp = fp + c * bytes_per_sample;
            float v = 0.0f;
            if (fmt_tag == 3 && bits == 32) {
                memcpy(&v, sp, 4);
            } else if (bits == 8) {
                v = ((float)sp[0] - 128.0f) / 128.0f;
            } else if (bits == 16) {
                int16_t s16 = (int16_t)rd_u16_le(sp);
                v = (float)s16 / 32768.0f;
            } else if (bits == 24) {
                int32_t s24 = (int32_t)((uint32_t)sp[0] | ((uint32_t)sp[1] << 8) | ((uint32_t)sp[2] << 16));
                if (s24 & 0x800000) s24 |= ~0xffffff;
                v = (float)s24 / 8388608.0f;
            } else if (bits == 32) {
                int32_t s32 = (int32_t)rd_u32_le(sp);
                v = (float)((double)s32 / 2147483648.0);
            }
            acc += v;
        }
        mono[i] = acc * inv_ch;
    }

    if (sample_rate == 16000) {
        *out_samples = mono;
        *out_count = n_frames;
        return 0;
    }

    /* Resample to 16 kHz via windowed linear interpolation */
    size_t out_n = (size_t)((double)n_frames * 16000.0 / (double)sample_rate);
    if (out_n == 0) { free(mono); set_err(err, errcap, "resampled audio empty"); return -1; }
    float *res = (float *)malloc(out_n * sizeof(float));
    if (!res) { free(mono); set_err(err, errcap, "oom resampling WAV"); return -1; }
    double ratio = (double)sample_rate / 16000.0;
    for (size_t i = 0; i < out_n; i++) {
        double src = (double)i * ratio;
        size_t idx = (size_t)src;
        double frac = src - (double)idx;
        float a = mono[idx < n_frames ? idx : n_frames - 1];
        float b = mono[(idx + 1) < n_frames ? idx + 1 : n_frames - 1];
        res[i] = (float)((1.0 - frac) * a + frac * b);
    }
    free(mono);
    *out_samples = res;
    *out_count = out_n;
    return 0;
}

/* ---- GPU Buffer / Tensor Handle Abstraction ---- */

typedef struct {
    PmBuffer buf;
    size_t offset;       /* byte offset into buf */
    size_t count;        /* element count (u16 for BF16/Q8_0, f32 for folded BN) */
    int is_q8_0;
    float fp8_scale;
} GpuTensor;

typedef struct {
    GpuTensor norm_ff1;
    GpuTensor ff1_gate_w, ff1_gate_b, ff1_up_w, ff1_up_b, ff1_down_w, ff1_down_b;
    GpuTensor norm_att;
    GpuTensor att_q_w, att_k_w, att_v_w, att_o_w, att_o_b;
    GpuTensor att_q_norm, att_k_norm;
    GpuTensor norm_conv;
    GpuTensor conv_pw1_w, conv_pw1_b;
    GpuTensor conv_dw_fold_w, conv_dw_fold_b; /* F32 folded depthwise + batchnorm */
    GpuTensor conv_pw2_w, conv_pw2_b;
    GpuTensor norm_ff2;
    GpuTensor ff2_gate_w, ff2_gate_b, ff2_up_w, ff2_up_b, ff2_down_w, ff2_down_b;
} EncLayerW;

typedef struct {
    GpuTensor self_norm;
    GpuTensor self_q_w, self_k_w, self_v_w, self_o_w;
    GpuTensor self_q_norm, self_k_norm;
    GpuTensor cross_norm;
    GpuTensor cross_q_w, cross_k_w, cross_v_w, cross_o_w;
    GpuTensor cross_q_norm, cross_k_norm;
    GpuTensor ffn_norm;
    GpuTensor ffn_gate_w, ffn_up_w, ffn_down_w;
} DecLayerW;

typedef struct {
    GpuTensor ctc_w, ctc_b;
    GpuTensor enc_proj_w, enc_proj_b;
    GpuTensor sub_emb;
    GpuTensor mel_proj_w, mel_proj_b;
    GpuTensor blk_norm_w[4], blk_norm_b[4];
    GpuTensor blk_conv_w[4], blk_conv_b[4];
    GpuTensor blk_pw_w[4], blk_pw_b[4];
    GpuTensor out_w, out_b;
} AlignHeadW;

enum {
    K_CONV2D_S2_SILU = 0,
    K_DWCONV2D_S2,
    K_PWCONV2D_SILU,
    K_SUB_GATHER,
    K_RMSNORM,
    K_GEMM_BF16,
    K_GEMM_Q8_0,
    K_MATVEC_BF16,
    K_MATVEC_Q8_0,
    K_SWIGLU_MUL,
    K_CONV_GLU,
    K_DWCONV1D_SILU,
    K_QKNORM_ROPE,
    K_ENC_ATTN,
    K_KV_STORE,
    K_DEC_SELF_ATTN,
    K_DEC_CROSS_ATTN,
    K_EMBED_BF16,
    K_ARGMAX_F32,
    K_ALIGN_FUSE,
    K_GROUPNORM1,
    K_DILATED_CONV1D_SILU,
    K_PWCONV1D,
    K_COUNT
};

static const char *const KERNEL_NAMES[K_COUNT] = {
    "cak_conv2d_s2_silu",
    "cak_dwconv2d_s2",
    "cak_pwconv2d_silu",
    "cak_sub_gather",
    "cak_rmsnorm",
    "cak_gemm_bf16",
    "cak_gemm_q8_0",
    "cak_matvec_bf16",
    "cak_matvec_q8_0",
    "cak_swiglu_mul",
    "cak_conv_glu",
    "cak_dwconv1d_silu",
    "cak_qknorm_rope",
    "cak_enc_attn",
    "cak_kv_store",
    "cak_dec_self_attn",
    "cak_dec_cross_attn",
    "cak_embed_bf16",
    "cak_argmax_f32",
    "cak_align_fuse",
    "cak_groupnorm1",
    "cak_dilated_conv1d_silu",
    "cak_pwconv1d"
};

struct CohereAsrEngine {
    pthread_mutex_t mu;
    char model_dir[1024];
    char kernel_path[1024];
    CohereAsrQuant quant;
    int loaded;

    /* Model dimensions (auto-detected from safetensors) */
    int enc_dim;
    int enc_layers;
    int enc_heads;
    int enc_head_dim;
    int enc_inter;
    int dec_dim;
    int dec_layers;
    int dec_heads;
    int dec_kv_heads;
    int dec_head_dim;
    int dec_inter;
    int vocab_size;
    int align_ctc_layer;
    int align_boundary_layer;
    int has_alignment_head;
    int has_fp8_scales;
    float rms_eps;
    float rope_theta;

    /* Host tables */
    float mel_fb[128 * 257];
    float mel_win[400];
    CoaTokenizer tok;
    CoaTokenizer align_tok;
    StFile st;
    StFile fp8_st;

    /* Metal / GPU state */
    PmModule mod;
    PmKernel kernels[K_COUNT];
    PmBuffer weights_buf;       /* wraps or holds raw model.safetensors */
    int weights_buf_wrapped;
    PmBuffer folded_bn_buf;     /* F32 folded depthwise conv + batchnorm weights */
    PmBuffer q8_buf;            /* Q8_0 packed linear weights (when quant == Q8_0) */
    PmBuffer dummy_bias_buf;    /* 16-byte dummy buffer when has_bias == 0 */

    /* Subsampler weights */
    GpuTensor sub_c0_w, sub_c0_b;
    GpuTensor sub_c2_w, sub_c2_b, sub_c3_w, sub_c3_b;
    GpuTensor sub_c5_w, sub_c5_b, sub_c6_w, sub_c6_b;
    GpuTensor sub_out_w, sub_out_b;

    /* Encoder & Decoder & Alignment weights */
    EncLayerW enc_w[COA_MAX_ENC_LAYERS];
    GpuTensor enc_final_norm;
    GpuTensor dec_embed;
    GpuTensor dec_bridge;
    DecLayerW dec_w[COA_MAX_DEC_LAYERS];
    GpuTensor dec_final_norm;
    AlignHeadW align_w;

    /* Reusable GPU scratch buffers */
    PmBuffer b_mel;             /* [COA_MAX_MEL_FRAMES * 128] f32 */
    PmBuffer b_sub_a;           /* [256 * 1753 * 64] f32 (~115 MB max -> sized dynamically or 116 MB) */
    PmBuffer b_sub_b;           /* [256 * 877 * 32] f32 (~29 MB) */
    PmBuffer b_enc_x;           /* [COA_MAX_ENC_FRAMES * 1280] f32 */
    PmBuffer b_enc_norm;        /* [COA_MAX_ENC_FRAMES * 1280] f32 */
    PmBuffer b_enc_tmp1;        /* [COA_MAX_ENC_FRAMES * 3840] f32 */
    PmBuffer b_enc_tmp2;        /* [COA_MAX_ENC_FRAMES * 3840] f32 */
    PmBuffer b_enc_q;           /* [COA_MAX_ENC_FRAMES * 1280] f32 */
    PmBuffer b_enc_k;           /* [COA_MAX_ENC_FRAMES * 1280] f32 */
    PmBuffer b_enc_v;           /* [COA_MAX_ENC_FRAMES * 1280] f32 */
    PmBuffer b_enc_ctc_tap;     /* [COA_MAX_ENC_FRAMES * 1280] f32 (layer 8 tap) */
    PmBuffer b_enc_bnd_tap;     /* [COA_MAX_ENC_FRAMES * 1280] f32 (layer 18/24 tap) */
    PmBuffer b_enc_proj;        /* [COA_MAX_ENC_FRAMES * 1024] f32 */

    /* Decoder cross KV cache (all layers) & self KV cache (all layers) */
    PmBuffer b_cross_k[COA_MAX_DEC_LAYERS];
    PmBuffer b_cross_v[COA_MAX_DEC_LAYERS];
    PmBuffer b_self_k[COA_MAX_DEC_LAYERS];
    PmBuffer b_self_v[COA_MAX_DEC_LAYERS];

    /* Decoder single-step scratch */
    PmBuffer b_dec_h;           /* [1024] f32 */
    PmBuffer b_dec_norm;        /* [1024] f32 */
    PmBuffer b_dec_q;           /* [1024] f32 */
    PmBuffer b_dec_k;           /* [512] f32 */
    PmBuffer b_dec_v;           /* [512] f32 */
    PmBuffer b_dec_attn;        /* [1024] f32 */
    PmBuffer b_dec_g;           /* [3072] f32 */
    PmBuffer b_dec_u;           /* [3072] f32 */
    PmBuffer b_dec_logits;      /* [16384] f32 */
    PmBuffer b_dec_argmax;      /* [4] u32 */

    /* Alignment head scratch (allocated lazily when word_timestamps requested) */
    PmBuffer b_ctc_logits;      /* [COA_MAX_ENC_FRAMES * COA_ALIGN_VOCAB] f32 */
    PmBuffer b_bnd_enc_proj;    /* [COA_MAX_ENC_FRAMES * 256] f32 */
    PmBuffer b_bnd_a;           /* [256 * COA_MAX_MEL_FRAMES] f32 */
    PmBuffer b_bnd_b;           /* [256 * COA_MAX_MEL_FRAMES] f32 */
    PmBuffer b_bnd_c;           /* [256 * COA_MAX_MEL_FRAMES] f32 */
    PmBuffer b_bnd_out;         /* [2 * COA_MAX_MEL_FRAMES] f32 */

    size_t weight_bytes;
    size_t resident_bytes;
};

/* ---- Helpers for PmArg construction ---- */

static inline PmArg arg_i(int64_t v) { PmArg a = {0}; a.kind = PM_ARG_INT; a.i = v; return a; }
static inline PmArg arg_f(float v)   { PmArg a = {0}; a.kind = PM_ARG_F32; a.f = (double)v; return a; }
static inline PmArg arg_v(PmBuffer b, size_t off, size_t cnt) {
    PmArg a = {0}; a.kind = PM_ARG_VIEW; a.buffer = b; a.offset = (int64_t)off; a.count = (int64_t)cnt; return a;
}
static inline PmArg arg_gt(const GpuTensor *gt) { return arg_v(gt->buf, gt->offset, gt->count); }

static int bind_bf16_tensor(CohereAsrEngine *e, const char *name, GpuTensor *out, int required, char *err, size_t errcap) {
    const StTensor *t = st_find(&e->st, name);
    if (!t) {
        if (required) set_err(err, errcap, "missing required tensor: %s", name);
        return required ? -1 : 1;
    }
    if (t->dtype != 2) {
        set_err(err, errcap, "expected BF16 tensor for %s (got dtype=%d)", name, t->dtype);
        return -1;
    }
    out->buf = e->weights_buf;
    out->offset = t->data_offset;
    out->count = t->byte_len / 2;
    out->is_q8_0 = 0;
    out->fp8_scale = 1.0f;
    return 0;
}

/* Pack a BF16 [rows, cols] tensor into GGML Q8_0 (17 u16 per 32 weights) inside `dst_u16`. */
static size_t pack_bf16_to_q8_0(const uint16_t *src, int rows, int cols, uint16_t *dst) {
    int blocks32 = cols / 32;
    size_t out_hw = 0;
    for (int r = 0; r < rows; r++) {
        const uint16_t *row = src + (size_t)r * (size_t)cols;
        for (int b = 0; b < blocks32; b++) {
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; k++) {
                vals[k] = bf16_to_f32(row[b * 32 + k]);
                float av = fabsf(vals[k]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dst[out_hw++] = f32_to_f16(d);
            uint8_t *qbytes = (uint8_t *)(dst + out_hw);
            for (int k = 0; k < 32; k++) {
                int q = (int)lrintf(vals[k] * inv_d);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                qbytes[k] = (uint8_t)((int8_t)q);
            }
            out_hw += 16;
        }
    }
    return out_hw;
}

static int bind_linear_tensor(
    CohereAsrEngine *e,
    const char *name,
    int rows,
    int cols,
    GpuTensor *out,
    size_t *q8_cursor_hw,
    uint16_t *q8_base,
    char *err,
    size_t errcap
) {
    if (bind_bf16_tensor(e, name, out, 1, err, errcap) != 0) return -1;
    if (e->quant == COHERE_ASR_QUANT_Q8_0 && (cols % 32) == 0 && q8_base != NULL) {
        const StTensor *t = st_find(&e->st, name);
        const uint16_t *src = (const uint16_t *)(e->st.mapped + t->data_offset);
        size_t start_hw = *q8_cursor_hw;
        size_t written_hw = pack_bf16_to_q8_0(src, rows, cols, q8_base + start_hw);
        *q8_cursor_hw = start_hw + written_hw;
        out->buf = e->q8_buf;
        out->offset = start_hw * 2;
        out->count = written_hw;
        out->is_q8_0 = 1;
    }
    return 0;
}

static void free_gpu_resources(CohereAsrEngine *e) {
    PmBuffer *bufs[] = {
        &e->weights_buf, &e->folded_bn_buf, &e->q8_buf, &e->dummy_bias_buf,
        &e->b_mel, &e->b_sub_a, &e->b_sub_b,
        &e->b_enc_x, &e->b_enc_norm, &e->b_enc_tmp1, &e->b_enc_tmp2,
        &e->b_enc_q, &e->b_enc_k, &e->b_enc_v,
        &e->b_enc_ctc_tap, &e->b_enc_bnd_tap, &e->b_enc_proj,
        &e->b_dec_h, &e->b_dec_norm, &e->b_dec_q, &e->b_dec_k, &e->b_dec_v,
        &e->b_dec_attn, &e->b_dec_g, &e->b_dec_u, &e->b_dec_logits, &e->b_dec_argmax,
        &e->b_ctc_logits, &e->b_bnd_enc_proj, &e->b_bnd_a, &e->b_bnd_b, &e->b_bnd_c, &e->b_bnd_out
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) {
        if (*bufs[i]) { pm_free(*bufs[i]); *bufs[i] = NULL; }
    }
    for (int l = 0; l < COA_MAX_DEC_LAYERS; l++) {
        if (e->b_cross_k[l]) { pm_free(e->b_cross_k[l]); e->b_cross_k[l] = NULL; }
        if (e->b_cross_v[l]) { pm_free(e->b_cross_v[l]); e->b_cross_v[l] = NULL; }
        if (e->b_self_k[l])  { pm_free(e->b_self_k[l]);  e->b_self_k[l]  = NULL; }
        if (e->b_self_v[l])  { pm_free(e->b_self_v[l]);  e->b_self_v[l]  = NULL; }
    }
    for (int k = 0; k < K_COUNT; k++) {
        if (e->kernels[k]) { pm_kernel_free(e->kernels[k]); e->kernels[k] = NULL; }
    }
    if (e->mod) { pm_unload(e->mod); e->mod = NULL; }
    st_close(&e->st);
    st_close(&e->fp8_st);
    tok_free(&e->tok);
    tok_free(&e->align_tok);
    e->loaded = 0;
    e->resident_bytes = 0;
}

static char *read_text_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); return NULL; }
    char *s = (char *)malloc((size_t)sz + 1);
    if (!s || fread(s, 1, (size_t)sz, fp) != (size_t)sz) { free(s); fclose(fp); return NULL; }
    s[sz] = '\0';
    fclose(fp);
    if (out_len) *out_len = (size_t)sz;
    return s;
}

static int load_locked(CohereAsrEngine *e, char *err, size_t errcap) {
    if (e->loaded) return 0;

    char path[1200];
    snprintf(path, sizeof(path), "%s/model.safetensors", e->model_dir);
    if (st_open(&e->st, path, err, errcap) != 0) return -1;

    /* Optional fp8_scales.safetensors */
    snprintf(path, sizeof(path), "%s/fp8_scales.safetensors", e->model_dir);
    if (access(path, R_OK) == 0 && st_open(&e->fp8_st, path, err, errcap) == 0) {
        e->has_fp8_scales = 1;
    }

    /* Auto-detect Nano vs 2B geometry directly from tensor shapes */
    const StTensor *fn = st_find(&e->st, "encoder.final_norm.weight");
    const StTensor *emb = st_find(&e->st, "transf_decoder._decoder.embedding.token_embedding.weight");
    const StTensor *ff1 = st_find(&e->st, "encoder.layers.0.feed_forward1.gate_proj.weight");
    if (!fn || !emb || !ff1 || fn->ndim < 1 || emb->ndim < 2 || ff1->ndim < 2) {
        set_err(err, errcap, "model.safetensors missing core Cohere Transcribe 2 tensors");
        free_gpu_resources(e);
        return -1;
    }
    e->enc_dim = (int)fn->shape[0];
    e->enc_inter = (int)ff1->shape[0];
    e->enc_heads = 8;
    e->enc_head_dim = e->enc_dim / e->enc_heads;
    e->vocab_size = (int)emb->shape[0];
    e->dec_dim = (int)emb->shape[1];
    e->dec_heads = 8;
    e->dec_kv_heads = 4;
    e->dec_head_dim = 128;
    e->dec_inter = 3072;
    e->rms_eps = 2.44140625e-10f;
    e->rope_theta = 10000.0f;

    /* Count encoder & decoder layers */
    e->enc_layers = 0;
    for (int i = 0; i < COA_MAX_ENC_LAYERS; i++) {
        char tn[128];
        snprintf(tn, sizeof(tn), "encoder.layers.%d.norm_self_att.weight", i);
        if (!st_find(&e->st, tn)) break;
        e->enc_layers = i + 1;
    }
    e->dec_layers = 0;
    for (int i = 0; i < COA_MAX_DEC_LAYERS; i++) {
        char tn[128];
        snprintf(tn, sizeof(tn), "transf_decoder._decoder.layers.%d.self_norm.weight", i);
        if (!st_find(&e->st, tn)) break;
        e->dec_layers = i + 1;
    }
    if (e->enc_layers == 0 || e->dec_layers == 0) {
        set_err(err, errcap, "detected 0 encoder or decoder layers");
        free_gpu_resources(e);
        return -1;
    }
    e->align_ctc_layer = 8;
    e->align_boundary_layer = (e->enc_layers >= 48) ? 24 : 18;
    e->has_alignment_head = (st_find(&e->st, "aux_ctc.heads.8.net.1.weight") != NULL &&
                             st_find(&e->st, "aux_ctc.boundary_head.out.weight") != NULL);

    /* Load tokenizers */
    snprintf(path, sizeof(path), "%s/tokenizer.json", e->model_dir);
    if (tok_load(&e->tok, path, e->vocab_size, err, errcap) != 0) {
        free_gpu_resources(e);
        return -1;
    }
    snprintf(path, sizeof(path), "%s/alignment_tokenizer/tokenizer.json", e->model_dir);
    if (access(path, R_OK) == 0) {
        (void)tok_load(&e->align_tok, path, COA_ALIGN_VOCAB, err, errcap);
    }

    /* Mel filterbank & Hann window: prefer checkpoint tensors, fallback to Coax sf_nemo_spec */
    const StTensor *fb_t = st_find(&e->st, "preprocessor.featurizer.fb");
    const StTensor *win_t = st_find(&e->st, "preprocessor.featurizer.window");
    if (fb_t && win_t && fb_t->byte_len == 128 * 257 * 2 && win_t->byte_len == 400 * 2) {
        const uint16_t *fb16 = (const uint16_t *)(e->st.mapped + fb_t->data_offset);
        const uint16_t *win16 = (const uint16_t *)(e->st.mapped + win_t->data_offset);
        for (int i = 0; i < 128 * 257; i++) e->mel_fb[i] = bf16_to_f32(fb16[i]);
        for (int i = 0; i < 400; i++) e->mel_win[i] = bf16_to_f32(win16[i]);
    } else {
        coax_v_f32 vfb = { e->mel_fb, 128 * 257 };
        coax_v_f32 vwin = { e->mel_win, 400 };
        if (coa_default_mel_tables(vfb, vwin) != 0) {
            set_err(err, errcap, "failed building default mel tables");
            free_gpu_resources(e);
            return -1;
        }
    }

    /* Open Metal device and compile Coax-generated kernels */
    PmDeviceInfo info;
    if (pm_open(&info) != PM_OK) {
        set_err(err, errcap, "Metal open failed: %s", pm_log());
        free_gpu_resources(e);
        return -1;
    }
    size_t klen = 0;
    char *ksrc = read_text_file(e->kernel_path, &klen);
    if (!ksrc) {
        set_err(err, errcap, "cannot read Metal kernel file: %s", e->kernel_path);
        free_gpu_resources(e);
        return -1;
    }
    double compile_s = 0.0;
    PmStatus st_c = pm_compile_fast(ksrc, klen, "cohere_asr_v2", &e->mod, &compile_s);
    free(ksrc);
    if (st_c != PM_OK) {
        set_err(err, errcap, "Metal compile failed: %s", pm_log());
        free_gpu_resources(e);
        return -1;
    }
    if (pm_kernels_batch(e->mod, KERNEL_NAMES, K_COUNT, e->kernels) != PM_OK) {
        set_err(err, errcap, "Metal kernel bind failed: %s", pm_log());
        free_gpu_resources(e);
        return -1;
    }

    /* Map weights into Metal shared memory (zero-copy pm_wrap when page-aligned, fallback to copy) */
    e->weights_buf_wrapped = 0;
    if (pm_wrap(e->st.mapped, e->st.mapped_len, &e->weights_buf) == PM_OK) {
        e->weights_buf_wrapped = 1;
    } else {
        if (pm_alloc_unset(e->st.file_size, &e->weights_buf) != PM_OK) {
            set_err(err, errcap, "Metal alloc weights (%zu bytes) failed", e->st.file_size);
            free_gpu_resources(e);
            return -1;
        }
        memcpy(pm_contents(e->weights_buf), e->st.mapped, e->st.file_size);
    }
    pm_mark_readonly(e->weights_buf);
    e->weight_bytes = e->st.file_size;

    if (pm_alloc(64, &e->dummy_bias_buf) != PM_OK) { free_gpu_resources(e); return -1; }
    pm_mark_readonly(e->dummy_bias_buf);

    /* Allocate Q8_0 weight buffer if Q8_0 quantization is enabled */
    uint16_t *q8_ptr = NULL;
    size_t q8_cursor_hw = 0;
    if (e->quant == COHERE_ASR_QUANT_Q8_0) {
        /* Upper bound: ~54% of BF16 weight bytes + margin */
        size_t q8_bytes = (size_t)((double)e->st.file_size * 0.60) + (8u << 20);
        if (pm_alloc_unset(q8_bytes, &e->q8_buf) != PM_OK) {
            set_err(err, errcap, "Metal alloc Q8_0 buffer failed");
            free_gpu_resources(e);
            return -1;
        }
        q8_ptr = (uint16_t *)pm_contents(e->q8_buf);
    }

    /* Fold BatchNorm1d into depthwise Conv1d weights for every encoder layer */
    size_t bn_floats_per_layer = (size_t)e->enc_dim * 9 + (size_t)e->enc_dim;
    size_t bn_total_bytes = bn_floats_per_layer * (size_t)e->enc_layers * sizeof(float);
    if (pm_alloc_unset(bn_total_bytes, &e->folded_bn_buf) != PM_OK) {
        set_err(err, errcap, "Metal alloc folded BN buffer failed");
        free_gpu_resources(e);
        return -1;
    }
    float *bn_dst = (float *)pm_contents(e->folded_bn_buf);

    /* Bind subsampler weights */
    if (bind_bf16_tensor(e, "encoder.pre_encode.conv.0.weight", &e->sub_c0_w, 1, err, errcap) != 0 ||
        bind_bf16_tensor(e, "encoder.pre_encode.conv.0.bias",   &e->sub_c0_b, 1, err, errcap) != 0 ||
        bind_bf16_tensor(e, "encoder.pre_encode.conv.2.weight", &e->sub_c2_w, 1, err, errcap) != 0 ||
        bind_bf16_tensor(e, "encoder.pre_encode.conv.2.bias",   &e->sub_c2_b, 1, err, errcap) != 0 ||
        bind_bf16_tensor(e, "encoder.pre_encode.conv.3.weight", &e->sub_c3_w, 1, err, errcap) != 0 ||
        bind_bf16_tensor(e, "encoder.pre_encode.conv.3.bias",   &e->sub_c3_b, 1, err, errcap) != 0 ||
        bind_bf16_tensor(e, "encoder.pre_encode.conv.5.weight", &e->sub_c5_w, 1, err, errcap) != 0 ||
        bind_bf16_tensor(e, "encoder.pre_encode.conv.5.bias",   &e->sub_c5_b, 1, err, errcap) != 0 ||
        bind_bf16_tensor(e, "encoder.pre_encode.conv.6.weight", &e->sub_c6_w, 1, err, errcap) != 0 ||
        bind_bf16_tensor(e, "encoder.pre_encode.conv.6.bias",   &e->sub_c6_b, 1, err, errcap) != 0 ||
        bind_linear_tensor(e, "encoder.pre_encode.out.weight", e->enc_dim, 4096, &e->sub_out_w, &q8_cursor_hw, q8_ptr, err, errcap) != 0 ||
        bind_bf16_tensor(e, "encoder.pre_encode.out.bias",      &e->sub_out_b, 1, err, errcap) != 0) {
        free_gpu_resources(e);
        return -1;
    }

    /* Bind encoder layers */
    int D = e->enc_dim;
    int I = e->enc_inter;
    for (int l = 0; l < e->enc_layers; l++) {
        EncLayerW *lw = &e->enc_w[l];
        char n[160];
        #define B_BF16(field, suffix) do { snprintf(n, sizeof(n), "encoder.layers.%d." suffix, l); if (bind_bf16_tensor(e, n, &(lw->field), 1, err, errcap) != 0) { free_gpu_resources(e); return -1; } } while (0)
        #define B_LIN(field, r, c, suffix) do { snprintf(n, sizeof(n), "encoder.layers.%d." suffix, l); if (bind_linear_tensor(e, n, r, c, &(lw->field), &q8_cursor_hw, q8_ptr, err, errcap) != 0) { free_gpu_resources(e); return -1; } } while (0)

        B_BF16(norm_ff1, "norm_feed_forward1.weight");
        B_LIN(ff1_gate_w, I, D, "feed_forward1.gate_proj.weight");
        B_BF16(ff1_gate_b, "feed_forward1.gate_proj.bias");
        B_LIN(ff1_up_w, I, D, "feed_forward1.up_proj.weight");
        B_BF16(ff1_up_b, "feed_forward1.up_proj.bias");
        B_LIN(ff1_down_w, D, I, "feed_forward1.down_proj.weight");
        B_BF16(ff1_down_b, "feed_forward1.down_proj.bias");

        B_BF16(norm_att, "norm_self_att.weight");
        B_LIN(att_q_w, D, D, "self_attn.linear_q.weight");
        B_LIN(att_k_w, D, D, "self_attn.linear_k.weight");
        B_LIN(att_v_w, D, D, "self_attn.linear_v.weight");
        B_LIN(att_o_w, D, D, "self_attn.linear_out.weight");
        B_BF16(att_o_b, "self_attn.linear_out.bias");
        B_BF16(att_q_norm, "self_attn.q_norm.weight");
        B_BF16(att_k_norm, "self_attn.k_norm.weight");

        B_BF16(norm_conv, "norm_conv.weight");
        B_LIN(conv_pw1_w, 2 * D, D, "conv.pointwise_conv1.weight");
        B_BF16(conv_pw1_b, "conv.pointwise_conv1.bias");
        B_LIN(conv_pw2_w, D, D, "conv.pointwise_conv2.weight");
        B_BF16(conv_pw2_b, "conv.pointwise_conv2.bias");

        /* Fold BatchNorm1d (eps=1e-5) into depthwise_conv (k=9) */
        snprintf(n, sizeof(n), "encoder.layers.%d.conv.depthwise_conv.weight", l);
        const StTensor *dw_w = st_find(&e->st, n);
        snprintf(n, sizeof(n), "encoder.layers.%d.conv.depthwise_conv.bias", l);
        const StTensor *dw_b = st_find(&e->st, n);
        snprintf(n, sizeof(n), "encoder.layers.%d.conv.batch_norm.weight", l);
        const StTensor *bn_g = st_find(&e->st, n);
        snprintf(n, sizeof(n), "encoder.layers.%d.conv.batch_norm.bias", l);
        const StTensor *bn_be = st_find(&e->st, n);
        snprintf(n, sizeof(n), "encoder.layers.%d.conv.batch_norm.running_mean", l);
        const StTensor *bn_m = st_find(&e->st, n);
        snprintf(n, sizeof(n), "encoder.layers.%d.conv.batch_norm.running_var", l);
        const StTensor *bn_v = st_find(&e->st, n);
        if (!dw_w || !dw_b || !bn_g || !bn_be || !bn_m || !bn_v) {
            set_err(err, errcap, "missing conv/bn tensors in encoder layer %d", l);
            free_gpu_resources(e);
            return -1;
        }
        const uint16_t *p_dw_w = (const uint16_t *)(e->st.mapped + dw_w->data_offset);
        const uint16_t *p_dw_b = (const uint16_t *)(e->st.mapped + dw_b->data_offset);
        const uint16_t *p_g    = (const uint16_t *)(e->st.mapped + bn_g->data_offset);
        const uint16_t *p_be   = (const uint16_t *)(e->st.mapped + bn_be->data_offset);
        const uint16_t *p_m    = (const uint16_t *)(e->st.mapped + bn_m->data_offset);
        const uint16_t *p_v    = (const uint16_t *)(e->st.mapped + bn_v->data_offset);

        size_t w_off_f = (size_t)l * bn_floats_per_layer;
        size_t b_off_f = w_off_f + (size_t)D * 9;
        float *out_w = bn_dst + w_off_f;
        float *out_b = bn_dst + b_off_f;
        for (int c = 0; c < D; c++) {
            float scale = bf16_to_f32(p_g[c]) / sqrtf(bf16_to_f32(p_v[c]) + 1e-5f);
            for (int k = 0; k < 9; k++) {
                out_w[c * 9 + k] = bf16_to_f32(p_dw_w[c * 9 + k]) * scale;
            }
            out_b[c] = (bf16_to_f32(p_dw_b[c]) - bf16_to_f32(p_m[c])) * scale + bf16_to_f32(p_be[c]);
        }
        lw->conv_dw_fold_w = (GpuTensor){ e->folded_bn_buf, w_off_f * sizeof(float), (size_t)D * 9, 0, 1.0f };
        lw->conv_dw_fold_b = (GpuTensor){ e->folded_bn_buf, b_off_f * sizeof(float), (size_t)D, 0, 1.0f };

        B_BF16(norm_ff2, "norm_feed_forward2.weight");
        B_LIN(ff2_gate_w, I, D, "feed_forward2.gate_proj.weight");
        B_BF16(ff2_gate_b, "feed_forward2.gate_proj.bias");
        B_LIN(ff2_up_w, I, D, "feed_forward2.up_proj.weight");
        B_BF16(ff2_up_b, "feed_forward2.up_proj.bias");
        B_LIN(ff2_down_w, D, I, "feed_forward2.down_proj.weight");
        B_BF16(ff2_down_b, "feed_forward2.down_proj.bias");

        #undef B_BF16
        #undef B_LIN
    }
    pm_mark_readonly(e->folded_bn_buf);

    if (bind_bf16_tensor(e, "encoder.final_norm.weight", &e->enc_final_norm, 1, err, errcap) != 0 ||
        bind_bf16_tensor(e, "transf_decoder._decoder.embedding.token_embedding.weight", &e->dec_embed, 1, err, errcap) != 0 ||
        bind_linear_tensor(e, "transf_decoder._decoder.encoder_bridge.weight", e->dec_dim, e->enc_dim, &e->dec_bridge, &q8_cursor_hw, q8_ptr, err, errcap) != 0 ||
        bind_bf16_tensor(e, "transf_decoder._decoder.final_norm.weight", &e->dec_final_norm, 1, err, errcap) != 0) {
        free_gpu_resources(e);
        return -1;
    }

    /* Bind decoder layers */
    int DD = e->dec_dim;
    int DKV = e->dec_kv_heads * e->dec_head_dim;
    int DI = e->dec_inter;
    for (int l = 0; l < e->dec_layers; l++) {
        DecLayerW *dw = &e->dec_w[l];
        char n[160];
        #define D_BF16(field, suffix) do { snprintf(n, sizeof(n), "transf_decoder._decoder.layers.%d." suffix, l); if (bind_bf16_tensor(e, n, &(dw->field), 1, err, errcap) != 0) { free_gpu_resources(e); return -1; } } while (0)
        #define D_LIN(field, r, c, suffix) do { snprintf(n, sizeof(n), "transf_decoder._decoder.layers.%d." suffix, l); if (bind_linear_tensor(e, n, r, c, &(dw->field), &q8_cursor_hw, q8_ptr, err, errcap) != 0) { free_gpu_resources(e); return -1; } } while (0)

        D_BF16(self_norm, "self_norm.weight");
        D_LIN(self_q_w, DD, DD, "self_attention.q_proj.weight");
        D_LIN(self_k_w, DKV, DD, "self_attention.k_proj.weight");
        D_LIN(self_v_w, DKV, DD, "self_attention.v_proj.weight");
        D_LIN(self_o_w, DD, DD, "self_attention.o_proj.weight");
        D_BF16(self_q_norm, "self_attention.q_norm.weight");
        D_BF16(self_k_norm, "self_attention.k_norm.weight");

        D_BF16(cross_norm, "cross_norm.weight");
        D_LIN(cross_q_w, DD, DD, "cross_attention.q_proj.weight");
        D_LIN(cross_k_w, DD, DD, "cross_attention.k_proj.weight");
        D_LIN(cross_v_w, DD, DD, "cross_attention.v_proj.weight");
        D_LIN(cross_o_w, DD, DD, "cross_attention.o_proj.weight");
        D_BF16(cross_q_norm, "cross_attention.q_norm.weight");
        D_BF16(cross_k_norm, "cross_attention.k_norm.weight");

        D_BF16(ffn_norm, "ffn_norm.weight");
        D_LIN(ffn_gate_w, DI, DD, "ffn.gate_proj.weight");
        D_LIN(ffn_up_w, DI, DD, "ffn.up_proj.weight");
        D_LIN(ffn_down_w, DD, DI, "ffn.down_proj.weight");

        #undef D_BF16
        #undef D_LIN
    }

    if (e->q8_buf) {
        pm_mark_readonly(e->q8_buf);
        e->weight_bytes = q8_cursor_hw * 2 + (size_t)(e->vocab_size * e->dec_dim * 2);
    }

    /* Bind alignment head weights if present (#1203) */
    if (e->has_alignment_head) {
        int ok = 1;
        ok &= (bind_bf16_tensor(e, "aux_ctc.heads.8.net.1.weight", &e->align_w.ctc_w, 0, err, errcap) == 0);
        ok &= (bind_bf16_tensor(e, "aux_ctc.heads.8.net.1.bias",   &e->align_w.ctc_b, 0, err, errcap) == 0);
        ok &= (bind_bf16_tensor(e, "aux_ctc.boundary_head.enc_proj.weight", &e->align_w.enc_proj_w, 0, err, errcap) == 0);
        ok &= (bind_bf16_tensor(e, "aux_ctc.boundary_head.enc_proj.bias",   &e->align_w.enc_proj_b, 0, err, errcap) == 0);
        ok &= (bind_bf16_tensor(e, "aux_ctc.boundary_head.sub",             &e->align_w.sub_emb,    0, err, errcap) == 0);
        ok &= (bind_bf16_tensor(e, "aux_ctc.boundary_head.mel_proj.weight", &e->align_w.mel_proj_w, 0, err, errcap) == 0);
        ok &= (bind_bf16_tensor(e, "aux_ctc.boundary_head.mel_proj.bias",   &e->align_w.mel_proj_b, 0, err, errcap) == 0);
        for (int b = 0; b < 4 && ok; b++) {
            char n[128];
            snprintf(n, sizeof(n), "aux_ctc.boundary_head.blocks.%d.norm.weight", b); ok &= (bind_bf16_tensor(e, n, &e->align_w.blk_norm_w[b], 0, err, errcap) == 0);
            snprintf(n, sizeof(n), "aux_ctc.boundary_head.blocks.%d.norm.bias",   b); ok &= (bind_bf16_tensor(e, n, &e->align_w.blk_norm_b[b], 0, err, errcap) == 0);
            snprintf(n, sizeof(n), "aux_ctc.boundary_head.blocks.%d.conv.weight", b); ok &= (bind_bf16_tensor(e, n, &e->align_w.blk_conv_w[b], 0, err, errcap) == 0);
            snprintf(n, sizeof(n), "aux_ctc.boundary_head.blocks.%d.conv.bias",   b); ok &= (bind_bf16_tensor(e, n, &e->align_w.blk_conv_b[b], 0, err, errcap) == 0);
            snprintf(n, sizeof(n), "aux_ctc.boundary_head.blocks.%d.pw.weight",   b); ok &= (bind_bf16_tensor(e, n, &e->align_w.blk_pw_w[b],   0, err, errcap) == 0);
            snprintf(n, sizeof(n), "aux_ctc.boundary_head.blocks.%d.pw.bias",     b); ok &= (bind_bf16_tensor(e, n, &e->align_w.blk_pw_b[b],   0, err, errcap) == 0);
        }
        ok &= (bind_bf16_tensor(e, "aux_ctc.boundary_head.out.weight", &e->align_w.out_w, 0, err, errcap) == 0);
        ok &= (bind_bf16_tensor(e, "aux_ctc.boundary_head.out.bias",   &e->align_w.out_b, 0, err, errcap) == 0);
        if (!ok) e->has_alignment_head = 0;
    }

    /* Allocate reusable GPU scratch buffers */
    size_t scratch_bytes = 0;
    #define ALLOC_S(buf, bytes) do { size_t _b = (bytes); if (pm_alloc_unset(_b, &(buf)) != PM_OK) { set_err(err, errcap, "Metal alloc scratch %zu failed", _b); free_gpu_resources(e); return -1; } scratch_bytes += _b; } while (0)

    ALLOC_S(e->b_mel,          (size_t)COA_MAX_MEL_FRAMES * 128 * sizeof(float));
    ALLOC_S(e->b_sub_a,        (size_t)256 * 1754 * 64 * sizeof(float));
    ALLOC_S(e->b_sub_b,        (size_t)256 * 878 * 32 * sizeof(float));
    ALLOC_S(e->b_enc_x,        (size_t)COA_MAX_ENC_FRAMES * (size_t)D * sizeof(float));
    ALLOC_S(e->b_enc_norm,     (size_t)COA_MAX_ENC_FRAMES * (size_t)D * sizeof(float));
    ALLOC_S(e->b_enc_tmp1,     (size_t)COA_MAX_ENC_FRAMES * (size_t)(I > 4096 ? I : 4096) * sizeof(float));
    ALLOC_S(e->b_enc_tmp2,     (size_t)COA_MAX_ENC_FRAMES * (size_t)(I > 2 * D ? I : 2 * D) * sizeof(float));
    ALLOC_S(e->b_enc_q,        (size_t)COA_MAX_ENC_FRAMES * (size_t)D * sizeof(float));
    ALLOC_S(e->b_enc_k,        (size_t)COA_MAX_ENC_FRAMES * (size_t)D * sizeof(float));
    ALLOC_S(e->b_enc_v,        (size_t)COA_MAX_ENC_FRAMES * (size_t)D * sizeof(float));
    ALLOC_S(e->b_enc_ctc_tap,  (size_t)COA_MAX_ENC_FRAMES * (size_t)D * sizeof(float));
    ALLOC_S(e->b_enc_bnd_tap,  (size_t)COA_MAX_ENC_FRAMES * (size_t)D * sizeof(float));
    ALLOC_S(e->b_enc_proj,     (size_t)COA_MAX_ENC_FRAMES * (size_t)DD * sizeof(float));

    for (int l = 0; l < e->dec_layers; l++) {
        ALLOC_S(e->b_cross_k[l], (size_t)COA_MAX_ENC_FRAMES * (size_t)DD * sizeof(float));
        ALLOC_S(e->b_cross_v[l], (size_t)COA_MAX_ENC_FRAMES * (size_t)DD * sizeof(float));
        ALLOC_S(e->b_self_k[l],  (size_t)COA_MAX_DEC_STEPS * (size_t)DKV * sizeof(float));
        ALLOC_S(e->b_self_v[l],  (size_t)COA_MAX_DEC_STEPS * (size_t)DKV * sizeof(float));
    }

    ALLOC_S(e->b_dec_h,      (size_t)DD * sizeof(float));
    ALLOC_S(e->b_dec_norm,   (size_t)DD * sizeof(float));
    ALLOC_S(e->b_dec_q,      (size_t)DD * sizeof(float));
    ALLOC_S(e->b_dec_k,      (size_t)DKV * sizeof(float));
    ALLOC_S(e->b_dec_v,      (size_t)DKV * sizeof(float));
    ALLOC_S(e->b_dec_attn,   (size_t)DD * sizeof(float));
    ALLOC_S(e->b_dec_g,      (size_t)DI * sizeof(float));
    ALLOC_S(e->b_dec_u,      (size_t)DI * sizeof(float));
    ALLOC_S(e->b_dec_logits, (size_t)e->vocab_size * sizeof(float));
    ALLOC_S(e->b_dec_argmax, 16);

    #undef ALLOC_S

    e->resident_bytes = e->weight_bytes + bn_total_bytes + scratch_bytes;
    e->loaded = 1;
    return 0;
}

/* ---- GPU Launch Helpers ---- */

static PmStatus launch_gemm(
    CohereAsrEngine *e, PmBatch batch,
    int rows, int cols, int n_tok,
    const GpuTensor *w, const GpuTensor *b_opt,
    int add, float res_scale,
    PmBuffer x_buf, size_t x_cnt,
    PmBuffer y_buf, size_t y_cnt
) {
    int r_tiles = (rows + 31) / 32;
    int t_tiles = (n_tok + 63) / 64;
    int64_t items = (int64_t)r_tiles * (int64_t)t_tiles;
    PmArg args[10] = {
        arg_i(rows), arg_i(cols), arg_i(n_tok),
        arg_i(b_opt ? 1 : 0), arg_i(add), arg_f(res_scale),
        arg_gt(w),
        b_opt ? arg_gt(b_opt) : arg_v(e->dummy_bias_buf, 0, 1),
        arg_v(x_buf, 0, x_cnt),
        arg_v(y_buf, 0, y_cnt)
    };
    PmKernel kn = w->is_q8_0 ? e->kernels[K_GEMM_Q8_0] : e->kernels[K_GEMM_BF16];
    return pm_launch(batch, kn, items, 128, 128, args, 10);
}

static PmStatus launch_matvec(
    CohereAsrEngine *e, PmBatch batch,
    int rows, int cols,
    const GpuTensor *w, const GpuTensor *b_opt,
    int add,
    PmBuffer x_buf, size_t x_cnt,
    PmBuffer y_buf, size_t y_cnt
) {
    int64_t items = (rows + 7) / 8;
    PmArg args[8] = {
        arg_i(rows), arg_i(cols),
        arg_i(b_opt ? 1 : 0), arg_i(add),
        arg_gt(w),
        b_opt ? arg_gt(b_opt) : arg_v(e->dummy_bias_buf, 0, 1),
        arg_v(x_buf, 0, x_cnt),
        arg_v(y_buf, 0, y_cnt)
    };
    PmKernel kn = w->is_q8_0 ? e->kernels[K_MATVEC_Q8_0] : e->kernels[K_MATVEC_BF16];
    return pm_launch(batch, kn, items, 128, 128, args, 8);
}

static PmStatus launch_rmsnorm(
    CohereAsrEngine *e, PmBatch batch,
    int rows, int dim, const GpuTensor *w,
    PmBuffer x_buf, PmBuffer y_buf
) {
    PmArg args[6] = {
        arg_i(rows), arg_i(dim), arg_f(e->rms_eps),
        arg_v(x_buf, 0, (size_t)rows * (size_t)dim),
        arg_gt(w),
        arg_v(y_buf, 0, (size_t)rows * (size_t)dim)
    };
    return pm_launch(batch, e->kernels[K_RMSNORM], rows, 128, 128, args, 6);
}

/* ---- Single-Chunk Transcription + Optional Alignment Head ---- */

static int transcribe_chunk_locked(
    CohereAsrEngine *e,
    const float *samples,
    size_t n_samples,
    const CohereAsrOptions *opts,
    int lang_id,
    double chunk_offset_s,
    char **out_text,
    CohereAsrWord **out_words,
    size_t *out_word_count,
    int *out_tokens,
    double *mel_ms,
    double *enc_ms,
    double *dec_ms,
    double *aln_ms,
    char *err,
    size_t errcap
) {
    double t0 = now_ms();
    float *mel_ptr = (float *)pm_contents(e->b_mel);
    coax_v_f32 v_in  = { (float *)samples, (int64_t)n_samples };
    coax_v_f32 v_fb  = { e->mel_fb, 128 * 257 };
    coax_v_f32 v_win = { e->mel_win, 400 };
    coax_v_f32 v_mel = { mel_ptr, COA_MAX_MEL_FRAMES * 128 };
    int64_t t_mel = coa_extract_mel(v_in, v_fb, v_win, v_mel);
    if (t_mel < 2) {
        *out_text = strdup("");
        return 0;
    }
    *mel_ms += (now_ms() - t0);

    int t1 = (int)((t_mel - 1) / 2 + 1);
    int t2 = (t1 - 1) / 2 + 1;
    int t3 = (t2 - 1) / 2 + 1;
    if (t3 <= 0 || t3 > COA_MAX_ENC_FRAMES) {
        set_err(err, errcap, "encoded frame count %d out of range", t3);
        return -1;
    }

    int D = e->enc_dim;
    int I = e->enc_inter;
    int H = e->enc_heads;
    int HD = e->enc_head_dim;
    int DD = e->dec_dim;
    int DKV = e->dec_kv_heads * e->dec_head_dim;
    int DI = e->dec_inter;
    int want_align = (opts->word_timestamps && e->has_alignment_head);

    /* ---- 1. Encoder + Cross-Attention KV Precomputation ---- */
    double t1_ms = now_ms();
    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) { set_err(err, errcap, "pm_begin failed: %s", pm_log()); return -1; }

    /* Pre-encode subsampling:
       Stage 0: [t_mel, 128] -> b_sub_a [256, t1, 64] */
    {
        PmArg a[7] = {
            arg_i(t_mel), arg_i(128), arg_i(256),
            arg_v(e->b_mel, 0, (size_t)t_mel * 128),
            arg_gt(&e->sub_c0_w), arg_gt(&e->sub_c0_b),
            arg_v(e->b_sub_a, 0, (size_t)256 * (size_t)t1 * 64)
        };
        pm_launch(batch, e->kernels[K_CONV2D_S2_SILU], (int64_t)256 * t1 * 64, 1, 256, a, 7);
    }
    /* Stage 1: dw [256, t1, 64] -> b_sub_b [256, t2, 32], pw -> b_sub_a [256, t2, 32] */
    {
        PmArg a[7] = {
            arg_i(t1), arg_i(64), arg_i(256),
            arg_v(e->b_sub_a, 0, (size_t)256 * (size_t)t1 * 64),
            arg_gt(&e->sub_c2_w), arg_gt(&e->sub_c2_b),
            arg_v(e->b_sub_b, 0, (size_t)256 * (size_t)t2 * 32)
        };
        pm_launch(batch, e->kernels[K_DWCONV2D_S2], (int64_t)256 * t2 * 32, 1, 256, a, 7);
    }
    {
        PmArg a[8] = {
            arg_i(t2), arg_i(32), arg_i(256), arg_i(256),
            arg_v(e->b_sub_b, 0, (size_t)256 * (size_t)t2 * 32),
            arg_gt(&e->sub_c3_w), arg_gt(&e->sub_c3_b),
            arg_v(e->b_sub_a, 0, (size_t)256 * (size_t)t2 * 32)
        };
        pm_launch(batch, e->kernels[K_PWCONV2D_SILU], (int64_t)256 * t2 * 32, 1, 256, a, 8);
    }
    /* Stage 2: dw [256, t2, 32] -> b_sub_b [256, t3, 16], pw -> b_sub_a [256, t3, 16] */
    {
        PmArg a[7] = {
            arg_i(t2), arg_i(32), arg_i(256),
            arg_v(e->b_sub_a, 0, (size_t)256 * (size_t)t2 * 32),
            arg_gt(&e->sub_c5_w), arg_gt(&e->sub_c5_b),
            arg_v(e->b_sub_b, 0, (size_t)256 * (size_t)t3 * 16)
        };
        pm_launch(batch, e->kernels[K_DWCONV2D_S2], (int64_t)256 * t3 * 16, 1, 256, a, 7);
    }
    {
        PmArg a[8] = {
            arg_i(t3), arg_i(16), arg_i(256), arg_i(256),
            arg_v(e->b_sub_b, 0, (size_t)256 * (size_t)t3 * 16),
            arg_gt(&e->sub_c6_w), arg_gt(&e->sub_c6_b),
            arg_v(e->b_sub_a, 0, (size_t)256 * (size_t)t3 * 16)
        };
        pm_launch(batch, e->kernels[K_PWCONV2D_SILU], (int64_t)256 * t3 * 16, 1, 256, a, 8);
    }
    /* Gather [256, t3, 16] -> b_enc_tmp1 [t3, 4096], then linear out -> b_enc_x [t3, D] */
    {
        PmArg a[5] = {
            arg_i(t3), arg_i(16), arg_i(256),
            arg_v(e->b_sub_a, 0, (size_t)256 * (size_t)t3 * 16),
            arg_v(e->b_enc_tmp1, 0, (size_t)t3 * 4096)
        };
        pm_launch(batch, e->kernels[K_SUB_GATHER], (int64_t)t3 * 4096, 1, 256, a, 5);
    }
    launch_gemm(e, batch, D, 4096, t3, &e->sub_out_w, &e->sub_out_b, 0, 1.0f,
                e->b_enc_tmp1, (size_t)t3 * 4096, e->b_enc_x, (size_t)t3 * (size_t)D);

    /* Conformer layers 0 .. enc_layers-1 */
    for (int l = 0; l < e->enc_layers; l++) {
        EncLayerW *lw = &e->enc_w[l];
        size_t td = (size_t)t3 * (size_t)D;
        size_t ti = (size_t)t3 * (size_t)I;

        /* 1. Half-step SwiGLU FFN1 */
        launch_rmsnorm(e, batch, t3, D, &lw->norm_ff1, e->b_enc_x, e->b_enc_norm);
        launch_gemm(e, batch, I, D, t3, &lw->ff1_gate_w, &lw->ff1_gate_b, 0, 1.0f, e->b_enc_norm, td, e->b_enc_tmp1, ti);
        launch_gemm(e, batch, I, D, t3, &lw->ff1_up_w,   &lw->ff1_up_b,   0, 1.0f, e->b_enc_norm, td, e->b_enc_tmp2, ti);
        {
            PmArg a[3] = { arg_v(e->b_enc_tmp1, 0, ti), arg_v(e->b_enc_tmp2, 0, ti), arg_v(e->b_enc_tmp1, 0, ti) };
            pm_launch(batch, e->kernels[K_SWIGLU_MUL], (int64_t)ti, 1, 256, a, 3);
        }
        launch_gemm(e, batch, D, I, t3, &lw->ff1_down_w, &lw->ff1_down_b, 1, 0.5f, e->b_enc_tmp1, ti, e->b_enc_x, td);

        /* 2. Bidirectional Self-Attention with per-head QK-Norm + RoPE */
        launch_rmsnorm(e, batch, t3, D, &lw->norm_att, e->b_enc_x, e->b_enc_norm);
        launch_gemm(e, batch, D, D, t3, &lw->att_q_w, NULL, 0, 1.0f, e->b_enc_norm, td, e->b_enc_q, td);
        launch_gemm(e, batch, D, D, t3, &lw->att_k_w, NULL, 0, 1.0f, e->b_enc_norm, td, e->b_enc_k, td);
        launch_gemm(e, batch, D, D, t3, &lw->att_v_w, NULL, 0, 1.0f, e->b_enc_norm, td, e->b_enc_v, td);
        {
            PmArg aq[8] = { arg_i(H), arg_i(HD), arg_i(0), arg_i(1), arg_f(e->rms_eps), arg_f(e->rope_theta), arg_gt(&lw->att_q_norm), arg_v(e->b_enc_q, 0, td) };
            pm_launch(batch, e->kernels[K_QKNORM_ROPE], (int64_t)t3 * H, 1, 128, aq, 8);
            PmArg ak[8] = { arg_i(H), arg_i(HD), arg_i(0), arg_i(1), arg_f(e->rms_eps), arg_f(e->rope_theta), arg_gt(&lw->att_k_norm), arg_v(e->b_enc_k, 0, td) };
            pm_launch(batch, e->kernels[K_QKNORM_ROPE], (int64_t)t3 * H, 1, 128, ak, 8);
        }
        {
            PmArg aa[7] = { arg_i(t3), arg_i(H), arg_i(HD), arg_v(e->b_enc_q, 0, td), arg_v(e->b_enc_k, 0, td), arg_v(e->b_enc_v, 0, td), arg_v(e->b_enc_tmp1, 0, td) };
            pm_launch(batch, e->kernels[K_ENC_ATTN], (int64_t)H * t3, 1, 128, aa, 7);
        }
        launch_gemm(e, batch, D, D, t3, &lw->att_o_w, &lw->att_o_b, 1, 1.0f, e->b_enc_tmp1, td, e->b_enc_x, td);

        /* 3. Conformer Convolution Module */
        launch_rmsnorm(e, batch, t3, D, &lw->norm_conv, e->b_enc_x, e->b_enc_norm);
        launch_gemm(e, batch, 2 * D, D, t3, &lw->conv_pw1_w, &lw->conv_pw1_b, 0, 1.0f, e->b_enc_norm, td, e->b_enc_tmp2, 2 * td);
        {
            PmArg ag[3] = { arg_i(D), arg_v(e->b_enc_tmp2, 0, 2 * td), arg_v(e->b_enc_tmp1, 0, td) };
            pm_launch(batch, e->kernels[K_CONV_GLU], (int64_t)td, 1, 256, ag, 3);
        }
        {
            PmArg ad[7] = { arg_i(t3), arg_i(D), arg_i(9), arg_v(e->b_enc_tmp1, 0, td), arg_gt(&lw->conv_dw_fold_w), arg_gt(&lw->conv_dw_fold_b), arg_v(e->b_enc_norm, 0, td) };
            pm_launch(batch, e->kernels[K_DWCONV1D_SILU], (int64_t)td, 1, 256, ad, 7);
        }
        launch_gemm(e, batch, D, D, t3, &lw->conv_pw2_w, &lw->conv_pw2_b, 1, 1.0f, e->b_enc_norm, td, e->b_enc_x, td);

        /* 4. Half-step SwiGLU FFN2 */
        launch_rmsnorm(e, batch, t3, D, &lw->norm_ff2, e->b_enc_x, e->b_enc_norm);
        launch_gemm(e, batch, I, D, t3, &lw->ff2_gate_w, &lw->ff2_gate_b, 0, 1.0f, e->b_enc_norm, td, e->b_enc_tmp1, ti);
        launch_gemm(e, batch, I, D, t3, &lw->ff2_up_w,   &lw->ff2_up_b,   0, 1.0f, e->b_enc_norm, td, e->b_enc_tmp2, ti);
        {
            PmArg a[3] = { arg_v(e->b_enc_tmp1, 0, ti), arg_v(e->b_enc_tmp2, 0, ti), arg_v(e->b_enc_tmp1, 0, ti) };
            pm_launch(batch, e->kernels[K_SWIGLU_MUL], (int64_t)ti, 1, 256, a, 3);
        }
        launch_gemm(e, batch, D, I, t3, &lw->ff2_down_w, &lw->ff2_down_b, 1, 0.5f, e->b_enc_tmp1, ti, e->b_enc_x, td);

        /* Tap intermediate encoder layers for word timestamps (#1203) */
        if (want_align && (l == e->align_ctc_layer || l == e->align_boundary_layer)) {
            /* Flush current batch to memcpy cleanly on shared memory, or wait after encoder?
               Wait: flushing only twice (at l=8 and l=18/24) adds <0.2ms on Apple Silicon! */
            double gsec = 0.0;
            if (pm_wait(batch, &gsec) != PM_OK) { set_err(err, errcap, "encoder Metal wait failed: %s", pm_log()); return -1; }
            if (l == e->align_ctc_layer) {
                memcpy(pm_contents(e->b_enc_ctc_tap), pm_contents(e->b_enc_x), td * sizeof(float));
            }
            if (l == e->align_boundary_layer) {
                memcpy(pm_contents(e->b_enc_bnd_tap), pm_contents(e->b_enc_x), td * sizeof(float));
            }
            if (pm_begin(&batch) != PM_OK) { set_err(err, errcap, "pm_begin failed: %s", pm_log()); return -1; }
        }
    }

    /* Final encoder RMSNorm + encoder_bridge + precompute cross-attention K/V for every decoder layer */
    launch_rmsnorm(e, batch, t3, D, &e->enc_final_norm, e->b_enc_x, e->b_enc_norm);
    launch_gemm(e, batch, DD, D, t3, &e->dec_bridge, NULL, 0, 1.0f,
                e->b_enc_norm, (size_t)t3 * (size_t)D, e->b_enc_proj, (size_t)t3 * (size_t)DD);

    for (int l = 0; l < e->dec_layers; l++) {
        DecLayerW *dw = &e->dec_w[l];
        size_t tdd = (size_t)t3 * (size_t)DD;
        launch_gemm(e, batch, DD, DD, t3, &dw->cross_k_w, NULL, 0, 1.0f, e->b_enc_proj, tdd, e->b_cross_k[l], tdd);
        launch_gemm(e, batch, DD, DD, t3, &dw->cross_v_w, NULL, 0, 1.0f, e->b_enc_proj, tdd, e->b_cross_v[l], tdd);
        /* Per-head K-norm on cross-attention keys, NO RoPE */
        PmArg ak[8] = {
            arg_i(e->dec_heads), arg_i(e->dec_head_dim), arg_i(0), arg_i(0),
            arg_f(e->rms_eps), arg_f(e->rope_theta),
            arg_gt(&dw->cross_k_norm), arg_v(e->b_cross_k[l], 0, tdd)
        };
        pm_launch(batch, e->kernels[K_QKNORM_ROPE], (int64_t)t3 * e->dec_heads, 1, 128, ak, 8);
    }

    double enc_gpu_s = 0.0;
    if (pm_wait(batch, &enc_gpu_s) != PM_OK) {
        set_err(err, errcap, "encoder GPU error: %s", pm_log());
        return -1;
    }
    *enc_ms += (now_ms() - t1_ms);

    /* ---- 2. Autoregressive GQA Decoder ---- */
    double t2_ms = now_ms();
    int64_t prompt_ids[6];
    coax_v_s64 vp = { prompt_ids, 6 };
    if (coa_build_prompt(opts->clean_mode ? 1 : 0, opts->punctuation ? 1 : 0, lang_id, vp) != 6) {
        set_err(err, errcap, "failed building decoder prompt");
        return -1;
    }

    int max_steps = opts->max_tokens > 0 ? opts->max_tokens : COA_MAX_DEC_STEPS;
    if (max_steps > COA_MAX_DEC_STEPS) max_steps = COA_MAX_DEC_STEPS;

    int gen_ids[COA_MAX_DEC_STEPS];
    int gen_count = 0;
    int cur_tok = (int)prompt_ids[0];
    PmBatch db = NULL;

    for (int pos = 0; pos < max_steps; pos++) {
        if (pos < 6) cur_tok = (int)prompt_ids[pos];

        /* Batch all 6 prompt tokens (pos 0..5) into one GPU submission; 1 submission per generated token after */
        if (!db) {
            if (pm_begin(&db) != PM_OK) { set_err(err, errcap, "decoder pm_begin failed"); return -1; }
        }

        /* Token embedding lookup */
        {
            PmArg ae[4] = { arg_i(cur_tok), arg_i(DD), arg_gt(&e->dec_embed), arg_v(e->b_dec_h, 0, (size_t)DD) };
            pm_launch(db, e->kernels[K_EMBED_BF16], DD, 1, 256, ae, 4);
        }

        for (int l = 0; l < e->dec_layers; l++) {
            DecLayerW *dw = &e->dec_w[l];
            /* Self-attention */
            launch_rmsnorm(e, db, 1, DD, &dw->self_norm, e->b_dec_h, e->b_dec_norm);
            launch_matvec(e, db, DD,  DD, &dw->self_q_w, NULL, 0, e->b_dec_norm, (size_t)DD, e->b_dec_q, (size_t)DD);
            launch_matvec(e, db, DKV, DD, &dw->self_k_w, NULL, 0, e->b_dec_norm, (size_t)DD, e->b_dec_k, (size_t)DKV);
            launch_matvec(e, db, DKV, DD, &dw->self_v_w, NULL, 0, e->b_dec_norm, (size_t)DD, e->b_dec_v, (size_t)DKV);
            {
                PmArg aq[8] = { arg_i(e->dec_heads), arg_i(e->dec_head_dim), arg_i(pos), arg_i(1), arg_f(e->rms_eps), arg_f(e->rope_theta), arg_gt(&dw->self_q_norm), arg_v(e->b_dec_q, 0, (size_t)DD) };
                pm_launch(db, e->kernels[K_QKNORM_ROPE], e->dec_heads, 1, 32, aq, 8);
                PmArg ak[8] = { arg_i(e->dec_kv_heads), arg_i(e->dec_head_dim), arg_i(pos), arg_i(1), arg_f(e->rms_eps), arg_f(e->rope_theta), arg_gt(&dw->self_k_norm), arg_v(e->b_dec_k, 0, (size_t)DKV) };
                pm_launch(db, e->kernels[K_QKNORM_ROPE], e->dec_kv_heads, 1, 32, ak, 8);
                PmArg as[6] = {
                    arg_i(pos), arg_i(DKV),
                    arg_v(e->b_dec_k, 0, (size_t)DKV), arg_v(e->b_dec_v, 0, (size_t)DKV),
                    arg_v(e->b_self_k[l], 0, (size_t)COA_MAX_DEC_STEPS * (size_t)DKV),
                    arg_v(e->b_self_v[l], 0, (size_t)COA_MAX_DEC_STEPS * (size_t)DKV)
                };
                pm_launch(db, e->kernels[K_KV_STORE], DKV, 1, 128, as, 6);
                PmArg sa[8] = {
                    arg_i(pos), arg_i(e->dec_heads), arg_i(e->dec_kv_heads), arg_i(e->dec_head_dim),
                    arg_v(e->b_dec_q, 0, (size_t)DD),
                    arg_v(e->b_self_k[l], 0, (size_t)COA_MAX_DEC_STEPS * (size_t)DKV),
                    arg_v(e->b_self_v[l], 0, (size_t)COA_MAX_DEC_STEPS * (size_t)DKV),
                    arg_v(e->b_dec_attn, 0, (size_t)DD)
                };
                pm_launch(db, e->kernels[K_DEC_SELF_ATTN], e->dec_heads, 1, 32, sa, 8);
            }
            launch_matvec(e, db, DD, DD, &dw->self_o_w, NULL, 1, e->b_dec_attn, (size_t)DD, e->b_dec_h, (size_t)DD);

            /* Cross-attention (Q-norm, no RoPE) */
            launch_rmsnorm(e, db, 1, DD, &dw->cross_norm, e->b_dec_h, e->b_dec_norm);
            launch_matvec(e, db, DD, DD, &dw->cross_q_w, NULL, 0, e->b_dec_norm, (size_t)DD, e->b_dec_q, (size_t)DD);
            {
                PmArg aq[8] = { arg_i(e->dec_heads), arg_i(e->dec_head_dim), arg_i(0), arg_i(0), arg_f(e->rms_eps), arg_f(e->rope_theta), arg_gt(&dw->cross_q_norm), arg_v(e->b_dec_q, 0, (size_t)DD) };
                pm_launch(db, e->kernels[K_QKNORM_ROPE], e->dec_heads, 1, 32, aq, 8);
                PmArg ca[7] = {
                    arg_i(t3), arg_i(e->dec_heads), arg_i(e->dec_head_dim),
                    arg_v(e->b_dec_q, 0, (size_t)DD),
                    arg_v(e->b_cross_k[l], 0, (size_t)t3 * (size_t)DD),
                    arg_v(e->b_cross_v[l], 0, (size_t)t3 * (size_t)DD),
                    arg_v(e->b_dec_attn, 0, (size_t)DD)
                };
                pm_launch(db, e->kernels[K_DEC_CROSS_ATTN], e->dec_heads, 1, 32, ca, 7);
            }
            launch_matvec(e, db, DD, DD, &dw->cross_o_w, NULL, 1, e->b_dec_attn, (size_t)DD, e->b_dec_h, (size_t)DD);

            /* SwiGLU MLP */
            launch_rmsnorm(e, db, 1, DD, &dw->ffn_norm, e->b_dec_h, e->b_dec_norm);
            launch_matvec(e, db, DI, DD, &dw->ffn_gate_w, NULL, 0, e->b_dec_norm, (size_t)DD, e->b_dec_g, (size_t)DI);
            launch_matvec(e, db, DI, DD, &dw->ffn_up_w,   NULL, 0, e->b_dec_norm, (size_t)DD, e->b_dec_u, (size_t)DI);
            {
                PmArg am[3] = { arg_v(e->b_dec_g, 0, (size_t)DI), arg_v(e->b_dec_u, 0, (size_t)DI), arg_v(e->b_dec_g, 0, (size_t)DI) };
                pm_launch(db, e->kernels[K_SWIGLU_MUL], DI, 1, 256, am, 3);
            }
            launch_matvec(e, db, DD, DI, &dw->ffn_down_w, NULL, 1, e->b_dec_g, (size_t)DI, e->b_dec_h, (size_t)DD);
        }

        /* Only compute LM head logits after all 6 prompt tokens have been ingested (pos >= 5) */
        if (pos >= 5) {
            launch_rmsnorm(e, db, 1, DD, &e->dec_final_norm, e->b_dec_h, e->b_dec_norm);
            launch_matvec(e, db, e->vocab_size, DD, &e->dec_embed, NULL, 0,
                          e->b_dec_norm, (size_t)DD, e->b_dec_logits, (size_t)e->vocab_size);
            PmArg amx[3] = {
                arg_i(e->vocab_size),
                arg_v(e->b_dec_logits, 0, (size_t)e->vocab_size),
                arg_v(e->b_dec_argmax, 0, 4)
            };
            pm_launch(db, e->kernels[K_ARGMAX_F32], 1, 256, 256, amx, 3);
        }

        if (pos >= 5) {
            double dsec = 0.0;
            if (pm_wait(db, &dsec) != PM_OK) {
                set_err(err, errcap, "decoder GPU error at step %d: %s", pos, pm_log());
                return -1;
            }
            db = NULL;
            uint32_t next_id = ((const uint32_t *)pm_contents(e->b_dec_argmax))[0];
            if (next_id == 3) break; /* <|endoftext|> */
            gen_ids[gen_count++] = (int)next_id;
            cur_tok = (int)next_id;
        }
    }
    if (db) {
        double dsec = 0.0;
        pm_wait(db, &dsec);
        db = NULL;
    }
    *dec_ms += (now_ms() - t2_ms);
    *out_tokens += gen_count;

    char *text = tok_decode(&e->tok, gen_ids, gen_count);
    if (!text) { set_err(err, errcap, "oom decoding tokens"); return -1; }
    *out_text = text;

    /* ---- 3. Optional Word-Level Timestamps (#1203: aux_ctc + boundary_head) ---- */
    if (want_align && text[0] != '\0' && e->align_tok.vocab_size > 0) {
        double t3_ms = now_ms();
        /* Allocate alignment scratch lazily on first timestamp request */
        if (!e->b_ctc_logits) {
            if (pm_alloc_unset((size_t)COA_MAX_ENC_FRAMES * COA_ALIGN_VOCAB * sizeof(float), &e->b_ctc_logits) != PM_OK ||
                pm_alloc_unset((size_t)COA_MAX_ENC_FRAMES * 256 * sizeof(float), &e->b_bnd_enc_proj) != PM_OK ||
                pm_alloc_unset((size_t)256 * COA_MAX_MEL_FRAMES * sizeof(float), &e->b_bnd_a) != PM_OK ||
                pm_alloc_unset((size_t)256 * COA_MAX_MEL_FRAMES * sizeof(float), &e->b_bnd_b) != PM_OK ||
                pm_alloc_unset((size_t)256 * COA_MAX_MEL_FRAMES * sizeof(float), &e->b_bnd_c) != PM_OK ||
                pm_alloc_unset((size_t)2 * COA_MAX_MEL_FRAMES * sizeof(float), &e->b_bnd_out) != PM_OK) {
                set_err(err, errcap, "oom allocating alignment GPU buffers");
                return -1;
            }
        }

        /* Run aux_ctc.heads.8 + boundary_head on GPU */
        PmBatch ab = NULL;
        if (pm_begin(&ab) == PM_OK) {
            /* CTC logits: [t3, D] @ [14965, D]^T + bias -> [t3, 14965] */
            launch_gemm(e, ab, COA_ALIGN_VOCAB, D, t3, &e->align_w.ctc_w, &e->align_w.ctc_b, 0, 1.0f,
                        e->b_enc_ctc_tap, (size_t)t3 * (size_t)D, e->b_ctc_logits, (size_t)t3 * COA_ALIGN_VOCAB);

            /* Boundary head encoder projection: [t3, D] -> [t3, 256] */
            launch_gemm(e, ab, 256, D, t3, &e->align_w.enc_proj_w, &e->align_w.enc_proj_b, 0, 1.0f,
                        e->b_enc_bnd_tap, (size_t)t3 * (size_t)D, e->b_bnd_enc_proj, (size_t)t3 * 256);

            /* Fuse encoder_proj + subframe emb + mel conv1d(k=5) -> b_bnd_a [256, t_mel] */
            {
                PmArg af[9] = {
                    arg_i(t_mel), arg_i(t3), arg_i(256),
                    arg_v(e->b_bnd_enc_proj, 0, (size_t)t3 * 256),
                    arg_gt(&e->align_w.sub_emb),
                    arg_v(e->b_mel, 0, (size_t)t_mel * 128),
                    arg_gt(&e->align_w.mel_proj_w), arg_gt(&e->align_w.mel_proj_b),
                    arg_v(e->b_bnd_a, 0, (size_t)256 * (size_t)t_mel)
                };
                pm_launch(ab, e->kernels[K_ALIGN_FUSE], (int64_t)256 * t_mel, 1, 256, af, 9);
            }

            /* 4 dilated conv blocks: dilations = [1, 2, 4, 8] */
            const int dilations[4] = { 1, 2, 4, 8 };
            for (int b = 0; b < 4; b++) {
                PmArg gn[7] = {
                    arg_i(256), arg_i(t_mel), arg_f(1e-5f),
                    arg_v(e->b_bnd_a, 0, (size_t)256 * (size_t)t_mel),
                    arg_gt(&e->align_w.blk_norm_w[b]), arg_gt(&e->align_w.blk_norm_b[b]),
                    arg_v(e->b_bnd_b, 0, (size_t)256 * (size_t)t_mel)
                };
                pm_launch(ab, e->kernels[K_GROUPNORM1], 1, 256, 256, gn, 7);

                PmArg dc[7] = {
                    arg_i(256), arg_i(t_mel), arg_i(dilations[b]),
                    arg_v(e->b_bnd_b, 0, (size_t)256 * (size_t)t_mel),
                    arg_gt(&e->align_w.blk_conv_w[b]), arg_gt(&e->align_w.blk_conv_b[b]),
                    arg_v(e->b_bnd_c, 0, (size_t)256 * (size_t)t_mel)
                };
                pm_launch(ab, e->kernels[K_DILATED_CONV1D_SILU], (int64_t)256 * t_mel, 1, 256, dc, 7);

                PmArg pw[8] = {
                    arg_i(256), arg_i(256), arg_i(t_mel), arg_i(1), /* residual add into b_bnd_a */
                    arg_v(e->b_bnd_c, 0, (size_t)256 * (size_t)t_mel),
                    arg_gt(&e->align_w.blk_pw_w[b]), arg_gt(&e->align_w.blk_pw_b[b]),
                    arg_v(e->b_bnd_a, 0, (size_t)256 * (size_t)t_mel)
                };
                pm_launch(ab, e->kernels[K_PWCONV1D], (int64_t)256 * t_mel, 1, 256, pw, 8);
            }

            /* Final classifier Conv1d(256 -> 2, k=1) -> b_bnd_out [2, t_mel] */
            {
                PmArg cl[8] = {
                    arg_i(256), arg_i(2), arg_i(t_mel), arg_i(0),
                    arg_v(e->b_bnd_a, 0, (size_t)256 * (size_t)t_mel),
                    arg_gt(&e->align_w.out_w), arg_gt(&e->align_w.out_b),
                    arg_v(e->b_bnd_out, 0, (size_t)2 * (size_t)t_mel)
                };
                pm_launch(ab, e->kernels[K_PWCONV1D], (int64_t)2 * t_mel, 1, 256, cl, 8);
            }
            double asec = 0.0;
            if (pm_wait(ab, &asec) == PM_OK) {
                /* Split transcript into whitespace words and map to alignment_tokenizer labels */
                char *copy = strdup(text);
                char *words_txt[512];
                int word_lbl_start[512];
                int word_lbl_count[512];
                int64_t all_labels[2048];
                int n_words = 0;
                int n_labels = 0;

                char *savep = NULL;
                for (char *w = strtok_r(copy, " \t\n\r", &savep); w && n_words < 512; w = strtok_r(NULL, " \t\n\r", &savep)) {
                    int wids[32];
                    int wl = tok_encode_align_word(&e->align_tok, w, wids, 32);
                    if (wl > 0 && n_labels + wl <= 2048) {
                        words_txt[n_words] = w;
                        word_lbl_start[n_words] = n_labels;
                        word_lbl_count[n_words] = wl;
                        for (int k = 0; k < wl; k++) all_labels[n_labels++] = wids[k];
                        n_words++;
                    }
                }

                if (n_words > 0 && n_labels > 0) {
                    /* Compute log-softmax over CTC logits (per frame) */
                    float *ctc = (float *)pm_contents(e->b_ctc_logits);
                    for (int f = 0; f < t3; f++) {
                        float *row = ctc + (size_t)f * COA_ALIGN_VOCAB;
                        float mx = row[0];
                        for (int v = 1; v < COA_ALIGN_VOCAB; v++) if (row[v] > mx) mx = row[v];
                        double sm = 0.0;
                        for (int v = 0; v < COA_ALIGN_VOCAB; v++) sm += exp((double)(row[v] - mx));
                        float lse = mx + (float)log(sm);
                        for (int v = 0; v < COA_ALIGN_VOCAB; v++) row[v] -= lse;
                    }

                    /* Check if frames need 2x split for very fast speech */
                    int repeats = 0;
                    for (int k = 0; k + 1 < n_labels; k++) if (all_labels[k] == all_labels[k + 1]) repeats++;
                    int split = (t3 >= n_labels + repeats) ? 1 : ((t3 * 2 >= n_labels + repeats) ? 2 : 0);
                    if (split > 0) {
                        int eff_t = t3 * split;
                        float *lp_use = ctc;
                        float *lp_split = NULL;
                        if (split == 2) {
                            lp_split = (float *)malloc((size_t)eff_t * COA_ALIGN_VOCAB * sizeof(float));
                            for (int f = 0; f < t3; f++) {
                                memcpy(lp_split + (size_t)(2 * f) * COA_ALIGN_VOCAB, ctc + (size_t)f * COA_ALIGN_VOCAB, COA_ALIGN_VOCAB * sizeof(float));
                                memcpy(lp_split + (size_t)(2 * f + 1) * COA_ALIGN_VOCAB, ctc + (size_t)f * COA_ALIGN_VOCAB, COA_ALIGN_VOCAB * sizeof(float));
                            }
                            lp_use = lp_split;
                        }
                        int64_t lbl_st[2048], lbl_en[2048];
                        int S = 2 * n_labels + 1;
                        double *dp = (double *)malloc((size_t)(2 * S) * sizeof(double));
                        uint8_t *bp = (uint8_t *)malloc((size_t)eff_t * (size_t)S);

                        coax_v_f32 v_lp = { lp_use, (int64_t)eff_t * COA_ALIGN_VOCAB };
                        coax_v_s64 v_tg = { all_labels, n_labels };
                        coax_v_s64 v_os = { lbl_st, n_labels };
                        coax_v_s64 v_oe = { lbl_en, n_labels };
                        coax_v_f64 v_dp = { dp, 2 * S };
                        coax_v_u8  v_bp = { bp, (int64_t)eff_t * S };

                        int aln_rc = (int)coa_ctc_forced_align(v_lp, eff_t, COA_ALIGN_VOCAB, v_tg, COA_ALIGN_BLANK, v_os, v_oe, v_dp, v_bp);
                        free(dp);
                        free(bp);
                        free(lp_split);

                        if (aln_rc == 0) {
                            int step = 8 / split;
                            double anc_s[512], anc_e[512];
                            for (int wi = 0; wi < n_words; wi++) {
                                int ls = word_lbl_start[wi];
                                int le = ls + word_lbl_count[wi] - 1;
                                anc_s[wi] = (double)(lbl_st[ls] * step);
                                anc_e[wi] = (double)(lbl_en[le] * step);
                                if (anc_e[wi] > (double)t_mel) anc_e[wi] = (double)t_mel;
                            }

                            /* Refine via boundary head log-sigmoid scores + Coax DP */
                            int num_pos = (int)t_mel + 1;
                            const float *bout = (const float *)pm_contents(e->b_bnd_out);
                            double *s_sc = (double *)malloc((size_t)num_pos * sizeof(double));
                            double *e_sc = (double *)malloc((size_t)num_pos * sizeof(double));
                            for (int f = 0; f < (int)t_mel; f++) {
                                double xs = (double)bout[f];
                                double xe = (double)bout[(size_t)t_mel + (size_t)f];
                                s_sc[f] = (xs >= 0.0) ? -log(1.0 + exp(-xs)) : xs - log(1.0 + exp(xs));
                                e_sc[f] = (xe >= 0.0) ? -log(1.0 + exp(-xe)) : xe - log(1.0 + exp(xe));
                            }
                            s_sc[t_mel] = s_sc[t_mel - 1];
                            e_sc[t_mel] = e_sc[t_mel - 1];

                            int64_t out_s[512], out_e[512];
                            double *pb = (double *)malloc((size_t)(2 * num_pos) * sizeof(double));
                            int64_t *pi = (int64_t *)malloc((size_t)num_pos * sizeof(int64_t));
                            int64_t *wbp = (int64_t *)malloc((size_t)(2 * n_words * num_pos) * sizeof(int64_t));

                            int bnd_rc = (int)coa_place_word_boundaries(
                                (coax_v_f64){ s_sc, num_pos }, (coax_v_f64){ e_sc, num_pos }, num_pos,
                                (coax_v_f64){ anc_s, n_words }, (coax_v_f64){ anc_e, n_words }, n_words,
                                48.0, 0.05, 6,
                                (coax_v_s64){ out_s, n_words }, (coax_v_s64){ out_e, n_words },
                                (coax_v_f64){ pb, 2 * num_pos }, (coax_v_s64){ pi, num_pos },
                                (coax_v_s64){ wbp, (int64_t)2 * n_words * num_pos }
                            );
                            free(s_sc); free(e_sc); free(pb); free(pi); free(wbp);

                            CohereAsrWord *warr = (CohereAsrWord *)calloc((size_t)n_words, sizeof(CohereAsrWord));
                            if (warr) {
                                for (int wi = 0; wi < n_words; wi++) {
                                    warr[wi].word = strdup(words_txt[wi]);
                                    if (bnd_rc == 0) {
                                        warr[wi].start_s = chunk_offset_s + (double)out_s[wi] * 0.01;
                                        warr[wi].end_s   = chunk_offset_s + (double)out_e[wi] * 0.01;
                                    } else {
                                        warr[wi].start_s = chunk_offset_s + anc_s[wi] * 0.01;
                                        warr[wi].end_s   = chunk_offset_s + anc_e[wi] * 0.01;
                                    }
                                }
                                *out_words = warr;
                                *out_word_count = (size_t)n_words;
                            }
                        }
                    }
                }
                free(copy);
            }
        }
        *aln_ms += (now_ms() - t3_ms);
    }

    return 0;
}

/* ---- Public API ---- */

CohereAsrEngine *cohere_asr_open(
    const char *model_dir,
    const char *kernel_path,
    CohereAsrQuant quant,
    int load_immediately,
    char *err,
    size_t errcap
) {
    if (!model_dir || !model_dir[0] || !kernel_path || !kernel_path[0]) {
        set_err(err, errcap, "model_dir and kernel_path are required");
        return NULL;
    }
    CohereAsrEngine *e = (CohereAsrEngine *)calloc(1, sizeof(CohereAsrEngine));
    if (!e) { set_err(err, errcap, "oom"); return NULL; }
    pthread_mutex_init(&e->mu, NULL);
    snprintf(e->model_dir, sizeof(e->model_dir), "%s", model_dir);
    snprintf(e->kernel_path, sizeof(e->kernel_path), "%s", kernel_path);
    e->quant = quant;
    e->st.fd = -1;
    e->fp8_st.fd = -1;

    if (load_immediately) {
        if (load_locked(e, err, errcap) != 0) {
            pthread_mutex_destroy(&e->mu);
            free(e);
            return NULL;
        }
    }
    return e;
}

int cohere_asr_ensure_loaded(CohereAsrEngine *eng, char *err, size_t errcap) {
    if (!eng) { set_err(err, errcap, "null engine"); return -1; }
    pthread_mutex_lock(&eng->mu);
    int rc = load_locked(eng, err, errcap);
    pthread_mutex_unlock(&eng->mu);
    return rc;
}

void cohere_asr_unload(CohereAsrEngine *eng) {
    if (!eng) return;
    pthread_mutex_lock(&eng->mu);
    if (eng->loaded) free_gpu_resources(eng);
    pthread_mutex_unlock(&eng->mu);
}

void cohere_asr_close(CohereAsrEngine *eng) {
    if (!eng) return;
    cohere_asr_unload(eng);
    pthread_mutex_destroy(&eng->mu);
    free(eng);
}

void cohere_asr_get_info(CohereAsrEngine *eng, CohereAsrInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!eng) return;
    pthread_mutex_lock(&eng->mu);
    snprintf(out->model_variant, sizeof(out->model_variant), "%s",
             (eng->enc_layers >= 48) ? "cohere-transcribe-2.0" : "cohere-transcribe-2.0-nano");
#ifdef PSIONIC_COHERE_CUDA
    snprintf(out->backend, sizeof(out->backend), "cuda");
#else
    snprintf(out->backend, sizeof(out->backend), "metal");
#endif
    snprintf(out->quant, sizeof(out->quant), "%s",
             eng->quant == COHERE_ASR_QUANT_Q8_0 ? "q8_0" :
             eng->quant == COHERE_ASR_QUANT_FP8  ? "fp8"  : "bf16");
    out->loaded = eng->loaded;
    out->enc_dim = eng->enc_dim;
    out->enc_layers = eng->enc_layers;
    out->dec_layers = eng->dec_layers;
    out->weight_bytes = eng->weight_bytes;
    out->resident_bytes = eng->resident_bytes;
    out->has_alignment_head = eng->has_alignment_head;
    out->has_fp8_scales = eng->has_fp8_scales;
    pthread_mutex_unlock(&eng->mu);
}

int cohere_asr_transcribe(
    CohereAsrEngine *eng,
    const float *samples,
    size_t sample_count,
    const CohereAsrOptions *opts_in,
    CohereAsrResult *out_res,
    char *err,
    size_t errcap
) {
    if (!eng || !samples || !out_res) { set_err(err, errcap, "invalid arguments"); return -1; }
    memset(out_res, 0, sizeof(*out_res));

    CohereAsrOptions opts = {
        .clean_mode = 0,
        .punctuation = 1,
        .language = "auto",
        .word_timestamps = 0,
        .max_tokens = 512
    };
    if (opts_in) opts = *opts_in;

    const char *lang_str = (opts.language && opts.language[0]) ? opts.language : "auto";
    coax_v_u8 v_lang = { (uint8_t *)lang_str, (int64_t)strlen(lang_str) };
    int lang_id = (int)coa_lang_token_id(v_lang);
    if (lang_id < 0) {
        set_err(err, errcap, "unsupported language code: %s", lang_str);
        return -1;
    }

    if (sample_count < 320) {
        out_res->text = strdup("");
        out_res->audio_seconds = (double)sample_count / 16000.0;
        return 0;
    }

    double t_start = now_ms();
    pthread_mutex_lock(&eng->mu);
    if (load_locked(eng, err, errcap) != 0) {
        pthread_mutex_unlock(&eng->mu);
        return -1;
    }

    int64_t starts[256], ends[256];
    coax_v_f32 v_all = { (float *)samples, (int64_t)sample_count };
    coax_v_s64 v_st  = { starts, 256 };
    coax_v_s64 v_en  = { ends, 256 };
    int n_chunks = (int)coa_plan_audio_chunks(v_all, v_st, v_en);
    if (n_chunks <= 0) {
        pthread_mutex_unlock(&eng->mu);
        set_err(err, errcap, "audio chunking failed");
        return -1;
    }

    size_t total_text_cap = 4096;
    size_t total_text_len = 0;
    char *joined = (char *)malloc(total_text_cap);
    if (!joined) { pthread_mutex_unlock(&eng->mu); set_err(err, errcap, "oom"); return -1; }
    joined[0] = '\0';

    CohereAsrWord *all_words = NULL;
    size_t all_word_cnt = 0;
    int no_space = (strcmp(lang_str, "zh") == 0 || strcmp(lang_str, "ja") == 0);

    for (int ci = 0; ci < n_chunks; ci++) {
        size_t cs = (size_t)starts[ci];
        size_t ce = (size_t)ends[ci];
        char *ctext = NULL;
        CohereAsrWord *cwords = NULL;
        size_t cwc = 0;

        int rc = transcribe_chunk_locked(
            eng, samples + cs, ce - cs, &opts, lang_id, (double)cs / 16000.0,
            &ctext, &cwords, &cwc, &out_res->token_count,
            &out_res->mel_ms, &out_res->encode_ms, &out_res->decode_ms, &out_res->align_ms,
            err, errcap
        );
        if (rc != 0) {
            free(joined);
            for (size_t k = 0; k < all_word_cnt; k++) free(all_words[k].word);
            free(all_words);
            pthread_mutex_unlock(&eng->mu);
            return -1;
        }
        if (ctext && ctext[0]) {
            size_t cl = strlen(ctext);
            size_t need = total_text_len + cl + 4;
            if (need > total_text_cap) {
                while (total_text_cap < need) total_text_cap *= 2;
                joined = (char *)realloc(joined, total_text_cap);
            }
            if (total_text_len > 0 && !no_space) joined[total_text_len++] = ' ';
            memcpy(joined + total_text_len, ctext, cl);
            total_text_len += cl;
            joined[total_text_len] = '\0';
        }
        free(ctext);

        if (cwords && cwc > 0) {
            all_words = (CohereAsrWord *)realloc(all_words, (all_word_cnt + cwc) * sizeof(CohereAsrWord));
            memcpy(all_words + all_word_cnt, cwords, cwc * sizeof(CohereAsrWord));
            all_word_cnt += cwc;
            free(cwords);
        }
    }

    pthread_mutex_unlock(&eng->mu);

    out_res->text = joined;
    out_res->words = all_words;
    out_res->word_count = all_word_cnt;
    out_res->audio_seconds = (double)sample_count / 16000.0;
    out_res->total_ms = now_ms() - t_start;
    return 0;
}

void cohere_asr_result_free(CohereAsrResult *res) {
    if (!res) return;
    free(res->text);
    for (size_t i = 0; i < res->word_count; i++) free(res->words[i].word);
    free(res->words);
    memset(res, 0, sizeof(*res));
}

int cohere_asr_check_hallucination(
    const char *text,
    double audio_seconds,
    int attempt,
    int max_attempts,
    CohereAsrQualityMetrics *out_metrics
) {
    if (!out_metrics || audio_seconds < 0.0 || attempt < 0 || max_attempts < 1 || max_attempts > 8) {
        return -1;
    }
    memset(out_metrics, 0, sizeof(*out_metrics));
    if (!text || !text[0]) {
        out_metrics->compression_ratio_x100 = 100;
        return 0;
    }

    size_t len = strlen(text);
    int words = 0;
    int in_word = 0;
    for (size_t i = 0; i < len; i++) {
        int is_sp = isspace((unsigned char)text[i]);
        if (!is_sp && !in_word) { words++; in_word = 1; }
        else if (is_sp) { in_word = 0; }
    }
    double dur = (audio_seconds > 0.25) ? audio_seconds : 0.25;
    int wpm = (int)llround(((double)words * 60.0) / dur);

    /* Lightweight LZ77-style 4-byte back-reference compression proxy (zero zlib dep):
       Natural speech yields ~100..170; repetitive hallucination loops yield > 240. */
    size_t emitted = 0;
    size_t i = 0;
    while (i < len) {
        size_t best_match = 0;
        size_t win_start = (i > 128) ? (i - 128) : 0;
        for (size_t j = win_start; j < i; j++) {
            size_t m = 0;
            while (i + m < len && m < 32 && text[j + m] == text[i + m]) m++;
            if (m > best_match) best_match = m;
        }
        if (best_match >= 4) {
            emitted += 2;
            i += best_match;
        } else {
            emitted += 1;
            i += 1;
        }
    }
    int comp_x100 = (emitted > 0) ? (int)((len * 100u) / emitted) : 100;
    int is_hal = (wpm > 320 || comp_x100 > 240) ? 1 : 0;

    out_metrics->wpm = wpm;
    out_metrics->compression_ratio_x100 = comp_x100;
    out_metrics->is_hallucination = is_hal;
    out_metrics->recommended_retry = (is_hal && (attempt + 1 < max_attempts)) ? 1 : 0;
    return 0;
}

int cohere_asr_transcribe_live_chunk(
    CohereAsrEngine *eng,
    const float *samples_16k,
    size_t sample_count,
    const char *prev_prefix_text,
    const CohereAsrOptions *opts,
    CohereAsrResult *out_result,
    CohereAsrQualityMetrics *out_quality,
    char *err,
    size_t errcap
) {
    if (!eng || !samples_16k || !out_result) {
        set_err(err, errcap, "invalid arguments to cohere_asr_transcribe_live_chunk");
        return -1;
    }
    int rc = cohere_asr_transcribe(eng, samples_16k, sample_count, opts, out_result, err, errcap);
    if (rc != 0) return rc;

    /* Strip leading duplicate overlap words carried over from sequential chunk prefixing */
    if (prev_prefix_text && prev_prefix_text[0] && out_result->text && out_result->text[0]) {
        const char *last_sp = strrchr(prev_prefix_text, ' ');
        const char *tail_word = last_sp ? (last_sp + 1) : prev_prefix_text;
        size_t tw_len = strlen(tail_word);
        if (tw_len >= 3 && strncasecmp(out_result->text, tail_word, tw_len) == 0 &&
            (out_result->text[tw_len] == ' ' || out_result->text[tw_len] == '\0')) {
            const char *rest = out_result->text + tw_len;
            while (*rest == ' ') rest++;
            memmove(out_result->text, rest, strlen(rest) + 1);
        }
    }

    if (out_quality) {
        (void)cohere_asr_check_hallucination(
            out_result->text, out_result->audio_seconds, 0, 3, out_quality);
    }
    return 0;
}
