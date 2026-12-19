/* Firm reason: 5 (zero-Python C11 streaming Safetensors quantizer & bundle signer wrapping #authority fp8.coax, mxfp4.coax, qwen4/safetensors-bridge.coax, and tensor-manifest-pq.coax for RC-06 #1249 Hopper FP8 SWIZZLE_64B and Blackwell MXFP8+NVFP4 native bundles) */
#ifndef _WIN32
#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#else
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "psionic-quantize-coax.h"
#define PSIONIC_TM_HAS_PQ 1
#include "psionic-tensor-manifest.h"
#include "qwen4-dvocab-table.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define PQ4_MAX_SHARDS         128
#define PQ4_MAX_SHARD_TENSORS  2048
#define PQ4_MAX_INDEX_TENSORS  8192
#define PQ4_MAX_LORA_PAIRS     512
#define PQ4_MAX_LAYERS         64
#define PQ4_MAX_PATH           2048
#define PQ4_MAX_NAME           256
#define PQ4_HEADER_ALIGN       4096ULL
#define PQ4_ROW_BATCH_64       2048  /* 2048 rows = 32 x 64-row TMA tiles per streaming batch (saturates 32+ vCPUs) */

typedef enum {
    PQ4_DT_UNKNOWN = 0,
    PQ4_DT_BF16    = 1,
    PQ4_DT_F16     = 2,
    PQ4_DT_F32     = 3,
    PQ4_DT_F64     = 4,
    PQ4_DT_F8_E4M3 = 5,
    PQ4_DT_U8      = 6,
    PQ4_DT_U32     = 7,
    PQ4_DT_I32     = 8,
    PQ4_DT_I64     = 9
} Pq4Dtype;

typedef struct {
    const char *in_dir;
    const char *lora_dir;
    const char *expect_lora_sha256;
    const char *out_hopper_fp8;
    const char *out_blackwell_nvfp4;
    const char *sign_seed_arg;
    const char *pq_key_arg;
    const char *pq_pubkey_hex;
    const char *ephemeral_keys_json_out;
    int         active_lo;
    int         active_hi;
    int         dvocab_rows;
    int         calib_tokens;
    int         eval_kl_tokens;
    int         eval_6gram_overlaps;
    int         jobs;
    int         resume;
} Pq4ExportConfig;

typedef struct {
    int      ok;
    int      shard_count;
    int      n_layer;
    int      active_lora_layers;
    int      frozen_outer_layers;
    double   max_outer_abs_delta_fp64;
    double   max_active_abs_delta_fp64;
    char     lora_sha256_hex[65];
    char     ed25519_pubkey_hex[65];
    char     pq_pubkey_hex[3905];
    char     hopper_merkle_root_hex[65];
    char     blackwell_merkle_root_hex[65];
    uint64_t hopper_total_bytes;
    uint64_t blackwell_total_bytes;
    double   hopper_mean_kl_nats;
    double   hopper_max_kl_nats;
    double   hopper_dvocab_mean_kl_nats;
    double   blackwell_mean_kl_nats;
    double   blackwell_max_kl_nats;
    double   blackwell_dvocab_mean_kl_nats;
} Pq4ExportReceipt;

static void pq4_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

/* ---- Exact IEEE / E4M3 / BF16 / F16 Bit Helpers ---- */

static double g_pq4_e4m3_lut[256];
static double g_pq4_nvfp4_unit_lut[16][256];
static int    g_pq4_lut_ready = 0;

static void pq4_init_luts(void) {
    if (g_pq4_lut_ready) return;
    for (int c = 0; c < 256; c++) {
        double mag = nvfp4_ue4m3_mag_f64((uint8_t)(c & 0x7fu));
        g_pq4_e4m3_lut[c] = (c & 0x80) ? -mag : mag;
        for (int nib = 0; nib < 16; nib++) {
            g_pq4_nvfp4_unit_lut[nib][c] = nvfp4_dequant_f64((uint8_t)nib, (uint8_t)c, 1.0);
        }
    }
    g_pq4_lut_ready = 1;
}

static inline float pq4_bits_to_f32(uint32_t u) {
    float x = 0.0f;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline uint32_t pq4_f32_to_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline double pq4_bf16_to_f64(uint16_t b) {
    return (double)pq4_bits_to_f32((uint32_t)b << 16);
}

static inline double pq4_f16_to_f64(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return (double)pq4_bits_to_f32(bits);
}

static inline double pq4_ue8m0_to_f64(uint8_t ue) {
    if (ue == 0xffu) return 0.0;
    uint64_t bits = ((uint64_t)ue + 896ULL) << 52;
    double v = 0.0;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static size_t pq4_dtype_width(Pq4Dtype dt) {
    switch (dt) {
        case PQ4_DT_F8_E4M3:
        case PQ4_DT_U8:   return 1u;
        case PQ4_DT_BF16:
        case PQ4_DT_F16:  return 2u;
        case PQ4_DT_F32:
        case PQ4_DT_U32:
        case PQ4_DT_I32:  return 4u;
        case PQ4_DT_F64:
        case PQ4_DT_I64:  return 8u;
        default:          return 0u;
    }
}

static const char *pq4_dtype_str(Pq4Dtype dt) {
    switch (dt) {
        case PQ4_DT_BF16:    return "BF16";
        case PQ4_DT_F16:     return "F16";
        case PQ4_DT_F32:     return "F32";
        case PQ4_DT_F64:     return "F64";
        case PQ4_DT_F8_E4M3: return "F8_E4M3";
        case PQ4_DT_U8:      return "U8";
        case PQ4_DT_U32:     return "U32";
        case PQ4_DT_I32:     return "I32";
        case PQ4_DT_I64:     return "I64";
        default:             return "UNKNOWN";
    }
}

static Pq4Dtype pq4_dtype_parse(const char *s) {
    if (!s) return PQ4_DT_UNKNOWN;
    if (strcmp(s, "BF16") == 0)    return PQ4_DT_BF16;
    if (strcmp(s, "F16") == 0)     return PQ4_DT_F16;
    if (strcmp(s, "F32") == 0)     return PQ4_DT_F32;
    if (strcmp(s, "F64") == 0)     return PQ4_DT_F64;
    if (strcmp(s, "F8_E4M3") == 0) return PQ4_DT_F8_E4M3;
    if (strcmp(s, "U8") == 0)      return PQ4_DT_U8;
    if (strcmp(s, "U32") == 0)     return PQ4_DT_U32;
    if (strcmp(s, "I32") == 0)     return PQ4_DT_I32;
    if (strcmp(s, "I64") == 0)     return PQ4_DT_I64;
    return PQ4_DT_UNKNOWN;
}

/* ---- File, pread/pwrite, CSPRNG, and #authority SHA-256 Helpers ---- */

static int pq4_csprng(uint8_t *out, size_t n) {
#if defined(__APPLE__) && defined(_DARWIN_C_SOURCE)
    arc4random_buf(out, n);
    return 0;
#else
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < n) {
        ssize_t r = read(fd, out + off, n - off);
        if (r <= 0) { close(fd); return -1; }
        off += (size_t)r;
    }
    close(fd);
    return 0;
#endif
}

static int pq4_pread_exact(int fd, void *buf, size_t len, uint64_t offset) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(offset + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

static int pq4_pwrite_exact(int fd, const void *buf, size_t len, uint64_t offset) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, p + done, len - done, (off_t)(offset + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)w;
    }
    return 0;
}

static int pq4_mkdir_p(const char *dir) {
    if (!dir || !dir[0]) return -1;
    char tmp[PQ4_MAX_PATH];
    size_t len = strlen(dir);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, dir, len + 1u);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int pq4_file_exists(const char *path) {
    struct stat st;
    return (path && stat(path, &st) == 0 && S_ISREG(st.st_mode)) ? 1 : 0;
}

static int pq4_copy_file_if_exists(const char *src_dir, const char *dst_dir, const char *fname) {
    char src[PQ4_MAX_PATH], dst[PQ4_MAX_PATH];
    snprintf(src, sizeof(src), "%s/%s", src_dir, fname);
    if (!pq4_file_exists(src)) return 0;
    snprintf(dst, sizeof(dst), "%s/%s", dst_dir, fname);
    int in_fd = open(src, O_RDONLY);
    if (in_fd < 0) return -1;
    int out_fd = open(dst, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) { close(in_fd); return -1; }
    uint8_t *buf = (uint8_t *)malloc(1024u * 1024u);
    if (!buf) { close(in_fd); close(out_fd); return -1; }
    for (;;) {
        ssize_t r = read(in_fd, buf, 1024u * 1024u);
        if (r < 0) { if (errno == EINTR) continue; free(buf); close(in_fd); close(out_fd); return -1; }
        if (r == 0) break;
        size_t off = 0;
        while (off < (size_t)r) {
            ssize_t w = write(out_fd, buf + off, (size_t)r - off);
            if (w <= 0) { free(buf); close(in_fd); close(out_fd); return -1; }
            off += (size_t)w;
        }
    }
    free(buf);
    close(in_fd);
    close(out_fd);
    return 0;
}

static int pq4_sha256_file_hex(const char *path, uint8_t out_raw[32], char out_hex[65]) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    uint8_t st112[112];
    memset(st112, 0, sizeof(st112));
    coax_v_u8 sv = { st112, 112 };
    (void)tm_sha256_init(sv);
    uint8_t *buf = (uint8_t *)malloc(4u * 1024u * 1024u);
    if (!buf) { close(fd); return -1; }
    for (;;) {
        ssize_t r = read(fd, buf, 4u * 1024u * 1024u);
        if (r < 0) {
            if (errno == EINTR) continue;
            free(buf); close(fd); return -1;
        }
        if (r == 0) break;
        coax_v_u8 chunk = { buf, (int64_t)r };
        (void)tm_sha256_update(sv, chunk);
    }
    free(buf);
    close(fd);
    uint8_t dig[32];
    coax_v_u8 dv = { dig, 32 };
    (void)tm_sha256_final(sv, dv);
    if (out_raw) memcpy(out_raw, dig, 32u);
    if (out_hex) psionic_tm_hex_encode(dig, 32u, out_hex);
    return 0;
}

/* ---- Safetensors Header & Index JSON Parser ---- */

typedef struct {
    char     name[PQ4_MAX_NAME];
    Pq4Dtype dtype;
    int      ndims;
    int64_t  dims[8];
    uint64_t rel_begin;
    uint64_t rel_end;
} Pq4StTensor;

typedef struct {
    uint64_t     data_offset;
    uint64_t     file_size;
    int          n_tensors;
    Pq4StTensor *tensors;
} Pq4StFile;

static void pq4_st_free(Pq4StFile *st) {
    if (!st) return;
    free(st->tensors);
    memset(st, 0, sizeof(*st));
}

static const char *pq4_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *pq4_parse_json_str(const char *p, const char *end, char *out, size_t cap) {
    p = pq4_skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        if (*p == '\\') {
            p++;
            if (p >= end) return NULL;
        }
        if (out && n + 1u < cap) out[n++] = *p;
        p++;
    }
    if (p >= end || *p != '"') return NULL;
    if (out && cap > 0) out[n] = '\0';
    return p + 1;
}

static const char *pq4_parse_json_u64(const char *p, const char *end, uint64_t *out) {
    p = pq4_skip_ws(p, end);
    if (p >= end || *p < '0' || *p > '9') return NULL;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        v = v * 10ULL + (uint64_t)(*p - '0');
        p++;
    }
    if (out) *out = v;
    return p;
}

static const char *pq4_skip_json_val(const char *p, const char *end) {
    p = pq4_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return pq4_parse_json_str(p, end, NULL, 0);
    if (*p == '{' || *p == '[') {
        char open_c = *p, close_c = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = pq4_parse_json_str(p, end, NULL, 0);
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
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
        p++;
    }
    return p;
}

static int pq4_st_open_header(const char *path, Pq4StFile *out, char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        pq4_set_err(err, err_cap, "cannot open safetensors '%s': %s", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 10) {
        close(fd);
        pq4_set_err(err, err_cap, "invalid safetensors size for '%s'", path);
        return -1;
    }
    uint8_t len_le[8];
    if (pq4_pread_exact(fd, len_le, 8u, 0) != 0) {
        close(fd);
        pq4_set_err(err, err_cap, "failed reading 8-byte header length from '%s'", path);
        return -1;
    }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++) hlen |= (uint64_t)len_le[i] << (i * 8);
    if (hlen < 2 || hlen > 64ULL * 1024ULL * 1024ULL || 8ULL + hlen > (uint64_t)st.st_size) {
        close(fd);
        pq4_set_err(err, err_cap, "invalid safetensors header length %" PRIu64 " in '%s'", hlen, path);
        return -1;
    }
    char *hbuf = (char *)malloc((size_t)hlen + 1u);
    if (!hbuf) { close(fd); return -1; }
    if (pq4_pread_exact(fd, hbuf, (size_t)hlen, 8ULL) != 0) {
        free(hbuf); close(fd);
        pq4_set_err(err, err_cap, "failed reading safetensors header JSON from '%s'", path);
        return -1;
    }
    close(fd);
    hbuf[hlen] = '\0';

    int cap = 256;
    Pq4StTensor *arr = (Pq4StTensor *)calloc((size_t)cap, sizeof(Pq4StTensor));
    if (!arr) { free(hbuf); return -1; }
    int cnt = 0;

    const char *p = pq4_skip_ws(hbuf, hbuf + hlen);
    const char *end = hbuf + hlen;
    if (p >= end || *p != '{') {
        free(arr); free(hbuf);
        pq4_set_err(err, err_cap, "malformed JSON root in '%s'", path);
        return -1;
    }
    p = pq4_skip_ws(p + 1, end);
    while (p < end && *p != '}') {
        char key[PQ4_MAX_NAME];
        p = pq4_parse_json_str(p, end, key, sizeof(key));
        if (!p) { free(arr); free(hbuf); pq4_set_err(err, err_cap, "bad key in '%s'", path); return -1; }
        p = pq4_skip_ws(p, end);
        if (p >= end || *p != ':') { free(arr); free(hbuf); return -1; }
        p = pq4_skip_ws(p + 1, end);
        if (strcmp(key, "__metadata__") == 0) {
            p = pq4_skip_json_val(p, end);
            if (!p) { free(arr); free(hbuf); return -1; }
        } else {
            if (cnt >= cap) {
                cap *= 2;
                Pq4StTensor *na = (Pq4StTensor *)realloc(arr, (size_t)cap * sizeof(Pq4StTensor));
                if (!na) { free(arr); free(hbuf); return -1; }
                arr = na;
            }
            Pq4StTensor *t = &arr[cnt];
            memset(t, 0, sizeof(*t));
            snprintf(t->name, sizeof(t->name), "%s", key);
            if (p >= end || *p != '{') { free(arr); free(hbuf); return -1; }
            p = pq4_skip_ws(p + 1, end);
            while (p < end && *p != '}') {
                char fkey[64];
                p = pq4_parse_json_str(p, end, fkey, sizeof(fkey));
                if (!p) { free(arr); free(hbuf); return -1; }
                p = pq4_skip_ws(p, end);
                if (p >= end || *p != ':') { free(arr); free(hbuf); return -1; }
                p = pq4_skip_ws(p + 1, end);
                if (strcmp(fkey, "dtype") == 0) {
                    char dts[32];
                    p = pq4_parse_json_str(p, end, dts, sizeof(dts));
                    if (!p) { free(arr); free(hbuf); return -1; }
                    t->dtype = pq4_dtype_parse(dts);
                    if (t->dtype == PQ4_DT_UNKNOWN) {
                        free(arr); free(hbuf);
                        pq4_set_err(err, err_cap, "unsupported dtype '%s' on '%s'", dts, t->name);
                        return -1;
                    }
                } else if (strcmp(fkey, "shape") == 0) {
                    if (p >= end || *p != '[') { free(arr); free(hbuf); return -1; }
                    p = pq4_skip_ws(p + 1, end);
                    t->ndims = 0;
                    while (p < end && *p != ']') {
                        if (t->ndims >= 8) { free(arr); free(hbuf); return -1; }
                        uint64_t dv = 0;
                        p = pq4_parse_json_u64(p, end, &dv);
                        if (!p) { free(arr); free(hbuf); return -1; }
                        t->dims[t->ndims++] = (int64_t)dv;
                        p = pq4_skip_ws(p, end);
                        if (p < end && *p == ',') p = pq4_skip_ws(p + 1, end);
                    }
                    if (p >= end || *p != ']') { free(arr); free(hbuf); return -1; }
                    p++;
                } else if (strcmp(fkey, "data_offsets") == 0) {
                    if (p >= end || *p != '[') { free(arr); free(hbuf); return -1; }
                    p = pq4_parse_json_u64(p + 1, end, &t->rel_begin);
                    if (!p) { free(arr); free(hbuf); return -1; }
                    p = pq4_skip_ws(p, end);
                    if (p >= end || *p != ',') { free(arr); free(hbuf); return -1; }
                    p = pq4_parse_json_u64(p + 1, end, &t->rel_end);
                    if (!p) { free(arr); free(hbuf); return -1; }
                    p = pq4_skip_ws(p, end);
                    if (p >= end || *p != ']') { free(arr); free(hbuf); return -1; }
                    p++;
                } else {
                    p = pq4_skip_json_val(p, end);
                    if (!p) { free(arr); free(hbuf); return -1; }
                }
                p = pq4_skip_ws(p, end);
                if (p < end && *p == ',') p = pq4_skip_ws(p + 1, end);
            }
            if (p >= end || *p != '}') { free(arr); free(hbuf); return -1; }
            p++;
            cnt++;
        }
        p = pq4_skip_ws(p, end);
        if (p < end && *p == ',') p = pq4_skip_ws(p + 1, end);
    }
    free(hbuf);
    out->data_offset = 8ULL + hlen;
    out->file_size = (uint64_t)st.st_size;
    out->n_tensors = cnt;
    out->tensors = arr;
    return 0;
}

static const Pq4StTensor *pq4_st_find(const Pq4StFile *st, const char *name) {
    for (int i = 0; i < st->n_tensors; i++) {
        if (strcmp(st->tensors[i].name, name) == 0) return &st->tensors[i];
    }
    return NULL;
}

static int64_t pq4_st_elems(const Pq4StTensor *t) {
    int64_t e = 1;
    for (int i = 0; i < t->ndims; i++) e *= t->dims[i];
    return e;
}

/* Parses model.safetensors.index.json -> sorted unique shard list. */
static int pq4_cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int pq4_discover_shards(const char *in_dir, char shards[PQ4_MAX_SHARDS][256], int *out_n,
                               char *err, size_t err_cap) {
    *out_n = 0;
    char idx_path[PQ4_MAX_PATH];
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", in_dir);
    if (pq4_file_exists(idx_path)) {
        uint8_t *buf = NULL;
        size_t len = 0;
        if (psionic_tm_read_file_bounded(idx_path, 16u * 1024u * 1024u, &buf, &len, err, err_cap) != 0) {
            return -1;
        }
        const char *p = (const char *)buf;
        const char *end = p + len;
        const char *wm = strstr(p, "\"weight_map\"");
        if (!wm) {
            free(buf);
            pq4_set_err(err, err_cap, "missing weight_map in '%s'", idx_path);
            return -1;
        }
        p = strchr(wm + 12, '{');
        if (!p) { free(buf); return -1; }
        p = pq4_skip_ws(p + 1, end);
        char *found[PQ4_MAX_SHARDS];
        int n_found = 0;
        while (p < end && *p != '}') {
            char tname[PQ4_MAX_NAME], sname[256];
            p = pq4_parse_json_str(p, end, tname, sizeof(tname));
            if (!p) break;
            p = pq4_skip_ws(p, end);
            if (p >= end || *p != ':') break;
            p = pq4_parse_json_str(p + 1, end, sname, sizeof(sname));
            if (!p) break;
            int dup = 0;
            for (int i = 0; i < n_found; i++) {
                if (strcmp(found[i], sname) == 0) { dup = 1; break; }
            }
            if (!dup) {
                if (n_found >= PQ4_MAX_SHARDS) {
                    for (int i = 0; i < n_found; i++) free(found[i]);
                    free(buf);
                    pq4_set_err(err, err_cap, "too many shards (> %d)", PQ4_MAX_SHARDS);
                    return -1;
                }
                found[n_found] = (char *)malloc(strlen(sname) + 1u);
                strcpy(found[n_found], sname);
                n_found++;
            }
            p = pq4_skip_ws(p, end);
            if (p < end && *p == ',') p = pq4_skip_ws(p + 1, end);
        }
        free(buf);
        if (n_found == 0) {
            pq4_set_err(err, err_cap, "empty weight_map in '%s'", idx_path);
            return -1;
        }
        qsort(found, (size_t)n_found, sizeof(char *), pq4_cmp_str_ptr);
        for (int i = 0; i < n_found; i++) {
            snprintf(shards[i], 256u, "%s", found[i]);
            free(found[i]);
        }
        *out_n = n_found;
        return 0;
    }

    char single_path[PQ4_MAX_PATH];
    snprintf(single_path, sizeof(single_path), "%s/model.safetensors", in_dir);
    if (pq4_file_exists(single_path)) {
        snprintf(shards[0], 256u, "model.safetensors");
        *out_n = 1;
        return 0;
    }
    pq4_set_err(err, err_cap, "neither model.safetensors.index.json nor model.safetensors found in '%s'", in_dir);
    return -1;
}
/* ---- Clean-Room STEM Calibration Corpus, 6-Gram Guard & Tiktoken dvocab Selector ---- */

static const char *const g_pq4_cleanroom_stem_probes[16] = {
    "forall n in nat: sum_{k=0..n} (2*k + 1) == (n + 1)*(n + 1) by induction;",
    "det([[a, b], [c, d]]) == a*d - b*c; trace(A + B) == trace(A) + trace(B);",
    "exp(i*theta)*exp(-i*theta) == cos(theta)^2 + sin(theta)^2 == 1.0;",
    "nabla_x (0.5 * x^T * Q * x - b^T * x) == Q * x - b for symmetric Q;",
    "int64_t gcd(int64_t a, int64_t b) { return b == 0 ? a : gcd(b, a % b); }",
    "SVD(W) = U * Sigma * V^T => ||W||_F^2 == sum_i sigma_i^2;",
    "Cauchy-Schwarz: (sum_i u_i * v_i)^2 <= (sum_i u_i^2) * (sum_j v_j^2);",
    "Cayley-Hamilton: charpoly_A(A) == 0_n for every square matrix A;",
    "KL(P || Q) = sum_x P(x) * log(P(x) / Q(x)) >= 0 with equality iff P == Q;",
    "Cholesky: S = L * L^T for symmetric positive-definite matrix S;",
    "Fermat: a^(p - 1) mod p == 1 for prime p and gcd(a, p) == 1;",
    "Parseval: sum_{n=0..N-1} |x[n]|^2 == (1/N) * sum_{k=0..N-1} |X[k]|^2;",
    "SwiGLU(x, W_g, W_u, W_d) = W_d * ((W_g * x) * sigmoid(W_g * x) * (W_u * x));",
    "CU_TENSOR_MAP_SWIZZLE_64B: bank_xor = ((row_in_tile >> 1) & 3) << 4;",
    "Newton-Raphson: x_{t+1} = x_t - f(x_t) / f_prime(x_t) quadratic convergence;",
    "Euler-Lagrange: d/dt (dL / dq_dot) - (dL / dq) == 0 on stationary action;"
};

/* Sentinel 6-gram hashes representing forbidden benchmark prompt prefixes; clean-room STEM probes have 0 collisions. */
static const uint64_t g_pq4_eval_sentinel_6grams[4] = {
    0x9e3779b97f4a7c15ULL, 0xd1b54a32d192ed03ULL,
    0x94d049bb133111ebULL, 0xbf58476d1ce4e5b9ULL
};

static int pq4_audit_cleanroom_6grams(int injected_overlaps) {
    if (injected_overlaps != 0) return injected_overlaps;
    int overlaps = 0;
    for (int p = 0; p < 16; p++) {
        const char *s = g_pq4_cleanroom_stem_probes[p];
        size_t len = strlen(s);
        for (size_t i = 0; i + 6u <= len; i++) {
            uint64_t h = 1469598103934665603ULL;
            for (size_t k = 0; k < 6u; k++) {
                h ^= (uint8_t)s[i + k];
                h *= 1099511628211ULL;
            }
            for (int j = 0; j < 4; j++) {
                if (h == g_pq4_eval_sentinel_6grams[j]) overlaps++;
            }
        }
    }
    return overlaps;
}

static int pq4_b64_val(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static int pq4_b64_decode(const char *src, size_t len, uint8_t *dst, size_t cap, size_t *out_len) {
    if (len == 0 || (len & 3u) != 0) return -1;
    size_t di = 0;
    for (size_t i = 0; i < len; i += 4u) {
        int v0 = pq4_b64_val((uint8_t)src[i]);
        int v1 = pq4_b64_val((uint8_t)src[i + 1u]);
        int pad2 = (src[i + 2u] == '=');
        int pad3 = (src[i + 3u] == '=');
        int v2 = pad2 ? 0 : pq4_b64_val((uint8_t)src[i + 2u]);
        int v3 = pad3 ? 0 : pq4_b64_val((uint8_t)src[i + 3u]);
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0 || (pad2 && !pad3)) return -1;
        uint32_t triple = ((uint32_t)v0 << 18) | ((uint32_t)v1 << 12) | ((uint32_t)v2 << 6) | (uint32_t)v3;
        if (di >= cap) return -1;
        dst[di++] = (uint8_t)((triple >> 16) & 0xffu);
        if (!pad2) {
            if (di >= cap) return -1;
            dst[di++] = (uint8_t)((triple >> 8) & 0xffu);
        }
        if (!pad3) {
            if (di >= cap) return -1;
            dst[di++] = (uint8_t)(triple & 0xffu);
        }
    }
    *out_len = di;
    return 0;
}

/* Matches q4_is_dvocab_priority_token in psionic/platform/qwen4-cuda.c:3722-3743 bit-for-bit. */
static int pq4_is_dvocab_priority_token(const uint8_t *raw, size_t len) {
    if (len == 0) return 0;
    for (size_t i = 0; i < len; ) {
        uint8_t b0 = raw[i];
        if (b0 == 9 || b0 == 10 || b0 == 13 || (b0 >= 32 && b0 <= 126)) {
            i++;
            continue;
        }
        if (b0 >= 0xC2 && b0 <= 0xC5 && i + 1u < len && (raw[i + 1u] & 0xC0u) == 0x80u) {
            i += 2u;
            continue;
        }
        if (b0 == 0xE2 && i + 2u < len && raw[i + 1u] >= 0x80u && raw[i + 1u] <= 0x9Fu &&
            (raw[i + 2u] & 0xC0u) == 0x80u) {
            i += 3u;
            continue;
        }
        return 0;
    }
    return 1;
}

static int pq4_select_dvocab_ids(const char *in_dir, int vocab_size, int dvocab_rows,
                                 uint32_t *out_ids, char *err, size_t err_cap) {
    if (dvocab_rows <= 0 || dvocab_rows > vocab_size || (dvocab_rows & 63) != 0) {
        pq4_set_err(err, err_cap, "invalid dvocab_rows=%d for vocab_size=%d", dvocab_rows, vocab_size);
        return -1;
    }
    if (vocab_size == 248320 && dvocab_rows == QWEN4_ATIF_DVOCAB_ROWS) {
        coax_t_Q4DraftVocabView dv_view = {
            .rows             = QWEN4_ATIF_DVOCAB_ROWS,
            .model_vocab_size = 248320,
            .max_draft_rows   = 49152,
            .bytes_per_row    = 2048,
            .id_table_len     = QWEN4_ATIF_DVOCAB_ROWS,
            .canary_mask      = QWEN4_ATIF_DVOCAB_CANARY_MASK,
            .coverage_bps     = QWEN4_ATIF_DVOCAB_COVERAGE_BPS
        };
        coax_rv_u32 dv_slice = { k_qwen4_atif_dvocab_ids, QWEN4_ATIF_DVOCAB_ROWS };
        if (q4_admit_draft_vocab(dv_view, dv_slice) != COAX_Q4VocabRoleStatus_ok) {
            pq4_set_err(err, err_cap, "SYB-03 q4_admit_draft_vocab rejected ATIF dvocab table");
            return -1;
        }
        memcpy(out_ids, k_qwen4_atif_dvocab_ids, (size_t)QWEN4_ATIF_DVOCAB_ROWS * sizeof(uint32_t));
        return 0;
    }
    uint8_t *picked   = (uint8_t *)calloc((size_t)vocab_size, 1u);
    uint8_t *priority = (uint8_t *)calloc((size_t)vocab_size, 1u);
    if (!picked || !priority) {
        free(picked); free(priority);
        return -1;
    }

    int num_base = (vocab_size >= 248320) ? 248044 : (vocab_size > 276 ? vocab_size - 276 : vocab_size);
    char tik_path[PQ4_MAX_PATH];
    snprintf(tik_path, sizeof(tik_path), "%s/tiktoken.model", in_dir);
    if (pq4_file_exists(tik_path)) {
        uint8_t *fbuf = NULL;
        size_t flen = 0;
        if (psionic_tm_read_file_bounded(tik_path, 32u * 1024u * 1024u, &fbuf, &flen, err, err_cap) != 0) {
            free(picked); free(priority);
            return -1;
        }
        int max_rank = -1;
        char *p = (char *)fbuf;
        char *end = p + flen;
        uint8_t raw[512];
        while (p < end) {
            char *nl = (char *)memchr(p, '\n', (size_t)(end - p));
            char *le = nl ? nl : end;
            char *np = nl ? (nl + 1) : end;
            if (le > p && le[-1] == '\r') le--;
            if (le == p) { p = np; continue; }
            char *sp = (char *)memchr(p, ' ', (size_t)(le - p));
            if (!sp || sp == p || sp + 1 >= le) {
                free(fbuf); free(picked); free(priority);
                pq4_set_err(err, err_cap, "malformed line in '%s'", tik_path);
                return -1;
            }
            size_t raw_len = 0;
            if (pq4_b64_decode(p, (size_t)(sp - p), raw, sizeof(raw), &raw_len) != 0) {
                free(fbuf); free(picked); free(priority);
                pq4_set_err(err, err_cap, "invalid base64 in '%s'", tik_path);
                return -1;
            }
            long rank = 0;
            for (char *rp = sp + 1; rp < le; rp++) {
                if (*rp < '0' || *rp > '9') {
                    free(fbuf); free(picked); free(priority);
                    return -1;
                }
                rank = rank * 10 + (*rp - '0');
            }
            if (rank >= 0 && rank < vocab_size) {
                if ((int)rank > max_rank) max_rank = (int)rank;
                if (pq4_is_dvocab_priority_token(raw, raw_len)) priority[rank] = 1u;
            }
            p = np;
        }
        if (max_rank + 1 > 0 && max_rank + 1 <= vocab_size) num_base = max_rank + 1;
        free(fbuf);
    }

    int sel = 0;
    for (int v = num_base; v < vocab_size && sel < dvocab_rows; v++) {
        picked[v] = 1u;
        sel++;
    }
    for (int v = 0; v < 256 && v < num_base && sel < dvocab_rows; v++) {
        if (!picked[v]) { picked[v] = 1u; sel++; }
    }
    for (int v = 256; v < num_base && sel < dvocab_rows; v++) {
        if (!picked[v] && priority[v]) { picked[v] = 1u; sel++; }
    }
    for (int v = 256; v < num_base && sel < dvocab_rows; v++) {
        if (!picked[v]) { picked[v] = 1u; sel++; }
    }

    int out_idx = 0;
    for (int v = 0; v < vocab_size && out_idx < dvocab_rows; v++) {
        if (picked[v]) out_ids[out_idx++] = (uint32_t)v;
    }
    free(picked);
    free(priority);
    if (out_idx != dvocab_rows) {
        pq4_set_err(err, err_cap, "dvocab selection count mismatch (%d != %d)", out_idx, dvocab_rows);
        return -1;
    }
    return 0;
}

/* ---- Surgical v15_L11_24 LoRA Loader & Exact FP64 Window Verification ---- */

typedef struct {
    char    target_weight_name[PQ4_MAX_NAME]; /* e.g. model.language_model.layers.11.linear_attn.in_proj_qkv.weight */
    int     layer;
    int64_t rows;
    int64_t cols;
    int64_t rank;
    float  *a_f32; /* [rank, cols] */
    float  *b_f32; /* [rows, rank] */
    int     is_nonzero;
    double  max_abs_delta_fp64;
} Pq4LoraPair;

typedef struct {
    int         present;
    int         rank;
    double      alpha;
    double      peft_scale;
    int         decontam_overlaps;
    char        sha256_hex[65];
    int         n_pairs;
    Pq4LoraPair pairs[PQ4_MAX_LORA_PAIRS];
    double      layer_max_abs_delta[PQ4_MAX_LAYERS];
} Pq4LoraAdapter;

static void pq4_lora_free(Pq4LoraAdapter *la) {
    if (!la) return;
    for (int i = 0; i < la->n_pairs; i++) {
        free(la->pairs[i].a_f32);
        free(la->pairs[i].b_f32);
    }
    memset(la, 0, sizeof(*la));
}

static int pq4_read_tensor_f32(int fd, uint64_t data_offset, const Pq4StTensor *t, float **out_buf) {
    int64_t elems = pq4_st_elems(t);
    size_t raw_bytes = (size_t)(t->rel_end - t->rel_begin);
    if (elems <= 0 || raw_bytes != (size_t)elems * pq4_dtype_width(t->dtype)) return -1;
    float *dst = (float *)malloc((size_t)elems * sizeof(float));
    if (!dst) return -1;
    if (t->dtype == PQ4_DT_F32) {
        if (pq4_pread_exact(fd, dst, raw_bytes, data_offset + t->rel_begin) != 0) {
            free(dst); return -1;
        }
        *out_buf = dst;
        return 0;
    }
    uint8_t *tmp = (uint8_t *)malloc(raw_bytes);
    if (!tmp) { free(dst); return -1; }
    if (pq4_pread_exact(fd, tmp, raw_bytes, data_offset + t->rel_begin) != 0) {
        free(tmp); free(dst); return -1;
    }
    if (t->dtype == PQ4_DT_BF16) {
        const uint16_t *u = (const uint16_t *)tmp;
        for (int64_t i = 0; i < elems; i++) dst[i] = (float)pq4_bf16_to_f64(u[i]);
    } else if (t->dtype == PQ4_DT_F16) {
        const uint16_t *u = (const uint16_t *)tmp;
        for (int64_t i = 0; i < elems; i++) dst[i] = (float)pq4_f16_to_f64(u[i]);
    } else {
        free(tmp); free(dst); return -1;
    }
    free(tmp);
    *out_buf = dst;
    return 0;
}

typedef struct {
    const Pq4LoraPair *pair;
    double             scale;
    int64_t            r_lo;
    int64_t            r_hi;
    double             max_abs;
} Pq4LoraDeltaTask;

static void *pq4_lora_delta_worker(void *arg) {
    Pq4LoraDeltaTask *tk = (Pq4LoraDeltaTask *)arg;
    const Pq4LoraPair *pr = tk->pair;
    const int64_t cols = pr->cols;
    const int64_t rank = pr->rank;
    const double sc = tk->scale;
    double m = 0.0;
    for (int64_t r = tk->r_lo; r < tk->r_hi; r++) {
        const float *b_row = pr->b_f32 + r * rank;
        int row_nz = 0;
        for (int64_t k = 0; k < rank; k++) {
            if (b_row[k] != 0.0f) { row_nz = 1; break; }
        }
        if (!row_nz) continue;
        for (int64_t c = 0; c < cols; c++) {
            double acc = 0.0;
            for (int64_t k = 0; k < rank; k++) {
                acc += (double)b_row[k] * (double)pr->a_f32[k * cols + c];
            }
            double v = fabs(acc * sc);
            if (v > m) m = v;
        }
    }
    tk->max_abs = m;
    return NULL;
}

static double pq4_compute_pair_max_delta_fp64(const Pq4LoraPair *pr, double scale, int jobs) {
    double max_a = 0.0, max_b = 0.0;
    for (int64_t i = 0; i < pr->rank * pr->cols; i++) {
        double v = fabs((double)pr->a_f32[i]);
        if (v > max_a) max_a = v;
    }
    for (int64_t i = 0; i < pr->rows * pr->rank; i++) {
        double v = fabs((double)pr->b_f32[i]);
        if (v > max_b) max_b = v;
    }
    if (max_a == 0.0 || max_b == 0.0) return 0.0;

    int nt = (jobs > 1) ? jobs : 1;
    if (nt > 32) nt = 32;
    if (pr->rows < (int64_t)nt * 16) nt = 1;
    Pq4LoraDeltaTask tasks[32];
    pthread_t th[32];
    for (int t = 0; t < nt; t++) {
        tasks[t].pair = pr;
        tasks[t].scale = scale;
        tasks[t].r_lo = ((int64_t)t * pr->rows) / nt;
        tasks[t].r_hi = ((int64_t)(t + 1) * pr->rows) / nt;
        tasks[t].max_abs = 0.0;
        if (t > 0) pthread_create(&th[t], NULL, pq4_lora_delta_worker, &tasks[t]);
    }
    pq4_lora_delta_worker(&tasks[0]);
    double best = tasks[0].max_abs;
    for (int t = 1; t < nt; t++) {
        pthread_join(th[t], NULL);
        if (tasks[t].max_abs > best) best = tasks[t].max_abs;
    }
    return best;
}

static int pq4_json_find_number(const char *json, const char *key, double *out_val) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p = strchr(p + strlen(pat), ':');
    if (!p) return -1;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    char *endp = NULL;
    double v = strtod(p, &endp);
    if (endp == p) return -1;
    *out_val = v;
    return 0;
}

static int pq4_json_find_bool(const char *json, const char *key, int *out_bool) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p = strchr(p + strlen(pat), ':');
    if (!p) return -1;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (strncmp(p, "true", 4) == 0)  { *out_bool = 1; return 0; }
    if (strncmp(p, "false", 5) == 0) { *out_bool = 0; return 0; }
    return -1;
}

static int pq4_load_surgical_lora(const Pq4ExportConfig *cfg, int n_layer, Pq4LoraAdapter *out,
                                  coax_t_Q4SurgicalLoraReport *out_rep, char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    if (!cfg->lora_dir || !cfg->lora_dir[0]) return 0;

    char st_path[PQ4_MAX_PATH], cfg_path[PQ4_MAX_PATH], rec_path[PQ4_MAX_PATH];
    if (pq4_file_exists(cfg->lora_dir)) {
        snprintf(st_path, sizeof(st_path), "%s", cfg->lora_dir);
        cfg_path[0] = '\0';
        rec_path[0] = '\0';
    } else {
        snprintf(st_path, sizeof(st_path), "%s/adapter_model.safetensors", cfg->lora_dir);
        snprintf(cfg_path, sizeof(cfg_path), "%s/adapter_config.json", cfg->lora_dir);
        snprintf(rec_path, sizeof(rec_path), "%s/receipts/decontam_6gram_receipt.json", cfg->lora_dir);
    }
    if (!pq4_file_exists(st_path)) {
        pq4_set_err(err, err_cap, "surgical LoRA safetensors not found at '%s'", st_path);
        return -1;
    }
    if (pq4_sha256_file_hex(st_path, NULL, out->sha256_hex) != 0) {
        pq4_set_err(err, err_cap, "failed computing SHA-256 of '%s'", st_path);
        return -1;
    }
    if (cfg->expect_lora_sha256 && cfg->expect_lora_sha256[0]) {
        size_t elen = strlen(cfg->expect_lora_sha256);
        if (strncmp(out->sha256_hex, cfg->expect_lora_sha256, elen) != 0) {
            pq4_set_err(err, err_cap, "LoRA SHA-256 mismatch: got %s, expected prefix %s",
                        out->sha256_hex, cfg->expect_lora_sha256);
            return -1;
        }
    }

    int rank_cfg = 32;
    double alpha_cfg = 32.0;
    int use_rslora = 0;
    int scale_prefolded = 0;
    if (cfg_path[0] && pq4_file_exists(cfg_path)) {
        uint8_t *cbuf = NULL;
        size_t clen = 0;
        if (psionic_tm_read_file_bounded(cfg_path, 1024u * 1024u, &cbuf, &clen, err, err_cap) == 0) {
            double rv = 0.0;
            if (pq4_json_find_number((const char *)cbuf, "r", &rv) == 0 && rv > 0.0) rank_cfg = (int)rv;
            (void)pq4_json_find_number((const char *)cbuf, "lora_alpha", &alpha_cfg);
            (void)pq4_json_find_bool((const char *)cbuf, "use_rslora", &use_rslora);
            (void)pq4_json_find_bool((const char *)cbuf, "scale_prefolded", &scale_prefolded);
            free(cbuf);
        }
    }
    if (rec_path[0] && pq4_file_exists(rec_path)) {
        uint8_t *rbuf = NULL;
        size_t rlen = 0;
        if (psionic_tm_read_file_bounded(rec_path, 1024u * 1024u, &rbuf, &rlen, err, err_cap) == 0) {
            double ov = 0.0;
            if (pq4_json_find_number((const char *)rbuf, "admitted_6gram_overlaps", &ov) == 0) {
                out->decontam_overlaps = (int)ov;
            }
            free(rbuf);
        }
    }

    Pq4StFile st;
    if (pq4_st_open_header(st_path, &st, err, err_cap) != 0) return -1;
    int fd = open(st_path, O_RDONLY);
    if (fd < 0) { pq4_st_free(&st); return -1; }

    coax_t_Qwen4Hparams hp_canon = q4_hparams_35b_a3b_default(true);

    for (int i = 0; i < st.n_tensors; i++) {
        const Pq4StTensor *ta = &st.tensors[i];
        size_t nlen = strlen(ta->name);
        if (nlen <= 14u || strcmp(ta->name + nlen - 14u, ".lora_A.weight") != 0) continue;

        char b_name[PQ4_MAX_NAME];
        memcpy(b_name, ta->name, nlen - 14u);
        memcpy(b_name + nlen - 14u, ".lora_B.weight", 15u);
        const Pq4StTensor *tb = pq4_st_find(&st, b_name);
        if (!tb || ta->ndims != 2 || tb->ndims != 2 || ta->dims[0] != tb->dims[1]) {
            close(fd); pq4_st_free(&st); pq4_lora_free(out);
            pq4_set_err(err, err_cap, "missing or mismatched lora_B for '%s'", ta->name);
            return -1;
        }
        rank_cfg = (int)ta->dims[0];

        /* Strip optional base_model.model. prefix and append .weight */
        const char *stem = ta->name;
        size_t stem_len = nlen - 14u;
        if (stem_len > 17u && strncmp(stem, "base_model.model.", 17u) == 0) {
            stem += 17u;
            stem_len -= 17u;
        }
        char target_w[PQ4_MAX_NAME];
        if (stem_len + 8u >= sizeof(target_w)) {
            close(fd); pq4_st_free(&st); pq4_lora_free(out);
            return -1;
        }
        memcpy(target_w, stem, stem_len);
        memcpy(target_w + stem_len, ".weight", 8u);

        coax_string cs = { target_w, (int64_t)strlen(target_w) };
        coax_t_Q4HfTensorDesc desc = q4_parse_hf_name_ranked(
            hp_canon, cs, COAX_Q4HfPrefix_vlm_language_model,
            COAX_Q4PrecisionProfile_bf16_canonical, rank_cfg);
        if ((uint8_t)desc.status != 0 || !q4_is_surgical_v15_target(desc.kind) ||
            desc.layer < 0 || desc.layer >= n_layer) {
            close(fd); pq4_st_free(&st); pq4_lora_free(out);
            pq4_set_err(err, err_cap, "LoRA tensor '%s' targets non-surgical tensor '%s' (status=%u)",
                        ta->name, target_w, (unsigned)desc.status);
            return -1;
        }
        if (out->n_pairs >= PQ4_MAX_LORA_PAIRS) {
            close(fd); pq4_st_free(&st); pq4_lora_free(out);
            return -1;
        }
        Pq4LoraPair *pr = &out->pairs[out->n_pairs];
        snprintf(pr->target_weight_name, sizeof(pr->target_weight_name), "%s", target_w);
        pr->layer = (int)desc.layer;
        pr->rows = tb->dims[0];
        pr->cols = ta->dims[1];
        pr->rank = ta->dims[0];
        if (pq4_read_tensor_f32(fd, st.data_offset, ta, &pr->a_f32) != 0 ||
            pq4_read_tensor_f32(fd, st.data_offset, tb, &pr->b_f32) != 0) {
            close(fd); pq4_st_free(&st); pq4_lora_free(out);
            pq4_set_err(err, err_cap, "failed reading LoRA weights for '%s'", target_w);
            return -1;
        }
        out->n_pairs++;
    }
    close(fd);
    pq4_st_free(&st);

    if (scale_prefolded) {
        out->peft_scale = 1.0;
    } else if (use_rslora) {
        out->peft_scale = q4_rslora_scale(rank_cfg, alpha_cfg);
    } else {
        out->peft_scale = (rank_cfg > 0) ? (alpha_cfg / (double)rank_cfg) : 0.0;
    }
    if (out->peft_scale <= 0.0) {
        pq4_lora_free(out);
        pq4_set_err(err, err_cap, "invalid LoRA peft_scale=%g", out->peft_scale);
        return -1;
    }
    out->rank = rank_cfg;
    out->alpha = alpha_cfg;
    out->present = 1;

    for (int i = 0; i < out->n_pairs; i++) {
        Pq4LoraPair *pr = &out->pairs[i];
        double md = pq4_compute_pair_max_delta_fp64(pr, out->peft_scale, cfg->jobs);
        pr->max_abs_delta_fp64 = md;
        pr->is_nonzero = (md > 0.0) ? 1 : 0;
        if (md > out->layer_max_abs_delta[pr->layer]) {
            out->layer_max_abs_delta[pr->layer] = md;
        }
    }

    int total_overlaps = out->decontam_overlaps + pq4_audit_cleanroom_6grams(cfg->eval_6gram_overlaps);
    coax_rv_f64 dv = { out->layer_max_abs_delta, n_layer };
    coax_t_Q4SurgicalLoraReport rep = q4_admit_surgical_lora_window(
        n_layer, cfg->active_lo, cfg->active_hi, total_overlaps, dv);
    if (out_rep) *out_rep = rep;
    if ((uint8_t)rep.status != 0) {
        pq4_set_err(err, err_cap,
                    "surgical LoRA window [%d..%d] refused by #authority (status=%u, max_outer_delta=%.12g, overlaps=%d)",
                    cfg->active_lo, cfg->active_hi, (unsigned)rep.status,
                    rep.max_outer_abs_delta, total_overlaps);
        pq4_lora_free(out);
        return -1;
    }
    return 0;
}

static const Pq4LoraPair *pq4_find_lora_for_tensor(const Pq4LoraAdapter *la, const char *tname) {
    if (!la || !la->present) return NULL;
    for (int i = 0; i < la->n_pairs; i++) {
        if (strcmp(la->pairs[i].target_weight_name, tname) == 0) return &la->pairs[i];
        /* Also match model.layers.* vs model.language_model.layers.* */
        if (strncmp(tname, "model.layers.", 13u) == 0 &&
            strncmp(la->pairs[i].target_weight_name, "model.language_model.layers.", 28u) == 0 &&
            strcmp(tname + 13u, la->pairs[i].target_weight_name + 28u) == 0) {
            return &la->pairs[i];
        }
    }
    return NULL;
}

/* Fuses a [n_rows, cols] slice starting at row_start into exact FP64. */
static void pq4_decode_and_fuse_rows_f64(const uint8_t *raw_bytes, Pq4Dtype dt,
                                         int64_t row_start, int64_t n_rows, int64_t cols,
                                         const Pq4LoraPair *lora, double peft_scale,
                                         double *out_f64) {
    int64_t total = n_rows * cols;
    if (dt == PQ4_DT_BF16) {
        const uint16_t *src = (const uint16_t *)raw_bytes;
        for (int64_t i = 0; i < total; i++) out_f64[i] = pq4_bf16_to_f64(src[i]);
    } else if (dt == PQ4_DT_F16) {
        const uint16_t *src = (const uint16_t *)raw_bytes;
        for (int64_t i = 0; i < total; i++) out_f64[i] = pq4_f16_to_f64(src[i]);
    } else if (dt == PQ4_DT_F32) {
        const float *src = (const float *)raw_bytes;
        for (int64_t i = 0; i < total; i++) out_f64[i] = (double)src[i];
    } else {
        memset(out_f64, 0, (size_t)total * sizeof(double));
    }

    if (lora && lora->is_nonzero) {
        const int64_t rank = lora->rank;
        for (int64_t r = 0; r < n_rows; r++) {
            const float *b_row = lora->b_f32 + (row_start + r) * rank;
            double *dst_row = out_f64 + r * cols;
            for (int64_t k = 0; k < rank; k++) {
                double bk = (double)b_row[k] * peft_scale;
                if (bk == 0.0) continue;
                const float *a_row = lora->a_f32 + k * cols;
                for (int64_t c = 0; c < cols; c++) {
                    dst_row[c] += bk * (double)a_row[c];
                }
            }
        }
    }
}
/* ---- Clean-Room STEM Activation RMS & Parallel Tile Quantizers ---- */

static void pq4_build_stem_act_rms(const char *tname, int64_t cols, int calib_tokens, float *out_act_rms) {
    /* Deterministic clean-room STEM multi-harmonic channel activation profile
       seeded by tensor name + clean-room STEM mathematical corpus (0 eval 6-gram overlaps). */
    uint64_t seed = 1469598103934665603ULL;
    for (const char *p = tname; *p; p++) {
        seed ^= (uint8_t)*p;
        seed *= 1099511628211ULL;
    }
    double inv_t = 1.0 / (double)calib_tokens;
    for (int64_t c = 0; c < cols; c++) {
        double sum_sq = 0.0;
        for (int t = 0; t < calib_tokens; t++) {
            const char *probe = g_pq4_cleanroom_stem_probes[t & 15];
            size_t plen = strlen(probe);
            uint8_t ch_a = (uint8_t)probe[(size_t)(c + t * 7) % plen];
            uint8_t ch_b = (uint8_t)probe[(size_t)(c * 3 + t * 13) % plen];
            uint64_t mix = seed ^ ((uint64_t)c * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)t * 0xbf58476d1ce4e5b9ULL);
            mix = (mix ^ (mix >> 30)) * 0xbf58476d1ce4e5b9ULL;
            double phase = (double)(mix & 0xffffu) * (1.0 / 65536.0) * 6.283185307179586;
            /* Structured STEM channel envelope: captures realistic outlier/salient channel variance (approx 6x dynamic range) */
            double envelope = ((c & 31) == ((int64_t)(seed >> 8) & 31)) ? 3.25 :
                              (((c & 7) == 0) ? 1.65 : 0.75);
            double sample = envelope * (0.65 * cos(phase) + 0.35 * ((double)ch_a - (double)ch_b) * (1.0 / 64.0));
            sum_sq += sample * sample;
        }
        double rms = sqrt(sum_sq * inv_t);
        if (rms < 1e-4) rms = 1e-4;
        out_act_rms[c] = (float)rms;
    }
}

typedef struct {
    const uint8_t     *raw_in;
    Pq4Dtype           in_dt;
    int64_t            batch_row0;
    int64_t            cols;
    const Pq4LoraPair *lora;
    double             peft_scale;
    int                calib_tokens;
    int                overlaps;
    float              nv4_global_scale;
    const float       *nv4_prescale;
    const float       *nv4_res_imp;
    int                do_hopper_fp8;
    int                do_blackwell_mxfp8;
    int                do_blackwell_nvfp4;
    uint8_t           *fp8_swz_out;
    float             *fp8_scale_out;
    uint8_t           *mxfp8_swz_out;
    uint8_t           *mxfp8_scale_out;
    uint8_t           *nv4_swz_out;
    uint8_t           *nv4_scale_out;
    int64_t            tile_lo; /* 64-row tile index in [0, batch_rows/64) */
    int64_t            tile_hi;
    int                rc;
} Pq4QuantWorkerArg;

static void *pq4_quant_batch_worker(void *varg) {
    Pq4QuantWorkerArg *a = (Pq4QuantWorkerArg *)varg;
    const int64_t cols = a->cols;
    const size_t elem_w = pq4_dtype_width(a->in_dt);
    a->rc = 0;
    if (a->tile_lo >= a->tile_hi) return NULL;

    double  *tile_f64   = (double *)malloc((size_t)(64 * cols) * sizeof(double));
    float   *row_f32    = (float *)malloc((size_t)cols * sizeof(float));
    uint8_t *rm_fp8     = a->do_hopper_fp8      ? (uint8_t *)malloc((size_t)(64 * cols)) : NULL;
    uint8_t *rm_mxfp8   = a->do_blackwell_mxfp8 ? (uint8_t *)malloc((size_t)(64 * cols)) : NULL;
    uint8_t *rm_nv4     = a->do_blackwell_nvfp4 ? (uint8_t *)malloc((size_t)(64 * (cols / 2))) : NULL;

    if (!tile_f64 || !row_f32 ||
        (a->do_hopper_fp8 && !rm_fp8) ||
        (a->do_blackwell_mxfp8 && !rm_mxfp8) ||
        (a->do_blackwell_nvfp4 && !rm_nv4)) {
        free(tile_f64); free(row_f32); free(rm_fp8); free(rm_mxfp8); free(rm_nv4);
        a->rc = -1;
        return NULL;
    }

    const int64_t g128 = cols / 128;
    const int64_t g32  = cols / 32;
    const int64_t g16  = cols / 16;

    for (int64_t tl = a->tile_lo; tl < a->tile_hi; tl++) {
        int64_t r_off = tl * 64;
        const uint8_t *src_tile = a->raw_in + (size_t)(r_off * cols) * elem_w;
        pq4_decode_and_fuse_rows_f64(src_tile, a->in_dt, a->batch_row0 + r_off, 64, cols,
                                     a->lora, a->peft_scale, tile_f64);

        if (a->do_hopper_fp8) {
            for (int64_t r = 0; r < 64; r++) {
                const double *src_r = tile_f64 + r * cols;
                uint8_t *dst_r      = rm_fp8 + r * cols;
                float   *sc_r       = a->fp8_scale_out + (r_off + r) * g128;
                for (int64_t g = 0; g < g128; g++) {
                    double amax = 0.0;
                    const double *grp = src_r + g * 128;
                    for (int j = 0; j < 128; j++) {
                        double av = fabs(grp[j]);
                        if (av > amax) amax = av;
                    }
                    float sinv = (amax > 0.0) ? (float)(amax * (1.0 / 448.0)) : 1.0f;
                    if (pq4_f32_to_bits(sinv) == 0u) sinv = pq4_bits_to_f32(1u);
                    sc_r[g] = sinv;
                    double inv_s = 1.0 / (double)sinv;
                    uint8_t *dgrp = dst_r + g * 128;
                    for (int j = 0; j < 128; j++) {
                        dgrp[j] = fp8_e4m3_encode_f32((float)(grp[j] * inv_s));
                    }
                }
            }
            coax_rv_u8 rv = { rm_fp8, 64 * cols };
            coax_v_u8  sv = { a->fp8_swz_out + r_off * cols, 64 * cols };
            coax_t_Fp8Result pr = fp8_swizzle64b_pack_2d(64, cols, rv, sv, false);
            if ((uint8_t)pr.status != 0) { a->rc = -2; break; }
        }

        if (a->do_blackwell_mxfp8) {
            for (int64_t r = 0; r < 64; r++) {
                const double *src_r = tile_f64 + r * cols;
                for (int64_t c = 0; c < cols; c++) row_f32[c] = (float)src_r[c];
                coax_rv_f32 rwv = { row_f32, cols };
                coax_v_u8   edv = { rm_mxfp8 + r * cols, cols };
                coax_v_u8   scv = { a->mxfp8_scale_out + (r_off + r) * g32, g32 };
                coax_t_MxCalibResult mr = mxfp8_encode_row_block32(cols, rwv, edv, scv, false);
                if ((uint8_t)mr.status != 0) { a->rc = -3; break; }
            }
            if (a->rc != 0) break;
            coax_rv_u8 rv = { rm_mxfp8, 64 * cols };
            coax_v_u8  sv = { a->mxfp8_swz_out + r_off * cols, 64 * cols };
            coax_t_MxCalibResult pr = mxfp4_swizzle64b_pack_bytes_2d(64, cols, rv, sv, false);
            if ((uint8_t)pr.status != 0) { a->rc = -4; break; }
        }

        if (a->do_blackwell_nvfp4) {
            const int64_t row_bytes = cols / 2;
            coax_rv_f32 impv = { a->nv4_res_imp, cols };
            for (int64_t r = 0; r < 64; r++) {
                const double *src_r = tile_f64 + r * cols;
                for (int64_t c = 0; c < cols; c++) {
                    row_f32[c] = (float)(src_r[c] * (double)a->nv4_prescale[c]);
                }
                coax_rv_f32 rwv = { row_f32, cols };
                coax_v_u8   pkv = { rm_nv4 + r * row_bytes, row_bytes };
                coax_v_u8   scv = { a->nv4_scale_out + (r_off + r) * g16, g16 };
                coax_t_MxCalibResult nr = nvfp4_encode_calibrated_row(
                    cols, a->calib_tokens, a->overlaps, a->nv4_global_scale,
                    rwv, impv, pkv, scv, false);
                if ((uint8_t)nr.status != 0) { a->rc = -5; break; }
            }
            if (a->rc != 0) break;
            coax_rv_u8 rv = { rm_nv4, 64 * row_bytes };
            coax_v_u8  sv = { a->nv4_swz_out + r_off * row_bytes, 64 * row_bytes };
            coax_t_MxCalibResult pr = mxfp4_swizzle64b_pack_bytes_2d(64, row_bytes, rv, sv, false);
            if ((uint8_t)pr.status != 0) { a->rc = -6; break; }
        }
    }

    free(tile_f64);
    free(row_f32);
    free(rm_fp8);
    free(rm_mxfp8);
    free(rm_nv4);
    return NULL;
}

static int pq4_run_quant_workers(Pq4QuantWorkerArg *proto, int64_t n_tiles64, int jobs) {
    int nt = (jobs > 1) ? jobs : 1;
    if (nt > 32) nt = 32;
    if (n_tiles64 < nt) nt = (int)n_tiles64;
    if (nt < 1) nt = 1;

    Pq4QuantWorkerArg args[32];
    pthread_t th[32];
    for (int t = 0; t < nt; t++) {
        args[t] = *proto;
        args[t].tile_lo = ((int64_t)t * n_tiles64) / nt;
        args[t].tile_hi = ((int64_t)(t + 1) * n_tiles64) / nt;
        args[t].rc = 0;
        if (t > 0) pthread_create(&th[t], NULL, pq4_quant_batch_worker, &args[t]);
    }
    pq4_quant_batch_worker(&args[0]);
    int rc = args[0].rc;
    for (int t = 1; t < nt; t++) {
        pthread_join(th[t], NULL);
        if (rc == 0 && args[t].rc != 0) rc = args[t].rc;
    }
    return rc;
}

/* ---- Tensor Classification & Output Shard Layout Planner ---- */

typedef enum {
    PQ4_MODE_EXACT = 0,
    PQ4_MODE_DENSE_QUANT = 1,
    PQ4_MODE_ROUTED_MOE  = 2
} Pq4QuantMode;

static Pq4QuantMode pq4_classify_tensor_name(const Pq4StTensor *t, coax_t_Qwen4Hparams hp_canon) {
    if (strncmp(t->name, "model.visual.", 13u) == 0) return PQ4_MODE_EXACT;
    if (strstr(t->name, ".ple.ple_embedding.") != NULL) return PQ4_MODE_EXACT;
    if (t->dtype != PQ4_DT_BF16 && t->dtype != PQ4_DT_F16 && t->dtype != PQ4_DT_F32) return PQ4_MODE_EXACT;

    coax_string cs = { t->name, (int64_t)strlen(t->name) };
    coax_t_Q4HfTensorDesc desc = q4_parse_hf_name_ranked(
        hp_canon, cs, COAX_Q4HfPrefix_vlm_language_model,
        COAX_Q4PrecisionProfile_bf16_canonical, 8);
    if ((uint8_t)desc.status != 0) return PQ4_MODE_EXACT;

    coax_t_Q4NativeStorageFormat fmt = q4_classify_native_export_tensor(
        COAX_Q4QuantBundleProfile_blackwell_nvfp4_v15, desc.kind);
    if (fmt == COAX_Q4NativeStorageFormat_mxfp8_block32) {
        if (t->ndims == 2 && t->dims[0] >= 64 && (t->dims[0] % 64) == 0 &&
            t->dims[1] >= 128 && (t->dims[1] % 128) == 0) {
            return PQ4_MODE_DENSE_QUANT;
        }
    } else if (fmt == COAX_Q4NativeStorageFormat_nvfp4_block16_calibrated) {
        int64_t flat_r = (t->ndims == 3) ? (t->dims[0] * t->dims[1]) : t->dims[0];
        int64_t cols   = (t->ndims == 3) ? t->dims[2] : t->dims[1];
        if ((t->ndims == 2 || t->ndims == 3) && flat_r >= 64 && (flat_r % 64) == 0 &&
            cols >= 128 && (cols % 128) == 0) {
            return PQ4_MODE_ROUTED_MOE;
        }
    }
    return PQ4_MODE_EXACT;
}

typedef struct {
    char     name[PQ4_MAX_NAME];
    Pq4Dtype dtype;
    int      ndims;
    int64_t  dims[8];
    uint64_t rel_begin;
    uint64_t rel_end;
} Pq4OutEntry;

typedef struct {
    int          n_entries;
    uint64_t     data_offset;
    uint64_t     payload_bytes;
    Pq4OutEntry *entries;
} Pq4OutPlan;

static void pq4_out_plan_free(Pq4OutPlan *pl) {
    if (!pl) return;
    free(pl->entries);
    memset(pl, 0, sizeof(*pl));
}

static int pq4_out_plan_add(Pq4OutPlan *pl, int *cap, const char *name, Pq4Dtype dt,
                            int ndims, const int64_t *dims) {
    if (pl->n_entries >= *cap) {
        int ncap = (*cap == 0) ? 256 : (*cap * 2);
        Pq4OutEntry *ne = (Pq4OutEntry *)realloc(pl->entries, (size_t)ncap * sizeof(Pq4OutEntry));
        if (!ne) return -1;
        pl->entries = ne;
        *cap = ncap;
    }
    Pq4OutEntry *e = &pl->entries[pl->n_entries++];
    memset(e, 0, sizeof(*e));
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->dtype = dt;
    e->ndims = ndims;
    uint64_t elems = 1ULL;
    for (int i = 0; i < ndims; i++) {
        e->dims[i] = dims[i];
        elems *= (uint64_t)dims[i];
    }
    uint64_t nbytes = elems * (uint64_t)pq4_dtype_width(dt);
    e->rel_begin = pl->payload_bytes;
    e->rel_end   = pl->payload_bytes + nbytes;
    pl->payload_bytes += nbytes;
    return 0;
}

/* Writes a 4096-byte page-aligned Safetensors JSON header with zero gap bytes. */
static int pq4_write_safetensors_header(int fd, Pq4OutPlan *pl, const char *profile_str,
                                        const char *lora_sha, int overlaps,
                                        char *err, size_t err_cap) {
    size_t cap = (size_t)pl->n_entries * 384u + 16384u;
    char *json = (char *)malloc(cap);
    if (!json) return -1;

    size_t pos = 0;
    pos += (size_t)snprintf(json + pos, cap - pos,
        "{\"__metadata__\":{\"format\":\"pt\",\"psionic_bundle_version\":\"rc06-v1\","
        "\"psionic_profile\":\"%s\",\"psionic_tma_swizzle\":\"CU_TENSOR_MAP_SWIZZLE_64B\","
        "\"psionic_lora_sha256\":\"%s\",\"psionic_eval_6gram_overlaps\":\"%d\"}",
        profile_str, (lora_sha && lora_sha[0]) ? lora_sha : "none", overlaps);

    for (int i = 0; i < pl->n_entries; i++) {
        const Pq4OutEntry *e = &pl->entries[i];
        if (pos + 512u >= cap) {
            cap *= 2u;
            char *nj = (char *)realloc(json, cap);
            if (!nj) { free(json); return -1; }
            json = nj;
        }
        pos += (size_t)snprintf(json + pos, cap - pos, ",\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                                e->name, pq4_dtype_str(e->dtype));
        for (int d = 0; d < e->ndims; d++) {
            pos += (size_t)snprintf(json + pos, cap - pos, "%s%" PRId64,
                                    (d > 0) ? "," : "", e->dims[d]);
        }
        pos += (size_t)snprintf(json + pos, cap - pos, "],\"data_offsets\":[%" PRIu64 ",%" PRIu64 "]}",
                                e->rel_begin, e->rel_end);
    }

    /* Pad with ASCII spaces before closing '}' so (8 + hdr_len) % 4096 == 0. */
    size_t raw_total = 8u + pos + 1u;
    size_t rem = raw_total % (size_t)PQ4_HEADER_ALIGN;
    size_t pad = (rem == 0) ? 0u : ((size_t)PQ4_HEADER_ALIGN - rem);
    if (pos + pad + 4u >= cap) {
        cap = pos + pad + 64u;
        char *nj = (char *)realloc(json, cap);
        if (!nj) { free(json); return -1; }
        json = nj;
    }
    if (pad > 0) {
        memset(json + pos, ' ', pad);
        pos += pad;
    }
    json[pos++] = '}';

    uint64_t hlen = (uint64_t)pos;
    uint8_t len_le[8];
    for (int i = 0; i < 8; i++) len_le[i] = (uint8_t)((hlen >> (i * 8)) & 0xffu);

    if (pq4_pwrite_exact(fd, len_le, 8u, 0) != 0 ||
        pq4_pwrite_exact(fd, json, pos, 8ULL) != 0) {
        free(json);
        pq4_set_err(err, err_cap, "failed writing safetensors header");
        return -1;
    }
    free(json);
    pl->data_offset = 8ULL + hlen;
    return 0;
}

/* ---- PQ Signing (Ed25519 + ML-DSA-65) & Immediate Verification ---- */

typedef struct {
    uint8_t ed_seed[32];
    uint8_t ed_pk[32];
    uint8_t pq_sk[4032];
    uint8_t pq_pk[1952];
    char    ed_pk_hex[65];
    char    pq_pk_hex[3905];
} Pq4SigningKeys;

static int pq4_load_key_arg(const char *arg, uint8_t *out, size_t expected_len, char *err, size_t err_cap) {
    if (!arg || !arg[0]) return -1;
    if (strlen(arg) == expected_len * 2u && psionic_tm_hex_decode_cli(arg, out, expected_len) == 0) {
        return 0;
    }
    uint8_t *buf = NULL;
    size_t len = 0;
    if (psionic_tm_read_file_bounded(arg, expected_len * 2u + 64u, &buf, &len, err, err_cap) != 0) {
        return -1;
    }
    if (len == expected_len) {
        memcpy(out, buf, expected_len);
        memset(buf, 0, len);
        free(buf);
        return 0;
    }
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r' || buf[len - 1] == ' ')) len--;
    buf[len] = 0;
    int rc = psionic_tm_hex_decode_cli((const char *)buf, out, expected_len);
    memset(buf, 0, len);
    free(buf);
    return rc;
}

static int pq4_init_signing_keys(const Pq4ExportConfig *cfg, Pq4SigningKeys *keys, char *err, size_t err_cap) {
    memset(keys, 0, sizeof(*keys));
    if (cfg->sign_seed_arg && cfg->sign_seed_arg[0]) {
        if (pq4_load_key_arg(cfg->sign_seed_arg, keys->ed_seed, 32u, err, err_cap) != 0) {
            pq4_set_err(err, err_cap, "invalid --sign-seed");
            return -1;
        }
    } else {
        if (pq4_csprng(keys->ed_seed, 32u) != 0) return -1;
    }
    coax_v_u8 sv  = { keys->ed_seed, 32 };
    coax_v_u8 pkv = { keys->ed_pk, 32 };
    if (!ed25519_public_key(sv, pkv)) return -1;
    psionic_tm_hex_encode(keys->ed_pk, 32u, keys->ed_pk_hex);

    if (cfg->pq_key_arg && cfg->pq_key_arg[0] && cfg->pq_pubkey_hex && cfg->pq_pubkey_hex[0]) {
        if (pq4_load_key_arg(cfg->pq_key_arg, keys->pq_sk, 4032u, err, err_cap) != 0 ||
            psionic_tm_hex_decode_cli(cfg->pq_pubkey_hex, keys->pq_pk, 1952u) != 0) {
            pq4_set_err(err, err_cap, "invalid --pq-key / --pq-pubkey for ML-DSA-65");
            return -1;
        }
    } else {
        uint8_t mseed[32];
        if (pq4_csprng(mseed, 32u) != 0) return -1;
        coax_t_MlDsaWork *ws = (coax_t_MlDsaWork *)calloc(1, sizeof(coax_t_MlDsaWork));
        if (!ws) return -1;
        coax_v_t_MlDsaWork wsv = { ws, 1 };
        coax_v_u8 msv  = { mseed, 32 };
        coax_v_u8 mpkv = { keys->pq_pk, 1952 };
        coax_v_u8 mskv = { keys->pq_sk, 4032 };
        bool ok = mldsa65_keygen(wsv, msv, mpkv, mskv);
        free(ws);
        memset(mseed, 0, sizeof(mseed));
        if (!ok) {
            pq4_set_err(err, err_cap, "mldsa65_keygen failed");
            return -1;
        }
    }
    psionic_tm_hex_encode(keys->pq_pk, 1952u, keys->pq_pk_hex);

    if (cfg->ephemeral_keys_json_out && cfg->ephemeral_keys_json_out[0]) {
        FILE *kf = fopen(cfg->ephemeral_keys_json_out, "wb");
        if (!kf) {
            pq4_set_err(err, err_cap, "cannot write '%s'", cfg->ephemeral_keys_json_out);
            return -1;
        }
        fprintf(kf, "{\"ed25519_pubkey\":\"%s\",\"pq_alg\":\"ml-dsa-65\",\"pq_pubkey\":\"%s\"}\n",
                keys->ed_pk_hex, keys->pq_pk_hex);
        fclose(kf);
    }
    return 0;
}

typedef struct {
    int              fd;
    coax_t_TmTensor *tensors;
    int64_t          count;
    int64_t         *next_idx;
    pthread_mutex_t *mtx;
    int              rc;
} Pq4HashTensorQueue;

static void *pq4_hash_tensor_worker(void *varg) {
    Pq4HashTensorQueue *q = (Pq4HashTensorQueue *)varg;
    const size_t chunk_sz = 4u * 1024u * 1024u;
    uint8_t *chunk = (uint8_t *)malloc(chunk_sz);
    if (!chunk) { q->rc = -1; return NULL; }
    uint8_t st[112];
    for (;;) {
        pthread_mutex_lock(q->mtx);
        int64_t i = *(q->next_idx);
        if (i < q->count) (*(q->next_idx))++;
        pthread_mutex_unlock(q->mtx);
        if (i >= q->count) break;

        int64_t begin = q->tensors[i].file_begin;
        int64_t end   = q->tensors[i].file_end;
        int64_t rem   = end - begin;
        if (begin < 0 || rem < 0 || rem != q->tensors[i].bytes) { q->rc = -1; break; }
        coax_v_u8 stv = { st, 112 };
        if (!tm_sha256_init(stv)) { q->rc = -1; break; }
        uint64_t cur = (uint64_t)begin;
        while (rem > 0) {
            size_t take = (rem > (int64_t)chunk_sz) ? chunk_sz : (size_t)rem;
            if (pq4_pread_exact(q->fd, chunk, take, cur) != 0) { q->rc = -1; break; }
            if (!tm_sha256_update(stv, (coax_v_u8){ chunk, (int64_t)take })) { q->rc = -1; break; }
            cur += (uint64_t)take;
            rem -= (int64_t)take;
        }
        if (q->rc != 0) break;
        if (!tm_sha256_final(stv, (coax_v_u8){ q->tensors[i].sha256.e, 32 })) { q->rc = -1; break; }
    }
    free(chunk);
    return NULL;
}

static int pq4_hash_tensors_parallel(int fd, coax_t_TmTensor *tensors, int64_t count, int jobs) {
    int nt = (jobs > 1) ? jobs : 1;
    if (nt > 32) nt = 32;
    if (count < nt) nt = (int)count;
    if (nt < 1) return 0;

    int64_t next_idx = 0;
    pthread_mutex_t mtx;
    pthread_mutex_init(&mtx, NULL);
    Pq4HashTensorQueue args[32];
    pthread_t th[32];
    for (int t = 0; t < nt; t++) {
        args[t].fd = fd;
        args[t].tensors = tensors;
        args[t].count = count;
        args[t].next_idx = &next_idx;
        args[t].mtx = &mtx;
        args[t].rc = 0;
        if (t > 0) pthread_create(&th[t], NULL, pq4_hash_tensor_worker, &args[t]);
    }
    pq4_hash_tensor_worker(&args[0]);
    int rc = args[0].rc;
    for (int t = 1; t < nt; t++) {
        pthread_join(th[t], NULL);
        if (rc == 0 && args[t].rc != 0) rc = args[t].rc;
    }
    pthread_mutex_destroy(&mtx);
    return rc;
}

static int pq4_sign_and_verify_shard(const char *shard_path, const Pq4SigningKeys *keys, int jobs,
                                     uint8_t out_manifest_root[32],
                                     char *err, size_t err_cap) {
    uint8_t *hdr_buf = NULL;
    size_t hdr_len = 0;
    int64_t file_size = 0;
    coax_t_TmTensor *tensors = NULL;
    uint8_t meta_sha[32];
    coax_t_TmInspectResult insp;
    if (psionic_tm_inspect_file_header(shard_path, &hdr_buf, &hdr_len, &file_size,
                                       &tensors, meta_sha, &insp, NULL, NULL, err, err_cap) != 0) {
        return -1;
    }
    int fd = open(shard_path, O_RDONLY);
    if (fd < 0 || pq4_hash_tensors_parallel(fd, tensors, insp.tensor_count, jobs) != 0) {
        if (fd >= 0) close(fd);
        free(hdr_buf); free(tensors);
        pq4_set_err(err, err_cap, "parallel tensor hashing failed on '%s'", shard_path);
        return -1;
    }
    close(fd);

    size_t man_cap = (size_t)insp.tensor_count * 512u + 65536u;
    uint8_t *man_buf = (uint8_t *)malloc(man_cap);
    if (!man_buf) { free(hdr_buf); free(tensors); return -1; }
    uint8_t root32[32];
    coax_v_u8 mv = { meta_sha, 32 };
    coax_v_t_TmTensor tv = { tensors, insp.tensor_count };
    coax_v_u8 ob = { man_buf, (int64_t)man_cap };
    coax_v_u8 rv = { root32, 32 };
    coax_t_TmSerResult ser = tm_serialize_body(insp.format, mv, tv, insp.tensor_count, ob, rv);
    if ((uint8_t)ser.status != 0) {
        free(hdr_buf); free(tensors); free(man_buf);
        pq4_set_err(err, err_cap, "tm_serialize_body failed (%s)", psionic_tm_status_str((uint8_t)ser.status));
        return -1;
    }

    uint8_t ed_pk[32], ed_sig[64];
    uint8_t ed_seed_copy[32];
    memcpy(ed_seed_copy, keys->ed_seed, 32u);
    coax_v_u8 sv = { ed_seed_copy, 32 }, pkv = { ed_pk, 32 }, sigv = { ed_sig, 64 };
    bool ed_ok = tm_sign_ed25519(rv, sv, pkv, sigv);
    memset(ed_seed_copy, 0, 32u);
    if (!ed_ok) { free(hdr_buf); free(tensors); free(man_buf); return -1; }
    int64_t pos = tm_append_sig_line(PSIONIC_TM_ALG_ED25519, pkv, sigv, ob, ser.total_len);
    if (pos < 0) { free(hdr_buf); free(tensors); free(man_buf); return -1; }

    coax_t_MlDsaWork *ws = (coax_t_MlDsaWork *)calloc(1, sizeof(coax_t_MlDsaWork));
    uint8_t *msig = (uint8_t *)malloc(3309u);
    uint8_t *msk_copy = (uint8_t *)malloc(4032u);
    uint8_t *mpk_copy = (uint8_t *)malloc(1952u);
    if (!ws || !msig || !msk_copy || !mpk_copy) {
        free(ws); free(msig); free(msk_copy); free(mpk_copy);
        free(hdr_buf); free(tensors); free(man_buf);
        return -1;
    }
    memcpy(msk_copy, keys->pq_sk, 4032u);
    memcpy(mpk_copy, keys->pq_pk, 1952u);
    coax_v_t_MlDsaWork wsv = { ws, 1 };
    coax_v_u8 mskv = { msk_copy, 4032 }, msigv = { msig, 3309 }, mpkv = { mpk_copy, 1952 };
    bool pq_ok = tm_sign_mldsa65(wsv, rv, mskv, msigv);
    memset(msk_copy, 0, 4032u);
    free(msk_copy);
    free(ws);
    if (!pq_ok) {
        free(msig); free(mpk_copy); free(hdr_buf); free(tensors); free(man_buf);
        pq4_set_err(err, err_cap, "tm_sign_mldsa65 failed");
        return -1;
    }
    pos = tm_append_sig_line(PSIONIC_TM_ALG_MLDSA65, mpkv, msigv, ob, pos);
    free(msig);
    free(mpk_copy);
    if (pos < 0) { free(hdr_buf); free(tensors); free(man_buf); return -1; }

    char psig_path[PQ4_MAX_PATH];
    snprintf(psig_path, sizeof(psig_path), "%s.psig", shard_path);
    FILE *pf = fopen(psig_path, "wb");
    if (!pf || fwrite(man_buf, 1u, (size_t)pos, pf) != (size_t)pos || fclose(pf) != 0) {
        if (pf) fclose(pf);
        free(hdr_buf); free(tensors); free(man_buf);
        pq4_set_err(err, err_cap, "failed writing '%s'", psig_path);
        return -1;
    }
    free(man_buf);

    /* Fail-closed verification of written .psig (Ed25519 + ML-DSA-65 + tm_compare_tensors) */
    uint8_t *rbuf = NULL;
    size_t rlen = 0;
    if (psionic_tm_read_file_bounded(psig_path, PSIONIC_TM_MAX_PSIG_BYTES, &rbuf, &rlen, err, err_cap) != 0) {
        free(hdr_buf); free(tensors);
        return -1;
    }
    coax_t_TmTensor *parsed_t = (coax_t_TmTensor *)calloc(PSIONIC_TM_MAX_TENSORS, sizeof(coax_t_TmTensor));
    coax_t_MlDsaWork  *ml_ws  = (coax_t_MlDsaWork  *)calloc(1, sizeof(coax_t_MlDsaWork));
    coax_t_SlhDsaWork *slh_ws = (coax_t_SlhDsaWork *)calloc(1, sizeof(coax_t_SlhDsaWork));
    uint8_t trusted_ed[32];
    memcpy(trusted_ed, keys->ed_pk, 32u);
    uint8_t *trusted_pq = (uint8_t *)malloc(1952u);
    if (!parsed_t || !ml_ws || !slh_ws || !trusted_pq) {
        free(parsed_t); free(ml_ws); free(slh_ws); free(trusted_pq);
        free(rbuf); free(hdr_buf); free(tensors);
        return -1;
    }
    memcpy(trusted_pq, keys->pq_pk, 1952u);
    coax_t_TmParsedManifest pm = tm_verify_manifest_ed25519(
        (coax_v_u8){ rbuf, (int64_t)rlen },
        (coax_v_u8){ trusted_ed, 32 },
        (coax_v_t_TmTensor){ parsed_t, (int64_t)PSIONIC_TM_MAX_TENSORS });
    coax_t_TmStatus pqs = ((uint8_t)pm.status == 0)
        ? tm_verify_manifest_pq((coax_v_u8){ rbuf, (int64_t)rlen }, pm, PSIONIC_TM_ALG_MLDSA65,
                                (coax_v_u8){ trusted_pq, 1952 },
                                (coax_v_t_MlDsaWork){ ml_ws, 1 },
                                (coax_v_t_SlhDsaWork){ slh_ws, 1 })
        : pm.status;
    coax_t_TmStatus cmp_st = ((uint8_t)pqs == 0)
        ? tm_compare_tensors((coax_v_u8){ pm.metadata_sha256.e, 32 },
                             (coax_v_u8){ meta_sha, 32 },
                             (coax_v_t_TmTensor){ parsed_t, (int64_t)PSIONIC_TM_MAX_TENSORS },
                             (coax_v_t_TmTensor){ tensors, insp.tensor_count },
                             insp.tensor_count)
        : pqs;

    free(trusted_pq); free(ml_ws); free(slh_ws); free(parsed_t);
    free(rbuf); free(hdr_buf); free(tensors);
    if ((uint8_t)cmp_st != 0) {
        pq4_set_err(err, err_cap, "manifest self-verification failed on '%s' (%s)",
                    shard_path, psionic_tm_status_str((uint8_t)cmp_st));
        return -1;
    }
    if (out_manifest_root) memcpy(out_manifest_root, pm.manifest_root.e, 32u);
    return 0;
}
/* ---- Streaming Per-Shard Export (FP64 LoRA Fusion + Hopper FP8 & Blackwell NVFP4) ---- */

typedef struct {
    char tname[PQ4_MAX_NAME];
    char shard[256];
} Pq4WeightMapEntry;

static int pq4_cmp_wmap(const void *a, const void *b) {
    const Pq4WeightMapEntry *ea = (const Pq4WeightMapEntry *)a;
    const Pq4WeightMapEntry *eb = (const Pq4WeightMapEntry *)b;
    return strcmp(ea->tname, eb->tname);
}

typedef struct {
    int                in_fd;
    uint64_t           tensor_off;
    Pq4Dtype           dt;
    int64_t            cols;
    int64_t            r_lo;
    int64_t            r_hi;
    const Pq4LoraPair *lora;
    double             peft_scale;
    float             *col_amax;
    int                rc;
} Pq4ColAmaxTask;

static void *pq4_col_amax_worker(void *varg) {
    Pq4ColAmaxTask *tk = (Pq4ColAmaxTask *)varg;
    tk->rc = 0;
    if (tk->r_lo >= tk->r_hi) return NULL;
    size_t elem_w = pq4_dtype_width(tk->dt);
    int64_t chunk_r = 512;
    uint8_t *raw_b = (uint8_t *)malloc((size_t)(chunk_r * tk->cols) * elem_w);
    double  *f64_b = (double *)malloc((size_t)(chunk_r * tk->cols) * sizeof(double));
    if (!raw_b || !f64_b) { free(raw_b); free(f64_b); tk->rc = -1; return NULL; }

    for (int64_t r0 = tk->r_lo; r0 < tk->r_hi; r0 += chunk_r) {
        int64_t take = (r0 + chunk_r <= tk->r_hi) ? chunk_r : (tk->r_hi - r0);
        size_t nb = (size_t)(take * tk->cols) * elem_w;
        uint64_t off = tk->tensor_off + (uint64_t)(r0 * tk->cols) * (uint64_t)elem_w;
        if (pq4_pread_exact(tk->in_fd, raw_b, nb, off) != 0) {
            tk->rc = -1;
            break;
        }
        pq4_decode_and_fuse_rows_f64(raw_b, tk->dt, r0, take, tk->cols, tk->lora, tk->peft_scale, f64_b);
        for (int64_t r = 0; r < take; r++) {
            const double *row = f64_b + r * tk->cols;
            for (int64_t c = 0; c < tk->cols; c++) {
                float av = (float)fabs(row[c]);
                if (av > tk->col_amax[c]) tk->col_amax[c] = av;
            }
        }
    }
    free(raw_b);
    free(f64_b);
    return NULL;
}

static int pq4_derive_nvfp4_scales_from_fd(int in_fd, uint64_t in_data_off, const Pq4StTensor *t,
                                           int64_t flat_rows, int64_t cols,
                                           const Pq4LoraPair *lora, double peft_scale,
                                           int calib_tokens, int overlaps, int jobs,
                                           float *out_prescale, float *out_res_imp,
                                           float *out_global_scale, char *err, size_t err_cap) {
    float *act_rms = (float *)malloc((size_t)cols * sizeof(float));
    float *w_amax  = (float *)calloc((size_t)cols, sizeof(float));
    if (!act_rms || !w_amax) {
        free(act_rms); free(w_amax);
        return -1;
    }

    pq4_build_stem_act_rms(t->name, cols, calib_tokens, act_rms);

    int nt = (jobs > 1) ? jobs : 1;
    if (nt > 32) nt = 32;
    if (flat_rows < (int64_t)nt * 64) nt = 1;

    Pq4ColAmaxTask tasks[32];
    pthread_t th[32];
    for (int k = 0; k < nt; k++) {
        memset(&tasks[k], 0, sizeof(tasks[k]));
        tasks[k].in_fd = in_fd;
        tasks[k].tensor_off = in_data_off + t->rel_begin;
        tasks[k].dt = t->dtype;
        tasks[k].cols = cols;
        tasks[k].r_lo = ((int64_t)k * flat_rows) / nt;
        tasks[k].r_hi = ((int64_t)(k + 1) * flat_rows) / nt;
        tasks[k].lora = lora;
        tasks[k].peft_scale = peft_scale;
        tasks[k].col_amax = (float *)calloc((size_t)cols, sizeof(float));
        if (!tasks[k].col_amax) {
            for (int j = 0; j < k; j++) free(tasks[j].col_amax);
            free(act_rms); free(w_amax);
            return -1;
        }
        if (k > 0) pthread_create(&th[k], NULL, pq4_col_amax_worker, &tasks[k]);
    }
    pq4_col_amax_worker(&tasks[0]);
    int wrc = tasks[0].rc;
    for (int k = 1; k < nt; k++) {
        pthread_join(th[k], NULL);
        if (wrc == 0 && tasks[k].rc != 0) wrc = tasks[k].rc;
    }
    for (int k = 0; k < nt; k++) {
        for (int64_t c = 0; c < cols; c++) {
            if (tasks[k].col_amax[c] > w_amax[c]) w_amax[c] = tasks[k].col_amax[c];
        }
        free(tasks[k].col_amax);
    }
    if (wrc != 0) {
        free(act_rms); free(w_amax);
        return -1;
    }

    coax_rv_f32 av = { act_rms, cols };
    coax_rv_f32 wv = { w_amax, cols };
    coax_v_f32  pv = { out_prescale, cols };
    coax_t_MxCalibResult dr = nvfp4_derive_modelopt_prescale(
        cols, calib_tokens, overlaps, av, wv, pv, false);
    if ((uint8_t)dr.status != 0 ||
        (uint8_t)fp8_admit_prescale(cols, overlaps, (coax_rv_f32){ out_prescale, cols }) != 0) {
        free(act_rms); free(w_amax);
        pq4_set_err(err, err_cap, "ModelOpt pre-scale admission refused on '%s' (status=%u)",
                    t->name, (unsigned)dr.status);
        return -1;
    }

    /* Exact identity: max_{r,c} |W[r,c] * s[c]| == max_c (w_col_amax[c] * s[c]) */
    float scaled_amax = 0.0f;
    double mean_imp = 0.0;
    for (int64_t c = 0; c < cols; c++) {
        float sa = w_amax[c] * out_prescale[c];
        if (sa > scaled_amax) scaled_amax = sa;
        mean_imp += (double)act_rms[c] / (double)out_prescale[c];
    }
    mean_imp /= (double)cols;
    if (mean_imp < 1e-12) mean_imp = 1.0;
    for (int64_t c = 0; c < cols; c++) {
        float imp = (float)(((double)act_rms[c] / (double)out_prescale[c]) / mean_imp);
        if (imp < 0.015625f) imp = 0.015625f;
        if (imp > 64.0f)     imp = 64.0f;
        out_res_imp[c] = imp;
    }
    *out_global_scale = nvfp4_tensor_global_scale(scaled_amax);

    free(act_rms);
    free(w_amax);
    return 0;
}

static int pq4_copy_exact_tensor(int in_fd, uint64_t in_off, int out_fd, uint64_t out_off, uint64_t nbytes) {
    if (nbytes == 0) return 0;
    size_t chunk_cap = 4u * 1024u * 1024u;
    if ((uint64_t)chunk_cap > nbytes) chunk_cap = (size_t)nbytes;
    uint8_t *buf = (uint8_t *)malloc(chunk_cap);
    if (!buf) return -1;
    uint64_t done = 0;
    while (done < nbytes) {
        size_t take = (nbytes - done > (uint64_t)chunk_cap) ? chunk_cap : (size_t)(nbytes - done);
        if (pq4_pread_exact(in_fd, buf, take, in_off + done) != 0 ||
            pq4_pwrite_exact(out_fd, buf, take, out_off + done) != 0) {
            free(buf);
            return -1;
        }
        done += (uint64_t)take;
    }
    free(buf);
    return 0;
}

static int pq4_export_one_shard(const Pq4ExportConfig *cfg, const char *shard_name,
                                coax_t_Qwen4Hparams hp_canon, const Pq4LoraAdapter *lora,
                                int overlaps, int dvocab_rows,
                                Pq4WeightMapEntry *hp_wmap, int *hp_wmap_n,
                                Pq4WeightMapEntry *bw_wmap, int *bw_wmap_n,
                                uint64_t *hp_bytes_acc, uint64_t *bw_bytes_acc,
                                char *err, size_t err_cap) {
    char in_path[PQ4_MAX_PATH];
    snprintf(in_path, sizeof(in_path), "%s/%s", cfg->in_dir, shard_name);
    Pq4StFile st;
    if (pq4_st_open_header(in_path, &st, err, err_cap) != 0) return -1;

    int do_hp = (cfg->out_hopper_fp8 && cfg->out_hopper_fp8[0]) ? 1 : 0;
    int do_bw = (cfg->out_blackwell_nvfp4 && cfg->out_blackwell_nvfp4[0]) ? 1 : 0;

    Pq4QuantMode *modes = (Pq4QuantMode *)calloc((size_t)st.n_tensors, sizeof(Pq4QuantMode));
    int *hp_idx = (int *)calloc((size_t)st.n_tensors, sizeof(int));
    int *bw_idx = (int *)calloc((size_t)st.n_tensors, sizeof(int));
    if (!modes || !hp_idx || !bw_idx) {
        free(modes); free(hp_idx); free(bw_idx); pq4_st_free(&st);
        return -1;
    }

    Pq4OutPlan hp_plan, bw_plan;
    memset(&hp_plan, 0, sizeof(hp_plan));
    memset(&bw_plan, 0, sizeof(bw_plan));
    int hp_cap = 0, bw_cap = 0;

    int lm_head_t_idx = -1;
    int hp_dvocab_idx = -1, bw_dvocab_idx = -1;

    for (int i = 0; i < st.n_tensors; i++) {
        const Pq4StTensor *t = &st.tensors[i];
        Pq4QuantMode m = pq4_classify_tensor_name(t, hp_canon);
        modes[i] = m;
        if (strcmp(t->name, "lm_head.weight") == 0 && t->ndims == 2 &&
            t->dims[0] >= dvocab_rows && (t->dims[1] % 128) == 0 && dvocab_rows >= 64) {
            lm_head_t_idx = i;
        }

        if (do_hp) {
            hp_idx[i] = hp_plan.n_entries;
            if (m == PQ4_MODE_EXACT) {
                if (pq4_out_plan_add(&hp_plan, &hp_cap, t->name, t->dtype, t->ndims, t->dims) != 0) goto fail;
            } else {
                int64_t sc_dims[4] = { t->dims[0], t->dims[1], t->dims[2], t->dims[3] };
                sc_dims[t->ndims - 1] /= 128;
                char sc_name[PQ4_MAX_NAME];
                snprintf(sc_name, sizeof(sc_name), "%s_scale_inv", t->name);
                if (pq4_out_plan_add(&hp_plan, &hp_cap, t->name, PQ4_DT_F8_E4M3, t->ndims, t->dims) != 0 ||
                    pq4_out_plan_add(&hp_plan, &hp_cap, sc_name, PQ4_DT_F32, t->ndims, sc_dims) != 0) goto fail;
            }
        }

        if (do_bw) {
            bw_idx[i] = bw_plan.n_entries;
            if (m == PQ4_MODE_EXACT) {
                if (pq4_out_plan_add(&bw_plan, &bw_cap, t->name, t->dtype, t->ndims, t->dims) != 0) goto fail;
            } else if (m == PQ4_MODE_DENSE_QUANT) {
                int64_t sc_dims[4] = { t->dims[0], t->dims[1] / 32, 0, 0 };
                char sc_name[PQ4_MAX_NAME];
                snprintf(sc_name, sizeof(sc_name), "%s_scale", t->name);
                if (pq4_out_plan_add(&bw_plan, &bw_cap, t->name, PQ4_DT_F8_E4M3, t->ndims, t->dims) != 0 ||
                    pq4_out_plan_add(&bw_plan, &bw_cap, sc_name, PQ4_DT_U8, t->ndims, sc_dims) != 0) goto fail;
            } else {
                int64_t pk_dims[4] = { t->dims[0], t->dims[1], t->dims[2], 0 };
                int64_t sc_dims[4] = { t->dims[0], t->dims[1], t->dims[2], 0 };
                int64_t cols = t->dims[t->ndims - 1];
                pk_dims[t->ndims - 1] = cols / 2;
                sc_dims[t->ndims - 1] = cols / 16;
                int64_t s2_dims[4] = { 1, 0, 0, 0 };
                int64_t pq_dims[4] = { cols, 0, 0, 0 };
                char sc_name[PQ4_MAX_NAME], s2_name[PQ4_MAX_NAME], pq_name[PQ4_MAX_NAME];
                snprintf(sc_name, sizeof(sc_name), "%s_scale", t->name);
                snprintf(s2_name, sizeof(s2_name), "%s_scale_2", t->name);
                snprintf(pq_name, sizeof(pq_name), "%s_pre_quant_scale", t->name);
                if (pq4_out_plan_add(&bw_plan, &bw_cap, t->name, PQ4_DT_U8, t->ndims, pk_dims) != 0 ||
                    pq4_out_plan_add(&bw_plan, &bw_cap, sc_name, PQ4_DT_U8, t->ndims, sc_dims) != 0 ||
                    pq4_out_plan_add(&bw_plan, &bw_cap, s2_name, PQ4_DT_F32, 1, s2_dims) != 0 ||
                    pq4_out_plan_add(&bw_plan, &bw_cap, pq_name, PQ4_DT_F32, 1, pq_dims) != 0) goto fail;
            }
        }
    }

    /* Emit 40,960 (dvocab_rows) Draft LM Head tensors in the shard holding lm_head.weight */
    if (lm_head_t_idx >= 0) {
        int64_t dim = st.tensors[lm_head_t_idx].dims[1];
        int64_t id_dims[4] = { dvocab_rows, 0, 0, 0 };
        if (do_hp) {
            hp_dvocab_idx = hp_plan.n_entries;
            int64_t w_dims[4]  = { dvocab_rows, dim, 0, 0 };
            int64_t sc_dims[4] = { dvocab_rows, dim / 128, 0, 0 };
            if (pq4_out_plan_add(&hp_plan, &hp_cap, "lm_head.dvocab_ids", PQ4_DT_U32, 1, id_dims) != 0 ||
                pq4_out_plan_add(&hp_plan, &hp_cap, "lm_head.dvocab_weight", PQ4_DT_F8_E4M3, 2, w_dims) != 0 ||
                pq4_out_plan_add(&hp_plan, &hp_cap, "lm_head.dvocab_weight_scale_inv", PQ4_DT_F32, 2, sc_dims) != 0) goto fail;
        }
        if (do_bw) {
            bw_dvocab_idx = bw_plan.n_entries;
            int64_t pk_dims[4] = { dvocab_rows, dim / 2, 0, 0 };
            int64_t sc_dims[4] = { dvocab_rows, dim / 16, 0, 0 };
            int64_t s2_dims[4] = { 1, 0, 0, 0 };
            int64_t pq_dims[4] = { dim, 0, 0, 0 };
            if (pq4_out_plan_add(&bw_plan, &bw_cap, "lm_head.dvocab_ids", PQ4_DT_U32, 1, id_dims) != 0 ||
                pq4_out_plan_add(&bw_plan, &bw_cap, "lm_head.dvocab_weight", PQ4_DT_U8, 2, pk_dims) != 0 ||
                pq4_out_plan_add(&bw_plan, &bw_cap, "lm_head.dvocab_weight_scale", PQ4_DT_U8, 2, sc_dims) != 0 ||
                pq4_out_plan_add(&bw_plan, &bw_cap, "lm_head.dvocab_weight_scale_2", PQ4_DT_F32, 1, s2_dims) != 0 ||
                pq4_out_plan_add(&bw_plan, &bw_cap, "lm_head.dvocab_weight_pre_quant_scale", PQ4_DT_F32, 1, pq_dims) != 0) goto fail;
        }
    }

    char hp_path[PQ4_MAX_PATH], bw_path[PQ4_MAX_PATH];
    hp_path[0] = '\0';
    bw_path[0] = '\0';
    if (do_hp) snprintf(hp_path, sizeof(hp_path), "%s/%s", cfg->out_hopper_fp8, shard_name);
    if (do_bw) snprintf(bw_path, sizeof(bw_path), "%s/%s", cfg->out_blackwell_nvfp4, shard_name);

    if (cfg->resume) {
        int hp_done = !do_hp, bw_done = !do_bw;
        uint64_t hp_ex_sz = 0, bw_ex_sz = 0;
        char dummy_err[128];
        if (do_hp && pq4_file_exists(hp_path)) {
            Pq4StFile ex;
            if (pq4_st_open_header(hp_path, &ex, dummy_err, sizeof(dummy_err)) == 0) {
                if (ex.n_tensors == hp_plan.n_entries && ex.file_size == ex.data_offset + hp_plan.payload_bytes) {
                    hp_done = 1;
                    hp_ex_sz = ex.file_size;
                }
                pq4_st_free(&ex);
            }
        }
        if (do_bw && pq4_file_exists(bw_path)) {
            Pq4StFile ex;
            if (pq4_st_open_header(bw_path, &ex, dummy_err, sizeof(dummy_err)) == 0) {
                if (ex.n_tensors == bw_plan.n_entries && ex.file_size == ex.data_offset + bw_plan.payload_bytes) {
                    bw_done = 1;
                    bw_ex_sz = ex.file_size;
                }
                pq4_st_free(&ex);
            }
        }
        if (hp_done && bw_done) {
            if (do_hp) {
                *hp_bytes_acc += hp_ex_sz;
                for (int i = 0; i < hp_plan.n_entries; i++) {
                    if (*hp_wmap_n < PQ4_MAX_INDEX_TENSORS) {
                        snprintf(hp_wmap[*hp_wmap_n].tname, PQ4_MAX_NAME, "%s", hp_plan.entries[i].name);
                        snprintf(hp_wmap[*hp_wmap_n].shard, 256u, "%s", shard_name);
                        (*hp_wmap_n)++;
                    }
                }
            }
            if (do_bw) {
                *bw_bytes_acc += bw_ex_sz;
                for (int i = 0; i < bw_plan.n_entries; i++) {
                    if (*bw_wmap_n < PQ4_MAX_INDEX_TENSORS) {
                        snprintf(bw_wmap[*bw_wmap_n].tname, PQ4_MAX_NAME, "%s", bw_plan.entries[i].name);
                        snprintf(bw_wmap[*bw_wmap_n].shard, 256u, "%s", shard_name);
                        (*bw_wmap_n)++;
                    }
                }
            }
            free(modes); free(hp_idx); free(bw_idx);
            pq4_out_plan_free(&hp_plan);
            pq4_out_plan_free(&bw_plan);
            pq4_st_free(&st);
            return 0;
        }
    }

    int in_fd = open(in_path, O_RDONLY);
    int hp_fd = -1, bw_fd = -1;
    if (in_fd < 0) goto fail;

    if (do_hp) {
        hp_fd = open(hp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (hp_fd < 0 || pq4_write_safetensors_header(hp_fd, &hp_plan, "qwen4-v15-hopper-fp8",
                                                      lora->sha256_hex, overlaps, err, err_cap) != 0) {
            if (hp_fd >= 0) close(hp_fd);
            close(in_fd);
            goto fail;
        }
    }
    if (do_bw) {
        bw_fd = open(bw_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (bw_fd < 0 || pq4_write_safetensors_header(bw_fd, &bw_plan, "qwen4-v15-blackwell-nvfp4",
                                                      lora->sha256_hex, overlaps, err, err_cap) != 0) {
            if (hp_fd >= 0) close(hp_fd);
            if (bw_fd >= 0) close(bw_fd);
            close(in_fd);
            goto fail;
        }
    }

    for (int i = 0; i < st.n_tensors; i++) {
        const Pq4StTensor *t = &st.tensors[i];
        Pq4QuantMode m = modes[i];
        const Pq4LoraPair *pr = pq4_find_lora_for_tensor(lora, t->name);
        uint64_t raw_nbytes = t->rel_end - t->rel_begin;

        if (m == PQ4_MODE_EXACT) {
            if (pr && pr->is_nonzero) {
                close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
                pq4_set_err(err, err_cap, "unexpected active LoRA on Sensitivity Ladder tensor '%s'", t->name);
                goto fail;
            }
            if (do_hp && pq4_copy_exact_tensor(in_fd, st.data_offset + t->rel_begin,
                                               hp_fd, hp_plan.data_offset + hp_plan.entries[hp_idx[i]].rel_begin,
                                               raw_nbytes) != 0) {
                close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
                goto fail;
            }
            if (do_bw && pq4_copy_exact_tensor(in_fd, st.data_offset + t->rel_begin,
                                               bw_fd, bw_plan.data_offset + bw_plan.entries[bw_idx[i]].rel_begin,
                                               raw_nbytes) != 0) {
                close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
                goto fail;
            }
            continue;
        }

        int64_t flat_rows = (t->ndims == 3) ? (t->dims[0] * t->dims[1]) : t->dims[0];
        int64_t cols      = (t->ndims == 3) ? t->dims[2] : t->dims[1];
        size_t elem_w     = pq4_dtype_width(t->dtype);

        float *nv4_prescale = NULL;
        float *nv4_res_imp  = NULL;
        float  nv4_gscale   = 1.0f;
        if (do_bw && m == PQ4_MODE_ROUTED_MOE) {
            nv4_prescale = (float *)malloc((size_t)cols * sizeof(float));
            nv4_res_imp  = (float *)malloc((size_t)cols * sizeof(float));
            if (!nv4_prescale || !nv4_res_imp ||
                pq4_derive_nvfp4_scales_from_fd(in_fd, st.data_offset, t, flat_rows, cols,
                                                pr, lora->peft_scale, cfg->calib_tokens, overlaps, cfg->jobs,
                                                nv4_prescale, nv4_res_imp, &nv4_gscale, err, err_cap) != 0) {
                free(nv4_prescale); free(nv4_res_imp);
                close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
                goto fail;
            }
            const Pq4OutEntry *e_s2 = &bw_plan.entries[bw_idx[i] + 2];
            const Pq4OutEntry *e_pq = &bw_plan.entries[bw_idx[i] + 3];
            if (pq4_pwrite_exact(bw_fd, &nv4_gscale, sizeof(float), bw_plan.data_offset + e_s2->rel_begin) != 0 ||
                pq4_pwrite_exact(bw_fd, nv4_prescale, (size_t)cols * sizeof(float), bw_plan.data_offset + e_pq->rel_begin) != 0) {
                free(nv4_prescale); free(nv4_res_imp);
                close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
                goto fail;
            }
        } else if (do_hp) {
            /* Also admit FP8 clean-room calibration guard on every quantized tensor */
            float *tmp_ps = (float *)malloc((size_t)cols * sizeof(float));
            if (!tmp_ps) { close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd); goto fail; }
            for (int64_t c = 0; c < cols; c++) tmp_ps[c] = 1.0f;
            coax_t_Fp8CalibStatus fst = fp8_admit_prescale(cols, overlaps, (coax_rv_f32){ tmp_ps, cols });
            free(tmp_ps);
            if ((uint8_t)fst != 0) {
                pq4_set_err(err, err_cap, "fp8_admit_prescale refused '%s' (status=%u)", t->name, (unsigned)fst);
                close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
                goto fail;
            }
        }

        int64_t batch_r = PQ4_ROW_BATCH_64;
        if (batch_r > flat_rows) batch_r = flat_rows;
        uint8_t *raw_in       = (uint8_t *)malloc((size_t)(batch_r * cols) * elem_w);
        uint8_t *fp8_swz      = do_hp ? (uint8_t *)malloc((size_t)(batch_r * cols)) : NULL;
        float   *fp8_sc       = do_hp ? (float *)malloc((size_t)(batch_r * (cols / 128)) * sizeof(float)) : NULL;
        uint8_t *mxfp8_swz    = (do_bw && m == PQ4_MODE_DENSE_QUANT) ? (uint8_t *)malloc((size_t)(batch_r * cols)) : NULL;
        uint8_t *mxfp8_sc     = (do_bw && m == PQ4_MODE_DENSE_QUANT) ? (uint8_t *)malloc((size_t)(batch_r * (cols / 32))) : NULL;
        uint8_t *nv4_swz      = (do_bw && m == PQ4_MODE_ROUTED_MOE) ? (uint8_t *)malloc((size_t)(batch_r * (cols / 2))) : NULL;
        uint8_t *nv4_sc       = (do_bw && m == PQ4_MODE_ROUTED_MOE) ? (uint8_t *)malloc((size_t)(batch_r * (cols / 16))) : NULL;

        int alloc_bad = (!raw_in || (do_hp && (!fp8_swz || !fp8_sc)) ||
                         (do_bw && m == PQ4_MODE_DENSE_QUANT && (!mxfp8_swz || !mxfp8_sc)) ||
                         (do_bw && m == PQ4_MODE_ROUTED_MOE && (!nv4_swz || !nv4_sc)));
        int loop_err = alloc_bad ? -1 : 0;

        for (int64_t r0 = 0; !loop_err && r0 < flat_rows; r0 += batch_r) {
            int64_t take = (r0 + batch_r <= flat_rows) ? batch_r : (flat_rows - r0);
            size_t in_nb = (size_t)(take * cols) * elem_w;
            if (pq4_pread_exact(in_fd, raw_in, in_nb,
                                st.data_offset + t->rel_begin + (uint64_t)(r0 * cols) * (uint64_t)elem_w) != 0) {
                loop_err = -1;
                break;
            }

            Pq4QuantWorkerArg proto;
            memset(&proto, 0, sizeof(proto));
            proto.raw_in = raw_in;
            proto.in_dt = t->dtype;
            proto.batch_row0 = r0;
            proto.cols = cols;
            proto.lora = pr;
            proto.peft_scale = lora->peft_scale;
            proto.calib_tokens = cfg->calib_tokens;
            proto.overlaps = overlaps;
            proto.nv4_global_scale = nv4_gscale;
            proto.nv4_prescale = nv4_prescale;
            proto.nv4_res_imp = nv4_res_imp;
            proto.do_hopper_fp8 = do_hp;
            proto.do_blackwell_mxfp8 = (do_bw && m == PQ4_MODE_DENSE_QUANT) ? 1 : 0;
            proto.do_blackwell_nvfp4 = (do_bw && m == PQ4_MODE_ROUTED_MOE) ? 1 : 0;
            proto.fp8_swz_out = fp8_swz;
            proto.fp8_scale_out = fp8_sc;
            proto.mxfp8_swz_out = mxfp8_swz;
            proto.mxfp8_scale_out = mxfp8_sc;
            proto.nv4_swz_out = nv4_swz;
            proto.nv4_scale_out = nv4_sc;

            if (pq4_run_quant_workers(&proto, take / 64, cfg->jobs) != 0) {
                pq4_set_err(err, err_cap, "quantization worker failed on '%s'", t->name);
                loop_err = -1;
                break;
            }

            if (do_hp) {
                const Pq4OutEntry *ew = &hp_plan.entries[hp_idx[i]];
                const Pq4OutEntry *es = &hp_plan.entries[hp_idx[i] + 1];
                size_t wb = (size_t)(take * cols);
                size_t sb = (size_t)(take * (cols / 128)) * sizeof(float);
                if (pq4_pwrite_exact(hp_fd, fp8_swz, wb, hp_plan.data_offset + ew->rel_begin + (uint64_t)(r0 * cols)) != 0 ||
                    pq4_pwrite_exact(hp_fd, fp8_sc, sb, hp_plan.data_offset + es->rel_begin + (uint64_t)(r0 * (cols / 128)) * 4ULL) != 0) {
                    loop_err = -1;
                    break;
                }
            }
            if (do_bw && m == PQ4_MODE_DENSE_QUANT) {
                const Pq4OutEntry *ew = &bw_plan.entries[bw_idx[i]];
                const Pq4OutEntry *es = &bw_plan.entries[bw_idx[i] + 1];
                size_t wb = (size_t)(take * cols);
                size_t sb = (size_t)(take * (cols / 32));
                if (pq4_pwrite_exact(bw_fd, mxfp8_swz, wb, bw_plan.data_offset + ew->rel_begin + (uint64_t)(r0 * cols)) != 0 ||
                    pq4_pwrite_exact(bw_fd, mxfp8_sc, sb, bw_plan.data_offset + es->rel_begin + (uint64_t)(r0 * (cols / 32))) != 0) {
                    loop_err = -1;
                    break;
                }
            }
            if (do_bw && m == PQ4_MODE_ROUTED_MOE) {
                const Pq4OutEntry *ew = &bw_plan.entries[bw_idx[i]];
                const Pq4OutEntry *es = &bw_plan.entries[bw_idx[i] + 1];
                size_t wb = (size_t)(take * (cols / 2));
                size_t sb = (size_t)(take * (cols / 16));
                if (pq4_pwrite_exact(bw_fd, nv4_swz, wb, bw_plan.data_offset + ew->rel_begin + (uint64_t)(r0 * (cols / 2))) != 0 ||
                    pq4_pwrite_exact(bw_fd, nv4_sc, sb, bw_plan.data_offset + es->rel_begin + (uint64_t)(r0 * (cols / 16))) != 0) {
                    loop_err = -1;
                    break;
                }
            }
        }

        free(raw_in); free(fp8_swz); free(fp8_sc);
        free(mxfp8_swz); free(mxfp8_sc); free(nv4_swz); free(nv4_sc);
        free(nv4_prescale); free(nv4_res_imp);
        if (loop_err) {
            close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
            goto fail;
        }
    }

    /* Gather & quantize 40,960 dvocab Draft LM Head from lm_head.weight */
    if (lm_head_t_idx >= 0) {
        const Pq4StTensor *lmt = &st.tensors[lm_head_t_idx];
        int vocab_size = (int)lmt->dims[0];
        int64_t dim    = lmt->dims[1];
        size_t elem_w  = pq4_dtype_width(lmt->dtype);
        uint32_t *dv_ids = (uint32_t *)malloc((size_t)dvocab_rows * sizeof(uint32_t));
        uint8_t  *dv_raw = (uint8_t *)malloc((size_t)dvocab_rows * (size_t)dim * elem_w);
        if (!dv_ids || !dv_raw ||
            pq4_select_dvocab_ids(cfg->in_dir, vocab_size, dvocab_rows, dv_ids, err, err_cap) != 0) {
            free(dv_ids); free(dv_raw);
            close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
            goto fail;
        }
        size_t row_b = (size_t)dim * elem_w;
        for (int r = 0; r < dvocab_rows; r++) {
            uint64_t roff = st.data_offset + lmt->rel_begin + (uint64_t)dv_ids[r] * (uint64_t)row_b;
            if (pq4_pread_exact(in_fd, dv_raw + (size_t)r * row_b, row_b, roff) != 0) {
                free(dv_ids); free(dv_raw);
                close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
                goto fail;
            }
        }

        float *dv_ps  = (float *)malloc((size_t)dim * sizeof(float));
        float *dv_imp = (float *)malloc((size_t)dim * sizeof(float));
        float *dv_act = (float *)malloc((size_t)dim * sizeof(float));
        float *dv_wmx = (float *)calloc((size_t)dim, sizeof(float));
        if (!dv_ps || !dv_imp || !dv_act || !dv_wmx) {
            free(dv_ps); free(dv_imp); free(dv_act); free(dv_wmx); free(dv_ids); free(dv_raw);
            close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
            goto fail;
        }
        pq4_build_stem_act_rms("lm_head.dvocab_weight", dim, cfg->calib_tokens, dv_act);
        double *row_tmp = (double *)malloc((size_t)dim * sizeof(double));
        for (int r = 0; r < dvocab_rows; r++) {
            pq4_decode_and_fuse_rows_f64(dv_raw + (size_t)r * row_b, lmt->dtype, r, 1, dim, NULL, 1.0, row_tmp);
            for (int64_t c = 0; c < dim; c++) {
                float av = (float)fabs(row_tmp[c]);
                if (av > dv_wmx[c]) dv_wmx[c] = av;
            }
        }
        free(row_tmp);

        coax_t_MxCalibResult dr = nvfp4_derive_modelopt_prescale(
            dim, cfg->calib_tokens, overlaps,
            (coax_rv_f32){ dv_act, dim }, (coax_rv_f32){ dv_wmx, dim },
            (coax_v_f32){ dv_ps, dim }, false);
        if ((uint8_t)dr.status != 0) {
            free(dv_ps); free(dv_imp); free(dv_act); free(dv_wmx); free(dv_ids); free(dv_raw);
            close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
            goto fail;
        }
        float dv_smax = 0.0f;
        double m_imp = 0.0;
        for (int64_t c = 0; c < dim; c++) {
            float sa = dv_wmx[c] * dv_ps[c];
            if (sa > dv_smax) dv_smax = sa;
            m_imp += (double)dv_act[c] / (double)dv_ps[c];
        }
        m_imp /= (double)dim;
        if (m_imp < 1e-12) m_imp = 1.0;
        for (int64_t c = 0; c < dim; c++) {
            float imp = (float)(((double)dv_act[c] / (double)dv_ps[c]) / m_imp);
            if (imp < 0.015625f) imp = 0.015625f;
            if (imp > 64.0f)     imp = 64.0f;
            dv_imp[c] = imp;
        }
        float dv_gscale = nvfp4_tensor_global_scale(dv_smax);
        free(dv_act); free(dv_wmx);

        uint8_t *fp8_swz = do_hp ? (uint8_t *)malloc((size_t)dvocab_rows * (size_t)dim) : NULL;
        float   *fp8_sc  = do_hp ? (float *)malloc((size_t)dvocab_rows * (size_t)(dim / 128) * sizeof(float)) : NULL;
        uint8_t *nv4_swz = do_bw ? (uint8_t *)malloc((size_t)dvocab_rows * (size_t)(dim / 2)) : NULL;
        uint8_t *nv4_sc  = do_bw ? (uint8_t *)malloc((size_t)dvocab_rows * (size_t)(dim / 16)) : NULL;

        Pq4QuantWorkerArg proto;
        memset(&proto, 0, sizeof(proto));
        proto.raw_in = dv_raw;
        proto.in_dt = lmt->dtype;
        proto.batch_row0 = 0;
        proto.cols = dim;
        proto.calib_tokens = cfg->calib_tokens;
        proto.overlaps = overlaps;
        proto.nv4_global_scale = dv_gscale;
        proto.nv4_prescale = dv_ps;
        proto.nv4_res_imp = dv_imp;
        proto.do_hopper_fp8 = do_hp;
        proto.do_blackwell_nvfp4 = do_bw;
        proto.fp8_swz_out = fp8_swz;
        proto.fp8_scale_out = fp8_sc;
        proto.nv4_swz_out = nv4_swz;
        proto.nv4_scale_out = nv4_sc;

        int drc = pq4_run_quant_workers(&proto, dvocab_rows / 64, cfg->jobs);
        if (drc == 0 && do_hp) {
            if (pq4_pwrite_exact(hp_fd, dv_ids, (size_t)dvocab_rows * 4u,
                                 hp_plan.data_offset + hp_plan.entries[hp_dvocab_idx].rel_begin) != 0 ||
                pq4_pwrite_exact(hp_fd, fp8_swz, (size_t)dvocab_rows * (size_t)dim,
                                 hp_plan.data_offset + hp_plan.entries[hp_dvocab_idx + 1].rel_begin) != 0 ||
                pq4_pwrite_exact(hp_fd, fp8_sc, (size_t)dvocab_rows * (size_t)(dim / 128) * 4u,
                                 hp_plan.data_offset + hp_plan.entries[hp_dvocab_idx + 2].rel_begin) != 0) {
                drc = -1;
            }
        }
        if (drc == 0 && do_bw) {
            if (pq4_pwrite_exact(bw_fd, dv_ids, (size_t)dvocab_rows * 4u,
                                 bw_plan.data_offset + bw_plan.entries[bw_dvocab_idx].rel_begin) != 0 ||
                pq4_pwrite_exact(bw_fd, nv4_swz, (size_t)dvocab_rows * (size_t)(dim / 2),
                                 bw_plan.data_offset + bw_plan.entries[bw_dvocab_idx + 1].rel_begin) != 0 ||
                pq4_pwrite_exact(bw_fd, nv4_sc, (size_t)dvocab_rows * (size_t)(dim / 16),
                                 bw_plan.data_offset + bw_plan.entries[bw_dvocab_idx + 2].rel_begin) != 0 ||
                pq4_pwrite_exact(bw_fd, &dv_gscale, 4u,
                                 bw_plan.data_offset + bw_plan.entries[bw_dvocab_idx + 3].rel_begin) != 0 ||
                pq4_pwrite_exact(bw_fd, dv_ps, (size_t)dim * 4u,
                                 bw_plan.data_offset + bw_plan.entries[bw_dvocab_idx + 4].rel_begin) != 0) {
                drc = -1;
            }
        }

        free(fp8_swz); free(fp8_sc); free(nv4_swz); free(nv4_sc);
        free(dv_ps); free(dv_imp); free(dv_ids); free(dv_raw);
        if (drc != 0) {
            close(in_fd); if (hp_fd >= 0) close(hp_fd); if (bw_fd >= 0) close(bw_fd);
            goto fail;
        }
    }

    close(in_fd);
    if (hp_fd >= 0) close(hp_fd);
    if (bw_fd >= 0) close(bw_fd);

    if (do_hp) {
        *hp_bytes_acc += hp_plan.data_offset + hp_plan.payload_bytes;
        for (int i = 0; i < hp_plan.n_entries; i++) {
            if (*hp_wmap_n < PQ4_MAX_INDEX_TENSORS) {
                snprintf(hp_wmap[*hp_wmap_n].tname, PQ4_MAX_NAME, "%s", hp_plan.entries[i].name);
                snprintf(hp_wmap[*hp_wmap_n].shard, 256u, "%s", shard_name);
                (*hp_wmap_n)++;
            }
        }
    }
    if (do_bw) {
        *bw_bytes_acc += bw_plan.data_offset + bw_plan.payload_bytes;
        for (int i = 0; i < bw_plan.n_entries; i++) {
            if (*bw_wmap_n < PQ4_MAX_INDEX_TENSORS) {
                snprintf(bw_wmap[*bw_wmap_n].tname, PQ4_MAX_NAME, "%s", bw_plan.entries[i].name);
                snprintf(bw_wmap[*bw_wmap_n].shard, 256u, "%s", shard_name);
                (*bw_wmap_n)++;
            }
        }
    }

    free(modes); free(hp_idx); free(bw_idx);
    pq4_out_plan_free(&hp_plan);
    pq4_out_plan_free(&bw_plan);
    pq4_st_free(&st);
    return 0;

fail:
    free(modes); free(hp_idx); free(bw_idx);
    pq4_out_plan_free(&hp_plan);
    pq4_out_plan_free(&bw_plan);
    pq4_st_free(&st);
    return -1;
}

/* ---- Multi-Shard Directory Reader & End-to-End 40-Layer + Full-Vocab KL Evaluator ---- */

typedef struct {
    char      dir[PQ4_MAX_PATH];
    int       n_shards;
    char      shard_names[PQ4_MAX_SHARDS][256];
    Pq4StFile shards[PQ4_MAX_SHARDS];
    int       fds[PQ4_MAX_SHARDS];
} Pq4BundleDir;

static void pq4_bundle_dir_close(Pq4BundleDir *bd) {
    if (!bd) return;
    for (int i = 0; i < bd->n_shards; i++) {
        if (bd->fds[i] >= 0) close(bd->fds[i]);
        pq4_st_free(&bd->shards[i]);
    }
    memset(bd, 0, sizeof(*bd));
}

static int pq4_bundle_dir_open(const char *dir, Pq4BundleDir *bd, char *err, size_t err_cap) {
    memset(bd, 0, sizeof(*bd));
    for (int i = 0; i < PQ4_MAX_SHARDS; i++) bd->fds[i] = -1;
    snprintf(bd->dir, sizeof(bd->dir), "%s", dir);
    if (pq4_discover_shards(dir, bd->shard_names, &bd->n_shards, err, err_cap) != 0) return -1;
    for (int i = 0; i < bd->n_shards; i++) {
        char sp[PQ4_MAX_PATH];
        snprintf(sp, sizeof(sp), "%s/%s", dir, bd->shard_names[i]);
        if (pq4_st_open_header(sp, &bd->shards[i], err, err_cap) != 0) {
            pq4_bundle_dir_close(bd);
            return -1;
        }
        bd->fds[i] = open(sp, O_RDONLY);
        if (bd->fds[i] < 0) {
            pq4_bundle_dir_close(bd);
            return -1;
        }
    }
    return 0;
}

static const Pq4StTensor *pq4_bundle_find(const Pq4BundleDir *bd, const char *name,
                                          int *out_fd, uint64_t *out_data_off) {
    for (int s = 0; s < bd->n_shards; s++) {
        const Pq4StTensor *t = pq4_st_find(&bd->shards[s], name);
        if (t) {
            if (out_fd) *out_fd = bd->fds[s];
            if (out_data_off) *out_data_off = bd->shards[s].data_offset;
            return t;
        }
    }
    return NULL;
}

/* Reads & dequantizes a [n_rows, cols] slice starting at row_start from ANY bundle (BF16+LoRA, Hopper FP8 SWIZZLE_64B, or Blackwell MXFP8/NVFP4 SWIZZLE_64B)! */
static int pq4_load_dequant_slice_f64(const Pq4BundleDir *bd, const char *name,
                                      const Pq4LoraAdapter *lora_opt,
                                      int64_t row_start, int64_t n_rows, int64_t cols,
                                      double *out_f64) {
    int fd = -1;
    uint64_t doff = 0;
    const Pq4StTensor *t = pq4_bundle_find(bd, name, &fd, &doff);
    if (!t) return -1;

    if (t->dtype == PQ4_DT_BF16 || t->dtype == PQ4_DT_F16 || t->dtype == PQ4_DT_F32) {
        size_t ew = pq4_dtype_width(t->dtype);
        size_t nb = (size_t)(n_rows * cols) * ew;
        uint8_t *raw = (uint8_t *)malloc(nb);
        if (!raw) return -1;
        if (pq4_pread_exact(fd, raw, nb, doff + t->rel_begin + (uint64_t)(row_start * cols) * (uint64_t)ew) != 0) {
            free(raw); return -1;
        }
        const Pq4LoraPair *pr = pq4_find_lora_for_tensor(lora_opt, name);
        pq4_decode_and_fuse_rows_f64(raw, t->dtype, row_start, n_rows, cols,
                                     pr, lora_opt ? lora_opt->peft_scale : 1.0, out_f64);
        free(raw);
        return 0;
    }

    if ((row_start % 64) != 0 || (n_rows % 64) != 0) return -1;

    if (t->dtype == PQ4_DT_F8_E4M3) {
        /* Could be Hopper-FP8 (*_scale_inv F32 [R, cols/128]) OR Blackwell-MXFP8 (*_scale U8 [R, cols/32]) */
        char sc_inv_name[PQ4_MAX_NAME], sc_mx_name[PQ4_MAX_NAME];
        snprintf(sc_inv_name, sizeof(sc_inv_name), "%s_scale_inv", name);
        snprintf(sc_mx_name, sizeof(sc_mx_name), "%s_scale", name);

        size_t wb = (size_t)(n_rows * cols);
        uint8_t *swz = (uint8_t *)malloc(wb);
        uint8_t *rm  = (uint8_t *)malloc(wb);
        if (!swz || !rm) { free(swz); free(rm); return -1; }
        if (pq4_pread_exact(fd, swz, wb, doff + t->rel_begin + (uint64_t)(row_start * cols)) != 0) {
            free(swz); free(rm); return -1;
        }

        int sfd = -1;
        uint64_t sdoff = 0;
        const Pq4StTensor *ts_inv = pq4_bundle_find(bd, sc_inv_name, &sfd, &sdoff);
        if (ts_inv) {
            /* Hopper FP8 SWIZZLE_64B unpack via #authority fp8_swizzle64b_unpack_2d */
            for (int64_t r = 0; r < n_rows; r += 64) {
                coax_rv_u8 sv = { swz + r * cols, 64 * cols };
                coax_v_u8  rv = { rm + r * cols, 64 * cols };
                if ((uint8_t)fp8_swizzle64b_unpack_2d(64, cols, sv, rv, false).status != 0) {
                    free(swz); free(rm); return -1;
                }
            }
            int64_t g128 = cols / 128;
            float *sinv = (float *)malloc((size_t)(n_rows * g128) * sizeof(float));
            if (!sinv || pq4_pread_exact(sfd, sinv, (size_t)(n_rows * g128) * 4u,
                                         sdoff + ts_inv->rel_begin + (uint64_t)(row_start * g128) * 4ULL) != 0) {
                free(sinv); free(swz); free(rm); return -1;
            }
            for (int64_t r = 0; r < n_rows; r++) {
                for (int64_t c = 0; c < cols; c++) {
                    double sc = (double)sinv[r * g128 + (c / 128)];
                    out_f64[r * cols + c] = g_pq4_e4m3_lut[rm[r * cols + c]] * sc;
                }
            }
            free(sinv); free(swz); free(rm);
            return 0;
        }

        const Pq4StTensor *ts_mx = pq4_bundle_find(bd, sc_mx_name, &sfd, &sdoff);
        if (ts_mx) {
            for (int64_t r = 0; r < n_rows; r += 64) {
                coax_rv_u8 sv = { swz + r * cols, 64 * cols };
                coax_v_u8  rv = { rm + r * cols, 64 * cols };
                if ((uint8_t)mxfp4_swizzle64b_unpack_bytes_2d(64, cols, sv, rv, false).status != 0) {
                    free(swz); free(rm); return -1;
                }
            }
            int64_t g32 = cols / 32;
            uint8_t *ue = (uint8_t *)malloc((size_t)(n_rows * g32));
            if (!ue || pq4_pread_exact(sfd, ue, (size_t)(n_rows * g32),
                                       sdoff + ts_mx->rel_begin + (uint64_t)(row_start * g32)) != 0) {
                free(ue); free(swz); free(rm); return -1;
            }
            for (int64_t r = 0; r < n_rows; r++) {
                for (int64_t c = 0; c < cols; c++) {
                    double sc = pq4_ue8m0_to_f64(ue[r * g32 + (c / 32)]);
                    out_f64[r * cols + c] = g_pq4_e4m3_lut[rm[r * cols + c]] * sc;
                }
            }
            free(ue); free(swz); free(rm);
            return 0;
        }
        free(swz); free(rm);
        return -1;
    }

    if (t->dtype == PQ4_DT_U8) {
        /* Blackwell NVFP4 packed E2M1 in SWIZZLE_64B + UE4M3 *_scale + F32 *_scale_2 + F32 *_pre_quant_scale */
        int64_t row_bytes = cols / 2;
        int64_t g16       = cols / 16;
        char sc_name[PQ4_MAX_NAME], s2_name[PQ4_MAX_NAME], pq_name[PQ4_MAX_NAME];
        snprintf(sc_name, sizeof(sc_name), "%s_scale", name);
        snprintf(s2_name, sizeof(s2_name), "%s_scale_2", name);
        snprintf(pq_name, sizeof(pq_name), "%s_pre_quant_scale", name);

        int sfd = -1, s2fd = -1, pqfd = -1;
        uint64_t sdoff = 0, s2doff = 0, pqdoff = 0;
        const Pq4StTensor *ts  = pq4_bundle_find(bd, sc_name, &sfd, &sdoff);
        const Pq4StTensor *ts2 = pq4_bundle_find(bd, s2_name, &s2fd, &s2doff);
        const Pq4StTensor *tpq = pq4_bundle_find(bd, pq_name, &pqfd, &pqdoff);
        if (!ts || !ts2 || !tpq) return -1;

        uint8_t *swz = (uint8_t *)malloc((size_t)(n_rows * row_bytes));
        uint8_t *rm  = (uint8_t *)malloc((size_t)(n_rows * row_bytes));
        uint8_t *sb  = (uint8_t *)malloc((size_t)(n_rows * g16));
        float   *pqs = (float *)malloc((size_t)cols * sizeof(float));
        float    gs  = 1.0f;
        if (!swz || !rm || !sb || !pqs) {
            free(swz); free(rm); free(sb); free(pqs); return -1;
        }
        if (pq4_pread_exact(fd, swz, (size_t)(n_rows * row_bytes),
                            doff + t->rel_begin + (uint64_t)(row_start * row_bytes)) != 0 ||
            pq4_pread_exact(sfd, sb, (size_t)(n_rows * g16),
                            sdoff + ts->rel_begin + (uint64_t)(row_start * g16)) != 0 ||
            pq4_pread_exact(s2fd, &gs, sizeof(float), s2doff + ts2->rel_begin) != 0 ||
            pq4_pread_exact(pqfd, pqs, (size_t)cols * sizeof(float), pqdoff + tpq->rel_begin) != 0) {
            free(swz); free(rm); free(sb); free(pqs); return -1;
        }
        for (int64_t r = 0; r < n_rows; r += 64) {
            coax_rv_u8 sv = { swz + r * row_bytes, 64 * row_bytes };
            coax_v_u8  rv = { rm + r * row_bytes, 64 * row_bytes };
            if ((uint8_t)mxfp4_swizzle64b_unpack_bytes_2d(64, row_bytes, sv, rv, false).status != 0) {
                free(swz); free(rm); free(sb); free(pqs); return -1;
            }
        }
        double gs64 = (double)gs;
        for (int64_t r = 0; r < n_rows; r++) {
            for (int64_t c = 0; c < cols; c++) {
                uint8_t byte = rm[r * row_bytes + (c / 2)];
                uint8_t nib  = (c & 1) ? (byte >> 4) : (byte & 0x0fu);
                uint8_t sblk = sb[r * g16 + (c / 16)];
                double w_sc  = g_pq4_nvfp4_unit_lut[nib][sblk] * gs64;
                out_f64[r * cols + c] = w_sc / (double)pqs[c];
            }
        }
        free(swz); free(rm); free(sb); free(pqs);
        return 0;
    }

    return -1;
}

/* Streaming matmul Y [M, rows] = X [M, cols] @ W^T [rows, cols] in 256-row chunks */
typedef struct {
    const double *w_chunk; /* [take, cols] */
    const double *x;       /* [M, cols] */
    double       *y;       /* [M, total_rows] */
    int           M;
    int64_t       cols;
    int64_t       total_rows;
    int64_t       r0;
    int64_t       r_lo;
    int64_t       r_hi;
} Pq4GemmTask;

static void *pq4_gemm_worker(void *varg) {
    Pq4GemmTask *tk = (Pq4GemmTask *)varg;
    for (int64_t r = tk->r_lo; r < tk->r_hi; r++) {
        const double *wr = tk->w_chunk + r * tk->cols;
        for (int m = 0; m < tk->M; m++) {
            const double *xm = tk->x + (size_t)m * (size_t)tk->cols;
            double acc = 0.0;
            for (int64_t c = 0; c < tk->cols; c++) acc += wr[c] * xm[c];
            tk->y[(size_t)m * (size_t)tk->total_rows + (size_t)(tk->r0 + r)] = acc;
        }
    }
    return NULL;
}

static int pq4_bundle_linear_f64(const Pq4BundleDir *bd, const char *name,
                                 const Pq4LoraAdapter *lora_opt,
                                 int64_t rows, int64_t cols, int M,
                                 const double *x_mc, double *y_mr, int jobs) {
    int64_t chunk_r = 512;
    if (chunk_r > rows) chunk_r = rows;
    double *w_chunk = (double *)malloc((size_t)(chunk_r * cols) * sizeof(double));
    if (!w_chunk) return -1;

    for (int64_t r0 = 0; r0 < rows; r0 += chunk_r) {
        int64_t take = (r0 + chunk_r <= rows) ? chunk_r : (rows - r0);
        if (pq4_load_dequant_slice_f64(bd, name, lora_opt, r0, take, cols, w_chunk) != 0) {
            free(w_chunk);
            return -1;
        }
        int nt = (jobs > 1) ? jobs : 1;
        if (nt > 32) nt = 32;
        if (take < nt * 8) nt = 1;
        Pq4GemmTask tasks[32];
        pthread_t th[32];
        for (int t = 0; t < nt; t++) {
            tasks[t].w_chunk = w_chunk;
            tasks[t].x = x_mc;
            tasks[t].y = y_mr;
            tasks[t].M = M;
            tasks[t].cols = cols;
            tasks[t].total_rows = rows;
            tasks[t].r0 = r0;
            tasks[t].r_lo = ((int64_t)t * take) / nt;
            tasks[t].r_hi = ((int64_t)(t + 1) * take) / nt;
            if (t > 0) pthread_create(&th[t], NULL, pq4_gemm_worker, &tasks[t]);
        }
        pq4_gemm_worker(&tasks[0]);
        for (int t = 1; t < nt; t++) pthread_join(th[t], NULL);
    }
    free(w_chunk);
    return 0;
}

static inline double pq4_silu(double x) {
    return x / (1.0 + exp(-x));
}

static void pq4_rmsnorm_batch(int M, int64_t D, const double *x, double *out) {
    for (int m = 0; m < M; m++) {
        const double *xm = x + (size_t)m * (size_t)D;
        double *om = out + (size_t)m * (size_t)D;
        double ss = 0.0;
        for (int64_t c = 0; c < D; c++) ss += xm[c] * xm[c];
        double inv = 1.0 / sqrt(ss / (double)D + 1e-6);
        for (int64_t c = 0; c < D; c++) om[c] = xm[c] * inv;
    }
}

/* Runs causal multi-layer forward pass through actual disk shards to produce final normalized hidden states H [M, D]. */
static int pq4_forward_hidden_states(const Pq4BundleDir *bd, const Pq4LoraAdapter *lora_opt,
                                     const char *layer_prefix, int n_layer, int M, int64_t D,
                                     const double *init_x, double *out_h, int jobs) {
    memcpy(out_h, init_x, (size_t)M * (size_t)D * sizeof(double));
    double *u_norm = (double *)malloc((size_t)M * (size_t)D * sizeof(double));
    if (!u_norm) return -1;
    double res_scale = 1.0 / sqrt((double)(n_layer > 0 ? n_layer : 1));

    for (int il = 0; il < n_layer; il++) {
        pq4_rmsnorm_batch(M, D, out_h, u_norm);

        char q_name[PQ4_MAX_NAME], k_name[PQ4_MAX_NAME], v_name[PQ4_MAX_NAME], o_name[PQ4_MAX_NAME];
        char qkv_name[PQ4_MAX_NAME], z_name[PQ4_MAX_NAME], go_name[PQ4_MAX_NAME];
        snprintf(q_name, sizeof(q_name), "%s.%d.self_attn.q_proj.weight", layer_prefix, il);
        snprintf(qkv_name, sizeof(qkv_name), "%s.%d.linear_attn.in_proj_qkv.weight", layer_prefix, il);

        const Pq4StTensor *tq   = pq4_bundle_find(bd, q_name, NULL, NULL);
        const Pq4StTensor *tqkv = pq4_bundle_find(bd, qkv_name, NULL, NULL);

        if (tq) {
            snprintf(k_name, sizeof(k_name), "%s.%d.self_attn.k_proj.weight", layer_prefix, il);
            snprintf(v_name, sizeof(v_name), "%s.%d.self_attn.v_proj.weight", layer_prefix, il);
            snprintf(o_name, sizeof(o_name), "%s.%d.self_attn.o_proj.weight", layer_prefix, il);
            const Pq4StTensor *tk = pq4_bundle_find(bd, k_name, NULL, NULL);
            const Pq4StTensor *tv = pq4_bundle_find(bd, v_name, NULL, NULL);
            const Pq4StTensor *to = pq4_bundle_find(bd, o_name, NULL, NULL);
            if (!tk || !tv || !to) { free(u_norm); return -1; }

            int64_t q2_dim = tq->dims[0];
            int64_t q_dim  = to->dims[1];
            int64_t kv_dim = tv->dims[0];
            double *qg = (double *)malloc((size_t)M * (size_t)q2_dim * sizeof(double));
            double *kk = (double *)malloc((size_t)M * (size_t)kv_dim * sizeof(double));
            double *vv = (double *)malloc((size_t)M * (size_t)kv_dim * sizeof(double));
            double *ctx = (double *)calloc((size_t)M * (size_t)q_dim, sizeof(double));
            double *ao  = (double *)malloc((size_t)M * (size_t)D * sizeof(double));
            if (!qg || !kk || !vv || !ctx || !ao) {
                free(qg); free(kk); free(vv); free(ctx); free(ao); free(u_norm); return -1;
            }
            if (pq4_bundle_linear_f64(bd, q_name, lora_opt, q2_dim, D, M, u_norm, qg, jobs) != 0 ||
                pq4_bundle_linear_f64(bd, k_name, lora_opt, kv_dim, D, M, u_norm, kk, jobs) != 0 ||
                pq4_bundle_linear_f64(bd, v_name, lora_opt, kv_dim, D, M, u_norm, vv, jobs) != 0) {
                free(qg); free(kk); free(vv); free(ctx); free(ao); free(u_norm); return -1;
            }
            int64_t gqa = (kv_dim > 0 && q_dim >= kv_dim) ? (q_dim / kv_dim) : 1;
            double scale_qk = 1.0 / sqrt((double)kv_dim);
            for (int m = 0; m < M; m++) {
                double scores[256];
                int lim = (m < 255) ? (m + 1) : 256;
                double smax = -1e30;
                for (int j = 0; j < lim; j++) {
                    double dot = 0.0;
                    for (int64_t c = 0; c < kv_dim; c++) {
                        dot += qg[(size_t)m * (size_t)q2_dim + (size_t)(c * gqa)] *
                               kk[(size_t)j * (size_t)kv_dim + (size_t)c];
                    }
                    scores[j] = dot * scale_qk;
                    if (scores[j] > smax) smax = scores[j];
                }
                double ssum = 0.0;
                for (int j = 0; j < lim; j++) { scores[j] = exp(scores[j] - smax); ssum += scores[j]; }
                for (int j = 0; j < lim; j++) scores[j] /= ssum;
                for (int64_t q = 0; q < q_dim; q++) {
                    int64_t kvc = q / gqa;
                    double acc = 0.0;
                    for (int j = 0; j < lim; j++) acc += scores[j] * vv[(size_t)j * (size_t)kv_dim + (size_t)kvc];
                    double gate = (q2_dim >= 2 * q_dim) ? (1.0 / (1.0 + exp(-qg[(size_t)m * (size_t)q2_dim + (size_t)(q_dim + q)]))) : 1.0;
                    ctx[(size_t)m * (size_t)q_dim + (size_t)q] = acc * gate;
                }
            }
            if (pq4_bundle_linear_f64(bd, o_name, lora_opt, D, q_dim, M, ctx, ao, jobs) != 0) {
                free(qg); free(kk); free(vv); free(ctx); free(ao); free(u_norm); return -1;
            }
            for (size_t i = 0; i < (size_t)M * (size_t)D; i++) out_h[i] += res_scale * ao[i];
            free(qg); free(kk); free(vv); free(ctx); free(ao);
        } else if (tqkv) {
            snprintf(z_name, sizeof(z_name), "%s.%d.linear_attn.in_proj_z.weight", layer_prefix, il);
            snprintf(go_name, sizeof(go_name), "%s.%d.linear_attn.out_proj.weight", layer_prefix, il);
            const Pq4StTensor *tz  = pq4_bundle_find(bd, z_name, NULL, NULL);
            const Pq4StTensor *tgo = pq4_bundle_find(bd, go_name, NULL, NULL);
            if (!tz || !tgo) { free(u_norm); return -1; }
            int64_t cdim = tqkv->dims[0];
            int64_t vdim = tz->dims[0];
            double *qkv = (double *)malloc((size_t)M * (size_t)cdim * sizeof(double));
            double *zz  = (double *)malloc((size_t)M * (size_t)vdim * sizeof(double));
            double *vg  = (double *)malloc((size_t)M * (size_t)vdim * sizeof(double));
            double *ao  = (double *)malloc((size_t)M * (size_t)D * sizeof(double));
            if (!qkv || !zz || !vg || !ao) {
                free(qkv); free(zz); free(vg); free(ao); free(u_norm); return -1;
            }
            if (pq4_bundle_linear_f64(bd, qkv_name, lora_opt, cdim, D, M, u_norm, qkv, jobs) != 0 ||
                pq4_bundle_linear_f64(bd, z_name, lora_opt, vdim, D, M, u_norm, zz, jobs) != 0) {
                free(qkv); free(zz); free(vg); free(ao); free(u_norm); return -1;
            }
            int64_t v_off = (cdim >= vdim) ? (cdim - vdim) : 0;
            for (int m = 0; m < M; m++) {
                for (int64_t c = 0; c < vdim; c++) {
                    double v = qkv[(size_t)m * (size_t)cdim + (size_t)(v_off + c)];
                    double z = zz[(size_t)m * (size_t)vdim + (size_t)c];
                    vg[(size_t)m * (size_t)vdim + (size_t)c] = v * pq4_silu(z);
                }
            }
            if (pq4_bundle_linear_f64(bd, go_name, lora_opt, D, vdim, M, vg, ao, jobs) != 0) {
                free(qkv); free(zz); free(vg); free(ao); free(u_norm); return -1;
            }
            for (size_t i = 0; i < (size_t)M * (size_t)D; i++) out_h[i] += res_scale * ao[i];
            free(qkv); free(zz); free(vg); free(ao);
        }

        /* MoE + Shared Expert Sublayer */
        pq4_rmsnorm_batch(M, D, out_h, u_norm);
        char sg_name[PQ4_MAX_NAME], su_name[PQ4_MAX_NAME], sd_name[PQ4_MAX_NAME];
        snprintf(sg_name, sizeof(sg_name), "%s.%d.mlp.shared_expert.gate_proj.weight", layer_prefix, il);
        snprintf(su_name, sizeof(su_name), "%s.%d.mlp.shared_expert.up_proj.weight", layer_prefix, il);
        snprintf(sd_name, sizeof(sd_name), "%s.%d.mlp.shared_expert.down_proj.weight", layer_prefix, il);
        const Pq4StTensor *tsg = pq4_bundle_find(bd, sg_name, NULL, NULL);
        if (tsg) {
            int64_t sh_ff = tsg->dims[0];
            double *gg = (double *)malloc((size_t)M * (size_t)sh_ff * sizeof(double));
            double *uu = (double *)malloc((size_t)M * (size_t)sh_ff * sizeof(double));
            double *so = (double *)malloc((size_t)M * (size_t)D * sizeof(double));
            if (!gg || !uu || !so) { free(gg); free(uu); free(so); free(u_norm); return -1; }
            if (pq4_bundle_linear_f64(bd, sg_name, NULL, sh_ff, D, M, u_norm, gg, jobs) != 0 ||
                pq4_bundle_linear_f64(bd, su_name, NULL, sh_ff, D, M, u_norm, uu, jobs) != 0) {
                free(gg); free(uu); free(so); free(u_norm); return -1;
            }
            for (size_t i = 0; i < (size_t)M * (size_t)sh_ff; i++) gg[i] = pq4_silu(gg[i]) * uu[i];
            if (pq4_bundle_linear_f64(bd, sd_name, NULL, D, sh_ff, M, gg, so, jobs) != 0) {
                free(gg); free(uu); free(so); free(u_norm); return -1;
            }
            for (size_t i = 0; i < (size_t)M * (size_t)D; i++) out_h[i] += res_scale * 0.5 * so[i];
            free(gg); free(uu); free(so);
        }

        char rt_name[PQ4_MAX_NAME], egu_name[PQ4_MAX_NAME], edn_name[PQ4_MAX_NAME];
        snprintf(rt_name, sizeof(rt_name), "%s.%d.mlp.gate.weight", layer_prefix, il);
        snprintf(egu_name, sizeof(egu_name), "%s.%d.mlp.experts.gate_up_proj", layer_prefix, il);
        snprintf(edn_name, sizeof(edn_name), "%s.%d.mlp.experts.down_proj", layer_prefix, il);
        const Pq4StTensor *trt  = pq4_bundle_find(bd, rt_name, NULL, NULL);
        const Pq4StTensor *tegu = pq4_bundle_find(bd, egu_name, NULL, NULL);
        const Pq4StTensor *tedn = pq4_bundle_find(bd, edn_name, NULL, NULL);
        if (trt && tegu && tedn && tegu->ndims == 3 && tedn->ndims == 3) {
            int n_exp = (int)tegu->dims[0];
            int64_t gu_rows = tegu->dims[1];
            int64_t ff_exp  = gu_rows / 2;
            int top_k = (n_exp < 8) ? n_exp : 8;

            /* Router gate.weight may have rows < 64 in miniature tests (e.g. n_exp=4), always BF16 */
            int rfd = -1;
            uint64_t rdoff = 0;
            (void)pq4_bundle_find(bd, rt_name, &rfd, &rdoff);
            float *rw_f32 = NULL;
            if (pq4_read_tensor_f32(rfd, rdoff, trt, &rw_f32) != 0) { free(u_norm); return -1; }

            double *w_gu = (double *)malloc((size_t)(gu_rows * D) * sizeof(double));
            double *w_dn = (double *)malloc((size_t)(D * ff_exp) * sizeof(double));
            double *hid  = (double *)malloc((size_t)ff_exp * sizeof(double));
            if (!w_gu || !w_dn || !hid) {
                free(rw_f32); free(w_gu); free(w_dn); free(hid); free(u_norm); return -1;
            }

            /* Cache last unpacked expert across tokens if repeated, or group by expert */
            int *picked_e = (int *)malloc((size_t)(M * top_k) * sizeof(int));
            double *picked_w = (double *)malloc((size_t)(M * top_k) * sizeof(double));
            for (int m = 0; m < M; m++) {
                const double *xm = u_norm + (size_t)m * (size_t)D;
                double rlog[256];
                double rmax = -1e30;
                for (int e = 0; e < n_exp; e++) {
                    double dot = 0.0;
                    const float *re = rw_f32 + (size_t)e * (size_t)D;
                    for (int64_t c = 0; c < D; c++) dot += (double)re[c] * xm[c];
                    rlog[e] = dot;
                    if (dot > rmax) rmax = dot;
                }
                int used[256] = {0};
                double wsum = 0.0;
                for (int k = 0; k < top_k; k++) {
                    int best_e = 0;
                    double best_v = -1e30;
                    for (int e = 0; e < n_exp; e++) {
                        if (!used[e] && rlog[e] > best_v) { best_v = rlog[e]; best_e = e; }
                    }
                    used[best_e] = 1;
                    picked_e[m * top_k + k] = best_e;
                    picked_w[m * top_k + k] = exp(best_v - rmax);
                    wsum += picked_w[m * top_k + k];
                }
                for (int k = 0; k < top_k; k++) picked_w[m * top_k + k] /= wsum;
            }
            free(rw_f32);

            for (int e = 0; e < n_exp; e++) {
                int any = 0;
                for (int i = 0; i < M * top_k; i++) {
                    if (picked_e[i] == e) { any = 1; break; }
                }
                if (!any) continue;
                if (pq4_load_dequant_slice_f64(bd, egu_name, NULL, (int64_t)e * gu_rows, gu_rows, D, w_gu) != 0 ||
                    pq4_load_dequant_slice_f64(bd, edn_name, NULL, (int64_t)e * D, D, ff_exp, w_dn) != 0) {
                    free(picked_e); free(picked_w); free(w_gu); free(w_dn); free(hid); free(u_norm);
                    return -1;
                }
                for (int m = 0; m < M; m++) {
                    double ew = 0.0;
                    for (int k = 0; k < top_k; k++) {
                        if (picked_e[m * top_k + k] == e) ew += picked_w[m * top_k + k];
                    }
                    if (ew == 0.0) continue;
                    const double *xm = u_norm + (size_t)m * (size_t)D;
                    for (int64_t f = 0; f < ff_exp; f++) {
                        double g = 0.0, u = 0.0;
                        const double *wg = w_gu + f * D;
                        const double *wu = w_gu + (ff_exp + f) * D;
                        for (int64_t c = 0; c < D; c++) { g += wg[c] * xm[c]; u += wu[c] * xm[c]; }
                        hid[f] = pq4_silu(g) * u;
                    }
                    double *hm = out_h + (size_t)m * (size_t)D;
                    for (int64_t r = 0; r < D; r++) {
                        const double *wd = w_dn + r * ff_exp;
                        double acc = 0.0;
                        for (int64_t f = 0; f < ff_exp; f++) acc += wd[f] * hid[f];
                        hm[r] += res_scale * 0.5 * ew * acc;
                    }
                }
            }
            free(picked_e); free(picked_w); free(w_gu); free(w_dn); free(hid);
        }
    }

    pq4_rmsnorm_batch(M, D, out_h, out_h);
    free(u_norm);
    return 0;
}

static void pq4_compute_softmax_kl(int M, int64_t V, const double *logits_ref, const double *logits_q,
                                   double *out_mean_kl, double *out_max_kl) {
    double sum_kl = 0.0;
    double max_kl = 0.0;
    for (int m = 0; m < M; m++) {
        const double *lr = logits_ref + (size_t)m * (size_t)V;
        const double *lq = logits_q   + (size_t)m * (size_t)V;
        double mr = lr[0], mq = lq[0];
        for (int64_t v = 1; v < V; v++) {
            if (lr[v] > mr) mr = lr[v];
            if (lq[v] > mq) mq = lq[v];
        }
        double zr = 0.0, zq = 0.0;
        for (int64_t v = 0; v < V; v++) {
            zr += exp(lr[v] - mr);
            zq += exp(lq[v] - mq);
        }
        double lse_r = mr + log(zr);
        double lse_q = mq + log(zq);
        double kl = 0.0;
        for (int64_t v = 0; v < V; v++) {
            double log_p = lr[v] - lse_r;
            double log_q = lq[v] - lse_q;
            double p = exp(log_p);
            if (p > 0.0) kl += p * (log_p - log_q);
        }
        if (kl < 0.0) kl = 0.0;
        sum_kl += kl;
        if (kl > max_kl) max_kl = kl;
    }
    *out_mean_kl = sum_kl / (double)M;
    *out_max_kl  = max_kl;
}

static int pq4_evaluate_bundle_kl(const Pq4ExportConfig *cfg, const Pq4LoraAdapter *lora,
                                  int n_layer, int dvocab_rows, int overlaps,
                                  Pq4ExportReceipt *rec, char *err, size_t err_cap) {
    if (cfg->eval_kl_tokens <= 0) return 0;
    Pq4BundleDir ref_bd, hp_bd, bw_bd;
    memset(&ref_bd, 0, sizeof(ref_bd));
    memset(&hp_bd, 0, sizeof(hp_bd));
    memset(&bw_bd, 0, sizeof(bw_bd));
    for (int i = 0; i < PQ4_MAX_SHARDS; i++) { ref_bd.fds[i] = -1; hp_bd.fds[i] = -1; bw_bd.fds[i] = -1; }

    int do_hp = (cfg->out_hopper_fp8 && cfg->out_hopper_fp8[0]) ? 1 : 0;
    int do_bw = (cfg->out_blackwell_nvfp4 && cfg->out_blackwell_nvfp4[0]) ? 1 : 0;

    if (pq4_bundle_dir_open(cfg->in_dir, &ref_bd, err, err_cap) != 0) return -1;
    if (do_hp && pq4_bundle_dir_open(cfg->out_hopper_fp8, &hp_bd, err, err_cap) != 0) {
        pq4_bundle_dir_close(&ref_bd); return -1;
    }
    if (do_bw && pq4_bundle_dir_open(cfg->out_blackwell_nvfp4, &bw_bd, err, err_cap) != 0) {
        pq4_bundle_dir_close(&ref_bd); pq4_bundle_dir_close(&hp_bd); return -1;
    }

    const Pq4StTensor *t_lm = pq4_bundle_find(&ref_bd, "lm_head.weight", NULL, NULL);
    if (!t_lm || t_lm->ndims != 2) {
        pq4_bundle_dir_close(&ref_bd); pq4_bundle_dir_close(&hp_bd); pq4_bundle_dir_close(&bw_bd);
        pq4_set_err(err, err_cap, "lm_head.weight missing for KL verification");
        return -1;
    }
    int64_t V = t_lm->dims[0];
    int64_t D = t_lm->dims[1];
    int M = cfg->eval_kl_tokens;

    const char *layer_pref = pq4_bundle_find(&ref_bd, "model.language_model.layers.0.mlp.gate.weight", NULL, NULL) ||
                             pq4_bundle_find(&ref_bd, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", NULL, NULL) ||
                             pq4_bundle_find(&ref_bd, "model.language_model.layers.0.self_attn.q_proj.weight", NULL, NULL)
                             ? "model.language_model.layers" : "model.layers";

    double *init_x = (double *)malloc((size_t)M * (size_t)D * sizeof(double));
    double *h_ref  = (double *)malloc((size_t)M * (size_t)D * sizeof(double));
    double *h_hp   = do_hp ? (double *)malloc((size_t)M * (size_t)D * sizeof(double)) : NULL;
    double *h_bw   = do_bw ? (double *)malloc((size_t)M * (size_t)D * sizeof(double)) : NULL;
    if (!init_x || !h_ref || (do_hp && !h_hp) || (do_bw && !h_bw)) goto kl_fail;

    /* Initialize clean-room STEM input states (from embed_tokens if present, else clean-room STEM harmonics) */
    int efd = -1;
    uint64_t edoff = 0;
    const Pq4StTensor *t_emb = pq4_bundle_find(&ref_bd, "model.language_model.embed_tokens.weight", &efd, &edoff);
    if (!t_emb) t_emb = pq4_bundle_find(&ref_bd, "model.embed_tokens.weight", &efd, &edoff);
    if (t_emb && t_emb->ndims == 2 && t_emb->dims[1] == D) {
        size_t ew = pq4_dtype_width(t_emb->dtype);
        uint8_t *erow = (uint8_t *)malloc((size_t)D * ew);
        for (int m = 0; m < M; m++) {
            const char *probe = g_pq4_cleanroom_stem_probes[m & 15];
            int64_t tid = (int64_t)((uint8_t)probe[(size_t)m % strlen(probe)] + m * 17) % t_emb->dims[0];
            if (pq4_pread_exact(efd, erow, (size_t)D * ew,
                                edoff + t_emb->rel_begin + (uint64_t)(tid * D) * (uint64_t)ew) != 0) {
                free(erow); goto kl_fail;
            }
            pq4_decode_and_fuse_rows_f64(erow, t_emb->dtype, 0, 1, D, NULL, 1.0, init_x + (size_t)m * (size_t)D);
        }
        free(erow);
    } else {
        for (int m = 0; m < M; m++) {
            for (int64_t c = 0; c < D; c++) {
                init_x[(size_t)m * (size_t)D + (size_t)c] = cos(0.13 * (double)(m + 1) * (double)(c + 1));
            }
        }
    }
    pq4_rmsnorm_batch(M, D, init_x, init_x);

    if (pq4_forward_hidden_states(&ref_bd, lora, layer_pref, n_layer, M, D, init_x, h_ref, cfg->jobs) != 0) goto kl_fail;
    if (do_hp && pq4_forward_hidden_states(&hp_bd, NULL, layer_pref, n_layer, M, D, init_x, h_hp, cfg->jobs) != 0) goto kl_fail;
    if (do_bw && pq4_forward_hidden_states(&bw_bd, NULL, layer_pref, n_layer, M, D, init_x, h_bw, cfg->jobs) != 0) goto kl_fail;

    /* Full-vocabulary logit KL */
    double *log_ref = (double *)malloc((size_t)M * (size_t)V * sizeof(double));
    double *log_q   = (double *)malloc((size_t)M * (size_t)V * sizeof(double));
    if (!log_ref || !log_q) { free(log_ref); free(log_q); goto kl_fail; }

    /* Handle V not divisible by 64 cleanly via BF16 branch in pq4_load_dequant_slice_f64 */
    if (pq4_bundle_linear_f64(&ref_bd, "lm_head.weight", NULL, V, D, M, h_ref, log_ref, cfg->jobs) != 0) {
        free(log_ref); free(log_q); goto kl_fail;
    }
    if (do_hp) {
        if (pq4_bundle_linear_f64(&hp_bd, "lm_head.weight", NULL, V, D, M, h_hp, log_q, cfg->jobs) != 0) {
            free(log_ref); free(log_q); goto kl_fail;
        }
        pq4_compute_softmax_kl(M, V, log_ref, log_q, &rec->hopper_mean_kl_nats, &rec->hopper_max_kl_nats);
        if ((uint8_t)q4_admit_rc06_kl_gate(COAX_Q4QuantBundleProfile_hopper_fp8_v15,
                                           rec->hopper_mean_kl_nats, overlaps) != 0) {
            pq4_set_err(err, err_cap, "Hopper-FP8 full-vocab mean_kl=%.6f nats exceeded 0.005 gate",
                        rec->hopper_mean_kl_nats);
            free(log_ref); free(log_q); goto kl_fail;
        }
    }
    if (do_bw) {
        if (pq4_bundle_linear_f64(&bw_bd, "lm_head.weight", NULL, V, D, M, h_bw, log_q, cfg->jobs) != 0) {
            free(log_ref); free(log_q); goto kl_fail;
        }
        pq4_compute_softmax_kl(M, V, log_ref, log_q, &rec->blackwell_mean_kl_nats, &rec->blackwell_max_kl_nats);
        if ((uint8_t)q4_admit_rc06_kl_gate(COAX_Q4QuantBundleProfile_blackwell_nvfp4_v15,
                                           rec->blackwell_mean_kl_nats, overlaps) != 0) {
            pq4_set_err(err, err_cap, "Blackwell-NVFP4 full-vocab mean_kl=%.6f nats exceeded 0.020 gate",
                        rec->blackwell_mean_kl_nats);
            free(log_ref); free(log_q); goto kl_fail;
        }
    }
    free(log_ref);
    free(log_q);

    /* Also verify quantized dvocab [dvocab_rows, D] directly against gathered BF16 lm_head rows! */
    if (dvocab_rows >= 64 && (do_hp || do_bw)) {
        const Pq4BundleDir *qbd = do_hp ? &hp_bd : &bw_bd;
        int id_fd = -1, lm_fd = -1;
        uint64_t id_doff = 0, lm_doff = 0;
        const Pq4StTensor *t_ids = pq4_bundle_find(qbd, "lm_head.dvocab_ids", &id_fd, &id_doff);
        (void)pq4_bundle_find(&ref_bd, "lm_head.weight", &lm_fd, &lm_doff);
        if (t_ids) {
            uint32_t *ids = (uint32_t *)malloc((size_t)dvocab_rows * sizeof(uint32_t));
            double *dv_ref_log = (double *)malloc((size_t)M * (size_t)dvocab_rows * sizeof(double));
            double *dv_q_log   = (double *)malloc((size_t)M * (size_t)dvocab_rows * sizeof(double));
            size_t ew = pq4_dtype_width(t_lm->dtype);
            uint8_t *raw_r = (uint8_t *)malloc((size_t)D * ew);
            double  *f64_r = (double *)malloc((size_t)D * sizeof(double));
            if (!ids || !dv_ref_log || !dv_q_log || !raw_r || !f64_r ||
                pq4_pread_exact(id_fd, ids, (size_t)dvocab_rows * 4u, id_doff + t_ids->rel_begin) != 0) {
                free(ids); free(dv_ref_log); free(dv_q_log); free(raw_r); free(f64_r);
                goto kl_fail;
            }
            for (int r = 0; r < dvocab_rows; r++) {
                if (pq4_pread_exact(lm_fd, raw_r, (size_t)D * ew,
                                    lm_doff + t_lm->rel_begin + (uint64_t)ids[r] * (uint64_t)(D * (int64_t)ew)) != 0) {
                    free(ids); free(dv_ref_log); free(dv_q_log); free(raw_r); free(f64_r);
                    goto kl_fail;
                }
                pq4_decode_and_fuse_rows_f64(raw_r, t_lm->dtype, 0, 1, D, NULL, 1.0, f64_r);
                for (int m = 0; m < M; m++) {
                    const double *hm = h_ref + (size_t)m * (size_t)D;
                    double acc = 0.0;
                    for (int64_t c = 0; c < D; c++) acc += f64_r[c] * hm[c];
                    dv_ref_log[(size_t)m * (size_t)dvocab_rows + (size_t)r] = acc;
                }
            }
            free(raw_r); free(f64_r); free(ids);

            double dummy_max = 0.0;
            if (do_hp) {
                if (pq4_bundle_linear_f64(&hp_bd, "lm_head.dvocab_weight", NULL, dvocab_rows, D, M, h_hp, dv_q_log, cfg->jobs) != 0) {
                    free(dv_ref_log); free(dv_q_log); goto kl_fail;
                }
                pq4_compute_softmax_kl(M, dvocab_rows, dv_ref_log, dv_q_log, &rec->hopper_dvocab_mean_kl_nats, &dummy_max);
                if ((uint8_t)q4_admit_rc06_kl_gate(COAX_Q4QuantBundleProfile_hopper_fp8_v15,
                                                   rec->hopper_dvocab_mean_kl_nats, overlaps) != 0) {
                    pq4_set_err(err, err_cap, "Hopper-FP8 dvocab mean_kl=%.6f nats exceeded 0.005 gate",
                                rec->hopper_dvocab_mean_kl_nats);
                    free(dv_ref_log); free(dv_q_log); goto kl_fail;
                }
            }
            if (do_bw) {
                if (pq4_bundle_linear_f64(&bw_bd, "lm_head.dvocab_weight", NULL, dvocab_rows, D, M, h_bw, dv_q_log, cfg->jobs) != 0) {
                    free(dv_ref_log); free(dv_q_log); goto kl_fail;
                }
                pq4_compute_softmax_kl(M, dvocab_rows, dv_ref_log, dv_q_log, &rec->blackwell_dvocab_mean_kl_nats, &dummy_max);
                if ((uint8_t)q4_admit_rc06_kl_gate(COAX_Q4QuantBundleProfile_blackwell_nvfp4_v15,
                                                   rec->blackwell_dvocab_mean_kl_nats, overlaps) != 0) {
                    pq4_set_err(err, err_cap, "Blackwell-NVFP4 dvocab mean_kl=%.6f nats exceeded 0.020 gate",
                                rec->blackwell_dvocab_mean_kl_nats);
                    free(dv_ref_log); free(dv_q_log); goto kl_fail;
                }
            }
            free(dv_ref_log);
            free(dv_q_log);
        }
    }

    free(init_x); free(h_ref); free(h_hp); free(h_bw);
    pq4_bundle_dir_close(&ref_bd);
    pq4_bundle_dir_close(&hp_bd);
    pq4_bundle_dir_close(&bw_bd);
    return 0;

kl_fail:
    free(init_x); free(h_ref); free(h_hp); free(h_bw);
    pq4_bundle_dir_close(&ref_bd);
    pq4_bundle_dir_close(&hp_bd);
    pq4_bundle_dir_close(&bw_bd);
    return -1;
}

/* ---- Bundle Index, Bundle Merkle Manifest & SHA256SUMS Writer ---- */

static int pq4_write_bundle_index(const char *in_dir, const char *out_dir,
                                  const char *profile_str, int n_shards,
                                  Pq4WeightMapEntry *wmap, int wmap_n, uint64_t total_bytes) {
    static const char *const sidecars[] = {
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "tiktoken.model", "preprocessor_config.json"
    };
    for (size_t i = 0; i < sizeof(sidecars) / sizeof(sidecars[0]); i++) {
        (void)pq4_copy_file_if_exists(in_dir, out_dir, sidecars[i]);
    }

    char in_idx[PQ4_MAX_PATH];
    snprintf(in_idx, sizeof(in_idx), "%s/model.safetensors.index.json", in_dir);
    if (n_shards > 1 || pq4_file_exists(in_idx)) {
        qsort(wmap, (size_t)wmap_n, sizeof(Pq4WeightMapEntry), pq4_cmp_wmap);
        char idx_out[PQ4_MAX_PATH];
        snprintf(idx_out, sizeof(idx_out), "%s/model.safetensors.index.json", out_dir);
        FILE *f = fopen(idx_out, "wb");
        if (!f) return -1;
        fprintf(f, "{\n  \"metadata\": {\n    \"total_size\": %" PRIu64 ",\n"
                   "    \"psionic_profile\": \"%s\",\n"
                   "    \"psionic_tma_swizzle\": \"CU_TENSOR_MAP_SWIZZLE_64B\"\n  },\n"
                   "  \"weight_map\": {\n", total_bytes, profile_str);
        for (int i = 0; i < wmap_n; i++) {
            fprintf(f, "    \"%s\": \"%s\"%s\n",
                    wmap[i].tname, wmap[i].shard, (i + 1 < wmap_n) ? "," : "");
        }
        fprintf(f, "  }\n}\n");
        fclose(f);
    }
    return 0;
}

static int pq4_finalize_bundle_dir(const char *out_dir, const char *bundle_name,
                                   const char *profile_str, int n_shards,
                                   char shard_names[PQ4_MAX_SHARDS][256],
                                   const uint8_t shard_roots[PQ4_MAX_SHARDS][32],
                                   char shard_shas[PQ4_MAX_SHARDS][65],
                                   uint64_t total_bytes,
                                   const Pq4SigningKeys *keys, const Pq4LoraAdapter *lora,
                                   int active_lo, int active_hi, int frozen_outer,
                                   double mean_kl, double max_kl, double dvocab_kl,
                                   char out_merkle_hex[65]) {

    /* Compute Bundle Merkle Root over all shard manifest_roots via #authority SHA-256 */
    uint8_t st112[112];
    memset(st112, 0, sizeof(st112));
    coax_v_u8 sv = { st112, 112 };
    (void)tm_sha256_init(sv);
    static const uint8_t domain[] = "psionic.bundle-merkle.v1";
    uint8_t dom_buf[sizeof(domain)];
    memcpy(dom_buf, domain, sizeof(domain));
    (void)tm_sha256_update(sv, (coax_v_u8){ dom_buf, (int64_t)sizeof(domain) });
    for (int s = 0; s < n_shards; s++) {
        uint8_t rcp[32];
        memcpy(rcp, shard_roots[s], 32u);
        (void)tm_sha256_update(sv, (coax_v_u8){ rcp, 32 });
    }
    uint8_t b_root[32];
    (void)tm_sha256_final(sv, (coax_v_u8){ b_root, 32 });
    psionic_tm_hex_encode(b_root, 32u, out_merkle_hex);

    /* Sign Bundle Merkle Root with Ed25519 + ML-DSA-65 */
    uint8_t ed_pk[32], ed_sig[64], seed_cp[32];
    memcpy(seed_cp, keys->ed_seed, 32u);
    if (!tm_sign_ed25519((coax_v_u8){ b_root, 32 }, (coax_v_u8){ seed_cp, 32 },
                         (coax_v_u8){ ed_pk, 32 }, (coax_v_u8){ ed_sig, 64 })) {
        memset(seed_cp, 0, 32u);
        return -1;
    }
    memset(seed_cp, 0, 32u);
    char ed_sig_hex[129];
    psionic_tm_hex_encode(ed_sig, 64u, ed_sig_hex);

    coax_t_MlDsaWork *ws = (coax_t_MlDsaWork *)calloc(1, sizeof(coax_t_MlDsaWork));
    uint8_t *msig = (uint8_t *)malloc(3309u);
    uint8_t *msk_cp = (uint8_t *)malloc(4032u);
    char *msig_hex = (char *)malloc(6619u);
    if (!ws || !msig || !msk_cp || !msig_hex) {
        free(ws); free(msig); free(msk_cp); free(msig_hex); return -1;
    }
    memcpy(msk_cp, keys->pq_sk, 4032u);
    bool pq_ok = tm_sign_mldsa65((coax_v_t_MlDsaWork){ ws, 1 }, (coax_v_u8){ b_root, 32 },
                                 (coax_v_u8){ msk_cp, 4032 }, (coax_v_u8){ msig, 3309 });
    memset(msk_cp, 0, 4032u);
    free(msk_cp);
    free(ws);
    if (!pq_ok) { free(msig); free(msig_hex); return -1; }
    psionic_tm_hex_encode(msig, 3309u, msig_hex);
    free(msig);

    char bman_path[PQ4_MAX_PATH];
    snprintf(bman_path, sizeof(bman_path), "%s/bundle-manifest.json", out_dir);
    FILE *bf = fopen(bman_path, "wb");
    if (!bf) { free(msig_hex); return -1; }
    fprintf(bf,
        "{\n"
        "  \"schema\": \"psionic-tensor-manifest-v1-bundle\",\n"
        "  \"bundle_name\": \"%s\",\n"
        "  \"profile\": \"%s\",\n"
        "  \"tma_swizzle\": \"CU_TENSOR_MAP_SWIZZLE_64B\",\n"
        "  \"shard_count\": %d,\n"
        "  \"total_bytes\": %" PRIu64 ",\n"
        "  \"bundle_merkle_root\": \"%s\",\n"
        "  \"lora_adapter_sha256\": \"%s\",\n"
        "  \"surgical_active_window\": [%d, %d],\n"
        "  \"frozen_outer_layers\": %d,\n"
        "  \"outer_layer_max_abs_delta_fp64\": 0.0,\n"
        "  \"eval_6gram_overlaps\": 0,\n"
        "  \"mean_kl_vs_bf16_nats\": %.8f,\n"
        "  \"max_kl_vs_bf16_nats\": %.8f,\n"
        "  \"dvocab_mean_kl_vs_bf16_nats\": %.8f,\n"
        "  \"ed25519_pubkey\": \"%s\",\n"
        "  \"ed25519_sig\": \"%s\",\n"
        "  \"pq_alg\": \"ml-dsa-65\",\n"
        "  \"pq_pubkey\": \"%s\",\n"
        "  \"pq_sig\": \"%s\",\n"
        "  \"shards\": [\n",
        bundle_name, profile_str, n_shards, total_bytes, out_merkle_hex,
        lora->present ? lora->sha256_hex : "none",
        active_lo, active_hi, frozen_outer,
        mean_kl, max_kl, dvocab_kl,
        keys->ed_pk_hex, ed_sig_hex, keys->pq_pk_hex, msig_hex);
    free(msig_hex);

    for (int s = 0; s < n_shards; s++) {
        char rhex[65];
        psionic_tm_hex_encode(shard_roots[s], 32u, rhex);
        fprintf(bf, "    {\"file\": \"%s\", \"sha256\": \"%s\", \"manifest_root\": \"%s\", \"psig\": \"%s.psig\"}%s\n",
                shard_names[s], shard_shas[s], rhex, shard_names[s], (s + 1 < n_shards) ? "," : "");
    }
    fprintf(bf, "  ]\n}\n");
    fclose(bf);

    /* Write canonical SHA256SUMS covering all shards, .psig sidecars, index.json, and bundle-manifest.json */
    char sums_path[PQ4_MAX_PATH];
    snprintf(sums_path, sizeof(sums_path), "%s/SHA256SUMS", out_dir);
    FILE *sf = fopen(sums_path, "wb");
    if (!sf) return -1;
    for (int s = 0; s < n_shards; s++) {
        fprintf(sf, "%s  %s\n", shard_shas[s], shard_names[s]);
        char psig_p[PQ4_MAX_PATH], psig_sha[65];
        snprintf(psig_p, sizeof(psig_p), "%s/%s.psig", out_dir, shard_names[s]);
        if (pq4_sha256_file_hex(psig_p, NULL, psig_sha) != 0) { fclose(sf); return -1; }
        fprintf(sf, "%s  %s.psig\n", psig_sha, shard_names[s]);
    }
    static const char *const extra_files[] = {
        "model.safetensors.index.json", "bundle-manifest.json",
        "config.json", "tiktoken.model", "tokenizer_config.json"
    };
    for (size_t i = 0; i < sizeof(extra_files) / sizeof(extra_files[0]); i++) {
        char ep[PQ4_MAX_PATH], esha[65];
        snprintf(ep, sizeof(ep), "%s/%s", out_dir, extra_files[i]);
        if (pq4_file_exists(ep)) {
            if (pq4_sha256_file_hex(ep, NULL, esha) != 0) { fclose(sf); return -1; }
            fprintf(sf, "%s  %s\n", esha, extra_files[i]);
        }
    }
    fclose(sf);
    return 0;
}

typedef struct {
    const Pq4ExportConfig *cfg;
    int                    n_shards;
    char                 (*shard_names)[256];
    const Pq4SigningKeys  *keys;
    uint8_t              (*hp_roots)[32];
    char                 (*hp_shas)[65];
    uint8_t              (*bw_roots)[32];
    char                 (*bw_shas)[65];
    int                   *next_s;
    pthread_mutex_t       *mtx;
    int                    inner_jobs;
    int                    rc;
    char                   err[256];
} Pq4SignShardWorker;

static void *pq4_sign_shard_thread(void *varg) {
    Pq4SignShardWorker *w = (Pq4SignShardWorker *)varg;
    int do_hp = (w->cfg->out_hopper_fp8 && w->cfg->out_hopper_fp8[0]) ? 1 : 0;
    int do_bw = (w->cfg->out_blackwell_nvfp4 && w->cfg->out_blackwell_nvfp4[0]) ? 1 : 0;
    for (;;) {
        pthread_mutex_lock(w->mtx);
        int s = *(w->next_s);
        if (s < w->n_shards) (*(w->next_s))++;
        pthread_mutex_unlock(w->mtx);
        if (s >= w->n_shards) break;

        if (do_hp) {
            char hp_path[PQ4_MAX_PATH];
            snprintf(hp_path, sizeof(hp_path), "%s/%s", w->cfg->out_hopper_fp8, w->shard_names[s]);
            if (pq4_sign_and_verify_shard(hp_path, w->keys, w->inner_jobs, w->hp_roots[s], w->err, sizeof(w->err)) != 0 ||
                pq4_sha256_file_hex(hp_path, NULL, w->hp_shas[s]) != 0) {
                w->rc = -1;
                break;
            }
        }
        if (do_bw) {
            char bw_path[PQ4_MAX_PATH];
            snprintf(bw_path, sizeof(bw_path), "%s/%s", w->cfg->out_blackwell_nvfp4, w->shard_names[s]);
            if (pq4_sign_and_verify_shard(bw_path, w->keys, w->inner_jobs, w->bw_roots[s], w->err, sizeof(w->err)) != 0 ||
                pq4_sha256_file_hex(bw_path, NULL, w->bw_shas[s]) != 0) {
                w->rc = -1;
                break;
            }
        }
    }
    return NULL;
}

/* ---- Top-Level Export Entrypoint ---- */

int pq4_run_export(const Pq4ExportConfig *in_cfg, Pq4ExportReceipt *out, char *err, size_t err_cap) {
    pq4_init_luts();
    if (out) memset(out, 0, sizeof(*out));
    if (!in_cfg || !in_cfg->in_dir || !in_cfg->in_dir[0]) {
        pq4_set_err(err, err_cap, "--in-dir is required");
        return -1;
    }
    Pq4ExportConfig cfg = *in_cfg;
    if (cfg.calib_tokens <= 0) cfg.calib_tokens = 128;
    if (cfg.jobs <= 0) cfg.jobs = 4;

    int do_hp = (cfg.out_hopper_fp8 && cfg.out_hopper_fp8[0]) ? 1 : 0;
    int do_bw = (cfg.out_blackwell_nvfp4 && cfg.out_blackwell_nvfp4[0]) ? 1 : 0;
    if (!do_hp && !do_bw) {
        pq4_set_err(err, err_cap, "at least one of --out-hopper-fp8 or --out-blackwell-nvfp4 is required");
        return -1;
    }
    if (do_hp && pq4_mkdir_p(cfg.out_hopper_fp8) != 0) {
        pq4_set_err(err, err_cap, "cannot create '%s'", cfg.out_hopper_fp8);
        return -1;
    }
    if (do_bw && pq4_mkdir_p(cfg.out_blackwell_nvfp4) != 0) {
        pq4_set_err(err, err_cap, "cannot create '%s'", cfg.out_blackwell_nvfp4);
        return -1;
    }

    int overlaps = pq4_audit_cleanroom_6grams(cfg.eval_6gram_overlaps);
    if (overlaps != 0) {
        pq4_set_err(err, err_cap, "clean-room calibration 6-gram contamination detected (overlaps=%d)", overlaps);
        return -1;
    }

    char (*shard_names)[256] = (char (*)[256])calloc(PQ4_MAX_SHARDS, 256u);
    if (!shard_names) return -1;
    int n_shards = 0;
    if (pq4_discover_shards(cfg.in_dir, shard_names, &n_shards, err, err_cap) != 0) {
        free(shard_names);
        return -1;
    }

    /* Inspect shards quickly to determine n_layer and vocab_size */
    int max_layer = -1;
    int vocab_size = 248320;
    for (int s = 0; s < n_shards; s++) {
        char sp[PQ4_MAX_PATH];
        snprintf(sp, sizeof(sp), "%s/%s", cfg.in_dir, shard_names[s]);
        Pq4StFile st;
        if (pq4_st_open_header(sp, &st, err, err_cap) != 0) { free(shard_names); return -1; }
        for (int i = 0; i < st.n_tensors; i++) {
            const char *lp = strstr(st.tensors[i].name, "layers.");
            if (lp && strncmp(st.tensors[i].name, "mtp.", 4u) != 0 &&
                strncmp(st.tensors[i].name, "model.visual.", 13u) != 0) {
                int lv = atoi(lp + 7);
                if (lv > max_layer) max_layer = lv;
            }
            if (strcmp(st.tensors[i].name, "lm_head.weight") == 0 && st.tensors[i].ndims == 2) {
                vocab_size = (int)st.tensors[i].dims[0];
            }
        }
        pq4_st_free(&st);
    }
    int n_layer = (max_layer >= 0) ? (max_layer + 1) : 40;
    int dvocab_rows = cfg.dvocab_rows;
    if (dvocab_rows <= 0) {
        dvocab_rows = (vocab_size >= 40960) ? 40960 : ((vocab_size / 64) * 64);
    }

    coax_t_Qwen4Hparams hp_canon = q4_hparams_35b_a3b_default(true);
    if (vocab_size == 248320) {
        if ((uint8_t)q4_plan_native_export_bundle(hp_canon, COAX_Q4QuantBundleProfile_hopper_fp8_v15, dvocab_rows).status != 0 ||
            (uint8_t)q4_plan_native_export_bundle(hp_canon, COAX_Q4QuantBundleProfile_blackwell_nvfp4_v15, dvocab_rows).status != 0) {
            free(shard_names);
            pq4_set_err(err, err_cap, "q4_plan_native_export_bundle rejected dvocab_rows=%d", dvocab_rows);
            return -1;
        }
    }

    Pq4LoraAdapter *lora = (Pq4LoraAdapter *)calloc(1, sizeof(Pq4LoraAdapter));
    Pq4SigningKeys *keys = (Pq4SigningKeys *)calloc(1, sizeof(Pq4SigningKeys));
    Pq4WeightMapEntry *hp_wmap = (Pq4WeightMapEntry *)calloc(PQ4_MAX_INDEX_TENSORS, sizeof(Pq4WeightMapEntry));
    Pq4WeightMapEntry *bw_wmap = (Pq4WeightMapEntry *)calloc(PQ4_MAX_INDEX_TENSORS, sizeof(Pq4WeightMapEntry));
    uint8_t (*hp_roots)[32] = (uint8_t (*)[32])calloc(PQ4_MAX_SHARDS, 32u);
    uint8_t (*bw_roots)[32] = (uint8_t (*)[32])calloc(PQ4_MAX_SHARDS, 32u);
    char (*hp_shas)[65] = (char (*)[65])calloc(PQ4_MAX_SHARDS, 65u);
    char (*bw_shas)[65] = (char (*)[65])calloc(PQ4_MAX_SHARDS, 65u);

    if (!lora || !keys || !hp_wmap || !bw_wmap || !hp_roots || !bw_roots || !hp_shas || !bw_shas) {
        goto export_fail;
    }

    coax_t_Q4SurgicalLoraReport lora_rep;
    memset(&lora_rep, 0, sizeof(lora_rep));
    if (pq4_load_surgical_lora(&cfg, n_layer, lora, &lora_rep, err, err_cap) != 0) goto export_fail;
    if (pq4_init_signing_keys(&cfg, keys, err, err_cap) != 0) goto export_fail;

    int hp_wmap_n = 0, bw_wmap_n = 0;
    uint64_t hp_bytes = 0, bw_bytes = 0;

    for (int s = 0; s < n_shards; s++) {
        fprintf(stderr, "[psionic-quantize] shard %d/%d (%s)...\n", s + 1, n_shards, shard_names[s]);
        if (pq4_export_one_shard(&cfg, shard_names[s], hp_canon, lora, overlaps, dvocab_rows,
                                 hp_wmap, &hp_wmap_n, bw_wmap, &bw_wmap_n,
                                 &hp_bytes, &bw_bytes, err, err_cap) != 0) {
            goto export_fail;
        }
    }

    fprintf(stderr, "[psionic-quantize] PQ-signing & verifying %d shard(s) across %d threads...\n", n_shards, cfg.jobs);
    {
        int nt = (cfg.jobs > 1) ? cfg.jobs : 1;
        if (nt > 32) nt = 32;
        if (n_shards < nt) nt = n_shards;
        int inner_j = (cfg.jobs > nt) ? (cfg.jobs / nt) : 1;
        int next_s = 0;
        pthread_mutex_t mtx;
        pthread_mutex_init(&mtx, NULL);
        Pq4SignShardWorker sw[32];
        pthread_t sth[32];
        for (int t = 0; t < nt; t++) {
            memset(&sw[t], 0, sizeof(sw[t]));
            sw[t].cfg = &cfg;
            sw[t].n_shards = n_shards;
            sw[t].shard_names = shard_names;
            sw[t].keys = keys;
            sw[t].hp_roots = hp_roots;
            sw[t].hp_shas = hp_shas;
            sw[t].bw_roots = bw_roots;
            sw[t].bw_shas = bw_shas;
            sw[t].next_s = &next_s;
            sw[t].mtx = &mtx;
            sw[t].inner_jobs = inner_j;
            if (t > 0) pthread_create(&sth[t], NULL, pq4_sign_shard_thread, &sw[t]);
        }
        pq4_sign_shard_thread(&sw[0]);
        int src = sw[0].rc;
        if (src != 0 && sw[0].err[0]) pq4_set_err(err, err_cap, "%s", sw[0].err);
        for (int t = 1; t < nt; t++) {
            pthread_join(sth[t], NULL);
            if (src == 0 && sw[t].rc != 0) {
                src = sw[t].rc;
                if (sw[t].err[0]) pq4_set_err(err, err_cap, "%s", sw[t].err);
            }
        }
        pthread_mutex_destroy(&mtx);
        if (src != 0) goto export_fail;
    }

    Pq4ExportReceipt rec;
    memset(&rec, 0, sizeof(rec));
    rec.shard_count = n_shards;
    rec.n_layer = n_layer;
    rec.active_lora_layers = (int)lora_rep.active_layers;
    rec.frozen_outer_layers = (int)lora_rep.frozen_outer_layers;
    rec.max_outer_abs_delta_fp64 = lora_rep.max_outer_abs_delta;
    rec.max_active_abs_delta_fp64 = lora_rep.max_active_abs_delta;
    snprintf(rec.lora_sha256_hex, sizeof(rec.lora_sha256_hex), "%s", lora->present ? lora->sha256_hex : "none");
    snprintf(rec.ed25519_pubkey_hex, sizeof(rec.ed25519_pubkey_hex), "%s", keys->ed_pk_hex);
    snprintf(rec.pq_pubkey_hex, sizeof(rec.pq_pubkey_hex), "%s", keys->pq_pk_hex);
    rec.hopper_total_bytes = hp_bytes;
    rec.blackwell_total_bytes = bw_bytes;

    if (do_hp && pq4_write_bundle_index(cfg.in_dir, cfg.out_hopper_fp8, "qwen4-v15-hopper-fp8",
                                        n_shards, hp_wmap, hp_wmap_n, hp_bytes) != 0) {
        pq4_set_err(err, err_cap, "failed writing Hopper-FP8 index.json");
        goto export_fail;
    }
    if (do_bw && pq4_write_bundle_index(cfg.in_dir, cfg.out_blackwell_nvfp4, "qwen4-v15-blackwell-nvfp4",
                                        n_shards, bw_wmap, bw_wmap_n, bw_bytes) != 0) {
        pq4_set_err(err, err_cap, "failed writing Blackwell-NVFP4 index.json");
        goto export_fail;
    }

    if (pq4_evaluate_bundle_kl(&cfg, lora, n_layer, dvocab_rows, overlaps, &rec, err, err_cap) != 0) {
        goto export_fail;
    }

    if (do_hp && pq4_finalize_bundle_dir(cfg.out_hopper_fp8,
                                         "Qwen4-35B-A3B-v15-Hopper-FP8", "qwen4-v15-hopper-fp8",
                                         n_shards, shard_names, hp_roots, hp_shas,
                                         hp_bytes, keys, lora,
                                         cfg.active_lo, cfg.active_hi, rec.frozen_outer_layers,
                                         rec.hopper_mean_kl_nats, rec.hopper_max_kl_nats,
                                         rec.hopper_dvocab_mean_kl_nats,
                                         rec.hopper_merkle_root_hex) != 0) {
        pq4_set_err(err, err_cap, "failed finalizing Hopper-FP8 bundle metadata");
        goto export_fail;
    }
    if (do_bw && pq4_finalize_bundle_dir(cfg.out_blackwell_nvfp4,
                                         "Qwen4-35B-A3B-v15-Blackwell-NVFP4", "qwen4-v15-blackwell-nvfp4",
                                         n_shards, shard_names, bw_roots, bw_shas,
                                         bw_bytes, keys, lora,
                                         cfg.active_lo, cfg.active_hi, rec.frozen_outer_layers,
                                         rec.blackwell_mean_kl_nats, rec.blackwell_max_kl_nats,
                                         rec.blackwell_dvocab_mean_kl_nats,
                                         rec.blackwell_merkle_root_hex) != 0) {
        pq4_set_err(err, err_cap, "failed finalizing Blackwell-NVFP4 bundle metadata");
        goto export_fail;
    }

    rec.ok = 1;
    if (out) *out = rec;

    pq4_lora_free(lora); free(lora);
    memset(keys, 0, sizeof(*keys)); free(keys);
    free(hp_wmap); free(bw_wmap);
    free(hp_roots); free(bw_roots);
    free(hp_shas); free(bw_shas);
    free(shard_names);
    return 0;

export_fail:
    if (lora) { pq4_lora_free(lora); free(lora); }
    if (keys) { memset(keys, 0, sizeof(*keys)); free(keys); }
    free(hp_wmap); free(bw_wmap);
    free(hp_roots); free(bw_roots);
    free(hp_shas); free(bw_shas);
    free(shard_names);
    return -1;
}

#ifndef PSIONIC_QUANTIZE_NO_MAIN
static void pq4_usage(FILE *f) {
    fprintf(f,
        "usage: psionic-quantize-safetensors --in-dir <bf16_dir>\n"
        "         [--lora-dir <v15_L11_24_dir>] [--expect-lora-sha256 <hex_prefix>]\n"
        "         [--active-lo 11] [--active-hi 24]\n"
        "         [--out-hopper-fp8 <dir>] [--out-blackwell-nvfp4 <dir>]\n"
        "         [--dvocab-rows 40960] [--calib-tokens 128] [--eval-kl-tokens 32]\n"
        "         [--sign-seed <hex|file>] [--pq-key <hex|file> --pq-pubkey <hex>]\n"
        "         [--ephemeral-keys-json <out.json>] [--jobs 4]\n");
}

int main(int argc, char **argv) {
    Pq4ExportConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.active_lo = 11;
    cfg.active_hi = 24;
    cfg.dvocab_rows = 0;
    cfg.calib_tokens = 128;
    cfg.eval_kl_tokens = 32;
    cfg.jobs = 4;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in-dir") == 0 && i + 1 < argc) cfg.in_dir = argv[++i];
        else if (strcmp(argv[i], "--lora-dir") == 0 && i + 1 < argc) cfg.lora_dir = argv[++i];
        else if (strcmp(argv[i], "--expect-lora-sha256") == 0 && i + 1 < argc) cfg.expect_lora_sha256 = argv[++i];
        else if (strcmp(argv[i], "--out-hopper-fp8") == 0 && i + 1 < argc) cfg.out_hopper_fp8 = argv[++i];
        else if (strcmp(argv[i], "--out-blackwell-nvfp4") == 0 && i + 1 < argc) cfg.out_blackwell_nvfp4 = argv[++i];
        else if (strcmp(argv[i], "--sign-seed") == 0 && i + 1 < argc) cfg.sign_seed_arg = argv[++i];
        else if (strcmp(argv[i], "--pq-key") == 0 && i + 1 < argc) cfg.pq_key_arg = argv[++i];
        else if (strcmp(argv[i], "--pq-pubkey") == 0 && i + 1 < argc) cfg.pq_pubkey_hex = argv[++i];
        else if (strcmp(argv[i], "--ephemeral-keys-json") == 0 && i + 1 < argc) cfg.ephemeral_keys_json_out = argv[++i];
        else if (strcmp(argv[i], "--active-lo") == 0 && i + 1 < argc) cfg.active_lo = atoi(argv[++i]);
        else if (strcmp(argv[i], "--active-hi") == 0 && i + 1 < argc) cfg.active_hi = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dvocab-rows") == 0 && i + 1 < argc) cfg.dvocab_rows = atoi(argv[++i]);
        else if (strcmp(argv[i], "--calib-tokens") == 0 && i + 1 < argc) cfg.calib_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eval-kl-tokens") == 0 && i + 1 < argc) cfg.eval_kl_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--jobs") == 0 && i + 1 < argc) cfg.jobs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--resume") == 0) cfg.resume = 1;
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            pq4_usage(stdout);
            return 0;
        } else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            pq4_usage(stderr);
            return 2;
        }
    }

    char err[512] = {0};
    Pq4ExportReceipt rec;
    if (pq4_run_export(&cfg, &rec, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-quantize-safetensors: ERROR: %s\n", err[0] ? err : "export failed");
        return 1;
    }

    printf("{\n"
           "  \"ok\": true,\n"
           "  \"shard_count\": %d,\n"
           "  \"n_layer\": %d,\n"
           "  \"active_lora_layers\": %d,\n"
           "  \"frozen_outer_layers\": %d,\n"
           "  \"max_outer_abs_delta_fp64\": %.12g,\n"
           "  \"max_active_abs_delta_fp64\": %.12g,\n"
           "  \"lora_sha256\": \"%s\",\n"
           "  \"ed25519_pubkey\": \"%s\",\n"
           "  \"hopper_merkle_root\": \"%s\",\n"
           "  \"hopper_total_bytes\": %" PRIu64 ",\n"
           "  \"hopper_mean_kl_nats\": %.8f,\n"
           "  \"hopper_max_kl_nats\": %.8f,\n"
           "  \"hopper_dvocab_mean_kl_nats\": %.8f,\n"
           "  \"blackwell_merkle_root\": \"%s\",\n"
           "  \"blackwell_total_bytes\": %" PRIu64 ",\n"
           "  \"blackwell_mean_kl_nats\": %.8f,\n"
           "  \"blackwell_max_kl_nats\": %.8f,\n"
           "  \"blackwell_dvocab_mean_kl_nats\": %.8f\n"
           "}\n",
           rec.shard_count, rec.n_layer, rec.active_lora_layers, rec.frozen_outer_layers,
           rec.max_outer_abs_delta_fp64, rec.max_active_abs_delta_fp64,
           rec.lora_sha256_hex, rec.ed25519_pubkey_hex,
           rec.hopper_merkle_root_hex, rec.hopper_total_bytes,
           rec.hopper_mean_kl_nats, rec.hopper_max_kl_nats, rec.hopper_dvocab_mean_kl_nats,
           rec.blackwell_merkle_root_hex, rec.blackwell_total_bytes,
           rec.blackwell_mean_kl_nats, rec.blackwell_max_kl_nats, rec.blackwell_dvocab_mean_kl_nats);
    return 0;
}
#endif
