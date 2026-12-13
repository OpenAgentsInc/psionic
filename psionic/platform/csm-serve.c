/* Firm reason: 5 (resident localhost HTTP/JSON sidecar & CLI for Psionic CSM-1B + Mimi 24 kHz + Smart Turn v3.2). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif
#define _POSIX_C_SOURCE 200809L

#include "csm-engine.h"
#include "csm-coax.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <libgen.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static _Atomic int g_active_clients = 0;
static _Atomic int g_active_ws = 0;
static int g_max_ws = 32;
static int g_batch_wait_ms = 15;
static int g_max_batch = 8;
static char g_zone[64] = "us-central1-a";

static double mono_ms(void);

/* ---- 15 ms Mimi/SNAC Dynamic Codec Micro-Batcher (IE-15) ---- */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             queued;
    uint64_t        epoch;
    uint64_t        total_flushes;
    uint64_t        total_batched_frames;
    double          last_wait_ms;
} CsmMicroBatcher;

static CsmMicroBatcher g_microbatch = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
    .queued = 0,
    .epoch = 0,
    .total_flushes = 0,
    .total_batched_frames = 0,
    .last_wait_ms = 0.0
};

/* Accumulate up to g_max_batch (8) concurrent codec frames or flush at g_batch_wait_ms (<= 15 ms).
   Skips artificial timer wait on chunk 0 (TTFB critical path) or when <= 1 WebSocket stream is active. */
static int csm_microbatch_acquire(int is_first_chunk, double *out_wait_ms) {
    double t0 = mono_ms();
    if (is_first_chunk || atomic_load_explicit(&g_active_ws, memory_order_relaxed) <= 1) {
        pthread_mutex_lock(&g_microbatch.mu);
        g_microbatch.total_flushes++;
        g_microbatch.total_batched_frames++;
        g_microbatch.last_wait_ms = 0.0;
        pthread_mutex_unlock(&g_microbatch.mu);
        if (out_wait_ms) *out_wait_ms = 0.0;
        return 1;
    }
    pthread_mutex_lock(&g_microbatch.mu);
    uint64_t my_epoch = g_microbatch.epoch;
    g_microbatch.queued++;
    int batch_sz = g_microbatch.queued;
    int target_b = atomic_load_explicit(&g_active_ws, memory_order_relaxed);
    if (target_b > g_max_batch) target_b = g_max_batch;
    if (g_microbatch.queued >= target_b) {
        g_microbatch.epoch++;
        g_microbatch.total_flushes++;
        g_microbatch.total_batched_frames += (uint64_t)g_microbatch.queued;
        g_microbatch.queued = 0;
        g_microbatch.last_wait_ms = mono_ms() - t0;
        pthread_cond_broadcast(&g_microbatch.cv);
        pthread_mutex_unlock(&g_microbatch.mu);
        if (out_wait_ms) *out_wait_ms = g_microbatch.last_wait_ms;
        return batch_sz;
    }

    int wait_ms = g_batch_wait_ms;
    if (wait_ms < 1) wait_ms = 1;
    if (wait_ms > 4) wait_ms = 4;

    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_nsec += (long)wait_ms * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec += ts.tv_nsec / 1000000000L;
        ts.tv_nsec %= 1000000000L;
    }

    while (g_microbatch.epoch == my_epoch && !g_stop) {
        int rc = pthread_cond_timedwait(&g_microbatch.cv, &g_microbatch.mu, &ts);
        if (rc == ETIMEDOUT) {
            if (g_microbatch.epoch == my_epoch && g_microbatch.queued > 0) {
                batch_sz = g_microbatch.queued;
                g_microbatch.epoch++;
                g_microbatch.total_flushes++;
                g_microbatch.total_batched_frames += (uint64_t)g_microbatch.queued;
                g_microbatch.queued = 0;
                g_microbatch.last_wait_ms = mono_ms() - t0;
                pthread_cond_broadcast(&g_microbatch.cv);
            }
            break;
        }
    }
    double waited = mono_ms() - t0;
    pthread_mutex_unlock(&g_microbatch.mu);
    if (out_wait_ms) *out_wait_ms = waited;
    return batch_sz;
}

/* ---- Minimal RFC 6455 SHA-1 + WebSocket Framing (Zero External Deps) ---- */
static void ws_sha1(const uint8_t *data, size_t len, uint8_t out[20]) {
    uint32_t h0 = 0x67452301u, h1 = 0xEFCDAB89u, h2 = 0x98BADCFEu, h3 = 0x10325476u, h4 = 0xC3D2E1F0u;
    size_t ml = len + 1;
    size_t padded = ((ml + 8 + 63) / 64) * 64;
    uint8_t *buf = (uint8_t *)calloc(padded, 1);
    if (!buf) { memset(out, 0, 20); return; }
    memcpy(buf, data, len);
    buf[len] = 0x80u;
    uint64_t bits = (uint64_t)len * 8u;
    for (int i = 0; i < 8; i++) buf[padded - 8 + i] = (uint8_t)((bits >> ((7 - i) * 8)) & 0xffu);
    for (size_t off = 0; off < padded; off += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)buf[off + i * 4] << 24) | ((uint32_t)buf[off + i * 4 + 1] << 16) |
                   ((uint32_t)buf[off + i * 4 + 2] << 8) | ((uint32_t)buf[off + i * 4 + 3]);
        }
        for (int i = 16; i < 80; i++) {
            uint32_t x = w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16];
            w[i] = (x << 1) | (x >> 31);
        }
        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; i++) {
            uint32_t f, k;
            if (i < 20)      { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d;            k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
            else             { f = b ^ c ^ d;            k = 0xCA62C1D6u; }
            uint32_t temp = ((a << 5) | (a >> 27)) + f + e + k + w[i];
            e = d; d = c; c = (b << 30) | (b >> 2); b = a; a = temp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }
    free(buf);
    uint32_t hs[5] = { h0, h1, h2, h3, h4 };
    for (int i = 0; i < 5; i++) {
        out[i * 4]     = (uint8_t)((hs[i] >> 24) & 0xffu);
        out[i * 4 + 1] = (uint8_t)((hs[i] >> 16) & 0xffu);
        out[i * 4 + 2] = (uint8_t)((hs[i] >> 8) & 0xffu);
        out[i * 4 + 3] = (uint8_t)(hs[i] & 0xffu);
    }
}

static void on_sig(int sig) {
    (void)sig;
    g_stop = 1;
}

static double mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ---- Growable string buffer & JSON helpers ---- */
typedef struct {
    char *data;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_append(StrBuf *b, const char *s, size_t n) {
    if (b->len + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 1024;
        while (nc < b->len + n + 1) nc *= 2;
        b->data = (char *)realloc(b->data, nc);
        b->cap = nc;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sb_adds(StrBuf *b, const char *s) { sb_append(b, s, strlen(s)); }

static void sb_addf(StrBuf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need > 0) {
        if (b->len + (size_t)need + 1 > b->cap) {
            size_t nc = b->cap ? b->cap * 2 : 1024;
            while (nc < b->len + (size_t)need + 1) nc *= 2;
            b->data = (char *)realloc(b->data, nc);
            b->cap = nc;
        }
        vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap2);
        b->len += (size_t)need;
    }
    va_end(ap2);
}

static void sb_json_str(StrBuf *b, const char *s) {
    sb_adds(b, "\"");
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            if (*p == '"') sb_adds(b, "\\\"");
            else if (*p == '\\') sb_adds(b, "\\\\");
            else if (*p == '\n') sb_adds(b, "\\n");
            else if (*p == '\r') sb_adds(b, "\\r");
            else if (*p == '\t') sb_adds(b, "\\t");
            else if (*p < 0x20) sb_addf(b, "\\u%04x", (unsigned)*p);
            else sb_append(b, (const char *)p, 1);
        }
    }
    sb_adds(b, "\"");
}

static const char *j_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *j_skip(const char *p, const char *end) {
    p = j_ws(p, end);
    if (p >= end) return end;
    if (*p == '"') {
        p++;
        while (p < end && *p != '"') { if (*p == '\\' && p + 1 < end) p++; p++; }
        return (p < end) ? p + 1 : end;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') { p = j_skip(p, end); continue; }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return p;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static char *j_decode_str(const char *p, const char *end, const char **next_out) {
    p = j_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    StrBuf sb = {0};
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) {
            char e = *p++;
            if (e == 'n') c = '\n';
            else if (e == 'r') c = '\r';
            else if (e == 't') c = '\t';
            else if (e == '"' || e == '\\' || e == '/') c = e;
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
                if (cp < 0x80) { char ch = (char)cp; sb_append(&sb, &ch, 1); }
                else if (cp < 0x800) {
                    char u[2] = { (char)(0xC0 | (cp >> 6)), (char)(0x80 | (cp & 0x3F)) };
                    sb_append(&sb, u, 2);
                } else {
                    char u[3] = { (char)(0xE0 | (cp >> 12)), (char)(0x80 | ((cp >> 6) & 0x3F)), (char)(0x80 | (cp & 0x3F)) };
                    sb_append(&sb, u, 3);
                }
                continue;
            } else c = e;
        }
        sb_append(&sb, &c, 1);
    }
    if (p < end && *p == '"') p++;
    if (next_out) *next_out = p;
    if (!sb.data) { sb.data = (char *)calloc(1, 1); }
    return sb.data;
}

/* Locate raw value slice [v0, v1) for top-level key in a JSON object [obj, end). */
static int j_obj_get(const char *obj, const char *end, const char *key, const char **v0, const char **v1) {
    const char *p = j_ws(obj, end);
    if (p >= end || *p != '{') return 0;
    p = j_ws(p + 1, end);
    while (p < end && *p != '}') {
        const char *after_k = NULL;
        char *k = j_decode_str(p, end, &after_k);
        if (!k) return 0;
        p = j_ws(after_k, end);
        if (p >= end || *p != ':') { free(k); return 0; }
        p = j_ws(p + 1, end);
        const char *vs = p;
        const char *ve = j_skip(p, end);
        int hit = (strcmp(k, key) == 0);
        free(k);
        if (hit) { *v0 = vs; *v1 = ve; return 1; }
        p = j_ws(ve, end);
        if (p < end && *p == ',') p = j_ws(p + 1, end);
    }
    return 0;
}

static char *j_get_str(const char *obj, const char *end, const char *key) {
    const char *v0 = NULL, *v1 = NULL;
    if (!j_obj_get(obj, end, key, &v0, &v1) || v0 >= v1 || *v0 != '"') return NULL;
    return j_decode_str(v0, v1, NULL);
}

static double j_get_num(const char *obj, const char *end, const char *key, double def) {
    const char *v0 = NULL, *v1 = NULL;
    if (!j_obj_get(obj, end, key, &v0, &v1) || v0 >= v1) return def;
    if (*v0 == '-' || (*v0 >= '0' && *v0 <= '9')) return strtod(v0, NULL);
    return def;
}

static float j_get_scale_f32(const char *obj, const char *end, const char *key, float def) {
    const char *v0 = NULL, *v1 = NULL;
    if (!j_obj_get(obj, end, key, &v0, &v1) || v0 >= v1) return def;
    if (*v0 == '-' || (*v0 >= '0' && *v0 <= '9')) return (float)strtod(v0, NULL);
    if (v1 - v0 >= 4 && memcmp(v0, "null", 4) == 0) return NAN;
    if (*v0 == '"') {
        char *s = j_decode_str(v0, v1, NULL);
        if (!s) return NAN;
        float out = NAN;
        if (strcasecmp(s, "nan") == 0 || strcasecmp(s, "inf") == 0 || strcasecmp(s, "-inf") == 0 || strcasecmp(s, "infinity") == 0) {
            out = NAN;
        } else if (s[0] == '-' || (s[0] >= '0' && s[0] <= '9')) {
            out = (float)strtod(s, NULL);
        }
        free(s);
        return out;
    }
    return NAN;
}

static int j_get_bool(const char *obj, const char *end, const char *key, int def) {
    const char *v0 = NULL, *v1 = NULL;
    if (!j_obj_get(obj, end, key, &v0, &v1) || v0 >= v1) return def;
    if (v1 - v0 >= 4 && memcmp(v0, "true", 4) == 0) return 1;
    if (v1 - v0 >= 5 && memcmp(v0, "false", 5) == 0) return 0;
    return def;
}

static int j_parse_f32_token(const char *v0, const char *v1, float *out) {
    v0 = j_ws(v0, v1);
    if (v0 >= v1) return -1;
    if (*v0 == '-' || (*v0 >= '0' && *v0 <= '9')) {
        char *ep = NULL;
        double val = strtod(v0, &ep);
        if (!ep || ep == v0 || isnan(val) || isinf(val)) return -1;
        *out = (float)val;
        return 0;
    }
    if (*v0 == '"') {
        char *s = j_decode_str(v0, v1, NULL);
        if (!s) return -1;
        int rc = -1;
        if (s[0] == '-' || (s[0] >= '0' && s[0] <= '9')) {
            char *ep = NULL;
            double val = strtod(s, &ep);
            if (ep && ep != s && *ep == '\0' && !isnan(val) && !isinf(val)) {
                *out = (float)val;
                rc = 0;
            }
        }
        free(s);
        return rc;
    }
    return -1;
}

/* Parse optional persona_scales: [c0, c1, c2, c3] or named keys.
   Returns: 0 = not present, 1 = parsed cleanly, -1 = malformed or NaN/Inf. */
static int j_get_persona_scales(const char *obj, const char *end, float out[CSM_PERSONA_COUNT]) {
    const char *v0 = NULL, *v1 = NULL;
    if (j_obj_get(obj, end, "persona_scales", &v0, &v1)) {
        v0 = j_ws(v0, v1);
        if (v0 >= v1 || *v0 != '[') return -1;
        const char *p = j_ws(v0 + 1, v1);
        int idx = 0;
        while (p < v1 && *p != ']') {
            if (idx >= CSM_PERSONA_COUNT) return -1;
            const char *ev = j_skip(p, v1);
            if (j_parse_f32_token(p, ev, &out[idx]) != 0) return -1;
            idx++;
            p = j_ws(ev, v1);
            if (p < v1 && *p == ',') p = j_ws(p + 1, v1);
        }
        return (idx == CSM_PERSONA_COUNT) ? 1 : -1;
    }
    static const char *kNames[CSM_PERSONA_COUNT] = {
        "v_deadpan_wit", "v_late_night_warmth", "v_conviction", "v_energy"
    };
    int any = 0;
    for (int i = 0; i < CSM_PERSONA_COUNT; i++) out[i] = 0.0f;
    for (int i = 0; i < CSM_PERSONA_COUNT; i++) {
        if (j_obj_get(obj, end, kNames[i], &v0, &v1)) {
            if (j_parse_f32_token(v0, v1, &out[i]) != 0) return -1;
            any = 1;
        }
    }
    return any;
}

static char *b64_encode(const uint8_t *data, size_t len, size_t *out_len) {
    static const char A[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t n = ((len + 2) / 3) * 4;
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t j = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = ((uint32_t)data[i]) << 16;
        if (i + 1 < len) v |= ((uint32_t)data[i + 1]) << 8;
        if (i + 2 < len) v |= (uint32_t)data[i + 2];
        out[j++] = A[(v >> 18) & 63];
        out[j++] = A[(v >> 12) & 63];
        out[j++] = (i + 1 < len) ? A[(v >> 6) & 63] : '=';
        out[j++] = (i + 2 < len) ? A[v & 63] : '=';
    }
    out[j] = '\0';
    if (out_len) *out_len = j;
    return out;
}

/* Base64 decoder (for audio_base64 in segments[] and /v1/smart-turn) */
static uint8_t *b64_decode(const char *s, size_t len, size_t *out_len) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    uint8_t *out = (uint8_t *)malloc((len * 3) / 4 + 4);
    if (!out) return NULL;
    size_t n = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < len; i++) {
        int8_t v = T[(uint8_t)s[i]];
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[n++] = (uint8_t)((acc >> bits) & 0xffu);
        }
    }
    *out_len = n;
    return out;
}

static uint8_t *read_file_all(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 64 * 1024 * 1024) { fclose(fp); return NULL; }
    uint8_t *b = (uint8_t *)malloc((size_t)sz);
    if (!b || fread(b, 1, (size_t)sz, fp) != (size_t)sz) { free(b); fclose(fp); return NULL; }
    fclose(fp);
    *out_len = (size_t)sz;
    return b;
}

/* ---- HTTP Socket I/O ---- */
static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t w = send(fd, p, len, 0);
        if (w <= 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += w;
        len -= (size_t)w;
    }
    return 0;
}

static void send_json(int fd, int code, const char *status, const char *body, size_t len) {
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        code, status, len);
    write_all(fd, hdr, (size_t)hl);
    if (len > 0) write_all(fd, body, len);
}

static void send_err(int fd, int code, const char *status, const char *msg) {
    StrBuf sb = {0};
    sb_adds(&sb, "{\"ok\":false,\"error\":");
    sb_json_str(&sb, msg ? msg : "error");
    sb_adds(&sb, "}");
    send_json(fd, code, status, sb.data, sb.len);
    free(sb.data);
}

static int send_chunk(int fd, const void *data, size_t len) {
    if (len == 0) return 0;
    char chdr[32];
    int hl = snprintf(chdr, sizeof(chdr), "%zx\r\n", len);
    if (write_all(fd, chdr, (size_t)hl) != 0) return -1;
    if (write_all(fd, data, len) != 0) return -1;
    if (write_all(fd, "\r\n", 2) != 0) return -1;
    return 0;
}

typedef struct {
    int fd;
    int header_sent;
    double disconnect_ms;
} StreamCtx;

static int socket_peer_disconnected(void *ctx_v) {
    StreamCtx *sc = (StreamCtx *)ctx_v;
    struct pollfd pfd;
    pfd.fd = sc->fd;
    pfd.events = POLLIN | POLLHUP | POLLERR;
    pfd.revents = 0;
    if (poll(&pfd, 1, 0) > 0) {
        if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) {
            if (sc->disconnect_ms == 0.0) sc->disconnect_ms = mono_ms();
            return 1;
        }
        if (pfd.revents & POLLIN) {
            char peek = 0;
            ssize_t r = recv(sc->fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                if (sc->disconnect_ms == 0.0) sc->disconnect_ms = mono_ms();
                return 1;
            }
        }
    }
    return 0;
}

static int speak_stream_cb(const float *pcm, size_t n, int frame_idx, void *ctx_v) {
    (void)frame_idx;
    StreamCtx *sc = (StreamCtx *)ctx_v;
    if (!sc->header_sent) {
        const char *http_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: audio/wav\r\n"
            "Transfer-Encoding: chunked\r\n"
            "X-Psionic-Model: csm-1b\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (write_all(sc->fd, http_hdr, strlen(http_hdr)) != 0) return -1;
        uint8_t whdr[44];
        csm_wav_write_header(whdr, 0xFFFFFFFFu, 24000);
        if (send_chunk(sc->fd, whdr, 44) != 0) return -1;
        sc->header_sent = 1;
    }
    uint8_t *pcm16 = (uint8_t *)malloc(n * 2u);
    if (!pcm16) return -1;
    for (size_t i = 0; i < n; i++) {
        float s = pcm[i];
        if (s > 1.0f) s = 1.0f;
        if (s < -1.0f) s = -1.0f;
        int v = (s < 0.0f) ? (int)lrintf(s * 32768.0f) : (int)lrintf(s * 32767.0f);
        if (v < -32768) v = -32768;
        if (v > 32767) v = 32767;
        pcm16[i * 2]     = (uint8_t)(v & 0xff);
        pcm16[i * 2 + 1] = (uint8_t)((v >> 8) & 0xff);
    }
    int rc = send_chunk(sc->fd, pcm16, n * 2u);
    free(pcm16);
    return rc;
}

/* ---- Route Handlers ---- */

static void handle_health(CsmEngine *eng, int fd) {
    CsmEngineInfo info;
    csm_engine_get_info(eng, &info);
    StrBuf sb = {0};
    sb_adds(&sb, "{\"ok\":true,\"status\":\"ready\",\"model\":\"csm-1b\",\"backend\":");
    sb_json_str(&sb, info.backend[0] ? info.backend : "metal");
    sb_adds(&sb, ",\"device\":");
    sb_json_str(&sb, info.device_name);
    sb_adds(&sb, ",\"weight_dtype\":");
    sb_json_str(&sb, info.weight_dtype[0] ? info.weight_dtype : "q8_0");
    sb_adds(&sb, ",\"kv_dtype\":");
    sb_json_str(&sb, info.kv_dtype[0] ? info.kv_dtype : "f32");
    sb_addf(&sb,
        ",\"loaded\":%s,\"mimi_loaded\":%s,\"smart_turn_loaded\":%s"
        ",\"weight_bytes\":%zu,\"resident_bytes\":%zu,\"mem_mb\":%.2f"
        ",\"kv_slot_bytes\":%zu,\"max_slots\":%d,\"active_slots\":%d,\"underruns_total\":%llu"
        ",\"ttfa_ms\":%.2f,\"rtf\":%.4f"
        ",\"completed_speaks\":%llu,\"aborted_speaks\":%llu"
        ",\"active_lora_id\":",
        info.loaded ? "true" : "false",
        info.mimi_loaded ? "true" : "false",
        info.smart_turn_loaded ? "true" : "false",
        info.weight_bytes, info.resident_bytes, info.mem_mb,
        info.kv_slot_bytes, info.max_slots, info.active_slots,
        (unsigned long long)info.underruns_total,
        info.ttfa_ms, info.rtf,
        (unsigned long long)info.completed_speaks,
        (unsigned long long)info.aborted_speaks);
    if (info.active_lora_id[0]) sb_json_str(&sb, info.active_lora_id); else sb_adds(&sb, "null");
    sb_adds(&sb, ",\"active_lora_path\":");
    if (info.active_lora_path[0]) sb_json_str(&sb, info.active_lora_path); else sb_adds(&sb, "null");
    sb_addf(&sb, ",\"active_lora_scale\":%.4f,\"lora_pairs\":%d,\"cached_prompts\":%d"
            ",\"persona_scales\":[%.4f,%.4f,%.4f,%.4f]"
            ",\"persona_loaded_mask\":%d,\"abliterate_scale\":%.4f,\"abliterate_loaded\":%s"
            ",\"steering_bundle_id\":",
            (double)info.active_lora_scale, info.lora_pairs, info.cached_prompts,
            (double)info.persona_scales[0], (double)info.persona_scales[1],
            (double)info.persona_scales[2], (double)info.persona_scales[3],
            info.persona_loaded_mask, (double)info.abliterate_scale,
            info.abliterate_loaded ? "true" : "false");
    if (info.steering_bundle_id[0]) sb_json_str(&sb, info.steering_bundle_id); else sb_adds(&sb, "null");
    pthread_mutex_lock(&g_microbatch.mu);
    unsigned long long mb_flushes = (unsigned long long)g_microbatch.total_flushes;
    unsigned long long mb_frames = (unsigned long long)g_microbatch.total_batched_frames;
    double mb_wait = g_microbatch.last_wait_ms;
    pthread_mutex_unlock(&g_microbatch.mu);
    sb_adds(&sb, ",\"zone\":");
    sb_json_str(&sb, g_zone);
    sb_addf(&sb,
        ",\"batch_wait_ms\":%d,\"max_batch\":%d,\"active_ws\":%d,\"max_ws\":%d"
        ",\"microbatch_flushes\":%llu,\"microbatch_frames\":%llu,\"last_batch_wait_ms\":%.3f"
        ",\"ws_endpoint\":\"/v1/ws/speak\"}",
        g_batch_wait_ms, g_max_batch,
        atomic_load_explicit(&g_active_ws, memory_order_acquire), g_max_ws,
        mb_flushes, mb_frames, mb_wait);
    send_json(fd, 200, "OK", sb.data, sb.len);
    free(sb.data);
}

static void handle_metrics(CsmEngine *eng, int fd) {
    CsmEngineInfo info;
    csm_engine_get_info(eng, &info);
    StrBuf sb = {0};
    sb_addf(&sb,
        "# TYPE psionic_csm_weight_bytes gauge\n"
        "psionic_csm_weight_bytes{weight_dtype=\"%s\"} %zu\n"
        "# TYPE psionic_csm_kv_slot_bytes gauge\n"
        "psionic_csm_kv_slot_bytes{kv_dtype=\"%s\"} %zu\n"
        "# TYPE psionic_csm_max_slots gauge\n"
        "psionic_csm_max_slots %d\n"
        "# TYPE psionic_csm_active_slots gauge\n"
        "psionic_csm_active_slots %d\n"
        "# TYPE psionic_csm_active_ws gauge\n"
        "psionic_csm_active_ws %d\n"
        "# TYPE psionic_csm_completed_speaks_total counter\n"
        "psionic_csm_completed_speaks_total %llu\n"
        "# TYPE psionic_csm_underruns_total counter\n"
        "psionic_csm_underruns_total %llu\n"
        "# TYPE psionic_csm_last_ttfa_ms gauge\n"
        "psionic_csm_last_ttfa_ms %.3f\n"
        "# TYPE psionic_csm_last_rtf gauge\n"
        "psionic_csm_last_rtf %.4f\n",
        info.weight_dtype[0] ? info.weight_dtype : "q8_0", info.weight_bytes,
        info.kv_dtype[0] ? info.kv_dtype : "f32", info.kv_slot_bytes,
        info.max_slots, info.active_slots,
        atomic_load_explicit(&g_active_ws, memory_order_relaxed),
        (unsigned long long)info.completed_speaks,
        (unsigned long long)info.underruns_total,
        info.ttfa_ms, info.rtf);
    char hdr[256];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        sb.len);
    write_all(fd, hdr, (size_t)hl);
    write_all(fd, sb.data, sb.len);
    free(sb.data);
}

static void handle_steer(CsmEngine *eng, int fd, const char *body, size_t blen) {
    const char *end = body + blen;
    double t0 = mono_ms();
    char err[512] = {0};
    char *action = j_get_str(body, end, "action");

    if (action && strcmp(action, "clear") == 0) {
        int unload = j_get_bool(body, end, "unload", 0);
        csm_engine_clear_persona_steering(eng, unload);
        double el = mono_ms() - t0;
        StrBuf sb = {0};
        sb_addf(&sb,
            "{\"ok\":true,\"action\":\"clear\",\"persona_scales\":[0.0,0.0,0.0,0.0],"
            "\"abliterate_scale\":0.0,\"elapsed_ms\":%.3f}", el);
        send_json(fd, 200, "OK", sb.data, sb.len);
        free(sb.data); free(action);
        return;
    }

    if (action && strcmp(action, "load_bundle") == 0) {
        char *bpath = j_get_str(body, end, "path");
        if (!bpath || !bpath[0]) {
            free(action); free(bpath);
            send_err(fd, 400, "Bad Request", "missing 'path' for /v1/steer load_bundle");
            return;
        }
        if (csm_engine_load_steering_bundle(eng, bpath, err, sizeof(err)) != 0) {
            free(action); free(bpath);
            send_err(fd, 400, "Bad Request", err[0] ? err : "failed to load steering bundle");
            return;
        }
        double el = mono_ms() - t0;
        CsmEngineInfo info;
        csm_engine_get_info(eng, &info);
        StrBuf sb = {0};
        sb_adds(&sb, "{\"ok\":true,\"action\":\"load_bundle\",\"steering_bundle_id\":");
        sb_json_str(&sb, info.steering_bundle_id);
        sb_addf(&sb,
            ",\"persona_loaded_mask\":%d,\"abliterate_loaded\":%s,\"abliterate_scale\":%.4f"
            ",\"persona_scales\":[%.4f,%.4f,%.4f,%.4f],\"active_layers\":[7,8,9,10],\"elapsed_ms\":%.3f}",
            info.persona_loaded_mask, info.abliterate_loaded ? "true" : "false",
            (double)info.abliterate_scale,
            (double)info.persona_scales[0], (double)info.persona_scales[1],
            (double)info.persona_scales[2], (double)info.persona_scales[3], el);
        send_json(fd, 200, "OK", sb.data, sb.len);
        free(sb.data); free(action); free(bpath);
        return;
    }

    if (action && strcmp(action, "set_vector") == 0) {
        int layer = (int)j_get_num(body, end, "layer_idx", -1.0);
        char *vb64 = j_get_str(body, end, "vector_f32_base64");
        char *target = j_get_str(body, end, "target");
        int pidx = (int)j_get_num(body, end, "persona_idx", -1.0);
        if (!vb64 || !vb64[0]) {
            free(action); free(vb64); free(target);
            send_err(fd, 400, "Bad Request", "missing 'vector_f32_base64'");
            return;
        }
        size_t vbytes = 0;
        uint8_t *vraw = b64_decode(vb64, strlen(vb64), &vbytes);
        free(vb64);
        if (!vraw || vbytes != CSM_BACKBONE_DIM * sizeof(float)) {
            free(vraw); free(action); free(target);
            send_err(fd, 400, "Bad Request", "vector_f32_base64 must decode to 2048 f32 floats");
            return;
        }
        int rc = 0;
        if (target && strcmp(target, "abliterate") == 0) {
            float ab_scale = 0.0f;
            const char *av0 = NULL, *av1 = NULL;
            if (j_obj_get(body, end, "abliterate_scale", &av0, &av1)) {
                if (j_parse_f32_token(av0, av1, &ab_scale) != 0) {
                    free(vraw); free(action); free(target);
                    send_err(fd, 400, "Bad Request", "non-finite abliterate_scale rejected");
                    return;
                }
            }
            rc = csm_engine_set_abliteration(eng, layer, (const float *)vraw, ab_scale, err, sizeof(err));
        } else {
            rc = csm_engine_set_persona_vector(eng, pidx, layer, (const float *)vraw, err, sizeof(err));
        }
        free(vraw); free(action); free(target);
        if (rc != 0) {
            send_err(fd, 400, "Bad Request", err[0] ? err : "failed to set steering vector");
            return;
        }
        double el = mono_ms() - t0;
        StrBuf sb = {0};
        sb_addf(&sb, "{\"ok\":true,\"action\":\"set_vector\",\"layer_idx\":%d,\"elapsed_ms\":%.3f}", layer, el);
        send_json(fd, 200, "OK", sb.data, sb.len);
        free(sb.data);
        return;
    }

    /* Default action: set_scales (and/or abliterate_scale) with strict NaN/Inf rejection */
    if (action && strcmp(action, "set_scales") != 0) {
        free(action);
        send_err(fd, 400, "Bad Request", "unsupported action in /v1/steer");
        return;
    }
    free(action);

    float scales[CSM_PERSONA_COUNT] = {0.0f, 0.0f, 0.0f, 0.0f};
    int ps = j_get_persona_scales(body, end, scales);
    if (ps < 0) {
        send_err(fd, 400, "Bad Request", "invalid or non-finite persona_scales (expected 4 finite floats in [-1.5, 1.5])");
        return;
    }
    const char *av0 = NULL, *av1 = NULL;
    int has_ab = j_obj_get(body, end, "abliterate_scale", &av0, &av1);
    float ab_scale = 0.0f;
    if (has_ab && j_parse_f32_token(av0, av1, &ab_scale) != 0) {
        send_err(fd, 400, "Bad Request", "invalid or non-finite abliterate_scale");
        return;
    }
    if (ps == 0 && !has_ab) {
        send_err(fd, 400, "Bad Request", "missing persona_scales or abliterate_scale in /v1/steer");
        return;
    }
    if (ps > 0 && csm_engine_set_persona_scales(eng, scales, err, sizeof(err)) != 0) {
        send_err(fd, 400, "Bad Request", err[0] ? err : "failed to set persona scales");
        return;
    }
    if (has_ab && csm_engine_set_abliteration(eng, -1, NULL, ab_scale, err, sizeof(err)) != 0) {
        send_err(fd, 400, "Bad Request", err[0] ? err : "failed to set abliterate_scale");
        return;
    }

    double el = mono_ms() - t0;
    CsmEngineInfo info;
    csm_engine_get_info(eng, &info);
    StrBuf sb = {0};
    sb_addf(&sb,
        "{\"ok\":true,\"action\":\"set_scales\","
        "\"persona_scales\":[%.4f,%.4f,%.4f,%.4f],"
        "\"persona_loaded_mask\":%d,"
        "\"abliterate_scale\":%.4f,\"abliterate_loaded\":%s,"
        "\"active_layers\":[7,8,9,10],\"elapsed_ms\":%.3f}",
        (double)info.persona_scales[0], (double)info.persona_scales[1],
        (double)info.persona_scales[2], (double)info.persona_scales[3],
        info.persona_loaded_mask, (double)info.abliterate_scale,
        info.abliterate_loaded ? "true" : "false", el);
    send_json(fd, 200, "OK", sb.data, sb.len);
    free(sb.data);
}

static void handle_hidden(CsmEngine *eng, int fd, const char *body, size_t blen) {
    const char *end = body + blen;
    double t0 = mono_ms();
    char *text = j_get_str(body, end, "text");
    if (!text || !text[0]) { free(text); send_err(fd, 400, "Bad Request", "missing 'text' in /v1/hidden"); return; }

    char *voice = j_get_str(body, end, "voice");
    CsmSpeakOptions opts = {0};
    opts.speaker_id = (int)j_get_num(body, end, "speaker_id", 0.0);
    opts.voice = voice;
    opts.use_default_prompt = j_get_bool(body, end, "use_default_prompt", 1);
    int include_logits = j_get_bool(body, end, "include_logits", 1);

    int ps = j_get_persona_scales(body, end, opts.persona_scales);
    if (ps < 0) {
        free(text); free(voice);
        send_err(fd, 400, "Bad Request", "invalid or non-finite persona_scales in /v1/hidden");
        return;
    }
    if (ps > 0) opts.has_persona_scales = 1;

    float (*layer_h)[CSM_BACKBONE_DIM] = (float (*)[CSM_BACKBONE_DIM])calloc(CSM_BACKBONE_LAYERS, sizeof(*layer_h));
    float *cb0_logits = include_logits ? (float *)calloc(CSM_AUDIO_VOCAB, sizeof(float)) : NULL;
    if (!layer_h || (include_logits && !cb0_logits)) {
        free(layer_h); free(cb0_logits); free(text); free(voice);
        send_err(fd, 500, "Internal Server Error", "OOM allocating hidden capture buffers");
        return;
    }

    char err[512] = {0};
    if (csm_engine_extract_hidden(eng, text, &opts, layer_h, cb0_logits, err, sizeof(err)) != 0) {
        free(layer_h); free(cb0_logits); free(text); free(voice);
        send_err(fd, 500, "Internal Server Error", err[0] ? err : "hidden extraction failed");
        return;
    }
    free(text); free(voice);

    /* Default to middle layers [7, 8, 9, 10] (40%..65% depth) unless all_layers=true */
    int all_layers = j_get_bool(body, end, "all_layers", 0);
    int top1_tok = 0;
    if (cb0_logits) {
        float best = cb0_logits[0];
        for (int k = 1; k < CSM_AUDIO_VOCAB; k++) {
            if (cb0_logits[k] > best) { best = cb0_logits[k]; top1_tok = k; }
        }
    }

    StrBuf sb = {0};
    sb_adds(&sb, "{\"ok\":true,\"dim\":2048,\"layers\":{");
    int first = 1;
    for (int l = 0; l < CSM_BACKBONE_LAYERS; l++) {
        if (!all_layers && csm_is_middle_layer(l, CSM_BACKBONE_LAYERS) != 1) continue;
        char *b64 = b64_encode((const uint8_t *)layer_h[l], CSM_BACKBONE_DIM * sizeof(float), NULL);
        if (!b64) continue;
        if (!first) sb_adds(&sb, ",");
        first = 0;
        sb_addf(&sb, "\"%d\":", l);
        sb_json_str(&sb, b64);
        free(b64);
    }
    sb_adds(&sb, "}");
    if (cb0_logits) {
        char *lb64 = b64_encode((const uint8_t *)cb0_logits, CSM_AUDIO_VOCAB * sizeof(float), NULL);
        sb_addf(&sb, ",\"top1_token\":%d,\"cb0_logits_f32_base64\":", top1_tok);
        sb_json_str(&sb, lb64 ? lb64 : "");
        free(lb64);
    }
    sb_addf(&sb, ",\"elapsed_ms\":%.3f}", mono_ms() - t0);
    send_json(fd, 200, "OK", sb.data, sb.len);
    free(sb.data);
    free(layer_h);
    free(cb0_logits);
}

static void handle_lora(CsmEngine *eng, int fd, const char *body, size_t blen) {
    const char *end = body + blen;
    char *action = j_get_str(body, end, "action");
    if (!action || !action[0]) { free(action); send_err(fd, 400, "Bad Request", "missing 'action' ('load', 'scale', or 'unload')"); return; }

    double t0 = mono_ms();
    char err[512] = {0};

    if (strcmp(action, "load") == 0) {
        char *lpath = j_get_str(body, end, "path");
        char *lid = j_get_str(body, end, "id");
        float scale = j_get_scale_f32(body, end, "scale", 1.0f);
        if (!lpath || !lpath[0]) {
            free(action); free(lpath); free(lid);
            send_err(fd, 400, "Bad Request", "missing 'path' for LoRA load");
            return;
        }
        if (csm_engine_lora_load(eng, lpath, lid, scale, err, sizeof(err)) != 0) {
            free(action); free(lpath); free(lid);
            send_err(fd, 400, "Bad Request", err[0] ? err : "failed to load LoRA");
            return;
        }
        double el = mono_ms() - t0;
        CsmEngineInfo info;
        csm_engine_get_info(eng, &info);
        StrBuf sb = {0};
        sb_adds(&sb, "{\"ok\":true,\"action\":\"load\",\"active_lora_id\":");
        sb_json_str(&sb, info.active_lora_id);
        sb_adds(&sb, ",\"active_lora_path\":");
        sb_json_str(&sb, info.active_lora_path);
        sb_addf(&sb, ",\"scale\":%.4f,\"lora_pairs\":%d,\"elapsed_ms\":%.3f}",
                (double)info.active_lora_scale, info.lora_pairs, el);
        send_json(fd, 200, "OK", sb.data, sb.len);
        free(sb.data); free(action); free(lpath); free(lid);
        return;
    }

    if (strcmp(action, "scale") == 0) {
        float scale = j_get_scale_f32(body, end, "scale", 1.0f);
        if (csm_engine_lora_set_scale(eng, scale, err, sizeof(err)) != 0) {
            free(action);
            send_err(fd, 400, "Bad Request", err[0] ? err : "failed to scale LoRA");
            return;
        }
        double el = mono_ms() - t0;
        CsmEngineInfo info;
        csm_engine_get_info(eng, &info);
        StrBuf sb = {0};
        sb_adds(&sb, "{\"ok\":true,\"action\":\"scale\",\"active_lora_id\":");
        sb_json_str(&sb, info.active_lora_id);
        sb_addf(&sb, ",\"scale\":%.4f,\"lora_pairs\":%d,\"elapsed_ms\":%.3f}",
                (double)info.active_lora_scale, info.lora_pairs, el);
        send_json(fd, 200, "OK", sb.data, sb.len);
        free(sb.data); free(action);
        return;
    }

    if (strcmp(action, "unload") == 0) {
        csm_engine_lora_unload(eng);
        double el = mono_ms() - t0;
        StrBuf sb = {0};
        sb_addf(&sb, "{\"ok\":true,\"action\":\"unload\",\"active_lora_id\":null,\"active_lora_path\":null,\"scale\":0.0,\"elapsed_ms\":%.3f}", el);
        send_json(fd, 200, "OK", sb.data, sb.len);
        free(sb.data); free(action);
        return;
    }

    free(action);
    send_err(fd, 400, "Bad Request", "unsupported action in /v1/lora");
}

static void handle_smart_turn(CsmEngine *eng, int fd, const char *body, size_t blen) {
    uint8_t *wav_owned = NULL;
    const uint8_t *wav = NULL;
    size_t wav_len = 0;
    char err[512] = {0};

    if (blen >= 44 && memcmp(body, "RIFF", 4) == 0) {
        wav = (const uint8_t *)body;
        wav_len = blen;
    } else {
        const char *end = body + blen;
        char *b64 = j_get_str(body, end, "audio_base64");
        char *apath = j_get_str(body, end, "audio_path");
        if (b64 && b64[0]) {
            wav_owned = b64_decode(b64, strlen(b64), &wav_len);
            wav = wav_owned;
        } else if (apath && apath[0]) {
            wav_owned = read_file_all(apath, &wav_len);
            wav = wav_owned;
        }
        free(b64); free(apath);
    }

    if (!wav || wav_len < 44) {
        free(wav_owned);
        send_err(fd, 400, "Bad Request", "missing WAV body, audio_base64, or audio_path for /v1/smart-turn");
        return;
    }

    float *pcm_16k = NULL;
    size_t n_16k = 0;
    if (csm_wav_decode(wav, wav_len, 16000, &pcm_16k, &n_16k, err, sizeof(err)) != 0) {
        free(wav_owned);
        send_err(fd, 400, "Bad Request", err);
        return;
    }
    free(wav_owned);

    CsmSmartTurnResult res = {0};
    if (csm_engine_smart_turn(eng, pcm_16k, n_16k, &res, err, sizeof(err)) != 0) {
        free(pcm_16k);
        send_err(fd, 500, "Internal Server Error", err);
        return;
    }
    free(pcm_16k);

    StrBuf sb = {0};
    sb_addf(&sb,
        "{\"ok\":true,\"prediction\":%d,\"probability\":%.6f,"
        "\"mel_ms\":%.3f,\"infer_ms\":%.3f,\"total_ms\":%.3f}",
        res.prediction, (double)res.probability, res.mel_ms, res.infer_ms, res.total_ms);
    send_json(fd, 200, "OK", sb.data, sb.len);
    free(sb.data);
}

static void handle_speak(CsmEngine *eng, int fd, const char *body, size_t blen) {
    const char *end = body + blen;
    char *text = j_get_str(body, end, "text");
    if (!text || !text[0]) { free(text); send_err(fd, 400, "Bad Request", "missing 'text' in /v1/speak"); return; }

    char *voice = j_get_str(body, end, "voice");
    CsmSpeakOptions opts = {0};
    opts.speaker_id = (int)j_get_num(body, end, "speaker_id", 0.0);
    opts.voice = voice;
    opts.temperature = (float)j_get_num(body, end, "temperature", 0.75);
    opts.topk = (int)j_get_num(body, end, "topk", 35.0);
    opts.max_audio_length_ms = (int)j_get_num(body, end, "max_audio_length_ms", 15000.0);
    if (opts.max_audio_length_ms > 30000) opts.max_audio_length_ms = 30000; /* IE-15 <= 30 s prosody cap */
    opts.stream_chunk_frames = (int)j_get_num(body, end, "stream_chunk_frames", 0.0);
    opts.use_default_prompt = j_get_bool(body, end, "use_default_prompt", 1);
    opts.seed = (uint64_t)j_get_num(body, end, "seed", 0.0);
    int stream = j_get_bool(body, end, "stream", 0);

    int ps = j_get_persona_scales(body, end, opts.persona_scales);
    if (ps < 0) {
        free(text); free(voice);
        send_err(fd, 400, "Bad Request", "invalid or non-finite persona_scales in /v1/speak");
        return;
    }
    if (ps > 0) opts.has_persona_scales = 1;

    /* Parse optional segments: [{speaker_id, text, audio_base64, audio_path}, ...] (up to 64 for ring eviction) */
    CsmSegment segs[64];
    char *seg_texts[64] = {0};
    float *seg_pcms[64] = {0};
    int n_segs = 0;
    const char *sv0 = NULL, *sv1 = NULL;
    char err[512] = {0};
    if (j_obj_get(body, end, "segments", &sv0, &sv1) && sv0 < sv1 && *sv0 == '[') {
        const char *p = j_ws(sv0 + 1, sv1);
        while (p < sv1 && *p != ']' && n_segs < 64) {
            if (*p != '{') break;
            const char *oe = j_skip(p, sv1);
            memset(&segs[n_segs], 0, sizeof(CsmSegment));
            segs[n_segs].speaker_id = (int)j_get_num(p, oe, "speaker_id", 0.0);
            seg_texts[n_segs] = j_get_str(p, oe, "text");
            segs[n_segs].text = seg_texts[n_segs];
            char *ab64 = j_get_str(p, oe, "audio_base64");
            char *apth = j_get_str(p, oe, "audio_path");
            uint8_t *wraw = NULL;
            size_t wlen = 0;
            if (ab64 && ab64[0]) wraw = b64_decode(ab64, strlen(ab64), &wlen);
            else if (apth && apth[0]) wraw = read_file_all(apth, &wlen);
            free(ab64); free(apth);
            if (wraw && wlen >= 44) {
                size_t n_pcm = 0;
                if (csm_wav_decode(wraw, wlen, 24000, &seg_pcms[n_segs], &n_pcm, err, sizeof(err)) == 0) {
                    segs[n_segs].audio_24k = seg_pcms[n_segs];
                    segs[n_segs].audio_len = n_pcm;
                }
            }
            free(wraw);
            n_segs++;
            p = j_ws(oe, sv1);
            if (p < sv1 && *p == ',') p = j_ws(p + 1, sv1);
        }
    }
    if (n_segs > 0) {
        opts.segments = segs;
        opts.num_segments = n_segs;
    }

    StreamCtx sc = { fd, 0, 0.0 };
    opts.should_abort_fn = socket_peer_disconnected;
    opts.abort_ctx = &sc;

    CsmSpeakResult res = {0};
    if (stream) {
        int rc = csm_engine_speak(eng, text, &opts, speak_stream_cb, &sc, 0, &res, err, sizeof(err));
        if (sc.header_sent && !res.aborted && sc.disconnect_ms == 0.0) {
            write_all(fd, "0\r\n\r\n", 5);
        } else if (!sc.header_sent && rc != 0 && !res.aborted && sc.disconnect_ms == 0.0) {
            send_err(fd, 500, "Internal Server Error", err[0] ? err : "speak failed");
        }
    } else {
        int rc = csm_engine_speak(eng, text, &opts, NULL, NULL, 1, &res, err, sizeof(err));
        if (res.aborted || sc.disconnect_ms > 0.0) {
            /* Client disconnected mid-synthesis (<5ms barge-in cancel); close quietly */
        } else if (rc != 0 || !res.pcm_24k || res.sample_count == 0) {
            send_err(fd, 500, "Internal Server Error", err[0] ? err : "speak emitted zero frames");
        } else {
            uint8_t *wav = NULL;
            size_t wav_len = 0;
            if (csm_wav_encode_pcm16(res.pcm_24k, res.sample_count, 24000, &wav, &wav_len) == 0) {
                char hdr[896];
                int hl = snprintf(hdr, sizeof(hdr),
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: audio/wav\r\n"
                    "Content-Length: %zu\r\n"
                    "X-Psionic-Model: csm-1b\r\n"
                    "X-Psionic-TTFA-Ms: %.2f\r\n"
                    "X-Psionic-Prefill-Ms: %.2f\r\n"
                    "X-Psionic-Decode-Ms: %.2f\r\n"
                    "X-Psionic-Mimi-Ms: %.2f\r\n"
                    "X-Psionic-Total-Ms: %.2f\r\n"
                    "X-Psionic-RTF: %.4f\r\n"
                    "X-Psionic-Frames: %d\r\n"
                    "X-Psionic-Evicted-Segments: %d\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n",
                    wav_len, res.ttfa_ms, res.prefill_ms, res.decode_ms,
                    res.mimi_ms, res.total_ms, res.rtf, res.num_frames, res.evicted_segments);
                write_all(fd, hdr, (size_t)hl);
                write_all(fd, wav, wav_len);
                free(wav);
            } else {
                send_err(fd, 500, "Internal Server Error", "wav encode failed");
            }
        }
    }

    csm_speak_result_free(&res);
    for (int i = 0; i < n_segs; i++) { free(seg_texts[i]); free(seg_pcms[i]); }
    free(text);
    free(voice);
}

/* ---- RFC 6455 Full-Duplex WebSocket Streaming (/v1/ws/speak) ---- */

static int ws_send_frame(int fd, uint8_t opcode, const uint8_t *payload, size_t len) {
    uint8_t hdr[10];
    size_t hlen = 0;
    hdr[0] = (uint8_t)(0x80u | (opcode & 0x0fu));
    if (len < 126) {
        hdr[1] = (uint8_t)len;
        hlen = 2;
    } else if (len <= 65535) {
        hdr[1] = 126;
        hdr[2] = (uint8_t)((len >> 8) & 0xffu);
        hdr[3] = (uint8_t)(len & 0xffu);
        hlen = 4;
    } else {
        hdr[1] = 127;
        for (int i = 0; i < 8; i++) hdr[2 + i] = (uint8_t)(((uint64_t)len >> ((7 - i) * 8)) & 0xffu);
        hlen = 10;
    }
    if (write_all(fd, hdr, hlen) != 0) return -1;
    if (len > 0 && write_all(fd, payload, len) != 0) return -1;
    return 0;
}

static int recv_exact(int fd, uint8_t *buf, size_t len) {
    size_t got = 0;
    while (got < len) {
        ssize_t r = recv(fd, buf + got, len - got, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        got += (size_t)r;
    }
    return 0;
}

static int ws_recv_frame(int fd, uint8_t *out_opcode, uint8_t **out_payload, size_t *out_len) {
    uint8_t h2[2];
    if (recv_exact(fd, h2, 2) != 0) return -1;
    uint8_t opcode = h2[0] & 0x0fu;
    int masked = (h2[1] & 0x80u) != 0;
    uint64_t plen = h2[1] & 0x7fu;
    if (plen == 126) {
        uint8_t ext[2];
        if (recv_exact(fd, ext, 2) != 0) return -1;
        plen = ((uint64_t)ext[0] << 8) | ext[1];
    } else if (plen == 127) {
        uint8_t ext[8];
        if (recv_exact(fd, ext, 8) != 0) return -1;
        plen = 0;
        for (int i = 0; i < 8; i++) plen = (plen << 8) | ext[i];
    }
    if (plen > 4 * 1024 * 1024) return -1;
    uint8_t mask[4] = {0, 0, 0, 0};
    if (masked && recv_exact(fd, mask, 4) != 0) return -1;
    uint8_t *data = (uint8_t *)malloc((size_t)plen + 1);
    if (!data) return -1;
    if (plen > 0 && recv_exact(fd, data, (size_t)plen) != 0) { free(data); return -1; }
    if (masked) {
        for (size_t i = 0; i < (size_t)plen; i++) data[i] ^= mask[i & 3u];
    }
    data[plen] = '\0';
    *out_opcode = opcode;
    *out_payload = data;
    *out_len = (size_t)plen;
    return 0;
}

typedef struct {
    int      fd;
    uint32_t turn_seq;
    uint8_t  codec_id; /* 0 = pcm16_24k, 1 = opus_24k_framed */
    int      sent_first;
    int      frames_sent;
    double   t_start_ms;
    double   ttfb_ms;
    double   batch_wait_ms;
    int      barge_in_aborted;
} WsSpeakCtx;

static int ws_check_barge_in(void *ctx_v) {
    WsSpeakCtx *wc = (WsSpeakCtx *)ctx_v;
    struct pollfd pfd;
    pfd.fd = wc->fd;
    pfd.events = POLLIN | POLLHUP | POLLERR;
    pfd.revents = 0;
    if (poll(&pfd, 1, 0) > 0) {
        if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) {
            wc->barge_in_aborted = 1;
            return 1;
        }
        if (pfd.revents & POLLIN) {
            uint8_t op = 0;
            uint8_t *pl = NULL;
            size_t plen = 0;
            if (ws_recv_frame(wc->fd, &op, &pl, &plen) != 0) {
                wc->barge_in_aborted = 1;
                return 1;
            }
            int abort_now = (op == 0x08u);
            if (op == 0x01u && pl && strstr((const char *)pl, "\"cancel\"") != NULL) {
                abort_now = 1;
            } else if (op == 0x09u) {
                ws_send_frame(wc->fd, 0x0Au, pl, plen);
            }
            free(pl);
            if (abort_now) {
                wc->barge_in_aborted = 1;
                return 1;
            }
        }
    }
    return 0;
}

static int ws_speak_chunk_cb(const float *pcm, size_t n, int frame_idx, void *ctx_v) {
    WsSpeakCtx *wc = (WsSpeakCtx *)ctx_v;
    if (ws_check_barge_in(wc)) return 1;
    double wait_ms = 0.0;
    (void)csm_microbatch_acquire(!wc->sent_first, &wait_ms);
    if (!wc->sent_first) {
        wc->ttfb_ms = mono_ms() - wc->t_start_ms;
        wc->batch_wait_ms = wait_ms;
    }

    size_t pay_len = 12u + n * 2u;
    uint8_t *pkt = (uint8_t *)malloc(pay_len);
    if (!pkt) return -1;
    pkt[0] = 'O'; pkt[1] = 'A'; pkt[2] = 'V'; pkt[3] = '1';
    pkt[4] = wc->codec_id;
    pkt[5] = wc->sent_first ? 0x00u : 0x01u;
    pkt[6] = (uint8_t)((wc->turn_seq >> 24) & 0xffu);
    pkt[7] = (uint8_t)((wc->turn_seq >> 16) & 0xffu);
    pkt[8] = (uint8_t)((wc->turn_seq >> 8) & 0xffu);
    pkt[9] = (uint8_t)(wc->turn_seq & 0xffu);
    pkt[10] = (uint8_t)(((unsigned)frame_idx >> 8) & 0xffu);
    pkt[11] = (uint8_t)((unsigned)frame_idx & 0xffu);

    uint8_t *pcm16 = pkt + 12;
    for (size_t i = 0; i < n; i++) {
        float s = pcm[i];
        if (s > 1.0f) s = 1.0f;
        if (s < -1.0f) s = -1.0f;
        int v = (s < 0.0f) ? (int)lrintf(s * 32768.0f) : (int)lrintf(s * 32767.0f);
        if (v < -32768) v = -32768;
        if (v > 32767) v = 32767;
        pcm16[i * 2]     = (uint8_t)(v & 0xff);
        pcm16[i * 2 + 1] = (uint8_t)((v >> 8) & 0xff);
    }

    int rc = ws_send_frame(wc->fd, 0x02u, pkt, pay_len);
    free(pkt);
    wc->sent_first = 1;
    wc->frames_sent++;
    return rc;
}

static void handle_ws_speak(CsmEngine *eng, int fd, const char *req_hdrs, size_t hdr_len) {
    /* Enforce active WebSocket batch ceiling lock before accepting upgrade (IE-15). */
    int cur = atomic_fetch_add_explicit(&g_active_ws, 1, memory_order_acq_rel);
    if (cur >= g_max_ws) {
        atomic_fetch_sub_explicit(&g_active_ws, 1, memory_order_release);
        const char *busy =
            "HTTP/1.1 503 Service Unavailable\r\n"
            "Content-Type: application/json\r\n"
            "X-Psionic-Scale-Out: true\r\n"
            "Connection: close\r\n\r\n"
            "{\"ok\":false,\"code\":\"ws_batch_ceiling_reached\",\"error\":\"active WebSocket ceiling reached; scale out horizontally\"}";
        write_all(fd, busy, strlen(busy));
        return;
    }

    /* Extract Sec-WebSocket-Key */
    const char *kpos = strcasestr(req_hdrs, "\r\nSec-WebSocket-Key:");
    if (!kpos || (size_t)(kpos - req_hdrs) >= hdr_len) {
        atomic_fetch_sub_explicit(&g_active_ws, 1, memory_order_release);
        send_err(fd, 400, "Bad Request", "missing Sec-WebSocket-Key");
        return;
    }
    kpos += 20;
    while (*kpos == ' ' || *kpos == '\t') kpos++;
    const char *kend = strstr(kpos, "\r\n");
    if (!kend || kend - kpos > 128) {
        atomic_fetch_sub_explicit(&g_active_ws, 1, memory_order_release);
        send_err(fd, 400, "Bad Request", "invalid Sec-WebSocket-Key");
        return;
    }

    char concat[256];
    int clen = snprintf(concat, sizeof concat, "%.*s258EAFA5-E914-47DA-95CA-C5AB0DC85B11",
                        (int)(kend - kpos), kpos);
    uint8_t sha[20];
    ws_sha1((const uint8_t *)concat, (size_t)clen, sha);
    char *accept_b64 = b64_encode(sha, 20, NULL);
    if (!accept_b64) {
        atomic_fetch_sub_explicit(&g_active_ws, 1, memory_order_release);
        return;
    }

    char upg[512];
    int ulen = snprintf(upg, sizeof upg,
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: %s\r\n"
        "X-Psionic-Zone: %s\r\n"
        "X-Psionic-Batch-Wait-Ms: %d\r\n\r\n",
        accept_b64, g_zone, g_batch_wait_ms);
    free(accept_b64);
    if (write_all(fd, upg, (size_t)ulen) != 0) {
        atomic_fetch_sub_explicit(&g_active_ws, 1, memory_order_release);
        return;
    }

    while (!g_stop) {
        uint8_t op = 0;
        uint8_t *pl = NULL;
        size_t plen = 0;
        if (ws_recv_frame(fd, &op, &pl, &plen) != 0) break;
        if (op == 0x08u) {
            ws_send_frame(fd, 0x08u, NULL, 0);
            free(pl);
            break;
        }
        if (op == 0x09u) {
            ws_send_frame(fd, 0x0Au, pl, plen);
            free(pl);
            continue;
        }
        if (op == 0x01u && pl && plen > 0) {
            const char *body = (const char *)pl;
            const char *end = body + plen;
            char *mtype = j_get_str(body, end, "type");
            if (mtype && strcmp(mtype, "cancel") == 0) {
                csm_engine_request_cancel(eng);
                const char *ack = "{\"type\":\"cancelled\",\"ok\":true}";
                ws_send_frame(fd, 0x01u, (const uint8_t *)ack, strlen(ack));
                free(mtype);
                free(pl);
                continue;
            }
            char *text = j_get_str(body, end, "text");
            char *voice = j_get_str(body, end, "voice");
            char *codec = j_get_str(body, end, "codec");
            uint32_t turn_seq = (uint32_t)j_get_num(body, end, "turn_seq", 1.0);
            if (text && text[0]) {
                CsmSpeakOptions opts = {0};
                opts.voice = voice;
                opts.temperature = (float)j_get_num(body, end, "temperature", 0.75);
                opts.topk = (int)j_get_num(body, end, "topk", 35.0);
                opts.max_audio_length_ms = (int)j_get_num(body, end, "max_audio_length_ms", 15000.0);
                if (opts.max_audio_length_ms > 30000) opts.max_audio_length_ms = 30000;
                opts.stream_chunk_frames = (int)j_get_num(body, end, "stream_chunk_frames", 2.0);
                opts.use_default_prompt = j_get_bool(body, end, "use_default_prompt", 1);
                opts.seed = (uint64_t)j_get_num(body, end, "seed", 0.0);

                WsSpeakCtx wc = {
                    .fd = fd,
                    .turn_seq = turn_seq,
                    .codec_id = (codec && strcmp(codec, "opus") == 0) ? 1u : 0u,
                    .sent_first = 0,
                    .frames_sent = 0,
                    .t_start_ms = mono_ms(),
                    .ttfb_ms = 0.0,
                    .batch_wait_ms = 0.0,
                    .barge_in_aborted = 0
                };
                opts.should_abort_fn = ws_check_barge_in;
                opts.abort_ctx = &wc;

                CsmSpeakResult res = {0};
                char err[256] = {0};
                (void)csm_engine_speak(eng, text, &opts, ws_speak_chunk_cb, &wc, 0, &res, err, sizeof err);

                StrBuf sb = {0};
                sb_addf(&sb,
                    "{\"type\":\"done\",\"turn_seq\":%u,\"codec\":",
                    turn_seq);
                sb_json_str(&sb, wc.codec_id == 1u ? "opus" : "pcm16");
                sb_addf(&sb,
                    ",\"frames\":%d,\"audio_frames\":%d,\"ttfb_ms\":%.2f,\"batch_wait_ms\":%.2f"
                    ",\"rtf\":%.4f,\"underruns\":%d,\"slot_id\":%d,\"aborted\":%s}",
                    wc.frames_sent, res.num_frames, wc.ttfb_ms, wc.batch_wait_ms,
                    res.rtf, res.underruns, res.slot_id,
                    (res.aborted || wc.barge_in_aborted) ? "true" : "false");
                ws_send_frame(fd, 0x01u, (const uint8_t *)sb.data, sb.len);
                free(sb.data);
                csm_speak_result_free(&res);
            }
            free(mtype); free(text); free(voice); free(codec);
        }
        free(pl);
    }
    atomic_fetch_sub_explicit(&g_active_ws, 1, memory_order_release);
}

/* ---- Single HTTP Connection Handler ---- */
static void handle_client(CsmEngine *eng, int fd) {
    struct timeval tv = { 30, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    size_t cap = 65536;
    char *req = (char *)malloc(cap);
    if (!req) return;
    size_t len = 0;
    size_t hdr_off = 0;
    int has_hdr = 0;
    size_t content_len = 0;

    while (len < 32 * 1024 * 1024) {
        if (len + 8192 > cap) {
            cap *= 2;
            req = (char *)realloc(req, cap);
            if (!req) return;
        }
        ssize_t r = recv(fd, req + len, cap - len - 1, 0);
        if (r <= 0) break;
        len += (size_t)r;
        req[len] = '\0';
        if (!has_hdr) {
            const char *he = strstr(req, "\r\n\r\n");
            if (he) {
                const char *cl = strcasestr(req, "\r\nContent-Length:");
                if (cl && cl < he) content_len = (size_t)strtoull(cl + 17, NULL, 10);
                hdr_off = (size_t)(he - req) + 4;
                has_hdr = 1;
            }
        }
        if (has_hdr) {
            size_t body_got = len - hdr_off;
            if (body_got >= content_len) break;
        }
    }

    if (!has_hdr) { free(req); return; }
    char method[16] = {0}, path[256] = {0};
    sscanf(req, "%15s %255s", method, path);
    char *q = strchr(path, '?');
    if (q) *q = '\0';

    const char *body = req + hdr_off;
    size_t blen = len - hdr_off;

    if (strcmp(method, "OPTIONS") == 0) {
        const char *opt =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type\r\n"
            "Connection: close\r\n\r\n";
        write_all(fd, opt, strlen(opt));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        handle_health(eng, fd);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
        handle_metrics(eng, fd);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/ws/speak") == 0) {
        handle_ws_speak(eng, fd, req, hdr_off);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/speak") == 0) {
        handle_speak(eng, fd, body, blen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/lora") == 0) {
        handle_lora(eng, fd, body, blen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/steer") == 0) {
        handle_steer(eng, fd, body, blen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/hidden") == 0) {
        handle_hidden(eng, fd, body, blen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/smart-turn") == 0) {
        handle_smart_turn(eng, fd, body, blen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/cancel") == 0) {
        csm_engine_request_cancel(eng);
        const char *ok_b = "{\"ok\":true,\"action\":\"cancel\"}";
        send_json(fd, 200, "OK", ok_b, strlen(ok_b));
    } else {
        send_err(fd, 404, "Not Found", "unknown endpoint");
    }
    free(req);
}

typedef struct {
    CsmEngine *eng;
    int fd;
} ClientJob;

static void *client_worker(void *arg) {
    ClientJob *job = (ClientJob *)arg;
    handle_client(job->eng, job->fd);
    close(job->fd);
    free(job);
    atomic_fetch_sub_explicit(&g_active_clients, 1, memory_order_release);
    return NULL;
}

static void find_default_kernels(const char *argv0, char *out, size_t cap) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", argv0);
    char *dir = dirname(tmp);
    struct stat sb;
    snprintf(out, cap, "%s/csm-kernels.metal", dir);
    if (stat(out, &sb) == 0) return;
    const char *home = getenv("HOME");
    if (home) {
        snprintf(out, cap, "%s/.openagents/bin/csm-kernels.metal", home);
        if (stat(out, &sb) == 0) return;
    }
    snprintf(out, cap, "psionic/build/csm-kernels.metal");
}

int main(int argc, char **argv) {
    const char *home = getenv("HOME") ? getenv("HOME") : "";
    char csm_dir[1024], mimi_dir[1024], st_path[1024], kpath[1024];
    snprintf(csm_dir, sizeof(csm_dir), "%s/.openagents/models/csm-1b", home);
    snprintf(mimi_dir, sizeof(mimi_dir), "%s/.openagents/models/mimi", home);
    snprintf(st_path, sizeof(st_path), "%s/.openagents/models/smart-turn-v3/smart-turn-v3.2-gpu.onnx", home);
    find_default_kernels(argv[0], kpath, sizeof(kpath));

    const char *host = "127.0.0.1";
    int port = 8092;
    const char *tok_path = NULL;
    const char *speak_text = NULL;
    const char *speak_out = NULL;
    const char *speak_voice = "sarah";
    const char *steer_bundle = NULL;
    const char *rt_in = NULL, *rt_out = NULL;
    int warmup = 1;
    int has_open_opts = 0;
    CsmOpenOptions open_opts;
    memset(&open_opts, 0, sizeof(open_opts));
#if !defined(__APPLE__)
    open_opts.quant_mode = CSM_QUANT_FP8_E4M3;
    open_opts.kv_fp8 = 1;
#else
    open_opts.quant_mode = CSM_QUANT_Q8_0;
    open_opts.kv_fp8 = 0;
#endif

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) snprintf(csm_dir, sizeof(csm_dir), "%s", argv[++i]);
        else if (strcmp(argv[i], "--mimi") == 0 && i + 1 < argc) snprintf(mimi_dir, sizeof(mimi_dir), "%s", argv[++i]);
        else if (strcmp(argv[i], "--smart-turn") == 0 && i + 1 < argc) snprintf(st_path, sizeof(st_path), "%s", argv[++i]);
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) snprintf(kpath, sizeof(kpath), "%s", argv[++i]);
        else if (strcmp(argv[i], "--steer-bundle") == 0 && i + 1 < argc) steer_bundle = argv[++i];
        else if (strcmp(argv[i], "--warmup") == 0) warmup = 1;
        else if (strcmp(argv[i], "--no-warmup") == 0) warmup = 0;
        else if (strcmp(argv[i], "--speak") == 0 && i + 1 < argc) speak_text = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) speak_out = argv[++i];
        else if (strcmp(argv[i], "--voice") == 0 && i + 1 < argc) speak_voice = argv[++i];
        else if (strcmp(argv[i], "--zone") == 0 && i + 1 < argc) snprintf(g_zone, sizeof g_zone, "%s", argv[++i]);
        else if (strcmp(argv[i], "--quant") == 0 && i + 1 < argc) {
            const char *qv = argv[++i];
            has_open_opts = 1;
            if (strcasecmp(qv, "fp8") == 0 || strcasecmp(qv, "fp8_e4m3") == 0) {
                open_opts.quant_mode = CSM_QUANT_FP8_E4M3;
                if (open_opts.kv_fp8 == 0) open_opts.kv_fp8 = 1;
            } else if (strcasecmp(qv, "bf16") == 0) {
                open_opts.quant_mode = CSM_QUANT_BF16;
                if (open_opts.kv_fp8 == 1) open_opts.kv_fp8 = 2;
            } else {
                open_opts.quant_mode = CSM_QUANT_Q8_0;
            }
        }
        else if (strcmp(argv[i], "--kv-dtype") == 0 && i + 1 < argc) {
            const char *kv = argv[++i];
            has_open_opts = 1;
            if (strcasecmp(kv, "fp8") == 0 || strcasecmp(kv, "fp8_e4m3") == 0) open_opts.kv_fp8 = 1;
            else if (strcasecmp(kv, "bf16") == 0) open_opts.kv_fp8 = 2;
            else open_opts.kv_fp8 = 0;
        }
        else if (strcmp(argv[i], "--max-slots") == 0 && i + 1 < argc) {
            has_open_opts = 1;
            open_opts.max_slots = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--synthetic-layers") == 0 && i + 1 < argc) {
            has_open_opts = 1;
            open_opts.synthetic_layers = atoi(argv[++i]);
            warmup = 0;
        }
        else if (strcmp(argv[i], "--batch-wait-ms") == 0 && i + 1 < argc) {
            int bw = atoi(argv[++i]);
            g_batch_wait_ms = (bw < 1) ? 1 : (bw > 15 ? 15 : bw);
        }
        else if (strcmp(argv[i], "--max-batch") == 0 && i + 1 < argc) {
            int mb = atoi(argv[++i]);
            g_max_batch = (mb < 1) ? 1 : (mb > 8 ? 8 : mb);
        }
        else if (strcmp(argv[i], "--max-ws") == 0 && i + 1 < argc) {
            int mw = atoi(argv[++i]);
            g_max_ws = (mw < 1) ? 1 : (mw > 256 ? 256 : mw);
        }
        else if (strcmp(argv[i], "--mimi-roundtrip") == 0 && i + 2 < argc) { rt_in = argv[++i]; rt_out = argv[++i]; }
    }

    double t0 = mono_ms();
    char err[512] = {0};
    CsmEngine *eng = csm_engine_open_ex(csm_dir, mimi_dir, st_path, tok_path, kpath, has_open_opts ? &open_opts : NULL, err, sizeof(err));
    if (!eng) {
        fprintf(stderr, "psionic-csm-serve: init failed: %s\n", err);
        return 1;
    }
    if (steer_bundle && steer_bundle[0]) {
        if (csm_engine_load_steering_bundle(eng, steer_bundle, err, sizeof(err)) != 0) {
            fprintf(stderr, "psionic-csm-serve: steer bundle load warning: %s\n", err);
        } else {
            fprintf(stderr, "psionic-csm-serve: loaded steering bundle %s\n", steer_bundle);
        }
    }
    CsmEngineInfo info;
    csm_engine_get_info(eng, &info);
    fprintf(stderr, "psionic-csm-serve: loaded CSM-1B (%s weights, %s KV, %d slots, %.1f MB/slot)%s%s on %s in %.1f ms (weights %.1f MB, GPU %.1f MB)\n",
            info.weight_dtype, info.kv_dtype, info.max_slots,
            (double)info.kv_slot_bytes / (1024.0 * 1024.0),
            info.mimi_loaded ? " + Mimi" : " (synthetic-mimi)",
            info.smart_turn_loaded ? " + Smart Turn v3.2" : "",
            info.device_name, mono_ms() - t0,
            (double)info.weight_bytes / (1024.0 * 1024.0),
            (double)info.resident_bytes / (1024.0 * 1024.0));

    /* Standalone Mimi roundtrip test mode */
    if (rt_in && rt_out) {
        size_t wlen = 0;
        uint8_t *wraw = read_file_all(rt_in, &wlen);
        if (!wraw) { fprintf(stderr, "read %s failed\n", rt_in); csm_engine_close(eng); return 1; }
        float *pcm = NULL;
        size_t n_pcm = 0;
        if (csm_wav_decode(wraw, wlen, 24000, &pcm, &n_pcm, err, sizeof(err)) != 0) {
            fprintf(stderr, "decode %s failed: %s\n", rt_in, err);
            free(wraw); csm_engine_close(eng); return 1;
        }
        free(wraw);
        double te0 = mono_ms();
        int32_t *codes = NULL;
        int nf = 0;
        if (csm_engine_mimi_encode(eng, pcm, n_pcm, &codes, &nf, err, sizeof(err)) != 0) {
            fprintf(stderr, "mimi encode failed: %s\n", err);
            free(pcm); csm_engine_close(eng); return 1;
        }
        double te1 = mono_ms();
        float *dec = NULL;
        size_t n_dec = 0;
        if (csm_engine_mimi_decode(eng, codes, nf, &dec, &n_dec, err, sizeof(err)) != 0) {
            fprintf(stderr, "mimi decode failed: %s\n", err);
            free(codes); free(pcm); csm_engine_close(eng); return 1;
        }
        double te2 = mono_ms();
        uint8_t *owav = NULL;
        size_t olen = 0;
        csm_wav_encode_pcm16(dec, n_dec, 24000, &owav, &olen);
        FILE *ofp = fopen(rt_out, "wb");
        if (ofp) { fwrite(owav, 1, olen, ofp); fclose(ofp); }
        fprintf(stderr, "mimi-roundtrip: %d frames (%.2fs) encode=%.1fms decode=%.1fms -> %s\n",
                nf, (double)n_dec / 24000.0, te1 - te0, te2 - te1, rt_out);
        free(owav); free(dec); free(codes); free(pcm);
        csm_engine_close(eng);
        return 0;
    }

    /* Standalone CLI speak test mode */
    if (speak_text) {
        if (warmup && strcmp(speak_voice, "none") != 0) {
            csm_engine_warmup_prompt(eng, speak_voice, err, sizeof(err));
        }
        CsmSpeakOptions o = {0};
        o.voice = speak_voice;
        o.use_default_prompt = (strcmp(speak_voice, "none") != 0);
        o.temperature = 0.8f;
        o.topk = 50;
        o.max_audio_length_ms = 12000;
        CsmSpeakResult res = {0};
        if (csm_engine_speak(eng, speak_text, &o, NULL, NULL, 1, &res, err, sizeof(err)) != 0) {
            fprintf(stderr, "speak failed: %s\n", err);
            csm_engine_close(eng);
            return 1;
        }
        fprintf(stderr, "speak: frames=%d (%.2fs) ttfa=%.1fms prefill=%.1fms decode=%.1fms mimi=%.1fms total=%.1fms rtf=%.3f eos=%d\n",
                res.num_frames, (double)res.sample_count / 24000.0,
                res.ttfa_ms, res.prefill_ms, res.decode_ms, res.mimi_ms, res.total_ms, res.rtf, res.hit_eos);
        if (speak_out && res.pcm_24k) {
            uint8_t *owav = NULL;
            size_t olen = 0;
            csm_wav_encode_pcm16(res.pcm_24k, res.sample_count, 24000, &owav, &olen);
            FILE *ofp = fopen(speak_out, "wb");
            if (ofp) { fwrite(owav, 1, olen, ofp); fclose(ofp); }
            free(owav);
        }
        csm_speak_result_free(&res);
        csm_engine_close(eng);
        return 0;
    }

    if (warmup) {
        double tw0 = mono_ms();
        csm_engine_warmup_prompt(eng, "sarah", err, sizeof(err));
        if (csm_engine_warmup_prompt(eng, "conversational_a", err, sizeof(err)) == 0) {
            fprintf(stderr, "psionic-csm-serve: warmed sarah + conversational_a KV prefixes in %.1f ms\n", mono_ms() - tw0);
        }
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* no SA_RESTART so SIGTERM interrupts accept() cleanly */
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { perror("socket"); csm_engine_close(eng); return 1; }
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "invalid bind host: %s\n", host);
        close(srv); csm_engine_close(eng); return 1;
    }
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "bind %s:%d failed: %s\n", host, port, strerror(errno));
        close(srv); csm_engine_close(eng); return 1;
    }
    if (listen(srv, 128) != 0) {
        perror("listen");
        close(srv); csm_engine_close(eng); return 1;
    }
    fprintf(stderr, "psionic-csm-serve: listening on http://%s:%d\n", host, port);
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
        ClientJob *job = (ClientJob *)malloc(sizeof(ClientJob));
        if (!job) {
            close(cfd);
            continue;
        }
        job->eng = eng;
        job->fd = cfd;
        atomic_fetch_add_explicit(&g_active_clients, 1, memory_order_acquire);
        pthread_t tid;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_attr_setstacksize(&attr, 8u * 1024u * 1024u);
        if (pthread_create(&tid, &attr, client_worker, job) != 0) {
            atomic_fetch_sub_explicit(&g_active_clients, 1, memory_order_release);
            close(cfd);
            free(job);
        }
        pthread_attr_destroy(&attr);
    }

    close(srv);
    csm_engine_request_cancel(eng);
    for (int wait_i = 0; wait_i < 500 && atomic_load_explicit(&g_active_clients, memory_order_acquire) > 0; wait_i++) {
        struct timespec ts = { 0, 10 * 1000 * 1000 };
        nanosleep(&ts, NULL);
    }
    csm_engine_close(eng);
    return 0;
}
