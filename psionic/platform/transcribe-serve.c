/* Firm reason: 5 (resident localhost HTTP/JSON sidecar & CLI for Psionic Cohere Transcribe 2:
   supports GET /health, POST /v1/audio/transcriptions (WAV, multipart/form-data, or raw 16kHz f32 PCM),
   POST /v1/unload, automatic idle unload, and standalone --transcribe CLI mode). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif
#define _POSIX_C_SOURCE 200809L

#include "cohere-asr.h"
#include "cohere-asr-coax.h"
#include "psionic-serve-security.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <libgen.h>
#include <limits.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;

#define TR_SERVE_MAX_COAX_STACK_BOUND_BYTES (131072u)
#define TR_SERVE_MAX_C_REQ_STACK_BYTES      (32768u)
#define TR_SERVE_WORKER_STACK_BYTES         (2u * 1024u * 1024u)
_Static_assert(TR_SERVE_WORKER_STACK_BYTES >=
               2u * (TR_SERVE_MAX_COAX_STACK_BOUND_BYTES + TR_SERVE_MAX_C_REQ_STACK_BYTES),
               "transcribe-serve worker pthread stack must be >= 2x worst-case #stack_bound + C request frame");

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static uint64_t mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec;
}

/* ---- JSON string escaper ---- */

static void json_append_escaped(char **buf, size_t *len, size_t *cap, const char *s) {
    if (!s) s = "";
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*len + 12 >= *cap) {
            *cap = (*cap == 0) ? 4096 : (*cap * 2);
            *buf = (char *)realloc(*buf, *cap);
        }
        unsigned char c = *p;
        if (c == '"')       { (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = '"'; }
        else if (c == '\\') { (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = '\\'; }
        else if (c == '\n') { (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = 'n'; }
        else if (c == '\r') { (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = 'r'; }
        else if (c == '\t') { (*buf)[(*len)++] = '\\'; (*buf)[(*len)++] = 't'; }
        else if (c < 0x20)  { *len += (size_t)snprintf(*buf + *len, *cap - *len, "\\u%04x", (unsigned)c); }
        else                { (*buf)[(*len)++] = (char)c; }
    }
    if (*len + 1 >= *cap) { *cap = (*cap == 0) ? 4096 : (*cap * 2); *buf = (char *)realloc(*buf, *cap); }
    (*buf)[*len] = '\0';
}

static void str_appendf(char **buf, size_t *len, size_t *cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { va_end(ap2); return; }
    if (*len + (size_t)need + 1 >= *cap) {
        size_t nc = (*cap == 0) ? 4096 : *cap;
        while (nc < *len + (size_t)need + 1) nc *= 2;
        *buf = (char *)realloc(*buf, nc);
        *cap = nc;
    }
    vsnprintf(*buf + *len, *cap - *len, fmt, ap2);
    *len += (size_t)need;
    va_end(ap2);
}

static void format_srt_time(double sec, char *out, size_t cap, char sep) {
    if (sec < 0.0) sec = 0.0;
    long ms = (long)llround(sec * 1000.0);
    long h = ms / 3600000; ms %= 3600000;
    long m = ms / 60000;   ms %= 60000;
    long s = ms / 1000;    ms %= 1000;
    snprintf(out, cap, "%02ld:%02ld:%02ld%c%03ld", h, m, s, sep, ms);
}

static char *format_result_json(const CohereAsrResult *r, const CohereAsrInfo *info, int verbose) {
    char *b = NULL;
    size_t l = 0, c = 0;
    str_appendf(&b, &l, &c, "{\"text\":\"");
    json_append_escaped(&b, &l, &c, r->text ? r->text : "");
    str_appendf(&b, &l, &c, "\"");
    if (verbose) {
        str_appendf(&b, &l, &c,
            ",\"model\":\"%s\",\"backend\":\"%s\",\"quant\":\"%s\","
            "\"duration\":%.3f,\"tokens\":%d,"
            "\"timing\":{\"mel_ms\":%.2f,\"encode_ms\":%.2f,\"decode_ms\":%.2f,\"align_ms\":%.2f,\"total_ms\":%.2f}",
            info->model_variant, info->backend, info->quant,
            r->audio_seconds, r->token_count,
            r->mel_ms, r->encode_ms, r->decode_ms, r->align_ms, r->total_ms);
        if (r->word_count > 0) {
            str_appendf(&b, &l, &c, ",\"words\":[");
            for (size_t i = 0; i < r->word_count; i++) {
                if (i > 0) str_appendf(&b, &l, &c, ",");
                str_appendf(&b, &l, &c, "{\"word\":\"");
                json_append_escaped(&b, &l, &c, r->words[i].word);
                str_appendf(&b, &l, &c, "\",\"start\":%.2f,\"end\":%.2f}", r->words[i].start_s, r->words[i].end_s);
            }
            str_appendf(&b, &l, &c, "]");
        }
    }
    str_appendf(&b, &l, &c, "}");
    return b;
}

static char *format_result_subtitles(const CohereAsrResult *r, int vtt) {
    char *b = NULL;
    size_t l = 0, c = 0;
    if (vtt) str_appendf(&b, &l, &c, "WEBVTT\n\n");
    char sep = vtt ? '.' : ',';
    if (r->word_count > 0) {
        /* Group up to 10 words per subtitle cue */
        size_t idx = 0;
        int cue = 1;
        while (idx < r->word_count) {
            size_t end = idx + 10;
            if (end > r->word_count) end = r->word_count;
            char t0[32], t1[32];
            format_srt_time(r->words[idx].start_s, t0, sizeof(t0), sep);
            format_srt_time(r->words[end - 1].end_s, t1, sizeof(t1), sep);
            if (!vtt) str_appendf(&b, &l, &c, "%d\n", cue++);
            str_appendf(&b, &l, &c, "%s --> %s\n", t0, t1);
            for (size_t j = idx; j < end; j++) {
                if (j > idx) str_appendf(&b, &l, &c, " ");
                str_appendf(&b, &l, &c, "%s", r->words[j].word);
            }
            str_appendf(&b, &l, &c, "\n\n");
            idx = end;
        }
    } else if (r->text && r->text[0]) {
        char t0[32], t1[32];
        format_srt_time(0.0, t0, sizeof(t0), sep);
        format_srt_time(r->audio_seconds, t1, sizeof(t1), sep);
        if (!vtt) str_appendf(&b, &l, &c, "1\n");
        str_appendf(&b, &l, &c, "%s --> %s\n%s\n\n", t0, t1, r->text);
    }
    return b;
}

/* ---- Minimal HTTP Server Helpers ---- */

typedef struct {
    CohereAsrEngine *eng;
    uint64_t start_sec;
    uint64_t last_use_sec;
    int idle_unload_sec;
    pthread_mutex_t use_mu;
    char auth_token[128];
} ServerCtx;

static void touch_activity(ServerCtx *ctx) {
    pthread_mutex_lock(&ctx->use_mu);
    ctx->last_use_sec = mono_sec();
    pthread_mutex_unlock(&ctx->use_mu);
}

static void *idle_watchdog_thread(void *arg) {
    ServerCtx *ctx = (ServerCtx *)arg;
    while (!g_stop) {
        struct timespec ts = { 1, 0 };
        nanosleep(&ts, NULL);
        if (ctx->idle_unload_sec <= 0) continue;
        CohereAsrInfo info;
        cohere_asr_get_info(ctx->eng, &info);
        if (!info.loaded) continue;
        pthread_mutex_lock(&ctx->use_mu);
        uint64_t idle = mono_sec() - ctx->last_use_sec;
        pthread_mutex_unlock(&ctx->use_mu);
        if (idle >= (uint64_t)ctx->idle_unload_sec) {
            fprintf(stderr, "[psionic-transcribe-serve] idle %llus >= %ds: unloading resident weights\n",
                    (unsigned long long)idle, ctx->idle_unload_sec);
            cohere_asr_unload(ctx->eng);
        }
    }
    return NULL;
}

static void send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return;
        }
        p += n;
        len -= (size_t)n;
    }
}

static void send_http(int fd, int status, const char *status_txt, const char *ctype, const char *body, size_t body_len) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "Cache-Control: no-store\r\n\r\n",
        status, status_txt, ctype, body_len);
    send_all(fd, hdr, (size_t)n);
    if (body && body_len > 0) send_all(fd, body, body_len);
}

static void send_json_err(int fd, int status, const char *status_txt, const char *msg) {
    char *b = NULL;
    size_t l = 0, c = 0;
    str_appendf(&b, &l, &c, "{\"error\":{\"message\":\"");
    json_append_escaped(&b, &l, &c, msg);
    str_appendf(&b, &l, &c, "\"}}");
    send_http(fd, status, status_txt, "application/json", b, l);
    free(b);
}

static const char *find_header_ci(const char *headers, const char *name, char *out, size_t cap) {
    size_t nlen = strlen(name);
    const char *p = headers;
    while (p && *p) {
        const char *eol = strstr(p, "\r\n");
        size_t llen = eol ? (size_t)(eol - p) : strlen(p);
        if (llen > nlen + 1 && p[nlen] == ':') {
            int match = 1;
            for (size_t i = 0; i < nlen; i++) {
                if (tolower((unsigned char)p[i]) != tolower((unsigned char)name[i])) { match = 0; break; }
            }
            if (match) {
                const char *v = p + nlen + 1;
                while (v < p + llen && (*v == ' ' || *v == '\t')) v++;
                size_t vlen = (size_t)((p + llen) - v);
                if (vlen >= cap) vlen = cap - 1;
                memcpy(out, v, vlen);
                out[vlen] = '\0';
                return out;
            }
        }
        if (!eol) break;
        p = eol + 2;
    }
    return NULL;
}

static int get_query_param(const char *path, const char *key, char *out, size_t cap) {
    const char *q = strchr(path, '?');
    if (!q) return 0;
    q++;
    size_t klen = strlen(key);
    while (*q) {
        const char *amp = strchr(q, '&');
        size_t plen = amp ? (size_t)(amp - q) : strlen(q);
        if (plen > klen + 1 && memcmp(q, key, klen) == 0 && q[klen] == '=') {
            size_t vlen = plen - klen - 1;
            if (vlen >= cap) vlen = cap - 1;
            memcpy(out, q + klen + 1, vlen);
            out[vlen] = '\0';
            return 1;
        }
        if (!amp) break;
        q = amp + 1;
    }
    return 0;
}

static const uint8_t *memfind(const uint8_t *hay, size_t hlen, const uint8_t *needle, size_t nlen) {
    if (nlen == 0 || hlen < nlen) return NULL;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, nlen) == 0) return hay + i;
    }
    return NULL;
}

/* Parse multipart/form-data fields (`file`, `language`, `mode`, `response_format`, `timestamp_granularities[]`). */
static int parse_multipart(
    const uint8_t *body, size_t body_len,
    const char *boundary,
    const uint8_t **out_file, size_t *out_file_len,
    char *lang, size_t lang_cap,
    char *mode, size_t mode_cap,
    char *resp_fmt, size_t resp_fmt_cap,
    int *want_words
) {
    char delim[256];
    snprintf(delim, sizeof(delim), "--%s", boundary);
    size_t dlen = strlen(delim);
    const uint8_t *p = memfind(body, body_len, (const uint8_t *)delim, dlen);
    if (!p) return -1;
    while (p) {
        p += dlen;
        if (p + 2 <= body + body_len && p[0] == '-' && p[1] == '-') break;
        if (p + 2 <= body + body_len && p[0] == '\r' && p[1] == '\n') p += 2;
        const uint8_t *hdr_end = memfind(p, (size_t)((body + body_len) - p), (const uint8_t *)"\r\n\r\n", 4);
        if (!hdr_end) break;
        const uint8_t *part_data = hdr_end + 4;
        const uint8_t *next = memfind(part_data, (size_t)((body + body_len) - part_data), (const uint8_t *)delim, dlen);
        const uint8_t *part_end = next ? next : (body + body_len);
        if (part_end >= part_data + 2 && part_end[-2] == '\r' && part_end[-1] == '\n') part_end -= 2;

        size_t hlen = (size_t)(hdr_end - p);
        char *hstr = (char *)malloc(hlen + 1);
        memcpy(hstr, p, hlen);
        hstr[hlen] = '\0';
        const char *np = strstr(hstr, "name=\"");
        char field[64] = {0};
        if (np) {
            np += 6;
            const char *eq = strchr(np, '"');
            if (eq) {
                size_t fl = (size_t)(eq - np);
                if (fl >= sizeof(field)) fl = sizeof(field) - 1;
                memcpy(field, np, fl);
            }
        }
        free(hstr);

        size_t plen = (size_t)(part_end - part_data);
        if (strcmp(field, "file") == 0) {
            *out_file = part_data;
            *out_file_len = plen;
        } else if (strcmp(field, "language") == 0 && plen < lang_cap) {
            memcpy(lang, part_data, plen); lang[plen] = '\0';
        } else if ((strcmp(field, "mode") == 0 || strcmp(field, "transcript_mode") == 0) && plen < mode_cap) {
            memcpy(mode, part_data, plen); mode[plen] = '\0';
        } else if (strcmp(field, "response_format") == 0 && plen < resp_fmt_cap) {
            memcpy(resp_fmt, part_data, plen); resp_fmt[plen] = '\0';
        } else if (strcmp(field, "timestamp_granularities[]") == 0 || strcmp(field, "timestamps") == 0) {
            if (plen == 4 && memcmp(part_data, "word", 4) == 0) *want_words = 1;
            else if (plen == 1 && part_data[0] == '1') *want_words = 1;
            else if (plen == 4 && memcmp(part_data, "true", 4) == 0) *want_words = 1;
        }
        p = next;
    }
    return (*out_file != NULL && *out_file_len > 0) ? 0 : -1;
}

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

static uint8_t *decode_json_audio_base64(const uint8_t *body, size_t body_len, size_t *out_len, int *out_is_f32) {
    *out_len = 0;
    if (out_is_f32) *out_is_f32 = 0;
    const char *s = (const char *)body;
    const char *end = s + body_len;
    if (out_is_f32 && memmem(body, body_len, "f32", 3) != NULL) *out_is_f32 = 1;
    const char *k = (const char *)memmem(body, body_len, "\"audio_base64\"", 14);
    if (!k) k = (const char *)memmem(body, body_len, "\"audio\"", 7);
    if (!k) return NULL;
    const char *p = strchr(k, ':');
    if (!p || p >= end) return NULL;
    p++;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    if (p >= end || *p != '"') return NULL;
    p++;
    const char *comma = (const char *)memmem(p, (size_t)(end - p), "base64,", 7);
    if (comma && comma < p + 64) p = comma + 7;
    size_t cap = (size_t)(end - p) + 4;
    uint8_t *dst = (uint8_t *)malloc(cap);
    if (!dst) return NULL;
    size_t di = 0;
    uint32_t acc = 0;
    int bits = 0;
    while (p < end && *p != '"') {
        unsigned char ch = (unsigned char)*p++;
        if (ch == '\\' && p < end) { ch = (unsigned char)*p++; }
        if (ch == '=' || ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        int v = b64_val(ch);
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[di++] = (uint8_t)((acc >> bits) & 0xffu);
        }
    }
    *out_len = di;
    return dst;
}

static void handle_client(ServerCtx *ctx, int cfd) {
    struct timeval tv = { 30, 0 };
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    /* Read headers */
    size_t cap = 65536, got = 0;
    uint8_t *req = (uint8_t *)malloc(cap);
    if (!req) { close(cfd); return; }
    const uint8_t *hdr_end = NULL;
    while (got < 65536) {
        ssize_t n = recv(cfd, req + got, cap - got - 1, 0);
        if (n <= 0) break;
        got += (size_t)n;
        req[got] = '\0';
        hdr_end = memfind(req, got, (const uint8_t *)"\r\n\r\n", 4);
        if (hdr_end) break;
    }
    if (!hdr_end) { free(req); close(cfd); return; }

    size_t hdr_len = (size_t)(hdr_end - req);
    size_t body_off = hdr_len + 4;
    req[hdr_len] = '\0';

    char method[16] = {0}, path[512] = {0};
    if (sscanf((const char *)req, "%15s %511s", method, path) != 2) {
        send_json_err(cfd, 400, "Bad Request", "malformed request line");
        free(req); close(cfd); return;
    }

    /* Check optional Bearer token */
    if (ctx->auth_token[0]) {
        char auth[256] = {0};
        if (!find_header_ci((const char *)req, "Authorization", auth, sizeof(auth)) ||
            strncmp(auth, "Bearer ", 7) != 0 ||
            strcmp(auth + 7, ctx->auth_token) != 0) {
            send_json_err(cfd, 401, "Unauthorized", "missing or invalid bearer token");
            free(req); close(cfd); return;
        }
    }

    char cl_str[64] = {0};
    size_t content_len = 0;
    if (find_header_ci((const char *)req, "Content-Length", cl_str, sizeof(cl_str))) {
        content_len = (size_t)strtoull(cl_str, NULL, 10);
    }
    if (content_len > 64u * 1024u * 1024u) {
        send_json_err(cfd, 413, "Payload Too Large", "audio payload exceeds 64 MiB limit");
        free(req); close(cfd); return;
    }
    if (body_off + content_len > cap) {
        cap = body_off + content_len + 1;
        req = (uint8_t *)realloc(req, cap);
        if (!req) { close(cfd); return; }
    }
    while (got < body_off + content_len) {
        ssize_t n = recv(cfd, req + got, (body_off + content_len) - got, 0);
        if (n <= 0) break;
        got += (size_t)n;
    }
    const uint8_t *body = req + body_off;
    size_t body_len = (got >= body_off) ? (got - body_off) : 0;

    if (strcmp(method, "GET") == 0 && (strcmp(path, "/health") == 0 || strncmp(path, "/health?", 8) == 0)) {
        CohereAsrInfo info;
        cohere_asr_get_info(ctx->eng, &info);
        char out[1024];
        int n = snprintf(out, sizeof(out),
            "{\"ok\":true,\"status\":\"ready\",\"model\":\"%s\",\"backend\":\"%s\",\"quant\":\"%s\","
            "\"loaded\":%s,\"enc_dim\":%d,\"enc_layers\":%d,\"dec_layers\":%d,"
            "\"weight_bytes\":%zu,\"resident_bytes\":%zu,\"has_alignment_head\":%s,\"has_fp8_scales\":%s,"
            "\"uptime_s\":%llu,\"idle_unload_s\":%d}",
            info.model_variant, info.backend, info.quant,
            info.loaded ? "true" : "false", info.enc_dim, info.enc_layers, info.dec_layers,
            info.weight_bytes, info.resident_bytes,
            info.has_alignment_head ? "true" : "false", info.has_fp8_scales ? "true" : "false",
            (unsigned long long)(mono_sec() - ctx->start_sec), ctx->idle_unload_sec);
        send_http(cfd, 200, "OK", "application/json", out, (size_t)n);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/unload") == 0) {
        cohere_asr_unload(ctx->eng);
        const char *ok = "{\"ok\":true,\"loaded\":false}";
        send_http(cfd, 200, "OK", "application/json", ok, strlen(ok));
    } else if (strcmp(method, "POST") == 0 &&
               (strncmp(path, "/v1/audio/transcriptions", 24) == 0 ||
                strncmp(path, "/v1/transcribe", 14) == 0)) {
        touch_activity(ctx);
        char ctype[256] = {0};
        find_header_ci((const char *)req, "Content-Type", ctype, sizeof(ctype));

        char lang[32] = "auto";
        char mode[32] = "clean";
        char resp_fmt[32] = "verbose_json";
        int want_words = 0;

        get_query_param(path, "language", lang, sizeof(lang));
        get_query_param(path, "mode", mode, sizeof(mode));
        get_query_param(path, "response_format", resp_fmt, sizeof(resp_fmt));
        char ts_q[16] = {0};
        if (get_query_param(path, "timestamps", ts_q, sizeof(ts_q)) &&
            (strcmp(ts_q, "word") == 0 || strcmp(ts_q, "1") == 0 || strcmp(ts_q, "true") == 0)) {
            want_words = 1;
        }

        const uint8_t *audio_bytes = body;
        size_t audio_len = body_len;
        int is_raw_pcm = (strstr(ctype, "audio/pcm") != NULL || strstr(ctype, "application/octet-stream") != NULL);

        uint8_t *json_decoded = NULL;
        int json_pcm16 = 0;
        if (strstr(ctype, "multipart/form-data") != NULL) {
            const char *bp = strstr(ctype, "boundary=");
            if (!bp) {
                send_json_err(cfd, 400, "Bad Request", "multipart missing boundary");
                free(req); close(cfd); return;
            }
            bp += 9;
            char boundary[128] = {0};
            if (*bp == '"') {
                bp++;
                const char *eq = strchr(bp, '"');
                size_t bl = eq ? (size_t)(eq - bp) : strlen(bp);
                if (bl >= sizeof(boundary)) bl = sizeof(boundary) - 1;
                memcpy(boundary, bp, bl);
            } else {
                size_t bl = 0;
                while (bp[bl] && bp[bl] != ';' && bp[bl] != ' ' && bl + 1 < sizeof(boundary)) {
                    boundary[bl] = bp[bl]; bl++;
                }
            }
            const uint8_t *fbytes = NULL;
            size_t flen = 0;
            if (parse_multipart(body, body_len, boundary, &fbytes, &flen,
                                lang, sizeof(lang), mode, sizeof(mode), resp_fmt, sizeof(resp_fmt), &want_words) != 0) {
                send_json_err(cfd, 400, "Bad Request", "multipart missing file field");
                free(req); close(cfd); return;
            }
            audio_bytes = fbytes;
            audio_len = flen;
            is_raw_pcm = 0;
        } else if (strstr(ctype, "application/json") != NULL) {
            int is_f32 = 0;
            json_decoded = decode_json_audio_base64(body, body_len, &audio_len, &is_f32);
            if (!json_decoded || audio_len == 0) {
                free(json_decoded);
                send_json_err(cfd, 400, "Bad Request", "JSON request missing non-empty audio_base64");
                free(req); close(cfd); return;
            }
            audio_bytes = json_decoded;
            if (audio_len >= 4 && memcmp(audio_bytes, "RIFF", 4) == 0) {
                is_raw_pcm = 0;
            } else if (!is_f32 && (audio_len % 2) == 0) {
                json_pcm16 = 1;
            } else {
                is_raw_pcm = 1;
            }
        }

        float *samples = NULL;
        size_t sample_count = 0;
        char err[512] = {0};
        if (json_pcm16) {
            sample_count = audio_len / 2;
            samples = (float *)malloc(sample_count * sizeof(float));
            if (!samples) { free(json_decoded); send_json_err(cfd, 500, "Internal Server Error", "oom"); free(req); close(cfd); return; }
            const int16_t *s16 = (const int16_t *)audio_bytes;
            for (size_t si = 0; si < sample_count; si++) {
                samples[si] = (float)s16[si] * (1.0f / 32768.0f);
            }
        } else if (is_raw_pcm || (audio_len >= 4 && memcmp(audio_bytes, "RIFF", 4) != 0)) {
            if ((audio_len % 4) != 0 || audio_len == 0) {
                free(json_decoded);
                send_json_err(cfd, 400, "Bad Request", "raw PCM must be non-empty 16kHz mono float32 (multiple of 4 bytes)");
                free(req); close(cfd); return;
            }
            sample_count = audio_len / 4;
            samples = (float *)malloc(audio_len);
            if (!samples) { free(json_decoded); send_json_err(cfd, 500, "Internal Server Error", "oom"); free(req); close(cfd); return; }
            memcpy(samples, audio_bytes, audio_len);
        } else {
            if (cohere_asr_decode_wav(audio_bytes, audio_len, &samples, &sample_count, err, sizeof(err)) != 0) {
                free(json_decoded);
                send_json_err(cfd, 400, "Bad Request", err);
                free(req); close(cfd); return;
            }
        }
        free(json_decoded);

        CohereAsrOptions opts = {
            .clean_mode = (strcmp(mode, "verbatim") == 0) ? 0 : 1,
            .punctuation = 1,
            .language = lang,
            .word_timestamps = want_words,
            .max_tokens = 512
        };
        CohereAsrResult res;
        int rc = cohere_asr_transcribe(ctx->eng, samples, sample_count, &opts, &res, err, sizeof(err));
        free(samples);
        touch_activity(ctx);
        if (rc != 0) {
            send_json_err(cfd, 500, "Internal Server Error", err);
        } else {
            CohereAsrInfo info;
            cohere_asr_get_info(ctx->eng, &info);
            if (strcmp(resp_fmt, "text") == 0) {
                send_http(cfd, 200, "OK", "text/plain; charset=utf-8", res.text, strlen(res.text));
            } else if (strcmp(resp_fmt, "srt") == 0) {
                char *sub = format_result_subtitles(&res, 0);
                send_http(cfd, 200, "OK", "text/plain; charset=utf-8", sub, strlen(sub));
                free(sub);
            } else if (strcmp(resp_fmt, "vtt") == 0) {
                char *sub = format_result_subtitles(&res, 1);
                send_http(cfd, 200, "OK", "text/vtt; charset=utf-8", sub, strlen(sub));
                free(sub);
            } else {
                int verbose = (strcmp(resp_fmt, "json") != 0);
                char *js = format_result_json(&res, &info, verbose);
                send_http(cfd, 200, "OK", "application/json", js, strlen(js));
                free(js);
            }
            cohere_asr_result_free(&res);
        }
    } else {
        send_json_err(cfd, 404, "Not Found", "unknown route");
    }

    free(req);
    close(cfd);
}

/* ---- Main Entry Point (CLI + HTTP Server) ---- */

static void default_kernel_path(const char *argv0, char *out, size_t cap) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", argv0 ? argv0 : ".");
    char *dir = dirname(tmp);
#ifdef PSIONIC_COHERE_CUDA
    snprintf(out, cap, "%s/cohere-asr-kernels-cuda.cu", dir);
#else
    snprintf(out, cap, "%s/cohere-asr-kernels.metal", dir);
#endif
}

int main(int argc, char **argv) {
    const char *model_dir = getenv("COHERE_ASR_MODEL_DIR");
    const char *kernel_path = getenv("COHERE_ASR_KERNEL_PATH");
    const char *host = "127.0.0.1";
    int port = 18090;
    int idle_unload_s = 120;
    int lazy_load = 0;
    CohereAsrQuant quant = COHERE_ASR_QUANT_BF16;

    /* CLI mode flags */
    const char *transcribe_file = NULL;
    int clean_mode = 0;
    const char *language = "auto";
    int word_timestamps = 0;
    const char *fmt = "text";

    char auth_token[128] = {0};
    const char *env_tok = getenv("PSIONIC_SERVE_TOKEN");
    if (env_tok && env_tok[0]) snprintf(auth_token, sizeof(auth_token), "%s", env_tok);

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "--model-dir") == 0 || strcmp(argv[i], "-m") == 0) && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (strcmp(argv[i], "--kernel") == 0 && i + 1 < argc) {
            kernel_path = argv[++i];
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--idle-unload") == 0 && i + 1 < argc) {
            idle_unload_s = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--lazy") == 0) {
            lazy_load = 1;
        } else if (strcmp(argv[i], "--quant") == 0 && i + 1 < argc) {
            const char *q = argv[++i];
            if (strcmp(q, "q8_0") == 0 || strcmp(q, "q8") == 0) quant = COHERE_ASR_QUANT_Q8_0;
            else if (strcmp(q, "fp8") == 0) quant = COHERE_ASR_QUANT_FP8;
            else quant = COHERE_ASR_QUANT_BF16;
        } else if (strcmp(argv[i], "--transcribe") == 0 && i + 1 < argc) {
            transcribe_file = argv[++i];
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *md = argv[++i];
            clean_mode = (strcmp(md, "clean") == 0) ? 1 : 0;
        } else if (strcmp(argv[i], "--language") == 0 && i + 1 < argc) {
            language = argv[++i];
        } else if (strcmp(argv[i], "--timestamps") == 0) {
            word_timestamps = 1;
        } else if (strcmp(argv[i], "--json") == 0) {
            fmt = "json";
        } else if (strcmp(argv[i], "--srt") == 0) {
            fmt = "srt";
        } else if (strcmp(argv[i], "--vtt") == 0) {
            fmt = "vtt";
        } else if (strcmp(argv[i], "--token") == 0 && i + 1 < argc) {
            snprintf(auth_token, sizeof(auth_token), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            fprintf(stderr,
                "Usage: psionic-transcribe-serve --model-dir DIR [options]\n"
                "  Server: --host 127.0.0.1 --port 18090 --idle-unload 120 [--lazy] [--token TOK]\n"
                "  CLI:    --transcribe FILE.wav [--mode verbatim|clean] [--language auto|en|...] [--timestamps] [--json|--srt|--vtt]\n"
                "  Quant:  --quant bf16|q8_0|fp8\n");
            return 0;
        }
    }

    if (!model_dir || !model_dir[0]) {
        fprintf(stderr, "error: --model-dir is required\n");
        return 1;
    }

    char kpath_buf[1024];
    if (!kernel_path || !kernel_path[0]) {
        default_kernel_path(argv[0], kpath_buf, sizeof(kpath_buf));
        kernel_path = kpath_buf;
    }

    char err[512] = {0};
    CohereAsrEngine *eng = cohere_asr_open(model_dir, kernel_path, quant,
                                           (transcribe_file != NULL || !lazy_load) ? 1 : 0,
                                           err, sizeof(err));
    if (!eng) {
        fprintf(stderr, "error opening Cohere Transcribe 2 engine: %s\n", err);
        return 1;
    }

    /* Standalone CLI transcription mode */
    if (transcribe_file) {
        FILE *fp = fopen(transcribe_file, "rb");
        if (!fp) {
            fprintf(stderr, "error opening %s: %s\n", transcribe_file, strerror(errno));
            cohere_asr_close(eng);
            return 1;
        }
        fseek(fp, 0, SEEK_END);
        long sz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        uint8_t *fbytes = (uint8_t *)malloc((size_t)sz);
        if (!fbytes || fread(fbytes, 1, (size_t)sz, fp) != (size_t)sz) {
            free(fbytes); fclose(fp); cohere_asr_close(eng); return 1;
        }
        fclose(fp);

        float *samples = NULL;
        size_t n_samples = 0;
        if (cohere_asr_decode_wav(fbytes, (size_t)sz, &samples, &n_samples, err, sizeof(err)) != 0) {
            fprintf(stderr, "WAV decode error: %s\n", err);
            free(fbytes); cohere_asr_close(eng); return 1;
        }
        free(fbytes);

        CohereAsrOptions opts = {
            .clean_mode = clean_mode,
            .punctuation = 1,
            .language = language,
            .word_timestamps = word_timestamps,
            .max_tokens = 512
        };
        CohereAsrResult res;
        if (cohere_asr_transcribe(eng, samples, n_samples, &opts, &res, err, sizeof(err)) != 0) {
            fprintf(stderr, "transcribe error: %s\n", err);
            free(samples); cohere_asr_close(eng); return 1;
        }
        free(samples);

        CohereAsrInfo info;
        cohere_asr_get_info(eng, &info);
        if (strcmp(fmt, "json") == 0) {
            char *js = format_result_json(&res, &info, 1);
            printf("%s\n", js);
            free(js);
        } else if (strcmp(fmt, "srt") == 0) {
            char *s = format_result_subtitles(&res, 0);
            printf("%s", s);
            free(s);
        } else if (strcmp(fmt, "vtt") == 0) {
            char *s = format_result_subtitles(&res, 1);
            printf("%s", s);
            free(s);
        } else {
            printf("%s\n", res.text);
            fprintf(stderr, "[%s %s %s] %.2fs audio in %.1fms (%.1fx RT | mel=%.1f enc=%.1f dec=%.1f aln=%.1f)\n",
                    info.model_variant, info.backend, info.quant,
                    res.audio_seconds, res.total_ms,
                    (res.total_ms > 0.0) ? (res.audio_seconds * 1000.0 / res.total_ms) : 0.0,
                    res.mel_ms, res.encode_ms, res.decode_ms, res.align_ms);
        }
        cohere_asr_result_free(&res);
        cohere_asr_close(eng);
        return 0;
    }

    /* Resident HTTP Server Mode */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); cohere_asr_close(eng); return 1; }
    int yes = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "invalid bind host: %s\n", host);
        close(sfd); cohere_asr_close(eng); return 1;
    }
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(sfd); cohere_asr_close(eng); return 1;
    }
    if (listen(sfd, 16) != 0) {
        perror("listen");
        close(sfd); cohere_asr_close(eng); return 1;
    }

    ServerCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.eng = eng;
    ctx.start_sec = mono_sec();
    ctx.last_use_sec = ctx.start_sec;
    ctx.idle_unload_sec = idle_unload_s;
    pthread_mutex_init(&ctx.use_mu, NULL);
    snprintf(ctx.auth_token, sizeof(ctx.auth_token), "%s", auth_token);

    pthread_t wd_tid;
    pthread_attr_t wd_attr;
    if (pthread_attr_init(&wd_attr) != 0) {
        pthread_mutex_destroy(&ctx.use_mu);
        close(sfd);
        cohere_asr_close(eng);
        return 1;
    }
    size_t wd_stack_bytes = TR_SERVE_WORKER_STACK_BYTES;
#ifdef PTHREAD_STACK_MIN
    if (wd_stack_bytes < (size_t)PTHREAD_STACK_MIN) wd_stack_bytes = (size_t)PTHREAD_STACK_MIN;
#endif
    if (pthread_attr_setstacksize(&wd_attr, wd_stack_bytes) != 0 ||
        pthread_create(&wd_tid, &wd_attr, idle_watchdog_thread, &ctx) != 0) {
        pthread_attr_destroy(&wd_attr);
        pthread_mutex_destroy(&ctx.use_mu);
        close(sfd);
        cohere_asr_close(eng);
        return 1;
    }
    pthread_attr_destroy(&wd_attr);

    CohereAsrInfo info;
    cohere_asr_get_info(eng, &info);
    fprintf(stderr, "[psionic-transcribe-serve] listening on http://%s:%d (%s %s %s, loaded=%d, idle_unload=%ds)\n",
            host, port, info.model_variant, info.backend, info.quant, info.loaded, idle_unload_s);
    fflush(stderr);

    while (!g_stop) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(sfd, &rfds);
        struct timeval sel_tv = { 0, 200000 };
        int ready = select(sfd + 1, &rfds, NULL, NULL, &sel_tv);
        if (ready <= 0) continue;
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            break;
        }
        handle_client(&ctx, cfd);
    }

    close(sfd);
    g_stop = 1;
    pthread_join(wd_tid, NULL);
    pthread_mutex_destroy(&ctx.use_mu);
    cohere_asr_close(eng);
    return 0;
}
