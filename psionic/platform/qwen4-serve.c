/* Native OpenAI-compatible HTTP/SSE server for Psionic Qwen4 (/v1/chat/completions & /v1/responses).
   Links qwen4-metal.c (macOS) or qwen4-cuda.c (Linux/Windows), qwen4-gguf.c, qwen4-tokenizer.c,
   qwen4-vision.c, and #authority chat-encode.coax + tool-parse.coax + qsa.coax + mtp.coax + vision.coax. */
#ifndef _WIN32
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#endif

#include "qwen4-engine.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int sig) { (void)sig; g_stop = 1; }

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#ifdef _MSC_VER
#include <BaseTsd.h>
typedef SSIZE_T ssize_t;
#define strncasecmp _strnicmp
#else
#include <strings.h>
#endif
typedef CRITICAL_SECTION Q4Mutex;
static void q4_mutex_init(Q4Mutex *m)    { InitializeCriticalSection(m); }
static void q4_mutex_destroy(Q4Mutex *m) { DeleteCriticalSection(m); }
static void q4_mutex_lock(Q4Mutex *m)    { EnterCriticalSection(m); }
static void q4_mutex_unlock(Q4Mutex *m)  { LeaveCriticalSection(m); }
static int  q4_sock_close(int fd)        { return closesocket((SOCKET)(uintptr_t)fd); }
static int  q4_sock_eintr(void)          { return WSAGetLastError() == WSAEINTR; }
#define Q4_SOCK(fd) ((SOCKET)(uintptr_t)(fd))
static volatile LONG g_listen_fd = -1;
static BOOL WINAPI on_win_ctrl(DWORD ctrl) {
    (void)ctrl;
    g_stop = 1;
    LONG fd = InterlockedExchange(&g_listen_fd, -1);
    if (fd >= 0) closesocket((SOCKET)(uintptr_t)fd);
    return TRUE;
}
static double now_ms(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
typedef pthread_mutex_t Q4Mutex;
static void q4_mutex_init(Q4Mutex *m)    { pthread_mutex_init(m, NULL); }
static void q4_mutex_destroy(Q4Mutex *m) { pthread_mutex_destroy(m); }
static void q4_mutex_lock(Q4Mutex *m)    { pthread_mutex_lock(m); }
static void q4_mutex_unlock(Q4Mutex *m)  { pthread_mutex_unlock(m); }
static int  q4_sock_close(int fd)        { return close(fd); }
static int  q4_sock_eintr(void)          { return errno == EINTR; }
#define Q4_SOCK(fd) (fd)
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

static const char *backend_label(const Qwen4Session *s) {
    const char *bn = qwen4_backend_name(s);
    if (bn && strcmp(bn, "psionic-cuda") == 0) return "CUDA";
    return "Metal 4";
}

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} Buf;

static void buf_free(Buf *b) {
    if (!b) return;
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static int buf_reserve(Buf *b, size_t add) {
    if (b->len + add + 1u <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap * 2u : 1024u;
    while (ncap < b->len + add + 1u) ncap *= 2u;
    char *p = (char *)realloc(b->data, ncap);
    if (!p) return -1;
    b->data = p;
    b->cap = ncap;
    return 0;
}

static int buf_add(Buf *b, const char *s, size_t n) {
    if (n == 0) return 0;
    if (buf_reserve(b, n) != 0) return -1;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

static int buf_adds(Buf *b, const char *s) {
    return s ? buf_add(b, s, strlen(s)) : 0;
}

static int buf_addf(Buf *b, const char *fmt, ...) {
    char tmp[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) return -1;
    if ((size_t)n < sizeof(tmp)) return buf_add(b, tmp, (size_t)n);
    if (buf_reserve(b, (size_t)n) != 0) return -1;
    va_start(ap, fmt);
    vsnprintf(b->data + b->len, (size_t)n + 1u, fmt, ap);
    va_end(ap);
    b->len += (size_t)n;
    return 0;
}

static int buf_add_json_str(Buf *b, const char *s, size_t n) {
    if (buf_adds(b, "\"") != 0) return -1;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"')       { if (buf_adds(b, "\\\"") != 0) return -1; }
        else if (c == '\\') { if (buf_adds(b, "\\\\") != 0) return -1; }
        else if (c == '\n') { if (buf_adds(b, "\\n") != 0) return -1; }
        else if (c == '\r') { if (buf_adds(b, "\\r") != 0) return -1; }
        else if (c == '\t') { if (buf_adds(b, "\\t") != 0) return -1; }
        else if (c < 0x20)  { if (buf_addf(b, "\\u%04x", c) != 0) return -1; }
        else {
            char ch = (char)c;
            if (buf_add(b, &ch, 1) != 0) return -1;
        }
    }
    return buf_adds(b, "\"");
}

/* ---- Lightweight Zero-Dependency JSON Span Scanner ---- */

static const char *js_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *js_skip_string(const char *p, const char *end) {
    if (p >= end || *p != '"') return NULL;
    p++;
    while (p < end) {
        if (*p == '\\') {
            p += 2;
            if (p > end) return NULL;
        } else if (*p == '"') {
            return p + 1;
        } else {
            p++;
        }
    }
    return NULL;
}

static const char *js_skip_value(const char *p, const char *end) {
    p = js_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return js_skip_string(p, end);
    if (*p == '{' || *p == '[') {
        char open = *p, close = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = js_skip_string(p, end);
                if (!p) return NULL;
            } else {
                if (*p == open) depth++;
                else if (*p == close) depth--;
                p++;
            }
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
        p++;
    }
    return p;
}

static char *js_unescape_string(const char *q_start, const char *q_end, size_t *out_len) {
    if (!q_start || !q_end || q_end < q_start + 2 || *q_start != '"' || *(q_end - 1) != '"') return NULL;
    size_t raw_n = (size_t)(q_end - q_start - 2);
    char *out = (char *)malloc(raw_n + 1u);
    if (!out) return NULL;
    size_t w = 0;
    const char *p = q_start + 1;
    const char *lim = q_end - 1;
    while (p < lim) {
        if (*p == '\\' && p + 1 < lim) {
            p++;
            switch (*p) {
                case '"':  out[w++] = '"'; p++; break;
                case '\\': out[w++] = '\\'; p++; break;
                case '/':  out[w++] = '/'; p++; break;
                case 'b':  out[w++] = '\b'; p++; break;
                case 'f':  out[w++] = '\f'; p++; break;
                case 'n':  out[w++] = '\n'; p++; break;
                case 'r':  out[w++] = '\r'; p++; break;
                case 't':  out[w++] = '\t'; p++; break;
                case 'u':
                    if (p + 4 < lim) {
                        unsigned cp = 0;
                        for (int k = 1; k <= 4; k++) {
                            char hc = p[k];
                            unsigned v = (hc >= '0' && hc <= '9') ? (unsigned)(hc - '0') :
                                         (hc >= 'a' && hc <= 'f') ? (unsigned)(hc - 'a' + 10) :
                                         (hc >= 'A' && hc <= 'F') ? (unsigned)(hc - 'A' + 10) : 0u;
                            cp = (cp << 4) | v;
                        }
                        if (cp < 0x80u) out[w++] = (char)cp;
                        else if (cp < 0x800u) {
                            out[w++] = (char)(0xc0u | (cp >> 6));
                            out[w++] = (char)(0x80u | (cp & 0x3fu));
                        } else {
                            out[w++] = (char)(0xe0u | (cp >> 12));
                            out[w++] = (char)(0x80u | ((cp >> 6) & 0x3fu));
                            out[w++] = (char)(0x80u | (cp & 0x3fu));
                        }
                        p += 5;
                    } else {
                        out[w++] = *p++;
                    }
                    break;
                default: out[w++] = *p++; break;
            }
        } else {
            out[w++] = *p++;
        }
    }
    out[w] = '\0';
    if (out_len) *out_len = w;
    return out;
}

/* Finds top-level key `want_key` inside JSON object `[obj, obj_end)` and returns its value span `[v0, v1)`. */
static int js_obj_get(const char *obj, const char *obj_end, const char *want_key,
                      const char **out_v0, const char **out_v1) {
    const char *p = js_skip_ws(obj, obj_end);
    if (p >= obj_end || *p != '{') return 0;
    p++;
    size_t want_len = strlen(want_key);
    while (p < obj_end) {
        p = js_skip_ws(p, obj_end);
        if (p >= obj_end || *p == '}') return 0;
        if (*p != '"') return 0;
        const char *k_end = js_skip_string(p, obj_end);
        if (!k_end) return 0;
        size_t klen = 0;
        char *kstr = js_unescape_string(p, k_end, &klen);
        p = js_skip_ws(k_end, obj_end);
        if (p >= obj_end || *p != ':') { free(kstr); return 0; }
        p = js_skip_ws(p + 1, obj_end);
        const char *v_end = js_skip_value(p, obj_end);
        if (!v_end) { free(kstr); return 0; }
        int match = (kstr && klen == want_len && memcmp(kstr, want_key, want_len) == 0);
        free(kstr);
        if (match) {
            *out_v0 = p;
            *out_v1 = v_end;
            return 1;
        }
        p = js_skip_ws(v_end, obj_end);
        if (p < obj_end && *p == ',') p++;
    }
    return 0;
}

static int js_get_bool(const char *obj, const char *end, const char *key, int def_val) {
    const char *v0 = NULL, *v1 = NULL;
    if (!js_obj_get(obj, end, key, &v0, &v1)) return def_val;
    size_t n = (size_t)(v1 - v0);
    if (n == 4 && memcmp(v0, "true", 4) == 0) return 1;
    if (n == 5 && memcmp(v0, "false", 5) == 0) return 0;
    return def_val;
}

static double js_get_num(const char *obj, const char *end, const char *key, double def_val) {
    const char *v0 = NULL, *v1 = NULL;
    if (!js_obj_get(obj, end, key, &v0, &v1)) return def_val;
    char tmp[64];
    size_t n = (size_t)(v1 - v0);
    if (n == 0 || n >= sizeof(tmp)) return def_val;
    memcpy(tmp, v0, n);
    tmp[n] = '\0';
    char *ep = NULL;
    double v = strtod(tmp, &ep);
    return (ep && ep != tmp) ? v : def_val;
}

static char *js_get_str_alloc(const char *obj, const char *end, const char *key) {
    const char *v0 = NULL, *v1 = NULL;
    if (!js_obj_get(obj, end, key, &v0, &v1)) return NULL;
    return js_unescape_string(v0, v1, NULL);
}

/* ---- Socket Send Helpers ---- */

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
#ifdef _WIN32
        int chunk = (len > 65536u) ? 65536 : (int)len;
        int n = send((SOCKET)(uintptr_t)fd, (const char *)p, chunk, 0);
#else
        ssize_t n = send(fd, p, len, 0);
#endif
        if (n < 0) {
            if (q4_sock_eintr()) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int send_json_resp(int fd, int status, const char *reason, const char *json, size_t json_len) {
    char hdr[512];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 %d %s\r\n"
                      "Content-Type: application/json; charset=utf-8\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                      "Content-Length: %zu\r\n"
                      "Connection: close\r\n\r\n",
                      status, reason, json_len);
    if (write_all(fd, hdr, (size_t)hn) != 0) return -1;
    return write_all(fd, json, json_len);
}

static int send_error_json(int fd, int status, const char *reason, const char *msg) {
    Buf b = {0};
    buf_adds(&b, "{\"error\":{\"message\":");
    buf_add_json_str(&b, msg ? msg : "error", msg ? strlen(msg) : 5u);
    buf_adds(&b, ",\"type\":\"invalid_request_error\"}}");
    int rc = send_json_resp(fd, status, reason, b.data ? b.data : "{}", b.len);
    buf_free(&b);
    return rc;
}

static int send_sse_headers(int fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    return write_all(fd, hdr, strlen(hdr));
}

static int send_sse_event(int fd, const char *event_name, const char *json_data) {
    Buf b = {0};
    if (event_name && event_name[0]) buf_addf(&b, "event: %s\n", event_name);
    buf_addf(&b, "data: %s\n\n", json_data);
    int rc = write_all(fd, b.data, b.len);
    buf_free(&b);
    return rc;
}

static int send_sse_oa_status(int fd, const char *phase, const char *detail,
                              int prompt_tokens, int cached_tokens,
                              int prefill_done, int prefill_total, double prefill_tps) {
    Buf b = {0};
    buf_adds(&b, ": oa-status {\"phase\":");
    buf_add_json_str(&b, phase ? phase : "", phase ? strlen(phase) : 0);
    buf_adds(&b, ",\"detail\":");
    buf_add_json_str(&b, detail ? detail : "", detail ? strlen(detail) : 0);
    buf_addf(&b, ",\"prompt_tokens\":%d,\"cached_tokens\":%d,\"prefill_done\":%d,\"prefill_total\":%d,\"prefill_tps\":%.1f}\n\n",
             prompt_tokens, cached_tokens, prefill_done, prefill_total, prefill_tps);
    int rc = write_all(fd, b.data, b.len);
    buf_free(&b);
    return rc;
}

typedef struct {
    int fd;
    int prompt_tokens;
    int cached_tokens;
    const char *backend;
} SsePrefillCtx;

static void on_sse_prefill_progress(void *vctx, int done_tokens, int total_tokens, double elapsed_ms) {
    SsePrefillCtx *ctx = (SsePrefillCtx *)vctx;
    if (!ctx) return;
    double tps = (elapsed_ms > 0.5 && done_tokens > 0) ? ((double)done_tokens * 1000.0 / elapsed_ms) : 0.0;
    char detail[192];
    if (ctx->cached_tokens > 0) {
        if (tps > 0.5) {
            snprintf(detail, sizeof(detail), "%d / %d new tokens (%d cached) · %.0f tok/s",
                     done_tokens, total_tokens, ctx->cached_tokens, tps);
        } else {
            snprintf(detail, sizeof(detail), "%d / %d new tokens (%d cached)",
                     done_tokens, total_tokens, ctx->cached_tokens);
        }
    } else if (tps > 0.5) {
        snprintf(detail, sizeof(detail), "%d / %d tokens · %.0f tok/s", done_tokens, total_tokens, tps);
    } else {
        snprintf(detail, sizeof(detail), "%d / %d tokens · %s",
                 done_tokens, total_tokens, ctx->backend ? ctx->backend : "Psionic");
    }
    send_sse_oa_status(ctx->fd, "Prefilling prompt…", detail,
                       ctx->prompt_tokens, ctx->cached_tokens, done_tokens, total_tokens, tps);
}
typedef struct {
    Qwen4Session *sess;
    Q4Mutex       mu;
    const char   *model_id;
    int           default_draft_k;
    uint64_t      req_seq;
    uint64_t      rng_state;
} ServerState;

#define MAX_REQ_IMAGES 16

typedef struct {
    char  *urls[MAX_REQ_IMAGES];
    int    count;
} ImageList;

static void image_list_free(ImageList *il) {
    if (!il) return;
    for (int i = 0; i < il->count; i++) free(il->urls[i]);
    memset(il, 0, sizeof(*il));
}

/* Normalizes a `content` value (`"str"` or `[...]`) into a single JSON string in `out_json`,
   extracting `image_url` / `input_image` URLs into `imgs` and inserting `<<__PSIONIC_QWEN4_IMG_%d__>>`. */
static int normalize_content_field(const char *c0, const char *c1, Buf *out_json, ImageList *imgs,
                                   char *err, size_t err_cap) {
    c0 = js_skip_ws(c0, c1);
    if (c0 >= c1) return buf_adds(out_json, "\"\"");
    if (c1 - c0 == 4 && memcmp(c0, "null", 4) == 0) return buf_adds(out_json, "\"\"");
    if (*c0 == '"') return buf_add(out_json, c0, (size_t)(c1 - c0));
    if (*c0 != '[') {
        set_err_str:
        snprintf(err, err_cap, "message content must be string, array, or null");
        return -1;
    }

    Buf flat = {0};
    const char *p = c0 + 1;
    while (p < c1) {
        p = js_skip_ws(p, c1);
        if (p >= c1 || *p == ']') break;
        const char *el_end = js_skip_value(p, c1);
        if (!el_end) { buf_free(&flat); goto set_err_str; }

        if (*p == '{') {
            char *tp = js_get_str_alloc(p, el_end, "type");
            if (tp && (strcmp(tp, "text") == 0 || strcmp(tp, "input_text") == 0 || strcmp(tp, "output_text") == 0)) {
                const char *tv0 = NULL, *tv1 = NULL;
                if (js_obj_get(p, el_end, "text", &tv0, &tv1) && *tv0 == '"') {
                    size_t tn = 0;
                    char *ts = js_unescape_string(tv0, tv1, &tn);
                    if (ts) { buf_add(&flat, ts, tn); free(ts); }
                }
            } else if (tp && (strcmp(tp, "image_url") == 0 || strcmp(tp, "input_image") == 0)) {
                char *url = NULL;
                const char *iv0 = NULL, *iv1 = NULL;
                if (js_obj_get(p, el_end, "image_url", &iv0, &iv1)) {
                    if (*iv0 == '"') url = js_unescape_string(iv0, iv1, NULL);
                    else if (*iv0 == '{') url = js_get_str_alloc(iv0, iv1, "url");
                }
                if (!url) url = js_get_str_alloc(p, el_end, "url");
                if (!url || !url[0]) {
                    free(url); free(tp); buf_free(&flat);
                    snprintf(err, err_cap, "image_url / input_image missing url");
                    return -1;
                }
                if (imgs->count >= MAX_REQ_IMAGES) {
                    free(url); free(tp); buf_free(&flat);
                    snprintf(err, err_cap, "too many images in request");
                    return -1;
                }
                int idx = imgs->count++;
                imgs->urls[idx] = url;
                buf_addf(&flat, "<<__PSIONIC_QWEN4_IMG_%d__>>", idx);
            }
            free(tp);
        }
        p = js_skip_ws(el_end, c1);
        if (p < c1 && *p == ',') p++;
    }
    int rc = buf_add_json_str(out_json, flat.data ? flat.data : "", flat.len);
    buf_free(&flat);
    return rc;
}

/* Rewrites a `/v1/chat/completions` messages array so array-typed multimodal content items
   become normalized strings while preserving tool_calls, reasoning_content, tool_call_id, etc. */
static int normalize_chat_messages(const char *m0, const char *m1, Buf *out_msgs, ImageList *imgs,
                                   char *err, size_t err_cap) {
    m0 = js_skip_ws(m0, m1);
    if (m0 >= m1 || *m0 != '[') {
        snprintf(err, err_cap, "messages must be a JSON array");
        return -1;
    }
    buf_adds(out_msgs, "[");
    const char *p = m0 + 1;
    int first_msg = 1;
    while (p < m1) {
        p = js_skip_ws(p, m1);
        if (p >= m1 || *p == ']') break;
        const char *obj_end = js_skip_value(p, m1);
        if (!obj_end || *p != '{') {
            snprintf(err, err_cap, "each message must be a JSON object");
            return -1;
        }
        if (!first_msg) buf_adds(out_msgs, ",");
        first_msg = 0;

        /* Copy all fields of message object, normalizing `content` if it is an array */
        buf_adds(out_msgs, "{");
        const char *q = p + 1;
        int first_kv = 1;
        while (q < obj_end) {
            q = js_skip_ws(q, obj_end);
            if (q >= obj_end || *q == '}') break;
            const char *k_end = js_skip_string(q, obj_end);
            if (!k_end) return -1;
            size_t klen = 0;
            char *kname = js_unescape_string(q, k_end, &klen);
            const char *colon = js_skip_ws(k_end, obj_end);
            if (!kname || colon >= obj_end || *colon != ':') { free(kname); return -1; }
            const char *v0 = js_skip_ws(colon + 1, obj_end);
            const char *v1 = js_skip_value(v0, obj_end);
            if (!v1) { free(kname); return -1; }

            if (!first_kv) buf_adds(out_msgs, ",");
            first_kv = 0;
            buf_add(out_msgs, q, (size_t)(k_end - q));
            buf_adds(out_msgs, ":");
            if (strcmp(kname, "content") == 0 && *v0 == '[') {
                if (normalize_content_field(v0, v1, out_msgs, imgs, err, err_cap) != 0) {
                    free(kname);
                    return -1;
                }
            } else {
                buf_add(out_msgs, v0, (size_t)(v1 - v0));
            }
            free(kname);
            q = js_skip_ws(v1, obj_end);
            if (q < obj_end && *q == ',') q++;
        }
        buf_adds(out_msgs, "}");
        p = js_skip_ws(obj_end, m1);
        if (p < m1 && *p == ',') p++;
    }
    buf_adds(out_msgs, "]");
    return 0;
}

/* Converts OpenAI `/v1/responses` request (`instructions`, `input`, `tools`) into canonical chat `messages` + `tools`. */
static int convert_responses_request(const char *body, const char *body_end,
                                     Buf *out_msgs, Buf *out_tools, ImageList *imgs,
                                     char *err, size_t err_cap) {
    buf_adds(out_msgs, "[");
    int count = 0;

    char *instr = js_get_str_alloc(body, body_end, "instructions");
    if (instr && instr[0]) {
        buf_adds(out_msgs, "{\"role\":\"system\",\"content\":");
        buf_add_json_str(out_msgs, instr, strlen(instr));
        buf_adds(out_msgs, "}");
        count++;
    }
    free(instr);

    const char *in0 = NULL, *in1 = NULL;
    if (!js_obj_get(body, body_end, "input", &in0, &in1)) {
        snprintf(err, err_cap, "missing required field 'input'");
        return -1;
    }
    in0 = js_skip_ws(in0, in1);
    if (*in0 == '"') {
        if (count++ > 0) buf_adds(out_msgs, ",");
        buf_adds(out_msgs, "{\"role\":\"user\",\"content\":");
        buf_add(out_msgs, in0, (size_t)(in1 - in0));
        buf_adds(out_msgs, "}");
    } else if (*in0 == '[') {
        const char *p = in0 + 1;
        while (p < in1) {
            p = js_skip_ws(p, in1);
            if (p >= in1 || *p == ']') break;
            const char *el_end = js_skip_value(p, in1);
            if (!el_end || *p != '{') { snprintf(err, err_cap, "invalid input item"); return -1; }
            char *tp = js_get_str_alloc(p, el_end, "type");
            if (tp && strcmp(tp, "function_call_output") == 0) {
                const char *ov0 = NULL, *ov1 = NULL;
                if (count++ > 0) buf_adds(out_msgs, ",");
                buf_adds(out_msgs, "{\"role\":\"tool\",\"content\":");
                if (js_obj_get(p, el_end, "output", &ov0, &ov1) && *ov0 == '"') buf_add(out_msgs, ov0, (size_t)(ov1 - ov0));
                else buf_adds(out_msgs, "\"\"");
                buf_adds(out_msgs, "}");
            } else if (tp && strcmp(tp, "function_call") == 0) {
                char *fn_name = js_get_str_alloc(p, el_end, "name");
                char *fn_args = js_get_str_alloc(p, el_end, "arguments");
                if (count++ > 0) buf_adds(out_msgs, ",");
                buf_adds(out_msgs, "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"type\":\"function\",\"function\":{\"name\":");
                buf_add_json_str(out_msgs, fn_name ? fn_name : "", fn_name ? strlen(fn_name) : 0);
                buf_adds(out_msgs, ",\"arguments\":");
                buf_add_json_str(out_msgs, fn_args ? fn_args : "{}", fn_args ? strlen(fn_args) : 2);
                buf_adds(out_msgs, "}}]}");
                free(fn_name); free(fn_args);
            } else {
                char *role = js_get_str_alloc(p, el_end, "role");
                const char *cv0 = NULL, *cv1 = NULL;
                if (count++ > 0) buf_adds(out_msgs, ",");
                buf_adds(out_msgs, "{\"role\":");
                buf_add_json_str(out_msgs, role ? role : "user", role ? strlen(role) : 4);
                buf_adds(out_msgs, ",\"content\":");
                if (js_obj_get(p, el_end, "content", &cv0, &cv1)) {
                    if (normalize_content_field(cv0, cv1, out_msgs, imgs, err, err_cap) != 0) {
                        free(role); free(tp); return -1;
                    }
                } else {
                    buf_adds(out_msgs, "\"\"");
                }
                buf_adds(out_msgs, "}");
                free(role);
            }
            free(tp);
            p = js_skip_ws(el_end, in1);
            if (p < in1 && *p == ',') p++;
        }
    } else {
        snprintf(err, err_cap, "input must be string or array");
        return -1;
    }
    buf_adds(out_msgs, "]");

    /* Normalize tools: Responses API allows flat {"type":"function","name":...,"parameters":...} */
    const char *t0 = NULL, *t1 = NULL;
    if (js_obj_get(body, body_end, "tools", &t0, &t1) && *t0 == '[') {
        buf_adds(out_tools, "[");
        const char *p = t0 + 1;
        int ft = 1;
        while (p < t1) {
            p = js_skip_ws(p, t1);
            if (p >= t1 || *p == ']') break;
            const char *te = js_skip_value(p, t1);
            if (!te || *p != '{') return -1;
            if (!ft) buf_adds(out_tools, ",");
            ft = 0;
            const char *fv0 = NULL, *fv1 = NULL;
            if (js_obj_get(p, te, "function", &fv0, &fv1)) {
                buf_add(out_tools, p, (size_t)(te - p));
            } else {
                /* Wrap flat tool into {"type":"function","function":{...}} */
                buf_adds(out_tools, "{\"type\":\"function\",\"function\":");
                buf_add(out_tools, p, (size_t)(te - p));
                buf_adds(out_tools, "}");
            }
            p = js_skip_ws(te, t1);
            if (p < t1 && *p == ',') p++;
        }
        buf_adds(out_tools, "]");
    }
    return 0;
}

/* Builds full token array (and optional multimodal mask + embeddings + 3D M-RoPE) from encoded chat segments! */
typedef struct {
    int32_t       *ids;
    int            n_ids;
    uint8_t       *ov_mask;
    float         *ov_embd;
    Qwen4MropePos *mrope;
    int            n_vis_tokens;
    int            effort_code;
} PreparedPrompt;

static void prepared_prompt_free(PreparedPrompt *pp) {
    if (!pp) return;
    free(pp->ids);
    free(pp->ov_mask);
    free(pp->ov_embd);
    free(pp->mrope);
    memset(pp, 0, sizeof(*pp));
}

static int build_prepared_prompt(Qwen4Session *s,
                                 const char *msgs_json, size_t msgs_len,
                                 const char *tools_json, size_t tools_len,
                                 const Qwen4ChatOptions *copts,
                                 const ImageList *imgs,
                                 PreparedPrompt *out,
                                 char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(s);

    if (imgs->count == 0) {
        int32_t *labels = NULL;
        size_t n_tok = 0;
        int rc = qwen4_encode_chat_tokens(tok, msgs_json, msgs_len, tools_json, tools_len,
                                          copts, &out->ids, &labels, &n_tok, &out->effort_code, err, err_cap);
        free(labels);
        if (rc != QWEN4_OK) return -1;
        out->n_ids = (int)n_tok;
        return 0;
    }

    const Qwen4VisionEncoder *venc = qwen4_session_vision(s);
    if (!venc) {
        snprintf(err, err_cap, "multimodal image_url/input_image requires server started with --mmproj");
        return -2; /* Caller maps -2 -> HTTP 400 */
    }

    /* Encode all images first */
    float *img_embds[MAX_REQ_IMAGES] = {0};
    Qwen4VisionGrid grids[MAX_REQ_IMAGES];
    Qwen4VisionSpan spans[MAX_REQ_IMAGES];
    size_t total_vis_toks = 0;

    for (int i = 0; i < imgs->count; i++) {
        if (qwen4_vision_encode_image(venc, imgs->urls[i], 0, 0, &img_embds[i], &grids[i], err, err_cap) != QWEN4_VISION_OK) {
            for (int k = 0; k < i; k++) free(img_embds[k]);
            return -2;
        }
        spans[i].merged_t = grids[i].grid_t;
        spans[i].merged_h = grids[i].merged_h;
        spans[i].merged_w = grids[i].merged_w;
        spans[i].is_video = 0;
        total_vis_toks += (size_t)grids[i].n_vis_tokens;
    }

    Qwen4EncodedSegment *segs = NULL;
    size_t n_segs = 0, rlen = 0;
    char *rbuf = NULL;
    if (qwen4_encode_chat_segments(msgs_json, msgs_len, tools_json, tools_len, copts,
                                   &segs, &n_segs, &rbuf, &rlen, &out->effort_code, err, err_cap) != QWEN4_OK) {
        for (int i = 0; i < imgs->count; i++) free(img_embds[i]);
        return -1;
    }

    /* Pack contiguous vision embeddings */
    const size_t dim = (size_t)qwen4_session_gguf(s)->hp.n_embd;
    out->ov_embd = (float *)malloc(total_vis_toks * dim * sizeof(float));
    size_t emb_off = 0;
    for (int i = 0; i < imgs->count; i++) {
        size_t nt = (size_t)grids[i].n_vis_tokens;
        memcpy(out->ov_embd + emb_off * dim, img_embds[i], nt * dim * sizeof(float));
        emb_off += nt;
        free(img_embds[i]);
    }

    size_t cap_ids = rlen + total_vis_toks + 256u;
    out->ids = (int32_t *)malloc(cap_ids * sizeof(int32_t));
    out->ov_mask = (uint8_t *)calloc(cap_ids, 1);
    size_t w_tok = 0;

    for (size_t si = 0; si < n_segs; si++) {
        const char *seg_s = rbuf + segs[si].off;
        size_t seg_n = segs[si].len;
        int allow_sp = segs[si].allow_special;

        size_t cur = 0;
        while (cur < seg_n) {
            const char *mk = NULL;
            int found_idx = -1;
            size_t mk_len = 0;
            for (int ii = 0; ii < imgs->count; ii++) {
                char pat[64];
                int pn = snprintf(pat, sizeof(pat), "<<__PSIONIC_QWEN4_IMG_%d__>>", ii);
                const char *hit = strstr(seg_s + cur, pat);
                if (hit && (size_t)(hit - seg_s) + (size_t)pn <= seg_n) {
                    if (!mk || hit < mk) { mk = hit; found_idx = ii; mk_len = (size_t)pn; }
                }
            }
            size_t chunk_end = mk ? (size_t)(mk - seg_s) : seg_n;
            if (chunk_end > cur) {
                int32_t *sub_ids = NULL;
                size_t n_sub = 0;
                if (qwen4_tokenize_segment_alloc(tok, seg_s + cur, chunk_end - cur, allow_sp, &sub_ids, &n_sub) != QWEN4_OK) {
                    free(segs); free(rbuf); prepared_prompt_free(out); return -1;
                }
                memcpy(out->ids + w_tok, sub_ids, n_sub * sizeof(int32_t));
                w_tok += n_sub;
                free(sub_ids);
            }
            if (mk) {
                out->ids[w_tok++] = QWEN4_VISION_START_TOKEN;
                for (int64_t v = 0; v < grids[found_idx].n_vis_tokens; v++) {
                    out->ov_mask[w_tok] = 1;
                    out->ids[w_tok++] = QWEN4_IMAGE_PAD_TOKEN;
                }
                out->ids[w_tok++] = QWEN4_VISION_END_TOKEN;
                cur = chunk_end + mk_len;
            } else {
                break;
            }
        }
    }
    free(segs);
    free(rbuf);

    out->n_ids = (int)w_tok;
    out->n_vis_tokens = (int)total_vis_toks;

    int32_t *pt = (int32_t *)malloc(w_tok * sizeof(int32_t));
    int32_t *ph = (int32_t *)malloc(w_tok * sizeof(int32_t));
    int32_t *pw = (int32_t *)malloc(w_tok * sizeof(int32_t));
    Qwen4MropePlan mplan;
    if (qwen4_vision_mrope_positions(out->ids, w_tok, spans, (size_t)imgs->count, 0, pt, ph, pw, &mplan) != QWEN4_VISION_OK) {
        free(pt); free(ph); free(pw); prepared_prompt_free(out);
        snprintf(err, err_cap, "qwen4_vision_mrope_positions failed");
        return -1;
    }
    out->mrope = (Qwen4MropePos *)malloc(w_tok * sizeof(Qwen4MropePos));
    for (size_t i = 0; i < w_tok; i++) {
        out->mrope[i].t = pt[i];
        out->mrope[i].h = ph[i];
        out->mrope[i].w = pw[i];
    }
    free(pt); free(ph); free(pw);
    return 0;
}

/* ---- HTTP Endpoints: /health, /v1/models, /v1/chat/completions, /v1/responses ---- */

static void handle_health(ServerState *sv, int fd) {
    Buf b = {0};
    const Qwen4EngineBudget *bg = qwen4_session_budget(sv->sess);
    int64_t alloc_mb = qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL);
    buf_adds(&b, "{\"status\":\"ok\",\"backend\":");
    buf_add_json_str(&b, qwen4_backend_name(sv->sess), strlen(qwen4_backend_name(sv->sess)));
    buf_adds(&b, ",\"model\":");
    buf_add_json_str(&b, sv->model_id, strlen(sv->model_id));
    buf_addf(&b, ",\"mtp_ready\":%s,\"vision_ready\":%s,\"max_ctx\":%d,\"allocated_mb\":%" PRId64 ",\"ple_mmap_mb\":%" PRId64 "}",
             qwen4_session_mtp_ready(sv->sess) ? "true" : "false",
             qwen4_session_vision_ready(sv->sess) ? "true" : "false",
             qwen4_session_max_ctx(sv->sess),
             alloc_mb,
             bg ? bg->ple_mmap_mb : 0);
    send_json_resp(fd, 200, "OK", b.data, b.len);
    buf_free(&b);
}

static void handle_models(ServerState *sv, int fd) {
    Buf b = {0};
    buf_adds(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    buf_add_json_str(&b, sv->model_id, strlen(sv->model_id));
    buf_addf(&b, ",\"object\":\"model\",\"owned_by\":\"psionic\",\"max_model_len\":%d}]}",
             qwen4_session_max_ctx(sv->sess));
    send_json_resp(fd, 200, "OK", b.data, b.len);
    buf_free(&b);
}

static int parse_tri_bool(const char *obj, const char *end, const char *key) {
    const char *v0 = NULL, *v1 = NULL;
    if (!js_obj_get(obj, end, key, &v0, &v1)) return QWEN4_TRI_NONE;
    size_t n = (size_t)(v1 - v0);
    if (n == 4 && memcmp(v0, "true", 4) == 0) return QWEN4_TRI_TRUE;
    if (n == 5 && memcmp(v0, "false", 5) == 0) return QWEN4_TRI_FALSE;
    return QWEN4_TRI_NONE;
}

static void emit_chat_sse_delta(int fd, const char *req_id, const char *model_id, int64_t created,
                                const Qwen4ParseDelta *d, int *io_tool_idx) {
    if (d->reasoning_len > 0 || d->content_len > 0) {
        Buf ev = {0};
        buf_adds(&ev, "{\"id\":");
        buf_add_json_str(&ev, req_id, strlen(req_id));
        buf_addf(&ev, ",\"object\":\"chat.completion.chunk\",\"created\":%" PRId64 ",\"model\":", created);
        buf_add_json_str(&ev, model_id, strlen(model_id));
        buf_adds(&ev, ",\"choices\":[{\"index\":0,\"delta\":{");
        int need_comma = 0;
        if (d->reasoning_len > 0) {
            buf_adds(&ev, "\"reasoning_content\":");
            buf_add_json_str(&ev, d->reasoning, d->reasoning_len);
            need_comma = 1;
        }
        if (d->content_len > 0) {
            if (need_comma) buf_adds(&ev, ",");
            buf_adds(&ev, "\"content\":");
            buf_add_json_str(&ev, d->content, d->content_len);
        }
        buf_adds(&ev, "},\"finish_reason\":null}]}");
        send_sse_event(fd, NULL, ev.data);
        buf_free(&ev);
    }
    for (size_t i = 0; i < d->n_calls; i++) {
        int tidx = (*io_tool_idx)++;
        char call_id[48];
        snprintf(call_id, sizeof(call_id), "call_%s_%d", req_id + 9, tidx);
        Buf ev = {0};
        buf_adds(&ev, "{\"id\":");
        buf_add_json_str(&ev, req_id, strlen(req_id));
        buf_addf(&ev, ",\"object\":\"chat.completion.chunk\",\"created\":%" PRId64 ",\"model\":", created);
        buf_add_json_str(&ev, model_id, strlen(model_id));
        buf_addf(&ev, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":", tidx);
        buf_add_json_str(&ev, call_id, strlen(call_id));
        buf_adds(&ev, ",\"type\":\"function\",\"function\":{\"name\":");
        buf_add_json_str(&ev, d->calls[i].name, strlen(d->calls[i].name));
        buf_adds(&ev, ",\"arguments\":");
        buf_add_json_str(&ev, d->calls[i].arguments_json, strlen(d->calls[i].arguments_json));
        buf_adds(&ev, "}}]},\"finish_reason\":null}]}");
        send_sse_event(fd, NULL, ev.data);
        buf_free(&ev);
    }
}

static void emit_resp_sse_delta(int fd, const char *req_id, const Qwen4ParseDelta *d, int *io_tool_idx) {
    if (d->reasoning_len > 0) {
        Buf ev = {0};
        buf_adds(&ev, "{\"type\":\"response.reasoning_summary_text.delta\",\"delta\":");
        buf_add_json_str(&ev, d->reasoning, d->reasoning_len);
        buf_adds(&ev, "}");
        send_sse_event(fd, "response.reasoning_summary_text.delta", ev.data);
        buf_free(&ev);
    }
    if (d->content_len > 0) {
        Buf ev = {0};
        buf_adds(&ev, "{\"type\":\"response.output_text.delta\",\"delta\":");
        buf_add_json_str(&ev, d->content, d->content_len);
        buf_adds(&ev, "}");
        send_sse_event(fd, "response.output_text.delta", ev.data);
        buf_free(&ev);
    }
    for (size_t i = 0; i < d->n_calls; i++) {
        int tidx = (*io_tool_idx)++;
        char call_id[48];
        snprintf(call_id, sizeof(call_id), "call_%s_%d", req_id + 5, tidx);
        Buf ev = {0};
        buf_adds(&ev, "{\"type\":\"response.function_call_arguments.done\",\"call_id\":");
        buf_add_json_str(&ev, call_id, strlen(call_id));
        buf_adds(&ev, ",\"name\":");
        buf_add_json_str(&ev, d->calls[i].name, strlen(d->calls[i].name));
        buf_adds(&ev, ",\"arguments\":");
        buf_add_json_str(&ev, d->calls[i].arguments_json, strlen(d->calls[i].arguments_json));
        buf_adds(&ev, "}");
        send_sse_event(fd, "response.function_call_arguments.done", ev.data);
        buf_free(&ev);
    }
}

static void handle_inference(ServerState *sv, int fd, const char *body, size_t body_len, int is_responses) {
    const char *end = body + body_len;
    int stream = js_get_bool(body, end, "stream", 0);
    int cache_prompt = js_get_bool(body, end, "cache_prompt", 1);
    int max_tok = (int)js_get_num(body, end, "max_tokens", -1.0);
    if (max_tok <= 0) max_tok = (int)js_get_num(body, end, "max_completion_tokens", -1.0);
    if (max_tok <= 0) max_tok = (int)js_get_num(body, end, "max_output_tokens", 512.0);
    if (max_tok <= 0) max_tok = 512;

    Qwen4SampleParams sp_cfg;
    memset(&sp_cfg, 0, sizeof(sp_cfg));
    sp_cfg.temperature = (float)js_get_num(body, end, "temperature", 0.0);
    sp_cfg.top_p = (float)js_get_num(body, end, "top_p", 1.0);
    sp_cfg.top_k = (int)js_get_num(body, end, "top_k", 0.0);
    sp_cfg.presence_penalty = (float)js_get_num(body, end, "presence_penalty", 0.0);
    sp_cfg.frequency_penalty = (float)js_get_num(body, end, "frequency_penalty", 0.0);

    int draft_k = (int)js_get_num(body, end, "draft_k", (double)sv->default_draft_k);
    if (draft_k < 0) draft_k = 0;
    if (draft_k > 4) draft_k = 4;

    Qwen4ChatOptions copts = qwen4_chat_options_default();
    copts.add_generation_prompt = 1;
    copts.enable_thinking = parse_tri_bool(body, end, "enable_thinking");
    const char *kw0 = NULL, *kw1 = NULL;
    if (copts.enable_thinking == QWEN4_TRI_NONE && js_obj_get(body, end, "chat_template_kwargs", &kw0, &kw1)) {
        copts.enable_thinking = parse_tri_bool(kw0, kw1, "enable_thinking");
    }
    char *effort_str = js_get_str_alloc(body, end, "reasoning_effort");
    const char *ro0 = NULL, *ro1 = NULL;
    if (!effort_str && js_obj_get(body, end, "reasoning", &ro0, &ro1)) {
        effort_str = js_get_str_alloc(ro0, ro1, "effort");
    }
    copts.reasoning_effort = effort_str;

    Buf msgs_buf = {0}, tools_buf = {0};
    ImageList imgs = {0};
    char err[512] = {0};

    if (is_responses) {
        if (convert_responses_request(body, end, &msgs_buf, &tools_buf, &imgs, err, sizeof(err)) != 0) {
            free(effort_str); buf_free(&msgs_buf); buf_free(&tools_buf); image_list_free(&imgs);
            send_error_json(fd, 400, "Bad Request", err[0] ? err : "invalid responses request");
            return;
        }
    } else {
        const char *m0 = NULL, *m1 = NULL;
        if (!js_obj_get(body, end, "messages", &m0, &m1)) {
            free(effort_str);
            send_error_json(fd, 400, "Bad Request", "missing messages array");
            return;
        }
        if (normalize_chat_messages(m0, m1, &msgs_buf, &imgs, err, sizeof(err)) != 0) {
            free(effort_str); buf_free(&msgs_buf); image_list_free(&imgs);
            send_error_json(fd, 400, "Bad Request", err[0] ? err : "invalid messages array");
            return;
        }
        const char *t0 = NULL, *t1 = NULL;
        if (js_obj_get(body, end, "tools", &t0, &t1) && *t0 == '[') {
            buf_add(&tools_buf, t0, (size_t)(t1 - t0));
        }
    }

    q4_mutex_lock(&sv->mu);
    uint64_t seq = ++sv->req_seq;
    int64_t created = (int64_t)time(NULL);
    char req_id[64];
    snprintf(req_id, sizeof(req_id), "%s-%" PRIu64, is_responses ? "resp" : "chatcmpl", seq);

    PreparedPrompt pp;
    int prep_rc = build_prepared_prompt(sv->sess, msgs_buf.data, msgs_buf.len,
                                        tools_buf.data, tools_buf.len, &copts, &imgs, &pp, err, sizeof(err));
    free(effort_str);
    buf_free(&msgs_buf);
    if (prep_rc != 0) {
        q4_mutex_unlock(&sv->mu);
        buf_free(&tools_buf);
        image_list_free(&imgs);
        send_error_json(fd, 400, "Bad Request", err[0] ? err : "failed to encode chat prompt");
        return;
    }

    if (pp.n_ids + 4 >= qwen4_session_max_ctx(sv->sess)) {
        q4_mutex_unlock(&sv->mu);
        prepared_prompt_free(&pp);
        buf_free(&tools_buf);
        image_list_free(&imgs);
        send_error_json(fd, 400, "Bad Request", "prompt exceeds max_ctx");
        return;
    }
    if (pp.n_ids + max_tok > qwen4_session_max_ctx(sv->sess)) {
        max_tok = qwen4_session_max_ctx(sv->sess) - pp.n_ids;
    }

    double t_req0 = now_ms();
    int cached_toks = 0;
    if (imgs.count == 0 && cache_prompt) {
        cached_toks = qwen4_prefix_restore(sv->sess, pp.ids, pp.n_ids);
    } else {
        qwen4_session_reset(sv->sess);
    }

    int to_prefill = (imgs.count > 0) ? pp.n_ids : (pp.n_ids - cached_toks);
    if (to_prefill < 0) to_prefill = 0;

    const char *blabel = backend_label(sv->sess);
    if (stream) {
        send_sse_headers(fd);
        char init_detail[192];
        if (to_prefill == 0) {
            snprintf(init_detail, sizeof(init_detail), "%d prompt tokens cached · %s", cached_toks, blabel);
            send_sse_oa_status(fd, "Generating first token…", init_detail,
                               pp.n_ids, cached_toks, 0, 0, 0.0);
        } else if (cached_toks > 0) {
            snprintf(init_detail, sizeof(init_detail), "0 / %d new tokens (%d cached) · %s",
                     to_prefill, cached_toks, blabel);
            send_sse_oa_status(fd, "Prefilling prompt…", init_detail,
                               pp.n_ids, cached_toks, 0, to_prefill, 0.0);
        } else {
            snprintf(init_detail, sizeof(init_detail), "0 / %d tokens · %s", to_prefill, blabel);
            send_sse_oa_status(fd, "Prefilling prompt…", init_detail,
                               pp.n_ids, 0, 0, to_prefill, 0.0);
        }
    }

    SsePrefillCtx pf_ctx = { fd, pp.n_ids, cached_toks, blabel };
    if (stream && to_prefill > 0) {
        qwen4_set_prefill_progress_cb(sv->sess, on_sse_prefill_progress, &pf_ctx);
    }

    int pf_rc = 0;
    if (imgs.count > 0) {
        pf_rc = qwen4_prefill_multimodal(sv->sess, pp.ids, pp.ov_mask, pp.ov_embd, pp.mrope, pp.n_ids, 1);
    } else if (cached_toks < pp.n_ids) {
        pf_rc = qwen4_prefill(sv->sess, pp.ids + cached_toks, pp.n_ids - cached_toks, 1);
    }
    if (stream && to_prefill > 0) {
        qwen4_set_prefill_progress_cb(sv->sess, NULL, NULL);
    }
    double t_pf_done = now_ms();
    double prefill_ms = t_pf_done - t_req0;

    if (pf_rc != 0) {
        const char *se = qwen4_session_error(sv->sess);
        const char *msg = (se && se[0]) ? se : "prefill failed";
        q4_mutex_unlock(&sv->mu);
        prepared_prompt_free(&pp);
        buf_free(&tools_buf);
        image_list_free(&imgs);
        if (stream) {
            Buf eb = {0};
            buf_adds(&eb, "{\"error\":{\"message\":");
            buf_add_json_str(&eb, msg, strlen(msg));
            buf_adds(&eb, ",\"type\":\"server_error\"}}");
            send_sse_event(fd, "error", eb.data ? eb.data : "{}");
            buf_free(&eb);
        } else {
            send_error_json(fd, 500, "Internal Server Error", msg);
        }
        return;
    }

    if (imgs.count == 0 && cache_prompt && cached_toks < pp.n_ids) {
        qwen4_prefix_save(sv->sess, pp.ids, pp.n_ids);
    }

    Qwen4StreamParser sp;
    qwen4_stream_parser_init(&sp, qwen4_parse_mode_for_effort(pp.effort_code), tools_buf.data, tools_buf.len);
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sv->sess);

    if (stream) {
        if (to_prefill > 0) {
            double pf_tps = (prefill_ms > 0.5) ? ((double)to_prefill * 1000.0 / prefill_ms) : 0.0;
            char gen_detail[192];
            if (draft_k > 0 && qwen4_session_mtp_ready(sv->sess)) {
                snprintf(gen_detail, sizeof(gen_detail), "Prefilled %d tokens (%.0f tok/s) · MTP K=%d",
                         to_prefill, pf_tps, draft_k);
            } else {
                snprintf(gen_detail, sizeof(gen_detail), "Prefilled %d tokens (%.0f tok/s)",
                         to_prefill, pf_tps);
            }
            send_sse_oa_status(fd, "Generating first token…", gen_detail,
                               pp.n_ids, cached_toks, to_prefill, to_prefill, pf_tps);
        }
        if (!is_responses) {
            Buf r0 = {0};
            buf_adds(&r0, "{\"id\":");
            buf_add_json_str(&r0, req_id, strlen(req_id));
            buf_addf(&r0, ",\"object\":\"chat.completion.chunk\",\"created\":%" PRId64 ",\"model\":", created);
            buf_add_json_str(&r0, sv->model_id, strlen(sv->model_id));
            buf_adds(&r0, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}");
            send_sse_event(fd, NULL, r0.data);
            buf_free(&r0);
        }
    }

    int32_t *gen_ids = (int32_t *)malloc(((size_t)max_tok + 16u) * sizeof(int32_t));
    int n_gen = 0, reasoning_toks = 0, tool_idx = 0, hit_stop = 0;
    Buf full_reason = {0}, full_content = {0}, full_tools = {0};
    full_tools.len = 0;

    sp_cfg.recent_tokens = gen_ids;
    sp_cfg.n_recent_tokens = 0;
    int32_t cur_tok = qwen4_sample(sv->sess, &sp_cfg, &sv->rng_state);
    double ttft_ms = now_ms() - t_req0;
    double t_dec0 = now_ms();

    int use_mtp = (draft_k > 0 && qwen4_session_mtp_ready(sv->sess));
    int mtp_steps = 0, mtp_accepted_sum = 0;

    while (n_gen < max_tok) {
        if (qwen4_tokenizer_is_stop(tok, cur_tok)) { hit_stop = 1; break; }
        gen_ids[n_gen++] = cur_tok;

        Qwen4ParseDelta d = {0};
        qwen4_stream_parser_push_token(&sp, tok, cur_tok, &d, err, sizeof(err));
        if (d.reasoning_len > 0 || sp.phase == 1) reasoning_toks++;
        if (d.reasoning_len > 0) buf_add(&full_reason, d.reasoning, d.reasoning_len);
        if (d.content_len > 0) buf_add(&full_content, d.content, d.content_len);
        for (size_t ci = 0; ci < d.n_calls; ci++) {
            int idx_now = tool_idx + (int)ci;
            if (full_tools.len > 0) buf_adds(&full_tools, ",");
            char cid[48];
            snprintf(cid, sizeof(cid), "call_%" PRIu64 "_%d", seq, idx_now);
            buf_adds(&full_tools, "{\"id\":");
            buf_add_json_str(&full_tools, cid, strlen(cid));
            buf_adds(&full_tools, ",\"type\":\"function\",\"function\":{\"name\":");
            buf_add_json_str(&full_tools, d.calls[ci].name, strlen(d.calls[ci].name));
            buf_adds(&full_tools, ",\"arguments\":");
            buf_add_json_str(&full_tools, d.calls[ci].arguments_json, strlen(d.calls[ci].arguments_json));
            buf_adds(&full_tools, "}}");
        }
        if (stream) {
            if (is_responses) emit_resp_sse_delta(fd, req_id, &d, &tool_idx);
            else emit_chat_sse_delta(fd, req_id, sv->model_id, created, &d, &tool_idx);
        } else {
            tool_idx += (int)d.n_calls;
        }
        if (n_gen >= max_tok) break;

        sp_cfg.recent_tokens = gen_ids;
        sp_cfg.n_recent_tokens = n_gen;

        if (use_mtp) {
            int32_t acc[8];
            int32_t bonus = 0;
            int na = qwen4_step_mtp(sv->sess, cur_tok, draft_k, &sp_cfg, &sv->rng_state, acc, &bonus);
            if (na < 0) break;
            mtp_steps++;
            mtp_accepted_sum += na;
            int stop_in_acc = 0;
            for (int a = 0; a < na && n_gen < max_tok; a++) {
                if (qwen4_tokenizer_is_stop(tok, acc[a])) { hit_stop = 1; stop_in_acc = 1; break; }
                gen_ids[n_gen++] = acc[a];
                Qwen4ParseDelta da = {0};
                qwen4_stream_parser_push_token(&sp, tok, acc[a], &da, err, sizeof(err));
                if (da.reasoning_len > 0 || sp.phase == 1) reasoning_toks++;
                if (da.reasoning_len > 0) buf_add(&full_reason, da.reasoning, da.reasoning_len);
                if (da.content_len > 0) buf_add(&full_content, da.content, da.content_len);
                for (size_t ci = 0; ci < da.n_calls; ci++) {
                    int idx_now = tool_idx + (int)ci;
                    if (full_tools.len > 0) buf_adds(&full_tools, ",");
                    char cid[48];
                    snprintf(cid, sizeof(cid), "call_%" PRIu64 "_%d", seq, idx_now);
                    buf_adds(&full_tools, "{\"id\":");
                    buf_add_json_str(&full_tools, cid, strlen(cid));
                    buf_adds(&full_tools, ",\"type\":\"function\",\"function\":{\"name\":");
                    buf_add_json_str(&full_tools, da.calls[ci].name, strlen(da.calls[ci].name));
                    buf_adds(&full_tools, ",\"arguments\":");
                    buf_add_json_str(&full_tools, da.calls[ci].arguments_json, strlen(da.calls[ci].arguments_json));
                    buf_adds(&full_tools, "}}");
                }
                if (stream) {
                    if (is_responses) emit_resp_sse_delta(fd, req_id, &da, &tool_idx);
                    else emit_chat_sse_delta(fd, req_id, sv->model_id, created, &da, &tool_idx);
                } else {
                    tool_idx += (int)da.n_calls;
                }
            }
            if (stop_in_acc || n_gen >= max_tok) break;
            cur_tok = bonus;
        } else {
            if (qwen4_step(sv->sess, cur_tok, 1) != 0) break;
            sp_cfg.n_recent_tokens = n_gen;
            cur_tok = qwen4_sample(sv->sess, &sp_cfg, &sv->rng_state);
        }
    }

    Qwen4ParseDelta dfin = {0};
    qwen4_stream_parser_finish(&sp, &dfin, err, sizeof(err));
    if (dfin.reasoning_len > 0) buf_add(&full_reason, dfin.reasoning, dfin.reasoning_len);
    if (dfin.content_len > 0) buf_add(&full_content, dfin.content, dfin.content_len);
    for (size_t ci = 0; ci < dfin.n_calls; ci++) {
        int idx_now = tool_idx + (int)ci;
        if (full_tools.len > 0) buf_adds(&full_tools, ",");
        char cid[48];
        snprintf(cid, sizeof(cid), "call_%" PRIu64 "_%d", seq, idx_now);
        buf_adds(&full_tools, "{\"id\":");
        buf_add_json_str(&full_tools, cid, strlen(cid));
        buf_adds(&full_tools, ",\"type\":\"function\",\"function\":{\"name\":");
        buf_add_json_str(&full_tools, dfin.calls[ci].name, strlen(dfin.calls[ci].name));
        buf_adds(&full_tools, ",\"arguments\":");
        buf_add_json_str(&full_tools, dfin.calls[ci].arguments_json, strlen(dfin.calls[ci].arguments_json));
        buf_adds(&full_tools, "}}");
    }
    if (stream) {
        if (is_responses) emit_resp_sse_delta(fd, req_id, &dfin, &tool_idx);
        else emit_chat_sse_delta(fd, req_id, sv->model_id, created, &dfin, &tool_idx);
    } else {
        tool_idx += (int)dfin.n_calls;
    }

    double decode_ms = now_ms() - t_dec0;
    double tok_per_s = (decode_ms > 0.0 && n_gen > 0) ? ((double)n_gen * 1000.0 / decode_ms) : 0.0;
    double avg_accept = (mtp_steps > 0) ? ((double)mtp_accepted_sum / (double)mtp_steps) : 0.0;
    const char *finish_reason = (tool_idx > 0) ? "tool_calls" : (hit_stop ? "stop" : "length");

    /* Save full prefix including generated tokens that have already been stepped through the trunk! */
    int stepped_pos = qwen4_session_pos(sv->sess);
    if (imgs.count == 0 && cache_prompt && stepped_pos > pp.n_ids && stepped_pos <= pp.n_ids + n_gen) {
        int32_t *all_toks = (int32_t *)malloc((size_t)stepped_pos * sizeof(int32_t));
        if (all_toks) {
            memcpy(all_toks, pp.ids, (size_t)pp.n_ids * sizeof(int32_t));
            memcpy(all_toks + pp.n_ids, gen_ids, (size_t)(stepped_pos - pp.n_ids) * sizeof(int32_t));
            qwen4_prefix_save(sv->sess, all_toks, stepped_pos);
            free(all_toks);
        }
    }

    q4_mutex_unlock(&sv->mu);

    Buf usage_json = {0};
    buf_addf(&usage_json,
             "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
             "\"prompt_tokens_details\":{\"cached_tokens\":%d},"
             "\"completion_tokens_details\":{\"reasoning_tokens\":%d}}",
             pp.n_ids, n_gen, pp.n_ids + n_gen, cached_toks, reasoning_toks);

    Buf metrics_json = {0};
    buf_addf(&metrics_json,
             "{\"ttftMs\":%.2f,\"prefillMs\":%.2f,\"decodeMs\":%.2f,\"decodeTokPerSec\":%.2f,"
             "\"mtpActive\":%s,\"draftK\":%d,\"avgAccept\":%.3f,\"visionTokens\":%d}",
             ttft_ms, prefill_ms, decode_ms, tok_per_s,
             use_mtp ? "true" : "false", use_mtp ? draft_k : 0, avg_accept, pp.n_vis_tokens);

    if (stream) {
        Buf fin = {0};
        if (is_responses) {
            buf_adds(&fin, "{\"type\":\"response.completed\",\"response\":{\"id\":");
            buf_add_json_str(&fin, req_id, strlen(req_id));
            buf_adds(&fin, ",\"object\":\"response\",\"status\":\"completed\",\"model\":");
            buf_add_json_str(&fin, sv->model_id, strlen(sv->model_id));
            buf_addf(&fin, ",\"usage\":%s,\"psionic_metrics\":%s}}", usage_json.data, metrics_json.data);
            send_sse_event(fd, "response.completed", fin.data);
        } else {
            buf_adds(&fin, "{\"id\":");
            buf_add_json_str(&fin, req_id, strlen(req_id));
            buf_addf(&fin, ",\"object\":\"chat.completion.chunk\",\"created\":%" PRId64 ",\"model\":", created);
            buf_add_json_str(&fin, sv->model_id, strlen(sv->model_id));
            buf_addf(&fin, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                           "\"usage\":%s,\"psionic_metrics\":%s}",
                     finish_reason, usage_json.data, metrics_json.data);
            send_sse_event(fd, NULL, fin.data);
        }
        buf_free(&fin);
        write_all(fd, "data: [DONE]\n\n", 14);
    } else {
        Buf out = {0};
        if (is_responses) {
            buf_adds(&out, "{\"id\":");
            buf_add_json_str(&out, req_id, strlen(req_id));
            buf_addf(&out, ",\"object\":\"response\",\"created_at\":%" PRId64 ",\"status\":\"completed\",\"model\":", created);
            buf_add_json_str(&out, sv->model_id, strlen(sv->model_id));
            buf_adds(&out, ",\"output\":[");
            int has_item = 0;
            if (full_reason.len > 0) {
                buf_adds(&out, "{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":");
                buf_add_json_str(&out, full_reason.data, full_reason.len);
                buf_adds(&out, "}]}");
                has_item = 1;
            }
            if (full_content.len > 0 || tool_idx == 0) {
                if (has_item) buf_adds(&out, ",");
                buf_adds(&out, "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":");
                buf_add_json_str(&out, full_content.data ? full_content.data : "", full_content.len);
                buf_adds(&out, "}]}");
                has_item = 1;
            }
            if (tool_idx > 0 && full_tools.data) {
                /* Also surface output_text & tool_calls summary cleanly */
                (void)has_item;
            }
            buf_adds(&out, "],\"output_text\":");
            buf_add_json_str(&out, full_content.data ? full_content.data : "", full_content.len);
            if (tool_idx > 0) buf_addf(&out, ",\"tool_calls\":[%s]", full_tools.data ? full_tools.data : "");
            buf_addf(&out, ",\"usage\":%s,\"psionic_metrics\":%s}", usage_json.data, metrics_json.data);
        } else {
            buf_adds(&out, "{\"id\":");
            buf_add_json_str(&out, req_id, strlen(req_id));
            buf_addf(&out, ",\"object\":\"chat.completion\",\"created\":%" PRId64 ",\"model\":", created);
            buf_add_json_str(&out, sv->model_id, strlen(sv->model_id));
            buf_adds(&out, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (full_content.len > 0 || tool_idx == 0) {
                buf_add_json_str(&out, full_content.data ? full_content.data : "", full_content.len);
            } else {
                buf_adds(&out, "null");
            }
            if (full_reason.len > 0) {
                buf_adds(&out, ",\"reasoning_content\":");
                buf_add_json_str(&out, full_reason.data, full_reason.len);
            }
            if (tool_idx > 0) {
                buf_addf(&out, ",\"tool_calls\":[%s]", full_tools.data ? full_tools.data : "");
            }
            buf_addf(&out, "},\"finish_reason\":\"%s\"}],\"usage\":%s,\"psionic_metrics\":%s}",
                     finish_reason, usage_json.data, metrics_json.data);
        }
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
    }

    qwen4_stream_parser_free(&sp);
    prepared_prompt_free(&pp);
    buf_free(&tools_buf);
    buf_free(&full_reason);
    buf_free(&full_content);
    buf_free(&full_tools);
    buf_free(&usage_json);
    buf_free(&metrics_json);
    image_list_free(&imgs);
    free(gen_ids);
}

/* ---- HTTP/1.1 Socket Reader & Server Main ---- */

static size_t parse_content_length(const char *hdr, size_t hdr_len) {
    const char *p = hdr;
    const char *end = hdr + hdr_len;
    while (p < end) {
        const char *le = (const char *)memchr(p, '\n', (size_t)(end - p));
        if (!le) le = end;
        size_t ln = (size_t)(le - p);
        if (ln >= 15 && strncasecmp(p, "Content-Length:", 15) == 0) {
            const char *v = p + 15;
            while (v < le && (*v == ' ' || *v == '\t')) v++;
            return (size_t)strtoull(v, NULL, 10);
        }
        p = (le < end) ? le + 1 : end;
    }
    return 0;
}

static void handle_client(ServerState *sv, int fd) {
#ifdef _WIN32
    DWORD timeout_ms = 300000;
    setsockopt((SOCKET)(uintptr_t)fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&timeout_ms, (int)sizeof(timeout_ms));
    setsockopt((SOCKET)(uintptr_t)fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&timeout_ms, (int)sizeof(timeout_ms));
#else
    struct timeval tv;
    tv.tv_sec = 300;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

    Buf req = {0};
    char tmp[8192];
    size_t hdr_end = 0;
    while (hdr_end == 0 && req.len < (64u * 1024u * 1024u)) {
#ifdef _WIN32
        int n = recv((SOCKET)(uintptr_t)fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) { buf_free(&req); return; }
        if (buf_add(&req, tmp, (size_t)n) != 0) { buf_free(&req); return; }
        const char *sep = strstr(req.data, "\r\n\r\n");
        if (sep) hdr_end = (size_t)(sep - req.data) + 4u;
    }
    if (hdr_end == 0) {
        send_error_json(fd, 400, "Bad Request", "malformed HTTP header");
        buf_free(&req);
        return;
    }

    size_t clen = parse_content_length(req.data, hdr_end);
    if (clen > (64u * 1024u * 1024u)) {
        send_error_json(fd, 413, "Payload Too Large", "request body exceeds 64 MiB");
        buf_free(&req);
        return;
    }
    while (req.len < hdr_end + clen) {
#ifdef _WIN32
        int n = recv((SOCKET)(uintptr_t)fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) { buf_free(&req); return; }
        if (buf_add(&req, tmp, (size_t)n) != 0) { buf_free(&req); return; }
    }

    char method[16] = {0}, path[256] = {0};
    if (sscanf(req.data, "%15s %255s", method, path) != 2) {
        send_error_json(fd, 400, "Bad Request", "invalid HTTP request line");
        buf_free(&req);
        return;
    }
    char *qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    if (strcmp(method, "OPTIONS") == 0) {
        send_json_resp(fd, 200, "OK", "{}", 2);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        handle_health(sv, fd);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        handle_models(sv, fd);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
        handle_inference(sv, fd, req.data + hdr_end, clen, 0);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/responses") == 0) {
        handle_inference(sv, fd, req.data + hdr_end, clen, 1);
    } else {
        send_error_json(fd, 404, "Not Found", "unknown route");
    }

    buf_free(&req);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
#ifdef __APPLE__
    const char *kernel_path = "psionic/build/qwen4-kernels.metal";
#else
    const char *kernel_path = NULL;
#endif
    const char *mtp_path = NULL;
    const char *mmproj_path = NULL;
    const char *model_id = "qwen4-35b-a3b";
    const char *host = "127.0.0.1";
    int port = 8091;
    int max_ctx = 0;
    int draft_k = 2;
    int disable_qsa = 0;
    int probe_hw = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernel_path = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp_path = argv[++i];
        else if (strcmp(argv[i], "--no-mtp") == 0) { mtp_path = NULL; draft_k = 0; }
        else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) mmproj_path = argv[++i];
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) model_id = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx-size") == 0 && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--draft-k") == 0 && i + 1 < argc) draft_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-qsa") == 0) disable_qsa = 1;
        else if (strcmp(argv[i], "--probe-hw") == 0) probe_hw = 1;
        else {
            fprintf(stderr, "Usage: %s --model <path.gguf> [--kernels <qwen4-kernels.{metal,ptxb,cu}>] [--mtp <mtp.gguf>] "
                            "[--mmproj <mmproj.gguf>] [--host 127.0.0.1] [--port 8091] [--ctx-size N] "
                            "[--draft-k 2] [--no-mtp] [--no-qsa] [--probe-hw]\n", argv[0]);
            return 2;
        }
    }

    if (probe_hw) {
        Qwen4HwProbe hp;
        qwen4_probe_hw(&hp);
        Buf pb = {0};
        buf_addf(&pb, "{\"ok\":%s,\"backend\":\"%s\",\"device_name\":", hp.ok ? "true" : "false", hp.backend);
        buf_add_json_str(&pb, hp.device_name, strlen(hp.device_name));
        buf_addf(&pb, ",\"unified_memory\":%s,\"system_ram_mb\":%" PRId64 ",\"working_set_mb\":%" PRId64
                      ",\"apple_family\":%d,\"gpu_vram_total_mb\":%" PRId64 ",\"gpu_vram_free_mb\":%" PRId64
                      ",\"sm_major\":%d,\"sm_minor\":%d,\"has_nvrtc\":%s,\"has_ptx\":%s,\"recommended_ctx\":%d,\"error\":",
                 hp.unified_memory ? "true" : "false", hp.system_ram_mb, hp.working_set_mb,
                 hp.apple_family, hp.gpu_vram_total_mb, hp.gpu_vram_free_mb,
                 hp.sm_major, hp.sm_minor, hp.has_nvrtc ? "true" : "false", hp.has_ptx ? "true" : "false",
                 hp.recommended_ctx);
        buf_add_json_str(&pb, hp.error, strlen(hp.error));
        buf_adds(&pb, "}\n");
        if (pb.data) fwrite(pb.data, 1, pb.len, stdout);
        buf_free(&pb);
        return hp.ok ? 0 : 1;
    }

    if (!model_path) {
        fprintf(stderr, "psionic-qwen4-serve: --model <path.gguf> is required\n");
        return 2;
    }

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "psionic-qwen4-serve: WSAStartup failed\n");
        return 1;
    }
    SetConsoleCtrlHandler(on_win_ctrl, TRUE);
    signal(SIGINT, on_sigint);
    signal(SIGTERM, on_sigint);
#else
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_sigint);
    signal(SIGTERM, on_sigint);
#endif

    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path = model_path;
    opts.kernel_path = kernel_path;
    opts.mtp_path = mtp_path;
    opts.mmproj_path = mmproj_path;
    opts.max_ctx = max_ctx;
    opts.draft_k = draft_k;
    opts.disable_qsa = disable_qsa;

    ServerState sv;
    memset(&sv, 0, sizeof(sv));
    q4_mutex_init(&sv.mu);
    sv.model_id = model_id;
    sv.default_draft_k = draft_k;
    sv.rng_state = 0x9e3779b97f4a7c15ULL ^ (uint64_t)time(NULL);

#ifdef _WIN32
    if (!getenv("PSIONIC_QWEN4_STATUS")) _putenv_s("PSIONIC_QWEN4_STATUS", "1");
#else
    setenv("PSIONIC_QWEN4_STATUS", "1", 0);
#endif

    char err[512] = {0};
    if (qwen4_session_open(&opts, &sv.sess, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-qwen4-serve: failed to open session: %s\n", err);
        q4_mutex_destroy(&sv.mu);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

#ifdef _WIN32
    SOCKET lsock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (lsock == INVALID_SOCKET) {
        fprintf(stderr, "psionic-qwen4-serve: socket failed (%d)\n", WSAGetLastError());
        qwen4_session_close(sv.sess);
        q4_mutex_destroy(&sv.mu);
        WSACleanup();
        return 1;
    }
    int lfd = (int)lsock;
#else
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        perror("socket");
        qwen4_session_close(sv.sess);
        q4_mutex_destroy(&sv.mu);
        return 1;
    }
#endif
    int yes = 1;
    setsockopt(Q4_SOCK(lfd), SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, (int)sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) <= 0) addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (bind(Q4_SOCK(lfd), (struct sockaddr *)&addr, (int)sizeof(addr)) < 0 || listen(Q4_SOCK(lfd), 64) < 0) {
        perror("bind/listen");
        q4_sock_close(lfd);
        qwen4_session_close(sv.sess);
        q4_mutex_destroy(&sv.mu);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }
#ifdef _WIN32
    InterlockedExchange(&g_listen_fd, (LONG)lfd);
#endif

    const Qwen4EngineBudget *bg = qwen4_session_budget(sv.sess);
    fprintf(stderr, "[psionic-qwen4-serve] listening on http://%s:%d | model=%s | ctx=%d | mtp=%d (K=%d) | vision=%d | gpu_mb=%" PRId64 " | ple_mmap_mb=%" PRId64 "\n",
            host, port, sv.model_id, qwen4_session_max_ctx(sv.sess),
            qwen4_session_mtp_ready(sv.sess), draft_k, qwen4_session_vision_ready(sv.sess),
            (int64_t)(qwen4_allocated_bytes(sv.sess) / (1024LL * 1024LL)), bg ? bg->ple_mmap_mb : (int64_t)0);
    fflush(stderr);

    while (!g_stop) {
        struct sockaddr_in cli;
#ifdef _WIN32
        int clen = (int)sizeof(cli);
        SOCKET csock = accept((SOCKET)(uintptr_t)lfd, (struct sockaddr *)&cli, &clen);
        if (csock == INVALID_SOCKET) {
            if (q4_sock_eintr()) continue;
            break;
        }
        int cfd = (int)csock;
#else
        socklen_t clen = sizeof(cli);
        int cfd = accept(lfd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) {
            if (q4_sock_eintr()) continue;
            break;
        }
#endif
        int nd = 1;
        setsockopt(Q4_SOCK(cfd), IPPROTO_TCP, TCP_NODELAY, (const char *)&nd, (int)sizeof(nd));
        handle_client(&sv, cfd);
        q4_sock_close(cfd);
    }

#ifdef _WIN32
    LONG rem = InterlockedExchange(&g_listen_fd, -1);
    if (rem >= 0) closesocket((SOCKET)(uintptr_t)rem);
#else
    q4_sock_close(lfd);
#endif
    qwen4_session_close(sv.sess);
    q4_mutex_destroy(&sv.mu);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}
