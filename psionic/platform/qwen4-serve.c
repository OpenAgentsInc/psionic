/* Native OpenAI-compatible HTTP/SSE server for Psionic Qwen4 (/v1/chat/completions & /v1/responses).
   Links qwen4-metal.c (macOS) or qwen4-cuda.c (Linux/Windows), qwen4-gguf.c, qwen4-tokenizer.c,
   qwen4-vision.c, and #authority chat-encode.coax + tool-parse.coax + qsa.coax + mtp.coax + vision.coax. */
#ifndef _WIN32
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#endif

#include "qwen4-engine.h"
#include "qwen4-coax-bundle.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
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
#include <direct.h>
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
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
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

/* Non-blocking socket disconnect probe (< 1 us): returns 1 if client closed/reset connection. */
static int client_disconnected(int fd) {
    if (fd < 0) return 1;
#ifdef _WIN32
    u_long nonblock = 1;
    if (ioctlsocket((SOCKET)(uintptr_t)fd, FIONBIO, &nonblock) != 0) return 0;
    char peek = 0;
    int r = recv((SOCKET)(uintptr_t)fd, &peek, 1, MSG_PEEK);
    int err = (r < 0) ? WSAGetLastError() : 0;
    u_long block = 0;
    (void)ioctlsocket((SOCKET)(uintptr_t)fd, FIONBIO, &block);
    if (r == 0) return 1;
    if (r < 0 && err != WSAEWOULDBLOCK && err != WSAEINTR) return 1;
    return 0;
#else
    char peek = 0;
    ssize_t r = recv(fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return 1;
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 1;
    return 0;
#endif
}

typedef struct {
    int fd;
    int prompt_tokens;
    int cached_tokens;
    const char *backend;
    int aborted;
} SsePrefillCtx;

static void on_sse_prefill_progress(void *vctx, int done_tokens, int total_tokens, double elapsed_ms) {
    SsePrefillCtx *ctx = (SsePrefillCtx *)vctx;
    if (!ctx || ctx->aborted) return;
    if (client_disconnected(ctx->fd)) {
        ctx->aborted = 1;
        return;
    }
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
    if (send_sse_oa_status(ctx->fd, "Prefilling prompt…", detail,
                           ctx->prompt_tokens, ctx->cached_tokens, done_tokens, total_tokens, tps) < 0) {
        ctx->aborted = 1;
    }
}

typedef struct {
    Qwen4Session         *sess;
    Q4Mutex               mu;
    const char           *model_id;
    int                   default_draft_k;
    uint64_t              req_seq;
    uint64_t              rng_state;
    uint64_t              aborted_requests;
    char                  prefix_cache_dir[512];
    const char           *prefix_snapshot_save;
    const char           *prefix_snapshot_load;
    Qwen4WorkspaceDrafter ws_drafter;
    char                  weights_sha256[65];
    char                  template_sha256[65];
    char                  thinking_control[32];
    int                   supports_tools;
    const char           *chat_template_override;
    char                 *chat_template_override_src;
    size_t                chat_template_override_len;
    float                *baseline_logits;
    int                   baseline_logits_len;
} ServerState;

/* ---- Disk-Persisted Mmap Prefix Snapshot (.q4p) Helpers ---- */

#define Q4_DISK_SNAP_MAGIC   "PSQ4SNP1"
#define Q4_DISK_SNAP_VERSION 1u

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t n_tokens;
    uint64_t model_hash;
    uint64_t tokens_hash;
} Q4DiskSnapHdr;

static uint64_t fnv1a_bytes(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t compute_model_snap_hash(const ServerState *sv) {
    uint64_t h = 14695981039346656037ULL;
    const char *mid = sv->model_id ? sv->model_id : "qwen4";
    h = fnv1a_bytes(h, mid, strlen(mid));
    int32_t vsz = sv->sess ? qwen4_session_vocab_size(sv->sess) : QWEN4_VOCAB_SIZE;
    h = fnv1a_bytes(h, &vsz, sizeof(vsz));
    return h;
}

static void ensure_dir_recursive(const char *dir_path) {
    if (!dir_path || !dir_path[0]) return;
    char tmp[512];
    size_t n = strlen(dir_path);
    if (n >= sizeof(tmp)) return;
    memcpy(tmp, dir_path, n + 1u);
    for (size_t i = 1; i < n; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            char saved = tmp[i];
            tmp[i] = '\0';
#ifdef _WIN32
            (void)_mkdir(tmp);
#else
            (void)mkdir(tmp, 0755);
#endif
            tmp[i] = saved;
        }
    }
#ifdef _WIN32
    (void)_mkdir(tmp);
#else
    (void)mkdir(tmp, 0755);
#endif
}

/* Weak default hooks overridden automatically when backend defines strong implementations. */
#if defined(__GNUC__) || defined(__clang__)
#define Q4_WEAK_HOOK __attribute__((weak))
#else
#define Q4_WEAK_HOOK
#endif

Q4_WEAK_HOOK void qwen4_session_set_ws_drafter(Qwen4Session *s, const Qwen4WorkspaceDrafter *d) {
    (void)s;
    (void)d;
}

Q4_WEAK_HOOK int qwen4_prefix_save_file(Qwen4Session *s, const int32_t *tokens, int n_tokens, const char *path) {
    (void)s;
    (void)tokens;
    (void)n_tokens;
    (void)path;
    return -1;
}

Q4_WEAK_HOOK int qwen4_prefix_load_mmap(Qwen4Session *s, const char *path, int32_t **out_tokens, int *out_n_tokens) {
    (void)s;
    (void)path;
    (void)out_tokens;
    (void)out_n_tokens;
    return -1;
}

static int write_snap_file_atomic(const ServerState *sv, const int32_t *tokens, int n_tokens, const char *path) {
    if (!sv || !tokens || n_tokens <= 0 || !path || !path[0]) return -1;
    if (qwen4_prefix_save_file(sv->sess, tokens, n_tokens, path) == 0) {
        return 0;
    }
    char tmp_path[600];
#ifdef _WIN32
    int pid_num = (int)GetCurrentProcessId();
#else
    int pid_num = (int)getpid();
#endif
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", path, pid_num);
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) return -1;

    Q4DiskSnapHdr hdr;
    memcpy(hdr.magic, Q4_DISK_SNAP_MAGIC, 8);
    hdr.version = Q4_DISK_SNAP_VERSION;
    hdr.n_tokens = (uint32_t)n_tokens;
    hdr.model_hash = compute_model_snap_hash(sv);
    hdr.tokens_hash = fnv1a_bytes(14695981039346656037ULL, tokens, (size_t)n_tokens * sizeof(int32_t));

    size_t ok1 = fwrite(&hdr, sizeof(hdr), 1, fp);
    size_t ok2 = fwrite(tokens, sizeof(int32_t), (size_t)n_tokens, fp);
    fclose(fp);
    if (ok1 != 1 || ok2 != (size_t)n_tokens) {
        remove(tmp_path);
        return -1;
    }
#ifdef _WIN32
    (void)remove(path);
#endif
    if (rename(tmp_path, path) != 0) {
        remove(tmp_path);
        return -1;
    }
    return 0;
}

static int persist_prefix_snapshot(const ServerState *sv, const int32_t *tokens, int n_tokens) {
    if (!sv || !tokens || n_tokens <= 0) return -1;
    int wrote = 0;
    if (sv->prefix_snapshot_save && sv->prefix_snapshot_save[0]) {
        if (write_snap_file_atomic(sv, tokens, n_tokens, sv->prefix_snapshot_save) == 0) wrote = 1;
    }
    if (sv->prefix_cache_dir[0]) {
        ensure_dir_recursive(sv->prefix_cache_dir);
        uint64_t th = fnv1a_bytes(compute_model_snap_hash(sv), tokens, (size_t)n_tokens * sizeof(int32_t));
        char keyed[640], latest[640];
        snprintf(keyed, sizeof(keyed), "%s/prefix-%016" PRIx64 ".q4p", sv->prefix_cache_dir, th);
        snprintf(latest, sizeof(latest), "%s/prefix-latest.q4p", sv->prefix_cache_dir);
        if (write_snap_file_atomic(sv, tokens, n_tokens, keyed) == 0) wrote = 1;
        (void)write_snap_file_atomic(sv, tokens, n_tokens, latest);
    }
    return wrote ? 0 : -1;
}

static int load_prefix_snapshot_mmap(ServerState *sv, const char *path, int *out_loaded_tokens) {
    if (out_loaded_tokens) *out_loaded_tokens = 0;
    if (!sv || !sv->sess || !path || !path[0]) return -1;

    {
        int32_t *ext_toks = NULL;
        int ext_n = 0;
        if (qwen4_prefix_load_mmap(sv->sess, path, &ext_toks, &ext_n) == 0 && ext_n > 0) {
            if (ext_toks) {
                qwen4_ws_drafter_ingest_session(&sv->ws_drafter, ext_toks, ext_n);
                free(ext_toks);
            }
            if (out_loaded_tokens) *out_loaded_tokens = ext_n;
            return 0;
        }
    }

#ifdef _WIN32
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < (long)sizeof(Q4DiskSnapHdr)) { fclose(fp); return -1; }
    size_t map_len = (size_t)fsz;
    uint8_t *mapped = (uint8_t *)malloc(map_len);
    if (!mapped) { fclose(fp); return -1; }
    size_t got = fread(mapped, 1, map_len, fp);
    fclose(fp);
    if (got != map_len) { free(mapped); return -1; }
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(Q4DiskSnapHdr)) {
        close(fd);
        return -1;
    }
    size_t map_len = (size_t)st.st_size;
    void *raw_map = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (raw_map == MAP_FAILED) return -1;
    const uint8_t *mapped = (const uint8_t *)raw_map;
#endif

    int rc = -1;
    Q4DiskSnapHdr hdr;
    memcpy(&hdr, mapped, sizeof(hdr));
    int max_ctx = qwen4_session_max_ctx(sv->sess);
    size_t expect_bytes = sizeof(Q4DiskSnapHdr) + (size_t)hdr.n_tokens * sizeof(int32_t);
    if (memcmp(hdr.magic, Q4_DISK_SNAP_MAGIC, 8) == 0 &&
        hdr.version == Q4_DISK_SNAP_VERSION &&
        hdr.n_tokens > 0 &&
        (int)hdr.n_tokens + 4 < max_ctx &&
        expect_bytes == map_len &&
        hdr.model_hash == compute_model_snap_hash(sv)) {
        const int32_t *toks = (const int32_t *)(mapped + sizeof(Q4DiskSnapHdr));
        uint64_t th = fnv1a_bytes(14695981039346656037ULL, toks, (size_t)hdr.n_tokens * sizeof(int32_t));
        if (th == hdr.tokens_hash) {
            int cached = qwen4_prefix_restore(sv->sess, toks, (int)hdr.n_tokens);
            int pf_ok = 0;
            if (cached < (int)hdr.n_tokens) {
                pf_ok = qwen4_prefill(sv->sess, toks + cached, (int)hdr.n_tokens - cached, 1);
            }
            if (pf_ok == 0) {
                qwen4_prefix_save(sv->sess, toks, (int)hdr.n_tokens);
                qwen4_ws_drafter_ingest_session(&sv->ws_drafter, toks, (int)hdr.n_tokens);
                if (out_loaded_tokens) *out_loaded_tokens = (int)hdr.n_tokens;
                rc = 0;
            }
        }
    }

#ifdef _WIN32
    free((void *)mapped);
#else
    munmap((void *)raw_map, map_len);
#endif
    return rc;
}

/* Returns exact token offset immediately after all leading `<|im_start|>system\n...<|im_end|>\n` blocks. */
static int find_system_prefix_len(const int32_t *ids, int n_ids) {
    if (!ids || n_ids < 5 || ids[0] != QWEN4_TOK_IM_START) return 0;
    int32_t sys_role_tok = ids[1]; /* Always 8678 ("system") because chat-encode starts with synthesized system block */
    int pos = 0;
    int end_sys = 0;
    while (pos + 4 < n_ids &&
           ids[pos] == QWEN4_TOK_IM_START &&
           ids[pos + 1] == sys_role_tok &&
           ids[pos + 2] == 198) {
        int cur = pos + 3;
        while (cur < n_ids && ids[cur] != QWEN4_TOK_IM_END) cur++;
        if (cur >= n_ids) break;
        cur++; /* include <|im_end|> */
        if (cur < n_ids && ids[cur] == 198) cur++; /* include trailing '\n' */
        end_sys = cur;
        pos = cur;
    }
    return end_sys;
}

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
        Buf pend_reason = {0};
        while (p < in1) {
            p = js_skip_ws(p, in1);
            if (p >= in1 || *p == ']') break;
            const char *el_end = js_skip_value(p, in1);
            if (!el_end || *p != '{') { buf_free(&pend_reason); snprintf(err, err_cap, "invalid input item"); return -1; }
            char *tp = js_get_str_alloc(p, el_end, "type");
            if (tp && strcmp(tp, "reasoning") == 0) {
                const char *s0 = NULL, *s1 = NULL;
                if (js_obj_get(p, el_end, "summary", &s0, &s1) && *s0 == '[') {
                    const char *sp_cur = s0 + 1;
                    while (sp_cur < s1) {
                        sp_cur = js_skip_ws(sp_cur, s1);
                        if (sp_cur >= s1 || *sp_cur == ']') break;
                        const char *se = js_skip_value(sp_cur, s1);
                        if (!se) break;
                        if (*sp_cur == '{') {
                            char *st = js_get_str_alloc(sp_cur, se, "text");
                            if (st) { buf_adds(&pend_reason, st); free(st); }
                        }
                        sp_cur = js_skip_ws(se, s1);
                        if (sp_cur < s1 && *sp_cur == ',') sp_cur++;
                    }
                } else {
                    char *rt = js_get_str_alloc(p, el_end, "text");
                    if (rt) { buf_adds(&pend_reason, rt); free(rt); }
                }
            } else if (tp && strcmp(tp, "function_call_output") == 0) {
                const char *ov0 = NULL, *ov1 = NULL;
                char *cid = js_get_str_alloc(p, el_end, "call_id");
                if (!cid) cid = js_get_str_alloc(p, el_end, "id");
                if (count++ > 0) buf_adds(out_msgs, ",");
                buf_adds(out_msgs, "{\"role\":\"tool\"");
                if (cid && cid[0]) {
                    buf_adds(out_msgs, ",\"tool_call_id\":");
                    buf_add_json_str(out_msgs, cid, strlen(cid));
                }
                buf_adds(out_msgs, ",\"content\":");
                if (js_obj_get(p, el_end, "output", &ov0, &ov1) && *ov0 == '"') buf_add(out_msgs, ov0, (size_t)(ov1 - ov0));
                else buf_adds(out_msgs, "\"\"");
                buf_adds(out_msgs, "}");
                free(cid);
            } else if (tp && strcmp(tp, "function_call") == 0) {
                char *cid = js_get_str_alloc(p, el_end, "call_id");
                if (!cid) cid = js_get_str_alloc(p, el_end, "id");
                char *fn_name = js_get_str_alloc(p, el_end, "name");
                char *fn_args = js_get_str_alloc(p, el_end, "arguments");
                if (count++ > 0) buf_adds(out_msgs, ",");
                buf_adds(out_msgs, "{\"role\":\"assistant\",\"content\":null");
                if (pend_reason.len > 0) {
                    buf_adds(out_msgs, ",\"reasoning_content\":");
                    buf_add_json_str(out_msgs, pend_reason.data, pend_reason.len);
                    pend_reason.len = 0;
                }
                buf_adds(out_msgs, ",\"tool_calls\":[{");
                if (cid && cid[0]) {
                    buf_adds(out_msgs, "\"id\":");
                    buf_add_json_str(out_msgs, cid, strlen(cid));
                    buf_adds(out_msgs, ",");
                }
                buf_adds(out_msgs, "\"type\":\"function\",\"function\":{\"name\":");
                buf_add_json_str(out_msgs, fn_name ? fn_name : "", fn_name ? strlen(fn_name) : 0);
                buf_adds(out_msgs, ",\"arguments\":");
                buf_add_json_str(out_msgs, fn_args ? fn_args : "{}", fn_args ? strlen(fn_args) : 2);
                buf_adds(out_msgs, "}}]}");
                free(cid); free(fn_name); free(fn_args);
            } else {
                char *role = js_get_str_alloc(p, el_end, "role");
                const char *cv0 = NULL, *cv1 = NULL;
                if (count++ > 0) buf_adds(out_msgs, ",");
                buf_adds(out_msgs, "{\"role\":");
                buf_add_json_str(out_msgs, role ? role : "user", role ? strlen(role) : 4);
                if (role && strcmp(role, "assistant") == 0 && pend_reason.len > 0) {
                    buf_adds(out_msgs, ",\"reasoning_content\":");
                    buf_add_json_str(out_msgs, pend_reason.data, pend_reason.len);
                    pend_reason.len = 0;
                }
                buf_adds(out_msgs, ",\"content\":");
                if (js_obj_get(p, el_end, "content", &cv0, &cv1)) {
                    if (normalize_content_field(cv0, cv1, out_msgs, imgs, err, err_cap) != 0) {
                        buf_free(&pend_reason); free(role); free(tp); return -1;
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
        buf_free(&pend_reason);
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

/* Renders a simple custom `--chat-template-file` when it does not use Qwen4 `<|im_start|>` macros. */
static int span_has_word(const char *s, size_t n, const char *w) {
    size_t wn = strlen(w);
    if (wn == 0 || n < wn) return 0;
    for (size_t i = 0; i + wn <= n; i++) {
        if (memcmp(s + i, w, wn) == 0) return 1;
    }
    return 0;
}

static int try_render_simple_override_template(const char *tpl,
                                               const char *msgs_json, size_t msgs_len,
                                               Buf *out_prompt) {
    if (!tpl || strstr(tpl, "<|im_start|>") != NULL) return -1;
    const char *loop_open = strstr(tpl, "{% for message in messages %}");
    const char *loop_close = loop_open ? strstr(loop_open + 29, "{% endfor %}") : NULL;
    if (!loop_open || !loop_close) return -1;

    buf_add(out_prompt, tpl, (size_t)(loop_open - tpl));
    const char *body = loop_open + 29;
    size_t body_len = (size_t)(loop_close - body);

    const char *p = js_skip_ws(msgs_json, msgs_json + msgs_len);
    const char *end = msgs_json + msgs_len;
    if (p >= end || *p != '[') return -1;
    p++;
    while (p < end) {
        p = js_skip_ws(p, end);
        if (p >= end || *p == ']') break;
        const char *m_end = js_skip_value(p, end);
        if (!m_end || *p != '{') return -1;
        char *role = js_get_str_alloc(p, m_end, "role");
        char *content = js_get_str_alloc(p, m_end, "content");
        const char *rs = role ? role : "user";
        const char *cs = content ? content : "";

        size_t i = 0;
        while (i < body_len) {
            if (i + 2 < body_len && body[i] == '{' && body[i + 1] == '{') {
                const char *ce = strstr(body + i + 2, "}}");
                if (ce && (size_t)(ce - body) < body_len) {
                    size_t expr_n = (size_t)(ce - (body + i + 2));
                    if (span_has_word(body + i + 2, expr_n, "role")) buf_adds(out_prompt, rs);
                    else if (span_has_word(body + i + 2, expr_n, "content")) buf_adds(out_prompt, cs);
                    i = (size_t)(ce - body) + 2u;
                    continue;
                }
            }
            buf_add(out_prompt, body + i, 1);
            i++;
        }
        free(role);
        free(content);
        p = js_skip_ws(m_end, end);
        if (p < end && *p == ',') p++;
    }
    const char *tail = loop_close + 12;
    if (*tail == '\n') tail++;
    if (strstr(tail, "{%") == NULL && strstr(tail, "{{") == NULL) {
        buf_adds(out_prompt, tail);
    }
    return 0;
}

static int build_prepared_prompt(Qwen4Session *s,
                                 const char *opt_tpl_override,
                                 const char *msgs_json, size_t msgs_len,
                                 const char *tools_json, size_t tools_len,
                                 const Qwen4ChatOptions *copts,
                                 const ImageList *imgs,
                                 PreparedPrompt *out,
                                 char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(s);

    if (imgs->count == 0) {
        if (opt_tpl_override && (!tools_json || tools_len == 0)) {
            Buf custom_p = {0};
            if (try_render_simple_override_template(opt_tpl_override, msgs_json, msgs_len, &custom_p) == 0 &&
                custom_p.len > 0) {
                size_t n_tok = 0;
                int trc = qwen4_tokenize_segment_alloc(tok, custom_p.data, custom_p.len, 1, &out->ids, &n_tok);
                buf_free(&custom_p);
                if (trc != QWEN4_OK || n_tok == 0) return -1;
                out->n_ids = (int)n_tok;
                out->effort_code = QWEN4_EFFORT_OFF;
                return 0;
            }
            buf_free(&custom_p);
        }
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
    buf_addf(&b, ",\"mtp_ready\":%s,\"vision_ready\":%s,\"max_ctx\":%d,\"allocated_mb\":%" PRId64
                 ",\"ple_mmap_mb\":%" PRId64 ",\"aborted_requests\":%" PRIu64
                 ",\"workspace_files\":%d,\"workspace_tokens\":%d}",
             qwen4_session_mtp_ready(sv->sess) ? "true" : "false",
             qwen4_session_vision_ready(sv->sess) ? "true" : "false",
             qwen4_session_max_ctx(sv->sess),
             alloc_mb,
             bg ? bg->ple_mmap_mb : 0,
             sv->aborted_requests,
             sv->ws_drafter.ws_files,
             sv->ws_drafter.ws_len);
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

static uint64_t splitmix64_seed(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void sha256_hex_bytes(const void *data, size_t len, char out_hex[65]) {
    coax_string cs = { (const char *)data, (int64_t)len };
    coax_t_S_Digest dg = S_hash(cs);
    uint8_t hb[64];
    memset(hb, '0', sizeof(hb));
    coax_v_u8 hv = { hb, 64 };
    (void)S_hex(dg, hv);
    memcpy(out_hex, hb, 64);
    out_hex[64] = '\0';
}

static coax_t_Qwen4MemEstimate compute_session_mem_estimate(const Qwen4Session *s) {
    const Qwen4GGUF *g = qwen4_session_gguf(s);
    const char *bn = qwen4_backend_name(s);
    int is_metal = (bn && strcmp(bn, "psionic-metal") == 0);
    int mtp_on = qwen4_session_mtp_ready(s);
    int vis_on = qwen4_session_vision_ready(s);
    coax_t_Qwen4MemEstimateSpec sp = q4_mem_default_qwen4_35b_spec(
        (int64_t)qwen4_session_max_ctx(s), mtp_on != 0, vis_on != 0);
    if (g) {
        if (g->trunk_gpu_bytes > 0) sp.trunk_gpu_bytes = (int64_t)g->trunk_gpu_bytes;
        if (g->ple_mmap_bytes > 0)  sp.ple_mmap_bytes  = (int64_t)g->ple_mmap_bytes;
        sp.mtp_gpu_bytes = mtp_on ? (int64_t)g->mtp_gpu_bytes : 0;
        sp.mmproj_gpu_bytes = vis_on ? (int64_t)g->mmproj_gpu_bytes : 0;
        sp.mmproj_dequant_f32 = (vis_on && is_metal);
    }
    if (!is_metal) {
        sp.include_turbo_tables = 0;
        sp.prefill_chunk = 16;
    }
    return q4_mem_estimate(sp);
}

static void handle_props(ServerState *sv, int fd) {
    q4_mutex_lock(&sv->mu);
    Buf b = {0};
    const Qwen4EngineBudget *bg = qwen4_session_budget(sv->sess);
    const char *bn = qwen4_backend_name(sv->sess);
    int is_cuda = (bn && strcmp(bn, "psionic-cuda") == 0);
    int64_t alloc_mb = qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL);
    int64_t ple_mb = bg ? bg->ple_mmap_mb : 0;
    const char *lora_id = qwen4_session_active_lora_id(sv->sess);
    const char *lora_path = qwen4_session_active_lora_path(sv->sess);
    coax_t_Qwen4MemEstimate est = compute_session_mem_estimate(sv->sess);

    buf_adds(&b, "{\"ok\":true,\"engine_build\":\"psionic-qwen4-v2\",\"backend\":");
    buf_add_json_str(&b, bn, strlen(bn));
    buf_adds(&b, ",\"model_id\":");
    buf_add_json_str(&b, sv->model_id, strlen(sv->model_id));
    buf_adds(&b, ",\"architecture\":\"qwen4exp\",\"weights_sha256\":");
    buf_add_json_str(&b, sv->weights_sha256, strlen(sv->weights_sha256));
    buf_adds(&b, ",\"active_lora_id\":");
    if (lora_id) buf_add_json_str(&b, lora_id, strlen(lora_id));
    else buf_adds(&b, "null");
    buf_adds(&b, ",\"active_lora_path\":");
    if (lora_path) buf_add_json_str(&b, lora_path, strlen(lora_path));
    else buf_adds(&b, "null");
    buf_addf(&b, ",\"max_ctx\":%d,\"kv_dtype\":\"%s\",\"mtp_ready\":%s,\"vision_ready\":%s,\"template_sha256\":",
             qwen4_session_max_ctx(sv->sess),
             is_cuda ? "f16" : "bf16",
             qwen4_session_mtp_ready(sv->sess) ? "true" : "false",
             qwen4_session_vision_ready(sv->sess) ? "true" : "false");
    if (sv->template_sha256[0]) buf_add_json_str(&b, sv->template_sha256, strlen(sv->template_sha256));
    else buf_adds(&b, "null");
    buf_adds(&b, ",\"chat_template_override\":");
    if (sv->chat_template_override) buf_add_json_str(&b, sv->chat_template_override, strlen(sv->chat_template_override));
    else buf_adds(&b, "null");
    buf_adds(&b, ",\"thinking_control\":");
    buf_add_json_str(&b, sv->thinking_control, strlen(sv->thinking_control));
    buf_addf(&b, ",\"supports_tools\":%s,\"gpu_allocated_mb\":%" PRId64 ",\"ple_mmap_mb\":%" PRId64
                 ",\"estimated_device_inf_mb\":%" PRId64 ",\"estimated_host_inf_mb\":%" PRId64 "}",
             sv->supports_tools ? "true" : "false",
             alloc_mb, ple_mb, est.device_inf_mb, est.host_inf_mb);
    q4_mutex_unlock(&sv->mu);
    send_json_resp(fd, 200, "OK", b.data, b.len);
    buf_free(&b);
}

static void handle_lora(ServerState *sv, int fd, const char *body, size_t body_len) {
    const char *end = body + body_len;
    char *action = js_get_str_alloc(body, end, "action");
    if (!action || !action[0]) {
        free(action);
        send_error_json(fd, 400, "Bad Request", "missing 'action' in /v1/lora ('load' or 'unload')");
        return;
    }

    if (strcmp(action, "load") == 0) {
        char *lpath = js_get_str_alloc(body, end, "path");
        char *lid = js_get_str_alloc(body, end, "id");
        float scale = (float)js_get_num(body, end, "scale", 1.0);
        if (!lpath || !lpath[0]) {
            free(action); free(lpath); free(lid);
            send_error_json(fd, 400, "Bad Request", "missing 'path' for LoRA load");
            return;
        }
        q4_mutex_lock(&sv->mu);
        double t0 = now_ms();
        char err[512] = {0};
        int rc = qwen4_session_load_lora(sv->sess, lpath, lid, scale, err, sizeof(err));
        double elapsed = now_ms() - t0;
        if (rc != 0) {
            q4_mutex_unlock(&sv->mu);
            Buf eb = {0};
            buf_adds(&eb, "{\"ok\":false,\"error\":");
            const char *em = err[0] ? err : "failed to load LoRA adapter";
            buf_add_json_str(&eb, em, strlen(em));
            buf_adds(&eb, "}");
            send_json_resp(fd, 400, "Bad Request", eb.data, eb.len);
            buf_free(&eb);
            free(action); free(lpath); free(lid);
            return;
        }
        const char *aid = qwen4_session_active_lora_id(sv->sess);
        const char *apth = qwen4_session_active_lora_path(sv->sess);
        int64_t alloc_mb = qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL);
        Buf out = {0};
        buf_adds(&out, "{\"ok\":true,\"action\":\"load\",\"active_lora_id\":");
        if (aid) buf_add_json_str(&out, aid, strlen(aid)); else buf_adds(&out, "null");
        buf_adds(&out, ",\"active_lora_path\":");
        if (apth) buf_add_json_str(&out, apth, strlen(apth)); else buf_adds(&out, "null");
        buf_addf(&out, ",\"scale\":%.4f,\"elapsed_ms\":%.3f,\"gpu_allocated_mb\":%" PRId64 "}",
                 (double)scale, elapsed, alloc_mb);
        q4_mutex_unlock(&sv->mu);
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
        free(action); free(lpath); free(lid);
        return;
    }

    if (strcmp(action, "unload") == 0) {
        q4_mutex_lock(&sv->mu);
        double t0 = now_ms();
        qwen4_session_unload_lora(sv->sess);
        double elapsed = now_ms() - t0;
        int64_t alloc_mb = qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL);
        q4_mutex_unlock(&sv->mu);
        Buf out = {0};
        buf_addf(&out, "{\"ok\":true,\"action\":\"unload\",\"active_lora_id\":null,\"active_lora_path\":null,\"elapsed_ms\":%.3f,\"gpu_allocated_mb\":%" PRId64 "}",
                 elapsed, alloc_mb);
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
        free(action);
        return;
    }

    if (strcmp(action, "snapshot_logits") == 0 || strcmp(action, "compare_logits") == 0) {
        int is_snap = (strcmp(action, "snapshot_logits") == 0);
        char *prompt = js_get_str_alloc(body, end, "prompt");
        const char *ptext = (prompt && prompt[0]) ? prompt : "The capital of France is";
        q4_mutex_lock(&sv->mu);
        const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sv->sess);
        int32_t *ids = NULL;
        size_t n_ids = 0;
        if (qwen4_tokenize_segment_alloc(tok, ptext, strlen(ptext), 0, &ids, &n_ids) != QWEN4_OK || n_ids == 0) {
            q4_mutex_unlock(&sv->mu);
            free(prompt); free(action); free(ids);
            send_error_json(fd, 500, "Internal Server Error", "failed to tokenize probe prompt");
            return;
        }
        qwen4_session_reset(sv->sess);
        if (qwen4_prefill(sv->sess, ids, (int)n_ids, 1) != 0) {
            q4_mutex_unlock(&sv->mu);
            free(prompt); free(action); free(ids);
            send_error_json(fd, 500, "Internal Server Error", "failed to prefill probe prompt");
            return;
        }
        free(ids);
        const float *lg = qwen4_logits(sv->sess);
        int V = qwen4_session_vocab_size(sv->sess);
        char lhex[65];
        sha256_hex_bytes(lg, (size_t)V * sizeof(float), lhex);

        int top_id = 0;
        float top_val = lg[0];
        for (int i = 1; i < V; i++) {
            if (lg[i] > top_val) { top_val = lg[i]; top_id = i; }
        }

        Buf out = {0};
        if (is_snap) {
            free(sv->baseline_logits);
            sv->baseline_logits = (float *)malloc((size_t)V * sizeof(float));
            memcpy(sv->baseline_logits, lg, (size_t)V * sizeof(float));
            sv->baseline_logits_len = V;
            buf_addf(&out, "{\"ok\":true,\"action\":\"snapshot_logits\",\"vocab_size\":%d,\"top_token\":%d,\"top_logit\":%.6f,\"logits_sha256\":\"%s\"}",
                     V, top_id, (double)top_val, lhex);
        } else {
            if (!sv->baseline_logits || sv->baseline_logits_len != V) {
                q4_mutex_unlock(&sv->mu);
                free(prompt); free(action);
                send_error_json(fd, 400, "Bad Request", "no baseline_logits snapshot recorded yet");
                return;
            }
            double dot = 0.0, na = 0.0, nb_sum = 0.0, max_diff = 0.0;
            for (int i = 0; i < V; i++) {
                double a = (double)sv->baseline_logits[i];
                double b = (double)lg[i];
                dot += a * b;
                na += a * a;
                nb_sum += b * b;
                double df = fabs(a - b);
                if (df > max_diff) max_diff = df;
            }
            double denom = sqrt(na) * sqrt(nb_sum);
            double cosine = (denom > 0.0) ? (dot / denom) : 0.0;
            int bit_eq = (memcmp(sv->baseline_logits, lg, (size_t)V * sizeof(float)) == 0);
            if (bit_eq) cosine = 1.0;
            buf_addf(&out, "{\"ok\":true,\"action\":\"compare_logits\",\"vocab_size\":%d,\"cosine\":%.6f,\"max_abs_diff\":%.8f,\"exact_bitwise_match\":%s,\"top_token\":%d,\"top_logit\":%.6f,\"logits_sha256\":\"%s\"}",
                     V, cosine, max_diff, bit_eq ? "true" : "false", top_id, (double)top_val, lhex);
        }
        q4_mutex_unlock(&sv->mu);
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
        free(prompt); free(action);
        return;
    }

    free(action);
    send_error_json(fd, 400, "Bad Request", "unsupported action in /v1/lora");
}

static int parse_tri_bool(const char *obj, const char *end, const char *key) {
    const char *v0 = NULL, *v1 = NULL;
    if (!js_obj_get(obj, end, key, &v0, &v1)) return QWEN4_TRI_NONE;
    size_t n = (size_t)(v1 - v0);
    if (n == 4 && memcmp(v0, "true", 4) == 0) return QWEN4_TRI_TRUE;
    if (n == 5 && memcmp(v0, "false", 5) == 0) return QWEN4_TRI_FALSE;
    return QWEN4_TRI_NONE;
}

static int emit_chat_sse_delta(int fd, const char *req_id, const char *model_id, int64_t created,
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
        int rc = send_sse_event(fd, NULL, ev.data);
        buf_free(&ev);
        if (rc < 0) return -1;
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
        int rc = send_sse_event(fd, NULL, ev.data);
        buf_free(&ev);
        if (rc < 0) return -1;
    }
    return 0;
}

static int emit_resp_sse_delta(int fd, const char *req_id, const Qwen4ParseDelta *d, int *io_tool_idx) {
    if (d->reasoning_len > 0) {
        Buf ev = {0};
        buf_adds(&ev, "{\"type\":\"response.reasoning_summary_text.delta\",\"delta\":");
        buf_add_json_str(&ev, d->reasoning, d->reasoning_len);
        buf_adds(&ev, "}");
        int rc = send_sse_event(fd, "response.reasoning_summary_text.delta", ev.data);
        buf_free(&ev);
        if (rc < 0) return -1;
    }
    if (d->content_len > 0) {
        Buf ev = {0};
        buf_adds(&ev, "{\"type\":\"response.output_text.delta\",\"delta\":");
        buf_add_json_str(&ev, d->content, d->content_len);
        buf_adds(&ev, "}");
        int rc = send_sse_event(fd, "response.output_text.delta", ev.data);
        buf_free(&ev);
        if (rc < 0) return -1;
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
        int rc = send_sse_event(fd, "response.function_call_arguments.done", ev.data);
        buf_free(&ev);
        if (rc < 0) return -1;
    }
    return 0;
}

static int is_ascii_ws_only(const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return 0;
    }
    return 1;
}

/* Computes BPE-canonical deterministic XML scaffolding tokens to inject after `gen_ids[0..n_gen-1]`.
   Guarantees 100% token-for-token identity with `chat-encode.coax` on Turn 2 (`Snapshot B`). */
static int plan_xml_skip_tokens(const Qwen4StreamParser *sp,
                                const Qwen4Tokenizer *tok,
                                const char *tools_json,
                                size_t tools_len,
                                int parallel_tool_calls,
                                const int32_t *gen_ids,
                                int n_gen,
                                int32_t *out_inj,
                                int max_inj) {
    if (!sp || !tok || !tools_json || tools_len == 0 || sp->phase != 3 || sp->utf8.pending_len != 0) return 0;

    size_t jcap = (tools_len + sp->acc_len) / 2u + 256u;
    coax_t_JvNode *jnodes = (coax_t_JvNode *)malloc(jcap * sizeof(coax_t_JvNode));
    if (!jnodes) return 0;

    coax_t_Q4ParseState cst = {
        sp->phase, sp->cursor, sp->content_base, sp->emitted_calls, sp->incomplete != 0
    };
    coax_v_t_Q4ParseState vst = { &cst, 1 };
    coax_string c_acc = { sp->acc ? sp->acc : "", (int64_t)sp->acc_len };
    coax_string c_tools = { tools_json, (int64_t)tools_len };
    coax_v_t_JvNode vjn = { jnodes, (int64_t)jcap };
    uint8_t plan_buf[512];
    coax_v_u8 vout = { plan_buf, (int64_t)sizeof(plan_buf) };

    int64_t plen = q4_xml_skip_plan(vst, c_acc, c_tools, vjn, vout);
    free(jnodes);
    if (plen <= 0) return 0;

    size_t plan_n = (size_t)plen;
    const char *plan_s = (const char *)plan_buf;

    if (parallel_tool_calls && plan_n >= 10u && memcmp(plan_s + plan_n - 10u, "<|im_end|>", 10u) == 0) {
        plan_n -= 10u;
    }
    /* Hold back trailing '=' so PAT_STR merges '=name' / '=param' identically to chat-encode.coax */
    if (plan_n > 0 && plan_s[plan_n - 1u] == '=') {
        plan_n -= 1u;
    }
    if (plan_n == 0) return 0;

    /* Case 1: Opening scaffolding right after <tool_call> (e.g. "\n<function") */
    if (n_gen >= 1 && gen_ids[n_gen - 1] == QWEN4_TOK_TOOL_CALL_OPEN) {
        size_t n_sub = 0;
        int32_t *sub = NULL;
        if (qwen4_tokenize_segment_alloc(tok, plan_s, plan_n, 0, &sub, &n_sub) != QWEN4_OK || !sub) {
            free(sub);
            return 0;
        }
        int cnt = ((int)n_sub <= max_inj) ? (int)n_sub : 0;
        if (cnt > 0) memcpy(out_inj, sub, (size_t)cnt * sizeof(int32_t));
        free(sub);
        return cnt;
    }

    /* Case 2: Inside <tool_call>\n<function=... body — verify exact canonical BPE prefix alignment */
    int tc_tok_idx = -1;
    for (int i = n_gen - 1; i >= 0; i--) {
        if (gen_ids[i] == QWEN4_TOK_TOOL_CALL_OPEN) { tc_tok_idx = i; break; }
        if (gen_ids[i] == QWEN4_TOK_TOOL_CALL_CLOSE) break;
    }
    if (tc_tok_idx < 0 || tc_tok_idx + 1 >= n_gen || gen_ids[tc_tok_idx + 1] != 198) return 0;
    int body_tok_start = tc_tok_idx + 2;
    int emitted_body_toks = n_gen - body_tok_start;

    const char *acc_s = sp->acc ? sp->acc : "";
    size_t body_byte_off = sp->acc_len;
    const char *tc_tag = "<tool_call>\n";
    for (size_t pos = sp->acc_len; pos >= 12u; pos--) {
        if (memcmp(acc_s + pos - 12u, tc_tag, 12u) == 0) {
            body_byte_off = pos;
            break;
        }
        if (pos == 12u) break;
    }
    if (body_byte_off > sp->acc_len) return 0;

    int32_t tail_specials[2];
    int n_tail_spec = 0;
    size_t xml_part_n = plan_n;
    if (xml_part_n >= 22u && memcmp(plan_s + xml_part_n - 22u, "</tool_call><|im_end|>", 22u) == 0) {
        xml_part_n -= 22u;
        tail_specials[n_tail_spec++] = QWEN4_TOK_TOOL_CALL_CLOSE;
        tail_specials[n_tail_spec++] = QWEN4_TOK_IM_END;
    } else if (xml_part_n >= 12u && memcmp(plan_s + xml_part_n - 12u, "</tool_call>", 12u) == 0) {
        xml_part_n -= 12u;
        tail_specials[n_tail_spec++] = QWEN4_TOK_TOOL_CALL_CLOSE;
    }

    size_t cur_body_n = sp->acc_len - body_byte_off;
    size_t comb_n = cur_body_n + xml_part_n;
    char *comb = (char *)malloc(comb_n + 1u);
    if (!comb) return 0;
    if (cur_body_n > 0) memcpy(comb, acc_s + body_byte_off, cur_body_n);
    if (xml_part_n > 0) memcpy(comb + cur_body_n, plan_s, xml_part_n);
    comb[comb_n] = '\0';

    int32_t *canon_ids = NULL;
    size_t n_canon = 0;
    int trc = qwen4_tokenize_segment_alloc(tok, comb, comb_n, 0, &canon_ids, &n_canon);
    free(comb);
    if (trc != QWEN4_OK || !canon_ids) {
        free(canon_ids);
        return 0;
    }

    int ok_prefix = ((int)n_canon >= emitted_body_toks);
    if (ok_prefix && emitted_body_toks > 0) {
        if (memcmp(canon_ids, gen_ids + body_tok_start, (size_t)emitted_body_toks * sizeof(int32_t)) != 0) {
            ok_prefix = 0;
        }
    }
    int n_body_add = ok_prefix ? ((int)n_canon - emitted_body_toks) : 0;
    int total_add = n_body_add + n_tail_spec;
    if (!ok_prefix || total_add <= 0 || total_add > max_inj) {
        free(canon_ids);
        return 0;
    }
    if (n_body_add > 0) {
        memcpy(out_inj, canon_ids + emitted_body_toks, (size_t)n_body_add * sizeof(int32_t));
    }
    for (int s = 0; s < n_tail_spec; s++) out_inj[n_body_add + s] = tail_specials[s];
    free(canon_ids);
    return total_add;
}

static void record_parsed_delta(const Qwen4ParseDelta *d, int phase, uint64_t seq, int base_tool_idx,
                                int *io_reasoning_toks, Buf *full_reason, Buf *full_content, Buf *full_tools) {
    if (d->reasoning_len > 0 || phase == 1) (*io_reasoning_toks)++;
    if (d->reasoning_len > 0) buf_add(full_reason, d->reasoning, d->reasoning_len);
    if (d->content_len > 0) buf_add(full_content, d->content, d->content_len);
    for (size_t ci = 0; ci < d->n_calls; ci++) {
        int idx_now = base_tool_idx + (int)ci;
        if (full_tools->len > 0) buf_adds(full_tools, ",");
        char cid[48];
        snprintf(cid, sizeof(cid), "call_%" PRIu64 "_%d", seq, idx_now);
        buf_adds(full_tools, "{\"id\":");
        buf_add_json_str(full_tools, cid, strlen(cid));
        buf_adds(full_tools, ",\"type\":\"function\",\"function\":{\"name\":");
        buf_add_json_str(full_tools, d->calls[ci].name, strlen(d->calls[ci].name));
        buf_adds(full_tools, ",\"arguments\":");
        buf_add_json_str(full_tools, d->calls[ci].arguments_json, strlen(d->calls[ci].arguments_json));
        buf_adds(full_tools, "}}");
    }
}

static void handle_inference(ServerState *sv, int fd, const char *body, size_t body_len, int is_responses) {
    const char *end = body + body_len;
    int stream = js_get_bool(body, end, "stream", 0);
    int cache_prompt = js_get_bool(body, end, "cache_prompt", 1);
    int parallel_tool_calls = js_get_bool(body, end, "parallel_tool_calls", 0);
    int enable_xml_skip = js_get_bool(body, end, "xml_skip", 1);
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

    const char *seed_v0 = NULL, *seed_v1 = NULL;
    int has_seed = (js_obj_get(body, end, "seed", &seed_v0, &seed_v1) &&
                    !(seed_v1 - seed_v0 == 4 && memcmp(seed_v0, "null", 4) == 0));
    uint64_t seed_val = has_seed ? (uint64_t)(int64_t)js_get_num(body, end, "seed", 0.0) : 0ULL;

    Qwen4ChatOptions copts = qwen4_chat_options_default();
    copts.add_generation_prompt = 1;
    copts.enable_thinking = parse_tri_bool(body, end, "enable_thinking");
    const char *kw0 = NULL, *kw1 = NULL;
    if (copts.enable_thinking == QWEN4_TRI_NONE && js_obj_get(body, end, "chat_template_kwargs", &kw0, &kw1)) {
        copts.enable_thinking = parse_tri_bool(kw0, kw1, "enable_thinking");
    }
    if (copts.enable_thinking == QWEN4_TRI_NONE) {
        if (strcmp(sv->thinking_control, "none") == 0) copts.enable_thinking = QWEN4_TRI_FALSE;
        else if (strcmp(sv->thinking_control, "always") == 0) copts.enable_thinking = QWEN4_TRI_TRUE;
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
    int prep_rc = build_prepared_prompt(sv->sess, sv->chat_template_override_src, msgs_buf.data, msgs_buf.len,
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

    int client_aborted = 0;
    const char *blabel = backend_label(sv->sess);
    if (stream) {
        if (send_sse_headers(fd) < 0) client_aborted = 1;
        char init_detail[192];
        if (!client_aborted && to_prefill == 0) {
            snprintf(init_detail, sizeof(init_detail), "%d prompt tokens cached · %s", cached_toks, blabel);
            if (send_sse_oa_status(fd, "Generating first token…", init_detail,
                                   pp.n_ids, cached_toks, 0, 0, 0.0) < 0) {
                client_aborted = 1;
            }
        } else if (!client_aborted && cached_toks > 0) {
            snprintf(init_detail, sizeof(init_detail), "0 / %d new tokens (%d cached) · %s",
                     to_prefill, cached_toks, blabel);
            if (send_sse_oa_status(fd, "Prefilling prompt…", init_detail,
                                   pp.n_ids, cached_toks, 0, to_prefill, 0.0) < 0) {
                client_aborted = 1;
            }
        } else if (!client_aborted) {
            snprintf(init_detail, sizeof(init_detail), "0 / %d tokens · %s", to_prefill, blabel);
            if (send_sse_oa_status(fd, "Prefilling prompt…", init_detail,
                                   pp.n_ids, 0, 0, to_prefill, 0.0) < 0) {
                client_aborted = 1;
            }
        }
    }

    SsePrefillCtx pf_ctx = { fd, pp.n_ids, cached_toks, blabel, client_aborted };
    if (stream && to_prefill > 0 && !client_aborted) {
        qwen4_set_prefill_progress_cb(sv->sess, on_sse_prefill_progress, &pf_ctx);
    }

    int pf_rc = 0;
    if (!client_aborted) {
        if (imgs.count > 0) {
            pf_rc = qwen4_prefill_multimodal(sv->sess, pp.ids, pp.ov_mask, pp.ov_embd, pp.mrope, pp.n_ids, 1);
        } else if (cached_toks < pp.n_ids) {
            int sys_len = (cache_prompt && cached_toks == 0) ? find_system_prefix_len(pp.ids, pp.n_ids) : 0;
            if (sys_len >= 32 && sys_len < pp.n_ids) {
                pf_rc = qwen4_prefill(sv->sess, pp.ids, sys_len, 1);
                if (pf_rc == 0) {
                    qwen4_prefix_save(sv->sess, pp.ids, sys_len);
                    (void)persist_prefix_snapshot(sv, pp.ids, sys_len);
                    pf_rc = qwen4_prefill(sv->sess, pp.ids + sys_len, pp.n_ids - sys_len, 1);
                }
            } else {
                pf_rc = qwen4_prefill(sv->sess, pp.ids + cached_toks, pp.n_ids - cached_toks, 1);
            }
        }
    }
    if (stream && to_prefill > 0) {
        qwen4_set_prefill_progress_cb(sv->sess, NULL, NULL);
    }
    if (pf_ctx.aborted) client_aborted = 1;
    double t_pf_done = now_ms();
    double prefill_ms = t_pf_done - t_req0;

    if (client_aborted) {
        sv->aborted_requests++;
        q4_mutex_unlock(&sv->mu);
        prepared_prompt_free(&pp);
        buf_free(&tools_buf);
        image_list_free(&imgs);
        return;
    }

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
    if (imgs.count == 0) {
        qwen4_ws_drafter_ingest_session(&sv->ws_drafter, pp.ids, pp.n_ids);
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
            if (send_sse_oa_status(fd, "Generating first token…", gen_detail,
                                   pp.n_ids, cached_toks, to_prefill, to_prefill, pf_tps) < 0) {
                client_aborted = 1;
            }
        }
        if (!client_aborted && !is_responses) {
            Buf r0 = {0};
            buf_adds(&r0, "{\"id\":");
            buf_add_json_str(&r0, req_id, strlen(req_id));
            buf_addf(&r0, ",\"object\":\"chat.completion.chunk\",\"created\":%" PRId64 ",\"model\":", created);
            buf_add_json_str(&r0, sv->model_id, strlen(sv->model_id));
            buf_adds(&r0, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}");
            if (send_sse_event(fd, NULL, r0.data) < 0) client_aborted = 1;
            buf_free(&r0);
        }
    }

    size_t gen_cap = (size_t)max_tok + 128u;
    size_t step_cap = (size_t)pp.n_ids + gen_cap + 64u;
    int32_t *gen_ids = (int32_t *)malloc(gen_cap * sizeof(int32_t));
    int32_t *stepped_ids = (int32_t *)malloc(step_cap * sizeof(int32_t));
    int n_stepped = pp.n_ids;
    if (stepped_ids && pp.n_ids > 0) {
        memcpy(stepped_ids, pp.ids, (size_t)pp.n_ids * sizeof(int32_t));
    }

    int n_gen = 0, reasoning_toks = 0, tool_idx = 0, hit_stop = 0, xml_skipped_toks = 0;
    Buf full_reason = {0}, full_content = {0}, full_tools = {0};
    full_tools.len = 0;

    uint64_t local_rng = splitmix64_seed(seed_val);
    uint64_t *active_rng = has_seed ? &local_rng : &sv->rng_state;

    sp_cfg.recent_tokens = gen_ids;
    sp_cfg.n_recent_tokens = 0;
    int32_t cur_tok = qwen4_sample(sv->sess, &sp_cfg, active_rng);
    double ttft_ms = now_ms() - t_req0;
    double t_dec0 = now_ms();

    int use_mtp = (draft_k > 0 && qwen4_session_mtp_ready(sv->sess));
    int mtp_steps = 0, mtp_accepted_sum = 0;
    int sess_max_ctx = qwen4_session_max_ctx(sv->sess);

    while (!client_aborted && n_gen < max_tok) {
        if (client_disconnected(fd)) {
            client_aborted = 1;
            break;
        }
        if (qwen4_tokenizer_is_stop(tok, cur_tok)) { hit_stop = 1; break; }
        gen_ids[n_gen++] = cur_tok;

        Qwen4ParseDelta d = {0};
        qwen4_stream_parser_push_token(&sp, tok, cur_tok, &d, err, sizeof(err));
        record_parsed_delta(&d, (int)sp.phase, seq, tool_idx, &reasoning_toks, &full_reason, &full_content, &full_tools);
        if (stream) {
            int er = is_responses ? emit_resp_sse_delta(fd, req_id, &d, &tool_idx)
                                  : emit_chat_sse_delta(fd, req_id, sv->model_id, created, &d, &tool_idx);
            if (er < 0 || client_disconnected(fd)) { client_aborted = 1; break; }
        } else {
            tool_idx += (int)d.n_calls;
        }
        if (n_gen >= max_tok) break;

        /* Deterministic Qwen4 XML tool-call scaffolding skip (#1177 item 3):
           When `sp` is inside `<tool_call>` and active `tools[]` schema uniquely determines
           the next XML scaffolding tokens, batch `[cur_tok, inj_ids...]` through `qwen4_prefill`
           with zero model guesswork while preserving 100% Snapshot-B BPE parity! */
        if (enable_xml_skip && tools_buf.len > 0 && sp.phase == 3) {
            int32_t inj_ids[64];
            int max_inj = max_tok - n_gen;
            if (max_inj > 48) max_inj = 48;
            int rem_ctx = sess_max_ctx - qwen4_session_pos(sv->sess) - 2;
            if (rem_ctx < max_inj) max_inj = rem_ctx;
            int n_inj = (max_inj > 0) ? plan_xml_skip_tokens(&sp, tok, tools_buf.data, tools_buf.len,
                                                             parallel_tool_calls, gen_ids, n_gen,
                                                             inj_ids, max_inj)
                                      : 0;
            if (n_inj > 0) {
                int32_t batch[65];
                batch[0] = cur_tok;
                int batch_n = 1;
                int inj_stop = 0;
                for (int k = 0; k < n_inj; k++) {
                    batch[batch_n++] = inj_ids[k];
                    if (qwen4_tokenizer_is_stop(tok, inj_ids[k])) {
                        inj_stop = 1;
                        hit_stop = 1;
                        break;
                    }
                    if (n_gen >= max_tok) break;
                    gen_ids[n_gen++] = inj_ids[k];
                    xml_skipped_toks++;
                    Qwen4ParseDelta ds = {0};
                    qwen4_stream_parser_push_token(&sp, tok, inj_ids[k], &ds, err, sizeof(err));
                    record_parsed_delta(&ds, (int)sp.phase, seq, tool_idx, &reasoning_toks,
                                        &full_reason, &full_content, &full_tools);
                    if (stream) {
                        int er = is_responses ? emit_resp_sse_delta(fd, req_id, &ds, &tool_idx)
                                              : emit_chat_sse_delta(fd, req_id, sv->model_id, created, &ds, &tool_idx);
                        if (er < 0) { client_aborted = 1; break; }
                    } else {
                        tool_idx += (int)ds.n_calls;
                    }
                }
                if (client_aborted) break;
                if (qwen4_prefill(sv->sess, batch, batch_n, 1) != 0) break;
                if (stepped_ids && (size_t)(n_stepped + batch_n) <= step_cap) {
                    memcpy(stepped_ids + n_stepped, batch, (size_t)batch_n * sizeof(int32_t));
                    n_stepped += batch_n;
                }
                if (inj_stop) {
                    xml_skipped_toks++; /* Count deterministically closed <|im_end|> too */
                    break;
                }
                if (n_gen >= max_tok) break;
                sp_cfg.recent_tokens = gen_ids;
                sp_cfg.n_recent_tokens = n_gen;
                cur_tok = qwen4_sample(sv->sess, &sp_cfg, &sv->rng_state);
                continue;
            }
        }

        sp_cfg.recent_tokens = gen_ids;
        sp_cfg.n_recent_tokens = n_gen;

        if (use_mtp) {
            int32_t acc[8];
            int32_t bonus = 0;
            int na = qwen4_step_mtp(sv->sess, cur_tok, draft_k, &sp_cfg, active_rng, acc, &bonus);
            if (na < 0) break;
            if (stepped_ids && (size_t)(n_stepped + 1 + na) <= step_cap) {
                stepped_ids[n_stepped++] = cur_tok;
                for (int k = 0; k < na; k++) stepped_ids[n_stepped++] = acc[k];
            }
            mtp_steps++;
            mtp_accepted_sum += na;
            int stop_in_acc = 0;
            for (int a = 0; a < na && n_gen < max_tok; a++) {
                if (qwen4_tokenizer_is_stop(tok, acc[a])) { hit_stop = 1; stop_in_acc = 1; break; }
                gen_ids[n_gen++] = acc[a];
                Qwen4ParseDelta da = {0};
                qwen4_stream_parser_push_token(&sp, tok, acc[a], &da, err, sizeof(err));
                record_parsed_delta(&da, (int)sp.phase, seq, tool_idx, &reasoning_toks,
                                    &full_reason, &full_content, &full_tools);
                if (stream) {
                    int er = is_responses ? emit_resp_sse_delta(fd, req_id, &da, &tool_idx)
                                          : emit_chat_sse_delta(fd, req_id, sv->model_id, created, &da, &tool_idx);
                    if (er < 0 || client_disconnected(fd)) { client_aborted = 1; break; }
                } else {
                    tool_idx += (int)da.n_calls;
                }
            }
            if (client_aborted || stop_in_acc || n_gen >= max_tok) break;
            cur_tok = bonus;
        } else {
            if (qwen4_step(sv->sess, cur_tok, 1) != 0) break;
            if (stepped_ids && (size_t)(n_stepped + 1) <= step_cap) {
                stepped_ids[n_stepped++] = cur_tok;
            }
            sp_cfg.n_recent_tokens = n_gen;
            cur_tok = qwen4_sample(sv->sess, &sp_cfg, active_rng);
        }
    }

    if (!client_aborted) {
        Qwen4ParseDelta dfin = {0};
        qwen4_stream_parser_finish(&sp, &dfin, err, sizeof(err));
        record_parsed_delta(&dfin, (int)sp.phase, seq, tool_idx, &reasoning_toks,
                            &full_reason, &full_content, &full_tools);
        if (stream) {
            int er = is_responses ? emit_resp_sse_delta(fd, req_id, &dfin, &tool_idx)
                                  : emit_chat_sse_delta(fd, req_id, sv->model_id, created, &dfin, &tool_idx);
            if (er < 0) client_aborted = 1;
        } else {
            tool_idx += (int)dfin.n_calls;
        }
    }

    double decode_ms = now_ms() - t_dec0;
    double tok_per_s = (decode_ms > 0.0 && n_gen > 0) ? ((double)n_gen * 1000.0 / decode_ms) : 0.0;
    double avg_accept = (mtp_steps > 0) ? ((double)mtp_accepted_sum / (double)mtp_steps) : 0.0;
    const char *finish_reason = (tool_idx > 0) ? "tool_calls" : (hit_stop ? "stop" : "length");

    /* Save full Snapshot-B prefix:
       - Fast path: when generated tokens already match canonical Qwen4 framing, save `stepped_ids` directly (0 extra GPU ops).
       - Whitespace-resync path: if the model emitted leading/trailing whitespace in `<think>...</think>` or whitespace-only
         `content` before `<tool_call>` (which `chat-encode.coax` / client `.strip()` trims on Turn 2), re-encode the
         canonical assistant turn onto Snapshot A (`pp.n_ids`) so Turn 2 still achieves a 100% Snapshot-B cache hit! */
    int has_nonws_content = (full_content.len > 0 && !is_ascii_ws_only(full_content.data, full_content.len));
    int stepped_pos = qwen4_session_pos(sv->sess);
    if (imgs.count == 0 && stepped_ids && stepped_pos > pp.n_ids && stepped_pos == n_stepped) {
        int saved_canon = 0;
        if (cache_prompt && !client_aborted && hit_stop) {
            int reason_has_outer_ws = (full_reason.len > 0 &&
                ((unsigned char)full_reason.data[0] <= ' ' ||
                 (unsigned char)full_reason.data[full_reason.len - 1] <= ' '));
            int content_has_trimmed_ws = (full_content.len > 0 &&
                (!has_nonws_content ||
                 (unsigned char)full_content.data[0] <= ' ' ||
                 (unsigned char)full_content.data[full_content.len - 1] <= ' '));
            if (reason_has_outer_ws || content_has_trimmed_ws) {
                Buf one_msg = {0};
                buf_adds(&one_msg, "[{\"role\":\"assistant\",\"content\":");
                if (has_nonws_content || tool_idx == 0) {
                    buf_add_json_str(&one_msg, has_nonws_content ? full_content.data : "",
                                     has_nonws_content ? full_content.len : 0);
                } else {
                    buf_adds(&one_msg, "null");
                }
                if (full_reason.len > 0) {
                    buf_adds(&one_msg, ",\"reasoning_content\":");
                    buf_add_json_str(&one_msg, full_reason.data, full_reason.len);
                }
                if (tool_idx > 0) {
                    buf_addf(&one_msg, ",\"tool_calls\":[%s]", full_tools.data ? full_tools.data : "");
                }
                buf_adds(&one_msg, "}]");

                Qwen4ChatOptions copts_one = qwen4_chat_options_default();
                copts_one.add_generation_prompt = 0;
                copts_one.reasoning_effort = (pp.effort_code == 0) ? "off" : "high";
                int32_t *one_ids = NULL, *one_lab = NULL;
                size_t n_one = 0;
                int one_eff = 0;
                if (qwen4_encode_chat_tokens(tok, one_msg.data, one_msg.len, NULL, 0, &copts_one,
                                             &one_ids, &one_lab, &n_one, &one_eff, err, sizeof(err)) == QWEN4_OK &&
                    one_ids && n_one > 6) {
                    /* Locate assistant turn `<|im_start|>assistant\n<think>` inside `one_ids` */
                    size_t body_off = 0;
                    for (size_t k = 1; k + 3 < n_one; k++) {
                        if (one_ids[k] == QWEN4_TOK_IM_START && one_ids[k + 3] == QWEN4_TOK_THINK_OPEN) {
                            body_off = k + 4;
                            if (pp.effort_code == 0 && body_off < n_one && one_ids[body_off] == QWEN4_TOK_THINK_CLOSE) {
                                body_off++;
                            }
                            break;
                        }
                    }
                    /* Include up through `<|im_end|>` (exclude trailing `\n` at `n_one - 1` if desired, or include it!) */
                    size_t end_off = n_one;
                    while (end_off > body_off && one_ids[end_off - 1] != QWEN4_TOK_IM_END) end_off--;
                    if (body_off > 0 && end_off > body_off) {
                        int suf_n = (int)(end_off - body_off);
                        int canon_total = pp.n_ids + suf_n;
                        if (canon_total + 4 < sess_max_ctx) {
                            int32_t *canon_full = (int32_t *)malloc((size_t)canon_total * sizeof(int32_t));
                            if (canon_full) {
                                memcpy(canon_full, pp.ids, (size_t)pp.n_ids * sizeof(int32_t));
                                memcpy(canon_full + pp.n_ids, one_ids + body_off, (size_t)suf_n * sizeof(int32_t));
                                int base = qwen4_prefix_restore(sv->sess, canon_full, pp.n_ids);
                                if (qwen4_prefill(sv->sess, canon_full + base, canon_total - base, 1) == 0) {
                                    qwen4_prefix_save(sv->sess, canon_full, canon_total);
                                    qwen4_ws_drafter_ingest_session(&sv->ws_drafter, canon_full, canon_total);
                                    saved_canon = 1;
                                }
                                free(canon_full);
                            }
                        }
                    }
                }
                free(one_ids);
                free(one_lab);
                buf_free(&one_msg);
            }
        }
        if (!saved_canon) {
            if (cache_prompt) {
                qwen4_prefix_save(sv->sess, stepped_ids, stepped_pos);
            }
            qwen4_ws_drafter_ingest_session(&sv->ws_drafter, stepped_ids, stepped_pos);
        }
    }

    if (client_aborted) {
        sv->aborted_requests++;
    }
    q4_mutex_unlock(&sv->mu);

    if (!client_aborted) {
        Buf usage_json = {0};
        buf_addf(&usage_json,
                 "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                 "\"prompt_tokens_details\":{\"cached_tokens\":%d},"
                 "\"completion_tokens_details\":{\"reasoning_tokens\":%d}}",
                 pp.n_ids, n_gen, pp.n_ids + n_gen, cached_toks, reasoning_toks);

        Buf metrics_json = {0};
        buf_addf(&metrics_json,
                 "{\"ttftMs\":%.2f,\"prefillMs\":%.2f,\"decodeMs\":%.2f,\"decodeTokPerSec\":%.2f,"
                 "\"mtpActive\":%s,\"draftK\":%d,\"avgAccept\":%.3f,\"xmlSkippedTokens\":%d,\"visionTokens\":%d}",
                 ttft_ms, prefill_ms, decode_ms, tok_per_s,
                 use_mtp ? "true" : "false", use_mtp ? draft_k : 0, avg_accept, xml_skipped_toks, pp.n_vis_tokens);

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
                if (has_nonws_content || tool_idx == 0) {
                    if (has_item) buf_adds(&out, ",");
                    buf_adds(&out, "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":");
                    buf_add_json_str(&out, has_nonws_content ? full_content.data : "", has_nonws_content ? full_content.len : 0);
                    buf_adds(&out, "}]}");
                    has_item = 1;
                }
                (void)has_item;
                buf_adds(&out, "],\"output_text\":");
                buf_add_json_str(&out, has_nonws_content ? full_content.data : "", has_nonws_content ? full_content.len : 0);
                if (tool_idx > 0) buf_addf(&out, ",\"tool_calls\":[%s]", full_tools.data ? full_tools.data : "");
                buf_addf(&out, ",\"usage\":%s,\"psionic_metrics\":%s}", usage_json.data, metrics_json.data);
            } else {
                buf_adds(&out, "{\"id\":");
                buf_add_json_str(&out, req_id, strlen(req_id));
                buf_addf(&out, ",\"object\":\"chat.completion\",\"created\":%" PRId64 ",\"model\":", created);
                buf_add_json_str(&out, sv->model_id, strlen(sv->model_id));
                buf_adds(&out, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
                if (has_nonws_content || tool_idx == 0) {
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

        buf_free(&usage_json);
        buf_free(&metrics_json);
    }

    qwen4_stream_parser_free(&sp);
    prepared_prompt_free(&pp);
    buf_free(&tools_buf);
    buf_free(&full_reason);
    buf_free(&full_content);
    buf_free(&full_tools);
    image_list_free(&imgs);
    free(stepped_ids);
    free(gen_ids);
}

/* ---- /v1/prefix-prewarm & /v1/workspace-context Endpoints ---- */

static void handle_prefix_prewarm(ServerState *sv, int fd, const char *body, size_t body_len) {
    const char *end = body + body_len;
    int add_gen = js_get_bool(body, end, "add_generation_prompt", 0);
    int system_only = js_get_bool(body, end, "system_only", 0);

    Qwen4ChatOptions copts = qwen4_chat_options_default();
    copts.add_generation_prompt = add_gen;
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

    const char *m0 = NULL, *m1 = NULL;
    if (js_obj_get(body, end, "messages", &m0, &m1)) {
        if (normalize_chat_messages(m0, m1, &msgs_buf, &imgs, err, sizeof(err)) != 0) {
            free(effort_str); buf_free(&msgs_buf); image_list_free(&imgs);
            send_error_json(fd, 400, "Bad Request", err[0] ? err : "invalid messages array");
            return;
        }
    } else {
        buf_adds(&msgs_buf, "[]");
    }
    const char *t0 = NULL, *t1 = NULL;
    if (js_obj_get(body, end, "tools", &t0, &t1) && *t0 == '[') {
        buf_add(&tools_buf, t0, (size_t)(t1 - t0));
    }

    q4_mutex_lock(&sv->mu);
    PreparedPrompt pp;
    int prep_rc = build_prepared_prompt(sv->sess, sv->chat_template_override_src, msgs_buf.data, msgs_buf.len,
                                        tools_buf.data, tools_buf.len, &copts, &imgs, &pp, err, sizeof(err));
    free(effort_str);
    buf_free(&msgs_buf);
    buf_free(&tools_buf);
    image_list_free(&imgs);

    if (prep_rc != 0) {
        q4_mutex_unlock(&sv->mu);
        send_error_json(fd, 400, "Bad Request", err[0] ? err : "failed to encode prewarm prompt");
        return;
    }

    int target_toks = pp.n_ids;
    if (system_only) {
        int slen = find_system_prefix_len(pp.ids, pp.n_ids);
        if (slen > 0) target_toks = slen;
    }
    if (target_toks <= 0 || target_toks + 4 >= qwen4_session_max_ctx(sv->sess)) {
        q4_mutex_unlock(&sv->mu);
        prepared_prompt_free(&pp);
        send_error_json(fd, 400, "Bad Request", "prewarm prefix empty or exceeds max_ctx");
        return;
    }

    double t_start = now_ms();
    int cached = qwen4_prefix_restore(sv->sess, pp.ids, target_toks);
    int prefilled = 0;
    int pf_rc = 0;
    if (cached < target_toks) {
        prefilled = target_toks - cached;
        pf_rc = qwen4_prefill(sv->sess, pp.ids + cached, prefilled, 1);
        if (pf_rc == 0) {
            qwen4_prefix_save(sv->sess, pp.ids, target_toks);
        }
    }
    int saved_disk = (pf_rc == 0 && persist_prefix_snapshot(sv, pp.ids, target_toks) == 0) ? 1 : 0;
    if (pf_rc == 0) {
        qwen4_ws_drafter_ingest_session(&sv->ws_drafter, pp.ids, target_toks);
    }
    double elapsed_ms = now_ms() - t_start;
    q4_mutex_unlock(&sv->mu);
    prepared_prompt_free(&pp);

    if (pf_rc != 0) {
        send_error_json(fd, 500, "Internal Server Error", "prefix prewarm prefill failed");
        return;
    }

    Buf out = {0};
    buf_addf(&out,
             "{\"status\":\"ok\",\"prompt_tokens\":%d,\"cached_tokens\":%d,"
             "\"prefilled_tokens\":%d,\"prefill_ms\":%.2f,\"saved_to_disk\":%s}",
             target_toks, cached, prefilled, elapsed_ms, saved_disk ? "true" : "false");
    send_json_resp(fd, 200, "OK", out.data, out.len);
    buf_free(&out);
}

static void handle_workspace_context(ServerState *sv, int fd, const char *method, const char *body, size_t body_len) {
    if (strcmp(method, "GET") == 0) {
        q4_mutex_lock(&sv->mu);
        Buf out = {0};
        buf_addf(&out,
                 "{\"status\":\"ok\",\"buckets\":%u,\"files\":%d,\"workspace_tokens\":%d,\"session_tokens\":%d}",
                 QWEN4_WS_DRAFTER_BUCKETS, sv->ws_drafter.ws_files,
                 sv->ws_drafter.ws_len, sv->ws_drafter.session_len);
        q4_mutex_unlock(&sv->mu);
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
        return;
    }

    const char *end = body + body_len;
    int do_clear = js_get_bool(body, end, "clear", 0);
    int max_k = (int)js_get_num(body, end, "max_k", (double)QWEN4_WS_DRAFTER_MAX_K);
    char *propose_ctx = js_get_str_alloc(body, end, "propose_context");

    q4_mutex_lock(&sv->mu);
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sv->sess);
    if (do_clear) {
        qwen4_ws_drafter_clear_workspace(&sv->ws_drafter);
    }

    int ingested_files = 0;
    int ingested_toks = 0;
    const char *f0 = NULL, *f1 = NULL;
    if (js_obj_get(body, end, "files", &f0, &f1)) {
        f0 = js_skip_ws(f0, f1);
        if (f0 < f1 && *f0 == '[') {
            const char *p = f0 + 1;
            while (p < f1) {
                p = js_skip_ws(p, f1);
                if (p >= f1 || *p == ']') break;
                const char *el_end = js_skip_value(p, f1);
                if (!el_end) break;
                if (*p == '{') {
                    char *fpath = js_get_str_alloc(p, el_end, "path");
                    char *fcontent = js_get_str_alloc(p, el_end, "content");
                    if (fcontent && fcontent[0]) {
                        Buf snippet = {0};
                        if (fpath && fpath[0]) {
                            buf_adds(&snippet, "// ");
                            buf_adds(&snippet, fpath);
                            buf_adds(&snippet, "\n");
                        }
                        buf_adds(&snippet, fcontent);
                        int32_t *f_ids = NULL;
                        size_t n_f = 0;
                        if (qwen4_tokenize_segment_alloc(tok, snippet.data, snippet.len, 0, &f_ids, &n_f) == QWEN4_OK &&
                            f_ids && n_f > 0) {
                            qwen4_ws_drafter_ingest_workspace_tokens(&sv->ws_drafter, f_ids, (int)n_f);
                            ingested_files++;
                            ingested_toks += (int)n_f;
                        }
                        free(f_ids);
                        buf_free(&snippet);
                    }
                    free(fpath);
                    free(fcontent);
                }
                p = js_skip_ws(el_end, f1);
                if (p < f1 && *p == ',') p++;
            }
        }
    }

    int32_t draft_ids[QWEN4_WS_DRAFTER_MAX_K];
    int n_draft = 0;
    char *draft_text = NULL;
    size_t draft_text_len = 0;
    if (propose_ctx && propose_ctx[0]) {
        int32_t *q_ids = NULL;
        size_t n_q = 0;
        if (qwen4_tokenize_segment_alloc(tok, propose_ctx, strlen(propose_ctx), 0, &q_ids, &n_q) == QWEN4_OK &&
            q_ids && n_q >= 3) {
            n_draft = qwen4_ws_drafter_propose(&sv->ws_drafter, q_ids, (int)n_q - 1,
                                               q_ids[n_q - 1], max_k, draft_ids);
            if (n_draft > 0) {
                (void)qwen4_tokenizer_decode_alloc(tok, draft_ids, (size_t)n_draft, 1, &draft_text, &draft_text_len);
            }
        }
        free(q_ids);
    }

    Buf out = {0};
    buf_addf(&out,
             "{\"status\":\"ok\",\"ingested_files\":%d,\"ingested_tokens\":%d,"
             "\"total_files\":%d,\"workspace_tokens\":%d,\"session_tokens\":%d",
             ingested_files, ingested_toks, sv->ws_drafter.ws_files,
             sv->ws_drafter.ws_len, sv->ws_drafter.session_len);
    if (propose_ctx) {
        buf_adds(&out, ",\"draft_tokens\":[");
        for (int i = 0; i < n_draft; i++) {
            if (i > 0) buf_adds(&out, ",");
            buf_addf(&out, "%d", draft_ids[i]);
        }
        buf_adds(&out, "],\"draft_text\":");
        buf_add_json_str(&out, draft_text ? draft_text : "", draft_text ? draft_text_len : 0);
    }
    buf_adds(&out, "}");
    q4_mutex_unlock(&sv->mu);

    free(propose_ctx);
    free(draft_text);
    send_json_resp(fd, 200, "OK", out.data, out.len);
    buf_free(&out);
}

/* ---- Deterministic Post-Load P1–P6 Runtime Qualification Suite (`seed=7, temp=0.0, <= 90s`) ---- */

static const char *probe_status_str(coax_t_Qwen4ProbeStatus st) {
    switch (st) {
        case COAX_Qwen4ProbeStatus_pass:    return "pass";
        case COAX_Qwen4ProbeStatus_skipped: return "skipped";
        default:                            return "fail";
    }
}

static const char *probe_reason_str(coax_t_Qwen4ProbeReason r) {
    switch (r) {
        case COAX_Qwen4ProbeReason_ok:                      return "ok";
        case COAX_Qwen4ProbeReason_mmproj_not_loaded:       return "mmproj_not_loaded";
        case COAX_Qwen4ProbeReason_bad_finish_reason:       return "bad_finish_reason";
        case COAX_Qwen4ProbeReason_markup_leak:             return "markup_leak";
        case COAX_Qwen4ProbeReason_missing_expected_answer: return "missing_expected_answer";
        case COAX_Qwen4ProbeReason_empty_reasoning:         return "empty_reasoning";
        case COAX_Qwen4ProbeReason_bad_tool_call:           return "bad_tool_call";
        case COAX_Qwen4ProbeReason_bad_tool_args_json:      return "bad_tool_args_json";
        case COAX_Qwen4ProbeReason_bad_tool_arg_types:      return "bad_tool_arg_types";
        case COAX_Qwen4ProbeReason_bad_metrics:             return "bad_metrics";
        default:                                            return "unknown";
    }
}

/* Base64-encodes an in-memory 64x64 solid red (255,0,0) P6 PPM into a data URL (zero disk files). */
static char *make_in_memory_red_64x64_data_url(void) {
    static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const char *hdr = "P6\n64 64\n255\n";
    size_t hdr_len = strlen(hdr);
    size_t pix_len = 64u * 64u * 3u;
    size_t raw_len = hdr_len + pix_len;
    uint8_t *raw = (uint8_t *)malloc(raw_len);
    if (!raw) return NULL;
    memcpy(raw, hdr, hdr_len);
    for (size_t i = 0; i < 64u * 64u; i++) {
        raw[hdr_len + i * 3u + 0u] = 255u;
        raw[hdr_len + i * 3u + 1u] = 0u;
        raw[hdr_len + i * 3u + 2u] = 0u;
    }
    const char *pfx = "data:image/x-portable-pixmap;base64,";
    size_t pfx_len = strlen(pfx);
    size_t enc_cap = pfx_len + ((raw_len + 2u) / 3u) * 4u + 2u;
    char *out = (char *)malloc(enc_cap);
    if (!out) { free(raw); return NULL; }
    memcpy(out, pfx, pfx_len);
    size_t w = pfx_len;
    for (size_t i = 0; i < raw_len; i += 3u) {
        uint32_t v = ((uint32_t)raw[i]) << 16;
        if (i + 1u < raw_len) v |= ((uint32_t)raw[i + 1u]) << 8;
        if (i + 2u < raw_len) v |= (uint32_t)raw[i + 2u];
        out[w++] = b64[(v >> 18) & 63u];
        out[w++] = b64[(v >> 12) & 63u];
        out[w++] = (i + 1u < raw_len) ? b64[(v >> 6) & 63u] : '=';
        out[w++] = (i + 2u < raw_len) ? b64[v & 63u] : '=';
    }
    out[w] = '\0';
    free(raw);
    return out;
}

typedef struct {
    Buf    reasoning;
    Buf    content;
    char   first_tool_name[128];
    char   first_tool_args[512];
    int    n_tool_calls;
    int    hit_stop;
    int    prompt_tokens;
    int    cached_tokens;
    int    gen_tokens;
    double ttft_ms;
    double prefill_ms;
    double decode_ms;
    double total_ms;
} QualTurnOut;

static void qual_turn_free(QualTurnOut *q) {
    buf_free(&q->reasoning);
    buf_free(&q->content);
    memset(q, 0, sizeof(*q));
}

static int run_qual_turn(ServerState *sv,
                         const char *msgs_json,
                         const char *tools_json,
                         const ImageList *opt_imgs,
                         int enable_thinking,
                         int max_tok,
                         int cache_prompt,
                         QualTurnOut *out) {
    memset(out, 0, sizeof(*out));
    Qwen4ChatOptions copts = qwen4_chat_options_default();
    copts.add_generation_prompt = 1;
    copts.enable_thinking = enable_thinking;

    ImageList empty_imgs;
    memset(&empty_imgs, 0, sizeof(empty_imgs));
    const ImageList *imgs = opt_imgs ? opt_imgs : &empty_imgs;

    char err[512] = {0};
    PreparedPrompt pp;
    size_t tlen = tools_json ? strlen(tools_json) : 0;
    if (build_prepared_prompt(sv->sess, sv->chat_template_override_src, msgs_json, strlen(msgs_json),
                              tools_json, tlen, &copts, imgs, &pp, err, sizeof(err)) != 0) {
        return -1;
    }

    double t0 = now_ms();
    int cached = 0;
    if (imgs->count == 0 && cache_prompt) {
        cached = qwen4_prefix_restore(sv->sess, pp.ids, pp.n_ids);
    } else {
        qwen4_session_reset(sv->sess);
    }
    int pf_rc = 0;
    if (imgs->count > 0) {
        pf_rc = qwen4_prefill_multimodal(sv->sess, pp.ids, pp.ov_mask, pp.ov_embd, pp.mrope, pp.n_ids, 1);
    } else if (cached < pp.n_ids) {
        pf_rc = qwen4_prefill(sv->sess, pp.ids + cached, pp.n_ids - cached, 1);
    }
    double t_pf = now_ms();
    if (pf_rc != 0) {
        prepared_prompt_free(&pp);
        return -1;
    }
    if (imgs->count == 0 && cache_prompt && cached < pp.n_ids) {
        qwen4_prefix_save(sv->sess, pp.ids, pp.n_ids);
    }

    Qwen4StreamParser sp;
    qwen4_stream_parser_init(&sp, qwen4_parse_mode_for_effort(pp.effort_code), tools_json, tlen);
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sv->sess);

    Qwen4SampleParams sp_cfg;
    memset(&sp_cfg, 0, sizeof(sp_cfg));
    sp_cfg.temperature = 0.0f;
    sp_cfg.top_p = 1.0f;

    uint64_t rng = splitmix64_seed(7ULL);
    int32_t *gen_ids = (int32_t *)malloc(((size_t)max_tok + 16u) * sizeof(int32_t));
    int n_gen = 0;
    int32_t cur_tok = qwen4_sample(sv->sess, &sp_cfg, &rng);
    out->ttft_ms = now_ms() - t0;
    double t_dec0 = now_ms();

    int draft_k = sv->default_draft_k;
    int use_mtp = (draft_k > 0 && qwen4_session_mtp_ready(sv->sess));

    while (n_gen < max_tok) {
        if (qwen4_tokenizer_is_stop(tok, cur_tok)) { out->hit_stop = 1; break; }
        gen_ids[n_gen++] = cur_tok;

        Qwen4ParseDelta d = {0};
        qwen4_stream_parser_push_token(&sp, tok, cur_tok, &d, err, sizeof(err));
        if (d.reasoning_len > 0) buf_add(&out->reasoning, d.reasoning, d.reasoning_len);
        if (d.content_len > 0) buf_add(&out->content, d.content, d.content_len);
        for (size_t ci = 0; ci < d.n_calls; ci++) {
            if (out->n_tool_calls == 0) {
                snprintf(out->first_tool_name, sizeof(out->first_tool_name), "%s", d.calls[ci].name);
                snprintf(out->first_tool_args, sizeof(out->first_tool_args), "%s", d.calls[ci].arguments_json);
            }
            out->n_tool_calls++;
        }
        if (n_gen >= max_tok) break;

        if (use_mtp) {
            int32_t acc[8];
            int32_t bonus = 0;
            int na = qwen4_step_mtp(sv->sess, cur_tok, draft_k, &sp_cfg, &rng, acc, &bonus);
            if (na < 0) break;
            int stop_acc = 0;
            for (int a = 0; a < na && n_gen < max_tok; a++) {
                if (qwen4_tokenizer_is_stop(tok, acc[a])) { out->hit_stop = 1; stop_acc = 1; break; }
                gen_ids[n_gen++] = acc[a];
                Qwen4ParseDelta da = {0};
                qwen4_stream_parser_push_token(&sp, tok, acc[a], &da, err, sizeof(err));
                if (da.reasoning_len > 0) buf_add(&out->reasoning, da.reasoning, da.reasoning_len);
                if (da.content_len > 0) buf_add(&out->content, da.content, da.content_len);
                for (size_t ci = 0; ci < da.n_calls; ci++) {
                    if (out->n_tool_calls == 0) {
                        snprintf(out->first_tool_name, sizeof(out->first_tool_name), "%s", da.calls[ci].name);
                        snprintf(out->first_tool_args, sizeof(out->first_tool_args), "%s", da.calls[ci].arguments_json);
                    }
                    out->n_tool_calls++;
                }
            }
            if (stop_acc || n_gen >= max_tok) break;
            cur_tok = bonus;
        } else {
            if (qwen4_step(sv->sess, cur_tok, 1) != 0) break;
            cur_tok = qwen4_sample(sv->sess, &sp_cfg, &rng);
        }
    }

    Qwen4ParseDelta dfin = {0};
    qwen4_stream_parser_finish(&sp, &dfin, err, sizeof(err));
    if (dfin.reasoning_len > 0) buf_add(&out->reasoning, dfin.reasoning, dfin.reasoning_len);
    if (dfin.content_len > 0) buf_add(&out->content, dfin.content, dfin.content_len);
    for (size_t ci = 0; ci < dfin.n_calls; ci++) {
        if (out->n_tool_calls == 0) {
            snprintf(out->first_tool_name, sizeof(out->first_tool_name), "%s", dfin.calls[ci].name);
            snprintf(out->first_tool_args, sizeof(out->first_tool_args), "%s", dfin.calls[ci].arguments_json);
        }
        out->n_tool_calls++;
    }

    double t_end = now_ms();
    out->prompt_tokens = pp.n_ids;
    out->cached_tokens = cached;
    out->gen_tokens = n_gen;
    out->prefill_ms = t_pf - t0;
    out->decode_ms = t_end - t_dec0;
    out->total_ms = t_end - t0;

    qwen4_stream_parser_free(&sp);
    prepared_prompt_free(&pp);
    free(gen_ids);
    return 0;
}

static int run_qualification_suite(ServerState *sv, Buf *out_json) {
    const double budget_ms = 90000.0;
    q4_mutex_lock(&sv->mu);
    double suite_t0 = now_ms();

    /* P1: ready_plain */
    int think_always = (strcmp(sv->thinking_control, "always") == 0);
    int p1_max = (int)q4_qual_p1_max_tokens(think_always != 0, 64);
    QualTurnOut q1;
    int rc1 = run_qual_turn(sv, "[{\"role\":\"user\",\"content\":\"Reply with the single word READY and nothing else.\"}]",
                            NULL, NULL, think_always ? QWEN4_TRI_TRUE : QWEN4_TRI_FALSE, p1_max, 0, &q1);
    coax_string c1_s = { q1.content.data ? q1.content.data : "", (int64_t)q1.content.len };
    coax_t_Qwen4ProbeResult r1 = (rc1 == 0)
        ? q4_qual_check_p1(c1_s, (q1.hit_stop && q1.n_tool_calls == 0) != 0)
        : (coax_t_Qwen4ProbeResult){ COAX_Qwen4ProbeStatus_fail, COAX_Qwen4ProbeReason_bad_finish_reason };

    /* P2: tool_call_emit */
    static const char *k_p2_tools =
        "[{\"type\":\"function\",\"function\":{\"name\":\"read_workspace_file\","
        "\"description\":\"Read lines from a workspace file\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"path\":{\"type\":\"string\"},\"max_lines\":{\"type\":\"integer\"}},"
        "\"required\":[\"path\",\"max_lines\"]}}}]";
    QualTurnOut q2;
    int rc2 = run_qual_turn(sv,
        "[{\"role\":\"user\",\"content\":\"Please read the first 50 lines of README.md from the workspace.\"}]",
        k_p2_tools, NULL, QWEN4_TRI_TRUE, 384, 0, &q2);
    coax_string c2_s = { q2.content.data ? q2.content.data : "", (int64_t)q2.content.len };
    coax_string tn2_s = { q2.first_tool_name, (int64_t)strlen(q2.first_tool_name) };
    coax_string ta2_s = { q2.first_tool_args, (int64_t)strlen(q2.first_tool_args) };
    coax_t_Qwen4ProbeResult r2 = (rc2 == 0)
        ? q4_qual_check_p2(c2_s, (q2.hit_stop && q2.n_tool_calls > 0) != 0, q2.n_tool_calls, tn2_s, ta2_s)
        : (coax_t_Qwen4ProbeResult){ COAX_Qwen4ProbeStatus_fail, COAX_Qwen4ProbeReason_bad_finish_reason };

    /* P3: tool_roundtrip */
    static const char *k_sentinel = "PSIONIC_SENTINEL_9472";
    static const char *k_p3_msgs =
        "[{\"role\":\"user\",\"content\":\"Read README.md (max_lines 50) using read_workspace_file and report the exact sentinel token returned by the tool.\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_q3\",\"type\":\"function\","
        "\"function\":{\"name\":\"read_workspace_file\",\"arguments\":\"{\\\"path\\\":\\\"README.md\\\",\\\"max_lines\\\":50}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_q3\",\"content\":\"{\\\"status\\\":\\\"ok\\\",\\\"sentinel\\\":\\\"PSIONIC_SENTINEL_9472\\\"}\"}]";
    QualTurnOut q3;
    int rc3 = run_qual_turn(sv, k_p3_msgs, k_p2_tools, NULL, QWEN4_TRI_FALSE, 128, 0, &q3);
    coax_string c3_s = { q3.content.data ? q3.content.data : "", (int64_t)q3.content.len };
    coax_string sen_s = { k_sentinel, (int64_t)strlen(k_sentinel) };
    coax_t_Qwen4ProbeResult r3 = (rc3 == 0)
        ? q4_qual_check_p3(c3_s, (q3.hit_stop && q3.n_tool_calls == 0) != 0, sen_s)
        : (coax_t_Qwen4ProbeResult){ COAX_Qwen4ProbeStatus_fail, COAX_Qwen4ProbeReason_bad_finish_reason };

    /* P4: thinking_hygiene */
    QualTurnOut q4;
    int rc4 = run_qual_turn(sv,
        "[{\"role\":\"user\",\"content\":\"Compute 17 + 25 and write 17 + 25 = 42 in your final response.\"}]",
        NULL, NULL, QWEN4_TRI_TRUE, 512, 0, &q4);
    coax_string re4_s = { q4.reasoning.data ? q4.reasoning.data : "", (int64_t)q4.reasoning.len };
    coax_string co4_s = { q4.content.data ? q4.content.data : "", (int64_t)q4.content.len };
    coax_t_Qwen4ProbeResult r4 = (rc4 == 0)
        ? q4_qual_check_p4(re4_s, co4_s, (q4.hit_stop && q4.n_tool_calls == 0) != 0)
        : (coax_t_Qwen4ProbeResult){ COAX_Qwen4ProbeStatus_fail, COAX_Qwen4ProbeReason_bad_finish_reason };

    /* P5: vision_mmproj (in-memory 64x64 solid red PPM when --mmproj is active; skipped otherwise) */
    int vis_ready = qwen4_session_vision_ready(sv->sess);
    QualTurnOut q5;
    memset(&q5, 0, sizeof(q5));
    coax_t_Qwen4ProbeResult r5;
    if (!vis_ready) {
        r5 = q4_qual_check_p5(0, (coax_string){ "", 0 }, 0);
    } else {
        ImageList vimgs;
        memset(&vimgs, 0, sizeof(vimgs));
        vimgs.urls[0] = make_in_memory_red_64x64_data_url();
        vimgs.count = vimgs.urls[0] ? 1 : 0;
        int rc5 = (vimgs.count == 1)
            ? run_qual_turn(sv,
                  "[{\"role\":\"user\",\"content\":\"<<__PSIONIC_QWEN4_IMG_0__>>What solid color is this square image? Answer with the color name.\"}]",
                  NULL, &vimgs, QWEN4_TRI_TRUE, 256, 0, &q5)
            : -1;
        image_list_free(&vimgs);
        coax_string co5_s = { q5.content.data ? q5.content.data : "", (int64_t)q5.content.len };
        r5 = (rc5 == 0)
            ? q4_qual_check_p5(1, co5_s, (q5.hit_stop && q5.n_tool_calls == 0) != 0)
            : (coax_t_Qwen4ProbeResult){ COAX_Qwen4ProbeStatus_fail, COAX_Qwen4ProbeReason_bad_finish_reason };
    }

    /* P6: throughput_receipt (cold prefill + decode vs warm prefix-cached TTFT) */
    static const char *k_p6_msgs =
        "[{\"role\":\"system\",\"content\":\"You are a concise systems engineering assistant specializing in GPU memory hierarchies, cache-coherent interconnects, and deterministic numerical verification.\"},"
        "{\"role\":\"user\",\"content\":\"List four brief bullet points explaining why roof-line memory bandwidth governs autoregressive token decode latency.\"}]";
    QualTurnOut q6_cold, q6_warm;
    int rc6a = run_qual_turn(sv, k_p6_msgs, NULL, NULL, QWEN4_TRI_FALSE, 48, 1, &q6_cold);
    int rc6b = run_qual_turn(sv, k_p6_msgs, NULL, NULL, QWEN4_TRI_FALSE, 8, 1, &q6_warm);

    double cold_ttft_ms = (rc6a == 0) ? q6_cold.ttft_ms : 0.0;
    double warm_ttft_ms = (rc6b == 0) ? q6_warm.ttft_ms : 0.0;
    double prefill_tok_s = (rc6a == 0 && q6_cold.prefill_ms > 0.1)
        ? ((double)q6_cold.prompt_tokens * 1000.0 / q6_cold.prefill_ms) : 0.0;
    int dec_steps = (q6_cold.gen_tokens > 1) ? (q6_cold.gen_tokens - 1) : q6_cold.gen_tokens;
    double decode_tok_s = (rc6a == 0 && q6_cold.decode_ms > 0.1 && dec_steps > 0)
        ? ((double)dec_steps * 1000.0 / q6_cold.decode_ms) : 0.0;

    const Qwen4EngineBudget *bg = qwen4_session_budget(sv->sess);
    int64_t alloc_mb = qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL);
    int64_t ple_mb = bg ? bg->ple_mmap_mb : 0;
    coax_t_Qwen4ProbeResult r6 = q4_qual_check_p6(cold_ttft_ms, warm_ttft_ms, prefill_tok_s, decode_tok_s, alloc_mb, ple_mb);

    double suite_elapsed_ms = now_ms() - suite_t0;
    int suite_ok = q4_qual_suite_gate(r1.status, r2.status, r3.status, r4.status, r5.status, r6.status,
                                      suite_elapsed_ms, budget_ms) ? 1 : 0;

    coax_t_Qwen4MemEstimate est = compute_session_mem_estimate(sv->sess);
    double mem_delta_pct = (alloc_mb > 0)
        ? (fabs((double)est.device_inf_mb - (double)alloc_mb) * 100.0 / (double)alloc_mb) : 0.0;

    buf_addf(out_json, "{\"ok\":%s,\"backend\":", suite_ok ? "true" : "false");
    buf_add_json_str(out_json, qwen4_backend_name(sv->sess), strlen(qwen4_backend_name(sv->sess)));
    buf_adds(out_json, ",\"model_id\":");
    buf_add_json_str(out_json, sv->model_id, strlen(sv->model_id));
    buf_addf(out_json, ",\"seed\":7,\"temperature\":0.0,\"elapsed_ms\":%.2f,\"budget_ms\":%.1f",
             suite_elapsed_ms, budget_ms);
    buf_addf(out_json, ",\"memory_estimate\":{\"device_inf_mb\":%" PRId64 ",\"host_inf_mb\":%" PRId64
                       ",\"allocated_mb\":%" PRId64 ",\"ple_mmap_mb\":%" PRId64 ",\"delta_pct\":%.2f}",
             est.device_inf_mb, est.host_inf_mb, alloc_mb, ple_mb, mem_delta_pct);
    buf_adds(out_json, ",\"probes\":{");

    buf_addf(out_json, "\"P1_ready_plain\":{\"status\":\"%s\",\"reason\":\"%s\",\"elapsed_ms\":%.2f,\"content\":",
             probe_status_str(r1.status), probe_reason_str(r1.reason), q1.total_ms);
    buf_add_json_str(out_json, q1.content.data ? q1.content.data : "", q1.content.len);
    buf_adds(out_json, "},");

    buf_addf(out_json, "\"P2_tool_call_emit\":{\"status\":\"%s\",\"reason\":\"%s\",\"elapsed_ms\":%.2f,\"tool_name\":",
             probe_status_str(r2.status), probe_reason_str(r2.reason), q2.total_ms);
    buf_add_json_str(out_json, q2.first_tool_name, strlen(q2.first_tool_name));
    buf_adds(out_json, ",\"arguments\":");
    buf_add_json_str(out_json, q2.first_tool_args, strlen(q2.first_tool_args));
    buf_adds(out_json, "},");

    buf_addf(out_json, "\"P3_tool_roundtrip\":{\"status\":\"%s\",\"reason\":\"%s\",\"elapsed_ms\":%.2f,\"content\":",
             probe_status_str(r3.status), probe_reason_str(r3.reason), q3.total_ms);
    buf_add_json_str(out_json, q3.content.data ? q3.content.data : "", q3.content.len);
    buf_adds(out_json, "},");

    buf_addf(out_json, "\"P4_thinking_hygiene\":{\"status\":\"%s\",\"reason\":\"%s\",\"elapsed_ms\":%.2f,\"reasoning_bytes\":%zu,\"content\":",
             probe_status_str(r4.status), probe_reason_str(r4.reason), q4.total_ms, q4.reasoning.len);
    buf_add_json_str(out_json, q4.content.data ? q4.content.data : "", q4.content.len);
    buf_adds(out_json, "},");

    buf_addf(out_json, "\"P5_vision_mmproj\":{\"status\":\"%s\",\"reason\":\"%s\",\"elapsed_ms\":%.2f,\"content\":",
             probe_status_str(r5.status), probe_reason_str(r5.reason), q5.total_ms);
    buf_add_json_str(out_json, q5.content.data ? q5.content.data : "", q5.content.len);
    buf_adds(out_json, "},");

    buf_addf(out_json, "\"P6_throughput_receipt\":{\"status\":\"%s\",\"reason\":\"%s\",\"cold_ttft_ms\":%.2f,\"warm_ttft_ms\":%.2f,"
                       "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"allocated_mb\":%" PRId64 ",\"ple_mmap_mb\":%" PRId64 "}",
             probe_status_str(r6.status), probe_reason_str(r6.reason),
             cold_ttft_ms, warm_ttft_ms, prefill_tok_s, decode_tok_s, alloc_mb, ple_mb);

    buf_adds(out_json, "}}\n");

    qual_turn_free(&q1);
    qual_turn_free(&q2);
    qual_turn_free(&q3);
    qual_turn_free(&q4);
    qual_turn_free(&q5);
    qual_turn_free(&q6_cold);
    qual_turn_free(&q6_warm);
    q4_mutex_unlock(&sv->mu);
    return suite_ok ? 0 : 1;
}

static void handle_qualify(ServerState *sv, int fd) {
    Buf out = {0};
    int rc = run_qualification_suite(sv, &out);
    send_json_resp(fd, rc == 0 ? 200 : 500, rc == 0 ? "OK" : "Qualification Failed",
                   out.data ? out.data : "{}", out.len);
    buf_free(&out);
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
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/props") == 0) {
        handle_props(sv, fd);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        handle_models(sv, fd);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/lora") == 0) {
        handle_lora(sv, fd, req.data + hdr_end, clen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/qualify") == 0) {
        handle_qualify(sv, fd);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
        handle_inference(sv, fd, req.data + hdr_end, clen, 0);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/responses") == 0) {
        handle_inference(sv, fd, req.data + hdr_end, clen, 1);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/prefix-prewarm") == 0 || strcmp(path, "/v1/prefix/prewarm") == 0)) {
        handle_prefix_prewarm(sv, fd, req.data + hdr_end, clen);
    } else if ((strcmp(method, "POST") == 0 || strcmp(method, "GET") == 0) &&
               strcmp(path, "/v1/workspace-context") == 0) {
        handle_workspace_context(sv, fd, method, req.data + hdr_end, clen);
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
    const char *lora_path = NULL;
    const char *chat_tpl_path = NULL;
    const char *qualify_json_path = NULL;
    const char *inspect_gguf_path = NULL;
    const char *model_id = "qwen4-35b-a3b";
    const char *host = "127.0.0.1";
    int port = 8091;
    int max_ctx = 0;
    int draft_k = 2;
    int disable_qsa = 0;
    int probe_hw = 0;
    int auto_prefix_cache = 0;
    const char *prefix_cache_dir = NULL;
    const char *prefix_snapshot_save = NULL;
    const char *prefix_snapshot_load = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernel_path = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp_path = argv[++i];
        else if (strcmp(argv[i], "--no-mtp") == 0) { mtp_path = NULL; draft_k = 0; }
        else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) mmproj_path = argv[++i];
        else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) lora_path = argv[++i];
        else if (strcmp(argv[i], "--chat-template-file") == 0 && i + 1 < argc) chat_tpl_path = argv[++i];
        else if (strcmp(argv[i], "--qualify-json") == 0 && i + 1 < argc) qualify_json_path = argv[++i];
        else if (strcmp(argv[i], "--inspect-gguf") == 0 && i + 1 < argc) inspect_gguf_path = argv[++i];
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) model_id = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx-size") == 0 && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--draft-k") == 0 && i + 1 < argc) draft_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-qsa") == 0) disable_qsa = 1;
        else if (strcmp(argv[i], "--probe-hw") == 0) probe_hw = 1;
        else if (strcmp(argv[i], "--prefix-cache-dir") == 0 && i + 1 < argc) prefix_cache_dir = argv[++i];
        else if (strcmp(argv[i], "--auto-prefix-cache") == 0) auto_prefix_cache = 1;
        else if (strcmp(argv[i], "--prefix-snapshot-save") == 0 && i + 1 < argc) prefix_snapshot_save = argv[++i];
        else if (strcmp(argv[i], "--prefix-snapshot-load") == 0 && i + 1 < argc) prefix_snapshot_load = argv[++i];
        else {
            fprintf(stderr, "Usage: %s --model <path.gguf> [--kernels <qwen4-kernels.{metal,ptxb,cu}>] [--mtp <mtp.gguf>] "
                            "[--mmproj <mmproj.gguf>] [--lora <adapter.{gguf,safetensors}>] [--chat-template-file <path.jinja>] "
                            "[--qualify-json <out.json>] [--inspect-gguf <path.gguf>] [--host 127.0.0.1] [--port 8091] "
                            "[--ctx-size N] [--draft-k 2] [--no-mtp] [--no-qsa] [--prefix-cache-dir <dir>] [--auto-prefix-cache] "
                            "[--prefix-snapshot-save <path>] [--prefix-snapshot-load <path>] [--probe-hw]\n", argv[0]);
            return 2;
        }
    }

    if (inspect_gguf_path) {
        Qwen4GgufInspect gi;
        int irc = qwen4_gguf_inspect_file(inspect_gguf_path, &gi);
        Buf ib = {0};
        if (irc == 0 && gi.ok) {
            buf_adds(&ib, "{\"ok\":true,\"path\":");
            buf_add_json_str(&ib, gi.path, strlen(gi.path));
            buf_addf(&ib, ",\"size_bytes\":%" PRId64 ",\"gguf_version\":%d,\"kind\":", gi.size_bytes, gi.gguf_version);
            buf_add_json_str(&ib, gi.kind, strlen(gi.kind));
            buf_adds(&ib, ",\"architecture\":");
            buf_add_json_str(&ib, gi.architecture, strlen(gi.architecture));
            buf_adds(&ib, ",\"quantization\":");
            buf_add_json_str(&ib, gi.quantization, strlen(gi.quantization));
            buf_addf(&ib, ",\"block_count\":%" PRId64 ",\"embedding_length\":%" PRId64
                          ",\"head_count\":%" PRId64 ",\"head_count_kv\":%" PRId64
                          ",\"key_length\":%" PRId64 ",\"value_length\":%" PRId64
                          ",\"sliding_window\":%" PRId64 ",\"attention_layer_count\":%" PRId64
                          ",\"recurrent_layer_count\":%" PRId64 ",\"ssm_state_bytes_per_seq\":%" PRId64
                          ",\"ple_enabled\":%s,\"gpu_resident_bytes\":%" PRId64
                          ",\"ple_mmap_bytes\":%" PRId64 ",\"n_layer_nextn\":%" PRId64
                          ",\"context_length\":%" PRId64 ",\"split_no\":%d,\"split_count\":%d"
                          ",\"template\":{\"present\":%s,\"sha256\":",
                     gi.block_count, gi.embedding_length, gi.head_count, gi.head_count_kv,
                     gi.key_length, gi.value_length, gi.sliding_window,
                     gi.attention_layer_count, gi.recurrent_layer_count, gi.ssm_state_bytes_per_seq,
                     gi.ple_enabled ? "true" : "false", gi.gpu_resident_bytes, gi.ple_mmap_bytes,
                     gi.n_layer_nextn, gi.context_length, gi.split_no, gi.split_count,
                     gi.template_present ? "true" : "false");
            if (gi.template_present && gi.template_sha256[0]) {
                buf_add_json_str(&ib, gi.template_sha256, strlen(gi.template_sha256));
            } else {
                buf_adds(&ib, "null");
            }
            buf_addf(&ib, ",\"supports_tools\":%s,\"thinking_mode\":",
                     gi.template_supports_tools ? "true" : "false");
            buf_add_json_str(&ib, gi.template_thinking_mode, strlen(gi.template_thinking_mode));
            buf_adds(&ib, "},\"error\":null}\n");
            fwrite(ib.data, 1, ib.len, stdout);
            buf_free(&ib);
            return 0;
        } else {
            buf_adds(&ib, "{\"ok\":false,\"path\":");
            buf_add_json_str(&ib, gi.path, strlen(gi.path));
            buf_addf(&ib, ",\"size_bytes\":%" PRId64 ",\"error\":", gi.size_bytes);
            const char *em = gi.error[0] ? gi.error : "GGUF inspection failed";
            buf_add_json_str(&ib, em, strlen(em));
            buf_adds(&ib, "}\n");
            fwrite(ib.data, 1, ib.len, stdout);
            buf_free(&ib);
            return 1;
        }
    }

    if (probe_hw) {
        Qwen4HwProbe hp;
        qwen4_probe_hw(&hp);
        Buf pb = {0};
        buf_addf(&pb, "{\"schema_version\":%d,\"ok\":%s,\"backend\":\"%s\",\"platform\":",
                 hp.schema_version > 0 ? hp.schema_version : 2,
                 hp.ok ? "true" : "false", hp.backend);
        buf_add_json_str(&pb, hp.platform, strlen(hp.platform));
        buf_adds(&pb, ",\"arch\":");
        buf_add_json_str(&pb, hp.arch, strlen(hp.arch));
        buf_adds(&pb, ",\"driver_version\":");
        buf_add_json_str(&pb, hp.driver_version, strlen(hp.driver_version));
        buf_addf(&pb, ",\"cuda_driver_floor_ok\":%s,\"device_name\":",
                 hp.cuda_driver_floor_ok ? "true" : "false");
        buf_add_json_str(&pb, hp.device_name, strlen(hp.device_name));
        buf_addf(&pb, ",\"unified_memory\":%s,\"system_ram_mb\":%" PRId64 ",\"working_set_mb\":%" PRId64
                      ",\"apple_family\":%d,\"gpu_vram_total_mb\":%" PRId64 ",\"gpu_vram_free_mb\":%" PRId64
                      ",\"sm_major\":%d,\"sm_minor\":%d,\"has_nvrtc\":%s,\"has_ptx\":%s,\"recommended_ctx\":%d,\"devices\":[",
                 hp.unified_memory ? "true" : "false", hp.system_ram_mb, hp.working_set_mb,
                 hp.apple_family, hp.gpu_vram_total_mb, hp.gpu_vram_free_mb,
                 hp.sm_major, hp.sm_minor, hp.has_nvrtc ? "true" : "false", hp.has_ptx ? "true" : "false",
                 hp.recommended_ctx);
        for (int di = 0; di < hp.n_devices; di++) {
            const Qwen4HwDevice *dv = &hp.devices[di];
            if (di > 0) buf_adds(&pb, ",");
            buf_addf(&pb, "{\"index\":%d,\"vendor\":", dv->index);
            buf_add_json_str(&pb, dv->vendor, strlen(dv->vendor));
            buf_adds(&pb, ",\"name\":");
            buf_add_json_str(&pb, dv->name, strlen(dv->name));
            buf_adds(&pb, ",\"pci_device_id\":");
            buf_add_json_str(&pb, dv->pci_device_id, strlen(dv->pci_device_id));
            buf_adds(&pb, ",\"memory_type\":");
            buf_add_json_str(&pb, dv->memory_type, strlen(dv->memory_type));
            buf_addf(&pb, ",\"vram_total_mb\":%" PRId64 ",\"vram_free_mb\":%" PRId64
                          ",\"vram_used_by_others_mb\":%" PRId64 ",\"contention_warning\":%s"
                          ",\"sm_major\":%d,\"sm_minor\":%d,\"apple_family\":%d"
                          ",\"integrated_igpu\":%s,\"interconnect\":",
                     dv->vram_total_mb, dv->vram_free_mb, dv->vram_used_by_others_mb,
                     dv->contention_warning ? "true" : "false",
                     dv->sm_major, dv->sm_minor, dv->apple_family,
                     dv->integrated_igpu ? "true" : "false");
            buf_add_json_str(&pb, dv->interconnect, strlen(dv->interconnect));
            buf_addf(&pb, ",\"interconnect_rank\":%d,\"supported_by_engine\":%s,\"diagnostic_code\":",
                     dv->interconnect_rank, dv->supported_by_engine ? "true" : "false");
            buf_add_json_str(&pb, dv->diagnostic_code, strlen(dv->diagnostic_code));
            buf_adds(&pb, "}");
        }
        buf_adds(&pb, "],\"error\":");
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

    char *tpl_override_buf = NULL;
    size_t tpl_override_len = 0;
    if (chat_tpl_path) {
        FILE *tf = fopen(chat_tpl_path, "rb");
        if (!tf) {
            fprintf(stderr, "psionic-qwen4-serve: cannot open --chat-template-file '%s': %s\n",
                    chat_tpl_path, strerror(errno));
            return 1;
        }
        if (fseek(tf, 0, SEEK_END) != 0) { fclose(tf); return 1; }
        long tsz = ftell(tf);
        if (tsz <= 0 || tsz > (16L << 20) || fseek(tf, 0, SEEK_SET) != 0) {
            fclose(tf);
            fprintf(stderr, "psionic-qwen4-serve: invalid or empty --chat-template-file '%s'\n", chat_tpl_path);
            return 1;
        }
        tpl_override_buf = (char *)malloc((size_t)tsz + 1u);
        if (!tpl_override_buf || fread(tpl_override_buf, 1, (size_t)tsz, tf) != (size_t)tsz) {
            fclose(tf);
            free(tpl_override_buf);
            fprintf(stderr, "psionic-qwen4-serve: failed reading --chat-template-file '%s'\n", chat_tpl_path);
            return 1;
        }
        fclose(tf);
        tpl_override_buf[tsz] = '\0';
        tpl_override_len = (size_t)tsz;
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
    sv.prefix_snapshot_save = prefix_snapshot_save;
    sv.prefix_snapshot_load = prefix_snapshot_load;
    (void)qwen4_ws_drafter_init(&sv.ws_drafter);

    if (prefix_cache_dir && prefix_cache_dir[0]) {
        snprintf(sv.prefix_cache_dir, sizeof(sv.prefix_cache_dir), "%s", prefix_cache_dir);
    } else if (auto_prefix_cache || getenv("PSIONIC_PREFIX_CACHE_DIR")) {
        const char *env_dir = getenv("PSIONIC_PREFIX_CACHE_DIR");
        if (env_dir && env_dir[0]) {
            snprintf(sv.prefix_cache_dir, sizeof(sv.prefix_cache_dir), "%s", env_dir);
        } else {
            const char *home = getenv("HOME");
#ifdef _WIN32
            if (!home || !home[0]) home = getenv("USERPROFILE");
#endif
            if (home && home[0]) {
                snprintf(sv.prefix_cache_dir, sizeof(sv.prefix_cache_dir), "%s/.openagents/cache/psionic", home);
            }
        }
    }

#ifdef _WIN32
    if (!getenv("PSIONIC_QWEN4_STATUS")) _putenv_s("PSIONIC_QWEN4_STATUS", "1");
#else
    setenv("PSIONIC_QWEN4_STATUS", "1", 0);
#endif

    char err[512] = {0};
    if (qwen4_session_open(&opts, &sv.sess, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-qwen4-serve: failed to open session: %s\n", err);
        qwen4_ws_drafter_free(&sv.ws_drafter);
        free(tpl_override_buf);
        q4_mutex_destroy(&sv.mu);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    qwen4_session_set_ws_drafter(sv.sess, &sv.ws_drafter);

    if (sv.prefix_snapshot_load && sv.prefix_snapshot_load[0]) {
        int loaded_toks = 0;
        double tl0 = now_ms();
        if (load_prefix_snapshot_mmap(&sv, sv.prefix_snapshot_load, &loaded_toks) == 0) {
            fprintf(stderr, "[psionic-qwen4-serve] loaded prefix snapshot %s (%d tokens, %.1f ms)\n",
                    sv.prefix_snapshot_load, loaded_toks, now_ms() - tl0);
        }
    } else if (sv.prefix_cache_dir[0]) {
        char latest[640];
        snprintf(latest, sizeof(latest), "%s/prefix-latest.q4p", sv.prefix_cache_dir);
        int loaded_toks = 0;
        double tl0 = now_ms();
        if (load_prefix_snapshot_mmap(&sv, latest, &loaded_toks) == 0) {
            fprintf(stderr, "[psionic-qwen4-serve] auto-warmed prefix snapshot %s (%d tokens, %.1f ms)\n",
                    latest, loaded_toks, now_ms() - tl0);
        }
    }

    if (lora_path) {
        if (qwen4_session_load_lora(sv.sess, lora_path, NULL, 1.0f, err, sizeof(err)) != 0) {
            fprintf(stderr, "psionic-qwen4-serve: failed to load --lora '%s': %s\n", lora_path, err);
            qwen4_session_close(sv.sess);
            qwen4_ws_drafter_free(&sv.ws_drafter);
            free(tpl_override_buf);
            q4_mutex_destroy(&sv.mu);
#ifdef _WIN32
            WSACleanup();
#endif
            return 1;
        }
    }

    /* Populate /props digests & active template metadata via #authority gi_analyze_template. */
    const Qwen4GGUF *gg = qwen4_session_gguf(sv.sess);
    if (gg && gg->n_shards > 0 && gg->shards[0].map && gg->shards[0].data_offset > 0 &&
        gg->shards[0].data_offset <= gg->shards[0].file_size) {
        sha256_hex_bytes(gg->shards[0].map, (size_t)gg->shards[0].data_offset, sv.weights_sha256);
    } else {
        sha256_hex_bytes(model_path, strlen(model_path), sv.weights_sha256);
    }

    sv.chat_template_override = chat_tpl_path;
    sv.chat_template_override_src = tpl_override_buf;
    sv.chat_template_override_len = tpl_override_len;
    const char *active_tpl = tpl_override_buf ? tpl_override_buf : (gg ? gg->hp.chat_template : NULL);
    size_t active_tpl_len = tpl_override_buf ? tpl_override_len : (gg ? (size_t)gg->hp.chat_template_len : 0u);
    int has_tpl = (active_tpl != NULL && active_tpl_len > 0u);
    uint8_t thex[64];
    memset(thex, 0, sizeof(thex));
    coax_string tcs = { has_tpl ? active_tpl : "", has_tpl ? (int64_t)active_tpl_len : 0 };
    coax_v_u8 thv = { thex, 64 };
    coax_t_GgufTemplateInfo tinfo = gi_analyze_template(has_tpl != 0, tcs, thv);
    if (tinfo.present) {
        memcpy(sv.template_sha256, thex, 64);
        sv.template_sha256[64] = '\0';
    }
    sv.supports_tools = tinfo.supports_tools ? 1 : 0;
    switch (tinfo.thinking_mode) {
        case COAX_GgufThinkingMode_enable_thinking:
            snprintf(sv.thinking_control, sizeof(sv.thinking_control), "enable_thinking"); break;
        case COAX_GgufThinkingMode_reasoning_effort:
            snprintf(sv.thinking_control, sizeof(sv.thinking_control), "reasoning_effort"); break;
        case COAX_GgufThinkingMode_always:
            snprintf(sv.thinking_control, sizeof(sv.thinking_control), "always"); break;
        default:
            snprintf(sv.thinking_control, sizeof(sv.thinking_control), "none"); break;
    }

    if (qualify_json_path) {
        Buf qjson = {0};
        int qrc = run_qualification_suite(&sv, &qjson);
        FILE *qf = fopen(qualify_json_path, "wb");
        if (!qf) {
            fprintf(stderr, "psionic-qwen4-serve: failed to write --qualify-json '%s': %s\n",
                    qualify_json_path, strerror(errno));
            qrc = 1;
        } else {
            if (qjson.data && qjson.len > 0) fwrite(qjson.data, 1, qjson.len, qf);
            fclose(qf);
        }
        if (qjson.data && qjson.len > 0) fwrite(qjson.data, 1, qjson.len, stdout);
        buf_free(&qjson);
        free(sv.baseline_logits);
        free(sv.chat_template_override_src);
        qwen4_session_close(sv.sess);
        qwen4_ws_drafter_free(&sv.ws_drafter);
        q4_mutex_destroy(&sv.mu);
#ifdef _WIN32
        WSACleanup();
#endif
        return qrc;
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
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(lfd, &rfds);
        struct timeval tv_acc = { 0, 200000 };
        int src = select(lfd + 1, &rfds, NULL, NULL, &tv_acc);
        if (src <= 0) {
            if (src < 0 && !q4_sock_eintr()) break;
            continue;
        }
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
    free(sv.baseline_logits);
    free(sv.chat_template_override_src);
    qwen4_session_close(sv.sess);
    qwen4_ws_drafter_free(&sv.ws_drafter);
    q4_mutex_destroy(&sv.mu);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}
