/* Native OpenAI-compatible HTTP/SSE server for Psionic Qwen4 (/v1/chat/completions & /v1/responses).
   Links qwen4-metal.c (macOS) or qwen4-cuda.c (Linux/Windows), qwen4-gguf.c, qwen4-tokenizer.c,
   qwen4-vision.c, and #authority prefix-lru.coax + chat-encode.coax + tool-parse.coax + qsa.coax + mtp.coax + vision.coax. */
#ifndef _WIN32
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "qwen4-engine.h"
#include "qwen4-coax-bundle.h"
#include "psionic-roofline-cache.h"
#include "psionic-serve-security.h"
#include "psionic-tensor-manifest.h"
#include "psionic-prefix-pool.h"
#include "psionic-sgmv-lora.h"
#include "psionic-http-serve.h"
#include "psionic-exec-call.h"
#ifdef PSIONIC_HAS_DFLASH2
#include "psionic-dflash2.h"
#endif
#ifndef PSIONIC_EXEC_CALL_LINKED
#include "psionic-exec-call.c"
#endif
#ifdef QWEN4_HAS_BATCH_SCHEDULER
#include "batch-scheduler.h"
#include "batch-coax.h"
#endif

#ifdef __APPLE__
#include "metal-host.h"
#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak)) PmStatus pm_recover_queue(void) { return PM_OK; }
__attribute__((weak)) int pm_is_queue_poisoned(void) { return 0; }
#endif
#endif

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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
#include <io.h>
#ifdef _MSC_VER
#include <BaseTsd.h>
typedef SSIZE_T ssize_t;
#define strncasecmp _strnicmp
#define strcasecmp _stricmp
#else
#include <strings.h>
#endif
typedef CRITICAL_SECTION Q4Mutex;
static void q4_mutex_init(Q4Mutex *m)    { InitializeCriticalSection(m); }
static void q4_mutex_destroy(Q4Mutex *m) { DeleteCriticalSection(m); }
static void q4_mutex_lock(Q4Mutex *m)    { EnterCriticalSection(m); }
static int  q4_mutex_trylock(Q4Mutex *m) { return TryEnterCriticalSection(m) != 0; }
static void q4_mutex_unlock(Q4Mutex *m)  { LeaveCriticalSection(m); }
static int  q4_sock_close(int fd)        { return closesocket((SOCKET)(uintptr_t)fd); }
static int  q4_sock_eintr(void)          { return WSAGetLastError() == WSAEINTR; }
static void q4_sleep_ms(int ms)          { Sleep((DWORD)(ms > 0 ? ms : 1)); }
static int  q4_mkdir_p(const char *path) {
    if (!path || !path[0]) return -1;
    char tmp[1024];
    size_t n = strlen(path);
    if (n >= sizeof(tmp)) return -1;
    memcpy(tmp, path, n + 1u);
    for (size_t i = 1; i < n; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            char saved = tmp[i];
            tmp[i] = '\0';
            (void)_mkdir(tmp);
            tmp[i] = saved;
        }
    }
    return (_mkdir(tmp) == 0 || errno == EEXIST) ? 0 : -1;
}
#define Q4_SOCK(fd) ((SOCKET)(uintptr_t)(fd))
typedef volatile LONG Q4AtomicInt;
typedef volatile LONGLONG Q4AtomicI64;
static int     q4_atomic_load_int(const Q4AtomicInt *p)       { return (int)InterlockedCompareExchange((LONG *)p, 0, 0); }
static void    q4_atomic_store_int(Q4AtomicInt *p, int v)     { InterlockedExchange((LONG *)p, (LONG)v); }
static int     q4_atomic_add_int(Q4AtomicInt *p, int d)       { return (int)InterlockedExchangeAdd((LONG *)p, (LONG)d) + d; }
static int64_t q4_atomic_load_i64(const Q4AtomicI64 *p)       { return (int64_t)InterlockedCompareExchange64((LONGLONG *)p, 0, 0); }
static void    q4_atomic_store_i64(Q4AtomicI64 *p, int64_t v) { InterlockedExchange64((LONGLONG *)p, (LONGLONG)v); }
static int64_t q4_atomic_add_i64(Q4AtomicI64 *p, int64_t d)   { return (int64_t)InterlockedExchangeAdd64((LONGLONG *)p, (LONGLONG)d) + d; }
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
static int64_t wall_epoch_ms(void) {
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER u;
    u.LowPart = ft.dwLowDateTime;
    u.HighPart = ft.dwHighDateTime;
    return (int64_t)((u.QuadPart - 116444736000000000ULL) / 10000ULL);
}
#else
#include <arpa/inet.h>
#include <dirent.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>

#define Q4_SERVE_MAX_COAX_STACK_BOUND_BYTES (131072u)
#define Q4_SERVE_MAX_C_REQ_STACK_BYTES      (131072u)
#define Q4_SERVE_WORKER_STACK_BYTES         (8u * 1024u * 1024u)
#define Q4_SERVE_AUX_STACK_BYTES            (2u * 1024u * 1024u)
_Static_assert(Q4_SERVE_WORKER_STACK_BYTES >=
               2u * (Q4_SERVE_MAX_COAX_STACK_BOUND_BYTES + Q4_SERVE_MAX_C_REQ_STACK_BYTES),
               "qwen4-serve worker pthread stack must be >= 2x worst-case #stack_bound + C request frame");
_Static_assert(Q4_SERVE_AUX_STACK_BYTES >=
               2u * (Q4_SERVE_MAX_COAX_STACK_BOUND_BYTES + Q4_SERVE_MAX_C_REQ_STACK_BYTES),
               "qwen4-serve auxiliary pthread stack must be >= 2x worst-case #stack_bound + C request frame");

static int q4_pthread_create_bounded(pthread_t *th, int detached, size_t stack_bytes,
                                     void *(*fn)(void *), void *arg) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return -1;
    if (detached) {
        (void)pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    }
#ifdef PTHREAD_STACK_MIN
    if (stack_bytes < (size_t)PTHREAD_STACK_MIN) stack_bytes = (size_t)PTHREAD_STACK_MIN;
#endif
    if (pthread_attr_setstacksize(&attr, stack_bytes) != 0) {
        pthread_attr_destroy(&attr);
        return -1;
    }
    int rc = pthread_create(th, &attr, fn, arg);
    pthread_attr_destroy(&attr);
    return rc;
}
typedef pthread_mutex_t Q4Mutex;
static void q4_mutex_init(Q4Mutex *m)    { pthread_mutex_init(m, NULL); }
static void q4_mutex_destroy(Q4Mutex *m) { pthread_mutex_destroy(m); }
static void q4_mutex_lock(Q4Mutex *m)    { pthread_mutex_lock(m); }
static int  q4_mutex_trylock(Q4Mutex *m) { return pthread_mutex_trylock(m) == 0; }
static void q4_mutex_unlock(Q4Mutex *m)  { pthread_mutex_unlock(m); }
static int  q4_sock_close(int fd)        { return close(fd); }
static int  q4_sock_eintr(void)          { return errno == EINTR; }
static void q4_sleep_ms(int ms) {
    struct timespec ts;
    ts.tv_sec = (ms > 0) ? (ms / 1000) : 0;
    ts.tv_nsec = (long)((ms > 0 ? (ms % 1000) : 1) * 1000000L);
    nanosleep(&ts, NULL);
}
static int q4_mkdir_p(const char *path) {
    if (!path || !path[0]) return -1;
    char tmp[1024];
    size_t n = strlen(path);
    if (n >= sizeof(tmp)) return -1;
    memcpy(tmp, path, n + 1u);
    for (size_t i = 1; i < n; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            tmp[i] = '/';
        }
    }
    return (mkdir(tmp, 0755) == 0 || errno == EEXIST) ? 0 : -1;
}
#define Q4_SOCK(fd) (fd)
typedef _Atomic int Q4AtomicInt;
typedef _Atomic int64_t Q4AtomicI64;
static int     q4_atomic_load_int(const Q4AtomicInt *p)       { return atomic_load_explicit((Q4AtomicInt *)p, memory_order_acquire); }
static void    q4_atomic_store_int(Q4AtomicInt *p, int v)     { atomic_store_explicit(p, v, memory_order_release); }
static int     q4_atomic_add_int(Q4AtomicInt *p, int d)       { return atomic_fetch_add_explicit(p, d, memory_order_acq_rel) + d; }
static int64_t q4_atomic_load_i64(const Q4AtomicI64 *p)       { return atomic_load_explicit((Q4AtomicI64 *)p, memory_order_relaxed); }
static void    q4_atomic_store_i64(Q4AtomicI64 *p, int64_t v) { atomic_store_explicit(p, v, memory_order_relaxed); }
static int64_t q4_atomic_add_i64(Q4AtomicI64 *p, int64_t d)   { return atomic_fetch_add_explicit(p, d, memory_order_acq_rel) + d; }
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
static int64_t wall_epoch_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000L);
}
#endif

/* Non-blocking socket peer-disconnect probe (< 1 us): returns 1 if peer closed/reset, 0 if still open. */
static int q4_sock_disconnected(int fd) {
    if (psionic_abort_tls_should_abort()) return 1;
    if (fd < 0) return 1;
#ifdef _WIN32
    WSAPOLLFD pfd;
    pfd.fd = (SOCKET)(uintptr_t)fd;
    pfd.events = POLLRDNORM;
    pfd.revents = 0;
    int pr = WSAPoll(&pfd, 1, 0);
    if (pr <= 0) return 0;
    if (pfd.revents & (POLLERR | POLLNVAL)) return 1;
    if (pfd.revents & (POLLHUP | POLLRDNORM)) {
        char b = 0;
        u_long nb = 1;
        ioctlsocket(pfd.fd, FIONBIO, &nb);
        int r = recv(pfd.fd, &b, 1, MSG_PEEK);
        int werr = (r < 0) ? WSAGetLastError() : 0;
        nb = 0;
        ioctlsocket(pfd.fd, FIONBIO, &nb);
        if (r == 0) return 1;
        if (r < 0 && werr != WSAEWOULDBLOCK && werr != WSAEINTR) return 1;
        if (r < 0 && (pfd.revents & POLLHUP)) return 1;
    }
    return 0;
#else
    struct pollfd pfd;
    pfd.fd = fd;
#ifdef POLLRDHUP
    pfd.events = POLLIN | POLLHUP | POLLERR | POLLRDHUP;
#else
    pfd.events = POLLIN | POLLHUP | POLLERR;
#endif
    pfd.revents = 0;
    int pr = poll(&pfd, 1, 0);
    if (pr <= 0) return 0;
    if (pfd.revents & (POLLERR | POLLNVAL)) return 1;
#ifdef POLLRDHUP
    if (pfd.revents & POLLRDHUP) return 1;
#endif
    if (pfd.revents & (POLLIN | POLLHUP)) {
        char b = 0;
        ssize_t r = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (r == 0) return 1;
        if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 1;
        if (r < 0 && (pfd.revents & POLLHUP)) return 1;
    }
    return 0;
#endif
}

/* ---- Minimal FIPS 180-4 SHA-256 for --capture-jsonl checkpoint provenance ---- */

typedef struct {
    uint32_t h[8];
    uint64_t total_bits;
    uint8_t  buf[64];
    size_t   buf_len;
} Q4Sha256;

static const uint32_t g_sha256_k[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t q4_rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void q4_sha256_block(Q4Sha256 *s, const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = q4_rotr32(w[i - 15], 7) ^ q4_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = q4_rotr32(w[i - 2], 17) ^ q4_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3];
    uint32_t e = s->h[4], f = s->h[5], g = s->h[6], h = s->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = q4_rotr32(e, 6) ^ q4_rotr32(e, 11) ^ q4_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + g_sha256_k[i] + w[i];
        uint32_t S0 = q4_rotr32(a, 2) ^ q4_rotr32(a, 13) ^ q4_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d;
    s->h[4] += e; s->h[5] += f; s->h[6] += g; s->h[7] += h;
}

static void q4_sha256_init(Q4Sha256 *s) {
    memset(s, 0, sizeof(*s));
    s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u; s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
    s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu; s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
}

static void q4_sha256_update(Q4Sha256 *s, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    s->total_bits += (uint64_t)len * 8ULL;
    while (len > 0) {
        size_t take = 64u - s->buf_len;
        if (take > len) take = len;
        memcpy(s->buf + s->buf_len, p, take);
        s->buf_len += take;
        p += take;
        len -= take;
        if (s->buf_len == 64u) {
            q4_sha256_block(s, s->buf);
            s->buf_len = 0;
        }
    }
}

static void q4_sha256_final_hex(Q4Sha256 *s, char out_hex[65]) {
    s->buf[s->buf_len++] = 0x80u;
    if (s->buf_len > 56u) {
        memset(s->buf + s->buf_len, 0, 64u - s->buf_len);
        q4_sha256_block(s, s->buf);
        s->buf_len = 0;
    }
    memset(s->buf + s->buf_len, 0, 56u - s->buf_len);
    for (int i = 0; i < 8; i++) {
        s->buf[56 + i] = (uint8_t)(s->total_bits >> (56 - i * 8));
    }
    q4_sha256_block(s, s->buf);
    for (int i = 0; i < 8; i++) {
        snprintf(out_hex + i * 8, 9, "%08x", s->h[i]);
    }
    out_hex[64] = '\0';
}

static void compute_model_sha256(const Qwen4Session *sess, const char *model_path, const char *model_id, char out_hex[65]) {
    const char *env_sha = getenv("PSIONIC_MODEL_SHA256");
    if (env_sha && strlen(env_sha) == 64) {
        memcpy(out_hex, env_sha, 65);
        return;
    }
    Q4Sha256 st;
    q4_sha256_init(&st);
    const Qwen4GGUF *g = sess ? qwen4_session_gguf(sess) : NULL;
    if (g && g->n_shards > 0 && g->shards[0].map && g->shards[0].file_size > 0) {
        size_t fsz = g->shards[0].file_size;
        if (fsz <= (64u * 1024u * 1024u)) {
            q4_sha256_update(&st, g->shards[0].map, fsz);
        } else {
            uint64_t sz64 = (uint64_t)fsz;
            q4_sha256_update(&st, &sz64, sizeof(sz64));
            q4_sha256_update(&st, g->shards[0].map, 4u * 1024u * 1024u);
            q4_sha256_update(&st, g->shards[0].map + (fsz - 1024u * 1024u), 1024u * 1024u);
        }
        q4_sha256_final_hex(&st, out_hex);
        return;
    }
    if (model_path && model_path[0]) {
        FILE *fp = fopen(model_path, "rb");
        if (fp) {
            uint8_t buf[65536];
            size_t got = 0, total = 0;
            while (total < (8u * 1024u * 1024u) && (got = fread(buf, 1, sizeof(buf), fp)) > 0) {
                q4_sha256_update(&st, buf, got);
                total += got;
            }
            fclose(fp);
            q4_sha256_final_hex(&st, out_hex);
            return;
        }
        q4_sha256_update(&st, model_path, strlen(model_path));
    } else if (model_id) {
        q4_sha256_update(&st, model_id, strlen(model_id));
    }
    q4_sha256_final_hex(&st, out_hex);
}

static const char *backend_label_str(const char *bn) {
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

static int js_array_is_nonempty(const char *a0, const char *a1) {
    a0 = js_skip_ws(a0, a1);
    if (a0 >= a1 || *a0 != '[') return 0;
    const char *p = js_skip_ws(a0 + 1, a1);
    return (p < a1 && *p != ']') ? 1 : 0;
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

#include "qwen4-responses-store.h"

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

#if defined(_MSC_VER)
#define Q4_THREAD_LOCAL __declspec(thread)
#elif defined(__GNUC__) || defined(__clang__)
#define Q4_THREAD_LOCAL __thread
#else
#define Q4_THREAD_LOCAL _Thread_local
#endif

static Q4_THREAD_LOCAL char g_tls_cors_origin[256];

#define Q4_CORS_ALLOW_HEADERS \
    "Content-Type, Authorization, X-Psionic-Wire, X-Psionic-Cache-Salt, X-OpenAgents-Fail-Fast, X-Psionic-Wait, X-OpenCode-Session-Id, X-Psionic-Parent-Call-Id, X-Psionic-Turn-Index, X-Psionic-Anchor-Effort, X-Mesh-Request-Tier, X-Mesh-Scope, X-Oaci-Version, X-Oaci-Request-Id, X-Oaci-Blind-Route, X-Psionic-Compute-Logits, X-Psionic-Hsm-Receipt"

#define Q4_CORS_EXPOSE_HEADERS "Access-Control-Expose-Headers: X-Psionic-Wire\r\n"

static int send_bin_resp_ex(int fd, int status, const char *reason, const char *extra_hdrs,
                            const void *data, size_t data_len) {
    char cors_hdr[320];
    psionic_format_cors_headers(g_tls_cors_origin, cors_hdr, sizeof(cors_hdr));
    char hdr[1280];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 %d %s\r\n"
                      "Content-Type: application/octet-stream\r\n"
                      "%s"
                      "Access-Control-Allow-Headers: " Q4_CORS_ALLOW_HEADERS "\r\n"
                      Q4_CORS_EXPOSE_HEADERS
                      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                      "%s"
                      "Content-Length: %zu\r\n"
                      "Connection: close\r\n\r\n",
                      status, reason, cors_hdr, extra_hdrs ? extra_hdrs : "", data_len);
    if (hn < 0 || (size_t)hn >= sizeof(hdr)) return -1;
    if (write_all(fd, hdr, (size_t)hn) != 0) return -1;
    return (data_len > 0 && data) ? write_all(fd, data, data_len) : 0;
}

static int send_json_resp_ex(int fd, int status, const char *reason, const char *extra_hdrs,
                             const char *json, size_t json_len) {
    char cors_hdr[320];
    psionic_format_cors_headers(g_tls_cors_origin, cors_hdr, sizeof(cors_hdr));
    char hdr[1024];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 %d %s\r\n"
                      "Content-Type: application/json; charset=utf-8\r\n"
                      "%s"
                      "Access-Control-Allow-Headers: " Q4_CORS_ALLOW_HEADERS "\r\n"
                      Q4_CORS_EXPOSE_HEADERS
                      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                      "%s"
                      "Content-Length: %zu\r\n"
                      "Connection: close\r\n\r\n",
                      status, reason, cors_hdr, extra_hdrs ? extra_hdrs : "", json_len);
    if (hn < 0 || (size_t)hn >= sizeof(hdr)) return -1;
    if (write_all(fd, hdr, (size_t)hn) != 0) return -1;
    return write_all(fd, json, json_len);
}

static int send_json_resp(int fd, int status, const char *reason, const char *json, size_t json_len) {
    return send_json_resp_ex(fd, status, reason, NULL, json, json_len);
}

static int send_error_json(int fd, int status, const char *reason, const char *msg) {
    const char *err_type = (status == 404) ? "not_found_error"
                         : ((status >= 500) ? "server_error" : "invalid_request_error");
    Buf b = {0};
    buf_adds(&b, "{\"error\":{\"message\":");
    buf_add_json_str(&b, msg ? msg : "error", msg ? strlen(msg) : 5u);
    buf_adds(&b, ",\"type\":");
    buf_add_json_str(&b, err_type, strlen(err_type));
    buf_adds(&b, "}}");
    int rc = send_json_resp(fd, status, reason, b.data ? b.data : "{}", b.len);
    buf_free(&b);
    return rc;
}

static int send_error_json_code(int fd, int status, const char *reason,
                                const char *code, const char *param, const char *msg) {
    const char *err_type = (status == 404) ? "not_found_error"
                         : ((status >= 500) ? "server_error" : "invalid_request_error");
    Buf b = {0};
    buf_adds(&b, "{\"error\":{\"message\":");
    buf_add_json_str(&b, msg ? msg : "error", msg ? strlen(msg) : 5u);
    buf_adds(&b, ",\"type\":");
    buf_add_json_str(&b, err_type, strlen(err_type));
    buf_adds(&b, ",\"param\":");
    if (param && param[0]) buf_add_json_str(&b, param, strlen(param));
    else buf_adds(&b, "null");
    buf_adds(&b, ",\"code\":");
    if (code && code[0]) buf_add_json_str(&b, code, strlen(code));
    else buf_adds(&b, "null");
    buf_adds(&b, "}}");
    int rc = send_json_resp(fd, status, reason, b.data ? b.data : "{}", b.len);
    buf_free(&b);
    return rc;
}

static int send_busy_503(int fd) {
    static const char k_busy_json[] =
        "{\"error\":{\"type\":\"engine_busy\",\"message\":\"Generation already in progress\"}}";
    return send_json_resp_ex(fd, 503, "Service Unavailable", "Retry-After: 1\r\n",
                             k_busy_json, sizeof(k_busy_json) - 1u);
}

/* ---- RC-11: Lock-Free SPSC Ring-Buffer Async SSE UTF-8 Detokenizer & Coalesced writev() Thread ---- */
#ifndef _WIN32
#define Q4_ASYNC_SSE_RING_CAP   512u
#define Q4_ASYNC_SSE_RING_MASK  (Q4_ASYNC_SSE_RING_CAP - 1u)
#define Q4_ASYNC_SSE_INLINE_CAP 3072u

typedef struct {
    uint8_t  kind;       /* 0 = raw SSE frame, 1 = raw BPE token ID for async UTF-8 detokenization */
    int32_t  token_id;
    uint32_t len;
    char    *heap_buf;
    char     inline_buf[Q4_ASYNC_SSE_INLINE_CAP];
} Q4AsyncSseSlot;

typedef struct {
    int                    fd;
    const Qwen4Tokenizer  *tok;
    Qwen4Utf8Decoder       utf8_dec;
    _Atomic uint32_t       head;
    _Atomic uint32_t       tail;
    _Atomic int            eof_flag;
    _Atomic int            err_flag;
    _Atomic int            consumer_sleeping;
    _Atomic int            producer_sleeping;
    pthread_mutex_t        wake_mu;
    pthread_cond_t         wake_cv;
    pthread_t              th;
    int                    started;
    Q4AsyncSseSlot         slots[Q4_ASYNC_SSE_RING_CAP];
} Q4AsyncSseWriter;

static _Thread_local Q4AsyncSseWriter *g_tls_sse_writer = NULL;

static int q4_writev_all(int fd, struct iovec *iov, int iovcnt) {
    int cur = 0;
    while (cur < iovcnt) {
        ssize_t w = writev(fd, iov + cur, iovcnt - cur);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                struct pollfd pfd = { fd, POLLOUT, 0 };
                (void)poll(&pfd, 1, 10);
                continue;
            }
            return -1;
        }
        if (w == 0) return -1;
        size_t rem = (size_t)w;
        while (cur < iovcnt && rem >= iov[cur].iov_len) {
            rem -= iov[cur].iov_len;
            cur++;
        }
        if (cur < iovcnt && rem > 0) {
            iov[cur].iov_base = (char *)iov[cur].iov_base + rem;
            iov[cur].iov_len -= rem;
        }
    }
    return 0;
}

static void *q4_async_sse_thread_main(void *arg) {
    Q4AsyncSseWriter *w = (Q4AsyncSseWriter *)arg;
    char detok_frames[32][512];
    for (;;) {
        uint32_t t = atomic_load_explicit(&w->tail, memory_order_relaxed);
        uint32_t h = atomic_load_explicit(&w->head, memory_order_acquire);
        if (t == h) {
            if (atomic_load_explicit(&w->eof_flag, memory_order_acquire)) break;
            pthread_mutex_lock(&w->wake_mu);
            atomic_store_explicit(&w->consumer_sleeping, 1, memory_order_seq_cst);
            h = atomic_load_explicit(&w->head, memory_order_seq_cst);
            if (t == h && !atomic_load_explicit(&w->eof_flag, memory_order_seq_cst)) {
                pthread_cond_wait(&w->wake_cv, &w->wake_mu);
            }
            atomic_store_explicit(&w->consumer_sleeping, 0, memory_order_relaxed);
            pthread_mutex_unlock(&w->wake_mu);
            continue;
        }
        uint32_t avail = h - t;
        if (avail > 32u) avail = 32u;
        struct iovec iov[32];
        int niov = 0;
        for (uint32_t k = 0; k < avail; k++) {
            Q4AsyncSseSlot *sl = &w->slots[(t + k) & Q4_ASYNC_SSE_RING_MASK];
            if (sl->kind == 1 && w->tok) {
                char piece[256];
                size_t plen = 0;
                (void)qwen4_tokenizer_decode_step(w->tok, &w->utf8_dec, sl->token_id, 1, piece, sizeof(piece), &plen);
                if (plen > 0) {
                    Buf jb = {0};
                    buf_adds(&jb, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":");
                    buf_add_json_str(&jb, piece, plen);
                    buf_adds(&jb, "}}]}\n\n");
                    if (jb.len > 0 && jb.len < sizeof(detok_frames[k])) {
                        memcpy(detok_frames[k], jb.data, jb.len);
                        iov[niov].iov_base = detok_frames[k];
                        iov[niov].iov_len  = jb.len;
                        niov++;
                    }
                    buf_free(&jb);
                }
            } else if (sl->len > 0) {
                iov[niov].iov_base = sl->heap_buf ? sl->heap_buf : sl->inline_buf;
                iov[niov].iov_len  = sl->len;
                niov++;
            }
        }
        if (niov > 0 && atomic_load_explicit(&w->err_flag, memory_order_relaxed) == 0) {
            if (q4_writev_all(w->fd, iov, niov) != 0) {
                atomic_store_explicit(&w->err_flag, 1, memory_order_release);
            }
        }
        for (uint32_t k = 0; k < avail; k++) {
            Q4AsyncSseSlot *sl = &w->slots[(t + k) & Q4_ASYNC_SSE_RING_MASK];
            free(sl->heap_buf);
            sl->heap_buf = NULL;
            sl->len      = 0;
            sl->kind     = 0;
        }
        atomic_store_explicit(&w->tail, t + avail, memory_order_seq_cst);
        if (atomic_load_explicit(&w->producer_sleeping, memory_order_seq_cst)) {
            pthread_mutex_lock(&w->wake_mu);
            pthread_cond_signal(&w->wake_cv);
            pthread_mutex_unlock(&w->wake_mu);
        }
    }
    return NULL;
}

static void q4_async_sse_start(int fd, const Qwen4Tokenizer *opt_tok) {
    static int async_on = -1;
    if (async_on < 0) {
        const char *ev = getenv("PSIONIC_ASYNC_SSE");
        async_on = (!ev || atoi(ev) != 0) ? 1 : 0;
    }
    if (!async_on || g_tls_sse_writer != NULL) return;
    Q4AsyncSseWriter *w = (Q4AsyncSseWriter *)calloc(1, sizeof(*w));
    if (!w) return;
    w->fd  = fd;
    w->tok = opt_tok;
    qwen4_utf8_decoder_init(&w->utf8_dec);
    pthread_mutex_init(&w->wake_mu, NULL);
    pthread_cond_init(&w->wake_cv, NULL);
    if (q4_pthread_create_bounded(&w->th, 0, Q4_SERVE_AUX_STACK_BYTES, q4_async_sse_thread_main, w) != 0) {
        pthread_cond_destroy(&w->wake_cv);
        pthread_mutex_destroy(&w->wake_mu);
        free(w);
        return;
    }
    w->started = 1;
    g_tls_sse_writer = w;
}

static int q4_async_sse_enqueue_raw(Q4AsyncSseWriter *w, const char *data, size_t len) {
    if (!w || !data || len == 0) return 0;
    if (atomic_load_explicit(&w->err_flag, memory_order_acquire)) return -1;
    uint32_t h = atomic_load_explicit(&w->head, memory_order_relaxed);
    uint32_t t = atomic_load_explicit(&w->tail, memory_order_acquire);
    if (h - t >= Q4_ASYNC_SSE_RING_CAP) {
        pthread_mutex_lock(&w->wake_mu);
        atomic_store_explicit(&w->producer_sleeping, 1, memory_order_seq_cst);
        while (h - atomic_load_explicit(&w->tail, memory_order_seq_cst) >= Q4_ASYNC_SSE_RING_CAP &&
               !atomic_load_explicit(&w->err_flag, memory_order_seq_cst)) {
            if (atomic_load_explicit(&w->consumer_sleeping, memory_order_seq_cst)) {
                pthread_cond_signal(&w->wake_cv);
            }
            pthread_cond_wait(&w->wake_cv, &w->wake_mu);
        }
        atomic_store_explicit(&w->producer_sleeping, 0, memory_order_relaxed);
        pthread_mutex_unlock(&w->wake_mu);
        if (atomic_load_explicit(&w->err_flag, memory_order_acquire)) return -1;
    }
    Q4AsyncSseSlot *sl = &w->slots[h & Q4_ASYNC_SSE_RING_MASK];
    sl->kind = 0;
    sl->len  = (uint32_t)len;
    if (len <= Q4_ASYNC_SSE_INLINE_CAP) {
        sl->heap_buf = NULL;
        memcpy(sl->inline_buf, data, len);
    } else {
        sl->heap_buf = (char *)malloc(len);
        if (!sl->heap_buf) return -1;
        memcpy(sl->heap_buf, data, len);
    }
    atomic_store_explicit(&w->head, h + 1u, memory_order_seq_cst);
    if (atomic_load_explicit(&w->consumer_sleeping, memory_order_seq_cst)) {
        pthread_mutex_lock(&w->wake_mu);
        pthread_cond_signal(&w->wake_cv);
        pthread_mutex_unlock(&w->wake_mu);
    }
    return 0;
}

PSIONIC_SEC_UNUSED static int q4_async_sse_push_token(int fd, int32_t token_id) {
    Q4AsyncSseWriter *w = g_tls_sse_writer;
    if (!w || w->fd != fd || !w->tok) return -1;
    if (atomic_load_explicit(&w->err_flag, memory_order_acquire)) return -1;
    uint32_t h = atomic_load_explicit(&w->head, memory_order_relaxed);
    uint32_t t = atomic_load_explicit(&w->tail, memory_order_acquire);
    if (h - t >= Q4_ASYNC_SSE_RING_CAP) return -1;
    Q4AsyncSseSlot *sl = &w->slots[h & Q4_ASYNC_SSE_RING_MASK];
    sl->kind     = 1;
    sl->token_id = token_id;
    sl->len      = 0;
    sl->heap_buf = NULL;
    atomic_store_explicit(&w->head, h + 1u, memory_order_seq_cst);
    if (atomic_load_explicit(&w->consumer_sleeping, memory_order_seq_cst)) {
        pthread_mutex_lock(&w->wake_mu);
        pthread_cond_signal(&w->wake_cv);
        pthread_mutex_unlock(&w->wake_mu);
    }
    return 0;
}

static int q4_async_sse_finish_and_stop(int fd, int send_done_marker) {
    Q4AsyncSseWriter *w = g_tls_sse_writer;
    if (!w || w->fd != fd) {
        return send_done_marker ? write_all(fd, "data: [DONE]\n\n", 14) : 0;
    }
    if (send_done_marker) {
        (void)q4_async_sse_enqueue_raw(w, "data: [DONE]\n\n", 14u);
    }
    atomic_store_explicit(&w->eof_flag, 1, memory_order_release);
    pthread_mutex_lock(&w->wake_mu);
    pthread_cond_signal(&w->wake_cv);
    pthread_mutex_unlock(&w->wake_mu);
    if (w->started) pthread_join(w->th, NULL);
    int had_err = atomic_load_explicit(&w->err_flag, memory_order_acquire);
    for (uint32_t i = 0; i < Q4_ASYNC_SSE_RING_CAP; i++) free(w->slots[i].heap_buf);
    pthread_cond_destroy(&w->wake_cv);
    pthread_mutex_destroy(&w->wake_mu);
    free(w);
    g_tls_sse_writer = NULL;
    return had_err ? -1 : 0;
}
#else
static void q4_async_sse_start(int fd, const Qwen4Tokenizer *opt_tok) { (void)fd; (void)opt_tok; }
static int  q4_async_sse_finish_and_stop(int fd, int send_done_marker) {
    return send_done_marker ? write_all(fd, "data: [DONE]\n\n", 14) : 0;
}
#endif

static int send_sse_headers_ex(int fd, int wire_v2) {
    char cors_hdr[320];
    psionic_format_cors_headers(g_tls_cors_origin, cors_hdr, sizeof(cors_hdr));
    char hdr[896];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 200 OK\r\n"
                      "Content-Type: text/event-stream; charset=utf-8\r\n"
                      "Cache-Control: no-cache\r\n"
                      "%s"
                      "Access-Control-Allow-Headers: " Q4_CORS_ALLOW_HEADERS "\r\n"
                      Q4_CORS_EXPOSE_HEADERS
                      "%s"
                      "Connection: close\r\n\r\n",
                      cors_hdr,
                      wire_v2 ? "X-Psionic-Wire: v2\r\n" : "");
    if (hn < 0 || (size_t)hn >= sizeof(hdr)) return -1;
    int rc = write_all(fd, hdr, (size_t)hn);
    if (rc == 0) q4_async_sse_start(fd, NULL);
    return rc;
}

static int send_sse_headers(int fd) {
    return send_sse_headers_ex(fd, 0);
}

static int send_sse_oa_decoder(int fd, const char *compact_json) {
    if (!compact_json || !compact_json[0]) return 0;
    Buf b = {0};
    buf_addf(&b, ": oa-decoder %s\n\n", compact_json);
#ifndef _WIN32
    if (g_tls_sse_writer && g_tls_sse_writer->fd == fd) {
        int rc = q4_async_sse_enqueue_raw(g_tls_sse_writer, b.data, b.len);
        buf_free(&b);
        return rc;
    }
#endif
    int rc = write_all(fd, b.data, b.len);
    buf_free(&b);
    return rc;
}

static int send_oa_decoder_phase(int fd, int from_phase, int to_phase, int32_t token_id, int64_t seq) {
    char jbuf[192];
    int n = snprintf(jbuf, sizeof(jbuf),
                     "{\"type\":\"phase\",\"from\":\"%s\",\"to\":\"%s\",\"token_id\":%d,\"seq\":%" PRId64 "}",
                     qwen4_phase_name(from_phase), qwen4_phase_name(to_phase),
                     (int)token_id, seq);
    if (n <= 0 || (size_t)n >= sizeof(jbuf)) return -1;
    return send_sse_oa_decoder(fd, jbuf);
}

static int send_oa_decoder_tool_call(int fd, int idx, const char *call_id,
                                     const Qwen4ToolCall *tc) {
    if (!tc || !tc->name || !tc->arguments_json) return 0;
    Buf jb = {0};
    buf_addf(&jb, "{\"type\":\"tool_call\",\"index\":%d,\"id\":", idx);
    buf_add_json_str(&jb, call_id ? call_id : "", call_id ? strlen(call_id) : 0u);
    buf_adds(&jb, ",\"name\":");
    buf_add_json_str(&jb, tc->name, strlen(tc->name));
    buf_adds(&jb, ",\"arguments_json\":");
    buf_add_json_str(&jb, tc->arguments_json, strlen(tc->arguments_json));
    buf_addf(&jb, ",\"complete\":true,\"open_token_id\":%d,\"close_token_id\":%d}",
             (int)tc->open_token_id, (int)tc->close_token_id);
    int rc = send_sse_oa_decoder(fd, jb.data ? jb.data : "");
    buf_free(&jb);
    return rc;
}

static int send_oa_decoder_harness(int fd, int tier, const char *action,
                                   int retracted_tokens, const char *reason) {
    Buf jb = {0};
    buf_addf(&jb, "{\"type\":\"harness\",\"tier\":%d,\"action\":", tier);
    buf_add_json_str(&jb, action ? action : "loop_detected", action ? strlen(action) : 13u);
    buf_addf(&jb, ",\"retracted_tokens\":%d,\"reason\":", retracted_tokens);
    buf_add_json_str(&jb, reason ? reason : "", reason ? strlen(reason) : 0u);
    buf_adds(&jb, "}");
    int rc = send_sse_oa_decoder(fd, jb.data ? jb.data : "");
    buf_free(&jb);
    return rc;
}

static int send_oa_decoder_exec_vm(int fd, int call_index, int ok) {
    char jbuf[128];
    int n = snprintf(jbuf, sizeof(jbuf),
                     "{\"type\":\"exec_vm\",\"receipt_id\":\"exec_%02d\",\"ok\":%s}",
                     call_index + 1, ok ? "true" : "false");
    if (n <= 0 || (size_t)n >= sizeof(jbuf)) return -1;
    return send_sse_oa_decoder(fd, jbuf);
}

static int send_oa_decoder_grammar(int fd, int jump_forward_tokens, int eos_fallback) {
    char jbuf[128];
    int n = snprintf(jbuf, sizeof(jbuf),
                     "{\"type\":\"grammar\",\"jump_forward_tokens\":%d,\"eos_fallback\":%s}",
                     jump_forward_tokens, eos_fallback ? "true" : "false");
    if (n <= 0 || (size_t)n >= sizeof(jbuf)) return -1;
    return send_sse_oa_decoder(fd, jbuf);
}

static int send_sse_event(int fd, const char *event_name, const char *json_data) {
    Buf b = {0};
    if (event_name && event_name[0]) buf_addf(&b, "event: %s\n", event_name);
    buf_addf(&b, "data: %s\n\n", json_data);
#ifndef _WIN32
    if (g_tls_sse_writer && g_tls_sse_writer->fd == fd) {
        int rc = q4_async_sse_enqueue_raw(g_tls_sse_writer, b.data, b.len);
        buf_free(&b);
        return rc;
    }
#endif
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
    int stream;
    int aborted;
    int prompt_tokens;
    int cached_tokens;
    const char *backend;
} SsePrefillCtx;

static int on_sse_prefill_progress(void *vctx, int done_tokens, int total_tokens, double elapsed_ms) {
    SsePrefillCtx *ctx = (SsePrefillCtx *)vctx;
    if (!ctx) return 0;
    if (ctx->aborted || q4_sock_disconnected(ctx->fd)) {
        ctx->aborted = 1;
        return 1;
    }
    if (!ctx->stream) return 0;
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
                           ctx->prompt_tokens, ctx->cached_tokens, done_tokens, total_tokens, tps) != 0) {
        ctx->aborted = 1;
        return 1;
    }
    return 0;
}

#define Q4_MAX_CLIENT_THREADS 64

#define Q4_PROM_ISL_BINS  14
#define Q4_PROM_OSL_BINS  10
#define Q4_PROM_TTFT_BINS 14
#define Q4_PROM_ITL_BINS  15
#define Q4_PROM_E2E_BINS  12

enum {
    Q4_REQ_STATUS_2XX     = 0,
    Q4_REQ_STATUS_4XX     = 1,
    Q4_REQ_STATUS_5XX     = 2,
    Q4_REQ_STATUS_ABORTED = 3
};

typedef struct {
    Q4AtomicI64 req_total[4];
    Q4AtomicI64 isl_bins[Q4_PROM_ISL_BINS];
    Q4AtomicI64 isl_sum;
    Q4AtomicI64 osl_bins[Q4_PROM_OSL_BINS];
    Q4AtomicI64 osl_sum;
    Q4AtomicI64 ttft_bins[Q4_PROM_TTFT_BINS];
    Q4AtomicI64 ttft_sum_us;
    Q4AtomicI64 itl_bins[Q4_PROM_ITL_BINS];
    Q4AtomicI64 itl_sum_us;
    Q4AtomicI64 e2e_bins[Q4_PROM_E2E_BINS];
    Q4AtomicI64 e2e_sum_us;
    Q4AtomicI64 prefix_toks_g1;
    Q4AtomicI64 prefix_toks_g2;
    Q4AtomicI64 prefix_toks_miss;
    Q4AtomicI64 spec_drafted_total;
    Q4AtomicI64 spec_accepted_total;
    /* Per-drafter telemetry (0=off, 1=tool_scaffold, 2=ngram_ast, 3=dflash2, 4=mtp) */
    Q4AtomicI64 spec_drafter_drafted[5];
    Q4AtomicI64 spec_drafter_accepted[5];
    Q4AtomicInt spec_active_k;
} Q4PromMetrics;

#define Q4_MAX_EXT_CORPORA          64
#define Q4_DEFAULT_CORPUS_BUDGET    262144
#define Q4_DEFAULT_CORPUS_MAX_TOKS  2097152

typedef struct {
    int      used;
    char     corpus_id[128];
    int32_t *packed_tokens; /* [packed_len] with -1 document boundary sentinels */
    int      packed_len;
    int      token_count;   /* exact sum of document tokens (excluding -1 sentinels) */
    int      documents;
} Q4NamedCorpusEntry;

typedef struct ServerState ServerState;

typedef struct {
    ServerState         *sv;
    const Qwen4Tokenizer *tok;
    char                 corpus_id[128];
    char                *file_path;
    char               **docs;
    size_t              *doc_lens;
    int                  n_docs;
    int                  req_budget;
    int                  max_cap;
    int                  is_file_path;
    /* Staged by background pthread */
    int                  http_status;
    char                 err_msg[256];
    int32_t             *packed_tokens;
    int                  packed_len;
    int                  loaded_tokens;
    int                  docs_loaded;
    int                  docs_total;
    int                  truncated;
} Q4CorpusLoadJob;

struct ServerState {
    Qwen4Session         *sess;
    Q4Mutex               mu;
    Q4Mutex               capture_mu;
    Q4AtomicInt           engine_busy;
    Q4AtomicInt           active_clients;
    Q4AtomicInt           stop_flag;
    Q4AtomicI64           allocated_mb;
    Q4AtomicI64           aborted_requests;
    Q4AtomicInt           ws_files;
    Q4AtomicInt           ws_tokens;
    const char           *model_id;
    const char           *backend_name;
    int                   mtp_ready;
    int                   dflash_ready;
    int                   drafter_mode; /* 0=auto, 1=mtp, 2=dflash2, 3=ngram, 4=off */
    double                calib_base_ms;
    double                calib_gamma_ms;
    double                ema_accept_mtp;
    double                ema_mtp_hits;
    double                ema_mtp_trials;
    double                ema_tau_dflash;
    uint64_t             *ng_keys;      /* [3 * ng_cap] #authority q4_ngram_index_span table (0 VRAM) */
    uint32_t             *ng_refs;      /* [3 * ng_cap] */
    int                   ng_cap;
    int                   vision_ready;
    int                   max_ctx;
    int                   prefix_slots;
    int64_t               ple_mmap_mb;
    int                   default_draft_k;
    int                   reject_when_busy;
    int                   capture_fd;
    char                  model_sha256[65];
    uint64_t              req_seq;
    uint64_t              rng_state;
    char                  prefix_cache_dir[512];
    const char           *prefix_snapshot_save;
    const char           *prefix_snapshot_load;
    Qwen4WorkspaceDrafter ws_drafter;
    char                  weights_sha256[65];
    int                   manifest_verified;
    char                  manifest_root_hex[65];
    uint8_t               manifest_root32[32];
    int                   lora_manifest_verified;
    char                  lora_manifest_root_hex[65];
    uint8_t               lora_manifest_root32[32];
    char                  template_sha256[65];
    char                  thinking_control[32];
    int                   supports_tools;
    const char           *chat_template_override;
    char                 *chat_template_override_src;
    size_t                chat_template_override_len;
    float                *baseline_logits;
    int                   baseline_logits_len;
    char                  bind_host[128];
    char                  allow_host[256];
    char                  allow_origin[256];
    int                   zdr_mode;
    int                   cache_ttl_sec;
    int                   encrypt_disk_cache;
    uint8_t               cache_master_key[32];
    int                   host_request_tier;
    int                   local_kv_reserve_percent;
    int                   scoped_tier_isolation;
    char                  membership_scope_id[129];
    int                   confidential_mode;
#ifdef PSIONIC_HAS_OACI_COAX
    PsionicOaciCtx        oaci;
#endif
    uint64_t              ws_drafter_salt_id;
    int64_t               ws_drafter_expires_ms;
    const char           *exec_modules_dir;
    int                   enable_exec_vm;
    int                   exec_vm_fuel_max;
    int                   exec_vm_max_calls;
    PsExecCallPool       *exec_pool;
    Q4ResponsesStore      resp_store;
    Q4AtomicI64           resp_fast_delta_hits;
    PsionicL3Store       *l3_store;
    uint8_t               l3_model_sha32[32];
    Q4Mutex               vis_cache_mu;
    Qwen4VisionWorker    *vision_worker;
    int                   vision_cache_mb;
    int64_t               vision_cache_max_bytes;
    int64_t               vision_cache_used_bytes;
    int64_t               vision_cache_tick;
    coax_t_VcEntryMeta    vision_cache_meta[256];
    float                *vision_cache_data[256];
    Q4AtomicI64           vision_cache_hits;
    Q4AtomicI64           vision_cache_misses;
    Qwen4VlmTileCache    *vlm_tile_cache;
    Q4AtomicI64           vlm_tile_cache_hits;
    Q4AtomicI64           vlm_tile_cache_misses;
    Q4AtomicI64           prefill_queue_toks;
    Q4AtomicInt           epd_encode_inflight;
    Q4AtomicInt           sv_mu_held;
    int                   max_slots;
    int                   prefill_chunk_min;
    int                   itl_target_ms;
    int                   max_decode_burst;
    char                  metrics_token[256];
    Q4PromMetrics         prom;
    Q4AtomicI64           slot_zdr_zeroings;
    Q4AtomicI64           g1_used_bytes_snap;
    Q4AtomicI64           g2_used_bytes_snap;
    /* Pre-decoded vocabulary cache for zero-alloc constrained decoding (psionic#1262) */
    int                   cd_n_vocab;
    const uint8_t       **cd_tok_bytes;
    uint32_t             *cd_tok_lens;
    uint8_t              *cd_tok_stop;
    uint8_t              *cd_tok_special;
    uint8_t              *cd_tok_space_only;
    Q4AtomicI64           pool_zdr_zeroings_snap;
    Q4AtomicInt           last_prefill_chunk_toks;
    int                   layer_start;
    int                   layer_end;
    int                   stage_index;
    uint32_t              topology_gen;
    char                  next_stage_url[512];
    /* Issue #1272: /server_info, /health_generate, tiered cache telemetry, model_defaults & hybrid cache */
    Q4AtomicI64           gpu_step_heartbeat;
    int                   hybrid_ckpt_level;
    char                  model_defaults_json[8192];
    Qwen4Session         *health_probe_sess;
    PsionicLayerDoneCounter *l3_load_fence;
    Q4AtomicI64           cache_device_hits;
    Q4AtomicI64           cache_host_hits;
    Q4AtomicI64           cache_l3_hits;
    Q4AtomicI64           cache_device_tokens;
    Q4AtomicI64           cache_host_tokens;
    Q4AtomicI64           cache_l3_tokens;
    Q4AtomicI64           cache_evictions_total;
    Q4AtomicI64           num_retractions_total;
    /* SYB-01 (psionic#1282): Roofline profile & live single-slot c1 decode tok/s */
    Q4AtomicI64           last_c1_milli_tok_s;
    Q4AtomicI64           last_spec_accept_milli;
    PsionicRooflineHwProfile roofline_hw;
    PsionicAbortRegistry  abort_reg;
    /* SYB-04 (`psionic#1284`), SYB-05 (`psionic#1285`), SYB-08 (`psionic#1287`) state & telemetry */
    int                   prefill_profile;    /* 0 = exact, 1 = fast-int8 */
    int                   qualify_full_ctx;   /* 1 = run P7 + P8 in qualification */
    int                   qualify_soak_slots; /* N slots for P8 soak (0 = auto) */
    coax_t_Q4K2dCell      k2d_cells[16];
    Q4AtomicInt           last_spec_bucket;
    Q4AtomicI64           last_step_us;
    Q4AtomicI64           spec_accept_hist[9];
    struct {
        int      valid;
        int      pos;
        int      swa_tokens;
        int      has_gdn_ckpt;
        int      is_fork;
        int      is_endpoint;
        int      lock_refs;
        int      swa_lock_refs;
        int      gdn_lock_refs;
        int64_t  last_used;
        uint64_t salt_id;
        int64_t  expires_at_ms;
        int      request_tier;
    } hybrid_slots[64];
    uint64_t              hybrid_clock;
    struct {
        uint64_t tag;
        int      device_toks;
        int      host_toks;
        int      l3_toks;
        int      retractions;
    } req_cache_ring[128];
    /* Issue #1273: Named, removable, background-loaded external N-gram corpora (independent of prefix cache) */
    int                   ext_corpus_ready;
    int                   corpus_max_tokens;
    Q4Mutex               corpus_mu;
#ifdef _WIN32
    CONDITION_VARIABLE    corpus_cv;
    HANDLE                corpus_loader_th;
#else
    pthread_cond_t        corpus_cv;
    pthread_t             corpus_loader_th;
#endif
    int                   corpus_load_active;
    int                   corpus_loader_joinable;
    int                   corpus_worker_running;
    int                   corpus_worker_stop;
    int                   corpus_worker_has_job;
    Q4AtomicInt           corpus_loader_done;
    Q4AtomicInt           corpus_stage_ready;
    int                   corpus_committed;
    Q4CorpusLoadJob      *corpus_pending;
    Q4NamedCorpusEntry    ext_corpora[Q4_MAX_EXT_CORPORA];
    int32_t              *ext_flat_tokens;
    int                   ext_flat_len;
    int                   ext_total_tokens;
    int                   ext_total_docs;
#ifdef QWEN4_HAS_BATCH_SCHEDULER
    Qwen4Session         *slot_sessions[PS_BATCH_MAX_SLOTS];
    int64_t               slot_req_ids[PS_BATCH_MAX_SLOTS];
    int32_t              *slot_tokens[PS_BATCH_MAX_SLOTS];
    int                   slot_tokens_cap[PS_BATCH_MAX_SLOTS];
    int                   slot_tokens_len[PS_BATCH_MAX_SLOTS];
    uint64_t              slot_salt_ids[PS_BATCH_MAX_SLOTS];
    int                   slot_cache_prompt[PS_BATCH_MAX_SLOTS];
    PsBatchScheduler     *batch_sched;
    int                   batch_worker_started;
#ifdef _WIN32
    HANDLE                batch_worker_th;
#else
    pthread_t             batch_worker_th;
#endif
    Q4AtomicInt           last_spec_source;
    Q4AtomicInt           last_spec_k;
    Q4AtomicI64           prefix_fork_count;
    Q4AtomicI64           prefix_fork_saved_toks;
    struct {
        uint64_t tag;
        int      mode; /* 0 = default, 1 = explicit base, 2 = explicit adapter */
        char     lora_id[PS_LORA_ID_MAX];
        float    scale;
    } req_lora_ring[128];
    PsExecSlotCtx        *slot_exec_ctx[PS_BATCH_MAX_SLOTS];
    int                   slot_exec_emitted[PS_BATCH_MAX_SLOTS];
    struct {
        uint64_t   tag;
        int        enable_exec_vm;
        int        fuel_max;
        int        max_calls;
        int        n_spans;
        PsExecSpan spans[PS_EXEC_MAX_CALLS_PER_TURN];
    } req_exec_ring[128];
    struct {
        uint64_t tag;
        int      enable_xml_skip;
        int      parallel_tool_calls;
        char    *tools_json;
        size_t   tools_len;
    } req_tools_ring[128];
    Qwen4StreamParser     slot_parsers[PS_BATCH_MAX_SLOTS];
    int                   slot_parser_active[PS_BATCH_MAX_SLOTS];
    char                 *slot_tools_json[PS_BATCH_MAX_SLOTS];
    size_t                slot_tools_len[PS_BATCH_MAX_SLOTS];
    int                   slot_xml_skip[PS_BATCH_MAX_SLOTS];
    int                   slot_parallel_tc[PS_BATCH_MAX_SLOTS];
    int                   slot_prompt_len[PS_BATCH_MAX_SLOTS];
#endif
};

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

static uint64_t q4_mix_profile_salt(const ServerState *sv, uint64_t base_salt) {
    if (!sv) return base_salt;
#ifdef QWEN4_HAS_COAX_BUNDLE
    coax_t_Q4PrefillProfile p = (sv->prefill_profile == 1)
        ? COAX_Q4PrefillProfile_fast_int8 : COAX_Q4PrefillProfile_exact;
    return q4_prefill_profile_mix_salt(base_salt, p);
#else
    return (sv->prefill_profile == 1) ? (base_salt ^ 0x5359423038494e54ULL) : base_salt;
#endif
}

static const char *q4_prefill_profile_label(int prof) {
    return (prof == 1) ? "fast-int8" : "exact";
}

static const char *q4_prefill_namespace_label(int prof) {
#ifdef QWEN4_HAS_COAX_BUNDLE
    coax_t_Q4PrefillProfile p = (prof == 1)
        ? COAX_Q4PrefillProfile_fast_int8 : COAX_Q4PrefillProfile_exact;
    coax_string ns = q4_prefill_profile_namespace(p);
    if (ns.data && ns.count > 0 && ns.count < 64) {
        return (prof == 1) ? "workstation-lossy-prefill-int8" : "exact-qualification";
    }
#endif
    return (prof == 1) ? "workstation-lossy-prefill-int8" : "exact-qualification";
}

static uint64_t compute_model_snap_hash(const ServerState *sv) {
    uint64_t h = 14695981039346656037ULL;
    const char *mid = sv->model_id ? sv->model_id : "qwen4";
    h = fnv1a_bytes(h, mid, strlen(mid));
    int32_t vsz = sv->sess ? qwen4_session_vocab_size(sv->sess) : QWEN4_VOCAB_SIZE;
    h = fnv1a_bytes(h, &vsz, sizeof(vsz));
    return q4_mix_profile_salt(sv, h);
}

static void ensure_dir_recursive(const char *dir_path) {
    (void)psionic_mkdir_0700_recursive(dir_path);
}

/* Weak default hooks overridden automatically when backend defines strong implementations. */
#if defined(__GNUC__) || defined(__clang__)
#define Q4_WEAK_HOOK __attribute__((weak))
#else
#define Q4_WEAK_HOOK
#endif

#ifdef QWEN4_SERVE_NO_MAIN
Q4_WEAK_HOOK int qwen4_probe_hw(Qwen4HwProbe *out) {
    if (out) memset(out, 0, sizeof(*out));
    return -1;
}
Q4_WEAK_HOOK int qwen4_probe_roofline(Qwen4RooflineProbe *out) {
    if (out) memset(out, 0, sizeof(*out));
    return -1;
}
Q4_WEAK_HOOK uint64_t qwen4_session_full_vocab_d2h_count(const Qwen4Session *s) {
    (void)s;
    return 0;
}
Q4_WEAK_HOOK void qwen4_session_set_spec_bypass(Qwen4Session *s, int bypass_drafter) {
    (void)s; (void)bypass_drafter;
}
Q4_WEAK_HOOK uint64_t qwen4_session_verify_prefill_attn_fallbacks(const Qwen4Session *s) {
    (void)s; return 0;
}
Q4_WEAK_HOOK void qwen4_session_set_prefill_profile(Qwen4Session *s, int prefill_profile) {
    (void)s; (void)prefill_profile;
}
Q4_WEAK_HOOK int qwen4_session_get_prefill_profile(const Qwen4Session *s) {
    (void)s; return 0;
}
Q4_WEAK_HOOK void qwen4_session_kernel_cache_telemetry(const Qwen4Session *s,
                                                       int *out_cache_hit,
                                                       double *out_compile_ms,
                                                       int *out_compile_workers) {
    (void)s;
    if (out_cache_hit) *out_cache_hit = 0;
    if (out_compile_ms) *out_compile_ms = 0.0;
    if (out_compile_workers) *out_compile_workers = 1;
}
Q4_WEAK_HOOK int qwen4_session_mount_cartridge(Qwen4Session *s, const char *cartridge_path,
                                               const char *cartridge_id_opt, char *err, size_t err_bytes) {
    (void)s; (void)cartridge_path; (void)cartridge_id_opt;
    if (err && err_bytes > 0) snprintf(err, err_bytes, "cartridge runtime unavailable in mock session");
    return -1;
}
Q4_WEAK_HOOK void qwen4_prewarm_cartridge_dir(const char *cartridge_dir) { (void)cartridge_dir; }
Q4_WEAK_HOOK void qwen4_session_unmount_cartridge(Qwen4Session *s) { (void)s; }
Q4_WEAK_HOOK const char *qwen4_session_active_cartridge_id(const Qwen4Session *s) { (void)s; return NULL; }
Q4_WEAK_HOOK const char *qwen4_session_active_cartridge_path(const Qwen4Session *s) { (void)s; return NULL; }
Q4_WEAK_HOOK int qwen4_session_cartridge_info(const Qwen4Session *s, Qwen4CartridgeInfo *out) {
    (void)s;
    if (out) memset(out, 0, sizeof(*out));
    return 0;
}
Q4_WEAK_HOOK void qwen4_set_moe_harvest_cb(Qwen4Session *s, Qwen4MoeHarvestFn fn, void *ctx) {
    (void)s; (void)fn; (void)ctx;
}
Q4_WEAK_HOOK void qwen4_session_reset_dropped_route_telemetry(Qwen4Session *s) { (void)s; }
Q4_WEAK_HOOK void qwen4_session_begin_dropped_route_phase(Qwen4Session *s, int is_decode_phase) {
    (void)s; (void)is_decode_phase;
}
Q4_WEAK_HOOK void qwen4_session_get_dropped_route_telemetry(Qwen4Session *s, Qwen4DroppedRouteTelemetry *out) {
    (void)s;
    if (out) memset(out, 0, sizeof(*out));
}
Q4_WEAK_HOOK uint64_t qwen4_vision_encode_count(void) { return 0; }
Q4_WEAK_HOOK Qwen4VisionWorker *qwen4_vision_worker_create(const Qwen4VisionEncoder *enc) { (void)enc; return NULL; }
Q4_WEAK_HOOK void qwen4_vision_worker_destroy(Qwen4VisionWorker *wk) { (void)wk; }
Q4_WEAK_HOOK void qwen4_image_free(Qwen4ImageRGB *img) { if (img) { free(img->rgb); img->rgb = NULL; } }
Q4_WEAK_HOOK int qwen4_vision_load_image(const char *u, Qwen4ImageRGB *out, char *err, size_t cap) {
    (void)u; (void)out; if (err && cap) err[0] = '\0'; return QWEN4_VISION_BAD_IMAGE;
}
Q4_WEAK_HOOK int qwen4_vision_smart_resize(int64_t h, int64_t w, int64_t nf, int64_t ps, int64_t tp, int64_t sm,
                                           int64_t minp, int64_t maxp, Qwen4VisionGrid *out) {
    (void)h; (void)w; (void)nf; (void)ps; (void)tp; (void)sm; (void)minp; (void)maxp; (void)out;
    return QWEN4_VISION_BAD_DIMS;
}
Q4_WEAK_HOOK int qwen4_vision_encode_rgb(const Qwen4VisionEncoder *enc, const uint8_t *rgb, int w, int h,
                                         int64_t minp, int64_t maxp, float **out_e, Qwen4VisionGrid *out_g,
                                         char *err, size_t cap) {
    (void)enc; (void)rgb; (void)w; (void)h; (void)minp; (void)maxp; (void)out_e; (void)out_g; (void)err; (void)cap;
    return QWEN4_VISION_BAD_MMPROJ;
}
Q4_WEAK_HOOK int qwen4_vision_worker_encode_rgb(Qwen4VisionWorker *wk, const uint8_t *rgb, int w, int h,
                                                int64_t minp, int64_t maxp, float **out_e, Qwen4VisionGrid *out_g,
                                                char *err, size_t cap) {
    (void)wk; (void)rgb; (void)w; (void)h; (void)minp; (void)maxp; (void)out_e; (void)out_g; (void)err; (void)cap;
    return QWEN4_VISION_BAD_MMPROJ;
}
Q4_WEAK_HOOK Qwen4VlmTileCache *qwen4_vlm_tile_cache_create(size_t max_b) { (void)max_b; return NULL; }
Q4_WEAK_HOOK void qwen4_vlm_tile_cache_destroy(Qwen4VlmTileCache *tc, int zdr) { (void)tc; (void)zdr; }
Q4_WEAK_HOOK void qwen4_vlm_tile_cache_stats(const Qwen4VlmTileCache *tc, uint64_t *h, uint64_t *m, size_t *u) {
    (void)tc; if (h) *h = 0; if (m) *m = 0; if (u) *u = 0;
}
Q4_WEAK_HOOK int qwen4_vision_encode_rgb_tiled(const Qwen4VisionEncoder *enc, Qwen4VisionWorker *wk,
                                               Qwen4VlmTileCache *tc, const Qwen4VlmTileCacheSpec *sp,
                                               const uint8_t *rgb, int w, int h, float **oe, Qwen4VisionGrid *og,
                                               int *oh, int *om, char *err, size_t cap) {
    (void)enc; (void)wk; (void)tc; (void)sp; (void)rgb; (void)w; (void)h; (void)oe; (void)og; (void)oh; (void)om; (void)err; (void)cap;
    return QWEN4_VISION_BAD_MMPROJ;
}
#ifndef QWEN4_CUSTOM_STAGE_HOOKS
Q4_WEAK_HOOK int qwen4_session_hc_dim(const Qwen4Session *s) { (void)s; return 8192; }
Q4_WEAK_HOOK int qwen4_session_n_layers(const Qwen4Session *s) { (void)s; return 40; }
Q4_WEAK_HOOK int qwen4_forward_stage(Qwen4Session *s, const int32_t *tokens, const float *in_res_hc,
                                     int seq_pos, int n_tokens, int compute_last_logits, float *out_res_hc) {
    (void)s; (void)tokens; (void)in_res_hc; (void)seq_pos; (void)n_tokens; (void)compute_last_logits; (void)out_res_hc;
    return -1;
}
Q4_WEAK_HOOK int qwen4_set_external_logits(Qwen4Session *s, const float *logits, int n_vocab) {
    (void)s; (void)logits; (void)n_vocab;
    return -1;
}
#endif
#ifndef QWEN4_HAS_BATCH_SCHEDULER
Q4_WEAK_HOOK int qwen4_session_open_slot(Qwen4Session *primary, int slot_max_ctx,
                                         Qwen4Session **out_slot, char *err, size_t err_bytes) {
    (void)primary; (void)slot_max_ctx;
    if (out_slot) *out_slot = NULL;
    if (err && err_bytes > 0) snprintf(err, err_bytes, "slot open unsupported in mock");
    return -1;
}
#endif
Q4_WEAK_HOOK PsionicLayerDoneCounter *psionic_layer_done_create(int n_layers, int n_blocks) {
    (void)n_layers; (void)n_blocks; return NULL;
}
Q4_WEAK_HOOK void psionic_layer_done_destroy(PsionicLayerDoneCounter *counter) { (void)counter; }
Q4_WEAK_HOOK int psionic_layer_done_reset(PsionicLayerDoneCounter *counter, int n_layers, int n_blocks) {
    (void)counter; (void)n_layers; (void)n_blocks; return 0;
}
Q4_WEAK_HOOK int psionic_layer_done_complete_block(PsionicLayerDoneCounter *counter, int layer_idx, int block_idx) {
    (void)counter; (void)layer_idx; (void)block_idx; return 0;
}
Q4_WEAK_HOOK int psionic_layer_done_wait_all(PsionicLayerDoneCounter *counter, int timeout_ms) {
    (void)counter; (void)timeout_ms; return 0;
}
#endif

typedef int (*Qwen4ExecCloseCheckFn)(void *ctx, int slot_idx,
                                     const int32_t *accepted_toks, int accepted_count,
                                     int32_t bonus_tok);

Q4_WEAK_HOOK int qwen4_step_mtp_ext(Qwen4Session *s,
                                    int32_t current_token,
                                    int draft_k,
                                    int drafter_mode,
                                    const int32_t *ext_draft,
                                    int ext_draft_len,
                                    int ext_is_scaffold,
                                    Qwen4ExecCloseCheckFn exec_close_cb,
                                    void *exec_close_ctx,
                                    const Qwen4SampleParams *sample_params,
                                    uint64_t *rng_state,
                                    int32_t *out_accepted_tokens,
                                    int32_t *out_bonus_token,
                                    int *out_drafted_k,
                                    int *out_used_drafter) {
    (void)ext_draft; (void)ext_draft_len; (void)ext_is_scaffold;
    (void)exec_close_cb; (void)exec_close_ctx;
    if (drafter_mode == 4 || drafter_mode == 3) {
        if (qwen4_step(s, current_token, 1) != 0) return -1;
        int32_t nxt = qwen4_sample(s, sample_params, rng_state);
        if (nxt < 0) return -1;
        if (out_bonus_token) *out_bonus_token = nxt;
        if (out_drafted_k) *out_drafted_k = 0;
        if (out_used_drafter) *out_used_drafter = 0;
        return 0;
    }
    int a = qwen4_step_mtp(s, current_token, draft_k, sample_params, rng_state,
                           out_accepted_tokens, out_bonus_token);
    if (a >= 0) {
        if (out_drafted_k) *out_drafted_k = draft_k;
        if (out_used_drafter) *out_used_drafter = qwen4_session_dflash_ready(s) ? 3 : 4;
    }
    return a;
}

Q4_WEAK_HOOK int qwen4_step_mtp_slots(Qwen4Session **slots,
                                      const int32_t *cur_tokens,
                                      int n_slots,
                                      int draft_k,
                                      const int32_t (*ext_drafts)[8],
                                      const int *ext_draft_lens,
                                      Qwen4ExecCloseCheckFn exec_close_cb,
                                      void *exec_close_ctx,
                                      const Qwen4SampleParams *sample_params_arr,
                                      uint64_t *rng_states,
                                      int32_t (*out_accepted)[8],
                                      int *out_accepted_counts,
                                      int32_t *out_bonus_tokens,
                                      int *out_drafted_counts,
                                      int *out_used_ext) {
    (void)slots; (void)cur_tokens; (void)n_slots; (void)draft_k;
    (void)ext_drafts; (void)ext_draft_lens; (void)exec_close_cb; (void)exec_close_ctx;
    (void)sample_params_arr; (void)rng_states; (void)out_accepted;
    (void)out_accepted_counts; (void)out_bonus_tokens;
    (void)out_drafted_counts; (void)out_used_ext;
    return -1;
}

Q4_WEAK_HOOK int qwen4_calibrate_spec_roofline(Qwen4Session *s, double *out_base_ms, double *out_gamma_ms) {
    (void)s; (void)out_base_ms; (void)out_gamma_ms;
    return -1;
}

#ifndef QWEN4_CUSTOM_CACHE_HOOKS
Q4_WEAK_HOOK void qwen4_session_set_ws_drafter(Qwen4Session *s, const Qwen4WorkspaceDrafter *d) {
    (void)s;
    (void)d;
}

Q4_WEAK_HOOK void qwen4_session_set_cache_policy(Qwen4Session *s, uint64_t req_salt_id, int64_t now_ms, int64_t ttl_ms, int zdr_mode) {
    (void)s;
    (void)req_salt_id;
    (void)now_ms;
    (void)ttl_ms;
    (void)zdr_mode;
}

Q4_WEAK_HOOK int qwen4_prefix_sweep_expired(Qwen4Session *s, int64_t now_ms) {
    (void)s;
    (void)now_ms;
    return 0;
}

Q4_WEAK_HOOK int qwen4_prefix_save_file(Qwen4Session *s, const int32_t *tokens, int n_tokens, const char *path) {
    (void)s;
    (void)tokens;
    (void)n_tokens;
    (void)path;
    return -1;
}

Q4_WEAK_HOOK int qwen4_prefix_load_bytes(Qwen4Session *s, const uint8_t *data, size_t len, int32_t **out_tokens, int *out_n_tokens) {
    (void)s;
    (void)data;
    (void)len;
    (void)out_tokens;
    (void)out_n_tokens;
    return -1;
}

Q4_WEAK_HOOK int qwen4_prefix_load_mmap(Qwen4Session *s, const char *path, int32_t **out_tokens, int *out_n_tokens) {
    (void)s;
    (void)path;
    (void)out_tokens;
    (void)out_n_tokens;
    return -1;
}
#endif /* QWEN4_CUSTOM_CACHE_HOOKS */

#ifndef QWEN4_CUSTOM_QUERY_MATCH_HOOK
Q4_WEAK_HOOK int qwen4_prefix_query_match(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    (void)s;
    (void)tokens;
    (void)n_tokens;
    return 0;
}
#endif

Q4_WEAK_HOOK void qwen4_prefix_save_from(Qwen4Session *cache_owner, Qwen4Session *src, const int32_t *tokens, int n_tokens) {
    if (!cache_owner || !src || !tokens || n_tokens <= 0) return;
    if (cache_owner == src) {
        qwen4_prefix_save(cache_owner, tokens, n_tokens);
    }
#ifdef QWEN4_HAS_BATCH_SCHEDULER
    else if (qwen4_session_fork_state(cache_owner, src) == 0) {
        qwen4_prefix_save(cache_owner, tokens, n_tokens);
    }
#endif
}

Q4_WEAK_HOOK int qwen4_prefix_restore_into(Qwen4Session *cache_owner, Qwen4Session *dst, const int32_t *tokens, int n_tokens) {
    if (!cache_owner || !dst) return 0;
    if (cache_owner == dst) return qwen4_prefix_restore(cache_owner, tokens, n_tokens);
#ifdef QWEN4_HAS_BATCH_SCHEDULER
    int rest = qwen4_prefix_restore(cache_owner, tokens, n_tokens);
    if (rest > 0 && qwen4_session_fork_state(dst, cache_owner) == 0) return rest;
#endif
    return 0;
}

Q4_WEAK_HOOK void qwen4_prefix_pool_stats(const Qwen4Session *s, Qwen4PrefixPoolStats *out) {
    (void)s;
    if (out) memset(out, 0, sizeof(*out));
}

#ifndef QWEN4_CUSTOM_TIER_HOOKS
Q4_WEAK_HOOK void qwen4_session_set_request_tier(Qwen4Session *s, int request_tier, int local_kv_reserve_percent) {
    (void)s;
    (void)request_tier;
    (void)local_kv_reserve_percent;
}

Q4_WEAK_HOOK void ps_zero_slot_kv_and_act(Qwen4Session *s) {
    if (s) qwen4_session_reset(s);
}
#endif /* QWEN4_CUSTOM_TIER_HOOKS */

#ifndef QWEN4_CUSTOM_HARNESS_HOOKS
Q4_WEAK_HOOK int qwen4_peek_step_signals(const Qwen4Session *s, int32_t close_tok_id, Qwen4StepSignals *out) {
    (void)s; (void)close_tok_id;
    if (out) memset(out, 0, sizeof(*out));
    return -1;
}

Q4_WEAK_HOOK int qwen4_peek_gdn_anatomy(Qwen4Session *s, int reset_history, float *out_eff_rank, float *out_osc_ratio) {
    (void)s; (void)reset_history;
    if (out_eff_rank) *out_eff_rank = 0.0f;
    if (out_osc_ratio) *out_osc_ratio = -1.0f;
    return -1;
}

Q4_WEAK_HOOK int qwen4_harness_ckpt_save(Qwen4Session *s, int slot, int seq_pos) {
    (void)s; (void)slot; (void)seq_pos;
    return -1;
}

Q4_WEAK_HOOK int qwen4_harness_ckpt_restore(Qwen4Session *s, int slot, int *out_seq_pos) {
    (void)s; (void)slot; (void)out_seq_pos;
    return -1;
}

Q4_WEAK_HOOK void qwen4_harness_ckpt_clear(Qwen4Session *s) {
    (void)s;
}
#endif /* QWEN4_CUSTOM_HARNESS_HOOKS */

#ifndef QWEN4_CUSTOM_L3_HOOKS
Q4_WEAK_HOOK void qwen4_session_set_l3_skip_dram(Qwen4Session *s, int skip_dram_kv) {
    (void)s;
    (void)skip_dram_kv;
}

Q4_WEAK_HOOK uint64_t qwen4_session_l3_quant_profile(const Qwen4Session *s) {
    (void)s;
    return 0ULL;
}

Q4_WEAK_HOOK int qwen4_l3_commit_session(Qwen4Session *s, PsionicL3Store *store,
                                         const uint8_t model_sha32[32], uint64_t salt_id,
                                         const uint8_t enc_key32[32], int cache_prompt,
                                         const int32_t *tokens, int n_tokens,
                                         int prev_ckpt_tokens, int is_sys_prefix) {
    (void)s; (void)store; (void)model_sha32; (void)salt_id; (void)enc_key32;
    (void)cache_prompt; (void)tokens; (void)n_tokens; (void)prev_ckpt_tokens; (void)is_sys_prefix;
    return -1;
}

Q4_WEAK_HOOK int qwen4_l3_restore_session(Qwen4Session *s, PsionicL3Store *store,
                                          const uint8_t model_sha32[32], uint64_t salt_id,
                                          const uint8_t enc_key32[32], int cache_prompt,
                                          const int32_t *req_tokens, int req_n_tokens,
                                          int *out_restored_tokens) {
    (void)s; (void)store; (void)model_sha32; (void)salt_id; (void)enc_key32;
    (void)cache_prompt; (void)req_tokens; (void)req_n_tokens;
    if (out_restored_tokens) *out_restored_tokens = 0;
    return -1;
}
#endif /* QWEN4_CUSTOM_L3_HOOKS */

#ifndef QWEN4_CUSTOM_HYBRID_HOOKS
Q4_WEAK_HOOK void qwen4_session_set_hybrid_ckpt_level(Qwen4Session *s, int level) {
    (void)s;
    (void)level;
}

Q4_WEAK_HOOK void qwen4_session_set_next_save_kind(Qwen4Session *s, int is_fork, int is_endpoint) {
    (void)s;
    (void)is_fork;
    (void)is_endpoint;
}

Q4_WEAK_HOOK void qwen4_session_set_load_fence(Qwen4Session *s, PsionicLayerDoneCounter *fence) {
    (void)s;
    (void)fence;
}

Q4_WEAK_HOOK int qwen4_session_drain_load_fence(Qwen4Session *s) {
    (void)s;
    return 0;
}

Q4_WEAK_HOOK Qwen4PrefixLockReceipt qwen4_prefix_lock_matched(Qwen4Session *s, uint64_t salt_id, int cached_tokens) {
    (void)s;
    (void)salt_id;
    (void)cached_tokens;
    Qwen4PrefixLockReceipt out = { 0, -1, 0, 0, 0, 0 };
    return out;
}

Q4_WEAK_HOOK int qwen4_prefix_unlock(Qwen4Session *s, Qwen4PrefixLockReceipt receipt) {
    (void)s;
    (void)receipt;
    return 0;
}
#endif /* QWEN4_CUSTOM_HYBRID_HOOKS */

#ifndef QWEN4_CUSTOM_SGMV_HOOKS
Q4_WEAK_HOOK int qwen4_sgmv_pool_load(Qwen4Session *s, const char *adapter_id,
                                      const char *path, float scale, char *err, size_t err_bytes) {
    return qwen4_session_load_lora(s, path, adapter_id, scale, err, err_bytes);
}

Q4_WEAK_HOOK int qwen4_sgmv_pool_unload(Qwen4Session *s, const char *adapter_id) {
    (void)adapter_id;
    qwen4_session_unload_lora(s);
    return 0;
}

Q4_WEAK_HOOK int qwen4_sgmv_pool_list_warm(Qwen4Session *s, char (*out_ids)[PS_LORA_ID_MAX], int max_out) {
    const char *aid = qwen4_session_active_lora_id(s);
    if (!aid || !aid[0] || max_out <= 0) return 0;
    if (out_ids) snprintf(out_ids[0], PS_LORA_ID_MAX, "%s", aid);
    return 1;
}

Q4_WEAK_HOOK int qwen4_sgmv_pin_slot(Qwen4Session *s, const char *adapter_id, float scale) {
    (void)s; (void)adapter_id; (void)scale;
    return 0;
}

Q4_WEAK_HOOK const char *qwen4_sgmv_slot_adapter_id(const Qwen4Session *s) {
    return qwen4_session_active_lora_id(s);
}

Q4_WEAK_HOOK uint64_t qwen4_cuda_graph_launches_total(const Qwen4Session *s) {
    (void)s;
    return 0ULL;
}

Q4_WEAK_HOOK uint64_t qwen4_cuda_graph_captures_total(const Qwen4Session *s) {
    (void)s;
    return 0ULL;
}
#endif /* QWEN4_CUSTOM_SGMV_HOOKS */

static uint64_t compute_tenant_snap_key_hash(const ServerState *sv, uint64_t salt_id,
                                             const int32_t *tokens, int n_tokens) {
    uint64_t base_h = compute_model_snap_hash(sv) ^ salt_id;
    const char *cid = sv && sv->sess ? qwen4_session_active_cartridge_id(sv->sess) : NULL;
    if (cid && cid[0]) base_h = fnv1a_bytes(base_h, cid, strlen(cid));
    return fnv1a_bytes(base_h, tokens, (size_t)n_tokens * sizeof(int32_t));
}

/* ---- Lock-Free Zero-PII Prometheus Telemetry & ZDR Slot Reset Helpers ---- */

static const int64_t k_q4_isl_bounds[Q4_PROM_ISL_BINS - 1] = {
    64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 1048576
};
static const int64_t k_q4_osl_bounds[Q4_PROM_OSL_BINS - 1] = {
    16, 64, 128, 256, 512, 1024, 2048, 4096, 8192
};
static const double k_q4_ttft_bounds[Q4_PROM_TTFT_BINS - 1] = {
    10.0, 25.0, 50.0, 100.0, 200.0, 350.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0, 10000.0, 30000.0
};
static const double k_q4_itl_bounds[Q4_PROM_ITL_BINS - 1] = {
    5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 45.0, 50.0, 75.0, 100.0, 200.0, 500.0, 1000.0
};
static const double k_q4_e2e_bounds[Q4_PROM_E2E_BINS - 1] = {
    50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 30000.0, 60000.0, 120000.0
};

static void q4_metrics_inc_req(ServerState *sv, int status_idx) {
    if (!sv || status_idx < 0 || status_idx >= 4) return;
    q4_atomic_add_i64(&sv->prom.req_total[status_idx], 1);
}

static void q4_metrics_obs_int_hist(Q4AtomicI64 *bins, Q4AtomicI64 *sum,
                                    const int64_t *bounds, int n_bounds, int64_t val) {
    if (val < 0) val = 0;
    int b = n_bounds;
    for (int i = 0; i < n_bounds; i++) {
        if (val <= bounds[i]) { b = i; break; }
    }
    q4_atomic_add_i64(&bins[b], 1);
    q4_atomic_add_i64(sum, val);
}

static void q4_metrics_obs_ms_hist(Q4AtomicI64 *bins, Q4AtomicI64 *sum_us,
                                   const double *bounds, int n_bounds, double val_ms) {
    if (!(val_ms >= 0.0)) val_ms = 0.0;
    int b = n_bounds;
    for (int i = 0; i < n_bounds; i++) {
        if (val_ms <= bounds[i]) { b = i; break; }
    }
    q4_atomic_add_i64(&bins[b], 1);
    int64_t us = (int64_t)(val_ms * 1000.0 + 0.5);
    if (us > 0) q4_atomic_add_i64(sum_us, us);
}

static void q4_metrics_obs_isl(ServerState *sv, int n_tok) {
    if (!sv || n_tok <= 0) return;
    q4_metrics_obs_int_hist(sv->prom.isl_bins, &sv->prom.isl_sum, k_q4_isl_bounds, Q4_PROM_ISL_BINS - 1, (int64_t)n_tok);
}

static void q4_metrics_obs_osl(ServerState *sv, int n_tok) {
    if (!sv || n_tok < 0) return;
    q4_metrics_obs_int_hist(sv->prom.osl_bins, &sv->prom.osl_sum, k_q4_osl_bounds, Q4_PROM_OSL_BINS - 1, (int64_t)n_tok);
}

static void q4_metrics_obs_ttft_ms(ServerState *sv, double ms) {
    if (!sv) return;
    q4_metrics_obs_ms_hist(sv->prom.ttft_bins, &sv->prom.ttft_sum_us, k_q4_ttft_bounds, Q4_PROM_TTFT_BINS - 1, ms);
}

static void q4_metrics_obs_itl_ms(ServerState *sv, double ms) {
    if (!sv) return;
    q4_metrics_obs_ms_hist(sv->prom.itl_bins, &sv->prom.itl_sum_us, k_q4_itl_bounds, Q4_PROM_ITL_BINS - 1, ms);
}

static void q4_metrics_obs_e2e_ms(ServerState *sv, double ms) {
    if (!sv) return;
    q4_metrics_obs_ms_hist(sv->prom.e2e_bins, &sv->prom.e2e_sum_us, k_q4_e2e_bounds, Q4_PROM_E2E_BINS - 1, ms);
}

static void q4_metrics_obs_prefix_tokens(ServerState *sv, int prompt_toks, int cached_toks, int from_g2) {
    if (!sv || prompt_toks <= 0) return;
    int hit = cached_toks > 0 ? (cached_toks > prompt_toks ? prompt_toks : cached_toks) : 0;
    int miss = prompt_toks - hit;
    if (hit > 0) {
        if (from_g2) q4_atomic_add_i64(&sv->prom.prefix_toks_g2, (int64_t)hit);
        else q4_atomic_add_i64(&sv->prom.prefix_toks_g1, (int64_t)hit);
    }
    if (miss > 0) {
        q4_atomic_add_i64(&sv->prom.prefix_toks_miss, (int64_t)miss);
    }
}

static void q4_metrics_obs_spec_drafter(ServerState *sv, int drafter_idx, int drafted, int accepted, int active_k) {
    if (!sv) return;
    if (active_k >= 0) q4_atomic_store_int(&sv->prom.spec_active_k, active_k);
    if (drafted <= 0) return;
    if (accepted < 0) accepted = 0;
    if (accepted > drafted) accepted = drafted;
    q4_atomic_add_i64(&sv->prom.spec_drafted_total, (int64_t)drafted);
    q4_atomic_add_i64(&sv->prom.spec_accepted_total, (int64_t)accepted);
    if (drafter_idx >= 1 && drafter_idx <= 4) {
        q4_atomic_add_i64(&sv->prom.spec_drafter_drafted[drafter_idx], (int64_t)drafted);
        q4_atomic_add_i64(&sv->prom.spec_drafter_accepted[drafter_idx], (int64_t)accepted);
    }
    if (drafter_idx == 4) {
        int trials = (accepted < drafted) ? (accepted + 1) : drafted;
        if (trials < 1) trials = 1;
        sv->ema_mtp_hits   = 0.85 * sv->ema_mtp_hits + 0.15 * (double)accepted;
        sv->ema_mtp_trials = 0.85 * sv->ema_mtp_trials + 0.15 * (double)trials;
        if (sv->ema_mtp_trials > 1e-6) {
            double est = sv->ema_mtp_hits / sv->ema_mtp_trials;
            if (est < 0.0) est = 0.0;
            if (est > 1.0) est = 1.0;
            sv->ema_accept_mtp = est;
        }
    } else if (drafter_idx == 3) {
        sv->ema_tau_dflash = 0.90 * sv->ema_tau_dflash + 0.10 * (1.0 + (double)accepted);
    }
}

PSIONIC_SEC_UNUSED static void q4_metrics_obs_spec(ServerState *sv, int drafted, int accepted) {
    q4_metrics_obs_spec_drafter(sv, (sv && sv->dflash_ready) ? 3 : 4, drafted, accepted, drafted);
}

#define Q4_NG_AUTH_CAP 65536

static void q4_ng_auth_rebuild_locked(ServerState *sv) {
    if (!sv || !sv->ng_keys || !sv->ng_refs || sv->ng_cap <= 0) return;
    memset(sv->ng_keys, 0, (size_t)(3 * sv->ng_cap) * sizeof(uint64_t));
    memset(sv->ng_refs, 0, (size_t)(3 * sv->ng_cap) * sizeof(uint32_t));
    coax_v_u64 vk = { sv->ng_keys, (int64_t)(3 * sv->ng_cap) };
    coax_v_u32 vr = { sv->ng_refs, (int64_t)(3 * sv->ng_cap) };
    const int32_t *ws_ptr = (sv->ext_flat_tokens && sv->ext_flat_len > 0)
                                ? sv->ext_flat_tokens : sv->ws_drafter.ws_tokens;
    int ws_len = (sv->ext_flat_tokens && sv->ext_flat_len > 0)
                     ? sv->ext_flat_len : sv->ws_drafter.ws_len;
    coax_rv_s32 vws = { ws_ptr, (int64_t)ws_len };
    coax_rv_s32 vse = { sv->ws_drafter.session_tokens, (int64_t)sv->ws_drafter.session_len };
    if (ws_ptr && ws_len > 3) {
        (void)q4_ngram_index_span(vws, vse, 0, ws_len, true, vk, vr, sv->ng_cap);
    }
    if (sv->ws_drafter.session_tokens && sv->ws_drafter.session_len > 3) {
        (void)q4_ngram_index_span(vse, vws, 0, sv->ws_drafter.session_len, false, vk, vr, sv->ng_cap);
    }
}

static int q4_ng_auth_propose_locked(const ServerState *sv,
                                     const int32_t *ctx_tokens,
                                     int n_ctx,
                                     int max_k,
                                     int32_t *out_draft,
                                     int *out_unique) {
    if (out_unique) *out_unique = 0;
    if (!sv || !sv->ng_keys || !sv->ng_refs || sv->ng_cap <= 0 || !ctx_tokens || n_ctx < 3 || !out_draft || max_k < 1) {
        return 0;
    }
    if (max_k > 8) max_k = 8;
    const int32_t *ws_ptr = (sv->ext_flat_tokens && sv->ext_flat_len > 0)
                                ? sv->ext_flat_tokens : sv->ws_drafter.ws_tokens;
    int ws_len = (sv->ext_flat_tokens && sv->ext_flat_len > 0)
                     ? sv->ext_flat_len : sv->ws_drafter.ws_len;
    coax_rv_s32 vctx = { ctx_tokens, (int64_t)n_ctx };
    coax_rv_s32 vws  = { ws_ptr, (int64_t)ws_len };
    coax_rv_u64 vk   = { sv->ng_keys, (int64_t)(3 * sv->ng_cap) };
    coax_rv_u32 vr   = { sv->ng_refs, (int64_t)(3 * sv->ng_cap) };
    coax_v_s32  vout = { out_draft, (int64_t)max_k };
    coax_t_Q4NgramProposal prop = q4_ngram_propose(vctx, vws, vk, vr, sv->ng_cap, max_k, true, vout);
    if (prop.status == COAX_Q4NgramStatus_ok && prop.count > 0) {
        if (out_unique) *out_unique = prop.unique ? 1 : 0;
        return (int)prop.count;
    }
    return 0;
}

static void q4_ext_corpus_rebuild_locked(ServerState *sv) {
    if (!sv) return;
    int tot_packed = 0, tot_toks = 0, tot_docs = 0;
    for (int i = 0; i < Q4_MAX_EXT_CORPORA; i++) {
        if (sv->ext_corpora[i].used) {
            tot_packed += sv->ext_corpora[i].packed_len;
            tot_toks   += sv->ext_corpora[i].token_count;
            tot_docs   += sv->ext_corpora[i].documents;
        }
    }
    int32_t *nflat = NULL;
    if (tot_packed > 0) {
        nflat = (int32_t *)malloc((size_t)tot_packed * sizeof(int32_t));
        if (nflat) {
            int wp = 0;
            for (int i = 0; i < Q4_MAX_EXT_CORPORA; i++) {
                if (sv->ext_corpora[i].used && sv->ext_corpora[i].packed_tokens && sv->ext_corpora[i].packed_len > 0) {
                    memcpy(nflat + wp, sv->ext_corpora[i].packed_tokens,
                           (size_t)sv->ext_corpora[i].packed_len * sizeof(int32_t));
                    wp += sv->ext_corpora[i].packed_len;
                }
            }
            tot_packed = wp;
        } else {
            tot_packed = 0;
        }
    }
    if (sv->ext_flat_tokens) {
        if (sv->zdr_mode && sv->ext_flat_len > 0) {
            psionic_secure_zero(sv->ext_flat_tokens, (size_t)sv->ext_flat_len * sizeof(int32_t));
        }
        free(sv->ext_flat_tokens);
    }
    sv->ext_flat_tokens  = nflat;
    sv->ext_flat_len     = tot_packed;
    sv->ext_total_tokens = tot_toks;
    sv->ext_total_docs   = tot_docs;

    /* Mirror tail <= 262,144 tokens into ws_drafter.ws_tokens so session SuffixDrafter + DFlash2 stay warm! */
    if (sv->ws_drafter.ws_tokens && sv->ws_drafter.tab4 && sv->ws_drafter.tab3) {
        if (nflat && tot_packed > 0) {
            int copy_n = (tot_packed > QWEN4_WS_DRAFTER_MAX_TOKENS) ? QWEN4_WS_DRAFTER_MAX_TOKENS : tot_packed;
            const int32_t *src = nflat + (tot_packed - copy_n);
            memcpy(sv->ws_drafter.ws_tokens, src, (size_t)copy_n * sizeof(int32_t));
            sv->ws_drafter.ws_len   = copy_n;
            sv->ws_drafter.ws_files = tot_docs;
        } else {
            sv->ws_drafter.ws_len   = 0;
            sv->ws_drafter.ws_files = 0;
        }
        qwen4_ws_drafter_rebuild_all(&sv->ws_drafter);
    }
    q4_atomic_store_int(&sv->ws_files, tot_docs);
    q4_atomic_store_int(&sv->ws_tokens, tot_toks);
    q4_ng_auth_rebuild_locked(sv);
}

static void q4_corpus_commit_job_locked(ServerState *sv) {
    if (!sv) return;
    q4_mutex_lock(&sv->corpus_mu);
    Q4CorpusLoadJob *job = sv->corpus_pending;
    if (!job || sv->corpus_committed) {
        q4_mutex_unlock(&sv->corpus_mu);
        return;
    }
    int do_rebuild = 0;
    if (job->http_status == 200) {
        int slot = -1;
        int free_slot = -1;
        int other_toks = 0;
        for (int i = 0; i < Q4_MAX_EXT_CORPORA; i++) {
            if (sv->ext_corpora[i].used) {
                if (strcmp(sv->ext_corpora[i].corpus_id, job->corpus_id) == 0) {
                    slot = i;
                } else {
                    other_toks += sv->ext_corpora[i].token_count;
                }
            } else if (free_slot < 0) {
                free_slot = i;
            }
        }
        if (slot < 0) slot = free_slot;
        int cap = (sv->corpus_max_tokens > 0) ? sv->corpus_max_tokens : Q4_DEFAULT_CORPUS_MAX_TOKS;
        if (slot < 0) {
            job->http_status = 400;
            snprintf(job->err_msg, sizeof(job->err_msg), "maximum number of named external corpora (%d) reached", Q4_MAX_EXT_CORPORA);
        } else if (other_toks + job->loaded_tokens > cap) {
            job->http_status = 400;
            snprintf(job->err_msg, sizeof(job->err_msg), "external corpus exceeds server --corpus-max-tokens budget (%d)", cap);
        } else {
            if (sv->ext_corpora[slot].used && sv->ext_corpora[slot].packed_tokens) {
                if (sv->zdr_mode && sv->ext_corpora[slot].packed_len > 0) {
                    psionic_secure_zero(sv->ext_corpora[slot].packed_tokens,
                                        (size_t)sv->ext_corpora[slot].packed_len * sizeof(int32_t));
                }
                if (sv->zdr_mode && sv->ext_corpora[slot].packed_tokens && sv->ext_corpora[slot].packed_len > 0) {
                    psionic_secure_zero(sv->ext_corpora[slot].packed_tokens,
                                        (size_t)sv->ext_corpora[slot].packed_len * sizeof(int32_t));
                }
                free(sv->ext_corpora[slot].packed_tokens);
            }
            sv->ext_corpora[slot].used = 1;
            snprintf(sv->ext_corpora[slot].corpus_id, sizeof(sv->ext_corpora[slot].corpus_id), "%s", job->corpus_id);
            sv->ext_corpora[slot].packed_tokens = job->packed_tokens;
            sv->ext_corpora[slot].packed_len    = job->packed_len;
            sv->ext_corpora[slot].token_count   = job->loaded_tokens;
            sv->ext_corpora[slot].documents     = job->docs_loaded;
            job->packed_tokens = NULL;
            do_rebuild = 1;
        }
    }
    sv->corpus_committed = 1;
    q4_atomic_store_int(&sv->corpus_stage_ready, 0);
#ifdef _WIN32
    WakeAllConditionVariable(&sv->corpus_cv);
#else
    pthread_cond_broadcast(&sv->corpus_cv);
#endif
    q4_mutex_unlock(&sv->corpus_mu);
    if (do_rebuild) {
        q4_ext_corpus_rebuild_locked(sv);
    }
}

static inline void q4_corpus_poll_commit_locked(ServerState *sv) {
    if (sv && q4_atomic_load_int(&sv->corpus_stage_ready) != 0) {
        q4_corpus_commit_job_locked(sv);
    }
}

static void q4_refresh_pool_snaps_locked(ServerState *sv) {
    if (!sv || !sv->sess) return;
    Qwen4PrefixPoolStats pps;
    qwen4_prefix_pool_stats(sv->sess, &pps);
    q4_atomic_store_i64(&sv->g1_used_bytes_snap, pps.g1_used_mb * 1024LL * 1024LL);
    q4_atomic_store_i64(&sv->g2_used_bytes_snap, pps.g2_used_mb * 1024LL * 1024LL);
    q4_atomic_store_i64(&sv->pool_zdr_zeroings_snap, (int64_t)pps.zdr_zeroings);
}

PSIONIC_SEC_UNUSED static void q4_reset_slot_session(ServerState *sv, Qwen4Session *ss) {
    if (!ss) return;
    (void)qwen4_sgmv_pin_slot(ss, "", 1.0f);
    if (sv && sv->zdr_mode) {
        qwen4_session_set_cache_policy(ss, 0, wall_epoch_ms(), 0, 1);
        ps_zero_slot_kv_and_act(ss);
        q4_atomic_add_i64(&sv->slot_zdr_zeroings, 1);
        qwen4_session_set_cache_policy(ss, 0, wall_epoch_ms(), 0, 0);
        qwen4_session_reset(ss);
        qwen4_session_set_cache_policy(ss, 0, wall_epoch_ms(), 0, 1);
    } else {
        qwen4_session_reset(ss);
    }
}

PSIONIC_SEC_UNUSED static void q4_recover_slot_after_gpu_error_locked(ServerState *sv, Qwen4Session *ss) {
#ifdef __APPLE__
    (void)pm_recover_queue();
#endif
    if (ss) q4_reset_slot_session(sv, ss);
}

PSIONIC_SEC_UNUSED static void q4_emit_sse_failed(int fd, int is_responses, const char *req_id, const char *msg) {
    const char *m = (msg && msg[0]) ? msg : "GPU command buffer execution failed";
    const char *rid = (req_id && req_id[0]) ? req_id : "resp-0";
    Buf eb = {0};
    if (is_responses) {
        buf_adds(&eb, "{\"type\":\"response.failed\",\"response\":{\"id\":");
        buf_add_json_str(&eb, rid, strlen(rid));
        buf_adds(&eb, ",\"object\":\"response\",\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":");
        buf_add_json_str(&eb, m, strlen(m));
        buf_adds(&eb, "}}}");
        send_sse_event(fd, "response.failed", eb.data ? eb.data : "{}");
    } else {
        buf_adds(&eb, "{\"error\":{\"message\":");
        buf_add_json_str(&eb, m, strlen(m));
        buf_adds(&eb, ",\"type\":\"server_error\"}}");
        send_sse_event(fd, "error", eb.data ? eb.data : "{}");
    }
    (void)q4_async_sse_finish_and_stop(fd, 0);
    buf_free(&eb);
}

static void apply_request_tenant_policy_locked(ServerState *sv, const PsionicTenantCtx *tc, int64_t req_now_ms) {
    if (!sv || !tc) return;
    int64_t ttl_ms = (sv->cache_ttl_sec > 0) ? ((int64_t)sv->cache_ttl_sec * 1000LL) : 0LL;
    uint64_t eff_salt = q4_mix_profile_salt(sv, tc->salt_id);
    qwen4_session_set_cache_policy(sv->sess, eff_salt, req_now_ms, ttl_ms, sv->zdr_mode);
    qwen4_session_set_request_tier(sv->sess, tc->request_tier, sv->local_kv_reserve_percent);
    qwen4_session_set_hybrid_ckpt_level(sv->sess, sv->hybrid_ckpt_level);
    (void)qwen4_prefix_sweep_expired(sv->sess, req_now_ms);
    if ((sv->ws_drafter_expires_ms > 0 && req_now_ms >= sv->ws_drafter_expires_ms) ||
        sv->ws_drafter_salt_id != eff_salt) {
        qwen4_ws_drafter_clear_session_secure(&sv->ws_drafter);
    }
    sv->ws_drafter_salt_id = eff_salt;
    sv->ws_drafter_expires_ms = (ttl_ms > 0 && req_now_ms > 0) ? (req_now_ms + ttl_ms) : 0;
}

static int write_snap_file_atomic_for_tenant(const ServerState *sv, const PsionicTenantCtx *tc_opt,
                                             const int32_t *tokens, int n_tokens, const char *path) {
    if (!sv || sv->zdr_mode || !tokens || n_tokens <= 0 || !path || !path[0]) return -1;

    PsionicTenantCtx def_tc;
    memset(&def_tc, 0, sizeof(def_tc));
    const PsionicTenantCtx *tc = tc_opt;
    if (!tc) {
        if (psionic_derive_tenant_from_parts(sv->cache_master_key, "", "", &def_tc) != 0) return -1;
        tc = &def_tc;
    }

    if (sv->encrypt_disk_cache) {
        char raw_stage[768];
#ifdef _WIN32
        int pid_num = (int)GetCurrentProcessId();
#else
        int pid_num = (int)getpid();
#endif
        snprintf(raw_stage, sizeof(raw_stage), "%s.raw.%d", path, pid_num);
        if (qwen4_prefix_save_file(sv->sess, tokens, n_tokens, raw_stage) == 0) {
            int s_rc = psionic_seal_file_v2(raw_stage, path, tc->enc_key, tc->salt_id);
            psionic_wipe_and_unlink(raw_stage);
            psionic_secure_zero(&def_tc, sizeof(def_tc));
            return s_rc;
        }
        psionic_wipe_and_unlink(raw_stage);

        size_t plain_len = sizeof(Q4DiskSnapHdr) + (size_t)n_tokens * sizeof(int32_t);
        uint8_t *plain_buf = (uint8_t *)malloc(plain_len);
        if (!plain_buf) {
            psionic_secure_zero(&def_tc, sizeof(def_tc));
            return -1;
        }
        Q4DiskSnapHdr hdr;
        memset(&hdr, 0, sizeof(hdr));
        memcpy(hdr.magic, Q4_DISK_SNAP_MAGIC, 8);
        hdr.version = Q4_DISK_SNAP_VERSION;
        hdr.n_tokens = (uint32_t)n_tokens;
        hdr.model_hash = compute_model_snap_hash(sv);
        hdr.tokens_hash = fnv1a_bytes(14695981039346656037ULL, tokens, (size_t)n_tokens * sizeof(int32_t));
        memcpy(plain_buf, &hdr, sizeof(hdr));
        memcpy(plain_buf + sizeof(hdr), tokens, (size_t)n_tokens * sizeof(int32_t));

        int s_rc = psionic_seal_buf_to_file_v2(plain_buf, plain_len, path, tc->enc_key, tc->salt_id);
        psionic_secure_zero(plain_buf, plain_len);
        free(plain_buf);
        psionic_secure_zero(&def_tc, sizeof(def_tc));
        return s_rc;
    }

    psionic_secure_zero(&def_tc, sizeof(def_tc));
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
    FILE *fp = psionic_fopen_0600_write(tmp_path);
    if (!fp) return -1;

    Q4DiskSnapHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, Q4_DISK_SNAP_MAGIC, 8);
    hdr.version = Q4_DISK_SNAP_VERSION;
    hdr.n_tokens = (uint32_t)n_tokens;
    hdr.model_hash = compute_model_snap_hash(sv);
    hdr.tokens_hash = fnv1a_bytes(14695981039346656037ULL, tokens, (size_t)n_tokens * sizeof(int32_t));

    size_t ok1 = fwrite(&hdr, sizeof(hdr), 1, fp);
    size_t ok2 = fwrite(tokens, sizeof(int32_t), (size_t)n_tokens, fp);
    fclose(fp);
    if (ok1 != 1 || ok2 != (size_t)n_tokens) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifdef _WIN32
    (void)remove(path);
#endif
    if (rename(tmp_path, path) != 0) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifndef _WIN32
    (void)chmod(path, 0600);
#endif
    return 0;
}

#ifndef _WIN32
static void prune_prefix_cache_dir_lru(const char *dir, const char *keep_path, int max_files) {
    if (!dir || !dir[0] || max_files <= 0) return;
    DIR *dp = opendir(dir);
    if (!dp) return;
    typedef struct {
        char path[640];
        time_t mtime;
    } PrefixEntry;
    PrefixEntry *entries = NULL;
    size_t count = 0, cap = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        const char *name = de->d_name;
        size_t nlen = strlen(name);
        if (nlen <= 11 || strncmp(name, "prefix-", 7) != 0) continue;
        if (strcmp(name + nlen - 4, ".q4p") != 0) continue;
        if (strcmp(name, "prefix-latest.q4p") == 0) continue;
        char full[640];
        int nw = snprintf(full, sizeof(full), "%s/%s", dir, name);
        if (nw <= 0 || (size_t)nw >= sizeof(full)) continue;
        if (keep_path && strcmp(full, keep_path) == 0) continue;
        struct stat st;
        if (stat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (count == cap) {
            size_t ncap = cap ? cap * 2 : 16;
            PrefixEntry *ne = (PrefixEntry *)realloc(entries, ncap * sizeof(PrefixEntry));
            if (!ne) break;
            entries = ne;
            cap = ncap;
        }
        snprintf(entries[count].path, sizeof(entries[count].path), "%s", full);
        entries[count].mtime = st.st_mtime;
        count++;
    }
    closedir(dp);
    /* Keep at most max_files total (including keep_path if present). */
    size_t budget = (keep_path && keep_path[0]) ? (size_t)(max_files - 1) : (size_t)max_files;
    if (count > budget) {
        /* Selection-sort oldest first and unlink excess. */
        size_t to_evict = count - budget;
        for (size_t i = 0; i < to_evict; i++) {
            size_t oldest = i;
            for (size_t j = i + 1; j < count; j++) {
                if (entries[j].mtime < entries[oldest].mtime) oldest = j;
            }
            if (oldest != i) {
                PrefixEntry tmp = entries[i];
                entries[i] = entries[oldest];
                entries[oldest] = tmp;
            }
            (void)unlink(entries[i].path);
        }
    }
    free(entries);
}
#endif

static int persist_prefix_snapshot_for_tenant(const ServerState *sv, const PsionicTenantCtx *tc_opt,
                                              const int32_t *tokens, int n_tokens) {
    if (!sv || sv->zdr_mode || !tokens || n_tokens <= 0) return -1;
    PsionicTenantCtx def_tc;
    memset(&def_tc, 0, sizeof(def_tc));
    const PsionicTenantCtx *tc = tc_opt;
    if (!tc) {
        if (psionic_derive_tenant_from_parts(sv->cache_master_key, "", "", &def_tc) != 0) return -1;
        tc = &def_tc;
    }

    int wrote = 0;
    if (sv->prefix_snapshot_save && sv->prefix_snapshot_save[0]) {
        if (write_snap_file_atomic_for_tenant(sv, tc, tokens, n_tokens, sv->prefix_snapshot_save) == 0) wrote = 1;
    }
    if (sv->prefix_cache_dir[0]) {
        ensure_dir_recursive(sv->prefix_cache_dir);
        uint64_t th = compute_tenant_snap_key_hash(sv, tc->salt_id, tokens, n_tokens);
        char keyed[640], latest[640];
        snprintf(keyed, sizeof(keyed), "%s/prefix-%016" PRIx64 ".q4p", sv->prefix_cache_dir, th);
        int keyed_ok = 0;
        struct stat kst;
        if (stat(keyed, &kst) == 0 && kst.st_size > 0) {
            keyed_ok = 1;
            wrote = 1;
        } else if (write_snap_file_atomic_for_tenant(sv, tc, tokens, n_tokens, keyed) == 0) {
            keyed_ok = 1;
            wrote = 1;
        }
        if (keyed_ok && !tc->has_explicit_tenant) {
            snprintf(latest, sizeof(latest), "%s/prefix-latest.q4p", sv->prefix_cache_dir);
#ifndef _WIN32
            char latest_tmp[680];
            snprintf(latest_tmp, sizeof(latest_tmp), "%s.lnk.%d", latest, (int)getpid());
            (void)unlink(latest_tmp);
            if (link(keyed, latest_tmp) == 0) {
                if (rename(latest_tmp, latest) != 0) {
                    (void)unlink(latest_tmp);
                    (void)write_snap_file_atomic_for_tenant(sv, tc, tokens, n_tokens, latest);
                }
            } else {
                (void)write_snap_file_atomic_for_tenant(sv, tc, tokens, n_tokens, latest);
            }
#else
            (void)write_snap_file_atomic_for_tenant(sv, tc, tokens, n_tokens, latest);
#endif
        }
#ifndef _WIN32
        prune_prefix_cache_dir_lru(sv->prefix_cache_dir, keyed_ok ? keyed : NULL, 8);
#endif
    }
    psionic_secure_zero(&def_tc, sizeof(def_tc));
    return wrote ? 0 : -1;
}

static int load_prefix_snapshot_bytes_inner(ServerState *sv, const uint8_t *mapped, size_t map_len,
                                            int *out_loaded_tokens) {
    if (!sv || !sv->sess || !mapped || map_len == 0) return -1;

    {
        int32_t *ext_toks = NULL;
        int ext_n = 0;
        if (qwen4_prefix_load_bytes(sv->sess, mapped, map_len, &ext_toks, &ext_n) == 0 && ext_n > 0) {
            if (ext_toks) {
                qwen4_ws_drafter_ingest_session(&sv->ws_drafter, ext_toks, ext_n);
                psionic_secure_zero(ext_toks, (size_t)ext_n * sizeof(int32_t));
                free(ext_toks);
            }
            if (out_loaded_tokens) *out_loaded_tokens = ext_n;
            return 0;
        }
    }

    if (map_len < sizeof(Q4DiskSnapHdr)) return -1;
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
                return 0;
            }
        }
    }
    return -1;
}

static int load_prefix_snapshot_for_tenant(ServerState *sv, const PsionicTenantCtx *tc_opt,
                                           const char *path, int *out_loaded_tokens) {
    if (out_loaded_tokens) *out_loaded_tokens = 0;
    if (!sv || sv->zdr_mode || !sv->sess || !path || !path[0]) return -1;

    PsionicTenantCtx def_tc;
    memset(&def_tc, 0, sizeof(def_tc));
    const PsionicTenantCtx *tc = tc_opt;
    if (!tc) {
        if (psionic_derive_tenant_from_parts(sv->cache_master_key, "", "", &def_tc) != 0) return -1;
        tc = &def_tc;
    }

    int is_enc = psionic_file_has_enc_v2_magic(path);
    if (sv->encrypt_disk_cache || is_enc) {
        if (!is_enc) {
            psionic_secure_zero(&def_tc, sizeof(def_tc));
            return -1;
        }
        uint8_t *plain_buf = NULL;
        size_t plain_len = 0;
        if (psionic_open_file_v2_to_buf(path, tc->enc_key, tc->salt_id, &plain_buf, &plain_len) != 0) {
            psionic_secure_zero(&def_tc, sizeof(def_tc));
            return -1;
        }
        int rc = load_prefix_snapshot_bytes_inner(sv, plain_buf, plain_len, out_loaded_tokens);
        psionic_secure_zero(plain_buf, plain_len);
        free(plain_buf);
        psionic_secure_zero(&def_tc, sizeof(def_tc));
        return rc;
    }
    psionic_secure_zero(&def_tc, sizeof(def_tc));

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

    int rc = load_prefix_snapshot_bytes_inner(sv, mapped, map_len, out_loaded_tokens);

#ifdef _WIN32
    free((void *)mapped);
#else
    munmap((void *)raw_map, map_len);
#endif
    return rc;
}

PSIONIC_SEC_UNUSED static int load_prefix_snapshot_mmap(ServerState *sv, const char *path, int *out_loaded_tokens) {
    if (!sv) return -1;
    PsionicTenantCtx def_tc;
    if (psionic_derive_tenant_from_parts(sv->cache_master_key, "", "", &def_tc) != 0) return -1;
    apply_request_tenant_policy_locked(sv, &def_tc, wall_epoch_ms());
    int rc = load_prefix_snapshot_for_tenant(sv, &def_tc, path, out_loaded_tokens);
    psionic_secure_zero(&def_tc, sizeof(def_tc));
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

PSIONIC_SEC_UNUSED static int find_cacheable_turn_prefix_len(const int32_t *ids, int n_ids) {
    if (!ids || n_ids < 64) return 0;
    int lo = n_ids - 16;
    if (lo < 64) lo = 64;
    for (int i = n_ids - 1; i >= lo; i--) {
        if (ids[i] == QWEN4_TOK_IM_END) {
            int end = i + 1;
            if (end < n_ids && ids[end] == 198) end++;
            return (end < n_ids) ? end : 0;
        }
    }
    return 0;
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

static void q4_derive_request_tenant_ctx(ServerState *sv,
                                         const char *hdr, size_t hdr_len,
                                         const char *body, const char *end,
                                         PsionicTenantCtx *out_tc) {
    char *body_cache_salt = js_get_str_alloc(body, end, "cache_salt");
    char *req_model_str = js_get_str_alloc(body, end, "model");
    int req_tier = psionic_classify_request_tier(sv->host_request_tier, hdr, hdr_len);
    int is_priv = psionic_request_is_private(hdr, hdr_len, req_model_str);
    free(req_model_str);
    char tier_hdr_chk[32] = {0};
    int has_tier_hdr = (hdr && hdr_len > 0 &&
                        psionic_extract_http_header(hdr, hdr_len, "X-Mesh-Request-Tier", tier_hdr_chk, sizeof(tier_hdr_chk)));
    if (sv->scoped_tier_isolation || is_priv || has_tier_hdr || req_tier != PSIONIC_REQ_TIER_LOCAL) {
        (void)psionic_derive_scoped_tenant_from_http(sv->cache_master_key, hdr, hdr_len, body_cache_salt,
                                                     sv->membership_scope_id, req_tier, is_priv, out_tc);
    } else {
        (void)psionic_derive_tenant_from_http(sv->cache_master_key, hdr, hdr_len, body_cache_salt, out_tc);
        out_tc->request_tier = req_tier;
        out_tc->private_flag = 0;
    }
    out_tc->salt_id = q4_mix_profile_salt(sv, out_tc->salt_id);
    if (body_cache_salt) {
        psionic_secure_zero(body_cache_salt, strlen(body_cache_salt));
        free(body_cache_salt);
    }
}

static void q4_flush_responses_assistant_turn(Buf *out_msgs, int *io_count,
                                              int *io_active, int *io_has_msg,
                                              Buf *pend_reason, Buf *pend_content_json,
                                              Buf *pend_tcs, int *io_tc_count) {
    if (!*io_active) return;
    if ((*io_count)++ > 0) buf_adds(out_msgs, ",");
    buf_adds(out_msgs, "{\"role\":\"assistant\",\"content\":");
    int content_is_empty_str = (*io_has_msg && pend_content_json->len == 2u &&
                                memcmp(pend_content_json->data, "\"\"", 2u) == 0);
    if (*io_tc_count > 0 && (!*io_has_msg || content_is_empty_str)) {
        buf_adds(out_msgs, "null");
    } else if (*io_has_msg && pend_content_json->len > 0) {
        buf_add(out_msgs, pend_content_json->data, pend_content_json->len);
    } else {
        buf_adds(out_msgs, "\"\"");
    }
    if (pend_reason->len > 0) {
        buf_adds(out_msgs, ",\"reasoning_content\":");
        buf_add_json_str(out_msgs, pend_reason->data, pend_reason->len);
    }
    if (*io_tc_count > 0 && pend_tcs->len > 0) {
        buf_adds(out_msgs, ",\"tool_calls\":[");
        buf_add(out_msgs, pend_tcs->data, pend_tcs->len);
        buf_adds(out_msgs, "]");
    }
    buf_adds(out_msgs, "}");
    *io_active = 0;
    *io_has_msg = 0;
    pend_reason->len = 0;
    pend_content_json->len = 0;
    pend_tcs->len = 0;
    *io_tc_count = 0;
}

/* Converts OpenAI `/v1/responses` request (`instructions`, `input`, `tools`, or pre-expanded `ex_opt`)
   into canonical chat `messages` + `tools`, coalescing contiguous assistant blocks (`reasoning` +
   optional `message(role="assistant")` + consecutive `function_call`s) into a single assistant turn. */
static int convert_responses_request_ex(const char *body, const char *body_end,
                                        const Q4ExpandedResponsesReq *ex_opt,
                                        Buf *out_msgs, Buf *out_tools, ImageList *imgs,
                                        char *err, size_t err_cap) {
    buf_adds(out_msgs, "[");
    int count = 0;

    if (ex_opt) {
        if (ex_opt->effective_instructions && ex_opt->effective_instructions_len > 0) {
            buf_adds(out_msgs, "{\"role\":\"system\",\"content\":");
            buf_add_json_str(out_msgs, ex_opt->effective_instructions, ex_opt->effective_instructions_len);
            buf_adds(out_msgs, "}");
            count++;
        }
    } else {
        char *instr = js_get_str_alloc(body, body_end, "instructions");
        if (instr && instr[0]) {
            buf_adds(out_msgs, "{\"role\":\"system\",\"content\":");
            buf_add_json_str(out_msgs, instr, strlen(instr));
            buf_adds(out_msgs, "}");
            count++;
        }
        free(instr);
    }

    const char *in0 = NULL, *in1 = NULL;
    if (ex_opt && ex_opt->expanded_input_json.data && ex_opt->expanded_input_json.len > 0) {
        in0 = ex_opt->expanded_input_json.data;
        in1 = in0 + ex_opt->expanded_input_json.len;
    } else if (!js_obj_get(body, body_end, "input", &in0, &in1)) {
        snprintf(err, err_cap, "missing required field 'input'");
        return -1;
    }
    in0 = js_skip_ws(in0, in1);
    if (in0 < in1 && *in0 == '"') {
        if (count++ > 0) buf_adds(out_msgs, ",");
        buf_adds(out_msgs, "{\"role\":\"user\",\"content\":");
        buf_add(out_msgs, in0, (size_t)(in1 - in0));
        buf_adds(out_msgs, "}");
    } else if (in0 < in1 && *in0 == '[') {
        const char *p = in0 + 1;
        int pend_active = 0, pend_has_msg = 0, pend_tc_count = 0;
        Buf pend_reason = {0}, pend_content = {0}, pend_tcs = {0};
        while (p < in1) {
            p = js_skip_ws(p, in1);
            if (p >= in1 || *p == ']') break;
            const char *el_end = js_skip_value(p, in1);
            if (!el_end || *p != '{') {
                buf_free(&pend_reason); buf_free(&pend_content); buf_free(&pend_tcs);
                snprintf(err, err_cap, "invalid input item");
                return -1;
            }
            char *tp = js_get_str_alloc(p, el_end, "type");
            if (tp && strcmp(tp, "reasoning") == 0) {
                if (pend_has_msg || pend_tc_count > 0) {
                    q4_flush_responses_assistant_turn(out_msgs, &count, &pend_active, &pend_has_msg,
                                                      &pend_reason, &pend_content, &pend_tcs, &pend_tc_count);
                }
                pend_active = 1;
                const char *s0 = NULL, *s1 = NULL;
                int got_summary = 0;
                if (js_obj_get(p, el_end, "summary", &s0, &s1)) {
                    s0 = js_skip_ws(s0, s1);
                    if (s0 < s1 && *s0 == '[') {
                        const char *sp_cur = s0 + 1;
                        while (sp_cur < s1) {
                            sp_cur = js_skip_ws(sp_cur, s1);
                            if (sp_cur >= s1 || *sp_cur == ']') break;
                            const char *se = js_skip_value(sp_cur, s1);
                            if (!se) break;
                            if (*sp_cur == '{') {
                                char *st = js_get_str_alloc(sp_cur, se, "text");
                                if (st) { buf_adds(&pend_reason, st); got_summary = 1; free(st); }
                            }
                            sp_cur = js_skip_ws(se, s1);
                            if (sp_cur < s1 && *sp_cur == ',') sp_cur++;
                        }
                    }
                }
                if (!got_summary && js_obj_get(p, el_end, "content", &s0, &s1)) {
                    s0 = js_skip_ws(s0, s1);
                    if (s0 < s1 && *s0 == '[') {
                        const char *sp_cur = s0 + 1;
                        while (sp_cur < s1) {
                            sp_cur = js_skip_ws(sp_cur, s1);
                            if (sp_cur >= s1 || *sp_cur == ']') break;
                            const char *se = js_skip_value(sp_cur, s1);
                            if (!se) break;
                            if (*sp_cur == '{') {
                                char *st = js_get_str_alloc(sp_cur, se, "text");
                                if (st) { buf_adds(&pend_reason, st); got_summary = 1; free(st); }
                            }
                            sp_cur = js_skip_ws(se, s1);
                            if (sp_cur < s1 && *sp_cur == ',') sp_cur++;
                        }
                    }
                }
                if (!got_summary) {
                    char *rt = js_get_str_alloc(p, el_end, "text");
                    if (rt) { buf_adds(&pend_reason, rt); free(rt); }
                }
            } else if (tp && (strcmp(tp, "function_call_output") == 0 || strcmp(tp, "custom_tool_call_output") == 0)) {
                q4_flush_responses_assistant_turn(out_msgs, &count, &pend_active, &pend_has_msg,
                                                  &pend_reason, &pend_content, &pend_tcs, &pend_tc_count);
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
                if (js_obj_get(p, el_end, "output", &ov0, &ov1)) {
                    ov0 = js_skip_ws(ov0, ov1);
                    if (ov0 < ov1 && *ov0 == '"') buf_add(out_msgs, ov0, (size_t)(ov1 - ov0));
                    else if (ov0 < ov1 && *ov0 == '[') {
                        if (normalize_content_field(ov0, ov1, out_msgs, imgs, err, err_cap) != 0) {
                            free(cid); free(tp);
                            buf_free(&pend_reason); buf_free(&pend_content); buf_free(&pend_tcs);
                            return -1;
                        }
                    } else buf_adds(out_msgs, "\"\"");
                } else {
                    buf_adds(out_msgs, "\"\"");
                }
                buf_adds(out_msgs, "}");
                free(cid);
            } else if (tp && (strcmp(tp, "function_call") == 0 || strcmp(tp, "custom_tool_call") == 0)) {
                char *cid = js_get_str_alloc(p, el_end, "call_id");
                if (!cid) cid = js_get_str_alloc(p, el_end, "id");
                char *fn_name = js_get_str_alloc(p, el_end, "name");
                char *fn_args = js_get_str_alloc(p, el_end, "arguments");
                if (!fn_args && strcmp(tp, "custom_tool_call") == 0) {
                    fn_args = js_get_str_alloc(p, el_end, "input");
                }
                pend_active = 1;
                if (pend_tc_count++ > 0) buf_adds(&pend_tcs, ",");
                buf_adds(&pend_tcs, "{");
                if (cid && cid[0]) {
                    buf_adds(&pend_tcs, "\"id\":");
                    buf_add_json_str(&pend_tcs, cid, strlen(cid));
                    buf_adds(&pend_tcs, ",");
                }
                buf_adds(&pend_tcs, "\"type\":\"function\",\"function\":{\"name\":");
                buf_add_json_str(&pend_tcs, fn_name ? fn_name : "", fn_name ? strlen(fn_name) : 0);
                buf_adds(&pend_tcs, ",\"arguments\":");
                buf_add_json_str(&pend_tcs, fn_args ? fn_args : "{}", fn_args ? strlen(fn_args) : 2);
                buf_adds(&pend_tcs, "}}");
                free(cid); free(fn_name); free(fn_args);
            } else {
                char *role = js_get_str_alloc(p, el_end, "role");
                const char *cv0 = NULL, *cv1 = NULL;
                if (role && strcmp(role, "assistant") == 0) {
                    if (pend_has_msg || pend_tc_count > 0) {
                        q4_flush_responses_assistant_turn(out_msgs, &count, &pend_active, &pend_has_msg,
                                                          &pend_reason, &pend_content, &pend_tcs, &pend_tc_count);
                    }
                    pend_content.len = 0;
                    if (js_obj_get(p, el_end, "content", &cv0, &cv1)) {
                        if (normalize_content_field(cv0, cv1, &pend_content, imgs, err, err_cap) != 0) {
                            free(role); free(tp);
                            buf_free(&pend_reason); buf_free(&pend_content); buf_free(&pend_tcs);
                            return -1;
                        }
                    } else {
                        buf_adds(&pend_content, "\"\"");
                    }
                    pend_active = 1;
                    pend_has_msg = 1;
                } else {
                    q4_flush_responses_assistant_turn(out_msgs, &count, &pend_active, &pend_has_msg,
                                                      &pend_reason, &pend_content, &pend_tcs, &pend_tc_count);
                    if (count++ > 0) buf_adds(out_msgs, ",");
                    buf_adds(out_msgs, "{\"role\":");
                    buf_add_json_str(out_msgs, role ? role : "user", role ? strlen(role) : 4);
                    buf_adds(out_msgs, ",\"content\":");
                    if (js_obj_get(p, el_end, "content", &cv0, &cv1)) {
                        if (normalize_content_field(cv0, cv1, out_msgs, imgs, err, err_cap) != 0) {
                            free(role); free(tp);
                            buf_free(&pend_reason); buf_free(&pend_content); buf_free(&pend_tcs);
                            return -1;
                        }
                    } else {
                        buf_adds(out_msgs, "\"\"");
                    }
                    buf_adds(out_msgs, "}");
                }
                free(role);
            }
            free(tp);
            p = js_skip_ws(el_end, in1);
            if (p < in1 && *p == ',') p++;
        }
        q4_flush_responses_assistant_turn(out_msgs, &count, &pend_active, &pend_has_msg,
                                          &pend_reason, &pend_content, &pend_tcs, &pend_tc_count);
        buf_free(&pend_reason);
        buf_free(&pend_content);
        buf_free(&pend_tcs);
    } else {
        snprintf(err, err_cap, "input must be string or array");
        return -1;
    }
    buf_adds(out_msgs, "]");

    /* Normalize tools (stripping empty `tools: []`): Responses API allows flat {"type":"function","name":...,"parameters":...,"strict":...} */
    const char *t0 = NULL, *t1 = NULL;
    if (js_obj_get(body, body_end, "tools", &t0, &t1)) {
        t0 = js_skip_ws(t0, t1);
        if (t0 < t1 && !(t1 - t0 == 4 && memcmp(t0, "null", 4) == 0)) {
            if (*t0 != '[') {
                snprintf(err, err_cap, "tools must be a JSON array");
                return -1;
            }
            if (js_array_is_nonempty(t0, t1)) {
                buf_adds(out_tools, "[");
                const char *p = t0 + 1;
                int ft = 1;
                while (p < t1) {
                    p = js_skip_ws(p, t1);
                    if (p >= t1 || *p == ']') break;
                    const char *te = js_skip_value(p, t1);
                    if (!te || *p != '{') {
                        snprintf(err, err_cap, "each tool in tools must be a JSON object");
                        return -1;
                    }
                    if (!ft) buf_adds(out_tools, ",");
                    ft = 0;
                    const char *fv0 = NULL, *fv1 = NULL;
                    if (js_obj_get(p, te, "function", &fv0, &fv1)) {
                        buf_add(out_tools, p, (size_t)(te - p));
                    } else {
                        /* Wrap flat tool into {"type":"function","function":{...}} (preserving tools[i].strict inside function) */
                        const char *st0 = NULL, *st1 = NULL;
                        buf_adds(out_tools, "{\"type\":\"function\"");
                        if (js_obj_get(p, te, "strict", &st0, &st1)) {
                            buf_adds(out_tools, ",\"strict\":");
                            buf_add(out_tools, st0, (size_t)(st1 - st0));
                        }
                        buf_adds(out_tools, ",\"function\":");
                        buf_add(out_tools, p, (size_t)(te - p));
                        buf_adds(out_tools, "}");
                    }
            p = js_skip_ws(te, t1);
            if (p < t1 && *p == ',') p++;
                }
                buf_adds(out_tools, "]");
            }
        }
    }
    return 0;
}

PSIONIC_SEC_UNUSED static int convert_responses_request(const char *body, const char *body_end,
                                                        Buf *out_msgs, Buf *out_tools, ImageList *imgs,
                                                        char *err, size_t err_cap) {
    return convert_responses_request_ex(body, body_end, NULL, out_msgs, out_tools, imgs, err, err_cap);
}

/* Builds full token array (and optional multimodal mask + embeddings + 3D M-RoPE) from encoded chat segments! */
typedef struct {
    int32_t       *ids;
    int            n_ids;
    int32_t       *canon_ids;
    int            n_canon_ids;
    uint8_t       *ov_mask;
    float         *ov_embd;
    Qwen4MropePos *mrope;
    int            n_vis_tokens;
    int            effort_code;
} PreparedPrompt;

static void prepared_prompt_free(PreparedPrompt *pp) {
    if (!pp) return;
    free(pp->ids);
    free(pp->canon_ids);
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

typedef struct {
    int      present;
    int      n_tiles;
    int      tile_px;
    int      has_dirty_list;
    uint8_t *keys32;
    uint8_t *dirty_mask;
} ParsedVlmTileMeta;

static void parsed_vlm_tile_meta_free(ParsedVlmTileMeta *m) {
    if (!m) return;
    free(m->keys32);
    free(m->dirty_mask);
    memset(m, 0, sizeof(*m));
}

/* OO-19: Parses optional `"psionic_vlm_tile_cache": {"tile_keys_hex":[...], "dirty_tile_indices":[...], "tile_px":40}`. */
static int parse_vlm_tile_cache_json(const char *obj_beg, const char *obj_end,
                                     ParsedVlmTileMeta *out, char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    const char *tc0 = NULL, *tc1 = NULL;
    if (!obj_beg || !obj_end || !js_obj_get(obj_beg, obj_end, "psionic_vlm_tile_cache", &tc0, &tc1) ||
        !tc0 || tc1 <= tc0 || *tc0 != '{') {
        return 0;
    }
    const char *k0 = NULL, *k1 = NULL;
    if (!js_obj_get(tc0, tc1, "tile_keys_hex", &k0, &k1) || !k0 || k1 <= k0 || *k0 != '[') {
        if (err && err_cap) snprintf(err, err_cap, "psionic_vlm_tile_cache requires tile_keys_hex array");
        return -1;
    }
    int tile_px = (int)js_get_num(tc0, tc1, "tile_px", 40.0);
    if (tile_px < 16 || tile_px > 1024) {
        if (err && err_cap) snprintf(err, err_cap, "psionic_vlm_tile_cache invalid tile_px %d", tile_px);
        return -1;
    }
    uint8_t *keys32 = (uint8_t *)calloc(QWEN4_VLM_MAX_TILES, 32u);
    uint8_t *dmask  = (uint8_t *)calloc(QWEN4_VLM_MAX_TILES, 1u);
    if (!keys32 || !dmask) {
        free(keys32); free(dmask);
        return -1;
    }
    int n_tiles = 0;
    const char *p = k0 + 1;
    while (p < k1) {
        p = js_skip_ws(p, k1);
        if (p >= k1 || *p == ']') break;
        if (*p == ',') { p++; continue; }
        if (*p != '"') { free(keys32); free(dmask); if (err && err_cap) snprintf(err, err_cap, "invalid tile_keys_hex element"); return -1; }
        const char *s_end = js_skip_string(p, k1);
        size_t slen = (size_t)(s_end - p);
        if (slen != 66u || n_tiles >= QWEN4_VLM_MAX_TILES) {
            free(keys32); free(dmask);
            if (err && err_cap) snprintf(err, err_cap, "tile_keys_hex entries must be 64-char SHA-256 hex (<= %d tiles)", QWEN4_VLM_MAX_TILES);
            return -1;
        }
        char hex65[65];
        memcpy(hex65, p + 1, 64u);
        hex65[64] = '\0';
        if (psionic_tm_hex_decode_cli(hex65, keys32 + (size_t)n_tiles * 32u, 32u) != 0) {
            free(keys32); free(dmask);
            if (err && err_cap) snprintf(err, err_cap, "invalid hex in tile_keys_hex[%d]", n_tiles);
            return -1;
        }
        n_tiles++;
        p = s_end;
    }
    if (n_tiles <= 0) {
        free(keys32); free(dmask);
        if (err && err_cap) snprintf(err, err_cap, "psionic_vlm_tile_cache tile_keys_hex must be non-empty");
        return -1;
    }
    int has_dirty = 0;
    const char *d0 = NULL, *d1 = NULL;
    if (js_obj_get(tc0, tc1, "dirty_tile_indices", &d0, &d1) && d0 && d1 > d0 && *d0 == '[') {
        has_dirty = 1;
        const char *dp = d0 + 1;
        while (dp < d1) {
            dp = js_skip_ws(dp, d1);
            if (dp >= d1 || *dp == ']') break;
            if (*dp == ',') { dp++; continue; }
            char *endp = NULL;
            long idx = strtol(dp, &endp, 10);
            if (endp == dp || idx < 0 || idx >= n_tiles) {
                free(keys32); free(dmask);
                if (err && err_cap) snprintf(err, err_cap, "dirty_tile_indices index out of range [0, %d)", n_tiles);
                return -1;
            }
            dmask[idx] = 1u;
            dp = endp;
        }
    }
    out->present        = 1;
    out->n_tiles        = n_tiles;
    out->tile_px        = tile_px;
    out->has_dirty_list = has_dirty;
    out->keys32         = keys32;
    out->dirty_mask     = dmask;
    return 0;
}

/* Decodes image pixels, computes decoded-pixel SHA-256 `img_key`, consults the bounded LRU
   visual cache (or OO-19 spatial tile cache when `tile_meta && tile_meta->present`), and dispatches
   cache misses onto the dedicated EPD encoder worker queue completely OUTSIDE `sv->mu` (#1199). */
static int encode_or_lookup_vision_epd_ex(ServerState *sv,
                                          const Qwen4VisionEncoder *venc,
                                          uint64_t salt_id,
                                          int cache_prompt,
                                          const ParsedVlmTileMeta *tile_meta,
                                          const char *url,
                                          float **out_embd,
                                          Qwen4VisionGrid *out_grid,
                                          char *err, size_t err_cap) {
    if (!sv || !venc->weight_arena) {
        return qwen4_vision_encode_image(venc, url, 0, 0, out_embd, out_grid, err, err_cap);
    }
    Qwen4ImageRGB img;
    memset(&img, 0, sizeof(img));
    int rc = qwen4_vision_load_image(url, &img, err, err_cap);
    if (rc != QWEN4_VISION_OK) return rc;

    if (tile_meta && tile_meta->present) {
        Qwen4VlmTileCacheSpec tspec;
        memset(&tspec, 0, sizeof(tspec));
        tspec.n_tiles        = tile_meta->n_tiles;
        tspec.tile_px        = tile_meta->tile_px;
        tspec.tile_keys32    = tile_meta->keys32;
        tspec.dirty_mask     = tile_meta->dirty_mask;
        tspec.has_dirty_list = tile_meta->has_dirty_list;
        tspec.salt_id        = salt_id;
        tspec.zdr_mode       = (!cache_prompt || sv->zdr_mode != 0) ? 1 : 0;
        int thits = 0, tmisses = 0;
        q4_atomic_add_int(&sv->epd_encode_inflight, 1);
        rc = qwen4_vision_encode_rgb_tiled(venc, sv->vision_worker, sv->vlm_tile_cache, &tspec,
                                           img.rgb, img.width, img.height, out_embd, out_grid,
                                           &thits, &tmisses, err, err_cap);
        q4_atomic_add_int(&sv->epd_encode_inflight, -1);
        qwen4_image_free(&img);
        if (rc == QWEN4_VISION_OK) {
            if (thits > 0)   q4_atomic_add_i64(&sv->vlm_tile_cache_hits,   (int64_t)thits);
            if (tmisses > 0) q4_atomic_add_i64(&sv->vlm_tile_cache_misses, (int64_t)tmisses);
        }
        return rc;
    }

    rc = qwen4_vision_smart_resize(img.height, img.width, 1,
                                   venc->hp.patch_size, venc->temporal_patch_size, venc->hp.spatial_merge_size,
                                   QWEN4_VIS_IMAGE_MIN_PIXELS, QWEN4_VIS_IMAGE_MAX_PIXELS, out_grid);
    if (rc != QWEN4_VISION_OK) {
        qwen4_image_free(&img);
        snprintf(err, err_cap, "smart_resize refused %dx%d (%s)",
                 img.width, img.height, qwen4_vision_code_name((Qwen4VisionCode)rc));
        return rc;
    }

    int64_t est_vis = vc_estimate_visual_tokens(out_grid->grid_t, out_grid->grid_h, out_grid->grid_w,
                                                venc->hp.spatial_merge_size);
    if (est_vis < 1 || est_vis != out_grid->n_vis_tokens) {
        qwen4_image_free(&img);
        snprintf(err, err_cap, "vc_estimate_visual_tokens mismatch (%lld vs %lld)",
                 (long long)est_vis, (long long)out_grid->n_vis_tokens);
        return QWEN4_VISION_GRID_MISMATCH;
    }

    /* Expose accurate visual token load in IR5 `prefill_queue_toks` during EPD stage. */
    q4_atomic_add_i64(&sv->prefill_queue_toks, est_vis);

    uint8_t img_key[32];
    size_t rgb_bytes = (size_t)img.width * (size_t)img.height * 3u;
    coax_t_VcStatus kst = vc_compute_img_key(
        (coax_v_u8){ (uint8_t *)(uintptr_t)venc->mmproj_sha256, 32 },
        salt_id,
        (int64_t)img.width, (int64_t)img.height,
        out_grid->grid_t, out_grid->grid_h, out_grid->grid_w,
        (coax_v_u8){ img.rgb, (int64_t)rgb_bytes },
        (coax_v_u8){ img_key, 32 }
    );
    if (kst != COAX_VcStatus_ok) {
        q4_atomic_add_i64(&sv->prefill_queue_toks, -est_vis);
        qwen4_image_free(&img);
        snprintf(err, err_cap, "vc_compute_img_key refused image dimensions %dx%d", img.width, img.height);
        return QWEN4_VISION_BAD_DIMS;
    }

    int64_t proj_dim = venc->hp.projection_dim;
    size_t embd_bytes = (size_t)est_vis * (size_t)proj_dim * sizeof(float);
    int64_t now_epoch = wall_epoch_ms();
    int64_t eff_ttl_ms = vc_effective_ttl_ms(sv->zdr_mode != 0, (int64_t)sv->cache_ttl_sec * 1000LL);
    coax_t_VcConfig vcfg = { sv->vision_cache_max_bytes, sv->zdr_mode != 0, (int64_t)sv->cache_ttl_sec * 1000LL };

    q4_mutex_lock(&sv->vis_cache_mu);
    if (eff_ttl_ms > 0) {
        int64_t rem_used = sv->vision_cache_used_bytes;
        bool was_valid[256];
        for (int s = 0; s < 256; s++) was_valid[s] = sv->vision_cache_meta[s].valid;
        int64_t swept = vc_lru_sweep_expired(
            (coax_v_t_VcEntryMeta){ sv->vision_cache_meta, 256 },
            sv->vision_cache_used_bytes, now_epoch, eff_ttl_ms,
            (coax_v_s64){ &rem_used, 1 }
        );
        if (swept > 0) {
            sv->vision_cache_used_bytes = rem_used;
            for (int s = 0; s < 256; s++) {
                if (was_valid[s] && !sv->vision_cache_meta[s].valid && sv->vision_cache_data[s]) {
                    if (sv->zdr_mode) psionic_secure_zero(sv->vision_cache_data[s], (size_t)sv->vision_cache_meta[s].byte_size);
                    free(sv->vision_cache_data[s]);
                    sv->vision_cache_data[s] = NULL;
                }
            }
        }
    }
    coax_t_VcLookupResult lk = vc_lru_lookup(
        vcfg, cache_prompt != 0,
        (coax_v_t_VcEntryMeta){ sv->vision_cache_meta, 256 },
        sv->vision_cache_tick, now_epoch,
        (coax_v_u8){ img_key, 32 },
        est_vis, proj_dim
    );
    if (lk.status == COAX_VcStatus_ok && lk.slot >= 0 && lk.slot < 256 && sv->vision_cache_data[lk.slot]) {
        sv->vision_cache_tick = lk.next_tick;
        float *dup_e = (float *)malloc(embd_bytes);
        if (dup_e) memcpy(dup_e, sv->vision_cache_data[lk.slot], embd_bytes);
        q4_mutex_unlock(&sv->vis_cache_mu);
        q4_atomic_add_i64(&sv->prefill_queue_toks, -est_vis);
        qwen4_image_free(&img);
        if (!dup_e) return QWEN4_VISION_IO;
        q4_atomic_add_i64(&sv->vision_cache_hits, 1);
        *out_embd = dup_e;
        return QWEN4_VISION_OK;
    }
    q4_mutex_unlock(&sv->vis_cache_mu);

    if (cache_prompt && sv->vision_cache_max_bytes > 0) {
        q4_atomic_add_i64(&sv->vision_cache_misses, 1);
    }

    /* Dispatch `mmproj` ViT+merger encoding onto the dedicated EPD worker queue OUTSIDE `sv->mu`! */
    q4_atomic_add_int(&sv->epd_encode_inflight, 1);
    if (sv->vision_worker) {
        rc = qwen4_vision_worker_encode_rgb(sv->vision_worker, img.rgb, img.width, img.height,
                                            0, 0, out_embd, out_grid, err, err_cap);
    } else {
        rc = qwen4_vision_encode_rgb(venc, img.rgb, img.width, img.height,
                                     0, 0, out_embd, out_grid, err, err_cap);
    }
    q4_atomic_add_int(&sv->epd_encode_inflight, -1);
    qwen4_image_free(&img);

    if (rc != QWEN4_VISION_OK) {
        q4_atomic_add_i64(&sv->prefill_queue_toks, -est_vis);
        return rc;
    }

    if (cache_prompt && sv->vision_cache_max_bytes > 0 && *out_embd) {
        int32_t evicted[256];
        size_t prev_bytes[256];
        int64_t ins_epoch = wall_epoch_ms();
        q4_mutex_lock(&sv->vis_cache_mu);
        for (int s = 0; s < 256; s++) prev_bytes[s] = (size_t)sv->vision_cache_meta[s].byte_size;
        coax_t_VcInsertPlan pl = vc_lru_plan_insert(
            vcfg, true,
            (coax_v_t_VcEntryMeta){ sv->vision_cache_meta, 256 },
            sv->vision_cache_used_bytes, sv->vision_cache_tick, ins_epoch,
            (coax_v_u8){ img_key, 32 },
            est_vis, proj_dim, (int64_t)embd_bytes,
            (coax_v_s32){ evicted, 256 }
        );
        if (pl.status == COAX_VcStatus_ok && pl.slot >= 0 && pl.slot < 256) {
            for (int64_t ek = 0; ek < pl.evicted_count; ek++) {
                int es = (int)evicted[ek];
                if (es >= 0 && es < 256 && sv->vision_cache_data[es]) {
                    if (sv->zdr_mode && prev_bytes[es] > 0) psionic_secure_zero(sv->vision_cache_data[es], prev_bytes[es]);
                    free(sv->vision_cache_data[es]);
                    sv->vision_cache_data[es] = NULL;
                }
            }
            float *cached_copy = (float *)malloc(embd_bytes);
            if (cached_copy) {
                memcpy(cached_copy, *out_embd, embd_bytes);
                sv->vision_cache_data[pl.slot] = cached_copy;
                sv->vision_cache_used_bytes = pl.next_used_bytes;
                sv->vision_cache_tick = pl.next_tick;
            } else {
                sv->vision_cache_meta[pl.slot].valid = false;
            }
        }
        q4_mutex_unlock(&sv->vis_cache_mu);
    }

    q4_atomic_add_i64(&sv->prefill_queue_toks, -est_vis);
    return QWEN4_VISION_OK;
}

static int build_prepared_prompt_epd_ex(ServerState *sv,
                                        Qwen4Session *s,
                                        uint64_t salt_id,
                                        int cache_prompt,
                                        const ParsedVlmTileMeta *tile_meta,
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
        if (!copts->add_generation_prompt && n_tok >= 2) {
            while (n_tok > 1 && (out->ids[n_tok - 1] == 198 || out->ids[n_tok - 1] == QWEN4_TOK_IM_END)) {
                int32_t last = out->ids[n_tok - 1];
                n_tok--;
                if (last == QWEN4_TOK_IM_END) break;
            }
        }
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
        if (encode_or_lookup_vision_epd_ex(sv, venc, salt_id, cache_prompt,
                                           (i == 0) ? tile_meta : NULL, imgs->urls[i],
                                           &img_embds[i], &grids[i], err, err_cap) != QWEN4_VISION_OK) {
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

static int build_prepared_prompt(Qwen4Session *s,
                                 const char *opt_tpl_override,
                                 const char *msgs_json, size_t msgs_len,
                                 const char *tools_json, size_t tools_len,
                                 const Qwen4ChatOptions *copts,
                                 const ImageList *imgs,
                                 PreparedPrompt *out,
                                 char *err, size_t err_cap) {
    return build_prepared_prompt_epd_ex(NULL, s, 0, 0, NULL, opt_tpl_override,
                                        msgs_json, msgs_len, tools_json, tools_len,
                                        copts, imgs, out, err, err_cap);
}

PSIONIC_SEC_UNUSED static int build_prepared_prompt_epd(ServerState *sv,
                                                        Qwen4Session *s,
                                                        uint64_t salt_id,
                                                        int cache_prompt,
                                                        const char *opt_tpl_override,
                                                        const char *msgs_json, size_t msgs_len,
                                                        const char *tools_json, size_t tools_len,
                                                        const Qwen4ChatOptions *copts,
                                                        const ImageList *imgs,
                                                        PreparedPrompt *out,
                                                        char *err, size_t err_cap) {
    return build_prepared_prompt_epd_ex(sv, s, salt_id, cache_prompt, NULL, opt_tpl_override,
                                        msgs_json, msgs_len, tools_json, tools_len,
                                        copts, imgs, out, err, err_cap);
}

/* ---- HTTP Header Extraction, Tool-Choice, & TrainingTrace Helpers ---- */

static int parse_http_header(const char *hdr, size_t hdr_len, const char *name,
                             char *out_val, size_t out_cap) {
    if (!hdr || !name || !out_val || out_cap == 0) return 0;
    out_val[0] = '\0';
    size_t nlen = strlen(name);
    const char *p = hdr;
    const char *end = hdr + hdr_len;
    while (p < end) {
        const char *le = (const char *)memchr(p, '\n', (size_t)(end - p));
        if (!le) le = end;
        size_t ln = (size_t)(le - p);
        if (ln > nlen && strncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
            const char *v = p + nlen + 1;
            const char *ve = le;
            while (v < ve && (*v == ' ' || *v == '\t')) v++;
            while (ve > v && (ve[-1] == '\r' || ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            size_t vn = (size_t)(ve - v);
            if (vn >= out_cap) vn = out_cap - 1u;
            memcpy(out_val, v, vn);
            out_val[vn] = '\0';
            return 1;
        }
        p = (le < end) ? le + 1 : end;
    }
    return 0;
}

static size_t parse_content_length(const char *hdr, size_t hdr_len) {
    char buf[64];
    if (!parse_http_header(hdr, hdr_len, "Content-Length", buf, sizeof(buf))) return 0;
    return (size_t)strtoull(buf, NULL, 10);
}

static int request_wants_wire_v2(const char *hdr, size_t hdr_len) {
    char val[32];
    if (!parse_http_header(hdr, hdr_len, "X-Psionic-Wire", val, sizeof(val))) return 0;
    return (strcasecmp(val, "v2") == 0) ? 1 : 0;
}

static int request_wants_fail_fast(const ServerState *sv, const char *hdr, size_t hdr_len,
                                   const char *body, const char *body_end) {
    if (sv->reject_when_busy) return 1;
    char val[32];
    if (parse_http_header(hdr, hdr_len, "X-OpenAgents-Fail-Fast", val, sizeof(val))) {
        if (strcmp(val, "1") == 0 || strcasecmp(val, "true") == 0) return 1;
    }
    if (parse_http_header(hdr, hdr_len, "X-Psionic-Wait", val, sizeof(val))) {
        if (strcmp(val, "0") == 0 || strcasecmp(val, "false") == 0) return 1;
    }
    if (js_get_bool(body, body_end, "nonblocking", 0)) return 1;
    if (js_get_bool(body, body_end, "fail_fast", 0)) return 1;
    return 0;
}

static const char *effort_code_label(int effort_code) {
    switch (effort_code) {
        case 0: return "off";
        case 1: return "low";
        case 2: return "high";
        case 3: return "xhigh";
        case 4: return "medium";
        default: return "high";
    }
}

static int messages_have_error_signal(const char *msgs_json) {
    if (!msgs_json) return 0;
    size_t len = strlen(msgs_json);
    const char *tail = (len > 4096u) ? (msgs_json + len - 4096u) : msgs_json;
    return (strstr(tail, "Traceback") != NULL ||
            strstr(tail, "FAIL") != NULL ||
            strstr(tail, "error:") != NULL ||
            strstr(tail, "Error:") != NULL ||
            strstr(tail, "exit code") != NULL ||
            strstr(tail, "mutant survived") != NULL) ? 1 : 0;
}

static int count_user_or_tool_turns(const char *msgs_json) {
    if (!msgs_json) return 0;
    int turns = 0;
    const char *p = msgs_json;
    while ((p = strstr(p, "\"role\":")) != NULL) {
        p += 7;
        while (*p == ' ' || *p == '\t') p++;
        if (strncmp(p, "\"user\"", 6) == 0 || strncmp(p, "\"tool\"", 6) == 0) turns++;
    }
    return turns;
}

enum {
    Q4_TC_AUTO_MODE     = 0,
    Q4_TC_NONE_MODE     = 1,
    Q4_TC_REQUIRED_MODE = 2,
    Q4_TC_NAMED_MODE    = 3
};

static const char *tool_choice_mode_label(int tc_mode) {
    switch (tc_mode) {
        case Q4_TC_NONE_MODE:     return "none";
        case Q4_TC_REQUIRED_MODE: return "required";
        case Q4_TC_NAMED_MODE:    return "function";
        default:                  return "auto";
    }
}

static int parse_request_tool_choice(const char *body, const char *body_end,
                                     const char *tools_json, size_t tools_len,
                                     int *out_mode, char out_fn_name[256],
                                     char *err, size_t err_cap) {
    *out_mode = Q4_TC_AUTO_MODE;
    out_fn_name[0] = '\0';
    const char *tc0 = NULL, *tc1 = NULL;
    if (!js_obj_get(body, body_end, "tool_choice", &tc0, &tc1)) return 0;
    tc0 = js_skip_ws(tc0, tc1);
    if (tc1 - tc0 == 4 && memcmp(tc0, "null", 4) == 0) return 0;

    /* Support Responses API flat `{"type":"function","name":"..."}` alongside Chat `{"type":"function","function":{"name":"..."}}` */
    char norm_tc[512];
    const char *use_tc = tc0;
    size_t tc_len = (size_t)(tc1 - tc0);
    if (tc0 < tc1 && *tc0 == '{') {
        const char *fv0 = NULL, *fv1 = NULL, *nm0 = NULL, *nm1 = NULL;
        char *tp = js_get_str_alloc(tc0, tc1, "type");
        if (tp && strcmp(tp, "function") == 0 &&
            !js_obj_get(tc0, tc1, "function", &fv0, &fv1) &&
            js_obj_get(tc0, tc1, "name", &nm0, &nm1) && *nm0 == '"') {
            int nw = snprintf(norm_tc, sizeof(norm_tc), "{\"type\":\"function\",\"function\":{\"name\":%.*s}}",
                              (int)(nm1 - nm0), nm0);
            if (nw > 0 && (size_t)nw < sizeof(norm_tc)) {
                use_tc = norm_tc;
                tc_len = (size_t)nw;
            }
        }
        free(tp);
    }

    size_t jcap = (tc_len + tools_len) / 2u + 256u;
    coax_t_JvNode *jnodes = (coax_t_JvNode *)malloc(jcap * sizeof(coax_t_JvNode));
    if (!jnodes) {
        snprintf(err, err_cap, "out of memory parsing tool_choice");
        return -1;
    }
    uint8_t fnbuf[255];
    coax_string c_tc = { use_tc, (int64_t)tc_len };
    coax_string c_tools = { tools_json ? tools_json : "", tools_json ? (int64_t)tools_len : 0 };
    coax_v_t_JvNode v_jn = { jnodes, (int64_t)jcap };
    coax_v_u8 v_fn = { fnbuf, (int64_t)sizeof(fnbuf) };

    coax_t_Q4ToolChoicePlan plan = q4_parse_tool_choice(c_tc, c_tools, v_jn, v_fn);
    free(jnodes);
    if (plan.status != 0) {
        snprintf(err, err_cap, "invalid tool_choice or requested tool not present in non-empty tools");
        return -1;
    }
    *out_mode = (int)plan.mode;
    if (plan.mode == Q4_TC_NAMED_MODE && plan.fn_len > 0 && plan.fn_len < (int64_t)sizeof(fnbuf)) {
        memcpy(out_fn_name, fnbuf, (size_t)plan.fn_len);
        out_fn_name[plan.fn_len] = '\0';
    }
    return 0;
}

#include "qwen4-session.h"

static int g_q4_weak_eos_fb = 0;
Q4_WEAK_HOOK int qwen4_session_consume_eos_fallback(Qwen4Session *s) {
    (void)s;
    int v = g_q4_weak_eos_fb;
    g_q4_weak_eos_fb = 0;
    return v;
}
Q4_WEAK_HOOK void qwen4_session_record_eos_fallback(Qwen4Session *s) {
    (void)s;
    g_q4_weak_eos_fb = 1;
}

static inline int q4_cd_is_unmasked_logit(float v) {
#ifdef QWEN4_HAS_COAX_BUNDLE
    return q4_cd_logit_is_unmasked(v) != 0;
#else
    return isfinite(v) && v > -1.5e38f;
#endif
}

static inline float q4_cd_adjust_logit(float v, int i, int nv, const Qwen4SampleParams *sp_cfg) {
    if (!sp_cfg || !q4_cd_is_unmasked_logit(v)) return v;
    if (sp_cfg->close_bias_val != 0.0f && sp_cfg->close_bias_tok == (int32_t)i && i < nv) {
        v += sp_cfg->close_bias_val;
    }
    if (sp_cfg->n_neg_bias > 0 && sp_cfg->neg_bias_toks && sp_cfg->neg_bias_vals) {
        for (int nb = 0; nb < sp_cfg->n_neg_bias; nb++) {
            if (sp_cfg->neg_bias_toks[nb] == (int32_t)i) {
                v += sp_cfg->neg_bias_vals[nb];
                break;
            }
        }
    }
    if ((sp_cfg->presence_penalty != 0.0f || sp_cfg->frequency_penalty != 0.0f) &&
        sp_cfg->n_recent_tokens > 0 && sp_cfg->recent_tokens) {
        int cnt = 0;
        for (int r = 0; r < sp_cfg->n_recent_tokens; r++) {
            if (sp_cfg->recent_tokens[r] == (int32_t)i) cnt++;
        }
        if (cnt > 0) v -= sp_cfg->presence_penalty + sp_cfg->frequency_penalty * (float)cnt;
    }
    return v;
}

static int32_t sample_filtered_token(Qwen4Session *s, const Qwen4SampleParams *sp_cfg,
                                     uint64_t *rng_state, int suppress_tool_call) {
    int32_t tok_id = qwen4_sample(s, sp_cfg, rng_state);
    if (!suppress_tool_call || tok_id != QWEN4_TOK_TOOL_CALL_OPEN) return tok_id;

    const float *lg = qwen4_logits(s);
    int n_vocab = qwen4_session_vocab_size(s);
    if (!lg || n_vocab <= 0) {
        qwen4_session_record_eos_fallback(s);
        return QWEN4_TOK_IM_END;
    }

    float temp = sp_cfg ? sp_cfg->temperature : 0.0f;
    float min_p = sp_cfg ? sp_cfg->min_p : 0.0f;
    const int has_im = (sp_cfg && sp_cfg->mask_indent && sp_cfg->space_only_mask);

    int32_t best_id = -1;
    float best_val = -3.0e38f;
    for (int i = 0; i < n_vocab; i++) {
        if (i == QWEN4_TOK_TOOL_CALL_OPEN) continue;
        if (has_im && sp_cfg->space_only_mask[i]) continue;
        float v = q4_cd_adjust_logit(lg[i], i, n_vocab, sp_cfg);
        if (!q4_cd_is_unmasked_logit(v)) continue;
        if (best_id < 0 || v > best_val) {
            best_val = v;
            best_id = (int32_t)i;
        }
    }
    if (best_id < 0) {
        qwen4_session_record_eos_fallback(s);
        return QWEN4_TOK_IM_END;
    }
    if (temp <= 1e-6f || !rng_state || (sp_cfg && sp_cfg->top_k == 1)) {
        return best_id;
    }

    float cutoff = -3.0e38f;
    if (min_p > 0.0f && min_p < 1.0f) {
        cutoff = best_val + temp * logf(min_p);
    }
    double sum = 0.0;
    for (int i = 0; i < n_vocab; i++) {
        if (i == QWEN4_TOK_TOOL_CALL_OPEN) continue;
        if (has_im && sp_cfg->space_only_mask[i]) continue;
        float v = q4_cd_adjust_logit(lg[i], i, n_vocab, sp_cfg);
        if (!q4_cd_is_unmasked_logit(v) || v < cutoff) continue;
        sum += exp((double)(v - best_val) / (double)temp);
    }
    if (!(sum > 0.0) || !isfinite(sum)) return best_id;

    uint64_t x = *rng_state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *rng_state = x;
    double r = ((double)((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0)) * sum;
    double acc = 0.0;
    for (int i = 0; i < n_vocab; i++) {
        if (i == QWEN4_TOK_TOOL_CALL_OPEN) continue;
        if (has_im && sp_cfg->space_only_mask[i]) continue;
        float v = q4_cd_adjust_logit(lg[i], i, n_vocab, sp_cfg);
        if (!q4_cd_is_unmasked_logit(v) || v < cutoff) continue;
        acc += exp((double)(v - best_val) / (double)temp);
        if (r <= acc) return (int32_t)i;
    }
    return best_id;
}

/* ---- Constrained Decoding + Zero-Entropy Jump-Forward + DFlash2 Composition (psionic#1262 / #1273) ---- */

enum {
    Q4_CD_OFF            = 0,
    Q4_CD_JSON_OBJECT    = 1,
    Q4_CD_JSON_SCHEMA    = 2,
    Q4_CD_COAX_FENCED    = 3,
    Q4_CD_COAX_RAW       = 4,
    Q4_CD_TOOL_TAG_XML   = 5,
    Q4_CD_STRUCTURAL_TAG = 6
};

typedef struct {
    int                 mode;
    int                 jump_en;
    coax_t_JsSchema    *js_sc;
    coax_t_JsState      js_st;
    coax_t_Q4CoaxState  cx_st;
#ifdef QWEN4_HAS_COAX_BUNDLE
    coax_t_Q4ToolTagSchema *tt_sc;
    coax_t_Q4ToolTagState   tt_st;
#endif
    const ServerState  *sv;
    int                 mask_calls;
    int                 fast_hits;
    int                 fallback_scans;
    double              mask_total_us;
    int                 jump_tokens;
    int                 jump_bursts;
    int                 dflash_truncs;
    int                 dflash_accepted;
    int                 decode_steps;
} Q4ConstrainedCtx;

typedef struct {
    coax_t_JsState        js;
    coax_t_Q4CoaxState    cx;
#ifdef QWEN4_HAS_COAX_BUNDLE
    coax_t_Q4ToolTagState tt;
#endif
} Q4CdStateSnap;

static void q4_cd_init_vocab_cache(ServerState *sv) {
    if (!sv || !sv->sess) return;
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sv->sess);
    int nv = qwen4_session_vocab_size(sv->sess);
    if (!tok || nv <= 0) return;
    sv->cd_tok_bytes   = (const uint8_t **)calloc((size_t)nv, sizeof(const uint8_t *));
    sv->cd_tok_lens    = (uint32_t *)calloc((size_t)nv, sizeof(uint32_t));
    sv->cd_tok_stop    = (uint8_t *)calloc((size_t)nv, sizeof(uint8_t));
    sv->cd_tok_special = (uint8_t *)calloc((size_t)nv, sizeof(uint8_t));
    sv->cd_tok_space_only = (uint8_t *)calloc((size_t)nv, sizeof(uint8_t));
    if (!sv->cd_tok_bytes || !sv->cd_tok_lens || !sv->cd_tok_stop || !sv->cd_tok_special || !sv->cd_tok_space_only) {
        free(sv->cd_tok_bytes); sv->cd_tok_bytes = NULL;
        free(sv->cd_tok_lens); sv->cd_tok_lens = NULL;
        free(sv->cd_tok_stop); sv->cd_tok_stop = NULL;
        free(sv->cd_tok_special); sv->cd_tok_special = NULL;
        free(sv->cd_tok_space_only); sv->cd_tok_space_only = NULL;
        return;
    }
    sv->cd_n_vocab = nv;
    for (int i = 0; i < nv; i++) {
        const uint8_t *b = NULL;
        size_t len = 0;
        sv->cd_tok_stop[i] = qwen4_tokenizer_is_stop(tok, i) ? 1u : 0u;
        if (qwen4_tokenizer_token_bytes(tok, i, &b, &len) == QWEN4_OK && b && len > 0) {
            sv->cd_tok_bytes[i] = b;
            sv->cd_tok_lens[i]  = (uint32_t)len;
            uint8_t all_sp = 1u;
            for (size_t k = 0; k < len; k++) {
                if (b[k] != ' ') { all_sp = 0u; break; }
            }
            sv->cd_tok_space_only[i] = all_sp;
            if (i >= 248044 || (len >= 4 && b[0] == '<' && (b[1] == '|' ||
                (len == 7 && memcmp(b, "<think>", 7) == 0) ||
                (len == 8 && memcmp(b, "</think>", 8) == 0) ||
                (len == 11 && memcmp(b, "<tool_call>", 11) == 0) ||
                (len == 12 && memcmp(b, "</tool_call>", 12) == 0)))) {
                sv->cd_tok_special[i] = 1u;
            }
        } else {
            sv->cd_tok_special[i] = 1u;
        }
    }
}

/* ---- In-Decoder Harness Server Helpers (psionic#1263 / #1264) ---- */

static int q4_dh_parse_profile(const char *s) {
    if (!s || !s[0] || strcmp(s, "off") == 0 || strcmp(s, "none") == 0) return 0; /* Q4DH_OFF */
    if (strcmp(s, "fast") == 0)     return 1; /* Q4DH_FAST */
    if (strcmp(s, "balanced") == 0) return 2; /* Q4DH_BALANCED */
    if (strcmp(s, "peak") == 0)     return 3; /* Q4DH_PEAK */
    if (strcmp(s, "auto") == 0)     return 4; /* Q4DH_AUTO -> resolves to FAST */
    return 0;
}

static const char *q4_dh_profile_label(int64_t prof) {
    if (prof == 1) return "fast";
    if (prof == 2) return "balanced";
    if (prof == 3) return "peak";
    return "off";
}

typedef struct {
    coax_t_Q4DhState st;
    int              active;
    int              has_ckpt;
    int              ckpt_n_gen;
    int              ckpt_reason_toks;
    size_t           ckpt_reason_len;
    int64_t          ckpt_dh_step;
    int              gdn_probe_tick;
    int32_t          neg_toks[16];
    float            neg_vals[16];
} Q4DhReqCtx;

static void q4_dh_req_init(Q4DhReqCtx *ctx, int req_profile) {
    memset(ctx, 0, sizeof(*ctx));
    coax_v_t_Q4DhState st_v = { &ctx->st, 1 };
    q4_dh_init(st_v, (int64_t)req_profile);
    ctx->active = (ctx->st.profile != 0);
}

static void q4_dh_prepare_sample(Q4DhReqCtx *ctx, const ServerState *sv, Qwen4Session *sess,
                                 const Qwen4SampleParams *base_sp, Qwen4SampleParams *out_sp,
                                 int in_think, int reasoning_toks, int think_budget, int has_tools,
                                 int stepped_pos, int n_gen, size_t full_reason_len,
                                 int *out_need_t1) {
    *out_sp = *base_sp;
    if (out_need_t1) *out_need_t1 = 0;
    if (!ctx || !ctx->active) return;

    Qwen4StepSignals sig;
    if (qwen4_peek_step_signals(sess, QWEN4_TOK_THINK_CLOSE, &sig) != 0 || !sig.valid) {
        sig.margin_12 = 2.0f;
        sig.entropy = 0.5f;
        sig.p_close = 0.0f;
    }

    coax_t_Q4DhStepIn inp;
    memset(&inp, 0, sizeof(inp));
    inp.in_think         = in_think ? true : false;
    inp.reasoning_toks   = (int64_t)reasoning_toks;
    inp.think_budget     = (int64_t)think_budget;
    inp.has_active_tools = has_tools ? true : false;
    inp.base_temp        = base_sp->temperature;
    inp.base_min_p       = base_sp->min_p;
    inp.margin_12        = sig.margin_12;
    inp.entropy          = sig.entropy;
    inp.p_close          = sig.p_close;

    coax_v_t_Q4DhState st_v = { &ctx->st, 1 };
    coax_t_Q4DhStepPlan plan = q4_dh_plan_step(st_v, inp);

    if (plan.should_save_ckpt && stepped_pos == qwen4_session_pos(sess)) {
        if (qwen4_harness_ckpt_save(sess, 0, stepped_pos) == 0) {
            q4_dh_mark_ckpt_saved(st_v);
            ctx->has_ckpt = 1;
            ctx->ckpt_n_gen = n_gen;
            ctx->ckpt_reason_toks = reasoning_toks;
            ctx->ckpt_reason_len = full_reason_len;
            ctx->ckpt_dh_step = ctx->st.steps;
        }
    }

    out_sp->temperature = plan.eff_temp;
    out_sp->min_p       = plan.eff_min_p;
    if (plan.close_bias > 0.0f) {
        out_sp->close_bias_tok = QWEN4_TOK_THINK_CLOSE;
        out_sp->close_bias_val = plan.close_bias;
        if (out_need_t1) *out_need_t1 = 1;
    }
    if (plan.mask_indent && sv && sv->cd_tok_space_only) {
        out_sp->space_only_mask = sv->cd_tok_space_only;
        out_sp->mask_indent = 1;
        if (out_need_t1) *out_need_t1 = 1;
    }
    if (ctx->st.bias_count > 0) {
        coax_rv_t_Q4DhState st_rv = { &ctx->st, 1 };
        int nb = 0;
        for (int i = 0; i < (int)ctx->st.bias_count && i < 16; i++) {
            int32_t tid = ctx->st.bias_toks.e[i];
            float bv = q4_dh_token_bias(st_rv, tid);
            if (bv < 0.0f) {
                ctx->neg_toks[nb] = tid;
                ctx->neg_vals[nb] = bv;
                nb++;
            }
        }
        if (nb > 0) {
            out_sp->neg_bias_toks = ctx->neg_toks;
            out_sp->neg_bias_vals = ctx->neg_vals;
            out_sp->n_neg_bias = nb;
            if (out_need_t1) *out_need_t1 = 1;
        }
    }
}

static int q4_dh_on_token(Q4DhReqCtx *ctx, const ServerState *sv, Qwen4Session *sess,
                          int32_t tok_id, int in_think) {
    if (!ctx || !ctx->active) return 0;
    const uint8_t *b = NULL;
    int64_t blen = 0;
    if (sv && sv->cd_tok_bytes && tok_id >= 0 && tok_id < sv->cd_n_vocab && sv->cd_tok_bytes[tok_id]) {
        b = sv->cd_tok_bytes[tok_id];
        blen = (int64_t)sv->cd_tok_lens[tok_id];
    }
    coax_v_t_Q4DhState st_v = { &ctx->st, 1 };
    coax_rv_u8 bv = { b, blen };
    int act = (int)q4_dh_observe_token(st_v, tok_id, in_think ? true : false, bv);
    if (in_think) {
        ctx->gdn_probe_tick++;
        if (ctx->gdn_probe_tick >= 32) {
            ctx->gdn_probe_tick = 0;
            float erank = 0.0f, osc = -1.0f;
            if (qwen4_peek_gdn_anatomy(sess, 0, &erank, &osc) == 0 && erank > 0.0f) {
                q4_dh_observe_gdn(st_v, erank, osc);
            }
        }
    }
    return act;
}

static void q4_dh_append_json_field(Buf *out, const Q4DhReqCtx *ctx) {
    if (!out || !ctx || !ctx->active) return;
    buf_addf(out,
             ",\"psionic_harness\":{\"profile\":\"%s\",\"steps\":%" PRId64 ","
             "\"loops_caught\":%" PRId64 ",\"rewinds\":%" PRId64 ","
             "\"indent_masks\":%" PRId64 ",\"close_nudges\":%" PRId64 ","
             "\"min_p_active\":true,\"close_peak_prob\":%.4f,\"margin_ema\":%.3f,"
             "\"gdn_min_rank\":%.3f,\"gdn_osc_max\":%.3f}",
             q4_dh_profile_label(ctx->st.profile),
             ctx->st.steps, ctx->st.loops_caught, ctx->st.rewinds,
             ctx->st.indent_masks, ctx->st.close_nudges,
             (double)ctx->st.close_peak_prob, (double)ctx->st.margin_ema,
             (double)ctx->st.gdn_min_rank, (double)ctx->st.gdn_osc_max);
}

static const char *q4_cd_mode_label(int mode) {
    if (mode == Q4_CD_JSON_OBJECT)    return "json_object";
    if (mode == Q4_CD_JSON_SCHEMA)    return "json_schema";
    if (mode == Q4_CD_COAX_FENCED)    return "coax-v1";
    if (mode == Q4_CD_COAX_RAW)       return "coax-raw";
    if (mode == Q4_CD_TOOL_TAG_XML)   return "strict_tools";
    if (mode == Q4_CD_STRUCTURAL_TAG) return "structural_tag";
    return "off";
}

static void q4_cd_seed_ns_map(coax_t_Q4CoaxState *cx, const char *p, const char *end, int kind) {
    /* Parses JSON object { "NsName": ["mem1", "mem2", ...], ... } into cx->syms */
    if (!cx || !p || p >= end) return;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    if (p >= end || *p != '{') return;
    p++;
    coax_v_t_Q4CoaxState cxv = { cx, 1 };
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
        if (p >= end || *p == '}') break;
        if (*p != '"') break;
        p++;
        const char *k0 = p;
        while (p < end && *p != '"' && *p != '\\') p++;
        const char *k1 = p;
        if (p >= end || *p != '"') break;
        p++;
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
        if (p >= end || *p != ':') break;
        p++;
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
        if (p >= end || *p != '[') break;
        p++;
        coax_string ns_name = { k0, (int64_t)(k1 - k0) };
        int64_t ns_idx = q4_coax_seed_ns(cxv, ns_name, kind);
        while (p < end) {
            while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
            if (p >= end || *p == ']') { if (p < end) p++; break; }
            if (*p != '"') { while (p < end && *p != ']') p++; if (p < end) p++; break; }
            p++;
            const char *m0 = p;
            while (p < end && *p != '"' && *p != '\\') p++;
            const char *m1 = p;
            if (p < end && *p == '"') p++;
            if (ns_idx >= 0 && m1 > m0) {
                coax_string mem = { m0, (int64_t)(m1 - m0) };
                (void)q4_coax_seed_member(cxv, ns_idx, mem);
            }
        }
    }
}

static int q4_is_valid_js_type_name(const char *s) {
    if (!s) return 0;
    return (strcmp(s, "object") == 0 || strcmp(s, "array") == 0 || strcmp(s, "string") == 0 ||
            strcmp(s, "integer") == 0 || strcmp(s, "number") == 0 || strcmp(s, "boolean") == 0 ||
            strcmp(s, "null") == 0) ? 1 : 0;
}

static int q4_js_val_is_bool(const char *v0, const char *v1, int *out_val) {
    v0 = js_skip_ws(v0, v1);
    while (v1 > v0 && (v1[-1] == ' ' || v1[-1] == '\t' || v1[-1] == '\r' || v1[-1] == '\n')) v1--;
    if (v1 - v0 == 4 && memcmp(v0, "true", 4) == 0) { if (out_val) *out_val = 1; return 1; }
    if (v1 - v0 == 5 && memcmp(v0, "false", 5) == 0) { if (out_val) *out_val = 0; return 1; }
    return 0;
}

static int q4_validate_strict_schema_json(const char *s0, const char *s1, int depth, char *err, size_t err_cap) {
    if (depth > 16) { snprintf(err, err_cap, "JSON schema nesting depth exceeded"); return -1; }
    s0 = js_skip_ws(s0, s1);
    if (s0 >= s1 || *s0 != '{' || !js_skip_value(s0, s1)) {
        snprintf(err, err_cap, "JSON schema must be a JSON object");
        return -1;
    }
    int is_obj_type = 0;
    const char *tv0 = NULL, *tv1 = NULL;
    if (js_obj_get(s0, s1, "type", &tv0, &tv1)) {
        tv0 = js_skip_ws(tv0, tv1);
        if (tv0 < tv1 && *tv0 == '"') {
            char *tn = js_unescape_string(tv0, tv1, NULL);
            int ok = q4_is_valid_js_type_name(tn);
            if (tn && strcmp(tn, "object") == 0) is_obj_type = 1;
            free(tn);
            if (!ok) { snprintf(err, err_cap, "invalid JSON schema type"); return -1; }
        } else if (tv0 < tv1 && *tv0 == '[') {
            if (!js_array_is_nonempty(tv0, tv1)) { snprintf(err, err_cap, "empty JSON schema type array"); return -1; }
            const char *p = tv0 + 1;
            while (p < tv1) {
                p = js_skip_ws(p, tv1);
                if (p >= tv1 || *p == ']') break;
                const char *ee = js_skip_value(p, tv1);
                if (!ee || *p != '"') { snprintf(err, err_cap, "JSON schema type array elements must be strings"); return -1; }
                char *tn = js_unescape_string(p, ee, NULL);
                int ok = q4_is_valid_js_type_name(tn);
                if (tn && strcmp(tn, "object") == 0) is_obj_type = 1;
                free(tn);
                if (!ok) { snprintf(err, err_cap, "invalid JSON schema type in union"); return -1; }
                p = js_skip_ws(ee, tv1);
                if (p < tv1 && *p == ',') p++;
            }
        } else {
            snprintf(err, err_cap, "JSON schema type must be string or string array");
            return -1;
        }
    }
    const char *ev0 = NULL, *ev1 = NULL;
    if (js_obj_get(s0, s1, "enum", &ev0, &ev1)) {
        ev0 = js_skip_ws(ev0, ev1);
        if (ev0 >= ev1 || *ev0 != '[' || !js_array_is_nonempty(ev0, ev1)) {
            snprintf(err, err_cap, "JSON schema enum must be a non-empty array");
            return -1;
        }
    }
    const char *pv0 = NULL, *pv1 = NULL;
    int has_props = js_obj_get(s0, s1, "properties", &pv0, &pv1);
    if (has_props) {
        pv0 = js_skip_ws(pv0, pv1);
        if (pv0 >= pv1 || *pv0 != '{') {
            snprintf(err, err_cap, "JSON schema properties must be an object");
            return -1;
        }
        const char *q = pv0 + 1;
        while (q < pv1) {
            q = js_skip_ws(q, pv1);
            if (q >= pv1 || *q == '}') break;
            const char *ke = js_skip_string(q, pv1);
            if (!ke) { snprintf(err, err_cap, "malformed property key in JSON schema"); return -1; }
            char *kname = js_unescape_string(q, ke, NULL);
            const char *col = js_skip_ws(ke, pv1);
            if (!kname || !kname[0] || col >= pv1 || *col != ':') {
                free(kname);
                snprintf(err, err_cap, "empty or invalid property key in JSON schema");
                return -1;
            }
            free(kname);
            const char *cv0 = js_skip_ws(col + 1, pv1);
            const char *cv1 = js_skip_value(cv0, pv1);
            if (!cv1 || q4_validate_strict_schema_json(cv0, cv1, depth + 1, err, err_cap) != 0) return -1;
            q = js_skip_ws(cv1, pv1);
            if (q < pv1 && *q == ',') q++;
        }
    }
    const char *rq0 = NULL, *rq1 = NULL;
    if (js_obj_get(s0, s1, "required", &rq0, &rq1)) {
        rq0 = js_skip_ws(rq0, rq1);
        if (rq0 >= rq1 || *rq0 != '[') {
            snprintf(err, err_cap, "JSON schema required must be a string array");
            return -1;
        }
        const char *r = rq0 + 1;
        while (r < rq1) {
            r = js_skip_ws(r, rq1);
            if (r >= rq1 || *r == ']') break;
            const char *re = js_skip_value(r, rq1);
            if (!re || *r != '"') { snprintf(err, err_cap, "JSON schema required entries must be strings"); return -1; }
            char *rk = js_unescape_string(r, re, NULL);
            if (!rk || !rk[0]) { free(rk); snprintf(err, err_cap, "empty required key in JSON schema"); return -1; }
            if (has_props || is_obj_type) {
                const char *dv0 = NULL, *dv1 = NULL;
                if (!has_props || !js_obj_get(pv0, pv1, rk, &dv0, &dv1)) {
                    snprintf(err, err_cap, "JSON schema required key '%s' missing from properties", rk);
                    free(rk);
                    return -1;
                }
            }
            free(rk);
            r = js_skip_ws(re, rq1);
            if (r < rq1 && *r == ',') r++;
        }
    }
    const char *it0 = NULL, *it1 = NULL;
    if (js_obj_get(s0, s1, "items", &it0, &it1)) {
        it0 = js_skip_ws(it0, it1);
        if (it0 >= it1 || *it0 != '{' || q4_validate_strict_schema_json(it0, it1, depth + 1, err, err_cap) != 0) {
            if (!err[0]) snprintf(err, err_cap, "JSON schema items must be a valid schema object");
            return -1;
        }
    }
    const char *ap0 = NULL, *ap1 = NULL;
    if (js_obj_get(s0, s1, "additionalProperties", &ap0, &ap1)) {
        ap0 = js_skip_ws(ap0, ap1);
        int btmp = 0;
        if (!q4_js_val_is_bool(ap0, ap1, &btmp)) {
            if (ap0 >= ap1 || *ap0 != '{' || q4_validate_strict_schema_json(ap0, ap1, depth + 1, err, err_cap) != 0) {
                if (!err[0]) snprintf(err, err_cap, "JSON schema additionalProperties must be boolean or schema object");
                return -1;
            }
        }
    }
    const char *u_keys[2] = { "anyOf", "oneOf" };
    for (int ui = 0; ui < 2; ui++) {
        const char *uv0 = NULL, *uv1 = NULL;
        if (js_obj_get(s0, s1, u_keys[ui], &uv0, &uv1)) {
            uv0 = js_skip_ws(uv0, uv1);
            if (uv0 >= uv1 || *uv0 != '[' || !js_array_is_nonempty(uv0, uv1)) {
                snprintf(err, err_cap, "JSON schema %s must be a non-empty array", u_keys[ui]);
                return -1;
            }
            const char *up = uv0 + 1;
            while (up < uv1) {
                up = js_skip_ws(up, uv1);
                if (up >= uv1 || *up == ']') break;
                const char *ue = js_skip_value(up, uv1);
                if (!ue || q4_validate_strict_schema_json(up, ue, depth + 1, err, err_cap) != 0) return -1;
                up = js_skip_ws(ue, uv1);
                if (up < uv1 && *up == ',') up++;
            }
        }
    }
    return 0;
}

/* Normalizes `{"anyOf":[{"type":"T"},{"type":"null"}]}` into `{"type":["T","null"], ...}` and classifies parameter kind (0=str, 1=enum, 2=json). */
PSIONIC_SEC_UNUSED static int q4_classify_and_norm_param_schema(const char *p0, const char *p1, Buf *out_norm) {
    buf_adds(out_norm, "");
    p0 = js_skip_ws(p0, p1);
    const char *use0 = p0, *use1 = p1;
    const char *tv0 = NULL, *tv1 = NULL;
    if (!js_obj_get(p0, p1, "type", &tv0, &tv1)) {
        const char *uv0 = NULL, *uv1 = NULL;
        if (js_obj_get(p0, p1, "anyOf", &uv0, &uv1) || js_obj_get(p0, p1, "oneOf", &uv0, &uv1)) {
            uv0 = js_skip_ws(uv0, uv1);
            if (uv0 < uv1 && *uv0 == '[') {
                const char *b0_s = NULL, *b0_e = NULL, *b1_s = NULL, *b1_e = NULL;
                const char *q = js_skip_ws(uv0 + 1, uv1);
                if (q < uv1 && *q == '{') {
                    b0_s = q; b0_e = js_skip_value(q, uv1);
                    if (b0_e) {
                        q = js_skip_ws(b0_e, uv1);
                        if (q < uv1 && *q == ',') q = js_skip_ws(q + 1, uv1);
                        if (q < uv1 && *q == '{') { b1_s = q; b1_e = js_skip_value(q, uv1); }
                    }
                }
                if (b0_s && b0_e && b1_s && b1_e) {
                    char *t0 = js_get_str_alloc(b0_s, b0_e, "type");
                    char *t1 = js_get_str_alloc(b1_s, b1_e, "type");
                    const char *main_s = NULL, *main_e = NULL;
                    const char *main_t = NULL;
                    if (t0 && t1 && strcmp(t1, "null") == 0 && strcmp(t0, "null") != 0) {
                        main_s = b0_s; main_e = b0_e; main_t = t0;
                    } else if (t0 && t1 && strcmp(t0, "null") == 0 && strcmp(t1, "null") != 0) {
                        main_s = b1_s; main_e = b1_e; main_t = t1;
                    }
                    if (main_s && main_t) {
                        buf_addf(out_norm, "{\"type\":[\"%s\",\"null\"]", main_t);
                        const char *m = main_s + 1;
                        while (m < main_e) {
                            m = js_skip_ws(m, main_e);
                            if (m >= main_e || *m == '}') break;
                            const char *ke = js_skip_string(m, main_e);
                            if (!ke) break;
                            char *kn = js_unescape_string(m, ke, NULL);
                            const char *col = js_skip_ws(ke, main_e);
                            if (!kn || col >= main_e || *col != ':') { free(kn); break; }
                            const char *mv0 = js_skip_ws(col + 1, main_e);
                            const char *mv1 = js_skip_value(mv0, main_e);
                            if (!mv1) { free(kn); break; }
                            if (strcmp(kn, "type") != 0) {
                                buf_adds(out_norm, ",");
                                buf_add(out_norm, m, (size_t)(mv1 - m));
                            }
                            free(kn);
                            m = js_skip_ws(mv1, main_e);
                            if (m < main_e && *m == ',') m++;
                        }
                        buf_adds(out_norm, "}");
                        free(t0); free(t1);
                        return 2; /* Q4TT_PK_JSON (nullable union) */
                    }
                    free(t0); free(t1);
                }
            }
        }
    }
    buf_add(out_norm, use0, (size_t)(use1 - use0));
    const char *ev0 = NULL, *ev1 = NULL;
    int has_enum = js_obj_get(use0, use1, "enum", &ev0, &ev1);
    if (js_obj_get(use0, use1, "type", &tv0, &tv1)) {
        tv0 = js_skip_ws(tv0, tv1);
        if (tv0 < tv1 && *tv0 == '[') return 2; /* Q4TT_PK_JSON */
        char *ts = js_unescape_string(tv0, tv1, NULL);
        int is_str = (ts && strcmp(ts, "string") == 0);
        free(ts);
        if (is_str) return has_enum ? 1 : 0;
        return 2;
    }
    if (has_enum) {
        const char *fe = js_skip_ws(ev0 + 1, ev1);
        return (fe < ev1 && *fe == '"') ? 1 : 2;
    }
    const char *pv0 = NULL, *pv1 = NULL, *it0 = NULL, *it1 = NULL;
    if (js_obj_get(use0, use1, "properties", &pv0, &pv1) || js_obj_get(use0, use1, "items", &it0, &it1)) {
        return 2;
    }
    return 0;
}

static int q4_cd_parse_structural_tag_spec(const char *st0, const char *st1,
                                           Q4ConstrainedCtx *cd,
                                           char *err, size_t err_cap) {
    (void)cd;
    st0 = js_skip_ws(st0, st1);
    if (st0 >= st1 || *st0 != '{') {
        snprintf(err, err_cap, "structural_tag must be a JSON object");
        return -1;
    }
    const char *tp0 = NULL, *tp1 = NULL;
    if (js_obj_get(st0, st1, "type", &tp0, &tp1)) {
        char *tps = js_unescape_string(js_skip_ws(tp0, tp1), tp1, NULL);
        int ok_tp = (tps && strcmp(tps, "structural_tag") == 0);
        free(tps);
        if (!ok_tp) {
            snprintf(err, err_cap, "structural_tag.type must be 'structural_tag'");
            return -1;
        }
    }
    const char *tr0 = NULL, *tr1 = NULL, *sr0 = NULL, *sr1 = NULL;
    if (!js_obj_get(st0, st1, "triggers", &tr0, &tr1) || *js_skip_ws(tr0, tr1) != '[' || !js_array_is_nonempty(tr0, tr1)) {
        snprintf(err, err_cap, "structural_tag requires non-empty triggers string array");
        return -1;
    }
    if (!js_obj_get(st0, st1, "structures", &sr0, &sr1) || *js_skip_ws(sr0, sr1) != '[' || !js_array_is_nonempty(sr0, sr1)) {
        snprintf(err, err_cap, "structural_tag requires non-empty structures array");
        return -1;
    }

    char *trigs[16];
    int n_trigs = 0;
    const char *p = js_skip_ws(tr0, tr1) + 1;
    while (p < tr1) {
        p = js_skip_ws(p, tr1);
        if (p >= tr1 || *p == ']') break;
        const char *ee = js_skip_value(p, tr1);
        if (!ee || *p != '"') {
            for (int i = 0; i < n_trigs; i++) free(trigs[i]);
            snprintf(err, err_cap, "structural_tag triggers must be non-empty strings");
            return -1;
        }
        size_t tl = 0;
        char *ts = js_unescape_string(p, ee, &tl);
        if (!ts || tl == 0 || tl > 64 || n_trigs >= 16) {
            free(ts);
            for (int i = 0; i < n_trigs; i++) free(trigs[i]);
            snprintf(err, err_cap, "invalid or excessive trigger in structural_tag");
            return -1;
        }
        trigs[n_trigs++] = ts;
        p = js_skip_ws(ee, tr1);
        if (p < tr1 && *p == ',') p++;
    }

#ifdef QWEN4_HAS_COAX_BUNDLE
    cd->tt_sc = (coax_t_Q4ToolTagSchema *)calloc(1, sizeof(coax_t_Q4ToolTagSchema));
    if (!cd->tt_sc) {
        for (int i = 0; i < n_trigs; i++) free(trigs[i]);
        snprintf(err, err_cap, "oom allocating Q4ToolTagSchema");
        return -1;
    }
    coax_v_t_Q4ToolTagSchema scv = { cd->tt_sc, 1 };
    coax_v_t_Q4ToolTagState  stv = { &cd->tt_st, 1 };
    if (q4_tt_init(scv, stv, 1 /* Q4TT_KIND_STRUCT_TAG */, 0, true, false) != 1) {
        for (int i = 0; i < n_trigs; i++) free(trigs[i]);
        free(cd->tt_sc); cd->tt_sc = NULL;
        snprintf(err, err_cap, "failed to initialize structural_tag automaton");
        return -1;
    }
    for (int i = 0; i < n_trigs; i++) {
        coax_string ctr = { trigs[i], (int64_t)strlen(trigs[i]) };
        if (q4_tt_add_trigger(scv, ctr) < 0) {
            for (int k = 0; k < n_trigs; k++) free(trigs[k]);
            free(cd->tt_sc); cd->tt_sc = NULL;
            snprintf(err, err_cap, "failed to register structural_tag trigger");
            return -1;
        }
    }
#endif

    const char *sp = js_skip_ws(sr0, sr1) + 1;
    int n_structs = 0;
    while (sp < sr1) {
        sp = js_skip_ws(sp, sr1);
        if (sp >= sr1 || *sp == ']') break;
        const char *se = js_skip_value(sp, sr1);
        if (!se || *sp != '{') {
            for (int i = 0; i < n_trigs; i++) free(trigs[i]);
#ifdef QWEN4_HAS_COAX_BUNDLE
            free(cd->tt_sc); cd->tt_sc = NULL;
#endif
            snprintf(err, err_cap, "each entry in structural_tag.structures must be an object");
            return -1;
        }
        char *beg_s = js_get_str_alloc(sp, se, "begin");
        char *end_s = js_get_str_alloc(sp, se, "end");
        const char *sc0 = NULL, *sc1 = NULL;
        int has_sc = js_obj_get(sp, se, "schema", &sc0, &sc1);
        int match_trig = 0;
        if (beg_s && beg_s[0]) {
            for (int ti = 0; ti < n_trigs; ti++) {
                size_t tl = strlen(trigs[ti]);
                if (strncmp(beg_s, trigs[ti], tl) == 0) { match_trig = 1; break; }
            }
        }
        if (!beg_s || !beg_s[0] || !end_s || !end_s[0] || !has_sc || !match_trig ||
            q4_validate_strict_schema_json(sc0, sc1, 0, err, err_cap) != 0) {
            if (!err[0]) {
                snprintf(err, err_cap, !match_trig
                    ? "structural_tag structure.begin must start with a declared trigger"
                    : "structural_tag structure requires non-empty begin, schema object, and end");
            }
            free(beg_s); free(end_s);
            for (int i = 0; i < n_trigs; i++) free(trigs[i]);
#ifdef QWEN4_HAS_COAX_BUNDLE
            free(cd->tt_sc); cd->tt_sc = NULL;
#endif
            return -1;
        }
#ifdef QWEN4_HAS_COAX_BUNDLE
        coax_string cbeg = { beg_s, (int64_t)strlen(beg_s) };
        coax_string csc  = { sc0, (int64_t)(sc1 - sc0) };
        coax_string cend = { end_s, (int64_t)strlen(end_s) };
        if (q4_tt_add_structure(scv, cbeg, csc, cend) < 0) {
            free(beg_s); free(end_s);
            for (int i = 0; i < n_trigs; i++) free(trigs[i]);
            free(cd->tt_sc); cd->tt_sc = NULL;
            snprintf(err, err_cap, "invalid or unsupported JSON schema in structural_tag structure");
            return -1;
        }
#endif
        free(beg_s);
        free(end_s);
        n_structs++;
        sp = js_skip_ws(se, sr1);
        if (sp < sr1 && *sp == ',') sp++;
    }
    for (int i = 0; i < n_trigs; i++) free(trigs[i]);
    if (n_structs <= 0) {
#ifdef QWEN4_HAS_COAX_BUNDLE
        free(cd->tt_sc); cd->tt_sc = NULL;
#endif
        snprintf(err, err_cap, "structural_tag.structures must be non-empty");
        return -1;
    }
#ifdef QWEN4_HAS_COAX_BUNDLE
    cd->mode = Q4_CD_STRUCTURAL_TAG;
#endif
    return 0;
}

static void q4_cd_free(Q4ConstrainedCtx *cd);

static int q4_cd_parse_request(const char *body, const char *end,
                               const char *tools_json, size_t tools_len,
                               int tc_mode, const char *tc_fn_name,
                               int parallel_tool_calls,
                               Q4ConstrainedCtx *cd, const ServerState *sv,
                               char *err, size_t err_cap) {
    memset(cd, 0, sizeof(*cd));
    cd->sv = sv;
    cd->jump_en = js_get_bool(body, end, "jump_forward", 1);

    const char *rf0 = NULL, *rf1 = NULL;
    int has_rf = js_obj_get(body, end, "response_format", &rf0, &rf1);
    if (!has_rf) {
        const char *tx0 = NULL, *tx1 = NULL;
        if (js_obj_get(body, end, "text", &tx0, &tx1) && *js_skip_ws(tx0, tx1) == '{') {
            has_rf = js_obj_get(tx0, tx1, "format", &rf0, &rf1);
        }
    }
    if (has_rf) {
        rf0 = js_skip_ws(rf0, rf1);
        if (rf1 - rf0 == 4 && memcmp(rf0, "null", 4) == 0) has_rf = 0;
    }

    const char *st_top0 = NULL, *st_top1 = NULL;
    int has_st_top = js_obj_get(body, end, "structural_tag", &st_top0, &st_top1);
    if (has_st_top) {
        st_top0 = js_skip_ws(st_top0, st_top1);
        if (st_top1 - st_top0 == 4 && memcmp(st_top0, "null", 4) == 0) has_st_top = 0;
    }

    const char *st_spec0 = NULL, *st_spec1 = NULL;
    if (has_rf) {
        if (*rf0 != '{') {
            snprintf(err, err_cap, "response_format must be a JSON object");
            return -1;
        }
        char *type_s = js_get_str_alloc(rf0, rf1, "type");
        if (!type_s || !type_s[0] || strcmp(type_s, "text") == 0) {
            free(type_s);
        } else if (strcmp(type_s, "json_object") == 0) {
            free(type_s);
            cd->js_sc = (coax_t_JsSchema *)calloc(1, sizeof(coax_t_JsSchema));
            if (!cd->js_sc) { snprintf(err, err_cap, "oom allocating JsSchema"); return -1; }
            coax_v_t_JsSchema scv = { cd->js_sc, 1 };
            coax_v_t_JsState  stv = { &cd->js_st, 1 };
            if (ink_js_init_object(scv) != 1 || ink_js_reset(scv, stv) != 1) {
                free(cd->js_sc); cd->js_sc = NULL;
                snprintf(err, err_cap, "failed to init json_object schema");
                return -1;
            }
            cd->mode = Q4_CD_JSON_OBJECT;
        } else if (strcmp(type_s, "json_schema") == 0) {
            free(type_s);
            const char *js0 = NULL, *js1 = NULL;
            const char *sc0 = NULL, *sc1 = NULL;
            if (js_obj_get(rf0, rf1, "json_schema", &js0, &js1)) {
                if (!js_obj_get(js0, js1, "schema", &sc0, &sc1)) { sc0 = js0; sc1 = js1; }
            } else if (!js_obj_get(rf0, rf1, "schema", &sc0, &sc1)) {
                snprintf(err, err_cap, "response_format json_schema missing schema object");
                return -1;
            }
            cd->js_sc = (coax_t_JsSchema *)calloc(1, sizeof(coax_t_JsSchema));
            if (!cd->js_sc) { snprintf(err, err_cap, "oom allocating JsSchema"); return -1; }
            coax_v_t_JsSchema scv = { cd->js_sc, 1 };
            coax_v_t_JsState  stv = { &cd->js_st, 1 };
            coax_string c_sc = { sc0, (int64_t)(sc1 - sc0) };
            if (ink_js_compile_schema(scv, c_sc) != 1 || ink_js_reset(scv, stv) != 1) {
                free(cd->js_sc); cd->js_sc = NULL;
                snprintf(err, err_cap, "invalid or unsupported response_format json_schema");
                return -1;
            }
            cd->mode = Q4_CD_JSON_SCHEMA;
        } else if (strcmp(type_s, "grammar") == 0) {
            free(type_s);
            char *gr_s = js_get_str_alloc(rf0, rf1, "grammar");
            int raw = (gr_s && strcmp(gr_s, "coax-raw") == 0) ? 1 : 0;
            if (!gr_s || (strcmp(gr_s, "coax-v1") != 0 && strcmp(gr_s, "coax-raw") != 0)) {
                free(gr_s);
                snprintf(err, err_cap, "unsupported grammar (expected coax-v1 or coax-raw)");
                return -1;
            }
            free(gr_s);
            coax_v_t_Q4CoaxState cxv = { &cd->cx_st, 1 };
            q4_coax_reset(cxv, raw ? true : false);
            const char *cs0 = NULL, *cs1 = NULL;
            if (js_obj_get(body, end, "coax_symbols", &cs0, &cs1) ||
                js_obj_get(rf0, rf1, "coax_symbols", &cs0, &cs1)) {
                const char *sub0 = NULL, *sub1 = NULL;
                if (js_obj_get(cs0, cs1, "structs", &sub0, &sub1)) q4_cd_seed_ns_map(&cd->cx_st, sub0, sub1, 1);
                if (js_obj_get(cs0, cs1, "enums",   &sub0, &sub1)) q4_cd_seed_ns_map(&cd->cx_st, sub0, sub1, 2);
                if (js_obj_get(cs0, cs1, "modules", &sub0, &sub1)) q4_cd_seed_ns_map(&cd->cx_st, sub0, sub1, 3);
            }
            cd->mode = raw ? Q4_CD_COAX_RAW : Q4_CD_COAX_FENCED;
        } else if (strcmp(type_s, "structural_tag") == 0) {
            free(type_s);
            if (has_st_top) {
                snprintf(err, err_cap, "conflicting structural_tag specified at both top-level and response_format");
                return -1;
            }
            const char *inner0 = NULL, *inner1 = NULL;
            if (!js_obj_get(rf0, rf1, "structures", &inner0, &inner1) &&
                js_obj_get(rf0, rf1, "structural_tag", &inner0, &inner1)) {
                st_spec0 = inner0; st_spec1 = inner1;
            } else {
                st_spec0 = rf0; st_spec1 = rf1;
            }
        } else {
            free(type_s);
            snprintf(err, err_cap, "unsupported response_format type");
            return -1;
        }
    }

    if (has_st_top) {
        if (cd->mode != Q4_CD_OFF) {
            q4_cd_free(cd);
            snprintf(err, err_cap, "conflicting structural_tag and response_format constraints");
            return -1;
        }
        st_spec0 = st_top0;
        st_spec1 = st_top1;
    }

    int has_struct_tag = (st_spec0 != NULL);
    if (has_struct_tag) {
        if (q4_cd_parse_structural_tag_spec(st_spec0, st_spec1, cd, err, err_cap) != 0) {
            q4_cd_free(cd);
            return -1;
        }
    }

    /* Inspect tools[] for tools[].function.strict / tools[].strict + conflict & schema validation */
    int any_strict = 0;
    if (tools_json && tools_len > 0) {
        const char *t0 = js_skip_ws(tools_json, tools_json + tools_len);
        const char *t1 = tools_json + tools_len;
        if (t0 < t1 && *t0 == '[') {
            const char *p = t0 + 1;
            while (p < t1) {
                p = js_skip_ws(p, t1);
                if (p >= t1 || *p == ']') break;
                const char *te = js_skip_value(p, t1);
                if (!te || *p != '{') {
                    q4_cd_free(cd);
                    snprintf(err, err_cap, "each tool in tools must be a JSON object");
                    return -1;
                }
                const char *fn0 = p, *fn1 = te;
                (void)js_obj_get(p, te, "function", &fn0, &fn1);
                const char *sv0 = NULL, *sv1 = NULL;
                int st_bool = 0;
                if (js_obj_get(fn0, fn1, "strict", &sv0, &sv1) || js_obj_get(p, te, "strict", &sv0, &sv1)) {
                    if (!q4_js_val_is_bool(sv0, sv1, &st_bool)) {
                        q4_cd_free(cd);
                        snprintf(err, err_cap, "tools[].function.strict must be a boolean");
                        return -1;
                    }
                    if (st_bool) any_strict = 1;
                }
                p = js_skip_ws(te, t1);
                if (p < t1 && *p == ',') p++;
            }
        }
    }

    int want_tool_cd = (tc_mode != Q4_TC_NONE_MODE && tools_json && tools_len > 0 &&
                        (any_strict || tc_mode == Q4_TC_REQUIRED_MODE || tc_mode == Q4_TC_NAMED_MODE));
    if (want_tool_cd && (cd->mode != Q4_CD_OFF || has_struct_tag)) {
        q4_cd_free(cd);
        snprintf(err, err_cap, "conflicting strict/required tool constraints and response_format or structural_tag");
        return -1;
    }

    if (want_tool_cd && any_strict) {
        /* Strictly validate every tool schema and compile Q4ToolTagSchema (#authority constrained-decode.coax) */
#ifdef QWEN4_HAS_COAX_BUNDLE
        cd->tt_sc = (coax_t_Q4ToolTagSchema *)calloc(1, sizeof(coax_t_Q4ToolTagSchema));
        if (!cd->tt_sc) { snprintf(err, err_cap, "oom allocating Q4ToolTagSchema"); return -1; }
        coax_v_t_Q4ToolTagSchema scv = { cd->tt_sc, 1 };
        coax_v_t_Q4ToolTagState  stv = { &cd->tt_st, 1 };
        if (q4_tt_init(scv, stv, 0 /* Q4TT_KIND_XML */, tc_mode, parallel_tool_calls != 0, false) != 1) {
            free(cd->tt_sc); cd->tt_sc = NULL;
            snprintf(err, err_cap, "failed to initialize Q4ToolTagState");
            return -1;
        }
#else
        (void)tc_fn_name;
        (void)parallel_tool_calls;
#endif
        const char *t0 = js_skip_ws(tools_json, tools_json + tools_len);
        const char *t1 = tools_json + tools_len;
        const char *p = t0 + 1;
        while (p < t1) {
            p = js_skip_ws(p, t1);
            if (p >= t1 || *p == ']') break;
            const char *te = js_skip_value(p, t1);
            const char *fn0 = p, *fn1 = te;
            (void)js_obj_get(p, te, "function", &fn0, &fn1);
            char *tname = js_get_str_alloc(fn0, fn1, "name");
            if (!tname || !tname[0]) {
                free(tname);
                q4_cd_free(cd);
                snprintf(err, err_cap, "tool definition missing non-empty function.name");
                return -1;
            }
            int is_strict = 0;
            const char *sv0 = NULL, *sv1 = NULL;
            if (js_obj_get(fn0, fn1, "strict", &sv0, &sv1) || js_obj_get(p, te, "strict", &sv0, &sv1)) {
                (void)q4_js_val_is_bool(sv0, sv1, &is_strict);
            }
            const char *pm0 = NULL, *pm1 = NULL;
            int has_params = js_obj_get(fn0, fn1, "parameters", &pm0, &pm1);
            if (has_params) {
                pm0 = js_skip_ws(pm0, pm1);
                if (pm1 - pm0 == 4 && memcmp(pm0, "null", 4) == 0) has_params = 0;
            }
            int allow_extra = is_strict ? 0 : 1;
            if (has_params) {
                if (*pm0 != '{') {
                    free(tname); q4_cd_free(cd);
                    snprintf(err, err_cap, "tool parameters must be a JSON object");
                    return -1;
                }
                if (is_strict) {
                    if (q4_validate_strict_schema_json(pm0, pm1, 0, err, err_cap) != 0) {
                        free(tname); q4_cd_free(cd);
                        return -1;
                    }
                    const char *pt0 = NULL, *pt1 = NULL;
                    if (js_obj_get(pm0, pm1, "type", &pt0, &pt1)) {
                        char *pts = js_unescape_string(js_skip_ws(pt0, pt1), pt1, NULL);
                        int ok_obj = (pts && strcmp(pts, "object") == 0);
                        free(pts);
                        if (!ok_obj) {
                            free(tname); q4_cd_free(cd);
                            snprintf(err, err_cap, "strict tool parameters.type must be 'object'");
                            return -1;
                        }
                    }
                }
                const char *ap0 = NULL, *ap1 = NULL;
                int ap_bool = 0;
                if (js_obj_get(pm0, pm1, "additionalProperties", &ap0, &ap1) &&
                    q4_js_val_is_bool(ap0, ap1, &ap_bool)) {
                    allow_extra = ap_bool;
                }
            }
#ifdef QWEN4_HAS_COAX_BUNDLE
            int elig = (tc_mode != Q4_TC_NAMED_MODE || (tc_fn_name && strcmp(tname, tc_fn_name) == 0)) ? 1 : 0;
            coax_string cname = { tname, (int64_t)strlen(tname) };
            int tidx = (int)q4_tt_add_tool(scv, cname, is_strict != 0, allow_extra != 0, elig != 0);
            if (tidx < 0) {
                snprintf(err, err_cap, "failed to register tool '%s' in Q4ToolTagSchema", tname);
                free(tname); q4_cd_free(cd);
                return -1;
            }
            if (has_params) {
                const char *pv0 = NULL, *pv1 = NULL;
                const char *rq0 = NULL, *rq1 = NULL;
                int has_rq = js_obj_get(pm0, pm1, "required", &rq0, &rq1);
                if (js_obj_get(pm0, pm1, "properties", &pv0, &pv1) && *js_skip_ws(pv0, pv1) == '{') {
                    const char *q = js_skip_ws(pv0, pv1) + 1;
                    while (q < pv1) {
                        q = js_skip_ws(q, pv1);
                        if (q >= pv1 || *q == '}') break;
                        const char *ke = js_skip_string(q, pv1);
                        if (!ke) break;
                        char *pk = js_unescape_string(q, ke, NULL);
                        const char *col = js_skip_ws(ke, pv1);
                        if (!pk || col >= pv1 || *col != ':') { free(pk); break; }
                        const char *cv0 = js_skip_ws(col + 1, pv1);
                        const char *cv1 = js_skip_value(cv0, pv1);
                        if (!cv1) { free(pk); break; }
                        int is_req = 0;
                        if (has_rq && *js_skip_ws(rq0, rq1) == '[') {
                            const char *r = js_skip_ws(rq0, rq1) + 1;
                            while (r < rq1) {
                                r = js_skip_ws(r, rq1);
                                if (r >= rq1 || *r == ']') break;
                                const char *re = js_skip_value(r, rq1);
                                if (!re) break;
                                if (*r == '"') {
                                    char *rk = js_unescape_string(r, re, NULL);
                                    if (rk && strcmp(rk, pk) == 0) is_req = 1;
                                    free(rk);
                                }
                                r = js_skip_ws(re, rq1);
                                if (r < rq1 && *r == ',') r++;
                            }
                        }
                        Buf norm_sc = {0};
                        int pkind = q4_classify_and_norm_param_schema(cv0, cv1, &norm_sc);
                        coax_string cpk = { pk, (int64_t)strlen(pk) };
                        coax_string cps = { norm_sc.data ? norm_sc.data : "{}", (int64_t)norm_sc.len };
                        int prc = (int)q4_tt_add_param(scv, tidx, cpk, pkind, is_req != 0, cps);
                        buf_free(&norm_sc);
                        free(pk);
                        if (prc < 0 && is_strict) {
                            free(tname); q4_cd_free(cd);
                            snprintf(err, err_cap, "invalid or unsupported parameter schema in strict tool");
                            return -1;
                        }
                        q = js_skip_ws(cv1, pv1);
                        if (q < pv1 && *q == ',') q++;
                    }
                }
            }
#else
            (void)allow_extra;
#endif
            free(tname);
            p = js_skip_ws(te, t1);
            if (p < t1 && *p == ',') p++;
        }
#ifdef QWEN4_HAS_COAX_BUNDLE
        cd->mode = Q4_CD_TOOL_TAG_XML;
#endif
    }
    return 0;
}

static void q4_cd_free(Q4ConstrainedCtx *cd) {
    if (!cd) return;
    free(cd->js_sc);
    cd->js_sc = NULL;
#ifdef QWEN4_HAS_COAX_BUNDLE
    if (cd->tt_sc) {
        psionic_secure_zero(cd->tt_sc, sizeof(*cd->tt_sc));
        free(cd->tt_sc);
        cd->tt_sc = NULL;
    }
    psionic_secure_zero(&cd->tt_st, sizeof(cd->tt_st));
#endif
    psionic_secure_zero(&cd->cx_st, sizeof(cd->cx_st));
    cd->mode = Q4_CD_OFF;
}

static Q4CdStateSnap q4_cd_snap_from_ctx(const Q4ConstrainedCtx *cd) {
    Q4CdStateSnap s;
    memset(&s, 0, sizeof(s));
    if (cd) {
        s.js = cd->js_st;
        s.cx = cd->cx_st;
#ifdef QWEN4_HAS_COAX_BUNDLE
        s.tt = cd->tt_st;
#endif
    }
    return s;
}

static int q4_cd_tok_allowed_snap(const Q4ConstrainedCtx *cd, const Q4CdStateSnap *in_st,
                                  int32_t tok_id, Q4CdStateSnap *out_st) {
    if (!cd || !in_st || !cd->sv || tok_id < 0 || tok_id >= cd->sv->cd_n_vocab) return 0;
    const ServerState *sv = cd->sv;
    int mode = cd->mode;
    if (sv->cd_tok_stop[tok_id]) {
        if (mode == Q4_CD_JSON_OBJECT || mode == Q4_CD_JSON_SCHEMA) {
            coax_t_JsState st_c = in_st->js;
            coax_v_t_JsSchema scv = { cd->js_sc, 1 };
            coax_v_t_JsState  stv = { &st_c, 1 };
            if (ink_js_can_finish(scv, stv) == 1) {
                if (out_st) { *out_st = *in_st; out_st->js = st_c; }
                return 1;
            }
            return 0;
        }
        if (mode == Q4_CD_COAX_FENCED || mode == Q4_CD_COAX_RAW) {
            coax_t_Q4CoaxState st_c = in_st->cx;
            coax_v_t_Q4CoaxState cxv = { &st_c, 1 };
            if (q4_coax_can_finish(cxv) == 1) {
                if (out_st) { *out_st = *in_st; out_st->cx = st_c; }
                return 1;
            }
            return 0;
        }
#ifdef QWEN4_HAS_COAX_BUNDLE
        if (mode == Q4_CD_TOOL_TAG_XML || mode == Q4_CD_STRUCTURAL_TAG) {
            if (!cd->tt_sc) return 0;
            coax_t_Q4ToolTagState st_c = in_st->tt;
            coax_v_t_Q4ToolTagSchema scv = { cd->tt_sc, 1 };
            coax_v_t_Q4ToolTagState  stv = { &st_c, 1 };
            if (q4_tt_can_finish(scv, stv) == 1) {
                if (out_st) { *out_st = *in_st; out_st->tt = st_c; }
                return 1;
            }
            return 0;
        }
#endif
        return 1;
    }
    if (sv->cd_tok_special[tok_id]) {
        if (!((mode == Q4_CD_TOOL_TAG_XML || mode == Q4_CD_STRUCTURAL_TAG) &&
              (tok_id == QWEN4_TOK_TOOL_CALL_OPEN || tok_id == QWEN4_TOK_TOOL_CALL_CLOSE))) {
            return 0;
        }
    }
    const uint8_t *b = sv->cd_tok_bytes[tok_id];
    uint32_t len = sv->cd_tok_lens[tok_id];
    if (!b || len == 0) return 0;
    coax_string piece = { (const char *)b, (int64_t)len };

    if (mode == Q4_CD_JSON_OBJECT || mode == Q4_CD_JSON_SCHEMA) {
        coax_t_JsState next_st = in_st->js;
        coax_v_t_JsSchema scv = { cd->js_sc, 1 };
        coax_v_t_JsState  stv = { &next_st, 1 };
        if (ink_js_step(scv, stv, piece) == 1) {
            if (out_st) { *out_st = *in_st; out_st->js = next_st; }
            return 1;
        }
        return 0;
    }
    if (mode == Q4_CD_COAX_FENCED || mode == Q4_CD_COAX_RAW) {
        coax_t_Q4CoaxState next_st = in_st->cx;
        coax_v_t_Q4CoaxState cxv = { &next_st, 1 };
        if (q4_coax_step(cxv, piece) == 1) {
            if (out_st) { *out_st = *in_st; out_st->cx = next_st; }
            return 1;
        }
        return 0;
    }
#ifdef QWEN4_HAS_COAX_BUNDLE
    if (mode == Q4_CD_TOOL_TAG_XML || mode == Q4_CD_STRUCTURAL_TAG) {
        if (!cd->tt_sc) return 0;
        coax_t_Q4ToolTagState next_st = in_st->tt;
        coax_v_t_Q4ToolTagSchema scv = { cd->tt_sc, 1 };
        coax_v_t_Q4ToolTagState  stv = { &next_st, 1 };
        if (q4_tt_step(scv, stv, piece) == 1) {
            if (out_st) { *out_st = *in_st; out_st->tt = next_st; }
            return 1;
        }
        return 0;
    }
#endif
    return 1;
}

static int q4_cd_advance_token(Q4ConstrainedCtx *cd, int32_t tok_id) {
    if (!cd || cd->mode == Q4_CD_OFF) return 1;
    Q4CdStateSnap cur = q4_cd_snap_from_ctx(cd);
    Q4CdStateSnap nxt;
    if (q4_cd_tok_allowed_snap(cd, &cur, tok_id, &nxt)) {
        cd->js_st = nxt.js;
        cd->cx_st = nxt.cx;
#ifdef QWEN4_HAS_COAX_BUNDLE
        cd->tt_st = nxt.tt;
#endif
        return 1;
    }
    return 0;
}

static int32_t q4_sample_constrained(Q4ConstrainedCtx *cd, Qwen4Session *s,
                                     const Qwen4SampleParams *sp_cfg, uint64_t *rng_state,
                                     int suppress_tool_call) {
    if (!cd || cd->mode == Q4_CD_OFF || !cd->sv || cd->sv->cd_n_vocab <= 0) {
        return sample_filtered_token(s, sp_cfg, rng_state, suppress_tool_call);
    }
    double t0_us = now_ms() * 1000.0;
    cd->mask_calls++;

    if (cd->mode == Q4_CD_JSON_OBJECT || cd->mode == Q4_CD_JSON_SCHEMA) {
        coax_v_t_JsState stv = { &cd->js_st, 1 };
        if (ink_js_is_done(stv) == 1) {
            cd->fast_hits++;
            cd->mask_total_us += (now_ms() * 1000.0 - t0_us);
            return QWEN4_TOK_IM_END;
        }
    }

    /* Fast path 1: check unconstrained sample first (< 1 us via GPU topk64!) */
    int32_t cand = sample_filtered_token(s, sp_cfg, rng_state, suppress_tool_call);
    if (qwen4_session_consume_eos_fallback(s)) {
        qwen4_session_record_eos_fallback(s);
        cd->mask_total_us += (now_ms() * 1000.0 - t0_us);
        return QWEN4_TOK_IM_END;
    }
    Q4CdStateSnap cur = q4_cd_snap_from_ctx(cd);
    if (!(suppress_tool_call && cand == QWEN4_TOK_TOOL_CALL_OPEN) &&
        q4_cd_tok_allowed_snap(cd, &cur, cand, NULL)) {
        cd->fast_hits++;
        cd->mask_total_us += (now_ms() * 1000.0 - t0_us);
        return cand;
    }

    /* Exact constrained fallback over unified-memory logits with threshold pruning */
    cd->fallback_scans++;
    const float *lg = qwen4_logits(s);
    int nv = cd->sv->cd_n_vocab;
    if (!lg || nv <= 0) {
        qwen4_session_record_eos_fallback(s);
        cd->mask_total_us += (now_ms() * 1000.0 - t0_us);
        return QWEN4_TOK_IM_END;
    }

    const int has_im = (sp_cfg && sp_cfg->mask_indent && sp_cfg->space_only_mask);
    float temp = sp_cfg ? sp_cfg->temperature : 0.0f;
    if (temp <= 1e-6f || (sp_cfg && sp_cfg->top_k == 1)) {
        int32_t win = -1;
        float win_v = -1.5e38f;
        for (int i = 0; i < nv; i++) {
            if (suppress_tool_call && i == QWEN4_TOK_TOOL_CALL_OPEN) continue;
            if (has_im && sp_cfg->space_only_mask[i]) continue;
            float v = q4_cd_adjust_logit(lg[i], i, nv, sp_cfg);
            if (!q4_cd_is_unmasked_logit(v)) continue;
            if (win >= 0 && v <= win_v) continue;
            if (q4_cd_tok_allowed_snap(cd, &cur, (int32_t)i, NULL)) {
                win = (int32_t)i;
                win_v = v;
            }
        }
        cd->mask_total_us += (now_ms() * 1000.0 - t0_us);
#ifdef QWEN4_HAS_COAX_BUNDLE
        coax_t_Q4CdEosResolve res = q4_cd_resolve_argmax_or_eos(
            (int64_t)win, win_v, (uint32_t)nv, (uint32_t)QWEN4_TOK_IM_END);
        if (res.eos_fallback != 0) qwen4_session_record_eos_fallback(s);
        return (int32_t)res.token_id;
#else
        if (win < 0) {
            qwen4_session_record_eos_fallback(s);
            return QWEN4_TOK_IM_END;
        }
        return win;
#endif
    }

    /* Compute global unmasked maximum if `min_p` filtering is active */
    const float min_p = (sp_cfg && sp_cfg->min_p > 0.0f && sp_cfg->min_p < 1.0f) ? sp_cfg->min_p : 0.0f;
    float min_p_cut = -1.5e38f;
    if (min_p > 0.0f) {
        float gmax = -1.5e38f;
        int has_gmax = 0;
        for (int i = 0; i < nv; i++) {
            if (suppress_tool_call && i == QWEN4_TOK_TOOL_CALL_OPEN) continue;
            if (has_im && sp_cfg->space_only_mask[i]) continue;
            float v = q4_cd_adjust_logit(lg[i], i, nv, sp_cfg);
            if (q4_cd_is_unmasked_logit(v) && (!has_gmax || v > gmax)) {
                gmax = v;
                has_gmax = 1;
            }
        }
        if (!has_gmax) {
            qwen4_session_record_eos_fallback(s);
            cd->mask_total_us += (now_ms() * 1000.0 - t0_us);
            return QWEN4_TOK_IM_END;
        }
        min_p_cut = gmax + temp * logf(min_p);
    }

    /* Stochastic constrained top-64 sampling (0 NaNs, deterministic EOS fallback on empty intersection) */
    const int k_cap = (sp_cfg && sp_cfg->top_k > 0 && sp_cfg->top_k < 64) ? sp_cfg->top_k : 64;
    int32_t ids[64];
    float   vals[64];
    int     nt = 0;
    float   min_v = -1.5e38f;
    int     min_idx = 0;
    for (int i = 0; i < nv; i++) {
        if (suppress_tool_call && i == QWEN4_TOK_TOOL_CALL_OPEN) continue;
        if (has_im && sp_cfg->space_only_mask[i]) continue;
        float v = q4_cd_adjust_logit(lg[i], i, nv, sp_cfg);
        if (!q4_cd_is_unmasked_logit(v)) continue;
        if (min_p > 0.0f && (!isfinite(min_p_cut) || v < min_p_cut)) continue;
        if (nt == k_cap && v <= min_v) continue;
        if (!q4_cd_tok_allowed_snap(cd, &cur, (int32_t)i, NULL)) {
            continue;
        }
        if (nt < k_cap) {
            ids[nt] = (int32_t)i;
            vals[nt] = v;
            if (nt == 0 || v < min_v) { min_v = v; min_idx = nt; }
            nt++;
        } else {
            ids[min_idx] = (int32_t)i;
            vals[min_idx] = v;
            min_v = vals[0]; min_idx = 0;
            for (int j = 1; j < k_cap; j++) {
                if (vals[j] < min_v) { min_v = vals[j]; min_idx = j; }
            }
        }
    }
    if (nt <= 0) {
        qwen4_session_record_eos_fallback(s);
        cd->mask_total_us += (now_ms() * 1000.0 - t0_us);
        return QWEN4_TOK_IM_END;
    }
    float mx = vals[0];
    for (int j = 1; j < nt; j++) if (vals[j] > mx) mx = vals[j];
    double inv_t = 1.0 / (double)temp;
    double wsum = 0.0;
    double w[64];
    for (int j = 0; j < nt; j++) {
        double d = ((double)vals[j] - (double)mx) * inv_t;
        w[j] = (d > -80.0 && isfinite(d)) ? exp(d) : 0.0;
        wsum += w[j];
    }
    if (!(wsum > 0.0) || !isfinite(wsum)) {
        qwen4_session_record_eos_fallback(s);
        cd->mask_total_us += (now_ms() * 1000.0 - t0_us);
        return QWEN4_TOK_IM_END;
    }
    uint64_t r = rng_state ? (*rng_state = *rng_state * 6364136223846793005ULL + 1442695040888963407ULL) : 1ULL;
    double u = ((double)(r >> 11) * (1.0 / 9007199254740992.0)) * wsum;
    double acc = 0.0;
    int32_t pick = ids[nt - 1];
    for (int j = 0; j < nt; j++) {
        acc += w[j];
        if (u < acc) { pick = ids[j]; break; }
    }
    cd->mask_total_us += (now_ms() * 1000.0 - t0_us);
    return pick;
}

static int q4_cd_plan_jump_forward(Q4ConstrainedCtx *cd, const Qwen4Tokenizer *tok,
                                   int32_t *out_ids, int max_ids) {
    if (!cd || cd->mode == Q4_CD_OFF || !cd->jump_en || !tok || max_ids <= 0) return 0;
    uint8_t jbuf[128];
    coax_v_u8 vb = { jbuf, 128 };
    int nb = 0;
    if (cd->mode == Q4_CD_JSON_OBJECT || cd->mode == Q4_CD_JSON_SCHEMA) {
        coax_t_JsState trial = cd->js_st;
        coax_v_t_JsSchema scv = { cd->js_sc, 1 };
        coax_v_t_JsState  stv = { &trial, 1 };
        nb = (int)q4_js_jump_forward(scv, stv, vb, 128);
    } else if (cd->mode == Q4_CD_COAX_FENCED || cd->mode == Q4_CD_COAX_RAW) {
        coax_t_Q4CoaxState trial = cd->cx_st;
        coax_v_t_Q4CoaxState cxv = { &trial, 1 };
        nb = (int)q4_coax_jump_forward(cxv, vb, 128);
    }
#ifdef QWEN4_HAS_COAX_BUNDLE
    else if ((cd->mode == Q4_CD_TOOL_TAG_XML || cd->mode == Q4_CD_STRUCTURAL_TAG) && cd->tt_sc) {
        coax_t_Q4ToolTagState trial = cd->tt_st;
        coax_v_t_Q4ToolTagSchema scv = { cd->tt_sc, 1 };
        coax_v_t_Q4ToolTagState  stv = { &trial, 1 };
        nb = (int)q4_tt_jump_forward(scv, stv, vb, 128);
        /* Hold back trailing '=' in XML `<function=` / `<parameter=` so Qwen4 BPE PAT_STR merges `=name` identically to chat-encode.coax */
        if (cd->mode == Q4_CD_TOOL_TAG_XML && nb > 0 && jbuf[nb - 1] == '=') {
            nb--;
        }
    }
#endif
    if (nb <= 0) return 0;

    int32_t tmp[64];
    size_t n_tok = 0;
    int cap = (max_ids < 64) ? max_ids : 64;
    int parse_spec = (cd->mode == Q4_CD_TOOL_TAG_XML || cd->mode == Q4_CD_STRUCTURAL_TAG) ? 1 : 0;
    if (qwen4_tokenize_segment(tok, (const char *)jbuf, (size_t)nb, parse_spec, tmp, (size_t)cap, &n_tok) != QWEN4_OK || n_tok == 0) {
        return 0;
    }
    /* Verify every tokenized piece advances the automaton cleanly without crossing past jbuf */
    Q4CdStateSnap tst = q4_cd_snap_from_ctx(cd);
    int valid_n = 0;
    for (size_t i = 0; i < n_tok; i++) {
        Q4CdStateSnap nst;
        if (!q4_cd_tok_allowed_snap(cd, &tst, tmp[i], &nst)) {
            break;
        }
        tst = nst;
        out_ids[valid_n++] = tmp[i];
    }
    return valid_n;
}

typedef struct {
    Q4ConstrainedCtx *cd;
    int               sp_phase;
    int               trunc_hit;
} Q4CdSpecCbCtx;

static int q4_cd_exec_close_cb(void *ctx_ptr, int slot_idx,
                               const int32_t *draft_toks, int accepted_count,
                               int32_t bonus_tok) {
    (void)slot_idx; (void)bonus_tok;
    Q4CdSpecCbCtx *cb = (Q4CdSpecCbCtx *)ctx_ptr;
    if (!cb || !cb->cd || cb->cd->mode == Q4_CD_OFF || accepted_count <= 0) return -1;

    /* Phase 1 (<think>): run unconstrained at full DFlash2 speed, stopping right after </think>
       so the very first content token enters constrained mode cleanly! */
    if (cb->sp_phase == 1) {
        for (int j = 0; j < accepted_count; j++) {
            if (draft_toks[j] == QWEN4_TOK_THINK_CLOSE) {
                return (j + 1 < accepted_count) ? (j + 1) : -1;
            }
        }
        return -1;
    }

    /* Phase >= 2 (content & <tool_call>): validate every accepted draft token pre-commit on stack-copied state.
       If token j violates the grammar, truncate strictly at j so KV/GDN/PLE roll back to j-1
       and verify_logits[j] lands directly in s->logits_buf for zero-extra-pass resampling! */
    if (cb->sp_phase >= 2) {
        Q4CdStateSnap tst = q4_cd_snap_from_ctx(cb->cd);
        for (int j = 0; j < accepted_count; j++) {
            Q4CdStateSnap nst;
            if (!q4_cd_tok_allowed_snap(cb->cd, &tst, draft_toks[j], &nst)) {
                cb->trunc_hit = 1;
                return j;
            }
            tst = nst;
        }
    }
    return -1;
}

static float compute_sampled_logprob(const Qwen4Session *s, int32_t tok_id) {
    const float *lg = qwen4_logits(s);
    int n_vocab = qwen4_session_vocab_size(s);
    if (!lg || tok_id < 0 || tok_id >= n_vocab) return 0.0f;
    float max_l = lg[0];
    for (int i = 1; i < n_vocab; i++) {
        if (lg[i] > max_l) max_l = lg[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; i++) {
        sum_exp += exp((double)(lg[i] - max_l));
    }
    return (float)((double)(lg[tok_id] - max_l) - log(sum_exp));
}

static void write_capture_trace_line(ServerState *sv,
                                     const char *req_id,
                                     const char *hdr, size_t hdr_len,
                                     const char *body, const char *body_end,
                                     int is_responses,
                                     int effort_code,
                                     int tc_mode,
                                     const char *finish_reason,
                                     int aborted,
                                     const int32_t *prompt_ids, int n_prompt,
                                     int cached_toks,
                                     const int32_t *comp_ids, const float *comp_lps,
                                     const uint8_t *has_lp, int n_comp,
                                     int think_toks) {
    if (!sv || sv->zdr_mode || sv->capture_fd < 0) return;

    char sess_hdr[256] = {0};
    char parent_hdr[256] = {0};
    char turn_hdr[64] = {0};
    if (!parse_http_header(hdr, hdr_len, "X-OpenCode-Session-Id", sess_hdr, sizeof(sess_hdr))) {
        (void)parse_http_header(hdr, hdr_len, "X-Session-Id", sess_hdr, sizeof(sess_hdr));
    }
    (void)parse_http_header(hdr, hdr_len, "X-Psionic-Parent-Call-Id", parent_hdr, sizeof(parent_hdr));
    (void)parse_http_header(hdr, hdr_len, "X-Psionic-Turn-Index", turn_hdr, sizeof(turn_hdr));

    char *body_sess = NULL;
    char *body_parent = NULL;
    int turn_idx = -1;
    if (turn_hdr[0]) turn_idx = atoi(turn_hdr);

    const char *md0 = NULL, *md1 = NULL;
    int has_meta = js_obj_get(body, body_end, "metadata", &md0, &md1);
    if (!sess_hdr[0]) {
        body_sess = js_get_str_alloc(body, body_end, "session_id");
        if (!body_sess && has_meta) body_sess = js_get_str_alloc(md0, md1, "session_id");
    }
    if (!parent_hdr[0]) {
        body_parent = js_get_str_alloc(body, body_end, "parent_call_id");
        if (!body_parent && has_meta) body_parent = js_get_str_alloc(md0, md1, "parent_call_id");
    }
    if (turn_idx < 0) {
        double bt = js_get_num(body, body_end, "turn_index", -1.0);
        if (bt < 0.0 && has_meta) bt = js_get_num(md0, md1, "turn_index", -1.0);
        if (bt >= 0.0) turn_idx = (int)bt;
    }
    if (turn_idx < 0) turn_idx = count_user_or_tool_turns(body);

    const char *sess_id = sess_hdr[0] ? sess_hdr : (body_sess && body_sess[0] ? body_sess : req_id);
    const char *parent_id = parent_hdr[0] ? parent_hdr : (body_parent && body_parent[0] ? body_parent : NULL);

    Buf ln = {0};
    buf_adds(&ln, "{\"schema\":\"psionic.training_trace.v1\",\"atif_version\":\"1.6\",\"call_id\":");
    buf_add_json_str(&ln, req_id, strlen(req_id));
    buf_adds(&ln, ",\"session_id\":");
    buf_add_json_str(&ln, sess_id, strlen(sess_id));
    buf_adds(&ln, ",\"parent_call_id\":");
    if (parent_id) buf_add_json_str(&ln, parent_id, strlen(parent_id));
    else buf_adds(&ln, "null");
    buf_addf(&ln, ",\"turn_index\":%d,\"timestamp_ms\":%" PRId64 ",\"endpoint\":",
             turn_idx, wall_epoch_ms());
    const char *ep = is_responses ? "/v1/responses" : "/v1/chat/completions";
    buf_add_json_str(&ln, ep, strlen(ep));
    buf_adds(&ln, ",\"engine\":");
    const char *eng = sv->backend_name ? sv->backend_name : "psionic";
    buf_add_json_str(&ln, eng, strlen(eng));
    buf_adds(&ln, ",\"model\":");
    buf_add_json_str(&ln, sv->model_id, strlen(sv->model_id));
    buf_adds(&ln, ",\"model_sha256\":");
    buf_add_json_str(&ln, sv->model_sha256, strlen(sv->model_sha256));
    const char *eff_lbl = effort_code_label(effort_code);
    const char *tc_lbl = tool_choice_mode_label(tc_mode);
    buf_adds(&ln, ",\"reasoning_effort\":");
    buf_add_json_str(&ln, eff_lbl, strlen(eff_lbl));
    buf_adds(&ln, ",\"tool_choice\":");
    buf_add_json_str(&ln, tc_lbl, strlen(tc_lbl));
    buf_adds(&ln, ",\"finish_reason\":");
    buf_add_json_str(&ln, finish_reason, strlen(finish_reason));
    buf_addf(&ln, ",\"aborted\":%s,\"prompt_tokens\":%d,\"cached_tokens\":%d,\"completion_tokens\":%d,\"think_tokens\":%d",
             aborted ? "true" : "false", n_prompt, cached_toks, n_comp, think_toks);

    buf_adds(&ln, ",\"prompt_token_ids\":[");
    for (int i = 0; i < n_prompt; i++) {
        if (i > 0) buf_add(&ln, ",", 1);
        buf_addf(&ln, "%" PRId32, prompt_ids[i]);
    }
    buf_adds(&ln, "],\"completion_token_ids\":[");
    for (int i = 0; i < n_comp; i++) {
        if (i > 0) buf_add(&ln, ",", 1);
        buf_addf(&ln, "%" PRId32, comp_ids[i]);
    }
    buf_adds(&ln, "],\"behavior_logprobs\":[");
    for (int i = 0; i < n_comp; i++) {
        if (i > 0) buf_add(&ln, ",", 1);
        if (comp_lps && has_lp && has_lp[i]) buf_addf(&ln, "%.6f", (double)comp_lps[i]);
        else buf_adds(&ln, "null");
    }
    buf_adds(&ln, "]}\n");

    if (ln.data && ln.len > 0) {
        q4_mutex_lock(&sv->capture_mu);
        size_t off = 0;
        while (off < ln.len) {
#ifdef _WIN32
            int nw = _write(sv->capture_fd, ln.data + off, (unsigned int)(ln.len - off));
#else
            ssize_t nw = write(sv->capture_fd, ln.data + off, ln.len - off);
#endif
            if (nw <= 0) {
                if (errno == EINTR) continue;
                break;
            }
            off += (size_t)nw;
        }
        q4_mutex_unlock(&sv->capture_mu);
    }

    free(body_sess);
    free(body_parent);
    buf_free(&ln);
}

/* ---- HTTP Endpoints: Lock-Free /health & /v1/models, /v1/chat/completions, /v1/responses ---- */

static int q4_compute_live_in_flight(ServerState *sv) {
    int reg_inf = psionic_abort_reg_in_flight(&sv->abort_reg);
    int busy = q4_atomic_load_int(&sv->engine_busy);
    int mu_held = q4_atomic_load_int(&sv->sv_mu_held);
    int act_sl = 0, q_reqs = 0;
#ifdef QWEN4_HAS_BATCH_SCHEDULER
    if (sv->batch_sched) {
        ps_batch_stats(sv->batch_sched, &act_sl, &q_reqs, NULL);
    }
#endif
    int sched_inf = act_sl + q_reqs;
    int inf = reg_inf > sched_inf ? reg_inf : sched_inf;
    if (inf == 0 && (busy || mu_held)) inf = 1;
    return inf;
}

static void q4_kernel_cache_telemetry(int *out_hit, double *out_compile_ms) {
#if defined(QWEN4_SERVE_NO_MAIN) && !defined(QWEN4_SERVE_HAS_HOST_TELEMETRY)
    if (out_hit) *out_hit = 0;
    if (out_compile_ms) *out_compile_ms = 0.0;
#elif defined(__APPLE__) && !defined(QWEN4_CUDA)
    if (out_hit) *out_hit = pm_last_kernel_cache_hit() ? 1 : 0;
    if (out_compile_ms) *out_compile_ms = pm_last_compile_ms();
#else
    if (out_hit) *out_hit = pc_last_kernel_cache_hit() ? 1 : 0;
    if (out_compile_ms) *out_compile_ms = pc_last_compile_ms();
#endif
}

static void handle_abort(ServerState *sv, int fd, const char *body, size_t body_len) {
    if (!psionic_peer_is_loopback(fd)) {
        send_error_json(fd, 403, "Forbidden", "POST /v1/abort requires loopback client");
        return;
    }
    int abort_all = 0;
    char target_id[PSIONIC_ABORT_REQ_ID_MAX];
    if (psionic_parse_abort_json(body, body_len, &abort_all, target_id, sizeof(target_id)) != 0) {
        send_error_json(fd, 400, "Bad Request", "invalid JSON body for /v1/abort");
        return;
    }
    int pre_inf = q4_compute_live_in_flight(sv);
    int aborted = psionic_abort_reg_trigger(&sv->abort_reg, abort_all, target_id);
    if (abort_all && aborted == 0 && pre_inf > 0) {
        aborted = pre_inf;
    }
    int post_inf = q4_compute_live_in_flight(sv);
    int draining = psionic_abort_reg_draining(&sv->abort_reg);
    int64_t alloc_bytes = q4_atomic_load_i64(&sv->allocated_mb) * 1048576LL;
    PsionicResidencySnapshot rsnap;
    psionic_sample_residency_with_peak(&sv->abort_reg.peak_footprint_bytes, alloc_bytes, &rsnap);
    char out[512];
    int n = psionic_format_abort_response_json(out, sizeof(out), aborted, post_inf, draining, &rsnap);
    send_json_resp(fd, 200, "OK", out, n > 0 ? (size_t)n : 0u);
}

static void handle_health(ServerState *sv, int fd) {
    Buf b = {0};
    int busy = q4_atomic_load_int(&sv->engine_busy);
    int64_t alloc_mb = q4_atomic_load_i64(&sv->allocated_mb);
    int64_t aborted = q4_atomic_load_i64(&sv->aborted_requests);
    int wfiles = q4_atomic_load_int(&sv->ws_files);
    int wtoks = q4_atomic_load_int(&sv->ws_tokens);
    const char *bn = sv->backend_name ? sv->backend_name : "psionic";
    buf_adds(&b, "{\"status\":\"ok\",\"backend\":");
    buf_add_json_str(&b, bn, strlen(bn));
    buf_adds(&b, ",\"model\":");
    buf_add_json_str(&b, sv->model_id, strlen(sv->model_id));
    PsionicL3Stats l3s;
    psionic_l3_get_stats(sv->l3_store, &l3s);
    Qwen4PrefixPoolStats pps;
    qwen4_prefix_pool_stats(sv->sess, &pps);
    int64_t pf_q_toks = q4_atomic_load_i64(&sv->prefill_queue_toks);
    int64_t vc_hits = q4_atomic_load_i64(&sv->vision_cache_hits);
    int64_t vc_misses = q4_atomic_load_i64(&sv->vision_cache_misses);
    int epd_act = q4_atomic_load_int(&sv->epd_encode_inflight);
    int mu_held = q4_atomic_load_int(&sv->sv_mu_held);
    q4_mutex_lock(&sv->vis_cache_mu);
    int64_t vc_used = sv->vision_cache_used_bytes;
    q4_mutex_unlock(&sv->vis_cache_mu);
    int max_sl = sv->max_slots > 0 ? sv->max_slots : 1;
    int act_sl = busy ? 1 : 0;
    int q_reqs = 0;
    int spec_src = 0, spec_k = 0;
    int64_t pforks = 0, pfork_toks = 0;
#ifdef QWEN4_HAS_BATCH_SCHEDULER
    if (sv->batch_sched) {
        ps_batch_stats(sv->batch_sched, &act_sl, &q_reqs, NULL);
        spec_src = q4_atomic_load_int(&sv->last_spec_source);
        spec_k = q4_atomic_load_int(&sv->last_spec_k);
        pforks = q4_atomic_load_i64(&sv->prefix_fork_count);
        pfork_toks = q4_atomic_load_i64(&sv->prefix_fork_saved_toks);
    }
#endif
    buf_addf(&b, ",\"engine_busy\":%s,\"sv_mu_held\":%s,\"prefill_queue_toks\":%" PRId64
                 ",\"max_slots\":%d,\"active_slots\":%d,\"queued_requests\":%d"
                 ",\"spec_source\":%d,\"spec_draft_k\":%d"
                 ",\"prefix_forks\":%" PRId64 ",\"prefix_fork_saved_tokens\":%" PRId64
                 ",\"prefix_slots\":%d,\"mtp_ready\":%s,\"vision_ready\":%s,"
                 "\"vision_cache_mb\":%d,\"vision_cache_used_bytes\":%" PRId64
                 ",\"vision_cache_hits\":%" PRId64 ",\"vision_cache_misses\":%" PRId64
                 ",\"vlm_tile_cache_hits\":%" PRId64 ",\"vlm_tile_cache_misses\":%" PRId64
                 ",\"vision_encodes_total\":%" PRIu64 ",\"epd_encode_inflight\":%d,"
                 "\"max_ctx\":%d,\"allocated_mb\":%" PRId64 ",\"ple_mmap_mb\":%" PRId64
                 ",\"aborted_requests\":%" PRId64 ",\"workspace_files\":%d,\"workspace_tokens\":%d"
                 ",\"zdr\":%s,\"cache_ttl_sec\":%d,\"disk_cache_encrypted\":%s,\"exec_vm_enabled\":%s"
                 ",\"l3_enabled\":%s,\"l3_hits_tokens\":%" PRIu64 ",\"l3_blocks_written\":%" PRIu64
                 ",\"l3_blocks_deduped\":%" PRIu64 ",\"l3_last_restore_ms\":%.3f,\"l3_last_restored_tokens\":%d"
                 ",\"prefix_max_tokens\":%d,\"prefix_vram_budget_mb\":%" PRId64 ",\"prefix_ram_budget_mb\":%" PRId64
                 ",\"g1_used_mb\":%" PRId64 ",\"g2_used_mb\":%" PRId64 ",\"g1_slots\":%d,\"g2_slots\":%d"
                 ",\"g1_hits\":%" PRIu64 ",\"g2_hits\":%" PRIu64 ",\"g1_demotions\":%" PRIu64
                 ",\"g2_promotions\":%" PRIu64 ",\"evictions\":%" PRIu64 ",\"ttl_sweeps\":%" PRIu64
                 ",\"zdr_zeroings\":%" PRIu64 ",\"last_g1_restore_ms\":%.3f,\"last_g2_restore_ms\":%.3f",
             busy ? "true" : "false",
             mu_held ? "true" : "false",
             pf_q_toks,
             max_sl, act_sl, q_reqs,
             spec_src, spec_k,
             pforks, pfork_toks,
             sv->prefix_slots,
             sv->mtp_ready ? "true" : "false",
             sv->vision_ready ? "true" : "false",
             sv->vision_cache_mb,
             vc_used,
             vc_hits,
             vc_misses,
             q4_atomic_load_i64(&sv->vlm_tile_cache_hits),
             q4_atomic_load_i64(&sv->vlm_tile_cache_misses),
             (uint64_t)qwen4_vision_encode_count(),
             epd_act,
             sv->max_ctx,
             alloc_mb,
             sv->ple_mmap_mb,
             aborted,
             wfiles,
             wtoks,
             sv->zdr_mode ? "true" : "false",
             sv->cache_ttl_sec,
             sv->encrypt_disk_cache ? "true" : "false",
             (sv->enable_exec_vm || (sv->exec_modules_dir && sv->exec_modules_dir[0])) ? "true" : "false",
             sv->l3_store ? "true" : "false",
             (uint64_t)l3s.hits_tokens,
             (uint64_t)l3s.blocks_written,
             (uint64_t)l3s.blocks_deduped,
             l3s.last_restore_ms,
             l3s.last_restored_tokens,
             pps.max_tokens,
             pps.g1_budget_mb,
             pps.g2_budget_mb,
             pps.g1_used_mb,
             pps.g2_used_mb,
             pps.g1_slots,
             pps.g2_slots,
             (uint64_t)pps.g1_hits,
             (uint64_t)pps.g2_hits,
             (uint64_t)pps.g1_demotions,
             (uint64_t)pps.g2_promotions,
             (uint64_t)pps.evictions,
             (uint64_t)pps.ttl_sweeps,
             (uint64_t)pps.zdr_zeroings + (uint64_t)q4_atomic_load_i64(&sv->slot_zdr_zeroings),
             pps.last_g1_restore_ms,
             pps.last_g2_restore_ms);
    {
        char warm_buf[PS_LORA_POOL_MAX][PS_LORA_ID_MAX];
        const char *warm_arr[PS_LORA_POOL_MAX];
        int n_warm = qwen4_sgmv_pool_list_warm(sv->sess, warm_buf, PS_LORA_POOL_MAX);
        for (int wi = 0; wi < n_warm; wi++) warm_arr[wi] = warm_buf[wi];
        if (n_warm == 0) {
            const char *act_lid = qwen4_session_active_lora_id(sv->sess);
            if (act_lid && act_lid[0]) {
                warm_arr[0] = act_lid;
                n_warm = 1;
            }
        }
        buf_addf(&b, ",\"cuda_graph_launches_total\":%" PRIu64 ",\"cuda_graph_captures_total\":%" PRIu64,
                 qwen4_cuda_graph_launches_total(sv->sess),
                 qwen4_cuda_graph_captures_total(sv->sess));
        PsPrefixPoolStats spps;
        memset(&spps, 0, sizeof(spps));
        spps.max_slots          = sv->prefix_slots;
        spps.max_tokens         = pps.max_tokens;
        spps.active_slots       = pps.active_slots;
        spps.g1_slots           = pps.g1_slots;
        spps.g2_slots           = pps.g2_slots;
        spps.g1_budget_mb       = pps.g1_budget_mb;
        spps.g2_budget_mb       = pps.g2_budget_mb;
        spps.g1_used_bytes      = pps.g1_used_mb * 1024LL * 1024LL;
        spps.g2_used_bytes      = pps.g2_used_mb * 1024LL * 1024LL;
        spps.g1_hits            = pps.g1_hits;
        spps.g2_hits            = pps.g2_hits;
        spps.misses             = pps.misses;
        spps.g1_demotions       = pps.g1_demotions;
        spps.g2_promotions      = pps.g2_promotions;
        spps.evictions          = pps.evictions;
        spps.ttl_sweeps         = pps.ttl_sweeps;
        spps.zdr_zeroings       = pps.zdr_zeroings + (uint64_t)q4_atomic_load_i64(&sv->slot_zdr_zeroings);
        spps.last_g1_restore_ms = pps.last_g1_restore_ms;
        spps.last_g2_restore_ms = pps.last_g2_restore_ms;

        PsHealthCapabilities hcap;
        memset(&hcap, 0, sizeof(hcap));
        hcap.model_family          = "qwen4";
        hcap.supports_completions  = 1;
        hcap.supports_vision       = sv->vision_ready ? 1 : 0;
        hcap.supports_dynamic_lora = 1;
        hcap.warm_loras            = warm_arr;
        hcap.n_warm_loras          = n_warm;
        hcap.prefix_pool_stats     = &spps;

        PsJsonBuf cbuf = {0};
        if (ps_format_health_capabilities_fields(&cbuf, &hcap) == 0 && cbuf.data && cbuf.len > 0) {
            buf_add(&b, cbuf.data, cbuf.len);
        }
        ps_jbuf_free(&cbuf);
    }
    {
        int live_inf = q4_compute_live_in_flight(sv);
        int draining = psionic_abort_reg_draining(&sv->abort_reg);
        PsionicResidencySnapshot rsnap;
        psionic_sample_residency_with_peak(&sv->abort_reg.peak_footprint_bytes, alloc_mb * 1048576LL, &rsnap);
        char rfields[320];
        int rn = psionic_format_residency_fields_json(rfields, sizeof(rfields), live_inf, draining, &rsnap);
        if (rn > 0) buf_add(&b, rfields, (size_t)rn);
        int kc_hit = 0, kc_workers = 1;
        double kc_ms = 0.0;
        q4_kernel_cache_telemetry(&kc_hit, &kc_ms);
        if (sv->sess) qwen4_session_kernel_cache_telemetry(sv->sess, NULL, NULL, &kc_workers);
        buf_addf(&b, ",\"kernel_cache_hit\":%s,\"compile_ms\":%.3f,\"compile_workers\":%d"
                     ",\"prefill_profile\":\"%s\",\"prefill_namespace\":\"%s\",\"lossy_prefill\":%s",
                 kc_hit ? "true" : "false", kc_ms, kc_workers,
                 q4_prefill_profile_label(sv->prefill_profile),
                 q4_prefill_namespace_label(sv->prefill_profile),
                 sv->prefill_profile == 1 ? "true" : "false");
    }
    buf_adds(&b, "}");
    send_json_resp(fd, 200, "OK", b.data, b.len);
    buf_free(&b);
}

static void buf_add_prom_escaped(Buf *b, const char *s) {
    if (!s) return;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '\\') buf_adds(b, "\\\\");
        else if (*p == '"') buf_adds(b, "\\\"");
        else if (*p == '\n') buf_adds(b, "\\n");
        else if (*p >= 0x20 && *p < 0x7f) buf_add(b, (const char *)p, 1);
    }
}

static int q4_is_metrics_authorized(const ServerState *sv, int fd, const char *hdr, size_t hdr_len) {
    if (sv && sv->metrics_token[0] && hdr && hdr_len > 0) {
        char auth_hdr[320] = {0};
        if (psionic_extract_http_header(hdr, hdr_len, "Authorization", auth_hdr, sizeof(auth_hdr))) {
            const char *p = auth_hdr;
            if (strncasecmp(p, "Bearer ", 7) == 0) {
                p += 7;
                while (*p == ' ' || *p == '\t') p++;
                size_t want_n = strlen(sv->metrics_token);
                size_t got_n = strlen(p);
                unsigned char diff = (want_n == got_n) ? 0u : 1u;
                size_t cmp_n = want_n < got_n ? want_n : got_n;
                for (size_t i = 0; i < cmp_n; i++) {
                    diff |= (unsigned char)sv->metrics_token[i] ^ (unsigned char)p[i];
                }
                if (diff == 0u && want_n > 0u) return 1;
            }
        }
        return 0;
    }
    struct sockaddr_storage ss;
    memset(&ss, 0, sizeof(ss));
#ifdef _WIN32
    int slen = (int)sizeof(ss);
    if (getpeername((SOCKET)(uintptr_t)fd, (struct sockaddr *)&ss, &slen) != 0) return 0;
#else
    socklen_t slen = (socklen_t)sizeof(ss);
    if (getpeername(fd, (struct sockaddr *)&ss, &slen) != 0) return 0;
#endif
    if (ss.ss_family == AF_INET) {
        const struct sockaddr_in *sin = (const struct sockaddr_in *)&ss;
        return ((ntohl(sin->sin_addr.s_addr) >> 24) & 0xFFu) == 127u;
    }
    if (ss.ss_family == AF_INET6) {
        const struct sockaddr_in6 *sin6 = (const struct sockaddr_in6 *)&ss;
        const uint8_t *a = sin6->sin6_addr.s6_addr;
        int is_v6_lo = 1;
        for (int i = 0; i < 15; i++) { if (a[i] != 0) { is_v6_lo = 0; break; } }
        if (is_v6_lo && a[15] == 1) return 1;
        if (a[10] == 0xFF && a[11] == 0xFF && a[12] == 127) {
            int zeros = 1;
            for (int i = 0; i < 10; i++) { if (a[i] != 0) { zeros = 0; break; } }
            if (zeros) return 1;
        }
    }
    return 0;
}

static void emit_prom_int_hist(Buf *b, const char *name, const char *help,
                               const Q4AtomicI64 *bins, const Q4AtomicI64 *sum,
                               const int64_t *bounds, int n_bounds) {
    buf_addf(b, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name);
    int64_t cum = 0;
    for (int i = 0; i < n_bounds; i++) {
        cum += q4_atomic_load_i64(&bins[i]);
        buf_addf(b, "%s_bucket{le=\"%" PRId64 "\"} %" PRId64 "\n", name, bounds[i], cum);
    }
    cum += q4_atomic_load_i64(&bins[n_bounds]);
    buf_addf(b, "%s_bucket{le=\"+Inf\"} %" PRId64 "\n", name, cum);
    buf_addf(b, "%s_sum %" PRId64 "\n%s_count %" PRId64 "\n", name, q4_atomic_load_i64(sum), name, cum);
}

static void emit_prom_ms_hist(Buf *b, const char *name, const char *help,
                              const Q4AtomicI64 *bins, const Q4AtomicI64 *sum_us,
                              const double *bounds, int n_bounds) {
    buf_addf(b, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name);
    int64_t cum = 0;
    for (int i = 0; i < n_bounds; i++) {
        cum += q4_atomic_load_i64(&bins[i]);
        buf_addf(b, "%s_bucket{le=\"%.0f\"} %" PRId64 "\n", name, bounds[i], cum);
    }
    cum += q4_atomic_load_i64(&bins[n_bounds]);
    buf_addf(b, "%s_bucket{le=\"+Inf\"} %" PRId64 "\n", name, cum);
    double sum_ms = (double)q4_atomic_load_i64(sum_us) * 1e-3;
    buf_addf(b, "%s_sum %.3f\n%s_count %" PRId64 "\n", name, sum_ms, name, cum);
}

static void handle_metrics(ServerState *sv, int fd, const char *hdr, size_t hdr_len) {
    if (!q4_is_metrics_authorized(sv, fd, hdr, hdr_len)) {
        send_error_json(fd, 403, "Forbidden", "metrics endpoint restricted to loopback or authenticated scraper");
        return;
    }
    if (!q4_atomic_load_int(&sv->sv_mu_held) && q4_mutex_trylock(&sv->mu)) {
        q4_refresh_pool_snaps_locked(sv);
        q4_mutex_unlock(&sv->mu);
    }

    int busy = q4_atomic_load_int(&sv->engine_busy);
    int act_sl = busy ? 1 : 0;
    int q_reqs = 0;
    int pf_chunk = q4_atomic_load_int(&sv->last_prefill_chunk_toks);
#ifdef QWEN4_HAS_BATCH_SCHEDULER
    if (sv->batch_sched) {
        ps_batch_stats(sv->batch_sched, &act_sl, &q_reqs, NULL);
        int sched_chunk = ps_batch_last_prefill_chunk(sv->batch_sched);
        if (sched_chunk > 0) pf_chunk = sched_chunk;
    }
#endif
    if (pf_chunk <= 0) pf_chunk = 256;

    int64_t drafted = q4_atomic_load_i64(&sv->prom.spec_drafted_total);
    int64_t accepted = q4_atomic_load_i64(&sv->prom.spec_accepted_total);
    double spec_rate = drafted > 0 ? ((double)accepted / (double)drafted) : 0.0;
    static const char *const k_dr_lbl[4] = { "tool_scaffold", "ngram_ast", "dflash2", "mtp" };
    int64_t dr_drafted[4], dr_accepted[4];
    double dr_rate[4];
    for (int di = 0; di < 4; di++) {
        dr_drafted[di]  = q4_atomic_load_i64(&sv->prom.spec_drafter_drafted[di + 1]);
        dr_accepted[di] = q4_atomic_load_i64(&sv->prom.spec_drafter_accepted[di + 1]);
        dr_rate[di]     = dr_drafted[di] > 0 ? ((double)dr_accepted[di] / (double)dr_drafted[di]) : 0.0;
    }
    int active_spec_k = q4_atomic_load_int(&sv->prom.spec_active_k);

    int64_t alloc_bytes = q4_atomic_load_i64(&sv->allocated_mb) * 1024LL * 1024LL;
    int64_t g1_bytes = q4_atomic_load_i64(&sv->g1_used_bytes_snap);
    int64_t g2_bytes = q4_atomic_load_i64(&sv->g2_used_bytes_snap);
    int64_t zdr_zeros = q4_atomic_load_i64(&sv->pool_zdr_zeroings_snap) + q4_atomic_load_i64(&sv->slot_zdr_zeroings);
    int64_t aborted = q4_atomic_load_i64(&sv->aborted_requests);

    Buf mb = {0}, bb = {0};
    buf_add_prom_escaped(&mb, sv->model_id ? sv->model_id : "qwen4");
    buf_add_prom_escaped(&bb, sv->backend_name ? sv->backend_name : "psionic");
    const char *m_esc = mb.data ? mb.data : "qwen4";
    const char *b_esc = bb.data ? bb.data : "psionic";

    Buf out = {0};
    static const char *const k_st_lbl[4] = { "2xx", "4xx", "5xx", "aborted" };
    buf_adds(&out, "# HELP psionic_requests_total Total inference requests by HTTP/lifecycle status.\n"
                   "# TYPE psionic_requests_total counter\n");
    for (int s = 0; s < 4; s++) {
        buf_addf(&out, "psionic_requests_total{status=\"%s\",model=\"%s\",backend=\"%s\"} %" PRId64 "\n",
                 k_st_lbl[s], m_esc, b_esc, q4_atomic_load_i64(&sv->prom.req_total[s]));
    }

    emit_prom_int_hist(&out, "psionic_isl_tokens", "Input sequence length in tokens.",
                       sv->prom.isl_bins, &sv->prom.isl_sum, k_q4_isl_bounds, Q4_PROM_ISL_BINS - 1);
    emit_prom_int_hist(&out, "psionic_osl_tokens", "Output sequence length in tokens.",
                       sv->prom.osl_bins, &sv->prom.osl_sum, k_q4_osl_bounds, Q4_PROM_OSL_BINS - 1);
    emit_prom_ms_hist(&out, "psionic_ttft_ms", "Time to first token in milliseconds.",
                      sv->prom.ttft_bins, &sv->prom.ttft_sum_us, k_q4_ttft_bounds, Q4_PROM_TTFT_BINS - 1);
    emit_prom_ms_hist(&out, "psionic_itl_ms", "Inter-token latency in milliseconds.",
                      sv->prom.itl_bins, &sv->prom.itl_sum_us, k_q4_itl_bounds, Q4_PROM_ITL_BINS - 1);
    emit_prom_ms_hist(&out, "psionic_e2e_ms", "End-to-end request duration in milliseconds.",
                      sv->prom.e2e_bins, &sv->prom.e2e_sum_us, k_q4_e2e_bounds, Q4_PROM_E2E_BINS - 1);

    buf_addf(&out,
             "# HELP psionic_prefix_cache_tokens_total Prompt tokens served by prefix cache tier.\n"
             "# TYPE psionic_prefix_cache_tokens_total counter\n"
             "psionic_prefix_cache_tokens_total{tier=\"g1\"} %" PRId64 "\n"
             "psionic_prefix_cache_tokens_total{tier=\"g2\"} %" PRId64 "\n"
             "psionic_prefix_cache_tokens_total{tier=\"miss\"} %" PRId64 "\n"
             "# HELP psionic_active_slots Currently active inference batch slots.\n"
             "# TYPE psionic_active_slots gauge\n"
             "psionic_active_slots %d\n"
             "# HELP psionic_max_slots Configured maximum inference batch slots.\n"
             "# TYPE psionic_max_slots gauge\n"
             "psionic_max_slots %d\n"
             "# HELP psionic_queue_depth Requests currently queued waiting for an inference slot.\n"
             "# TYPE psionic_queue_depth gauge\n"
             "psionic_queue_depth %d\n"
             "# HELP psionic_prefill_chunk_tokens Current adaptive prefill chunk token budget.\n"
             "# TYPE psionic_prefill_chunk_tokens gauge\n"
             "psionic_prefill_chunk_tokens %d\n"
             "# HELP psionic_spec_accept_rate Speculative decoding draft token acceptance ratio.\n"
             "# TYPE psionic_spec_accept_rate gauge\n"
             "psionic_spec_accept_rate %.6f\n"
             "psionic_spec_accept_rate{drafter=\"%s\"} %.6f\n"
             "psionic_spec_accept_rate{drafter=\"%s\"} %.6f\n"
             "psionic_spec_accept_rate{drafter=\"%s\"} %.6f\n"
             "psionic_spec_accept_rate{drafter=\"%s\"} %.6f\n"
             "# HELP psionic_spec_drafted_total Total speculative draft tokens proposed by drafter.\n"
             "# TYPE psionic_spec_drafted_total counter\n"
             "psionic_spec_drafted_total{drafter=\"%s\"} %" PRId64 "\n"
             "psionic_spec_drafted_total{drafter=\"%s\"} %" PRId64 "\n"
             "psionic_spec_drafted_total{drafter=\"%s\"} %" PRId64 "\n"
             "psionic_spec_drafted_total{drafter=\"%s\"} %" PRId64 "\n"
             "# HELP psionic_spec_accepted_total Total speculative draft tokens accepted by drafter.\n"
             "# TYPE psionic_spec_accepted_total counter\n"
             "psionic_spec_accepted_total{drafter=\"%s\"} %" PRId64 "\n"
             "psionic_spec_accepted_total{drafter=\"%s\"} %" PRId64 "\n"
             "psionic_spec_accepted_total{drafter=\"%s\"} %" PRId64 "\n"
             "psionic_spec_accepted_total{drafter=\"%s\"} %" PRId64 "\n"
             "# HELP psionic_spec_active_k Active speculation draft length K selected by K(C, accept_rate) controller.\n"
             "# TYPE psionic_spec_active_k gauge\n"
             "psionic_spec_active_k %d\n"
             "# HELP psionic_accelerator_mem_used_bytes Accelerator device memory allocated in bytes.\n"
             "# TYPE psionic_accelerator_mem_used_bytes gauge\n"
             "psionic_accelerator_mem_used_bytes %" PRId64 "\n"
             "# HELP psionic_g1_used_bytes Tier-G1 accelerator prefix cache bytes in use.\n"
             "# TYPE psionic_g1_used_bytes gauge\n"
             "psionic_g1_used_bytes %" PRId64 "\n"
             "# HELP psionic_g2_used_bytes Tier-G2 host RAM prefix cache bytes in use.\n"
             "# TYPE psionic_g2_used_bytes gauge\n"
             "psionic_g2_used_bytes %" PRId64 "\n"
             "# HELP psionic_g2_ram_used_bytes Tier-G2 host RAM prefix cache bytes in use.\n"
             "# TYPE psionic_g2_ram_used_bytes gauge\n"
             "psionic_g2_ram_used_bytes %" PRId64 "\n"
             "# HELP psionic_zdr_zeroings_total Zero-data-retention memory zeroing operations completed.\n"
             "# TYPE psionic_zdr_zeroings_total counter\n"
             "psionic_zdr_zeroings_total %" PRId64 "\n"
             "# HELP psionic_aborted_requests_total Total client-aborted or cancelled inference requests.\n"
             "# TYPE psionic_aborted_requests_total counter\n"
             "psionic_aborted_requests_total %" PRId64 "\n"
             "# HELP cuda_graph_launches_total Total CUDA Graph replays executed (including SGMV multi-LoRA).\n"
             "# TYPE cuda_graph_launches_total counter\n"
             "cuda_graph_launches_total %" PRIu64 "\n"
             "# HELP cuda_graph_captures_total Total CUDA Graph captures performed.\n"
             "# TYPE cuda_graph_captures_total counter\n"
             "cuda_graph_captures_total %" PRIu64 "\n",
             q4_atomic_load_i64(&sv->prom.prefix_toks_g1),
             q4_atomic_load_i64(&sv->prom.prefix_toks_g2),
             q4_atomic_load_i64(&sv->prom.prefix_toks_miss),
             act_sl,
             sv->max_slots > 0 ? sv->max_slots : 1,
             q_reqs,
             pf_chunk,
             spec_rate,
             k_dr_lbl[0], dr_rate[0], k_dr_lbl[1], dr_rate[1], k_dr_lbl[2], dr_rate[2], k_dr_lbl[3], dr_rate[3],
             k_dr_lbl[0], dr_drafted[0], k_dr_lbl[1], dr_drafted[1], k_dr_lbl[2], dr_drafted[2], k_dr_lbl[3], dr_drafted[3],
             k_dr_lbl[0], dr_accepted[0], k_dr_lbl[1], dr_accepted[1], k_dr_lbl[2], dr_accepted[2], k_dr_lbl[3], dr_accepted[3],
             active_spec_k,
             alloc_bytes,
             g1_bytes,
             g2_bytes,
             g2_bytes,
             zdr_zeros,
             aborted,
             qwen4_cuda_graph_launches_total(sv->sess),
             qwen4_cuda_graph_captures_total(sv->sess));

    char rhdr[512];
    int hn = snprintf(rhdr, sizeof(rhdr),
                      "HTTP/1.1 200 OK\r\n"
                      "Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
                      "Cache-Control: no-store\r\n"
                      "Content-Length: %zu\r\n"
                      "Connection: close\r\n\r\n",
                      out.len);
    if (hn > 0 && (size_t)hn < sizeof(rhdr) && write_all(fd, rhdr, (size_t)hn) == 0 && out.len > 0) {
        (void)write_all(fd, out.data, out.len);
    }
    buf_free(&out);
    buf_free(&mb);
    buf_free(&bb);
}

static void handle_models(ServerState *sv, int fd) {
    Buf b = {0};
    buf_adds(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    buf_add_json_str(&b, sv->model_id, strlen(sv->model_id));
    buf_addf(&b, ",\"object\":\"model\",\"owned_by\":\"psionic\",\"max_model_len\":%d}]}",
             sv->max_ctx);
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

/* ---- Issue #1272: Hybrid Cache Receipts, model_defaults, /server_info & /health_generate ---- */

typedef struct {
    int valid;
    int anchor_slot;
    int full_kv_delta;
    int swa_delta;
    int gdn_slot_delta;
    int swa_floor;
    int engine_backed;
} Q4SrvLockReceipt;

PSIONIC_SEC_UNUSED static int q4_srv_valid_checkpoints_level(int level) {
#ifdef QWEN4_HAS_COAX_BUNDLE
    return q4_valid_checkpoints_level((int64_t)level) ? 1 : 0;
#else
    return (level == 2 || level == 3) ? 1 : 0;
#endif
}

static Q4SrvLockReceipt q4_srv_hybrid_inc_lock(ServerState *sv, int slot_idx) {
    Q4SrvLockReceipt out = { 0, -1, 0, 0, 0, 0, 0 };
    int lim = (sv && sv->prefix_slots > 0 && sv->prefix_slots <= 64) ? sv->prefix_slots : 0;
    if (!sv || slot_idx < 0 || slot_idx >= lim) return out;
#ifdef QWEN4_HAS_COAX_BUNDLE
    coax_t_Q4HybridSlot hs[64];
    memset(hs, 0, sizeof(hs));
    for (int i = 0; i < lim; i++) {
        hs[i].valid        = sv->hybrid_slots[i].valid != 0;
        hs[i].pos          = sv->hybrid_slots[i].pos;
        hs[i].swa_tokens   = sv->hybrid_slots[i].swa_tokens;
        hs[i].has_gdn_ckpt = sv->hybrid_slots[i].has_gdn_ckpt != 0;
        hs[i].is_fork      = sv->hybrid_slots[i].is_fork != 0;
        hs[i].is_endpoint  = sv->hybrid_slots[i].is_endpoint != 0;
        hs[i].lock_refs    = sv->hybrid_slots[i].lock_refs;
        hs[i].swa_lock_refs= sv->hybrid_slots[i].swa_lock_refs;
        hs[i].gdn_lock_refs= sv->hybrid_slots[i].gdn_lock_refs;
        hs[i].last_used    = sv->hybrid_slots[i].last_used;
        hs[i].expires_at_ms= sv->hybrid_slots[i].expires_at_ms;
        hs[i].request_tier = sv->hybrid_slots[i].request_tier;
    }
    coax_v_t_Q4HybridSlot hv = { hs, lim };
    coax_t_Q4PrefixLockReceipt r = q4_prefix_inc_lock(hv, slot_idx, 0, 64);
    if (!r.valid) return out;
    sv->hybrid_slots[slot_idx].lock_refs     = (int)hs[slot_idx].lock_refs;
    sv->hybrid_slots[slot_idx].swa_lock_refs = (int)hs[slot_idx].swa_lock_refs;
    sv->hybrid_slots[slot_idx].gdn_lock_refs = (int)hs[slot_idx].gdn_lock_refs;
    out.valid          = 1;
    out.anchor_slot    = (int)r.anchor_slot;
    out.full_kv_delta  = (int)r.full_kv_delta;
    out.swa_delta      = (int)r.swa_delta;
    out.gdn_slot_delta = (int)r.gdn_slot_delta;
    out.swa_floor      = (int)r.swa_floor;
#else
    if (!sv->hybrid_slots[slot_idx].valid || sv->hybrid_slots[slot_idx].pos <= 0) return out;
    sv->hybrid_slots[slot_idx].lock_refs++;
    if (sv->hybrid_slots[slot_idx].has_gdn_ckpt) sv->hybrid_slots[slot_idx].gdn_lock_refs++;
    out.valid          = 1;
    out.anchor_slot    = slot_idx;
    out.full_kv_delta  = sv->hybrid_slots[slot_idx].pos;
    out.gdn_slot_delta = sv->hybrid_slots[slot_idx].has_gdn_ckpt ? 1 : 0;
#endif
    return out;
}

static Q4SrvLockReceipt q4_srv_hybrid_lock_matched(ServerState *sv, uint64_t salt_id, int cached_toks) {
    Q4SrvLockReceipt out = { 0, -1, 0, 0, 0, 0, 0 };
    if (!sv || cached_toks <= 0) return out;
    if (sv->sess) {
        Qwen4PrefixLockReceipt er = qwen4_prefix_lock_matched(sv->sess, salt_id, cached_toks);
        if (er.valid) {
            out.valid          = 1;
            out.anchor_slot    = er.anchor_slot;
            out.full_kv_delta  = er.full_kv_delta;
            out.swa_delta      = er.swa_delta;
            out.gdn_slot_delta = er.gdn_slot_delta;
            out.swa_floor      = er.swa_floor;
            out.engine_backed  = 1;
            return out;
        }
        if (qwen4_prefix_slot_count(sv->sess) > 0) {
            return out;
        }
    }
    for (int hi = 0; hi < sv->prefix_slots && hi < 64; hi++) {
        if (sv->hybrid_slots[hi].valid && sv->hybrid_slots[hi].salt_id == salt_id &&
            sv->hybrid_slots[hi].pos == cached_toks) {
            return q4_srv_hybrid_inc_lock(sv, hi);
        }
    }
    return out;
}

static void q4_srv_hybrid_dec_lock(ServerState *sv, Q4SrvLockReceipt rc) {
    if (!sv || !rc.valid) return;
    if (rc.engine_backed) {
        Qwen4PrefixLockReceipt er = {
            1, rc.anchor_slot, rc.full_kv_delta, rc.swa_delta, rc.gdn_slot_delta, rc.swa_floor
        };
        (void)qwen4_prefix_unlock(sv->sess, er);
        return;
    }
    int lim = (sv->prefix_slots > 0 && sv->prefix_slots <= 64) ? sv->prefix_slots : 0;
    if (rc.anchor_slot < 0 || rc.anchor_slot >= lim) return;
#ifdef QWEN4_HAS_COAX_BUNDLE
    coax_t_Q4HybridSlot hs[64];
    memset(hs, 0, sizeof(hs));
    for (int i = 0; i < lim; i++) {
        hs[i].valid         = sv->hybrid_slots[i].valid != 0;
        hs[i].pos           = sv->hybrid_slots[i].pos;
        hs[i].swa_tokens    = sv->hybrid_slots[i].swa_tokens;
        hs[i].has_gdn_ckpt  = sv->hybrid_slots[i].has_gdn_ckpt != 0;
        hs[i].lock_refs     = sv->hybrid_slots[i].lock_refs;
        hs[i].swa_lock_refs = sv->hybrid_slots[i].swa_lock_refs;
        hs[i].gdn_lock_refs = sv->hybrid_slots[i].gdn_lock_refs;
    }
    coax_v_t_Q4HybridSlot hv = { hs, lim };
    coax_t_Q4PrefixLockReceipt cr;
    cr.valid          = 1;
    cr.anchor_slot    = rc.anchor_slot;
    cr.full_kv_delta  = rc.full_kv_delta;
    cr.swa_delta      = rc.swa_delta;
    cr.gdn_slot_delta = rc.gdn_slot_delta;
    cr.swa_floor      = rc.swa_floor;
    int32_t steps[3]  = { 0, 0, 0 };
    coax_v_s32 sv_st  = { steps, 3 };
    if (q4_prefix_dec_lock(hv, cr, sv_st)) {
        sv->hybrid_slots[rc.anchor_slot].lock_refs     = (int)hs[rc.anchor_slot].lock_refs;
        sv->hybrid_slots[rc.anchor_slot].swa_lock_refs = (int)hs[rc.anchor_slot].swa_lock_refs;
        sv->hybrid_slots[rc.anchor_slot].gdn_lock_refs = (int)hs[rc.anchor_slot].gdn_lock_refs;
    }
#else
    if (rc.gdn_slot_delta > 0 && sv->hybrid_slots[rc.anchor_slot].gdn_lock_refs > 0)
        sv->hybrid_slots[rc.anchor_slot].gdn_lock_refs--;
    if (sv->hybrid_slots[rc.anchor_slot].lock_refs > 0)
        sv->hybrid_slots[rc.anchor_slot].lock_refs--;
#endif
}

static void q4_srv_hybrid_record_save(ServerState *sv, uint64_t salt_id, int pos,
                                      int is_fork, int is_endpoint, int64_t now_ms, int64_t ttl_ms) {
    if (!sv || pos <= 0) return;
    if (sv->sess && qwen4_prefix_slot_count(sv->sess) > 0) {
        /* Engine prefix pool (`s->snaps`) authoritatively tracks hybrid checkpoints & evictions. */
        return;
    }
    int lim = (sv->prefix_slots > 0 && sv->prefix_slots <= 64) ? sv->prefix_slots : 0;
    if (lim <= 0) return;
    int target = -1;
    for (int i = 0; i < lim; i++) {
        if (sv->hybrid_slots[i].valid && sv->hybrid_slots[i].salt_id == salt_id &&
            sv->hybrid_slots[i].pos == pos && sv->hybrid_slots[i].lock_refs == 0) {
            target = i;
            break;
        }
    }
    if (target < 0) {
        for (int i = 0; i < lim; i++) {
            if (!sv->hybrid_slots[i].valid) { target = i; break; }
        }
    }
    if (target < 0) {
#ifdef QWEN4_HAS_COAX_BUNDLE
        coax_t_Q4HybridSlot hs[64];
        memset(hs, 0, sizeof(hs));
        for (int i = 0; i < lim; i++) {
            hs[i].valid         = sv->hybrid_slots[i].valid != 0;
            hs[i].pos           = sv->hybrid_slots[i].pos;
            hs[i].swa_tokens    = sv->hybrid_slots[i].swa_tokens;
            hs[i].has_gdn_ckpt  = sv->hybrid_slots[i].has_gdn_ckpt != 0;
            hs[i].is_fork       = sv->hybrid_slots[i].is_fork != 0;
            hs[i].is_endpoint   = sv->hybrid_slots[i].is_endpoint != 0;
            hs[i].lock_refs     = sv->hybrid_slots[i].lock_refs;
            hs[i].swa_lock_refs = sv->hybrid_slots[i].swa_lock_refs;
            hs[i].gdn_lock_refs = sv->hybrid_slots[i].gdn_lock_refs;
            hs[i].last_used     = sv->hybrid_slots[i].last_used;
            hs[i].expires_at_ms = sv->hybrid_slots[i].expires_at_ms;
            hs[i].request_tier  = sv->hybrid_slots[i].request_tier;
        }
        coax_v_t_Q4HybridSlot hv = { hs, lim };
        coax_t_Q4KvSupply sup = { 0, 0, 0, 0 };
        coax_t_Q4KvDemand dem = { pos, 0, 1, 1 };
        int32_t victims[8] = { 0 };
        coax_v_s32 vv = { victims, 8 };
        coax_t_Q4DemandEvictResult ev = q4_prefix_plan_evict_demand(
            hv, lim, now_ms, sv->host_request_tier, 0, sup, dem, vv);
        if (ev.n_evicted > 0) {
            q4_atomic_add_i64(&sv->cache_evictions_total, (int64_t)ev.n_evicted);
            for (int k = 0; k < (int)ev.n_evicted && k < 8; k++) {
                int vi = victims[k];
                if (vi >= 0 && vi < lim) sv->hybrid_slots[vi].valid = 0;
            }
            target = victims[0];
        }
#else
        for (int i = 0; i < lim; i++) {
            if (sv->hybrid_slots[i].lock_refs == 0 &&
                (target < 0 || sv->hybrid_slots[i].last_used < sv->hybrid_slots[target].last_used)) {
                target = i;
            }
        }
        if (target >= 0) q4_atomic_add_i64(&sv->cache_evictions_total, 1);
#endif
    }
    if (target < 0 || target >= lim) return;
    int interior_cnt = 0;
    for (int i = 0; i < lim; i++) {
        if (i != target && sv->hybrid_slots[i].valid && sv->hybrid_slots[i].has_gdn_ckpt &&
            !sv->hybrid_slots[i].is_fork && !sv->hybrid_slots[i].is_endpoint) {
            interior_cnt++;
        }
    }
    int max_interior = (lim > 2) ? (lim / 2) : 1;
    int lvl = (sv->hybrid_ckpt_level == 3) ? 3 : 2;
#ifdef QWEN4_HAS_COAX_BUNDLE
    int keep_gdn = q4_should_retain_gdn_checkpoint(lvl, is_fork != 0, is_endpoint != 0,
                                                   interior_cnt, max_interior) ? 1 : 0;
#else
    int keep_gdn = (lvl == 3 || is_fork || is_endpoint || interior_cnt < max_interior) ? 1 : 0;
#endif
    sv->hybrid_slots[target].valid         = 1;
    sv->hybrid_slots[target].pos           = pos;
    sv->hybrid_slots[target].swa_tokens    = 0;
    sv->hybrid_slots[target].has_gdn_ckpt  = keep_gdn;
    sv->hybrid_slots[target].is_fork       = is_fork ? 1 : 0;
    sv->hybrid_slots[target].is_endpoint   = is_endpoint ? 1 : 0;
    sv->hybrid_slots[target].lock_refs     = 0;
    sv->hybrid_slots[target].swa_lock_refs = 0;
    sv->hybrid_slots[target].gdn_lock_refs = 0;
    sv->hybrid_slots[target].last_used     = (int64_t)(++sv->hybrid_clock);
    sv->hybrid_slots[target].salt_id       = salt_id;
    sv->hybrid_slots[target].expires_at_ms = (ttl_ms > 0) ? (now_ms + ttl_ms) : 0;
    sv->hybrid_slots[target].request_tier  = sv->host_request_tier;
#ifdef QWEN4_HAS_COAX_BUNDLE
    if (lvl == 2) {
        coax_t_Q4HybridSlot hs[64];
        memset(hs, 0, sizeof(hs));
        for (int i = 0; i < lim; i++) {
            hs[i].valid         = sv->hybrid_slots[i].valid != 0;
            hs[i].pos           = sv->hybrid_slots[i].pos;
            hs[i].has_gdn_ckpt  = sv->hybrid_slots[i].has_gdn_ckpt != 0;
            hs[i].is_fork       = sv->hybrid_slots[i].is_fork != 0;
            hs[i].is_endpoint   = sv->hybrid_slots[i].is_endpoint != 0;
            hs[i].lock_refs     = sv->hybrid_slots[i].lock_refs;
            hs[i].gdn_lock_refs = sv->hybrid_slots[i].gdn_lock_refs;
            hs[i].last_used     = sv->hybrid_slots[i].last_used;
        }
        coax_v_t_Q4HybridSlot hv = { hs, lim };
        if (q4_prune_interior_gdn_checkpoints(hv, lvl, max_interior) > 0) {
            for (int i = 0; i < lim; i++) sv->hybrid_slots[i].has_gdn_ckpt = hs[i].has_gdn_ckpt ? 1 : 0;
        }
    }
#endif
}

static const char *q4_active_backend_str(const char *bn) {
    if (!bn) return "cpu";
    if (strstr(bn, "metal") != NULL) return "metal";
    if (strstr(bn, "cuda") != NULL)  return "cuda";
    if (strstr(bn, "tpu") != NULL)   return "tpu";
    return "cpu";
}

static int q4_parse_query_int(const char *query, const char *key, int def_val) {
    if (!query || !query[0] || !key || !key[0]) return def_val;
    size_t klen = strlen(key);
    const char *p = query;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t len = amp ? (size_t)(amp - p) : strlen(p);
        if (len > klen + 1u && strncmp(p, key, klen) == 0 && p[klen] == '=') {
            char vbuf[32];
            size_t vlen = len - klen - 1u;
            if (vlen >= sizeof(vbuf)) vlen = sizeof(vbuf) - 1u;
            memcpy(vbuf, p + klen + 1u, vlen);
            vbuf[vlen] = '\0';
            char *endp = NULL;
            long v = strtol(vbuf, &endp, 10);
            if (endp && endp != vbuf) return (int)v;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return def_val;
}

static void q4_format_usage_and_meta_json(const ServerState *sv, Buf *usage_out, Buf *meta_out, int is_responses,
                                          int prompt_toks, int comp_toks, int reason_toks,
                                          int cached_toks, int dev_toks, int host_toks, int l3_toks,
                                          int retractions) {
    if (cached_toks < 0) cached_toks = 0;
    if (dev_toks < 0) dev_toks = 0;
    if (host_toks < 0) host_toks = 0;
    if (l3_toks < 0) l3_toks = 0;
    if (retractions < 0) retractions = 0;
    /* Enforce exact invariant: device + host + l3 == cached_tokens */
    int sum = dev_toks + host_toks + l3_toks;
    if (sum != cached_toks) {
        if (cached_toks == 0) {
            dev_toks = host_toks = l3_toks = 0;
        } else if (sum == 0) {
            dev_toks = cached_toks;
        } else {
            dev_toks += (cached_toks - sum);
            if (dev_toks < 0) { dev_toks = cached_toks; host_toks = 0; l3_toks = 0; }
        }
    }
    int total_toks = prompt_toks + comp_toks;
    if (is_responses) {
        buf_addf(usage_out,
                 "{\"input_tokens\":%d,\"output_tokens\":%d,\"total_tokens\":%d,"
                 "\"input_tokens_details\":{\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":%d,\"l3\":%d}},"
                 "\"output_tokens_details\":{\"reasoning_tokens\":%d},"
                 "\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                 "\"prompt_tokens_details\":{\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":%d,\"l3\":%d}},"
                 "\"completion_tokens_details\":{\"reasoning_tokens\":%d}}",
                 prompt_toks, comp_toks, total_toks,
                 cached_toks, dev_toks, host_toks, l3_toks,
                 reason_toks,
                 prompt_toks, comp_toks,
                 cached_toks, dev_toks, host_toks, l3_toks,
                 reason_toks);
    } else {
        buf_addf(usage_out,
                 "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                 "\"prompt_tokens_details\":{\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":%d,\"l3\":%d}},"
                 "\"completion_tokens_details\":{\"reasoning_tokens\":%d}}",
                 prompt_toks, comp_toks, total_toks,
                 cached_toks, dev_toks, host_toks, l3_toks,
                 reason_toks);
    }
    int spec_k_cur = sv ? q4_atomic_load_int((Q4AtomicInt *)&sv->last_spec_k) : 0;
    int spec_bkt   = sv ? q4_atomic_load_int((Q4AtomicInt *)&sv->last_spec_bucket) : 0;
    double st_ms   = sv ? ((double)q4_atomic_load_i64((Q4AtomicI64 *)&sv->last_step_us) * 1e-3) : 0.0;
    uint64_t v_fb  = (sv && sv->sess) ? qwen4_session_verify_prefill_attn_fallbacks(sv->sess) : 0ULL;
    int prof       = sv ? sv->prefill_profile : 0;
    int64_t h0 = sv ? q4_atomic_load_i64((Q4AtomicI64 *)&sv->spec_accept_hist[0]) : 0;
    int64_t h1 = sv ? q4_atomic_load_i64((Q4AtomicI64 *)&sv->spec_accept_hist[1]) : 0;
    int64_t h2 = sv ? q4_atomic_load_i64((Q4AtomicI64 *)&sv->spec_accept_hist[2]) : 0;
    int64_t h3 = sv ? q4_atomic_load_i64((Q4AtomicI64 *)&sv->spec_accept_hist[3]) : 0;
    int64_t h4 = sv ? q4_atomic_load_i64((Q4AtomicI64 *)&sv->spec_accept_hist[4]) : 0;
    int64_t h5 = sv ? q4_atomic_load_i64((Q4AtomicI64 *)&sv->spec_accept_hist[5]) : 0;
    int64_t h6 = sv ? q4_atomic_load_i64((Q4AtomicI64 *)&sv->spec_accept_hist[6]) : 0;
    int64_t h7 = sv ? q4_atomic_load_i64((Q4AtomicI64 *)&sv->spec_accept_hist[7]) : 0;
    buf_addf(meta_out,
             "{\"num_retractions\":%d,\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":%d,\"l3\":%d},"
             "\"spec_k_current\":%d,\"spec_bucket\":%d,\"step_ms\":%.3f,"
             "\"spec_accept_hist\":[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "],"
             "\"verify_prefill_attn_fallbacks\":%" PRIu64 ","
             "\"prefill_profile\":\"%s\",\"prefill_namespace\":\"%s\",\"lossy_prefill\":%s}",
             retractions, cached_toks, dev_toks, host_toks, l3_toks,
             spec_k_cur, spec_bkt, st_ms,
             h0, h1, h2, h3, h4, h5, h6, h7,
             v_fb,
             q4_prefill_profile_label(prof), q4_prefill_namespace_label(prof),
             prof == 1 ? "true" : "false");
}

static int q4_emit_responses_lifecycle_sse(int fd, const char *req_id, const char *model_id, int64_t created) {
    const char *ev_names[2] = { "response.created", "response.in_progress" };
    for (int k = 0; k < 2; k++) {
        Buf ev = {0};
        buf_addf(&ev, "{\"type\":\"%s\",\"sequence_number\":%d,\"response\":{\"id\":", ev_names[k], k);
        buf_add_json_str(&ev, req_id, strlen(req_id));
        buf_addf(&ev, ",\"object\":\"response\",\"created_at\":%" PRId64 ",\"status\":\"in_progress\",\"model\":", created);
        buf_add_json_str(&ev, model_id, strlen(model_id));
        buf_adds(&ev, ",\"output\":[]}}");
        int rc = send_sse_event(fd, ev_names[k], ev.data);
        buf_free(&ev);
        if (rc < 0) return -1;
    }
    return 0;
}

static void q4_extract_roofline_model_spec(const Qwen4GGUF *g, const Qwen4Session *s,
                                           int max_ctx_hint, int is_cuda,
                                           PsionicRooflineModelIn *out) {
    memset(out, 0, sizeof(*out));
    int full_ctx = max_ctx_hint > 0 ? max_ctx_hint : 32768;
    if (s) {
        int sc = qwen4_session_max_ctx(s);
        if (sc > 0) full_ctx = sc;
    }
    /* Default canonical Qwen4-35B-A3B byte-exact spec (overridden below from live GGUF tensor headers). */
    out->dense_trunk_bytes         = is_cuda ? 1940000000LL  : 1903000000LL;
    out->target_lm_head_bytes      = is_cuda ? 84000000LL    : 292000000LL;
    out->routed_expert_bytes       = is_cuda ? 32640000000LL : 17216000000LL;
    out->n_experts                 = 256;
    out->top_k                     = 8;
    out->kv_bytes_per_token        = is_cuda ? 10880LL       : 7568LL;
    out->recurrent_gdn_state_bytes = is_cuda ? 30000000LL    : 31500000LL;
    out->draft_layer_bytes         = is_cuda ? 92000000LL    : 68000000LL;
    out->draft_vocab_head_bytes    = is_cuda ? 42000000LL    : 80000000LL;
    out->active_linear_params      = 3030000000LL;
    out->n_qsa_layers              = 10;
    out->n_heads                   = 16;
    out->head_dim                  = 256;
    out->wy64_gdn_flops_per_token  = 96000000LL;
    out->static_gpu_weights_bytes  = is_cuda ? 35600000000LL : 24620000000LL;
    out->full_ctx_tokens           = full_ctx;

    if (g && g->hp.n_layer > 0) {
        int64_t routed = 0;
        int64_t n_qsa = 0;
        for (int64_t il = 0; il < g->hp.n_layer && il < QWEN4_MAX_LAYERS; il++) {
            const Qwen4LayerTensors *lt = &g->layers[il];
            routed += (int64_t)lt->ffn_gate_exps.nbytes + (int64_t)lt->ffn_up_exps.nbytes +
                      (int64_t)lt->ffn_gate_up_exps.nbytes + (int64_t)lt->ffn_down_exps.nbytes;
            if (!g->hp.is_recurrent[il]) n_qsa++;
        }
        int64_t lm_bytes = g->output_tied ? (int64_t)g->tok_embd.nbytes : (int64_t)g->output.nbytes;
        int64_t tok_excl = (int64_t)g->tok_embd.nbytes + (g->output_tied ? 0LL : (int64_t)g->output.nbytes);
        int64_t dense = (int64_t)g->trunk_gpu_bytes - routed - tok_excl;
        if (dense > 0 && lm_bytes >= 0 && routed >= 0) {
            out->dense_trunk_bytes    = dense;
            out->target_lm_head_bytes = lm_bytes;
            out->routed_expert_bytes  = routed;
        }
        out->n_experts = g->hp.n_expert > 0 ? g->hp.n_expert : 0;
        out->top_k     = (out->n_experts > 0 && g->hp.n_expert_used > 0) ? g->hp.n_expert_used : 0;
        if (out->n_experts == 0) out->routed_expert_bytes = 0;
        out->n_qsa_layers = n_qsa;
        if (g->hp.n_head > 0)     out->n_heads  = g->hp.n_head;
        if (g->hp.key_length > 0) out->head_dim = g->hp.key_length;
        if (g->mtp_gpu_bytes > 0) {
            out->draft_layer_bytes      = (int64_t)g->mtp_gpu_bytes;
            out->draft_vocab_head_bytes = (lm_bytes > 0 && lm_bytes < 96000000LL) ? lm_bytes : 80000000LL;
        }
        if (g->gpu_resident_weights_bytes > 0) {
            out->static_gpu_weights_bytes = (int64_t)g->gpu_resident_weights_bytes;
        } else if (g->trunk_gpu_bytes > 0) {
            out->static_gpu_weights_bytes = (int64_t)g->trunk_gpu_bytes;
        }
    }
    if (s) {
        coax_t_Qwen4MemEstimate est = compute_session_mem_estimate(s);
        if (est.status == 0) {
            int sc = qwen4_session_max_ctx(s);
            if (sc > 0 && est.kv_cache_gpu_bytes > 0) {
                out->kv_bytes_per_token = est.kv_cache_gpu_bytes / (int64_t)sc;
            }
            if (est.recurrent_gpu_bytes > 0) {
                out->recurrent_gdn_state_bytes = est.recurrent_gpu_bytes;
            }
            int64_t st_gpu = est.weights_gpu_bytes + est.turbo_gpu_bytes + est.scratchpad_gpu_bytes;
            if (st_gpu > 0) out->static_gpu_weights_bytes = st_gpu;
        }
    }
}

static void q4_ensure_server_roofline_hw(ServerState *sv) {
    if (!sv || sv->roofline_hw.valid) return;
    const char *bn = sv->sess ? qwen4_backend_name(sv->sess) : sv->backend_name;
    if (!bn || !bn[0]) bn = "psionic-metal";
    Qwen4HwProbe hp;
    memset(&hp, 0, sizeof(hp));
    (void)qwen4_probe_hw(&hp);
    int64_t ug = 0;
    if (hp.unified_memory && hp.working_set_mb > 0) {
        int64_t ram_cap_mb = (hp.system_ram_mb * 85LL) / 100LL;
        int64_t eff_mb = (ram_cap_mb > 0 && ram_cap_mb < hp.working_set_mb) ? ram_cap_mb : hp.working_set_mb;
        ug = eff_mb * 1048576LL;
    } else if (hp.gpu_vram_total_mb > 0) {
        ug = hp.gpu_vram_total_mb * 1048576LL;
    }
    if (!psionic_roofline_cache_read(bn, hp.device_name, &sv->roofline_hw)) {
        psionic_roofline_fill_fallback_hw(bn, hp.device_name, hp.apple_family,
                                          hp.sm_major, hp.sm_minor, ug, &sv->roofline_hw);
    } else if (sv->roofline_hw.usable_gpu_bytes <= 0 && ug > 0) {
        sv->roofline_hw.usable_gpu_bytes = ug;
    }
}

static void handle_props(ServerState *sv, int fd) {
    int got_lock = q4_mutex_trylock(&sv->mu);
    Buf b = {0};
    const Qwen4EngineBudget *bg = qwen4_session_budget(sv->sess);
    const char *bn = qwen4_backend_name(sv->sess);
    const char *act_bn = q4_active_backend_str(bn);
    int is_cuda = (bn && strcmp(bn, "psionic-cuda") == 0);
    int max_ctx_now = sv->max_ctx > 0 ? sv->max_ctx : qwen4_session_max_ctx(sv->sess);
    int slots_now = sv->max_slots > 0 ? sv->max_slots : 1;
    int pfx_slots = sv->prefix_slots > 0 ? sv->prefix_slots : 0;
    int mtp_on = sv->mtp_ready ? 1 : (got_lock && qwen4_session_mtp_ready(sv->sess) ? 1 : 0);
    int df_on = qwen4_session_dflash_ready(sv->sess) ? 1 : 0;
    int vis_on = sv->vision_ready ? 1 : (got_lock && qwen4_session_vision_ready(sv->sess) ? 1 : 0);
    int64_t alloc_mb = got_lock
        ? (qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL))
        : q4_atomic_load_i64(&sv->allocated_mb);
    int64_t ple_mb = bg ? bg->ple_mmap_mb : sv->ple_mmap_mb;
    const char *lora_id = got_lock ? qwen4_session_active_lora_id(sv->sess) : NULL;
    const char *lora_path = got_lock ? qwen4_session_active_lora_path(sv->sess) : NULL;
    const char *cart_id = got_lock ? qwen4_session_active_cartridge_id(sv->sess) : NULL;
    const char *cart_path = got_lock ? qwen4_session_active_cartridge_path(sv->sess) : NULL;
    coax_t_Qwen4MemEstimate est = compute_session_mem_estimate(sv->sess);
    Qwen4PrefixPoolStats pps;
    memset(&pps, 0, sizeof(pps));
    qwen4_prefix_pool_stats(sv->sess, &pps);
    PsionicL3Stats l3s;
    memset(&l3s, 0, sizeof(l3s));
    if (sv->l3_store) psionic_l3_get_stats(sv->l3_store, &l3s);
    int64_t dev_hits  = q4_atomic_load_i64(&sv->cache_device_hits) + (int64_t)pps.g1_hits;
    int64_t host_hits = q4_atomic_load_i64(&sv->cache_host_hits) + (int64_t)pps.g2_hits;
    int64_t l3_hits   = q4_atomic_load_i64(&sv->cache_l3_hits) + (int64_t)l3s.restores;
    int64_t dev_toks  = q4_atomic_load_i64(&sv->cache_device_tokens);
    int64_t host_toks = q4_atomic_load_i64(&sv->cache_host_tokens);
    int64_t l3_toks   = q4_atomic_load_i64(&sv->cache_l3_tokens);
    int64_t evicts    = ((qwen4_prefix_slot_count(sv->sess) > 0)
                             ? (int64_t)pps.evictions
                             : q4_atomic_load_i64(&sv->cache_evictions_total)) +
                        (int64_t)l3s.lru_evictions;
    int64_t retr_tot  = q4_atomic_load_i64(&sv->num_retractions_total);

    buf_adds(&b, "{\"ok\":true,\"status\":\"ok\",\"engine_build\":\"psionic-qwen4-v2\",\"backend\":");
    buf_add_json_str(&b, bn, strlen(bn));
    buf_adds(&b, ",\"active_backend\":");
    buf_add_json_str(&b, act_bn, strlen(act_bn));
    buf_adds(&b, ",\"model\":");
    buf_add_json_str(&b, sv->model_id, strlen(sv->model_id));
    buf_adds(&b, ",\"model_id\":");
    buf_add_json_str(&b, sv->model_id, strlen(sv->model_id));
    buf_adds(&b, ",\"model_family\":\"qwen4exp\",\"architecture\":\"qwen4exp\",\"weights_sha256\":");
    buf_add_json_str(&b, sv->weights_sha256, strlen(sv->weights_sha256));
    buf_adds(&b, ",\"manifest_root\":");
    if (sv->manifest_verified && sv->manifest_root_hex[0]) {
        buf_add_json_str(&b, sv->manifest_root_hex, strlen(sv->manifest_root_hex));
    } else {
        buf_adds(&b, "null");
    }
    buf_adds(&b, ",\"lora_manifest_root\":");
    if (sv->lora_manifest_verified && sv->lora_manifest_root_hex[0]) {
        buf_add_json_str(&b, sv->lora_manifest_root_hex, strlen(sv->lora_manifest_root_hex));
    } else {
        buf_adds(&b, "null");
    }
    buf_adds(&b, ",\"active_lora_id\":");
    if (lora_id) buf_add_json_str(&b, lora_id, strlen(lora_id));
    else buf_adds(&b, "null");
    buf_adds(&b, ",\"active_lora_path\":");
    if (lora_path) buf_add_json_str(&b, lora_path, strlen(lora_path));
    else buf_adds(&b, "null");
    buf_adds(&b, ",\"active_cartridge_id\":");
    if (cart_id) buf_add_json_str(&b, cart_id, strlen(cart_id));
    else buf_adds(&b, "null");
    buf_adds(&b, ",\"active_cartridge_path\":");
    if (cart_path) buf_add_json_str(&b, cart_path, strlen(cart_path));
    else buf_adds(&b, "null");
    buf_addf(&b, ",\"max_ctx\":%d,\"kv_dtype\":\"%s\",\"mtp_ready\":%s,\"dflash_ready\":%s,\"draft_k\":%d,\"vision_ready\":%s,\"template_sha256\":",
             max_ctx_now,
             is_cuda ? "f16" : "bf16",
             mtp_on ? "true" : "false",
             df_on ? "true" : "false",
             sv->default_draft_k,
             vis_on ? "true" : "false");
    if (sv->template_sha256[0]) buf_add_json_str(&b, sv->template_sha256, strlen(sv->template_sha256));
    else buf_adds(&b, "null");
    buf_adds(&b, ",\"chat_template_override\":");
    if (sv->chat_template_override) buf_add_json_str(&b, sv->chat_template_override, strlen(sv->chat_template_override));
    else buf_adds(&b, "null");
    buf_adds(&b, ",\"thinking_control\":");
    buf_add_json_str(&b, sv->thinking_control, strlen(sv->thinking_control));
#ifdef QWEN4_HAS_COAX_BUNDLE
    int cap_strict = (sv->cd_n_vocab > 0) ? 1 : 0;
#else
    int cap_strict = 0;
#endif
    int cap_corpus = (sv->ext_corpus_ready != 0) ? 1 : 0;
    int cap_resp_store = q4_resp_store_advertised(&sv->resp_store);
    int cap_resp_compact = q4_resp_compact_advertised(&sv->resp_store);
    int resp_store_mib_eff = sv->zdr_mode ? 0 : sv->resp_store.store_mib;
    char roofline_json[1536] = "null";
    {
        q4_ensure_server_roofline_hw(sv);
        PsionicRooflineModelIn rm;
        q4_extract_roofline_model_spec(sv->sess ? qwen4_session_gguf(sv->sess) : NULL,
                                       sv->sess, max_ctx_now, is_cuda, &rm);
        int eff_k = (mtp_on || df_on) ? (sv->default_draft_k > 0 ? sv->default_draft_k : (df_on ? 7 : 3)) : 0;
        int64_t obs_milli = q4_atomic_load_i64(&sv->last_c1_milli_tok_s);
        int64_t acc_milli = q4_atomic_load_i64(&sv->last_spec_accept_milli);
        int exp_acc = (eff_k > 0) ? ((acc_milli >= 1000) ? (int)acc_milli : (1000 + eff_k * 550)) : 1000;
        PsionicRooflineComputed rcomp = psionic_roofline_compute(
            &rm, &sv->roofline_hw, 0, eff_k, slots_now, 0, exp_acc, obs_milli);
        (void)psionic_roofline_format_json_obj(roofline_json, sizeof(roofline_json),
                                               &sv->roofline_hw, &rcomp, obs_milli);
    }
    buf_addf(&b, ",\"psionic_wire_versions\":[1,2],\"max_slots\":%d,\"supports_tools\":%s,\"decoder_harness\":true,\"zdr\":%s,\"cache_ttl_sec\":%d,\"disk_cache_encrypted\":%s,"
                 "\"responses_store\":%s,\"responses_compact\":%s,\"responses_store_mib\":%d,"
                 "\"gpu_allocated_mb\":%" PRId64 ",\"ple_mmap_mb\":%" PRId64
                 ",\"estimated_device_inf_mb\":%" PRId64 ",\"estimated_host_inf_mb\":%" PRId64
                 ",\"default_generation_settings\":{\"n_ctx\":%d,\"max_ctx\":%d}"
                 ",\"capacities\":{\"max_ctx\":%d,\"max_slots\":%d,\"kv_cache_tokens\":%d,\"qsa_slots\":%d,\"gdn_slots\":%d,\"swa_slots\":0,\"prefix_slots\":%d}"
                 ",\"capabilities\":{\"strict_tools\":%s,\"structural_tag\":%s,\"external_corpus\":%s,"
                 "\"max_new_tokens_zero\":true,\"responses_api\":true,\"responses_store\":%s,\"responses_compact\":%s,\"health_generate\":true,"
                 "\"tiered_cache_telemetry\":true,\"vision\":%s,\"speculative_decoding\":%s}"
                 ",\"model_defaults\":%s"
                 ",\"roofline\":%s"
                 ",\"full_vocab_d2h_count\":%" PRIu64
                 ",\"cache_stats\":{\"device_hits\":%" PRId64 ",\"host_hits\":%" PRId64 ",\"l3_hits\":%" PRId64
                 ",\"device_tokens\":%" PRId64 ",\"host_tokens\":%" PRId64 ",\"l3_tokens\":%" PRId64
                 ",\"evictions\":%" PRId64 ",\"num_retractions_total\":%" PRId64 "}",
             slots_now,
             sv->supports_tools ? "true" : "false",
             sv->zdr_mode ? "true" : "false",
             sv->cache_ttl_sec,
             sv->encrypt_disk_cache ? "true" : "false",
             cap_resp_store ? "true" : "false",
             cap_resp_compact ? "true" : "false",
             resp_store_mib_eff,
             alloc_mb, ple_mb, est.device_inf_mb, est.host_inf_mb,
             max_ctx_now, max_ctx_now,
             max_ctx_now, slots_now, max_ctx_now, pfx_slots, pfx_slots, pfx_slots,
             cap_strict ? "true" : "false",
             cap_strict ? "true" : "false",
             cap_corpus ? "true" : "false",
             cap_resp_store ? "true" : "false",
             cap_resp_compact ? "true" : "false",
             vis_on ? "true" : "false",
             (mtp_on || df_on) ? "true" : "false",
             sv->model_defaults_json[0] ? sv->model_defaults_json : "{\"enabled\":false,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}",
             roofline_json,
             sv->sess ? qwen4_session_full_vocab_d2h_count(sv->sess) : 0ULL,
             dev_hits, host_hits, l3_hits, dev_toks, host_toks, l3_toks, evicts, retr_tot);
    if (got_lock) q4_mutex_unlock(&sv->mu);
    {
        int live_inf = q4_compute_live_in_flight(sv);
        int draining = psionic_abort_reg_draining(&sv->abort_reg);
        int kc_hit = 0;
        double kc_ms = 0.0;
        q4_kernel_cache_telemetry(&kc_hit, &kc_ms);
        PsionicResidencySnapshot rsnap;
        psionic_sample_residency_with_peak(&sv->abort_reg.peak_footprint_bytes, alloc_mb * 1048576LL, &rsnap);
        char syb_fields[1536];
        int sn = psionic_format_server_info_syb_fields_json(
            syb_fields, sizeof(syb_fields), live_inf, draining, &rsnap, kc_hit, kc_ms);
        if (sn > 0) buf_add(&b, syb_fields, (size_t)sn);
        int kc_workers = 1;
        if (sv->sess) qwen4_session_kernel_cache_telemetry(sv->sess, NULL, NULL, &kc_workers);
        int sk_cur = q4_atomic_load_int(&sv->last_spec_k);
        int sb_cur = q4_atomic_load_int(&sv->last_spec_bucket);
        double st_ms = (double)q4_atomic_load_i64(&sv->last_step_us) * 1e-3;
        uint64_t v_fb = sv->sess ? qwen4_session_verify_prefill_attn_fallbacks(sv->sess) : 0ULL;
        buf_addf(&b, ",\"allocated_mb\":%" PRId64 ",\"compile_workers\":%d"
                     ",\"spec_k_current\":%d,\"spec_bucket\":%d,\"step_ms\":%.3f"
                     ",\"spec_accept_hist\":[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "]"
                     ",\"verify_prefill_attn_fallbacks\":%" PRIu64
                     ",\"prefill_profile\":\"%s\",\"prefill_namespace\":\"%s\",\"lossy_prefill\":%s",
                 alloc_mb, kc_workers,
                 sk_cur, sb_cur, st_ms,
                 q4_atomic_load_i64(&sv->spec_accept_hist[0]),
                 q4_atomic_load_i64(&sv->spec_accept_hist[1]),
                 q4_atomic_load_i64(&sv->spec_accept_hist[2]),
                 q4_atomic_load_i64(&sv->spec_accept_hist[3]),
                 q4_atomic_load_i64(&sv->spec_accept_hist[4]),
                 q4_atomic_load_i64(&sv->spec_accept_hist[5]),
                 q4_atomic_load_i64(&sv->spec_accept_hist[6]),
                 q4_atomic_load_i64(&sv->spec_accept_hist[7]),
                 v_fb,
                 q4_prefill_profile_label(sv->prefill_profile),
                 q4_prefill_namespace_label(sv->prefill_profile),
                 sv->prefill_profile == 1 ? "true" : "false");
    }
    buf_adds(&b, "}");
    send_json_resp(fd, 200, "OK", b.data, b.len);
    buf_free(&b);
}

static int q4_exec_prefill(ServerState *sv, const int32_t *ids, int n_ids,
                           int compute_last_logits, uint64_t req_id);

static void handle_health_generate(ServerState *sv, int fd, const char *query_str) {
    double t0 = now_ms();
    int timeout_ms = q4_parse_query_int(query_str, "timeout_ms", 5000);
    if (timeout_ms < 100) timeout_ms = 100;
    if (timeout_ms > 30000) timeout_ms = 30000;
    int require_step = q4_parse_query_int(query_str, "require_step", 0);

    if (!sv || !sv->sess || g_stop || q4_atomic_load_int(&sv->stop_flag) != 0) {
        Buf b = {0};
        buf_addf(&b, "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"server_unavailable\",\"elapsed_ms\":%.1f}",
                 now_ms() - t0);
        send_json_resp(fd, 503, "Service Unavailable", b.data, b.len);
        buf_free(&b);
        return;
    }

    const char *act_bn = q4_active_backend_str(sv->backend_name);
    int64_t hb0 = q4_atomic_load_i64(&sv->gpu_step_heartbeat);
    double deadline = t0 + (double)timeout_ms;

    for (;;) {
        if (g_stop || q4_atomic_load_int(&sv->stop_flag) != 0) {
            Buf b = {0};
            buf_addf(&b, "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"server_stopping\",\"elapsed_ms\":%.1f}",
                     now_ms() - t0);
            send_json_resp(fd, 503, "Service Unavailable", b.data, b.len);
            buf_free(&b);
            return;
        }
        if (!require_step && q4_atomic_load_i64(&sv->gpu_step_heartbeat) > hb0) {
            Buf b = {0};
            buf_addf(&b, "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"%s\",\"elapsed_ms\":%.1f,\"generated_tokens\":0,\"queue_state\":\"active\"}",
                     act_bn, now_ms() - t0);
            send_json_resp(fd, 200, "OK", b.data, b.len);
            buf_free(&b);
            return;
        }
        if (q4_mutex_trylock(&sv->mu)) {
            int batch_busy = 0;
#ifdef QWEN4_HAS_BATCH_SCHEDULER
            if (sv->batch_sched) {
                int act = 0, qd = 0;
                ps_batch_stats(sv->batch_sched, &act, &qd, NULL);
                if (act > 0 || qd > 0) batch_busy = 1;
            }
#endif
            if (!batch_busy) {
                /* Run bounded 1-token forward step on isolated scratch slot (or reset scratch session)
                   with ZERO mutation, eviction, or insertion on user prefix LRU, L2, or L3 caches! */
                const int is_hsm1 = (sv->next_stage_url[0] != '\0') ? 1 : 0;
                Qwen4Session *probe_s = (!is_hsm1 && sv->health_probe_sess) ? sv->health_probe_sess : sv->sess;
                int32_t probe_tok = '\n';
                if (probe_s == sv->sess && !sv->zdr_mode) {
                    qwen4_prefix_preserve_resident(sv->sess);
                }
                qwen4_session_reset(probe_s);
                int prc = !is_hsm1
                              ? qwen4_prefill(probe_s, &probe_tok, 1, 1)
                              : q4_exec_prefill(sv, &probe_tok, 1, 1, 0);
                const float *lg = (prc == 0) ? qwen4_logits(probe_s) : NULL;
                int lg_ok = (prc == 0 && lg != NULL && isfinite(lg[0])) ? 1 : 0;
                qwen4_session_reset(probe_s);
                if (lg_ok && !is_hsm1) q4_atomic_add_i64(&sv->gpu_step_heartbeat, 1);
                q4_mutex_unlock(&sv->mu);
                Buf b = {0};
                if (lg_ok) {
                    buf_addf(&b, "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"%s\",\"elapsed_ms\":%.1f,\"generated_tokens\":1,\"queue_state\":\"idle\"}",
                             act_bn, now_ms() - t0);
                    send_json_resp(fd, 200, "OK", b.data, b.len);
                } else {
                    buf_addf(&b, "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"probe_forward_failed\",\"elapsed_ms\":%.1f}",
                             now_ms() - t0);
                    send_json_resp(fd, 503, "Service Unavailable", b.data, b.len);
                }
                buf_free(&b);
                return;
            }
            q4_mutex_unlock(&sv->mu);
            if (!require_step && q4_atomic_load_i64(&sv->gpu_step_heartbeat) > hb0) {
                Buf b = {0};
                buf_addf(&b, "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"%s\",\"elapsed_ms\":%.1f,\"generated_tokens\":0,\"queue_state\":\"active\"}",
                         act_bn, now_ms() - t0);
                send_json_resp(fd, 200, "OK", b.data, b.len);
                buf_free(&b);
                return;
            }
        }
        double now = now_ms();
        if (now >= deadline) {
            Buf b = {0};
            buf_addf(&b, "{\"ok\":false,\"status\":\"wedged\",\"error\":\"gpu_queue_timeout\",\"elapsed_ms\":%.1f}",
                     now - t0);
            send_json_resp(fd, 504, "Gateway Timeout", b.data, b.len);
            buf_free(&b);
            return;
        }
        q4_sleep_ms(5);
    }
}

static void handle_cartridge(ServerState *sv, int fd, const char *method, const char *body, size_t body_len) {
    const char *end = body ? (body + body_len) : NULL;
    char *action = (strcmp(method, "GET") == 0) ? NULL : js_get_str_alloc(body, end, "action");
    char *cpath  = (strcmp(method, "GET") == 0) ? NULL : js_get_str_alloc(body, end, "path");
    if (!cpath && strcmp(method, "GET") != 0) cpath = js_get_str_alloc(body, end, "cartridge_path");
    char *cid    = (strcmp(method, "GET") == 0) ? NULL : js_get_str_alloc(body, end, "cartridge_id");
    if (!cid && strcmp(method, "GET") != 0) cid = js_get_str_alloc(body, end, "id");

    const char *eff_act = (strcmp(method, "GET") == 0)
                        ? "status"
                        : ((action && action[0]) ? action : ((cpath && cpath[0]) ? "mount" : "status"));

    if (strcmp(eff_act, "status") == 0) {
        q4_mutex_lock(&sv->mu);
        Qwen4CartridgeInfo ci;
        int has_ci = qwen4_session_cartridge_info(sv->sess, &ci);
        int64_t alloc_mb = qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL);
        q4_mutex_unlock(&sv->mu);

        Buf out = {0};
        buf_addf(&out, "{\"ok\":true,\"action\":\"status\",\"cartridge_active\":%s,\"active_cartridge_id\":",
                 (has_ci > 0 && ci.active) ? "true" : "false");
        if (has_ci > 0 && ci.active && ci.cartridge_id[0]) buf_add_json_str(&out, ci.cartridge_id, strlen(ci.cartridge_id));
        else buf_adds(&out, "null");
        buf_adds(&out, ",\"active_cartridge_path\":");
        if (has_ci > 0 && ci.active && ci.cartridge_path[0]) buf_add_json_str(&out, ci.cartridge_path, strlen(ci.cartridge_path));
        else buf_adds(&out, "null");
        if (has_ci > 0 && ci.active) {
            buf_adds(&out, ",\"profile\":");
            buf_add_json_str(&out, ci.profile, strlen(ci.profile));
            buf_addf(&out, ",\"quant_type\":%u,\"logical_channels\":%" PRId64 ",\"padded_channels\":%" PRId64
                           ",\"pad_ratio\":%.4f,\"shard_bytes\":%" PRId64 ",\"has_shared_down_delta\":%s,\"last_mount_ms\":%.3f",
                     ci.quant_type, ci.logical_channels, ci.padded_channels, ci.pad_ratio, ci.shard_bytes,
                     ci.has_shared_down_delta ? "true" : "false", ci.last_mount_ms);
        }
        buf_addf(&out, ",\"gpu_allocated_mb\":%" PRId64 "}", alloc_mb);
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
        free(action); free(cpath); free(cid);
        return;
    }

    if (strcmp(eff_act, "unmount") == 0) {
        q4_mutex_lock(&sv->mu);
        double t0 = now_ms();
        qwen4_session_unmount_cartridge(sv->sess);
#ifdef QWEN4_HAS_BATCH_SCHEDULER
        for (int si = 0; si < sv->max_slots; si++) {
            if (sv->slot_sessions[si] && sv->slot_sessions[si] != sv->sess) {
                qwen4_session_sync_cartridge_slot(sv->slot_sessions[si], sv->sess);
            }
            sv->slot_tokens_len[si] = 0;
            sv->slot_salt_ids[si] = 0;
        }
#endif
        qwen4_ws_drafter_clear_session_secure(&sv->ws_drafter);
        double elapsed = now_ms() - t0;
        int64_t alloc_mb = qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL);
        q4_atomic_store_i64(&sv->allocated_mb, alloc_mb);
        q4_mutex_unlock(&sv->mu);

        Buf out = {0};
        buf_addf(&out, "{\"ok\":true,\"action\":\"unmount\",\"cartridge_active\":false,\"active_cartridge_id\":null,"
                       "\"active_cartridge_path\":null,\"elapsed_ms\":%.3f,\"gpu_allocated_mb\":%" PRId64 "}",
                 elapsed, alloc_mb);
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
        free(action); free(cpath); free(cid);
        return;
    }

    if (strcmp(eff_act, "mount") == 0 || strcmp(eff_act, "load") == 0) {
        if (!cpath || !cpath[0]) {
            free(action); free(cpath); free(cid);
            send_error_json(fd, 400, "Bad Request", "missing 'path' or 'cartridge_path' for Q4C1 mount");
            return;
        }
        q4_mutex_lock(&sv->mu);
        double t0 = now_ms();
        char err[512] = {0};
        int rc = qwen4_session_mount_cartridge(sv->sess, cpath, cid, err, sizeof(err));
        if (rc == 0) {
#ifdef QWEN4_HAS_BATCH_SCHEDULER
            for (int si = 0; si < sv->max_slots; si++) {
                if (sv->slot_sessions[si] && sv->slot_sessions[si] != sv->sess) {
                    qwen4_session_sync_cartridge_slot(sv->slot_sessions[si], sv->sess);
                }
                sv->slot_tokens_len[si] = 0;
                sv->slot_salt_ids[si] = 0;
            }
#endif
            qwen4_ws_drafter_clear_session_secure(&sv->ws_drafter);
        }
        double elapsed = now_ms() - t0;
        if (rc != 0) {
            q4_mutex_unlock(&sv->mu);
            Buf eb = {0};
            buf_adds(&eb, "{\"ok\":false,\"error\":");
            const char *em = err[0] ? err : "failed to mount Q4C1 cartridge";
            buf_add_json_str(&eb, em, strlen(em));
            buf_adds(&eb, "}");
            send_json_resp(fd, 400, "Bad Request", eb.data, eb.len);
            buf_free(&eb);
            free(action); free(cpath); free(cid);
            return;
        }
        Qwen4CartridgeInfo ci;
        (void)qwen4_session_cartridge_info(sv->sess, &ci);
        int64_t alloc_mb = qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL);
        q4_atomic_store_i64(&sv->allocated_mb, alloc_mb);
        q4_mutex_unlock(&sv->mu);

        Buf out = {0};
        buf_adds(&out, "{\"ok\":true,\"action\":\"mount\",\"cartridge_active\":true,\"active_cartridge_id\":");
        buf_add_json_str(&out, ci.cartridge_id, strlen(ci.cartridge_id));
        buf_adds(&out, ",\"active_cartridge_path\":");
        buf_add_json_str(&out, ci.cartridge_path, strlen(ci.cartridge_path));
        buf_adds(&out, ",\"profile\":");
        buf_add_json_str(&out, ci.profile, strlen(ci.profile));
        buf_addf(&out, ",\"quant_type\":%u,\"logical_channels\":%" PRId64 ",\"padded_channels\":%" PRId64
                       ",\"pad_ratio\":%.4f,\"shard_bytes\":%" PRId64 ",\"has_shared_down_delta\":%s,"
                       "\"elapsed_ms\":%.3f,\"gpu_allocated_mb\":%" PRId64 "}",
                 ci.quant_type, ci.logical_channels, ci.padded_channels, ci.pad_ratio, ci.shard_bytes,
                 ci.has_shared_down_delta ? "true" : "false", elapsed, alloc_mb);
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
        free(action); free(cpath); free(cid);
        return;
    }

    free(action); free(cpath); free(cid);
    send_error_json(fd, 400, "Bad Request", "unknown /v1/qwen4/cartridge/mount action (expected 'mount', 'unmount', or 'status')");
}

static void handle_lora(ServerState *sv, int fd, const char *body, size_t body_len) {
    const char *end = body + body_len;
    char *action = js_get_str_alloc(body, end, "action");
    if (!action || !action[0]) {
        free(action);
        send_error_json(fd, 400, "Bad Request", "missing 'action' in /v1/lora ('load' or 'unload')");
        return;
    }

    if (strcmp(action, "list") == 0) {
        q4_mutex_lock(&sv->mu);
        const char *aid = qwen4_session_active_lora_id(sv->sess);
        const char *apth = qwen4_session_active_lora_path(sv->sess);
        char warm_ids[PS_LORA_POOL_MAX][PS_LORA_ID_MAX];
        int n_warm = qwen4_sgmv_pool_list_warm(sv->sess, warm_ids, PS_LORA_POOL_MAX);
        Buf out = {0};
        buf_adds(&out, "{\"ok\":true,\"action\":\"list\",\"active_lora_id\":");
        if (aid && aid[0]) buf_add_json_str(&out, aid, strlen(aid)); else buf_adds(&out, "null");
        buf_adds(&out, ",\"active_lora_path\":");
        if (apth && apth[0]) buf_add_json_str(&out, apth, strlen(apth)); else buf_adds(&out, "null");
        buf_addf(&out, ",\"cuda_graph_launches_total\":%" PRIu64 ",\"cuda_graph_captures_total\":%" PRIu64 ",\"warm_loras\":[",
                 qwen4_cuda_graph_launches_total(sv->sess),
                 qwen4_cuda_graph_captures_total(sv->sess));
        if (n_warm > 0) {
            for (int i = 0; i < n_warm; i++) {
                if (i > 0) buf_adds(&out, ",");
                int is_act = (aid && strcmp(warm_ids[i], aid) == 0) ? 1 : 0;
                buf_adds(&out, "{\"lora_id\":");
                buf_add_json_str(&out, warm_ids[i], strlen(warm_ids[i]));
                buf_addf(&out, ",\"active\":%s}", is_act ? "true" : "false");
            }
        } else if (aid && aid[0]) {
            buf_adds(&out, "{\"lora_id\":");
            buf_add_json_str(&out, aid, strlen(aid));
            buf_adds(&out, ",\"path\":");
            if (apth && apth[0]) buf_add_json_str(&out, apth, strlen(apth)); else buf_adds(&out, "null");
            buf_addf(&out, ",\"scale\":%.4f,\"active\":true}", (double)qwen4_session_active_lora_scale(sv->sess));
        }
        buf_adds(&out, "]}");
        q4_mutex_unlock(&sv->mu);
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
        free(action);
        return;
    }

    if (strcmp(action, "load") == 0 || strcmp(action, "prefetch") == 0) {
        int is_prefetch = (strcmp(action, "prefetch") == 0);
        char *lpath = js_get_str_alloc(body, end, "path");
        char *lid = js_get_str_alloc(body, end, "lora_id");
        if (!lid) lid = js_get_str_alloc(body, end, "id");
        float scale = (float)js_get_num(body, end, "scale", 1.0);
        int target_slot = (int)js_get_num(body, end, "slot", -1.0);
        if (!lpath || !lpath[0]) {
            free(action); free(lpath); free(lid);
            send_error_json(fd, 400, "Bad Request", "missing 'path' for LoRA load");
            return;
        }
        char eff_lid[PS_LORA_ID_MAX];
        if (lid && lid[0]) {
            snprintf(eff_lid, sizeof eff_lid, "%s", lid);
        } else {
            const char *slp = strrchr(lpath, '/');
            snprintf(eff_lid, sizeof eff_lid, "%s", slp ? (slp + 1) : lpath);
        }
        q4_mutex_lock(&sv->mu);
        double t0 = now_ms();
        char err[512] = {0};
        int rc = 0;
        if (is_prefetch) {
            rc = qwen4_sgmv_pool_load(sv->sess, eff_lid, lpath, scale, err, sizeof(err));
        } else if (target_slot >= 0) {
            rc = qwen4_sgmv_pool_load(sv->sess, eff_lid, lpath, scale, err, sizeof(err));
#ifdef QWEN4_HAS_BATCH_SCHEDULER
            if (rc == 0 && target_slot < sv->max_slots && sv->slot_sessions[target_slot]) {
                rc = qwen4_sgmv_pin_slot(sv->slot_sessions[target_slot], eff_lid, scale);
            }
#endif
        } else {
            rc = qwen4_session_load_lora(sv->sess, lpath, eff_lid, scale, err, sizeof(err));
        }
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
        const char *aid = is_prefetch ? eff_lid : qwen4_session_active_lora_id(sv->sess);
        const char *apth = is_prefetch ? lpath : qwen4_session_active_lora_path(sv->sess);
        int64_t alloc_mb = qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL);
        q4_atomic_store_i64(&sv->allocated_mb, alloc_mb);
        Buf out = {0};
        buf_addf(&out, "{\"ok\":true,\"action\":\"%s\",\"active_lora_id\":", is_prefetch ? "prefetch" : "load");
        if (aid) buf_add_json_str(&out, aid, strlen(aid)); else buf_adds(&out, "null");
        buf_adds(&out, ",\"active_lora_path\":");
        if (apth) buf_add_json_str(&out, apth, strlen(apth)); else buf_adds(&out, "null");
        buf_addf(&out, ",\"scale\":%.4f,\"elapsed_ms\":%.3f,\"gpu_allocated_mb\":%" PRId64
                       ",\"cuda_graph_launches_total\":%" PRIu64 ",\"cuda_graph_captures_total\":%" PRIu64 "}",
                 (double)scale, elapsed, alloc_mb,
                 qwen4_cuda_graph_launches_total(sv->sess),
                 qwen4_cuda_graph_captures_total(sv->sess));
        q4_mutex_unlock(&sv->mu);
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
        free(action); free(lpath); free(lid);
        return;
    }

    if (strcmp(action, "unload") == 0) {
        char *lid = js_get_str_alloc(body, end, "lora_id");
        if (!lid) lid = js_get_str_alloc(body, end, "id");
        q4_mutex_lock(&sv->mu);
        double t0 = now_ms();
        if (lid && lid[0]) {
            (void)qwen4_sgmv_pool_unload(sv->sess, lid);
        } else {
            qwen4_session_unload_lora(sv->sess);
        }
        double elapsed = now_ms() - t0;
        int64_t alloc_mb = qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL);
        q4_atomic_store_i64(&sv->allocated_mb, alloc_mb);
        Buf out = {0};
        buf_addf(&out, "{\"ok\":true,\"action\":\"unload\",\"active_lora_id\":null,\"active_lora_path\":null,\"elapsed_ms\":%.3f,\"gpu_allocated_mb\":%" PRId64
                       ",\"cuda_graph_launches_total\":%" PRIu64 ",\"cuda_graph_captures_total\":%" PRIu64 "}",
                 elapsed, alloc_mb,
                 qwen4_cuda_graph_launches_total(sv->sess),
                 qwen4_cuda_graph_captures_total(sv->sess));
        q4_mutex_unlock(&sv->mu);
        send_json_resp(fd, 200, "OK", out.data, out.len);
        buf_free(&out);
        free(lid);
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

static int emit_chat_sse_delta_ex(int fd, const char *req_id, const char *model_id, int64_t created,
                                  const Qwen4ParseDelta *d, int *io_tool_idx, int wire_v2) {
    if (wire_v2 && d->phase_changed) {
        if (send_oa_decoder_phase(fd, d->from_phase, d->to_phase, d->phase_token_id, d->phase_seq) < 0) {
            return -1;
        }
    }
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
        if (wire_v2) {
            if (send_oa_decoder_tool_call(fd, tidx, call_id, &d->calls[i]) < 0) return -1;
        }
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

static int emit_resp_sse_delta_ex(int fd, const char *req_id, const Qwen4ParseDelta *d, int *io_tool_idx, int wire_v2) {
    if (wire_v2 && d->phase_changed) {
        if (send_oa_decoder_phase(fd, d->from_phase, d->to_phase, d->phase_token_id, d->phase_seq) < 0) {
            return -1;
        }
    }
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
        char call_id[80];
        const char *id_stem = (strncmp(req_id, "resp_", 5) == 0 || strncmp(req_id, "resp-", 5) == 0) ? (req_id + 5) : req_id;
        snprintf(call_id, sizeof(call_id), "call_%s_%d", id_stem, tidx);
        if (wire_v2) {
            if (send_oa_decoder_tool_call(fd, tidx, call_id, &d->calls[i]) < 0) return -1;
        }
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

static int q4_push_stop_delta(int fd, int stream, int is_responses, int wire_v2,
                              Qwen4StreamParser *sp, const Qwen4Tokenizer *tok, int32_t stop_tok,
                              const char *req_id, const char *model_id, int64_t created,
                              int *io_tool_idx, Buf *full_reason, Buf *full_content) {
    char perr[128] = {0};
    Qwen4ParseDelta d = {0};
    if (qwen4_stream_parser_push_token(sp, tok, stop_tok, &d, perr, sizeof(perr)) != QWEN4_OK) return 0;
    if (d.reasoning_len > 0) buf_add(full_reason, d.reasoning, d.reasoning_len);
    if (d.content_len > 0) buf_add(full_content, d.content, d.content_len);
    if (stream) {
        return is_responses ? emit_resp_sse_delta_ex(fd, req_id, &d, io_tool_idx, wire_v2)
                            : emit_chat_sse_delta_ex(fd, req_id, model_id, created, &d, io_tool_idx, wire_v2);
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

/* ---- OO-06 Deterministic `exec-vm-v1` `<exec_call>` Per-Slot Helpers (`psionic-exec-call.{h,c}`) ---- */

static PsExecScanEvent q4_exec_feed_token(const Qwen4Tokenizer *tok, PsExecSlotCtx *ec, int32_t tok_id) {
    if (!tok || !ec || !ec->policy.enable_exec_vm) return PS_EXEC_EV_NONE;
    const uint8_t *bytes = NULL;
    size_t len = 0;
    if (qwen4_tokenizer_token_bytes(tok, tok_id, &bytes, &len) != QWEN4_OK || !bytes || len == 0) {
        return PS_EXEC_EV_NONE;
    }
    return ps_exec_slot_feed(ec, (const char *)bytes, len);
}

static PsExecTrapKind q4_exec_forced_trap_for_event(PsExecScanEvent ev) {
    if (ev == PS_EXEC_EV_CALL_LIMIT_HIT) return PS_EXEC_TRAP_CALL_LIMIT;
    if (ev == PS_EXEC_EV_CALL_OVERFLOW)  return PS_EXEC_TRAP_PAYLOAD_LIMIT;
    return PS_EXEC_TRAP_OK;
}

static int q4_exec_event_triggers_vm(PsExecScanEvent ev) {
    return (ev == PS_EXEC_EV_EXEC_CALL_READY ||
            ev == PS_EXEC_EV_CALL_OVERFLOW ||
            ev == PS_EXEC_EV_CALL_LIMIT_HIT) ? 1 : 0;
}

/* Canonical BPE boundary merge for Snapshot B preservation: re-tokenizes
   (piece(last_tok) + result_xml) as one contiguous string so adjacent characters
   like `>` + `<` collapse into the exact merged BPE token (`><`) produced when
   Turn-2 re-tokenizes assistant history, keeping KV/GDN prefix hits >90%.
   Also detects when `last_tok` already consumed the leading `<` (e.g. BPE `><`),
   stripping the duplicate `<` from both KV prefill and SSE emission. */
static size_t q4_exec_tokenize_merged_inject(const Qwen4Tokenizer *tok,
                                             int32_t last_tok,
                                             const char *result_xml,
                                             size_t result_xml_len,
                                             int32_t *out_sse_ids,
                                             size_t out_sse_cap,
                                             size_t *out_n_sse,
                                             int32_t *out_ebatch,
                                             size_t out_cap) {
    if (out_n_sse) *out_n_sse = 0;
    if (!tok || !result_xml || result_xml_len == 0 || !out_sse_ids || !out_ebatch) return 0;
    const uint8_t *pbytes = NULL;
    size_t plen = 0;
    int has_piece = (qwen4_tokenizer_token_bytes(tok, last_tok, &pbytes, &plen) == QWEN4_OK &&
                     pbytes && plen > 0);
    size_t xml_off = 0;
    if (has_piece && plen >= 2u && pbytes[plen - 2u] == '>' && pbytes[plen - 1u] == '<' &&
        result_xml[0] == '<' && result_xml_len > 1u) {
        xml_off = 1u;
    }
    size_t n_sse = 0;
    if (qwen4_tokenize_segment(tok, result_xml + xml_off, result_xml_len - xml_off,
                               0, out_sse_ids, out_sse_cap, &n_sse) != QWEN4_OK || n_sse == 0) {
        return 0;
    }
    if (out_n_sse) *out_n_sse = n_sse;
    if (has_piece && out_cap > n_sse &&
        plen + (result_xml_len - xml_off) <= PS_EXEC_MAX_RESULT_XML + 64u) {
        char comb[PS_EXEC_MAX_RESULT_XML + 64u];
        memcpy(comb, pbytes, plen);
        memcpy(comb + plen, result_xml + xml_off, result_xml_len - xml_off);
        size_t n_merged = 0;
        if (qwen4_tokenize_segment(tok, comb, plen + (result_xml_len - xml_off), 0,
                                   out_ebatch, out_cap, &n_merged) == QWEN4_OK &&
            n_merged > 0) {
            return n_merged;
        }
    }
    if (out_cap < 1u + n_sse) return 0;
    out_ebatch[0] = last_tok;
    for (size_t rk = 0; rk < n_sse; rk++) out_ebatch[1u + rk] = out_sse_ids[rk];
    return 1u + n_sse;
}

static void q4_exec_append_spans_field(Buf *dst, const PsExecSpan *spans, int n_spans, int always_emit) {
    if (!dst || (!always_emit && n_spans <= 0)) return;
    char jbuf[16384];
    int jn = ps_exec_format_spans_json(spans, n_spans > 0 ? n_spans : 0, jbuf, sizeof(jbuf));
    if (jn > 0) {
        buf_adds(dst, ",\"exec_spans\":");
        buf_add(dst, jbuf, (size_t)jn);
    }
}

#ifdef QWEN4_HAS_BATCH_SCHEDULER
static void q4_exec_sync_spans_to_ring(ServerState *sv, uint64_t rtag, const PsExecSlotCtx *ec) {
    if (!sv || rtag == 0 || !ec) return;
    if (sv->req_exec_ring[rtag & 127u].tag != rtag) return;
    int n = ec->n_spans;
    if (n > PS_EXEC_MAX_CALLS_PER_TURN) n = PS_EXEC_MAX_CALLS_PER_TURN;
    sv->req_exec_ring[rtag & 127u].n_spans = n;
    if (n > 0) {
        memcpy(sv->req_exec_ring[rtag & 127u].spans, ec->spans, (size_t)n * sizeof(PsExecSpan));
    }
}
#endif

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
        sp->phase, sp->cursor, sp->content_base, sp->emitted_calls,
        sp->incomplete != 0, sp->no_tools != 0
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

/* Unified deterministic scaffolding planner (IE-11 + OO-12):
   1. Qwen4 XML <tool_call><function=...> via plan_xml_skip_tokens (#authority q4_xml_skip_plan)
   2. JSON <tool_call>\n{"name":"...","arguments":{"...": via #authority q4_json_tool_skip_plan
   3. Deterministic <exec_call name="..."></exec_call> via #authority q4_exec_xml_skip_plan */
static int q4_plan_unified_scaffold_tokens(const Qwen4StreamParser *sp,
                                           const Qwen4Tokenizer *tok,
                                           const char *tools_json,
                                           size_t tools_len,
                                           int parallel_tool_calls,
                                           int exec_vm_en,
                                           const int32_t *gen_ids,
                                           int n_gen,
                                           int32_t *out_inj,
                                           int max_inj) {
    if (!sp || !tok || !out_inj || max_inj <= 0 || sp->utf8.pending_len != 0) return 0;
    if (tools_json && tools_len > 0 && sp->phase == 3) {
        int n_xml = plan_xml_skip_tokens(sp, tok, tools_json, tools_len,
                                         parallel_tool_calls, gen_ids, n_gen,
                                         out_inj, max_inj);
        if (n_xml > 0) return n_xml;

        size_t jcap = (tools_len + sp->acc_len) / 2u + 256u;
        coax_t_JvNode *jnodes = (coax_t_JvNode *)malloc(jcap * sizeof(coax_t_JvNode));
        if (jnodes) {
            coax_string c_acc = { sp->acc ? sp->acc : "", (int64_t)sp->acc_len };
            coax_string c_tools = { tools_json, (int64_t)tools_len };
            coax_v_t_JvNode vjn = { jnodes, (int64_t)jcap };
            uint8_t plan_buf[512];
            coax_v_u8 vout = { plan_buf, (int64_t)sizeof(plan_buf) };
            int64_t jlen = q4_json_tool_skip_plan(c_acc, c_tools, vjn, vout);
            free(jnodes);
            if (jlen > 0 && (size_t)jlen <= sizeof(plan_buf)) {
                size_t n_sub = 0;
                int32_t *sub = NULL;
                if (qwen4_tokenize_segment_alloc(tok, (const char *)plan_buf, (size_t)jlen, 0, &sub, &n_sub) == QWEN4_OK &&
                    sub && n_sub > 0 && (int)n_sub <= max_inj) {
                    memcpy(out_inj, sub, n_sub * sizeof(int32_t));
                    free(sub);
                    return (int)n_sub;
                }
                free(sub);
            }
        }
    }
    if (exec_vm_en && sp->acc && sp->acc_len > 0) {
        coax_string c_acc = { sp->acc, (int64_t)sp->acc_len };
        uint8_t plan_buf[128];
        coax_v_u8 vout = { plan_buf, (int64_t)sizeof(plan_buf) };
        int64_t elen = q4_exec_xml_skip_plan(c_acc, vout);
        if (elen > 0 && (size_t)elen <= sizeof(plan_buf)) {
            size_t n_sub = 0;
            int32_t *sub = NULL;
            if (qwen4_tokenize_segment_alloc(tok, (const char *)plan_buf, (size_t)elen, 0, &sub, &n_sub) == QWEN4_OK &&
                sub && n_sub > 0 && (int)n_sub <= max_inj) {
                memcpy(out_inj, sub, n_sub * sizeof(int32_t));
                free(sub);
                return (int)n_sub;
            }
            free(sub);
        }
    }
    return 0;
}

/* Optional per-request `speculation_corpus_hints` (JSON string or array of strings):
   tokenizes into the zero-VRAM workspace AST/N-gram buffer under sv->mu and rebuilds
   the #authority 3-tier rolling-hash table in < 1 ms (zero GPU VRAM). */
static void q4_ingest_spec_corpus_hints_locked(ServerState *sv, const char *body, const char *end) {
    if (!sv || !sv->sess || !body || !end || sv->zdr_mode) return;
    const char *h0 = NULL, *h1 = NULL;
    if (!js_obj_get(body, end, "speculation_corpus_hints", &h0, &h1) || !h0 || h1 <= h0) return;
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sv->sess);
    if (!tok) return;
    const char *p = js_skip_ws(h0, h1);
    int ingested = 0;
    int budget_toks = 16384;
    if (p < h1 && *p == '"') {
        const char *s_end = js_skip_string(p, h1);
        size_t slen = 0;
        char *sval = (s_end > p + 1) ? js_unescape_string(p, s_end, &slen) : NULL;
        if (sval && slen > 0) {
            int32_t *ids = NULL;
            size_t n_ids = 0;
            if (qwen4_tokenize_segment_alloc(tok, sval, slen, 0, &ids, &n_ids) == QWEN4_OK && ids && n_ids > 0) {
                int take = ((int)n_ids > budget_toks) ? budget_toks : (int)n_ids;
                qwen4_ws_drafter_ingest_workspace_tokens(&sv->ws_drafter, ids, take);
                ingested = 1;
            }
            free(ids);
        }
        free(sval);
    } else if (p < h1 && *p == '[') {
        p++;
        while (p < h1 && budget_toks > 0) {
            p = js_skip_ws(p, h1);
            if (p >= h1 || *p == ']') break;
            if (*p == ',') { p++; continue; }
            const char *v_end = js_skip_value(p, h1);
            if (!v_end || v_end <= p) break;
            if (*p == '"') {
                size_t slen = 0;
                char *sval = js_unescape_string(p, v_end, &slen);
                if (sval && slen > 0) {
                    int32_t *ids = NULL;
                    size_t n_ids = 0;
                    if (qwen4_tokenize_segment_alloc(tok, sval, slen, 0, &ids, &n_ids) == QWEN4_OK && ids && n_ids > 0) {
                        int take = ((int)n_ids > budget_toks) ? budget_toks : (int)n_ids;
                        qwen4_ws_drafter_ingest_workspace_tokens(&sv->ws_drafter, ids, take);
                        budget_toks -= take;
                        ingested = 1;
                    }
                    free(ids);
                }
                free(sval);
            } else if (*p == '{') {
                char *txt = js_get_str_alloc(p, v_end, "content");
                if (!txt) txt = js_get_str_alloc(p, v_end, "text");
                if (txt && txt[0]) {
                    int32_t *ids = NULL;
                    size_t n_ids = 0;
                    if (qwen4_tokenize_segment_alloc(tok, txt, strlen(txt), 0, &ids, &n_ids) == QWEN4_OK && ids && n_ids > 0) {
                        int take = ((int)n_ids > budget_toks) ? budget_toks : (int)n_ids;
                        qwen4_ws_drafter_ingest_workspace_tokens(&sv->ws_drafter, ids, take);
                        budget_toks -= take;
                        ingested = 1;
                    }
                    free(ids);
                }
                free(txt);
            }
            p = v_end;
        }
    }
    if (ingested) {
        q4_ng_auth_rebuild_locked(sv);
    }
}

typedef struct {
    const Qwen4Tokenizer *tok;
    PsExecSlotCtx *const *exec_ctxs;
    int                   n_slots;
} Q4ExecCloseCbCtx;

/* Non-mutating lookahead check for lossless </exec_call> truncation inside speculative verify.
   Returns first index i in [0, accepted_count) that closes </exec_call>, or -1 if none. */
PSIONIC_SEC_UNUSED static int q4_exec_spec_close_check(void *vctx, int slot_idx,
                                    const int32_t *accepted_toks, int accepted_count,
                                    int32_t bonus_tok) {
    (void)bonus_tok;
    const Q4ExecCloseCbCtx *c = (const Q4ExecCloseCbCtx *)vctx;
    if (!c || !c->tok || !c->exec_ctxs || slot_idx < 0 || slot_idx >= c->n_slots) return -1;
    const PsExecSlotCtx *ec = c->exec_ctxs[slot_idx];
    if (!ec || !ec->policy.enable_exec_vm || !accepted_toks || accepted_count <= 0) return -1;
    PsExecSlotCtx *snap = (PsExecSlotCtx *)malloc(sizeof(*snap));
    if (!snap) return -1;
    snap->policy      = ec->policy;
    snap->scanner     = ec->scanner;
    snap->slot_status = ec->slot_status;
    snap->slot_id     = ec->slot_id;
    snap->req_id      = ec->req_id;
    snap->job_gen     = ec->job_gen;
    snap->call_len    = ec->call_len;
    if (ec->call_len > 0 && ec->call_len <= PS_EXEC_HARD_CALL_BYTES) {
        memcpy(snap->call_buf, ec->call_buf, ec->call_len);
    }
    snap->call_buf[snap->call_len < PS_EXEC_HARD_CALL_BYTES ? snap->call_len : PS_EXEC_HARD_CALL_BYTES] = '\0';
    int found = -1;
    for (int i = 0; i < accepted_count; i++) {
        PsExecScanEvent ev = q4_exec_feed_token(c->tok, snap, accepted_toks[i]);
        if (q4_exec_event_triggers_vm(ev)) {
            found = i;
            break;
        }
    }
    free(snap);
    return found;
}

#ifdef QWEN4_HAS_BATCH_SCHEDULER
static void q4_slot_free_parser_and_tools(ServerState *sv, int sl) {
    if (!sv || sl < 0 || sl >= PS_BATCH_MAX_SLOTS) return;
    if (sv->slot_parser_active[sl]) {
        qwen4_stream_parser_free(&sv->slot_parsers[sl]);
        sv->slot_parser_active[sl] = 0;
    }
    free(sv->slot_tools_json[sl]);
    sv->slot_tools_json[sl] = NULL;
    sv->slot_tools_len[sl] = 0;
    sv->slot_xml_skip[sl] = 0;
    sv->slot_parallel_tc[sl] = 0;
}
#endif

static void record_parsed_delta(const Qwen4ParseDelta *d, int phase, uint64_t seq, const char *resp_id_opt, int base_tool_idx,
                                int *io_reasoning_toks, Buf *full_reason, Buf *full_content, Buf *full_tools) {
    if (d->reasoning_len > 0 || phase == 1) (*io_reasoning_toks)++;
    if (d->reasoning_len > 0) buf_add(full_reason, d->reasoning, d->reasoning_len);
    if (d->content_len > 0) buf_add(full_content, d->content, d->content_len);
    for (size_t ci = 0; ci < d->n_calls; ci++) {
        int idx_now = base_tool_idx + (int)ci;
        if (full_tools->len > 0) buf_adds(full_tools, ",");
        char cid[80];
        if (resp_id_opt && (strncmp(resp_id_opt, "resp_", 5) == 0 || strncmp(resp_id_opt, "resp-", 5) == 0)) {
            snprintf(cid, sizeof(cid), "call_%s_%d", resp_id_opt + 5, idx_now);
        } else {
            snprintf(cid, sizeof(cid), "call_%" PRIu64 "_%d", seq, idx_now);
        }
        buf_adds(full_tools, "{\"id\":");
        buf_add_json_str(full_tools, cid, strlen(cid));
        buf_adds(full_tools, ",\"type\":\"function\",\"function\":{\"name\":");
        buf_add_json_str(full_tools, d->calls[ci].name, strlen(d->calls[ci].name));
        buf_adds(full_tools, ",\"arguments\":");
        buf_add_json_str(full_tools, d->calls[ci].arguments_json, strlen(d->calls[ci].arguments_json));
        buf_adds(full_tools, "}}");
    }
}

static void q4_commit_stored_response(ServerState *sv,
                                      const Qwen4Tokenizer *tok,
                                      const char *req_id,
                                      uint64_t salt_id,
                                      const Q4ExpandedResponsesReq *resp_ex,
                                      const Buf *tools_buf,
                                      const PreparedPrompt *pp,
                                      int has_images,
                                      int preserve_thinking,
                                      const Buf *full_reason,
                                      const Buf *full_content,
                                      int has_nonws_content,
                                      const Buf *full_tools,
                                      int tool_idx,
                                      int max_tok,
                                      Buf *out_items_json) {
    Buf asst_stub = {0};
    q4_resp_format_output_items(req_id, full_reason, full_content, has_nonws_content,
                                full_tools, tool_idx, max_tok, out_items_json, &asst_stub);
    if (!sv || sv->zdr_mode || !resp_ex || !resp_ex->will_store) {
        buf_free(&asst_stub);
        return;
    }

    int32_t *pfx = NULL;
    int n_pfx = 0;
    if (tok && pp && pp->ids && pp->n_ids > 0 && max_tok > 0 && !has_images) {
        if (q4_resp_build_stored_prefix_tokens(tok, pp->ids, pp->n_ids, pp->effort_code,
                                               full_reason, full_content, has_nonws_content,
                                               full_tools, tool_idx, &pfx, &n_pfx) != 0) {
            free(pfx);
            pfx = NULL;
            n_pfx = 0;
        }
    }

    const char *in_src = (resp_ex->expanded_input_json.data && resp_ex->expanded_input_json.len > 0)
                             ? resp_ex->expanded_input_json.data
                             : "[]";
    size_t in_len = (resp_ex->expanded_input_json.data && resp_ex->expanded_input_json.len > 0)
                        ? resp_ex->expanded_input_json.len
                        : 2u;
    const char *out_src = (out_items_json && out_items_json->data && out_items_json->len > 0 && max_tok > 0)
                              ? out_items_json->data
                              : "[]";
    size_t out_len = (out_items_json && out_items_json->data && out_items_json->len > 0 && max_tok > 0)
                         ? out_items_json->len
                         : 2u;

    (void)q4_resp_store_put(&sv->resp_store, req_id, salt_id, wall_epoch_ms(), resp_ex->chain_depth,
                            resp_ex->effective_instructions, resp_ex->effective_instructions_len,
                            (tools_buf && tools_buf->data) ? tools_buf->data : NULL,
                            (tools_buf && tools_buf->data) ? tools_buf->len : 0u,
                            in_src, in_len,
                            out_src, out_len,
                            asst_stub.data, asst_stub.len,
                            pfx, n_pfx,
                            pp ? pp->effort_code : 0,
                            preserve_thinking ? 1 : 0,
                            has_images ? 1 : 0);
    if (pfx) {
        psionic_secure_zero(pfx, (size_t)(n_pfx > 0 ? n_pfx : 1) * sizeof(int32_t));
        free(pfx);
    }
    buf_free(&asst_stub);
}

#ifdef QWEN4_HAS_BATCH_SCHEDULER
static Q4AtomicI64 g_q4_batch_req_seq = 100000;

static int32_t q4_batch_sample_filtered(PsBatchScheduler *sched, int64_t req_id,
                                        Qwen4Session *sl, int suppress_tool_call) {
    int32_t gpu_tok = -1;
    if (ps_batch_is_pure_greedy(sched, req_id) && qwen4_peek_argmax(sl, &gpu_tok)) {
        if (!suppress_tool_call || gpu_tok != QWEN4_TOK_TOOL_CALL_OPEN) return gpu_tok;
    } else {
        float s_temp = 0.0f, s_topp = 1.0f, s_minp = 0.0f, s_rep = 1.0f, s_pres = 0.0f;
        int s_topk = 0;
        uint64_t s_rng = 0;
        if (ps_batch_get_sample_cfg(sched, req_id,
                                    &s_temp, &s_topp, &s_topk, &s_minp, &s_rep, &s_pres, &s_rng) &&
            s_temp > 0.0f && s_minp <= 0.0f && (s_rep == 1.0f || s_rep <= 0.0f) &&
            s_pres == 0.0f && s_topk <= 64) {
            Qwen4SampleParams sp;
            memset(&sp, 0, sizeof(sp));
            sp.temperature = s_temp;
            sp.top_p = s_topp;
            sp.top_k = (s_topk > 0) ? s_topk : 64;
            int32_t st = qwen4_sample(sl, &sp, &s_rng);
            if (st >= 0 && (!suppress_tool_call || st != QWEN4_TOK_TOOL_CALL_OPEN)) {
                ps_batch_set_rng(sched, req_id, s_rng);
                return st;
            }
        }
    }
    const float *lg = qwen4_logits(sl);
    int vsz = qwen4_session_vocab_size(sl);
    if (!lg || vsz <= 0) return QWEN4_TOK_IM_END;
    int32_t tok_id = ps_batch_sample_logits(sched, req_id, lg, vsz);
    if (!suppress_tool_call || tok_id != QWEN4_TOK_TOOL_CALL_OPEN) return tok_id;
    int32_t best_id = QWEN4_TOK_IM_END;
    float best_val = -1e30f;
    for (int i = 0; i < vsz; i++) {
        if (i == QWEN4_TOK_TOOL_CALL_OPEN) continue;
        if (lg[i] > best_val) { best_val = lg[i]; best_id = (int32_t)i; }
    }
    return best_id;
}

static void q4_batch_sample_filtered_multi(PsBatchScheduler *sched, PsBatchWorkItem **items,
                                           Qwen4Session **sessions, int n_dec, int32_t *out_toks) {
    if (n_dec <= 0) return;
    if (n_dec < PS_MULTI_SAMPLER_PAR_MIN_SLOTS) {
        for (int j = 0; j < n_dec; j++) {
            uintptr_t uflags = (uintptr_t)items[j]->user_ctx;
            int suppress_tc = (uflags & 2u) ? 1 : 0;
            out_toks[j] = q4_batch_sample_filtered(sched, items[j]->req_id, sessions[j], suppress_tc);
        }
        return;
    }

    PsBatchSlotSampleIn cpu_ins[PS_BATCH_MAX_SLOTS];
    int cpu_map[PS_BATCH_MAX_SLOTS];
    int32_t cpu_toks[PS_BATCH_MAX_SLOTS];
    int n_cpu = 0;

    for (int j = 0; j < n_dec; j++) {
        uintptr_t uflags = (uintptr_t)items[j]->user_ctx;
        int suppress_tc = (uflags & 2u) ? 1 : 0;
        int64_t req_id = items[j]->req_id;
        Qwen4Session *sl = sessions[j];
        int32_t gpu_tok = -1;
        bool handled = false;
        if (ps_batch_is_pure_greedy(sched, req_id) && qwen4_peek_argmax(sl, &gpu_tok)) {
            if (!suppress_tc || gpu_tok != QWEN4_TOK_TOOL_CALL_OPEN) {
                out_toks[j] = gpu_tok;
                handled = true;
            }
        } else {
            float s_temp = 0.0f, s_topp = 1.0f, s_minp = 0.0f, s_rep = 1.0f, s_pres = 0.0f;
            int s_topk = 0;
            uint64_t s_rng = 0;
            if (ps_batch_get_sample_cfg(sched, req_id,
                                        &s_temp, &s_topp, &s_topk, &s_minp, &s_rep, &s_pres, &s_rng) &&
                s_temp > 0.0f && s_minp <= 0.0f && (s_rep == 1.0f || s_rep <= 0.0f) &&
                s_pres == 0.0f && s_topk <= 64) {
                Qwen4SampleParams sp;
                memset(&sp, 0, sizeof(sp));
                sp.temperature = s_temp;
                sp.top_p = s_topp;
                sp.top_k = (s_topk > 0) ? s_topk : 64;
                int32_t st = qwen4_sample(sl, &sp, &s_rng);
                if (st >= 0 && (!suppress_tc || st != QWEN4_TOK_TOOL_CALL_OPEN)) {
                    ps_batch_set_rng(sched, req_id, s_rng);
                    out_toks[j] = st;
                    handled = true;
                }
            }
        }
        if (!handled) {
            const float *lg = qwen4_logits(sl);
            int vsz = qwen4_session_vocab_size(sl);
            if (!lg || vsz <= 0) {
                out_toks[j] = QWEN4_TOK_IM_END;
            } else {
                memset(&cpu_ins[n_cpu], 0, sizeof(cpu_ins[n_cpu]));
                cpu_ins[n_cpu].req_id = req_id;
                cpu_ins[n_cpu].logits = lg;
                cpu_ins[n_cpu].vocab_size = vsz;
                cpu_ins[n_cpu].banned_token = suppress_tc ? QWEN4_TOK_TOOL_CALL_OPEN : -1;
                cpu_map[n_cpu] = j;
                n_cpu++;
            }
        }
    }

    if (n_cpu > 0) {
        (void)ps_batch_sample_logits_multi(sched, cpu_ins, cpu_toks, n_cpu);
        for (int c = 0; c < n_cpu; c++) {
            out_toks[cpu_map[c]] = cpu_toks[c];
        }
    }
}

static void q4_slot_ensure_tokens(ServerState *sv, int sl, const int32_t *prompt_ptr, int prompt_len, int max_tok) {
    if (!sv || sl < 0 || sl >= PS_BATCH_MAX_SLOTS || !prompt_ptr || prompt_len <= 0) return;
    int need = prompt_len + (max_tok > 0 ? max_tok : 0) + 16;
    if (sv->slot_tokens_cap[sl] < need) {
        int32_t *nb = (int32_t *)realloc(sv->slot_tokens[sl], (size_t)need * sizeof(int32_t));
        if (!nb) return;
        sv->slot_tokens[sl] = nb;
        sv->slot_tokens_cap[sl] = need;
    }
    memcpy(sv->slot_tokens[sl], prompt_ptr, (size_t)prompt_len * sizeof(int32_t));
    sv->slot_tokens_len[sl] = prompt_len;
}

static void q4_slot_append_token(ServerState *sv, int sl, int32_t tok_id) {
    if (!sv || sl < 0 || sl >= PS_BATCH_MAX_SLOTS || !sv->slot_tokens[sl]) return;
    if (sv->slot_tokens_len[sl] >= sv->slot_tokens_cap[sl]) {
        int ncap = sv->slot_tokens_cap[sl] > 0 ? sv->slot_tokens_cap[sl] * 2 : 512;
        if (ncap <= sv->slot_tokens_len[sl]) ncap = sv->slot_tokens_len[sl] + 256;
        int32_t *nb = (int32_t *)realloc(sv->slot_tokens[sl], (size_t)ncap * sizeof(int32_t));
        if (!nb) return;
        sv->slot_tokens[sl] = nb;
        sv->slot_tokens_cap[sl] = ncap;
    }
    sv->slot_tokens[sl][sv->slot_tokens_len[sl]++] = tok_id;
}

static void q4_prefix_save_slot_ex(ServerState *sv, Qwen4Session *ss, uint64_t salt_id,
                                   int64_t ttl_ms, const int32_t *tokens, int n_tokens,
                                   int is_fork, int is_endpoint) {
    if (!sv || !ss || !tokens || n_tokens <= 0) return;
    int64_t now_ms = wall_epoch_ms();
    /* Set policy on both slot session and cache owner so qwen4_session_fork_state preserves salt_id. */
    qwen4_session_set_cache_policy(ss, salt_id, now_ms, ttl_ms, sv->zdr_mode);
    qwen4_session_set_cache_policy(sv->sess, salt_id, now_ms, ttl_ms, sv->zdr_mode);
    qwen4_session_set_hybrid_ckpt_level(sv->sess, sv->hybrid_ckpt_level);
    qwen4_session_set_next_save_kind(sv->sess, is_fork, is_endpoint);
    qwen4_prefix_save_from(sv->sess, ss, tokens, n_tokens);
}

static void q4_prefix_save_slot(ServerState *sv, Qwen4Session *ss, uint64_t salt_id,
                                int64_t ttl_ms, const int32_t *tokens, int n_tokens) {
    q4_prefix_save_slot_ex(sv, ss, salt_id, ttl_ms, tokens, n_tokens, 0, 1);
}

static void q4_reclaim_aborted_slot(ServerState *sv, int sl, int64_t ttl_ms) {
    if (!sv || sl < 0 || sl >= sv->max_slots || !sv->slot_sessions[sl]) return;
    Qwen4Session *ss = sv->slot_sessions[sl];
    int stepped_pos = qwen4_session_pos(ss);
    if (sv->slot_req_ids[sl] != 0 && sv->slot_cache_prompt[sl] && stepped_pos >= 64 &&
        sv->prefix_slots > 0 && sv->slot_tokens[sl] && sv->slot_tokens_len[sl] >= stepped_pos) {
        q4_prefix_save_slot_ex(sv, ss, sv->slot_salt_ids[sl], ttl_ms, sv->slot_tokens[sl], stepped_pos, 0, 0);
    }
    if (sv->slot_exec_ctx[sl]) {
        ps_exec_pool_drain_slot(sv->exec_pool, sv->slot_exec_ctx[sl]);
        ps_exec_slot_reset(sv->slot_exec_ctx[sl]);
    }
    sv->slot_exec_emitted[sl] = 0;
    q4_slot_free_parser_and_tools(sv, sl);
    q4_reset_slot_session(sv, ss);
    if (sv->zdr_mode && sv->slot_tokens[sl] && sv->slot_tokens_len[sl] > 0) {
        psionic_secure_zero(sv->slot_tokens[sl], (size_t)sv->slot_tokens_len[sl] * sizeof(int32_t));
    }
    sv->slot_req_ids[sl] = 0;
    sv->slot_tokens_len[sl] = 0;
    sv->slot_salt_ids[sl] = 0;
    sv->slot_cache_prompt[sl] = 0;
}

typedef struct {
    PsBatchScheduler     *sched;
    int64_t               req_id;
    PsionicAbortRegistry *abort_reg;
    uint64_t              abort_epoch;
    int                   aborted;
} BatchSlotPrefillCtx;

static int on_batch_slot_prefill_progress(void *vctx, int done_tokens, int total_tokens, double elapsed_ms) {
    (void)done_tokens;
    (void)total_tokens;
    (void)elapsed_ms;
    BatchSlotPrefillCtx *ctx = (BatchSlotPrefillCtx *)vctx;
    if (!ctx) return 0;
    if (ctx->aborted ||
        (ctx->abort_reg && psionic_atomic_load_u64(&ctx->abort_reg->abort_all_epoch) != ctx->abort_epoch) ||
        ps_batch_is_aborted(ctx->sched, ctx->req_id)) {
        ctx->aborted = 1;
        return 1;
    }
    return 0;
}

static void q4_flush_pf_emits(ServerState *sv, const Qwen4Tokenizer *batch_tok,
                              PsBatchWorkItem **pf_emit_items, Qwen4Session **pf_emit_sess,
                              const int32_t *pf_emit_toks, int *inout_n_pf_emit) {
    int count = *inout_n_pf_emit;
    *inout_n_pf_emit = 0;
    for (int j = 0; j < count; j++) {
        PsBatchWorkItem *it = pf_emit_items[j];
        Qwen4Session *ss = pf_emit_sess[j];
        uintptr_t uflags = (uintptr_t)it->user_ctx;
        uint64_t rtag = (uint64_t)(uflags >> 4);
        sv->slot_exec_emitted[it->slot]++;
        if (sv->slot_parser_active[it->slot]) {
            Qwen4ParseDelta pd = {0};
            char perr_pf[128] = {0};
            qwen4_stream_parser_push_token(&sv->slot_parsers[it->slot], batch_tok, pf_emit_toks[j], &pd, perr_pf, sizeof(perr_pf));
        }
        PsExecSlotCtx *ec = sv->slot_exec_ctx[it->slot];
        PsExecScanEvent ev_ec = (ec && ec->policy.enable_exec_vm)
                                    ? q4_exec_feed_token(batch_tok, ec, pf_emit_toks[j])
                                    : PS_EXEC_EV_NONE;
        bool finished = false;
        (void)ps_batch_publish_token(sv->batch_sched, it->req_id, pf_emit_toks[j], false, &finished);
        if (!finished && ec && ec->policy.enable_exec_vm && q4_exec_event_triggers_vm(ev_ec)) {
            (void)ps_exec_pool_submit(sv->exec_pool, ec, pf_emit_toks[j], sv->slot_exec_emitted[it->slot],
                                      q4_exec_forced_trap_for_event(ev_ec));
        }
        if (finished) {
            if (ec) {
                q4_exec_sync_spans_to_ring(sv, rtag, ec);
                ps_exec_pool_drain_slot(sv->exec_pool, ec);
                ps_exec_slot_reset(ec);
            }
            q4_slot_free_parser_and_tools(sv, it->slot);
            q4_reset_slot_session(sv, ss);
            sv->slot_req_ids[it->slot] = 0;
            sv->slot_tokens_len[it->slot] = 0;
            sv->slot_exec_emitted[it->slot] = 0;
        }
    }
}

static void q4_batch_worker_step(ServerState *sv) {
    q4_mutex_lock(&sv->mu);
    q4_atomic_store_int(&sv->sv_mu_held, 1);
    q4_atomic_store_int(&sv->engine_busy, 1);
    q4_corpus_poll_commit_locked(sv);
    ps_batch_ensure_default_qos(sv->batch_sched, 512, 64);
    int64_t ttl_ms = (sv->cache_ttl_sec > 0) ? ((int64_t)sv->cache_ttl_sec * 1000LL) : 0LL;

    {
        PsBatchUnfilledItem uf[PS_BATCH_MAX_POOL];
        int n_uf = ps_batch_list_unfilled_queued(sv->batch_sched, uf, PS_BATCH_MAX_POOL);
        for (int u = 0; u < n_uf; u++) {
            uintptr_t uflags = (uintptr_t)uf[u].user_ctx;
            if (!(uflags & 1u) || uf[u].prompt_len <= 64 || !uf[u].prompt_ptr) continue;
            qwen4_session_set_cache_policy(sv->sess, uf[u].salt_id, wall_epoch_ms(), ttl_ms, sv->zdr_mode);
            int matched = qwen4_prefix_query_match(sv->sess, uf[u].prompt_ptr, uf[u].prompt_len - 1);
            if (matched >= 64 && matched < uf[u].prompt_len) {
                (void)ps_batch_advance_prefix(sv->batch_sched, uf[u].req_id, matched);
            }
        }
    }

    PsBatchForkPlan fplan;
    while (ps_batch_plan_prefix_fork(sv->batch_sched, &fplan) && fplan.valid) {
        qwen4_session_set_cache_policy(sv->sess, fplan.salt_id, wall_epoch_ms(), ttl_ms, sv->zdr_mode);
        int base = qwen4_prefix_restore(sv->sess, fplan.shared_tokens, fplan.shared_len);
        int frc = (base < fplan.shared_len)
            ? qwen4_prefill(sv->sess, fplan.shared_tokens + base, fplan.shared_len - base, 0) : 0;
        if (frc != 0) break;
        qwen4_prefix_save(sv->sess, fplan.shared_tokens, fplan.shared_len);
        (void)ps_batch_advance_prefix(sv->batch_sched, fplan.lead_req_id, fplan.shared_len);
        for (int fi = 0; fi < fplan.n_followers; fi++) {
            (void)ps_batch_advance_prefix(sv->batch_sched, fplan.follower_req_ids[fi], fplan.shared_len);
        }
        q4_atomic_add_i64(&sv->prefix_fork_count, 1);
        q4_atomic_add_i64(&sv->prefix_fork_saved_toks, (int64_t)fplan.n_followers * (int64_t)fplan.shared_len);
    }

    PsBatchStepPlan plan;
    int n_items = ps_batch_step(sv->batch_sched, &plan);
    if (plan.prefill_chunk_limit > 0) {
        q4_atomic_store_int(&sv->last_prefill_chunk_toks, plan.prefill_chunk_limit);
    }
    for (int a = 0; a < plan.n_aborted_slots; a++) {
        q4_reclaim_aborted_slot(sv, plan.aborted_slots[a], ttl_ms);
    }
    if (n_items <= 0) {
        q4_refresh_pool_snaps_locked(sv);
        int act = 0, qd = 0;
        ps_batch_stats(sv->batch_sched, &act, &qd, NULL);
        if (act == 0 && qd == 0) q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        return;
    }

    int64_t dec_elapsed_ns = 0;
    int64_t pf_elapsed_ns = 0;
    int pf_tokens_ran = 0;
    int had_exec_wait = 0;
    const Qwen4Tokenizer *batch_tok = qwen4_session_tokenizer(sv->sess);

    PsBatchWorkItem *dec_items[PS_BATCH_MAX_SLOTS];
    Qwen4Session *dec_sess[PS_BATCH_MAX_SLOTS];
    int32_t dec_toks[PS_BATCH_MAX_SLOTS];
    int n_dec = 0;
    for (int k = 0; k < n_items; k++) {
        PsBatchWorkItem *it = &plan.items[k];
        if (!it->is_decode) continue;
        int sl = it->slot;
        if (sl < 0 || sl >= sv->max_slots || !sv->slot_sessions[sl] || sv->slot_req_ids[sl] != it->req_id) {
            ps_batch_fail_request(sv->batch_sched, it->req_id);
            continue;
        }
        if (ps_batch_is_aborted(sv->batch_sched, it->req_id)) {
            (void)ps_batch_abort_request(sv->batch_sched, it->req_id);
            q4_reclaim_aborted_slot(sv, sl, ttl_ms);
            continue;
        }
        PsExecSlotCtx *ec = sv->slot_exec_ctx[sl];
        if (ec && ec->policy.enable_exec_vm) {
            PsExecSlotStatus est = ps_exec_slot_poll(sv->exec_pool, ec);
            if (est == PS_EXEC_SLOT_WAIT) {
                /* Pause ONLY this slot while background exec-vm-v1 worker runs; sibling slots suffer 0.0 ms stall! */
                had_exec_wait = 1;
                continue;
            }
            if (est == PS_EXEC_SLOT_RESULT_READY) {
                Qwen4Session *ss = sv->slot_sessions[sl];
                uintptr_t uflags = (uintptr_t)it->user_ctx;
                int suppress_tc = (uflags & 2u) ? 1 : 0;
                uint64_t rtag = (uint64_t)(uflags >> 4);
                int32_t ret_ids[512];
                int32_t ebatch[513];
                size_t n_ret_ids = 0;
                size_t n_ebatch = q4_exec_tokenize_merged_inject(
                    batch_tok, ec->pending_last_tok,
                    ec->last_result.result_xml, ec->last_result.result_xml_len,
                    ret_ids, 512, &n_ret_ids, ebatch, 513);
                int sess_max = qwen4_session_max_ctx(ss);
                if (n_ret_ids > 0 && n_ebatch > 0 &&
                    qwen4_session_pos(ss) + (int)n_ebatch + 2 <= sess_max) {
                    int64_t t_inj0 = ps_batch_now_ns();
                    int prc = qwen4_prefill(ss, ebatch, (int)n_ebatch, 1);
                    pf_elapsed_ns += (ps_batch_now_ns() - t_inj0);
                    if (prc != 0) {
                        q4_exec_sync_spans_to_ring(sv, rtag, ec);
                        ps_exec_slot_reset(ec);
                        q4_reset_slot_session(sv, ss);
                        sv->slot_req_ids[sl] = 0;
                        sv->slot_tokens_len[sl] = 0;
                        ps_batch_fail_request(sv->batch_sched, it->req_id);
                        continue;
                    }
                    pf_tokens_ran += (int)n_ebatch;
                    if (sv->slot_tokens_len[sl] > 0 &&
                        sv->slot_tokens[sl][sv->slot_tokens_len[sl] - 1] == ec->pending_last_tok) {
                        sv->slot_tokens_len[sl]--;
                    }
                    for (size_t ek = 0; ek < n_ebatch; ek++) {
                        q4_slot_append_token(sv, sl, ebatch[ek]);
                    }
                    int sp_start = ec->pending_start_tok;
                    int sp_end = sp_start + (int)n_ret_ids;
                    (void)ps_exec_slot_finish_inject(ec, sp_start, sp_end);
                    q4_exec_sync_spans_to_ring(sv, rtag, ec);
                    bool finished = false;
                    for (size_t rk = 0; rk < n_ret_ids && !finished; rk++) {
                        sv->slot_exec_emitted[sl]++;
                        (void)ps_batch_publish_token(sv->batch_sched, it->req_id, ret_ids[rk], true, &finished);
                    }
                    if (!finished) {
                        int32_t next_tok = q4_batch_sample_filtered(sv->batch_sched, it->req_id, ss, suppress_tc);
                        q4_slot_append_token(sv, sl, next_tok);
                        sv->slot_exec_emitted[sl]++;
                        PsExecScanEvent ev2 = q4_exec_feed_token(batch_tok, ec, next_tok);
                        (void)ps_batch_publish_token(sv->batch_sched, it->req_id, next_tok, false, &finished);
                        if (!finished && q4_exec_event_triggers_vm(ev2)) {
                            (void)ps_exec_pool_submit(sv->exec_pool, ec, next_tok, sv->slot_exec_emitted[sl],
                                                      q4_exec_forced_trap_for_event(ev2));
                        }
                    }
                    if (finished) {
                        q4_exec_sync_spans_to_ring(sv, rtag, ec);
                        if (sv->slot_cache_prompt[sl] && sv->prefix_slots > 0 &&
                            sv->slot_tokens[sl] && qwen4_session_pos(ss) >= 64) {
                            int spos = qwen4_session_pos(ss);
                            if (spos <= sv->slot_tokens_len[sl]) {
                                q4_prefix_save_slot(sv, ss, sv->slot_salt_ids[sl], ttl_ms, sv->slot_tokens[sl], spos);
                            }
                        }
                        ps_exec_slot_reset(ec);
                        q4_reset_slot_session(sv, ss);
                        sv->slot_req_ids[sl] = 0;
                        sv->slot_tokens_len[sl] = 0;
                    }
                    continue;
                } else {
                    (void)ps_exec_slot_finish_inject(ec, ec->pending_start_tok, ec->pending_start_tok + 1);
                    q4_exec_sync_spans_to_ring(sv, rtag, ec);
                }
            }
        }
        dec_items[n_dec] = it;
        dec_sess[n_dec] = sv->slot_sessions[sl];
        dec_toks[n_dec] = it->pending_tok;
        n_dec++;
    }

    if (n_dec > 0) {
        /* Wave R4-L1: #authority batch-adaptive GPU speculation controller (IE-10 / IE-11).
           Priority: tool/exec scaffold -> N-gram/AST -> DFlash2 (C=1) -> multi-slot MTP (C=1..4) -> K=0 dense. */
        int ran_spec = 0;
        int can_spec_batch = (sv->drafter_mode != 4 && sv->default_draft_k > 0 && n_dec >= 1 && n_dec <= 4);
        Qwen4SampleParams sp_arr[4];
        uint64_t rng_arr[4];
        int32_t ext_drafts[4][8];
        int ext_lens[4];
        int ext_is_scaf[4];
        PsExecSlotCtx *exec_ptrs[4];
        double max_temp = 0.0;
        int any_dflash = 0;
        int all_mtp = 1;
        int min_scaf_k = 8;
        int min_ng_k = 8;
        int all_ng_unique = 1;
        int any_scaf = 0;
        int any_ng = 0;

        if (can_spec_batch) {
            for (int j = 0; j < n_dec; j++) {
                PsBatchWorkItem *it = dec_items[j];
                int sl = it->slot;
                uintptr_t uflags = (uintptr_t)it->user_ctx;
                int suppress_tc = (uflags & 2u) ? 1 : 0;
                float s_temp = 0.0f, s_topp = 1.0f, s_minp = 0.0f, s_rep = 1.0f, s_pres = 0.0f;
                int s_topk = 0;
                uint64_t s_rng = 0;
                if (suppress_tc ||
                    !ps_batch_get_sample_cfg(sv->batch_sched, it->req_id,
                                             &s_temp, &s_topp, &s_topk, &s_minp, &s_rep, &s_pres, &s_rng) ||
                    s_minp > 0.0f || (s_rep != 1.0f && s_rep > 0.0f) || s_pres != 0.0f) {
                    can_spec_batch = 0;
                    break;
                }
                memset(&sp_arr[j], 0, sizeof(sp_arr[j]));
                sp_arr[j].temperature = s_temp;
                sp_arr[j].top_p = s_topp;
                sp_arr[j].top_k = (s_temp > 0.0f && s_topk <= 0) ? 64 : s_topk;
                rng_arr[j] = s_rng;
                if ((double)s_temp > max_temp) max_temp = (double)s_temp;
                if (qwen4_session_dflash_ready(dec_sess[j])) any_dflash = 1;
                if (!qwen4_session_mtp_ready(dec_sess[j])) all_mtp = 0;
                exec_ptrs[j] = sv->slot_exec_ctx[sl];
                ext_lens[j] = 0;
                ext_is_scaf[j] = 0;

                int sk = 0;
                int exec_en_j = (exec_ptrs[j] && exec_ptrs[j]->policy.enable_exec_vm) ? 1 : 0;
                int p_off_j = sv->slot_prompt_len[sl];
                if (sv->slot_parser_active[sl] && sv->slot_xml_skip[sl] &&
                    sv->slot_tokens[sl] && sv->slot_tokens_len[sl] > p_off_j) {
                    int max_inj = (n_dec == 1) ? 8 : 3;
                    sk = q4_plan_unified_scaffold_tokens(&sv->slot_parsers[sl], batch_tok,
                                                         sv->slot_tools_json[sl], sv->slot_tools_len[sl],
                                                         sv->slot_parallel_tc[sl], exec_en_j,
                                                         sv->slot_tokens[sl] + p_off_j,
                                                         sv->slot_tokens_len[sl] - p_off_j,
                                                         ext_drafts[j], max_inj);
                }
                if (sk > 0) {
                    ext_lens[j] = sk;
                    ext_is_scaf[j] = 1;
                    any_scaf = 1;
                    if (sk < min_scaf_k) min_scaf_k = sk;
                } else {
                    min_scaf_k = 0;
                    int ng_u = 0;
                    int max_nk = (n_dec == 1) ? 6 : 3;
                    int nk = 0;
                    if (sv->slot_tokens[sl] && sv->slot_tokens_len[sl] >= 3) {
                        nk = q4_ng_auth_propose_locked(sv, sv->slot_tokens[sl], sv->slot_tokens_len[sl],
                                                       max_nk, ext_drafts[j], &ng_u);
                    }
                    if (nk > 0) {
                        ext_lens[j] = nk;
                        any_ng = 1;
                        if (nk < min_ng_k) min_ng_k = nk;
                        if (!ng_u) all_ng_unique = 0;
                    } else {
                        min_ng_k = 0;
                        all_ng_unique = 0;
                    }
                }
            }
        }

        coax_t_ScGpuPolicy gpol = sc_gpu_default_policy();
        if (sv->default_draft_k > 0) {
            if (sv->default_draft_k < gpol.max_k_dflash) gpol.max_k_dflash = sv->default_draft_k;
            if (sv->default_draft_k < gpol.max_k_mtp_c1) gpol.max_k_mtp_c1 = sv->default_draft_k;
            if (sv->default_draft_k < gpol.max_k_mtp_multi) gpol.max_k_mtp_multi = sv->default_draft_k;
        }
        int act_slots = 0, qd_slots = 0;
        ps_batch_stats(sv->batch_sched, &act_slots, &qd_slots, NULL);
        int eff_c = (act_slots > n_dec) ? act_slots : n_dec;
        coax_t_ScGpuQuery gq;
        memset(&gq, 0, sizeof(gq));
        gq.concurrency       = eff_c;
        gq.forced_mode       = (uint8_t)sv->drafter_mode;
        gq.scaffold_k        = any_scaf ? min_scaf_k : 0;
        gq.ngram_k           = any_ng ? min_ng_k : 0;
        gq.ngram_unique      = (any_ng && all_ng_unique) ? true : false;
        gq.dflash_loaded     = (can_spec_batch && n_dec == 1 && any_dflash) ? true : false;
        gq.mtp_loaded        = (can_spec_batch && all_mtp && !gq.dflash_loaded) ? true : false;
        if (gq.dflash_loaded && !gq.mtp_loaded) {
            /* No separate MTP fallback: let exact roofline sp_d > 1.0 gate DFlash2 instead of H100's 3.5 MTP-crossover floor. */
            gpol.tau_dflash_min = 1.6;
        }
        gq.ema_tau_dflash    = (sv->ema_tau_dflash > 0.0) ? sv->ema_tau_dflash : 4.5;
        gq.ema_accept_mtp    = (sv->ema_accept_mtp > 0.0) ? sv->ema_accept_mtp : 0.72;
        gq.temperature       = max_temp;
#ifdef PSIONIC_HAS_DFLASH2
        if (sv->drafter_mode == 0 && gq.dflash_loaded) {
            double df_rate = (gq.ema_tau_dflash > 1.0) ? ((gq.ema_tau_dflash - 1.0) / 7.0) : 0.0;
            if (df_rate > 1.0) df_rate = 1.0;
            int rec_k = psionic_dflash2_recommend_k(eff_c, df_rate, max_temp, 1, gq.mtp_loaded ? 1 : 0, 1, 4);
            if (eff_c == 1 && rec_k > 0 && rec_k < gpol.max_k_dflash) gpol.max_k_dflash = rec_k;
            else if (eff_c > 1 && rec_k == 0) gq.dflash_loaded = false;
        }
#endif
        gq.base_decode_ms    = (sv->calib_base_ms > 0.05) ? sv->calib_base_ms : 11.0;
        gq.verify_per_tok_ms = (sv->calib_gamma_ms >= 0.0) ? sv->calib_gamma_ms : 0.70;
        gq.dflash_draft_ms   = 1.20;
        gq.mtp_draft_ms      = 0.55;
        int n_busy_streams = act_slots + qd_slots;
        if (n_busy_streams < eff_c) n_busy_streams = eff_c;
        coax_t_ScGpuDecision gdec = sc_gpu_select_qos(gpol, gq, (int64_t)n_busy_streams, 12);

        int max_dec_ctx = 0;
        for (int j = 0; j < n_dec; j++) {
            int p_j = qwen4_session_pos(dec_sess[j]);
            if (p_j > max_dec_ctx) max_dec_ctx = p_j;
        }
        int k2d_bucket = 0;
#ifdef QWEN4_HAS_COAX_BUNDLE
        k2d_bucket = (int)q4_k2d_cell_index((int64_t)eff_c, (int64_t)max_dec_ctx);
        if (sv->drafter_mode == 0 && gdec.status == COAX_ScStatus_ok &&
            gdec.drafter != COAX_ScGpuDrafter_off && gdec.k > 0) {
            coax_v_t_Q4K2dCell kv = { sv->k2d_cells, 16 };
            coax_t_Q4K2dDrafterKind dkind = (gdec.drafter == COAX_ScGpuDrafter_dflash2)
                ? COAX_Q4K2dDrafterKind_dflash2 : COAX_Q4K2dDrafterKind_mtp;
            coax_t_Q4K2dDecision k2d = q4_k2d_choose(kv, dkind, gdec.k, (int64_t)eff_c, (int64_t)max_dec_ctx);
            k2d_bucket = (int)k2d.cell_idx;
            if (k2d.bypass_drafter || k2d.k <= 0) {
                gdec.drafter = COAX_ScGpuDrafter_off;
                gdec.k = 0;
            } else if (k2d.k < gdec.k) {
                gdec.k = k2d.k;
            }
        }
#endif
        q4_atomic_store_int(&sv->last_spec_bucket, k2d_bucket);

        if (!can_spec_batch || gdec.status != COAX_ScStatus_ok ||
            gdec.drafter == COAX_ScGpuDrafter_off || gdec.k <= 0) {
            for (int j = 0; j < n_dec; j++) qwen4_session_set_spec_bypass(dec_sess[j], 1);
            q4_metrics_obs_spec_drafter(sv, 0, 0, 0, 0);
            q4_atomic_store_int(&sv->last_spec_source, (int)PS_SPEC_NONE);
            q4_atomic_store_int(&sv->last_spec_k, 0);
        } else if (n_dec == 1) {
            qwen4_session_set_spec_bypass(dec_sess[0], 0);
            PsBatchWorkItem *it = dec_items[0];
            int sl = it->slot;
            uintptr_t uflags = (uintptr_t)it->user_ctx;
            uint64_t rtag = (uint64_t)(uflags >> 4);
            int dk = (int)gdec.k;
            if (dk > 8) dk = 8;
            const int32_t *use_ext = NULL;
            int use_ext_len = 0;
            int use_scaf = 0;
            int call_mode = sv->drafter_mode;
            if (gdec.drafter == COAX_ScGpuDrafter_tool_scaffold && ext_is_scaf[0] && ext_lens[0] > 0) {
                use_ext = ext_drafts[0];
                use_ext_len = (ext_lens[0] < dk) ? ext_lens[0] : dk;
                use_scaf = 1;
            } else if (gdec.drafter == COAX_ScGpuDrafter_ngram_ast && !ext_is_scaf[0] && ext_lens[0] > 0) {
                use_ext = ext_drafts[0];
                use_ext_len = (ext_lens[0] < dk) ? ext_lens[0] : dk;
                call_mode = 3;
            } else if (gdec.drafter == COAX_ScGpuDrafter_dflash2) {
                call_mode = 2;
            } else if (gdec.drafter == COAX_ScGpuDrafter_mtp) {
                call_mode = 1;
            }

            Q4ExecCloseCbCtx ecb = { batch_tok, exec_ptrs, 1 };
            Qwen4ExecCloseCheckFn ecb_fn = (exec_ptrs[0] && exec_ptrs[0]->policy.enable_exec_vm)
                                               ? q4_exec_spec_close_check : NULL;
            int32_t acc_toks[8];
            int32_t bonus_tok = QWEN4_TOK_IM_END;
            int drafted_k = dk;
            int used_dr = (int)gdec.drafter;
            int64_t t_ns0 = ps_batch_now_ns();
            int acc = qwen4_step_mtp_ext(dec_sess[0], dec_toks[0], dk, call_mode,
                                         use_ext, use_ext_len, use_scaf,
                                         ecb_fn, &ecb, &sp_arr[0], &rng_arr[0],
                                         acc_toks, &bonus_tok, &drafted_k, &used_dr);
            dec_elapsed_ns = ps_batch_now_ns() - t_ns0;
            double step_ms = (double)dec_elapsed_ns * 1e-6;
            ran_spec = 1;
            if (acc < 0) {
                if (exec_ptrs[0]) {
                    q4_exec_sync_spans_to_ring(sv, rtag, exec_ptrs[0]);
                    ps_exec_pool_drain_slot(sv->exec_pool, exec_ptrs[0]);
                    ps_exec_slot_reset(exec_ptrs[0]);
                }
                q4_slot_free_parser_and_tools(sv, sl);
                q4_reset_slot_session(sv, dec_sess[0]);
                sv->slot_req_ids[sl] = 0;
                sv->slot_tokens_len[sl] = 0;
                sv->slot_exec_emitted[sl] = 0;
                ps_batch_fail_request(sv->batch_sched, it->req_id);
            } else {
                ps_batch_set_rng(sv->batch_sched, it->req_id, rng_arr[0]);
                PsSpecSource psrc = (used_dr == 3) ? PS_SPEC_DFLASH2
                                  : (used_dr == 2 || used_dr == 1) ? PS_SPEC_NGRAM_LOOKUP
                                  : PS_SPEC_MTP;
                ps_batch_spec_observe(sv->batch_sched, 1, psrc, drafted_k, acc, step_ms, 0.0);
                q4_atomic_store_int(&sv->last_spec_source, (int)psrc);
                q4_atomic_store_int(&sv->last_spec_k, drafted_k);
                q4_atomic_store_i64(&sv->last_step_us, (int64_t)(step_ms * 1000.0));
                if (acc >= 0 && acc < 9) (void)q4_atomic_add_i64(&sv->spec_accept_hist[acc], 1);
#ifdef QWEN4_HAS_COAX_BUNDLE
                if (sv->drafter_mode == 0 && drafted_k >= 0 && drafted_k <= 7) {
                    coax_v_t_Q4K2dCell kv = { sv->k2d_cells, 16 };
                    (void)q4_k2d_observe(kv, (int64_t)eff_c, (int64_t)max_dec_ctx,
                                         (int64_t)drafted_k, (int64_t)(acc <= drafted_k ? acc : drafted_k), step_ms);
                }
#endif

                bool finished = false;
                int triggered_vm = 0;
                char perr_s[128] = {0};
                for (int m = 0; m < acc && !finished; m++) {
                    q4_slot_append_token(sv, sl, acc_toks[m]);
                    sv->slot_exec_emitted[sl]++;
                    if (sv->slot_parser_active[sl]) {
                        Qwen4ParseDelta pd = {0};
                        qwen4_stream_parser_push_token(&sv->slot_parsers[sl], batch_tok, acc_toks[m], &pd, perr_s, sizeof(perr_s));
                    }
                    if (exec_ptrs[0] && exec_ptrs[0]->policy.enable_exec_vm) {
                        PsExecScanEvent evm = q4_exec_feed_token(batch_tok, exec_ptrs[0], acc_toks[m]);
                        (void)ps_batch_publish_token(sv->batch_sched, it->req_id, acc_toks[m], m > 0, &finished);
                        if (!finished && q4_exec_event_triggers_vm(evm)) {
                            (void)ps_exec_pool_submit(sv->exec_pool, exec_ptrs[0], acc_toks[m], sv->slot_exec_emitted[sl],
                                                      q4_exec_forced_trap_for_event(evm));
                            triggered_vm = 1;
                            break;
                        }
                    } else {
                        (void)ps_batch_publish_token(sv->batch_sched, it->req_id, acc_toks[m], m > 0, &finished);
                    }
                }
                if (!finished && !triggered_vm) {
                    q4_slot_append_token(sv, sl, bonus_tok);
                    sv->slot_exec_emitted[sl]++;
                    if (sv->slot_parser_active[sl]) {
                        Qwen4ParseDelta pd = {0};
                        qwen4_stream_parser_push_token(&sv->slot_parsers[sl], batch_tok, bonus_tok, &pd, perr_s, sizeof(perr_s));
                    }
                    PsExecScanEvent evb = (exec_ptrs[0] && exec_ptrs[0]->policy.enable_exec_vm)
                                              ? q4_exec_feed_token(batch_tok, exec_ptrs[0], bonus_tok)
                                              : PS_EXEC_EV_NONE;
                    (void)ps_batch_publish_token(sv->batch_sched, it->req_id, bonus_tok, acc > 0, &finished);
                    if (!finished && exec_ptrs[0] && exec_ptrs[0]->policy.enable_exec_vm && q4_exec_event_triggers_vm(evb)) {
                        (void)ps_exec_pool_submit(sv->exec_pool, exec_ptrs[0], bonus_tok, sv->slot_exec_emitted[sl],
                                                  q4_exec_forced_trap_for_event(evb));
                    }
                }
                /* Record metrics; skip penalizing ema_tau_dflash on EOS-truncated final step */
                if (finished && used_dr == 3 && acc < drafted_k) {
                    double prev_tau = sv->ema_tau_dflash;
                    q4_metrics_obs_spec_drafter(sv, used_dr, drafted_k, acc, drafted_k);
                    sv->ema_tau_dflash = prev_tau;
                } else {
                    q4_metrics_obs_spec_drafter(sv, used_dr, drafted_k, acc, drafted_k);
                }
                if (finished) {
                    if (exec_ptrs[0]) {
                        q4_exec_sync_spans_to_ring(sv, rtag, exec_ptrs[0]);
                        ps_exec_pool_drain_slot(sv->exec_pool, exec_ptrs[0]);
                        ps_exec_slot_reset(exec_ptrs[0]);
                    }
                    if (sv->slot_cache_prompt[sl] && sv->prefix_slots > 0 &&
                        sv->slot_tokens[sl] && qwen4_session_pos(dec_sess[0]) >= 64) {
                        int spos = qwen4_session_pos(dec_sess[0]);
                        if (spos <= sv->slot_tokens_len[sl]) {
                            q4_prefix_save_slot(sv, dec_sess[0], sv->slot_salt_ids[sl], ttl_ms, sv->slot_tokens[sl], spos);
                        }
                    }
                    q4_slot_free_parser_and_tools(sv, sl);
                    q4_reset_slot_session(sv, dec_sess[0]);
                    sv->slot_req_ids[sl] = 0;
                    sv->slot_tokens_len[sl] = 0;
                    sv->slot_exec_emitted[sl] = 0;
                }
            }
        } else if (n_dec >= 2 && n_dec <= 4) {
            for (int j = 0; j < n_dec; j++) qwen4_session_set_spec_bypass(dec_sess[j], 0);
            int dk = (int)gdec.k;
            if (dk > 3) dk = 3;
            int has_any_exec = 0;
            for (int j = 0; j < n_dec; j++) {
                if (exec_ptrs[j] && exec_ptrs[j]->policy.enable_exec_vm) has_any_exec = 1;
                if (gdec.drafter == COAX_ScGpuDrafter_mtp) {
                    ext_lens[j] = 0;
                } else if (ext_lens[j] > dk) {
                    ext_lens[j] = dk;
                }
            }
            Q4ExecCloseCbCtx ecb = { batch_tok, exec_ptrs, n_dec };
            Qwen4ExecCloseCheckFn ecb_fn = has_any_exec ? q4_exec_spec_close_check : NULL;
            int32_t out_acc[4][8];
            int out_acc_cnt[4] = {0, 0, 0, 0};
            int32_t out_bonus[4] = {0, 0, 0, 0};
            int out_dk[4] = {0, 0, 0, 0};
            int out_ext[4] = {0, 0, 0, 0};
            int64_t t_ns0 = ps_batch_now_ns();
            int mrc = qwen4_step_mtp_slots(dec_sess, dec_toks, n_dec, dk,
                                           (const int32_t (*)[8])ext_drafts, ext_lens,
                                           ecb_fn, &ecb, sp_arr, rng_arr,
                                           out_acc, out_acc_cnt, out_bonus, out_dk, out_ext);
            dec_elapsed_ns = ps_batch_now_ns() - t_ns0;
            if (mrc == 0) {
                ran_spec = 1;
                double step_ms = (double)dec_elapsed_ns * 1e-6;
                q4_atomic_store_int(&sv->last_spec_k, dk);
                q4_atomic_store_i64(&sv->last_step_us, (int64_t)(step_ms * 1000.0));
                int sum_dk = 0, sum_acc = 0;
                char perr_s[128] = {0};
                for (int j = 0; j < n_dec; j++) {
                    if (out_acc_cnt[j] >= 0 && out_acc_cnt[j] < 9) {
                        (void)q4_atomic_add_i64(&sv->spec_accept_hist[out_acc_cnt[j]], 1);
                    }
                    PsBatchWorkItem *it = dec_items[j];
                    int sl = it->slot;
                    uintptr_t uflags = (uintptr_t)it->user_ctx;
                    uint64_t rtag = (uint64_t)(uflags >> 4);
                    int acc_j = out_acc_cnt[j];
                    int dk_j = out_dk[j] > 0 ? out_dk[j] : dk;
                    sum_dk += dk_j;
                    sum_acc += acc_j;
                    int dr_j = out_ext[j] ? (ext_is_scaf[j] ? 1 : 2) : 4;
                    q4_metrics_obs_spec_drafter(sv, dr_j, dk_j, acc_j, dk);
                    ps_batch_set_rng(sv->batch_sched, it->req_id, rng_arr[j]);

                    bool finished = false;
                    int triggered_vm = 0;
                    for (int m = 0; m < acc_j && !finished; m++) {
                        q4_slot_append_token(sv, sl, out_acc[j][m]);
                        sv->slot_exec_emitted[sl]++;
                        if (sv->slot_parser_active[sl]) {
                            Qwen4ParseDelta pd = {0};
                            qwen4_stream_parser_push_token(&sv->slot_parsers[sl], batch_tok, out_acc[j][m], &pd, perr_s, sizeof(perr_s));
                        }
                        if (exec_ptrs[j] && exec_ptrs[j]->policy.enable_exec_vm) {
                            PsExecScanEvent evm = q4_exec_feed_token(batch_tok, exec_ptrs[j], out_acc[j][m]);
                            (void)ps_batch_publish_token(sv->batch_sched, it->req_id, out_acc[j][m], m > 0, &finished);
                            if (!finished && q4_exec_event_triggers_vm(evm)) {
                                (void)ps_exec_pool_submit(sv->exec_pool, exec_ptrs[j], out_acc[j][m], sv->slot_exec_emitted[sl],
                                                          q4_exec_forced_trap_for_event(evm));
                                triggered_vm = 1;
                                break;
                            }
                        } else {
                            (void)ps_batch_publish_token(sv->batch_sched, it->req_id, out_acc[j][m], m > 0, &finished);
                        }
                    }
                    if (!finished && !triggered_vm) {
                        q4_slot_append_token(sv, sl, out_bonus[j]);
                        sv->slot_exec_emitted[sl]++;
                        if (sv->slot_parser_active[sl]) {
                            Qwen4ParseDelta pd = {0};
                            qwen4_stream_parser_push_token(&sv->slot_parsers[sl], batch_tok, out_bonus[j], &pd, perr_s, sizeof(perr_s));
                        }
                        PsExecScanEvent evb = (exec_ptrs[j] && exec_ptrs[j]->policy.enable_exec_vm)
                                                  ? q4_exec_feed_token(batch_tok, exec_ptrs[j], out_bonus[j])
                                                  : PS_EXEC_EV_NONE;
                        (void)ps_batch_publish_token(sv->batch_sched, it->req_id, out_bonus[j], acc_j > 0, &finished);
                        if (!finished && exec_ptrs[j] && exec_ptrs[j]->policy.enable_exec_vm && q4_exec_event_triggers_vm(evb)) {
                            (void)ps_exec_pool_submit(sv->exec_pool, exec_ptrs[j], out_bonus[j], sv->slot_exec_emitted[sl],
                                                      q4_exec_forced_trap_for_event(evb));
                        }
                    }
                    if (finished) {
                        if (exec_ptrs[j]) {
                            q4_exec_sync_spans_to_ring(sv, rtag, exec_ptrs[j]);
                            ps_exec_pool_drain_slot(sv->exec_pool, exec_ptrs[j]);
                            ps_exec_slot_reset(exec_ptrs[j]);
                        }
                        if (sv->slot_cache_prompt[sl] && sv->prefix_slots > 0 &&
                            sv->slot_tokens[sl] && qwen4_session_pos(dec_sess[j]) >= 64) {
                            int spos = qwen4_session_pos(dec_sess[j]);
                            if (spos <= sv->slot_tokens_len[sl]) {
                                q4_prefix_save_slot(sv, dec_sess[j], sv->slot_salt_ids[sl], ttl_ms, sv->slot_tokens[sl], spos);
                            }
                        }
                        q4_slot_free_parser_and_tools(sv, sl);
                        q4_reset_slot_session(sv, dec_sess[j]);
                        sv->slot_req_ids[sl] = 0;
                        sv->slot_tokens_len[sl] = 0;
                        sv->slot_exec_emitted[sl] = 0;
                    }
                }
                int mean_acc = (n_dec > 0) ? (sum_acc / n_dec) : 0;
                int mean_dk  = (n_dec > 0) ? (sum_dk / n_dec) : dk;
                ps_batch_spec_observe(sv->batch_sched, n_dec, PS_SPEC_MTP, mean_dk, mean_acc, step_ms, 0.0);
                q4_atomic_store_int(&sv->last_spec_source, (int)PS_SPEC_MTP);
                q4_atomic_store_int(&sv->last_spec_k, dk);
#ifdef QWEN4_HAS_COAX_BUNDLE
                if (sv->drafter_mode == 0 && mean_dk >= 0 && mean_dk <= 7) {
                    coax_v_t_Q4K2dCell kv = { sv->k2d_cells, 16 };
                    (void)q4_k2d_observe(kv, (int64_t)eff_c, (int64_t)max_dec_ctx, mean_dk, mean_acc, step_ms);
                }
#endif
            } else {
                for (int j = 0; j < n_dec; j++) qwen4_session_set_spec_bypass(dec_sess[j], 1);
            }
        }

        if (!ran_spec) {
            q4_metrics_obs_spec_drafter(sv, 0, 0, 0, 0);
            int64_t t_ns0 = ps_batch_now_ns();
            int drc = qwen4_step_slots(dec_sess, dec_toks, n_dec);
            dec_elapsed_ns = ps_batch_now_ns() - t_ns0;
            double step_ms = (double)dec_elapsed_ns * 1e-6;
            ps_batch_spec_observe(sv->batch_sched, n_dec, PS_SPEC_NONE, 0, 0, step_ms, 0.0);
            q4_atomic_store_int(&sv->last_spec_k, 0);
            q4_atomic_store_i64(&sv->last_step_us, (int64_t)(step_ms * 1000.0));
            (void)q4_atomic_add_i64(&sv->spec_accept_hist[0], (int64_t)n_dec);
#ifdef QWEN4_HAS_COAX_BUNDLE
            if (sv->drafter_mode == 0 && drc == 0) {
                coax_v_t_Q4K2dCell kv = { sv->k2d_cells, 16 };
                (void)q4_k2d_observe(kv, (int64_t)eff_c, (int64_t)max_dec_ctx, 0, 0, step_ms);
            }
#endif

            char perr_s[128] = {0};
            int32_t sampled_toks[PS_BATCH_MAX_SLOTS];
            if (drc == 0) {
                q4_batch_sample_filtered_multi(sv->batch_sched, dec_items, dec_sess, n_dec, sampled_toks);
            }
            for (int j = 0; j < n_dec; j++) {
                PsBatchWorkItem *it = dec_items[j];
                if (drc != 0) {
                    q4_slot_free_parser_and_tools(sv, it->slot);
                    q4_reset_slot_session(sv, dec_sess[j]);
                    sv->slot_req_ids[it->slot] = 0;
                    sv->slot_tokens_len[it->slot] = 0;
                    ps_batch_fail_request(sv->batch_sched, it->req_id);
                    continue;
                }
                uintptr_t uflags = (uintptr_t)it->user_ctx;
                uint64_t rtag = (uint64_t)(uflags >> 4);
                int32_t tok_id = sampled_toks[j];
                q4_slot_append_token(sv, it->slot, tok_id);
                sv->slot_exec_emitted[it->slot]++;
                if (sv->slot_parser_active[it->slot]) {
                    Qwen4ParseDelta pd = {0};
                    qwen4_stream_parser_push_token(&sv->slot_parsers[it->slot], batch_tok, tok_id, &pd, perr_s, sizeof(perr_s));
                }
                PsExecSlotCtx *ec = sv->slot_exec_ctx[it->slot];
                PsExecScanEvent ev_ec = (ec && ec->policy.enable_exec_vm)
                                            ? q4_exec_feed_token(batch_tok, ec, tok_id)
                                            : PS_EXEC_EV_NONE;
                bool finished = false;
                (void)ps_batch_publish_token(sv->batch_sched, it->req_id, tok_id, false, &finished);
                if (!finished && ec && ec->policy.enable_exec_vm && q4_exec_event_triggers_vm(ev_ec)) {
                    (void)ps_exec_pool_submit(sv->exec_pool, ec, tok_id, sv->slot_exec_emitted[it->slot],
                                              q4_exec_forced_trap_for_event(ev_ec));
                }
                if (finished) {
                    if (ec) {
                        q4_exec_sync_spans_to_ring(sv, rtag, ec);
                        ps_exec_pool_drain_slot(sv->exec_pool, ec);
                        ps_exec_slot_reset(ec);
                    }
                    if (sv->slot_cache_prompt[it->slot] && sv->prefix_slots > 0 &&
                        sv->slot_tokens[it->slot] && qwen4_session_pos(dec_sess[j]) >= 64) {
                        int spos = qwen4_session_pos(dec_sess[j]);
                        if (spos <= sv->slot_tokens_len[it->slot]) {
                            q4_prefix_save_slot(sv, dec_sess[j], sv->slot_salt_ids[it->slot], ttl_ms, sv->slot_tokens[it->slot], spos);
                        }
                    }
                    q4_slot_free_parser_and_tools(sv, it->slot);
                    q4_reset_slot_session(sv, dec_sess[j]);
                    sv->slot_req_ids[it->slot] = 0;
                    sv->slot_tokens_len[it->slot] = 0;
                    sv->slot_exec_emitted[it->slot] = 0;
                }
            }
        }
    }

    PsBatchWorkItem *pf_emit_items[PS_BATCH_MAX_SLOTS];
    Qwen4Session *pf_emit_sess[PS_BATCH_MAX_SLOTS];
    int32_t pf_emit_toks[PS_BATCH_MAX_SLOTS];
    int n_pf_emit = 0;

    for (int k = 0; k < n_items; k++) {
        PsBatchWorkItem *it = &plan.items[k];
        if (it->is_decode) continue;
        int sl = it->slot;
        if (sl < 0 || sl >= sv->max_slots || !sv->slot_sessions[sl]) {
            ps_batch_fail_request(sv->batch_sched, it->req_id);
            continue;
        }
        if (ps_batch_is_aborted(sv->batch_sched, it->req_id)) {
            (void)ps_batch_abort_request(sv->batch_sched, it->req_id);
            q4_reclaim_aborted_slot(sv, sl, ttl_ms);
            continue;
        }
        Qwen4Session *ss = sv->slot_sessions[sl];
        uintptr_t uflags = (uintptr_t)it->user_ctx;
        int cache_prompt = (uflags & 1u) ? 1 : 0;
        int suppress_tc = (uflags & 2u) ? 1 : 0;

        if (sv->slot_req_ids[sl] != it->req_id) {
            if (sv->slot_req_ids[sl] != 0 || qwen4_session_pos(ss) > 0 ||
                (!cache_prompt && qwen4_session_active_cartridge_id(ss) != NULL)) {
                q4_reset_slot_session(sv, ss);
            }
            uint64_t rtag = (uint64_t)(uflags >> 4);
            if (rtag != 0 && sv->req_lora_ring[rtag & 127u].tag == rtag) {
                int lmode = sv->req_lora_ring[rtag & 127u].mode;
                if (lmode == 1) {
                    (void)qwen4_sgmv_pin_slot(ss, NULL, 0.0f);
                } else if (lmode == 2) {
                    (void)qwen4_sgmv_pin_slot(ss, sv->req_lora_ring[rtag & 127u].lora_id,
                                              sv->req_lora_ring[rtag & 127u].scale);
                }
            }
            if (sv->slot_exec_ctx[sl]) {
                ps_exec_pool_drain_slot(sv->exec_pool, sv->slot_exec_ctx[sl]);
                PsExecPolicy epol = ps_exec_default_policy(false, sv->exec_modules_dir);
                if (rtag != 0 && sv->req_exec_ring[rtag & 127u].tag == rtag &&
                    sv->req_exec_ring[rtag & 127u].enable_exec_vm) {
                    epol.enable_exec_vm = true;
                    if (sv->req_exec_ring[rtag & 127u].fuel_max >= 1 &&
                        sv->req_exec_ring[rtag & 127u].fuel_max <= PS_EXEC_HARD_FUEL_MAX) {
                        epol.fuel_max = sv->req_exec_ring[rtag & 127u].fuel_max;
                    }
                    if (sv->req_exec_ring[rtag & 127u].max_calls >= 1 &&
                        sv->req_exec_ring[rtag & 127u].max_calls <= PS_EXEC_MAX_CALLS_PER_TURN) {
                        epol.max_calls_per_turn = sv->req_exec_ring[rtag & 127u].max_calls;
                    }
                }
                ps_exec_slot_init(sv->slot_exec_ctx[sl], sl, it->req_id, &epol);
            }
            sv->slot_exec_emitted[sl] = 0;
            q4_slot_free_parser_and_tools(sv, sl);
            if (rtag != 0 && sv->req_tools_ring[rtag & 127u].tag == rtag) {
                sv->slot_xml_skip[sl] = sv->req_tools_ring[rtag & 127u].enable_xml_skip;
                sv->slot_parallel_tc[sl] = sv->req_tools_ring[rtag & 127u].parallel_tool_calls;
                size_t tlen_r = sv->req_tools_ring[rtag & 127u].tools_len;
                const char *tptr_r = sv->req_tools_ring[rtag & 127u].tools_json;
                if (tptr_r && tlen_r > 0) {
                    sv->slot_tools_json[sl] = (char *)malloc(tlen_r + 1u);
                    if (sv->slot_tools_json[sl]) {
                        memcpy(sv->slot_tools_json[sl], tptr_r, tlen_r);
                        sv->slot_tools_json[sl][tlen_r] = '\0';
                        sv->slot_tools_len[sl] = tlen_r;
                    }
                }
                int pm_sl = suppress_tc ? QWEN4_PARSE_NO_TOOLS : 0;
                qwen4_stream_parser_init(&sv->slot_parsers[sl], pm_sl,
                                         sv->slot_tools_json[sl], sv->slot_tools_len[sl]);
                sv->slot_parser_active[sl] = 1;
            }
            sv->slot_req_ids[sl] = it->req_id;
            sv->slot_prompt_len[sl] = it->prompt_len;
            sv->slot_salt_ids[sl] = it->salt_id;
            sv->slot_cache_prompt[sl] = cache_prompt;
            q4_slot_ensure_tokens(sv, sl, it->prompt_ptr, it->prompt_len, it->max_tokens);
            if (it->pos > 0) {
                Qwen4PrefixPoolStats pre_pps = {0}, post_pps = {0};
                qwen4_prefix_pool_stats(sv->sess, &pre_pps);
                qwen4_session_set_cache_policy(sv->sess, it->salt_id, wall_epoch_ms(), ttl_ms, sv->zdr_mode);
                int req_n = (it->pos < it->prompt_len) ? (it->pos + 1) : it->pos;
                int base = qwen4_prefix_restore_into(sv->sess, ss, it->pos > 0 ? it->prompt_ptr : NULL, req_n);
                qwen4_prefix_pool_stats(sv->sess, &post_pps);
                if (base > 0) {
                    ps_batch_set_cached_tokens(sv->batch_sched, it->req_id, base);
                    if (post_pps.g2_hits > pre_pps.g2_hits) {
                        q4_atomic_add_i64(&sv->prom.prefix_toks_g2, (int64_t)base);
                        q4_atomic_add_i64(&sv->cache_host_tokens, (int64_t)base);
                        if (rtag != 0 && sv->req_cache_ring[rtag & 127u].tag == rtag) sv->req_cache_ring[rtag & 127u].host_toks = base;
                    } else {
                        q4_atomic_add_i64(&sv->prom.prefix_toks_g1, (int64_t)base);
                        q4_atomic_add_i64(&sv->cache_device_tokens, (int64_t)base);
                        if (rtag != 0 && sv->req_cache_ring[rtag & 127u].tag == rtag) sv->req_cache_ring[rtag & 127u].device_toks = base;
                    }
                }
                int frc = (base < it->pos) ? qwen4_prefill(ss, it->prompt_ptr + base, it->pos - base, 0) : 0;
                if (frc != 0) {
                    q4_reset_slot_session(sv, ss);
                    sv->slot_req_ids[sl] = 0;
                    sv->slot_tokens_len[sl] = 0;
                    ps_batch_fail_request(sv->batch_sched, it->req_id);
                    continue;
                }
            } else if (cache_prompt && it->prompt_len >= 8) {
                Qwen4PrefixPoolStats pre_pps = {0}, post_pps = {0};
                qwen4_prefix_pool_stats(sv->sess, &pre_pps);
                qwen4_session_set_cache_policy(sv->sess, it->salt_id, wall_epoch_ms(), ttl_ms, sv->zdr_mode);
                int rest = qwen4_prefix_restore_into(sv->sess, ss, it->prompt_ptr, it->prompt_len - 1);
                qwen4_prefix_pool_stats(sv->sess, &post_pps);
                if (rest > 0) {
                    ps_batch_set_cached_tokens(sv->batch_sched, it->req_id, rest);
                    if (post_pps.g2_hits > pre_pps.g2_hits) {
                        q4_atomic_add_i64(&sv->prom.prefix_toks_g2, (int64_t)rest);
                        q4_atomic_add_i64(&sv->cache_host_tokens, (int64_t)rest);
                        if (rtag != 0 && sv->req_cache_ring[rtag & 127u].tag == rtag) sv->req_cache_ring[rtag & 127u].host_toks = rest;
                    } else {
                        q4_atomic_add_i64(&sv->prom.prefix_toks_g1, (int64_t)rest);
                        q4_atomic_add_i64(&sv->cache_device_tokens, (int64_t)rest);
                        if (rtag != 0 && sv->req_cache_ring[rtag & 127u].tag == rtag) sv->req_cache_ring[rtag & 127u].device_toks = rest;
                    }
                }
            }
        }

        int cur_pos = qwen4_session_pos(ss);
        int end_pos = it->pos + it->count;
        int prc = 0;
        int saved_turn_snap = 0;
        BatchSlotPrefillCtx bctx = {
            sv->batch_sched,
            it->req_id,
            &sv->abort_reg,
            psionic_atomic_load_u64(&sv->abort_reg.abort_all_epoch),
            0
        };
        if (cur_pos < end_pos) {
            qwen4_set_prefill_progress_cb(ss, on_batch_slot_prefill_progress, &bctx);
            int64_t t_pf_ns0 = ps_batch_now_ns();
            int turn_len = (cache_prompt && sv->prefix_slots > 0)
                ? find_cacheable_turn_prefix_len(it->prompt_ptr, it->prompt_len) : 0;
            if (turn_len >= 64 && cur_pos < turn_len && end_pos >= turn_len) {
                prc = qwen4_prefill(ss, it->prompt_ptr + cur_pos, turn_len - cur_pos, 0);
                if (prc == 0) {
                    q4_prefix_save_slot_ex(sv, ss, it->salt_id, ttl_ms, it->prompt_ptr, turn_len, 1, 0);
                    saved_turn_snap = 1;
                    if (end_pos > turn_len) {
                        prc = qwen4_prefill(ss, it->prompt_ptr + turn_len, end_pos - turn_len, it->emit ? 1 : 0);
                    }
                }
            } else {
                prc = qwen4_prefill(ss, it->prompt_ptr + cur_pos, end_pos - cur_pos, it->emit ? 1 : 0);
            }
            pf_elapsed_ns += (ps_batch_now_ns() - t_pf_ns0);
            int ran_delta = qwen4_session_pos(ss) - cur_pos;
            if (ran_delta > 0) pf_tokens_ran += ran_delta;
            qwen4_set_prefill_progress_cb(ss, NULL, NULL);
        } else {
            prc = qwen4_session_drain_load_fence(ss);
        }
        if (prc == QWEN4_PREFILL_ABORTED || bctx.aborted || ps_batch_is_aborted(sv->batch_sched, it->req_id)) {
            (void)ps_batch_abort_request(sv->batch_sched, it->req_id);
            q4_reclaim_aborted_slot(sv, sl, ttl_ms);
            continue;
        }
        if (prc != 0) {
            q4_reset_slot_session(sv, ss);
            sv->slot_req_ids[sl] = 0;
            sv->slot_tokens_len[sl] = 0;
            ps_batch_fail_request(sv->batch_sched, it->req_id);
            continue;
        }
        if (it->emit) {
            int32_t tok_id = q4_batch_sample_filtered(sv->batch_sched, it->req_id, ss, suppress_tc);
            if (!saved_turn_snap && cache_prompt && it->prompt_len >= 8 && sv->prefix_slots > 0) {
                q4_prefix_save_slot_ex(sv, ss, it->salt_id, ttl_ms, it->prompt_ptr, it->prompt_len, 1, 0);
            }
            q4_slot_append_token(sv, sl, tok_id);
            if (n_pf_emit < PS_BATCH_MAX_SLOTS) {
                pf_emit_items[n_pf_emit] = it;
                pf_emit_sess[n_pf_emit] = ss;
                pf_emit_toks[n_pf_emit] = tok_id;
                n_pf_emit++;
            }
        }
        /* Split [0, n_head) head-batch boundary: publish tail-finishing prompt TTFT BEFORE executing long prefill chunks! */
        if (plan.n_head_items > 0 && k + 1 == plan.n_head_items && n_pf_emit > 0) {
            q4_flush_pf_emits(sv, batch_tok, pf_emit_items, pf_emit_sess, pf_emit_toks, &n_pf_emit);
        }
    }

    if (n_pf_emit > 0) {
        q4_flush_pf_emits(sv, batch_tok, pf_emit_items, pf_emit_sess, pf_emit_toks, &n_pf_emit);
    }

    for (int r = 0; r < plan.n_retired_slots; r++) {
        int sl = plan.retired_slots[r];
        if (sl >= 0 && sl < sv->max_slots && sv->slot_sessions[sl] && sv->slot_req_ids[sl] != 0) {
            int64_t retired_rid = sv->slot_req_ids[sl];
            if (sv->slot_exec_ctx[sl]) {
                ps_exec_pool_drain_slot(sv->exec_pool, sv->slot_exec_ctx[sl]);
                ps_exec_slot_reset(sv->slot_exec_ctx[sl]);
            }
            (void)ps_batch_abort_request(sv->batch_sched, retired_rid);
            q4_slot_free_parser_and_tools(sv, sl);
            q4_reset_slot_session(sv, sv->slot_sessions[sl]);
            sv->slot_req_ids[sl] = 0;
            sv->slot_tokens_len[sl] = 0;
            sv->slot_exec_emitted[sl] = 0;
        }
    }

    if (n_dec > 0 || pf_tokens_ran > 0) {
        q4_atomic_add_i64(&sv->gpu_step_heartbeat, 1);
        ps_batch_observe_step_timing(sv->batch_sched, n_dec, dec_elapsed_ns, pf_tokens_ran, pf_elapsed_ns);
    }
    q4_refresh_pool_snaps_locked(sv);

    int act_after = 0, qd_after = 0;
    ps_batch_stats(sv->batch_sched, &act_after, &qd_after, NULL);
    if (act_after == 0 && qd_after == 0) q4_atomic_store_int(&sv->engine_busy, 0);
    q4_atomic_store_int(&sv->sv_mu_held, 0);
    q4_mutex_unlock(&sv->mu);
    if (n_dec == 0 && pf_tokens_ran == 0 && had_exec_wait) {
#ifdef _WIN32
        Sleep(1);
#else
        struct timespec ts = {0, 200000L};
        nanosleep(&ts, NULL);
#endif
    }
}

#ifdef _WIN32
static DWORD WINAPI q4_batch_worker_entry(LPVOID arg) {
    ServerState *sv = (ServerState *)arg;
    while (!g_stop && !q4_atomic_load_int(&sv->stop_flag)) {
        if (!ps_batch_worker_wait(sv->batch_sched, 25)) break;
        q4_batch_worker_step(sv);
    }
    return 0;
}
#else
static void *q4_batch_worker_entry(void *arg) {
    ServerState *sv = (ServerState *)arg;
    while (!g_stop && !q4_atomic_load_int(&sv->stop_flag)) {
        if (!ps_batch_worker_wait(sv->batch_sched, 25)) break;
        if (sv->max_slots > 1) {
            int act = 0, qd = 0;
            ps_batch_stats(sv->batch_sched, &act, &qd, NULL);
            if (act == 0 && qd > 0 && qd < sv->max_slots) {
                struct timespec ts = {0, 1500000L};
                nanosleep(&ts, NULL);
            }
        }
        q4_batch_worker_step(sv);
    }
    return NULL;
}
#endif

static void handle_inference_batched(ServerState *sv, int fd,
                                     const char *hdr, size_t hdr_len,
                                     const char *body, const char *end,
                                     int is_responses, int stream, int fail_fast,
                                     int cache_prompt, int max_tok,
                                     int exec_vm_en, int exec_vm_fuel, int exec_vm_calls,
                                     const Qwen4SampleParams *sp_cfg,
                                     int has_seed, uint64_t seed_val, int tc_mode,
                                     const Buf *tools_buf, const PsionicTenantCtx *req_tc,
                                     const PreparedPrompt *pp,
                                     const char *resp_id_override,
                                     const Q4ExpandedResponsesReq *resp_ex,
                                     int preserve_thinking) {
    if (fail_fast) {
        int act_sl = 0, q_reqs = 0;
        ps_batch_stats(sv->batch_sched, &act_sl, &q_reqs, NULL);
        if (act_sl >= sv->max_slots) { q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX); send_busy_503(fd); return; }
    }
    if (pp->n_ids + 4 >= sv->max_ctx) {
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_4XX);
        send_error_json(fd, 400, "Bad Request", "prompt exceeds max_ctx");
        return;
    }
    if (pp->n_ids + max_tok > sv->max_ctx) max_tok = sv->max_ctx - pp->n_ids;

    double t_req_start = now_ms();
    uint64_t seq = (uint64_t)q4_atomic_add_i64(&g_q4_batch_req_seq, 1);
    int64_t created = (int64_t)time(NULL);
    char req_id[64];
    if (is_responses && resp_id_override && resp_id_override[0]) {
        snprintf(req_id, sizeof(req_id), "%s", resp_id_override);
    } else {
        snprintf(req_id, sizeof(req_id), "%s-%" PRIu64, is_responses ? "resp" : "chatcmpl", seq);
    }
    psionic_abort_tls_set_req_id(req_id);

    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sv->sess);
    int has_tools = (tools_buf->len > 0) ? 1 : 0;
    int suppress_tc = (has_tools && tc_mode == Q4_TC_NONE_MODE) ? 1 : 0;

    char *req_model_b = js_get_str_alloc(body, end, "model");
    char *req_lora_b  = js_get_str_alloc(body, end, "lora_id");
    int req_lora_mode = 0;
    char req_lora_id[PS_LORA_ID_MAX];
    req_lora_id[0] = '\0';
    float req_lora_scale = (float)js_get_num(body, end, "lora_scale", 1.0);
    if (req_lora_b && req_lora_b[0]) {
        if (strcmp(req_lora_b, "base") == 0 || strcmp(req_lora_b, "none") == 0) {
            req_lora_mode = 1;
        } else {
            req_lora_mode = 2;
            snprintf(req_lora_id, sizeof req_lora_id, "%s", req_lora_b);
        }
    } else if (req_model_b && strncmp(req_model_b, "ckpt:", 5) == 0 && req_model_b[5]) {
        if (strcmp(req_model_b + 5, "base") == 0) {
            req_lora_mode = 1;
        } else {
            req_lora_mode = 2;
            snprintf(req_lora_id, sizeof req_lora_id, "%s", req_model_b);
        }
    }
    free(req_model_b);
    free(req_lora_b);

    uint64_t rtag = seq ? seq : 1ULL;
    q4_mutex_lock(&sv->mu);
    if (req_lora_mode != 0) {
        if (req_lora_mode == 2 && strncmp(req_lora_id, "ckpt:", 5) == 0) {
            char warm_ids[PS_LORA_POOL_MAX][PS_LORA_ID_MAX];
            int nw = qwen4_sgmv_pool_list_warm(sv->sess, warm_ids, PS_LORA_POOL_MAX);
            int exact = 0;
            for (int wi = 0; wi < nw; wi++) {
                if (strcmp(warm_ids[wi], req_lora_id) == 0) { exact = 1; break; }
            }
            if (!exact) {
                for (int wi = 0; wi < nw; wi++) {
                    if (strcmp(warm_ids[wi], req_lora_id + 5) == 0) {
                        size_t wlen = strlen(warm_ids[wi]);
                        if (wlen >= sizeof req_lora_id) wlen = sizeof req_lora_id - 1;
                        memcpy(req_lora_id, warm_ids[wi], wlen);
                        req_lora_id[wlen] = '\0';
                        break;
                    }
                }
            }
        }
        sv->req_lora_ring[rtag & 127u].tag   = rtag;
        sv->req_lora_ring[rtag & 127u].mode  = req_lora_mode;
        sv->req_lora_ring[rtag & 127u].scale = req_lora_scale;
        snprintf(sv->req_lora_ring[rtag & 127u].lora_id, PS_LORA_ID_MAX, "%s", req_lora_id);
    }
    if (sv->ema_accept_mtp < 0.55) {
        sv->ema_accept_mtp = 0.65;
        sv->ema_mtp_hits   = 6.5;
        sv->ema_mtp_trials = 10.0;
    }
    if (sv->ema_tau_dflash < 3.8) {
        sv->ema_tau_dflash = 4.2;
    }
    sv->req_exec_ring[rtag & 127u].tag            = rtag;
    sv->req_exec_ring[rtag & 127u].enable_exec_vm = exec_vm_en ? 1 : 0;
    sv->req_exec_ring[rtag & 127u].fuel_max       = exec_vm_fuel;
    sv->req_exec_ring[rtag & 127u].max_calls      = exec_vm_calls;
    sv->req_exec_ring[rtag & 127u].n_spans        = 0;
    sv->req_cache_ring[rtag & 127u].tag           = rtag;
    sv->req_cache_ring[rtag & 127u].device_toks   = 0;
    sv->req_cache_ring[rtag & 127u].host_toks     = 0;
    sv->req_cache_ring[rtag & 127u].l3_toks       = 0;
    sv->req_cache_ring[rtag & 127u].retractions   = 0;
    {
        size_t ridx = (size_t)(rtag & 127u);
        free(sv->req_tools_ring[ridx].tools_json);
        sv->req_tools_ring[ridx].tools_json = NULL;
        sv->req_tools_ring[ridx].tools_len = 0;
        sv->req_tools_ring[ridx].tag = rtag;
        sv->req_tools_ring[ridx].enable_xml_skip = js_get_bool(body, end, "xml_skip", 1);
        /* OpenAI Chat Completions & Responses default parallel_tool_calls=true so XML
           scaffold skip never force-injects <|im_end|> after the first/second tool call (#14785). */
        sv->req_tools_ring[ridx].parallel_tool_calls = js_get_bool(body, end, "parallel_tool_calls", 1);
        if (tools_buf && tools_buf->data && tools_buf->len > 0) {
            sv->req_tools_ring[ridx].tools_json = (char *)malloc(tools_buf->len + 1u);
            if (sv->req_tools_ring[ridx].tools_json) {
                memcpy(sv->req_tools_ring[ridx].tools_json, tools_buf->data, tools_buf->len);
                sv->req_tools_ring[ridx].tools_json[tools_buf->len] = '\0';
                sv->req_tools_ring[ridx].tools_len = tools_buf->len;
            }
        }
        if (pp && pp->ids && pp->n_ids > 0 && !sv->zdr_mode) {
            qwen4_ws_drafter_ingest_session(&sv->ws_drafter, pp->ids, pp->n_ids);
            q4_ng_auth_rebuild_locked(sv);
        }
        q4_ingest_spec_corpus_hints_locked(sv, body, end);
    }
    q4_mutex_unlock(&sv->mu);

    PsBatchRequest breq;
    memset(&breq, 0, sizeof(breq));
    breq.client_id = (int)(req_tc->salt_id & 7u);
    breq.client_fd = fd;
    breq.prompt_tokens = pp->ids;
    breq.prompt_len = pp->n_ids;
    breq.max_tokens = (max_tok > 0) ? max_tok : 1;
    if (max_tok > 0 && exec_vm_en && pp->n_ids + max_tok + 64 <= sv->max_ctx) {
        breq.max_tokens = max_tok + 64;
    }
    breq.temperature = sp_cfg->temperature;
    breq.top_p = sp_cfg->top_p;
    breq.top_k = sp_cfg->top_k;
    breq.repeat_penalty = 1.0f;
    breq.presence_penalty = sp_cfg->presence_penalty;
    breq.seed = has_seed ? seed_val : splitmix64_seed((uint64_t)ps_batch_now_ns() ^ seq);
    breq.salt_id = req_tc->salt_id;
    if (req_lora_mode == 1) {
        breq.salt_id ^= 0x51a7b001ULL;
    } else if (req_lora_mode == 2) {
        breq.salt_id = fnv1a_bytes(breq.salt_id ^ 0x51a7c0deULL, req_lora_id, strlen(req_lora_id));
    }
    breq.stop_ids[0] = tok->eos_id;
    breq.num_stop_ids = 1;
    if (tok->pad_id != tok->eos_id) breq.stop_ids[breq.num_stop_ids++] = tok->pad_id;
    breq.user_ctx = (void *)(uintptr_t)(((uintptr_t)rtag << 4) | (cache_prompt ? 1u : 0u) | (suppress_tc ? 2u : 0u));

    PsBatchTicket *ticket = NULL;
    if (ps_batch_submit(sv->batch_sched, &breq, &ticket) != 0 || !ticket) {
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX);
        send_busy_503(fd);
        return;
    }
    q4_metrics_obs_isl(sv, pp->n_ids);
    int pf_acct = 1;
    q4_atomic_add_i64(&sv->prefill_queue_toks, (int64_t)pp->n_ids);

    const int wire_v2 = request_wants_wire_v2(hdr, hdr_len);
    int client_aborted = 0;
    if (stream) {
        if (send_sse_headers_ex(fd, wire_v2) < 0) {
            ps_batch_cancel(sv->batch_sched, ticket);
            client_aborted = 1;
        }
        if (!client_aborted && is_responses) {
            if (q4_emit_responses_lifecycle_sse(fd, req_id, sv->model_id, created) < 0) {
                client_aborted = 1;
            }
        } else if (!client_aborted && !is_responses) {
            Buf r0 = {0};
            buf_adds(&r0, "{\"id\":");
            buf_add_json_str(&r0, req_id, strlen(req_id));
            buf_addf(&r0, ",\"object\":\"chat.completion.chunk\",\"created\":%" PRId64 ",\"model\":", created);
            buf_add_json_str(&r0, sv->model_id, strlen(sv->model_id));
            buf_adds(&r0, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}");
            if (send_sse_event(fd, NULL, r0.data) < 0) {
                ps_batch_cancel(sv->batch_sched, ticket);
                client_aborted = 1;
            }
            buf_free(&r0);
        }
    }

    Qwen4StreamParser sp;
    int disable_tool_parse = (!has_tools || tc_mode == Q4_TC_NONE_MODE) ? 1 : 0;
    int parse_mode = qwen4_parse_mode_for_effort(pp->effort_code) + (disable_tool_parse ? QWEN4_PARSE_NO_TOOLS : 0);
    qwen4_stream_parser_init(&sp, parse_mode, tools_buf->data, tools_buf->len);

    int32_t *gen_ids = (int32_t *)malloc(((size_t)max_tok + 16u) * sizeof(int32_t));
    int n_gen = 0, reasoning_toks = 0, tool_idx = 0, hit_stop = 0, hit_repeat_loop = 0, exec_err = 0, cached_toks = 0;
    int token_id_closed_think = (pp->effort_code == QWEN4_EFFORT_OFF) ? 1 : 0;
    int def_rep_abort     = (qwen4_session_active_cartridge_id(sv->sess) != NULL) ? 1 : 0;
    int repeat_loop_abort = js_get_bool(body, end, "repeat_loop_abort", def_rep_abort);
    int repeat_ngram_k    = (int)js_get_num(body, end, "repeat_ngram_k", 8.0);
    int repeat_ngram_min  = (int)js_get_num(body, end, "repeat_ngram_min", 6.0);
    if (repeat_ngram_k < 4) repeat_ngram_k = 4;
    if (repeat_ngram_k > 32) repeat_ngram_k = 32;
    if (repeat_ngram_min < 3) repeat_ngram_min = 3;
    if (repeat_ngram_min > 16) repeat_ngram_min = 16;
    double ttft_ms = 0.0, prefill_ms = 0.0, t_dec0 = 0.0;
    int64_t prev_ev_ns = 0;
    Buf full_reason = {0}, full_content = {0}, full_tools = {0};
    char perr[256] = {0};

    while (!client_aborted) {
        PsBatchEvent ev;
        int wrc = ps_batch_wait_event(sv->batch_sched, ticket, &ev, 2);
        if (wrc == 0) {
            if (q4_sock_disconnected(fd)) {
                ps_batch_cancel(sv->batch_sched, ticket);
                client_aborted = 1;
                break;
            }
            continue;
        }
        if (wrc < 0) { client_aborted = 1; break; }
        if (pf_acct) {
            q4_atomic_add_i64(&sv->prefill_queue_toks, -(int64_t)pp->n_ids);
            pf_acct = 0;
        }
        cached_toks = ev.cached_tokens;
        if (t_dec0 == 0.0 && ev.first_token_ns > 0) {
            ttft_ms = (double)(ev.first_token_ns - ev.enqueue_ns) * 1e-6;
            prefill_ms = ttft_ms;
            t_dec0 = now_ms();
            q4_metrics_obs_ttft_ms(sv, ttft_ms);
        }
        if (ev.finish == PS_FINISH_ABORT) { client_aborted = 1; break; }
        if (ev.finish == PS_FINISH_ERROR) { exec_err = 1; break; }

        if (ev.token_id >= 0 && !qwen4_tokenizer_is_stop(tok, ev.token_id) && n_gen < max_tok) {
            if (prev_ev_ns > 0 && ev.event_ns >= prev_ev_ns) {
                q4_metrics_obs_itl_ms(sv, (double)(ev.event_ns - prev_ev_ns) * 1e-6);
            }
            if (ev.event_ns > 0) prev_ev_ns = ev.event_ns;
            int phase_before_ev = (int)sp.phase;
            if (phase_before_ev == 1 && ev.token_id == QWEN4_TOK_THINK_CLOSE) token_id_closed_think = 1;
            gen_ids[n_gen++] = ev.token_id;
            Qwen4ParseDelta d = {0};
            qwen4_stream_parser_push_token(&sp, tok, ev.token_id, &d, perr, sizeof(perr));
            record_parsed_delta(&d, (int)sp.phase, seq, is_responses ? req_id : NULL, tool_idx, &reasoning_toks, &full_reason, &full_content, &full_tools);
            if (stream) {
                int er = is_responses ? emit_resp_sse_delta_ex(fd, req_id, &d, &tool_idx, wire_v2)
                                      : emit_chat_sse_delta_ex(fd, req_id, sv->model_id, created, &d, &tool_idx, wire_v2);
                if (er < 0 || q4_sock_disconnected(fd)) {
                    ps_batch_cancel(sv->batch_sched, ticket);
                    client_aborted = 1;
                    break;
                }
            } else {
                tool_idx += (int)d.n_calls;
            }
#ifdef QWEN4_HAS_COAX_BUNDLE
            if (repeat_loop_abort && n_gen >= repeat_ngram_min) {
                coax_rv_s32 grv = { gen_ids, (int64_t)n_gen };
                if (q4_repeat_ngram_loop_detect(grv, (int64_t)repeat_ngram_k, (int64_t)repeat_ngram_min)) {
                    hit_repeat_loop = 1;
                    ps_batch_cancel(sv->batch_sched, ticket);
                    break;
                }
            }
#endif
        }
        if (ev.finish == PS_FINISH_STOP) {
            if (max_tok > 0) {
                hit_stop = 1;
                int32_t st_tok = (ev.token_id >= 0 && qwen4_tokenizer_is_stop(tok, ev.token_id))
                                     ? ev.token_id
                                     : tok->eos_id;
                if (q4_push_stop_delta(fd, stream, is_responses, wire_v2, &sp, tok, st_tok,
                                       req_id, sv->model_id, created, &tool_idx,
                                       &full_reason, &full_content) < 0) {
                    client_aborted = 1;
                }
            }
            break;
        }
        if (ev.finish != PS_FINISH_NONE) break;
        if (n_gen >= max_tok) {
            ps_batch_cancel(sv->batch_sched, ticket);
            break;
        }
    }

    if (pf_acct) q4_atomic_add_i64(&sv->prefill_queue_toks, -(int64_t)pp->n_ids);
    ps_batch_ticket_release(sv->batch_sched, ticket);
    PsExecSpan batch_exec_spans[PS_EXEC_MAX_CALLS_PER_TURN];
    int n_batch_exec_spans = 0;
    int b_dev_toks = 0, b_host_toks = 0, b_l3_toks = 0, b_retr = 0;
    q4_mutex_lock(&sv->mu);
    if (sv->req_cache_ring[rtag & 127u].tag == rtag) {
        b_dev_toks  = sv->req_cache_ring[rtag & 127u].device_toks;
        b_host_toks = sv->req_cache_ring[rtag & 127u].host_toks;
        b_l3_toks   = sv->req_cache_ring[rtag & 127u].l3_toks;
        b_retr      = sv->req_cache_ring[rtag & 127u].retractions;
    }
    if (exec_vm_en && sv->req_exec_ring[rtag & 127u].tag == rtag) {
        n_batch_exec_spans = sv->req_exec_ring[rtag & 127u].n_spans;
        if (n_batch_exec_spans > PS_EXEC_MAX_CALLS_PER_TURN) n_batch_exec_spans = PS_EXEC_MAX_CALLS_PER_TURN;
        if (n_batch_exec_spans > 0) {
            memcpy(batch_exec_spans, sv->req_exec_ring[rtag & 127u].spans,
                   (size_t)n_batch_exec_spans * sizeof(PsExecSpan));
        }
    }
    q4_mutex_unlock(&sv->mu);
    {
        int hit = cached_toks > 0 ? (cached_toks > pp->n_ids ? pp->n_ids : cached_toks) : 0;
        int miss = pp->n_ids - hit;
        if (miss > 0) q4_atomic_add_i64(&sv->prom.prefix_toks_miss, (int64_t)miss);
    }
    q4_metrics_obs_osl(sv, n_gen);
    q4_metrics_obs_e2e_ms(sv, now_ms() - t_req_start);

    if (exec_err) {
#ifdef __APPLE__
        if (pm_is_queue_poisoned()) {
            q4_mutex_lock(&sv->mu);
            if (pm_is_queue_poisoned()) (void)pm_recover_queue();
            q4_mutex_unlock(&sv->mu);
        }
#endif
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX);
        if (stream) {
            q4_emit_sse_failed(fd, is_responses, req_id, "batched slot execution failed");
        }
        else send_error_json(fd, 500, "Internal Server Error", "batched slot execution failed");
        qwen4_stream_parser_free(&sp);
        buf_free(&full_reason); buf_free(&full_content); buf_free(&full_tools); free(gen_ids);
        return;
    }

    if (!client_aborted && max_tok > 0) {
        Qwen4ParseDelta dfin = {0};
        qwen4_stream_parser_finish(&sp, &dfin, perr, sizeof(perr));
        record_parsed_delta(&dfin, (int)sp.phase, seq, is_responses ? req_id : NULL, tool_idx, &reasoning_toks, &full_reason, &full_content, &full_tools);
        if (stream) {
            int er = is_responses ? emit_resp_sse_delta_ex(fd, req_id, &dfin, &tool_idx, wire_v2)
                                  : emit_chat_sse_delta_ex(fd, req_id, sv->model_id, created, &dfin, &tool_idx, wire_v2);
            if (er < 0) client_aborted = 1;
        } else {
            tool_idx += (int)dfin.n_calls;
        }
    }
    if (client_aborted) {
        if (stream) (void)q4_async_sse_finish_and_stop(fd, 0);
        q4_atomic_add_i64(&sv->aborted_requests, 1);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_ABORTED);
    } else {
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_2XX);
    }

    double decode_ms = (t_dec0 > 0.0) ? (now_ms() - t_dec0) : 0.0;
    double tok_per_s = (decode_ms > 0.0 && n_gen > 1) ? ((double)(n_gen - 1) * 1000.0 / decode_ms) : 0.0;
    if (!client_aborted && tok_per_s > 0.0 && sv->max_slots <= 1) {
        q4_atomic_store_i64(&sv->last_c1_milli_tok_s, (int64_t)llround(tok_per_s * 1000.0));
    }
    const char *finish_reason = client_aborted ? "aborted"
                              : (hit_repeat_loop ? "repeat_loop"
                              : ((tool_idx > 0) ? "tool_calls" : (hit_stop ? "stop" : "length")));
    const char *stop_reason_val = client_aborted ? "aborted"
                                : (hit_repeat_loop ? "repeat_loop"
                                : ((tool_idx > 0) ? "tool_calls" : (hit_stop ? "eos" : "max_tokens")));
    int has_nonws_content = (full_content.len > 0 && !is_ascii_ws_only(full_content.data, full_content.len));

    write_capture_trace_line(sv, req_id, hdr, hdr_len, body, end, is_responses,
                             pp->effort_code, tc_mode, finish_reason, client_aborted,
                             pp->ids, pp->n_ids, cached_toks, gen_ids, NULL, NULL, n_gen, reasoning_toks);
    if (!client_aborted) {
        Buf resp_out_items = {0};
        if (is_responses) {
            q4_commit_stored_response(sv, tok, req_id, req_tc->salt_id, resp_ex, tools_buf, pp,
                                      0, preserve_thinking, &full_reason, &full_content,
                                      has_nonws_content, &full_tools, tool_idx, max_tok, &resp_out_items);
        }
        Buf usage_json = {0}, meta_json = {0}, metrics_json = {0}, pstel_json = {0};
        q4_format_usage_and_meta_json(sv, &usage_json, &meta_json, is_responses,
                                      pp->n_ids, n_gen, reasoning_toks,
                                      cached_toks, b_dev_toks, b_host_toks, b_l3_toks, b_retr);
        buf_addf(&metrics_json,
                 "{\"ttftMs\":%.2f,\"prefillMs\":%.2f,\"decodeMs\":%.2f,\"decodeTokPerSec\":%.2f,"
                 "\"mtpActive\":false,\"draftK\":0,\"avgAccept\":0.000,\"xmlSkippedTokens\":0,\"visionTokens\":0,\"maxSlots\":%d}",
                 ttft_ms, prefill_ms, decode_ms, tok_per_s, sv->max_slots);
        buf_addf(&pstel_json,
                 "{\"stop_reason\":\"%s\",\"token_id_closed_think\":%s,\"think_close_forced\":false,"
                 "\"think_close_token_id\":%d,\"cartridge_active\":false,\"cartridge_id\":null,"
                 "\"dropped_route_mass\":{\"prefill_mean\":0.000000,\"prefill_p95\":0.000000,"
                 "\"early_think_mean\":0.000000,\"max_layer\":0.000000,\"prefill_tokens\":%d,\"early_think_tokens\":%d}}",
                 stop_reason_val,
                 token_id_closed_think ? "true" : "false",
                 (int)QWEN4_TOK_THINK_CLOSE,
                 pp->n_ids,
                 n_gen < 64 ? n_gen : 64);
        if (stream) {
            if (wire_v2) {
                if (b_retr > 0) {
                    (void)send_oa_decoder_harness(fd, 3, "gdn_rollback", b_retr, "slot_retraction");
                }
                for (int ei = 0; ei < n_batch_exec_spans; ei++) {
                    if (batch_exec_spans[ei].valid) {
                        int eok = (batch_exec_spans[ei].trap == PS_EXEC_TRAP_OK && batch_exec_spans[ei].exit_code == 0);
                        (void)send_oa_decoder_exec_vm(fd, batch_exec_spans[ei].call_index, eok);
                    }
                }
            }
            Buf fin = {0};
            if (is_responses) {
                buf_adds(&fin, "{\"type\":\"response.completed\",\"response\":{\"id\":");
                buf_add_json_str(&fin, req_id, strlen(req_id));
                buf_adds(&fin, ",\"object\":\"response\",\"status\":\"completed\",\"model\":");
                buf_add_json_str(&fin, sv->model_id, strlen(sv->model_id));
                buf_addf(&fin, ",\"store\":%s,\"output\":%s,\"stop_reason\":\"%s\",\"usage\":%s,\"meta_info\":%s,\"psionic_metrics\":%s,\"psionic_telemetry\":%s",
                         (resp_ex && resp_ex->will_store && !sv->zdr_mode) ? "true" : "false",
                         (max_tok == 0 || !resp_out_items.data) ? "[]" : resp_out_items.data,
                         stop_reason_val,
                         usage_json.data, meta_json.data, metrics_json.data, pstel_json.data);
                q4_exec_append_spans_field(&fin, batch_exec_spans, n_batch_exec_spans, exec_vm_en);
                buf_adds(&fin, "}}");
                send_sse_event(fd, "response.completed", fin.data);
            } else {
                Buf fchk = {0};
                buf_adds(&fchk, "{\"id\":");
                buf_add_json_str(&fchk, req_id, strlen(req_id));
                buf_addf(&fchk, ",\"object\":\"chat.completion.chunk\",\"created\":%" PRId64 ",\"model\":", created);
                buf_add_json_str(&fchk, sv->model_id, strlen(sv->model_id));
                buf_addf(&fchk, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}", finish_reason);
                send_sse_event(fd, NULL, fchk.data);
                buf_free(&fchk);

                buf_adds(&fin, "{\"id\":");
                buf_add_json_str(&fin, req_id, strlen(req_id));
                buf_addf(&fin, ",\"object\":\"chat.completion.chunk\",\"created\":%" PRId64 ",\"model\":", created);
                buf_add_json_str(&fin, sv->model_id, strlen(sv->model_id));
                buf_addf(&fin, ",\"choices\":[],\"stop_reason\":\"%s\",\"usage\":%s,\"meta_info\":%s,\"psionic_metrics\":%s,\"psionic_telemetry\":%s",
                         stop_reason_val, usage_json.data, meta_json.data, metrics_json.data, pstel_json.data);
                q4_exec_append_spans_field(&fin, batch_exec_spans, n_batch_exec_spans, exec_vm_en);
                buf_adds(&fin, "}");
                send_sse_event(fd, NULL, fin.data);
            }
            buf_free(&fin);
            (void)q4_async_sse_finish_and_stop(fd, 1);
        } else {
            Buf out = {0};
            if (is_responses) {
                buf_adds(&out, "{\"id\":");
                buf_add_json_str(&out, req_id, strlen(req_id));
                buf_addf(&out, ",\"object\":\"response\",\"created_at\":%" PRId64 ",\"status\":\"completed\",\"model\":", created);
                buf_add_json_str(&out, sv->model_id, strlen(sv->model_id));
                buf_addf(&out, ",\"store\":%s,\"output\":%s,\"output_text\":",
                         (resp_ex && resp_ex->will_store && !sv->zdr_mode) ? "true" : "false",
                         (max_tok == 0 || !resp_out_items.data) ? "[]" : resp_out_items.data);
                buf_add_json_str(&out, has_nonws_content ? full_content.data : "", has_nonws_content ? full_content.len : 0);
                if (tool_idx > 0) buf_addf(&out, ",\"tool_calls\":[%s]", full_tools.data ? full_tools.data : "");
                buf_addf(&out, ",\"stop_reason\":\"%s\",\"usage\":%s,\"meta_info\":%s,\"psionic_metrics\":%s,\"psionic_telemetry\":%s",
                         stop_reason_val, usage_json.data, meta_json.data, metrics_json.data, pstel_json.data);
                q4_exec_append_spans_field(&out, batch_exec_spans, n_batch_exec_spans, exec_vm_en);
                buf_adds(&out, "}");
            } else {
                buf_adds(&out, "{\"id\":");
                buf_add_json_str(&out, req_id, strlen(req_id));
                buf_addf(&out, ",\"object\":\"chat.completion\",\"created\":%" PRId64 ",\"model\":", created);
                buf_add_json_str(&out, sv->model_id, strlen(sv->model_id));
                buf_adds(&out, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
                if (has_nonws_content || tool_idx == 0) buf_add_json_str(&out, full_content.data ? full_content.data : "", full_content.len);
                else buf_adds(&out, "null");
                if (full_reason.len > 0) {
                    buf_adds(&out, ",\"reasoning_content\":");
                    buf_add_json_str(&out, full_reason.data, full_reason.len);
                }
                if (tool_idx > 0) buf_addf(&out, ",\"tool_calls\":[%s]", full_tools.data ? full_tools.data : "");
                buf_addf(&out, "},\"finish_reason\":\"%s\"}],\"stop_reason\":\"%s\",\"usage\":%s,\"meta_info\":%s,\"psionic_metrics\":%s,\"psionic_telemetry\":%s",
                         finish_reason, stop_reason_val, usage_json.data, meta_json.data, metrics_json.data, pstel_json.data);
                q4_exec_append_spans_field(&out, batch_exec_spans, n_batch_exec_spans, exec_vm_en);
                buf_adds(&out, "}");
            }
            send_json_resp_ex(fd, 200, "OK", wire_v2 ? "X-Psionic-Wire: v2\r\n" : NULL, out.data, out.len);
            buf_free(&out);
        }
        buf_free(&resp_out_items);
        buf_free(&usage_json);
        buf_free(&meta_json);
        buf_free(&metrics_json);
        buf_free(&pstel_json);
    }
    qwen4_stream_parser_free(&sp);
    buf_free(&full_reason); buf_free(&full_content); buf_free(&full_tools); free(gen_ids);
}
#endif /* QWEN4_HAS_BATCH_SCHEDULER */

/* ---- Mode S2 Partial-Layer GPU Split (`HSM1`) Client & Stage Handlers ---- */

static int q4_parse_hsm1_url(const char *url, char *host_out, size_t host_cap,
                             int *port_out, char *path_out, size_t path_cap) {
    if (!url || !url[0] || !host_out || host_cap < 4 || !port_out || !path_out || path_cap < 32) return -1;
    const char *p = url;
    if (strncmp(p, "http://", 7) == 0) p += 7;
    else if (strncmp(p, "https://", 8) == 0) return -1;

    const char *slash = strchr(p, '/');
    const char *authority_end = slash ? slash : (p + strlen(p));
    if (authority_end <= p) return -1;

    const char *host_beg = p;
    const char *host_end = authority_end;
    int port = 80;
    if (*p == '[') {
        const char *rb = memchr(p, ']', (size_t)(authority_end - p));
        if (!rb) return -1;
        host_beg = p + 1;
        host_end = rb;
        if (rb + 1 < authority_end && *(rb + 1) == ':') {
            port = atoi(rb + 2);
        }
    } else {
        const char *colon = memchr(p, ':', (size_t)(authority_end - p));
        if (colon) {
            host_end = colon;
            port = atoi(colon + 1);
        }
    }
    size_t hlen = (size_t)(host_end - host_beg);
    if (hlen == 0 || hlen >= host_cap || port <= 0 || port > 65535) return -1;
    memcpy(host_out, host_beg, hlen);
    host_out[hlen] = '\0';
    *port_out = port;

    if (!slash || strcmp(slash, "/") == 0) {
        snprintf(path_out, path_cap, "/v1/internal/hsm1/forward");
    } else {
        size_t slen = strlen(slash);
        if (slen >= path_cap) return -1;
        if (slash[slen - 1u] == '/') {
            snprintf(path_out, path_cap, "%.*s/v1/internal/hsm1/forward", (int)(slen - 1u), slash);
        } else {
            memcpy(path_out, slash, slen + 1u);
        }
    }
    return 0;
}

static int q4_post_hsm1_stage(const char *next_stage_url,
                              const uint8_t *frame, size_t frame_len,
                              int compute_logits,
                              float *out_logits, int n_vocab,
                              char *out_receipt_hdr, size_t receipt_cap) {
    if (out_receipt_hdr && receipt_cap > 0) out_receipt_hdr[0] = '\0';
    char host[256] = {0}, path[256] = {0}, port_str[16] = {0};
    int port = 0;
    if (q4_parse_hsm1_url(next_stage_url, host, sizeof(host), &port, path, sizeof(path)) != 0) return -1;
    snprintf(port_str, sizeof(port_str), "%d", port);

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *res = NULL;
    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) return -1;

    int sfd = -1;
    for (struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
#ifdef _WIN32
        SOCKET ws = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (ws == INVALID_SOCKET) continue;
        int cand = (int)ws;
#else
        int cand = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (cand < 0) continue;
#endif
        int nd = 1;
        setsockopt(Q4_SOCK(cand), IPPROTO_TCP, TCP_NODELAY, (const char *)&nd, (int)sizeof(nd));
#ifdef _WIN32
        DWORD tmo_ms = 60000;
        setsockopt(Q4_SOCK(cand), SOL_SOCKET, SO_RCVTIMEO, (const char *)&tmo_ms, (int)sizeof(tmo_ms));
        setsockopt(Q4_SOCK(cand), SOL_SOCKET, SO_SNDTIMEO, (const char *)&tmo_ms, (int)sizeof(tmo_ms));
#else
        struct timeval tv;
        tv.tv_sec = 60;
        tv.tv_usec = 0;
        setsockopt(cand, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(cand, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
        if (connect(Q4_SOCK(cand), ai->ai_addr, (int)ai->ai_addrlen) == 0) {
            sfd = cand;
            break;
        }
        q4_sock_close(cand);
    }
    freeaddrinfo(res);
    if (sfd < 0) return -1;

    char req_hdr[768];
    int hn = snprintf(req_hdr, sizeof(req_hdr),
                      "POST %s HTTP/1.1\r\n"
                      "Host: %s:%d\r\n"
                      "Content-Type: application/octet-stream\r\n"
                      "X-Psionic-Compute-Logits: %d\r\n"
                      "Content-Length: %zu\r\n"
                      "Connection: close\r\n\r\n",
                      path, host, port, compute_logits ? 1 : 0, frame_len);
    if (hn < 0 || (size_t)hn >= sizeof(req_hdr) ||
        write_all(sfd, req_hdr, (size_t)hn) != 0 ||
        write_all(sfd, frame, frame_len) != 0) {
        q4_sock_close(sfd);
        return -1;
    }

    Buf rb = {0};
    char tmp[16384];
    size_t rhdr_end = 0;
    while (rhdr_end == 0 && rb.len < (32u * 1024u * 1024u)) {
#ifdef _WIN32
        int n = recv(Q4_SOCK(sfd), tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = recv(sfd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) { buf_free(&rb); q4_sock_close(sfd); return -1; }
        if (buf_add(&rb, tmp, (size_t)n) != 0) { buf_free(&rb); q4_sock_close(sfd); return -1; }
        const char *sep = strstr(rb.data, "\r\n\r\n");
        if (sep) rhdr_end = (size_t)(sep - rb.data) + 4u;
    }
    if (rhdr_end == 0) {
        buf_free(&rb);
        q4_sock_close(sfd);
        return -1;
    }
    int status_code = 0;
    if (sscanf(rb.data, "HTTP/%*d.%*d %d", &status_code) != 1 || status_code != 200) {
        buf_free(&rb);
        q4_sock_close(sfd);
        return -1;
    }
    if (out_receipt_hdr && receipt_cap > 0) {
        (void)psionic_extract_http_header(rb.data, rhdr_end, "X-Psionic-Hsm-Receipt", out_receipt_hdr, receipt_cap);
    }
    size_t rclen = parse_content_length(rb.data, rhdr_end);
    if (rclen > (32u * 1024u * 1024u)) {
        buf_free(&rb);
        q4_sock_close(sfd);
        return -1;
    }
    while (rb.len < rhdr_end + rclen) {
#ifdef _WIN32
        int n = recv(Q4_SOCK(sfd), tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = recv(sfd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) { buf_free(&rb); q4_sock_close(sfd); return -1; }
        if (buf_add(&rb, tmp, (size_t)n) != 0) { buf_free(&rb); q4_sock_close(sfd); return -1; }
    }
    q4_sock_close(sfd);

    if (compute_logits) {
        size_t want_bytes = (size_t)n_vocab * sizeof(float);
        if (!out_logits || n_vocab <= 0 || rclen != want_bytes) {
            buf_free(&rb);
            return -1;
        }
        memcpy(out_logits, rb.data + rhdr_end, want_bytes);
    }
    buf_free(&rb);
    return 0;
}

static int q4_exec_prefill(ServerState *sv, const int32_t *ids, int n_ids,
                           int compute_last_logits, uint64_t req_id) {
    if (!sv || !sv->sess) return -1;
    q4_corpus_poll_commit_locked(sv);
    if (sv->next_stage_url[0] == '\0') {
        int prc = qwen4_prefill(sv->sess, ids, n_ids, compute_last_logits);
        if (prc == 0) q4_atomic_add_i64(&sv->gpu_step_heartbeat, 1);
        return prc;
    }
    if (!ids || n_ids <= 0) return -1;
    int hc_dim = qwen4_session_hc_dim(sv->sess);
    int n_vocab = qwen4_session_vocab_size(sv->sess);
    if (hc_dim <= 0 || hc_dim > 32768 || n_vocab <= 0) return -1;

    uint32_t tgen = sv->topology_gen ? sv->topology_gen : 1u;
    int next_layer = (sv->layer_end > 0) ? sv->layer_end : qwen4_session_n_layers(sv->sess);
    size_t max_rows = 64u;
    size_t res_cap_floats = max_rows * (size_t)hc_dim;
    size_t frame_cap = 48u + res_cap_floats * sizeof(float) + 4u;

    float *res_buf = (float *)malloc(res_cap_floats * sizeof(float));
    uint8_t *frame_buf = (uint8_t *)malloc(frame_cap);
    float *ext_logits = compute_last_logits ? (float *)malloc((size_t)n_vocab * sizeof(float)) : NULL;
    if (!res_buf || !frame_buf || (compute_last_logits && !ext_logits)) {
        free(res_buf);
        free(frame_buf);
        free(ext_logits);
        return -1;
    }

    int rc = 0;
    for (int off = 0; off < n_ids; off += 64) {
        int chunk = n_ids - off;
        if (chunk > 64) chunk = 64;
        int is_last = (off + chunk == n_ids) ? 1 : 0;
        int want_lg = (is_last && compute_last_logits) ? 1 : 0;
        int seq_pos = qwen4_session_pos(sv->sess);

        if (qwen4_forward_stage(sv->sess, ids + off, NULL, seq_pos, chunk, 0, res_buf) != 0) {
            rc = -1;
            break;
        }

        coax_t_HsmFrameHeader fh;
        memset(&fh, 0, sizeof(fh));
        fh.topology_gen = tgen;
        fh.seq_pos = (int64_t)seq_pos;
        fh.req_id = req_id ? req_id : 1ULL;
        fh.stage_from = (int64_t)sv->stage_index;
        fh.stage_to = (int64_t)(sv->stage_index + 1);
        fh.layer_next = (int64_t)next_layer;
        fh.rows = (int64_t)chunk;
        fh.hidden_dim = (int64_t)hc_dim;
        fh.kv_dim = 0;

        float dummy_kv = 0.0f;
        coax_v_f32 c_res = { res_buf, (int64_t)chunk * (int64_t)hc_dim };
        coax_v_f32 c_kv  = { &dummy_kv, 0 };
        coax_v_u8  c_out = { frame_buf, (int64_t)frame_cap };
        int64_t flen = hsm_frame_encode(fh, c_res, c_kv, c_out);
        if (flen <= 0) {
            rc = -1;
            break;
        }
        if (q4_post_hsm1_stage(sv->next_stage_url, frame_buf, (size_t)flen,
                               want_lg, want_lg ? ext_logits : NULL, n_vocab, NULL, 0) != 0) {
            rc = -1;
            break;
        }
        if (want_lg) {
            if (qwen4_set_external_logits(sv->sess, ext_logits, n_vocab) != 0) {
                rc = -1;
                break;
            }
        }
        q4_atomic_add_i64(&sv->gpu_step_heartbeat, 1);
    }

    free(res_buf);
    free(frame_buf);
    free(ext_logits);
    return rc;
}

static int q4_exec_step(ServerState *sv, int32_t tok, int compute_logits, uint64_t req_id) {
    if (!sv || !sv->sess) return -1;
    if (sv->next_stage_url[0] == '\0') {
        int src = qwen4_step(sv->sess, tok, compute_logits);
        if (src == 0) q4_atomic_add_i64(&sv->gpu_step_heartbeat, 1);
        return src;
    }
    return q4_exec_prefill(sv, &tok, 1, compute_logits, req_id);
}

static uint32_t q4_read_le32_raw(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void handle_hsm1_forward(ServerState *sv, int fd,
                                const char *hdr, size_t hdr_len,
                                const uint8_t *body, size_t body_len) {
    if (!sv || !sv->sess) {
        send_error_json(fd, 503, "Service Unavailable", "session not initialized");
        return;
    }
    char cl_hdr[32] = {0};
    int want_logits = 0;
    if (hdr && hdr_len > 0 && psionic_extract_http_header(hdr, hdr_len, "X-Psionic-Compute-Logits", cl_hdr, sizeof(cl_hdr))) {
        want_logits = (atoi(cl_hdr) != 0) ? 1 : 0;
    }

    q4_mutex_lock(&sv->mu);
    q4_atomic_store_int(&sv->sv_mu_held, 1);
    q4_atomic_store_int(&sv->engine_busy, 1);

    int hc_dim = qwen4_session_hc_dim(sv->sess);
    int n_vocab = qwen4_session_vocab_size(sv->sess);
    uint32_t tgen = sv->topology_gen ? sv->topology_gen : 1u;
    int exp_stage = sv->stage_index;
    int exp_layer = sv->layer_start;

    if (hc_dim <= 0 || hc_dim > 32768 || n_vocab <= 0) {
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        send_error_json(fd, 500, "Internal Server Error", "invalid session geometry");
        return;
    }

    /* Reset stage-local KV/GDN state when an authenticated turn begins at seq_pos == 0 */
    if (body && body_len >= 52u &&
        q4_read_le32_raw(body + 0) == 0x314D5348u &&
        q4_read_le32_raw(body + 4) == 1u &&
        q4_read_le32_raw(body + 8) == tgen &&
        q4_read_le32_raw(body + 12) == 0u &&
        (int)q4_read_le32_raw(body + 28) == exp_stage &&
        (int)q4_read_le32_raw(body + 32) == exp_layer &&
        qwen4_session_pos(sv->sess) != 0) {
        qwen4_session_reset(sv->sess);
    }

    int cur_pos = qwen4_session_pos(sv->sess);
    size_t max_floats = 64u * (size_t)hc_dim;
    float *in_res = (float *)malloc(max_floats * sizeof(float));
    float *out_res = (float *)malloc(max_floats * sizeof(float));
    if (!in_res || !out_res) {
        free(in_res);
        free(out_res);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        send_error_json(fd, 500, "Internal Server Error", "out of memory");
        return;
    }

    float dummy_kv = 0.0f;
    coax_v_u8  c_frame = { (uint8_t *)(uintptr_t)body, (int64_t)body_len };
    coax_v_f32 c_in    = { in_res, (int64_t)max_floats };
    coax_v_f32 c_kv    = { &dummy_kv, 0 };
    coax_t_HsmFrameHeader dec = hsm_frame_decode(
        c_frame, tgen, (int64_t)exp_stage, (int64_t)exp_layer,
        (int64_t)cur_pos, (int64_t)hc_dim, 0, c_in, c_kv);

    if (dec.status != 0) {
        free(in_res);
        free(out_res);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        int http_st = (dec.status == 3 || dec.status == 4) ? 409 : 400;
        send_error_json(fd, http_st, (http_st == 409) ? "Conflict" : "Bad Request", "HSM1 frame rejected");
        return;
    }

    int is_final_stage = (sv->next_stage_url[0] == '\0') ? 1 : 0;
    int stage_rc = qwen4_forward_stage(
        sv->sess, NULL, in_res, (int)dec.seq_pos, (int)dec.rows,
        is_final_stage ? want_logits : 0, out_res);
    if (stage_rc != 0) {
        q4_recover_slot_after_gpu_error_locked(sv, sv->sess);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX);
        free(in_res);
        free(out_res);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        send_error_json(fd, 500, "Internal Server Error", "qwen4_forward_stage failed");
        return;
    }
    q4_atomic_add_i64(&sv->gpu_step_heartbeat, 1);

    int64_t n_el = dec.rows * (int64_t)hc_dim;
    int64_t wb = qwen4_allocated_bytes(sv->sess);
    if (wb <= 0) wb = 1;
    coax_v_f32 c_rin  = { in_res, n_el };
    coax_v_f32 c_rout = { out_res, n_el };
    coax_t_HsmStageReceipt rcpt = hsm_build_stage_receipt(
        (int64_t)sv->stage_index, (int64_t)tgen, dec.req_id, dec.seq_pos,
        wb, 0, c_rin, c_rout);

    char in_hex[65] = {0}, out_hex[65] = {0}, extra_hdr[384] = {0};
    if (rcpt.valid) {
        for (int i = 0; i < 32; i++) {
            snprintf(in_hex + i * 2, 3, "%02x", rcpt.input_sha256.e[i]);
            snprintf(out_hex + i * 2, 3, "%02x", rcpt.output_sha256.e[i]);
        }
        snprintf(extra_hdr, sizeof(extra_hdr),
                 "X-Psionic-Hsm-Receipt: stage=%d;gen=%u;pos=%d;in=%s;out=%s\r\n",
                 sv->stage_index, tgen, (int)dec.seq_pos, in_hex, out_hex);
    }

    float *resp_logits = want_logits ? (float *)malloc((size_t)n_vocab * sizeof(float)) : NULL;
    if (want_logits && !resp_logits) {
        free(in_res);
        free(out_res);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        send_error_json(fd, 500, "Internal Server Error", "out of memory");
        return;
    }

    if (!is_final_stage) {
        int next_layer = (sv->layer_end > 0) ? sv->layer_end : qwen4_session_n_layers(sv->sess);
        size_t fcap = 48u + (size_t)n_el * sizeof(float) + 4u;
        uint8_t *fbuf = (uint8_t *)malloc(fcap);
        coax_t_HsmFrameHeader nh;
        memset(&nh, 0, sizeof(nh));
        nh.topology_gen = tgen;
        nh.seq_pos = dec.seq_pos;
        nh.req_id = dec.req_id;
        nh.stage_from = (int64_t)sv->stage_index;
        nh.stage_to = (int64_t)(sv->stage_index + 1);
        nh.layer_next = (int64_t)next_layer;
        nh.rows = dec.rows;
        nh.hidden_dim = (int64_t)hc_dim;
        nh.kv_dim = 0;
        coax_v_u8 c_fout = { fbuf, (int64_t)fcap };
        int64_t flen = fbuf ? hsm_frame_encode(nh, c_rout, c_kv, c_fout) : 0;
        int fwd_rc = (flen > 0)
            ? q4_post_hsm1_stage(sv->next_stage_url, fbuf, (size_t)flen,
                                 want_logits, resp_logits, n_vocab, NULL, 0)
            : -1;
        free(fbuf);
        free(in_res);
        free(out_res);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        if (fwd_rc != 0) {
            free(resp_logits);
            send_error_json(fd, 502, "Bad Gateway", "downstream HSM1 stage failed");
            return;
        }
    } else {
        if (want_logits) {
            const float *lg = qwen4_logits(sv->sess);
            if (!lg) {
                free(resp_logits);
                free(in_res);
                free(out_res);
                q4_atomic_store_int(&sv->engine_busy, 0);
                q4_atomic_store_int(&sv->sv_mu_held, 0);
                q4_mutex_unlock(&sv->mu);
                send_error_json(fd, 500, "Internal Server Error", "missing stage logits");
                return;
            }
            memcpy(resp_logits, lg, (size_t)n_vocab * sizeof(float));
        }
        free(in_res);
        free(out_res);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
    }

    if (want_logits) {
        (void)send_bin_resp_ex(fd, 200, "OK", extra_hdr[0] ? extra_hdr : NULL,
                               resp_logits, (size_t)n_vocab * sizeof(float));
    } else {
        (void)send_json_resp_ex(fd, 200, "OK", extra_hdr[0] ? extra_hdr : NULL, "{}", 2u);
    }
    free(resp_logits);
}

static void handle_inference(ServerState *sv, int fd,
                             const char *hdr, size_t hdr_len,
                             const char *body, size_t body_len, int is_responses) {
    const char *end = body + body_len;
    int fail_fast = request_wants_fail_fast(sv, hdr, hdr_len, body, end);
    if (fail_fast && sv->max_slots <= 1 && q4_atomic_load_int(&sv->engine_busy)) {
        if (!q4_mutex_trylock(&sv->mu)) {
            q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX);
            send_busy_503(fd);
            return;
        }
        q4_mutex_unlock(&sv->mu);
    }

    int stream = js_get_bool(body, end, "stream", 0);
    int cache_prompt = js_get_bool(body, end, "cache_prompt", 1);
    if (sv->next_stage_url[0] != '\0') cache_prompt = 0;
    /* OpenAI Chat Completions & Responses default parallel_tool_calls=true so XML
       scaffold skip never force-injects <|im_end|> mid-batch (#14785). */
    int parallel_tool_calls = js_get_bool(body, end, "parallel_tool_calls", 1);
    int enable_xml_skip = js_get_bool(body, end, "xml_skip", 1);
    int default_exec_vm = (sv->enable_exec_vm || (sv->exec_modules_dir && sv->exec_modules_dir[0])) ? 1 : 0;
    int exec_vm_en = js_get_bool(body, end, "exec_vm", default_exec_vm);
    int exec_vm_fuel = (int)js_get_num(body, end, "exec_vm_fuel_max",
                                       (double)(sv->exec_vm_fuel_max > 0 ? sv->exec_vm_fuel_max : PS_EXEC_DEFAULT_FUEL_MAX));
    int exec_vm_calls = (int)js_get_num(body, end, "exec_vm_max_calls",
                                        (double)(sv->exec_vm_max_calls > 0 ? sv->exec_vm_max_calls : PS_EXEC_MAX_CALLS_PER_TURN));
    if (exec_vm_fuel < 1) exec_vm_fuel = 1;
    if (sv->exec_vm_fuel_max > 0 && exec_vm_fuel > sv->exec_vm_fuel_max) exec_vm_fuel = sv->exec_vm_fuel_max;
    if (exec_vm_fuel > PS_EXEC_HARD_FUEL_MAX) exec_vm_fuel = PS_EXEC_HARD_FUEL_MAX;
    if (exec_vm_calls < 1) exec_vm_calls = 1;
    if (sv->exec_vm_max_calls > 0 && exec_vm_calls > sv->exec_vm_max_calls) exec_vm_calls = sv->exec_vm_max_calls;
    if (exec_vm_calls > PS_EXEC_MAX_CALLS_PER_TURN) exec_vm_calls = PS_EXEC_MAX_CALLS_PER_TURN;
    int max_tok = 512;
    {
        const char *mk_keys[4] = { "max_new_tokens", "max_completion_tokens", "max_output_tokens", "max_tokens" };
        int found_mk = 0;
        for (int ki = 0; ki < 4; ki++) {
            const char *v0 = NULL, *v1 = NULL;
            if (js_obj_get(body, end, mk_keys[ki], &v0, &v1) &&
                !(v1 - v0 == 4 && memcmp(v0, "null", 4) == 0)) {
                double mv = js_get_num(body, end, mk_keys[ki], -999999.0);
                if (!isfinite(mv) || mv < 0.0) {
                    q4_metrics_inc_req(sv, Q4_REQ_STATUS_4XX);
                    send_error_json(fd, 400, "Bad Request", "max_new_tokens / max_tokens must be >= 0");
                    return;
                }
                if (!found_mk) {
                    max_tok = (mv > 1048576.0) ? 1048576 : (int)mv;
                    found_mk = 1;
                }
            }
        }
    }

    Qwen4SampleParams sp_cfg;
    memset(&sp_cfg, 0, sizeof(sp_cfg));
    sp_cfg.temperature = (float)js_get_num(body, end, "temperature", 0.0);
    sp_cfg.top_p = (float)js_get_num(body, end, "top_p", 1.0);
    sp_cfg.top_k = (int)js_get_num(body, end, "top_k", 0.0);
    sp_cfg.presence_penalty = (float)js_get_num(body, end, "presence_penalty", 0.0);
    sp_cfg.frequency_penalty = (float)js_get_num(body, end, "frequency_penalty", 0.0);
    sp_cfg.min_p = (float)js_get_num(body, end, "min_p", 0.0);

    char *dh_str = js_get_str_alloc(body, end, "decoder_harness");
    int dh_req_profile = q4_dh_parse_profile(dh_str);
    free(dh_str);
    Q4DhReqCtx dh_ctx;
    q4_dh_req_init(&dh_ctx, dh_req_profile);

    int draft_k = (int)js_get_num(body, end, "draft_k", (double)sv->default_draft_k);
    int max_dk = qwen4_session_dflash_ready(sv->sess) ? 7 : 6;
    if (draft_k < 0) draft_k = 0;
    if (draft_k > max_dk) draft_k = max_dk;

    const char *seed_v0 = NULL, *seed_v1 = NULL;
    int has_seed = (js_obj_get(body, end, "seed", &seed_v0, &seed_v1) &&
                    !(seed_v1 - seed_v0 == 4 && memcmp(seed_v0, "null", 4) == 0));
    uint64_t seed_val = has_seed ? (uint64_t)(int64_t)js_get_num(body, end, "seed", 0.0) : 0ULL;

    Qwen4ChatOptions copts = qwen4_chat_options_default();
    int cont_final = js_get_bool(body, end, "continue_final_message", 0);
    copts.add_generation_prompt = cont_final ? 0 : 1;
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
    if (copts.enable_thinking == QWEN4_TRI_NONE && (!effort_str || !effort_str[0])) {
        if (strcmp(sv->thinking_control, "none") == 0) copts.enable_thinking = QWEN4_TRI_FALSE;
        else if (strcmp(sv->thinking_control, "always") == 0) copts.enable_thinking = QWEN4_TRI_TRUE;
    }

    Buf msgs_buf = {0}, tools_buf = {0};
    ImageList imgs = {0};
    char err[512] = {0};
    PsionicTenantCtx req_tc;
    q4_derive_request_tenant_ctx(sv, hdr, hdr_len, body, end, &req_tc);
    char resp_id_buf[64] = {0};
    Q4ExpandedResponsesReq resp_ex;
    memset(&resp_ex, 0, sizeof(resp_ex));
    int preserve_thinking_flag = (copts.preserve_thinking != QWEN4_TRI_FALSE) ? 1 : 0;

    if (is_responses) {
        q4_resp_gen_id("resp_", resp_id_buf, sizeof(resp_id_buf));
        if (q4_resp_expand_request(&sv->resp_store, body, end, req_tc.salt_id, wall_epoch_ms(),
                                   resp_id_buf, 0, &resp_ex) != 0) {
            int hst = (resp_ex.http_status > 0) ? resp_ex.http_status : 400;
            const char *hreason = (hst == 404) ? "Not Found" : ((hst >= 500) ? "Internal Server Error" : "Bad Request");
            q4_metrics_inc_req(sv, (hst >= 500) ? Q4_REQ_STATUS_5XX : Q4_REQ_STATUS_4XX);
            send_error_json_code(fd, hst, hreason, resp_ex.err_code, resp_ex.err_param,
                                 resp_ex.err_msg[0] ? resp_ex.err_msg : "invalid responses request");
            q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
            psionic_secure_zero(&req_tc, sizeof(req_tc));
            free(effort_str);
            return;
        }
        if (convert_responses_request_ex(body, end, &resp_ex, &msgs_buf, &tools_buf, &imgs, err, sizeof(err)) != 0) {
            q4_metrics_inc_req(sv, Q4_REQ_STATUS_4XX);
            q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
            psionic_secure_zero(&req_tc, sizeof(req_tc));
            free(effort_str); buf_free(&msgs_buf); buf_free(&tools_buf); image_list_free(&imgs);
            send_error_json(fd, 400, "Bad Request", err[0] ? err : "invalid responses request");
            return;
        }
    } else {
        const char *m0 = NULL, *m1 = NULL;
        if (!js_obj_get(body, end, "messages", &m0, &m1)) {
            psionic_secure_zero(&req_tc, sizeof(req_tc));
            free(effort_str);
            send_error_json(fd, 400, "Bad Request", "missing messages array");
            return;
        }
        if (normalize_chat_messages(m0, m1, &msgs_buf, &imgs, err, sizeof(err)) != 0) {
            psionic_secure_zero(&req_tc, sizeof(req_tc));
            free(effort_str); buf_free(&msgs_buf); image_list_free(&imgs);
            send_error_json(fd, 400, "Bad Request", err[0] ? err : "invalid messages array");
            return;
        }
        /* Sanitize empty tools: [] so summary/title turns omit empty tool scaffolding */
        const char *t0 = NULL, *t1 = NULL;
        if (js_obj_get(body, end, "tools", &t0, &t1)) {
            t0 = js_skip_ws(t0, t1);
            if (t0 < t1 && !(t1 - t0 == 4 && memcmp(t0, "null", 4) == 0)) {
                if (*t0 != '[') {
                    psionic_secure_zero(&req_tc, sizeof(req_tc));
                    free(effort_str); buf_free(&msgs_buf); image_list_free(&imgs);
                    send_error_json(fd, 400, "Bad Request", "tools must be a JSON array");
                    return;
                }
                if (js_array_is_nonempty(t0, t1)) {
                    buf_add(&tools_buf, t0, (size_t)(t1 - t0));
                }
            }
        }
    }

    int has_tools = (tools_buf.len > 0) ? 1 : 0;
    int tc_mode = Q4_TC_AUTO_MODE;
    char tc_fn_name[256] = {0};
    if (parse_request_tool_choice(body, end, tools_buf.data, tools_buf.len, &tc_mode, tc_fn_name, err, sizeof(err)) != 0) {
        q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        free(effort_str); buf_free(&msgs_buf); buf_free(&tools_buf); image_list_free(&imgs);
        send_error_json(fd, 400, "Bad Request", err[0] ? err : "invalid tool_choice");
        return;
    }

    Q4ConstrainedCtx cd_ctx;
    if (q4_cd_parse_request(body, end, tools_buf.data, tools_buf.len, tc_mode, tc_fn_name,
                            parallel_tool_calls, &cd_ctx, sv, err, sizeof(err)) != 0) {
        q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        free(effort_str); buf_free(&msgs_buf); buf_free(&tools_buf); image_list_free(&imgs);
        send_error_json(fd, 400, "Bad Request", err[0] ? err : "invalid constrained decoding parameters");
        return;
    }

    /* Adaptive "auto" reasoning_effort routing via #authority q4_resolve_auto_effort */
    if (effort_str && strcasecmp(effort_str, "auto") == 0) {
        int auto_eff = (int)q4_resolve_auto_effort(has_tools != 0, messages_have_error_signal(msgs_buf.data) != 0);
        if (copts.enable_thinking == QWEN4_TRI_FALSE) auto_eff = 0;
        else if (copts.enable_thinking == QWEN4_TRI_TRUE && auto_eff == 0) auto_eff = 1;
        free(effort_str);
        effort_str = strdup(effort_code_label(auto_eff));
    }
    copts.reasoning_effort = effort_str;

    /* IR6 (#1198): In-place reasoning_effort escalation preserving 100% of resident GDN+QSA prefix cache.
       When `in_place_effort: true` or `anchor_effort` / `X-Psionic-Anchor-Effort` is set, the system
       prompt header stays anchored at `anchor_effort` (default "medium") so tokens 0..N_prev match
       resident LRU slots bit-for-bit, while `<|im_start|>system\nReasoning effort is set to <target>.<|im_end|>\n`
       is spliced right before `<|im_start|>assistant\n<think>` and `pp.effort_code` drives `qwen4_think_budget`. */
    int in_place_effort = (parse_tri_bool(body, end, "in_place_effort") == QWEN4_TRI_TRUE) ? 1 : 0;
    char *anchor_effort = js_get_str_alloc(body, end, "anchor_effort");
    if (!anchor_effort) {
        char anch_hdr[64] = {0};
        if (parse_http_header(hdr, hdr_len, "X-Psionic-Anchor-Effort", anch_hdr, sizeof(anch_hdr)) && anch_hdr[0]) {
            anchor_effort = strdup(anch_hdr);
        } else if (in_place_effort) {
            anchor_effort = strdup("medium");
        }
    }

    /* EPD stage (#1199): decode images, compute `img_key` SHA-256, consult visual LRU cache,
       dispatch cache misses onto `sv->vision_worker`, and tokenize chat segments OUTSIDE `sv->mu`! */
    ParsedVlmTileMeta req_tile_meta = {0};
    if (imgs.count > 0 && parse_vlm_tile_cache_json(body, end, &req_tile_meta, err, sizeof(err)) != 0) {
        q4_cd_free(&cd_ctx);
        q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_4XX);
        send_error_json(fd, 400, "Bad Request", err[0] ? err : "invalid psionic_vlm_tile_cache");
        buf_free(&msgs_buf); buf_free(&tools_buf); image_list_free(&imgs); free(anchor_effort); free(effort_str);
        return;
    }
    PreparedPrompt pp;
    memset(&pp, 0, sizeof(pp));
    int prep_rc = -1;
    if (is_responses && resp_ex.has_prev && resp_ex.delta_is_tool_only &&
        imgs.count == 0 && !sv->chat_template_override_src && (!anchor_effort || !anchor_effort[0])) {
        int32_t *fast_ids = NULL;
        int fast_n = 0, fast_eff = 0;
        if (q4_resp_try_fast_delta_tokens(qwen4_session_tokenizer(sv->sess), &resp_ex,
                                          tools_buf.data, tools_buf.len, &copts,
                                          &fast_ids, &fast_n, &fast_eff) == 0) {
            pp.ids = fast_ids;
            pp.n_ids = fast_n;
            pp.effort_code = fast_eff;
            prep_rc = 0;
            q4_atomic_add_i64(&sv->resp_fast_delta_hits, 1);
        }
    }
    if (prep_rc != 0) {
        prep_rc = build_prepared_prompt_epd_ex(sv, sv->sess, req_tc.salt_id, cache_prompt, &req_tile_meta,
                                               sv->chat_template_override_src, msgs_buf.data, msgs_buf.len,
                                               tools_buf.data, tools_buf.len, &copts, &imgs, &pp, err, sizeof(err));
    }
    parsed_vlm_tile_meta_free(&req_tile_meta);
    if (is_responses) {
        q4_resp_payload_zero_free(&sv->resp_store, &resp_ex.prev_copy);
        buf_free(&resp_ex.delta_input_json);
    }
    if (prep_rc == 0 && anchor_effort && anchor_effort[0] && imgs.count == 0 && cache_prompt &&
        !sv->chat_template_override_src && pp.effort_code != QWEN4_EFFORT_OFF) {
        Qwen4ChatOptions copts_anch = copts;
        copts_anch.enable_thinking = QWEN4_TRI_NONE;
        copts_anch.reasoning_effort = anchor_effort;
        int32_t *anch_ids = NULL, *anch_lab = NULL;
        size_t n_anch = 0;
        int anch_eff = 0;
        const Qwen4Tokenizer *atok = qwen4_session_tokenizer(sv->sess);
        int arc = qwen4_encode_chat_tokens(atok, msgs_buf.data, msgs_buf.len, tools_buf.data, tools_buf.len,
                                           &copts_anch, &anch_ids, &anch_lab, &n_anch, &anch_eff, err, sizeof(err));
        free(anch_lab);
        if (arc != QWEN4_OK || anch_eff == QWEN4_EFFORT_OFF) {
            free(anch_ids);
            prepared_prompt_free(&pp);
            if (!err[0]) snprintf(err, sizeof(err), "invalid anchor_effort (must be low, medium, high, or xhigh)");
            prep_rc = -1;
        } else if (anch_eff != pp.effort_code && has_tools) {
            free(pp.ids);
            pp.ids = anch_ids;
            pp.n_ids = (int)n_anch;
            anch_ids = NULL;
        } else if (anch_eff != pp.effort_code && n_anch > 4 &&
                   anch_ids[n_anch - 1] == QWEN4_TOK_THINK_OPEN) {
            size_t split = 0;
            for (size_t sp_i = n_anch - 1; sp_i > 0; sp_i--) {
                if (anch_ids[sp_i] == QWEN4_TOK_IM_START) { split = sp_i; break; }
            }
            char dir_txt[96];
            snprintf(dir_txt, sizeof(dir_txt), "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n",
                     effort_code_label(pp.effort_code));
            int32_t *dir_ids = NULL;
            size_t n_dir = 0;
            if (split > 0 &&
                qwen4_tokenize_segment_alloc(atok, dir_txt, strlen(dir_txt), 1, &dir_ids, &n_dir) == QWEN4_OK &&
                dir_ids && n_dir > 0) {
                int32_t *spliced = (int32_t *)malloc((n_anch + n_dir) * sizeof(int32_t));
                if (spliced) {
                    size_t tail_n = n_anch - split;
                    memcpy(spliced, anch_ids, split * sizeof(int32_t));
                    memcpy(spliced + split, dir_ids, n_dir * sizeof(int32_t));
                    memcpy(spliced + split + n_dir, anch_ids + split, tail_n * sizeof(int32_t));
                    free(pp.ids);
                    pp.ids = spliced;
                    pp.n_ids = (int)(n_anch + n_dir);
                    pp.canon_ids = anch_ids;
                    pp.n_canon_ids = (int)n_anch;
                    anch_ids = NULL;
                }
            }
            free(dir_ids);
            free(anch_ids);
        } else {
            free(anch_ids);
        }
    }
    free(anchor_effort);
    free(effort_str);
    buf_free(&msgs_buf);
    if (prep_rc != 0) {
        q4_cd_free(&cd_ctx);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_4XX);
        q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        buf_free(&tools_buf);
        image_list_free(&imgs);
        send_error_json(fd, 400, "Bad Request", err[0] ? err : "failed to encode chat prompt");
        return;
    }

#ifdef QWEN4_HAS_BATCH_SCHEDULER
    const char *req_cp_v0 = NULL, *req_cp_v1 = NULL;
    int req_wants_cart = (qwen4_session_active_cartridge_id(sv->sess) != NULL ||
                          js_obj_get(body, end, "cartridge_path", &req_cp_v0, &req_cp_v1) ||
                          js_get_num(body, end, "max_dropped_route_mass", 0.0) > 0.0 ||
                          js_get_bool(body, end, "logprobs", 0));
    if (!req_wants_cart && max_tok > 0 && sv->max_slots > 1 && sv->batch_sched && imgs.count == 0 &&
        cd_ctx.mode == Q4_CD_OFF && !dh_ctx.active &&
        tc_mode != Q4_TC_REQUIRED_MODE && tc_mode != Q4_TC_NAMED_MODE &&
        sp_cfg.frequency_penalty == 0.0f) {
        handle_inference_batched(sv, fd, hdr, hdr_len, body, end, is_responses, stream, fail_fast,
                                 cache_prompt, max_tok, exec_vm_en, exec_vm_fuel, exec_vm_calls,
                                 &sp_cfg, has_seed, seed_val, tc_mode,
                                 &tools_buf, &req_tc, &pp,
                                 is_responses ? resp_id_buf : NULL,
                                 is_responses ? &resp_ex : NULL,
                                 preserve_thinking_flag);
        q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        prepared_prompt_free(&pp);
        buf_free(&tools_buf);
        image_list_free(&imgs);
        return;
    }
#endif

    int64_t queued_pf_toks = (int64_t)pp.n_ids;
    q4_atomic_add_i64(&sv->prefill_queue_toks, queued_pf_toks);

    if (fail_fast) {
        if (!q4_mutex_trylock(&sv->mu)) {
            q4_cd_free(&cd_ctx);
            q4_atomic_add_i64(&sv->prefill_queue_toks, -queued_pf_toks);
            q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX);
            q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
            psionic_secure_zero(&req_tc, sizeof(req_tc));
            prepared_prompt_free(&pp);
            buf_free(&tools_buf);
            image_list_free(&imgs);
            send_busy_503(fd);
            return;
        }
    } else {
        q4_mutex_lock(&sv->mu);
        if (q4_sock_disconnected(fd)) {
            q4_cd_free(&cd_ctx);
            q4_atomic_add_i64(&sv->prefill_queue_toks, -queued_pf_toks);
            q4_atomic_add_i64(&sv->aborted_requests, 1);
            q4_metrics_inc_req(sv, Q4_REQ_STATUS_ABORTED);
            q4_mutex_unlock(&sv->mu);
            q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
            psionic_secure_zero(&req_tc, sizeof(req_tc));
            prepared_prompt_free(&pp);
            buf_free(&tools_buf);
            image_list_free(&imgs);
            return;
        }
    }
    q4_atomic_store_int(&sv->sv_mu_held, 1);
    q4_atomic_store_int(&sv->engine_busy, 1);
    apply_request_tenant_policy_locked(sv, &req_tc, wall_epoch_ms());
    /* Mirror batched-path EMA recovery so a low-accept prior turn never permanently disables DFlash2/MTP. */
    if (sv->ema_accept_mtp < 0.55) sv->ema_accept_mtp = 0.65;
    if (sv->ema_tau_dflash < 3.8)  sv->ema_tau_dflash = 4.2;

    uint64_t seq = ++sv->req_seq;
    int64_t created = (int64_t)time(NULL);
    char req_id[64];
    if (is_responses && resp_id_buf[0]) {
        snprintf(req_id, sizeof(req_id), "%s", resp_id_buf);
    } else {
        snprintf(req_id, sizeof(req_id), "%s-%" PRIu64, is_responses ? "resp" : "chatcmpl", seq);
    }
    psionic_abort_tls_set_req_id(req_id);

    if (pp.n_ids + 4 >= qwen4_session_max_ctx(sv->sess)) {
        q4_cd_free(&cd_ctx);
        q4_atomic_add_i64(&sv->prefill_queue_toks, -queued_pf_toks);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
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
    char *req_cart_path = js_get_str_alloc(body, end, "cartridge_path");
    char *req_cart_id   = js_get_str_alloc(body, end, "cartridge_id");
    float max_drop_mass = (float)js_get_num(body, end, "max_dropped_route_mass", 0.0);
    int def_rep_abort     = (qwen4_session_active_cartridge_id(sv->sess) != NULL ||
                             (req_cart_path && req_cart_path[0])) ? 1 : 0;
    int repeat_loop_abort = js_get_bool(body, end, "repeat_loop_abort", def_rep_abort);
    int repeat_ngram_k    = (int)js_get_num(body, end, "repeat_ngram_k", 8.0);
    int repeat_ngram_min  = (int)js_get_num(body, end, "repeat_ngram_min", 6.0);
    if (repeat_ngram_k < 4) repeat_ngram_k = 4;
    if (repeat_ngram_k > 32) repeat_ngram_k = 32;
    if (repeat_ngram_min < 3) repeat_ngram_min = 3;
    if (repeat_ngram_min > 16) repeat_ngram_min = 16;

    if (req_cart_path && req_cart_path[0]) {
        const char *cur_cp = qwen4_session_active_cartridge_path(sv->sess);
        if (!cur_cp || strcmp(cur_cp, req_cart_path) != 0) {
            char cerr[512] = {0};
            if (qwen4_session_mount_cartridge(sv->sess, req_cart_path, req_cart_id, cerr, sizeof(cerr)) != 0) {
                free(req_cart_path); free(req_cart_id);
                q4_cd_free(&cd_ctx);
                q4_atomic_add_i64(&sv->prefill_queue_toks, -queued_pf_toks);
                q4_atomic_store_int(&sv->engine_busy, 0);
                q4_atomic_store_int(&sv->sv_mu_held, 0);
                q4_mutex_unlock(&sv->mu);
                q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
                psionic_secure_zero(&req_tc, sizeof(req_tc));
                prepared_prompt_free(&pp);
                buf_free(&tools_buf);
                image_list_free(&imgs);
                send_error_json(fd, 400, "Bad Request", cerr[0] ? cerr : "failed to mount requested cartridge_path");
                return;
            }
            qwen4_ws_drafter_clear_session_secure(&sv->ws_drafter);
        }
    }
    free(req_cart_path);
    free(req_cart_id);

    qwen4_session_reset_dropped_route_telemetry(sv->sess);
    q4_metrics_obs_isl(sv, pp.n_ids);
    Qwen4PrefixPoolStats pre_pps;
    qwen4_prefix_pool_stats(sv->sess, &pre_pps);
    int cached_toks = 0, req_dev_toks = 0, req_host_toks = 0, req_l3_toks = 0, req_retractions = 0;
    Q4SrvLockReceipt pfx_lock_rc = { 0, -1, 0, 0, 0, 0, 0 };
    if (imgs.count == 0 && cache_prompt) {
        cached_toks = qwen4_prefix_restore(sv->sess, pp.ids, pp.n_ids);
        if (cached_toks > 0) {
            Qwen4PrefixPoolStats mid_pps;
            qwen4_prefix_pool_stats(sv->sess, &mid_pps);
            if (mid_pps.g2_hits > pre_pps.g2_hits) {
                req_host_toks = cached_toks;
                q4_atomic_add_i64(&sv->cache_host_tokens, (int64_t)cached_toks);
            } else {
                req_dev_toks = cached_toks;
                q4_atomic_add_i64(&sv->cache_device_tokens, (int64_t)cached_toks);
            }
            pfx_lock_rc = q4_srv_hybrid_lock_matched(sv, req_tc.salt_id, cached_toks);
        }
        if (cached_toks == 0 && sv->l3_store) {
            int l3_restored = 0;
            if (qwen4_l3_restore_session(sv->sess, sv->l3_store, sv->l3_model_sha32,
                                         req_tc.salt_id, sv->encrypt_disk_cache ? req_tc.enc_key : NULL,
                                         cache_prompt, pp.ids, pp.n_ids, &l3_restored) == PSIONIC_L3_OK &&
                l3_restored > 0) {
                cached_toks = l3_restored;
                req_l3_toks = l3_restored;
                q4_atomic_add_i64(&sv->cache_l3_tokens, (int64_t)l3_restored);
                pfx_lock_rc = q4_srv_hybrid_lock_matched(sv, req_tc.salt_id, cached_toks);
                qwen4_ws_drafter_ingest_session(&sv->ws_drafter, pp.ids, cached_toks);
                PsionicL3Stats l3s;
                psionic_l3_get_stats(sv->l3_store, &l3s);
                fprintf(stderr, "[psionic-qwen4-serve] L3 skip-DRAM restored %d/%d tokens in %.2f ms\n",
                        cached_toks, pp.n_ids, l3s.last_restore_ms);
                fflush(stderr);
            }
        }
        if (cached_toks == 0 && !sv->zdr_mode && sv->prefix_cache_dir[0]) {
            char disk_cand[640];
            uint64_t th_full = compute_tenant_snap_key_hash(sv, req_tc.salt_id, pp.ids, pp.n_ids);
            snprintf(disk_cand, sizeof(disk_cand), "%s/prefix-%016" PRIx64 ".q4p", sv->prefix_cache_dir, th_full);
            int loaded_n = 0;
            if (load_prefix_snapshot_for_tenant(sv, &req_tc, disk_cand, &loaded_n) == 0 && loaded_n > 0) {
                cached_toks = (qwen4_session_pos(sv->sess) == loaded_n && loaded_n <= pp.n_ids)
                                  ? loaded_n
                                  : qwen4_prefix_restore(sv->sess, pp.ids, pp.n_ids);
                if (cached_toks > 0) {
                    req_l3_toks = cached_toks;
                    q4_atomic_add_i64(&sv->cache_l3_hits, 1);
                    q4_atomic_add_i64(&sv->cache_l3_tokens, (int64_t)cached_toks);
                }
            } else {
                int sys_cand_len = find_system_prefix_len(pp.ids, pp.n_ids);
                if (sys_cand_len >= 32 && sys_cand_len < pp.n_ids) {
                    uint64_t th_sys = compute_tenant_snap_key_hash(sv, req_tc.salt_id, pp.ids, sys_cand_len);
                    snprintf(disk_cand, sizeof(disk_cand), "%s/prefix-%016" PRIx64 ".q4p", sv->prefix_cache_dir, th_sys);
                    if (load_prefix_snapshot_for_tenant(sv, &req_tc, disk_cand, &loaded_n) == 0 && loaded_n > 0) {
                        cached_toks = (qwen4_session_pos(sv->sess) == loaded_n && loaded_n <= pp.n_ids)
                                          ? loaded_n
                                          : qwen4_prefix_restore(sv->sess, pp.ids, pp.n_ids);
                        if (cached_toks > 0) {
                            req_l3_toks = cached_toks;
                            q4_atomic_add_i64(&sv->cache_l3_hits, 1);
                            q4_atomic_add_i64(&sv->cache_l3_tokens, (int64_t)cached_toks);
                        }
                    }
                }
            }
        }
    } else {
        /* Snapshot resident >0 session into LRU cache before cache_prompt:false wipes GPU KV! */
        qwen4_prefix_preserve_resident(sv->sess);
        qwen4_session_reset(sv->sess);
        if (imgs.count == 0 && sv->l3_store && !cache_prompt) {
            int dummy_rest = 0;
            (void)qwen4_l3_restore_session(sv->sess, sv->l3_store, sv->l3_model_sha32,
                                           req_tc.salt_id, sv->encrypt_disk_cache ? req_tc.enc_key : NULL,
                                           0, pp.ids, pp.n_ids, &dummy_rest);
        }
    }

    int to_prefill = (imgs.count > 0) ? pp.n_ids : (pp.n_ids - cached_toks);
    if (to_prefill < 0) to_prefill = 0;

    const int wire_v2 = request_wants_wire_v2(hdr, hdr_len);
    int client_aborted = 0;
    const char *blabel = backend_label_str(sv->backend_name);
    if (stream) {
        if (send_sse_headers_ex(fd, wire_v2) < 0) client_aborted = 1;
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

    SsePrefillCtx pf_ctx = { fd, stream, client_aborted, pp.n_ids, cached_toks, blabel };
    if (to_prefill > 0 && !client_aborted) {
        qwen4_set_prefill_progress_cb(sv->sess, on_sse_prefill_progress, &pf_ctx);
    }

    int pf_rc = 0;
    int saved_seed_turn = 0;
    if (!client_aborted) {
        if (imgs.count > 0) {
            pf_rc = qwen4_prefill_multimodal(sv->sess, pp.ids, pp.ov_mask, pp.ov_embd, pp.mrope, pp.n_ids, 1);
        } else if (cached_toks < pp.n_ids) {
            int sys_len = (cache_prompt && cached_toks == 0) ? find_system_prefix_len(pp.ids, pp.n_ids) : 0;
            int seed_turn_len = 0;
            if (max_tok == 0 && cache_prompt) {
                int lo = (pp.n_ids > 24) ? (pp.n_ids - 24) : 0;
                for (int ti = pp.n_ids - 1; ti >= lo; ti--) {
                    if (pp.ids[ti] == QWEN4_TOK_IM_END) {
                        int tend = ti + 1;
                        if (tend < pp.n_ids && (pp.ids[tend] == 198 || pp.ids[tend] == '\n')) tend++;
                        if (tend > cached_toks && tend < pp.n_ids) seed_turn_len = tend;
                        break;
                    }
                }
            }
            if (sys_len >= 32 && sys_len < pp.n_ids) {
                pf_rc = q4_exec_prefill(sv, pp.ids, sys_len, 1, seq);
                if (pf_rc == 0) {
                    qwen4_session_set_next_save_kind(sv->sess, 1, 0);
                    qwen4_prefix_save(sv->sess, pp.ids, sys_len);
                    q4_srv_hybrid_record_save(sv, req_tc.salt_id, sys_len, 1, 0, wall_epoch_ms(),
                                              sv->cache_ttl_sec > 0 ? (int64_t)sv->cache_ttl_sec * 1000LL : 0);
                    (void)persist_prefix_snapshot_for_tenant(sv, &req_tc, pp.ids, sys_len);
                    if (sv->l3_store && sys_len >= PSIONIC_L3_SYS_MIN_TOKENS) {
                        int prev_l3 = psionic_l3_query_committed_prefix(
                            sv->l3_store, sv->l3_model_sha32, qwen4_session_l3_quant_profile(sv->sess),
                            req_tc.salt_id, sv->encrypt_disk_cache ? req_tc.enc_key : NULL,
                            pp.ids, sys_len, NULL);
                        (void)qwen4_l3_commit_session(sv->sess, sv->l3_store, sv->l3_model_sha32,
                                                      req_tc.salt_id, sv->encrypt_disk_cache ? req_tc.enc_key : NULL,
                                                      cache_prompt, pp.ids, sys_len, prev_l3, 1);
                    }
                    if (seed_turn_len > sys_len && seed_turn_len < pp.n_ids) {
                        pf_rc = q4_exec_prefill(sv, pp.ids + sys_len, seed_turn_len - sys_len, 1, seq);
                        if (pf_rc == 0) {
                            qwen4_session_set_next_save_kind(sv->sess, 1, 1);
                            qwen4_prefix_save(sv->sess, pp.ids, seed_turn_len);
                            q4_srv_hybrid_record_save(sv, req_tc.salt_id, seed_turn_len, 1, 1, wall_epoch_ms(),
                                                      sv->cache_ttl_sec > 0 ? (int64_t)sv->cache_ttl_sec * 1000LL : 0);
                            (void)persist_prefix_snapshot_for_tenant(sv, &req_tc, pp.ids, seed_turn_len);
                            saved_seed_turn = 1;
                            pf_rc = q4_exec_prefill(sv, pp.ids + seed_turn_len, pp.n_ids - seed_turn_len, 1, seq);
                        }
                    } else {
                        if (seed_turn_len == sys_len) saved_seed_turn = 1;
                        pf_rc = q4_exec_prefill(sv, pp.ids + sys_len, pp.n_ids - sys_len, 1, seq);
                    }
                }
            } else if (seed_turn_len > cached_toks && seed_turn_len < pp.n_ids) {
                pf_rc = q4_exec_prefill(sv, pp.ids + cached_toks, seed_turn_len - cached_toks, 1, seq);
                if (pf_rc == 0) {
                    qwen4_session_set_next_save_kind(sv->sess, 1, 1);
                    qwen4_prefix_save(sv->sess, pp.ids, seed_turn_len);
                    q4_srv_hybrid_record_save(sv, req_tc.salt_id, seed_turn_len, 1, 1, wall_epoch_ms(),
                                              sv->cache_ttl_sec > 0 ? (int64_t)sv->cache_ttl_sec * 1000LL : 0);
                    (void)persist_prefix_snapshot_for_tenant(sv, &req_tc, pp.ids, seed_turn_len);
                    saved_seed_turn = 1;
                    pf_rc = q4_exec_prefill(sv, pp.ids + seed_turn_len, pp.n_ids - seed_turn_len, 1, seq);
                }
            } else {
                pf_rc = q4_exec_prefill(sv, pp.ids + cached_toks, pp.n_ids - cached_toks, 1, seq);
            }
            if (pf_rc == 0 && cache_prompt && sv->prefix_snapshot_save && sv->prefix_snapshot_save[0] && !sv->zdr_mode) {
                (void)write_snap_file_atomic_for_tenant(sv, &req_tc, pp.ids, pp.n_ids, sv->prefix_snapshot_save);
            }
        } else {
            pf_rc = qwen4_session_drain_load_fence(sv->sess);
        }
    }
    if (to_prefill > 0) {
        qwen4_set_prefill_progress_cb(sv->sess, NULL, NULL);
    }
    q4_atomic_add_i64(&sv->prefill_queue_toks, -queued_pf_toks);
    if (pf_rc == QWEN4_PREFILL_ABORTED || pf_ctx.aborted) {
        client_aborted = 1;
    }
    double t_pf_done = now_ms();
    double prefill_ms = t_pf_done - t_req0;
    {
        Qwen4PrefixPoolStats post_pps;
        qwen4_prefix_pool_stats(sv->sess, &post_pps);
        q4_metrics_obs_prefix_tokens(sv, pp.n_ids, cached_toks, (post_pps.g2_hits > pre_pps.g2_hits) ? 1 : 0);
    }

    if (client_aborted) {
        if (stream) (void)q4_async_sse_finish_and_stop(fd, 0);
        if (qwen4_session_drain_load_fence(sv->sess) != 0) {
            q4_recover_slot_after_gpu_error_locked(sv, sv->sess);
        }
        int stepped_pf = qwen4_session_pos(sv->sess);
        if (imgs.count == 0 && cache_prompt && stepped_pf > cached_toks && stepped_pf <= pp.n_ids) {
            qwen4_session_set_next_save_kind(sv->sess, 0, 0);
            qwen4_prefix_save(sv->sess, pp.ids, stepped_pf);
        }
        if (imgs.count == 0 && stepped_pf > 0 && stepped_pf <= pp.n_ids) {
            qwen4_ws_drafter_ingest_session(&sv->ws_drafter, pp.ids, stepped_pf);
        }
        q4_reset_slot_session(sv, sv->sess);
        q4_srv_hybrid_dec_lock(sv, pfx_lock_rc);
        q4_refresh_pool_snaps_locked(sv);
        q4_atomic_add_i64(&sv->aborted_requests, 1);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_ABORTED);
        q4_metrics_obs_osl(sv, 0);
        q4_metrics_obs_e2e_ms(sv, now_ms() - t_req0);
        q4_atomic_store_i64(&sv->allocated_mb, qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL));
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        write_capture_trace_line(sv, req_id, hdr, hdr_len, body, end, is_responses,
                                 pp.effort_code, tc_mode, "aborted", 1,
                                 pp.ids, pp.n_ids, cached_toks, NULL, NULL, NULL, 0, 0);
        q4_cd_free(&cd_ctx);
        q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        prepared_prompt_free(&pp);
        buf_free(&tools_buf);
        image_list_free(&imgs);
        return;
    }

    if (pf_rc != 0) {
        if (req_dev_toks > 0) q4_atomic_add_i64(&sv->cache_device_tokens, -(int64_t)req_dev_toks);
        if (req_host_toks > 0) q4_atomic_add_i64(&sv->cache_host_tokens, -(int64_t)req_host_toks);
        if (req_l3_toks > 0) q4_atomic_add_i64(&sv->cache_l3_tokens, -(int64_t)req_l3_toks);
        const char *se = qwen4_session_error(sv->sess);
        char msg[384];
        snprintf(msg, sizeof(msg), "%s", (se && se[0]) ? se : "prefill failed");
        q4_recover_slot_after_gpu_error_locked(sv, sv->sess);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX);
        q4_srv_hybrid_dec_lock(sv, pfx_lock_rc);
        q4_refresh_pool_snaps_locked(sv);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        q4_cd_free(&cd_ctx);
        q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        prepared_prompt_free(&pp);
        buf_free(&tools_buf);
        image_list_free(&imgs);
        if (stream) {
            q4_emit_sse_failed(fd, is_responses, req_id, msg);
        } else {
            send_error_json(fd, 500, "Internal Server Error", msg);
        }
        return;
    }

    qwen4_session_begin_dropped_route_phase(sv->sess, 1);
    if (imgs.count == 0) {
        qwen4_ws_drafter_ingest_session(&sv->ws_drafter, pp.ids, pp.n_ids);
        q4_ng_auth_rebuild_locked(sv);
    }
    q4_ingest_spec_corpus_hints_locked(sv, body, end);
    if (!sv->zdr_mode) {
        const char *dump_lg_path = getenv("PSIONIC_TEST_DUMP_LOGITS_PATH");
        if (dump_lg_path && dump_lg_path[0]) {
            const float *lg = qwen4_logits(sv->sess);
            int vsz = qwen4_session_vocab_size(sv->sess);
            if (lg && vsz > 0) {
                FILE *lfp = psionic_fopen_0600_write(dump_lg_path);
                if (lfp) {
                    (void)fwrite(lg, sizeof(float), (size_t)vsz, lfp);
                    fclose(lfp);
                }
            }
        }
    }

    Qwen4StreamParser sp;
    int disable_tool_parse = (!has_tools || tc_mode == Q4_TC_NONE_MODE) ? 1 : 0;
    int parse_mode = qwen4_parse_mode_for_effort(pp.effort_code) + (disable_tool_parse ? QWEN4_PARSE_NO_TOOLS : 0);
    qwen4_stream_parser_init(&sp, parse_mode, tools_buf.data, tools_buf.len);
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sv->sess);

    int32_t nl_id = -1;
    {
        size_t nl_cnt = 0;
        int32_t tmp_nl[4];
        if (qwen4_tokenize_segment(tok, "\n", 1, 0, tmp_nl, 4, &nl_cnt) == QWEN4_OK && nl_cnt == 1) {
            nl_id = tmp_nl[0];
        }
    }

    int think_budget = (int)qwen4_think_budget((int64_t)pp.effort_code, (int64_t)max_tok, has_tools != 0);
    int suppress_tool_call = (has_tools && tc_mode == Q4_TC_NONE_MODE) ? 1 : 0;

    if (stream) {
        if (to_prefill > 0) {
            double pf_tps = (prefill_ms > 0.5) ? ((double)to_prefill * 1000.0 / prefill_ms) : 0.0;
            char gen_detail[192];
            if (draft_k > 0 && qwen4_session_mtp_ready(sv->sess) && !suppress_tool_call) {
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
        if (!client_aborted && is_responses) {
            if (q4_emit_responses_lifecycle_sse(fd, req_id, sv->model_id, created) < 0) {
                client_aborted = 1;
            }
        } else if (!client_aborted && !is_responses) {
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
    float *gen_lps = (sv->capture_fd >= 0) ? (float *)calloc(gen_cap, sizeof(float)) : NULL;
    uint8_t *gen_has_lp = (sv->capture_fd >= 0) ? (uint8_t *)calloc(gen_cap, 1) : NULL;
    int n_stepped = pp.n_ids;
    if (stepped_ids && pp.n_ids > 0) {
        memcpy(stepped_ids, pp.ids, (size_t)pp.n_ids * sizeof(int32_t));
    }

    int n_gen = 0, reasoning_toks = 0, tool_idx = 0, hit_stop = 0, xml_skipped_toks = 0;
    int hit_repeat_loop = 0, hit_empty_shelf = 0;
    int token_id_closed_think = (pp.effort_code == 0) ? 1 : 0;
    if (max_drop_mass > 0.0f) {
        Qwen4DroppedRouteTelemetry pf_dt;
        qwen4_session_get_dropped_route_telemetry(sv->sess, &pf_dt);
        if (pf_dt.active && pf_dt.prefill_tokens > 0 && pf_dt.prefill_mean > max_drop_mass) {
            hit_empty_shelf = 1;
        }
    }
    Buf full_reason = {0}, full_content = {0}, full_tools = {0};
    full_tools.len = 0;

    uint64_t local_rng = splitmix64_seed(seed_val);
    uint64_t *active_rng = has_seed ? &local_rng : &sv->rng_state;

    sp_cfg.recent_tokens = gen_ids;
    sp_cfg.n_recent_tokens = 0;
    if (dh_ctx.active) {
        (void)qwen4_peek_gdn_anatomy(sv->sess, 1, NULL, NULL);
    }
    Qwen4SampleParams step_sp = sp_cfg;
    int dh_need_t1 = 0;
    int32_t cur_tok = 0;
    float cur_lp = 0.0f;
    uint8_t cur_has_lp = 0;
    if (max_tok > 0) {
        q4_dh_prepare_sample(&dh_ctx, sv, sv->sess, &sp_cfg, &step_sp,
                             sp.phase == 1, reasoning_toks, think_budget, has_tools != 0,
                             n_stepped, n_gen, full_reason.len, &dh_need_t1);
        cur_tok = (cd_ctx.mode != Q4_CD_OFF && sp.phase >= 2)
                      ? q4_sample_constrained(&cd_ctx, sv->sess, &step_sp, active_rng, suppress_tool_call)
                      : sample_filtered_token(sv->sess, &step_sp, active_rng, suppress_tool_call);
        cur_lp = (gen_lps != NULL) ? compute_sampled_logprob(sv->sess, cur_tok) : 0.0f;
        cur_has_lp = (gen_lps != NULL) ? 1 : 0;
    }
    double ttft_ms = now_ms() - t_req0;
    double t_dec0 = now_ms();
    double t_prev_tok_ms = t_dec0;
    q4_metrics_obs_ttft_ms(sv, ttft_ms);

    int base_spec_ok = (sv->next_stage_url[0] == '\0' && draft_k > 0 && !suppress_tool_call && !exec_vm_en);
    int use_mtp = (base_spec_ok &&
                   (qwen4_session_mtp_ready(sv->sess) || qwen4_session_dflash_ready(sv->sess) ||
                    sv->drafter_mode == 3 || sv->ext_flat_len > 0 || sv->ws_drafter.ws_len > 0));
    int mtp_steps = 0, mtp_accepted_sum = 0;
    int phase2_ema_refreshed = 0;
    int sess_max_ctx = qwen4_session_max_ctx(sv->sess);

    int32_t forced_q[128];
    int forced_head = 0, forced_len = 0;
    int cur_is_forced = 0;
    int think_close_forced = 0;
    int tool_choice_satisfied = (tc_mode != Q4_TC_REQUIRED_MODE && tc_mode != Q4_TC_NAMED_MODE);
    int saw_post_think_nl = 0;
    int decode_exec_err = 0;
    PsExecSlotCtx *single_ec = NULL;
    if (exec_vm_en) {
        single_ec = (PsExecSlotCtx *)calloc(1, sizeof(PsExecSlotCtx));
        if (single_ec) {
            PsExecPolicy epol = ps_exec_default_policy(true, sv->exec_modules_dir);
            epol.fuel_max = exec_vm_fuel;
            epol.max_calls_per_turn = exec_vm_calls;
            ps_exec_slot_init(single_ec, 0, (int64_t)seq, &epol);
        }
    }

    while (!client_aborted && !hit_empty_shelf && !hit_repeat_loop && n_gen < max_tok) {
        q4_corpus_poll_commit_locked(sv);
        if (base_spec_ok && !use_mtp && sv->ext_flat_len > 0) use_mtp = 1;
        if (q4_sock_disconnected(fd)) {
            client_aborted = 1;
            break;
        }

        /* 0.3 / 0.4: Close <think> deterministically on think_budget OR if model attempts early stop under tool_choice=required/named */
        if (!cur_is_forced && !think_close_forced && sp.phase == 1 && cur_tok != QWEN4_TOK_THINK_CLOSE &&
            ((think_budget >= 0 && reasoning_toks >= think_budget) ||
             (!tool_choice_satisfied && qwen4_tokenizer_is_stop(tok, cur_tok)))) {
            think_close_forced = 1;
            saw_post_think_nl = 1;
            forced_head = 0;
            forced_len = 0;
            if (nl_id >= 0) forced_q[forced_len++] = nl_id;
            forced_q[forced_len++] = QWEN4_TOK_THINK_CLOSE;
            if (nl_id >= 0) forced_q[forced_len++] = nl_id;
            cur_tok = forced_q[forced_head++];
            cur_is_forced = 1;
            cur_lp = 0.0f;
            cur_has_lp = 1;
        }

        /* 0.4: Deterministic `<tool_call>\n<function=...` transition upon exiting `</think>\n` */
        if (!cur_is_forced && !tool_choice_satisfied && sp.phase == 2) {
            if (nl_id >= 0 && cur_tok == nl_id && !saw_post_think_nl) {
                saw_post_think_nl = 1;
            } else {
                tool_choice_satisfied = 1;
                char fn_prefix[320];
                if (tc_mode == Q4_TC_NAMED_MODE) {
                    snprintf(fn_prefix, sizeof(fn_prefix), "\n<function=%s>\n", tc_fn_name);
                } else {
                    snprintf(fn_prefix, sizeof(fn_prefix), "\n<function=");
                }
                int32_t fn_toks[96];
                size_t n_fn_toks = 0;
                (void)qwen4_tokenize_segment(tok, fn_prefix, strlen(fn_prefix), 0, fn_toks, 96, &n_fn_toks);

                if (tc_mode == Q4_TC_REQUIRED_MODE) {
                    if (cur_tok != QWEN4_TOK_TOOL_CALL_OPEN) {
                        forced_head = 0;
                        forced_len = 0;
                        forced_q[forced_len++] = QWEN4_TOK_TOOL_CALL_OPEN;
                        for (size_t fi = 0; fi < n_fn_toks && forced_len < 128; fi++) {
                            forced_q[forced_len++] = fn_toks[fi];
                        }
                        cur_tok = forced_q[forced_head++];
                        cur_is_forced = 1;
                        cur_lp = 0.0f;
                        cur_has_lp = 1;
                    }
                } else if (tc_mode == Q4_TC_NAMED_MODE) {
                    forced_head = 0;
                    forced_len = 0;
                    if (cur_tok != QWEN4_TOK_TOOL_CALL_OPEN) {
                        forced_q[forced_len++] = QWEN4_TOK_TOOL_CALL_OPEN;
                    }
                    for (size_t fi = 0; fi < n_fn_toks && forced_len < 128; fi++) {
                        forced_q[forced_len++] = fn_toks[fi];
                    }
                    if (cur_tok != QWEN4_TOK_TOOL_CALL_OPEN) {
                        cur_tok = forced_q[forced_head++];
                        cur_lp = 0.0f;
                        cur_has_lp = 1;
                    }
                    cur_is_forced = 1;
                }
            }
        }

        if (cur_tok < 0 || cur_tok >= qwen4_session_vocab_size(sv->sess)) {
            decode_exec_err = 1;
            break;
        }
        if (!cur_is_forced && qwen4_tokenizer_is_stop(tok, cur_tok)) {
            hit_stop = 1;
            if (q4_push_stop_delta(fd, stream, is_responses, wire_v2, &sp, tok, cur_tok,
                                   req_id, sv->model_id, created, &tool_idx,
                                   &full_reason, &full_content) < 0) {
                client_aborted = 1;
            }
            break;
        }
        gen_ids[n_gen] = cur_tok;
        if (gen_lps) { gen_lps[n_gen] = cur_lp; gen_has_lp[n_gen] = cur_has_lp; }
        if (n_gen > 0) {
            double t_now_tok = now_ms();
            q4_metrics_obs_itl_ms(sv, t_now_tok - t_prev_tok_ms);
            t_prev_tok_ms = t_now_tok;
        }
        n_gen++;

        Qwen4ParseDelta d = {0};
        int phase_before_cur = (int)sp.phase;
        if (!cur_is_forced && phase_before_cur == 1 && cur_tok == QWEN4_TOK_THINK_CLOSE) {
            token_id_closed_think = 1;
        }
        qwen4_stream_parser_push_token(&sp, tok, cur_tok, &d, err, sizeof(err));
        if (cd_ctx.mode != Q4_CD_OFF && phase_before_cur >= 2) {
            (void)q4_cd_advance_token(&cd_ctx, cur_tok);
        }
        record_parsed_delta(&d, (int)sp.phase, seq, is_responses ? req_id : NULL, tool_idx, &reasoning_toks, &full_reason, &full_content, &full_tools);
        if (stream) {
            int er = is_responses ? emit_resp_sse_delta_ex(fd, req_id, &d, &tool_idx, wire_v2)
                                  : emit_chat_sse_delta_ex(fd, req_id, sv->model_id, created, &d, &tool_idx, wire_v2);
            if (er < 0 || q4_sock_disconnected(fd)) { client_aborted = 1; break; }
        } else {
            tool_idx += (int)d.n_calls;
        }
#ifdef QWEN4_HAS_COAX_BUNDLE
        if (repeat_loop_abort && !cur_is_forced && n_gen >= repeat_ngram_min) {
            coax_rv_s32 grv = { gen_ids, (int64_t)n_gen };
            if (q4_repeat_ngram_loop_detect(grv, (int64_t)repeat_ngram_k, (int64_t)repeat_ngram_min)) {
                hit_repeat_loop = 1;
                break;
            }
        }
#endif
        if (max_drop_mass > 0.0f && n_gen == 16) {
            Qwen4DroppedRouteTelemetry et_dt;
            qwen4_session_get_dropped_route_telemetry(sv->sess, &et_dt);
            if (et_dt.active && et_dt.early_think_tokens >= 8 && et_dt.early_think_mean > max_drop_mass) {
                hit_empty_shelf = 1;
                break;
            }
        }
        if (n_gen >= max_tok) break;
        if (q4_sock_disconnected(fd)) { client_aborted = 1; break; }

        /* Tier 2 / Tier 3 in-decoder harness observation on committed token (psionic#1263 / #1264) */
        if (dh_ctx.active && !cur_is_forced) {
            int64_t prev_bias_cnt = dh_ctx.st.bias_count;
            int dh_act = q4_dh_on_token(&dh_ctx, sv, sv->sess, cur_tok, phase_before_cur == 1);
            if (dh_act == 1 && dh_ctx.has_ckpt && phase_before_cur == 1) {
                /* Tier-3 bit-exact transactional rollback across all 5 subsystems (GDN + QSA + PLE + MTP/DFlash) */
                int retracted_toks = n_gen - dh_ctx.ckpt_n_gen;
                int32_t fail_toks[16];
                int n_fail = 0;
                for (int fi = dh_ctx.ckpt_n_gen; fi < n_gen && n_fail < 16; fi++) {
                    fail_toks[n_fail++] = gen_ids[fi];
                }
                int rest_pos = 0;
                if (qwen4_harness_ckpt_restore(sv->sess, 0, &rest_pos) == 0) {
                    req_retractions++;
                    q4_atomic_add_i64(&sv->num_retractions_total, 1);
                    n_stepped = rest_pos;
                    n_gen = dh_ctx.ckpt_n_gen;
                    reasoning_toks = dh_ctx.ckpt_reason_toks;
                    if (full_reason.data && dh_ctx.ckpt_reason_len <= full_reason.len) {
                        full_reason.len = dh_ctx.ckpt_reason_len;
                        full_reason.data[full_reason.len] = '\0';
                    }
                    coax_v_t_Q4DhState st_v = { &dh_ctx.st, 1 };
                    coax_rv_s32 ft_rv = { fail_toks, (int64_t)n_fail };
                    q4_dh_record_rollback(st_v, dh_ctx.ckpt_dh_step, ft_rv);
                    if (stream && wire_v2) {
                        if (send_oa_decoder_harness(fd, 3, "gdn_rollback",
                                                    retracted_toks > 0 ? retracted_toks : 0,
                                                    "ngram_repeat") < 0) {
                            client_aborted = 1;
                            break;
                        }
                    }
                    const char *cue = "\n[Loop detected — taking a different approach.]\n";
                    size_t n_cue = 0;
                    if (qwen4_tokenize_segment(tok, cue, strlen(cue), 0, forced_q, 64, &n_cue) == QWEN4_OK && n_cue > 0) {
                        forced_len = (int)n_cue;
                        forced_head = 1;
                        cur_tok = forced_q[0];
                        cur_is_forced = 1;
                        cur_lp = 0.0f;
                        cur_has_lp = 1;
                        continue;
                    }
                }
            } else if (dh_act == 2 && phase_before_cur == 1 && !think_close_forced) {
                /* Rollback budget exhausted on looping <think>: close cleanly instead of spinning */
                if (stream && wire_v2) {
                    if (send_oa_decoder_harness(fd, 2, "loop_detected", 0, "think_loop_budget_exhausted") < 0) {
                        client_aborted = 1;
                        break;
                    }
                }
                think_close_forced = 1;
                saw_post_think_nl = 1;
                forced_head = 0;
                forced_len = 0;
                if (nl_id >= 0) forced_q[forced_len++] = nl_id;
                forced_q[forced_len++] = QWEN4_TOK_THINK_CLOSE;
                if (nl_id >= 0) forced_q[forced_len++] = nl_id;
                cur_tok = forced_q[forced_head++];
                cur_is_forced = 1;
                cur_lp = 0.0f;
                cur_has_lp = 1;
                continue;
            } else if (stream && wire_v2 && dh_ctx.st.bias_count > prev_bias_cnt) {
                if (send_oa_decoder_harness(fd, 2, "negative_bias", 0, "ngram_repeat") < 0) {
                    client_aborted = 1;
                    break;
                }
            }
        }

        /* OO-06 Native In-Slot Deterministic `exec-vm-v1` `<exec_call>` Interception (psionic#1241):
           When any token closes `</exec_call>`, evaluate under `#authority` fuel/memory/call caps,
           tokenize `<exec_result>...</exec_result>`, micro-prefill directly into the active KV+GDN
           state (preserving Snapshot B continuity), and tag the Ch 234 span (`loss_mask = 0`). */
        if (!cur_is_forced && single_ec && single_ec->policy.enable_exec_vm) {
            PsExecScanEvent ev_ec = q4_exec_feed_token(tok, single_ec, cur_tok);
            if (q4_exec_event_triggers_vm(ev_ec)) {
                ps_exec_eval_call_sync(&single_ec->policy, single_ec->call_buf, single_ec->call_len,
                                       q4_exec_forced_trap_for_event(ev_ec), &single_ec->last_result);
                int32_t ret_ids[512];
                int32_t ebatch[513];
                size_t n_ret_ids = 0;
                int ebatch_n = (int)q4_exec_tokenize_merged_inject(
                    tok, cur_tok,
                    single_ec->last_result.result_xml, single_ec->last_result.result_xml_len,
                    ret_ids, 512, &n_ret_ids, ebatch, 513);
                if (n_ret_ids > 0 && ebatch_n > 0 && (int)(n_gen + (int)n_ret_ids) <= max_tok &&
                    qwen4_session_pos(sv->sess) + ebatch_n + 2 <= sess_max_ctx) {
                    int sp_start = n_gen;
                    for (size_t rk = 0; rk < n_ret_ids; rk++) {
                        gen_ids[n_gen] = ret_ids[rk];
                        if (gen_lps) { gen_lps[n_gen] = 0.0f; gen_has_lp[n_gen] = 1; }
                        n_gen++;
                        Qwen4ParseDelta dr = {0};
                        qwen4_stream_parser_push_token(&sp, tok, ret_ids[rk], &dr, err, sizeof(err));
                        record_parsed_delta(&dr, (int)sp.phase, seq, is_responses ? req_id : NULL, tool_idx, &reasoning_toks,
                                            &full_reason, &full_content, &full_tools);
                        if (stream) {
                            int er = is_responses ? emit_resp_sse_delta_ex(fd, req_id, &dr, &tool_idx, wire_v2)
                                                  : emit_chat_sse_delta_ex(fd, req_id, sv->model_id, created, &dr, &tool_idx, wire_v2);
                            if (er < 0) { client_aborted = 1; break; }
                        }
                    }
                    (void)ps_exec_slot_finish_inject(single_ec, sp_start, n_gen);
                    if (stream && wire_v2 && single_ec->n_spans > 0) {
                        const PsExecSpan *espn = &single_ec->spans[single_ec->n_spans - 1];
                        int eok = (espn->trap == PS_EXEC_TRAP_OK && espn->exit_code == 0);
                        if (send_oa_decoder_exec_vm(fd, espn->call_index, eok) < 0) {
                            client_aborted = 1;
                            break;
                        }
                    }
                    if (client_aborted || ebatch_n <= 0) break;
                    if (q4_exec_prefill(sv, ebatch, ebatch_n, 1, seq) != 0) { decode_exec_err = 1; break; }
                    if (stepped_ids && (size_t)(n_stepped + ebatch_n) <= step_cap) {
                        memcpy(stepped_ids + n_stepped, ebatch, (size_t)ebatch_n * sizeof(int32_t));
                        n_stepped += ebatch_n;
                    }
                    if (n_gen >= max_tok) break;
                    sp_cfg.recent_tokens = gen_ids;
                    sp_cfg.n_recent_tokens = n_gen;
                    cur_tok = sample_filtered_token(sv->sess, &sp_cfg, active_rng, suppress_tool_call);
                    cur_lp = (gen_lps != NULL) ? compute_sampled_logprob(sv->sess, cur_tok) : 0.0f;
                    cur_has_lp = (gen_lps != NULL) ? 1 : 0;
                    continue;
                } else {
                    (void)ps_exec_slot_finish_inject(single_ec, n_gen, n_gen + 1);
                    if (stream && wire_v2 && single_ec->n_spans > 0) {
                        const PsExecSpan *espn = &single_ec->spans[single_ec->n_spans - 1];
                        int eok = (espn->trap == PS_EXEC_TRAP_OK && espn->exit_code == 0);
                        if (send_oa_decoder_exec_vm(fd, espn->call_index, eok) < 0) {
                            client_aborted = 1;
                            break;
                        }
                    }
                }
            }
        }

        if (forced_head < forced_len) {
            if (q4_exec_step(sv, cur_tok, 0, seq) != 0) { decode_exec_err = 1; break; }
            if (stepped_ids && (size_t)(n_stepped + 1) <= step_cap) {
                stepped_ids[n_stepped++] = cur_tok;
            }
            cur_tok = forced_q[forced_head++];
            cur_is_forced = 1;
            cur_lp = 0.0f;
            cur_has_lp = 1;
            continue;
        }

        /* Zero-Entropy Constrained Jump-Forward (psionic#1262):
           - When 1 <= n_jf <= 6 and DFlash2 is active, fuse jf_ids directly into DFlash2 B=8
             via `ext_is_scaffold = 2` (clamping jf_ids into df_in[1..m] while DFlash2 predicts
             slots m+1..7 in the EXACT SAME GPU pass!).
           - When n_jf >= 7 (or DFlash2 unavailable), batch-prefill via `q4_exec_prefill`. */
        int32_t jf_hybrid_ids[8];
        int jf_hybrid_n = 0;
        if (cd_ctx.mode != Q4_CD_OFF && cd_ctx.jump_en && sp.phase >= 2 && forced_head >= forced_len) {
            int32_t jf_ids[64];
            int max_jf = max_tok - n_gen;
            if (max_jf > 48) max_jf = 48;
            int rem_ctx = sess_max_ctx - qwen4_session_pos(sv->sess) - 2;
            if (rem_ctx < max_jf) max_jf = rem_ctx;
            int n_jf = (max_jf > 0) ? q4_cd_plan_jump_forward(&cd_ctx, tok, jf_ids, max_jf) : 0;
            int jf_has_stop = 0;
            for (int k = 0; k < n_jf; k++) {
                if (qwen4_tokenizer_is_stop(tok, jf_ids[k])) { jf_has_stop = 1; break; }
            }
            if (n_jf >= 1 && n_jf <= 6 && !jf_has_stop &&
                use_mtp && !cur_is_forced && tool_choice_satisfied && sv->drafter_mode != 4 &&
                qwen4_session_dflash_ready(sv->sess) && draft_k >= n_jf + 1 &&
                n_gen + n_jf < max_tok) {
                memcpy(jf_hybrid_ids, jf_ids, (size_t)n_jf * sizeof(int32_t));
                jf_hybrid_n = n_jf;
            } else if (n_jf > 0) {
                int32_t batch[65];
                batch[0] = cur_tok;
                int batch_n = 1;
                int jf_stop = 0;
                cd_ctx.jump_bursts++;
                for (int k = 0; k < n_jf; k++) {
                    batch[batch_n++] = jf_ids[k];
                    if (qwen4_tokenizer_is_stop(tok, jf_ids[k])) {
                        jf_stop = 1;
                        hit_stop = 1;
                        if (q4_push_stop_delta(fd, stream, is_responses, wire_v2, &sp, tok, jf_ids[k],
                                               req_id, sv->model_id, created, &tool_idx,
                                               &full_reason, &full_content) < 0) {
                            client_aborted = 1;
                        }
                        break;
                    }
                    if (n_gen >= max_tok) break;
                    gen_ids[n_gen] = jf_ids[k];
                    if (gen_lps) { gen_lps[n_gen] = 0.0f; gen_has_lp[n_gen] = 1; }
                    n_gen++;
                    cd_ctx.jump_tokens++;
                    (void)q4_cd_advance_token(&cd_ctx, jf_ids[k]);
                    Qwen4ParseDelta dj = {0};
                    qwen4_stream_parser_push_token(&sp, tok, jf_ids[k], &dj, err, sizeof(err));
                    record_parsed_delta(&dj, (int)sp.phase, seq, is_responses ? req_id : NULL, tool_idx, &reasoning_toks,
                                        &full_reason, &full_content, &full_tools);
                    if (stream) {
                        int er = is_responses ? emit_resp_sse_delta_ex(fd, req_id, &dj, &tool_idx, wire_v2)
                                              : emit_chat_sse_delta_ex(fd, req_id, sv->model_id, created, &dj, &tool_idx, wire_v2);
                        if (er < 0) { client_aborted = 1; break; }
                    } else {
                        tool_idx += (int)dj.n_calls;
                    }
                }
                if (client_aborted) break;
                cd_ctx.decode_steps++;
                if (q4_exec_prefill(sv, batch, batch_n, 1, seq) != 0) { decode_exec_err = 1; break; }
                if (stepped_ids && (size_t)(n_stepped + batch_n) <= step_cap) {
                    memcpy(stepped_ids + n_stepped, batch, (size_t)batch_n * sizeof(int32_t));
                    n_stepped += batch_n;
                }
                if (jf_stop || n_gen >= max_tok) break;
                cur_is_forced = 0;
                sp_cfg.recent_tokens = gen_ids;
                sp_cfg.n_recent_tokens = n_gen;
                cur_tok = q4_sample_constrained(&cd_ctx, sv->sess, &sp_cfg, active_rng, suppress_tool_call);
                cur_lp = (gen_lps != NULL) ? compute_sampled_logprob(sv->sess, cur_tok) : 0.0f;
                cur_has_lp = (gen_lps != NULL) ? 1 : 0;
                continue;
            }
        }

        /* Deterministic Qwen4 XML tool-call scaffolding skip (#1177 item 3):
           When `sp` is inside `<tool_call>` and active `tools[]` schema uniquely determines
           the next XML scaffolding tokens, batch `[cur_tok, inj_ids...]` through `qwen4_prefill`
           with zero model guesswork while preserving 100% Snapshot-B BPE parity! */
        if (enable_xml_skip && cd_ctx.mode == Q4_CD_OFF && !suppress_tool_call && ((tools_buf.len > 0 && sp.phase == 3) || exec_vm_en)) {
            int32_t inj_ids[64];
            int max_inj = max_tok - n_gen;
            if (max_inj > 48) max_inj = 48;
            int rem_ctx = sess_max_ctx - qwen4_session_pos(sv->sess) - 2;
            if (rem_ctx < max_inj) max_inj = rem_ctx;
            int n_inj = (max_inj > 0) ? q4_plan_unified_scaffold_tokens(&sp, tok, tools_buf.data, tools_buf.len,
                                                                        parallel_tool_calls, sv->enable_exec_vm ? exec_vm_en : 0,
                                                                        gen_ids, n_gen, inj_ids, max_inj)
                                      : 0;
            if (n_inj > 0) {
                int32_t batch[65];
                batch[0] = cur_tok;
                int batch_n = 1;
                int inj_stop = 0;
                PsExecScanEvent inj_ec_ev = PS_EXEC_EV_NONE;
                int32_t inj_ec_last_tok = cur_tok;
                for (int k = 0; k < n_inj; k++) {
                    batch[batch_n++] = inj_ids[k];
                    if (qwen4_tokenizer_is_stop(tok, inj_ids[k])) {
                        inj_stop = 1;
                        hit_stop = 1;
                        if (q4_push_stop_delta(fd, stream, is_responses, wire_v2, &sp, tok, inj_ids[k],
                                               req_id, sv->model_id, created, &tool_idx,
                                               &full_reason, &full_content) < 0) {
                            client_aborted = 1;
                        }
                        break;
                    }
                    if (n_gen >= max_tok) break;
                    gen_ids[n_gen] = inj_ids[k];
                    if (gen_lps) { gen_lps[n_gen] = 0.0f; gen_has_lp[n_gen] = 1; }
                    n_gen++;
                    xml_skipped_toks++;
                    Qwen4ParseDelta ds = {0};
                    qwen4_stream_parser_push_token(&sp, tok, inj_ids[k], &ds, err, sizeof(err));
                    record_parsed_delta(&ds, (int)sp.phase, seq, is_responses ? req_id : NULL, tool_idx, &reasoning_toks,
                                        &full_reason, &full_content, &full_tools);
                    if (stream) {
                        int er = is_responses ? emit_resp_sse_delta_ex(fd, req_id, &ds, &tool_idx, wire_v2)
                                              : emit_chat_sse_delta_ex(fd, req_id, sv->model_id, created, &ds, &tool_idx, wire_v2);
                        if (er < 0) { client_aborted = 1; break; }
                    } else {
                        tool_idx += (int)ds.n_calls;
                    }
                    if (single_ec && single_ec->policy.enable_exec_vm) {
                        inj_ec_ev = q4_exec_feed_token(tok, single_ec, inj_ids[k]);
                        if (q4_exec_event_triggers_vm(inj_ec_ev)) {
                            inj_ec_last_tok = inj_ids[k];
                            break;
                        }
                    }
                }
                if (client_aborted) break;
                if (single_ec && single_ec->policy.enable_exec_vm && q4_exec_event_triggers_vm(inj_ec_ev)) {
                    if (batch_n > 1) {
                        if (q4_exec_prefill(sv, batch, batch_n - 1, 0, seq) != 0) { decode_exec_err = 1; break; }
                        if (stepped_ids && (size_t)(n_stepped + batch_n - 1) <= step_cap) {
                            memcpy(stepped_ids + n_stepped, batch, (size_t)(batch_n - 1) * sizeof(int32_t));
                            n_stepped += (batch_n - 1);
                        }
                    }
                    ps_exec_eval_call_sync(&single_ec->policy, single_ec->call_buf, single_ec->call_len,
                                           q4_exec_forced_trap_for_event(inj_ec_ev), &single_ec->last_result);
                    int32_t ret_ids[512];
                    int32_t ebatch[513];
                    size_t n_ret_ids = 0;
                    int ebatch_n = (int)q4_exec_tokenize_merged_inject(
                        tok, inj_ec_last_tok,
                        single_ec->last_result.result_xml, single_ec->last_result.result_xml_len,
                        ret_ids, 512, &n_ret_ids, ebatch, 513);
                    if (n_ret_ids > 0 && ebatch_n > 0 && (int)(n_gen + (int)n_ret_ids) <= max_tok &&
                        qwen4_session_pos(sv->sess) + ebatch_n + 2 <= sess_max_ctx) {
                        int sp_start = n_gen;
                        for (size_t rk = 0; rk < n_ret_ids; rk++) {
                            gen_ids[n_gen] = ret_ids[rk];
                            if (gen_lps) { gen_lps[n_gen] = 0.0f; gen_has_lp[n_gen] = 1; }
                            n_gen++;
                            Qwen4ParseDelta dr = {0};
                            qwen4_stream_parser_push_token(&sp, tok, ret_ids[rk], &dr, err, sizeof(err));
                            record_parsed_delta(&dr, (int)sp.phase, seq, is_responses ? req_id : NULL, tool_idx, &reasoning_toks,
                                                &full_reason, &full_content, &full_tools);
                            if (stream) {
                                int er = is_responses ? emit_resp_sse_delta_ex(fd, req_id, &dr, &tool_idx, wire_v2)
                                                      : emit_chat_sse_delta_ex(fd, req_id, sv->model_id, created, &dr, &tool_idx, wire_v2);
                                if (er < 0) { client_aborted = 1; break; }
                            }
                        }
                        (void)ps_exec_slot_finish_inject(single_ec, sp_start, n_gen);
                        if (stream && wire_v2 && single_ec->n_spans > 0) {
                            const PsExecSpan *espn = &single_ec->spans[single_ec->n_spans - 1];
                            int eok = (espn->trap == PS_EXEC_TRAP_OK && espn->exit_code == 0);
                            if (send_oa_decoder_exec_vm(fd, espn->call_index, eok) < 0) {
                                client_aborted = 1;
                                break;
                            }
                        }
                        if (client_aborted || ebatch_n <= 0) break;
                        if (q4_exec_prefill(sv, ebatch, ebatch_n, 1, seq) != 0) { decode_exec_err = 1; break; }
                        if (stepped_ids && (size_t)(n_stepped + ebatch_n) <= step_cap) {
                            memcpy(stepped_ids + n_stepped, ebatch, (size_t)ebatch_n * sizeof(int32_t));
                            n_stepped += ebatch_n;
                        }
                    } else {
                        if (q4_exec_step(sv, inj_ec_last_tok, 1, seq) != 0) { decode_exec_err = 1; break; }
                        if (stepped_ids && (size_t)(n_stepped + 1) <= step_cap) stepped_ids[n_stepped++] = inj_ec_last_tok;
                        (void)ps_exec_slot_finish_inject(single_ec, n_gen, n_gen + 1);
                        if (stream && wire_v2 && single_ec->n_spans > 0) {
                            const PsExecSpan *espn = &single_ec->spans[single_ec->n_spans - 1];
                            int eok = (espn->trap == PS_EXEC_TRAP_OK && espn->exit_code == 0);
                            if (send_oa_decoder_exec_vm(fd, espn->call_index, eok) < 0) {
                                client_aborted = 1;
                                break;
                            }
                        }
                    }
                    if (n_gen >= max_tok) break;
                    cur_is_forced = 0;
                    sp_cfg.recent_tokens = gen_ids;
                    sp_cfg.n_recent_tokens = n_gen;
                    cur_tok = sample_filtered_token(sv->sess, &sp_cfg, active_rng, suppress_tool_call);
                    cur_lp = (gen_lps != NULL) ? compute_sampled_logprob(sv->sess, cur_tok) : 0.0f;
                    cur_has_lp = (gen_lps != NULL) ? 1 : 0;
                    continue;
                }
                if (q4_exec_prefill(sv, batch, batch_n, 1, seq) != 0) { decode_exec_err = 1; break; }
                if (stepped_ids && (size_t)(n_stepped + batch_n) <= step_cap) {
                    memcpy(stepped_ids + n_stepped, batch, (size_t)batch_n * sizeof(int32_t));
                    n_stepped += batch_n;
                }
                if (inj_stop) {
                    xml_skipped_toks++; /* Count deterministically closed <|im_end|> too */
                    break;
                }
                if (n_gen >= max_tok) break;
                cur_is_forced = 0;
                sp_cfg.recent_tokens = gen_ids;
                sp_cfg.n_recent_tokens = n_gen;
                cur_tok = sample_filtered_token(sv->sess, &sp_cfg, active_rng, suppress_tool_call);
                cur_lp = (gen_lps != NULL) ? compute_sampled_logprob(sv->sess, cur_tok) : 0.0f;
                cur_has_lp = (gen_lps != NULL) ? 1 : 0;
                continue;
            }
        }

        sp_cfg.recent_tokens = gen_ids;
        sp_cfg.n_recent_tokens = n_gen;

        int step_mtp_ok = use_mtp && !cur_is_forced && !dh_need_t1 && tool_choice_satisfied && sv->drafter_mode != 4;
        if (step_mtp_ok && sp.phase == 1 && think_budget >= 0 && reasoning_toks + draft_k + 1 >= think_budget) {
            step_mtp_ok = 0;
        }

        if (step_mtp_ok) {
            /* One-shot DFlash2 EMA refresh upon entering code/answer phase (phase 2) so low-accept <think> prose never starves code drafting. */
            if (sp.phase == 2 && !phase2_ema_refreshed) {
                phase2_ema_refreshed = 1;
                if (sv->ema_tau_dflash < 4.0) sv->ema_tau_dflash = 4.5;
            }
            int32_t ng_cand[8];
            int ng_unique = 0;
            int ng_k = 0;
            if (stepped_ids && n_stepped >= 2 && (size_t)(n_stepped + 1) <= step_cap) {
                /* Include cur_tok at the tail so q4_ngram_propose predicts tokens AFTER cur_tok (avoiding 1-token lag). */
                stepped_ids[n_stepped] = cur_tok;
                ng_k = q4_ng_auth_propose_locked(sv, stepped_ids, n_stepped + 1, 6, ng_cand, &ng_unique);
            }
            coax_t_ScGpuPolicy gpol = sc_gpu_default_policy();
            if (draft_k > 0) {
                if (draft_k < gpol.max_k_dflash) gpol.max_k_dflash = draft_k;
                if (draft_k < gpol.max_k_mtp_c1) gpol.max_k_mtp_c1 = draft_k;
            }
            coax_t_ScGpuQuery gq;
            memset(&gq, 0, sizeof(gq));
            gq.concurrency       = 1;
            gq.forced_mode       = (uint8_t)sv->drafter_mode;
            gq.scaffold_k        = 0;
            gq.ngram_k           = ng_k;
            gq.ngram_unique      = ng_unique ? true : false;
            gq.dflash_loaded     = qwen4_session_dflash_ready(sv->sess) ? true : false;
            gq.mtp_loaded        = (!gq.dflash_loaded && qwen4_session_mtp_ready(sv->sess)) ? true : false;
            if (gq.dflash_loaded && !gq.mtp_loaded) {
                /* No separate MTP fallback: let exact roofline sp_d > 1.0 gate DFlash2 instead of H100's 3.5 MTP-crossover floor. */
                gpol.tau_dflash_min = 1.6;
            }
            gq.ema_tau_dflash    = (sv->ema_tau_dflash > 0.0) ? sv->ema_tau_dflash : 4.5;
            gq.ema_accept_mtp    = (sv->ema_accept_mtp > 0.0) ? sv->ema_accept_mtp : 0.72;
            gq.temperature       = (double)sp_cfg.temperature;
            gq.base_decode_ms    = (sv->calib_base_ms > 0.05) ? sv->calib_base_ms : 11.0;
            gq.verify_per_tok_ms = (sv->calib_gamma_ms >= 0.0) ? sv->calib_gamma_ms : 0.70;
            gq.dflash_draft_ms   = 1.20;
            gq.mtp_draft_ms      = 0.55;
            coax_t_ScGpuDecision gdec = sc_gpu_select(gpol, gq);
            int cur_pos_k2d = qwen4_session_pos(sv->sess);
            int k2d_bkt = 0;
#ifdef QWEN4_HAS_COAX_BUNDLE
            k2d_bkt = (int)q4_k2d_cell_index(1, (int64_t)cur_pos_k2d);
            if (sv->drafter_mode == 0 && jf_hybrid_n == 0 && gdec.status == COAX_ScStatus_ok &&
                (gdec.drafter == COAX_ScGpuDrafter_dflash2 || gdec.drafter == COAX_ScGpuDrafter_mtp)) {
                coax_v_t_Q4K2dCell kv = { sv->k2d_cells, 16 };
                coax_t_Q4K2dDrafterKind dkind = (gdec.drafter == COAX_ScGpuDrafter_dflash2)
                    ? COAX_Q4K2dDrafterKind_dflash2 : COAX_Q4K2dDrafterKind_mtp;
                coax_t_Q4K2dDecision k2d = q4_k2d_choose(kv, dkind, gdec.k, 1, (int64_t)cur_pos_k2d);
                k2d_bkt = (int)k2d.cell_idx;
                if (k2d.bypass_drafter || k2d.k <= 0) {
                    gdec.drafter = COAX_ScGpuDrafter_off;
                    gdec.k = 0;
                } else if (k2d.k < gdec.k) {
                    gdec.k = k2d.k;
                }
            }
#endif
            q4_atomic_store_int(&sv->last_spec_bucket, k2d_bkt);

            if (jf_hybrid_n > 0 || (gdec.status == COAX_ScStatus_ok && gdec.drafter != COAX_ScGpuDrafter_off && gdec.k > 0)) {
                qwen4_session_set_spec_bypass(sv->sess, 0);
                int dk_use = (jf_hybrid_n > 0) ? draft_k : (int)gdec.k;
                if (dk_use > 8) dk_use = 8;
                const int32_t *ext_p = NULL;
                int ext_n = 0;
                int ext_scaf = 0;
                int call_mode = sv->drafter_mode;
                if (jf_hybrid_n > 0) {
                    ext_p = jf_hybrid_ids;
                    ext_n = jf_hybrid_n;
                    ext_scaf = 2; /* Deterministic grammar jump-forward clamped into DFlash2 B=8! */
                    call_mode = 2;
                    cd_ctx.jump_bursts++;
                    cd_ctx.jump_tokens += jf_hybrid_n;
                } else if (gdec.drafter == COAX_ScGpuDrafter_ngram_ast && ng_k > 0) {
                    if (gq.dflash_loaded && ng_k < draft_k) {
                        /* Hybrid N-gram + DFlash2 B=8 clamping: clamp ng_k exact workspace/prompt tokens as
                           a lossless prefix (ext_scaf=3) and let DFlash2 draft the remaining (draft_k - ng_k)
                           slots in one full B=8 pass instead of truncating the burst to K=ng_k! */
                        ext_p = ng_cand;
                        ext_n = ng_k;
                        ext_scaf = 3;
                        dk_use = (draft_k > 7) ? 7 : draft_k;
                        call_mode = 2;
                    } else {
                        ext_p = ng_cand;
                        ext_n = (ng_k < dk_use) ? ng_k : dk_use;
                        call_mode = 3;
                    }
                } else if (gdec.drafter == COAX_ScGpuDrafter_dflash2) {
                    call_mode = 2;
                } else if (gdec.drafter == COAX_ScGpuDrafter_mtp) {
                    call_mode = 1;
                }
                int32_t acc[16];
                int32_t bonus = 0;
                int drafted_k = dk_use;
                int used_dr = (jf_hybrid_n > 0) ? 1 : (int)gdec.drafter;
                Q4CdSpecCbCtx cd_cb = { &cd_ctx, (int)sp.phase, 0 };
                Qwen4ExecCloseCheckFn cb_fn = (cd_ctx.mode != Q4_CD_OFF) ? q4_cd_exec_close_cb : NULL;
                void *cb_ctx = (cd_ctx.mode != Q4_CD_OFF) ? (void *)&cd_cb : NULL;
                cd_ctx.decode_steps++;
                double t_sp0 = now_ms();
                int na = qwen4_step_mtp_ext(sv->sess, cur_tok, dk_use, call_mode,
                                            ext_p, ext_n, ext_scaf, cb_fn, cb_ctx,
                                            &sp_cfg, active_rng, acc, &bonus, &drafted_k, &used_dr);
                double sp_ms = now_ms() - t_sp0;
                if (na < 0) { decode_exec_err = 1; break; }
                q4_atomic_add_i64(&sv->gpu_step_heartbeat, 1);
                q4_atomic_store_int(&sv->last_spec_k, drafted_k);
                q4_atomic_store_i64(&sv->last_step_us, (int64_t)(sp_ms * 1000.0));
                if (na >= 0 && na < 9) (void)q4_atomic_add_i64(&sv->spec_accept_hist[na], 1);
#ifdef QWEN4_HAS_COAX_BUNDLE
                if (sv->drafter_mode == 0 && jf_hybrid_n == 0 && drafted_k >= 0 && drafted_k <= 7) {
                    coax_v_t_Q4K2dCell kv = { sv->k2d_cells, 16 };
                    (void)q4_k2d_observe(kv, 1, (int64_t)cur_pos_k2d,
                                         (int64_t)drafted_k, (int64_t)(na <= drafted_k ? na : drafted_k), sp_ms);
                }
#endif
                if (cd_cb.trunc_hit) cd_ctx.dflash_truncs++;
                if (cd_ctx.mode != Q4_CD_OFF && sp.phase >= 2) cd_ctx.dflash_accepted += na;
                if (stepped_ids && (size_t)(n_stepped + 1 + na) <= step_cap) {
                    stepped_ids[n_stepped++] = cur_tok;
                    for (int k = 0; k < na; k++) stepped_ids[n_stepped++] = acc[k];
                }
                mtp_steps++;
                mtp_accepted_sum += na;
                q4_metrics_obs_spec_drafter(sv, used_dr, drafted_k, na, drafted_k);
                int stop_in_acc = 0;
                int dh_burst_act = 0;
                for (int a = 0; a < na && n_gen < max_tok; a++) {
                    if (qwen4_tokenizer_is_stop(tok, acc[a])) {
                        hit_stop = 1;
                        stop_in_acc = 1;
                        if (q4_push_stop_delta(fd, stream, is_responses, wire_v2, &sp, tok, acc[a],
                                               req_id, sv->model_id, created, &tool_idx,
                                               &full_reason, &full_content) < 0) {
                            client_aborted = 1;
                        }
                        break;
                    }
                    gen_ids[n_gen] = acc[a];
                    if (gen_lps) { gen_lps[n_gen] = 0.0f; gen_has_lp[n_gen] = 0; }
                    n_gen++;
                    int ph_a = (int)sp.phase;
                    if (ph_a == 1 && acc[a] == QWEN4_TOK_THINK_CLOSE) {
                        token_id_closed_think = 1;
                    }
                    Qwen4ParseDelta da = {0};
                    qwen4_stream_parser_push_token(&sp, tok, acc[a], &da, err, sizeof(err));
                    if (cd_ctx.mode != Q4_CD_OFF && ph_a >= 2) {
                        (void)q4_cd_advance_token(&cd_ctx, acc[a]);
                    }
                    if (dh_ctx.active && dh_burst_act == 0) {
                        int act_a = q4_dh_on_token(&dh_ctx, sv, sv->sess, acc[a], ph_a == 1);
                        if (act_a != 0) dh_burst_act = act_a;
                    }
                    record_parsed_delta(&da, (int)sp.phase, seq, is_responses ? req_id : NULL, tool_idx, &reasoning_toks,
                                        &full_reason, &full_content, &full_tools);
                    if (stream) {
                        int er = is_responses ? emit_resp_sse_delta_ex(fd, req_id, &da, &tool_idx, wire_v2)
                                              : emit_chat_sse_delta_ex(fd, req_id, sv->model_id, created, &da, &tool_idx, wire_v2);
                        if (er < 0 || q4_sock_disconnected(fd)) { client_aborted = 1; break; }
                    } else {
                        tool_idx += (int)da.n_calls;
                    }
#ifdef QWEN4_HAS_COAX_BUNDLE
                    if (repeat_loop_abort && n_gen >= repeat_ngram_min) {
                        coax_rv_s32 grv = { gen_ids, (int64_t)n_gen };
                        if (q4_repeat_ngram_loop_detect(grv, (int64_t)repeat_ngram_k, (int64_t)repeat_ngram_min)) {
                            hit_repeat_loop = 1;
                            break;
                        }
                    }
#endif
                }
                if (client_aborted || stop_in_acc || hit_repeat_loop || n_gen >= max_tok) break;
                if (dh_ctx.active && dh_burst_act == 1 && dh_ctx.has_ckpt && sp.phase == 1) {
                    int retracted_burst = n_gen - dh_ctx.ckpt_n_gen;
                    int32_t fail_toks[16];
                    int n_fail = 0;
                    for (int fi = dh_ctx.ckpt_n_gen; fi < n_gen && n_fail < 16; fi++) {
                        fail_toks[n_fail++] = gen_ids[fi];
                    }
                    int rest_pos = 0;
                    if (qwen4_harness_ckpt_restore(sv->sess, 0, &rest_pos) == 0) {
                        req_retractions++;
                        q4_atomic_add_i64(&sv->num_retractions_total, 1);
                        n_stepped = rest_pos;
                        n_gen = dh_ctx.ckpt_n_gen;
                        reasoning_toks = dh_ctx.ckpt_reason_toks;
                        if (stream && wire_v2) {
                            if (send_oa_decoder_harness(fd, 3, "gdn_rollback",
                                                        retracted_burst > 0 ? retracted_burst : 0,
                                                        "ngram_repeat") < 0) {
                                client_aborted = 1;
                                break;
                            }
                        }
                        if (full_reason.data && dh_ctx.ckpt_reason_len <= full_reason.len) {
                            full_reason.len = dh_ctx.ckpt_reason_len;
                            full_reason.data[full_reason.len] = '\0';
                        }
                        coax_v_t_Q4DhState st_v = { &dh_ctx.st, 1 };
                        coax_rv_s32 ft_rv = { fail_toks, (int64_t)n_fail };
                        q4_dh_record_rollback(st_v, dh_ctx.ckpt_dh_step, ft_rv);
                        const char *cue = "\n[Loop detected — taking a different approach.]\n";
                        size_t n_cue = 0;
                        if (qwen4_tokenize_segment(tok, cue, strlen(cue), 0, forced_q, 64, &n_cue) == QWEN4_OK && n_cue > 0) {
                            forced_len = (int)n_cue;
                            forced_head = 1;
                            cur_tok = forced_q[0];
                            cur_is_forced = 1;
                            cur_lp = 0.0f;
                            cur_has_lp = 1;
                            continue;
                        }
                    }
                } else if (dh_ctx.active && dh_burst_act == 2 && sp.phase == 1 && !think_close_forced) {
                    if (stream && wire_v2) {
                        if (send_oa_decoder_harness(fd, 2, "loop_detected", 0, "think_loop_budget_exhausted") < 0) {
                            client_aborted = 1;
                            break;
                        }
                    }
                    think_close_forced = 1;
                    saw_post_think_nl = 1;
                    forced_head = 0;
                    forced_len = 0;
                    if (nl_id >= 0) forced_q[forced_len++] = nl_id;
                    forced_q[forced_len++] = QWEN4_TOK_THINK_CLOSE;
                    if (nl_id >= 0) forced_q[forced_len++] = nl_id;
                    cur_tok = forced_q[forced_head++];
                    cur_is_forced = 1;
                    cur_lp = 0.0f;
                    cur_has_lp = 1;
                    continue;
                }
                if (cd_ctx.mode != Q4_CD_OFF && sp.phase >= 2) {
                    /* Verify bonus token against grammar; if truncated or invalid, resample directly
                       from verify_logits[na] (already in s->logits_buf) with ZERO extra GPU pass! */
                    Q4CdStateSnap bonus_st = q4_cd_snap_from_ctx(&cd_ctx);
                    if (cd_cb.trunc_hit || !q4_cd_tok_allowed_snap(&cd_ctx, &bonus_st, bonus, NULL)) {
                        sp_cfg.recent_tokens = gen_ids;
                        sp_cfg.n_recent_tokens = n_gen;
                        bonus = q4_sample_constrained(&cd_ctx, sv->sess, &sp_cfg, active_rng, suppress_tool_call);
                    } else {
                        cd_ctx.mask_calls++;
                        cd_ctx.fast_hits++;
                    }
                }
                if (dh_ctx.active) {
                    sp_cfg.recent_tokens = gen_ids;
                    sp_cfg.n_recent_tokens = n_gen;
                    q4_dh_prepare_sample(&dh_ctx, sv, sv->sess, &sp_cfg, &step_sp,
                                         sp.phase == 1, reasoning_toks, think_budget, has_tools != 0,
                                         n_stepped, n_gen, full_reason.len, &dh_need_t1);
                    if (dh_need_t1 && !(cd_ctx.mode != Q4_CD_OFF && sp.phase >= 2)) {
                        bonus = sample_filtered_token(sv->sess, &step_sp, active_rng, suppress_tool_call);
                    }
                }
                cur_tok = bonus;
                cur_is_forced = 0;
                cur_lp = (gen_lps != NULL) ? compute_sampled_logprob(sv->sess, cur_tok) : 0.0f;
                cur_has_lp = (gen_lps != NULL) ? 1 : 0;
                continue;
            }
            q4_metrics_obs_spec_drafter(sv, 0, 0, 0, 0);
        }
        {
            forced_head = 0;
            forced_len = 0;
            cur_is_forced = 0;
            cd_ctx.decode_steps++;
            int cur_pos_t1 = qwen4_session_pos(sv->sess);
            qwen4_session_set_spec_bypass(sv->sess, 1);
            double t_st0 = now_ms();
            if (q4_exec_step(sv, cur_tok, 1, seq) != 0) { decode_exec_err = 1; break; }
            double st1_ms = now_ms() - t_st0;
            q4_atomic_store_int(&sv->last_spec_k, 0);
            q4_atomic_store_i64(&sv->last_step_us, (int64_t)(st1_ms * 1000.0));
            (void)q4_atomic_add_i64(&sv->spec_accept_hist[0], 1);
#ifdef QWEN4_HAS_COAX_BUNDLE
            q4_atomic_store_int(&sv->last_spec_bucket, (int)q4_k2d_cell_index(1, (int64_t)cur_pos_t1));
            if (sv->drafter_mode == 0) {
                coax_v_t_Q4K2dCell kv = { sv->k2d_cells, 16 };
                (void)q4_k2d_observe(kv, 1, (int64_t)cur_pos_t1, 0, 0, st1_ms);
            }
#endif
            if (stepped_ids && (size_t)(n_stepped + 1) <= step_cap) {
                stepped_ids[n_stepped++] = cur_tok;
            }
            sp_cfg.n_recent_tokens = n_gen;
            q4_dh_prepare_sample(&dh_ctx, sv, sv->sess, &sp_cfg, &step_sp,
                                 sp.phase == 1, reasoning_toks, think_budget, has_tools != 0,
                                 n_stepped, n_gen, full_reason.len, &dh_need_t1);
            cur_tok = (cd_ctx.mode != Q4_CD_OFF && sp.phase >= 2)
                          ? q4_sample_constrained(&cd_ctx, sv->sess, &step_sp, active_rng, suppress_tool_call)
                          : sample_filtered_token(sv->sess, &step_sp, active_rng, suppress_tool_call);
            cur_lp = (gen_lps != NULL) ? compute_sampled_logprob(sv->sess, cur_tok) : 0.0f;
            cur_has_lp = (gen_lps != NULL) ? 1 : 0;
        }
    }

    if (decode_exec_err) {
        const char *se = qwen4_session_error(sv->sess);
        char msg[384];
        snprintf(msg, sizeof(msg), "%s", (se && se[0]) ? se : "decode step failed");
        q4_recover_slot_after_gpu_error_locked(sv, sv->sess);
        q4_srv_hybrid_dec_lock(sv, pfx_lock_rc);
        q4_refresh_pool_snaps_locked(sv);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX);
        q4_metrics_obs_osl(sv, n_gen);
        q4_metrics_obs_e2e_ms(sv, now_ms() - t_req0);
        q4_atomic_store_i64(&sv->allocated_mb, qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL));
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        if (!client_aborted) {
            if (stream) {
                q4_emit_sse_failed(fd, is_responses, req_id, msg);
            } else {
                send_error_json(fd, 500, "Internal Server Error", msg);
            }
        }
        free(single_ec);
        q4_cd_free(&cd_ctx);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        qwen4_stream_parser_free(&sp);
        prepared_prompt_free(&pp);
        buf_free(&tools_buf);
        buf_free(&full_reason);
        buf_free(&full_content);
        buf_free(&full_tools);
        image_list_free(&imgs);
        free(stepped_ids);
        free(gen_ids);
        free(gen_lps);
        free(gen_has_lp);
        return;
    }

    if (!client_aborted && max_tok > 0) {
        Qwen4ParseDelta dfin = {0};
        qwen4_stream_parser_finish(&sp, &dfin, err, sizeof(err));
        record_parsed_delta(&dfin, (int)sp.phase, seq, is_responses ? req_id : NULL, tool_idx, &reasoning_toks,
                            &full_reason, &full_content, &full_tools);
        if (stream) {
            int er = is_responses ? emit_resp_sse_delta_ex(fd, req_id, &dfin, &tool_idx, wire_v2)
                                  : emit_chat_sse_delta_ex(fd, req_id, sv->model_id, created, &dfin, &tool_idx, wire_v2);
            if (er < 0) client_aborted = 1;
        } else {
            tool_idx += (int)dfin.n_calls;
        }
    }

    double decode_ms = now_ms() - t_dec0;
    double tok_per_s = (decode_ms > 0.0 && n_gen > 0) ? ((double)n_gen * 1000.0 / decode_ms) : 0.0;
    double avg_accept = (mtp_steps > 0) ? ((double)mtp_accepted_sum / (double)mtp_steps) : 0.0;
    if (!client_aborted && tok_per_s > 0.0 && n_gen >= 4) {
        q4_atomic_store_i64(&sv->last_c1_milli_tok_s, (int64_t)llround(tok_per_s * 1000.0));
        if (mtp_steps > 0) {
            q4_atomic_store_i64(&sv->last_spec_accept_milli, 1000LL + (int64_t)llround(avg_accept * 1000.0));
        }
    }
    int req_eos_fallback = qwen4_session_consume_eos_fallback(sv->sess);
    if (req_eos_fallback) hit_stop = 1;
    const char *finish_reason = client_aborted ? "aborted"
                              : (hit_repeat_loop ? "repeat_loop"
                              : (hit_empty_shelf ? "empty_shelf"
                              : ((tool_idx > 0) ? "tool_calls" : (hit_stop ? "stop" : "length"))));
    const char *stop_reason_val = client_aborted ? "aborted"
                                : (hit_repeat_loop ? "repeat_loop"
                                : (hit_empty_shelf ? "empty_shelf"
                                : ((tool_idx > 0) ? "tool_calls"
                                : (hit_stop ? (req_eos_fallback ? "grammar_eos_fallback" : "eos") : "max_tokens"))));
    const char *stop_detail_kv = (req_eos_fallback && strcmp(finish_reason, "stop") == 0)
                                     ? ",\"stop_detail\":\"grammar_eos_fallback\""
                                     : "";

    Qwen4DroppedRouteTelemetry drop_tel;
    qwen4_session_get_dropped_route_telemetry(sv->sess, &drop_tel);
    char active_cid_snap[128] = {0};
    {
        const char *acid = qwen4_session_active_cartridge_id(sv->sess);
        if (acid && acid[0]) snprintf(active_cid_snap, sizeof(active_cid_snap), "%s", acid);
    }

    /* Single coalescing Snapshot-B prefix save per turn (covers prompt-only, completed decode, AND mid-decode abort!):
       - Fast path: when generated tokens already match canonical Qwen4 framing, save `stepped_ids` directly (0 extra GPU ops).
       - Whitespace-resync path: if the model emitted leading/trailing whitespace in `<think>...</think>` or whitespace-only
         `content` before `<tool_call>` (which `chat-encode.coax` / client `.strip()` trims on Turn 2), re-encode the
         canonical assistant turn onto the longest cached prefix so Turn 2 still achieves a 100% Snapshot-B cache hit! */
    int has_nonws_content = (full_content.len > 0 && !is_ascii_ws_only(full_content.data, full_content.len));
    int stepped_pos = qwen4_session_pos(sv->sess);
    if (imgs.count == 0 && stepped_ids && stepped_pos >= pp.n_ids && stepped_pos == n_stepped) {
        int saved_canon = 0;
        if (stepped_pos > pp.n_ids && cache_prompt && !client_aborted && hit_stop) {
            int reason_has_outer_ws = (full_reason.len > 0 &&
                ((unsigned char)full_reason.data[0] <= ' ' ||
                 (unsigned char)full_reason.data[full_reason.len - 1] <= ' '));
            int content_has_trimmed_ws = (full_content.len > 0 &&
                (!has_nonws_content ||
                 (unsigned char)full_content.data[0] <= ' ' ||
                 (unsigned char)full_content.data[full_content.len - 1] <= ' '));
            if (reason_has_outer_ws || content_has_trimmed_ws || pp.canon_ids != NULL) {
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
                copts_one.reasoning_effort = effort_code_label(pp.effort_code);
                int32_t *one_ids = NULL, *one_lab = NULL;
                size_t n_one = 0;
                int one_eff = 0;
                if (qwen4_encode_chat_tokens(tok, one_msg.data, one_msg.len, NULL, 0, &copts_one,
                                             &one_ids, &one_lab, &n_one, &one_eff, err, sizeof(err)) == QWEN4_OK &&
                    one_ids && n_one > 6) {
                    /* Locate assistant turn `<|im_start|>assistant\n<think>` inside `one_ids` */
                    size_t body_off = 0;
                    for (size_t k = 1; k + 2 < n_one; k++) {
                        if (one_ids[k] == QWEN4_TOK_IM_START) {
                            for (size_t t = k + 1; t < n_one && t <= k + 16; t++) {
                                if (one_ids[t] == QWEN4_TOK_IM_START || one_ids[t] == QWEN4_TOK_IM_END) break;
                                if (one_ids[t] == QWEN4_TOK_THINK_OPEN) {
                                    body_off = t + 1;
                                    if (pp.effort_code == 0 && body_off < n_one && one_ids[body_off] == QWEN4_TOK_THINK_CLOSE) {
                                        body_off++;
                                    }
                                    break;
                                }
                            }
                            if (body_off > 0) break;
                        }
                    }
                    /* Include up through `<|im_end|>` */
                    size_t end_off = n_one;
                    while (end_off > body_off && one_ids[end_off - 1] != QWEN4_TOK_IM_END) end_off--;
                    if (body_off > 0 && end_off > body_off) {
                        const int32_t *base_ids = pp.canon_ids ? pp.canon_ids : pp.ids;
                        int base_n = pp.canon_ids ? pp.n_canon_ids : pp.n_ids;
                        int suf_n = (int)(end_off - body_off);
                        int canon_total = base_n + suf_n;
                        if (canon_total + 4 < sess_max_ctx) {
                            int32_t *canon_full = (int32_t *)malloc((size_t)canon_total * sizeof(int32_t));
                            if (canon_full) {
                                memcpy(canon_full, base_ids, (size_t)base_n * sizeof(int32_t));
                                memcpy(canon_full + base_n, one_ids + body_off, (size_t)suf_n * sizeof(int32_t));
                                int base = qwen4_prefix_restore(sv->sess, canon_full, base_n);
                                if (qwen4_prefill(sv->sess, canon_full + base, canon_total - base, 1) == 0) {
                                    qwen4_session_set_next_save_kind(sv->sess, 0, 1);
                                    qwen4_prefix_save(sv->sess, canon_full, canon_total);
                                    if (sv->l3_store) {
                                        int prev_l3 = psionic_l3_query_committed_prefix(
                                            sv->l3_store, sv->l3_model_sha32, qwen4_session_l3_quant_profile(sv->sess),
                                            req_tc.salt_id, sv->encrypt_disk_cache ? req_tc.enc_key : NULL,
                                            canon_full, canon_total, NULL);
                                        if (cached_toks > prev_l3) prev_l3 = cached_toks;
                                        (void)qwen4_l3_commit_session(
                                            sv->sess, sv->l3_store, sv->l3_model_sha32,
                                            req_tc.salt_id, sv->encrypt_disk_cache ? req_tc.enc_key : NULL,
                                            cache_prompt, canon_full, canon_total, prev_l3, 0);
                                    }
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
            if (cache_prompt && !saved_seed_turn && (stepped_pos > pp.n_ids || stepped_pos > cached_toks)) {
                qwen4_session_set_next_save_kind(sv->sess, (max_tok == 0) ? 1 : 0, 1);
                qwen4_prefix_save(sv->sess, stepped_ids, stepped_pos);
                q4_srv_hybrid_record_save(sv, req_tc.salt_id, stepped_pos, (max_tok == 0) ? 1 : 0, 1, wall_epoch_ms(),
                                          sv->cache_ttl_sec > 0 ? (int64_t)sv->cache_ttl_sec * 1000LL : 0);
            }
            if (sv->l3_store && stepped_pos > 0) {
                int prev_l3 = psionic_l3_query_committed_prefix(
                    sv->l3_store, sv->l3_model_sha32, qwen4_session_l3_quant_profile(sv->sess),
                    req_tc.salt_id, sv->encrypt_disk_cache ? req_tc.enc_key : NULL,
                    stepped_ids, stepped_pos, NULL);
                if (cached_toks > prev_l3) prev_l3 = cached_toks;
                (void)qwen4_l3_commit_session(
                    sv->sess, sv->l3_store, sv->l3_model_sha32,
                    req_tc.salt_id, sv->encrypt_disk_cache ? req_tc.enc_key : NULL,
                    cache_prompt, stepped_ids, stepped_pos, prev_l3, 0);
            }
            if (stepped_pos > pp.n_ids) {
                qwen4_ws_drafter_ingest_session(&sv->ws_drafter, stepped_ids, stepped_pos);
            }
        }
    } else if (sv->l3_store && !client_aborted) {
        (void)qwen4_l3_commit_session(
            sv->sess, sv->l3_store, sv->l3_model_sha32,
            req_tc.salt_id, sv->encrypt_disk_cache ? req_tc.enc_key : NULL,
            cache_prompt, pp.ids, pp.n_ids, cached_toks, 0);
    }
    if (!cache_prompt) {
        q4_reset_slot_session(sv, sv->sess);
    }
    q4_srv_hybrid_dec_lock(sv, pfx_lock_rc);
    q4_refresh_pool_snaps_locked(sv);

    if (client_aborted) {
        if (stream) (void)q4_async_sse_finish_and_stop(fd, 0);
        q4_atomic_add_i64(&sv->aborted_requests, 1);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_ABORTED);
    } else {
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_2XX);
    }
    q4_metrics_obs_osl(sv, n_gen);
    q4_metrics_obs_e2e_ms(sv, now_ms() - t_req0);
    q4_atomic_store_i64(&sv->allocated_mb, qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL));
    q4_atomic_store_int(&sv->engine_busy, 0);
    q4_atomic_store_int(&sv->sv_mu_held, 0);
    q4_mutex_unlock(&sv->mu);

    write_capture_trace_line(sv, req_id, hdr, hdr_len, body, end, is_responses,
                             pp.effort_code, tc_mode, finish_reason, client_aborted,
                             pp.ids, pp.n_ids, cached_toks,
                             gen_ids, gen_lps, gen_has_lp, n_gen, reasoning_toks);

    if (!client_aborted) {
        Buf resp_out_items = {0};
        if (is_responses) {
            q4_commit_stored_response(sv, tok, req_id, req_tc.salt_id, &resp_ex, &tools_buf, &pp,
                                      imgs.count > 0 ? 1 : 0, preserve_thinking_flag,
                                      &full_reason, &full_content, has_nonws_content,
                                      &full_tools, tool_idx, max_tok, &resp_out_items);
        }
        Buf usage_json = {0}, meta_json = {0};
        q4_format_usage_and_meta_json(sv, &usage_json, &meta_json, is_responses,
                                      pp.n_ids, n_gen, reasoning_toks,
                                      cached_toks, req_dev_toks, req_host_toks, req_l3_toks, req_retractions);

        Buf metrics_json = {0};
        buf_addf(&metrics_json,
                 "{\"ttftMs\":%.2f,\"prefillMs\":%.2f,\"decodeMs\":%.2f,\"decodeTokPerSec\":%.2f,"
                 "\"mtpActive\":%s,\"draftK\":%d,\"avgAccept\":%.3f,\"xmlSkippedTokens\":%d,\"visionTokens\":%d,"
                 "\"constrainedMode\":\"%s\",\"constrainedMaskUs\":%.1f,\"constrainedMaskCalls\":%d,"
                 "\"constrainedFastHits\":%d,\"constrainedFallbackScans\":%d,\"jumpForwardTokens\":%d,"
                 "\"jumpForwardBursts\":%d,\"dflashGrammarTruncs\":%d,\"dflashGrammarAccepted\":%d,"
                 "\"decodeSteps\":%d}",
                 ttft_ms, prefill_ms, decode_ms, tok_per_s,
                 use_mtp ? "true" : "false", use_mtp ? draft_k : 0, avg_accept, xml_skipped_toks, pp.n_vis_tokens,
                 q4_cd_mode_label(cd_ctx.mode), cd_ctx.mask_total_us, cd_ctx.mask_calls,
                 cd_ctx.fast_hits, cd_ctx.fallback_scans, cd_ctx.jump_tokens,
                 cd_ctx.jump_bursts, cd_ctx.dflash_truncs, cd_ctx.dflash_accepted,
                 cd_ctx.decode_steps);

        Buf pstel_json = {0};
        buf_addf(&pstel_json,
                 "{\"stop_reason\":\"%s\",\"token_id_closed_think\":%s,\"think_close_forced\":%s,"
                 "\"think_close_token_id\":%d,\"cartridge_active\":%s,\"cartridge_id\":",
                 stop_reason_val,
                 token_id_closed_think ? "true" : "false",
                 think_close_forced ? "true" : "false",
                 (int)QWEN4_TOK_THINK_CLOSE,
                 drop_tel.active ? "true" : "false");
        if (active_cid_snap[0]) buf_add_json_str(&pstel_json, active_cid_snap, strlen(active_cid_snap));
        else buf_adds(&pstel_json, "null");
        buf_addf(&pstel_json,
                 ",\"dropped_route_mass\":{\"prefill_mean\":%.6f,\"prefill_p95\":%.6f,"
                 "\"early_think_mean\":%.6f,\"max_layer\":%.6f,\"prefill_tokens\":%d,\"early_think_tokens\":%d}}",
                 (double)drop_tel.prefill_mean, (double)drop_tel.prefill_p95,
                 (double)drop_tel.early_think_mean, (double)drop_tel.max_layer,
                 drop_tel.active ? drop_tel.prefill_tokens : pp.n_ids,
                 drop_tel.active ? drop_tel.early_think_tokens : (n_gen < 64 ? n_gen : 64));

        if (stream) {
            if (wire_v2) {
                if (cd_ctx.mode != Q4_CD_OFF || cd_ctx.jump_tokens > 0 || req_eos_fallback != 0) {
                    (void)send_oa_decoder_grammar(fd, cd_ctx.jump_tokens, req_eos_fallback != 0);
                }
            }
            Buf fin = {0};
            if (is_responses) {
                buf_adds(&fin, "{\"type\":\"response.completed\",\"response\":{\"id\":");
                buf_add_json_str(&fin, req_id, strlen(req_id));
                buf_adds(&fin, ",\"object\":\"response\",\"status\":\"completed\",\"model\":");
                buf_add_json_str(&fin, sv->model_id, strlen(sv->model_id));
                buf_addf(&fin, ",\"store\":%s,\"stop_reason\":\"%s\"%s,\"output\":%s,\"usage\":%s,\"meta_info\":%s,\"psionic_metrics\":%s,\"psionic_telemetry\":%s",
                         (resp_ex.will_store && !sv->zdr_mode) ? "true" : "false",
                         stop_reason_val,
                         stop_detail_kv,
                         (max_tok == 0 || !resp_out_items.data) ? "[]" : resp_out_items.data,
                         usage_json.data, meta_json.data, metrics_json.data, pstel_json.data);
                q4_dh_append_json_field(&fin, &dh_ctx);
                q4_exec_append_spans_field(&fin, single_ec ? single_ec->spans : NULL,
                                           single_ec ? single_ec->n_spans : 0, exec_vm_en);
                buf_adds(&fin, "}}");
                send_sse_event(fd, "response.completed", fin.data);
            } else {
                Buf fchk = {0};
                buf_adds(&fchk, "{\"id\":");
                buf_add_json_str(&fchk, req_id, strlen(req_id));
                buf_addf(&fchk, ",\"object\":\"chat.completion.chunk\",\"created\":%" PRId64 ",\"model\":", created);
                buf_add_json_str(&fchk, sv->model_id, strlen(sv->model_id));
                buf_addf(&fchk, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\",\"stop_reason\":\"%s\"%s}],\"stop_reason\":\"%s\"%s}",
                         finish_reason, stop_reason_val, stop_detail_kv, stop_reason_val, stop_detail_kv);
                send_sse_event(fd, NULL, fchk.data);
                buf_free(&fchk);

                buf_adds(&fin, "{\"id\":");
                buf_add_json_str(&fin, req_id, strlen(req_id));
                buf_addf(&fin, ",\"object\":\"chat.completion.chunk\",\"created\":%" PRId64 ",\"model\":", created);
                buf_add_json_str(&fin, sv->model_id, strlen(sv->model_id));
                buf_addf(&fin, ",\"choices\":[],\"stop_reason\":\"%s\",\"usage\":%s,\"meta_info\":%s,\"psionic_metrics\":%s,\"psionic_telemetry\":%s",
                         stop_reason_val, usage_json.data, meta_json.data, metrics_json.data, pstel_json.data);
                q4_dh_append_json_field(&fin, &dh_ctx);
                q4_exec_append_spans_field(&fin, single_ec ? single_ec->spans : NULL,
                                           single_ec ? single_ec->n_spans : 0, exec_vm_en);
                buf_adds(&fin, "}");
                send_sse_event(fd, NULL, fin.data);
            }
            buf_free(&fin);
            (void)q4_async_sse_finish_and_stop(fd, 1);
        } else {
            Buf out = {0};
            if (is_responses) {
                buf_adds(&out, "{\"id\":");
                buf_add_json_str(&out, req_id, strlen(req_id));
                buf_addf(&out, ",\"object\":\"response\",\"created_at\":%" PRId64 ",\"status\":\"completed\",\"model\":", created);
                buf_add_json_str(&out, sv->model_id, strlen(sv->model_id));
                buf_addf(&out, ",\"store\":%s,\"output\":%s,\"output_text\":",
                         (resp_ex.will_store && !sv->zdr_mode) ? "true" : "false",
                         (max_tok == 0 || !resp_out_items.data) ? "[]" : resp_out_items.data);
                buf_add_json_str(&out, has_nonws_content ? full_content.data : "", has_nonws_content ? full_content.len : 0);
                if (tool_idx > 0) buf_addf(&out, ",\"tool_calls\":[%s]", full_tools.data ? full_tools.data : "");
                buf_addf(&out, ",\"stop_reason\":\"%s\"%s,\"usage\":%s,\"meta_info\":%s,\"psionic_metrics\":%s,\"psionic_telemetry\":%s",
                         stop_reason_val, stop_detail_kv, usage_json.data, meta_json.data, metrics_json.data, pstel_json.data);
                q4_dh_append_json_field(&out, &dh_ctx);
                q4_exec_append_spans_field(&out, single_ec ? single_ec->spans : NULL,
                                           single_ec ? single_ec->n_spans : 0, exec_vm_en);
                buf_adds(&out, "}");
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
                buf_addf(&out, "},\"finish_reason\":\"%s\",\"stop_reason\":\"%s\"%s}],\"stop_reason\":\"%s\"%s,\"usage\":%s,\"meta_info\":%s,\"psionic_metrics\":%s,\"psionic_telemetry\":%s",
                         finish_reason, stop_reason_val, stop_detail_kv, stop_reason_val, stop_detail_kv,
                         usage_json.data, meta_json.data, metrics_json.data, pstel_json.data);
                q4_dh_append_json_field(&out, &dh_ctx);
                q4_exec_append_spans_field(&out, single_ec ? single_ec->spans : NULL,
                                           single_ec ? single_ec->n_spans : 0, exec_vm_en);
                buf_adds(&out, "}");
            }
            send_json_resp_ex(fd, 200, "OK", wire_v2 ? "X-Psionic-Wire: v2\r\n" : NULL, out.data, out.len);
            buf_free(&out);
        }

        buf_free(&pstel_json);

        buf_free(&resp_out_items);
        buf_free(&usage_json);
        buf_free(&meta_json);
        buf_free(&metrics_json);
    }
    free(single_ec);
    q4_cd_free(&cd_ctx);
    q4_expanded_responses_req_free(&sv->resp_store, &resp_ex);

    psionic_secure_zero(&req_tc, sizeof(req_tc));
    qwen4_stream_parser_free(&sp);
    prepared_prompt_free(&pp);
    buf_free(&tools_buf);
    buf_free(&full_reason);
    buf_free(&full_content);
    buf_free(&full_tools);
    image_list_free(&imgs);
    free(stepped_ids);
    free(gen_ids);
    free(gen_lps);
    free(gen_has_lp);
}

/* ---- /v1/prefix-prewarm & /v1/workspace-context Endpoints ---- */

static void handle_prefix_prewarm(ServerState *sv, int fd, const char *hdr, size_t hdr_len,
                                  const char *body, size_t body_len) {
    const char *end = body + body_len;
    int add_gen = js_get_bool(body, end, "add_generation_prompt", 0);
    int system_only = js_get_bool(body, end, "system_only", 0);

    char *body_cache_salt = js_get_str_alloc(body, end, "cache_salt");
    char *req_model_str = js_get_str_alloc(body, end, "model");
    int req_tier = psionic_classify_request_tier(sv->host_request_tier, hdr, hdr_len);
    int is_priv = psionic_request_is_private(hdr, hdr_len, req_model_str);
    free(req_model_str);
    char tier_hdr_chk[32] = {0};
    int has_tier_hdr = (hdr && hdr_len > 0 && psionic_extract_http_header(hdr, hdr_len, "X-Mesh-Request-Tier", tier_hdr_chk, sizeof(tier_hdr_chk)));
    PsionicTenantCtx req_tc;
    if (sv->scoped_tier_isolation || is_priv || has_tier_hdr || req_tier != PSIONIC_REQ_TIER_LOCAL) {
        (void)psionic_derive_scoped_tenant_from_http(sv->cache_master_key, hdr, hdr_len, body_cache_salt,
                                                     sv->membership_scope_id, req_tier, is_priv, &req_tc);
    } else {
        (void)psionic_derive_tenant_from_http(sv->cache_master_key, hdr, hdr_len, body_cache_salt, &req_tc);
        req_tc.request_tier = req_tier;
        req_tc.private_flag = 0;
    }
    req_tc.salt_id = q4_mix_profile_salt(sv, req_tc.salt_id);
    if (body_cache_salt) {
        psionic_secure_zero(body_cache_salt, strlen(body_cache_salt));
        free(body_cache_salt);
    }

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
            psionic_secure_zero(&req_tc, sizeof(req_tc));
            free(effort_str); buf_free(&msgs_buf); image_list_free(&imgs);
            send_error_json(fd, 400, "Bad Request", err[0] ? err : "invalid messages array");
            return;
        }
    } else {
        buf_adds(&msgs_buf, "[]");
    }
    const char *t0 = NULL, *t1 = NULL;
    if (js_obj_get(body, end, "tools", &t0, &t1) && js_array_is_nonempty(t0, t1)) {
        buf_add(&tools_buf, t0, (size_t)(t1 - t0));
    }

    q4_mutex_lock(&sv->mu);
    q4_atomic_store_int(&sv->engine_busy, 1);
    apply_request_tenant_policy_locked(sv, &req_tc, wall_epoch_ms());
    PreparedPrompt pp;
    int prep_rc = build_prepared_prompt(sv->sess, sv->chat_template_override_src, msgs_buf.data, msgs_buf.len,
                                        tools_buf.data, tools_buf.len, &copts, &imgs, &pp, err, sizeof(err));
    free(effort_str);
    buf_free(&msgs_buf);
    buf_free(&tools_buf);
    image_list_free(&imgs);

    if (prep_rc != 0) {
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_mutex_unlock(&sv->mu);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        send_error_json(fd, 400, "Bad Request", err[0] ? err : "failed to encode prewarm prompt");
        return;
    }

    int target_toks = pp.n_ids;
    if (system_only) {
        int slen = find_system_prefix_len(pp.ids, pp.n_ids);
        if (slen > 0) target_toks = slen;
    }
    if (target_toks <= 0 || target_toks + 4 >= qwen4_session_max_ctx(sv->sess)) {
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_mutex_unlock(&sv->mu);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        prepared_prompt_free(&pp);
        send_error_json(fd, 400, "Bad Request", "prewarm prefix empty or exceeds max_ctx");
        return;
    }

    double t_start = now_ms();
    int cached = qwen4_prefix_restore(sv->sess, pp.ids, target_toks);
    if (cached == 0 && sv->l3_store && !sv->zdr_mode) {
        int l3_restored = 0;
        if (qwen4_l3_restore_session(sv->sess, sv->l3_store, sv->l3_model_sha32,
                                     req_tc.salt_id, sv->encrypt_disk_cache ? req_tc.enc_key : NULL,
                                     1, pp.ids, target_toks, &l3_restored) == PSIONIC_L3_OK &&
            l3_restored > 0) {
            cached = l3_restored;
        }
    }
    int prefilled = 0;
    int pf_rc = 0;
    if (q4_sock_disconnected(fd)) {
        pf_rc = QWEN4_PREFILL_ABORTED;
    } else if (cached < target_toks) {
        prefilled = target_toks - cached;
        SsePrefillCtx prewarm_pf_ctx = { fd, 0, 0, target_toks, cached, "" };
        qwen4_set_prefill_progress_cb(sv->sess, on_sse_prefill_progress, &prewarm_pf_ctx);
        pf_rc = qwen4_prefill(sv->sess, pp.ids + cached, prefilled, 1);
        qwen4_set_prefill_progress_cb(sv->sess, NULL, NULL);
        if (prewarm_pf_ctx.aborted) pf_rc = QWEN4_PREFILL_ABORTED;
        if (pf_rc == 0) {
            qwen4_prefix_save(sv->sess, pp.ids, target_toks);
        }
    } else {
        pf_rc = qwen4_session_drain_load_fence(sv->sess);
    }
    int saved_disk = (pf_rc == 0 && persist_prefix_snapshot_for_tenant(sv, &req_tc, pp.ids, target_toks) == 0) ? 1 : 0;
    if (pf_rc == 0) {
        qwen4_ws_drafter_ingest_session(&sv->ws_drafter, pp.ids, target_toks);
    }
    char prewarm_err[384] = {0};
    if (pf_rc == QWEN4_PREFILL_ABORTED) {
        q4_reset_slot_session(sv, sv->sess);
        q4_atomic_add_i64(&sv->aborted_requests, 1);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_ABORTED);
        snprintf(prewarm_err, sizeof(prewarm_err), "prefix prewarm aborted");
    } else if (pf_rc != 0) {
        const char *se = qwen4_session_error(sv->sess);
        snprintf(prewarm_err, sizeof(prewarm_err), "%s", (se && se[0]) ? se : "prefix prewarm prefill failed");
        q4_recover_slot_after_gpu_error_locked(sv, sv->sess);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX);
    }
    q4_refresh_pool_snaps_locked(sv);
    double elapsed_ms = now_ms() - t_start;
    q4_atomic_store_i64(&sv->allocated_mb, qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL));
    q4_atomic_store_int(&sv->engine_busy, 0);
    q4_mutex_unlock(&sv->mu);
    psionic_secure_zero(&req_tc, sizeof(req_tc));
    prepared_prompt_free(&pp);

    if (pf_rc != 0) {
        send_error_json(fd, 500, "Internal Server Error", prewarm_err);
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
        int64_t now_e = wall_epoch_ms();
        (void)qwen4_prefix_sweep_expired(sv->sess, now_e);
        if (sv->ws_drafter_expires_ms > 0 && now_e >= sv->ws_drafter_expires_ms) {
            qwen4_ws_drafter_clear_session_secure(&sv->ws_drafter);
            sv->ws_drafter_expires_ms = 0;
        }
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
        for (int i = 0; i < Q4_MAX_EXT_CORPORA; i++) {
            if (sv->ext_corpora[i].used && strcmp(sv->ext_corpora[i].corpus_id, "workspace") == 0) {
                if (sv->ext_corpora[i].packed_tokens) {
                    if (sv->zdr_mode && sv->ext_corpora[i].packed_len > 0) {
                        psionic_secure_zero(sv->ext_corpora[i].packed_tokens,
                                            (size_t)sv->ext_corpora[i].packed_len * sizeof(int32_t));
                    }
                    free(sv->ext_corpora[i].packed_tokens);
                }
                memset(&sv->ext_corpora[i], 0, sizeof(sv->ext_corpora[i]));
                q4_ext_corpus_rebuild_locked(sv);
                break;
            }
        }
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

    if (ingested_toks > 0 && sv->ws_drafter.ws_tokens && sv->ws_drafter.ws_len > 0) {
        int slot = -1, free_slot = -1;
        for (int i = 0; i < Q4_MAX_EXT_CORPORA; i++) {
            if (sv->ext_corpora[i].used && strcmp(sv->ext_corpora[i].corpus_id, "workspace") == 0) {
                slot = i;
                break;
            }
            if (!sv->ext_corpora[i].used && free_slot < 0) free_slot = i;
        }
        if (slot < 0) slot = free_slot;
        if (slot >= 0) {
            int plen = sv->ws_drafter.ws_len + 1;
            int32_t *npk = (int32_t *)malloc((size_t)plen * sizeof(int32_t));
            if (npk) {
                memcpy(npk, sv->ws_drafter.ws_tokens, (size_t)sv->ws_drafter.ws_len * sizeof(int32_t));
                npk[sv->ws_drafter.ws_len] = -1;
                if (sv->zdr_mode && sv->ext_corpora[slot].packed_tokens && sv->ext_corpora[slot].packed_len > 0) {
                    psionic_secure_zero(sv->ext_corpora[slot].packed_tokens,
                                        (size_t)sv->ext_corpora[slot].packed_len * sizeof(int32_t));
                }
                free(sv->ext_corpora[slot].packed_tokens);
                sv->ext_corpora[slot].used = 1;
                snprintf(sv->ext_corpora[slot].corpus_id, sizeof(sv->ext_corpora[slot].corpus_id), "workspace");
                sv->ext_corpora[slot].packed_tokens = npk;
                sv->ext_corpora[slot].packed_len = plen;
                sv->ext_corpora[slot].token_count = sv->ws_drafter.ws_len;
                sv->ext_corpora[slot].documents = sv->ws_drafter.ws_files;
                q4_ext_corpus_rebuild_locked(sv);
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
    q4_atomic_store_int(&sv->ws_files, sv->ws_drafter.ws_files);
    q4_atomic_store_int(&sv->ws_tokens, sv->ws_drafter.ws_len);
    q4_mutex_unlock(&sv->mu);

    free(propose_ctx);
    free(draft_text);
    send_json_resp(fd, 200, "OK", out.data, out.len);
    buf_free(&out);
}

/* ---- Named, Removable, Background-Loaded External N-Gram Corpora (psionic#1273) ---- */

static void q4_corpus_job_free(Q4CorpusLoadJob *job, int zdr_zero) {
    if (!job) return;
    if (job->file_path) {
        if (zdr_zero) psionic_secure_zero(job->file_path, strlen(job->file_path));
        free(job->file_path);
    }
    if (job->docs) {
        for (int i = 0; i < job->n_docs; i++) {
            if (job->docs[i]) {
                if (zdr_zero && job->doc_lens) psionic_secure_zero(job->docs[i], job->doc_lens[i]);
                free(job->docs[i]);
            }
        }
        free(job->docs);
    }
    free(job->doc_lens);
    if (job->packed_tokens) {
        if (zdr_zero && job->packed_len > 0) {
            psionic_secure_zero(job->packed_tokens, (size_t)job->packed_len * sizeof(int32_t));
        }
        free(job->packed_tokens);
    }
    free(job);
}

static int q4_corpus_pack_doc_tokens(int32_t *dst, int dst_cap, int write_pos,
                                     const int32_t *doc_toks, int n_toks) {
#ifdef QWEN4_HAS_COAX_BUNDLE
    coax_v_s32  vdst = { dst, (int64_t)dst_cap };
    coax_rv_s32 vdoc = { doc_toks, (int64_t)n_toks };
    return (int)q4_corpus_pack_append(vdst, (int64_t)write_pos, vdoc);
#else
    if (write_pos < 0 || write_pos > dst_cap) return -1;
    if (n_toks == 0) return write_pos;
    if (write_pos + n_toks + 1 > dst_cap) return -1;
    for (int i = 0; i < n_toks; i++) {
        if (doc_toks[i] < 0) return -1;
        dst[write_pos + i] = doc_toks[i];
    }
    dst[write_pos + n_toks] = -1;
    return write_pos + n_toks + 1;
#endif
}

static void q4_corpus_run_load_job(Q4CorpusLoadJob *job) {
    int max_cap = (job->max_cap > 0 && job->max_cap <= Q4_DEFAULT_CORPUS_MAX_TOKS)
                      ? job->max_cap : Q4_DEFAULT_CORPUS_MAX_TOKS;
    int def_b = (max_cap < Q4_DEFAULT_CORPUS_BUDGET) ? max_cap : Q4_DEFAULT_CORPUS_BUDGET;
    int eff_b = (job->req_budget <= 0) ? def_b : ((job->req_budget > max_cap) ? max_cap : job->req_budget);

    if (job->is_file_path) {
        struct stat st;
        if (!job->file_path || stat(job->file_path, &st) != 0 || !S_ISREG(st.st_mode)) {
            job->http_status = 400;
            snprintf(job->err_msg, sizeof(job->err_msg), "file_path does not exist or is not a regular file");
            return;
        }
        size_t max_bytes = (size_t)eff_b * 12u + 65536u;
        if ((uint64_t)st.st_size == 0) {
            job->http_status = 400;
            snprintf(job->err_msg, sizeof(job->err_msg), "file_path is empty");
            return;
        }
        if ((uint64_t)st.st_size > (uint64_t)max_bytes) {
            job->http_status = 400;
            snprintf(job->err_msg, sizeof(job->err_msg), "file_path exceeds max_tokens budget (%d)", eff_b);
            return;
        }
        FILE *fp = fopen(job->file_path, "rb");
        if (!fp) {
            job->http_status = 400;
            snprintf(job->err_msg, sizeof(job->err_msg), "failed to open file_path");
            return;
        }
        size_t fsz = (size_t)st.st_size;
        char *fbuf = (char *)malloc(fsz + 1u);
        if (!fbuf) {
            fclose(fp);
            job->http_status = 400;
            snprintf(job->err_msg, sizeof(job->err_msg), "out of memory reading file_path");
            return;
        }
        size_t nrd = fread(fbuf, 1, fsz, fp);
        fclose(fp);
        fbuf[nrd] = '\0';

        int32_t *toks = NULL;
        size_t n_toks = 0;
        int trc = qwen4_tokenize_segment_alloc(job->tok, fbuf, nrd, 0, &toks, &n_toks);
        free(fbuf);
        if (trc != QWEN4_OK || !toks || n_toks == 0) {
            free(toks);
            job->http_status = 400;
            snprintf(job->err_msg, sizeof(job->err_msg), "file_path produced 0 tokens");
            return;
        }
        int32_t fc = (n_toks > (size_t)INT32_MAX) ? INT32_MAX : (int32_t)n_toks;
        int ok_plan = 0, plen = 0;
#ifdef QWEN4_HAS_COAX_BUNDLE
        coax_rv_s32 vcnt = { &fc, 1 };
        coax_t_Q4CorpusBudgetPlan plan = q4_corpus_plan_documents(vcnt, job->req_budget, max_cap, true);
        if (plan.status == COAX_Q4NgramStatus_ok) {
            ok_plan = 1;
            plen = (int)plan.packed_len;
        }
#else
        if (fc <= eff_b) { ok_plan = 1; plen = (int)fc + 1; }
#endif
        if (!ok_plan || plen <= 0) {
            free(toks);
            job->http_status = 400;
            snprintf(job->err_msg, sizeof(job->err_msg), "file_path token count (%d) exceeds max_tokens budget (%d)", (int)fc, eff_b);
            return;
        }
        int32_t *pk = (int32_t *)malloc((size_t)plen * sizeof(int32_t));
        if (!pk || q4_corpus_pack_doc_tokens(pk, plen, 0, toks, (int)fc) != plen) {
            free(pk); free(toks);
            job->http_status = 400;
            snprintf(job->err_msg, sizeof(job->err_msg), "failed to pack file_path tokens");
            return;
        }
        free(toks);
        job->packed_tokens = pk;
        job->packed_len    = plen;
        job->loaded_tokens = (int)fc;
        job->docs_loaded   = 1;
        job->docs_total    = 1;
        job->truncated     = 0;
        job->http_status   = 200;
        return;
    }

    /* Tokenize `documents` array on background thread without holding sv->mu */
    int n_docs = job->n_docs;
    int32_t **doc_toks = (int32_t **)calloc((size_t)n_docs, sizeof(int32_t *));
    int32_t *doc_cnts  = (int32_t *)calloc((size_t)n_docs, sizeof(int32_t));
    if (!doc_toks || !doc_cnts) {
        free(doc_toks); free(doc_cnts);
        job->http_status = 400;
        snprintf(job->err_msg, sizeof(job->err_msg), "out of memory tokenizing corpus documents");
        return;
    }
    int run_sum = 0;
    for (int i = 0; i < n_docs; i++) {
        if (!job->docs[i] || job->doc_lens[i] == 0) {
            doc_cnts[i] = 0;
            continue;
        }
        /* Once we already exceeded eff_b, tokenize just enough to mark remaining count > eff_b for exact docs_total */
        if (run_sum > eff_b) {
            doc_cnts[i] = eff_b + 1;
            continue;
        }
        size_t nt = 0;
        if (qwen4_tokenize_segment_alloc(job->tok, job->docs[i], job->doc_lens[i], 0, &doc_toks[i], &nt) == QWEN4_OK &&
            doc_toks[i] && nt > 0) {
            doc_cnts[i] = (nt > (size_t)INT32_MAX) ? INT32_MAX : (int32_t)nt;
            if (run_sum <= eff_b) run_sum += (int)doc_cnts[i];
        } else {
            free(doc_toks[i]);
            doc_toks[i] = NULL;
            doc_cnts[i] = 0;
        }
    }

    int docs_ok = 0, loaded = 0, plen = 0, trunc = 0, plan_ok = 0;
#ifdef QWEN4_HAS_COAX_BUNDLE
    coax_rv_s32 vcnt = { doc_cnts, (int64_t)n_docs };
    coax_t_Q4CorpusBudgetPlan plan = q4_corpus_plan_documents(vcnt, job->req_budget, max_cap, false);
    if (plan.status == COAX_Q4NgramStatus_ok) {
        plan_ok = 1;
        docs_ok = (int)plan.docs_loaded;
        loaded  = (int)plan.loaded_tokens;
        plen    = (int)plan.packed_len;
        trunc   = plan.truncated ? 1 : 0;
    }
#else
    plan_ok = 1;
    for (int i = 0; i < n_docs; i++) {
        int c = (int)doc_cnts[i];
        if (loaded + c > eff_b) { trunc = 1; break; }
        loaded += c;
        docs_ok++;
        if (c > 0) plen += c + 1;
    }
#endif
    if (!plan_ok || docs_ok <= 0 || loaded <= 0 || plen <= 0) {
        for (int i = 0; i < n_docs; i++) free(doc_toks[i]);
        free(doc_toks); free(doc_cnts);
        job->http_status = 400;
        snprintf(job->err_msg, sizeof(job->err_msg),
                 (docs_ok == 0 && trunc) ? "first document exceeds max_tokens budget" : "documents produced 0 tokens");
        return;
    }
    int32_t *pk = (int32_t *)malloc((size_t)plen * sizeof(int32_t));
    if (!pk) {
        for (int i = 0; i < n_docs; i++) free(doc_toks[i]);
        free(doc_toks); free(doc_cnts);
        job->http_status = 400;
        snprintf(job->err_msg, sizeof(job->err_msg), "out of memory packing corpus tokens");
        return;
    }
    int wp = 0;
    for (int i = 0; i < docs_ok; i++) {
        wp = q4_corpus_pack_doc_tokens(pk, plen, wp, doc_toks[i], (int)doc_cnts[i]);
        if (wp < 0) break;
    }
    for (int i = 0; i < n_docs; i++) free(doc_toks[i]);
    free(doc_toks);
    free(doc_cnts);
    if (wp != plen) {
        free(pk);
        job->http_status = 400;
        snprintf(job->err_msg, sizeof(job->err_msg), "internal corpus pack mismatch");
        return;
    }
    job->packed_tokens = pk;
    job->packed_len    = plen;
    job->loaded_tokens = loaded;
    job->docs_loaded   = docs_ok;
    job->docs_total    = n_docs;
    job->truncated     = trunc;
    job->http_status   = 200;
}

#ifdef _WIN32
static DWORD WINAPI q4_corpus_loader_entry(LPVOID arg) {
    Q4CorpusLoadJob *job = (Q4CorpusLoadJob *)arg;
    ServerState *sv = job->sv;
    q4_corpus_run_load_job(job);
    q4_mutex_lock(&sv->corpus_mu);
    if (job->http_status == 200) {
        q4_atomic_store_int(&sv->corpus_stage_ready, 1);
    } else {
        sv->corpus_committed = 1;
    }
    q4_atomic_store_int(&sv->corpus_loader_done, 1);
    WakeAllConditionVariable(&sv->corpus_cv);
    q4_mutex_unlock(&sv->corpus_mu);
    return 0;
}
static DWORD WINAPI q4_corpus_persistent_worker_entry(LPVOID arg) {
    ServerState *sv = (ServerState *)arg;
    for (;;) {
        q4_mutex_lock(&sv->corpus_mu);
        while (!sv->corpus_worker_stop && !sv->corpus_worker_has_job) {
            SleepConditionVariableCS(&sv->corpus_cv, &sv->corpus_mu, 50);
        }
        if (sv->corpus_worker_stop && !sv->corpus_worker_has_job) {
            q4_mutex_unlock(&sv->corpus_mu);
            break;
        }
        Q4CorpusLoadJob *job = sv->corpus_pending;
        sv->corpus_worker_has_job = 0;
        q4_mutex_unlock(&sv->corpus_mu);
        if (job) q4_corpus_run_load_job(job);
        q4_mutex_lock(&sv->corpus_mu);
        if (job && job->http_status == 200) {
            q4_atomic_store_int(&sv->corpus_stage_ready, 1);
        } else {
            sv->corpus_committed = 1;
        }
        q4_atomic_store_int(&sv->corpus_loader_done, 1);
        WakeAllConditionVariable(&sv->corpus_cv);
        q4_mutex_unlock(&sv->corpus_mu);
    }
    return 0;
}
#else
static void *q4_corpus_loader_entry(void *arg) {
    Q4CorpusLoadJob *job = (Q4CorpusLoadJob *)arg;
    ServerState *sv = job->sv;
    q4_corpus_run_load_job(job);
    q4_mutex_lock(&sv->corpus_mu);
    if (job->http_status == 200) {
        q4_atomic_store_int(&sv->corpus_stage_ready, 1);
    } else {
        sv->corpus_committed = 1;
    }
    q4_atomic_store_int(&sv->corpus_loader_done, 1);
    pthread_cond_broadcast(&sv->corpus_cv);
    q4_mutex_unlock(&sv->corpus_mu);
    return NULL;
}
static void *q4_corpus_persistent_worker_entry(void *arg) {
    ServerState *sv = (ServerState *)arg;
    for (;;) {
        q4_mutex_lock(&sv->corpus_mu);
        while (!sv->corpus_worker_stop && !sv->corpus_worker_has_job) {
            pthread_cond_wait(&sv->corpus_cv, &sv->corpus_mu);
        }
        if (sv->corpus_worker_stop && !sv->corpus_worker_has_job) {
            q4_mutex_unlock(&sv->corpus_mu);
            break;
        }
        Q4CorpusLoadJob *job = sv->corpus_pending;
        sv->corpus_worker_has_job = 0;
        q4_mutex_unlock(&sv->corpus_mu);
        if (job) q4_corpus_run_load_job(job);
        q4_mutex_lock(&sv->corpus_mu);
        if (job && job->http_status == 200) {
            q4_atomic_store_int(&sv->corpus_stage_ready, 1);
        } else {
            sv->corpus_committed = 1;
        }
        q4_atomic_store_int(&sv->corpus_loader_done, 1);
        pthread_cond_broadcast(&sv->corpus_cv);
        q4_mutex_unlock(&sv->corpus_mu);
    }
    return NULL;
}
#endif

PSIONIC_SEC_UNUSED static int q4_corpus_start_persistent_worker(ServerState *sv) {
    if (!sv || !sv->ext_corpus_ready) return -1;
    q4_mutex_lock(&sv->corpus_mu);
    if (sv->corpus_worker_running) {
        q4_mutex_unlock(&sv->corpus_mu);
        return 0;
    }
    sv->corpus_worker_stop = 0;
    sv->corpus_worker_has_job = 0;
    int ok = 0;
#ifdef _WIN32
    sv->corpus_loader_th = CreateThread(NULL, 0, q4_corpus_persistent_worker_entry, sv, 0, NULL);
    if (sv->corpus_loader_th) ok = 1;
#else
    if (q4_pthread_create_bounded(&sv->corpus_loader_th, 0, Q4_SERVE_AUX_STACK_BYTES,
                                  q4_corpus_persistent_worker_entry, sv) == 0) {
        ok = 1;
    }
#endif
    if (ok) sv->corpus_worker_running = 1;
    q4_mutex_unlock(&sv->corpus_mu);
    return ok ? 0 : -1;
}

static void handle_corpus_add(ServerState *sv, int fd, const char *body, size_t body_len) {
    const char *end = body + body_len;
    const char *b0 = js_skip_ws(body, end);
    if (b0 >= end || *b0 != '{' || !js_skip_value(b0, end)) {
        send_error_json(fd, 400, "Bad Request", "request body must be a JSON object");
        return;
    }

    /* Enforce strict top-level key whitelist (`corpus_id`, `documents`, `file_path`, `max_tokens`) */
    const char *p = b0 + 1;
    while (p < end) {
        p = js_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *ke = js_skip_string(p, end);
        if (!ke) { send_error_json(fd, 400, "Bad Request", "malformed JSON key"); return; }
        char *kn = js_unescape_string(p, ke, NULL);
        const char *col = js_skip_ws(ke, end);
        if (!kn || col >= end || *col != ':') {
            free(kn);
            send_error_json(fd, 400, "Bad Request", "malformed JSON object");
            return;
        }
        const char *v0 = js_skip_ws(col + 1, end);
        const char *v1 = js_skip_value(v0, end);
        if (!v1) {
            free(kn);
            send_error_json(fd, 400, "Bad Request", "malformed JSON value");
            return;
        }
        int allowed = (strcmp(kn, "corpus_id") == 0 || strcmp(kn, "documents") == 0 ||
                       strcmp(kn, "file_path") == 0 || strcmp(kn, "max_tokens") == 0);
        if (!allowed) {
            char msg[192];
            snprintf(msg, sizeof(msg), "unknown field '%s' in /v1/corpus/add", kn);
            free(kn);
            send_error_json(fd, 400, "Bad Request", msg);
            return;
        }
        free(kn);
        p = js_skip_ws(v1, end);
        if (p < end && *p == ',') p++;
    }

    char corpus_id[128] = "default";
    const char *cid0 = NULL, *cid1 = NULL;
    if (js_obj_get(b0, end, "corpus_id", &cid0, &cid1)) {
        cid0 = js_skip_ws(cid0, cid1);
        if (cid0 >= cid1 || *cid0 != '"') {
            send_error_json(fd, 400, "Bad Request", "corpus_id must be a non-empty string");
            return;
        }
        size_t clen = 0;
        char *cs = js_unescape_string(cid0, cid1, &clen);
        if (!cs || clen == 0 || clen >= sizeof(corpus_id)) {
            free(cs);
            send_error_json(fd, 400, "Bad Request", "corpus_id must be a non-empty string (1..127 bytes)");
            return;
        }
        memcpy(corpus_id, cs, clen);
        corpus_id[clen] = '\0';
        free(cs);
    }

    const char *dc0 = NULL, *dc1 = NULL, *fp0 = NULL, *fp1 = NULL;
    int has_docs = js_obj_get(b0, end, "documents", &dc0, &dc1);
    int has_fp   = js_obj_get(b0, end, "file_path", &fp0, &fp1);
    if (has_docs) {
        dc0 = js_skip_ws(dc0, dc1);
        if (dc1 - dc0 == 4 && memcmp(dc0, "null", 4) == 0) has_docs = 0;
    }
    if (has_fp) {
        fp0 = js_skip_ws(fp0, fp1);
        if (fp1 - fp0 == 4 && memcmp(fp0, "null", 4) == 0) has_fp = 0;
    }
    if ((has_docs && has_fp) || (!has_docs && !has_fp)) {
        send_error_json(fd, 400, "Bad Request", "exactly one of 'documents' or 'file_path' must be provided");
        return;
    }

    int max_cap = (sv->corpus_max_tokens > 0) ? sv->corpus_max_tokens : Q4_DEFAULT_CORPUS_MAX_TOKS;
    int req_budget = 0;
    const char *mt0 = NULL, *mt1 = NULL;
    if (js_obj_get(b0, end, "max_tokens", &mt0, &mt1)) {
        mt0 = js_skip_ws(mt0, mt1);
        if (mt0 >= mt1 || (*mt0 != '-' && (*mt0 < '0' || *mt0 > '9'))) {
            send_error_json(fd, 400, "Bad Request", "max_tokens must be a positive integer");
            return;
        }
        double mv = js_get_num(b0, end, "max_tokens", -1.0);
        if (mv < 1.0 || mv > (double)max_cap || floor(mv) != mv) {
            char msg[192];
            snprintf(msg, sizeof(msg), "max_tokens must be an integer in 1..%d", max_cap);
            send_error_json(fd, 400, "Bad Request", msg);
            return;
        }
        req_budget = (int)mv;
    }

    Q4CorpusLoadJob *job = (Q4CorpusLoadJob *)calloc(1, sizeof(Q4CorpusLoadJob));
    if (!job) {
        send_error_json(fd, 500, "Internal Server Error", "out of memory");
        return;
    }
    job->sv         = sv;
    job->tok        = qwen4_session_tokenizer(sv->sess);
    job->req_budget = req_budget;
    job->max_cap    = max_cap;
    snprintf(job->corpus_id, sizeof(job->corpus_id), "%s", corpus_id);

    if (has_fp) {
        if (sv->zdr_mode) {
            q4_corpus_job_free(job, 1);
            send_error_json(fd, 400, "Bad Request", "file_path is forbidden when --zdr is enabled");
            return;
        }
        if (*fp0 != '"') {
            q4_corpus_job_free(job, 0);
            send_error_json(fd, 400, "Bad Request", "file_path must be a non-empty string");
            return;
        }
        size_t fl = 0;
        char *fps = js_unescape_string(fp0, fp1, &fl);
        if (!fps || fl == 0) {
            free(fps);
            q4_corpus_job_free(job, 0);
            send_error_json(fd, 400, "Bad Request", "file_path must be a non-empty string");
            return;
        }
        job->is_file_path = 1;
        job->file_path = fps;
    } else {
        if (*dc0 != '[' || !js_array_is_nonempty(dc0, dc1)) {
            q4_corpus_job_free(job, sv->zdr_mode != 0);
            send_error_json(fd, 400, "Bad Request", "documents must be a non-empty array of strings");
            return;
        }
        int cap_d = 16;
        job->docs     = (char **)calloc((size_t)cap_d, sizeof(char *));
        job->doc_lens = (size_t *)calloc((size_t)cap_d, sizeof(size_t));
        if (!job->docs || !job->doc_lens) {
            q4_corpus_job_free(job, sv->zdr_mode != 0);
            send_error_json(fd, 500, "Internal Server Error", "out of memory");
            return;
        }
        const char *dp = dc0 + 1;
        while (dp < dc1) {
            dp = js_skip_ws(dp, dc1);
            if (dp >= dc1 || *dp == ']') break;
            const char *de = js_skip_value(dp, dc1);
            if (!de || *dp != '"') {
                q4_corpus_job_free(job, sv->zdr_mode != 0);
                send_error_json(fd, 400, "Bad Request", "each element in documents must be a string");
                return;
            }
            size_t dl = 0;
            char *ds = js_unescape_string(dp, de, &dl);
            if (!ds) {
                q4_corpus_job_free(job, sv->zdr_mode != 0);
                send_error_json(fd, 400, "Bad Request", "invalid UTF-8/JSON string in documents");
                return;
            }
            if (job->n_docs >= cap_d) {
                int ncap = cap_d * 2;
                char **nd   = (char **)realloc(job->docs, (size_t)ncap * sizeof(char *));
                size_t *ndl = (size_t *)realloc(job->doc_lens, (size_t)ncap * sizeof(size_t));
                if (!nd || !ndl) {
                    free(ds);
                    if (nd) job->docs = nd;
                    if (ndl) job->doc_lens = ndl;
                    q4_corpus_job_free(job, sv->zdr_mode != 0);
                    send_error_json(fd, 500, "Internal Server Error", "out of memory");
                    return;
                }
                job->docs = nd;
                job->doc_lens = ndl;
                cap_d = ncap;
            }
            job->docs[job->n_docs] = ds;
            job->doc_lens[job->n_docs] = dl;
            job->n_docs++;
            dp = js_skip_ws(de, dc1);
            if (dp < dc1 && *dp == ',') dp++;
        }
    }

    q4_mutex_lock(&sv->corpus_mu);
    if (sv->corpus_load_active) {
        q4_mutex_unlock(&sv->corpus_mu);
        q4_corpus_job_free(job, sv->zdr_mode != 0);
        static const char k_busy_409[] =
            "{\"ok\":false,\"error\":\"corpus_load_in_progress\",\"message\":\"Another corpus load is already in progress.\"}";
        send_json_resp(fd, 409, "Conflict", k_busy_409, sizeof(k_busy_409) - 1u);
        return;
    }
    if (sv->corpus_loader_joinable) {
#ifdef _WIN32
        WaitForSingleObject(sv->corpus_loader_th, INFINITE);
        CloseHandle(sv->corpus_loader_th);
#else
        pthread_join(sv->corpus_loader_th, NULL);
#endif
        sv->corpus_loader_joinable = 0;
    }
    sv->corpus_load_active = 1;
    sv->corpus_committed   = 0;
    sv->corpus_pending     = job;
    q4_atomic_store_int(&sv->corpus_loader_done, 0);
    q4_atomic_store_int(&sv->corpus_stage_ready, 0);

    int spawned = 0;
    if (sv->corpus_worker_running) {
        sv->corpus_worker_has_job = 1;
#ifdef _WIN32
        WakeAllConditionVariable(&sv->corpus_cv);
#else
        pthread_cond_broadcast(&sv->corpus_cv);
#endif
        spawned = 1;
    } else {
#ifdef _WIN32
        sv->corpus_loader_th = CreateThread(NULL, 0, q4_corpus_loader_entry, job, 0, NULL);
        if (sv->corpus_loader_th) { spawned = 1; sv->corpus_loader_joinable = 1; }
#else
        if (q4_pthread_create_bounded(&sv->corpus_loader_th, 0, Q4_SERVE_AUX_STACK_BYTES,
                                      q4_corpus_loader_entry, job) == 0) {
            spawned = 1;
            sv->corpus_loader_joinable = 1;
        }
#endif
    }
    if (!spawned) {
        sv->corpus_pending = NULL;
        sv->corpus_load_active = 0;
        q4_mutex_unlock(&sv->corpus_mu);
        q4_corpus_job_free(job, sv->zdr_mode != 0);
        send_error_json(fd, 500, "Internal Server Error", "failed to spawn background corpus loader thread");
        return;
    }

    while (!q4_atomic_load_int(&sv->corpus_loader_done)) {
#ifdef _WIN32
        SleepConditionVariableCS(&sv->corpus_cv, &sv->corpus_mu, 10);
#else
        pthread_cond_wait(&sv->corpus_cv, &sv->corpus_mu);
#endif
    }
    if (sv->corpus_loader_joinable) {
#ifdef _WIN32
        WaitForSingleObject(sv->corpus_loader_th, INFINITE);
        CloseHandle(sv->corpus_loader_th);
#else
        pthread_join(sv->corpus_loader_th, NULL);
#endif
        sv->corpus_loader_joinable = 0;
    }
    int need_commit = !sv->corpus_committed;
    q4_mutex_unlock(&sv->corpus_mu);

    /* If an in-flight engine step did not already commit between steps, commit atomically under sv->mu now! */
    if (need_commit) {
        q4_mutex_lock(&sv->mu);
        q4_corpus_commit_job_locked(sv);
        q4_mutex_unlock(&sv->mu);
    }

    q4_mutex_lock(&sv->corpus_mu);
    int http_st   = job->http_status;
    int l_toks    = job->loaded_tokens;
    int d_loaded  = job->docs_loaded;
    int d_total   = job->docs_total;
    int is_trunc  = job->truncated;
    char emsg[256];
    snprintf(emsg, sizeof(emsg), "%s", job->err_msg);
    sv->corpus_pending     = NULL;
    sv->corpus_load_active = 0;
    q4_mutex_unlock(&sv->corpus_mu);

    q4_corpus_job_free(job, sv->zdr_mode != 0);
    if (http_st != 200) {
        send_error_json(fd, http_st > 0 ? http_st : 400, "Bad Request", emsg[0] ? emsg : "corpus load failed");
        return;
    }

    Buf out = {0};
    buf_adds(&out, "{\"ok\":true,\"status\":\"ok\",\"corpus_id\":");
    buf_add_json_str(&out, corpus_id, strlen(corpus_id));
    buf_addf(&out, ",\"loaded_token_count\":%d,\"documents_loaded\":%d,\"documents_total\":%d,\"truncated\":%s}",
             l_toks, d_loaded, d_total, is_trunc ? "true" : "false");
    send_json_resp(fd, 200, "OK", out.data, out.len);
    buf_free(&out);
}

static void handle_corpus_remove(ServerState *sv, int fd, const char *body, size_t body_len) {
    const char *end = body + body_len;
    const char *b0 = js_skip_ws(body, end);
    if (b0 >= end || *b0 != '{' || !js_skip_value(b0, end)) {
        send_error_json(fd, 400, "Bad Request", "request body must be a JSON object");
        return;
    }
    const char *p = b0 + 1;
    while (p < end) {
        p = js_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *ke = js_skip_string(p, end);
        if (!ke) { send_error_json(fd, 400, "Bad Request", "malformed JSON key"); return; }
        char *kn = js_unescape_string(p, ke, NULL);
        const char *col = js_skip_ws(ke, end);
        if (!kn || col >= end || *col != ':') {
            free(kn);
            send_error_json(fd, 400, "Bad Request", "malformed JSON object");
            return;
        }
        const char *v0 = js_skip_ws(col + 1, end);
        const char *v1 = js_skip_value(v0, end);
        if (!v1) {
            free(kn);
            send_error_json(fd, 400, "Bad Request", "malformed JSON value");
            return;
        }
        if (strcmp(kn, "corpus_id") != 0) {
            char msg[192];
            snprintf(msg, sizeof(msg), "unknown field '%s' in /v1/corpus/remove", kn);
            free(kn);
            send_error_json(fd, 400, "Bad Request", msg);
            return;
        }
        free(kn);
        p = js_skip_ws(v1, end);
        if (p < end && *p == ',') p++;
    }

    const char *cid0 = NULL, *cid1 = NULL;
    if (!js_obj_get(b0, end, "corpus_id", &cid0, &cid1)) {
        send_error_json(fd, 400, "Bad Request", "missing required field 'corpus_id'");
        return;
    }
    cid0 = js_skip_ws(cid0, cid1);
    if (cid0 >= cid1 || *cid0 != '"') {
        send_error_json(fd, 400, "Bad Request", "corpus_id must be a non-empty string");
        return;
    }
    size_t clen = 0;
    char *cs = js_unescape_string(cid0, cid1, &clen);
    if (!cs || clen == 0 || clen >= 128) {
        free(cs);
        send_error_json(fd, 400, "Bad Request", "corpus_id must be a non-empty string (1..127 bytes)");
        return;
    }

    int removed = 0;
    q4_mutex_lock(&sv->mu);
    q4_corpus_poll_commit_locked(sv);
    for (int i = 0; i < Q4_MAX_EXT_CORPORA; i++) {
        if (sv->ext_corpora[i].used && strcmp(sv->ext_corpora[i].corpus_id, cs) == 0) {
            if (sv->ext_corpora[i].packed_tokens) {
                if (sv->zdr_mode && sv->ext_corpora[i].packed_len > 0) {
                    psionic_secure_zero(sv->ext_corpora[i].packed_tokens,
                                        (size_t)sv->ext_corpora[i].packed_len * sizeof(int32_t));
                }
                free(sv->ext_corpora[i].packed_tokens);
            }
            memset(&sv->ext_corpora[i], 0, sizeof(sv->ext_corpora[i]));
            removed = 1;
            break;
        }
    }
    if (removed) {
        if (strcmp(cs, "workspace") == 0) {
            qwen4_ws_drafter_clear_workspace(&sv->ws_drafter);
        }
        q4_ext_corpus_rebuild_locked(sv);
    }
    q4_mutex_unlock(&sv->mu);

    Buf out = {0};
    buf_adds(&out, "{\"ok\":true,\"status\":\"ok\",\"corpus_id\":");
    buf_add_json_str(&out, cs, clen);
    buf_addf(&out, ",\"removed\":%s}", removed ? "true" : "false");
    free(cs);
    send_json_resp(fd, 200, "OK", out.data, out.len);
    buf_free(&out);
}

static void handle_corpus_list(ServerState *sv, int fd) {
    q4_mutex_lock(&sv->mu);
    q4_corpus_poll_commit_locked(sv);
    Buf out = {0};
    buf_adds(&out, "{\"ok\":true,\"corpora\":[");
    int first = 1;
    int total_toks = 0;
    for (int i = 0; i < Q4_MAX_EXT_CORPORA; i++) {
        if (!sv->ext_corpora[i].used) continue;
        if (!first) buf_adds(&out, ",");
        first = 0;
        buf_adds(&out, "{\"corpus_id\":");
        buf_add_json_str(&out, sv->ext_corpora[i].corpus_id, strlen(sv->ext_corpora[i].corpus_id));
        buf_addf(&out, ",\"token_count\":%d,\"documents\":%d}",
                 sv->ext_corpora[i].token_count, sv->ext_corpora[i].documents);
        total_toks += sv->ext_corpora[i].token_count;
    }
    buf_addf(&out, "],\"total_tokens\":%d}", total_toks);
    q4_mutex_unlock(&sv->mu);
    send_json_resp(fd, 200, "OK", out.data, out.len);
    buf_free(&out);
}

static void handle_responses_compact(ServerState *sv, int fd,
                                     const char *hdr, size_t hdr_len,
                                     const char *body, size_t body_len) {
    PsionicTenantCtx req_tc;
    q4_derive_request_tenant_ctx(sv, hdr, hdr_len, body, body + body_len, &req_tc);
    Buf out_json = {0};
    int http_st = 200;
    char err_code[64] = {0}, err_param[48] = {0}, err_msg[256] = {0};
    int rc = q4_resp_build_compaction_json(&sv->resp_store,
                                           sv->sess ? qwen4_session_tokenizer(sv->sess) : NULL,
                                           body, body + body_len,
                                           req_tc.salt_id, wall_epoch_ms(),
                                           &out_json, &http_st,
                                           err_code, sizeof(err_code),
                                           err_param, sizeof(err_param),
                                           err_msg, sizeof(err_msg));
    psionic_secure_zero(&req_tc, sizeof(req_tc));
    if (rc != 0) {
        int st = (http_st > 0) ? http_st : 400;
        const char *reason = (st == 404) ? "Not Found" : ((st >= 500) ? "Internal Server Error" : "Bad Request");
        q4_metrics_inc_req(sv, (st >= 500) ? Q4_REQ_STATUS_5XX : Q4_REQ_STATUS_4XX);
        send_error_json_code(fd, st, reason, err_code, err_param, err_msg[0] ? err_msg : "compaction failed");
        buf_free(&out_json);
        return;
    }
    q4_metrics_inc_req(sv, Q4_REQ_STATUS_2XX);
    send_json_resp(fd, 200, "OK", out_json.data ? out_json.data : "{}", out_json.len);
    buf_free(&out_json);
}

static void handle_cache_flush(ServerState *sv, int fd) {
    q4_resp_store_reset(&sv->resp_store);
    q4_mutex_lock(&sv->mu);
    qwen4_session_reset(sv->sess);
    (void)qwen4_prefix_sweep_expired(sv->sess, INT64_MAX);
    memset(sv->hybrid_slots, 0, sizeof(sv->hybrid_slots));
    qwen4_ws_drafter_clear_session_secure(&sv->ws_drafter);
    /* External corpora (`sv->ext_corpora` / `sv->ext_flat_tokens`) intentionally survive prefix-cache flushes! */
    q4_ext_corpus_rebuild_locked(sv);
    int rem_corpora = 0;
    for (int i = 0; i < Q4_MAX_EXT_CORPORA; i++) {
        if (sv->ext_corpora[i].used) rem_corpora++;
    }
    int rem_toks = sv->ext_total_tokens;
    q4_mutex_unlock(&sv->mu);

    Buf out = {0};
    buf_addf(&out, "{\"ok\":true,\"status\":\"ok\",\"flushed\":true,\"external_corpora_retained\":%d,\"external_corpus_tokens\":%d}",
             rem_corpora, rem_toks);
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
        case COAX_Qwen4ProbeReason_degeneracy_loop:         return "degeneracy_loop";
        case COAX_Qwen4ProbeReason_needle_mismatch:         return "needle_mismatch";
        case COAX_Qwen4ProbeReason_soak_slot_eviction:      return "soak_slot_eviction";
        case COAX_Qwen4ProbeReason_footprint_exceeded:      return "footprint_exceeded";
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
    } else {
        pf_rc = qwen4_session_drain_load_fence(sv->sess);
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
    int eval_parse_mode = qwen4_parse_mode_for_effort(pp.effort_code) + ((tools_json && tlen > 0) ? 0 : QWEN4_PARSE_NO_TOOLS);
    qwen4_stream_parser_init(&sp, eval_parse_mode, tools_json, tlen);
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
            int32_t acc[16];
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

static char *q4_build_three_needle_msgs_json(int target_tokens,
                                             const char c0[9], const char c1[9], const char c2[9],
                                             int slot_tag) {
    static const char *k_filler =
        "Subsystem audit note: paged QSA key-value blocks maintain deterministic cache residency and linear GDN state invariants across chunked prefill boundaries. ";
    int approx_toks_per_rep = 26;
    int reps = (target_tokens > 512) ? ((target_tokens - 220) / approx_toks_per_rep) : 24;
    if (reps < 18) reps = 18;
    int idx0 = (reps * 15) / 100;
    int idx1 = (reps * 50) / 100;
    int idx2 = (reps * 85) / 100;
    if (idx1 <= idx0) idx1 = idx0 + 1;
    if (idx2 <= idx1) idx2 = idx1 + 1;

    Buf doc = {0};
    buf_addf(&doc, "Engineering log stream #%d. Read the entire log carefully; three calibration codes are recorded inside.\n", slot_tag);
    for (int r = 0; r < reps; r++) {
        if (r == idx0) {
            buf_addf(&doc, "\n[RECORD ALPHA] Calibration code ALPHA is %s. Keep this exact code.\n", c0);
        } else if (r == idx1) {
            buf_addf(&doc, "\n[RECORD BETA] Calibration code BETA is %s. Keep this exact code.\n", c1);
        } else if (r == idx2) {
            buf_addf(&doc, "\n[RECORD GAMMA] Calibration code GAMMA is %s. Keep this exact code.\n", c2);
        } else {
            buf_adds(&doc, k_filler);
        }
    }
    buf_adds(&doc, "\nQuestion: Report the three exact 8-character calibration codes (ALPHA, BETA, GAMMA) separated by commas and nothing else.");

    Buf msgs = {0};
    buf_adds(&msgs, "[{\"role\":\"user\",\"content\":");
    buf_add_json_str(&msgs, doc.data ? doc.data : "", doc.len);
    buf_adds(&msgs, "}]");
    buf_free(&doc);
    return msgs.data;
}

typedef struct {
    coax_t_Qwen4ProbeResult res;
    int    hits_50;
    int    hits_85;
    int    tested_ctx_tokens;
    double cold_prefill_tok_s;
    double warm_cached_ttft_ms;
    double duration_ms;
} Q4P7Summary;

static void run_p7_long_context_needle_locked(ServerState *sv, int enable_full_ctx, Q4P7Summary *out) {
    memset(out, 0, sizeof(*out));
    if (!enable_full_ctx) {
        out->res.status = COAX_Qwen4ProbeStatus_skipped;
        out->res.reason = COAX_Qwen4ProbeReason_ok;
        return;
    }
    double t0 = now_ms();
    int max_ctx = qwen4_session_max_ctx(sv->sess);
    int target_50 = (max_ctx * 50) / 100;
    int target_85 = (max_ctx * 85) / 100;
    if (target_85 > max_ctx - 512) target_85 = max_ctx - 512;
    if (target_50 > target_85 / 2) target_50 = (max_ctx * 50) / 100;
    if (target_50 < 1024 || target_85 < 2048) {
        out->res.status = COAX_Qwen4ProbeStatus_fail;
        out->res.reason = COAX_Qwen4ProbeReason_bad_metrics;
        out->duration_ms = now_ms() - t0;
        return;
    }

    uint8_t b50[3][8], b85[3][8];
    char c50[3][9], c85[3][9];
    for (int k = 0; k < 3; k++) {
        coax_v_u8 v50 = { b50[k], 8 };
        coax_v_u8 v85 = { b85[k], 8 };
        (void)q4_qual_make_needle_code(0x5359423035ULL, 0, k, v50);
        (void)q4_qual_make_needle_code(0x5359423035ULL, 1, k, v85);
        memcpy(c50[k], b50[k], 8); c50[k][8] = '\0';
        memcpy(c85[k], b85[k], 8); c85[k][8] = '\0';
    }

    char *m50 = q4_build_three_needle_msgs_json(target_50, c50[0], c50[1], c50[2], 50);
    QualTurnOut q50_cold = {0}, q50_warm = {0};
    int rc50a = m50 ? run_qual_turn(sv, m50, NULL, NULL, QWEN4_TRI_FALSE, 64, 1, &q50_cold) : -1;
    int rc50b = (rc50a == 0) ? run_qual_turn(sv, m50, NULL, NULL, QWEN4_TRI_FALSE, 16, 1, &q50_warm) : -1;
    free(m50);

    double pf50_tps = (rc50a == 0 && q50_cold.prefill_ms > 0.1)
        ? ((double)q50_cold.prompt_tokens * 1000.0 / q50_cold.prefill_ms) : 0.0;
    double warm50_ms = (rc50b == 0 && q50_warm.ttft_ms > 0.0) ? q50_warm.ttft_ms : 0.0;
    coax_string s50_c = { q50_cold.content.data ? q50_cold.content.data : "", (int64_t)q50_cold.content.len };
    coax_string s50_r = { q50_cold.reasoning.data ? q50_cold.reasoning.data : "", (int64_t)q50_cold.reasoning.len };
    for (int k = 0; k < 3; k++) {
        coax_string nk = { c50[k], 8 };
        if (rc50a == 0 && q4_qual_contains_exact_code(s50_c, nk)) out->hits_50++;
    }
    coax_t_Qwen4ProbeResult r50 = (rc50a == 0 && rc50b == 0)
        ? q4_qual_check_needles(s50_c, s50_r, (q50_cold.hit_stop && q50_cold.n_tool_calls == 0) != 0,
                                (coax_string){ c50[0], 8 }, (coax_string){ c50[1], 8 }, (coax_string){ c50[2], 8 },
                                pf50_tps, warm50_ms)
        : (coax_t_Qwen4ProbeResult){ COAX_Qwen4ProbeStatus_fail, COAX_Qwen4ProbeReason_bad_finish_reason };

    char *m85 = q4_build_three_needle_msgs_json(target_85, c85[0], c85[1], c85[2], 85);
    QualTurnOut q85_cold = {0}, q85_warm = {0};
    int rc85a = m85 ? run_qual_turn(sv, m85, NULL, NULL, QWEN4_TRI_FALSE, 64, 1, &q85_cold) : -1;
    int rc85b = (rc85a == 0) ? run_qual_turn(sv, m85, NULL, NULL, QWEN4_TRI_FALSE, 16, 1, &q85_warm) : -1;
    free(m85);

    double pf85_tps = (rc85a == 0 && q85_cold.prefill_ms > 0.1)
        ? ((double)q85_cold.prompt_tokens * 1000.0 / q85_cold.prefill_ms) : 0.0;
    double warm85_ms = (rc85a == 0 && q85_warm.ttft_ms > 0.0) ? q85_warm.ttft_ms : 0.0;
    coax_string s85_c = { q85_cold.content.data ? q85_cold.content.data : "", (int64_t)q85_cold.content.len };
    coax_string s85_r = { q85_cold.reasoning.data ? q85_cold.reasoning.data : "", (int64_t)q85_cold.reasoning.len };
    for (int k = 0; k < 3; k++) {
        coax_string nk = { c85[k], 8 };
        if (rc85a == 0 && q4_qual_contains_exact_code(s85_c, nk)) out->hits_85++;
    }
    coax_t_Qwen4ProbeResult r85 = (rc85a == 0 && rc85b == 0)
        ? q4_qual_check_needles(s85_c, s85_r, (q85_cold.hit_stop && q85_cold.n_tool_calls == 0) != 0,
                                (coax_string){ c85[0], 8 }, (coax_string){ c85[1], 8 }, (coax_string){ c85[2], 8 },
                                pf85_tps, warm85_ms)
        : (coax_t_Qwen4ProbeResult){ COAX_Qwen4ProbeStatus_fail, COAX_Qwen4ProbeReason_bad_finish_reason };

    out->tested_ctx_tokens   = (q85_cold.prompt_tokens > 0) ? q85_cold.prompt_tokens : target_85;
    out->cold_prefill_tok_s  = pf85_tps > 0.0 ? pf85_tps : pf50_tps;
    out->warm_cached_ttft_ms = warm85_ms > 0.0 ? warm85_ms : warm50_ms;
    out->duration_ms         = now_ms() - t0;
    if (r50.status == COAX_Qwen4ProbeStatus_pass && r85.status == COAX_Qwen4ProbeStatus_pass) {
        out->res.status = COAX_Qwen4ProbeStatus_pass;
        out->res.reason = COAX_Qwen4ProbeReason_ok;
    } else {
        out->res = (r50.status != COAX_Qwen4ProbeStatus_pass) ? r50 : r85;
    }

    qual_turn_free(&q50_cold);
    qual_turn_free(&q50_warm);
    qual_turn_free(&q85_cold);
    qual_turn_free(&q85_warm);
}

typedef struct {
    coax_t_Qwen4ProbeResult res;
    int      soak_slots;
    int      needle_hits;
    int      needle_total;
    uint64_t peak_gpu_resident_bytes;
    uint64_t peak_host_anon_bytes;
    uint64_t peak_footprint_bytes;
    uint64_t admitted_cap_bytes;
    double   duration_ms;
} Q4P8Summary;

static void run_p8_concurrent_soak_unlocked(ServerState *sv, int req_soak_slots, Q4P8Summary *out) {
    memset(out, 0, sizeof(*out));
    int n_slots = req_soak_slots;
#ifdef QWEN4_HAS_BATCH_SCHEDULER
    if (n_slots >= 2 && sv->batch_sched && sv->max_slots >= 2) {
        if (n_slots > sv->max_slots) n_slots = sv->max_slots;
        if (n_slots > 8) n_slots = 8;
        double t0 = now_ms();
        uint64_t evict_before = (uint64_t)q4_atomic_load_i64(&sv->cache_evictions_total);
        int per_slot_toks = qwen4_session_max_ctx(sv->sess) / (n_slots * 2);
        if (per_slot_toks > 8192) per_slot_toks = 8192;
        if (per_slot_toks < 1024) per_slot_toks = 1024;

        char codes[8][3][9];
        PreparedPrompt pps[8];
        PsBatchTicket *tickets[8];
        memset(pps, 0, sizeof(pps));
        memset(tickets, 0, sizeof(tickets));
        const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sv->sess);
        ImageList empty_imgs = {0};
        Qwen4ChatOptions copts = qwen4_chat_options_default();
        copts.add_generation_prompt = 1;
        copts.enable_thinking = QWEN4_TRI_FALSE;

        int prep_ok = 1;
        q4_mutex_lock(&sv->mu);
        for (int s = 0; s < n_slots; s++) {
            for (int k = 0; k < 3; k++) {
                uint8_t cb[8];
                coax_v_u8 cv = { cb, 8 };
                (void)q4_qual_make_needle_code(0x5359423038ULL, s + 10, k, cv);
                memcpy(codes[s][k], cb, 8);
                codes[s][k][8] = '\0';
            }
            char *mj = q4_build_three_needle_msgs_json(per_slot_toks, codes[s][0], codes[s][1], codes[s][2], 100 + s);
            char perr[256] = {0};
            if (!mj || build_prepared_prompt(sv->sess, sv->chat_template_override_src, mj, strlen(mj),
                                             NULL, 0, &copts, &empty_imgs, &pps[s], perr, sizeof(perr)) != 0) {
                prep_ok = 0;
            }
            free(mj);
        }
        q4_mutex_unlock(&sv->mu);

        if (prep_ok) {
            for (int s = 0; s < n_slots; s++) {
                PsBatchRequest breq;
                memset(&breq, 0, sizeof(breq));
                breq.client_id     = s;
                breq.client_fd     = -1;
                breq.prompt_tokens = pps[s].ids;
                breq.prompt_len    = pps[s].n_ids;
                breq.max_tokens    = 64;
                breq.temperature   = 0.0f;
                breq.top_p         = 1.0f;
                breq.seed          = 7ULL + (uint64_t)s;
                breq.salt_id       = q4_mix_profile_salt(sv, 0x9000ULL + (uint64_t)s);
                breq.num_stop_ids  = 2;
                breq.stop_ids[0]   = QWEN4_TOK_IM_END;
                breq.stop_ids[1]   = QWEN4_TOK_ENDOFTEXT;
                if (ps_batch_submit(sv->batch_sched, &breq, &tickets[s]) != 0) prep_ok = 0;
            }
        }

        int passed_slots = 0;
        int total_hits = 0;
        PsionicResidencySnapshot peak_snap = {0, 0, 0};
        for (int s = 0; s < n_slots; s++) {
            if (!tickets[s]) continue;
            int32_t gtoks[96];
            int ng = 0;
            int hit_stop = 0;
            while (prep_ok) {
                if (!sv->batch_worker_started) q4_batch_worker_step(sv);
                PsBatchEvent ev;
                int wrc = ps_batch_wait_event(sv->batch_sched, tickets[s], &ev, sv->batch_worker_started ? 120000 : 10);
                if (wrc == 0) {
                    if (sv->batch_worker_started) break;
                    continue;
                }
                if (wrc < 0) break;
                if (ev.token_id >= 0 && ng < 96 && ev.token_id != QWEN4_TOK_IM_END && ev.token_id != QWEN4_TOK_ENDOFTEXT) {
                    gtoks[ng++] = ev.token_id;
                }
                if (ev.finish != 0) {
                    hit_stop = (ev.finish == PS_FINISH_STOP || ev.finish == PS_FINISH_LENGTH) ? 1 : 0;
                    break;
                }
            }
            ps_batch_ticket_release(sv->batch_sched, tickets[s]);
            tickets[s] = NULL;

            int64_t eng_b = qwen4_allocated_bytes(sv->sess);
            PsionicResidencySnapshot sn;
            psionic_sample_residency_with_peak(&sv->abort_reg.peak_footprint_bytes, eng_b, &sn);
            if (sn.gpu_resident_bytes > peak_snap.gpu_resident_bytes) peak_snap.gpu_resident_bytes = sn.gpu_resident_bytes;
            if (sn.host_anon_bytes > peak_snap.host_anon_bytes) peak_snap.host_anon_bytes = sn.host_anon_bytes;
            if (sn.peak_footprint_bytes > peak_snap.peak_footprint_bytes) peak_snap.peak_footprint_bytes = sn.peak_footprint_bytes;

            char *dstr = NULL;
            size_t dlen = 0;
            if (ng > 0 && qwen4_tokenizer_decode_alloc(tok, gtoks, (size_t)ng, 1, &dstr, &dlen) == QWEN4_OK && dstr) {
                coax_string cs = { dstr, (int64_t)dlen };
                int slot_hits = 0;
                for (int k = 0; k < 3; k++) {
                    if (q4_qual_contains_exact_code(cs, (coax_string){ codes[s][k], 8 })) slot_hits++;
                }
                total_hits += slot_hits;
                if (slot_hits == 3 && hit_stop && !q4_qual_looping(cs)) passed_slots++;
                free(dstr);
            }
        }
        for (int s = 0; s < n_slots; s++) prepared_prompt_free(&pps[s]);

        uint64_t evict_after = (uint64_t)q4_atomic_load_i64(&sv->cache_evictions_total);
        int evicted = (evict_after > evict_before) ? (int)(evict_after - evict_before) : 0;
        Qwen4HwProbe hp;
        memset(&hp, 0, sizeof(hp));
        (void)qwen4_probe_hw(&hp);
        uint64_t cap_b = 0;
        if (hp.unified_memory && hp.system_ram_mb > 0) {
            cap_b = ((uint64_t)hp.system_ram_mb * 85ULL / 100ULL) * 1048576ULL;
        } else if (hp.gpu_vram_total_mb > 0) {
            cap_b = (uint64_t)hp.gpu_vram_total_mb * 1048576ULL + (4ULL << 30);
        } else {
            cap_b = (uint64_t)peak_snap.peak_footprint_bytes + (1ULL << 30);
        }

        out->soak_slots              = n_slots;
        out->needle_hits             = total_hits;
        out->needle_total            = n_slots * 3;
        out->peak_gpu_resident_bytes = (uint64_t)peak_snap.gpu_resident_bytes;
        out->peak_host_anon_bytes    = (uint64_t)peak_snap.host_anon_bytes;
        out->peak_footprint_bytes    = (uint64_t)peak_snap.peak_footprint_bytes;
        out->admitted_cap_bytes      = cap_b;
        out->duration_ms             = now_ms() - t0;
        out->res = q4_qual_check_p8_soak((int64_t)n_slots, (int64_t)passed_slots, (int64_t)evicted,
                                         peak_snap.peak_footprint_bytes, (int64_t)cap_b);
        return;
    }
#endif
    out->soak_slots = 0;
    out->res = q4_qual_check_p8_soak(0, 0, 0, 0, 0);
}

static int run_qualification_suite_ex(ServerState *sv, int full_ctx, int soak_slots, Buf *out_json) {
    const double budget_ms = full_ctx ? 600000.0 : 90000.0;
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

    double base_elapsed_ms = now_ms() - suite_t0;
    int base_ok = q4_qual_suite_gate(r1.status, r2.status, r3.status, r4.status, r5.status, r6.status,
                                     base_elapsed_ms, budget_ms) ? 1 : 0;

    Q4P7Summary p7;
    run_p7_long_context_needle_locked(sv, full_ctx, &p7);
    q4_mutex_unlock(&sv->mu);

    int eff_soak = soak_slots;
    if (full_ctx && eff_soak <= 0 && sv->max_slots >= 2) eff_soak = sv->max_slots;
    Q4P8Summary p8;
    run_p8_concurrent_soak_unlocked(sv, eff_soak, &p8);

    double suite_elapsed_ms = now_ms() - suite_t0;
    int suite_ok = base_ok;
    if (full_ctx) {
        coax_t_Qwen4ProbeStatus p7s = p7.res.status;
        suite_ok = q4_qual_full_ctx_gate(base_ok != 0, p7s, p7s, p8.res.status) ? 1 : 0;
    } else if (eff_soak >= 2 && p8.res.status != COAX_Qwen4ProbeStatus_pass) {
        suite_ok = 0;
    }

    q4_mutex_lock(&sv->mu);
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
                       "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"allocated_mb\":%" PRId64 ",\"ple_mmap_mb\":%" PRId64 "},",
             probe_status_str(r6.status), probe_reason_str(r6.reason),
             cold_ttft_ms, warm_ttft_ms, prefill_tok_s, decode_tok_s, alloc_mb, ple_mb);

    buf_addf(out_json, "\"P7_long_context_needle\":{\"status\":\"%s\",\"reason\":\"%s\","
                       "\"needle_hits_50pct\":%d,\"needle_hits_85pct\":%d,\"needle_hits\":%d,"
                       "\"tested_ctx_tokens\":%d,\"cold_prefill_tok_s\":%.2f,\"warm_cached_ttft_ms\":%.2f,\"duration_ms\":%.2f},",
             probe_status_str(p7.res.status), probe_reason_str(p7.res.reason),
             p7.hits_50, p7.hits_85, p7.hits_50 + p7.hits_85,
             p7.tested_ctx_tokens, p7.cold_prefill_tok_s, p7.warm_cached_ttft_ms, p7.duration_ms);

    buf_addf(out_json, "\"P8_concurrent_full_kv_soak\":{\"status\":\"%s\",\"reason\":\"%s\","
                       "\"soak_slots\":%d,\"soak_needle_hits\":%d,\"soak_needle_total\":%d,"
                       "\"peak_gpu_resident_bytes\":%" PRIu64 ",\"peak_host_anon_bytes\":%" PRIu64 ","
                       "\"peak_footprint_bytes\":%" PRIu64 ",\"admitted_cap_bytes\":%" PRIu64 ",\"duration_ms\":%.2f}",
             probe_status_str(p8.res.status), probe_reason_str(p8.res.reason),
             p8.soak_slots, p8.needle_hits, p8.needle_total,
             p8.peak_gpu_resident_bytes, p8.peak_host_anon_bytes,
             p8.peak_footprint_bytes, p8.admitted_cap_bytes, p8.duration_ms);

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

#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static int run_qualification_suite(ServerState *sv, Buf *out_json) {
    return run_qualification_suite_ex(sv, sv->qualify_full_ctx, sv->qualify_soak_slots, out_json);
}

static void handle_qualify(ServerState *sv, int fd, const char *body, size_t body_len) {
    if (sv->prefill_profile == 1) {
        send_error_json(fd, 400, "Bad Request",
                        "SYB-08 refused: exact qualification (/v1/qualify) is forbidden under --prefill-profile fast-int8");
        return;
    }
    int full_ctx = sv->qualify_full_ctx;
    int soak_slots = sv->qualify_soak_slots;
    if (body && body_len > 0) {
        const char *end = body + body_len;
        full_ctx = js_get_bool(body, end, "full_context", full_ctx);
        soak_slots = (int)js_get_num(body, end, "soak_slots", (double)soak_slots);
    }
    Buf out = {0};
    int rc = run_qualification_suite_ex(sv, full_ctx, soak_slots, &out);
    send_json_resp(fd, rc == 0 ? 200 : 500, rc == 0 ? "OK" : "Qualification Failed",
                   out.data ? out.data : "{}", out.len);
    buf_free(&out);
}

#ifdef PSIONIC_HAS_OACI_COAX
/* ---- OACI v1 Tier 1 Confidential Inference Endpoints (/v1/oaci/keys & /v1/oaci/chat/completions) ---- */

static int oaci_parse_cache_policy(const char *s) {
    if (!s || !s[0]) return 1; /* memory_only default */
    if (strcmp(s, "none") == 0) return 0;
    if (strcmp(s, "memory_only") == 0) return 1;
    if (strcmp(s, "encrypted_l3") == 0) return 2;
    return -1;
}

static int oaci_parse_isolation(const char *s) {
    if (!s || !s[0]) return 0; /* standard default */
    if (strcmp(s, "standard") == 0) return 0;
    if (strcmp(s, "single_tenant_batch") == 0) return 1;
    return -1;
}

static int oaci_sha256_raw(const uint8_t *data, size_t len, uint8_t out32[32]) {
    coax_string cs = { (const char *)data, (int64_t)len };
    coax_t_S_Digest dg = S_hash(cs);
    if (dg.error != 0) return -1;
    for (size_t i = 0; i < 8u; i++) {
        uint32_t w = dg.words.e[i];
        out32[i * 4u + 0u] = (uint8_t)(w >> 24);
        out32[i * 4u + 1u] = (uint8_t)(w >> 16);
        out32[i * 4u + 2u] = (uint8_t)(w >> 8);
        out32[i * 4u + 3u] = (uint8_t)w;
    }
    return 0;
}

static void handle_oaci_keys(ServerState *sv, int fd) {
    if (!sv->oaci.initialized) {
        send_error_json(fd, 503, "Service Unavailable", "OACI confidential inference not enabled");
        return;
    }
    uint16_t suite_id = sv->oaci.default_suite_id ? sv->oaci.default_suite_id : 0x0201u;
    const uint8_t *act_pk = (suite_id == 0x0301u) ? sv->oaci.kem_ortho_pub
                          : ((suite_id == 0x0202u) ? sv->oaci.kem1024_pub : sv->oaci.kem_pub);
    size_t act_pk_len = (suite_id == 0x0301u) ? sizeof(sv->oaci.kem_ortho_pub)
                      : ((suite_id == 0x0202u) ? sizeof(sv->oaci.kem1024_pub) : sizeof(sv->oaci.kem_pub));

    char *kem_b64 = (char *)malloc(12288u);
    char *bsig_b64 = (char *)malloc(6144u);
    if (!kem_b64 || !bsig_b64) {
        free(kem_b64);
        free(bsig_b64);
        send_error_json(fd, 500, "Internal Server Error", "out of memory");
        return;
    }
    char kem768_b64[1800];
    char hw_b64[128];
    char sh_b64[64];
    char sig_b64[128];
    char ep_hex[65];
    char rel_hex[65];
    char mmr_hex[65];
    char lora_hex[65];

    psionic_b64_encode_buf(act_pk, act_pk_len, kem_b64, 12288u);
    psionic_b64_encode_buf(sv->oaci.kem_pub, sizeof(sv->oaci.kem_pub), kem768_b64, sizeof(kem768_b64));
    psionic_b64_encode_buf(sv->oaci.hw_psk_pk, sizeof(sv->oaci.hw_psk_pk), hw_b64, sizeof(hw_b64));
    psionic_b64_encode_buf(sv->oaci.shrincs_pk, sizeof(sv->oaci.shrincs_pk), sh_b64, sizeof(sh_b64));
    psionic_b64_encode_buf(sv->oaci.sig_pk, sizeof(sv->oaci.sig_pk), sig_b64, sizeof(sig_b64));
    if (sv->oaci.binding_sig_len > 0) {
        psionic_b64_encode_buf(sv->oaci.binding_sig, sv->oaci.binding_sig_len, bsig_b64, 6144u);
    } else {
        bsig_b64[0] = '\0';
    }
    psionic_hex_encode_bytes(sv->oaci.endpoint_id_pk, 32u, ep_hex);
    psionic_hex_encode_bytes(sv->oaci.release_event_id, 32u, rel_hex);
    psionic_hex_encode_bytes(sv->oaci.cfg.loaded_model_merkle_root.e, 32u, mmr_hex);
    psionic_hex_encode_bytes(sv->oaci.cfg.loaded_lora_sha256.e, 32u, lora_hex);
    coax_string tn = oaci_tier_name(sv->oaci.cfg.local_at_level);

    Buf b = {0};
    buf_addf(&b, "{\"v\":\"openagents.oaci.v1\",\"suite_id\":%u,\"at_level\":", (unsigned)suite_id);
    buf_add_json_str(&b, tn.data, (size_t)tn.count);
    buf_adds(&b, ",\"oa3e_kem_pk_b64\":");
    buf_add_json_str(&b, kem_b64, strlen(kem_b64));
    buf_adds(&b, ",\"oa3e_kem768_pk_b64\":");
    buf_add_json_str(&b, kem768_b64, strlen(kem768_b64));
    if (sv->oaci.cfg.local_at_level >= 2) {
        buf_adds(&b, ",\"hw_psk_pk_b64\":");
        buf_add_json_str(&b, hw_b64, strlen(hw_b64));
    }
    buf_adds(&b, ",\"endpoint_id_pk\":");
    buf_add_json_str(&b, ep_hex, 64u);
    buf_adds(&b, ",\"release_event_id\":");
    buf_add_json_str(&b, rel_hex, 64u);
    buf_adds(&b, ",\"model_merkle_root\":");
    buf_add_json_str(&b, mmr_hex, 64u);
    buf_adds(&b, ",\"manifest_root\":");
    if (sv->manifest_verified && sv->manifest_root_hex[0]) {
        buf_add_json_str(&b, sv->manifest_root_hex, 64u);
    } else {
        buf_adds(&b, "null");
    }
    buf_adds(&b, ",\"lora_sha256\":");
    if (sv->oaci.cfg.has_loaded_lora) {
        buf_add_json_str(&b, lora_hex, 64u);
    } else {
        buf_adds(&b, "null");
    }
    buf_adds(&b, ",\"lora_manifest_root\":");
    if (sv->lora_manifest_verified && sv->lora_manifest_root_hex[0]) {
        buf_add_json_str(&b, sv->lora_manifest_root_hex, 64u);
    } else {
        buf_adds(&b, "null");
    }
    buf_adds(&b, ",\"receipt_verifier_keys\":{\"shrincs_pk_b64\":");
    buf_add_json_str(&b, sh_b64, strlen(sh_b64));
    buf_adds(&b, ",\"p256_pk_b64\":");
    buf_add_json_str(&b, sig_b64, strlen(sig_b64));
    buf_adds(&b, "},\"receipt_sig_pk_b64\":");
    buf_add_json_str(&b, sig_b64, strlen(sig_b64));
    buf_adds(&b, ",\"binding_sig_alg\":2,\"binding_signature_b64\":");
    buf_add_json_str(&b, bsig_b64, strlen(bsig_b64));
    if (sv->oaci.attestation_evidence_json && sv->oaci.attestation_evidence_len > 0) {
        buf_adds(&b, ",\"attestation_evidence\":");
        buf_add(&b, sv->oaci.attestation_evidence_json, sv->oaci.attestation_evidence_len);
    }
    buf_adds(&b, "}");
    send_json_resp(fd, 200, "OK", b.data, b.len);
    buf_free(&b);
    free(kem_b64);
    free(bsig_b64);
}

static void send_oaci_refusal(int fd, int http_status, const char *code_str, const char *reason_str) {
    const char *http_txt = (http_status == 503) ? "Service Unavailable" :
                           (http_status == 409) ? "Conflict" :
                           (http_status == 200) ? "OK" : "Bad Request";
    Buf b = {0};
    buf_adds(&b, "{\"v\":\"openagents.oaci.v1\",\"blind_refusal\":{\"code\":");
    buf_add_json_str(&b, code_str ? code_str : "bad_envelope", code_str ? strlen(code_str) : 12u);
    buf_adds(&b, ",\"reason\":");
    buf_add_json_str(&b, reason_str ? reason_str : "rejected", reason_str ? strlen(reason_str) : 8u);
    buf_adds(&b, "}}");
    send_json_resp(fd, http_status, http_txt, b.data, b.len);
    buf_free(&b);
}

static uint16_t q4_f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) == 0u) return 0u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static double q4_bf16_to_f64_exact(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return (double)f;
}

static int q4_pack_ir7_top128_record(const float *logits, int vocab_size, uint8_t out_rec768[768]) {
    if (!logits || vocab_size < 128 || !out_rec768) return -1;

    double max_l = -1e30;
    for (int v = 0; v < vocab_size; v++) {
        double lv = isfinite((double)logits[v]) ? (double)logits[v] : -1e30;
        if (lv > max_l) max_l = lv;
    }
    double sum_exp = 0.0;
    for (int v = 0; v < vocab_size; v++) {
        double lv = isfinite((double)logits[v]) ? (double)logits[v] : -1e30;
        sum_exp += exp(lv - max_l);
    }
    double lse = max_l + log(sum_exp > 0.0 ? sum_exp : 1.0);

    int32_t top_ids[128];
    double top_vals[128];
    int filled = 0;
    for (int v = 0; v < vocab_size; v++) {
        double lv = isfinite((double)logits[v]) ? (double)logits[v] : -1e30;
        if (filled == 128 && lv <= top_vals[127]) continue;
        int pos = filled;
        if (filled < 128) filled++;
        else pos = 127;
        while (pos > 0 && (lv > top_vals[pos - 1] || (lv == top_vals[pos - 1] && v < top_ids[pos - 1]))) {
            top_vals[pos] = top_vals[pos - 1];
            top_ids[pos] = top_ids[pos - 1];
            pos--;
        }
        top_vals[pos] = lv;
        top_ids[pos] = (int32_t)v;
    }
    if (filled < 128) return -1;

    uint16_t bf[128];
    double sum_p = 0.0;
    for (int k = 0; k < 128; k++) {
        uint32_t id_u = (uint32_t)top_ids[k];
        out_rec768[4 * k + 0] = (uint8_t)(id_u & 0xFFu);
        out_rec768[4 * k + 1] = (uint8_t)((id_u >> 8) & 0xFFu);
        out_rec768[4 * k + 2] = (uint8_t)((id_u >> 16) & 0xFFu);
        out_rec768[4 * k + 3] = (uint8_t)((id_u >> 24) & 0xFFu);

        double lp_d = top_vals[k] - lse;
        float lp_f = (lp_d >= 0.0) ? 0.0f : ((lp_d < -86.5) ? -86.5f : (float)lp_d);
        bf[k] = q4_f32_to_bf16_rne(lp_f);
        sum_p += exp(q4_bf16_to_f64_exact(bf[k]));
    }

    /* Nudge BF16 mantissa -1 ULP toward -inf if RNE rounding pushed probability sum above 1.0 */
    for (int guard = 0; guard < 16 && sum_p > 1.0; guard++) {
        for (int k = 0; k < 128 && sum_p > 1.0; k++) {
            double old_p = exp(q4_bf16_to_f64_exact(bf[k]));
            uint16_t nb = bf[k];
            if (nb == 0x0000u || nb == 0x8000u) {
                double lp_d = top_vals[k] - lse;
                if (lp_d < 0.0) {
                    float lf = (lp_d < -86.5) ? -86.5f : (float)lp_d;
                    uint32_t u = 0;
                    memcpy(&u, &lf, sizeof(u));
                    nb = (uint16_t)((u + 0xFFFFu) >> 16);
                    if (nb == 0x8000u || nb == 0x0000u) nb = 0x8080u;
                }
            } else if (nb > 0x8000u && nb < 0xC2AEu) {
                nb = (uint16_t)(nb + 1u);
            }
            if (nb != bf[k]) {
                bf[k] = nb;
                sum_p = sum_p - old_p + exp(q4_bf16_to_f64_exact(nb));
            }
        }
    }

    for (int k = 0; k < 128; k++) {
        out_rec768[512 + 2 * k + 0] = (uint8_t)(bf[k] & 0xFFu);
        out_rec768[512 + 2 * k + 1] = (uint8_t)((bf[k] >> 8) & 0xFFu);
    }
    return 0;
}

static size_t q4_utf8_safe_chunk_len(const char *s, size_t rem, size_t max_chunk) {
    if (rem <= max_chunk) return rem;
    size_t n = max_chunk;
    while (n > 0 && (((unsigned char)s[n] & 0xC0u) == 0x80u) && (max_chunk - n) < 4u) {
        n--;
    }
    return (n > 0) ? n : max_chunk;
}

static void handle_oaci_inference(ServerState *sv, int fd,
                                  const char *req_hdr, size_t req_hdr_len,
                                  const char *body, size_t body_len,
                                  int is_completions) {
    if (!sv->oaci.initialized) {
        send_oaci_refusal(fd, 503, "posture_insufficient", "OACI endpoint not initialized");
        return;
    }
    const char *end = body + body_len;
    const char *aad0 = NULL, *aad1 = NULL;
    if (!js_obj_get(body, end, "routing_aad", &aad0, &aad1) || !aad0 || aad1 <= aad0 || *aad0 != '{') {
        send_oaci_refusal(fd, 400, "bad_envelope", "missing routing_aad object");
        return;
    }

    /* Extract exact AAD bytes: routing_aad_jcs -> routing_aad_raw_b64 -> raw routing_aad slice */
    uint8_t *aad_bytes = NULL;
    size_t aad_len = 0u;
    char *aad_jcs = js_get_str_alloc(body, end, "routing_aad_jcs");
    if (aad_jcs && aad_jcs[0]) {
        aad_len = strlen(aad_jcs);
        aad_bytes = (uint8_t *)aad_jcs;
        aad_jcs = NULL;
    } else {
        free(aad_jcs);
        char *aad_raw_b64 = js_get_str_alloc(body, end, "routing_aad_raw_b64");
        if (aad_raw_b64 && aad_raw_b64[0]) {
            size_t bl = strlen(aad_raw_b64);
            aad_bytes = (uint8_t *)malloc(bl + 4u);
            if (!aad_bytes || psionic_b64_decode_buf(aad_raw_b64, bl, aad_bytes, bl + 4u, &aad_len) != 0) {
                free(aad_raw_b64);
                free(aad_bytes);
                send_oaci_refusal(fd, 400, "bad_envelope", "invalid routing_aad_raw_b64");
                return;
            }
            free(aad_raw_b64);
        } else {
            free(aad_raw_b64);
            aad_len = (size_t)(aad1 - aad0);
            aad_bytes = (uint8_t *)malloc(aad_len + 1u);
            if (!aad_bytes) {
                send_oaci_refusal(fd, 503, "posture_insufficient", "oom");
                return;
            }
            memcpy(aad_bytes, aad0, aad_len);
        }
    }

    int is_layout_a = 0;
    char *box_b64 = js_get_str_alloc(body, end, "oa3e_envelope_b64");
    if (box_b64 && box_b64[0]) {
        is_layout_a = 1;
    } else {
        free(box_b64);
        box_b64 = js_get_str_alloc(body, end, "oa3e_box_b64");
    }
    if (!box_b64 || !box_b64[0]) {
        free(box_b64);
        free(aad_bytes);
        send_oaci_refusal(fd, 400, "bad_envelope", "missing oa3e_envelope_b64 / oa3e_box_b64");
        return;
    }
    size_t box_b64_len = strlen(box_b64);
    if (box_b64_len > (2u * 1024u * 1024u)) {
        free(box_b64);
        free(aad_bytes);
        send_oaci_refusal(fd, 400, "bound_exceeded", "envelope exceeds max limit");
        return;
    }
    uint8_t *box_bytes = (uint8_t *)malloc(box_b64_len + 4u);
    size_t box_len = 0u;
    if (!box_bytes || psionic_b64_decode_buf(box_b64, box_b64_len, box_bytes, box_b64_len + 4u, &box_len) != 0) {
        free(box_b64);
        free(box_bytes);
        free(aad_bytes);
        send_oaci_refusal(fd, 400, "bad_envelope", "invalid base64 envelope");
        return;
    }
    free(box_b64);

    int accept_sse = 0;
    if (req_hdr && req_hdr_len > 0) {
        char acc_buf[256] = {0};
        if (psionic_extract_http_header(req_hdr, req_hdr_len, "Accept", acc_buf, sizeof(acc_buf)) &&
            strstr(acc_buf, "text/event-stream") != NULL) {
            accept_sse = 1;
        }
    }
    int use_sse = (accept_sse || is_layout_a) ? 1 : 0;

    /* Populate OaciRoutingMeta from plaintext RoutingAAD (strictly BEFORE touching private keys) */
    coax_t_OaciRoutingMeta meta;
    memset(&meta, 0, sizeof(meta));
    char *v_str = js_get_str_alloc(aad0, aad1, "v");
    meta.version_ok = (v_str && strcmp(v_str, "openagents.oaci.v1") == 0) ? 1 : 0;
    free(v_str);

    char *req_id = js_get_str_alloc(aad0, aad1, "request_id");
    if (req_id && req_id[0] && strlen(req_id) <= 64u) {
        meta.request_id_len = (int64_t)strlen(req_id);
        memcpy(meta.request_id.e, req_id, (size_t)meta.request_id_len);
    }
    free(req_id);

    char *mt_str = js_get_str_alloc(aad0, aad1, "min_tier");
    if (mt_str) {
        coax_string cs_mt = { mt_str, (int64_t)strlen(mt_str) };
        meta.min_tier = oaci_parse_tier(cs_mt);
    }
    free(mt_str);

    int mmr_ok = 0;
    char *mmr_str = js_get_str_alloc(aad0, aad1, "model_merkle_root");
    if (mmr_str && psionic_hex_decode_exact(mmr_str, meta.model_merkle_root.e, 32u) == 0) mmr_ok = 1;
    free(mmr_str);

    int lora_ok = 1;
    char *lora_str = js_get_str_alloc(aad0, aad1, "lora_sha256");
    if (lora_str && lora_str[0]) {
        meta.has_lora = 1;
        if (psionic_hex_decode_exact(lora_str, meta.lora_sha256.e, 32u) != 0) lora_ok = 0;
    }
    free(lora_str);

    meta.max_tokens = (int64_t)js_get_num(aad0, aad1, "max_tokens", 0.0);
    meta.prompt_token_bound = (int64_t)js_get_num(aad0, aad1, "prompt_token_bound", 0.0);
    const char *tr0 = NULL, *tr1 = NULL;
    if (js_obj_get(aad0, aad1, "traits", &tr0, &tr1) && tr0 && tr1 > tr0 && *tr0 == '{') {
        meta.trait_tools = js_get_bool(tr0, tr1, "tools", 0) ? 1 : 0;
        meta.trait_vision = js_get_bool(tr0, tr1, "vision", 0) ? 1 : 0;
        meta.trait_reasoning = js_get_bool(tr0, tr1, "reasoning", 0) ? 1 : 0;
    }
    char *cp_str = js_get_str_alloc(aad0, aad1, "cache_policy");
    meta.cache_policy = oaci_parse_cache_policy(cp_str);
    free(cp_str);

    char *iso_str = js_get_str_alloc(aad0, aad1, "isolation");
    meta.isolation = oaci_parse_isolation(iso_str);
    free(iso_str);

    meta.pad_bucket_bytes = (int64_t)js_get_num(aad0, aad1, "pad_bucket_bytes", 256.0);
    meta.zdr_required = js_get_bool(aad0, aad1, "zdr_required", 1) ? 1 : 0;
    meta.issued_at_ms = (int64_t)js_get_num(aad0, aad1, "issued_at_ms", 0.0);
    meta.expires_at_ms = (int64_t)js_get_num(aad0, aad1, "expires_at_ms", 0.0);

    const char *cpol0 = NULL, *cpol1 = NULL;
    if (js_obj_get(aad0, aad1, "crypto_policy", &cpol0, &cpol1) && cpol0 && cpol1 > cpol0 && *cpol0 == '{') {
        meta.crypto_policy.require_orthogonal_pq = js_get_bool(cpol0, cpol1, "require_orthogonal_pq", 0) ? 1 : 0;
        meta.crypto_policy.banned_family_mask = (uint32_t)js_get_num(cpol0, cpol1, "banned_family_mask", 0.0);
        meta.crypto_policy.require_pq_receipt = js_get_bool(cpol0, cpol1, "require_pq_receipt", 0) ? 1 : 0;
    }

    /* Declared AAD SHA-256: from optional top-level `routing_aad_sha256` field, else SHA-256 of AAD bytes */
    char *decl_aad_hex = js_get_str_alloc(body, end, "routing_aad_sha256");
    int aad_hex_ok = 1;
    if (decl_aad_hex && decl_aad_hex[0]) {
        if (psionic_hex_decode_exact(decl_aad_hex, meta.declared_aad_sha256.e, 32u) != 0) aad_hex_ok = 0;
    } else {
        if (oaci_sha256_raw(aad_bytes, aad_len, meta.declared_aad_sha256.e) != 0) aad_hex_ok = 0;
    }
    free(decl_aad_hex);

    meta.schema_ok = (mmr_ok && lora_ok && aad_hex_ok) ? 1 : 0;

    /* Steps 1..8: #authority pre-decryption admission under mutex (replay ring cache is shared) */
    int64_t req_now_ms = wall_epoch_ms();
    q4_mutex_lock(&sv->mu);
    coax_v_t_OaciReplayCache c_rc = { &sv->oaci.replay, 1 };
    coax_rv_u8 c_box = { box_bytes, (int64_t)box_len };
    coax_rv_u8 c_aad = { aad_bytes, (int64_t)aad_len };
    coax_t_OaciAdmitResult admit = oaci_admit_pre_decrypt(sv->oaci.cfg, meta, c_rc, req_now_ms, c_box, c_aad);
    q4_mutex_unlock(&sv->mu);

    if (admit.status != 0) {
        coax_string cn = oaci_status_code_name(admit.status);
        char cname[64];
        size_t cl = (cn.count > 0 && (size_t)cn.count < sizeof(cname)) ? (size_t)cn.count : 0u;
        if (cl > 0u) memcpy(cname, cn.data, cl);
        cname[cl] = '\0';
        free(box_bytes);
        free(aad_bytes);
        send_oaci_refusal(fd, (int)admit.http_status, cname, cname);
        return;
    }

    /* Step 9: Decrypt OA3E envelope into heap-allocated scoped plaintext arena (supports 256 KiB+ prompts!) */
    size_t plain_cap = (box_len > 4096u) ? box_len : 4096u;
    uint8_t *plain_arena = (uint8_t *)calloc(plain_cap + 1u, 1u);
    if (!plain_arena) {
        free(box_bytes);
        free(aad_bytes);
        send_oaci_refusal(fd, 503, "posture_insufficient", "oom");
        return;
    }
    coax_t_OaciSessionKeys sess_keys;
    memset(&sess_keys, 0, sizeof(sess_keys));
    coax_v_u8  c_pl = { plain_arena, (int64_t)plain_cap };
    coax_v_t_OaciSessionKeys c_sk = { &sess_keys, 1 };

    uint16_t box_suite = admit.suite_id;
    int has_hw = (admit.flags & 0x0004u) != 0;
    coax_rv_u8 c_hw_sk = { has_hw ? sv->oaci.hw_psk_sk : NULL, has_hw ? 32 : 0 };
    coax_rv_u8 c_oob_empty = { NULL, 0 };

    int64_t plain_len = -1;
    if (is_layout_a) {
        const uint8_t *rx_sk_ptr = (box_suite == 0x0301u) ? sv->oaci.kem_ortho_sk
                                 : ((box_suite == 0x0202u) ? sv->oaci.kem1024_dk : sv->oaci.kem_dk);
        int64_t rx_sk_len = (box_suite == 0x0301u) ? 128
                          : ((box_suite == 0x0202u) ? 3200 : 2432);
        coax_rv_u8 c_rx_sk = { rx_sk_ptr, rx_sk_len };
        coax_v_u8  c_aad_mut = { aad_bytes, (int64_t)aad_len };
        coax_v_u8  c_env_mut = { box_bytes, (int64_t)box_len };
        plain_len = oaci_open_envelope(c_rx_sk, c_hw_sk, c_oob_empty, c_aad_mut, c_env_mut, c_pl, c_sk);
    } else if (box_suite == 0x0301u) {
        coax_rv_u8 c_osk = { sv->oaci.kem_ortho_sk, 128 };
        plain_len = oaci_open_request_ortho_xmh(c_osk, c_hw_sk, c_oob_empty, c_aad, c_box, c_pl, c_sk);
    } else if (box_suite == 0x0202u) {
        coax_rv_u8 c_dk10 = { sv->oaci.kem1024_dk, 3200 };
        plain_len = oaci_open_request_1024(c_dk10, c_hw_sk, c_oob_empty, c_aad, c_box, c_pl, c_sk);
    } else {
        coax_rv_u8 c_dk = { sv->oaci.kem_dk, 2432 };
        plain_len = oaci_open_request_tier1(c_dk, c_aad, c_box, c_pl, c_sk);
    }
    free(box_bytes);

    if (plain_len < 0 || !sess_keys.ok) {
        psionic_secure_zero(plain_arena, plain_cap + 1u);
        free(plain_arena);
        psionic_secure_zero(&sess_keys, sizeof(sess_keys));
        free(aad_bytes);
        send_oaci_refusal(fd, 400, "seal_unopenable", "seal_unopenable");
        return;
    }
    plain_arena[plain_len] = '\0';

    /* Steps 10..13: Parse decrypted request inside scoped arena & run #authority post-decrypt admission */
    const char *p_beg = (const char *)plain_arena;
    const char *p_end = p_beg + (size_t)plain_len;
    coax_t_OaciInnerBind inner;
    memset(&inner, 0, sizeof(inner));

    const char *b0 = NULL, *b1 = NULL;
    int bind_ok = 0;
    if (js_obj_get(p_beg, p_end, "_oaci_bind", &b0, &b1) && b0 && b1 > b0 && *b0 == '{') {
        bind_ok = 1;
        char *bid = js_get_str_alloc(b0, b1, "request_id");
        if (bid && strlen(bid) <= 64u) {
            inner.request_id_len = (int64_t)strlen(bid);
            memcpy(inner.request_id.e, bid, (size_t)inner.request_id_len);
        } else {
            bind_ok = 0;
        }
        free(bid);
        char *bmmr = js_get_str_alloc(b0, b1, "model_merkle_root");
        if (!bmmr || psionic_hex_decode_exact(bmmr, inner.model_merkle_root.e, 32u) != 0) bind_ok = 0;
        free(bmmr);
        char *blora = js_get_str_alloc(b0, b1, "lora_sha256");
        if (blora && blora[0]) {
            inner.has_lora = 1;
            if (psionic_hex_decode_exact(blora, inner.lora_sha256.e, 32u) != 0) bind_ok = 0;
        }
        free(blora);
        inner.bind_max_tokens = (int64_t)js_get_num(b0, b1, "max_tokens", -1.0);
        char *bcp = js_get_str_alloc(b0, b1, "cache_policy");
        inner.bind_cache_policy = oaci_parse_cache_policy(bcp);
        free(bcp);
    }

    inner.body_max_tokens = (int64_t)js_get_num(p_beg, p_end, "max_tokens",
                                                js_get_num(p_beg, p_end, "max_completion_tokens", (double)meta.max_tokens));
    const char *t0 = NULL, *t1 = NULL;
    if (js_obj_get(p_beg, p_end, "tools", &t0, &t1) && js_array_is_nonempty(t0, t1)) {
        inner.inner_has_tools = 1;
    }

    float req_temp = (float)js_get_num(p_beg, p_end, "temperature", 0.0);
    float req_top_p = (float)js_get_num(p_beg, p_end, "top_p", 1.0);
    int req_top_k = (int)js_get_num(p_beg, p_end, "top_k", 0.0);

    Buf msgs_buf = {0}, tools_buf = {0};
    ImageList imgs = {0};
    char perr[256] = {0};
    int msgs_ok = 0;
    char *raw_prompt_str = NULL;
    if (is_completions) {
        raw_prompt_str = js_get_str_alloc(p_beg, p_end, "prompt");
        if (raw_prompt_str != NULL) msgs_ok = 1;
    } else {
        const char *m0 = NULL, *m1 = NULL;
        if (js_obj_get(p_beg, p_end, "messages", &m0, &m1) &&
            normalize_chat_messages(m0, m1, &msgs_buf, &imgs, perr, sizeof(perr)) == 0) {
            msgs_ok = 1;
        }
    }
    if (imgs.count > 0 || js_get_bool(p_beg, p_end, "has_vision", 0)) {
        inner.inner_has_vision = 1;
    }
    if (t0 && t1 && js_array_is_nonempty(t0, t1)) {
        buf_add(&tools_buf, t0, (size_t)(t1 - t0));
    }

    Qwen4ChatOptions copts = qwen4_chat_options_default();
    copts.add_generation_prompt = 1;
    PreparedPrompt pp;
    memset(&pp, 0, sizeof(pp));
    int prep_rc = -1;

    q4_mutex_lock(&sv->mu);
    q4_atomic_store_int(&sv->engine_busy, 1);

    if (bind_ok && msgs_ok) {
        if (is_completions) {
            const Qwen4Tokenizer *ctok = qwen4_session_tokenizer(sv->sess);
            size_t plen_str = strlen(raw_prompt_str);
            size_t tok_cnt = 0u;
            if (plen_str > 0u) {
                if (qwen4_tokenize_segment_alloc(ctok, raw_prompt_str, plen_str, 1, &pp.ids, &tok_cnt) == QWEN4_OK) {
                    pp.n_ids = (int)tok_cnt;
                    prep_rc = 0;
                }
            } else {
                pp.ids = (int32_t *)malloc(sizeof(int32_t));
                if (pp.ids) {
                    pp.ids[0] = QWEN4_TOK_ENDOFTEXT;
                    pp.n_ids = 1;
                    prep_rc = 0;
                }
            }
        } else {
            ParsedVlmTileMeta oaci_tile_meta = {0};
            if (imgs.count > 0 && parse_vlm_tile_cache_json(p_beg, p_end, &oaci_tile_meta, perr, sizeof(perr)) != 0) {
                prep_rc = -2;
            } else {
                int oaci_allow_cache = (!sv->zdr_mode && meta.cache_policy != 0) ? 1 : 0;
                uint64_t oaci_salt = 0;
                memcpy(&oaci_salt, inner.model_merkle_root.e, sizeof(oaci_salt));
                prep_rc = build_prepared_prompt_epd_ex(sv, sv->sess, oaci_salt, oaci_allow_cache, &oaci_tile_meta,
                                                       sv->chat_template_override_src,
                                                       msgs_buf.data, msgs_buf.len,
                                                       tools_buf.data, tools_buf.len,
                                                       &copts, &imgs, &pp, perr, sizeof(perr));
            }
            parsed_vlm_tile_meta_free(&oaci_tile_meta);
        }
    }
    if (raw_prompt_str) {
        psionic_secure_zero(raw_prompt_str, strlen(raw_prompt_str));
        free(raw_prompt_str);
        raw_prompt_str = NULL;
    }
    inner.parse_ok = (bind_ok && msgs_ok && prep_rc == 0) ? 1 : 0;
    inner.actual_prompt_tokens = (prep_rc == 0) ? (int64_t)pp.n_ids : 0;

    coax_t_OaciPostResult post = oaci_admit_post_decrypt(meta, inner);
    if (post.status != 0) {
        ps_zero_slot_kv_and_act(sv->sess);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_mutex_unlock(&sv->mu);
        if (pp.ids && pp.n_ids > 0) psionic_secure_zero(pp.ids, (size_t)pp.n_ids * sizeof(int32_t));
        prepared_prompt_free(&pp);
        if (msgs_buf.data && msgs_buf.len > 0) psionic_secure_zero(msgs_buf.data, msgs_buf.len);
        buf_free(&msgs_buf);
        buf_free(&tools_buf);
        image_list_free(&imgs);
        psionic_secure_zero(plain_arena, plain_cap + 1u);
        free(plain_arena);
        psionic_secure_zero(&sess_keys, sizeof(sess_keys));
        free(aad_bytes);
        send_oaci_refusal(fd, 400, "content_unsupported", "content_unsupported");
        return;
    }

    /* Execute inference with isolated zeroized slot (+ real IR7 top-128 logit commitment!) */
    qwen4_session_reset(sv->sess);
    int gen_cap = (int)post.generation_cap;
    int max_lim = (sv->oaci.cfg.max_tokens_limit > 0) ? (int)sv->oaci.cfg.max_tokens_limit : 4096;
    if (gen_cap > max_lim) gen_cap = max_lim;
    int32_t *gen_ids = (int32_t *)calloc((size_t)(gen_cap > 0 ? gen_cap : 1), sizeof(int32_t));
    uint8_t *ir7_recs = use_sse ? (uint8_t *)calloc(256u, 768u) : NULL;
    int ir7_count = 0;
    int ir7_ok = 1;
    int n_gen = 0;
    int finish_code = 0; /* OACI_FINISH_STOP */
    int inf_ok = 0;
    uint64_t oaci_seq = ++sv->req_seq;
    const Qwen4Tokenizer *tk_stop = qwen4_session_tokenizer(sv->sess);

    {
        char oaci_rid[80] = {0};
        if (inner.request_id_len > 0 && (size_t)inner.request_id_len < sizeof(oaci_rid)) {
            memcpy(oaci_rid, inner.request_id.e, (size_t)inner.request_id_len);
            oaci_rid[inner.request_id_len] = '\0';
            psionic_abort_tls_set_req_id(oaci_rid);
        }
    }
    SsePrefillCtx oaci_pf_ctx = { fd, 0, 0, pp.n_ids, 0, "" };
    qwen4_set_prefill_progress_cb(sv->sess, on_sse_prefill_progress, &oaci_pf_ctx);
    int oaci_pf_rc = (pp.ov_embd && pp.ov_mask && pp.mrope)
                   ? qwen4_prefill_multimodal(sv->sess, pp.ids, pp.ov_mask, pp.ov_embd, pp.mrope, pp.n_ids, 1)
                   : q4_exec_prefill(sv, pp.ids, pp.n_ids, 1, oaci_seq);
    qwen4_set_prefill_progress_cb(sv->sess, NULL, NULL);
    if (oaci_pf_ctx.aborted) oaci_pf_rc = QWEN4_PREFILL_ABORTED;
    if (gen_ids && oaci_pf_rc == 0) {
        inf_ok = 1;
        Qwen4SampleParams sp;
        memset(&sp, 0, sizeof(sp));
        sp.temperature = req_temp;
        sp.top_p = req_top_p;
        sp.top_k = req_top_k;
        uint64_t local_rng = sv->rng_state ^ 0x51A7C3E9ULL;
        int vocab_sz = qwen4_session_vocab_size(sv->sess);

        for (int g = 0; g < gen_cap; g++) {
            if (q4_sock_disconnected(fd)) {
                finish_code = 0;
                break;
            }
            sp.recent_tokens = gen_ids;
            sp.n_recent_tokens = n_gen;
            int32_t tok = qwen4_sample(sv->sess, &sp, &local_rng);
            int is_eos = (tok < 0 || tok == QWEN4_TOK_ENDOFTEXT || (tk_stop && tok == tk_stop->eos_id) ||
                          (!is_completions && (tok == QWEN4_TOK_IM_END || (tk_stop && qwen4_tokenizer_is_stop(tk_stop, tok)))));
            if (is_eos) {
                finish_code = 0;
                break;
            }
            if (ir7_recs && ir7_ok && ir7_count < 256) {
                const float *lg = qwen4_logits(sv->sess);
                if (lg && vocab_sz >= 128 && q4_pack_ir7_top128_record(lg, vocab_sz, ir7_recs + (size_t)ir7_count * 768u) == 0) {
                    ir7_count++;
                } else {
                    ir7_ok = 0;
                }
            }
            gen_ids[n_gen++] = tok;
            if (g + 1 < gen_cap) {
                if (q4_exec_step(sv, tok, 1, oaci_seq) != 0) {
                    finish_code = 3;
                    break;
                }
            } else {
                finish_code = 1; /* length */
            }
        }
    }

    Buf decoded_text = {0};
    if (inf_ok && n_gen > 0) {
        const Qwen4Tokenizer *tk = qwen4_session_tokenizer(sv->sess);
        Qwen4Utf8Decoder udec;
        qwen4_utf8_decoder_init(&udec);
        for (int g = 0; g < n_gen; g++) {
            char piece[256];
            size_t pl = 0u;
            if (qwen4_tokenizer_decode_step(tk, &udec, gen_ids[g], is_completions ? 0 : 1, piece, sizeof(piece), &pl) == QWEN4_OK && pl > 0u) {
                buf_add(&decoded_text, piece, pl);
            }
        }
        char tail[64];
        size_t tl = 0u;
        if (qwen4_tokenizer_decode_flush(&udec, tail, sizeof(tail), &tl) == QWEN4_OK && tl > 0u) {
            buf_add(&decoded_text, tail, tl);
        }
    }

    /* Step 14: Mandatory slot-retirement GPU zeroization epilogue (ALWAYS executes!) */
    ps_zero_slot_kv_and_act(sv->sess);
    q4_atomic_store_int(&sv->engine_busy, 0);
    q4_mutex_unlock(&sv->mu);

    const char *fin_str = (finish_code == 1) ? "length" : ((finish_code == 3) ? "error" : "stop");
    Buf usage_plain = {0};
    buf_addf(&usage_plain, "{\"finish_reason\":\"%s\",\"prompt_tokens\":%d,\"completion_tokens\":%d,\"cached_tokens\":0}",
             fin_str, pp.n_ids, n_gen);

    int bucket = (int)admit.effective_pad_bucket;
    if (bucket != 256 && bucket != 1024) bucket = 256;

    coax_t_OaciBlindUsage bu;
    memset(&bu, 0, sizeof(bu));
    bu.request_id_len = meta.request_id_len;
    memcpy(bu.request_id.e, meta.request_id.e, (size_t)meta.request_id_len);
    memcpy(bu.routing_aad_sha256.e, meta.declared_aad_sha256.e, 32u);
    bu.at_level = sv->oaci.cfg.local_at_level;
    memcpy(bu.model_merkle_root.e, sv->oaci.cfg.loaded_model_merkle_root.e, 32u);
    bu.has_lora = sv->oaci.cfg.has_loaded_lora;
    memcpy(bu.lora_sha256.e, sv->oaci.cfg.loaded_lora_sha256.e, 32u);
    bu.prompt_tokens = (uint64_t)pp.n_ids;
    bu.completion_tokens = (uint64_t)n_gen;
    bu.cached_tokens = 0;
    bu.finish_reason = (int64_t)finish_code;
    bu.issued_at_ms = (uint64_t)wall_epoch_ms();

    if (use_sse && ir7_recs && ir7_ok && ir7_count > 0) {
        coax_v_u8 c_jctx = { bu.routing_aad_sha256.e, 32 };
        coax_v_u8 c_recs = { ir7_recs, (int64_t)ir7_count * 768 };
        coax_v_u8 c_root = { bu.logit_commit_sha256.e, 32 };
        if (pqp_top128_cpu_commit((int64_t)ir7_count, (uint32_t)pp.n_ids, c_jctx, c_recs, c_root)) {
            bu.has_logit_commit = 1;
        }
    }
    if (ir7_recs) {
        psionic_secure_zero(ir7_recs, 256u * 768u);
        free(ir7_recs);
        ir7_recs = NULL;
    }

    coax_rv_u8 c_kr = { sess_keys.k_resp.e, 32 };
    coax_rv_u8 c_np = { sess_keys.n_resp_prefix.e, 16 };
    coax_rv_u8 c_id = { meta.request_id.e, meta.request_id_len };

    if (use_sse) {
        /* SSE OACI mode: seal raw UTF-8 delta frames (<= 3800 B each) + encrypted_usage + ir7_commit + SHRINCS blind_usage */
        Buf all_raw_frames = {0};
        Buf sse_out = {0};
        uint8_t frame_buf[24 + 4096 + 16];
        uint8_t frame_usage[24 + 4096 + 16];
        char fb64[6000];
        int seal_ok = 1;
        uint64_t k_idx = 0;

        size_t text_off = 0u;
        size_t text_total = decoded_text.len;
        do {
            size_trem: ;
            size_t rem = (text_total > text_off) ? (text_total - text_off) : 0u;
            size_t clen = q4_utf8_safe_chunk_len(decoded_text.data ? (decoded_text.data + text_off) : "", rem, 3800u);
            const uint8_t *pptr = (clen > 0 && decoded_text.data) ? (const uint8_t *)(decoded_text.data + text_off) : (const uint8_t *)"";
            coax_rv_u8 c_pc = { pptr, (int64_t)clen };
            coax_v_u8  c_fc = { frame_buf, (int64_t)sizeof(frame_buf) };
            int64_t fl = oaci_seal_resp_chunk(c_kr, c_np, c_id, k_idx, 0, (int64_t)bucket, c_pc, c_fc);
            if (fl <= 0) { seal_ok = 0; break; }
            buf_add(&all_raw_frames, (const char *)frame_buf, (size_t)fl);
            psionic_b64_encode_buf(frame_buf, (size_t)fl, fb64, sizeof(fb64));
            buf_addf(&sse_out, "data: {\"type\":\"chunk\",\"k\":%" PRIu64 ",\"is_final\":false,\"frame_b64\":\"%s\"}\n\n",
                     k_idx, fb64);
            k_idx++;
            text_off += clen;
            (void)sizeof(int);
            goto check_more_text;
        check_more_text:
            if (text_off < text_total) goto size_trem;
        } while (0);

        coax_rv_u8 c_pu = { (const uint8_t *)(usage_plain.data ? usage_plain.data : ""), (int64_t)usage_plain.len };
        coax_v_u8  c_fu = { frame_usage, (int64_t)sizeof(frame_usage) };
        int64_t fu_len = seal_ok ? oaci_seal_resp_chunk(c_kr, c_np, c_id, k_idx, 1, (int64_t)bucket, c_pu, c_fu) : -1;
        if (fu_len <= 0) seal_ok = 0;

        if (seal_ok) {
            psionic_b64_encode_buf(frame_usage, (size_t)fu_len, fb64, sizeof(fb64));
            buf_addf(&sse_out, "data: {\"type\":\"encrypted_usage\",\"k\":%" PRIu64 ",\"is_final\":true,\"frame_b64\":\"%s\"}\n\n",
                     k_idx, fb64);
        }

        bu.chunk_count = k_idx;
        if (seal_ok) {
            (void)oaci_sha256_raw((const uint8_t *)(all_raw_frames.data ? all_raw_frames.data : ""), all_raw_frames.len, bu.frames_sha256.e);
            (void)oaci_sha256_raw(frame_usage, (size_t)fu_len, bu.sealed_usage_sha256.e);
        }
        buf_free(&all_raw_frames);

        uint8_t *sh_sig = (uint8_t *)malloc(4321u);
        int64_t sh_sig_len = 0;
        uint8_t p256_sig[64];
        int used_sig_alg = 2;
        int sig_ok = 0;
        if (seal_ok && sh_sig) {
            q4_mutex_lock(&sv->mu);
            coax_v_t_SlhDsaWork c_ws = { &sv->oaci.slh_ws, 1 };
            coax_v_t_ShrincsState c_st = { &sv->oaci.shrincs_st, 1 };
            coax_rv_u8 c_sh_sk = { sv->oaci.shrincs_sk, 80 };
            coax_v_u8  c_sh_out = { sh_sig, 4321 };
            sh_sig_len = oaci_sign_blind_usage_shrincs(bu, c_ws, c_st, c_sh_sk, c_sh_out);
            q4_mutex_unlock(&sv->mu);
            if (sh_sig_len > 0) {
                sig_ok = 1;
            } else {
                coax_rv_u8 c_p256_sk = { sv->oaci.sig_sk, 32 };
                coax_v_u8  c_p256_out = { p256_sig, 64 };
                if (oaci_sign_blind_usage(bu, c_p256_sk, c_p256_out)) {
                    used_sig_alg = 0;
                    sig_ok = 1;
                }
            }
        }

        /* Wipe ALL plaintext arenas and ephemeral session keys before writing network response */
        if (pp.ids && pp.n_ids > 0) psionic_secure_zero(pp.ids, (size_t)pp.n_ids * sizeof(int32_t));
        prepared_prompt_free(&pp);
        if (gen_ids) { psionic_secure_zero(gen_ids, (size_t)(gen_cap > 0 ? gen_cap : 1) * sizeof(int32_t)); free(gen_ids); }
        if (decoded_text.data && decoded_text.len > 0) psionic_secure_zero(decoded_text.data, decoded_text.len);
        buf_free(&decoded_text);
        if (usage_plain.data && usage_plain.len > 0) psionic_secure_zero(usage_plain.data, usage_plain.len);
        buf_free(&usage_plain);
        if (msgs_buf.data && msgs_buf.len > 0) psionic_secure_zero(msgs_buf.data, msgs_buf.len);
        buf_free(&msgs_buf);
        buf_free(&tools_buf);
        image_list_free(&imgs);
        psionic_secure_zero(plain_arena, plain_cap + 1u);
        free(plain_arena);
        psionic_secure_zero(&sess_keys, sizeof(sess_keys));
        free(aad_bytes);

        if (!sig_ok) {
            free(sh_sig);
            buf_free(&sse_out);
            send_oaci_refusal(fd, 503, "posture_insufficient", "failed sealing OACI SSE response");
            return;
        }

        char aad_hex[65], mmr_hex[65], lora_hex[65], fr_hex[65], su_hex[65], lc_hex[65];
        psionic_hex_encode_bytes(bu.routing_aad_sha256.e, 32u, aad_hex);
        psionic_hex_encode_bytes(bu.model_merkle_root.e, 32u, mmr_hex);
        psionic_hex_encode_bytes(bu.lora_sha256.e, 32u, lora_hex);
        psionic_hex_encode_bytes(bu.frames_sha256.e, 32u, fr_hex);
        psionic_hex_encode_bytes(bu.sealed_usage_sha256.e, 32u, su_hex);
        psionic_hex_encode_bytes(bu.logit_commit_sha256.e, 32u, lc_hex);
        coax_string at_s = oaci_tier_name(bu.at_level);

        if (bu.has_logit_commit) {
            buf_addf(&sse_out, "data: {\"type\":\"ir7_commit\",\"logit_commit_sha256\":\"%s\"}\n\n", lc_hex);
        }

        char *sig_b64_dyn = (char *)malloc(6144u);
        if (sig_b64_dyn) {
            if (used_sig_alg == 2) psionic_b64_encode_buf(sh_sig, (size_t)sh_sig_len, sig_b64_dyn, 6144u);
            else psionic_b64_encode_buf(p256_sig, 64u, sig_b64_dyn, 6144u);
        }
        free(sh_sig);

        buf_adds(&sse_out, "data: {\"type\":\"blind_usage\",\"receipt\":{\"request_id\":");
        buf_add_json_str(&sse_out, (const char *)bu.request_id.e, (size_t)bu.request_id_len);
        buf_addf(&sse_out, ",\"routing_aad_sha256\":\"%s\",\"at_level\":", aad_hex);
        buf_add_json_str(&sse_out, at_s.data, (size_t)at_s.count);
        buf_addf(&sse_out, ",\"model_merkle_root\":\"%s\",\"lora_sha256\":", mmr_hex);
        if (bu.has_lora) buf_add_json_str(&sse_out, lora_hex, 64u);
        else buf_adds(&sse_out, "null");
        buf_addf(&sse_out, ",\"prompt_tokens\":%" PRIu64 ",\"completion_tokens\":%" PRIu64
                           ",\"cached_tokens\":%" PRIu64 ",\"finish_reason\":\"%s\",\"chunk_count\":%" PRIu64
                           ",\"frames_sha256\":\"%s\",\"sealed_usage_sha256\":\"%s\",\"logit_commit_sha256\":",
                 bu.prompt_tokens, bu.completion_tokens, bu.cached_tokens, fin_str,
                 bu.chunk_count, fr_hex, su_hex);
        if (bu.has_logit_commit) buf_add_json_str(&sse_out, lc_hex, 64u);
        else buf_adds(&sse_out, "null");
        buf_addf(&sse_out, ",\"issued_at_ms\":%" PRIu64 "},\"sig_alg\":%d,\"signature_b64\":",
                 bu.issued_at_ms, used_sig_alg);
        buf_add_json_str(&sse_out, sig_b64_dyn ? sig_b64_dyn : "", sig_b64_dyn ? strlen(sig_b64_dyn) : 0u);
        buf_adds(&sse_out, "}\n\n");
        free(sig_b64_dyn);

        if (send_sse_headers(fd) == 0 && sse_out.data && sse_out.len > 0) {
            (void)write_all(fd, sse_out.data, sse_out.len);
        }
        buf_free(&sse_out);
        return;
    }

    /* Legacy non-SSE JSON fallback (ONLY when oa3e_box_b64 sent without Accept: text/event-stream) */
    Buf chunk0_plain = {0};
    buf_adds(&chunk0_plain, "{\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    buf_add_json_str(&chunk0_plain, decoded_text.data ? decoded_text.data : "", decoded_text.len);
    buf_adds(&chunk0_plain, "},\"finish_reason\":\"");
    buf_adds(&chunk0_plain, fin_str);
    buf_adds(&chunk0_plain, "\"}]}");

    uint8_t frame0[24 + 4096 + 16];
    uint8_t frame_usage[24 + 4096 + 16];
    coax_rv_u8 c_p0 = { (const uint8_t *)chunk0_plain.data, (int64_t)chunk0_plain.len };
    coax_v_u8  c_f0 = { frame0, (int64_t)sizeof(frame0) };
    int64_t f0_len = oaci_seal_resp_chunk(c_kr, c_np, c_id, 0, 0, (int64_t)bucket, c_p0, c_f0);

    coax_rv_u8 c_pu = { (const uint8_t *)usage_plain.data, (int64_t)usage_plain.len };
    coax_v_u8  c_fu = { frame_usage, (int64_t)sizeof(frame_usage) };
    int64_t fu_len = oaci_seal_resp_chunk(c_kr, c_np, c_id, 1, 1, (int64_t)bucket, c_pu, c_fu);

    bu.chunk_count = 1;
    if (f0_len > 0) (void)oaci_sha256_raw(frame0, (size_t)f0_len, bu.frames_sha256.e);
    if (fu_len > 0) (void)oaci_sha256_raw(frame_usage, (size_t)fu_len, bu.sealed_usage_sha256.e);
    bu.has_logit_commit = 0;

    uint8_t sig64[64];
    memset(sig64, 0, sizeof(sig64));
    coax_rv_u8 c_sig_sk = { sv->oaci.sig_sk, 32 };
    coax_v_u8  c_sig_out = { sig64, 64 };
    int sig_ok = (f0_len > 0 && fu_len > 0 && oaci_sign_blind_usage(bu, c_sig_sk, c_sig_out)) ? 1 : 0;

    /* Wipe ALL plaintext arenas and ephemeral session keys before writing network response */
    if (pp.ids && pp.n_ids > 0) psionic_secure_zero(pp.ids, (size_t)pp.n_ids * sizeof(int32_t));
    prepared_prompt_free(&pp);
    if (gen_ids) { psionic_secure_zero(gen_ids, (size_t)(gen_cap > 0 ? gen_cap : 1) * sizeof(int32_t)); free(gen_ids); }
    if (decoded_text.data && decoded_text.len > 0) psionic_secure_zero(decoded_text.data, decoded_text.len);
    buf_free(&decoded_text);
    if (chunk0_plain.data && chunk0_plain.len > 0) psionic_secure_zero(chunk0_plain.data, chunk0_plain.len);
    buf_free(&chunk0_plain);
    if (usage_plain.data && usage_plain.len > 0) psionic_secure_zero(usage_plain.data, usage_plain.len);
    buf_free(&usage_plain);
    if (msgs_buf.data && msgs_buf.len > 0) psionic_secure_zero(msgs_buf.data, msgs_buf.len);
    buf_free(&msgs_buf);
    buf_free(&tools_buf);
    image_list_free(&imgs);
    psionic_secure_zero(plain_arena, plain_cap + 1u);
    free(plain_arena);
    psionic_secure_zero(&sess_keys, sizeof(sess_keys));
    free(aad_bytes);

    if (!sig_ok) {
        send_oaci_refusal(fd, 503, "posture_insufficient", "failed sealing OACI response");
        return;
    }

    char f0_b64[6000];
    char fu_b64[6000];
    char sig_b64[128];
    char aad_hex[65], mmr_hex[65], lora_hex[65], fr_hex[65], su_hex[65];
    psionic_b64_encode_buf(frame0, (size_t)f0_len, f0_b64, sizeof(f0_b64));
    psionic_b64_encode_buf(frame_usage, (size_t)fu_len, fu_b64, sizeof(fu_b64));
    psionic_b64_encode_buf(sig64, 64u, sig_b64, sizeof(sig_b64));
    psionic_hex_encode_bytes(bu.routing_aad_sha256.e, 32u, aad_hex);
    psionic_hex_encode_bytes(bu.model_merkle_root.e, 32u, mmr_hex);
    psionic_hex_encode_bytes(bu.lora_sha256.e, 32u, lora_hex);
    psionic_hex_encode_bytes(bu.frames_sha256.e, 32u, fr_hex);
    psionic_hex_encode_bytes(bu.sealed_usage_sha256.e, 32u, su_hex);
    coax_string at_s = oaci_tier_name(bu.at_level);

    Buf resp = {0};
    buf_adds(&resp, "{\"v\":\"openagents.oaci.v1\",\"request_id\":");
    buf_add_json_str(&resp, (const char *)bu.request_id.e, (size_t)bu.request_id_len);
    buf_addf(&resp, ",\"pad_bucket_bytes\":%d,\"frames_b64\":[", bucket);
    buf_add_json_str(&resp, f0_b64, strlen(f0_b64));
    buf_adds(&resp, "],\"encrypted_usage_b64\":");
    buf_add_json_str(&resp, fu_b64, strlen(fu_b64));
    buf_adds(&resp, ",\"blind_usage\":{\"request_id\":");
    buf_add_json_str(&resp, (const char *)bu.request_id.e, (size_t)bu.request_id_len);
    buf_adds(&resp, ",\"routing_aad_sha256\":");
    buf_add_json_str(&resp, aad_hex, 64u);
    buf_adds(&resp, ",\"at_level\":");
    buf_add_json_str(&resp, at_s.data, (size_t)at_s.count);
    buf_adds(&resp, ",\"model_merkle_root\":");
    buf_add_json_str(&resp, mmr_hex, 64u);
    buf_adds(&resp, ",\"lora_sha256\":");
    if (bu.has_lora) buf_add_json_str(&resp, lora_hex, 64u);
    else buf_adds(&resp, "null");
    buf_addf(&resp, ",\"prompt_tokens\":%" PRIu64 ",\"completion_tokens\":%" PRIu64
                    ",\"cached_tokens\":%" PRIu64 ",\"finish_reason\":\"%s\",\"chunk_count\":%" PRIu64
                    ",\"frames_sha256\":\"%s\",\"sealed_usage_sha256\":\"%s\",\"logit_commit_sha256\":null"
                    ",\"issued_at_ms\":%" PRIu64 "},\"blind_usage_sig_b64\":",
             bu.prompt_tokens, bu.completion_tokens, bu.cached_tokens,
             fin_str, bu.chunk_count, fr_hex, su_hex, bu.issued_at_ms);
    buf_add_json_str(&resp, sig_b64, strlen(sig_b64));
    buf_adds(&resp, "}");
    send_json_resp(fd, 200, "OK", resp.data, resp.len);
    buf_free(&resp);
}

PSIONIC_SEC_UNUSED static void handle_oaci_chat_completions(ServerState *sv, int fd, const char *body, size_t body_len) {
    handle_oaci_inference(sv, fd, NULL, 0u, body, body_len, 0);
}
#endif /* PSIONIC_HAS_OACI_COAX */

static int q4_decode_token_cb(const void *ctx, int32_t tok_id, char *out, int cap) {
    const Qwen4Tokenizer *tok = (const Qwen4Tokenizer *)ctx;
    if (!tok || !out || cap <= 0) return 0;
    const uint8_t *bytes = NULL;
    size_t n = 0;
    if (qwen4_tokenizer_token_bytes(tok, tok_id, &bytes, &n) != QWEN4_OK || !bytes) return 0;
    if ((int)n >= cap) n = (size_t)(cap - 1);
    if (n > 0) memcpy(out, bytes, n);
    out[n] = '\0';
    return (int)n;
}

static void handle_completions(ServerState *sv, int fd,
                               const char *hdr, size_t hdr_len,
                               const char *body, size_t body_len) {
    PsCompletionsReq creq;
    char perr[256] = {0};
    if (ps_parse_completions_req(body, body_len, &creq, perr, sizeof(perr)) != 0) {
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_4XX);
        send_error_json(fd, 400, "Bad Request", perr[0] ? perr : "invalid /v1/completions JSON");
        return;
    }
    {
        const char *bend = body + body_len;
        int m_new  = (int)js_get_num(body, bend, "max_new_tokens", -999999.0);
        int m_tok  = (int)js_get_num(body, bend, "max_tokens", -999999.0);
        int m_comp = (int)js_get_num(body, bend, "max_completion_tokens", -999999.0);
        int m_out  = (int)js_get_num(body, bend, "max_output_tokens", -999999.0);
        if ((m_new != -999999 && m_new < 0) || (m_tok != -999999 && m_tok < 0) ||
            (m_comp != -999999 && m_comp < 0) || (m_out != -999999 && m_out < 0)) {
            q4_metrics_inc_req(sv, Q4_REQ_STATUS_4XX);
            ps_completions_req_free(&creq);
            send_error_json(fd, 400, "Bad Request", "max_tokens must be >= 0");
            return;
        }
        if (m_new >= 0) creq.max_tokens = m_new;
        else if (m_comp >= 0) creq.max_tokens = m_comp;
        else if (m_out >= 0) creq.max_tokens = m_out;
        else if (m_tok == 0) creq.max_tokens = 0;
    }
    if (sv->next_stage_url[0] != '\0') creq.cache_prompt = 0;

    PsionicTenantCtx req_tc;
    (void)psionic_derive_tenant_from_http(sv->cache_master_key, hdr, hdr_len,
                                          creq.cache_salt ? creq.cache_salt : "", &req_tc);
    req_tc.salt_id = q4_mix_profile_salt(sv, req_tc.salt_id);

    q4_mutex_lock(&sv->mu);
    if (q4_sock_disconnected(fd)) {
        q4_atomic_add_i64(&sv->aborted_requests, 1);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_ABORTED);
        q4_mutex_unlock(&sv->mu);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        ps_completions_req_free(&creq);
        return;
    }
    q4_atomic_store_int(&sv->sv_mu_held, 1);
    q4_atomic_store_int(&sv->engine_busy, 1);
    apply_request_tenant_policy_locked(sv, &req_tc, wall_epoch_ms());
    /* Mirror batched-path EMA recovery so a low-accept prior turn never permanently disables DFlash2/MTP. */
    if (sv->ema_accept_mtp < 0.55) sv->ema_accept_mtp = 0.65;
    if (sv->ema_tau_dflash < 3.8)  sv->ema_tau_dflash = 4.2;

    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sv->sess);
    int max_ctx = qwen4_session_max_ctx(sv->sess);
    int vocab_sz = qwen4_session_vocab_size(sv->sess);

    int32_t *ids = NULL;
    size_t n_ids = 0;
    if (creq.has_prompt_ids) {
        if (creq.prompt_ids_len > 0) {
            ids = (int32_t *)malloc((size_t)creq.prompt_ids_len * sizeof(int32_t));
            if (!ids) {
                q4_atomic_store_int(&sv->engine_busy, 0);
                q4_atomic_store_int(&sv->sv_mu_held, 0);
                q4_mutex_unlock(&sv->mu);
                psionic_secure_zero(&req_tc, sizeof(req_tc));
                ps_completions_req_free(&creq);
                send_error_json(fd, 500, "Internal Server Error", "out of memory");
                return;
            }
            for (int i = 0; i < creq.prompt_ids_len; i++) {
                if (creq.prompt_ids[i] < 0 || creq.prompt_ids[i] >= vocab_sz) {
                    free(ids);
                    q4_metrics_inc_req(sv, Q4_REQ_STATUS_4XX);
                    q4_atomic_store_int(&sv->engine_busy, 0);
                    q4_atomic_store_int(&sv->sv_mu_held, 0);
                    q4_mutex_unlock(&sv->mu);
                    psionic_secure_zero(&req_tc, sizeof(req_tc));
                    ps_completions_req_free(&creq);
                    send_error_json(fd, 400, "Bad Request", "prompt token id out of range");
                    return;
                }
                ids[i] = creq.prompt_ids[i];
            }
            n_ids = (size_t)creq.prompt_ids_len;
        }
    } else if (creq.has_prompt_text && creq.prompt_text_len > 0) {
        /* Raw tokenization without any chat-template wrapping. */
        if (qwen4_tokenize_segment_alloc(tok, creq.prompt_text, creq.prompt_text_len, 1, &ids, &n_ids) != QWEN4_OK) {
            free(ids);
            q4_metrics_inc_req(sv, Q4_REQ_STATUS_4XX);
            q4_atomic_store_int(&sv->engine_busy, 0);
            q4_atomic_store_int(&sv->sv_mu_held, 0);
            q4_mutex_unlock(&sv->mu);
            psionic_secure_zero(&req_tc, sizeof(req_tc));
            ps_completions_req_free(&creq);
            send_error_json(fd, 400, "Bad Request", "failed to tokenize prompt");
            return;
        }
    }

    if (n_ids == 0) {
        ids = (int32_t *)malloc(sizeof(int32_t));
        if (!ids) {
            q4_atomic_store_int(&sv->engine_busy, 0);
            q4_atomic_store_int(&sv->sv_mu_held, 0);
            q4_mutex_unlock(&sv->mu);
            psionic_secure_zero(&req_tc, sizeof(req_tc));
            ps_completions_req_free(&creq);
            send_error_json(fd, 500, "Internal Server Error", "out of memory");
            return;
        }
        ids[0] = QWEN4_TOK_ENDOFTEXT;
        n_ids = 1;
    }

    int n_prompt = (int)n_ids;
    if (n_prompt + 2 >= max_ctx) {
        free(ids);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_4XX);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        ps_completions_req_free(&creq);
        send_error_json(fd, 400, "Bad Request", "prompt exceeds max_ctx");
        return;
    }

    int max_gen = creq.max_tokens;
    if (max_gen < 0) max_gen = 0;
    if (n_prompt + max_gen > max_ctx) max_gen = max_ctx - n_prompt;

    uint64_t seq = ++sv->req_seq;
    int64_t created = (int64_t)time(NULL);
    char req_id[64];
    snprintf(req_id, sizeof(req_id), "cmpl-%" PRIu64, seq);
    psionic_abort_tls_set_req_id(req_id);
    const char *model = (creq.model && creq.model[0]) ? creq.model : sv->model_id;

    double t_req0 = now_ms();
    q4_metrics_obs_isl(sv, n_prompt);

    if (creq.stream && send_sse_headers(fd) != 0) {
        free(ids);
        q4_atomic_add_i64(&sv->aborted_requests, 1);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_ABORTED);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        ps_completions_req_free(&creq);
        return;
    }

    int lp_cap = creq.has_logprobs ? ((creq.echo ? n_prompt : 0) + max_gen + 1) : 0;
    PsTokenLogprob *lps = (lp_cap > 0) ? (PsTokenLogprob *)calloc((size_t)lp_cap, sizeof(PsTokenLogprob)) : NULL;
    int n_lps = 0;

    PsJsonBuf full_text = {0};
    int cached = 0;
    int pf_rc = 0;
    int client_gone = 0;

    if (creq.echo && creq.has_logprobs) {
        qwen4_session_reset(sv->sess);
        char pbuf[PS_LOGPROB_TEXT_CAP];
        for (int i = 0; i < n_prompt; i++) {
            int plen = q4_decode_token_cb(tok, ids[i], pbuf, (int)sizeof(pbuf));
            int cur_off = (int)full_text.len;
            if (lps && n_lps < lp_cap) {
                if (i == 0) {
                    PsTokenLogprob *dst = &lps[n_lps++];
                    memset(dst, 0, sizeof(*dst));
                    dst->chosen_id = ids[i];
                    dst->has_logprob = 0;
                    dst->text_offset = cur_off;
                    snprintf(dst->chosen_text, sizeof(dst->chosen_text), "%s", pbuf);
                } else {
                    (void)ps_compute_token_logprobs(qwen4_logits(sv->sess), vocab_sz, ids[i],
                                                    creq.logprobs, cur_off,
                                                    q4_decode_token_cb, tok, &lps[n_lps]);
                    n_lps++;
                }
            }
            if (plen > 0) ps_jbuf_append(&full_text, pbuf, (size_t)plen);
            if (creq.stream && !client_gone) {
                PsJsonBuf ev = {0};
                const PsTokenLogprob *el = (lps && n_lps > 0) ? &lps[n_lps - 1] : NULL;
                ps_format_completions_sse_chunk(&ev, req_id, created, model, pbuf, (size_t)plen, el, NULL, NULL);
                if (send_sse_event(fd, NULL, ev.data ? ev.data : "{}") < 0) client_gone = 1;
                ps_jbuf_free(&ev);
            }
            if (q4_exec_step(sv, ids[i], 1, seq) != 0) { pf_rc = -1; break; }
            if (client_gone || g_stop) break;
        }
    } else {
        if (creq.cache_prompt) {
            cached = qwen4_prefix_restore(sv->sess, ids, n_prompt);
        }
        SsePrefillCtx comp_pf_ctx = { fd, 0, 0, n_prompt, cached, "" };
        if (cached < n_prompt) {
            if (cached == 0) qwen4_session_reset(sv->sess);
            qwen4_set_prefill_progress_cb(sv->sess, on_sse_prefill_progress, &comp_pf_ctx);
            pf_rc = q4_exec_prefill(sv, ids + cached, n_prompt - cached, 1, seq);
            qwen4_set_prefill_progress_cb(sv->sess, NULL, NULL);
        } else if (cached == n_prompt && !qwen4_logits(sv->sess)) {
            qwen4_session_reset(sv->sess);
            cached = 0;
            qwen4_set_prefill_progress_cb(sv->sess, on_sse_prefill_progress, &comp_pf_ctx);
            pf_rc = q4_exec_prefill(sv, ids, n_prompt, 1, seq);
            qwen4_set_prefill_progress_cb(sv->sess, NULL, NULL);
        } else {
            pf_rc = qwen4_session_drain_load_fence(sv->sess);
        }
        if (comp_pf_ctx.aborted) pf_rc = QWEN4_PREFILL_ABORTED;
        if (pf_rc == 0 && creq.cache_prompt) {
            qwen4_prefix_save(sv->sess, ids, n_prompt);
        }
        if (pf_rc == 0 && creq.echo) {
            if (creq.has_prompt_text && creq.prompt_text) {
                ps_jbuf_append(&full_text, creq.prompt_text, creq.prompt_text_len);
            } else {
                char *dec_str = NULL;
                size_t dec_len = 0;
                if (qwen4_tokenizer_decode_alloc(tok, ids, (size_t)n_prompt, 0, &dec_str, &dec_len) == QWEN4_OK && dec_str) {
                    ps_jbuf_append(&full_text, dec_str, dec_len);
                    free(dec_str);
                }
            }
            if (creq.stream && full_text.len > 0) {
                PsJsonBuf ev = {0};
                ps_format_completions_sse_chunk(&ev, req_id, created, model, full_text.data, full_text.len, NULL, NULL, NULL);
                if (send_sse_event(fd, NULL, ev.data ? ev.data : "{}") < 0) client_gone = 1;
                ps_jbuf_free(&ev);
            }
        }
    }

    if (pf_rc == QWEN4_PREFILL_ABORTED) {
        q4_reset_slot_session(sv, sv->sess);
        q4_atomic_add_i64(&sv->aborted_requests, 1);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_ABORTED);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        free(lps);
        ps_jbuf_free(&full_text);
        free(ids);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        ps_completions_req_free(&creq);
        return;
    }

    if (pf_rc != 0) {
        const char *se = qwen4_session_error(sv->sess);
        char msg[384];
        snprintf(msg, sizeof(msg), "%s", (se && se[0]) ? se : "prefill failed");
        q4_recover_slot_after_gpu_error_locked(sv, sv->sess);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        if (creq.stream) {
            q4_emit_sse_failed(fd, 0, req_id, msg);
        } else {
            send_error_json(fd, 500, "Internal Server Error", msg);
        }
        free(lps);
        ps_jbuf_free(&full_text);
        free(ids);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        ps_completions_req_free(&creq);
        return;
    }

    int32_t *gen_toks = (max_gen > 0) ? (int32_t *)malloc((size_t)max_gen * sizeof(int32_t)) : NULL;
    int n_gen = 0;
    int comp_step_err = 0;
    const char *finish_reason = "length";
    uint64_t rng = creq.has_seed ? splitmix64_seed(creq.seed) : sv->rng_state;
    Qwen4Utf8Decoder u8;
    qwen4_utf8_decoder_init(&u8);
    size_t gen_start_off = full_text.len;
    size_t streamed_end = full_text.len;

    const char *stop_ptrs[PS_COMP_MAX_STOPS];
    for (int s = 0; s < creq.n_stops; s++) stop_ptrs[s] = creq.stops[s];

    for (int g = 0; g < max_gen && !g_stop && !client_gone; g++) {
        if (q4_sock_disconnected(fd)) { client_gone = 1; break; }
        Qwen4SampleParams sp;
        memset(&sp, 0, sizeof(sp));
        sp.temperature       = creq.temperature;
        sp.top_p             = creq.top_p;
        sp.top_k             = creq.top_k;
        sp.presence_penalty  = creq.presence_penalty;
        sp.frequency_penalty = creq.frequency_penalty;
        sp.recent_tokens     = gen_toks;
        sp.n_recent_tokens   = n_gen;

        int32_t next_tok = qwen4_sample(sv->sess, &sp, &rng);
        if (next_tok < 0 || next_tok >= vocab_sz) { finish_reason = "stop"; break; }
        /* Raw EOS only (no chat template wrapping). */
        if (next_tok == QWEN4_TOK_ENDOFTEXT || next_tok == tok->eos_id) {
            finish_reason = "stop";
            break;
        }

        int tok_off = (int)full_text.len;
        PsTokenLogprob step_lp;
        const PsTokenLogprob *step_lp_ptr = NULL;
        if (creq.has_logprobs) {
            if (ps_compute_token_logprobs(qwen4_logits(sv->sess), vocab_sz, next_tok,
                                          creq.logprobs, tok_off,
                                          q4_decode_token_cb, tok, &step_lp) == 0) {
                if (lps && n_lps < lp_cap) lps[n_lps++] = step_lp;
                step_lp_ptr = &step_lp;
            }
        }

        char piece[256];
        size_t plen = 0;
        (void)qwen4_tokenizer_decode_step(tok, &u8, next_tok, 0, piece, sizeof(piece), &plen);
        if (gen_toks) gen_toks[n_gen] = next_tok;
        n_gen++;
        if (plen > 0) ps_jbuf_append(&full_text, piece, plen);

        if (creq.n_stops > 0 && full_text.len > gen_start_off) {
            size_t match_rel = 0;
            if (ps_find_stop_sequence(full_text.data + gen_start_off, full_text.len - gen_start_off,
                                      stop_ptrs, creq.stop_lens, creq.n_stops, &match_rel)) {
                size_t cut_abs = gen_start_off + match_rel;
                if (creq.stream && cut_abs > streamed_end) {
                    PsJsonBuf ev = {0};
                    ps_format_completions_sse_chunk(&ev, req_id, created, model,
                                                    full_text.data + streamed_end, cut_abs - streamed_end,
                                                    step_lp_ptr, NULL, NULL);
                    if (send_sse_event(fd, NULL, ev.data ? ev.data : "{}") < 0) client_gone = 1;
                    ps_jbuf_free(&ev);
                    streamed_end = cut_abs;
                }
                full_text.len = cut_abs;
                if (full_text.data) full_text.data[full_text.len] = '\0';
                finish_reason = "stop";
                break;
            }
        }

        if (creq.stream) {
            size_t hold = (creq.n_stops > 0 && full_text.len > gen_start_off)
                ? ps_max_stop_prefix_holdback(full_text.data + gen_start_off, full_text.len - gen_start_off,
                                              stop_ptrs, creq.stop_lens, creq.n_stops)
                : 0u;
            size_t safe_end = (full_text.len > hold) ? (full_text.len - hold) : 0u;
            if (safe_end < streamed_end) safe_end = streamed_end;
            if (safe_end > streamed_end) {
                PsJsonBuf ev = {0};
                ps_format_completions_sse_chunk(&ev, req_id, created, model,
                                                full_text.data + streamed_end, safe_end - streamed_end,
                                                step_lp_ptr, NULL, NULL);
                if (send_sse_event(fd, NULL, ev.data ? ev.data : "{}") < 0) client_gone = 1;
                ps_jbuf_free(&ev);
                streamed_end = safe_end;
            }
        }

        if (g + 1 < max_gen) {
            if (q4_exec_step(sv, next_tok, 1, seq) != 0) { comp_step_err = 1; break; }
        }
    }

    if (comp_step_err) {
        const char *se = qwen4_session_error(sv->sess);
        char msg[384];
        snprintf(msg, sizeof(msg), "%s", (se && se[0]) ? se : "completion step failed");
        q4_recover_slot_after_gpu_error_locked(sv, sv->sess);
        q4_refresh_pool_snaps_locked(sv);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_5XX);
        q4_metrics_obs_osl(sv, n_gen);
        q4_metrics_obs_e2e_ms(sv, now_ms() - t_req0);
        q4_atomic_store_int(&sv->engine_busy, 0);
        q4_atomic_store_int(&sv->sv_mu_held, 0);
        q4_mutex_unlock(&sv->mu);
        if (!client_gone) {
            if (creq.stream) {
                q4_emit_sse_failed(fd, 0, req_id, msg);
            } else {
                send_error_json(fd, 500, "Internal Server Error", msg);
            }
        }
        free(gen_toks);
        free(lps);
        ps_jbuf_free(&full_text);
        free(ids);
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        ps_completions_req_free(&creq);
        return;
    }

    {
        char tail_u8[16];
        size_t tlen = 0;
        if (qwen4_tokenizer_decode_flush(&u8, tail_u8, sizeof(tail_u8), &tlen) == QWEN4_OK && tlen > 0) {
            ps_jbuf_append(&full_text, tail_u8, tlen);
        }
    }

    if (!creq.has_seed) sv->rng_state = rng;
    if (!creq.cache_prompt && (sv->zdr_mode || qwen4_session_active_cartridge_id(sv->sess) != NULL)) {
        q4_reset_slot_session(sv, sv->sess);
    }
    q4_refresh_pool_snaps_locked(sv);
    q4_metrics_obs_osl(sv, n_gen);
    q4_metrics_obs_e2e_ms(sv, now_ms() - t_req0);
    if (client_gone) {
        q4_atomic_add_i64(&sv->aborted_requests, 1);
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_ABORTED);
    } else {
        q4_metrics_inc_req(sv, Q4_REQ_STATUS_2XX);
    }
    q4_atomic_store_int(&sv->engine_busy, 0);
    q4_atomic_store_int(&sv->sv_mu_held, 0);
    q4_mutex_unlock(&sv->mu);

    PsCompUsage usage;
    usage.prompt_tokens = n_prompt;
    usage.completion_tokens = n_gen;
    usage.cached_tokens = cached;

    if (!client_gone) {
        if (creq.stream) {
            if (full_text.len > streamed_end) {
                PsJsonBuf ev = {0};
                ps_format_completions_sse_chunk(&ev, req_id, created, model,
                                                full_text.data + streamed_end, full_text.len - streamed_end,
                                                NULL, NULL, NULL);
                if (send_sse_event(fd, NULL, ev.data ? ev.data : "{}") < 0) client_gone = 1;
                ps_jbuf_free(&ev);
            }
            if (!client_gone) {
                PsJsonBuf fin = {0};
                ps_format_completions_sse_chunk(&fin, req_id, created, model, "", 0u, NULL, finish_reason, &usage);
                (void)send_sse_event(fd, NULL, fin.data ? fin.data : "{}");
                ps_jbuf_free(&fin);
                (void)send_sse_event(fd, NULL, "[DONE]");
            }
        } else {
            PsJsonBuf out = {0};
            ps_format_completions_json(&out, req_id, created, model,
                                       full_text.data ? full_text.data : "", full_text.len,
                                       (creq.has_logprobs && lps && n_lps > 0) ? lps : NULL,
                                       (creq.has_logprobs && lps) ? n_lps : 0,
                                       finish_reason, &usage);
            send_json_resp(fd, 200, "OK", out.data ? out.data : "{}", out.len);
            ps_jbuf_free(&out);
        }
    }

    free(gen_toks);
    free(lps);
    ps_jbuf_free(&full_text);
    free(ids);
    psionic_secure_zero(&req_tc, sizeof(req_tc));
    ps_completions_req_free(&creq);
}


/* ---- HTTP/1.1 Threaded Client Dispatch & Server Lifecycle ---- */

static void handle_client(ServerState *sv, int fd) {
    g_tls_cors_origin[0] = '\0';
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

    int guard_rc = psionic_check_raw_http_guard(
        req.data, hdr_end,
        sv->bind_host[0] ? sv->bind_host : "127.0.0.1",
        sv->allow_host, sv->allow_origin,
        g_tls_cors_origin, sizeof(g_tls_cors_origin));
    if (guard_rc < 0) {
        g_tls_cors_origin[0] = '\0';
        send_error_json(fd, 403, "Forbidden",
                        (guard_rc == -1) ? "forbidden Host header" : "forbidden Origin header");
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
    const char *query_str = "";
    if (qmark) {
        *qmark = '\0';
        query_str = qmark + 1;
    }

    if (strcmp(method, "OPTIONS") == 0) {
        send_json_resp(fd, 200, "OK", "{}", 2);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        handle_health(sv, fd);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health_generate") == 0) {
        handle_health_generate(sv, fd, query_str);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
        handle_metrics(sv, fd, req.data, hdr_end);
    } else if (strcmp(method, "GET") == 0 &&
               (strcmp(path, "/props") == 0 ||
                strcmp(path, "/server_info") == 0 ||
                strcmp(path, "/get_server_info") == 0)) {
        handle_props(sv, fd);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        handle_models(sv, fd);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/abort") == 0) {
        handle_abort(sv, fd, req.data + hdr_end, clen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/lora") == 0) {
        handle_lora(sv, fd, req.data + hdr_end, clen);
    } else if ((strcmp(method, "POST") == 0 || strcmp(method, "GET") == 0) &&
               (strcmp(path, "/v1/qwen4/cartridge/mount") == 0 ||
                strcmp(path, "/v1/qwen4/cartridge/status") == 0 ||
                strcmp(path, "/v1/cartridge") == 0)) {
        handle_cartridge(sv, fd, method, req.data + hdr_end, clen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/qualify") == 0) {
        handle_qualify(sv, fd, req.data + hdr_end, clen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/completions") == 0) {
        char crid[PSIONIC_ABORT_REQ_ID_MAX];
        psionic_extract_client_req_id(req.data, hdr_end, req.data + hdr_end, clen, crid, sizeof(crid));
        int atok = psionic_abort_reg_enter(&sv->abort_reg, NULL, crid, NULL);
        handle_completions(sv, fd, req.data, hdr_end, req.data + hdr_end, clen);
        psionic_abort_reg_leave(&sv->abort_reg, atok);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
        char crid[PSIONIC_ABORT_REQ_ID_MAX];
        psionic_extract_client_req_id(req.data, hdr_end, req.data + hdr_end, clen, crid, sizeof(crid));
        int atok = psionic_abort_reg_enter(&sv->abort_reg, NULL, crid, NULL);
        handle_inference(sv, fd, req.data, hdr_end, req.data + hdr_end, clen, 0);
        psionic_abort_reg_leave(&sv->abort_reg, atok);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/responses") == 0 || strcmp(path, "/responses") == 0)) {
        char crid[PSIONIC_ABORT_REQ_ID_MAX];
        psionic_extract_client_req_id(req.data, hdr_end, req.data + hdr_end, clen, crid, sizeof(crid));
        int atok = psionic_abort_reg_enter(&sv->abort_reg, NULL, crid, NULL);
        handle_inference(sv, fd, req.data, hdr_end, req.data + hdr_end, clen, 1);
        psionic_abort_reg_leave(&sv->abort_reg, atok);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/responses/compact") == 0 || strcmp(path, "/responses/compact") == 0)) {
        handle_responses_compact(sv, fd, req.data, hdr_end, req.data + hdr_end, clen);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/internal/hsm1/forward") == 0) {
        handle_hsm1_forward(sv, fd, req.data, hdr_end, (const uint8_t *)(req.data + hdr_end), clen);
#ifdef PSIONIC_HAS_OACI_COAX
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/oaci/keys") == 0) {
        handle_oaci_keys(sv, fd);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/oaci/chat/completions") == 0) {
        char crid[PSIONIC_ABORT_REQ_ID_MAX];
        psionic_extract_client_req_id(req.data, hdr_end, NULL, 0, crid, sizeof(crid));
        int atok = psionic_abort_reg_enter(&sv->abort_reg, NULL, crid, NULL);
        handle_oaci_inference(sv, fd, req.data, hdr_end, req.data + hdr_end, clen, 0);
        psionic_abort_reg_leave(&sv->abort_reg, atok);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/oaci/completions") == 0) {
        char crid[PSIONIC_ABORT_REQ_ID_MAX];
        psionic_extract_client_req_id(req.data, hdr_end, NULL, 0, crid, sizeof(crid));
        int atok = psionic_abort_reg_enter(&sv->abort_reg, NULL, crid, NULL);
        handle_oaci_inference(sv, fd, req.data, hdr_end, req.data + hdr_end, clen, 1);
        psionic_abort_reg_leave(&sv->abort_reg, atok);
#endif
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/prefix-prewarm") == 0 || strcmp(path, "/v1/prefix/prewarm") == 0)) {
        char crid[PSIONIC_ABORT_REQ_ID_MAX];
        psionic_extract_client_req_id(req.data, hdr_end, req.data + hdr_end, clen, crid, sizeof(crid));
        int atok = psionic_abort_reg_enter(&sv->abort_reg, NULL, crid, NULL);
        handle_prefix_prewarm(sv, fd, req.data, hdr_end, req.data + hdr_end, clen);
        psionic_abort_reg_leave(&sv->abort_reg, atok);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/corpus/add") == 0 || strcmp(path, "/add_external_corpus") == 0)) {
        handle_corpus_add(sv, fd, req.data + hdr_end, clen);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/corpus/remove") == 0 || strcmp(path, "/remove_external_corpus") == 0)) {
        handle_corpus_remove(sv, fd, req.data + hdr_end, clen);
    } else if (strcmp(method, "GET") == 0 &&
               (strcmp(path, "/v1/corpus/list") == 0 || strcmp(path, "/list_external_corpora") == 0)) {
        handle_corpus_list(sv, fd);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/cache/flush") == 0 || strcmp(path, "/flush_cache") == 0)) {
        handle_cache_flush(sv, fd);
    } else if ((strcmp(method, "POST") == 0 || strcmp(method, "GET") == 0) &&
               strcmp(path, "/v1/workspace-context") == 0) {
        handle_workspace_context(sv, fd, method, req.data + hdr_end, clen);
    } else {
        send_error_json(fd, 404, "Not Found", "unknown route");
    }

    buf_free(&req);
}

typedef struct {
    ServerState *sv;
    int          cfd;
} ClientTask;

#ifdef _WIN32
static DWORD WINAPI client_worker_entry(LPVOID arg) {
    ClientTask *t = (ClientTask *)arg;
    handle_client(t->sv, t->cfd);
    q4_sock_close(t->cfd);
    q4_atomic_add_int(&t->sv->active_clients, -1);
    free(t);
    return 0;
}
#else
static void *client_worker_entry(void *arg) {
    ClientTask *t = (ClientTask *)arg;
    handle_client(t->sv, t->cfd);
    q4_sock_close(t->cfd);
    q4_atomic_add_int(&t->sv->active_clients, -1);
    free(t);
    return NULL;
}
#endif

static void dispatch_client_conn(ServerState *sv, int cfd) {
    if (q4_atomic_load_int(&sv->active_clients) >= Q4_MAX_CLIENT_THREADS) {
        g_tls_cors_origin[0] = '\0';
        send_busy_503(cfd);
        q4_sock_close(cfd);
        return;
    }
    ClientTask *t = (ClientTask *)malloc(sizeof(ClientTask));
    if (!t) {
        q4_sock_close(cfd);
        return;
    }
    t->sv = sv;
    t->cfd = cfd;
    q4_atomic_add_int(&sv->active_clients, 1);

#ifdef _WIN32
    HANDLE th = CreateThread(NULL, 0, client_worker_entry, t, 0, NULL);
    if (!th) {
        q4_atomic_add_int(&sv->active_clients, -1);
        handle_client(sv, cfd);
        q4_sock_close(cfd);
        free(t);
        return;
    }
    CloseHandle(th);
#else
    pthread_t th;
    int rc = q4_pthread_create_bounded(&th, 1, Q4_SERVE_WORKER_STACK_BYTES, client_worker_entry, t);
    if (rc != 0) {
        q4_atomic_add_int(&sv->active_clients, -1);
        handle_client(sv, cfd);
        q4_sock_close(cfd);
        free(t);
    }
#endif
}

static int q4_server_init_state(ServerState *sv, Qwen4Session *sess,
                                const char *model_path, const char *model_id,
                                int draft_k, int reject_when_busy,
                                const char *capture_dir, char *err, size_t err_cap) {
    memset(sv, 0, sizeof(*sv));
    q4_mutex_init(&sv->mu);
    q4_mutex_init(&sv->capture_mu);
    q4_mutex_init(&sv->vis_cache_mu);
    q4_mutex_init(&sv->corpus_mu);
    psionic_abort_reg_init(&sv->abort_reg);
    sv->prefill_profile = qwen4_session_get_prefill_profile(sess);
#ifdef QWEN4_HAS_COAX_BUNDLE
    {
        coax_v_t_Q4K2dCell kv = { sv->k2d_cells, 16 };
        (void)q4_k2d_init_grid(kv, 11.0);
    }
#endif
    q4_resp_store_init(&sv->resp_store, 0, Q4_RESP_STORE_DEFAULT_MIB);
#ifdef _WIN32
    InitializeConditionVariable(&sv->corpus_cv);
#else
    pthread_cond_init(&sv->corpus_cv, NULL);
#endif
    sv->ext_corpus_ready  = 1;
    sv->corpus_max_tokens = Q4_DEFAULT_CORPUS_MAX_TOKS;
    sv->sess = sess;
    sv->model_id = model_id;
    sv->backend_name = qwen4_backend_name(sess);
    sv->mtp_ready = qwen4_session_mtp_ready(sess);
    sv->dflash_ready = qwen4_session_dflash_ready(sess);
    sv->drafter_mode = 0;
    sv->calib_base_ms = 11.0;
    sv->calib_gamma_ms = 0.70;
    sv->ema_accept_mtp = 0.75;
    sv->ema_mtp_hits = 7.5;
    sv->ema_mtp_trials = 10.0;
    sv->ema_tau_dflash = 4.5;
    sv->ng_cap = Q4_NG_AUTH_CAP;
    sv->ng_keys = (uint64_t *)calloc((size_t)(3 * sv->ng_cap), sizeof(uint64_t));
    sv->ng_refs = (uint32_t *)calloc((size_t)(3 * sv->ng_cap), sizeof(uint32_t));
    q4_cd_init_vocab_cache(sv);
    sv->vision_ready = qwen4_session_vision_ready(sess);
    sv->vision_cache_mb = 512;
    sv->vision_cache_max_bytes = vc_budget_bytes_from_mb(512);
    if (sv->vision_ready && qwen4_session_vision(sess)) {
        sv->vision_worker  = qwen4_vision_worker_create(qwen4_session_vision(sess));
        sv->vlm_tile_cache = qwen4_vlm_tile_cache_create(128ULL << 20); /* 128 MiB bounded tile cache */
    }
    sv->max_ctx = qwen4_session_max_ctx(sess);
    sv->max_slots = 1;
    const char *env_pf_min = getenv("PSIONIC_PREFILL_CHUNK_MIN");
    const char *env_itl_ms = getenv("PSIONIC_ITL_TARGET_MS");
    const char *env_burst  = getenv("PSIONIC_MAX_DECODE_BURST");
    const char *env_mtok   = getenv("PSIONIC_METRICS_TOKEN");
    sv->prefill_chunk_min = (env_pf_min && env_pf_min[0]) ? atoi(env_pf_min) : 128;
    sv->itl_target_ms     = (env_itl_ms && env_itl_ms[0]) ? atoi(env_itl_ms) : 35;
    sv->max_decode_burst  = (env_burst && env_burst[0])   ? atoi(env_burst)  : 100;
    if (env_mtok && env_mtok[0]) {
        snprintf(sv->metrics_token, sizeof(sv->metrics_token), "%s", env_mtok);
    }
    q4_atomic_store_int(&sv->last_prefill_chunk_toks, 1024);
    q4_refresh_pool_snaps_locked(sv);
    sv->prefix_slots = qwen4_prefix_slot_count(sess);
    const Qwen4EngineBudget *bg = qwen4_session_budget(sess);
    sv->ple_mmap_mb = bg ? bg->ple_mmap_mb : 0;
    q4_atomic_store_i64(&sv->allocated_mb, qwen4_allocated_bytes(sess) / (1024LL * 1024LL));
    sv->default_draft_k = draft_k;
    sv->reject_when_busy = reject_when_busy;
    sv->capture_fd = -1;
    sv->rng_state = 0x9e3779b97f4a7c15ULL ^ (uint64_t)time(NULL);
    compute_model_sha256(sess, model_path, model_id, sv->model_sha256);
    memcpy(sv->weights_sha256, sv->model_sha256, sizeof(sv->weights_sha256));
    snprintf(sv->bind_host, sizeof(sv->bind_host), "127.0.0.1");
    sv->host_request_tier = PSIONIC_REQ_TIER_LOCAL;
    sv->local_kv_reserve_percent = 0;
    sv->scoped_tier_isolation = 0;
    snprintf(sv->membership_scope_id, sizeof(sv->membership_scope_id), "default");
    (void)psionic_load_or_gen_master_key(NULL, sv->cache_master_key, NULL, 0);
    snprintf(sv->thinking_control, sizeof(sv->thinking_control), "reasoning_effort");
    sv->supports_tools = 1;
    sv->hybrid_ckpt_level = 2;
    snprintf(sv->model_defaults_json, sizeof(sv->model_defaults_json),
             "{\"enabled\":false,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}");
    sv->l3_load_fence = psionic_layer_done_create(40, 1);
    qwen4_session_set_load_fence(sess, sv->l3_load_fence);
    qwen4_session_set_hybrid_ckpt_level(sess, sv->hybrid_ckpt_level);
    sv->health_probe_sess = NULL;
    {
        char perr[128] = {0};
        if (qwen4_session_open_slot(sess, 64, &sv->health_probe_sess, perr, sizeof(perr)) != 0) {
            sv->health_probe_sess = NULL;
        }
    }
    sv->exec_vm_fuel_max = PS_EXEC_DEFAULT_FUEL_MAX;
    sv->exec_vm_max_calls = PS_EXEC_MAX_CALLS_PER_TURN;
    (void)qwen4_ws_drafter_init(&sv->ws_drafter);
    qwen4_session_set_ws_drafter(sess, &sv->ws_drafter);

    if (capture_dir && capture_dir[0]) {
        if (q4_mkdir_p(capture_dir) != 0) {
            snprintf(err, err_cap, "failed to create --capture-jsonl directory '%s'", capture_dir);
            if (sv->health_probe_sess) { qwen4_session_close(sv->health_probe_sess); sv->health_probe_sess = NULL; }
            qwen4_session_set_load_fence(sess, NULL);
            if (sv->l3_load_fence) { psionic_layer_done_destroy(sv->l3_load_fence); sv->l3_load_fence = NULL; }
            qwen4_vision_worker_destroy(sv->vision_worker);
            sv->vision_worker = NULL;
            qwen4_ws_drafter_free(&sv->ws_drafter);
            q4_resp_store_destroy(&sv->resp_store);
            q4_mutex_destroy(&sv->vis_cache_mu);
            q4_mutex_destroy(&sv->capture_mu);
            q4_mutex_destroy(&sv->mu);
            return -1;
        }
        char trace_path[1200];
        snprintf(trace_path, sizeof(trace_path), "%s/traces.jsonl", capture_dir);
#ifdef _WIN32
        sv->capture_fd = _open(trace_path, _O_WRONLY | _O_CREAT | _O_APPEND | _O_BINARY, 0644);
#else
        sv->capture_fd = open(trace_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
#endif
        if (sv->capture_fd < 0) {
            snprintf(err, err_cap, "failed to open trace file '%s'", trace_path);
            if (sv->health_probe_sess) { qwen4_session_close(sv->health_probe_sess); sv->health_probe_sess = NULL; }
            qwen4_session_set_load_fence(sess, NULL);
            if (sv->l3_load_fence) { psionic_layer_done_destroy(sv->l3_load_fence); sv->l3_load_fence = NULL; }
            qwen4_vision_worker_destroy(sv->vision_worker);
            sv->vision_worker = NULL;
            qwen4_ws_drafter_free(&sv->ws_drafter);
            q4_resp_store_destroy(&sv->resp_store);
            q4_mutex_destroy(&sv->vis_cache_mu);
            q4_mutex_destroy(&sv->capture_mu);
            q4_mutex_destroy(&sv->mu);
            return -1;
        }
    }
    (void)ps_exec_pool_create(2, &sv->exec_pool);
    return 0;
}

PSIONIC_SEC_UNUSED static int q4_server_configure_security(ServerState *sv,
                                        const char *bind_host,
                                        const char *allow_host,
                                        const char *allow_origin,
                                        int zdr_mode,
                                        int cache_ttl_sec,
                                        int encrypt_disk_cache,
                                        const char *master_key_file,
                                        char *err, size_t err_cap) {
    if (!sv) return -1;
    snprintf(sv->bind_host, sizeof(sv->bind_host), "%s", (bind_host && bind_host[0]) ? bind_host : "127.0.0.1");
    snprintf(sv->allow_host, sizeof(sv->allow_host), "%s", allow_host ? allow_host : "");
    snprintf(sv->allow_origin, sizeof(sv->allow_origin), "%s", allow_origin ? allow_origin : "");
    sv->zdr_mode = zdr_mode ? 1 : 0;
    if (cache_ttl_sec > 0) {
        sv->cache_ttl_sec = cache_ttl_sec;
    } else if (sv->zdr_mode) {
        sv->cache_ttl_sec = PSIONIC_DEFAULT_ZDR_TTL_S;
    } else {
        sv->cache_ttl_sec = 0;
    }
    sv->encrypt_disk_cache = (encrypt_disk_cache || (master_key_file && master_key_file[0])) ? 1 : 0;

    if (sv->zdr_mode) {
        if (sv->capture_fd >= 0) {
#ifdef _WIN32
            _close(sv->capture_fd);
#else
            close(sv->capture_fd);
#endif
            sv->capture_fd = -1;
            if (err && err_cap > 0) snprintf(err, err_cap, "--capture-jsonl is forbidden when --zdr is enabled");
            return -1;
        }
        sv->prefix_cache_dir[0] = '\0';
        sv->prefix_snapshot_save = NULL;
        sv->prefix_snapshot_load = NULL;
    }

    if (master_key_file && master_key_file[0]) {
        if (psionic_load_or_gen_master_key(master_key_file, sv->cache_master_key, err, err_cap) != 0) {
            return -1;
        }
    }
    int64_t ttl_ms = (sv->cache_ttl_sec > 0) ? ((int64_t)sv->cache_ttl_sec * 1000LL) : 0LL;
    qwen4_session_set_cache_policy(sv->sess, 0, wall_epoch_ms(), ttl_ms, sv->zdr_mode);
    (void)q4_resp_store_configure(&sv->resp_store, sv->zdr_mode, sv->zdr_mode ? 0 : sv->resp_store.store_mib);
    return 0;
}

PSIONIC_SEC_UNUSED static void q4_server_configure_tiers(ServerState *sv,
                                                         int host_request_tier,
                                                         int local_kv_reserve_percent,
                                                         const char *membership_scope_id) {
    if (!sv) return;
    if (host_request_tier < PSIONIC_REQ_TIER_MESH) host_request_tier = PSIONIC_REQ_TIER_MESH;
    if (host_request_tier > PSIONIC_REQ_TIER_LOCAL) host_request_tier = PSIONIC_REQ_TIER_LOCAL;
    if (local_kv_reserve_percent < 0) local_kv_reserve_percent = 0;
    if (local_kv_reserve_percent > 90) local_kv_reserve_percent = 90;
    sv->host_request_tier = host_request_tier;
    sv->local_kv_reserve_percent = local_kv_reserve_percent;
    sv->scoped_tier_isolation = 1;
    snprintf(sv->membership_scope_id, sizeof(sv->membership_scope_id), "%s",
             (membership_scope_id && membership_scope_id[0]) ? membership_scope_id : "default");
    qwen4_session_set_request_tier(sv->sess, sv->host_request_tier, sv->local_kv_reserve_percent);
}

#ifdef PSIONIC_HAS_OACI_COAX
PSIONIC_SEC_UNUSED static int q4_server_enable_oaci_ex(ServerState *sv,
                                                       int local_at_level,
                                                       uint16_t default_suite_id,
                                                       const uint8_t model_merkle_root[32],
                                                       const uint8_t *lora_sha256_opt,
                                                       const uint8_t *release_event_id_opt,
                                                       const char *attestation_evidence_json_opt) {
    if (!sv || !model_merkle_root) return -1;
    sv->confidential_mode = 1;
    return psionic_oaci_init_ex(&sv->oaci, local_at_level, default_suite_id,
                                model_merkle_root, lora_sha256_opt, release_event_id_opt,
                                attestation_evidence_json_opt,
                                4096, sv->max_ctx > 0 ? sv->max_ctx : 32768);
}

PSIONIC_SEC_UNUSED static int q4_server_enable_oaci(ServerState *sv,
                                                    int local_at_level,
                                                    const uint8_t model_merkle_root[32],
                                                    const uint8_t *lora_sha256_opt) {
    if (!sv || !model_merkle_root) return -1;
    sv->confidential_mode = 1;
    return psionic_oaci_init(&sv->oaci, local_at_level, model_merkle_root, lora_sha256_opt,
                             4096, sv->max_ctx > 0 ? sv->max_ctx : 32768);
}
#endif

#ifdef QWEN4_HAS_BATCH_SCHEDULER
PSIONIC_SEC_UNUSED static int q4_server_enable_batch_slots(ServerState *sv, int requested_slots,
                                                           char *err, size_t err_cap) {
    if (!sv) return -1;
    if (requested_slots <= 1) {
        sv->max_slots = 1;
        return 0;
    }
    if (requested_slots > PS_BATCH_MAX_SLOTS) requested_slots = PS_BATCH_MAX_SLOTS;
    int opened = 0;
    for (int i = 0; i < requested_slots; i++) {
        char serr[256] = {0};
        if (qwen4_session_open_slot(sv->sess, sv->max_ctx, &sv->slot_sessions[i], serr, sizeof(serr)) != 0) {
            if (opened == 0 && err && err_cap > 0) {
                snprintf(err, err_cap, "failed to open batch slot 0: %s", serr[0] ? serr : "alloc failed");
            }
            break;
        }
        sv->slot_req_ids[i] = 0;
        sv->slot_exec_ctx[i] = (PsExecSlotCtx *)calloc(1, sizeof(PsExecSlotCtx));
        if (sv->slot_exec_ctx[i]) {
            PsExecPolicy dp = ps_exec_default_policy(false, sv->exec_modules_dir);
            ps_exec_slot_init(sv->slot_exec_ctx[i], i, 0, &dp);
        }
        sv->slot_exec_emitted[i] = 0;
        opened++;
    }
    if (opened < 2) {
        for (int i = 0; i < opened; i++) {
            free(sv->slot_exec_ctx[i]);
            sv->slot_exec_ctx[i] = NULL;
            qwen4_session_close(sv->slot_sessions[i]);
            sv->slot_sessions[i] = NULL;
        }
        sv->max_slots = 1;
        return 0;
    }

    PsBatchConfig bcfg;
    memset(&bcfg, 0, sizeof(bcfg));
    bcfg.max_slots = opened;
    bcfg.max_step_tokens = 1024;
    if (opened * 32 > bcfg.max_step_tokens) bcfg.max_step_tokens = opened * 32;
    Qwen4HwProbe b_hw;
    memset(&b_hw, 0, sizeof(b_hw));
    (void)qwen4_probe_hw(&b_hw);
    bcfg.high_vram_idle = (b_hw.gpu_vram_free_mb >= 24576 || b_hw.gpu_vram_total_mb >= 48000);
    if (bcfg.high_vram_idle && bcfg.max_step_tokens < 8192) bcfg.max_step_tokens = 8192;
    bcfg.prefill_chunk = bcfg.high_vram_idle ? 4096 : 1024;
    bcfg.prefill_chunk_min = (sv->prefill_chunk_min > 0) ? sv->prefill_chunk_min : 128;
    if (bcfg.prefill_chunk_min > bcfg.prefill_chunk) bcfg.prefill_chunk_min = bcfg.prefill_chunk;
    bcfg.adaptive_prefill = true;
    bcfg.max_dec_burst = (sv->max_decode_burst >= 0) ? sv->max_decode_burst : 100;
    int64_t kv_budget = (int64_t)opened * ((int64_t)sv->max_ctx + 128LL);
    if (kv_budget > 16777216LL) kv_budget = 16777216LL; /* CB_LIVE_MAX_KV in serve-batch.coax */
    bcfg.kv_budget_tokens = (int)kv_budget;
    bcfg.state_overhead = 64;
    bcfg.num_clients = 8;
    bcfg.target_tpot_ns = (sv->itl_target_ms > 0) ? ((int64_t)sv->itl_target_ms * 1000000LL) : 0LL;
    bcfg.base_step_ns = (bcfg.target_tpot_ns > 0) ? 22000000LL : 0LL;
    bcfg.row_ns = (bcfg.target_tpot_ns > 0) ? 500000LL : 0LL;
    bcfg.enable_ngram = true;
    bcfg.max_k_ngram = 4;
    bcfg.enable_mtp = (sv->mtp_ready != 0);
    bcfg.max_k_mtp = (sv->default_draft_k > 0) ? sv->default_draft_k : 2;
    bcfg.draft_ms_mtp = 2.2;
    bcfg.init_base_ms = 16.0;
    bcfg.init_gamma_ms = 1.4;

    if (ps_batch_create(&bcfg, &sv->batch_sched) != 0 || !sv->batch_sched) {
        for (int i = 0; i < opened; i++) {
            qwen4_session_close(sv->slot_sessions[i]);
            sv->slot_sessions[i] = NULL;
        }
        if (err && err_cap > 0) snprintf(err, err_cap, "failed to create PsBatchScheduler");
        return -1;
    }

    sv->max_slots = opened;
#ifdef _WIN32
    sv->batch_worker_th = CreateThread(NULL, 0, q4_batch_worker_entry, sv, 0, NULL);
    if (!sv->batch_worker_th) {
        ps_batch_destroy(sv->batch_sched);
        sv->batch_sched = NULL;
        for (int i = 0; i < opened; i++) { qwen4_session_close(sv->slot_sessions[i]); sv->slot_sessions[i] = NULL; }
        sv->max_slots = 1;
        if (err && err_cap > 0) snprintf(err, err_cap, "failed to spawn Win32 batch worker thread");
        return -1;
    }
    sv->batch_worker_started = 1;
#else
    if (q4_pthread_create_bounded(&sv->batch_worker_th, 0, Q4_SERVE_WORKER_STACK_BYTES,
                                  q4_batch_worker_entry, sv) != 0) {
        ps_batch_destroy(sv->batch_sched);
        sv->batch_sched = NULL;
        for (int i = 0; i < opened; i++) { qwen4_session_close(sv->slot_sessions[i]); sv->slot_sessions[i] = NULL; }
        sv->max_slots = 1;
        if (err && err_cap > 0) snprintf(err, err_cap, "failed to spawn pthread batch worker");
        return -1;
    }
    sv->batch_worker_started = 1;
#endif
    q4_atomic_store_i64(&sv->allocated_mb, qwen4_allocated_bytes(sv->sess) / (1024LL * 1024LL));
    return 0;
}
#endif /* QWEN4_HAS_BATCH_SCHEDULER */

static void q4_server_destroy_state(ServerState *sv) {
    if (!sv) return;
    while (q4_atomic_load_int(&sv->active_clients) > 0) {
        q4_sleep_ms(2);
    }
    q4_atomic_store_int(&sv->stop_flag, 1);
#ifdef QWEN4_HAS_BATCH_SCHEDULER
    if (sv->batch_sched) {
        ps_batch_shutdown(sv->batch_sched);
    }
    if (sv->batch_worker_started) {
#ifdef _WIN32
        WaitForSingleObject(sv->batch_worker_th, INFINITE);
        CloseHandle(sv->batch_worker_th);
#else
        pthread_join(sv->batch_worker_th, NULL);
#endif
        sv->batch_worker_started = 0;
    }
    if (sv->batch_sched) {
        ps_batch_destroy(sv->batch_sched);
        sv->batch_sched = NULL;
    }
    for (int i = 0; i < PS_BATCH_MAX_SLOTS; i++) {
        q4_slot_free_parser_and_tools(sv, i);
        if (sv->slot_exec_ctx[i]) {
            ps_exec_pool_drain_slot(sv->exec_pool, sv->slot_exec_ctx[i]);
            free(sv->slot_exec_ctx[i]);
            sv->slot_exec_ctx[i] = NULL;
        }
        free(sv->slot_tokens[i]);
        sv->slot_tokens[i] = NULL;
        sv->slot_tokens_cap[i] = 0;
        sv->slot_tokens_len[i] = 0;
        if (sv->slot_sessions[i]) {
            qwen4_session_close(sv->slot_sessions[i]);
            sv->slot_sessions[i] = NULL;
        }
    }
    for (int r = 0; r < 128; r++) {
        free(sv->req_tools_ring[r].tools_json);
        sv->req_tools_ring[r].tools_json = NULL;
        sv->req_tools_ring[r].tools_len = 0;
    }
#endif
    free(sv->ng_keys);
    sv->ng_keys = NULL;
    free(sv->ng_refs);
    sv->ng_refs = NULL;
    sv->ng_cap = 0;
    if (sv->exec_pool) {
        ps_exec_pool_destroy(sv->exec_pool);
        sv->exec_pool = NULL;
    }
    if (sv->capture_fd >= 0) {
#ifdef _WIN32
        _close(sv->capture_fd);
#else
        close(sv->capture_fd);
#endif
        sv->capture_fd = -1;
    }
    free(sv->baseline_logits);
    sv->baseline_logits = NULL;
    free(sv->chat_template_override_src);
    sv->chat_template_override_src = NULL;
    if (sv->health_probe_sess) {
        qwen4_session_close(sv->health_probe_sess);
        sv->health_probe_sess = NULL;
    }
    if (sv->sess) {
        qwen4_session_set_load_fence(sv->sess, NULL);
    }
    if (sv->l3_load_fence) {
        psionic_layer_done_destroy(sv->l3_load_fence);
        sv->l3_load_fence = NULL;
    }
    if (sv->l3_store) {
        psionic_l3_close(sv->l3_store);
        sv->l3_store = NULL;
    }
    qwen4_vision_worker_destroy(sv->vision_worker);
    sv->vision_worker = NULL;
    qwen4_vlm_tile_cache_destroy(sv->vlm_tile_cache, sv->zdr_mode != 0);
    sv->vlm_tile_cache = NULL;
    for (int s = 0; s < 256; s++) {
        if (sv->vision_cache_data[s]) {
            if (sv->zdr_mode) psionic_secure_zero(sv->vision_cache_data[s], (size_t)sv->vision_cache_meta[s].byte_size);
            free(sv->vision_cache_data[s]);
            sv->vision_cache_data[s] = NULL;
        }
    }
    /* Join persistent or pending background external-corpus loader thread BEFORE freeing corpora or tokenizer! */
    if (sv->ext_corpus_ready) {
        q4_mutex_lock(&sv->corpus_mu);
        int do_join = sv->corpus_loader_joinable;
        if (sv->corpus_worker_running) {
            sv->corpus_worker_stop = 1;
            sv->corpus_worker_running = 0;
            do_join = 1;
#ifdef _WIN32
            WakeAllConditionVariable(&sv->corpus_cv);
#else
            pthread_cond_broadcast(&sv->corpus_cv);
#endif
        }
        sv->corpus_loader_joinable = 0;
        q4_mutex_unlock(&sv->corpus_mu);
        if (do_join) {
#ifdef _WIN32
            WaitForSingleObject(sv->corpus_loader_th, INFINITE);
            CloseHandle(sv->corpus_loader_th);
#else
            pthread_join(sv->corpus_loader_th, NULL);
#endif
        }
        q4_mutex_lock(&sv->corpus_mu);
        if (sv->corpus_pending) {
            q4_corpus_job_free(sv->corpus_pending, sv->zdr_mode != 0);
            sv->corpus_pending = NULL;
        }
        sv->corpus_load_active = 0;
        q4_mutex_unlock(&sv->corpus_mu);
    }
    for (int i = 0; i < Q4_MAX_EXT_CORPORA; i++) {
        if (sv->ext_corpora[i].packed_tokens) {
            if (sv->zdr_mode && sv->ext_corpora[i].packed_len > 0) {
                psionic_secure_zero(sv->ext_corpora[i].packed_tokens,
                                    (size_t)sv->ext_corpora[i].packed_len * sizeof(int32_t));
            }
            free(sv->ext_corpora[i].packed_tokens);
            sv->ext_corpora[i].packed_tokens = NULL;
        }
        sv->ext_corpora[i].used = 0;
    }
    if (sv->ext_flat_tokens) {
        if (sv->zdr_mode && sv->ext_flat_len > 0) {
            psionic_secure_zero(sv->ext_flat_tokens, (size_t)sv->ext_flat_len * sizeof(int32_t));
        }
        free(sv->ext_flat_tokens);
        sv->ext_flat_tokens = NULL;
    }
    sv->ext_flat_len = 0;
    sv->ext_total_tokens = 0;
    sv->ext_total_docs = 0;
    qwen4_ws_drafter_clear_session_secure(&sv->ws_drafter);
    qwen4_ws_drafter_free(&sv->ws_drafter);
    q4_resp_store_destroy(&sv->resp_store);
#ifdef PSIONIC_HAS_OACI_COAX
    psionic_oaci_destroy(&sv->oaci);
#endif
    psionic_secure_zero(sv->cache_master_key, sizeof(sv->cache_master_key));
    if (sv->ext_corpus_ready) {
#ifndef _WIN32
        pthread_cond_destroy(&sv->corpus_cv);
#endif
        q4_mutex_destroy(&sv->corpus_mu);
        sv->ext_corpus_ready = 0;
    }
    q4_mutex_destroy(&sv->vis_cache_mu);
    q4_mutex_destroy(&sv->capture_mu);
    q4_mutex_destroy(&sv->mu);
}

static int q4_server_bind_listen(const char *host, int port, int *out_bound_port) {
#ifdef _WIN32
    SOCKET lsock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (lsock == INVALID_SOCKET) return -1;
    int lfd = (int)lsock;
#else
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return -1;
#endif
    int yes = 1;
    setsockopt(Q4_SOCK(lfd), SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, (int)sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) <= 0) addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (bind(Q4_SOCK(lfd), (struct sockaddr *)&addr, (int)sizeof(addr)) < 0 || listen(Q4_SOCK(lfd), 64) < 0) {
        q4_sock_close(lfd);
        return -1;
    }
    if (out_bound_port) {
        struct sockaddr_in bound;
        memset(&bound, 0, sizeof(bound));
#ifdef _WIN32
        int blen = (int)sizeof(bound);
#else
        socklen_t blen = sizeof(bound);
#endif
        if (getsockname(Q4_SOCK(lfd), (struct sockaddr *)&bound, &blen) == 0) {
            *out_bound_port = (int)ntohs(bound.sin_port);
        } else {
            *out_bound_port = port;
        }
    }
    return lfd;
}

static void q4_server_run_loop(ServerState *sv, int lfd) {
    while (!g_stop && !q4_atomic_load_int(&sv->stop_flag)) {
#ifdef _WIN32
        WSAPOLLFD lpfd;
        lpfd.fd = (SOCKET)(uintptr_t)lfd;
        lpfd.events = POLLRDNORM;
        lpfd.revents = 0;
        int pr = WSAPoll(&lpfd, 1, 50);
        if (g_stop || q4_atomic_load_int(&sv->stop_flag)) break;
        if (pr <= 0) continue;
        struct sockaddr_in cli;
        int clen = (int)sizeof(cli);
        SOCKET csock = accept((SOCKET)(uintptr_t)lfd, (struct sockaddr *)&cli, &clen);
        if (csock == INVALID_SOCKET) {
            if (!g_stop && !q4_atomic_load_int(&sv->stop_flag) && q4_sock_eintr()) continue;
            break;
        }
        int cfd = (int)csock;
#else
        struct pollfd lpfd;
        lpfd.fd = lfd;
        lpfd.events = POLLIN;
        lpfd.revents = 0;
        int pr = poll(&lpfd, 1, 50);
        if (g_stop || q4_atomic_load_int(&sv->stop_flag)) break;
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int cfd = accept(lfd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) {
            if (!g_stop && !q4_atomic_load_int(&sv->stop_flag) && q4_sock_eintr()) continue;
            break;
        }
#endif
        if (g_stop || q4_atomic_load_int(&sv->stop_flag)) {
            q4_sock_close(cfd);
            break;
        }
        int nd = 1;
        setsockopt(Q4_SOCK(cfd), IPPROTO_TCP, TCP_NODELAY, (const char *)&nd, (int)sizeof(nd));
        dispatch_client_conn(sv, cfd);
    }
    while (q4_atomic_load_int(&sv->active_clients) > 0) {
        q4_sleep_ms(2);
    }
}

typedef struct {
    int         enabled;
    const char *explicit_dir;
    const char *argv0;
    const char *architecture;
    const char *model_type;
    const char *quant_method;
    const char *quant_kv_nl;
    int         tp_size;
    const char *backend;
    int         sm_major;
    int         sm_minor;
    int         apple_family;
    const char *tpu_version;
    const char *device_name;
    int64_t     memory_bytes;
    const char *cli_flags_nl;
} Q4ModelDefaultsReq;

PSIONIC_SEC_UNUSED static int q4_find_model_defaults_dir(const char *explicit_dir, const char *argv0,
                                                         char *out_dir, size_t out_cap) {
    if (!out_dir || out_cap == 0) return -1;
    out_dir[0] = '\0';
    if (explicit_dir && explicit_dir[0]) {
        struct stat st;
        if (stat(explicit_dir, &st) != 0 || !S_ISDIR(st.st_mode)) return -1;
        snprintf(out_dir, out_cap, "%s", explicit_dir);
        return 1;
    }
    const char *cands[2] = { "psionic/configs/model_defaults", "configs/model_defaults" };
    for (int i = 0; i < 2; i++) {
        struct stat st;
        if (stat(cands[i], &st) == 0 && S_ISDIR(st.st_mode)) {
            snprintf(out_dir, out_cap, "%s", cands[i]);
            return 1;
        }
    }
    if (argv0 && argv0[0]) {
        const char *sl = strrchr(argv0, '/');
#ifdef _WIN32
        const char *bsl = strrchr(argv0, '\\');
        if (bsl && (!sl || bsl > sl)) sl = bsl;
#endif
        if (sl && (size_t)(sl - argv0) < 768u) {
            char base[768];
            size_t bl = (size_t)(sl - argv0);
            memcpy(base, argv0, bl);
            base[bl] = '\0';
            const char *rels[3] = {
                "../configs/model_defaults",
                "../../psionic/configs/model_defaults",
                "../../configs/model_defaults"
            };
            for (int r = 0; r < 3; r++) {
                char try_p[1024];
                snprintf(try_p, sizeof(try_p), "%s/%s", base, rels[r]);
                struct stat st;
                if (stat(try_p, &st) == 0 && S_ISDIR(st.st_mode)) {
                    snprintf(out_dir, out_cap, "%s", try_p);
                    return 1;
                }
            }
        }
    }
    return 0;
}

PSIONIC_SEC_UNUSED static int q4_resolve_model_defaults_startup(const Q4ModelDefaultsReq *req,
                                                                char *out_json, size_t out_json_cap,
                                                                char *out_applied_tsv, size_t out_tsv_cap,
                                                                char *err, size_t err_cap) {
    if (out_json && out_json_cap > 0) out_json[0] = '\0';
    if (out_applied_tsv && out_tsv_cap > 0) out_applied_tsv[0] = '\0';
    if (err && err_cap > 0) err[0] = '\0';
    if (!req || !out_json || out_json_cap < 128) return -1;

    if (!req->enabled) {
        snprintf(out_json, out_json_cap,
                 "{\"enabled\":false,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}");
        return 0;
    }

    char dir_path[1024] = {0};
    int dfound = q4_find_model_defaults_dir(req->explicit_dir, req->argv0, dir_path, sizeof(dir_path));
    if (dfound < 0) {
        if (err && err_cap > 0) snprintf(err, err_cap, "cannot open --model-defaults-dir '%s'", req->explicit_dir);
        return -1;
    }

    char fnames[4][128];
    char *fbufs[4] = { NULL, NULL, NULL, NULL };
    size_t flens[4] = { 0, 0, 0, 0 };
    int n_files = 0;
    memset(fnames, 0, sizeof(fnames));

#ifndef _WIN32
    if (dfound > 0) {
        DIR *dp = opendir(dir_path);
        if (!dp) {
            if (req->explicit_dir && req->explicit_dir[0]) {
                if (err && err_cap > 0) snprintf(err, err_cap, "cannot read --model-defaults-dir '%s'", dir_path);
                return -1;
            }
        } else {
            char all_names[16][128];
            int n_all = 0;
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                size_t nl = strlen(de->d_name);
                if (nl <= 5 || strcmp(de->d_name + nl - 5, ".json") != 0) continue;
                if (de->d_name[0] == '.') continue;
                if (n_all >= 16) {
                    closedir(dp);
                    if (err && err_cap > 0) snprintf(err, err_cap, "too many JSON files in '%s'", dir_path);
                    return -1;
                }
                snprintf(all_names[n_all++], 128, "%s", de->d_name);
            }
            closedir(dp);
            for (int i = 0; i < n_all; i++) {
                for (int j = i + 1; j < n_all; j++) {
                    if (strcmp(all_names[j], all_names[i]) < 0) {
                        char tmp[128];
                        memcpy(tmp, all_names[i], 128);
                        memcpy(all_names[i], all_names[j], 128);
                        memcpy(all_names[j], tmp, 128);
                    }
                }
            }
            if (n_all > 4) {
                if (err && err_cap > 0) snprintf(err, err_cap, "model_defaults catalog exceeds 4 files in '%s'", dir_path);
                return -1;
            }
            for (int i = 0; i < n_all; i++) {
                char full[1200];
                snprintf(full, sizeof(full), "%s/%s", dir_path, all_names[i]);
                FILE *fp = fopen(full, "rb");
                if (!fp || fseek(fp, 0, SEEK_END) != 0) {
                    if (fp) fclose(fp);
                    for (int k = 0; k < n_files; k++) free(fbufs[k]);
                    if (err && err_cap > 0) snprintf(err, err_cap, "failed to open model_defaults '%s'", full);
                    return -1;
                }
                long sz = ftell(fp);
                if (sz <= 0 || sz > (1L << 20) || fseek(fp, 0, SEEK_SET) != 0) {
                    fclose(fp);
                    for (int k = 0; k < n_files; k++) free(fbufs[k]);
                    if (err && err_cap > 0) snprintf(err, err_cap, "invalid model_defaults file size '%s'", full);
                    return -1;
                }
                char *mb = (char *)malloc((size_t)sz + 1u);
                if (!mb || fread(mb, 1, (size_t)sz, fp) != (size_t)sz) {
                    fclose(fp);
                    free(mb);
                    for (int k = 0; k < n_files; k++) free(fbufs[k]);
                    if (err && err_cap > 0) snprintf(err, err_cap, "failed reading model_defaults '%s'", full);
                    return -1;
                }
                fclose(fp);
                mb[sz] = '\0';
                snprintf(fnames[n_files], sizeof(fnames[0]), "%s", all_names[i]);
                fbufs[n_files] = mb;
                flens[n_files] = (size_t)sz;
                n_files++;
            }
        }
    }
#endif

#ifdef QWEN4_HAS_COAX_BUNDLE
    coax_string cs_fn[4], cs_fj[4];
    for (int i = 0; i < 4; i++) {
        cs_fn[i].data  = (i < n_files) ? fnames[i] : "";
        cs_fn[i].count = (i < n_files) ? (int64_t)strlen(fnames[i]) : 0;
        cs_fj[i].data  = (i < n_files && fbufs[i]) ? fbufs[i] : "";
        cs_fj[i].count = (i < n_files && fbufs[i]) ? (int64_t)flens[i] : 0;
    }
    const char *arch = req->architecture ? req->architecture : "qwen4exp";
    const char *mtyp = req->model_type ? req->model_type : "";
    const char *qmet_raw = req->quant_method ? req->quant_method : "";
    char qmet_lc[64] = {0};
    for (size_t qi = 0; qmet_raw[qi] && qi + 1u < sizeof(qmet_lc); qi++) {
        qmet_lc[qi] = (char)tolower((unsigned char)qmet_raw[qi]);
    }
    const char *qkv  = req->quant_kv_nl ? req->quant_kv_nl : "";
    const char *bknd = req->backend ? req->backend : "cpu";
    const char *tpuv = req->tpu_version ? req->tpu_version : "";
    const char *devn = req->device_name ? req->device_name : "";
    const char *clif = req->cli_flags_nl ? req->cli_flags_nl : "";
    coax_string cs_arch = { arch, (int64_t)strlen(arch) };
    coax_string cs_mtyp = { mtyp, (int64_t)strlen(mtyp) };
    coax_string cs_qmet = { qmet_lc, (int64_t)strlen(qmet_lc) };
    coax_string cs_qkv  = { qkv,  (int64_t)strlen(qkv) };
    coax_string cs_bknd = { bknd, (int64_t)strlen(bknd) };
    coax_string cs_tpuv = { tpuv, (int64_t)strlen(tpuv) };
    coax_string cs_devn = { devn, (int64_t)strlen(devn) };
    coax_string cs_clif = { clif, (int64_t)strlen(clif) };
    char tsv_local[4096];
    char err_local[512];
    char *tsv_dst = (out_applied_tsv && out_tsv_cap > 1) ? out_applied_tsv : tsv_local;
    size_t tsv_cap = (out_applied_tsv && out_tsv_cap > 1) ? (out_tsv_cap - 1u) : (sizeof(tsv_local) - 1u);
    coax_v_u8 v_json = { (uint8_t *)out_json, (int64_t)(out_json_cap - 1u) };
    coax_v_u8 v_tsv  = { (uint8_t *)tsv_dst, (int64_t)tsv_cap };
    coax_v_u8 v_err  = { (uint8_t *)err_local, (int64_t)(sizeof(err_local) - 1u) };
    int32_t counts[5] = { 0, 0, 0, 0, 0 };
    coax_v_s32 v_cnt = { counts, 5 };
    int64_t rc = md_resolve_catalog_c(
        true, (int64_t)n_files,
        cs_fn[0], cs_fj[0], cs_fn[1], cs_fj[1], cs_fn[2], cs_fj[2], cs_fn[3], cs_fj[3],
        cs_arch, cs_mtyp, cs_qmet, cs_qkv,
        (int64_t)(req->tp_size > 0 ? req->tp_size : 1),
        cs_bknd, (int64_t)req->sm_major, (int64_t)req->sm_minor, (int64_t)req->apple_family,
        cs_tpuv, cs_devn, req->memory_bytes, cs_clif,
        v_json, v_tsv, v_err, v_cnt);
    for (int k = 0; k < n_files; k++) free(fbufs[k]);
    if (rc != 0) {
        int el = (counts[2] >= 0 && (size_t)counts[2] < sizeof(err_local)) ? (int)counts[2] : 0;
        err_local[el] = '\0';
        if (err && err_cap > 0) {
            snprintf(err, err_cap, "%s", el > 0 ? err_local : "model_defaults catalog resolution failed");
        }
        return -1;
    }
    out_json[(counts[0] >= 0 && (size_t)counts[0] < out_json_cap) ? counts[0] : 0] = '\0';
    tsv_dst[(counts[1] >= 0 && (size_t)counts[1] <= tsv_cap) ? counts[1] : 0] = '\0';
    return 0;
#else
    for (int k = 0; k < n_files; k++) free(fbufs[k]);
    snprintf(out_json, out_json_cap,
             "{\"enabled\":true,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}");
    return 0;
#endif
}

#ifndef QWEN4_SERVE_NO_MAIN
#include "parent-watch.h"

typedef struct {
    ServerState *sv;
    Q4Mutex      mu;
} Q4ParentWatchCtx;

static void q4_on_parent_exit(int64_t pid, void *vctx) {
    (void)pid;
    g_stop = 1;
    Q4ParentWatchCtx *ctx = (Q4ParentWatchCtx *)vctx;
    if (ctx) {
        q4_mutex_lock(&ctx->mu);
        if (ctx->sv) {
            q4_atomic_store_int(&ctx->sv->stop_flag, 1);
        }
        q4_mutex_unlock(&ctx->mu);
    }
}

static void q4_print_usage(FILE *out, const char *argv0) {
    fprintf(out,
            "Usage: %s --model <path.gguf> [--kernels <qwen4-kernels.{metal,ptxb,cu}>] [--mtp <mtp.gguf>] "
            "[--mmproj <mmproj.gguf>] [--vision-cache-mb <512>] [--lora <adapter.{gguf,safetensors}>] [--chat-template-file <path.jinja>] "
            "[--verify-signer <ed25519_pubkey_hex>] [--verify-pq-signer <alg>:<pubkey_hex>] [--manifest <file.psig>] [--lora-manifest <file.psig>] "
            "[--qualify-json <out.json>] [--qualify-full-ctx] [--qualify-soak-slots <N>] [--prefill-profile exact|fast-int8] [--inspect-gguf <path.gguf>] [--host 127.0.0.1] [--port 8091] [--parent-pid <pid>] "
            "[--allow-host <host>] [--allow-origin <origin>] [--zdr] [--responses-store-mib <64>] [--cache-ttl-sec <N>] "
            "[--encrypt-disk-cache] [--cache-master-key-file <path>] "
            "[--ctx-size N] [--draft-k 2] [--dflash2 <dir>] [--drafter auto|mtp|dflash2|ngram|off] [--prefix-slots 4] [--reject-when-busy] [--capture-jsonl <dir>] "
            "[--no-mtp] [--no-qsa] [--prefix-cache-dir <dir>] [--auto-prefix-cache] "
             "[--l3-cache-dir <dir>] [--l3-max-gib <N>] [--l3-max-write-gib-per-day <N>] "
             "[--prefix-snapshot-save <path>] [--prefix-snapshot-load <path>] [--probe-hw] [--probe-roofline [--json]] [--test-confinement-trap]\n",
             argv0);
 }

 int main(int argc, char **argv) {
#if defined(PSIONIC_SANDBOX_HEADER) && !defined(_WIN32)
    if (psionic_sandbox_has_trap_flag(argc, argv)) {
        return psionic_sandbox_run_trap_selftest("psionic-qwen4-serve");
    }
#endif
    const char *model_path = NULL;
    const char *bundle_dir = NULL;
#ifdef __APPLE__
    const char *kernel_path = "psionic/build/qwen4-kernels.metal";
#else
    const char *kernel_path = NULL;
#endif
    const char *mtp_path = NULL;
    const char *dflash_dir = NULL;
    const char *mmproj_path = NULL;
    const char *lora_path = NULL;
    const char *cartridge_path = NULL;
    const char *cartridge_dir = NULL;
    int cartridge_only = 0;
    const char *verify_signer = getenv("PSIONIC_VERIFY_SIGNER");
    const char *verify_pq_signer = getenv("PSIONIC_VERIFY_PQ_SIGNER");
    const char *manifest_path = NULL;
    const char *lora_manifest_path = NULL;
    const char *chat_tpl_path = NULL;
    const char *qualify_json_path = NULL;
    int qualify_full_ctx = 0;
    int qualify_soak_slots = 0;
    int prefill_profile = 0; /* 0 = exact, 1 = fast-int8 */
    const char *inspect_gguf_path = NULL;
    const char *model_id = "qwen4-35b-a3b";
    const char *host = "127.0.0.1";
    const char *capture_dir = NULL;
    int port = 8091;
    int max_ctx = 0;
    int draft_k = 2;
    int draft_k_set = 0;
    int no_mtp = 0;
    int no_dflash = 0;
    int drafter_mode = 0; /* 0=auto, 1=mtp, 2=dflash2, 3=ngram, 4=off */
    int disable_qsa = 0;
    int prefix_slots = 4;
    int prefix_max_tokens = 0;
    int prefix_vram_mb = 0;
    int prefix_ram_mb = 0;
    int max_slots = getenv("PSIONIC_MAX_SLOTS") ? atoi(getenv("PSIONIC_MAX_SLOTS")) : 4;
    int prefill_chunk_min = -1;
    int itl_target_ms = -1;
    int max_decode_burst = -1;
    const char *metrics_token = NULL;
    int reject_when_busy = 0;
    int probe_hw = 0;
    int probe_roofline = 0;
    int probe_json = 0;
    int auto_prefix_cache = 0;
    int zdr_mode = 0;
    int responses_store_mib = Q4_RESP_STORE_DEFAULT_MIB;
    int cache_ttl_sec = 0;
    int encrypt_disk_cache = 0;
    const char *cache_master_key_file = getenv("PSIONIC_CACHE_MASTER_KEY_FILE");
    const char *allow_host = NULL;
    const char *allow_origin = NULL;
    const char *prefix_cache_dir = NULL;
    const char *prefix_snapshot_save = NULL;
    const char *prefix_snapshot_load = NULL;
    const char *exec_modules_dir = NULL;
    int enable_exec_vm = 0;
    int exec_vm_fuel_max = PS_EXEC_DEFAULT_FUEL_MAX;
    int exec_vm_max_calls = PS_EXEC_MAX_CALLS_PER_TURN;
    const char *l3_cache_dir = getenv("PSIONIC_L3_CACHE_DIR");
    int64_t l3_max_gib = 0;
    int64_t l3_max_write_gib_day = -1;
    int vision_cache_mb = 512;
    int confidential_mode = 0;
    int enable_oaci = 1;
    uint16_t oaci_suite_id = 0x0301u;
    int oaci_at_level = 1;
    const char *attestation_evidence_file = NULL;
    int layer_start = 0;
    int layer_end = 0;
    int stage_index = 0;
    uint32_t topology_gen = 1u;
    const char *next_stage_url = NULL;
    int local_kv_reserve_percent = 0;
    int host_request_tier = PSIONIC_REQ_TIER_LOCAL;
    int tier_cfg_set = 0;
    const char *membership_scope_id = NULL;
    const char *model_defaults_dir = getenv("PSIONIC_MODEL_DEFAULTS_DIR");
    int enable_model_defaults = 1;
    int hybrid_ckpt_level = 2;
    int corpus_max_tokens = Q4_DEFAULT_CORPUS_MAX_TOKS;
    int64_t parent_pid = 0;
    char cli_flags_buf[2048] = {0};
    size_t cli_flags_len = 0;

    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--", 2) == 0) {
            const char *eq = strchr(argv[i], '=');
            size_t fl = eq ? (size_t)(eq - argv[i]) : strlen(argv[i]);
            if (cli_flags_len + fl + 24u < sizeof(cli_flags_buf)) {
                memcpy(cli_flags_buf + cli_flags_len, argv[i], fl);
                cli_flags_len += fl;
                cli_flags_buf[cli_flags_len++] = '\n';
                if (strcmp(argv[i], "--ctx-size") == 0 || strcmp(argv[i], "--ctx") == 0) {
                    memcpy(cli_flags_buf + cli_flags_len, "--max-ctx\n", 10u);
                    cli_flags_len += 10u;
                } else if (strcmp(argv[i], "--max-batch") == 0) {
                    memcpy(cli_flags_buf + cli_flags_len, "--max-slots\n", 12u);
                    cli_flags_len += 12u;
                } else if (strcmp(argv[i], "--no-mtp") == 0) {
                    memcpy(cli_flags_buf + cli_flags_len, "--draft-k\n", 10u);
                    cli_flags_len += 10u;
                }
                cli_flags_buf[cli_flags_len] = '\0';
            }
        }
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--safetensors-bundle") == 0 && i + 1 < argc) bundle_dir = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernel_path = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp_path = argv[++i];
        else if (strcmp(argv[i], "--no-mtp") == 0) { mtp_path = NULL; dflash_dir = NULL; no_mtp = 1; no_dflash = 1; draft_k = 0; drafter_mode = 4; }
        else if ((strcmp(argv[i], "--dflash-dir") == 0 || strcmp(argv[i], "--dflash2") == 0) && i + 1 < argc) dflash_dir = argv[++i];
        else if (strcmp(argv[i], "--no-dflash") == 0) no_dflash = 1;
        else if (strcmp(argv[i], "--drafter") == 0 && i + 1 < argc) {
            const char *dm = argv[++i];
            if (strcmp(dm, "auto") == 0)         drafter_mode = 0;
            else if (strcmp(dm, "mtp") == 0)     { drafter_mode = 1; no_dflash = 1; }
            else if (strcmp(dm, "dflash2") == 0) drafter_mode = 2;
            else if (strcmp(dm, "ngram") == 0)   { drafter_mode = 3; no_dflash = 1; }
            else if (strcmp(dm, "off") == 0)     { drafter_mode = 4; no_mtp = 1; no_dflash = 1; draft_k = 0; }
            else {
                fprintf(stderr, "psionic-qwen4-serve: invalid --drafter '%s' (must be auto|mtp|dflash2|ngram|off)\n", dm);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) mmproj_path = argv[++i];
        else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) lora_path = argv[++i];
        else if (strcmp(argv[i], "--cartridge") == 0 && i + 1 < argc) cartridge_path = argv[++i];
        else if (strcmp(argv[i], "--cartridge-dir") == 0 && i + 1 < argc) cartridge_dir = argv[++i];
        else if (strcmp(argv[i], "--cartridge-only") == 0) cartridge_only = 1;
        else if (strcmp(argv[i], "--verify-signer") == 0 && i + 1 < argc) verify_signer = argv[++i];
        else if (strcmp(argv[i], "--verify-pq-signer") == 0 && i + 1 < argc) verify_pq_signer = argv[++i];
        else if (strcmp(argv[i], "--manifest") == 0 && i + 1 < argc) manifest_path = argv[++i];
        else if (strcmp(argv[i], "--lora-manifest") == 0 && i + 1 < argc) lora_manifest_path = argv[++i];
        else if (strcmp(argv[i], "--chat-template-file") == 0 && i + 1 < argc) chat_tpl_path = argv[++i];
        else if (strcmp(argv[i], "--qualify-json") == 0 && i + 1 < argc) qualify_json_path = argv[++i];
        else if (strcmp(argv[i], "--qualify-full-ctx") == 0) qualify_full_ctx = 1;
        else if (strcmp(argv[i], "--qualify-soak-slots") == 0 && i + 1 < argc) qualify_soak_slots = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill-profile") == 0 && i + 1 < argc) {
            const char *pp_arg = argv[++i];
            if (strcmp(pp_arg, "exact") == 0) prefill_profile = 0;
            else if (strcmp(pp_arg, "fast-int8") == 0) prefill_profile = 1;
            else {
                fprintf(stderr, "psionic-qwen4-serve: invalid --prefill-profile '%s' (must be exact|fast-int8)\n", pp_arg);
                return 2;
            }
        }
        else if (strncmp(argv[i], "--prefill-profile=", 18) == 0) {
            const char *pp_arg = argv[i] + 18;
            if (strcmp(pp_arg, "exact") == 0) prefill_profile = 0;
            else if (strcmp(pp_arg, "fast-int8") == 0) prefill_profile = 1;
            else {
                fprintf(stderr, "psionic-qwen4-serve: invalid --prefill-profile '%s' (must be exact|fast-int8)\n", pp_arg);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--inspect-gguf") == 0 && i + 1 < argc) inspect_gguf_path = argv[++i];
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) model_id = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--allow-host") == 0 && i + 1 < argc) allow_host = argv[++i];
        else if (strcmp(argv[i], "--allow-origin") == 0 && i + 1 < argc) allow_origin = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if ((strcmp(argv[i], "--ctx-size") == 0 || strcmp(argv[i], "--ctx") == 0 || strcmp(argv[i], "--max-ctx") == 0) && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--draft-k") == 0 && i + 1 < argc) { draft_k = atoi(argv[++i]); draft_k_set = 1; }
        else if (strcmp(argv[i], "--prefix-slots") == 0 && i + 1 < argc) prefix_slots = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefix-max-tokens") == 0 && i + 1 < argc) prefix_max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefix-vram-gb") == 0 && i + 1 < argc) {
            int gb = atoi(argv[++i]);
            prefix_vram_mb = (gb <= 0) ? -1 : (gb * 1024);
        }
        else if (strcmp(argv[i], "--prefix-vram-mb") == 0 && i + 1 < argc) {
            int mb = atoi(argv[++i]);
            prefix_vram_mb = (mb <= 0) ? -1 : mb;
        }
        else if (strcmp(argv[i], "--prefix-ram-gb") == 0 && i + 1 < argc) {
            int gb = atoi(argv[++i]);
            prefix_ram_mb = (gb <= 0) ? -1 : (gb * 1024);
        }
        else if (strcmp(argv[i], "--prefix-ram-mb") == 0 && i + 1 < argc) {
            int mb = atoi(argv[++i]);
            prefix_ram_mb = (mb <= 0) ? -1 : mb;
        }
        else if (strcmp(argv[i], "--prefix-ttl-sec") == 0 && i + 1 < argc) cache_ttl_sec = atoi(argv[++i]);
        else if ((strcmp(argv[i], "--max-slots") == 0 || strcmp(argv[i], "--max-batch") == 0) && i + 1 < argc) max_slots = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill-chunk-min") == 0 && i + 1 < argc) prefill_chunk_min = atoi(argv[++i]);
        else if (strcmp(argv[i], "--itl-target-ms") == 0 && i + 1 < argc) itl_target_ms = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-decode-burst") == 0 && i + 1 < argc) max_decode_burst = atoi(argv[++i]);
        else if (strcmp(argv[i], "--metrics-token") == 0 && i + 1 < argc) metrics_token = argv[++i];
        else if (strcmp(argv[i], "--reject-when-busy") == 0) reject_when_busy = 1;
        else if (strcmp(argv[i], "--capture-jsonl") == 0 && i + 1 < argc) capture_dir = argv[++i];
        else if (strcmp(argv[i], "--no-qsa") == 0) disable_qsa = 1;
        else if (strcmp(argv[i], "--probe-hw") == 0) probe_hw = 1;
        else if (strcmp(argv[i], "--probe-roofline") == 0) probe_roofline = 1;
        else if (strcmp(argv[i], "--json") == 0) probe_json = 1;
        else if (strcmp(argv[i], "--zdr") == 0) zdr_mode = 1;
        else if (strcmp(argv[i], "--responses-store-mib") == 0 && i + 1 < argc) {
            char *ep = NULL;
            long mv = strtol(argv[++i], &ep, 10);
            if (!ep || *ep != '\0' || mv < 0 || mv > 65536L) {
                fprintf(stderr, "psionic-qwen4-serve: invalid --responses-store-mib '%s' (must be 0..65536)\n", argv[i]);
                return 2;
            }
            responses_store_mib = (int)mv;
        }
        else if (strncmp(argv[i], "--responses-store-mib=", 22) == 0) {
            const char *val = argv[i] + 22;
            char *ep = NULL;
            long mv = strtol(val, &ep, 10);
            if (!val[0] || !ep || *ep != '\0' || mv < 0 || mv > 65536L) {
                fprintf(stderr, "psionic-qwen4-serve: invalid --responses-store-mib '%s' (must be 0..65536)\n", val);
                return 2;
            }
            responses_store_mib = (int)mv;
        }
        else if (strcmp(argv[i], "--cache-ttl-sec") == 0 && i + 1 < argc) cache_ttl_sec = atoi(argv[++i]);
        else if (strcmp(argv[i], "--encrypt-disk-cache") == 0) encrypt_disk_cache = 1;
        else if (strcmp(argv[i], "--cache-master-key-file") == 0 && i + 1 < argc) cache_master_key_file = argv[++i];
        else if (strcmp(argv[i], "--prefix-cache-dir") == 0 && i + 1 < argc) prefix_cache_dir = argv[++i];
        else if (strcmp(argv[i], "--auto-prefix-cache") == 0) auto_prefix_cache = 1;
        else if (strcmp(argv[i], "--prefix-snapshot-save") == 0 && i + 1 < argc) prefix_snapshot_save = argv[++i];
        else if (strcmp(argv[i], "--prefix-snapshot-load") == 0 && i + 1 < argc) prefix_snapshot_load = argv[++i];
        else if (strcmp(argv[i], "--exec-modules-dir") == 0 && i + 1 < argc) exec_modules_dir = argv[++i];
        else if (strcmp(argv[i], "--enable-exec-vm") == 0) enable_exec_vm = 1;
        else if (strcmp(argv[i], "--exec-vm-fuel-max") == 0 && i + 1 < argc) exec_vm_fuel_max = atoi(argv[++i]);
        else if (strcmp(argv[i], "--exec-vm-max-calls") == 0 && i + 1 < argc) exec_vm_max_calls = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l3-cache-dir") == 0 && i + 1 < argc) l3_cache_dir = argv[++i];
        else if (strcmp(argv[i], "--l3-max-gib") == 0 && i + 1 < argc) l3_max_gib = strtoll(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--l3-max-write-gib-per-day") == 0 && i + 1 < argc) l3_max_write_gib_day = strtoll(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--vision-cache-mb") == 0 && i + 1 < argc) vision_cache_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--confidential") == 0) { confidential_mode = 1; enable_oaci = 1; zdr_mode = 1; }
        else if (strcmp(argv[i], "--oaci") == 0) { enable_oaci = 1; }
        else if (strcmp(argv[i], "--no-oaci") == 0) { enable_oaci = 0; }
        else if (strcmp(argv[i], "--oaci-suite") == 0 && i + 1 < argc) {
            const char *sv_arg = argv[++i];
            if (strcmp(sv_arg, "0x0301") == 0 || strcmp(sv_arg, "769") == 0) oaci_suite_id = 0x0301u;
            else if (strcmp(sv_arg, "0x0202") == 0 || strcmp(sv_arg, "514") == 0) oaci_suite_id = 0x0202u;
            else if (strcmp(sv_arg, "0x0201") == 0 || strcmp(sv_arg, "513") == 0) oaci_suite_id = 0x0201u;
            else {
                fprintf(stderr, "psionic-qwen4-serve: invalid --oaci-suite '%s' (must be 0x0301|0x0202|0x0201)\n", sv_arg);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--oaci-at-level") == 0 && i + 1 < argc) {
            const char *at_arg = argv[++i];
#ifdef PSIONIC_HAS_OACI_COAX
            coax_string cs_at = { at_arg, (int64_t)strlen(at_arg) };
            int parsed_tier = (int)oaci_parse_tier(cs_at);
            if (parsed_tier < 1 || parsed_tier > 6) {
                fprintf(stderr, "psionic-qwen4-serve: invalid --oaci-at-level '%s'\n", at_arg);
                return 2;
            }
            oaci_at_level = parsed_tier;
#else
            (void)at_arg;
#endif
        }
        else if (strcmp(argv[i], "--attestation-evidence-file") == 0 && i + 1 < argc) {
            attestation_evidence_file = argv[++i];
        }
        else if (strcmp(argv[i], "--layer-start") == 0 && i + 1 < argc) layer_start = atoi(argv[++i]);
        else if (strcmp(argv[i], "--layer-end") == 0 && i + 1 < argc) layer_end = atoi(argv[++i]);
        else if (strcmp(argv[i], "--next-stage-url") == 0 && i + 1 < argc) next_stage_url = argv[++i];
        else if (strcmp(argv[i], "--stage-index") == 0 && i + 1 < argc) stage_index = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topology-gen") == 0 && i + 1 < argc) topology_gen = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--local-kv-reserve-percent") == 0 && i + 1 < argc) { local_kv_reserve_percent = atoi(argv[++i]); tier_cfg_set = 1; }
        else if (strcmp(argv[i], "--membership-scope") == 0 && i + 1 < argc) { membership_scope_id = argv[++i]; tier_cfg_set = 1; }
        else if (strcmp(argv[i], "--host-request-tier") == 0 && i + 1 < argc) { host_request_tier = psionic_parse_request_tier_str(argv[++i], PSIONIC_REQ_TIER_LOCAL); tier_cfg_set = 1; }
        else if (strcmp(argv[i], "--model-defaults-dir") == 0 && i + 1 < argc) { model_defaults_dir = argv[++i]; }
        else if (strcmp(argv[i], "--disable-model-defaults") == 0) { enable_model_defaults = 0; }
        else if (strcmp(argv[i], "--hybrid-cache-checkpoints-level") == 0 && i + 1 < argc) {
            hybrid_ckpt_level = atoi(argv[++i]);
            if (!q4_srv_valid_checkpoints_level(hybrid_ckpt_level)) {
                fprintf(stderr, "psionic-qwen4-serve: invalid --hybrid-cache-checkpoints-level %d (must be 2 or 3)\n", hybrid_ckpt_level);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--corpus-max-tokens") == 0 && i + 1 < argc) {
            corpus_max_tokens = atoi(argv[++i]);
            if (corpus_max_tokens < 1 || corpus_max_tokens > Q4_DEFAULT_CORPUS_MAX_TOKS) {
                fprintf(stderr, "psionic-qwen4-serve: invalid --corpus-max-tokens %d (must be 1..%d)\n",
                        corpus_max_tokens, Q4_DEFAULT_CORPUS_MAX_TOKS);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--parent-pid") == 0 && i + 1 < argc) {
            if (psionic_parent_watch_parse_pid(argv[++i], &parent_pid) != 0) {
                fprintf(stderr, "psionic-qwen4-serve: invalid --parent-pid '%s'\n", argv[i]);
                return 2;
            }
        }
        else if (strncmp(argv[i], "--parent-pid=", 13) == 0) {
            if (psionic_parent_watch_parse_pid(argv[i] + 13, &parent_pid) != 0) {
                fprintf(stderr, "psionic-qwen4-serve: invalid --parent-pid '%s'\n", argv[i] + 13);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            q4_print_usage(stdout, argv[0]);
            return 0;
        }
        else {
            q4_print_usage(stderr, argv[0]);
            return 2;
        }
    }

    if (max_slots < 1 || max_slots > PS_BATCH_MAX_SLOTS) {
        fprintf(stderr, "psionic-qwen4-serve: invalid --max-slots %d (must be 1..%d)\n", max_slots, PS_BATCH_MAX_SLOTS);
        return 2;
    }
    if (zdr_mode && capture_dir && capture_dir[0]) {
        fprintf(stderr, "psionic-qwen4-serve: --capture-jsonl is forbidden when --zdr is enabled\n");
        return 2;
    }
    int64_t vision_budget_bytes = vc_budget_bytes_from_mb((int64_t)vision_cache_mb);
    if (vision_budget_bytes < 0) {
        fprintf(stderr, "psionic-qwen4-serve: invalid --vision-cache-mb %d (must be 0..65536)\n", vision_cache_mb);
        return 2;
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

    if (probe_roofline) {
        (void)probe_json;
        Qwen4RooflineProbe rp;
        int prc = qwen4_probe_roofline(&rp);
        Buf rb = {0};
        if (prc != 0 || !rp.ok) {
            buf_addf(&rb, "{\"ok\":false,\"backend\":");
            buf_add_json_str(&rb, rp.backend[0] ? rp.backend : "none", strlen(rp.backend[0] ? rp.backend : "none"));
            buf_adds(&rb, ",\"device_name\":");
            buf_add_json_str(&rb, rp.device_name, strlen(rp.device_name));
            buf_adds(&rb, ",\"error\":");
            const char *em = rp.error[0] ? rp.error : "roofline microprobe failed";
            buf_add_json_str(&rb, em, strlen(em));
            buf_adds(&rb, "}\n");
            if (rb.data) fwrite(rb.data, 1, rb.len, stdout);
            buf_free(&rb);
            return 1;
        }
        PsionicRooflineHwProfile hw_prof;
        memset(&hw_prof, 0, sizeof(hw_prof));
        hw_prof.valid               = 1;
        snprintf(hw_prof.source, sizeof(hw_prof.source), "probed");
        snprintf(hw_prof.backend, sizeof(hw_prof.backend), "%s", rp.backend);
        snprintf(hw_prof.device_name, sizeof(hw_prof.device_name), "%s", rp.device_name);
        snprintf(hw_prof.gemm_source, sizeof(hw_prof.gemm_source), "%s", rp.gemm_source);
        hw_prof.copy_bytes          = rp.copy_bytes;
        hw_prof.usable_gpu_bytes    = rp.usable_gpu_bytes;
        hw_prof.bandwidth_gbs       = rp.bandwidth_gbs;
        hw_prof.peak_tflops_4k      = rp.peak_tflops_4k;
        hw_prof.sustained_tflops_8k = rp.sustained_tflops_8k;
        hw_prof.probe_ms            = rp.probe_ms;
        (void)psionic_roofline_cache_write(&hw_prof);

        int is_cuda_pr = (strstr(rp.backend, "cuda") != NULL) ? 1 : 0;
        PsionicRooflineModelIn rm;
        Qwen4GGUF hdr_g;
        int has_hdr_g = 0;
        memset(&hdr_g, 0, sizeof(hdr_g));
        if (model_path && model_path[0]) {
            Qwen4OpenOpts gopts;
            memset(&gopts, 0, sizeof(gopts));
            gopts.path = model_path;
            gopts.header_only = 1;
            char gerr[256] = {0};
            if (qwen4_gguf_open_ex(&gopts, &hdr_g, gerr, sizeof(gerr)) == 0) {
                has_hdr_g = 1;
                if (mtp_path && mtp_path[0]) {
                    (void)qwen4_gguf_attach_mtp(&hdr_g, mtp_path, 1, gerr, sizeof(gerr));
                }
            }
        }
        q4_extract_roofline_model_spec(has_hdr_g ? &hdr_g : NULL, NULL,
                                       max_ctx > 0 ? max_ctx : 32768, is_cuda_pr, &rm);
        if (has_hdr_g) qwen4_gguf_close(&hdr_g);
        int eff_k = (!no_mtp && draft_k_set) ? draft_k : 0;
        int exp_acc = (eff_k > 0) ? (1000 + eff_k * 550) : 1000;
        PsionicRooflineComputed rcomp = psionic_roofline_compute(
            &rm, &hw_prof, 0, eff_k, max_slots > 0 ? max_slots : 1, 0, exp_acc, 0);
        char rf_obj[1536] = "null";
        (void)psionic_roofline_format_json_obj(rf_obj, sizeof(rf_obj), &hw_prof, &rcomp, 0);

        char *cpath = ps_rc_resolve_cache_path(0);
        buf_adds(&rb, "{\"ok\":true,\"backend\":");
        buf_add_json_str(&rb, rp.backend, strlen(rp.backend));
        buf_adds(&rb, ",\"device_name\":");
        buf_add_json_str(&rb, rp.device_name, strlen(rp.device_name));
        buf_adds(&rb, ",\"gemm_source\":");
        buf_add_json_str(&rb, rp.gemm_source, strlen(rp.gemm_source));
        buf_addf(&rb, ",\"copy_bytes\":%" PRId64 ",\"usable_gpu_bytes\":%" PRId64
                      ",\"measured_bandwidth_gbs\":%.2f,\"measured_peak_tflops_4k\":%.2f"
                      ",\"measured_sustained_tflops_8k\":%.2f,\"probe_ms\":%.2f,\"cache_path\":",
                 rp.copy_bytes, rp.usable_gpu_bytes,
                 rp.bandwidth_gbs, rp.peak_tflops_4k, rp.sustained_tflops_8k, rp.probe_ms);
        if (cpath) {
            buf_add_json_str(&rb, cpath, strlen(cpath));
            free(cpath);
        } else {
            buf_adds(&rb, "null");
        }
        char spill_obj[192] = "null";
        (void)psionic_format_spill_summary_json_obj(spill_obj, sizeof(spill_obj));
        buf_addf(&rb, ",\"roofline\":%s,\"kernel_spill_summary\":%s}\n", rf_obj, spill_obj);
        if (rb.data) fwrite(rb.data, 1, rb.len, stdout);
        buf_free(&rb);
        return 0;
    }

    if (!model_path && bundle_dir) model_path = bundle_dir;
    if (!model_path) {
        fprintf(stderr, "psionic-qwen4-serve: --model <path.gguf> or --safetensors-bundle <dir> is required\n");
        return 2;
    }

    /* Fail-closed signed per-tensor manifest verification BEFORE any mmap or Metal/CUDA upload. */
    PsionicTmVerifyInfo model_tm_info;
    PsionicTmVerifyInfo lora_tm_info;
    memset(&model_tm_info, 0, sizeof(model_tm_info));
    memset(&lora_tm_info, 0, sizeof(lora_tm_info));
    if (verify_signer && verify_signer[0]) {
        uint8_t pq_alg = PSIONIC_TM_ALG_NONE;
        const char *pq_pk_hex = NULL;
        if (verify_pq_signer && verify_pq_signer[0]) {
            if (psionic_tm_parse_pq_spec(verify_pq_signer, &pq_alg, &pq_pk_hex) != 0) {
                fprintf(stderr, "psionic-qwen4-serve: invalid --verify-pq-signer '%s' (expected <alg>:<pubkey_hex>)\n",
                        verify_pq_signer);
                return 2;
            }
        }
        char tm_err[512] = {0};
        if (psionic_tm_verify_model_file(model_path, manifest_path, verify_signer, pq_alg, pq_pk_hex,
                                         &model_tm_info, tm_err, sizeof(tm_err)) != 0) {
            fprintf(stderr, "psionic-qwen4-serve: REFUSED model '%s' (--verify-signer fail-closed): %s\n",
                    model_path, tm_err[0] ? tm_err : "manifest verification failed");
            return 1;
        }
        fprintf(stderr, "[psionic-qwen4-serve] verified signed manifest (%s, %" PRId64 " tensors, root=%s)\n",
                model_tm_info.used_embedded ? "embedded-gguf" : "detached-psig",
                model_tm_info.tensor_count, model_tm_info.manifest_root_hex);
        if (lora_path && lora_path[0]) {
            if (psionic_tm_verify_model_file(lora_path, lora_manifest_path, verify_signer, pq_alg, pq_pk_hex,
                                             &lora_tm_info, tm_err, sizeof(tm_err)) != 0) {
                fprintf(stderr, "psionic-qwen4-serve: REFUSED --lora '%s' (--verify-signer fail-closed): %s\n",
                        lora_path, tm_err[0] ? tm_err : "LoRA manifest verification failed");
                return 1;
            }
            fprintf(stderr, "[psionic-qwen4-serve] verified signed LoRA manifest (%s, %" PRId64 " tensors, root=%s)\n",
                    lora_tm_info.used_embedded ? "embedded-gguf" : "detached-psig",
                    lora_tm_info.tensor_count, lora_tm_info.manifest_root_hex);
        }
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
    {
        struct sigaction sa_stop;
        memset(&sa_stop, 0, sizeof(sa_stop));
        sa_stop.sa_handler = on_sigint;
        sigemptyset(&sa_stop.sa_mask);
        sa_stop.sa_flags = 0; /* Wake poll()/accept() immediately on SIGTERM/SIGINT */
        sigaction(SIGINT, &sa_stop, NULL);
        sigaction(SIGTERM, &sa_stop, NULL);
    }
#endif

    Q4ParentWatchCtx pw_ctx;
    memset(&pw_ctx, 0, sizeof(pw_ctx));
    q4_mutex_init(&pw_ctx.mu);
    PsionicParentWatch parent_watch;
    memset(&parent_watch, 0, sizeof(parent_watch));
    if (parent_pid > 0) {
        if (psionic_parent_watch_start(&parent_watch, parent_pid, q4_on_parent_exit, &pw_ctx) != 0) {
            fprintf(stderr, "psionic-qwen4-serve: invalid or unwatchable --parent-pid %lld\n", (long long)parent_pid);
            q4_mutex_destroy(&pw_ctx.mu);
            free(tpl_override_buf);
#ifdef _WIN32
            WSACleanup();
#endif
            return 2;
        }
        if (g_stop || psionic_parent_watch_triggered(&parent_watch)) {
            psionic_parent_watch_stop(&parent_watch);
            q4_mutex_destroy(&pw_ctx.mu);
            free(tpl_override_buf);
#ifdef _WIN32
            WSACleanup();
#endif
            return 0;
        }
    }

    char md_json[8192] = {0};
    char md_tsv[4096] = {0};
    {
        Qwen4HwProbe md_hp;
        memset(&md_hp, 0, sizeof(md_hp));
        qwen4_probe_hw(&md_hp);
        Qwen4GgufInspect md_gi;
        memset(&md_gi, 0, sizeof(md_gi));
        const char *qmethod = "";
        if (model_path && !bundle_dir && qwen4_gguf_inspect_file(model_path, &md_gi) == 0 && md_gi.ok) {
            qmethod = md_gi.quantization;
            if (strcasecmp(qmethod, "IQ2_XS") == 0 &&
                (strstr(model_path, "UD-") != NULL || strstr(model_path, "ud_") != NULL || strstr(model_path, "ud-") != NULL)) {
                qmethod = "ud_iq2_xs";
            }
        } else if (model_path) {
            if (strstr(model_path, "FP8") || strstr(model_path, "fp8")) qmethod = "fp8";
            else if (strstr(model_path, "NVFP4") || strstr(model_path, "nvfp4")) qmethod = "nvfp4";
            else if (strstr(model_path, "BF16") || strstr(model_path, "bf16")) qmethod = "bf16";
            else if (strstr(model_path, "Q4_K_M") || strstr(model_path, "q4_k_m")) qmethod = "q4_k_m";
        }
        if (getenv("PSIONIC_MAX_SLOTS") && cli_flags_len + 13u < sizeof(cli_flags_buf)) {
            memcpy(cli_flags_buf + cli_flags_len, "--max-slots\n", 12u);
            cli_flags_len += 12u;
            cli_flags_buf[cli_flags_len] = '\0';
        }
        int64_t mem_mb = (md_hp.unified_memory && md_hp.system_ram_mb > md_hp.gpu_vram_total_mb)
                             ? md_hp.system_ram_mb : md_hp.gpu_vram_total_mb;
        Q4ModelDefaultsReq md_req;
        memset(&md_req, 0, sizeof(md_req));
        md_req.enabled       = enable_model_defaults;
        md_req.explicit_dir  = model_defaults_dir;
        md_req.argv0         = (argc > 0) ? argv[0] : NULL;
        md_req.architecture  = "qwen4exp";
        md_req.model_type    = "qwen4_exp";
        md_req.quant_method  = qmethod;
        md_req.quant_kv_nl   = "";
        md_req.tp_size       = 1;
        md_req.backend       = q4_active_backend_str(md_hp.backend);
        md_req.sm_major      = md_hp.sm_major;
        md_req.sm_minor      = md_hp.sm_minor;
        md_req.apple_family  = md_hp.apple_family;
        md_req.tpu_version   = "";
        md_req.device_name   = md_hp.device_name;
        md_req.memory_bytes  = (mem_mb > 0) ? (mem_mb * 1024LL * 1024LL) : 0LL;
        md_req.cli_flags_nl  = cli_flags_buf;
        char md_err[512] = {0};
        if (q4_resolve_model_defaults_startup(&md_req, md_json, sizeof(md_json), md_tsv, sizeof(md_tsv), md_err, sizeof(md_err)) != 0) {
            fprintf(stderr, "psionic-qwen4-serve: %s\n", md_err[0] ? md_err : "model_defaults resolution failed");
            free(tpl_override_buf);
#ifdef _WIN32
            WSACleanup();
#endif
            return 1;
        }
        const char *lp = md_tsv;
        while (*lp) {
            const char *nl = strchr(lp, '\n');
            size_t llen = nl ? (size_t)(nl - lp) : strlen(lp);
            const char *t1 = (const char *)memchr(lp, '\t', llen);
            if (t1) {
                size_t flen = (size_t)(t1 - lp);
                const char *vstart = t1 + 1;
                size_t rem = llen - flen - 1u;
                const char *t2 = (const char *)memchr(vstart, '\t', rem);
                size_t vlen = t2 ? (size_t)(t2 - vstart) : rem;
                char fbuf[64], vbuf[64];
                if (flen < sizeof(fbuf) && vlen < sizeof(vbuf)) {
                    memcpy(fbuf, lp, flen); fbuf[flen] = '\0';
                    memcpy(vbuf, vstart, vlen); vbuf[vlen] = '\0';
                    if (strcmp(fbuf, "--max-ctx") == 0 || strcmp(fbuf, "--ctx-size") == 0 || strcmp(fbuf, "--ctx") == 0) {
                        max_ctx = atoi(vbuf);
                    } else if (strcmp(fbuf, "--draft-k") == 0 && !no_mtp && drafter_mode != 4) {
                        draft_k = atoi(vbuf);
                        draft_k_set = 1;
                    } else if (strcmp(fbuf, "--max-slots") == 0 || strcmp(fbuf, "--max-batch") == 0) {
                        int ms = atoi(vbuf);
                        if (ms >= 1 && ms <= PS_BATCH_MAX_SLOTS) max_slots = ms;
                    } else if (strcmp(fbuf, "--prefix-slots") == 0) {
                        prefix_slots = atoi(vbuf);
                    } else if (strcmp(fbuf, "--prefill-chunk-min") == 0) {
                        prefill_chunk_min = atoi(vbuf);
                    } else if (strcmp(fbuf, "--itl-target-ms") == 0) {
                        itl_target_ms = atoi(vbuf);
                    } else if (strcmp(fbuf, "--max-decode-burst") == 0) {
                        max_decode_burst = atoi(vbuf);
                    } else if (strcmp(fbuf, "--hybrid-cache-checkpoints-level") == 0) {
                        int hl = atoi(vbuf);
                        if (q4_srv_valid_checkpoints_level(hl)) hybrid_ckpt_level = hl;
                    }
                }
            }
            if (!nl) break;
            lp = nl + 1;
        }
    }

    char resolved_df[1024] = {0};
    int df_resolved = qwen4_dflash_resolve_dir(
        model_path, dflash_dir,
        no_dflash || (!(dflash_dir && dflash_dir[0]) && drafter_mode != 2 && (mtp_path && mtp_path[0])),
        resolved_df, sizeof(resolved_df));
    if (!no_mtp && !draft_k_set && (df_resolved || drafter_mode == 2)) {
        draft_k = 7;
    }
#ifdef PSIONIC_HAS_DFLASH2
    if (df_resolved) {
        PsionicDFlash2CheckpointInfo dfi;
        char df_err[256] = {0};
        if (psionic_dflash2_inspect_checkpoint(resolved_df, 40, 248320, &dfi, df_err, sizeof(df_err)) == 0) {
            fprintf(stderr,
                    "[psionic-qwen4-serve] DFlash2 checkpoint admitted: %s (H=%d L=%d I=%d B=%d taps=[%d,%d,%d,%d,%d] %.1f MiB)\n",
                    resolved_df, dfi.hidden_size, dfi.num_layers, dfi.intermediate_size, dfi.block_size,
                    dfi.tap_trunk_layers[0], dfi.tap_trunk_layers[1], dfi.tap_trunk_layers[2],
                    dfi.tap_trunk_layers[3], dfi.tap_trunk_layers[4],
                    (double)dfi.safetensors_bytes / (1024.0 * 1024.0));
        } else {
            fprintf(stderr, "[psionic-qwen4-serve] DFlash2 checkpoint warning (%s): %s\n", resolved_df, df_err);
        }
    }
#endif

    if (layer_start > 0 || layer_end > 0 || (next_stage_url && next_stage_url[0])) {
        mtp_path = NULL;
        dflash_dir = NULL;
        no_mtp = 1;
        no_dflash = 1;
        draft_k = 0;
        drafter_mode = 4;
        max_slots = 1;
    }

    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path = model_path;
    opts.safetensors_bundle_dir = bundle_dir;
    opts.kernel_path = kernel_path;
    opts.mtp_path = mtp_path;
    opts.dflash_dir = dflash_dir;
    opts.no_dflash = no_dflash;
    opts.mmproj_path = mmproj_path;
    opts.max_ctx = max_ctx;
    opts.draft_k = draft_k;
    opts.disable_qsa = disable_qsa;
    opts.prefix_slots = prefix_slots;
    opts.prefix_max_tokens = prefix_max_tokens;
    opts.prefix_vram_mb = prefix_vram_mb;
    opts.prefix_ram_mb = prefix_ram_mb;
    opts.layer_start = layer_start;
    opts.layer_end = layer_end;
    opts.prefill_profile = prefill_profile;
    opts.cartridge_path = cartridge_path;
    opts.cartridge_only = cartridge_only;

#ifdef QWEN4_HAS_COAX_BUNDLE
    {
        coax_t_Q4PrefillQualReceipt qrec = {
            .profile = (prefill_profile == 1) ? COAX_Q4PrefillProfile_fast_int8 : COAX_Q4PrefillProfile_exact,
            .exact_qualification_requested = (qualify_json_path != NULL),
            .mean_kl = 0.0,
            .top1_agreement = 1.0,
            .near_tie_router_regret = 0.0,
            .extra_weight_vram_bytes = 0,
            .p2_p3_tool_parity = true,
            .p7_needle_parity = true
        };
        if (q4_admit_prefill_profile(qrec) != COAX_Q4PrefillAdmitStatus_ok) {
            fprintf(stderr, "psionic-qwen4-serve: SYB-08 refused --qualify-json under --prefill-profile fast-int8 (exact qualification requires --prefill-profile exact)\n");
            free(tpl_override_buf);
            return 2;
        }
    }
#endif

#ifdef _WIN32
    if (!getenv("PSIONIC_QWEN4_STATUS")) _putenv_s("PSIONIC_QWEN4_STATUS", "1");
#else
    setenv("PSIONIC_QWEN4_STATUS", "1", 0);
#endif

    Qwen4Session *sess = NULL;
    char err[512] = {0};
    if (qwen4_session_open(&opts, &sess, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-qwen4-serve: failed to open session: %s\n", err);
        free(tpl_override_buf);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    ServerState sv;
    if (q4_server_init_state(&sv, sess, model_path, model_id, draft_k, reject_when_busy, capture_dir, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-qwen4-serve: %s\n", err);
        free(tpl_override_buf);
        qwen4_session_close(sess);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }
    if (drafter_mode == 3 && !draft_k_set) {
        draft_k = 6;
        sv.default_draft_k = draft_k;
    }
    sv.drafter_mode = drafter_mode;
    sv.prefill_profile = prefill_profile;
    sv.qualify_full_ctx = qualify_full_ctx;
    sv.qualify_soak_slots = qualify_soak_slots;
    qwen4_session_set_prefill_profile(sv.sess, prefill_profile);
    sv.hybrid_ckpt_level = hybrid_ckpt_level;
    qwen4_session_set_hybrid_ckpt_level(sv.sess, sv.hybrid_ckpt_level);
    sv.corpus_max_tokens = corpus_max_tokens;
    if (md_json[0]) {
        snprintf(sv.model_defaults_json, sizeof(sv.model_defaults_json), "%s", md_json);
    }
    q4_ensure_server_roofline_hw(&sv);
    sv.layer_start = layer_start;
    sv.layer_end = (layer_end > 0) ? layer_end : qwen4_session_n_layers(sess);
    sv.stage_index = stage_index;
    sv.topology_gen = topology_gen ? topology_gen : 1u;
    if (next_stage_url && next_stage_url[0]) {
        snprintf(sv.next_stage_url, sizeof(sv.next_stage_url), "%s", next_stage_url);
    }
    if (drafter_mode != 4 && draft_k > 0) {
        double c_base = 0.0, c_gamma = 0.0;
        double tc0 = now_ms();
        if (qwen4_calibrate_spec_roofline(sv.sess, &c_base, &c_gamma) == 0 && c_base > 0.05) {
            sv.calib_base_ms = c_base;
            sv.calib_gamma_ms = (c_gamma >= 0.0) ? c_gamma : 0.0;
#ifdef QWEN4_HAS_COAX_BUNDLE
            {
                coax_v_t_Q4K2dCell kv = { sv.k2d_cells, 16 };
                (void)q4_k2d_init_grid(kv, sv.calib_base_ms);
            }
#endif
            fprintf(stderr, "[psionic-qwen4-serve] spec roofline boot-calibrated in %.1f ms: base=%.2f ms, gamma=%.2f ms/tok\n",
                    now_ms() - tc0, sv.calib_base_ms, sv.calib_gamma_ms);
        }
    }
    sv.prefix_snapshot_save = prefix_snapshot_save;
    sv.prefix_snapshot_load = prefix_snapshot_load;
    if (prefill_chunk_min > 0) sv.prefill_chunk_min = prefill_chunk_min;
    if (itl_target_ms >= 0) sv.itl_target_ms = itl_target_ms;
    if (max_decode_burst >= 0) sv.max_decode_burst = max_decode_burst;
    if (metrics_token && metrics_token[0]) {
        snprintf(sv.metrics_token, sizeof(sv.metrics_token), "%s", metrics_token);
    }
    sv.exec_modules_dir = exec_modules_dir;
    sv.enable_exec_vm = enable_exec_vm;
    if (exec_vm_fuel_max >= 1 && exec_vm_fuel_max <= PS_EXEC_HARD_FUEL_MAX) sv.exec_vm_fuel_max = exec_vm_fuel_max;
    if (exec_vm_max_calls >= 1 && exec_vm_max_calls <= PS_EXEC_MAX_CALLS_PER_TURN) sv.exec_vm_max_calls = exec_vm_max_calls;
    sv.vision_cache_mb = vision_cache_mb;
    sv.vision_cache_max_bytes = vision_budget_bytes;
    if (model_tm_info.verified) {
        sv.manifest_verified = 1;
        memcpy(sv.manifest_root32, model_tm_info.manifest_root, 32u);
        memcpy(sv.manifest_root_hex, model_tm_info.manifest_root_hex, 65u);
    }
    if (lora_tm_info.verified) {
        sv.lora_manifest_verified = 1;
        memcpy(sv.lora_manifest_root32, lora_tm_info.manifest_root, 32u);
        memcpy(sv.lora_manifest_root_hex, lora_tm_info.manifest_root_hex, 65u);
    }

    if (!zdr_mode) {
        if (prefix_cache_dir && prefix_cache_dir[0]) {
            snprintf(sv.prefix_cache_dir, sizeof(sv.prefix_cache_dir), "%s", prefix_cache_dir);
        } else if (auto_prefix_cache || getenv("QWEN4_PREFIX_CACHE_DIR") ||
                   getenv("PSIONIC_PREFIX_CACHE_DIR") || getenv("QWEN4_CACHE_DIR")) {
            const char *env_dir = getenv("QWEN4_PREFIX_CACHE_DIR");
            if (!env_dir || !env_dir[0]) env_dir = getenv("PSIONIC_PREFIX_CACHE_DIR");
            if (!env_dir || !env_dir[0]) env_dir = getenv("QWEN4_CACHE_DIR");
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
    }

    if (q4_server_configure_security(&sv, host, allow_host, allow_origin,
                                     zdr_mode, cache_ttl_sec, encrypt_disk_cache,
                                     cache_master_key_file, err, sizeof(err)) != 0) {
        fprintf(stderr, "psionic-qwen4-serve: %s\n", err);
        free(tpl_override_buf);
        q4_server_destroy_state(&sv);
        qwen4_session_close(sess);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }
    if (q4_resp_store_configure(&sv.resp_store, zdr_mode, zdr_mode ? 0 : responses_store_mib) != 0) {
        fprintf(stderr, "psionic-qwen4-serve: invalid --responses-store-mib %d\n", responses_store_mib);
        free(tpl_override_buf);
        q4_server_destroy_state(&sv);
        qwen4_session_close(sess);
#ifdef _WIN32
        WSACleanup();
#endif
        return 2;
    }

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
            free(tpl_override_buf);
            q4_server_destroy_state(&sv);
            qwen4_session_close(sess);
#ifdef _WIN32
            WSACleanup();
#endif
            return 1;
        }
        q4_atomic_store_i64(&sv.allocated_mb, qwen4_allocated_bytes(sv.sess) / (1024LL * 1024LL));
    }

    /* Populate /props digests & active template metadata via #authority gi_analyze_template. */
    const Qwen4GGUF *gg = qwen4_session_gguf(sv.sess);
    if (gg && gg->n_shards > 0 && gg->shards[0].map && gg->shards[0].data_offset > 0 &&
        gg->shards[0].data_offset <= gg->shards[0].file_size) {
        sha256_hex_bytes(gg->shards[0].map, (size_t)gg->shards[0].data_offset, sv.weights_sha256);
    } else {
        sha256_hex_bytes(model_path, strlen(model_path), sv.weights_sha256);
    }
    psionic_l3_model_sha256_from_str(sv.weights_sha256, sv.l3_model_sha32);
    if (tier_cfg_set) {
        q4_server_configure_tiers(&sv, host_request_tier, local_kv_reserve_percent, membership_scope_id);
    }
#ifdef PSIONIC_HAS_OACI_COAX
    if (enable_oaci || confidential_mode) {
        char *att_ev_json = NULL;
        uint8_t rel_ev_bytes[32];
        int has_rel_ev = 0;
        if (attestation_evidence_file && attestation_evidence_file[0]) {
            FILE *ef = fopen(attestation_evidence_file, "rb");
            if (!ef) {
                fprintf(stderr, "psionic-qwen4-serve: cannot open --attestation-evidence-file '%s': %s\n",
                        attestation_evidence_file, strerror(errno));
                free(tpl_override_buf);
                q4_server_destroy_state(&sv);
                qwen4_session_close(sess);
                return 1;
            }
            if (fseek(ef, 0, SEEK_END) == 0) {
                long esz = ftell(ef);
                if (esz > 0 && esz <= (2L << 20) && fseek(ef, 0, SEEK_SET) == 0) {
                    att_ev_json = (char *)malloc((size_t)esz + 1u);
                    if (att_ev_json && fread(att_ev_json, 1, (size_t)esz, ef) == (size_t)esz) {
                        att_ev_json[esz] = '\0';
                        const char *eb0 = NULL, *eb1 = NULL;
                        if (js_obj_get(att_ev_json, att_ev_json + esz, "binding", &eb0, &eb1)) {
                            char *rid = js_get_str_alloc(eb0, eb1, "releaseEventId");
                            if (!rid) rid = js_get_str_alloc(eb0, eb1, "release_event_id");
                            if (rid && psionic_hex_decode_exact(rid, rel_ev_bytes, 32u) == 0) has_rel_ev = 1;
                            free(rid);
                        }
                    } else {
                        free(att_ev_json);
                        att_ev_json = NULL;
                    }
                }
            }
            fclose(ef);
            if (!att_ev_json) {
                fprintf(stderr, "psionic-qwen4-serve: invalid or empty --attestation-evidence-file '%s'\n",
                        attestation_evidence_file);
                free(tpl_override_buf);
                q4_server_destroy_state(&sv);
                qwen4_session_close(sess);
                return 1;
            }
        }
        uint8_t lora_sha32[32];
        const uint8_t *lora_sha_opt = NULL;
        if (lora_path && lora_path[0]) {
            if (sv.lora_manifest_verified) {
                memcpy(lora_sha32, sv.lora_manifest_root32, 32u);
            } else {
                char lhex[65];
                sha256_hex_bytes(lora_path, strlen(lora_path), lhex);
                psionic_l3_model_sha256_from_str(lhex, lora_sha32);
            }
            lora_sha_opt = lora_sha32;
        }
        (void)q4_server_enable_oaci_ex(&sv, oaci_at_level, oaci_suite_id, sv.l3_model_sha32,
                                       lora_sha_opt, has_rel_ev ? rel_ev_bytes : NULL, att_ev_json);
        free(att_ev_json);
    }
#else
    (void)confidential_mode;
    (void)enable_oaci;
    (void)oaci_suite_id;
    (void)oaci_at_level;
    (void)attestation_evidence_file;
#endif
    if (l3_cache_dir && l3_cache_dir[0]) {
        PsionicL3Config l3_cfg;
        memset(&l3_cfg, 0, sizeof(l3_cfg));
        l3_cfg.cache_dir               = l3_cache_dir;
        l3_cfg.requested_max_gib       = l3_max_gib;
        l3_cfg.requested_write_gib_day = l3_max_write_gib_day;
        l3_cfg.is_pylon                = 0;
        l3_cfg.is_cloud_ephemeral      = 0;
        l3_cfg.zdr_mode                = sv.zdr_mode;
        l3_cfg.encrypt_disk_cache      = sv.encrypt_disk_cache;
        l3_cfg.cache_ttl_sec           = sv.cache_ttl_sec;
        if (psionic_l3_open(&l3_cfg, &sv.l3_store, err, sizeof(err)) != 0) {
            fprintf(stderr, "psionic-qwen4-serve: %s\n", err[0] ? err : "failed to open --l3-cache-dir");
            free(tpl_override_buf);
            q4_server_destroy_state(&sv);
            qwen4_session_close(sess);
#ifdef _WIN32
            WSACleanup();
#endif
            return 1;
        }
        if (!cache_master_key_file || !cache_master_key_file[0]) {
            (void)psionic_l3_sync_default_salt_key(sv.l3_store, sv.cache_master_key);
        }
        qwen4_session_set_l3_skip_dram(sv.sess, 1);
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

#ifdef QWEN4_HAS_BATCH_SCHEDULER
    {
        int need_slots = max_slots;
        if (qualify_soak_slots > need_slots) need_slots = qualify_soak_slots;
        if (need_slots > 1 && (!qualify_json_path || qualify_full_ctx || qualify_soak_slots > 1)) {
            if (q4_server_enable_batch_slots(&sv, need_slots, err, sizeof(err)) != 0) {
                fprintf(stderr, "psionic-qwen4-serve: %s\n", err[0] ? err : "failed to enable batch slots");
                q4_server_destroy_state(&sv);
                qwen4_session_close(sess);
#ifdef _WIN32
                WSACleanup();
#endif
                return 1;
            }
        }
    }
#endif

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
        q4_server_destroy_state(&sv);
        qwen4_session_close(sess);
#ifdef _WIN32
        WSACleanup();
#endif
        return qrc;
    }

    int bound_port = port;
    int lfd = q4_server_bind_listen(host, port, &bound_port);
    if (lfd < 0) {
        perror("bind/listen");
        psionic_parent_watch_stop(&parent_watch);
        q4_mutex_destroy(&pw_ctx.mu);
        q4_server_destroy_state(&sv);
        qwen4_session_close(sess);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }
#ifdef _WIN32
    InterlockedExchange(&g_listen_fd, (LONG)lfd);
#endif
    q4_mutex_lock(&pw_ctx.mu);
    pw_ctx.sv = &sv;
    q4_mutex_unlock(&pw_ctx.mu);
    psionic_parent_watch_set_listener(&parent_watch, lfd, host, bound_port);

    if (q4_corpus_start_persistent_worker(&sv) != 0) {
        fprintf(stderr, "psionic-qwen4-serve: failed to pre-start persistent /v1/corpus worker thread\n");
        psionic_parent_watch_stop(&parent_watch);
        q4_mutex_destroy(&pw_ctx.mu);
        q4_sock_close(lfd);
        q4_server_destroy_state(&sv);
        qwen4_session_close(sess);
        return 1;
    }

    if (cartridge_dir && cartridge_dir[0]) {
        qwen4_prewarm_cartridge_dir(cartridge_dir);
    }

#if defined(PSIONIC_SANDBOX_HEADER) && !defined(_WIN32)
    {
        const char *ro_primary = (bundle_dir && bundle_dir[0]) ? bundle_dir : model_path;
        const char *ro_aux = (cartridge_dir && cartridge_dir[0]) ? cartridge_dir
                           : ((cartridge_path && cartridge_path[0]) ? cartridge_path
                           : ((lora_path && lora_path[0]) ? lora_path
                           : ((mmproj_path && mmproj_path[0]) ? mmproj_path
                           : ((dflash_dir && dflash_dir[0]) ? dflash_dir : mtp_path))));
        const char *rw_cache = (l3_cache_dir && l3_cache_dir[0]) ? l3_cache_dir
                             : ((prefix_cache_dir && prefix_cache_dir[0]) ? prefix_cache_dir : capture_dir);
        char sb_err[256] = {0};
        if (psionic_sandbox_enter_sidecar(ro_primary, ro_aux, rw_cache, sb_err, sizeof(sb_err)) != 0) {
            fprintf(stderr, "psionic-qwen4-serve: post-init confinement failed: %s\n", sb_err);
            psionic_parent_watch_stop(&parent_watch);
            q4_mutex_destroy(&pw_ctx.mu);
            q4_sock_close(lfd);
            q4_server_destroy_state(&sv);
            qwen4_session_close(sess);
            return 1;
        }
    }
#endif

    fprintf(stderr, "[psionic-qwen4-serve] listening on http://%s:%d | model=%s | ctx=%d | batch_slots=%d | prefix_slots=%d | mtp=%d (K=%d) | vision=%d | gpu_mb=%" PRId64 " | ple_mmap_mb=%" PRId64 "\n",
            host, bound_port, sv.model_id, sv.max_ctx, sv.max_slots, sv.prefix_slots,
            sv.mtp_ready, draft_k, sv.vision_ready,
            q4_atomic_load_i64(&sv.allocated_mb), sv.ple_mmap_mb);
    fflush(stderr);

    q4_server_run_loop(&sv, lfd);

    q4_mutex_lock(&pw_ctx.mu);
    pw_ctx.sv = NULL;
    q4_mutex_unlock(&pw_ctx.mu);
    psionic_parent_watch_stop(&parent_watch);
    q4_mutex_destroy(&pw_ctx.mu);
#ifdef _WIN32
    LONG rem = InterlockedExchange(&g_listen_fd, -1);
    if (rem >= 0) closesocket((SOCKET)(uintptr_t)rem);
#else
    q4_sock_close(lfd);
#endif
    q4_server_destroy_state(&sv);
    qwen4_session_close(sess);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}
#endif /* QWEN4_SERVE_NO_MAIN */
