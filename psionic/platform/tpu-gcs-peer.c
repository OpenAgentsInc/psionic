/* Firm reason: 5 (thin C11/POSIX socket + runtime-dlopen OpenSSL 3 parallel HTTP/HTTPS
   Range client, GCE metadata token fetcher, and warm-Pylon BEP 52 Range seeder for IR2
   Issue #1194; all shard-partitioning, peer-scheduling, and BEP 52 Merkle verification
   policies live in #authority psionic/lib/tpu/shard-plan.coax and psionic/lib/ops/peer-seed.coax). */
#define _POSIX_C_SOURCE 200809L

#include "tpu-gcs-peer.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

static void gcs_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

bool pt_gcs_is_remote_uri(const char *uri) {
    if (!uri) return false;
    return strncmp(uri, "gs://", 5) == 0 ||
           strncmp(uri, "http://", 7) == 0 ||
           strncmp(uri, "https://", 8) == 0;
}

/* ==========================================================================
   FIPS 180-4 SHA-256 (for parallel Range chunk integrity & pre-ICI verification)
   ========================================================================== */

typedef struct {
    uint32_t h[8];
    uint8_t  buf[64];
    uint64_t total_bytes;
    size_t   used;
} PtSha256Ctx;

static const uint32_t k_sha256_rc[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t sha_rotr(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void pt_sha256_compress(uint32_t h[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) |
               ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) |
               (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + k_sha256_rc[i] + w[i];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static void pt_sha256_init(PtSha256Ctx *c) {
    c->h[0] = 0x6a09e667u; c->h[1] = 0xbb67ae85u; c->h[2] = 0x3c6ef372u; c->h[3] = 0xa54ff53au;
    c->h[4] = 0x510e527fu; c->h[5] = 0x9b05688cu; c->h[6] = 0x1f83d9abu; c->h[7] = 0x5be0cd19u;
    c->total_bytes = 0;
    c->used = 0;
}

static void pt_sha256_update(PtSha256Ctx *c, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    c->total_bytes += (uint64_t)len;
    if (c->used > 0) {
        size_t take = 64u - c->used;
        if (take > len) take = len;
        memcpy(c->buf + c->used, p, take);
        c->used += take;
        p += take;
        len -= take;
        if (c->used == 64u) {
            pt_sha256_compress(c->h, c->buf);
            c->used = 0;
        }
    }
    while (len >= 64u) {
        pt_sha256_compress(c->h, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0) {
        memcpy(c->buf, p, len);
        c->used = len;
    }
}

static void pt_sha256_final(PtSha256Ctx *c, uint8_t out32[32]) {
    uint64_t bits = c->total_bytes * 8ULL;
    c->buf[c->used++] = 0x80u;
    if (c->used > 56u) {
        memset(c->buf + c->used, 0, 64u - c->used);
        pt_sha256_compress(c->h, c->buf);
        c->used = 0;
    }
    memset(c->buf + c->used, 0, 56u - c->used);
    for (int i = 0; i < 8; i++) {
        c->buf[56 + i] = (uint8_t)(bits >> (56 - i * 8));
    }
    pt_sha256_compress(c->h, c->buf);
    for (int i = 0; i < 8; i++) {
        out32[i * 4]     = (uint8_t)(c->h[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(c->h[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(c->h[i] >> 8);
        out32[i * 4 + 3] = (uint8_t)c->h[i];
    }
}

void pt_sha256_bytes(const void *data, size_t len, uint8_t out32[32]) {
    PtSha256Ctx ctx;
    pt_sha256_init(&ctx);
    if (len > 0) pt_sha256_update(&ctx, data, len);
    pt_sha256_final(&ctx, out32);
}

/* ==========================================================================
   Runtime-dlopen OpenSSL 3 Socket Encryption Bridge (AGENTS.md approved TLS)
   ========================================================================== */

typedef struct ssl_ctx_st SSL_CTX;
typedef struct ssl_st SSL;
typedef struct ssl_method_st SSL_METHOD;

typedef struct {
    bool ready;
    void *handle;
    int (*OPENSSL_init_ssl)(uint64_t opts, const void *settings);
    const SSL_METHOD *(*TLS_client_method)(void);
    SSL_CTX *(*SSL_CTX_new)(const SSL_METHOD *meth);
    void (*SSL_CTX_free)(SSL_CTX *ctx);
    SSL *(*SSL_new)(SSL_CTX *ctx);
    void (*SSL_free)(SSL *ssl);
    int (*SSL_set_fd)(SSL *ssl, int fd);
    long (*SSL_ctrl)(SSL *ssl, int cmd, long larg, void *parg);
    int (*SSL_connect)(SSL *ssl);
    int (*SSL_read)(SSL *ssl, void *buf, int num);
    int (*SSL_write)(SSL *ssl, const void *buf, int num);
    int (*SSL_shutdown)(SSL *ssl);
    SSL_CTX *shared_ctx;
} PtDynSsl;

static PtDynSsl g_ssl;
static pthread_once_t g_ssl_once = PTHREAD_ONCE_INIT;

static void init_dyn_ssl_once(void) {
    static const char *kCandidates[] = {
        "libssl.so.3",
        "/usr/lib/x86_64-linux-gnu/libssl.so.3",
        "/usr/lib/aarch64-linux-gnu/libssl.so.3",
        "libssl.so",
        "/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib",
        "/opt/homebrew/opt/openssl@3/lib/libssl.dylib",
        "/usr/local/opt/openssl@3/lib/libssl.3.dylib",
        "libssl.3.dylib",
        NULL
    };
    void *h = NULL;
    for (int i = 0; kCandidates[i]; i++) {
        h = dlopen(kCandidates[i], RTLD_NOW | RTLD_LOCAL);
        if (h) break;
    }
    if (!h) return;

    *(void **)(&g_ssl.OPENSSL_init_ssl)  = dlsym(h, "OPENSSL_init_ssl");
    *(void **)(&g_ssl.TLS_client_method) = dlsym(h, "TLS_client_method");
    *(void **)(&g_ssl.SSL_CTX_new)       = dlsym(h, "SSL_CTX_new");
    *(void **)(&g_ssl.SSL_CTX_free)      = dlsym(h, "SSL_CTX_free");
    *(void **)(&g_ssl.SSL_new)           = dlsym(h, "SSL_new");
    *(void **)(&g_ssl.SSL_free)          = dlsym(h, "SSL_free");
    *(void **)(&g_ssl.SSL_set_fd)        = dlsym(h, "SSL_set_fd");
    *(void **)(&g_ssl.SSL_ctrl)          = dlsym(h, "SSL_ctrl");
    *(void **)(&g_ssl.SSL_connect)       = dlsym(h, "SSL_connect");
    *(void **)(&g_ssl.SSL_read)          = dlsym(h, "SSL_read");
    *(void **)(&g_ssl.SSL_write)         = dlsym(h, "SSL_write");
    *(void **)(&g_ssl.SSL_shutdown)      = dlsym(h, "SSL_shutdown");

    if (!g_ssl.TLS_client_method || !g_ssl.SSL_CTX_new || !g_ssl.SSL_new ||
        !g_ssl.SSL_free || !g_ssl.SSL_set_fd || !g_ssl.SSL_ctrl ||
        !g_ssl.SSL_connect || !g_ssl.SSL_read || !g_ssl.SSL_write) {
        dlclose(h);
        memset(&g_ssl, 0, sizeof(g_ssl));
        return;
    }
    if (g_ssl.OPENSSL_init_ssl) (void)g_ssl.OPENSSL_init_ssl(0, NULL);
    g_ssl.shared_ctx = g_ssl.SSL_CTX_new(g_ssl.TLS_client_method());
    if (!g_ssl.shared_ctx) {
        dlclose(h);
        memset(&g_ssl, 0, sizeof(g_ssl));
        return;
    }
    g_ssl.handle = h;
    g_ssl.ready = true;
}

/* ==========================================================================
   URI Parsing & Keep-Alive HTTP/1.1 Connection
   ========================================================================== */

typedef struct {
    bool use_tls;
    char host[256];
    int  port;
    char path[1536];
} ParsedUri;

static bool parse_remote_uri(const char *uri, ParsedUri *out, char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    if (!uri || !uri[0]) {
        gcs_set_err(err, err_cap, "empty URI");
        return false;
    }
    if (strncmp(uri, "gs://", 5) == 0) {
        const char *rest = uri + 5;
        if (!rest[0]) { gcs_set_err(err, err_cap, "malformed gs:// URI '%s'", uri); return false; }
        out->use_tls = true;
        snprintf(out->host, sizeof(out->host), "storage.googleapis.com");
        out->port = 443;
        snprintf(out->path, sizeof(out->path), "/%s", rest);
        return true;
    }
    const char *rest = NULL;
    if (strncmp(uri, "https://", 8) == 0) {
        out->use_tls = true;
        out->port = 443;
        rest = uri + 8;
    } else if (strncmp(uri, "http://", 7) == 0) {
        out->use_tls = false;
        out->port = 80;
        rest = uri + 7;
    } else {
        gcs_set_err(err, err_cap, "unsupported URI scheme in '%s'", uri);
        return false;
    }

    const char *slash = strchr(rest, '/');
    size_t host_port_len = slash ? (size_t)(slash - rest) : strlen(rest);
    if (host_port_len == 0 || host_port_len >= sizeof(out->host)) {
        gcs_set_err(err, err_cap, "invalid host in '%s'", uri);
        return false;
    }
    char hp[256];
    memcpy(hp, rest, host_port_len);
    hp[host_port_len] = '\0';
    char *colon = strrchr(hp, ':');
    if (colon && strchr(hp, ']') == NULL) {
        *colon = '\0';
        int p = atoi(colon + 1);
        if (p <= 0 || p > 65535) { gcs_set_err(err, err_cap, "invalid port in '%s'", uri); return false; }
        out->port = p;
    }
    snprintf(out->host, sizeof(out->host), "%s", hp);
    snprintf(out->path, sizeof(out->path), "%s", slash ? slash : "/");
    return true;
}

typedef struct {
    int fd;
    bool use_tls;
    SSL *ssl;
} HttpConn;

static void conn_close(HttpConn *c) {
    if (!c) return;
    if (c->ssl) {
        if (g_ssl.SSL_shutdown) (void)g_ssl.SSL_shutdown(c->ssl);
        g_ssl.SSL_free(c->ssl);
        c->ssl = NULL;
    }
    if (c->fd >= 0) {
        close(c->fd);
        c->fd = -1;
    }
}

static size_t resolve_endpoints(const char *host, int port,
                                struct sockaddr_storage *out_addrs, socklen_t *out_lens,
                                size_t max_addrs, char *err, size_t err_cap) {
    char pstr[16];
    snprintf(pstr, sizeof(pstr), "%d", port);
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *res = NULL;
    int rc = getaddrinfo(host, pstr, &hints, &res);
    if (rc != 0 || !res) {
        gcs_set_err(err, err_cap, "getaddrinfo(%s:%d) failed: %s", host, port, gai_strerror(rc));
        return 0;
    }
    /* Collect all distinct IPv4 VIPs first (multi-GFE fan-out for storage.googleapis.com!),
       falling back to IPv6 if no IPv4 addresses are returned. */
    size_t cnt = 0;
    for (const struct addrinfo *it = res; it && cnt < max_addrs; it = it->ai_next) {
        if (it->ai_family == AF_INET) {
            memcpy(&out_addrs[cnt], it->ai_addr, it->ai_addrlen);
            out_lens[cnt] = (socklen_t)it->ai_addrlen;
            cnt++;
        }
    }
    if (cnt == 0) {
        for (const struct addrinfo *it = res; it && cnt < max_addrs; it = it->ai_next) {
            memcpy(&out_addrs[cnt], it->ai_addr, it->ai_addrlen);
            out_lens[cnt] = (socklen_t)it->ai_addrlen;
            cnt++;
        }
    }
    freeaddrinfo(res);
    return cnt;
}

static bool resolve_endpoint(const char *host, int port,
                             struct sockaddr_storage *out_addr, socklen_t *out_len,
                             char *err, size_t err_cap) {
    return resolve_endpoints(host, port, out_addr, out_len, 1, err, err_cap) > 0;
}

static bool conn_open_resolved(HttpConn *c, const struct sockaddr_storage *addr, socklen_t addr_len,
                               const char *tls_sni_host, bool use_tls, int timeout_sec,
                               char *err, size_t err_cap) {
    c->fd = -1;
    c->ssl = NULL;
    c->use_tls = use_tls;

    if (use_tls) {
        pthread_once(&g_ssl_once, init_dyn_ssl_once);
        if (!g_ssl.ready) {
            gcs_set_err(err, err_cap, "OpenSSL 3 libssl.so.3 not found for HTTPS/GCS transfer");
            return false;
        }
    }

    int fd = socket(addr->ss_family, SOCK_STREAM, 0);
    if (fd < 0) {
        gcs_set_err(err, err_cap, "socket() failed: %s", strerror(errno));
        return false;
    }
    struct timeval tv;
    tv.tv_sec = timeout_sec > 0 ? timeout_sec : 30;
    tv.tv_usec = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef __APPLE__
    /* NOTE: On Linux, setting SO_RCVBUF disables kernel tcp_moderate_rcvbuf auto-tuning
       and clamps the receive window to net.core.rmem_max (~208 KiB -> 25 MB/s/stream)!
       Leaving Linux auto-tuning active scales tcp_rmem to 6 MiB/stream automatically. */
    int rcvbuf = 4 * 1024 * 1024;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
#endif

    if (connect(fd, (const struct sockaddr *)addr, addr_len) != 0) {
        gcs_set_err(err, err_cap, "connect(%s) failed: %s", tls_sni_host, strerror(errno));
        close(fd);
        return false;
    }
    c->fd = fd;

    if (use_tls) {
        SSL *ssl = g_ssl.SSL_new(g_ssl.shared_ctx);
        if (!ssl) {
            gcs_set_err(err, err_cap, "SSL_new failed");
            conn_close(c);
            return false;
        }
        c->ssl = ssl;
        (void)g_ssl.SSL_set_fd(ssl, fd);
        /* SSL_CTRL_SET_TLSEXT_HOSTNAME = 55, TLSEXT_NAMETYPE_host_name = 0 */
        (void)g_ssl.SSL_ctrl(ssl, 55, 0, (void *)tls_sni_host);
        if (g_ssl.SSL_connect(ssl) != 1) {
            gcs_set_err(err, err_cap, "SSL_connect(%s) failed", tls_sni_host);
            conn_close(c);
            return false;
        }
    }
    return true;
}

static bool conn_write_all(HttpConn *c, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t w = 0;
        if (c->use_tls) {
            int chunk = rem > 1073741824u ? 1073741824 : (int)rem;
            w = (ssize_t)g_ssl.SSL_write(c->ssl, p, chunk);
        } else {
            w = send(c->fd, p, rem, 0);
            if (w < 0 && errno == EINTR) continue;
        }
        if (w <= 0) return false;
        p += (size_t)w;
        rem -= (size_t)w;
    }
    return true;
}

static ssize_t conn_read_some(HttpConn *c, void *buf, size_t cap) {
    if (c->use_tls) {
        int chunk = cap > 1073741824u ? 1073741824 : (int)cap;
        return (ssize_t)g_ssl.SSL_read(c->ssl, buf, chunk);
    }
    for (;;) {
        ssize_t r = recv(c->fd, buf, cap, 0);
        if (r < 0 && errno == EINTR) continue;
        return r;
    }
}

/* Case-insensitive header lookup in NUL-terminated response headers. */
static bool find_header_u64(const char *hdr, const char *name, uint64_t *out_val) {
    size_t nlen = strlen(name);
    const char *p = hdr;
    while (*p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol) break;
        if ((size_t)(eol - p) > nlen + 1 && strncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
            const char *v = p + nlen + 1;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            char *endp = NULL;
            unsigned long long u = strtoull(v, &endp, 10);
            if (endp && endp > v) {
                *out_val = (uint64_t)u;
                return true;
            }
        }
        p = eol + 2;
    }
    return false;
}

/* Parse total size from Content-Range: bytes A-B/TOTAL */
static bool find_content_range_total(const char *hdr, uint64_t *out_total) {
    const char *p = hdr;
    while (*p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol) break;
        if ((size_t)(eol - p) > 14 && strncasecmp(p, "Content-Range:", 14) == 0) {
            const char *slash = (const char *)memchr(p + 14, '/', (size_t)(eol - (p + 14)));
            if (slash && slash + 1 < eol && slash[1] != '*') {
                char *endp = NULL;
                unsigned long long u = strtoull(slash + 1, &endp, 10);
                if (endp && endp > slash + 1) {
                    *out_total = (uint64_t)u;
                    return true;
                }
            }
        }
        p = eol + 2;
    }
    return false;
}

static bool header_connection_close(const char *hdr) {
    const char *p = hdr;
    while (*p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol) break;
        if ((size_t)(eol - p) >= 11 && strncasecmp(p, "Connection:", 11) == 0) {
            const char *v = p + 11;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            if ((size_t)(eol - v) >= 5 && strncasecmp(v, "close", 5) == 0) return true;
        }
        p = eol + 2;
    }
    return false;
}

/* Issue one HTTP/1.1 Range GET on `conn`, writing exact `want_len` bytes into `dst`.
   Sets `*out_peer_closed = true` if server requested Connection: close. */
static bool http_get_exact_range(HttpConn *conn, const ParsedUri *u, const char *bearer_token,
                                 uint64_t start_off, uint64_t want_len, bool keep_alive,
                                 uint8_t *dst, uint64_t *out_total_size, bool *out_peer_closed,
                                 int *out_http_status) {
    if (out_peer_closed) *out_peer_closed = false;
    if (out_http_status) *out_http_status = 0;
    if (want_len == 0) return true;

    char req[4096];
    uint64_t end_incl = start_off + want_len - 1ULL;
    int n = 0;
    if (bearer_token && bearer_token[0]) {
        n = snprintf(req, sizeof(req),
                     "GET %s HTTP/1.1\r\n"
                     "Host: %s\r\n"
                     "Authorization: Bearer %s\r\n"
                     "Range: bytes=%llu-%llu\r\n"
                     "Connection: %s\r\n\r\n",
                     u->path, u->host, bearer_token,
                     (unsigned long long)start_off, (unsigned long long)end_incl,
                     keep_alive ? "keep-alive" : "close");
    } else {
        n = snprintf(req, sizeof(req),
                     "GET %s HTTP/1.1\r\n"
                     "Host: %s\r\n"
                     "Range: bytes=%llu-%llu\r\n"
                     "Connection: %s\r\n\r\n",
                     u->path, u->host,
                     (unsigned long long)start_off, (unsigned long long)end_incl,
                     keep_alive ? "keep-alive" : "close");
    }
    if (n <= 0 || (size_t)n >= sizeof(req)) return false;
    if (!conn_write_all(conn, req, (size_t)n)) return false;

    char hbuf[8192];
    size_t hlen = 0;
    const char *body_start = NULL;
    while (hlen + 1 < sizeof(hbuf)) {
        ssize_t r = conn_read_some(conn, hbuf + hlen, sizeof(hbuf) - 1u - hlen);
        if (r <= 0) return false;
        hlen += (size_t)r;
        hbuf[hlen] = '\0';
        char *sep = strstr(hbuf, "\r\n\r\n");
        if (sep) {
            body_start = sep + 4;
            break;
        }
    }
    if (!body_start) return false;

    size_t hdr_bytes = (size_t)(body_start - hbuf);
    size_t preread = hlen - hdr_bytes;
    hbuf[hdr_bytes - 2] = '\0'; /* keep final \r\n for line scanner */

    int status = 0;
    if (sscanf(hbuf, "HTTP/%*s %d", &status) != 1) return false;
    if (out_http_status) *out_http_status = status;
    if (status != 206 && !(status == 200 && start_off == 0)) return false;

    if (out_total_size) {
        uint64_t tot = 0;
        if (find_content_range_total(hbuf, &tot) ||
            find_header_u64(hbuf, "x-goog-stored-content-length", &tot) ||
            (status == 200 && find_header_u64(hbuf, "Content-Length", &tot))) {
            *out_total_size = tot;
        }
    }
    if (out_peer_closed && (!keep_alive || header_connection_close(hbuf))) {
        *out_peer_closed = true;
    }

    uint64_t clen = want_len;
    if (find_header_u64(hbuf, "Content-Length", &clen) && clen != want_len) {
        /* Allow stat_size probe where caller requested 1 byte on a 0-byte edge? No, shard > 0 */
        return false;
    }

    if (preread > want_len) return false;
    if (preread > 0) memcpy(dst, body_start, preread);
    size_t got = preread;
    while (got < (size_t)want_len) {
        ssize_t r = conn_read_some(conn, dst + got, (size_t)want_len - got);
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

/* ==========================================================================
   Zero-Python GCE Metadata OAuth2 Token & GCS Stat/Parallel Range Fetcher
   ========================================================================== */

PtStatus pt_gcs_fetch_access_token(char *out_token, size_t cap, char *err_buf, size_t err_cap) {
    if (!out_token || cap < 64) return PT_ARGUMENT;
    out_token[0] = '\0';

    const char *env_tok = getenv("OA_GCS_BEARER_TOKEN");
    if (env_tok && env_tok[0]) {
        size_t el = strlen(env_tok);
        while (el > 0 && (env_tok[el - 1] == '\n' || env_tok[el - 1] == '\r' || env_tok[el - 1] == ' ')) el--;
        if (el + 1 > cap) {
            gcs_set_err(err_buf, err_cap, "OA_GCS_BEARER_TOKEN exceeds buffer capacity");
            return PT_ARGUMENT;
        }
        memcpy(out_token, env_tok, el);
        out_token[el] = '\0';
        return PT_OK;
    }

    struct sockaddr_storage ss;
    memset(&ss, 0, sizeof(ss));
    struct sockaddr_in *sin = (struct sockaddr_in *)&ss;
    sin->sin_family = AF_INET;
    sin->sin_port = htons(80);
    (void)inet_pton(AF_INET, "169.254.169.254", &sin->sin_addr);

    HttpConn c;
    if (!conn_open_resolved(&c, &ss, sizeof(*sin), "metadata.google.internal", false, 3, err_buf, err_cap)) {
        return PT_DEVICE;
    }
    const char *req =
        "GET /computeMetadata/v1/instance/service-accounts/default/token HTTP/1.1\r\n"
        "Host: metadata.google.internal\r\n"
        "Metadata-Flavor: Google\r\n"
        "Connection: close\r\n\r\n";
    if (!conn_write_all(&c, req, strlen(req))) {
        conn_close(&c);
        gcs_set_err(err_buf, err_cap, "write to GCE metadata server failed");
        return PT_DEVICE;
    }
    char resp[8192];
    size_t rlen = 0;
    while (rlen + 1 < sizeof(resp)) {
        ssize_t r = conn_read_some(&c, resp + rlen, sizeof(resp) - 1u - rlen);
        if (r <= 0) break;
        rlen += (size_t)r;
    }
    conn_close(&c);
    resp[rlen] = '\0';

    int st = 0;
    if (sscanf(resp, "HTTP/%*s %d", &st) != 1 || st != 200) {
        gcs_set_err(err_buf, err_cap, "GCE metadata token HTTP %d", st);
        return PT_DEVICE;
    }
    const char *key = strstr(resp, "\"access_token\"");
    if (!key) {
        gcs_set_err(err_buf, err_cap, "missing access_token in GCE metadata reply");
        return PT_DEVICE;
    }
    const char *colon = strchr(key + 14, ':');
    const char *q1 = colon ? strchr(colon + 1, '"') : NULL;
    const char *q2 = q1 ? strchr(q1 + 1, '"') : NULL;
    if (!q1 || !q2 || (size_t)(q2 - (q1 + 1)) + 1 > cap) {
        gcs_set_err(err_buf, err_cap, "malformed access_token in GCE metadata reply");
        return PT_DEVICE;
    }
    size_t tlen = (size_t)(q2 - (q1 + 1));
    memcpy(out_token, q1 + 1, tlen);
    out_token[tlen] = '\0';
    return PT_OK;
}

PtStatus pt_gcs_stat_size(const char *uri, const char *bearer_token,
                          uint64_t *out_size, char *err_buf, size_t err_cap) {
    if (!uri || !out_size) return PT_ARGUMENT;
    *out_size = 0;
    ParsedUri u;
    if (!parse_remote_uri(uri, &u, err_buf, err_cap)) return PT_ARGUMENT;

    struct sockaddr_storage addr;
    socklen_t addr_len = 0;
    if (!resolve_endpoint(u.host, u.port, &addr, &addr_len, err_buf, err_cap)) return PT_DEVICE;

    for (int attempt = 0; attempt < 3; attempt++) {
        HttpConn c;
        if (!conn_open_resolved(&c, &addr, addr_len, u.host, u.use_tls, 15, err_buf, err_cap)) {
            continue;
        }
        uint8_t byte0 = 0;
        uint64_t tot = 0;
        int hst = 0;
        bool closed = false;
        bool ok = http_get_exact_range(&c, &u, bearer_token, 0, 1, false, &byte0, &tot, &closed, &hst);
        conn_close(&c);
        if (ok && tot > 0) {
            *out_size = tot;
            return PT_OK;
        }
        gcs_set_err(err_buf, err_cap, "stat_size(%s) HTTP %d (tot=%llu)", uri, hst, (unsigned long long)tot);
    }
    return PT_DEVICE;
}

typedef struct {
    ParsedUri u;
    struct sockaddr_storage addrs[16];
    socklen_t addr_lens[16];
    size_t num_addrs;
    const char *bearer_token;
    uint64_t base_offset;
    uint64_t total_bytes;
    uint64_t chunk_size;
    size_t   num_chunks;
    uint8_t *dst_buf;
    uint8_t (*chunk_digests)[32];

    pthread_mutex_t mu;
    size_t next_worker_id;
    size_t next_chunk;
    int    failed;
    char   first_err[256];
} GcsRangeJob;

static void *gcs_range_worker(void *arg) {
    GcsRangeJob *job = (GcsRangeJob *)arg;
    HttpConn conn = { -1, false, NULL };
    pthread_mutex_lock(&job->mu);
    size_t wid = job->next_worker_id++;
    pthread_mutex_unlock(&job->mu);

    for (;;) {
        pthread_mutex_lock(&job->mu);
        if (job->failed || job->next_chunk >= job->num_chunks) {
            pthread_mutex_unlock(&job->mu);
            break;
        }
        size_t ci = job->next_chunk++;
        pthread_mutex_unlock(&job->mu);

        uint64_t rel_off = (uint64_t)ci * job->chunk_size;
        uint64_t rem = job->total_bytes - rel_off;
        uint64_t clen = rem < job->chunk_size ? rem : job->chunk_size;
        uint8_t *dst = job->dst_buf + rel_off;

        bool chunk_ok = false;
        int last_status = 0;
        char c_err[192] = {0};

        for (int attempt = 0; attempt < 4; attempt++) {
            if (conn.fd < 0) {
                size_t ai = (wid + (size_t)attempt) % job->num_addrs;
                if (!conn_open_resolved(&conn, &job->addrs[ai], job->addr_lens[ai],
                                        job->u.host, job->u.use_tls, 30, c_err, sizeof(c_err))) {
                    struct timespec ts = {0, 50000000L * (attempt + 1)};
                    nanosleep(&ts, NULL);
                    continue;
                }
            }
            bool peer_closed = false;
            if (http_get_exact_range(&conn, &job->u, job->bearer_token,
                                     job->base_offset + rel_off, clen, true,
                                     dst, NULL, &peer_closed, &last_status)) {
                if (peer_closed) conn_close(&conn);
                chunk_ok = true;
                break;
            }
            conn_close(&conn);
            struct timespec ts = {0, 50000000L * (attempt + 1)};
            nanosleep(&ts, NULL);
        }

        if (!chunk_ok) {
            pthread_mutex_lock(&job->mu);
            if (!job->failed) {
                job->failed = 1;
                snprintf(job->first_err, sizeof(job->first_err),
                         "Range %llu..%llu failed (HTTP %d, %s)",
                         (unsigned long long)(job->base_offset + rel_off),
                         (unsigned long long)(job->base_offset + rel_off + clen - 1ULL),
                         last_status, c_err[0] ? c_err : "short read");
            }
            pthread_mutex_unlock(&job->mu);
            break;
        }

        if (job->chunk_digests) {
            pt_sha256_bytes(dst, (size_t)clen, job->chunk_digests[ci]);
        }
    }

    conn_close(&conn);
    return NULL;
}

PtStatus pt_gcs_fetch_range_parallel(const char *uri,
                                     const char *bearer_token,
                                     uint64_t file_offset,
                                     uint64_t num_bytes,
                                     int num_threads,
                                     uint8_t *dst_buf,
                                     uint8_t *out_chunk_sha256_32,
                                     char *err_buf, size_t err_cap) {
    if (!uri || !dst_buf) return PT_ARGUMENT;
    if (num_bytes == 0) {
        if (out_chunk_sha256_32) pt_sha256_bytes("", 0, out_chunk_sha256_32);
        return PT_OK;
    }

    GcsRangeJob job;
    memset(&job, 0, sizeof(job));
    if (!parse_remote_uri(uri, &job.u, err_buf, err_cap)) return PT_ARGUMENT;
    job.num_addrs = resolve_endpoints(job.u.host, job.u.port, job.addrs, job.addr_lens, 16, err_buf, err_cap);
    if (job.num_addrs == 0) {
        return PT_DEVICE;
    }

    /* Choose 32 MiB chunks for >= 512 MiB, 16 MiB for >= 128 MiB, 2 MiB medium, 256 KiB small */
    uint64_t csz = 32ULL * 1024ULL * 1024ULL;
    if (num_bytes < 4ULL * 1024ULL * 1024ULL) csz = 256ULL * 1024ULL;
    else if (num_bytes < 128ULL * 1024ULL * 1024ULL) csz = 2ULL * 1024ULL * 1024ULL;
    else if (num_bytes < 512ULL * 1024ULL * 1024ULL) csz = 16ULL * 1024ULL * 1024ULL;

    job.bearer_token = bearer_token;
    job.base_offset = file_offset;
    job.total_bytes = num_bytes;
    job.chunk_size = csz;
    job.num_chunks = (size_t)((num_bytes + csz - 1ULL) / csz);
    job.dst_buf = dst_buf;
    pthread_mutex_init(&job.mu, NULL);

    if (out_chunk_sha256_32) {
        job.chunk_digests = (uint8_t (*)[32])calloc(job.num_chunks, 32u);
        if (!job.chunk_digests) {
            pthread_mutex_destroy(&job.mu);
            return PT_MEMORY;
        }
    }

    int nth = num_threads < 1 ? 1 : (num_threads > 64 ? 64 : num_threads);
    if ((size_t)nth > job.num_chunks) nth = (int)job.num_chunks;

    pthread_t ths[64];
    int spawned = 0;
    for (int i = 0; i < nth; i++) {
        if (pthread_create(&ths[i], NULL, gcs_range_worker, &job) == 0) {
            spawned++;
        } else {
            break;
        }
    }
    if (spawned == 0) {
        gcs_range_worker(&job);
    } else {
        for (int i = 0; i < spawned; i++) pthread_join(ths[i], NULL);
    }
    pthread_mutex_destroy(&job.mu);

    if (job.failed) {
        free(job.chunk_digests);
        gcs_set_err(err_buf, err_cap, "%s: %s", uri, job.first_err);
        return PT_DEVICE;
    }

    if (out_chunk_sha256_32) {
        if (job.num_chunks == 1) {
            memcpy(out_chunk_sha256_32, job.chunk_digests[0], 32);
        } else {
            pt_sha256_bytes(job.chunk_digests, job.num_chunks * 32u, out_chunk_sha256_32);
        }
        free(job.chunk_digests);
    }
    return PT_OK;
}

PtStatus pt_gcs_fetch_object_alloc(const char *uri,
                                   const char *bearer_token,
                                   int num_threads,
                                   uint8_t **out_buf,
                                   size_t *out_len,
                                   char *err_buf, size_t err_cap) {
    if (!uri || !out_buf || !out_len) return PT_ARGUMENT;
    *out_buf = NULL;
    *out_len = 0;
    uint64_t sz = 0;
    PtStatus st = pt_gcs_stat_size(uri, bearer_token, &sz, err_buf, err_cap);
    if (st != PT_OK) return st;
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) {
        gcs_set_err(err_buf, err_cap, "OOM allocating %llu bytes for %s", (unsigned long long)sz, uri);
        return PT_MEMORY;
    }
    st = pt_gcs_fetch_range_parallel(uri, bearer_token, 0, sz, num_threads, buf, NULL, err_buf, err_cap);
    if (st != PT_OK) {
        free(buf);
        return st;
    }
    buf[sz] = '\0';
    *out_buf = buf;
    *out_len = (size_t)sz;
    return PT_OK;
}

/* ==========================================================================
   Warm-Pylon BEP 52 Verified Peer Range Seeder & Embedded Range Server
   ========================================================================== */

typedef struct {
    const char *origin_uri;
    const char *origin_bearer;
    uint64_t file_bytes;
    int64_t  piece_len;
    const PtSwarmPeerDesc *peers;
    size_t   num_peers;
    const PtPeerSeedAuthorityOps *ops;

    size_t   num_tasks;
    const int     *task_peer;
    const int64_t *task_pstart;
    const int64_t *task_pcnt;
    const int64_t *task_bstart;
    const int64_t *task_bend;

    uint8_t *dst_buf;
    uint8_t *piece_hashes32;
    bool    *piece_done;

    pthread_mutex_t mu;
    size_t   next_task;
    uint64_t bad_peer_mask;
    uint64_t peer_bytes;
    uint64_t origin_bytes;
    bool     origin_failed;
    char     origin_err[256];
} SwarmPassCtx;

static void *swarm_pass_worker(void *arg) {
    SwarmPassCtx *ctx = (SwarmPassCtx *)arg;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        if (ctx->origin_failed || ctx->next_task >= ctx->num_tasks) {
            pthread_mutex_unlock(&ctx->mu);
            break;
        }
        size_t ti = ctx->next_task++;
        pthread_mutex_unlock(&ctx->mu);

        int64_t p0 = ctx->task_pstart[ti];
        int64_t pc = ctx->task_pcnt[ti];
        bool all_done = true;
        for (int64_t k = 0; k < pc; k++) {
            if (!ctx->piece_done[p0 + k]) { all_done = false; break; }
        }
        if (all_done) continue;

        int pidx = ctx->task_peer[ti];
        const char *url = (pidx >= 0 && (size_t)pidx < ctx->num_peers)
                              ? ctx->peers[pidx].base_url
                              : ctx->origin_uri;
        const char *tok = (pidx >= 0) ? NULL : ctx->origin_bearer;
        uint64_t b0 = (uint64_t)ctx->task_bstart[ti];
        uint64_t nb = (uint64_t)(ctx->task_bend[ti] - ctx->task_bstart[ti] + 1LL);

        char lerr[192] = {0};
        PtStatus st = pt_gcs_fetch_range_parallel(url, tok, b0, nb, 1, ctx->dst_buf + b0, NULL, lerr, sizeof(lerr));
        if (st != PT_OK) {
            pthread_mutex_lock(&ctx->mu);
            if (pidx >= 0) {
                ctx->bad_peer_mask |= (1ULL << (unsigned)pidx);
            } else {
                ctx->origin_failed = true;
                snprintf(ctx->origin_err, sizeof(ctx->origin_err), "%s", lerr);
            }
            pthread_mutex_unlock(&ctx->mu);
            continue;
        }

        /* Hash each piece on the fly via Coax #authority ps_hash_piece! */
        bool hash_ok = true;
        for (int64_t k = 0; k < pc; k++) {
            int64_t pi = p0 + k;
            uint64_t ps = (uint64_t)pi * (uint64_t)ctx->piece_len;
            uint64_t pe = ps + (uint64_t)ctx->piece_len;
            if (pe > ctx->file_bytes) pe = ctx->file_bytes;
            if (ctx->ops->hash_piece(ctx->dst_buf + ps, (size_t)(pe - ps), ctx->piece_len,
                                     ctx->piece_hashes32 + (size_t)pi * 32u) != 0) {
                hash_ok = false;
                break;
            }
        }
        if (!hash_ok) {
            pthread_mutex_lock(&ctx->mu);
            if (pidx >= 0) ctx->bad_peer_mask |= (1ULL << (unsigned)pidx);
            else {
                ctx->origin_failed = true;
                snprintf(ctx->origin_err, sizeof(ctx->origin_err), "ps_hash_piece failed on origin stream");
            }
            pthread_mutex_unlock(&ctx->mu);
            continue;
        }

        pthread_mutex_lock(&ctx->mu);
        for (int64_t k = 0; k < pc; k++) ctx->piece_done[p0 + k] = true;
        if (pidx >= 0) ctx->peer_bytes += nb;
        else ctx->origin_bytes += nb;
        pthread_mutex_unlock(&ctx->mu);
    }
    return NULL;
}

PtStatus pt_peer_seed_fetch_verified(const char *origin_uri,
                                     const char *origin_bearer_token,
                                     uint64_t file_bytes,
                                     int64_t piece_length,
                                     const uint8_t expected_pieces_root32[32],
                                     const PtSwarmPeerDesc *peers,
                                     size_t num_peers,
                                     const PtPeerSeedAuthorityOps *auth_ops,
                                     int num_threads,
                                     uint8_t *dst_buf,
                                     uint64_t *out_peer_bytes,
                                     uint64_t *out_origin_bytes,
                                     uint64_t *out_quarantined_mask,
                                     char *err_buf, size_t err_cap) {
    if (out_peer_bytes) *out_peer_bytes = 0;
    if (out_origin_bytes) *out_origin_bytes = 0;
    if (out_quarantined_mask) *out_quarantined_mask = 0;
    if (!origin_uri || !expected_pieces_root32 || !auth_ops || !dst_buf ||
        file_bytes == 0 || piece_length < 16384 || num_peers > 64) {
        return PT_ARGUMENT;
    }

    size_t n_pieces = (size_t)((file_bytes - 1ULL) / (uint64_t)piece_length + 1ULL);
    int64_t grp = 4;
    if (n_pieces > 4096) grp = 16;
    size_t cap_tasks = (n_pieces + (size_t)grp - 1u) / (size_t)grp + 4u;

    uint8_t *phashes = (uint8_t *)calloc(n_pieces, 32u);
    bool *pdone = (bool *)calloc(n_pieces, sizeof(bool));
    int *t_peer = (int *)calloc(cap_tasks, sizeof(int));
    int64_t *t_ps = (int64_t *)calloc(cap_tasks, sizeof(int64_t));
    int64_t *t_pc = (int64_t *)calloc(cap_tasks, sizeof(int64_t));
    int64_t *t_b0 = (int64_t *)calloc(cap_tasks, sizeof(int64_t));
    int64_t *t_b1 = (int64_t *)calloc(cap_tasks, sizeof(int64_t));

    if (!phashes || !pdone || !t_peer || !t_ps || !t_pc || !t_b0 || !t_b1) {
        free(phashes); free(pdone); free(t_peer); free(t_ps); free(t_pc); free(t_b0); free(t_b1);
        return PT_MEMORY;
    }

    uint64_t failed_mask = 0;
    uint64_t total_peer_b = 0, total_orig_b = 0;
    PtStatus final_st = PT_DEVICE;

    /* At most num_peers + 2 passes: if a peer fails TCP or serves corrupt bytes that fail
       ps_verify_file_pieces, quarantine the participating peer(s) and re-fetch cleanly from
       remaining warm peers or origin! */
    for (size_t round = 0; round <= num_peers + 1u; round++) {
        size_t n_tasks = 0;
        if (auth_ops->plan_ranges((int64_t)file_bytes, piece_length, grp, peers, num_peers,
                                  failed_mask, t_peer, t_ps, t_pc, t_b0, t_b1,
                                  cap_tasks, &n_tasks) != 0 || n_tasks == 0) {
            gcs_set_err(err_buf, err_cap, "ps_plan_peer_ranges refused configuration");
            final_st = PT_ARGUMENT;
            break;
        }

        SwarmPassCtx pass;
        memset(&pass, 0, sizeof(pass));
        pass.origin_uri = origin_uri;
        pass.origin_bearer = origin_bearer_token;
        pass.file_bytes = file_bytes;
        pass.piece_len = piece_length;
        pass.peers = peers;
        pass.num_peers = num_peers;
        pass.ops = auth_ops;
        pass.num_tasks = n_tasks;
        pass.task_peer = t_peer;
        pass.task_pstart = t_ps;
        pass.task_pcnt = t_pc;
        pass.task_bstart = t_b0;
        pass.task_bend = t_b1;
        pass.dst_buf = dst_buf;
        pass.piece_hashes32 = phashes;
        pass.piece_done = pdone;
        pass.bad_peer_mask = failed_mask;
        pthread_mutex_init(&pass.mu, NULL);

        int nth = num_threads < 1 ? 1 : (num_threads > 32 ? 32 : num_threads);
        if ((size_t)nth > n_tasks) nth = (int)n_tasks;
        pthread_t ths[32];
        int spawned = 0;
        for (int i = 0; i < nth; i++) {
            if (pthread_create(&ths[i], NULL, swarm_pass_worker, &pass) == 0) spawned++;
            else break;
        }
        if (spawned == 0) swarm_pass_worker(&pass);
        else {
            for (int i = 0; i < spawned; i++) pthread_join(ths[i], NULL);
        }
        pthread_mutex_destroy(&pass.mu);

        total_peer_b += pass.peer_bytes;
        total_orig_b += pass.origin_bytes;
        failed_mask |= pass.bad_peer_mask;

        if (pass.origin_failed) {
            gcs_set_err(err_buf, err_cap, "origin fallback failed: %s", pass.origin_err);
            final_st = PT_DEVICE;
            break;
        }

        bool complete = true;
        for (size_t p = 0; p < n_pieces; p++) {
            if (!pdone[p]) { complete = false; break; }
        }
        if (!complete) continue;

        /* Verify BEP 52 Merkle pieces_root via Coax #authority ps_verify_file_pieces! */
        if (auth_ops->verify_file_pieces(phashes, n_pieces * 32u, (int64_t)file_bytes,
                                         piece_length, expected_pieces_root32) == 0) {
            final_st = PT_OK;
            break;
        }

        /* Corrupt bytes detected! Quarantine peers used in this pass, invalidate their pieces,
           and re-fetch from remaining warm peers / origin! */
        uint64_t used_peers = 0;
        for (size_t ti = 0; ti < n_tasks; ti++) {
            if (t_peer[ti] >= 0) {
                used_peers |= (1ULL << (unsigned)t_peer[ti]);
                for (int64_t k = 0; k < t_pc[ti]; k++) pdone[t_ps[ti] + k] = false;
            }
        }
        if (used_peers == 0) {
            /* Even origin failed BEP 52 pieces_root verification! Fail closed immediately! */
            gcs_set_err(err_buf, err_cap, "BEP 52 pieces_root digest mismatch from origin");
            final_st = PT_ARGUMENT;
            break;
        }
        failed_mask |= used_peers;
    }

    if (final_st != PT_OK) {
        /* Fail closed: never leave unverified bytes in caller's buffer */
        memset(dst_buf, 0, (size_t)file_bytes);
    } else {
        if (out_peer_bytes) *out_peer_bytes = total_peer_b;
        if (out_origin_bytes) *out_origin_bytes = total_orig_b;
    }
    if (out_quarantined_mask) *out_quarantined_mask = failed_mask;

    free(phashes); free(pdone); free(t_peer); free(t_ps); free(t_pc); free(t_b0); free(t_b1);
    return final_st;
}

bool pt_peer_seed_serve_http_range(int client_fd,
                                   const char *raw_req_headers,
                                   const uint8_t *shard_data,
                                   size_t shard_len) {
    if (client_fd < 0 || !raw_req_headers || !shard_data || shard_len == 0) return false;
    uint64_t start = 0, end_incl = (uint64_t)shard_len - 1ULL;
    bool is_partial = false;

    const char *p = raw_req_headers;
    while (*p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol) break;
        if ((size_t)(eol - p) > 6 && strncasecmp(p, "Range:", 6) == 0) {
            const char *eq = (const char *)memchr(p + 6, '=', (size_t)(eol - (p + 6)));
            if (eq && eq + 1 < eol) {
                char *dash = NULL;
                unsigned long long a = strtoull(eq + 1, &dash, 10);
                if (dash && *dash == '-') {
                    unsigned long long b = (dash + 1 < eol && isdigit((unsigned char)dash[1]))
                                               ? strtoull(dash + 1, NULL, 10)
                                               : ((unsigned long long)shard_len - 1ULL);
                    if (a < shard_len && b < shard_len && a <= b) {
                        start = (uint64_t)a;
                        end_incl = (uint64_t)b;
                        is_partial = true;
                    } else {
                        const char *r416 = "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        (void)send(client_fd, r416, strlen(r416), 0);
                        return false;
                    }
                }
            }
            break;
        }
        p = eol + 2;
    }

    uint64_t clen = end_incl - start + 1ULL;
    char hdr[512];
    int hn = 0;
    if (is_partial) {
        hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 206 Partial Content\r\n"
                      "Content-Type: application/octet-stream\r\n"
                      "Accept-Ranges: bytes\r\n"
                      "Content-Range: bytes %llu-%llu/%llu\r\n"
                      "Content-Length: %llu\r\n"
                      "Connection: keep-alive\r\n\r\n",
                      (unsigned long long)start, (unsigned long long)end_incl,
                      (unsigned long long)shard_len, (unsigned long long)clen);
    } else {
        hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 200 OK\r\n"
                      "Content-Type: application/octet-stream\r\n"
                      "Accept-Ranges: bytes\r\n"
                      "Content-Length: %llu\r\n"
                      "Connection: keep-alive\r\n\r\n",
                      (unsigned long long)clen);
    }
    if (hn <= 0) return false;

    HttpConn c = { client_fd, false, NULL };
    return conn_write_all(&c, hdr, (size_t)hn) &&
           conn_write_all(&c, shard_data + start, (size_t)clen);
}
