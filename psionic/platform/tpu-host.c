/* Firm reason: 5 (thin C11 dlopen("libtpu.so") OpenXLA PJRT C API runtime host;
   holds no ML arithmetic, sharding policy, or scheduling decisions — Coax owns
   placement, admission, and StableHLO emission in psionic/lib/tpu/). */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#include "tpu-host.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#elif defined(__APPLE__)
#include <malloc/malloc.h>
#include <sys/sysctl.h>
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#define PT_API_HAS(api, field) \
    ((api) != NULL && \
     (api)->struct_size >= offsetof(PJRT_Api, field) + sizeof((api)->field) && \
     (api)->field != NULL)

static struct {
    void *lib;
    const PJRT_Api *api;
    const PJRT_Layouts_Extension *layouts_ext;
    PJRT_Client *client;
    PJRT_Device *const *devices;
    size_t num_devices;
    PJRT_Device *const *addressable_devices;
    size_t num_addressable_devices;
    int ready;
    int node_id;
    int num_nodes;
    char coord_host[128];
    int coord_port;
    char library_path[512];
    char platform_name[64];
    char platform_version[256];
    char device_kind[128];
    char log[16384];
} g_tpu;

/* ---- Minimal Multi-Host TCP Key-Value Store (for 2-host v5p-16 PJRT) ---- */

typedef struct PtKvEntry {
    char *key;
    size_t key_len;
    uint8_t *val;
    size_t val_len;
    struct PtKvEntry *next;
} PtKvEntry;

static struct {
    int listen_fd;
    pthread_t thread;
    int thread_running;
    volatile int stop;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    PtKvEntry *head;
} g_kv = { -1, (pthread_t)0, 0, 0, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, NULL };

static void pt_note(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_tpu.log, sizeof g_tpu.log, fmt, ap);
    va_end(ap);
}

const char *pt_log(void) { return g_tpu.log; }

double pt_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static void pt_copy_str(char *dst, size_t cap, const char *src, size_t len) {
    if (!dst || cap == 0) return;
    if (!src || len == 0) {
        dst[0] = '\0';
        return;
    }
    size_t n = len < cap - 1 ? len : cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

/* ---- TCP KV Store Wire Helpers ----
   Request:  [op:1 ('P'=put, 'G'=get, 'T'=try_get)] [timeout_ms:u32_le] [klen:u32_le] [vlen:u32_le] [key] [val]
   Response: [status:1 (0=ok, 1=not_found, 2=err)] [vlen:u32_le] [val] */

static bool kv_write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        p += (size_t)w;
        n -= (size_t)w;
    }
    return true;
}

static bool kv_read_all(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        ssize_t r = recv(fd, p, n, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        p += (size_t)r;
        n -= (size_t)r;
    }
    return true;
}

static PtKvEntry *kv_find_locked(const char *key, size_t key_len) {
    for (PtKvEntry *e = g_kv.head; e != NULL; e = e->next) {
        if (e->key_len == key_len && memcmp(e->key, key, key_len) == 0) return e;
    }
    return NULL;
}

static bool kv_put_local(const char *key, size_t key_len, const uint8_t *val, size_t val_len) {
    uint8_t *vc = (uint8_t *)malloc(val_len ? val_len : 1);
    if (!vc) return false;
    if (val_len > 0) memcpy(vc, val, val_len);

    pthread_mutex_lock(&g_kv.mu);
    PtKvEntry *e = kv_find_locked(key, key_len);
    if (e) {
        free(e->val);
        e->val = vc;
        e->val_len = val_len;
        pthread_cond_broadcast(&g_kv.cv);
        pthread_mutex_unlock(&g_kv.mu);
        return true;
    }
    char *kc = (char *)malloc(key_len + 1);
    e = (PtKvEntry *)calloc(1, sizeof *e);
    if (!kc || !e) {
        free(kc);
        free(e);
        free(vc);
        pthread_mutex_unlock(&g_kv.mu);
        return false;
    }
    memcpy(kc, key, key_len);
    kc[key_len] = '\0';
    e->key = kc;
    e->key_len = key_len;
    e->val = vc;
    e->val_len = val_len;
    e->next = g_kv.head;
    g_kv.head = e;
    pthread_cond_broadcast(&g_kv.cv);
    pthread_mutex_unlock(&g_kv.mu);
    return true;
}

static int kv_get_local(const char *key, size_t key_len, int timeout_ms,
                        bool wait_if_missing, uint8_t **out_val, size_t *out_len) {
    *out_val = NULL;
    *out_len = 0;
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    if (timeout_ms < 0) timeout_ms = 60000;
    deadline.tv_sec += timeout_ms / 1000;
    deadline.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (deadline.tv_nsec >= 1000000000L) {
        deadline.tv_sec += 1;
        deadline.tv_nsec -= 1000000000L;
    }

    pthread_mutex_lock(&g_kv.mu);
    PtKvEntry *e = kv_find_locked(key, key_len);
    while (!e && wait_if_missing && !g_kv.stop) {
        int rc = pthread_cond_timedwait(&g_kv.cv, &g_kv.mu, &deadline);
        e = kv_find_locked(key, key_len);
        if (e || rc == ETIMEDOUT) break;
    }
    if (!e) {
        pthread_mutex_unlock(&g_kv.mu);
        return 1; /* not found */
    }
    uint8_t *copy = (uint8_t *)malloc(e->val_len ? e->val_len : 1);
    if (!copy) {
        pthread_mutex_unlock(&g_kv.mu);
        return 2;
    }
    if (e->val_len > 0) memcpy(copy, e->val, e->val_len);
    *out_val = copy;
    *out_len = e->val_len;
    pthread_mutex_unlock(&g_kv.mu);
    return 0;
}

typedef struct {
    int cfd;
} KvConnArg;

static void *kv_conn_worker(void *arg_p) {
    KvConnArg *ca = (KvConnArg *)arg_p;
    int cfd = ca->cfd;
    free(ca);

    uint8_t hdr[13];
    if (!kv_read_all(cfd, hdr, sizeof hdr)) {
        close(cfd);
        return NULL;
    }
    uint8_t op = hdr[0];
    uint32_t timeout_ms = 0, klen = 0, vlen = 0;
    memcpy(&timeout_ms, hdr + 1, 4);
    memcpy(&klen, hdr + 5, 4);
    memcpy(&vlen, hdr + 9, 4);
    if (klen == 0 || klen > (1024u * 1024u) || vlen > (64u * 1024u * 1024u)) {
        close(cfd);
        return NULL;
    }
    char *key = (char *)malloc((size_t)klen + 1);
    uint8_t *val = vlen > 0 ? (uint8_t *)malloc(vlen) : NULL;
    if (!key || (vlen > 0 && !val)) {
        free(key);
        free(val);
        close(cfd);
        return NULL;
    }
    if (!kv_read_all(cfd, key, klen) || (vlen > 0 && !kv_read_all(cfd, val, vlen))) {
        free(key);
        free(val);
        close(cfd);
        return NULL;
    }
    key[klen] = '\0';

    uint8_t resp_hdr[5] = {2, 0, 0, 0, 0};
    if (op == 'P') {
        resp_hdr[0] = kv_put_local(key, klen, val, vlen) ? 0 : 2;
        (void)kv_write_all(cfd, resp_hdr, sizeof resp_hdr);
    } else if (op == 'G' || op == 'T') {
        uint8_t *out_v = NULL;
        size_t out_n = 0;
        int st = kv_get_local(key, klen, (int)timeout_ms, op == 'G', &out_v, &out_n);
        resp_hdr[0] = (uint8_t)st;
        uint32_t out_u32 = (uint32_t)out_n;
        memcpy(resp_hdr + 1, &out_u32, 4);
        if (kv_write_all(cfd, resp_hdr, sizeof resp_hdr) && st == 0 && out_n > 0) {
            (void)kv_write_all(cfd, out_v, out_n);
        }
        free(out_v);
    }
    free(key);
    free(val);
    close(cfd);
    return NULL;
}

static void *kv_server_loop(void *unused) {
    (void)unused;
    while (!g_kv.stop) {
        int cfd = accept(g_kv.listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int one = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        KvConnArg *ca = (KvConnArg *)malloc(sizeof *ca);
        if (!ca) {
            close(cfd);
            continue;
        }
        ca->cfd = cfd;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        (void)pthread_attr_setstacksize(&attr, 256u * 1024u);
        if (pthread_create(&th, &attr, kv_conn_worker, ca) != 0) {
            free(ca);
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }
    return NULL;
}

static PtStatus kv_start_server(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        pt_note("kv socket() failed: %s", strerror(errno));
        return PT_DEVICE;
    }
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof opt);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons((uint16_t)port);
    if (bind(fd, (struct sockaddr *)&addr, sizeof addr) < 0 || listen(fd, 512) < 0) {
        pt_note("kv bind/listen(:%d) failed: %s", port, strerror(errno));
        close(fd);
        return PT_DEVICE;
    }
    g_kv.listen_fd = fd;
    g_kv.stop = 0;
    if (pthread_create(&g_kv.thread, NULL, kv_server_loop, NULL) != 0) {
        close(fd);
        g_kv.listen_fd = -1;
        pt_note("kv pthread_create failed");
        return PT_DEVICE;
    }
    g_kv.thread_running = 1;
    return PT_OK;
}

static void kv_stop_and_clear(void) {
    pthread_mutex_lock(&g_kv.mu);
    g_kv.stop = 1;
    pthread_cond_broadcast(&g_kv.cv);
    pthread_mutex_unlock(&g_kv.mu);

    if (g_kv.listen_fd >= 0) {
        shutdown(g_kv.listen_fd, SHUT_RDWR);
        close(g_kv.listen_fd);
        g_kv.listen_fd = -1;
    }
    if (g_kv.thread_running) {
        pthread_join(g_kv.thread, NULL);
        g_kv.thread_running = 0;
    }
    pthread_mutex_lock(&g_kv.mu);
    PtKvEntry *e = g_kv.head;
    g_kv.head = NULL;
    pthread_mutex_unlock(&g_kv.mu);
    while (e) {
        PtKvEntry *nxt = e->next;
        free(e->key);
        free(e->val);
        free(e);
        e = nxt;
    }
}

static int kv_connect_coord(int wait_ms) {
    double deadline = pt_seconds() + (double)(wait_ms > 0 ? wait_ms : 10000) * 1e-3;
    for (;;) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof addr);
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)g_tpu.coord_port);
        if (inet_pton(AF_INET, g_tpu.coord_host, &addr.sin_addr) <= 0) {
            close(fd);
            return -1;
        }
        if (connect(fd, (struct sockaddr *)&addr, sizeof addr) == 0) {
            return fd;
        }
        close(fd);
        if (pt_seconds() >= deadline) return -1;
        struct timespec ts = {0, 20000000L}; /* 20ms backoff while node 0 boots */
        nanosleep(&ts, NULL);
    }
}

static int kv_rpc(uint8_t op, const char *key, size_t klen, const uint8_t *val, size_t vlen,
                  int timeout_ms, uint8_t **out_val, size_t *out_len) {
    if (g_tpu.num_nodes <= 1 || g_tpu.node_id == 0) {
        if (op == 'P') return kv_put_local(key, klen, val, vlen) ? 0 : 2;
        return kv_get_local(key, klen, timeout_ms, op == 'G', out_val, out_len);
    }
    int fd = kv_connect_coord(timeout_ms > 0 ? timeout_ms : 30000);
    if (fd < 0) return 2;
    uint8_t hdr[13];
    hdr[0] = op;
    uint32_t t_u32 = (uint32_t)(timeout_ms > 0 ? timeout_ms : 60000);
    uint32_t k_u32 = (uint32_t)klen;
    uint32_t v_u32 = (uint32_t)vlen;
    memcpy(hdr + 1, &t_u32, 4);
    memcpy(hdr + 5, &k_u32, 4);
    memcpy(hdr + 9, &v_u32, 4);

    bool ok = kv_write_all(fd, hdr, sizeof hdr) && kv_write_all(fd, key, klen);
    if (ok && vlen > 0) ok = kv_write_all(fd, val, vlen);
    uint8_t rhdr[5] = {2, 0, 0, 0, 0};
    if (!ok || !kv_read_all(fd, rhdr, sizeof rhdr)) {
        close(fd);
        return 2;
    }
    uint32_t out_u32 = 0;
    memcpy(&out_u32, rhdr + 1, 4);
    if (rhdr[0] == 0 && out_val && out_len) {
        uint8_t *buf = (uint8_t *)malloc(out_u32 ? out_u32 : 1);
        if (!buf || (out_u32 > 0 && !kv_read_all(fd, buf, out_u32))) {
            free(buf);
            close(fd);
            return 2;
        }
        *out_val = buf;
        *out_len = out_u32;
    }
    close(fd);
    return (int)rhdr[0];
}

static void pjrt_kv_value_deleter(char *value) {
    free(value);
}

static PJRT_Error *pjrt_kv_get_cb(PJRT_KeyValueGetCallback_Args *args) {
    uint8_t *val = NULL;
    size_t len = 0;
    int st = kv_rpc('G', args->key, args->key_size, NULL, 0, args->timeout_in_ms, &val, &len);
    if (st != 0) {
        const char *msg = (st == 1) ? "kv key not found" : "kv get transport error";
        PJRT_Error_Code code = (st == 1) ? PJRT_Error_Code_NOT_FOUND : PJRT_Error_Code_UNAVAILABLE;
        return args->callback_error ? (*args->callback_error)(code, msg, strlen(msg)) : NULL;
    }
    args->value = (char *)val;
    args->value_size = len;
    args->value_deleter_callback = pjrt_kv_value_deleter;
    return NULL;
}

static PJRT_Error *pjrt_kv_try_get_cb(PJRT_KeyValueTryGetCallback_Args *args) {
    uint8_t *val = NULL;
    size_t len = 0;
    int st = kv_rpc('T', args->key, args->key_size, NULL, 0, 2000, &val, &len);
    if (st != 0) {
        const char *msg = (st == 1) ? "kv key not found" : "kv try_get transport error";
        PJRT_Error_Code code = (st == 1) ? PJRT_Error_Code_NOT_FOUND : PJRT_Error_Code_UNAVAILABLE;
        return args->callback_error ? (*args->callback_error)(code, msg, strlen(msg)) : NULL;
    }
    args->value = (char *)val;
    args->value_size = len;
    args->value_deleter_callback = pjrt_kv_value_deleter;
    return NULL;
}

static PJRT_Error *pjrt_kv_put_cb(PJRT_KeyValuePutCallback_Args *args) {
    int st = kv_rpc('P', args->key, args->key_size, (const uint8_t *)args->value, args->value_size, 30000, NULL, NULL);
    if (st != 0) {
        const char *msg = "kv put transport error";
        return args->callback_error ? (*args->callback_error)(PJRT_Error_Code_UNAVAILABLE, msg, strlen(msg)) : NULL;
    }
    return NULL;
}

PtStatus pt_coord_put(const char *key, const void *val, size_t val_len) {
    if (!key || !*key || (val_len > 0 && !val)) return PT_ARGUMENT;
    return kv_rpc('P', key, strlen(key), (const uint8_t *)val, val_len, 30000, NULL, NULL) == 0
               ? PT_OK
               : PT_DEVICE;
}

PtStatus pt_coord_get(const char *key, int timeout_ms, void **out_val, size_t *out_len) {
    if (!key || !*key || !out_val || !out_len) return PT_ARGUMENT;
    uint8_t *v = NULL;
    size_t n = 0;
    int st = kv_rpc('G', key, strlen(key), NULL, 0, timeout_ms, &v, &n);
    if (st != 0) return PT_DEVICE;
    *out_val = v;
    *out_len = n;
    return PT_OK;
}

/* ---- XLA Textual Layout Parser ---- */

PtStatus pt_parse_xla_layout_string(const char *str, size_t len, PtMemoryLayout *out) {
    if (!str || !out) return PT_ARGUMENT;
    memset(out, 0, sizeof *out);
    if (len == 0) len = strlen(str);
    while (len > 0 && isspace((unsigned char)str[0])) { str++; len--; }
    while (len > 0 && isspace((unsigned char)str[len - 1])) { len--; }
    if (len < 2 || str[0] != '{') return PT_ARGUMENT;
    const char *end = str + len;
    const char *close = (const char *)memchr(str, '}', len);
    if (!close) return PT_ARGUMENT;

    pt_copy_str(out->serialized, sizeof out->serialized, str, (size_t)(close - str + 1));

    const char *p = str + 1;
    while (p < close && isspace((unsigned char)*p)) p++;

    /* Parse minor_to_major list before ':' or '}' */
    if (p < close && *p != ':' && *p != '}') {
        for (;;) {
            if (out->minor_to_major_size >= PT_MAX_LAYOUT_DIMS) return PT_ARGUMENT;
            char *ep = NULL;
            long long v = strtoll(p, &ep, 10);
            if (!ep || ep == p || v < 0) return PT_ARGUMENT;
            out->minor_to_major[out->minor_to_major_size++] = (int64_t)v;
            p = ep;
            while (p < close && isspace((unsigned char)*p)) p++;
            if (p < close && *p == ',') {
                p++;
                while (p < close && isspace((unsigned char)*p)) p++;
                continue;
            }
            break;
        }
        if (p < close && *p != ':' && *p != '}') return PT_ARGUMENT;
        uint8_t seen[PT_MAX_LAYOUT_DIMS] = {0};
        for (size_t i = 0; i < out->minor_to_major_size; i++) {
            int64_t d = out->minor_to_major[i];
            if (d < 0 || (size_t)d >= out->minor_to_major_size || seen[d]) {
                memset(out, 0, sizeof *out);
                return PT_ARGUMENT;
            }
            seen[d] = 1;
        }
    }

    /* Optional ':T(8,128)(4,1)...' tile specifications */
    const char *colon = (const char *)memchr(p, ':', (size_t)(close - p));
    if (colon) {
        const char *tp = colon + 1;
        while (tp < close && *tp != 'T') tp++;
        if (tp < close && *tp == 'T') {
            tp++;
            size_t total_tdims = 0;
            while (tp < close && *tp == '(') {
                if (out->num_tiles >= PT_MAX_LAYOUT_TILES) return PT_ARGUMENT;
                tp++; /* skip '(' */
                size_t tsz = 0;
                while (tp < close && *tp != ')') {
                    while (tp < close && isspace((unsigned char)*tp)) tp++;
                    if (tp < close && *tp == '*') {
                        /* Wildcard combine-dim should not appear in runtime PjRtLayout; reject cleanly */
                        return PT_ARGUMENT;
                    }
                    char *ep = NULL;
                    long long tv = strtoll(tp, &ep, 10);
                    if (!ep || ep == tp || tv <= 0 || total_tdims >= PT_MAX_TILE_DIMS) return PT_ARGUMENT;
                    out->tile_dims[total_tdims++] = (int64_t)tv;
                    tsz++;
                    tp = ep;
                    while (tp < close && isspace((unsigned char)*tp)) tp++;
                    if (tp < close && *tp == ',') tp++;
                }
                if (tp >= close || *tp != ')' || tsz == 0) return PT_ARGUMENT;
                tp++; /* skip ')' */
                out->tile_dim_sizes[out->num_tiles++] = tsz;
            }
        }
    }
    (void)end;
    out->valid = true;
    return PT_OK;
}

static void format_tiled_layout_string(PtMemoryLayout *out) {
    size_t pos = 0;
    pos += (size_t)snprintf(out->serialized + pos, sizeof out->serialized - pos, "{");
    for (size_t i = 0; i < out->minor_to_major_size && pos + 8 < sizeof out->serialized; i++) {
        if (i > 0) pos += (size_t)snprintf(out->serialized + pos, sizeof out->serialized - pos, ",");
        pos += (size_t)snprintf(out->serialized + pos, sizeof out->serialized - pos, "%lld",
                                (long long)out->minor_to_major[i]);
    }
    if (out->num_tiles > 0 && pos + 4 < sizeof out->serialized) {
        pos += (size_t)snprintf(out->serialized + pos, sizeof out->serialized - pos, ":T");
        size_t off = 0;
        for (size_t t = 0; t < out->num_tiles && pos + 8 < sizeof out->serialized; t++) {
            pos += (size_t)snprintf(out->serialized + pos, sizeof out->serialized - pos, "(");
            for (size_t j = 0; j < out->tile_dim_sizes[t] && pos + 8 < sizeof out->serialized; j++) {
                if (j > 0) pos += (size_t)snprintf(out->serialized + pos, sizeof out->serialized - pos, ",");
                pos += (size_t)snprintf(out->serialized + pos, sizeof out->serialized - pos, "%lld",
                                        (long long)out->tile_dims[off + j]);
            }
            off += out->tile_dim_sizes[t];
            pos += (size_t)snprintf(out->serialized + pos, sizeof out->serialized - pos, ")");
        }
    }
    if (pos + 2 <= sizeof out->serialized) {
        (void)snprintf(out->serialized + pos, sizeof out->serialized - pos, "}");
    }
}

/* ---- PJRT Error & Event Helpers ---- */

static PtStatus pt_consume_error_code(PJRT_Error *err, const char *what,
                                      PtStatus fail_status, PJRT_Error_Code *out_code) {
    if (out_code) *out_code = PJRT_Error_Code_OK;
    if (!err) return PT_OK;
    char msg[1024] = "unknown PJRT error";
    int code = -1;
    if (PT_API_HAS(g_tpu.api, PJRT_Error_Message)) {
        PJRT_Error_Message_Args ma;
        memset(&ma, 0, sizeof ma);
        ma.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
        ma.error = err;
        g_tpu.api->PJRT_Error_Message(&ma);
        if (ma.message && ma.message_size > 0) {
            pt_copy_str(msg, sizeof msg, ma.message, ma.message_size);
        }
    }
    if (PT_API_HAS(g_tpu.api, PJRT_Error_GetCode)) {
        PJRT_Error_GetCode_Args ca;
        memset(&ca, 0, sizeof ca);
        ca.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
        ca.error = err;
        PJRT_Error *ce = g_tpu.api->PJRT_Error_GetCode(&ca);
        if (!ce) {
            code = (int)ca.code;
            if (out_code) *out_code = ca.code;
        } else if (PT_API_HAS(g_tpu.api, PJRT_Error_Destroy)) {
            PJRT_Error_Destroy_Args da;
            memset(&da, 0, sizeof da);
            da.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
            da.error = ce;
            g_tpu.api->PJRT_Error_Destroy(&da);
        }
    }
    if (PT_API_HAS(g_tpu.api, PJRT_Error_Destroy)) {
        PJRT_Error_Destroy_Args da;
        memset(&da, 0, sizeof da);
        da.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
        da.error = err;
        g_tpu.api->PJRT_Error_Destroy(&da);
    }
    pt_note("%s failed (pjrt code %d): %s", what, code, msg);
    return fail_status;
}

static PtStatus pt_consume_error(PJRT_Error *err, const char *what, PtStatus fail_status) {
    return pt_consume_error_code(err, what, fail_status, NULL);
}

static PtStatus pt_await_and_destroy_event(PJRT_Event *ev, const char *what) {
    if (!ev) return PT_OK;
    PtStatus st = PT_OK;
    if (PT_API_HAS(g_tpu.api, PJRT_Event_Await)) {
        PJRT_Event_Await_Args aa;
        memset(&aa, 0, sizeof aa);
        aa.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
        aa.event = ev;
        st = pt_consume_error(g_tpu.api->PJRT_Event_Await(&aa), what, PT_DEVICE);
    }
    if (PT_API_HAS(g_tpu.api, PJRT_Event_Destroy)) {
        PJRT_Event_Destroy_Args da;
        memset(&da, 0, sizeof da);
        da.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
        da.event = ev;
        PJRT_Error *de = g_tpu.api->PJRT_Event_Destroy(&da);
        if (de) {
            PtStatus dst = pt_consume_error(de, "PJRT_Event_Destroy", PT_DEVICE);
            if (st == PT_OK) st = dst;
        }
    }
    return st;
}

/* ---- Minimal Protobuf Wire Encoder for xla::CompileOptionsProto ---- */

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t pos;
    int overflow;
} PtPbWriter;

static void pb_put_byte(PtPbWriter *w, uint8_t b) {
    if (w->overflow) return;
    if (w->pos >= w->cap) { w->overflow = 1; return; }
    w->buf[w->pos++] = b;
}

static void pb_put_bytes(PtPbWriter *w, const uint8_t *data, size_t n) {
    if (w->overflow || n == 0) return;
    if (w->pos + n > w->cap) { w->overflow = 1; return; }
    memcpy(w->buf + w->pos, data, n);
    w->pos += n;
}

static void pb_put_varint(PtPbWriter *w, uint64_t v) {
    do {
        uint8_t b = (uint8_t)(v & 0x7fu);
        v >>= 7;
        if (v != 0) b |= 0x80u;
        pb_put_byte(w, b);
    } while (v != 0);
}

static void pb_put_tag(PtPbWriter *w, uint32_t field_num, uint32_t wire_type) {
    pb_put_varint(w, ((uint64_t)field_num << 3) | (uint64_t)(wire_type & 7u));
}

static void pb_put_int64(PtPbWriter *w, uint32_t field_num, int64_t val) {
    pb_put_tag(w, field_num, 0);
    pb_put_varint(w, (uint64_t)val);
}

static void pb_put_len_delim(PtPbWriter *w, uint32_t field_num, const uint8_t *data, size_t n) {
    pb_put_tag(w, field_num, 2);
    pb_put_varint(w, (uint64_t)n);
    pb_put_bytes(w, data, n);
}

PtStatus pt_serialize_compile_options(const PtCompileOptions *opts,
                                      uint8_t *out, size_t cap, size_t *out_len) {
    if (!out || !out_len || cap == 0) return PT_ARGUMENT;
    *out_len = 0;

    int num_replicas = (opts && opts->num_replicas > 0) ? opts->num_replicas : 1;
    int num_partitions = (opts && opts->num_partitions > 0) ? opts->num_partitions : 1;
    bool use_spmd = opts ? opts->use_spmd_partitioning : false;
    const int64_t *dev_ids = opts ? opts->device_ids : NULL;
    size_t num_dev_ids = opts ? opts->num_device_ids : 0;

    if (num_replicas > 4096 || num_partitions > 4096) return PT_ARGUMENT;
    size_t expected_devs = (size_t)num_replicas * (size_t)num_partitions;
    if (num_dev_ids > 0 && (!dev_ids || num_dev_ids != expected_devs)) {
        return PT_ARGUMENT;
    }

    uint8_t da_buf[4096];
    PtPbWriter da = {da_buf, sizeof da_buf, 0, 0};
    if (num_dev_ids > 0) {
        pb_put_int64(&da, 1, (int64_t)num_replicas);
        pb_put_int64(&da, 2, (int64_t)num_partitions);
        for (int p = 0; p < num_partitions; p++) {
            uint8_t ids_packed[2048];
            PtPbWriter ip = {ids_packed, sizeof ids_packed, 0, 0};
            for (int r = 0; r < num_replicas; r++) {
                pb_put_varint(&ip, (uint64_t)dev_ids[(size_t)r * (size_t)num_partitions + (size_t)p]);
            }
            if (ip.overflow) return PT_MEMORY;
            uint8_t comp_buf[2064];
            PtPbWriter cb = {comp_buf, sizeof comp_buf, 0, 0};
            pb_put_len_delim(&cb, 1, ip.buf, ip.pos);
            if (cb.overflow) return PT_MEMORY;
            pb_put_len_delim(&da, 3, cb.buf, cb.pos);
        }
        if (da.overflow) return PT_MEMORY;
    }

    uint8_t ebo_buf[4224];
    PtPbWriter ebo = {ebo_buf, sizeof ebo_buf, 0, 0};
    pb_put_int64(&ebo, 1, -1);
    pb_put_int64(&ebo, 4, (int64_t)num_replicas);
    pb_put_int64(&ebo, 5, (int64_t)num_partitions);
    if (use_spmd) {
        pb_put_int64(&ebo, 6, 1);
    }
    if (da.pos > 0) {
        pb_put_len_delim(&ebo, 9, da.buf, da.pos);
    }
    if (ebo.overflow) return PT_MEMORY;

    PtPbWriter co = {out, cap, 0, 0};
    pb_put_len_delim(&co, 3, ebo.buf, ebo.pos);
    if (co.overflow) return PT_MEMORY;

    *out_len = co.pos;
    return PT_OK;
}

static const PJRT_Layouts_Extension *pt_find_layouts_ext(const PJRT_Api *api) {
    if (!api) return NULL;
    const PJRT_Extension_Base *ext = api->extension_start;
    while (ext) {
        if (ext->type == PJRT_Extension_Type_Layouts &&
            ext->struct_size >= PJRT_Layouts_Extension_STRUCT_SIZE) {
            const PJRT_Layouts_Extension *le = (const PJRT_Layouts_Extension *)ext;
            if (le->PJRT_Layouts_MemoryLayout_Serialize &&
                le->PJRT_Layouts_PJRT_Executable_GetParameterLayouts) {
                return le;
            }
        }
        ext = ext->next;
    }
    return NULL;
}

static void pt_reset_unlocked(void) {
    if (g_tpu.client && PT_API_HAS(g_tpu.api, PJRT_Client_Destroy)) {
        PJRT_Client_Destroy_Args da;
        memset(&da, 0, sizeof da);
        da.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
        da.client = g_tpu.client;
        PJRT_Error *err = g_tpu.api->PJRT_Client_Destroy(&da);
        if (err) (void)pt_consume_error(err, "PJRT_Client_Destroy", PT_DEVICE);
    }
    kv_stop_and_clear();
    if (g_tpu.lib) {
        dlclose(g_tpu.lib);
    }
    g_tpu.lib = NULL;
    g_tpu.api = NULL;
    g_tpu.layouts_ext = NULL;
    g_tpu.client = NULL;
    g_tpu.devices = NULL;
    g_tpu.num_devices = 0;
    g_tpu.addressable_devices = NULL;
    g_tpu.num_addressable_devices = 0;
    g_tpu.ready = 0;
    g_tpu.node_id = 0;
    g_tpu.num_nodes = 1;
    g_tpu.coord_host[0] = '\0';
    g_tpu.coord_port = 0;
    g_tpu.library_path[0] = '\0';
    g_tpu.platform_name[0] = '\0';
    g_tpu.platform_version[0] = '\0';
    g_tpu.device_kind[0] = '\0';
}

static int pt_load_libtpu(void) {
    const char *oa_override = getenv("OA_LIBTPU_PATH");
    if (oa_override && *oa_override) {
        g_tpu.lib = dlopen(oa_override, RTLD_NOW | RTLD_LOCAL);
        if (!g_tpu.lib) {
            const char *dl = dlerror();
            pt_note("no TPU PJRT library at OA_LIBTPU_PATH=%s (%s)", oa_override, dl ? dl : "dlopen failed");
            return 0;
        }
        snprintf(g_tpu.library_path, sizeof g_tpu.library_path, "%s", oa_override);
        return 1;
    }

    const char *tpu_env = getenv("TPU_LIBRARY_PATH");
    const char *candidates[3] = {
        (tpu_env && *tpu_env) ? tpu_env : NULL,
        "/lib/libtpu.so",
        "libtpu.so"
    };
    for (size_t i = 0; i < 3; i++) {
        if (!candidates[i]) continue;
        g_tpu.lib = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (g_tpu.lib) {
            snprintf(g_tpu.library_path, sizeof g_tpu.library_path, "%s", candidates[i]);
            return 1;
        }
    }
    pt_note("no TPU PJRT library found (tried TPU_LIBRARY_PATH, /lib/libtpu.so, libtpu.so)");
    return 0;
}

static void pt_fill_info(PtDeviceInfo *info) {
    if (!info) return;
    memset(info, 0, sizeof *info);
    info->api_major = g_tpu.api->pjrt_api_version.major_version;
    info->api_minor = g_tpu.api->pjrt_api_version.minor_version;
    info->num_devices = (int)g_tpu.num_devices;
    info->num_addressable_devices = (int)g_tpu.num_addressable_devices;
    info->process_index = g_tpu.node_id;
    snprintf(info->library_path, sizeof info->library_path, "%s", g_tpu.library_path);

    if (PT_API_HAS(g_tpu.api, PJRT_Client_ProcessIndex)) {
        PJRT_Client_ProcessIndex_Args pa;
        memset(&pa, 0, sizeof pa);
        pa.struct_size = PJRT_Client_ProcessIndex_Args_STRUCT_SIZE;
        pa.client = g_tpu.client;
        PJRT_Error *e = g_tpu.api->PJRT_Client_ProcessIndex(&pa);
        if (!e) info->process_index = pa.process_index;
        else (void)pt_consume_error(e, "PJRT_Client_ProcessIndex", PT_DEVICE);
    }
    if (PT_API_HAS(g_tpu.api, PJRT_Client_PlatformName)) {
        PJRT_Client_PlatformName_Args na;
        memset(&na, 0, sizeof na);
        na.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE;
        na.client = g_tpu.client;
        PJRT_Error *e = g_tpu.api->PJRT_Client_PlatformName(&na);
        if (!e) pt_copy_str(info->platform_name, sizeof info->platform_name, na.platform_name, na.platform_name_size);
        else (void)pt_consume_error(e, "PJRT_Client_PlatformName", PT_DEVICE);
    }
    if (PT_API_HAS(g_tpu.api, PJRT_Client_PlatformVersion)) {
        PJRT_Client_PlatformVersion_Args va;
        memset(&va, 0, sizeof va);
        va.struct_size = PJRT_Client_PlatformVersion_Args_STRUCT_SIZE;
        va.client = g_tpu.client;
        PJRT_Error *e = g_tpu.api->PJRT_Client_PlatformVersion(&va);
        if (!e) pt_copy_str(info->platform_version, sizeof info->platform_version, va.platform_version, va.platform_version_size);
        else (void)pt_consume_error(e, "PJRT_Client_PlatformVersion", PT_DEVICE);
    }
    if (g_tpu.num_addressable_devices > 0 &&
        PT_API_HAS(g_tpu.api, PJRT_Device_GetDescription) &&
        PT_API_HAS(g_tpu.api, PJRT_DeviceDescription_Kind)) {
        PJRT_Device_GetDescription_Args da;
        memset(&da, 0, sizeof da);
        da.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE;
        da.device = g_tpu.addressable_devices[0];
        PJRT_Error *e = g_tpu.api->PJRT_Device_GetDescription(&da);
        if (!e && da.device_description) {
            PJRT_DeviceDescription_Kind_Args ka;
            memset(&ka, 0, sizeof ka);
            ka.struct_size = PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE;
            ka.device_description = da.device_description;
            PJRT_Error *ke = g_tpu.api->PJRT_DeviceDescription_Kind(&ka);
            if (!ke) pt_copy_str(info->device_kind, sizeof info->device_kind, ka.device_kind, ka.device_kind_size);
            else (void)pt_consume_error(ke, "PJRT_DeviceDescription_Kind", PT_DEVICE);
        } else if (e) {
            (void)pt_consume_error(e, "PJRT_Device_GetDescription", PT_DEVICE);
        }
    }
    if (g_tpu.num_addressable_devices > 0) {
        PtMemoryStats ms;
        if (pt_device_memory_stats_full(0, &ms) == PT_OK && ms.available) {
            info->memory_stats_available = true;
            if (ms.bytes_limit_is_set && ms.bytes_limit > 0) {
                info->hbm_allocatable_bytes = ms.bytes_limit;
            }
        }
    }
}

PtStatus pt_open_distributed(const PtDistributedConfig *dist, PtDeviceInfo *info) {
    if (g_tpu.ready) {
        pt_fill_info(info);
        return PT_OK;
    }
    int num_nodes = (dist && dist->num_nodes > 1) ? dist->num_nodes : 1;
    int node_id = (dist && dist->num_nodes > 1) ? dist->node_id : 0;
    if (node_id < 0 || node_id >= num_nodes) return PT_ARGUMENT;
    if (num_nodes > 1 && (!dist->coord_host || !dist->coord_host[0] || dist->coord_port <= 0)) {
        return PT_ARGUMENT;
    }

    g_tpu.log[0] = '\0';
    if (!pt_load_libtpu()) {
        return PT_ABSENT;
    }

    PJRT_GetPjrtApi_Fn get_api = NULL;
    *(void **)&get_api = dlsym(g_tpu.lib, "GetPjrtApi");
    if (!get_api) {
        pt_note("missing symbol GetPjrtApi in %s", g_tpu.library_path);
        pt_reset_unlocked();
        return PT_ABSENT;
    }

    const PJRT_Api *api = get_api();
    if (!api) {
        pt_note("GetPjrtApi() returned NULL");
        pt_reset_unlocked();
        return PT_ABI;
    }
    if (api->struct_size < PT_API_MIN_STRUCT_SIZE) {
        pt_note("PJRT_Api struct_size too small (%zu < %zu)", api->struct_size, (size_t)PT_API_MIN_STRUCT_SIZE);
        pt_reset_unlocked();
        return PT_ABI;
    }
    if (api->pjrt_api_version.major_version != PT_API_MAJOR_EXPECTED) {
        pt_note("unsupported PJRT API major version %d (expected %d)",
                api->pjrt_api_version.major_version, PT_API_MAJOR_EXPECTED);
        pt_reset_unlocked();
        return PT_ABI;
    }
    if (!PT_API_HAS(api, PJRT_Client_Create) ||
        !PT_API_HAS(api, PJRT_Client_Destroy) ||
        !PT_API_HAS(api, PJRT_Client_AddressableDevices) ||
        !PT_API_HAS(api, PJRT_Client_BufferFromHostBuffer) ||
        !PT_API_HAS(api, PJRT_Client_Compile) ||
        !PT_API_HAS(api, PJRT_LoadedExecutable_Execute) ||
        !PT_API_HAS(api, PJRT_LoadedExecutable_Destroy) ||
        !PT_API_HAS(api, PJRT_Buffer_ToHostBuffer) ||
        !PT_API_HAS(api, PJRT_Buffer_Destroy)) {
        pt_note("PJRT_Api missing required function pointers");
        pt_reset_unlocked();
        return PT_ABI;
    }
    g_tpu.api = api;
    g_tpu.layouts_ext = pt_find_layouts_ext(api);
    g_tpu.node_id = node_id;
    g_tpu.num_nodes = num_nodes;
    if (num_nodes > 1) {
        snprintf(g_tpu.coord_host, sizeof g_tpu.coord_host, "%s", dist->coord_host);
        g_tpu.coord_port = dist->coord_port;
        if (node_id == 0) {
            PtStatus kst = kv_start_server(dist->coord_port);
            if (kst != PT_OK) {
                pt_reset_unlocked();
                return kst;
            }
        }
    }

    if (PT_API_HAS(api, PJRT_Plugin_Initialize)) {
        PJRT_Plugin_Initialize_Args init_args;
        memset(&init_args, 0, sizeof init_args);
        init_args.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
        PtStatus st = pt_consume_error(api->PJRT_Plugin_Initialize(&init_args), "PJRT_Plugin_Initialize", PT_DEVICE);
        if (st != PT_OK) {
            pt_reset_unlocked();
            return st;
        }
    }

    PJRT_NamedValue create_opts[2];
    memset(create_opts, 0, sizeof create_opts);
    PJRT_Client_Create_Args ca;
    memset(&ca, 0, sizeof ca);
    ca.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    if (num_nodes > 1) {
        create_opts[0].struct_size = PJRT_NamedValue_STRUCT_SIZE;
        create_opts[0].name = "node_id";
        create_opts[0].name_size = 7;
        create_opts[0].type = PJRT_NamedValue_kInt64;
        create_opts[0].int64_value = (int64_t)node_id;
        create_opts[0].value_size = 1;

        create_opts[1].struct_size = PJRT_NamedValue_STRUCT_SIZE;
        create_opts[1].name = "num_nodes";
        create_opts[1].name_size = 9;
        create_opts[1].type = PJRT_NamedValue_kInt64;
        create_opts[1].int64_value = (int64_t)num_nodes;
        create_opts[1].value_size = 1;

        ca.create_options = create_opts;
        ca.num_options = 2;
        ca.kv_get_callback = pjrt_kv_get_cb;
        ca.kv_put_callback = pjrt_kv_put_cb;
        ca.kv_try_get_callback = pjrt_kv_try_get_cb;
    }

    PtStatus st = pt_consume_error(api->PJRT_Client_Create(&ca), "PJRT_Client_Create", PT_DEVICE);
    if ((st != PT_OK || !ca.client) && num_nodes > 1) {
        /* Cloud TPU libtpu reads TPU_WORKER_ID/HOSTNAMES from GCE metadata and may reject
           generic node_id/num_nodes create_options; fall back to kv callbacks only, then native. */
        memset(&ca, 0, sizeof ca);
        ca.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
        ca.kv_get_callback = pjrt_kv_get_cb;
        ca.kv_put_callback = pjrt_kv_put_cb;
        ca.kv_try_get_callback = pjrt_kv_try_get_cb;
        st = pt_consume_error(api->PJRT_Client_Create(&ca), "PJRT_Client_Create(kv_only)", PT_DEVICE);
        if (st != PT_OK || !ca.client) {
            memset(&ca, 0, sizeof ca);
            ca.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
            st = pt_consume_error(api->PJRT_Client_Create(&ca), "PJRT_Client_Create(native)", PT_DEVICE);
        }
    }
    if (st != PT_OK || !ca.client) {
        if (st == PT_OK) pt_note("PJRT_Client_Create returned NULL client");
        pt_reset_unlocked();
        return st != PT_OK ? st : PT_DEVICE;
    }
    g_tpu.client = ca.client;

    if (PT_API_HAS(api, PJRT_Client_Devices)) {
        PJRT_Client_Devices_Args da;
        memset(&da, 0, sizeof da);
        da.struct_size = PJRT_Client_Devices_Args_STRUCT_SIZE;
        da.client = g_tpu.client;
        if (pt_consume_error(api->PJRT_Client_Devices(&da), "PJRT_Client_Devices", PT_DEVICE) == PT_OK) {
            g_tpu.devices = da.devices;
            g_tpu.num_devices = da.num_devices;
        }
    }

    PJRT_Client_AddressableDevices_Args aa;
    memset(&aa, 0, sizeof aa);
    aa.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
    aa.client = g_tpu.client;
    st = pt_consume_error(api->PJRT_Client_AddressableDevices(&aa), "PJRT_Client_AddressableDevices", PT_DEVICE);
    if (st != PT_OK) {
        pt_reset_unlocked();
        return st;
    }
    if (aa.num_addressable_devices == 0 || !aa.addressable_devices) {
        pt_note("no addressable TPU devices reported by PJRT client");
        pt_reset_unlocked();
        return PT_ABSENT;
    }
    g_tpu.addressable_devices = aa.addressable_devices;
    g_tpu.num_addressable_devices = aa.num_addressable_devices;
    if (g_tpu.num_devices == 0) g_tpu.num_devices = aa.num_addressable_devices;
    g_tpu.ready = 1;

    PtDeviceInfo local_info;
    pt_fill_info(&local_info);
    snprintf(g_tpu.platform_name, sizeof g_tpu.platform_name, "%s", local_info.platform_name);
    snprintf(g_tpu.platform_version, sizeof g_tpu.platform_version, "%s", local_info.platform_version);
    snprintf(g_tpu.device_kind, sizeof g_tpu.device_kind, "%s", local_info.device_kind);
    if (info) *info = local_info;
    return PT_OK;
}

PtStatus pt_open(PtDeviceInfo *info) {
    return pt_open_distributed(NULL, info);
}

PtStatus pt_close(void) {
    if (!g_tpu.ready && !g_tpu.lib) return PT_OK;
    pt_reset_unlocked();
    return PT_OK;
}

int pt_addressable_device_count(void) {
    return g_tpu.ready ? (int)g_tpu.num_addressable_devices : 0;
}

int pt_global_device_count(void) {
    return g_tpu.ready ? (int)g_tpu.num_devices : 0;
}

bool pt_has_layouts_extension(void) {
    return g_tpu.ready && g_tpu.layouts_ext != NULL;
}

PtStatus pt_device_id(int device_index, int *out_id) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!out_id || device_index < 0 || (size_t)device_index >= g_tpu.num_addressable_devices) {
        return PT_ARGUMENT;
    }
    if (!PT_API_HAS(g_tpu.api, PJRT_Device_GetDescription) ||
        !PT_API_HAS(g_tpu.api, PJRT_DeviceDescription_Id)) {
        *out_id = device_index;
        return PT_OK;
    }
    PJRT_Device_GetDescription_Args da;
    memset(&da, 0, sizeof da);
    da.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE;
    da.device = g_tpu.addressable_devices[device_index];
    PtStatus st = pt_consume_error(g_tpu.api->PJRT_Device_GetDescription(&da),
                                   "PJRT_Device_GetDescription", PT_DEVICE);
    if (st != PT_OK || !da.device_description) return st != PT_OK ? st : PT_DEVICE;

    PJRT_DeviceDescription_Id_Args ia;
    memset(&ia, 0, sizeof ia);
    ia.struct_size = PJRT_DeviceDescription_Id_Args_STRUCT_SIZE;
    ia.device_description = da.device_description;
    st = pt_consume_error(g_tpu.api->PJRT_DeviceDescription_Id(&ia),
                          "PJRT_DeviceDescription_Id", PT_DEVICE);
    if (st != PT_OK) return st;
    *out_id = ia.id;
    return PT_OK;
}

PtStatus pt_device_memory_stats_full(int device_index, PtMemoryStats *out_stats) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!out_stats || device_index < 0 || (size_t)device_index >= g_tpu.num_addressable_devices) {
        return PT_ARGUMENT;
    }
    memset(out_stats, 0, sizeof *out_stats);
    if (!PT_API_HAS(g_tpu.api, PJRT_Device_MemoryStats)) {
        pt_note("PJRT_Device_MemoryStats not exported by plugin");
        return PT_UNIMPLEMENTED;
    }
    PJRT_Device_MemoryStats_Args sa;
    memset(&sa, 0, sizeof sa);
    sa.struct_size = PJRT_Device_MemoryStats_Args_STRUCT_SIZE;
    sa.device = g_tpu.addressable_devices[device_index];
    PJRT_Error_Code code = PJRT_Error_Code_OK;
    PtStatus st = pt_consume_error_code(g_tpu.api->PJRT_Device_MemoryStats(&sa),
                                        "PJRT_Device_MemoryStats", PT_DEVICE, &code);
    if (st != PT_OK) {
        if (code == PJRT_Error_Code_UNIMPLEMENTED) {
            return PT_UNIMPLEMENTED;
        }
        return st;
    }
    out_stats->available = true;
    out_stats->bytes_in_use = sa.bytes_in_use;
    out_stats->bytes_limit_is_set = sa.bytes_limit_is_set;
    if (sa.bytes_limit_is_set) out_stats->bytes_limit = sa.bytes_limit;
    out_stats->peak_bytes_in_use_is_set = sa.peak_bytes_in_use_is_set;
    if (sa.peak_bytes_in_use_is_set) out_stats->peak_bytes_in_use = sa.peak_bytes_in_use;
    out_stats->bytes_reserved_is_set = sa.bytes_reserved_is_set;
    if (sa.bytes_reserved_is_set) out_stats->bytes_reserved = sa.bytes_reserved;
    out_stats->largest_free_block_bytes_is_set = sa.largest_free_block_bytes_is_set;
    if (sa.largest_free_block_bytes_is_set) out_stats->largest_free_block_bytes = sa.largest_free_block_bytes;
    return PT_OK;
}

PtStatus pt_device_memory_stats(int device_index, int64_t *bytes_in_use, int64_t *bytes_limit) {
    PtMemoryStats ms;
    PtStatus st = pt_device_memory_stats_full(device_index, &ms);
    if (st != PT_OK) {
        if (bytes_in_use) *bytes_in_use = 0;
        if (bytes_limit) *bytes_limit = 0;
        return st;
    }
    if (bytes_in_use) *bytes_in_use = ms.bytes_in_use;
    if (bytes_limit) *bytes_limit = ms.bytes_limit_is_set ? ms.bytes_limit : 0;
    return PT_OK;
}

static size_t pt_host_dtype_elem_bytes(PJRT_Buffer_Type dtype) {
    switch (dtype) {
        case PJRT_Buffer_Type_PRED:
        case PJRT_Buffer_Type_S8:
        case PJRT_Buffer_Type_U8:
        case PJRT_Buffer_Type_F8E5M2:
        case PJRT_Buffer_Type_F8E4M3FN:
        case PJRT_Buffer_Type_F8E4M3B11FNUZ:
        case PJRT_Buffer_Type_F8E5M2FNUZ:
        case PJRT_Buffer_Type_F8E4M3FNUZ:
        case PJRT_Buffer_Type_S4:
        case PJRT_Buffer_Type_U4:
        case PJRT_Buffer_Type_F4E2M1FN: return 1u;
        case PJRT_Buffer_Type_S16:
        case PJRT_Buffer_Type_U16:
        case PJRT_Buffer_Type_F16:
        case PJRT_Buffer_Type_BF16: return 2u;
        case PJRT_Buffer_Type_S32:
        case PJRT_Buffer_Type_U32:
        case PJRT_Buffer_Type_F32: return 4u;
        case PJRT_Buffer_Type_S64:
        case PJRT_Buffer_Type_U64:
        case PJRT_Buffer_Type_F64:
        case PJRT_Buffer_Type_C64: return 8u;
        case PJRT_Buffer_Type_C128: return 16u;
        default: return 0u;
    }
}

static PtStatus pt_upload_buffer_start_with_layout(int device_index, const void *host_data,
                                                   PJRT_Buffer_Type dtype, const int64_t *dims,
                                                   size_t num_dims, const PtMemoryLayout *device_layout,
                                                   PtBuffer *out_buffer, PtEvent *out_event) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!out_buffer || !out_event || !host_data || (num_dims > 0 && !dims) ||
        device_index < 0 || (size_t)device_index >= g_tpu.num_addressable_devices ||
        dtype == PJRT_Buffer_Type_INVALID) {
        return PT_ARGUMENT;
    }
    *out_buffer = NULL;
    *out_event = NULL;

    size_t host_bytes = pt_host_dtype_elem_bytes(dtype);
    for (size_t i = 0; i < num_dims && host_bytes > 0u; i++) {
        if (dims[i] <= 0) { host_bytes = 0u; break; }
        host_bytes *= (size_t)dims[i];
    }

    PJRT_Buffer_MemoryLayout pjrt_layout;
    PJRT_Buffer_MemoryLayout *pjrt_layout_ptr = NULL;
    if (device_layout && device_layout->valid && num_dims > 0) {
        if (device_layout->minor_to_major_size != num_dims) return PT_ARGUMENT;
        memset(&pjrt_layout, 0, sizeof pjrt_layout);
        pjrt_layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
        pjrt_layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
        pjrt_layout.tiled.struct_size = PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
        pjrt_layout.tiled.minor_to_major = device_layout->minor_to_major;
        pjrt_layout.tiled.minor_to_major_size = device_layout->minor_to_major_size;
        if (device_layout->num_tiles > 0) {
            pjrt_layout.tiled.tile_dims = device_layout->tile_dims;
            pjrt_layout.tiled.tile_dim_sizes = device_layout->tile_dim_sizes;
            pjrt_layout.tiled.num_tiles = device_layout->num_tiles;
        }
        pjrt_layout_ptr = &pjrt_layout;
    }

    PJRT_Client_BufferFromHostBuffer_Args ba;
    memset(&ba, 0, sizeof ba);
    ba.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    ba.client = g_tpu.client;
    ba.data = host_data;
    ba.type = dtype;
    ba.dims = dims;
    ba.num_dims = num_dims;
    ba.host_buffer_semantics = (host_bytes > 0u && host_bytes <= 262144u)
        ? PJRT_HostBufferSemantics_kImmutableOnlyDuringCall
        : PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
    ba.device = g_tpu.addressable_devices[device_index];
    ba.device_layout = pjrt_layout_ptr;

    PtStatus st = pt_consume_error(g_tpu.api->PJRT_Client_BufferFromHostBuffer(&ba),
                                   "PJRT_Client_BufferFromHostBuffer", PT_DEVICE);
    if (st != PT_OK) return st;
    if (!ba.buffer) {
        if (ba.done_with_host_buffer) {
            (void)pt_await_and_destroy_event(ba.done_with_host_buffer, "BufferFromHostBuffer event");
        }
        pt_note("PJRT_Client_BufferFromHostBuffer returned NULL buffer");
        return PT_DEVICE;
    }
    *out_buffer = ba.buffer;
    *out_event = ba.done_with_host_buffer;
    return PT_OK;
}

PtStatus pt_upload_buffer_with_layout(int device_index, const void *host_data,
                                      PJRT_Buffer_Type dtype, const int64_t *dims,
                                      size_t num_dims, const PtMemoryLayout *device_layout,
                                      PtBuffer *out_buffer) {
    PtBuffer buf = NULL;
    PtEvent ev = NULL;
    PtStatus st = pt_upload_buffer_start_with_layout(device_index, host_data, dtype, dims, num_dims,
                                                     device_layout, &buf, &ev);
    if (st != PT_OK) return st;
    PtStatus ev_st = pt_await_and_destroy_event(ev, "BufferFromHostBuffer event");
    if (ev_st != PT_OK) {
        if (buf) (void)pt_buffer_destroy(buf);
        return ev_st;
    }
    *out_buffer = buf;
    return PT_OK;
}

PtStatus pt_upload_buffer(int device_index, const void *host_data, PJRT_Buffer_Type dtype,
                          const int64_t *dims, size_t num_dims, PtBuffer *out_buffer) {
    return pt_upload_buffer_with_layout(device_index, host_data, dtype, dims, num_dims, NULL, out_buffer);
}

PtStatus pt_download_buffer(PtBuffer buffer, void *host_dst, size_t host_bytes) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!buffer || !host_dst || host_bytes == 0) return PT_ARGUMENT;

    int64_t m2m[16];
    PJRT_Buffer_MemoryLayout layout;
    PJRT_Buffer_MemoryLayout *layout_ptr = NULL;
    if (PT_API_HAS(g_tpu.api, PJRT_Buffer_Dimensions)) {
        PJRT_Buffer_Dimensions_Args da;
        memset(&da, 0, sizeof da);
        da.struct_size = PJRT_Buffer_Dimensions_Args_STRUCT_SIZE;
        da.buffer = buffer;
        PJRT_Error *de = g_tpu.api->PJRT_Buffer_Dimensions(&da);
        if (!de && da.num_dims > 1 && da.num_dims <= 16) {
            for (size_t i = 0; i < da.num_dims; i++) {
                m2m[i] = (int64_t)(da.num_dims - 1 - i);
            }
            memset(&layout, 0, sizeof layout);
            layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
            layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
            layout.tiled.struct_size = PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
            layout.tiled.minor_to_major = m2m;
            layout.tiled.minor_to_major_size = da.num_dims;
            layout_ptr = &layout;
        } else if (de) {
            (void)pt_consume_error(de, "PJRT_Buffer_Dimensions", PT_DEVICE);
        }
    }

    PJRT_Buffer_ToHostBuffer_Args ha;
    memset(&ha, 0, sizeof ha);
    ha.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
    ha.src = buffer;
    ha.host_layout = layout_ptr;
    ha.dst = host_dst;
    ha.dst_size = host_bytes;

    PtStatus st = pt_consume_error(g_tpu.api->PJRT_Buffer_ToHostBuffer(&ha),
                                   "PJRT_Buffer_ToHostBuffer", PT_DEVICE);
    if (st != PT_OK) return st;
    return pt_await_and_destroy_event(ha.event, "ToHostBuffer event");
}

PtStatus pt_buffer_size_bytes(PtBuffer buffer, size_t *out_bytes) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!buffer || !out_bytes) return PT_ARGUMENT;
    if (!PT_API_HAS(g_tpu.api, PJRT_Buffer_OnDeviceSizeInBytes)) return PT_ABI;
    PJRT_Buffer_OnDeviceSizeInBytes_Args sa;
    memset(&sa, 0, sizeof sa);
    sa.struct_size = PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE;
    sa.buffer = buffer;
    PtStatus st = pt_consume_error(g_tpu.api->PJRT_Buffer_OnDeviceSizeInBytes(&sa),
                                   "PJRT_Buffer_OnDeviceSizeInBytes", PT_DEVICE);
    if (st != PT_OK) return st;
    *out_bytes = sa.on_device_size_in_bytes;
    return PT_OK;
}

PtStatus pt_buffer_get_memory_layout(PtBuffer buffer, PtMemoryLayout *out_layout) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!buffer || !out_layout) return PT_ARGUMENT;
    memset(out_layout, 0, sizeof *out_layout);

    if (g_tpu.layouts_ext &&
        g_tpu.layouts_ext->PJRT_Layouts_PJRT_Buffer_MemoryLayout &&
        g_tpu.layouts_ext->PJRT_Layouts_MemoryLayout_Destroy) {
        PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args ba;
        memset(&ba, 0, sizeof ba);
        ba.struct_size = PJRT_Layouts_PJRT_Buffer_MemoryLayout_Args_STRUCT_SIZE;
        ba.buffer = buffer;
        PJRT_Error *be = g_tpu.layouts_ext->PJRT_Layouts_PJRT_Buffer_MemoryLayout(&ba);
        if (!be && ba.layout) {
            PJRT_Layouts_MemoryLayout_Serialize_Args sa;
            memset(&sa, 0, sizeof sa);
            sa.struct_size = PJRT_Layouts_MemoryLayout_Serialize_Args_STRUCT_SIZE;
            sa.layout = ba.layout;
            PtStatus st = pt_consume_error(g_tpu.layouts_ext->PJRT_Layouts_MemoryLayout_Serialize(&sa),
                                           "PJRT_Layouts_MemoryLayout_Serialize", PT_DEVICE);
            if (st == PT_OK && sa.serialized_bytes) {
                st = pt_parse_xla_layout_string(sa.serialized_bytes, sa.serialized_bytes_size, out_layout);
            }
            if (sa.serialized_layout_deleter && sa.serialized_layout) {
                sa.serialized_layout_deleter(sa.serialized_layout);
            }
            PJRT_Layouts_MemoryLayout_Destroy_Args da;
            memset(&da, 0, sizeof da);
            da.struct_size = PJRT_Layouts_MemoryLayout_Destroy_Args_STRUCT_SIZE;
            da.layout = ba.layout;
            (void)pt_consume_error(g_tpu.layouts_ext->PJRT_Layouts_MemoryLayout_Destroy(&da),
                                   "PJRT_Layouts_MemoryLayout_Destroy", PT_DEVICE);
            if (st == PT_OK && out_layout->valid) return PT_OK;
        } else if (be) {
            (void)pt_consume_error(be, "PJRT_Layouts_PJRT_Buffer_MemoryLayout", PT_DEVICE);
        }
    }

    if (!PT_API_HAS(g_tpu.api, PJRT_Buffer_GetMemoryLayout)) {
        return PT_UNIMPLEMENTED;
    }
    PJRT_Buffer_GetMemoryLayout_Args la;
    memset(&la, 0, sizeof la);
    la.struct_size = PJRT_Buffer_GetMemoryLayout_Args_STRUCT_SIZE;
    la.buffer = buffer;
    PJRT_Error_Code code = PJRT_Error_Code_OK;
    PtStatus st = pt_consume_error_code(g_tpu.api->PJRT_Buffer_GetMemoryLayout(&la),
                                        "PJRT_Buffer_GetMemoryLayout", PT_DEVICE, &code);
    if (st != PT_OK) {
        return code == PJRT_Error_Code_UNIMPLEMENTED ? PT_UNIMPLEMENTED : st;
    }
    if (la.layout.type != PJRT_Buffer_MemoryLayout_Type_Tiled ||
        la.layout.tiled.minor_to_major_size > PT_MAX_LAYOUT_DIMS ||
        la.layout.tiled.num_tiles > PT_MAX_LAYOUT_TILES) {
        return PT_UNIMPLEMENTED;
    }
    out_layout->minor_to_major_size = la.layout.tiled.minor_to_major_size;
    for (size_t i = 0; i < out_layout->minor_to_major_size; i++) {
        out_layout->minor_to_major[i] = la.layout.tiled.minor_to_major[i];
    }
    out_layout->num_tiles = la.layout.tiled.num_tiles;
    size_t total_td = 0;
    for (size_t t = 0; t < out_layout->num_tiles; t++) {
        size_t sz = la.layout.tiled.tile_dim_sizes[t];
        if (total_td + sz > PT_MAX_TILE_DIMS) return PT_UNIMPLEMENTED;
        out_layout->tile_dim_sizes[t] = sz;
        for (size_t j = 0; j < sz; j++) {
            out_layout->tile_dims[total_td + j] = la.layout.tiled.tile_dims[total_td + j];
        }
        total_td += sz;
    }
    format_tiled_layout_string(out_layout);
    out_layout->valid = true;
    return PT_OK;
}

PtStatus pt_buffer_is_deleted(PtBuffer buffer, bool *out_deleted) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!buffer || !out_deleted) return PT_ARGUMENT;
    if (!PT_API_HAS(g_tpu.api, PJRT_Buffer_IsDeleted)) return PT_UNIMPLEMENTED;
    PJRT_Buffer_IsDeleted_Args da;
    memset(&da, 0, sizeof da);
    da.struct_size = PJRT_Buffer_IsDeleted_Args_STRUCT_SIZE;
    da.buffer = buffer;
    PtStatus st = pt_consume_error(g_tpu.api->PJRT_Buffer_IsDeleted(&da),
                                   "PJRT_Buffer_IsDeleted", PT_DEVICE);
    if (st != PT_OK) return st;
    *out_deleted = da.is_deleted;
    return PT_OK;
}

PtStatus pt_buffer_destroy(PtBuffer buffer) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!buffer) return PT_OK;
    PJRT_Buffer_Destroy_Args da;
    memset(&da, 0, sizeof da);
    da.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE;
    da.buffer = buffer;
    return pt_consume_error(g_tpu.api->PJRT_Buffer_Destroy(&da), "PJRT_Buffer_Destroy", PT_DEVICE);
}

static uint64_t pt_g_replicated_alloc_calls = 0;
static uint64_t pt_g_replicated_destroy_calls = 0;
static uint64_t pt_g_pjrt_compile_calls = 0;
static uint64_t pt_g_pjrt_deserialize_calls = 0;

uint64_t pt_replicated_alloc_count(void) {
    return __atomic_load_n(&pt_g_replicated_alloc_calls, __ATOMIC_RELAXED);
}

uint64_t pt_replicated_destroy_count(void) {
    return __atomic_load_n(&pt_g_replicated_destroy_calls, __ATOMIC_RELAXED);
}

uint64_t pt_pjrt_compile_count(void) {
    return __atomic_load_n(&pt_g_pjrt_compile_calls, __ATOMIC_RELAXED);
}

uint64_t pt_pjrt_deserialize_count(void) {
    return __atomic_load_n(&pt_g_pjrt_deserialize_calls, __ATOMIC_RELAXED);
}

void pt_reset_zp01_counters(void) {
    __atomic_store_n(&pt_g_replicated_alloc_calls, 0ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&pt_g_replicated_destroy_calls, 0ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&pt_g_pjrt_compile_calls, 0ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&pt_g_pjrt_deserialize_calls, 0ULL, __ATOMIC_RELAXED);
}

PtStatus pt_replicated_alloc(size_t num_devices, PtReplicatedBuffer *out) {
    if (!out || num_devices == 0) return PT_ARGUMENT;
    __atomic_add_fetch(&pt_g_replicated_alloc_calls, 1ULL, __ATOMIC_RELAXED);
    out->num_devices = 0;
    out->dev = (PtBuffer *)calloc(num_devices, sizeof(PtBuffer));
    if (!out->dev) return PT_MEMORY;
    out->num_devices = num_devices;
    return PT_OK;
}

PtStatus pt_replicated_destroy(PtReplicatedBuffer *buf) {
    __atomic_add_fetch(&pt_g_replicated_destroy_calls, 1ULL, __ATOMIC_RELAXED);
    if (!buf) return PT_OK;
    PtStatus first_err = PT_OK;
    if (buf->dev) {
        for (size_t d = 0; d < buf->num_devices; d++) {
            if (buf->dev[d]) {
                PtStatus st = pt_buffer_destroy(buf->dev[d]);
                if (first_err == PT_OK && st != PT_OK) first_err = st;
                buf->dev[d] = NULL;
            }
        }
        free(buf->dev);
        buf->dev = NULL;
    }
    buf->num_devices = 0;
    return first_err;
}

PtStatus pt_upload_replicated_with_layout(size_t num_devices, const void *host_data,
                                          PJRT_Buffer_Type dtype, const int64_t *dims,
                                          size_t num_dims, const PtMemoryLayout *device_layout,
                                          PtReplicatedBuffer *out) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!out || !host_data || num_devices == 0 || num_devices > g_tpu.num_addressable_devices) {
        return PT_ARGUMENT;
    }
    PtStatus st = pt_replicated_alloc(num_devices, out);
    if (st != PT_OK) return st;

    PtEvent stack_events[16];
    PtEvent *events = num_devices <= 16 ? stack_events : (PtEvent *)calloc(num_devices, sizeof(PtEvent));
    if (!events) {
        (void)pt_replicated_destroy(out);
        return PT_MEMORY;
    }
    if (num_devices <= 16) memset(stack_events, 0, num_devices * sizeof(PtEvent));

    size_t started = 0;
    for (size_t d = 0; d < num_devices; d++) {
        st = pt_upload_buffer_start_with_layout((int)d, host_data, dtype, dims, num_dims,
                                                device_layout, &out->dev[d], &events[d]);
        if (st != PT_OK) break;
        started = d + 1;
    }
    for (size_t d = 0; d < started; d++) {
        PtStatus ev_st = pt_await_and_destroy_event(events[d], "BufferFromHostBuffer event");
        if (st == PT_OK && ev_st != PT_OK) st = ev_st;
    }
    if (events != stack_events) free(events);
    if (st != PT_OK) {
        (void)pt_replicated_destroy(out);
        return st;
    }
    return PT_OK;
}

PtStatus pt_upload_replicated(size_t num_devices, const void *host_data,
                              PJRT_Buffer_Type dtype, const int64_t *dims,
                              size_t num_dims, PtReplicatedBuffer *out) {
    return pt_upload_replicated_with_layout(num_devices, host_data, dtype, dims, num_dims, NULL, out);
}

PtStatus pt_upload_sharded_with_layout(size_t num_devices, const void *const *host_shards,
                                       PJRT_Buffer_Type dtype, const int64_t *dims,
                                       size_t num_dims, const PtMemoryLayout *device_layout,
                                       PtReplicatedBuffer *out) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!out || !host_shards || num_devices == 0 || num_devices > g_tpu.num_addressable_devices) {
        return PT_ARGUMENT;
    }
    for (size_t d = 0; d < num_devices; d++) {
        if (!host_shards[d]) return PT_ARGUMENT;
    }
    PtStatus st = pt_replicated_alloc(num_devices, out);
    if (st != PT_OK) return st;

    PtEvent stack_events[16];
    PtEvent *events = num_devices <= 16 ? stack_events : (PtEvent *)calloc(num_devices, sizeof(PtEvent));
    if (!events) {
        (void)pt_replicated_destroy(out);
        return PT_MEMORY;
    }
    if (num_devices <= 16) memset(stack_events, 0, num_devices * sizeof(PtEvent));

    size_t started = 0;
    for (size_t d = 0; d < num_devices; d++) {
        st = pt_upload_buffer_start_with_layout((int)d, host_shards[d], dtype, dims, num_dims,
                                                device_layout, &out->dev[d], &events[d]);
        if (st != PT_OK) break;
        started = d + 1;
    }
    for (size_t d = 0; d < started; d++) {
        PtStatus ev_st = pt_await_and_destroy_event(events[d], "BufferFromHostBuffer event");
        if (st == PT_OK && ev_st != PT_OK) st = ev_st;
    }
    if (events != stack_events) free(events);
    if (st != PT_OK) {
        (void)pt_replicated_destroy(out);
        return st;
    }
    return PT_OK;
}

PtStatus pt_upload_sharded(size_t num_devices, const void *const *host_shards,
                           PJRT_Buffer_Type dtype, const int64_t *dims,
                           size_t num_dims, PtReplicatedBuffer *out) {
    return pt_upload_sharded_with_layout(num_devices, host_shards, dtype, dims, num_dims, NULL, out);
}

PtStatus pt_stage_replicated_async(size_t num_devices, const void *host_data,
                                   PJRT_Buffer_Type dtype, const int64_t *dims,
                                   size_t num_dims, PtReplicatedBuffer *dst,
                                   PtEvent *out_events) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!dst || !dst->dev || dst->num_devices < num_devices || !host_data ||
        num_devices == 0 || num_devices > g_tpu.num_addressable_devices) {
        return PT_ARGUMENT;
    }
    if (out_events) {
        for (size_t d = 0; d < num_devices; d++) out_events[d] = NULL;
    }

    PtEvent stack_events[16];
    PtEvent *events = out_events ? out_events
                                 : (num_devices <= 16 ? stack_events : (PtEvent *)calloc(num_devices, sizeof(PtEvent)));
    if (!events) return PT_MEMORY;
    if (!out_events && num_devices <= 16) memset(stack_events, 0, num_devices * sizeof(PtEvent));

    PtStatus st = PT_OK;
    size_t started = 0;
    for (size_t d = 0; d < num_devices; d++) {
        if (dst->dev[d]) {
            PtStatus dst_err = pt_buffer_destroy(dst->dev[d]);
            dst->dev[d] = NULL;
            if (dst_err != PT_OK) { st = dst_err; break; }
        }
        st = pt_upload_buffer_start_with_layout((int)d, host_data, dtype, dims, num_dims,
                                                NULL, &dst->dev[d], &events[d]);
        if (st != PT_OK) break;
        started = d + 1;
    }
    if (!out_events || st != PT_OK) {
        for (size_t d = 0; d < started; d++) {
            PtStatus ev_st = pt_await_and_destroy_event(events[d], "StageReplicated event");
            events[d] = NULL;
            if (st == PT_OK && ev_st != PT_OK) st = ev_st;
        }
    }
    if (!out_events && events != stack_events) free(events);
    return st;
}

PtStatus pt_stage_sharded_async(size_t num_devices, const void *const *host_shards,
                                PJRT_Buffer_Type dtype, const int64_t *dims,
                                size_t num_dims, PtReplicatedBuffer *dst,
                                PtEvent *out_events) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!dst || !dst->dev || dst->num_devices < num_devices || !host_shards ||
        num_devices == 0 || num_devices > g_tpu.num_addressable_devices) {
        return PT_ARGUMENT;
    }
    for (size_t d = 0; d < num_devices; d++) {
        if (!host_shards[d]) return PT_ARGUMENT;
    }
    if (out_events) {
        for (size_t d = 0; d < num_devices; d++) out_events[d] = NULL;
    }

    PtEvent stack_events[16];
    PtEvent *events = out_events ? out_events
                                 : (num_devices <= 16 ? stack_events : (PtEvent *)calloc(num_devices, sizeof(PtEvent)));
    if (!events) return PT_MEMORY;
    if (!out_events && num_devices <= 16) memset(stack_events, 0, num_devices * sizeof(PtEvent));

    PtStatus st = PT_OK;
    size_t started = 0;
    for (size_t d = 0; d < num_devices; d++) {
        if (dst->dev[d]) {
            PtStatus dst_err = pt_buffer_destroy(dst->dev[d]);
            dst->dev[d] = NULL;
            if (dst_err != PT_OK) { st = dst_err; break; }
        }
        st = pt_upload_buffer_start_with_layout((int)d, host_shards[d], dtype, dims, num_dims,
                                                NULL, &dst->dev[d], &events[d]);
        if (st != PT_OK) break;
        started = d + 1;
    }
    if (!out_events || st != PT_OK) {
        for (size_t d = 0; d < started; d++) {
            PtStatus ev_st = pt_await_and_destroy_event(events[d], "StageSharded event");
            events[d] = NULL;
            if (st == PT_OK && ev_st != PT_OK) st = ev_st;
        }
    }
    if (!out_events && events != stack_events) free(events);
    return st;
}

/* ---- SYB-07 (`psionic#1286`): PSKCACH1 Authenticated PJRT Binary Cache & Low-RAM Compile Guard ---- */

#define PT_KC_HDR_PLAIN    104u
#define PT_KC_HDR_TOTAL    136u
#define PT_KC_BACKEND_TPU  3
#define PT_KC_KIND_PJRT    4
#define PT_KC_MAX_PAYLOAD  (536870912ULL)
#define PT_MB_LOW_RAM_BYTES  (8589934592LL)
#define PT_MB_MAX_HOST_BYTES (17592186044416LL)

static pthread_mutex_t pt_kcache_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t pt_compile_serial_mu = PTHREAD_MUTEX_INITIALIZER;
static int      pt_g_last_cache_hit = 0;
static double   pt_g_last_compile_ms = 0.0;
static int      pt_g_last_compile_workers = 1;
static uint32_t pt_g_kcache_tmp_seq = 0;
static int      pt_g_cache_timeout_fallbacks = 0;

int pt_cache_timeout_fallbacks(void) {
    return __atomic_load_n(&pt_g_cache_timeout_fallbacks, __ATOMIC_RELAXED);
}

int pt_last_kernel_cache_hit(void) {
    pthread_mutex_lock(&pt_kcache_mu);
    int v = pt_g_last_cache_hit;
    pthread_mutex_unlock(&pt_kcache_mu);
    return v;
}

double pt_last_compile_ms(void) {
    pthread_mutex_lock(&pt_kcache_mu);
    double v = pt_g_last_compile_ms;
    pthread_mutex_unlock(&pt_kcache_mu);
    return v;
}

int pt_last_compile_workers(void) {
    pthread_mutex_lock(&pt_kcache_mu);
    int v = pt_g_last_compile_workers;
    pthread_mutex_unlock(&pt_kcache_mu);
    return v;
}

static void pt_record_compile_telemetry(int hit, double compile_ms, int workers) {
    pthread_mutex_lock(&pt_kcache_mu);
    pt_g_last_cache_hit = hit ? 1 : 0;
    pt_g_last_compile_ms = compile_ms >= 0.0 ? compile_ms : 0.0;
    pt_g_last_compile_workers = workers >= 1 ? workers : 1;
    pthread_mutex_unlock(&pt_kcache_mu);
}

static void pt_purge_compiler_arenas(void) {
#if defined(__GLIBC__)
    (void)malloc_trim(0);
#elif defined(__APPLE__)
    (void)malloc_zone_pressure_relief(NULL, 0);
#endif
}

static int pt_ascii_ieq(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + ('a' - 'A'));
        if (ca != cb) return 0;
    }
    return *a == '\0' && *b == '\0';
}

static int64_t pt_parse_env_i64(const char *name, int64_t fallback) {
    const char *v = getenv(name);
    if (!v || !v[0]) return fallback;
    char *end = NULL;
    long long parsed = strtoll(v, &end, 10);
    return (end == v) ? fallback : (int64_t)parsed;
}

static int pt_kc_compute_workers(int *out_purge_arenas) {
    int64_t avail_host = 16LL * 1073741824LL;
    const char *ov = getenv("PSIONIC_HOST_HEADROOM_BYTES");
    if (ov && ov[0]) {
        avail_host = pt_parse_env_i64("PSIONIC_HOST_HEADROOM_BYTES", -1);
    } else {
#if defined(__linux__)
        int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char buf[1024];
            ssize_t n = read(fd, buf, sizeof buf - 1);
            close(fd);
            if (n > 0) {
                buf[n] = '\0';
                const char *p = strstr(buf, "MemAvailable:");
                if (p) {
                    p += 13;
                    while (*p == ' ' || *p == '\t') p++;
                    long long kib = strtoll(p, NULL, 10);
                    if (kib >= 0) avail_host = (int64_t)kib * 1024LL;
                }
            }
        }
#elif defined(__APPLE__)
        uint64_t mem = 0;
        size_t len = sizeof mem;
        if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0 && mem > 0) {
            avail_host = (int64_t)(mem / 2u);
        }
#endif
    }
    int req_w = (int)pt_parse_env_i64("PSIONIC_COMPILE_WORKERS", 0);
    int base_w = (req_w <= 0) ? 4 : (req_w > 16 ? 16 : req_w);
    if (avail_host < 0 || avail_host > PT_MB_MAX_HOST_BYTES) {
        if (out_purge_arenas) *out_purge_arenas = 1;
        return 1;
    }
    if (avail_host < PT_MB_LOW_RAM_BYTES) {
        if (out_purge_arenas) *out_purge_arenas = 1;
        return 1;
    }
    if (out_purge_arenas) *out_purge_arenas = (base_w == 1) ? 1 : 0;
    return base_w;
}

typedef struct {
    uint32_t h[8];
    uint8_t  buf[64];
    uint64_t total;
    size_t   used;
} PtSha256Ctx;

static uint32_t pt_rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void pt_sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = pt_rotr32(w[i - 15], 7) ^ pt_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = pt_rotr32(w[i - 2], 17) ^ pt_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], gv = st[6], hv = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = pt_rotr32(e, 6) ^ pt_rotr32(e, 11) ^ pt_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & gv);
        uint32_t t1 = hv + S1 + ch + k[i] + w[i];
        uint32_t S0 = pt_rotr32(a, 2) ^ pt_rotr32(a, 13) ^ pt_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hv = gv; gv = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += gv; st[7] += hv;
}

static void pt_sha256_init(PtSha256Ctx *ctx) {
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u; ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu; ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
    ctx->total = 0;
    ctx->used = 0;
}

static void pt_sha256_update(PtSha256Ctx *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    ctx->total += (uint64_t)len;
    if (ctx->used > 0) {
        size_t take = 64u - ctx->used;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->used, p, take);
        ctx->used += take;
        p += take;
        len -= take;
        if (ctx->used == 64u) {
            pt_sha256_block(ctx->h, ctx->buf);
            ctx->used = 0;
        }
    }
    while (len >= 64u) {
        pt_sha256_block(ctx->h, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0) {
        memcpy(ctx->buf, p, len);
        ctx->used = len;
    }
}

static void pt_sha256_final(PtSha256Ctx *ctx, uint8_t out[32]) {
    uint8_t tail[128];
    memset(tail, 0, sizeof tail);
    if (ctx->used) memcpy(tail, ctx->buf, ctx->used);
    tail[ctx->used] = 0x80u;
    size_t blocks = (ctx->used + 1u + 8u <= 64u) ? 1u : 2u;
    uint64_t bits = ctx->total * 8ULL;
    size_t len_pos = blocks * 64u - 8u;
    for (int i = 0; i < 8; i++) tail[len_pos + (size_t)i] = (uint8_t)(bits >> (56 - i * 8));
    pt_sha256_block(ctx->h, tail);
    if (blocks == 2u) pt_sha256_block(ctx->h, tail + 64u);
    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = (uint8_t)(ctx->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(ctx->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(ctx->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)ctx->h[i];
    }
}

static void pt_sha256_oneshot(const void *data, size_t len, uint8_t out[32]) {
    PtSha256Ctx c;
    pt_sha256_init(&c);
    if (len > 0) pt_sha256_update(&c, data, len);
    pt_sha256_final(&c, out);
}

static void pt_hmac_sha256(const uint8_t *key, size_t key_len, const void *msg, size_t msg_len, uint8_t out[32]) {
    uint8_t k0[64], pad[64], inner[32];
    memset(k0, 0, sizeof k0);
    if (key_len > 64u) pt_sha256_oneshot(key, key_len, k0);
    else if (key_len > 0) memcpy(k0, key, key_len);
    for (int i = 0; i < 64; i++) pad[i] = k0[i] ^ 0x36u;
    PtSha256Ctx c;
    pt_sha256_init(&c);
    pt_sha256_update(&c, pad, 64u);
    if (msg_len > 0) pt_sha256_update(&c, msg, msg_len);
    pt_sha256_final(&c, inner);
    for (int i = 0; i < 64; i++) pad[i] = k0[i] ^ 0x5cu;
    pt_sha256_init(&c);
    pt_sha256_update(&c, pad, 64u);
    pt_sha256_update(&c, inner, 32u);
    pt_sha256_final(&c, out);
}

static void pt_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu); p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu); p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void pt_wr_u64_le(uint8_t *p, uint64_t v) {
    pt_wr_u32_le(p, (uint32_t)(v & 0xffffffffULL));
    pt_wr_u32_le(p + 4, (uint32_t)(v >> 32));
}

static uint32_t pt_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t pt_rd_u64_le(const uint8_t *p) {
    return (uint64_t)pt_rd_u32_le(p) | ((uint64_t)pt_rd_u32_le(p + 4) << 32);
}

static void pt_sha256_feed_lp(PtSha256Ctx *ctx, const void *data, size_t len) {
    uint8_t lp[4];
    pt_wr_u32_le(lp, (uint32_t)len);
    pt_sha256_update(ctx, lp, 4u);
    if (len > 0) pt_sha256_update(ctx, data, len);
}

static void pt_kc_derive_key(const char *compiler_id, const uint8_t mlir_sha[32],
                             const char *topo_desc, const char *abi_fp,
                             const char *plugin_tag, const uint8_t *opts_proto, size_t opts_len,
                             uint8_t out_key32[32], char out_hex64[65]) {
    uint8_t dom[23];
    memcpy(dom, "psionic.kcache.key.v1", 21u);
    dom[21] = 0;
    dom[22] = (uint8_t)PT_KC_BACKEND_TPU;
    PtSha256Ctx ctx;
    pt_sha256_init(&ctx);
    pt_sha256_update(&ctx, dom, 23u);
    pt_sha256_feed_lp(&ctx, compiler_id, strlen(compiler_id));
    pt_sha256_update(&ctx, mlir_sha, 32u);
    pt_sha256_feed_lp(&ctx, topo_desc, strlen(topo_desc));
    pt_sha256_feed_lp(&ctx, abi_fp, strlen(abi_fp));
    pt_sha256_feed_lp(&ctx, plugin_tag, strlen(plugin_tag));
    pt_sha256_feed_lp(&ctx, opts_proto, opts_len);
    pt_sha256_final(&ctx, out_key32);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex64[i * 2]     = hex[out_key32[i] >> 4];
        out_hex64[i * 2 + 1] = hex[out_key32[i] & 15u];
    }
    out_hex64[64] = '\0';
}

static void pt_kc_header_mac(const uint8_t key32[32], const uint8_t hdr104[PT_KC_HDR_PLAIN], uint8_t out_mac32[32]) {
    uint8_t msg[22u + PT_KC_HDR_PLAIN];
    memcpy(msg, "psionic.kcache.hdr.v1", 21u);
    msg[21] = 0;
    memcpy(msg + 22u, hdr104, PT_KC_HDR_PLAIN);
    pt_hmac_sha256(key32, 32u, msg, sizeof msg, out_mac32);
}

static void pt_kc_seal_header(uint32_t arch_code, uint64_t driver_stamp, uint64_t payload_bytes,
                              const uint8_t key32[32], const uint8_t payload_sha[32],
                              uint8_t out_hdr136[PT_KC_HDR_TOTAL]) {
    memset(out_hdr136, 0, PT_KC_HDR_PLAIN);
    memcpy(out_hdr136, "PSKCACH1", 8u);
    pt_wr_u32_le(out_hdr136 + 8,  1u);
    pt_wr_u32_le(out_hdr136 + 12, (uint32_t)PT_KC_BACKEND_TPU);
    pt_wr_u32_le(out_hdr136 + 16, (uint32_t)PT_KC_KIND_PJRT);
    pt_wr_u32_le(out_hdr136 + 20, arch_code);
    pt_wr_u64_le(out_hdr136 + 24, driver_stamp);
    pt_wr_u64_le(out_hdr136 + 32, payload_bytes);
    memcpy(out_hdr136 + 40, key32, 32u);
    memcpy(out_hdr136 + 72, payload_sha, 32u);
    pt_kc_header_mac(key32, out_hdr136, out_hdr136 + PT_KC_HDR_PLAIN);
}

static int pt_kc_verify_entry(uint32_t expected_arch, uint64_t expected_driver, const uint8_t expected_key32[32],
                              const uint8_t hdr136[PT_KC_HDR_TOTAL], uint64_t actual_bytes,
                              const uint8_t actual_sha[32]) {
    if (expected_arch == 0 || expected_driver == 0) return 0;
    if (memcmp(hdr136, "PSKCACH1", 8u) != 0) return 0;
    if (pt_rd_u32_le(hdr136 + 8)  != 1u ||
        pt_rd_u32_le(hdr136 + 12) != (uint32_t)PT_KC_BACKEND_TPU ||
        pt_rd_u32_le(hdr136 + 16) != (uint32_t)PT_KC_KIND_PJRT ||
        pt_rd_u32_le(hdr136 + 20) != expected_arch ||
        pt_rd_u64_le(hdr136 + 24) != expected_driver) {
        return 0;
    }
    uint64_t pbytes = pt_rd_u64_le(hdr136 + 32);
    if (pbytes == 0 || pbytes > PT_KC_MAX_PAYLOAD || pbytes != actual_bytes) return 0;
    uint8_t want_mac[32];
    pt_kc_header_mac(expected_key32, hdr136, want_mac);
    uint8_t diff = 0;
    for (int i = 0; i < 32; i++) {
        diff |= hdr136[40 + i] ^ expected_key32[i];
        diff |= hdr136[72 + i] ^ actual_sha[i];
        diff |= hdr136[104 + i] ^ want_mac[i];
    }
    return diff == 0 ? 1 : 0;
}

static int pt_kc_mkdir_p_0700(const char *dir) {
    if (!dir || !dir[0]) return 0;
    char tmp[576];
    int n = snprintf(tmp, sizeof tmp, "%s", dir);
    if (n <= 0 || (size_t)n >= sizeof tmp) return 0;
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') { *p = '\0'; (void)mkdir(tmp, 0700); *p = '/'; }
    }
    if (mkdir(tmp, 0700) == 0) {
        (void)chmod(tmp, 0700);
        return 1;
    }
    struct stat st;
    return (stat(tmp, &st) == 0 && S_ISDIR(st.st_mode)) ? 1 : 0;
}

#define PT_KC_DEFAULT_TIMEOUT_MS 120000LL
#define PT_KC_MAX_TIMEOUT_MS     600000LL
#define PT_KC_MAX_BACKOFF_SHIFT  6
#define PT_KC_LOCK_ACQUIRED      0
#define PT_KC_LOCK_RETRY         1
#define PT_KC_LOCK_FAIL_OPEN     2
#define PT_KC_ERR_NONE           0
#define PT_KC_ERR_WOULDBLOCK     1
#define PT_KC_ERR_INTR           2
#define PT_KC_ERR_IO_OR_SPACE    3

static int64_t pt_kc_clamp_timeout_ms(int64_t requested_ms) {
    if (requested_ms <= 0) return PT_KC_DEFAULT_TIMEOUT_MS;
    if (requested_ms < PT_KC_MAX_TIMEOUT_MS) return requested_ms;
    return PT_KC_MAX_TIMEOUT_MS;
}

static int pt_kc_lock_step(int err_kind, int64_t elapsed_ms, int64_t req_timeout_ms,
                           int attempt, int64_t *out_sleep_ms) {
    if (!out_sleep_ms) return PT_KC_LOCK_FAIL_OPEN;
    *out_sleep_ms = 0;
    if (elapsed_ms < 0 || attempt < 0) return PT_KC_LOCK_FAIL_OPEN;
    if (err_kind == PT_KC_ERR_NONE) return PT_KC_LOCK_ACQUIRED;
    if (err_kind != PT_KC_ERR_WOULDBLOCK && err_kind != PT_KC_ERR_INTR) return PT_KC_LOCK_FAIL_OPEN;
    int64_t limit_ms = pt_kc_clamp_timeout_ms(req_timeout_ms);
    if (elapsed_ms >= limit_ms) return PT_KC_LOCK_FAIL_OPEN;
    if (err_kind == PT_KC_ERR_INTR) return PT_KC_LOCK_RETRY;
    int shift = attempt < PT_KC_MAX_BACKOFF_SHIFT ? attempt : PT_KC_MAX_BACKOFF_SHIFT;
    int64_t backed_ms = (int64_t)(1u << (unsigned)shift);
    int64_t rem_ms = limit_ms - elapsed_ms;
    *out_sleep_ms = backed_ms < rem_ms ? backed_ms : rem_ms;
    return PT_KC_LOCK_RETRY;
}

static int64_t pt_kc_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000L);
}

static int pt_kc_is_io_err(int err_no) {
    return err_no == EIO || err_no == EROFS || err_no == ENOSPC ||
           err_no == EDQUOT || err_no == EACCES || err_no == EPERM;
}

static void pt_kc_record_fallback(const char *reason, int err_no, int64_t timeout_ms, const char *path) {
    int total = __atomic_add_fetch(&pt_g_cache_timeout_fallbacks, 1, __ATOMIC_RELAXED);
    fprintf(stderr,
            "[psionic-kcache] WARN backend=tpu event=cache_fail_open reason=%s errno=%d timeout_ms=%lld fallbacks=%d path=%s\n",
            reason ? reason : "unknown", err_no, (long long)timeout_ms, total, (path && path[0]) ? path : "-");
}

static int pt_kc_lock_manifest(const char *cache_path, int exclusive, int *out_bypass) {
    if (out_bypass) *out_bypass = 0;
    if (!cache_path || !cache_path[0]) return -1;
    const char *slash = strrchr(cache_path, '/');
    if (!slash || slash == cache_path) return -1;
    size_t dlen = (size_t)(slash - cache_path);
    char lock_path[832];
    if (dlen + 16u >= sizeof lock_path) return -1;
    memcpy(lock_path, cache_path, dlen);
    snprintf(lock_path + dlen, sizeof lock_path - dlen, "/manifest.lock");

    int64_t req_ms = pt_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0);
    int64_t limit_ms = pt_kc_clamp_timeout_ms(req_ms);
    int lfd = open(lock_path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (lfd < 0) {
        int e = errno;
        if (pt_kc_is_io_err(e)) {
            pt_kc_record_fallback("io_error", e, limit_ms, lock_path);
            if (out_bypass) *out_bypass = 1;
        }
        return -1;
    }
    int64_t t0_ms = pt_kc_mono_ms();
    int attempt = 0;
    for (;;) {
        int op = (exclusive ? LOCK_EX : LOCK_SH) | LOCK_NB;
        int rc = flock(lfd, op);
        int e = (rc == 0) ? 0 : errno;
        int kind = PT_KC_ERR_IO_OR_SPACE;
        if (rc == 0) kind = PT_KC_ERR_NONE;
        else if (e == EWOULDBLOCK || e == EAGAIN) kind = PT_KC_ERR_WOULDBLOCK;
        else if (e == EINTR) kind = PT_KC_ERR_INTR;

        int64_t elapsed_ms = pt_kc_mono_ms() - t0_ms;
        if (elapsed_ms < 0) elapsed_ms = 0;
        int64_t sleep_ms = 0;
        int act = pt_kc_lock_step(kind, elapsed_ms, req_ms, attempt, &sleep_ms);
        if (act == PT_KC_LOCK_ACQUIRED) return lfd;
        if (act == PT_KC_LOCK_FAIL_OPEN) {
            close(lfd);
            pt_kc_record_fallback(kind == PT_KC_ERR_WOULDBLOCK || kind == PT_KC_ERR_INTR ? "lock_timeout" : "io_error",
                                  e, limit_ms, lock_path);
            if (out_bypass) *out_bypass = 1;
            return -1;
        }
        if (sleep_ms > 0) {
            struct timespec req;
            req.tv_sec = (time_t)(sleep_ms / 1000LL);
            req.tv_nsec = (long)((sleep_ms % 1000LL) * 1000000LL);
            (void)nanosleep(&req, NULL);
        }
        if (kind == PT_KC_ERR_WOULDBLOCK) attempt++;
    }
}

static void pt_kc_unlock_manifest(int lfd) {
    if (lfd >= 0) {
        (void)flock(lfd, LOCK_UN);
        close(lfd);
    }
}

static int pt_kc_cache_dir(char *out, size_t cap) {
    const char *kc = getenv("PSIONIC_KERNEL_CACHE");
    if (kc && kc[0] && (strcmp(kc, "0") == 0 || pt_ascii_ieq(kc, "false") ||
                        pt_ascii_ieq(kc, "no") || pt_ascii_ieq(kc, "off"))) {
        return 0;
    }
    const char *dir = getenv("PSIONIC_KERNEL_CACHE_DIR");
    if (dir && dir[0]) {
        int n = snprintf(out, cap, "%s", dir);
        if (n <= 0 || (size_t)n >= cap) return 0;
        if (!pt_kc_mkdir_p_0700(out)) {
            if (pt_kc_is_io_err(errno)) {
                pt_kc_record_fallback("io_error", errno, pt_kc_clamp_timeout_ms(pt_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0)), out);
            }
            return 0;
        }
        return 1;
    }
    const char *home = getenv("HOME");
    if (!home || !home[0]) return 0;
    int n = snprintf(out, cap, "%s/.openagents/cache/psionic-kernels", home);
    if (n <= 0 || (size_t)n >= cap) return 0;
    if (!pt_kc_mkdir_p_0700(out)) {
        if (pt_kc_is_io_err(errno)) {
            pt_kc_record_fallback("io_error", errno, pt_kc_clamp_timeout_ms(pt_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0)), out);
        }
        return 0;
    }
    return 1;
}

static uint64_t pt_fnv1a64(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static int pt_kc_can_serialize(void) {
    return g_tpu.api &&
           PT_API_HAS(g_tpu.api, PJRT_LoadedExecutable_GetExecutable) &&
           PT_API_HAS(g_tpu.api, PJRT_Executable_Serialize) &&
           PT_API_HAS(g_tpu.api, PJRT_Executable_Destroy) &&
           PT_API_HAS(g_tpu.api, PJRT_Executable_DeserializeAndLoad);
}

static uint8_t *pt_kc_read_verified(const char *path, uint32_t expected_arch, uint64_t expected_drv,
                                    const uint8_t expected_key32[32], size_t *out_len, int *out_bypass) {
    if (out_len) *out_len = 0;
    if (out_bypass) *out_bypass = 0;
    int bypass = 0;
    int lfd = pt_kc_lock_manifest(path, 0, &bypass);
    if (lfd < 0) {
        if (out_bypass) *out_bypass = bypass;
        return NULL;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (pt_kc_is_io_err(errno)) {
            pt_kc_record_fallback("io_error", errno, pt_kc_clamp_timeout_ms(pt_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0)), path);
            if (out_bypass) *out_bypass = 1;
        }
        pt_kc_unlock_manifest(lfd);
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= (off_t)PT_KC_HDR_TOTAL ||
        (uint64_t)(st.st_size - (off_t)PT_KC_HDR_TOTAL) > PT_KC_MAX_PAYLOAD) {
        close(fd);
        pt_kc_unlock_manifest(lfd);
        return NULL;
    }
    size_t total = (size_t)st.st_size;
    uint8_t *blob = (uint8_t *)malloc(total);
    if (!blob) { close(fd); pt_kc_unlock_manifest(lfd); return NULL; }
    size_t got = 0;
    int rd_err = 0;
    while (got < total) {
        ssize_t r = read(fd, blob + got, total - got);
        if (r < 0) { if (errno == EINTR) continue; rd_err = errno; break; }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(fd);
    pt_kc_unlock_manifest(lfd);
    if (got != total) {
        if (rd_err && pt_kc_is_io_err(rd_err)) {
            pt_kc_record_fallback("io_error", rd_err, pt_kc_clamp_timeout_ms(pt_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0)), path);
            if (out_bypass) *out_bypass = 1;
        }
        free(blob);
        return NULL;
    }
    size_t plen = total - PT_KC_HDR_TOTAL;
    uint8_t psha[32];
    pt_sha256_oneshot(blob + PT_KC_HDR_TOTAL, plen, psha);
    if (!pt_kc_verify_entry(expected_arch, expected_drv, expected_key32, blob, (uint64_t)plen, psha)) {
        free(blob);
        return NULL;
    }
    uint8_t *payload = (uint8_t *)malloc(plen);
    if (!payload) { free(blob); return NULL; }
    memcpy(payload, blob + PT_KC_HDR_TOTAL, plen);
    free(blob);
    if (out_len) *out_len = plen;
    return payload;
}

static void pt_kc_write_atomic(const char *path, uint32_t arch_code, uint64_t driver_stamp,
                               const uint8_t key32[32], const uint8_t *payload, size_t plen) {
    if (!path || !path[0] || !payload || plen == 0 || (uint64_t)plen > PT_KC_MAX_PAYLOAD) return;
    int bypass = 0;
    int lfd = pt_kc_lock_manifest(path, 1, &bypass);
    if (lfd < 0) return;

    int64_t limit_ms = pt_kc_clamp_timeout_ms(pt_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0));
    uint8_t psha[32], hdr[PT_KC_HDR_TOTAL];
    pt_sha256_oneshot(payload, plen, psha);
    pt_kc_seal_header(arch_code, driver_stamp, (uint64_t)plen, key32, psha, hdr);

    uint32_t seq = __atomic_add_fetch(&pt_g_kcache_tmp_seq, 1u, __ATOMIC_RELAXED);
    char tmp[832];
    int n = snprintf(tmp, sizeof tmp, "%s.tmp.%d.%u", path, (int)getpid(), seq);
    if (n <= 0 || (size_t)n >= sizeof tmp) { pt_kc_unlock_manifest(lfd); return; }
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        if (pt_kc_is_io_err(errno)) pt_kc_record_fallback("io_error", errno, limit_ms, tmp);
        pt_kc_unlock_manifest(lfd);
        return;
    }
    int ok = 1;
    int io_err = 0;
    size_t hw = 0;
    while (hw < PT_KC_HDR_TOTAL) {
        ssize_t w = write(fd, hdr + hw, PT_KC_HDR_TOTAL - hw);
        if (w < 0) { if (errno == EINTR) continue; io_err = errno; ok = 0; break; }
        hw += (size_t)w;
    }
    size_t pw = 0;
    while (ok && pw < plen) {
        ssize_t w = write(fd, payload + pw, plen - pw);
        if (w < 0) { if (errno == EINTR) continue; io_err = errno; ok = 0; break; }
        pw += (size_t)w;
    }
    if (ok && fsync(fd) != 0) { io_err = errno; ok = 0; }
    if (close(fd) != 0) { if (!io_err) io_err = errno; ok = 0; }
    if (!ok || rename(tmp, path) != 0) {
        if (!io_err) io_err = errno;
        if (pt_kc_is_io_err(io_err)) pt_kc_record_fallback("io_error", io_err, limit_ms, path);
        unlink(tmp);
    }
    pt_kc_unlock_manifest(lfd);
}

PtStatus pt_compile_mlir(const char *mlir_code, size_t mlir_len,
                         const uint8_t *compile_options, size_t compile_options_len,
                         PtExecutable *out_exec, double *seconds) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!mlir_code || mlir_len == 0 || !out_exec || (compile_options_len > 0 && !compile_options)) {
        return PT_ARGUMENT;
    }
    *out_exec = NULL;

    uint8_t default_opts[64];
    size_t default_opts_len = 0;
    if (!compile_options || compile_options_len == 0) {
        PtCompileOptions d = {
            .num_replicas = 1,
            .num_partitions = 1,
            .use_spmd_partitioning = false,
            .device_ids = NULL,
            .num_device_ids = 0
        };
        PtStatus os = pt_serialize_compile_options(&d, default_opts, sizeof default_opts, &default_opts_len);
        if (os != PT_OK) return os;
        compile_options = default_opts;
        compile_options_len = default_opts_len;
    }

    int purge_arenas = 0;
    int workers = pt_kc_compute_workers(&purge_arenas);
    double began = pt_seconds();

    char cache_path[768] = "";
    uint8_t key32[32];
    uint32_t arch_code = (uint32_t)(((g_tpu.num_devices & 0xFFFFu) << 16) |
                                    (g_tpu.num_addressable_devices & 0xFFFFu));
    if (arch_code == 0) arch_code = 1u;
    uint64_t drv_stamp = 1ULL;
    int use_cache = 0;

    if (pt_kc_can_serialize() && compile_options_len <= 4608u) {
        char dir[512];
        if (pt_kc_cache_dir(dir, sizeof dir)) {
            const char *cid = getenv("PSIONIC_COAX_COMPILER_ID");
            if (!cid || !cid[0]) cid = "coax0-0.54.2";
            char topo_desc[224], abi_fp[256], plugin_tag[128];
            snprintf(topo_desc, sizeof topo_desc, "kind=%.96s;global=%zu;local=%zu;proc=%d/%d",
                     g_tpu.device_kind[0] ? g_tpu.device_kind : "tpu",
                     g_tpu.num_devices, g_tpu.num_addressable_devices,
                     g_tpu.node_id, g_tpu.num_nodes);
            const char *abi_ov = getenv("PSIONIC_TPU_ABI_FINGERPRINT");
            if (abi_ov && abi_ov[0]) {
                snprintf(abi_fp, sizeof abi_fp, "%.240s", abi_ov);
            } else {
                struct stat lst;
                unsigned long long lsz = 0, lmtime = 0;
                if (g_tpu.library_path[0] && stat(g_tpu.library_path, &lst) == 0) {
                    lsz = (unsigned long long)lst.st_size;
                    lmtime = (unsigned long long)lst.st_mtime;
                }
                snprintf(abi_fp, sizeof abi_fp, "pjrt_%d_%d;plat=%.32s;ver=%.96s;lib=%llu_%llu",
                         g_tpu.api->pjrt_api_version.major_version,
                         g_tpu.api->pjrt_api_version.minor_version,
                         g_tpu.platform_name[0] ? g_tpu.platform_name : "tpu",
                         g_tpu.platform_version[0] ? g_tpu.platform_version : "0",
                         lsz, lmtime);
            }
            snprintf(plugin_tag, sizeof plugin_tag, "%.120s",
                     g_tpu.platform_version[0] ? g_tpu.platform_version : "pjrt");
            drv_stamp = pt_fnv1a64(abi_fp);
            uint8_t mlir_sha[32];
            pt_sha256_oneshot(mlir_code, mlir_len, mlir_sha);
            char hex64[65];
            pt_kc_derive_key(cid, mlir_sha, topo_desc, abi_fp, plugin_tag,
                             compile_options, compile_options_len, key32, hex64);
            int pn = snprintf(cache_path, sizeof cache_path, "%s/tpu-%s.pskc", dir, hex64);
            if (pn > 0 && (size_t)pn < sizeof cache_path) use_cache = 1;
        }
    }

    if (use_cache) {
        size_t ser_len = 0;
        int bypass = 0;
        uint8_t *ser_bytes = pt_kc_read_verified(cache_path, arch_code, drv_stamp, key32, &ser_len, &bypass);
        if (bypass) {
            use_cache = 0;
        } else if (ser_bytes) {
            PtExecutable loaded = NULL;
            if (pt_executable_deserialize_and_load(ser_bytes, ser_len, &loaded, NULL) == PT_OK && loaded) {
                free(ser_bytes);
                double elapsed_s = pt_seconds() - began;
                pt_record_compile_telemetry(1, elapsed_s * 1000.0, workers);
                if (seconds) *seconds = elapsed_s;
                *out_exec = loaded;
                return PT_OK;
            }
            free(ser_bytes);
        }
    }

    if (workers <= 1) pthread_mutex_lock(&pt_compile_serial_mu);
    char *code_copy = (char *)malloc(mlir_len + 1);
    if (!code_copy) {
        if (workers <= 1) pthread_mutex_unlock(&pt_compile_serial_mu);
        return PT_MEMORY;
    }
    memcpy(code_copy, mlir_code, mlir_len);
    code_copy[mlir_len] = '\0';

    PJRT_Program prog;
    memset(&prog, 0, sizeof prog);
    prog.struct_size = PJRT_Program_STRUCT_SIZE;
    prog.code = code_copy;
    prog.code_size = mlir_len;
    prog.format = "mlir";
    prog.format_size = 4;

    PJRT_Client_Compile_Args ca;
    memset(&ca, 0, sizeof ca);
    ca.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
    ca.client = g_tpu.client;
    ca.program = &prog;
    ca.compile_options = (const char *)compile_options;
    ca.compile_options_size = compile_options_len;

    __atomic_add_fetch(&pt_g_pjrt_compile_calls, 1ULL, __ATOMIC_RELAXED);
    PtStatus st = pt_consume_error(g_tpu.api->PJRT_Client_Compile(&ca), "PJRT_Client_Compile", PT_COMPILE);
    free(code_copy);
    if (st != PT_OK || !ca.executable) {
        if (workers <= 1) pthread_mutex_unlock(&pt_compile_serial_mu);
        if (seconds) *seconds = pt_seconds() - began;
        if (st == PT_OK) {
            pt_note("PJRT_Client_Compile returned NULL executable");
            return PT_COMPILE;
        }
        return st;
    }
    if (use_cache) {
        uint8_t *ser_out = NULL;
        size_t ser_sz = 0;
        if (pt_executable_serialize(ca.executable, &ser_out, &ser_sz) == PT_OK && ser_out && ser_sz > 0) {
            pt_kc_write_atomic(cache_path, arch_code, drv_stamp, key32, ser_out, ser_sz);
            free(ser_out);
        }
    }
    if (workers <= 1) pthread_mutex_unlock(&pt_compile_serial_mu);
    if (purge_arenas) pt_purge_compiler_arenas();

    double elapsed_s = pt_seconds() - began;
    pt_record_compile_telemetry(0, elapsed_s * 1000.0, workers);
    if (seconds) *seconds = elapsed_s;
    *out_exec = ca.executable;
    return PT_OK;
}

typedef struct {
    int64_t id;
    int process_index;
    int x, y, z, core;
    int has_coords;
    int64_t major_key;
    int64_t minor_key;
} PtTopoDev;

static int pt_topo_dev_cmp(const void *a, const void *b) {
    const PtTopoDev *da = (const PtTopoDev *)a;
    const PtTopoDev *db = (const PtTopoDev *)b;
    if (da->major_key != db->major_key) return da->major_key < db->major_key ? -1 : 1;
    if (da->minor_key != db->minor_key) return da->minor_key < db->minor_key ? -1 : 1;
    if (da->id != db->id) return da->id < db->id ? -1 : 1;
    return 0;
}

PtStatus pt_build_topology_device_ids(int tp_ways, int64_t *out_ids, size_t cap,
                                      size_t *out_count) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!out_ids || !out_count || tp_ways < 1) return PT_ARGUMENT;
    size_t n = g_tpu.num_devices;
    if (n == 0 || !g_tpu.devices) {
        n = g_tpu.num_addressable_devices;
        if (n == 0 || n > cap) return PT_ARGUMENT;
        for (size_t i = 0; i < n; i++) {
            int did = (int)i;
            (void)pt_device_id((int)i, &did);
            out_ids[i] = (int64_t)did;
        }
        *out_count = n;
        return PT_OK;
    }
    if (n > cap) return PT_ARGUMENT;

    PtTopoDev *devs = (PtTopoDev *)calloc(n, sizeof(PtTopoDev));
    if (!devs) return PT_MEMORY;

    int all_have_coords = 1;
    int max_x = 0, max_y = 0, max_z = 0, max_core = 0;
    int max_proc = 0;

    for (size_t i = 0; i < n; i++) {
        devs[i].id = (int64_t)i;
        devs[i].process_index = (int)(i / (g_tpu.num_addressable_devices > 0 ? g_tpu.num_addressable_devices : 1));
        if (!PT_API_HAS(g_tpu.api, PJRT_Device_GetDescription)) {
            all_have_coords = 0;
            continue;
        }
        PJRT_Device_GetDescription_Args dga;
        memset(&dga, 0, sizeof dga);
        dga.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE;
        dga.device = g_tpu.devices[i];
        if (pt_consume_error(g_tpu.api->PJRT_Device_GetDescription(&dga),
                             "PJRT_Device_GetDescription(topo)", PT_DEVICE) != PT_OK ||
            !dga.device_description) {
            all_have_coords = 0;
            continue;
        }
        if (PT_API_HAS(g_tpu.api, PJRT_DeviceDescription_Id)) {
            PJRT_DeviceDescription_Id_Args ia;
            memset(&ia, 0, sizeof ia);
            ia.struct_size = PJRT_DeviceDescription_Id_Args_STRUCT_SIZE;
            ia.device_description = dga.device_description;
            if (pt_consume_error(g_tpu.api->PJRT_DeviceDescription_Id(&ia),
                                 "PJRT_DeviceDescription_Id(topo)", PT_DEVICE) == PT_OK) {
                devs[i].id = (int64_t)ia.id;
            }
        }
        if (PT_API_HAS(g_tpu.api, PJRT_DeviceDescription_ProcessIndex)) {
            PJRT_DeviceDescription_ProcessIndex_Args pa;
            memset(&pa, 0, sizeof pa);
            pa.struct_size = PJRT_DeviceDescription_ProcessIndex_Args_STRUCT_SIZE;
            pa.device_description = dga.device_description;
            if (pt_consume_error(g_tpu.api->PJRT_DeviceDescription_ProcessIndex(&pa),
                                 "PJRT_DeviceDescription_ProcessIndex(topo)", PT_DEVICE) == PT_OK) {
                devs[i].process_index = pa.process_index;
            }
        }
        if (devs[i].process_index > max_proc) max_proc = devs[i].process_index;

        if (PT_API_HAS(g_tpu.api, PJRT_DeviceDescription_Attributes)) {
            PJRT_DeviceDescription_Attributes_Args aa;
            memset(&aa, 0, sizeof aa);
            aa.struct_size = PJRT_DeviceDescription_Attributes_Args_STRUCT_SIZE;
            aa.device_description = dga.device_description;
            if (pt_consume_error(g_tpu.api->PJRT_DeviceDescription_Attributes(&aa),
                                 "PJRT_DeviceDescription_Attributes(topo)", PT_DEVICE) == PT_OK &&
                aa.attributes) {
                for (size_t k = 0; k < aa.num_attributes; k++) {
                    const PJRT_NamedValue *nv = &aa.attributes[k];
                    if (!nv->name) continue;
                    if (nv->name_size == 6 && memcmp(nv->name, "coords", 6) == 0 &&
                        nv->type == PJRT_NamedValue_kInt64List && nv->int64_array_value &&
                        nv->value_size >= 2) {
                        devs[i].x = (int)nv->int64_array_value[0];
                        devs[i].y = (int)nv->int64_array_value[1];
                        devs[i].z = nv->value_size >= 3 ? (int)nv->int64_array_value[2] : 0;
                        devs[i].has_coords = 1;
                    } else if (nv->name_size == 12 && memcmp(nv->name, "core_on_chip", 12) == 0 &&
                               nv->type == PJRT_NamedValue_kInt64) {
                        devs[i].core = (int)nv->int64_value;
                    }
                }
            }
        }
        if (!devs[i].has_coords) {
            all_have_coords = 0;
        } else {
            if (devs[i].x > max_x) max_x = devs[i].x;
            if (devs[i].y > max_y) max_y = devs[i].y;
            if (devs[i].z > max_z) max_z = devs[i].z;
            if (devs[i].core > max_core) max_core = devs[i].core;
        }
    }

    size_t n_local = g_tpu.num_addressable_devices > 0 ? g_tpu.num_addressable_devices : 1;
    int nx = max_x + 1, ny = max_y + 1, nz = max_z + 1, ncores = max_core + 1;

    if (!all_have_coords || (size_t)tp_ways <= n_local ||
        (size_t)nx * (size_t)ny * (size_t)nz * (size_t)ncores != n) {
        /* Host-major ordering: guarantees every group of tp_ways <= n_local devices stays 100%
           inside a single physical host (0 inter-host optical hops!), while ordering hosts by
           their physical min (z, y, x) torus coordinates when available. */
        int n_procs = max_proc + 1;
        int *hmin_x = (int *)malloc((size_t)n_procs * sizeof(int));
        int *hmin_y = (int *)malloc((size_t)n_procs * sizeof(int));
        int *hmin_z = (int *)malloc((size_t)n_procs * sizeof(int));
        if (hmin_x && hmin_y && hmin_z) {
            for (int p = 0; p < n_procs; p++) {
                hmin_x[p] = 1000000;
                hmin_y[p] = 1000000;
                hmin_z[p] = 1000000;
            }
            for (size_t i = 0; i < n; i++) {
                int p = devs[i].process_index;
                if (p >= 0 && p < n_procs && devs[i].has_coords) {
                    if (devs[i].x < hmin_x[p]) hmin_x[p] = devs[i].x;
                    if (devs[i].y < hmin_y[p]) hmin_y[p] = devs[i].y;
                    if (devs[i].z < hmin_z[p]) hmin_z[p] = devs[i].z;
                }
            }
            for (size_t i = 0; i < n; i++) {
                int p = devs[i].process_index;
                if (all_have_coords && p >= 0 && p < n_procs && hmin_x[p] < 1000000) {
                    devs[i].major_key = (((int64_t)hmin_z[p] * 256 + (int64_t)hmin_y[p]) * 256 +
                                         (int64_t)hmin_x[p]) * 65536 + (int64_t)p;
                    devs[i].minor_key = (((int64_t)devs[i].z * 256 + (int64_t)devs[i].y) * 256 +
                                         (int64_t)devs[i].x) * 16 + (int64_t)devs[i].core;
                } else {
                    devs[i].major_key = (int64_t)p;
                    devs[i].minor_key = devs[i].id;
                }
            }
        } else {
            for (size_t i = 0; i < n; i++) {
                devs[i].major_key = (int64_t)devs[i].process_index;
                devs[i].minor_key = devs[i].id;
            }
        }
        free(hmin_x);
        free(hmin_y);
        free(hmin_z);
    } else {
        /* Multi-host compact physical 2D/3D sub-cube tiling aligned with host footprints! */
        int hdx = 1, hdy = 1, hdz = 1;
        {
            int p0 = devs[0].process_index;
            int minx = devs[0].x, maxx = devs[0].x;
            int miny = devs[0].y, maxy = devs[0].y;
            int minz = devs[0].z, maxz = devs[0].z;
            for (size_t i = 1; i < n; i++) {
                if (devs[i].process_index != p0) continue;
                if (devs[i].x < minx) minx = devs[i].x;
                if (devs[i].x > maxx) maxx = devs[i].x;
                if (devs[i].y < miny) miny = devs[i].y;
                if (devs[i].y > maxy) maxy = devs[i].y;
                if (devs[i].z < minz) minz = devs[i].z;
                if (devs[i].z > maxz) maxz = devs[i].z;
            }
            hdx = maxx - minx + 1;
            hdy = maxy - miny + 1;
            hdz = maxz - minz + 1;
        }
        int chips_per_tp = tp_ways / ncores;
        int best_tx = 1, best_ty = 1, best_tz = 1, best_score = 1000000;
        for (int tx = 1; tx <= nx; tx++) {
            if (nx % tx != 0 || chips_per_tp % tx != 0) continue;
            for (int ty = 1; ty <= ny; ty++) {
                if (ny % ty != 0 || (chips_per_tp / tx) % ty != 0) continue;
                int tz = chips_per_tp / (tx * ty);
                if (tz < 1 || tz > nz || nz % tz != 0) continue;
                int host_aligned = (tx % hdx == 0 && ty % hdy == 0 && tz % hdz == 0) ? 0 : 1000;
                int score = host_aligned + (tx + ty + tz) * 10;
                if (score < best_score) {
                    best_score = score;
                    best_tx = tx;
                    best_ty = ty;
                    best_tz = tz;
                }
            }
        }
        int gnx = nx / best_tx;
        int gny = ny / best_ty;
        for (size_t i = 0; i < n; i++) {
            int gx = devs[i].x / best_tx, gy = devs[i].y / best_ty, gz = devs[i].z / best_tz;
            int lx = devs[i].x % best_tx, ly = devs[i].y % best_ty, lz = devs[i].z % best_tz;
            devs[i].major_key = ((int64_t)gz * gny + (int64_t)gy) * gnx + (int64_t)gx;
            devs[i].minor_key = (((int64_t)lz * best_ty + (int64_t)ly) * best_tx + (int64_t)lx) *
                                ncores + (int64_t)devs[i].core;
        }
    }

    qsort(devs, n, sizeof(PtTopoDev), pt_topo_dev_cmp);
    for (size_t i = 0; i < n; i++) out_ids[i] = devs[i].id;
    *out_count = n;
    free(devs);
    return PT_OK;
}

PtStatus pt_compile_mlir_pmap_ordered(const char *mlir_code, size_t mlir_len,
                                      int num_replicas, const int64_t *device_ids,
                                      size_t num_device_ids, PtExecutable *out_exec,
                                      double *seconds) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (num_replicas < 1 || num_replicas > 4096) return PT_ARGUMENT;

    int64_t local_ids[64];
    const int64_t *use_ids = device_ids;
    size_t use_n = num_device_ids;
    if ((!use_ids || use_n == 0) &&
        (size_t)num_replicas <= g_tpu.num_addressable_devices && (size_t)num_replicas <= 64) {
        for (int i = 0; i < num_replicas; i++) {
            int did = i;
            if (pt_device_id(i, &did) == PT_OK) local_ids[i] = (int64_t)did;
            else local_ids[i] = (int64_t)i;
        }
        use_ids = local_ids;
        use_n = (size_t)num_replicas;
    }

    PtCompileOptions opts = {
        .num_replicas = num_replicas,
        .num_partitions = 1,
        .use_spmd_partitioning = false,
        .device_ids = use_n > 0 ? use_ids : NULL,
        .num_device_ids = use_n
    };
    uint8_t pb[4352];
    size_t pb_len = 0;
    PtStatus st = pt_serialize_compile_options(&opts, pb, sizeof pb, &pb_len);
    if (st != PT_OK) return st;
    return pt_compile_mlir(mlir_code, mlir_len, pb, pb_len, out_exec, seconds);
}

PtStatus pt_compile_mlir_pmap(const char *mlir_code, size_t mlir_len,
                              int num_replicas, PtExecutable *out_exec, double *seconds) {
    return pt_compile_mlir_pmap_ordered(mlir_code, mlir_len, num_replicas, NULL, 0, out_exec, seconds);
}

static int pt_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static void pt_format_hex32(const uint8_t d32[32], char out_hex64[65]) {
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex64[i * 2]     = hex[d32[i] >> 4];
        out_hex64[i * 2 + 1] = hex[d32[i] & 15u];
    }
    out_hex64[64] = '\0';
}

PtStatus pt_compute_exec_cache_key(const char *mlir_code, size_t mlir_len,
                                   int num_replicas, uint8_t out_key32[32],
                                   char out_hex64[65]) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!mlir_code || mlir_len == 0 || !out_key32 || num_replicas < 1 || num_replicas > 4096) {
        return PT_ARGUMENT;
    }
    PtSha256Ctx ctx;
    pt_sha256_init(&ctx);
    pt_sha256_update(&ctx, "psionic.pjrt.exec.v1", 20u);
    pt_sha256_update(&ctx, mlir_code, mlir_len);
    pt_sha256_update(&ctx, g_tpu.platform_version, strlen(g_tpu.platform_version));
    pt_sha256_update(&ctx, g_tpu.device_kind, strlen(g_tpu.device_kind));
    uint8_t rep_le[8];
    pt_wr_u64_le(rep_le, (uint64_t)(int64_t)num_replicas);
    pt_sha256_update(&ctx, rep_le, 8u);
    pt_sha256_final(&ctx, out_key32);
    if (out_hex64) pt_format_hex32(out_key32, out_hex64);
    return PT_OK;
}

static uint8_t *pt_exec_cache_read_verified(const char *bin_path, const char *sha_path,
                                            size_t *out_len) {
    if (out_len) *out_len = 0;
    int bypass = 0;
    int lfd = pt_kc_lock_manifest(bin_path, 0, &bypass);
    if (lfd < 0 && !bypass) return NULL;

    int sfd = open(sha_path, O_RDONLY | O_CLOEXEC);
    if (sfd < 0) {
        pt_kc_unlock_manifest(lfd);
        return NULL;
    }
    char sha_txt[160];
    ssize_t sn = 0;
    for (;;) {
        sn = read(sfd, sha_txt, sizeof sha_txt);
        if (sn < 0 && errno == EINTR) continue;
        break;
    }
    close(sfd);
    if (sn < 64) {
        pt_kc_unlock_manifest(lfd);
        pt_note("exec cache sidecar truncated: %s", sha_path);
        return NULL;
    }
    uint8_t want_sha[32];
    for (int i = 0; i < 32; i++) {
        int hi = pt_hex_nibble(sha_txt[i * 2]);
        int lo = pt_hex_nibble(sha_txt[i * 2 + 1]);
        if (hi < 0 || lo < 0) {
            pt_kc_unlock_manifest(lfd);
            pt_note("exec cache sidecar malformed hex: %s", sha_path);
            return NULL;
        }
        want_sha[i] = (uint8_t)((hi << 4) | lo);
    }

    int fd = open(bin_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        pt_kc_unlock_manifest(lfd);
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || (uint64_t)st.st_size > PT_KC_MAX_PAYLOAD) {
        close(fd);
        pt_kc_unlock_manifest(lfd);
        pt_note("exec cache payload invalid size: %s", bin_path);
        return NULL;
    }
    size_t total = (size_t)st.st_size;
    uint8_t *blob = (uint8_t *)malloc(total);
    if (!blob) {
        close(fd);
        pt_kc_unlock_manifest(lfd);
        return NULL;
    }
    size_t got = 0;
    while (got < total) {
        ssize_t r = read(fd, blob + got, total - got);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(fd);
    pt_kc_unlock_manifest(lfd);
    if (got != total) {
        free(blob);
        pt_note("exec cache short read: %s", bin_path);
        return NULL;
    }

    uint8_t actual_sha[32];
    pt_sha256_oneshot(blob, total, actual_sha);
    uint8_t diff = 0;
    for (int i = 0; i < 32; i++) diff |= actual_sha[i] ^ want_sha[i];
    if (diff != 0) {
        free(blob);
        pt_note("exec cache SHA-256 mismatch (fail-closed recompile): %s", bin_path);
        return NULL;
    }
    if (out_len) *out_len = total;
    return blob;
}

static int pt_write_atomic_raw(const char *dst_path, const void *data, size_t len) {
    uint32_t seq = __atomic_add_fetch(&pt_g_kcache_tmp_seq, 1u, __ATOMIC_RELAXED);
    size_t plen = strlen(dst_path);
    char *tmp = (char *)malloc(plen + 48u);
    if (!tmp) return 0;
    snprintf(tmp, plen + 48u, "%s.tmp.%d.%u", dst_path, (int)getpid(), seq);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        free(tmp);
        return 0;
    }
    const uint8_t *p = (const uint8_t *)data;
    size_t wr = 0;
    int ok = 1;
    while (wr < len) {
        ssize_t w = write(fd, p + wr, len - wr);
        if (w < 0) { if (errno == EINTR) continue; ok = 0; break; }
        wr += (size_t)w;
    }
    if (ok && fsync(fd) != 0) ok = 0;
    if (close(fd) != 0) ok = 0;
    if (!ok || rename(tmp, dst_path) != 0) {
        unlink(tmp);
        free(tmp);
        return 0;
    }
    free(tmp);
    return 1;
}

static void pt_exec_cache_write_atomic(const char *bin_path, const char *sha_path,
                                       const char *key_hex64,
                                       const uint8_t *payload, size_t plen) {
    if (!bin_path || !sha_path || !payload || plen == 0 || (uint64_t)plen > PT_KC_MAX_PAYLOAD) {
        return;
    }
    int bypass = 0;
    int lfd = pt_kc_lock_manifest(bin_path, 1, &bypass);
    if (lfd < 0) return;

    uint8_t psha[32];
    char psha_hex[65];
    pt_sha256_oneshot(payload, plen, psha);
    pt_format_hex32(psha, psha_hex);

    char sidecar[160];
    int slen = snprintf(sidecar, sizeof sidecar, "%s  %s.pjrt\n", psha_hex, key_hex64);
    if (slen > 0 && (size_t)slen < sizeof sidecar) {
        if (pt_write_atomic_raw(bin_path, payload, plen)) {
            if (!pt_write_atomic_raw(sha_path, sidecar, (size_t)slen)) {
                unlink(bin_path);
            }
        }
    }
    pt_kc_unlock_manifest(lfd);
}

static PtStatus pt_compile_mlir_pmap_direct(const char *mlir_code, size_t mlir_len,
                                            int num_replicas, PtExecutable *out_exec) {
    int64_t local_ids[64];
    const int64_t *use_ids = NULL;
    size_t use_n = 0;
    if ((size_t)num_replicas <= g_tpu.num_addressable_devices && (size_t)num_replicas <= 64) {
        for (int i = 0; i < num_replicas; i++) {
            int did = i;
            if (pt_device_id(i, &did) == PT_OK) local_ids[i] = (int64_t)did;
            else local_ids[i] = (int64_t)i;
        }
        use_ids = local_ids;
        use_n = (size_t)num_replicas;
    }
    PtCompileOptions opts = {
        .num_replicas = num_replicas,
        .num_partitions = 1,
        .use_spmd_partitioning = false,
        .device_ids = use_ids,
        .num_device_ids = use_n
    };
    uint8_t *pb = (uint8_t *)malloc(4352u);
    if (!pb) return PT_MEMORY;
    size_t pb_len = 0;
    PtStatus os = pt_serialize_compile_options(&opts, pb, 4352u, &pb_len);
    if (os != PT_OK) {
        free(pb);
        return os;
    }

    int purge_arenas = 0;
    int workers = pt_kc_compute_workers(&purge_arenas);
    if (workers <= 1) pthread_mutex_lock(&pt_compile_serial_mu);

    char *code_copy = (char *)malloc(mlir_len + 1u);
    if (!code_copy) {
        if (workers <= 1) pthread_mutex_unlock(&pt_compile_serial_mu);
        free(pb);
        return PT_MEMORY;
    }
    memcpy(code_copy, mlir_code, mlir_len);
    code_copy[mlir_len] = '\0';

    PJRT_Program prog;
    memset(&prog, 0, sizeof prog);
    prog.struct_size = PJRT_Program_STRUCT_SIZE;
    prog.code = code_copy;
    prog.code_size = mlir_len;
    prog.format = "mlir";
    prog.format_size = 4;

    PJRT_Client_Compile_Args ca;
    memset(&ca, 0, sizeof ca);
    ca.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
    ca.client = g_tpu.client;
    ca.program = &prog;
    ca.compile_options = (const char *)pb;
    ca.compile_options_size = pb_len;

    __atomic_add_fetch(&pt_g_pjrt_compile_calls, 1ULL, __ATOMIC_RELAXED);
    PtStatus st = pt_consume_error(g_tpu.api->PJRT_Client_Compile(&ca), "PJRT_Client_Compile", PT_COMPILE);
    free(code_copy);
    free(pb);
    if (workers <= 1) pthread_mutex_unlock(&pt_compile_serial_mu);
    if (purge_arenas) pt_purge_compiler_arenas();

    if (st != PT_OK || !ca.executable) {
        if (st == PT_OK) {
            pt_note("PJRT_Client_Compile returned NULL executable");
            return PT_COMPILE;
        }
        return st;
    }
    *out_exec = ca.executable;
    return PT_OK;
}

PtStatus pt_compile_or_load_cached_pmap(const char *mlir_code, size_t mlir_len,
                                        int num_replicas, const char *cache_dir,
                                        PtExecutable *out_exec, bool *out_cache_hit,
                                        double *seconds) {
    if (out_cache_hit) *out_cache_hit = false;
    if (!g_tpu.ready) return PT_ABSENT;
    if (!mlir_code || mlir_len == 0 || !out_exec || num_replicas < 1 || num_replicas > 4096) {
        return PT_ARGUMENT;
    }
    *out_exec = NULL;

    if (!cache_dir || !cache_dir[0]) {
        PtStatus st = pt_compile_mlir_pmap(mlir_code, mlir_len, num_replicas, out_exec, seconds);
        if (st == PT_OK && out_cache_hit) *out_cache_hit = (pt_last_kernel_cache_hit() != 0);
        return st;
    }

    double began = pt_seconds();
    uint8_t key32[32];
    char hex64[65];
    PtStatus kst = pt_compute_exec_cache_key(mlir_code, mlir_len, num_replicas, key32, hex64);
    if (kst != PT_OK) return kst;

    size_t dlen = strlen(cache_dir);
    while (dlen > 1 && cache_dir[dlen - 1] == '/') dlen--;
    if (dlen == 0 || dlen > 512u) return PT_ARGUMENT;

    char *dir_clean = (char *)malloc(dlen + 1u);
    char *bin_path  = (char *)malloc(dlen + 96u);
    char *sha_path  = (char *)malloc(dlen + 104u);
    if (!dir_clean || !bin_path || !sha_path) {
        free(dir_clean); free(bin_path); free(sha_path);
        return PT_MEMORY;
    }
    memcpy(dir_clean, cache_dir, dlen);
    dir_clean[dlen] = '\0';
    snprintf(bin_path, dlen + 96u, "%s/%s.pjrt", dir_clean, hex64);
    snprintf(sha_path, dlen + 104u, "%s/%s.pjrt.sha256", dir_clean, hex64);

    int dir_ok = pt_kc_mkdir_p_0700(dir_clean) && pt_kc_can_serialize();
    if (dir_ok) {
        size_t ser_len = 0;
        uint8_t *ser_bytes = pt_exec_cache_read_verified(bin_path, sha_path, &ser_len);
        if (ser_bytes) {
            PtExecutable loaded = NULL;
            PtStatus dst = pt_executable_deserialize_and_load(ser_bytes, ser_len, &loaded, NULL);
            free(ser_bytes);
            if (dst == PT_OK && loaded) {
                double elapsed = pt_seconds() - began;
                pt_record_compile_telemetry(1, elapsed * 1000.0, 1);
                if (out_cache_hit) *out_cache_hit = true;
                if (seconds) *seconds = elapsed;
                *out_exec = loaded;
                free(dir_clean); free(bin_path); free(sha_path);
                return PT_OK;
            }
            pt_note("exec cache deserialize rejected by PJRT driver (fail-closed recompile): %s", bin_path);
        }
    }

    PtExecutable compiled = NULL;
    PtStatus cst = pt_compile_mlir_pmap_direct(mlir_code, mlir_len, num_replicas, &compiled);
    if (cst != PT_OK) {
        if (seconds) *seconds = pt_seconds() - began;
        free(dir_clean); free(bin_path); free(sha_path);
        return cst;
    }

    if (dir_ok) {
        uint8_t *ser_out = NULL;
        size_t ser_sz = 0;
        if (pt_executable_serialize(compiled, &ser_out, &ser_sz) == PT_OK && ser_out && ser_sz > 0) {
            pt_exec_cache_write_atomic(bin_path, sha_path, hex64, ser_out, ser_sz);
            free(ser_out);
        }
    }

    double elapsed = pt_seconds() - began;
    pt_record_compile_telemetry(0, elapsed * 1000.0, 1);
    if (out_cache_hit) *out_cache_hit = false;
    if (seconds) *seconds = elapsed;
    *out_exec = compiled;
    free(dir_clean); free(bin_path); free(sha_path);
    return PT_OK;
}

static PtStatus pt_get_raw_executable(PtExecutable exec, PJRT_Executable **out_raw) {
    if (!PT_API_HAS(g_tpu.api, PJRT_LoadedExecutable_GetExecutable) ||
        !PT_API_HAS(g_tpu.api, PJRT_Executable_Destroy)) {
        return PT_UNIMPLEMENTED;
    }
    PJRT_LoadedExecutable_GetExecutable_Args ga;
    memset(&ga, 0, sizeof ga);
    ga.struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE;
    ga.loaded_executable = exec;
    PtStatus st = pt_consume_error(g_tpu.api->PJRT_LoadedExecutable_GetExecutable(&ga),
                                   "PJRT_LoadedExecutable_GetExecutable", PT_DEVICE);
    if (st != PT_OK || !ga.executable) return st != PT_OK ? st : PT_DEVICE;
    *out_raw = ga.executable;
    return PT_OK;
}

static void pt_destroy_raw_executable(PJRT_Executable *raw) {
    if (!raw || !PT_API_HAS(g_tpu.api, PJRT_Executable_Destroy)) return;
    PJRT_Executable_Destroy_Args da;
    memset(&da, 0, sizeof da);
    da.struct_size = PJRT_Executable_Destroy_Args_STRUCT_SIZE;
    da.executable = raw;
    PJRT_Error *de = g_tpu.api->PJRT_Executable_Destroy(&da);
    if (de) (void)pt_consume_error(de, "PJRT_Executable_Destroy", PT_DEVICE);
}

PtStatus pt_executable_get_parameter_layouts(PtExecutable exec, PtMemoryLayout *out_layouts,
                                             size_t cap, size_t *out_count) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!exec || !out_count || (cap > 0 && !out_layouts)) return PT_ARGUMENT;
    *out_count = 0;
    if (!g_tpu.layouts_ext) {
        pt_note("PJRT_Layouts_Extension not exported by plugin");
        return PT_UNIMPLEMENTED;
    }

    PJRT_Executable *raw = NULL;
    PtStatus st = pt_get_raw_executable(exec, &raw);
    if (st != PT_OK) return st;

    PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args pa;
    memset(&pa, 0, sizeof pa);
    pa.struct_size = PJRT_Layouts_PJRT_Executable_GetParameterLayouts_Args_STRUCT_SIZE;
    pa.executable = raw;
    PJRT_Error_Code code = PJRT_Error_Code_OK;
    st = pt_consume_error_code(g_tpu.layouts_ext->PJRT_Layouts_PJRT_Executable_GetParameterLayouts(&pa),
                               "PJRT_Layouts_PJRT_Executable_GetParameterLayouts", PT_DEVICE, &code);
    if (st != PT_OK) {
        pt_destroy_raw_executable(raw);
        return code == PJRT_Error_Code_UNIMPLEMENTED ? PT_UNIMPLEMENTED : st;
    }

    *out_count = pa.num_parameters;
    if (cap > 0) {
        size_t n = pa.num_parameters < cap ? pa.num_parameters : cap;
        for (size_t i = 0; i < n; i++) {
            memset(&out_layouts[i], 0, sizeof out_layouts[i]);
            if (!pa.layouts || !pa.layouts[i]) continue;
            PJRT_Layouts_MemoryLayout_Serialize_Args sa;
            memset(&sa, 0, sizeof sa);
            sa.struct_size = PJRT_Layouts_MemoryLayout_Serialize_Args_STRUCT_SIZE;
            sa.layout = pa.layouts[i];
            PtStatus sst = pt_consume_error(
                g_tpu.layouts_ext->PJRT_Layouts_MemoryLayout_Serialize(&sa),
                "PJRT_Layouts_MemoryLayout_Serialize", PT_DEVICE);
            if (sst == PT_OK && sa.serialized_bytes) {
                (void)pt_parse_xla_layout_string(sa.serialized_bytes, sa.serialized_bytes_size, &out_layouts[i]);
            }
            if (sa.serialized_layout_deleter && sa.serialized_layout) {
                sa.serialized_layout_deleter(sa.serialized_layout);
            }
        }
    }
    pt_destroy_raw_executable(raw);
    return PT_OK;
}

PtStatus pt_executable_get_compiled_memory_stats(PtExecutable exec,
                                                 PtCompiledMemoryStats *out_stats) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!exec || !out_stats) return PT_ARGUMENT;
    memset(out_stats, 0, sizeof *out_stats);
    if (!PT_API_HAS(g_tpu.api, PJRT_Executable_GetCompiledMemoryStats)) {
        return PT_UNIMPLEMENTED;
    }
    PJRT_Executable *raw = NULL;
    PtStatus st = pt_get_raw_executable(exec, &raw);
    if (st != PT_OK) return st;

    PJRT_Executable_GetCompiledMemoryStats_Args ma;
    memset(&ma, 0, sizeof ma);
    ma.struct_size = PJRT_Executable_GetCompiledMemoryStats_Args_STRUCT_SIZE;
    ma.executable = raw;
    PJRT_Error_Code code = PJRT_Error_Code_OK;
    st = pt_consume_error_code(g_tpu.api->PJRT_Executable_GetCompiledMemoryStats(&ma),
                               "PJRT_Executable_GetCompiledMemoryStats", PT_DEVICE, &code);
    if (st != PT_OK && code == PJRT_Error_Code_INVALID_ARGUMENT) {
        memset(&ma, 0, sizeof ma);
        ma.struct_size = PJRT_STRUCT_SIZE(PJRT_Executable_GetCompiledMemoryStats_Args, host_temp_size_in_bytes);
        ma.executable = raw;
        st = pt_consume_error_code(g_tpu.api->PJRT_Executable_GetCompiledMemoryStats(&ma),
                                   "PJRT_Executable_GetCompiledMemoryStats", PT_DEVICE, &code);
    }
    if (st == PT_OK) {
        out_stats->generated_code_bytes = ma.generated_code_size_in_bytes;
        out_stats->argument_bytes = ma.argument_size_in_bytes;
        out_stats->output_bytes = ma.output_size_in_bytes;
        out_stats->alias_bytes = ma.alias_size_in_bytes;
        out_stats->temp_bytes = ma.temp_size_in_bytes;
        out_stats->peak_memory_bytes = ma.peak_memory_in_bytes > 0
            ? ma.peak_memory_in_bytes
            : (ma.argument_size_in_bytes + ma.output_size_in_bytes - ma.alias_size_in_bytes + ma.temp_size_in_bytes);
    } else if (code == PJRT_Error_Code_UNIMPLEMENTED) {
        st = PT_UNIMPLEMENTED;
    }
    pt_destroy_raw_executable(raw);
    return st;
}

PtStatus pt_executable_get_optimized_hlo(PtExecutable exec, char **out_hlo, size_t *out_len) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!exec || !out_hlo || !out_len) return PT_ARGUMENT;
    *out_hlo = NULL;
    *out_len = 0;
    if (!PT_API_HAS(g_tpu.api, PJRT_Executable_OptimizedProgram)) return PT_UNIMPLEMENTED;

    PJRT_Executable *raw = NULL;
    PtStatus st = pt_get_raw_executable(exec, &raw);
    if (st != PT_OK) return st;

    PJRT_Program prog;
    memset(&prog, 0, sizeof prog);
    prog.struct_size = PJRT_Program_STRUCT_SIZE;

    PJRT_Executable_OptimizedProgram_Args oa;
    memset(&oa, 0, sizeof oa);
    oa.struct_size = PJRT_Executable_OptimizedProgram_Args_STRUCT_SIZE;
    oa.executable = raw;
    oa.program = &prog;

    PJRT_Error_Code code = PJRT_Error_Code_OK;
    st = pt_consume_error_code(g_tpu.api->PJRT_Executable_OptimizedProgram(&oa),
                               "PJRT_Executable_OptimizedProgram(size)", PT_DEVICE, &code);
    if (st != PT_OK) {
        pt_destroy_raw_executable(raw);
        return code == PJRT_Error_Code_UNIMPLEMENTED ? PT_UNIMPLEMENTED : st;
    }
    if (prog.code_size == 0) {
        pt_destroy_raw_executable(raw);
        return PT_UNIMPLEMENTED;
    }
    char *buf = (char *)malloc(prog.code_size + 1);
    if (!buf) {
        pt_destroy_raw_executable(raw);
        return PT_MEMORY;
    }
    prog.code = buf;
    st = pt_consume_error(g_tpu.api->PJRT_Executable_OptimizedProgram(&oa),
                          "PJRT_Executable_OptimizedProgram(read)", PT_DEVICE);
    if (st == PT_OK) {
        buf[prog.code_size] = '\0';
        *out_hlo = buf;
        *out_len = prog.code_size;
    } else {
        free(buf);
    }
    pt_destroy_raw_executable(raw);
    return st;
}

static void pt_exec_slot_to_client_map(PtExecutable exec, size_t num_devices, size_t *slot_to_client) {
    for (size_t k = 0; k < num_devices; k++) slot_to_client[k] = k;
    if (!exec || !PT_API_HAS(g_tpu.api, PJRT_LoadedExecutable_AddressableDevices)) return;
    PJRT_LoadedExecutable_AddressableDevices_Args da;
    memset(&da, 0, sizeof da);
    da.struct_size = PJRT_LoadedExecutable_AddressableDevices_Args_STRUCT_SIZE;
    da.executable = exec;
    PJRT_Error *e = g_tpu.api->PJRT_LoadedExecutable_AddressableDevices(&da);
    if (e) {
        (void)pt_consume_error(e, "PJRT_LoadedExecutable_AddressableDevices", PT_DEVICE);
        return;
    }
    if (!da.addressable_devices || da.num_addressable_devices < num_devices) return;
    for (size_t k = 0; k < num_devices; k++) {
        PJRT_Device *ed = da.addressable_devices[k];
        for (size_t c = 0; c < g_tpu.num_addressable_devices; c++) {
            if (g_tpu.addressable_devices[c] == ed) {
                slot_to_client[k] = c;
                break;
            }
        }
    }
}

PtStatus pt_executable_replica_map(PtExecutable exec, int *out_replica_for_local_dev,
                                   size_t cap, size_t *out_count) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!exec || !out_count || (cap > 0 && !out_replica_for_local_dev)) return PT_ARGUMENT;
    size_t n = g_tpu.num_addressable_devices;
    *out_count = n;
    if (cap == 0) return PT_OK;
    size_t lim = n < cap ? n : cap;

    if (PT_API_HAS(g_tpu.api, PJRT_LoadedExecutable_AddressableDeviceLogicalIds)) {
        PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args la;
        memset(&la, 0, sizeof la);
        la.struct_size = PJRT_LoadedExecutable_AddressableDeviceLogicalIds_Args_STRUCT_SIZE;
        la.executable = exec;
        PJRT_Error *e = g_tpu.api->PJRT_LoadedExecutable_AddressableDeviceLogicalIds(&la);
        if (!e && la.addressable_device_logical_ids &&
            la.num_addressable_device_logical_ids >= lim) {
            size_t *s2c = (size_t *)malloc(lim * sizeof(size_t));
            if (s2c) {
                pt_exec_slot_to_client_map(exec, lim, s2c);
                for (size_t k = 0; k < lim; k++) {
                    size_t c = s2c[k];
                    if (c < lim) out_replica_for_local_dev[c] = la.addressable_device_logical_ids[k].replica;
                }
                free(s2c);
                return PT_OK;
            }
            for (size_t d = 0; d < lim; d++) {
                out_replica_for_local_dev[d] = la.addressable_device_logical_ids[d].replica;
            }
            return PT_OK;
        } else if (e) {
            (void)pt_consume_error(e, "PJRT_LoadedExecutable_AddressableDeviceLogicalIds", PT_DEVICE);
        }
    }

    for (size_t d = 0; d < lim; d++) {
        int did = (int)(g_tpu.node_id * (int)n + (int)d);
        (void)pt_device_id((int)d, &did);
        out_replica_for_local_dev[d] = did;
    }
    return PT_OK;
}

PtStatus pt_executable_serialize(PtExecutable exec, uint8_t **out_bytes, size_t *out_len) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!exec || !out_bytes || !out_len) return PT_ARGUMENT;
    *out_bytes = NULL;
    *out_len = 0;

    if (!PT_API_HAS(g_tpu.api, PJRT_LoadedExecutable_GetExecutable) ||
        !PT_API_HAS(g_tpu.api, PJRT_Executable_Serialize) ||
        !PT_API_HAS(g_tpu.api, PJRT_Executable_Destroy)) {
        pt_note("PJRT executable serialization not supported by plugin");
        return PT_UNIMPLEMENTED;
    }

    PJRT_Executable *raw = NULL;
    PtStatus st = pt_get_raw_executable(exec, &raw);
    if (st != PT_OK) return st;

    PJRT_Executable_Serialize_Args sa;
    memset(&sa, 0, sizeof sa);
    sa.struct_size = PJRT_Executable_Serialize_Args_STRUCT_SIZE;
    sa.executable = raw;
    PJRT_Error_Code code = PJRT_Error_Code_OK;
    st = pt_consume_error_code(g_tpu.api->PJRT_Executable_Serialize(&sa),
                               "PJRT_Executable_Serialize", PT_DEVICE, &code);
    if (st != PT_OK && code == PJRT_Error_Code_UNIMPLEMENTED) {
        st = PT_UNIMPLEMENTED;
    }

    if (st == PT_OK) {
        if (sa.serialized_bytes_size > 0 && sa.serialized_bytes) {
            uint8_t *copy = (uint8_t *)malloc(sa.serialized_bytes_size);
            if (!copy) {
                st = PT_MEMORY;
            } else {
                memcpy(copy, sa.serialized_bytes, sa.serialized_bytes_size);
                *out_bytes = copy;
                *out_len = sa.serialized_bytes_size;
            }
        } else {
            pt_note("PJRT_Executable_Serialize returned empty payload");
            st = PT_DEVICE;
        }
        if (sa.serialized_executable_deleter && sa.serialized_executable) {
            sa.serialized_executable_deleter(sa.serialized_executable);
        }
    }

    pt_destroy_raw_executable(raw);
    return st;
}

PtStatus pt_executable_deserialize_and_load(const uint8_t *bytes, size_t len,
                                            PtExecutable *out_exec, double *seconds) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!bytes || len == 0 || !out_exec) return PT_ARGUMENT;
    *out_exec = NULL;

    if (!PT_API_HAS(g_tpu.api, PJRT_Executable_DeserializeAndLoad)) {
        pt_note("PJRT_Executable_DeserializeAndLoad not supported by plugin");
        return PT_UNIMPLEMENTED;
    }

    double began = pt_seconds();
    PJRT_Executable_DeserializeAndLoad_Args da;
    memset(&da, 0, sizeof da);
    da.struct_size = PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE;
    da.client = g_tpu.client;
    da.serialized_executable = (const char *)bytes;
    da.serialized_executable_size = len;

    __atomic_add_fetch(&pt_g_pjrt_deserialize_calls, 1ULL, __ATOMIC_RELAXED);
    PJRT_Error_Code code = PJRT_Error_Code_OK;
    PtStatus st = pt_consume_error_code(g_tpu.api->PJRT_Executable_DeserializeAndLoad(&da),
                                        "PJRT_Executable_DeserializeAndLoad", PT_COMPILE, &code);
    if (seconds) *seconds = pt_seconds() - began;
    if (st != PT_OK) {
        return code == PJRT_Error_Code_UNIMPLEMENTED ? PT_UNIMPLEMENTED : st;
    }
    if (!da.loaded_executable) {
        pt_note("PJRT_Executable_DeserializeAndLoad returned NULL executable");
        return PT_COMPILE;
    }
    *out_exec = da.loaded_executable;
    return PT_OK;
}

PtStatus pt_executable_destroy(PtExecutable exec) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!exec) return PT_OK;
    PJRT_LoadedExecutable_Destroy_Args da;
    memset(&da, 0, sizeof da);
    da.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
    da.executable = exec;
    return pt_consume_error(g_tpu.api->PJRT_LoadedExecutable_Destroy(&da),
                            "PJRT_LoadedExecutable_Destroy", PT_DEVICE);
}

PtStatus pt_execute_async(PtExecutable exec, size_t num_devices, size_t num_args,
                          PtBuffer const *const *argument_lists, size_t num_outputs,
                          PtBuffer *const *output_lists,
                          const int64_t *non_donatable_indices, size_t num_non_donatable,
                          int launch_id, PtEvent *out_events) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!exec || num_devices == 0 || num_devices > g_tpu.num_addressable_devices) return PT_ARGUMENT;
    if ((num_args > 0 && !argument_lists) || (num_outputs > 0 && !output_lists)) return PT_ARGUMENT;
    if (num_non_donatable > 0 && !non_donatable_indices) return PT_ARGUMENT;

    if (out_events) {
        for (size_t d = 0; d < num_devices; d++) out_events[d] = NULL;
    }

    PJRT_ExecuteOptions opts;
    memset(&opts, 0, sizeof opts);
    opts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
    opts.launch_id = launch_id;
    opts.non_donatable_input_indices = non_donatable_indices;
    opts.num_non_donatable_input_indices = num_non_donatable;

    PJRT_LoadedExecutable_Execute_Args ea;
    memset(&ea, 0, sizeof ea);
    ea.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
    ea.executable = exec;
    ea.options = &opts;
    ea.argument_lists = argument_lists;
    ea.num_devices = num_devices;
    ea.num_args = num_args;
    ea.output_lists = output_lists;
    ea.device_complete_events = out_events;

    return pt_consume_error(g_tpu.api->PJRT_LoadedExecutable_Execute(&ea),
                            "PJRT_LoadedExecutable_Execute", PT_DEVICE);
}

PtStatus pt_event_is_ready(PtEvent event, bool *out_ready) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!out_ready) return PT_ARGUMENT;
    if (!event) {
        *out_ready = true;
        return PT_OK;
    }
    if (!PT_API_HAS(g_tpu.api, PJRT_Event_IsReady)) {
        return PT_UNIMPLEMENTED;
    }
    PJRT_Event_IsReady_Args ra;
    memset(&ra, 0, sizeof ra);
    ra.struct_size = PJRT_Event_IsReady_Args_STRUCT_SIZE;
    ra.event = event;
    PtStatus st = pt_consume_error(g_tpu.api->PJRT_Event_IsReady(&ra), "PJRT_Event_IsReady", PT_DEVICE);
    if (st != PT_OK) return st;
    *out_ready = ra.is_ready;
    return PT_OK;
}

PtStatus pt_event_await(PtEvent event) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!event) return PT_OK;
    if (!PT_API_HAS(g_tpu.api, PJRT_Event_Await)) return PT_ABI;
    PJRT_Event_Await_Args aa;
    memset(&aa, 0, sizeof aa);
    aa.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
    aa.event = event;
    return pt_consume_error(g_tpu.api->PJRT_Event_Await(&aa), "PJRT_Event_Await", PT_DEVICE);
}

PtStatus pt_event_destroy(PtEvent event) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!event) return PT_OK;
    if (!PT_API_HAS(g_tpu.api, PJRT_Event_Destroy)) return PT_ABI;
    PJRT_Event_Destroy_Args da;
    memset(&da, 0, sizeof da);
    da.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
    da.event = event;
    return pt_consume_error(g_tpu.api->PJRT_Event_Destroy(&da), "PJRT_Event_Destroy", PT_DEVICE);
}

PtStatus pt_execute(PtExecutable exec, size_t num_devices, size_t num_args,
                    PtBuffer const *const *argument_lists, size_t num_outputs,
                    PtBuffer *const *output_lists,
                    const int64_t *non_donatable_indices, size_t num_non_donatable,
                    int launch_id, double *seconds) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!exec || num_devices == 0 || num_devices > g_tpu.num_addressable_devices) return PT_ARGUMENT;

    PtEvent *events = (PtEvent *)calloc(num_devices, sizeof *events);
    if (!events) return PT_MEMORY;

    double began = pt_seconds();
    PtStatus st = pt_execute_async(exec, num_devices, num_args, argument_lists,
                                   num_outputs, output_lists,
                                   non_donatable_indices, num_non_donatable,
                                   launch_id, events);
    if (st == PT_OK) {
        for (size_t d = 0; d < num_devices; d++) {
            PtStatus ev_st = pt_await_and_destroy_event(events[d], "Execute complete event");
            if (st == PT_OK && ev_st != PT_OK) st = ev_st;
        }
    }
    if (seconds) *seconds = pt_seconds() - began;
    free(events);
    return st;
}

PtStatus pt_execute_replicated_async(PtExecutable exec, size_t num_devices,
                                     size_t num_args, PtReplicatedBuffer **args,
                                     size_t num_outputs, PtReplicatedBuffer **outputs,
                                     const PtDonationPair *donations, size_t num_donations,
                                     const int64_t *non_donatable_indices,
                                     size_t num_non_donatable,
                                     int launch_id, PtEvent *out_events) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!exec || num_devices == 0 || num_devices > g_tpu.num_addressable_devices) {
        pt_note("pt_execute_replicated_async: bad exec or num_devices=%zu", num_devices);
        return PT_ARGUMENT;
    }
    if ((num_args > 0 && !args) || (num_outputs > 0 && !outputs)) {
        pt_note("pt_execute_replicated_async: NULL args or outputs array");
        return PT_ARGUMENT;
    }
    if (num_donations > 0 && !donations) {
        pt_note("pt_execute_replicated_async: NULL donations array");
        return PT_ARGUMENT;
    }
    if (num_non_donatable > 0 && !non_donatable_indices) {
        pt_note("pt_execute_replicated_async: NULL non_donatable_indices");
        return PT_ARGUMENT;
    }

    for (size_t a = 0; a < num_args; a++) {
        if (!args[a] || !args[a]->dev || args[a]->num_devices < num_devices) {
            pt_note("pt_execute_replicated_async: arg[%zu] unallocated or num_devices < %zu", a, num_devices);
            return PT_ARGUMENT;
        }
        for (size_t d = 0; d < num_devices; d++) {
            if (!args[a]->dev[d]) {
                pt_note("pt_execute_replicated_async: arg[%zu].dev[%zu] is NULL", a, d);
                return PT_ARGUMENT;
            }
        }
    }
    for (size_t k = 0; k < num_donations; k++) {
        if (donations[k].arg_index < 0 || (size_t)donations[k].arg_index >= num_args ||
            donations[k].out_index < 0 || (size_t)donations[k].out_index >= num_outputs) {
            pt_note("pt_execute_replicated_async: donation[%zu] out of range", k);
            return PT_ARGUMENT;
        }
        for (size_t j = 0; j < k; j++) {
            if (donations[j].arg_index == donations[k].arg_index ||
                donations[j].out_index == donations[k].out_index) {
                pt_note("pt_execute_replicated_async: duplicate donation[%zu]", k);
                return PT_ARGUMENT;
            }
        }
    }
    bool *is_donated_out = num_outputs > 0 ? (bool *)calloc(num_outputs, sizeof(bool)) : NULL;
    if (num_outputs > 0 && !is_donated_out) return PT_MEMORY;
    for (size_t k = 0; k < num_donations; k++) {
        is_donated_out[(size_t)donations[k].out_index] = true;
    }
    for (size_t o = 0; o < num_outputs; o++) {
        if (is_donated_out[o]) continue;
        if (!outputs[o]) {
            pt_note("pt_execute_replicated_async: outputs[%zu] is NULL", o);
            free(is_donated_out);
            return PT_ARGUMENT;
        }
        if (!outputs[o]->dev) {
            PtStatus ast = pt_replicated_alloc(num_devices, outputs[o]);
            if (ast != PT_OK) {
                free(is_donated_out);
                return ast;
            }
        } else if (outputs[o]->num_devices < num_devices) {
            pt_note("pt_execute_replicated_async: outputs[%zu].num_devices=%zu < %zu",
                       o, outputs[o]->num_devices, num_devices);
            free(is_donated_out);
            return PT_ARGUMENT;
        }
    }

    PtBuffer *flat_args = num_args > 0 ? (PtBuffer *)malloc(num_devices * num_args * sizeof(PtBuffer)) : NULL;
    PtBuffer const **arg_lists = (PtBuffer const **)calloc(num_devices, sizeof(PtBuffer const *));
    PtBuffer *flat_outs = num_outputs > 0 ? (PtBuffer *)calloc(num_devices * num_outputs, sizeof(PtBuffer)) : NULL;
    PtBuffer **out_lists = (PtBuffer **)calloc(num_devices, sizeof(PtBuffer *));
    size_t *s2c = (size_t *)malloc(num_devices * sizeof(size_t));
    if ((num_args > 0 && !flat_args) || !arg_lists || (num_outputs > 0 && !flat_outs) || !out_lists || !s2c) {
        free(is_donated_out);
        free(flat_args);
        free(arg_lists);
        free(flat_outs);
        free(out_lists);
        free(s2c);
        return PT_MEMORY;
    }

    pt_exec_slot_to_client_map(exec, num_devices, s2c);
    for (size_t k = 0; k < num_devices; k++) {
        size_t c = s2c[k];
        if (c >= num_devices) c = k;
        if (num_args > 0) {
            for (size_t a = 0; a < num_args; a++) {
                flat_args[k * num_args + a] = args[a]->dev[c];
            }
            arg_lists[k] = flat_args + k * num_args;
        }
        if (num_outputs > 0) {
            out_lists[k] = flat_outs + k * num_outputs;
        }
    }

    PtStatus st = pt_execute_async(exec, num_devices, num_args, arg_lists, num_outputs, out_lists,
                                   non_donatable_indices, num_non_donatable, launch_id, out_events);
    if (st == PT_OK) {
        for (size_t o = 0; o < num_outputs; o++) {
            if (is_donated_out[o]) continue;
            for (size_t k = 0; k < num_devices; k++) {
                size_t c = s2c[k];
                if (c >= num_devices) c = k;
                if (outputs[o]->dev[c]) {
                    (void)pt_buffer_destroy(outputs[o]->dev[c]);
                }
                outputs[o]->dev[c] = flat_outs[k * num_outputs + o];
            }
        }
        /* Swap donated input handles in-place with their aliased output handles immediately.
           PJRT_Buffer_Destroy is non-blocking on in-flight device buffers. */
        for (size_t dk = 0; dk < num_donations; dk++) {
            size_t ai = (size_t)donations[dk].arg_index;
            size_t oi = (size_t)donations[dk].out_index;
            for (size_t k = 0; k < num_devices; k++) {
                size_t c = s2c[k];
                if (c >= num_devices) c = k;
                PtBuffer old_buf = args[ai]->dev[c];
                PtBuffer new_buf = flat_outs[k * num_outputs + oi];
                args[ai]->dev[c] = new_buf;
                if (outputs[oi] && outputs[oi]->dev && c < outputs[oi]->num_devices) {
                    outputs[oi]->dev[c] = NULL;
                }
                if (old_buf && old_buf != new_buf) {
                    PtStatus dst = pt_buffer_destroy(old_buf);
                    if (st == PT_OK && dst != PT_OK) st = dst;
                }
            }
        }
    }

    free(is_donated_out);
    free(flat_args);
    free(arg_lists);
    free(flat_outs);
    free(out_lists);
    free(s2c);
    return st;
}

PtStatus pt_execute_replicated(PtExecutable exec, size_t num_devices,
                               size_t num_args, PtReplicatedBuffer **args,
                               size_t num_outputs, PtReplicatedBuffer **outputs,
                               const PtDonationPair *donations, size_t num_donations,
                               const int64_t *non_donatable_indices,
                               size_t num_non_donatable,
                               int launch_id, double *seconds) {
    if (!g_tpu.ready) return PT_ABSENT;
    if (!exec || num_devices == 0 || num_devices > g_tpu.num_addressable_devices) return PT_ARGUMENT;

    PtEvent *events = (PtEvent *)calloc(num_devices, sizeof *events);
    if (!events) return PT_MEMORY;

    double began = pt_seconds();
    PtStatus st = pt_execute_replicated_async(exec, num_devices, num_args, args,
                                              num_outputs, outputs,
                                              donations, num_donations,
                                              non_donatable_indices, num_non_donatable,
                                              launch_id, events);
    if (st == PT_OK) {
        for (size_t d = 0; d < num_devices; d++) {
            PtStatus ev_st = pt_await_and_destroy_event(events[d], "ExecuteReplicated complete event");
            if (st == PT_OK && ev_st != PT_OK) st = ev_st;
        }
    }
    if (seconds) *seconds = pt_seconds() - began;
    free(events);
    return st;
}

_Static_assert(PT_GETTER_STACK_BOUND_BYTES <= PT_QUERY_STACK_BOUND_BYTES &&
               PT_QUERY_STACK_BOUND_BYTES <= PT_RUNTIME_STACK_BOUND_BYTES &&
               PT_RUNTIME_STACK_BOUND_BYTES <= PT_OPTIONS_STACK_BOUND_BYTES &&
               PT_OPTIONS_STACK_BOUND_BYTES <= PT_COMPILE_STACK_BOUND_BYTES,
               "TPU host stack-bound tiers must be monotonic");
_Static_assert(PT_HOST_MAX_SELF_STACK_BYTES <= PT_OPTIONS_STACK_BOUND_BYTES,
               "PT_OPTIONS_STACK_BOUND_BYTES must cover PT_HOST_MAX_SELF_STACK_BYTES");
