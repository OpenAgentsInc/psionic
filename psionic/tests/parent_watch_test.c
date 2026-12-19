/* Firm reason: 5 (C11 OS-level process/socket lifecycle + live sidecar SIGKILL E2E test for
   psionic/platform/parent-watch.c, psionic-decision-serve, and psionic-qwen4-serve) */
/*
 * SPDX-License-Identifier: Apache-2.0
 */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../platform/parent-watch.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double test_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void sleep_ms(int ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
}

typedef struct {
    _Atomic int calls;
    _Atomic int stop_flag;
    int64_t     observed_pid;
} TestWatchCtx;

static void on_test_parent_exit(int64_t pid, void *vctx) {
    TestWatchCtx *ctx = (TestWatchCtx *)vctx;
    ctx->observed_pid = pid;
    atomic_store_explicit(&ctx->stop_flag, 1, memory_order_release);
    atomic_fetch_add_explicit(&ctx->calls, 1, memory_order_acq_rel);
}

#define ASSERT_TRUE(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));       \
            return 1;                                                               \
        }                                                                           \
    } while (0)

static int test_parse_pid(void) {
    int64_t pid = -1;
    ASSERT_TRUE(psionic_parent_watch_parse_pid("1", &pid) == 0 && pid == 1, "parse 1");
    ASSERT_TRUE(psionic_parent_watch_parse_pid("42424", &pid) == 0 && pid == 42424, "parse 42424");
    ASSERT_TRUE(psionic_parent_watch_parse_pid("2147483647", &pid) == 0 && pid == 2147483647LL, "parse INT_MAX");

    ASSERT_TRUE(psionic_parent_watch_parse_pid(NULL, &pid) != 0, "reject NULL");
    ASSERT_TRUE(psionic_parent_watch_parse_pid("", &pid) != 0, "reject empty");
    ASSERT_TRUE(psionic_parent_watch_parse_pid("0", &pid) != 0, "reject 0");
    ASSERT_TRUE(psionic_parent_watch_parse_pid("-5", &pid) != 0, "reject negative");
    ASSERT_TRUE(psionic_parent_watch_parse_pid("+5", &pid) != 0, "reject leading plus");
    ASSERT_TRUE(psionic_parent_watch_parse_pid(" 5", &pid) != 0, "reject leading space");
    ASSERT_TRUE(psionic_parent_watch_parse_pid("123abc", &pid) != 0, "reject trailing text");
    ASSERT_TRUE(psionic_parent_watch_parse_pid("9999999999999", &pid) != 0, "reject overflow");
    printf("[PASS] test_parse_pid\n");
    return 0;
}

static int test_noop_and_self_pid(void) {
    PsionicParentWatch pw;
    memset(&pw, 0, sizeof(pw));
    TestWatchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    atomic_init(&ctx.calls, 0);
    atomic_init(&ctx.stop_flag, 0);

    ASSERT_TRUE(psionic_parent_watch_start(&pw, 0, on_test_parent_exit, &ctx) == 0, "pid=0 no-op");
    ASSERT_TRUE(psionic_parent_watch_triggered(&pw) == 0, "pid=0 not triggered");
    psionic_parent_watch_stop(&pw);

    ASSERT_TRUE(psionic_parent_watch_start(&pw, (int64_t)getpid(), on_test_parent_exit, &ctx) != 0,
                "reject self pid");
    printf("[PASS] test_noop_and_self_pid\n");
    return 0;
}

static pid_t make_reaped_dead_pid(void) {
    pid_t child = fork();
    if (child < 0) return -1;
    if (child == 0) _exit(0);
    int status = 0;
    if (waitpid(child, &status, 0) != child) return -1;
    return child;
}

static int test_already_reaped_dead_pid(void) {
    pid_t child = make_reaped_dead_pid();
    ASSERT_TRUE(child > 0, "make_reaped_dead_pid");

    TestWatchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    atomic_init(&ctx.calls, 0);
    atomic_init(&ctx.stop_flag, 0);

    PsionicParentWatch pw;
    double t0 = test_now_ms();
    ASSERT_TRUE(psionic_parent_watch_start(&pw, (int64_t)child, on_test_parent_exit, &ctx) == 0,
                "start on dead pid");
    double elapsed = test_now_ms() - t0;
    ASSERT_TRUE(psionic_parent_watch_triggered(&pw) == 1, "dead pid immediately triggered");
    ASSERT_TRUE(atomic_load(&ctx.calls) == 1, "callback invoked exactly once");
    ASSERT_TRUE(ctx.observed_pid == (int64_t)child, "observed pid matches");
    ASSERT_TRUE(elapsed <= 50.0, "dead pid detected in <= 50 ms");
    psionic_parent_watch_stop(&pw);
    printf("[PASS] test_already_reaped_dead_pid (%.2f ms)\n", elapsed);
    return 0;
}

static int test_unreaped_zombie_pid(void) {
    int pfd[2] = { -1, -1 };
    ASSERT_TRUE(pipe(pfd) == 0, "pipe for zombie sync");
    pid_t child = fork();
    ASSERT_TRUE(child >= 0, "fork zombie child");
    if (child == 0) {
        close(pfd[0]);
        close(pfd[1]);
        _exit(0);
    }
    close(pfd[1]);
    char dummy = 0;
    (void)read(pfd[0], &dummy, 1);
    close(pfd[0]);
    sleep_ms(10);

    TestWatchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    atomic_init(&ctx.calls, 0);
    atomic_init(&ctx.stop_flag, 0);

    PsionicParentWatch pw;
    double t0 = test_now_ms();
    ASSERT_TRUE(psionic_parent_watch_start(&pw, (int64_t)child, on_test_parent_exit, &ctx) == 0,
                "start on unreaped zombie");
    double elapsed = test_now_ms() - t0;
    int trig = psionic_parent_watch_triggered(&pw);
    if (!trig) {
        for (int i = 0; i < 20 && !psionic_parent_watch_triggered(&pw); i++) {
            sleep_ms(2);
        }
        elapsed = test_now_ms() - t0;
        trig = psionic_parent_watch_triggered(&pw);
    }
    psionic_parent_watch_stop(&pw);
    int status = 0;
    (void)waitpid(child, &status, 0);

    ASSERT_TRUE(trig == 1, "zombie pid triggered");
    ASSERT_TRUE(atomic_load(&ctx.calls) == 1, "zombie callback called once");
    ASSERT_TRUE(elapsed <= 50.0, "zombie detected in <= 50 ms");
    printf("[PASS] test_unreaped_zombie_pid (%.2f ms)\n", elapsed);
    return 0;
}

typedef struct {
    int           lfd;
    TestWatchCtx *ctx;
    _Atomic int   ready;
} AcceptLoopArg;

static void *accept_loop_thread(void *varg) {
    AcceptLoopArg *arg = (AcceptLoopArg *)varg;
    atomic_store_explicit(&arg->ready, 1, memory_order_release);
    while (!atomic_load_explicit(&arg->ctx->stop_flag, memory_order_acquire)) {
        int cfd = accept(arg->lfd, NULL, NULL);
        if (cfd < 0) {
            if (!atomic_load_explicit(&arg->ctx->stop_flag, memory_order_acquire) && errno == EINTR) {
                continue;
            }
            break;
        }
        close(cfd);
        if (atomic_load_explicit(&arg->ctx->stop_flag, memory_order_acquire)) break;
    }
    return NULL;
}

static int test_sigkill_wakes_blocked_accept_under_50ms(void) {
    int ready_pipe[2] = { -1, -1 };
    ASSERT_TRUE(pipe(ready_pipe) == 0, "ready pipe");
    pid_t parent = fork();
    ASSERT_TRUE(parent >= 0, "fork dummy parent");
    if (parent == 0) {
        close(ready_pipe[0]);
        const char r = '1';
        ssize_t wr = write(ready_pipe[1], &r, 1);
        (void)wr;
        close(ready_pipe[1]);
        for (;;) pause();
        _exit(0);
    }
    close(ready_pipe[1]);
    char rch = 0;
    ASSERT_TRUE(read(ready_pipe[0], &rch, 1) == 1, "dummy parent ready");
    close(ready_pipe[0]);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_TRUE(lfd >= 0, "socket");
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(0);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    ASSERT_TRUE(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0, "bind ephemeral");
    ASSERT_TRUE(listen(lfd, 16) == 0, "listen");

    TestWatchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    atomic_init(&ctx.calls, 0);
    atomic_init(&ctx.stop_flag, 0);

    PsionicParentWatch pw;
    ASSERT_TRUE(psionic_parent_watch_start(&pw, (int64_t)parent, on_test_parent_exit, &ctx) == 0,
                "start parent watch");
    ASSERT_TRUE(psionic_parent_watch_triggered(&pw) == 0, "not triggered while parent alive");
    psionic_parent_watch_set_listener(&pw, lfd, "127.0.0.1", 0);

    AcceptLoopArg loop_arg;
    loop_arg.lfd = lfd;
    loop_arg.ctx = &ctx;
    atomic_init(&loop_arg.ready, 0);

    pthread_t srv_th;
    ASSERT_TRUE(pthread_create(&srv_th, NULL, accept_loop_thread, &loop_arg) == 0, "spawn accept thread");
    while (!atomic_load_explicit(&loop_arg.ready, memory_order_acquire)) {
        sleep_ms(1);
    }
    sleep_ms(10);

    double t0 = test_now_ms();
    ASSERT_TRUE(kill(parent, SIGKILL) == 0, "SIGKILL dummy parent");
    ASSERT_TRUE(pthread_join(srv_th, NULL) == 0, "join accept thread");
    psionic_parent_watch_stop(&pw);
    close(lfd);
    double elapsed = test_now_ms() - t0;

    int status = 0;
    (void)waitpid(parent, &status, 0);

    ASSERT_TRUE(psionic_parent_watch_triggered(&pw) == 1, "triggered on SIGKILL");
    ASSERT_TRUE(atomic_load(&ctx.calls) == 1, "callback invoked once");
    ASSERT_TRUE(elapsed <= 50.0, "blocked accept() woke and tore down in <= 50 ms");
    printf("[PASS] test_sigkill_wakes_blocked_accept_under_50ms (%.2f ms <= 50 ms)\n", elapsed);
    return 0;
}

static int test_normal_stop_without_parent_death(void) {
    pid_t parent = fork();
    ASSERT_TRUE(parent >= 0, "fork live parent");
    if (parent == 0) {
        for (;;) pause();
        _exit(0);
    }

    TestWatchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    atomic_init(&ctx.calls, 0);
    atomic_init(&ctx.stop_flag, 0);

    PsionicParentWatch pw;
    ASSERT_TRUE(psionic_parent_watch_start(&pw, (int64_t)parent, on_test_parent_exit, &ctx) == 0,
                "start on live parent");
    sleep_ms(15);
    ASSERT_TRUE(psionic_parent_watch_triggered(&pw) == 0, "still alive");

    double t0 = test_now_ms();
    psionic_parent_watch_stop(&pw);
    double stop_ms = test_now_ms() - t0;
    ASSERT_TRUE(stop_ms <= 50.0, "clean watcher stop <= 50 ms");
    psionic_parent_watch_stop(&pw);

    (void)kill(parent, SIGKILL);
    int status = 0;
    (void)waitpid(parent, &status, 0);
    sleep_ms(10);
    ASSERT_TRUE(atomic_load(&ctx.calls) == 0, "disarmed watcher never fires after stop");
    printf("[PASS] test_normal_stop_without_parent_death (stop=%.2f ms)\n", stop_ms);
    return 0;
}

/* ---- Live Sidecar Subprocess E2E Helpers (`SIGKILL` + Dead-PID Race) ---- */

static int pick_ephemeral_port(void) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(0);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(s);
        return -1;
    }
    socklen_t alen = sizeof(addr);
    int port = -1;
    if (getsockname(s, (struct sockaddr *)&addr, &alen) == 0) {
        port = (int)ntohs(addr.sin_port);
    }
    close(s);
    return port;
}

static int can_bind_port_now(int port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return 0;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    int ok = (bind(s, (struct sockaddr *)&addr, sizeof(addr)) == 0) ? 1 : 0;
    close(s);
    return ok;
}

static int http_health_200(int port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return 0;
    struct timeval tv = { 1, 0 };
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(s);
        return 0;
    }
    const char *req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    if (send(s, req, strlen(req), 0) <= 0) {
        close(s);
        return 0;
    }
    char resp[512];
    ssize_t n = recv(s, resp, sizeof(resp) - 1, 0);
    close(s);
    if (n <= 0) return 0;
    resp[n] = '\0';
    return (strstr(resp, "200 OK") != NULL) ? 1 : 0;
}

static int write_text_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t n = strlen(text);
    int ok = (fwrite(text, 1, n, f) == n) ? 0 : -1;
    fclose(f);
    return ok;
}

static int write_synthetic_decision_model(const char *dir) {
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) return -1;
    char p[512];
    snprintf(p, sizeof(p), "%s/config.json", dir);
    if (write_text_file(
            p,
            "{\"architectures\":[\"NemotronForDecision\"],\"model_type\":\"ministral3\","
            "\"hidden_size\":64,\"num_hidden_layers\":1,\"num_attention_heads\":4,"
            "\"num_key_value_heads\":2,\"head_dim\":16,\"intermediate_size\":128,"
            "\"vocab_size\":256,\"rms_norm_eps\":1e-5,\"mask_token_id\":100,"
            "\"state_end_token_id\":101,\"is_causal\":false,\"tie_word_embeddings\":false}") != 0) {
        return -1;
    }
    snprintf(p, sizeof(p), "%s/decision.json", dir);
    if (write_text_file(
            p,
            "{\"decision_attention_layout\":\"state_sees_own_question\","
            "\"readout_token_id\":100,\"state_end_token_id\":101,"
            "\"temperature\":{\"choice\":1.0,\"noul\":1.0,\"score\":1.0}}") != 0) {
        return -1;
    }
    snprintf(p, sizeof(p), "%s/tokenizer.json", dir);
    if (write_text_file(
            p,
            "{\"model\":{\"type\":\"BPE\",\"vocab\":{"
            "\"<unk>\":0,\"<s>\":1,\"</s>\":2,\"<SPECIAL_100>\":100,\"<SPECIAL_101>\":101,"
            "\"A\":65,\"B\":66,\"a\":97,\"b\":98},\"merges\":[]}}") != 0) {
        return -1;
    }

    /* 1-layer BF16 safetensors (vocab=256, d=64, qdim=64, kvdim=32, hidden=128) */
    typedef struct {
        const char *name;
        int         ndims;
        int         d0;
        int         d1;
    } StEntry;
    const StEntry entries[] = {
        { "model.embed_tokens.weight", 2, 256, 64 },
        { "model.norm.weight", 1, 64, 1 },
        { "lm_head.weight", 2, 256, 64 },
        { "model.layers.0.input_layernorm.weight", 1, 64, 1 },
        { "model.layers.0.self_attn.q_proj.weight", 2, 64, 64 },
        { "model.layers.0.self_attn.k_proj.weight", 2, 32, 64 },
        { "model.layers.0.self_attn.v_proj.weight", 2, 32, 64 },
        { "model.layers.0.self_attn.o_proj.weight", 2, 64, 64 },
        { "model.layers.0.post_attention_layernorm.weight", 1, 64, 1 },
        { "model.layers.0.mlp.gate_proj.weight", 2, 128, 64 },
        { "model.layers.0.mlp.up_proj.weight", 2, 128, 64 },
        { "model.layers.0.mlp.down_proj.weight", 2, 64, 128 },
    };
    char hdr[4096];
    size_t hlen = 0;
    hlen += (size_t)snprintf(hdr + hlen, sizeof(hdr) - hlen, "{");
    size_t off = 0;
    const size_t n_ent = sizeof(entries) / sizeof(entries[0]);
    for (size_t i = 0; i < n_ent; i++) {
        size_t elems = (size_t)entries[i].d0 * (size_t)(entries[i].ndims == 2 ? entries[i].d1 : 1);
        size_t bytes = elems * 2u;
        if (entries[i].ndims == 1) {
            hlen += (size_t)snprintf(
                hdr + hlen, sizeof(hdr) - hlen,
                "%s\"%s\":{\"dtype\":\"BF16\",\"shape\":[%d],\"data_offsets\":[%zu,%zu]}",
                i > 0 ? "," : "", entries[i].name, entries[i].d0, off, off + bytes);
        } else {
            hlen += (size_t)snprintf(
                hdr + hlen, sizeof(hdr) - hlen,
                "%s\"%s\":{\"dtype\":\"BF16\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]}",
                i > 0 ? "," : "", entries[i].name, entries[i].d0, entries[i].d1, off, off + bytes);
        }
        off += bytes;
    }
    hlen += (size_t)snprintf(hdr + hlen, sizeof(hdr) - hlen, "}");

    snprintf(p, sizeof(p), "%s/model.safetensors", dir);
    FILE *f = fopen(p, "wb");
    if (!f) return -1;
    uint64_t hlen64 = (uint64_t)hlen;
    uint8_t le8[8];
    for (int b = 0; b < 8; b++) le8[b] = (uint8_t)((hlen64 >> (b * 8)) & 0xFFu);
    (void)fwrite(le8, 1, 8, f);
    (void)fwrite(hdr, 1, hlen, f);
    uint16_t bf16_small = 0x3C00u; /* ~0.0078 in BF16 */
    for (size_t i = 0; i < off / 2u; i++) {
        (void)fwrite(&bf16_small, 2, 1, f);
    }
    fclose(f);
    return 0;
}

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} PwByteBuf;

static void pw_bb_push(PwByteBuf *b, const void *src, size_t n) {
    if (b->len + n > b->cap) {
        size_t ncap = b->cap ? b->cap * 2u : 4096u;
        while (ncap < b->len + n) ncap *= 2u;
        b->buf = (uint8_t *)realloc(b->buf, ncap);
        b->cap = ncap;
    }
    if (src) memcpy(b->buf + b->len, src, n);
    else memset(b->buf + b->len, 0, n);
    b->len += n;
}
static void pw_bb_u8(PwByteBuf *b, uint8_t v) { pw_bb_push(b, &v, 1); }
static void pw_bb_u32(PwByteBuf *b, uint32_t v) {
    uint8_t le[4] = { (uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24) };
    pw_bb_push(b, le, 4);
}
static void pw_bb_i32(PwByteBuf *b, int32_t v) { pw_bb_u32(b, (uint32_t)v); }
static void pw_bb_u64(PwByteBuf *b, uint64_t v) {
    pw_bb_u32(b, (uint32_t)(v & 0xFFFFFFFFULL));
    pw_bb_u32(b, (uint32_t)(v >> 32));
}
static void pw_bb_f32(PwByteBuf *b, float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    pw_bb_u32(b, u);
}
static void pw_bb_str(PwByteBuf *b, const char *s) {
    size_t n = strlen(s);
    pw_bb_u64(b, (uint64_t)n);
    pw_bb_push(b, s, n);
}
static void pw_kv_str(PwByteBuf *b, const char *k, const char *v) {
    pw_bb_str(b, k); pw_bb_u32(b, 8u); pw_bb_str(b, v);
}
static void pw_kv_u32(PwByteBuf *b, const char *k, uint32_t v) {
    pw_bb_str(b, k); pw_bb_u32(b, 4u); pw_bb_u32(b, v);
}
static void pw_kv_f32(PwByteBuf *b, const char *k, float v) {
    pw_bb_str(b, k); pw_bb_u32(b, 6u); pw_bb_f32(b, v);
}

typedef struct {
    char     name[96];
    uint32_t ndims;
    uint64_t dims[3];
    uint32_t type; /* 0=F32, 12=Q4_K, 14=Q6_K, 30=BF16 */
} PwGgufTensor;

static size_t pw_tensor_bytes(const PwGgufTensor *t) {
    uint64_t elems = 1;
    for (uint32_t i = 0; i < t->ndims; i++) elems *= t->dims[i];
    if (t->type == 0) return (size_t)(elems * 4ULL);
    if (t->type == 30) return (size_t)(elems * 2ULL);
    if (t->type == 12) return (size_t)((elems / 256ULL) * 144ULL);
    if (t->type == 14) return (size_t)((elems / 256ULL) * 210ULL);
    return 0;
}

static void pw_add_t(PwGgufTensor *arr, size_t *n, const char *name,
                     uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t ty) {
    PwGgufTensor *t = &arr[(*n)++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = nd;
    t->dims[0] = d0; t->dims[1] = d1; t->dims[2] = d2;
    t->type = ty;
}

static void pw_gpt2_byte_utf8(int b, char out_u8[4], size_t *out_len) {
    uint32_t cp = 0;
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
        cp = (uint32_t)b;
    } else {
        int extra = 256;
        for (int k = 0; k < b; k++) {
            int mapped = ((k >= 33 && k <= 126) || (k >= 161 && k <= 172) || (k >= 174 && k <= 255));
            if (!mapped) extra++;
        }
        cp = (uint32_t)extra;
    }
    if (cp < 0x80u) {
        out_u8[0] = (char)cp;
        *out_len = 1u;
    } else {
        out_u8[0] = (char)(0xC0u | (cp >> 6));
        out_u8[1] = (char)(0x80u | (cp & 0x3Fu));
        *out_len = 2u;
    }
}

static int write_synthetic_qwen4_gguf(const char *path) {
    const uint64_t n_vocab = 248320ULL;
    PwByteBuf kv = { NULL, 0, 0 };
    uint64_t nkv = 0;
    pw_kv_str(&kv, "general.architecture", "qwen4exp"); nkv++;
    pw_kv_str(&kv, "general.name", "Qwen4-ParentWatch-Test"); nkv++;
    pw_kv_u32(&kv, "qwen4exp.block_count", 4); nkv++;
    pw_kv_u32(&kv, "qwen4exp.context_length", 1024); nkv++;
    pw_kv_u32(&kv, "qwen4exp.embedding_length", 256); nkv++;
    pw_kv_u32(&kv, "qwen4exp.attention.head_count", 4); nkv++;
    pw_kv_u32(&kv, "qwen4exp.attention.head_count_kv", 2); nkv++;
    pw_kv_u32(&kv, "qwen4exp.attention.key_length", 64); nkv++;
    pw_kv_u32(&kv, "qwen4exp.attention.value_length", 64); nkv++;
    pw_kv_f32(&kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f); nkv++;
    pw_kv_u32(&kv, "qwen4exp.rope.dimension_count", 32); nkv++;
    pw_kv_f32(&kv, "qwen4exp.rope.freq_base", 10000000.0f); nkv++;
    pw_bb_str(&kv, "qwen4exp.rope.dimension_sections"); pw_bb_u32(&kv, 9u); pw_bb_u32(&kv, 5u); pw_bb_u64(&kv, 4);
    pw_bb_i32(&kv, 6); pw_bb_i32(&kv, 6); pw_bb_i32(&kv, 4); pw_bb_i32(&kv, 0); nkv++;
    pw_kv_u32(&kv, "qwen4exp.expert_count", 4); nkv++;
    pw_kv_u32(&kv, "qwen4exp.expert_used_count", 2); nkv++;
    pw_kv_u32(&kv, "qwen4exp.expert_feed_forward_length", 256); nkv++;
    pw_kv_u32(&kv, "qwen4exp.expert_shared_feed_forward_length", 256); nkv++;
    pw_kv_u32(&kv, "qwen4exp.ssm.conv_kernel", 4); nkv++;
    pw_kv_u32(&kv, "qwen4exp.ssm.state_size", 64); nkv++;
    pw_kv_u32(&kv, "qwen4exp.ssm.group_count", 2); nkv++;
    pw_kv_u32(&kv, "qwen4exp.ssm.time_step_rank", 4); nkv++;
    pw_kv_u32(&kv, "qwen4exp.ssm.inner_size", 256); nkv++;
    pw_kv_u32(&kv, "qwen4exp.full_attention_interval", 4); nkv++;
    pw_bb_str(&kv, "qwen4exp.attention.recurrent_layers"); pw_bb_u32(&kv, 9u); pw_bb_u32(&kv, 7u); pw_bb_u64(&kv, 4);
    pw_bb_u8(&kv, 1); pw_bb_u8(&kv, 1); pw_bb_u8(&kv, 1); pw_bb_u8(&kv, 0); nkv++;
    pw_kv_u32(&kv, "qwen4exp.hyper_connection.count", 4); nkv++;
    pw_kv_u32(&kv, "qwen4exp.hyper_connection.low_rank", 64); nkv++;
    pw_kv_u32(&kv, "qwen4exp.attention.indexer.head_count", 2); nkv++;
    pw_kv_u32(&kv, "qwen4exp.attention.indexer.key_length", 32); nkv++;
    pw_kv_u32(&kv, "qwen4exp.attention.indexer.top_k", 8); nkv++;
    pw_bb_str(&kv, "qwen4exp.attention.compress_ratios"); pw_bb_u32(&kv, 9u); pw_bb_u32(&kv, 5u); pw_bb_u64(&kv, 4);
    pw_bb_i32(&kv, 0); pw_bb_i32(&kv, 0); pw_bb_i32(&kv, 0); pw_bb_i32(&kv, 4); nkv++;
    static const char *const k_qwen4_specials[33] = {
        "<|endoftext|>",         "<|im_start|>",          "<|im_end|>",
        "<|object_ref_start|>",  "<|object_ref_end|>",    "<|box_start|>",
        "<|box_end|>",           "<|quad_start|>",        "<|quad_end|>",
        "<|vision_start|>",      "<|vision_end|>",        "<|vision_pad|>",
        "<|image_pad|>",         "<|video_pad|>",         "<tool_call>",
        "</tool_call>",          "<|fim_prefix|>",        "<|fim_middle|>",
        "<|fim_suffix|>",        "<|fim_pad|>",           "<|repo_name|>",
        "<|file_sep|>",          "<tool_response>",       "</tool_response>",
        "<think>",               "</think>",              "<|audio_start|>",
        "<|audio_end|>",         "<tts_pad>",             "<tts_text_bos>",
        "<tts_text_eod>",        "<tts_text_bos_single>", "<|audio_pad|>"
    };
    pw_bb_str(&kv, "tokenizer.ggml.tokens"); pw_bb_u32(&kv, 9u); pw_bb_u32(&kv, 8u); pw_bb_u64(&kv, n_vocab);
    for (uint64_t i = 0; i < n_vocab; i++) {
        if (i < 256ULL) {
            char u8[4];
            size_t ulen = 0;
            pw_gpt2_byte_utf8((int)i, u8, &ulen);
            pw_bb_u64(&kv, (uint64_t)ulen);
            pw_bb_push(&kv, u8, ulen);
        } else if (i >= 248044ULL && i < 248077ULL) {
            pw_bb_str(&kv, k_qwen4_specials[i - 248044ULL]);
        } else if (i >= 248077ULL) {
            char rbuf[48];
            snprintf(rbuf, sizeof(rbuf), "<|reserved_token_%llu|>", (unsigned long long)i);
            pw_bb_str(&kv, rbuf);
        } else {
            pw_bb_str(&kv, "aa");
        }
    }
    nkv++;

    PwGgufTensor ts[128];
    size_t nt = 0;
    pw_add_t(ts, &nt, "token_embd.weight", 2, 256, n_vocab, 1, 12);
    pw_add_t(ts, &nt, "output.weight", 2, 256, n_vocab, 1, 14);
    pw_add_t(ts, &nt, "output_hc_norm.weight", 1, 1024, 1, 1, 0);
    pw_add_t(ts, &nt, "output_hc_down.weight", 2, 1024, 64, 1, 30);
    pw_add_t(ts, &nt, "output_hc_up.weight", 2, 64, 1024, 1, 30);

    for (uint32_t il = 0; il < 4; il++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_norm.weight", il); pw_add_t(ts, &nt, nm, 1, 1024, 1, 1, 0);
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_up.weight", il);   pw_add_t(ts, &nt, nm, 2, 64, 1024, 1, 30);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_norm.weight", il);  pw_add_t(ts, &nt, nm, 1, 1024, 1, 1, 0);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_up.weight", il);    pw_add_t(ts, &nt, nm, 2, 64, 1024, 1, 30);
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_down_inject.weight", il); pw_add_t(ts, &nt, nm, 2, 1024, 68, 1, 30);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_down_inject.weight", il);  pw_add_t(ts, &nt, nm, 2, 1024, 68, 1, 30);

        if (il < 3) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv_gate.weight", il);   pw_add_t(ts, &nt, nm, 2, 256, 768, 1, 14);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_beta_alpha.weight", il);  pw_add_t(ts, &nt, nm, 2, 256, 8, 1, 30);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_conv1d.weight", il);      pw_add_t(ts, &nt, nm, 2, 4, 512, 1, 0);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_dt.bias", il);            pw_add_t(ts, &nt, nm, 1, 4, 1, 1, 0);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_a", il);                  pw_add_t(ts, &nt, nm, 1, 4, 1, 1, 0);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_norm.weight", il);        pw_add_t(ts, &nt, nm, 1, 64, 1, 1, 0);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", il);         pw_add_t(ts, &nt, nm, 2, 256, 256, 1, 12);
        } else {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", il);          pw_add_t(ts, &nt, nm, 2, 256, 512, 1, 12);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", il);          pw_add_t(ts, &nt, nm, 2, 256, 128, 1, 12);
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", il);          pw_add_t(ts, &nt, nm, 2, 256, 128, 1, 14);
            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", il);     pw_add_t(ts, &nt, nm, 2, 256, 256, 1, 12);
            snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", il);     pw_add_t(ts, &nt, nm, 1, 64, 1, 1, 0);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", il);     pw_add_t(ts, &nt, nm, 1, 64, 1, 1, 0);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_proj.weight", il);  pw_add_t(ts, &nt, nm, 2, 256, 64, 1, 30);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_proj.weight", il);  pw_add_t(ts, &nt, nm, 2, 256, 32, 1, 30);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_norm.weight", il);  pw_add_t(ts, &nt, nm, 1, 32, 1, 1, 0);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_norm.weight", il);  pw_add_t(ts, &nt, nm, 1, 32, 1, 1, 0);
        }
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", il);        pw_add_t(ts, &nt, nm, 2, 256, 4, 1, 0);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", il);       pw_add_t(ts, &nt, nm, 3, 256, 256, 4, 14);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_exps.weight", il);       pw_add_t(ts, &nt, nm, 3, 256, 256, 4, 12);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_exps.weight", il);         pw_add_t(ts, &nt, nm, 3, 256, 256, 4, 12);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp_shexp.weight", il);  pw_add_t(ts, &nt, nm, 1, 256, 1, 1, 0);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_shexp.weight", il);      pw_add_t(ts, &nt, nm, 2, 256, 256, 1, 12);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", il);        pw_add_t(ts, &nt, nm, 2, 256, 256, 1, 12);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", il);      pw_add_t(ts, &nt, nm, 2, 256, 256, 1, 14);
    }

    PwByteBuf out = { NULL, 0, 0 };
    pw_bb_u32(&out, 0x46554747u);
    pw_bb_u32(&out, 3u);
    pw_bb_u64(&out, (uint64_t)nt);
    pw_bb_u64(&out, nkv);
    pw_bb_push(&out, kv.buf, kv.len);
    free(kv.buf);

    uint64_t rel_off = 0;
    for (size_t i = 0; i < nt; i++) {
        pw_bb_str(&out, ts[i].name);
        pw_bb_u32(&out, ts[i].ndims);
        for (uint32_t d = 0; d < ts[i].ndims; d++) pw_bb_u64(&out, ts[i].dims[d]);
        pw_bb_u32(&out, ts[i].type);
        pw_bb_u64(&out, rel_off);
        size_t nb = pw_tensor_bytes(&ts[i]);
        rel_off = (rel_off + (uint64_t)nb + 31ULL) & ~31ULL;
    }
    size_t aligned = (out.len + 31u) & ~31u;
    if (aligned > out.len) pw_bb_push(&out, NULL, aligned - out.len);

    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) { free(out.buf); return -1; }
    ssize_t wr = write(fd, out.buf, out.len);
    int ok = (wr == (ssize_t)out.len && ftruncate(fd, (off_t)(out.len + (size_t)rel_off)) == 0) ? 0 : -1;
    close(fd);
    free(out.buf);
    return ok;
}

static int run_live_sidecar_e2e(const char *label,
                                char *const base_argv[],
                                int base_argc,
                                int port,
                                const char *lock_dir) {
    /* 0. Verify `--help` advertises `--parent-pid` (and warm macOS AMFI first-exec cache). */
    {
        int help_pipe[2] = { -1, -1 };
        ASSERT_TRUE(pipe(help_pipe) == 0, "pipe for --help check");
        pid_t hp = fork();
        ASSERT_TRUE(hp >= 0, "fork --help check");
        if (hp == 0) {
            close(help_pipe[0]);
            (void)dup2(help_pipe[1], STDOUT_FILENO);
            (void)dup2(help_pipe[1], STDERR_FILENO);
            close(help_pipe[1]);
            char *help_argv[3] = { base_argv[0], (char *)"--help", NULL };
            execv(help_argv[0], help_argv);
            _exit(127);
        }
        close(help_pipe[1]);
        char help_buf[8192];
        size_t help_len = 0;
        while (help_len + 1 < sizeof(help_buf)) {
            ssize_t nr = read(help_pipe[0], help_buf + help_len, sizeof(help_buf) - 1 - help_len);
            if (nr <= 0) break;
            help_len += (size_t)nr;
        }
        help_buf[help_len] = '\0';
        close(help_pipe[0]);
        int hst = 0;
        (void)waitpid(hp, &hst, 0);
        ASSERT_TRUE(strstr(help_buf, "--parent-pid") != NULL,
                    "sidecar --help advertises --parent-pid");
    }

    /* 1. Race-condition test: passing an already-exited PID exits cleanly in < 100 ms. */
    pid_t dead_pid = make_reaped_dead_pid();
    ASSERT_TRUE(dead_pid > 0, "make_reaped_dead_pid for live sidecar");

    char dead_pid_str[32];
    snprintf(dead_pid_str, sizeof(dead_pid_str), "%d", (int)dead_pid);
    char *dead_argv[32];
    for (int i = 0; i < base_argc; i++) dead_argv[i] = base_argv[i];
    dead_argv[base_argc + 0] = (char *)"--parent-pid";
    dead_argv[base_argc + 1] = dead_pid_str;
    dead_argv[base_argc + 2] = NULL;

    double td0 = test_now_ms();
    pid_t dead_child = fork();
    ASSERT_TRUE(dead_child >= 0, "fork dead-pid sidecar");
    if (dead_child == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDOUT_FILENO);
            (void)dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        execv(dead_argv[0], dead_argv);
        _exit(127);
    }
    int dead_status = 0;
    double dead_deadline = td0 + 2000.0;
    pid_t wr = 0;
    while (test_now_ms() < dead_deadline) {
        wr = waitpid(dead_child, &dead_status, WNOHANG);
        if (wr == dead_child) break;
        sleep_ms(1);
    }
    double dead_ms = test_now_ms() - td0;
    if (wr != dead_child) {
        (void)kill(dead_child, SIGKILL);
        (void)waitpid(dead_child, &dead_status, 0);
    }
    ASSERT_TRUE(wr == dead_child, "already-dead --parent-pid sidecar exited without hanging");
    ASSERT_TRUE(WIFEXITED(dead_status) && WEXITSTATUS(dead_status) == 0,
                "already-dead --parent-pid sidecar exited with code 0");
    ASSERT_TRUE(dead_ms <= 100.0, "already-dead --parent-pid sidecar exited in <= 100 ms");
    printf("[PASS] %s dead-PID race check (exited code=0 in %.2f ms <= 100 ms)\n", label, dead_ms);

    /* 2. Live SIGKILL (`kill -9`) test: dummy parent spawns sidecar -> wait /health -> kill -9 parent. */
    int pid_pipe[2] = { -1, -1 };
    ASSERT_TRUE(pipe(pid_pipe) == 0, "pipe for sidecar pid");
    pid_t dummy_parent = fork();
    ASSERT_TRUE(dummy_parent >= 0, "fork dummy supervisor parent");
    if (dummy_parent == 0) {
        close(pid_pipe[0]);
        char my_pid_str[32];
        snprintf(my_pid_str, sizeof(my_pid_str), "%d", (int)getpid());
        pid_t sidecar = fork();
        if (sidecar < 0) _exit(2);
        if (sidecar == 0) {
            close(pid_pipe[1]);
            if (lock_dir && lock_dir[0]) {
                setenv("PSIONIC_METAL_LOCK_DIR", lock_dir, 1);
            }
            int devnull = open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                (void)dup2(devnull, STDOUT_FILENO);
                (void)dup2(devnull, STDERR_FILENO);
                close(devnull);
            }
            char *live_argv[32];
            for (int i = 0; i < base_argc; i++) live_argv[i] = base_argv[i];
            live_argv[base_argc + 0] = (char *)"--parent-pid";
            live_argv[base_argc + 1] = my_pid_str;
            live_argv[base_argc + 2] = NULL;
            execv(live_argv[0], live_argv);
            _exit(127);
        }
        int32_t spid = (int32_t)sidecar;
        ssize_t nwr = write(pid_pipe[1], &spid, sizeof(spid));
        (void)nwr;
        close(pid_pipe[1]);
        for (;;) pause();
        _exit(0);
    }
    close(pid_pipe[1]);
    int32_t sidecar_pid_i32 = -1;
    ASSERT_TRUE(read(pid_pipe[0], &sidecar_pid_i32, sizeof(sidecar_pid_i32)) == (ssize_t)sizeof(sidecar_pid_i32),
                "read spawned sidecar pid");
    close(pid_pipe[0]);
    pid_t sidecar_pid = (pid_t)sidecar_pid_i32;
    ASSERT_TRUE(sidecar_pid > 0, "valid sidecar pid");

    /* Wait until /health returns 200 OK */
    double boot_deadline = test_now_ms() + 15000.0;
    int healthy = 0;
    while (test_now_ms() < boot_deadline) {
        if (kill(sidecar_pid, 0) != 0 && errno == ESRCH) break;
        if (http_health_200(port)) {
            healthy = 1;
            break;
        }
        sleep_ms(10);
    }
    if (!healthy) {
        (void)kill(dummy_parent, SIGKILL);
        (void)kill(sidecar_pid, SIGKILL);
        int st = 0;
        (void)waitpid(dummy_parent, &st, 0);
    }
    ASSERT_TRUE(healthy == 1, "sidecar /health became ready before SIGKILL");

    /* Send SIGKILL (`kill -9`) to dummy_parent and measure sidecar exit + port unbind! */
    double tk0 = test_now_ms();
    ASSERT_TRUE(kill(dummy_parent, SIGKILL) == 0, "kill -9 dummy_parent");
    int st_parent = 0;
    (void)waitpid(dummy_parent, &st_parent, 0);

    int proc_gone = 0;
    int port_unbound = 0;
    while (test_now_ms() - tk0 < 2000.0) {
        if (!proc_gone && kill(sidecar_pid, 0) != 0 && errno == ESRCH) {
            proc_gone = 1;
        }
        if (proc_gone && can_bind_port_now(port)) {
            port_unbound = 1;
            break;
        }
        struct timespec tiny = { 0, 500000L }; /* 0.5 ms */
        nanosleep(&tiny, NULL);
    }
    double teardown_ms = test_now_ms() - tk0;
    if (!proc_gone) {
        (void)kill(sidecar_pid, SIGKILL);
    }
    ASSERT_TRUE(proc_gone == 1, "sidecar exited cleanly with 0 orphaned processes after parent SIGKILL");
    ASSERT_TRUE(port_unbound == 1, "sidecar unbound its TCP port after parent SIGKILL");
    ASSERT_TRUE(teardown_ms <= 100.0, "sidecar exited and unbound TCP port in <= 100 ms");

    if (lock_dir && lock_dir[0]) {
        char lpath[512];
        snprintf(lpath, sizeof(lpath), "%s/psionic-metal-heavy.lock", lock_dir);
        int lfd = open(lpath, O_CREAT | O_RDWR, 0666);
        if (lfd >= 0) {
            int flock_ok = (flock(lfd, LOCK_EX | LOCK_NB) == 0) ? 1 : 0;
            if (flock_ok) (void)flock(lfd, LOCK_UN);
            close(lfd);
            unlink(lpath);
            ASSERT_TRUE(flock_ok == 1, "psionic-metal-heavy.lock released immediately");
        }
    }

    printf("[PASS] %s live parent SIGKILL (`kill -9`) -> 0 orphans + TCP port unbound in %.2f ms (<= 100 ms)\n",
           label, teardown_ms);
    return 0;
}

static int test_live_decision_serve_if_configured(void) {
    const char *bin = getenv("PSIONIC_DECISION_SERVE_BIN");
    if (!bin || !bin[0]) return 0;
    const char *shader = getenv("PSIONIC_DECISION_SHADER");

    char model_dir[256];
    snprintf(model_dir, sizeof(model_dir), "/tmp/ps-pw-dec-%d", (int)getpid());
    ASSERT_TRUE(write_synthetic_decision_model(model_dir) == 0, "write synthetic decision model");

    int port = pick_ephemeral_port();
    ASSERT_TRUE(port > 0, "ephemeral port for decision-serve");
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);

    char *argv_buf[16];
    int argc = 0;
    argv_buf[argc++] = (char *)bin;
    argv_buf[argc++] = (char *)"--model-dir";
    argv_buf[argc++] = model_dir;
    argv_buf[argc++] = (char *)"--host";
    argv_buf[argc++] = (char *)"127.0.0.1";
    argv_buf[argc++] = (char *)"--port";
    argv_buf[argc++] = port_str;
    if (shader && shader[0]) {
        argv_buf[argc++] = (char *)"--shader";
        argv_buf[argc++] = (char *)shader;
    }

    int rc = run_live_sidecar_e2e("psionic-decision-serve", argv_buf, argc, port, NULL);

    char p[512];
    snprintf(p, sizeof(p), "%s/config.json", model_dir); unlink(p);
    snprintf(p, sizeof(p), "%s/decision.json", model_dir); unlink(p);
    snprintf(p, sizeof(p), "%s/tokenizer.json", model_dir); unlink(p);
    snprintf(p, sizeof(p), "%s/model.safetensors", model_dir); unlink(p);
    rmdir(model_dir);
    return rc;
}

static int test_live_qwen4_serve_if_configured(void) {
    const char *bin = getenv("PSIONIC_QWEN4_SERVE_BIN");
    const char *kernels = getenv("PSIONIC_QWEN4_KERNELS");
    if (!bin || !bin[0] || !kernels || !kernels[0]) return 0;

    char gguf_path[256];
    snprintf(gguf_path, sizeof(gguf_path), "/tmp/ps-pw-q4-%d.gguf", (int)getpid());
    ASSERT_TRUE(write_synthetic_qwen4_gguf(gguf_path) == 0, "write synthetic qwen4 gguf");

    char lock_dir[256];
    snprintf(lock_dir, sizeof(lock_dir), "/tmp/ps-pw-lock-%d", (int)getpid());
    (void)mkdir(lock_dir, 0700);

    int port = pick_ephemeral_port();
    ASSERT_TRUE(port > 0, "ephemeral port for qwen4-serve");
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);

    char *argv_buf[20];
    int argc = 0;
    argv_buf[argc++] = (char *)bin;
    argv_buf[argc++] = (char *)"--model";
    argv_buf[argc++] = gguf_path;
    argv_buf[argc++] = (char *)"--kernels";
    argv_buf[argc++] = (char *)kernels;
    argv_buf[argc++] = (char *)"--host";
    argv_buf[argc++] = (char *)"127.0.0.1";
    argv_buf[argc++] = (char *)"--port";
    argv_buf[argc++] = port_str;
    argv_buf[argc++] = (char *)"--ctx-size";
    argv_buf[argc++] = (char *)"512";
    argv_buf[argc++] = (char *)"--max-slots";
    argv_buf[argc++] = (char *)"1";
    argv_buf[argc++] = (char *)"--no-mtp";
    argv_buf[argc++] = (char *)"--disable-model-defaults";

    int rc = run_live_sidecar_e2e("psionic-qwen4-serve", argv_buf, argc, port, lock_dir);

    unlink(gguf_path);
    rmdir(lock_dir);
    return rc;
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    if (test_parse_pid() != 0) return 1;
    if (test_noop_and_self_pid() != 0) return 1;
    if (test_already_reaped_dead_pid() != 0) return 1;
    if (test_unreaped_zombie_pid() != 0) return 1;
    if (test_sigkill_wakes_blocked_accept_under_50ms() != 0) return 1;
    if (test_normal_stop_without_parent_death() != 0) return 1;
    if (test_live_decision_serve_if_configured() != 0) return 1;
    if (test_live_qwen4_serve_if_configured() != 0) return 1;
    printf("ALL parent_watch_test CHECKS PASSED\n");
    return 0;
}
