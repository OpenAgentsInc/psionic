/* Firm reason: 5 (native Objective-C/C11 loopback & Metal/UMA integration test for
   SYB-06 openagents#14881 & SYB-07 psionic#1286 in psionic-serve-security.h and qwen4-serve.c:
   verifies zero-sudo MTLCreateSystemDefaultDevice.currentAllocatedSize + task_vm_info residency
   telemetry without GGUF mmap double-counting, Linux statm/DRM fdinfo parsers with client-id
   deduplication, lock-free PsionicAbortRegistry targeted/all abort, and non-blocking loopback
   POST /v1/abort + GET /server_info + GET /health while sv->mu is held mid-32K-prefill). */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define QWEN4_SERVE_NO_MAIN 1
#define QWEN4_SERVE_HAS_HOST_TELEMETRY 1
#include "../platform/qwen4-serve.c"

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

static double syb06_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void syb06_sleep_ms(int ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
}

/* ---- 1. Zero-sudo macOS Metal + UMA Residency & mmap Non-Double-Counting ---- */
static int test_macos_uma_residency(const char *work_dir) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    CHECK(dev != nil);

    int64_t peak_tracker = 0;
    PsionicResidencySnapshot base;
    psionic_sample_residency_with_peak(&peak_tracker, 0, &base);
    CHECK(base.host_anon_bytes > 0);
    CHECK(base.peak_footprint_bytes >= base.host_anon_bytes || base.peak_footprint_bytes > 0);

    const size_t gpu_alloc_bytes = 64u * 1024u * 1024u;
    PsionicResidencySnapshot with_gpu;
    @autoreleasepool {
        id<MTLBuffer> mtl_buf = [dev newBufferWithLength:gpu_alloc_bytes
                                                 options:MTLResourceStorageModeShared];
        CHECK(mtl_buf != nil);
        memset([mtl_buf contents], 0x5A, gpu_alloc_bytes);
        psionic_sample_residency_with_peak(&peak_tracker, 0, &with_gpu);
        CHECK(with_gpu.gpu_resident_bytes >= base.gpu_resident_bytes + (int64_t)(gpu_alloc_bytes - 4096u));
        CHECK(with_gpu.peak_footprint_bytes >= base.peak_footprint_bytes);
        mtl_buf = nil;
    }

    PsionicResidencySnapshot after_gpu;
    psionic_sample_residency_with_peak(&peak_tracker, 0, &after_gpu);
    CHECK(after_gpu.peak_footprint_bytes >= with_gpu.peak_footprint_bytes);

    /* Anonymous dirty pages must increase host_anon_bytes (task_vm_info.internal). */
    const size_t anon_bytes = 32u * 1024u * 1024u;
    uint8_t *anon_ptr = (uint8_t *)mmap(NULL, anon_bytes, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(anon_ptr != MAP_FAILED);
    for (size_t off = 0; off < anon_bytes; off += 4096u) anon_ptr[off] = (uint8_t)(off >> 12);
    PsionicResidencySnapshot with_anon;
    psionic_sample_residency_with_peak(&peak_tracker, 0, &with_anon);
    CHECK(with_anon.host_anon_bytes >= after_gpu.host_anon_bytes + 24LL * 1024LL * 1024LL);
    CHECK(munmap(anon_ptr, anon_bytes) == 0);

    /* Read-only file-backed mmap pages (simulating GGUF mmap weights) must NOT inflate host_anon_bytes. */
    char mmap_path[1024];
    snprintf(mmap_path, sizeof(mmap_path), "%s/mock-weights.gguf", work_dir);
    int fd = open(mmap_path, O_CREAT | O_TRUNC | O_RDWR, 0600);
    CHECK(fd >= 0);
    const size_t file_bytes = 24u * 1024u * 1024u;
    uint8_t page[4096];
    memset(page, 0x3C, sizeof(page));
    for (size_t written = 0; written < file_bytes; written += sizeof(page)) {
        CHECK(write(fd, page, sizeof(page)) == (ssize_t)sizeof(page));
    }
    PsionicResidencySnapshot before_fmap;
    psionic_sample_residency_with_peak(&peak_tracker, 0, &before_fmap);
    const uint8_t *fmap = (const uint8_t *)mmap(NULL, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    CHECK(fmap != MAP_FAILED);
    volatile uint64_t acc = 0;
    for (size_t off = 0; off < file_bytes; off += 4096u) acc += fmap[off];
    CHECK(acc > 0);
    PsionicResidencySnapshot with_fmap;
    psionic_sample_residency_with_peak(&peak_tracker, 0, &with_fmap);
    int64_t anon_delta = with_fmap.host_anon_bytes - before_fmap.host_anon_bytes;
    CHECK(anon_delta < 8LL * 1024LL * 1024LL);
    CHECK(munmap((void *)fmap, file_bytes) == 0);
    close(fd);
    unlink(mmap_path);

    fprintf(stderr, "  [1/4] macOS Metal/UMA residency ok: gpu=%lld host_anon=%lld peak=%lld fmap_anon_delta=%lld\n",
            (long long)with_gpu.gpu_resident_bytes,
            (long long)with_anon.host_anon_bytes,
            (long long)with_fmap.peak_footprint_bytes,
            (long long)anon_delta);
    return 0;
}

/* ---- 2. Linux /proc/self/statm & /proc/self/fdinfo Parsers ---- */
static int write_text_file(const char *path, const char *txt) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t n = strlen(txt);
    int ok = (fwrite(txt, 1, n, fp) == n) ? 0 : -1;
    fclose(fp);
    return ok;
}

static int test_linux_residency_parsers(const char *work_dir) {
    /* (resident=50000 - shared=30000) * 4096 = 81,920,000 bytes */
    int64_t anon = psionic_parse_linux_statm_buf("100000 50000 30000 100 0 20000 0\n", 4096);
    CHECK(anon == 20000LL * 4096LL);
    CHECK(psionic_parse_linux_statm_buf("1000 200 500 0 0 0 0\n", 4096) == 0);
    CHECK(psionic_parse_linux_statm_buf("", 4096) == 0);

    char fdinfo_dir[1024];
    snprintf(fdinfo_dir, sizeof(fdinfo_dir), "%s/fdinfo", work_dir);
    CHECK(mkdir(fdinfo_dir, 0700) == 0);

    char p1[1080], p2[1080], p3[1080], p4[1080];
    snprintf(p1, sizeof(p1), "%s/3", fdinfo_dir);
    snprintf(p2, sizeof(p2), "%s/4", fdinfo_dir);
    snprintf(p3, sizeof(p3), "%s/5", fdinfo_dir);
    snprintf(p4, sizeof(p4), "%s/6", fdinfo_dir);

    /* FD 3 & FD 4 share drm-client-id: 42 (dup'd render node) -> must count ONCE (640 MiB). */
    const char *drm_42 =
        "pos:\t0\n"
        "flags:\t02000002\n"
        "drm-driver:\tamdgpu\n"
        "drm-client-id:\t42\n"
        "drm-resident-vram0:\t512 MiB\n"
        "drm-resident-gtt:\t128 MiB\n";
    /* FD 5 has distinct drm-client-id: 99 -> adds 64 MiB (65536 KiB). */
    const char *drm_99 =
        "pos:\t0\n"
        "drm-driver:\ti915\n"
        "drm-client-id:\t99\n"
        "drm-resident-system:\t65536 KiB\n";
    /* FD 6 is a regular socket/file without drm-client-id. */
    const char *non_drm = "pos:\t0\nflags:\t02\n";

    CHECK(write_text_file(p1, drm_42) == 0);
    CHECK(write_text_file(p2, drm_42) == 0);
    CHECK(write_text_file(p3, drm_99) == 0);
    CHECK(write_text_file(p4, non_drm) == 0);

    int64_t gpu_bytes = psionic_parse_linux_drm_fdinfo_dir(fdinfo_dir);
    int64_t expected = (512LL + 128LL + 64LL) * 1024LL * 1024LL;
    CHECK(gpu_bytes == expected);

    fprintf(stderr, "  [2/4] Linux statm/fdinfo parsers ok: statm_anon=%lld drm_dedup_bytes=%lld\n",
            (long long)anon, (long long)gpu_bytes);
    return 0;
}

/* ---- 3. Loopback Socket Guard, JSON Parser & Lock-Free PsionicAbortRegistry ---- */
typedef struct {
    PsionicAbortRegistry *reg;
    pthread_mutex_t      *sim_gpu_mu;
    const char           *req_id;
    int                   lock_gpu_mu;
    volatile int          entered;
    volatile int          aborted;
} SimWorkerCtx;

static void *sim_worker_thread(void *arg) {
    SimWorkerCtx *w = (SimWorkerCtx *)arg;
    uint64_t start_ep = 0;
    int slot_tok = psionic_abort_reg_enter(w->reg, w->req_id, NULL, &start_ep);
    if (w->lock_gpu_mu) pthread_mutex_lock(w->sim_gpu_mu);
    w->entered = 1;
    for (int step = 0; step < 500; step++) {
        if (psionic_abort_tls_should_abort() || psionic_abort_reg_should_abort(w->reg, slot_tok, start_ep)) {
            w->aborted = 1;
            break;
        }
        syb06_sleep_ms(4);
    }
    if (w->lock_gpu_mu) pthread_mutex_unlock(w->sim_gpu_mu);
    psionic_abort_reg_leave(w->reg, slot_tok);
    return NULL;
}

static int test_abort_registry_and_guards(void) {
    CHECK(psionic_peer_is_loopback(-1) == 0);
    int unconn = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(unconn >= 0);
    CHECK(psionic_peer_is_loopback(unconn) == 0);
    close(unconn);

    /* Connected IPv4 127.0.0.1 socket pair */
    {
        int lfd = socket(AF_INET, SOCK_STREAM, 0);
        CHECK(lfd >= 0);
        struct sockaddr_in sin;
        memset(&sin, 0, sizeof(sin));
        sin.sin_family = AF_INET;
        sin.sin_port = 0;
        inet_pton(AF_INET, "127.0.0.1", &sin.sin_addr);
        CHECK(bind(lfd, (struct sockaddr *)&sin, sizeof(sin)) == 0);
        CHECK(listen(lfd, 4) == 0);
        socklen_t slen = sizeof(sin);
        CHECK(getsockname(lfd, (struct sockaddr *)&sin, &slen) == 0);
        int cfd = socket(AF_INET, SOCK_STREAM, 0);
        CHECK(cfd >= 0);
        CHECK(connect(cfd, (struct sockaddr *)&sin, sizeof(sin)) == 0);
        int sfd = accept(lfd, NULL, NULL);
        CHECK(sfd >= 0);
        CHECK(psionic_peer_is_loopback(sfd) == 1);
        close(sfd);
        close(cfd);
        close(lfd);
    }

    int abort_all = 0;
    char req_id[128];
    const char *b1 = "{\"abort_all\": true}";
    CHECK(psionic_parse_abort_json(b1, strlen(b1), &abort_all, req_id, sizeof(req_id)) == 0);
    CHECK(abort_all == 1 && req_id[0] == '\0');

    const char *b2 = "{\"request_id\": \"req-alpha-01\"}";
    CHECK(psionic_parse_abort_json(b2, strlen(b2), &abort_all, req_id, sizeof(req_id)) == 0);
    CHECK(abort_all == 0 && strcmp(req_id, "req-alpha-01") == 0);

    const char *b_empty = "{}";
    CHECK(psionic_parse_abort_json(b_empty, strlen(b_empty), &abort_all, req_id, sizeof(req_id)) == 0);
    CHECK(abort_all == 1);

    const char *b_bad1 = "not-json";
    const char *b_bad2 = "{\"abort_all\": 123}";
    const char *b_bad3 = "{\"abort_all\": true";
    CHECK(psionic_parse_abort_json(b_bad1, strlen(b_bad1), &abort_all, req_id, sizeof(req_id)) != 0);
    CHECK(psionic_parse_abort_json(b_bad2, strlen(b_bad2), &abort_all, req_id, sizeof(req_id)) != 0);
    CHECK(psionic_parse_abort_json(b_bad3, strlen(b_bad3), &abort_all, req_id, sizeof(req_id)) != 0);

    PsionicAbortRegistry reg;
    psionic_abort_reg_init(&reg);
    pthread_mutex_t sim_gpu_mu = PTHREAD_MUTEX_INITIALIZER;

    SimWorkerCtx wa = { &reg, &sim_gpu_mu, "req-alpha", 1, 0, 0 };
    SimWorkerCtx wb = { &reg, &sim_gpu_mu, "req-beta",  0, 0, 0 };
    pthread_t ta, tb;
    CHECK(pthread_create(&ta, NULL, sim_worker_thread, &wa) == 0);
    CHECK(pthread_create(&tb, NULL, sim_worker_thread, &wb) == 0);
    while (!wa.entered || !wb.entered) syb06_sleep_ms(2);
    CHECK(psionic_abort_reg_in_flight(&reg) == 2);

    /* Targeted abort of req-alpha MUST NOT block on sim_gpu_mu and MUST NOT abort req-beta! */
    double t0 = syb06_mono_ms();
    int hit_a = psionic_abort_reg_trigger(&reg, 0, "req-alpha");
    double trig_ms = syb06_mono_ms() - t0;
    CHECK(hit_a == 1);
    CHECK(trig_ms < 25.0);
    CHECK(psionic_abort_reg_draining(&reg) == 0);
    pthread_join(ta, NULL);
    CHECK(wa.aborted == 1);
    CHECK(wb.aborted == 0);
    CHECK(psionic_abort_reg_in_flight(&reg) == 1);

    /* Global abort_all marks draining=1 and aborts remaining worker. */
    int hit_all = psionic_abort_reg_trigger(&reg, 1, NULL);
    CHECK(hit_all >= 1);
    CHECK(psionic_abort_reg_draining(&reg) == 1);
    pthread_join(tb, NULL);
    CHECK(wb.aborted == 1);
    CHECK(psionic_abort_reg_in_flight(&reg) == 0);

    /* Fresh request clears draining back to 0. */
    uint64_t g_ep = 0;
    int g_tok = psionic_abort_reg_enter(&reg, "req-fresh", NULL, &g_ep);
    CHECK(psionic_abort_reg_draining(&reg) == 0);
    psionic_abort_reg_leave(&reg, g_tok);
    pthread_mutex_destroy(&sim_gpu_mu);

    fprintf(stderr, "  [3/4] PsionicAbortRegistry & loopback/JSON guards ok (trigger=%.3f ms)\n", trig_ms);
    return 0;
}

/* ---- 4. Live Loopback HTTP Server Test (Mid-32K-Prefill sv->mu Contention) ---- */
typedef struct {
    ServerState *sv;
    int          lfd;
} LiveHttpHarness;

static void *live_http_accept_loop(void *arg) {
    LiveHttpHarness *h = (LiveHttpHarness *)arg;
    q4_server_run_loop(h->sv, h->lfd);
    return NULL;
}

typedef struct {
    ServerState *sv;
    volatile int locked_and_running;
    volatile int aborted_prefill;
    volatile int finished;
} Sim32kPrefillArg;

static void *sim_32k_prefill_holder(void *arg) {
    Sim32kPrefillArg *p = (Sim32kPrefillArg *)arg;
    uint64_t ep = 0;
    int slot_tok = psionic_abort_reg_enter(&p->sv->abort_reg, "req-32k-prefill", NULL, &ep);
    q4_mutex_lock(&p->sv->mu);
    q4_atomic_store_int(&p->sv->engine_busy, 1);
    q4_atomic_store_int(&p->sv->sv_mu_held, 1);
    p->locked_and_running = 1;

    /* Simulate 32K prefill in 64-token Metal chunks holding sv->mu until aborted. */
    for (int pos = 0; pos < 32768; pos += 64) {
        if (psionic_abort_tls_should_abort() || psionic_abort_reg_should_abort(&p->sv->abort_reg, slot_tok, ep)) {
            p->aborted_prefill = 1;
            break;
        }
        syb06_sleep_ms(5);
    }

    q4_atomic_store_int(&p->sv->sv_mu_held, 0);
    q4_atomic_store_int(&p->sv->engine_busy, 0);
    q4_mutex_unlock(&p->sv->mu);
    psionic_abort_reg_leave(&p->sv->abort_reg, slot_tok);
    p->finished = 1;
    return NULL;
}

static int http_loopback_exchange(int port, const char *raw_req, char *resp_buf, size_t resp_cap, int *out_status) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &sin.sin_addr);
    if (connect(fd, (struct sockaddr *)&sin, sizeof(sin)) != 0) {
        close(fd);
        return -1;
    }
    size_t req_len = strlen(raw_req);
    if (write(fd, raw_req, req_len) != (ssize_t)req_len) {
        close(fd);
        return -1;
    }
    size_t used = 0;
    while (used + 1 < resp_cap) {
        ssize_t r = read(fd, resp_buf + used, resp_cap - 1 - used);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        used += (size_t)r;
    }
    resp_buf[used] = '\0';
    close(fd);
    if (out_status) {
        *out_status = 0;
        const char *sp = strchr(resp_buf, ' ');
        if (sp) *out_status = atoi(sp + 1);
    }
    return 0;
}

static int test_live_http_abort_and_server_info(void) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    CHECK(dev != nil);
    id<MTLBuffer> hold_gpu = [dev newBufferWithLength:(16u * 1024u * 1024u)
                                              options:MTLResourceStorageModeShared];
    CHECK(hold_gpu != nil);
    memset([hold_gpu contents], 0xAB, 16u * 1024u * 1024u);

    (void)on_sigint;
    (void)q4_server_init_state;

    int port = 0;
    int lfd = q4_server_bind_listen("127.0.0.1", 0, &port);
    CHECK(lfd >= 0 && port > 0);

    static ServerState sv;
    memset(&sv, 0, sizeof(sv));
    q4_mutex_init(&sv.mu);
    q4_mutex_init(&sv.capture_mu);
    q4_mutex_init(&sv.vis_cache_mu);
    q4_mutex_init(&sv.corpus_mu);
    psionic_abort_reg_init(&sv.abort_reg);
    sv.backend_name = "psionic-metal";
    sv.model_id = "psionic-qwen4-test";
    sv.max_ctx = 32768;
    sv.max_slots = 1;
    q4_atomic_store_i64(&sv.allocated_mb, 256);
    char sec_err[256] = {0};
    CHECK(q4_server_configure_security(&sv, "127.0.0.1", NULL, NULL, 0, 300, 0, NULL, sec_err, sizeof(sec_err)) == 0);

    LiveHttpHarness harness = { &sv, lfd };
    pthread_t accept_th;
    CHECK(pthread_create(&accept_th, NULL, live_http_accept_loop, &harness) == 0);

    Sim32kPrefillArg pf = { &sv, 0, 0, 0 };
    pthread_t pf_th;
    CHECK(pthread_create(&pf_th, NULL, sim_32k_prefill_holder, &pf) == 0);
    while (!pf.locked_and_running) syb06_sleep_ms(2);

    /* A) GET /server_info MUST NOT block on sv.mu while 32K prefill holds sv.mu! */
    char req[512], resp[16384];
    int status = 0;
    snprintf(req, sizeof(req),
             "GET /server_info HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\n\r\n", port);
    double t_info0 = syb06_mono_ms();
    CHECK(http_loopback_exchange(port, req, resp, sizeof(resp), &status) == 0);
    double info_ms = syb06_mono_ms() - t_info0;
    CHECK(status == 200);
    CHECK(info_ms < 250.0);
    CHECK(strstr(resp, "\"in_flight_requests\":1") != NULL);
    CHECK(strstr(resp, "\"draining\":false") != NULL);
    CHECK(strstr(resp, "\"gpu_resident_bytes\":") != NULL);
    CHECK(strstr(resp, "\"host_anon_bytes\":") != NULL);
    CHECK(strstr(resp, "\"peak_footprint_bytes\":") != NULL);
    CHECK(strstr(resp, "\"kernel_cache_hit\":") != NULL);
    CHECK(strstr(resp, "\"compile_ms\":") != NULL);

    /* B) Unmatched request_id leaves 32K prefill running. */
    const char *miss_body = "{\"request_id\":\"non-existent\"}";
    snprintf(req, sizeof(req),
             "POST /v1/abort HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
             "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
             port, strlen(miss_body), miss_body);
    CHECK(http_loopback_exchange(port, req, resp, sizeof(resp), &status) == 0);
    CHECK(status == 200);
    CHECK(strstr(resp, "\"aborted\":0") != NULL);
    CHECK(pf.aborted_prefill == 0);

    /* C) POST /v1/abort {"abort_all":true} returns immediately without blocking on sv.mu and drains prefill! */
    const char *all_body = "{\"abort_all\":true}";
    snprintf(req, sizeof(req),
             "POST /v1/abort HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
             "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
             port, strlen(all_body), all_body);
    double t_ab0 = syb06_mono_ms();
    CHECK(http_loopback_exchange(port, req, resp, sizeof(resp), &status) == 0);
    double abort_http_ms = syb06_mono_ms() - t_ab0;
    CHECK(status == 200);
    CHECK(abort_http_ms < 250.0);
    CHECK(strstr(resp, "\"ok\":true") != NULL);
    CHECK(strstr(resp, "\"aborted\":1") != NULL);
    CHECK(strstr(resp, "\"draining\":true") != NULL);

    /* Poll GET /health until in_flight_requests == 0 (< 250ms). */
    int drained_ok = 0;
    for (int poll = 0; poll < 50; poll++) {
        snprintf(req, sizeof(req),
                 "GET /health HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\n\r\n", port);
        CHECK(http_loopback_exchange(port, req, resp, sizeof(resp), &status) == 0);
        CHECK(status == 200);
        if (strstr(resp, "\"in_flight_requests\":0") != NULL) {
            drained_ok = 1;
            break;
        }
        syb06_sleep_ms(5);
    }
    double total_drain_ms = syb06_mono_ms() - t_ab0;
    CHECK(drained_ok == 1);
    CHECK(strstr(resp, "\"draining\":true") != NULL);
    CHECK(strstr(resp, "\"gpu_resident_bytes\":") != NULL);
    CHECK(strstr(resp, "\"host_anon_bytes\":") != NULL);
    CHECK(strstr(resp, "\"peak_footprint_bytes\":") != NULL);

    pthread_join(pf_th, NULL);
    CHECK(pf.aborted_prefill == 1 && pf.finished == 1);

    q4_atomic_store_int(&sv.stop_flag, 1);
    pthread_join(accept_th, NULL);
    q4_sock_close(lfd);
    q4_server_destroy_state(&sv);
    hold_gpu = nil;

    fprintf(stderr, "  [4/4] Live loopback HTTP /server_info (%.2f ms) + POST /v1/abort (%.2f ms, drain %.2f ms) ok\n",
            info_ms, abort_http_ms, total_drain_ms);
    return 0;
}

int main(int argc, char **argv) {
    const char *work_dir = (argc > 1 && argv[1][0]) ? argv[1] : "/tmp";
    fprintf(stderr, "=== Running SYB-06 / SYB-07 test_abort_uma_syb06 ===\n");
    if (test_macos_uma_residency(work_dir) != 0) return 1;
    if (test_linux_residency_parsers(work_dir) != 0) return 1;
    if (test_abort_registry_and_guards() != 0) return 1;
    if (test_live_http_abort_and_server_info() != 0) return 1;
    fprintf(stderr, "ALL test_abort_uma_syb06 CHECKS PASSED!\n");
    return 0;
}
