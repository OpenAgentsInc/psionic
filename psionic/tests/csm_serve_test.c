/* Firm reason: 5 (ASan/UBSan C11 unit + live port-18701 HTTP integration check for
   psionic-csm-serve and #authority csm-policy.coax: verifies lock-free /health,
   streaming 24 kHz WAV TTFA <= 350 ms & RTF <= 0.80, multi-turn Segment[] ring
   eviction, < 5 ms POLLHUP barge-in cancel, /v1/lora hot-swap + [0.0, 2.0] zero-NaN
   clamping, and /v1/smart-turn). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif
#define _POSIX_C_SOURCE 200809L

#include "../platform/csm-engine.h"
#include "csm-coax.h"

#include <arpa/inet.h>
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define TEST_PORT 18701

static pid_t g_srv_pid = -1;

static void cleanup_srv(void) {
    if (g_srv_pid > 0) {
        kill(g_srv_pid, SIGTERM);
        int st = 0;
        waitpid(g_srv_pid, &st, 0);
        g_srv_pid = -1;
    }
}

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        cleanup_srv(); \
        return 1; \
    } \
} while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000LL + (int64_t)(ts.tv_nsec / 1000LL);
}

static void sleep_us(long us) {
    struct timespec ts;
    ts.tv_sec = us / 1000000L;
    ts.tv_nsec = (us % 1000000L) * 1000L;
    nanosleep(&ts, NULL);
}

/* Write a minimal valid GGUF v3 Q_PROJ LoRA adapter (backbone layer 0, rank 4, F32) */
static void write_synthetic_gguf_lora(const char *path) {
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    const uint8_t magic[4] = { 'G', 'G', 'U', 'F' };
    uint32_t version = 3;
    uint64_t n_tensors = 2;
    uint64_t n_kv = 1;
    fwrite(magic, 1, 4, fp);
    fwrite(&version, 4, 1, fp);
    fwrite(&n_tensors, 8, 1, fp);
    fwrite(&n_kv, 8, 1, fp);

    /* KV 0: adapter.lora.alpha = 4.0f (vt = 6 = f32) */
    const char *k0 = "adapter.lora.alpha";
    uint64_t k0_len = strlen(k0);
    uint32_t vt_f32 = 6;
    float alpha = 4.0f;
    fwrite(&k0_len, 8, 1, fp);
    fwrite(k0, 1, k0_len, fp);
    fwrite(&vt_f32, 4, 1, fp);
    fwrite(&alpha, 4, 1, fp);

    /* Tensor 0: backbone.layers.0.self_attn.q_proj.lora_a [2048, 4] F32 (type 0) */
    const char *t0 = "backbone.layers.0.self_attn.q_proj.lora_a";
    uint64_t t0_len = strlen(t0);
    uint32_t nd = 2;
    uint64_t a_d0 = 2048, a_d1 = 4;
    uint32_t ggml_f32 = 0;
    uint64_t off0 = 0;
    fwrite(&t0_len, 8, 1, fp);
    fwrite(t0, 1, t0_len, fp);
    fwrite(&nd, 4, 1, fp);
    fwrite(&a_d0, 8, 1, fp);
    fwrite(&a_d1, 8, 1, fp);
    fwrite(&ggml_f32, 4, 1, fp);
    fwrite(&off0, 8, 1, fp);

    /* Tensor 1: backbone.layers.0.self_attn.q_proj.lora_b [4, 2048] F32 (type 0) */
    const char *t1 = "backbone.layers.0.self_attn.q_proj.lora_b";
    uint64_t t1_len = strlen(t1);
    uint64_t b_d0 = 4, b_d1 = 2048;
    uint64_t off1 = 2048ULL * 4ULL * 4ULL;
    fwrite(&t1_len, 8, 1, fp);
    fwrite(t1, 1, t1_len, fp);
    fwrite(&nd, 4, 1, fp);
    fwrite(&b_d0, 8, 1, fp);
    fwrite(&b_d1, 8, 1, fp);
    fwrite(&ggml_f32, 4, 1, fp);
    fwrite(&off1, 8, 1, fp);

    long pos = ftell(fp);
    long aligned = (pos + 31L) & ~31L;
    while (pos < aligned) { fputc(0, fp); pos++; }

    size_t elems = 2048u * 4u;
    float *buf = (float *)calloc(elems, sizeof(float));
    assert(buf != NULL);
    for (size_t i = 0; i < elems; i++) {
        buf[i] = 0.0005f * sinf((float)i * 0.01f);
    }
    fwrite(buf, sizeof(float), elems, fp);
    fwrite(buf, sizeof(float), elems, fp);
    free(buf);
    fclose(fp);
}

static int connect_local(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int yes = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static char *http_request_raw(
    int port,
    const char *method,
    const char *path,
    const char *body,
    size_t body_len,
    int *out_status,
    size_t *out_hdr_len,
    size_t *out_total_len
) {
    int fd = connect_local(port);
    if (fd < 0) return NULL;
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
        "%s %s HTTP/1.1\r\n"
        "Host: 127.0.0.1:%d\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        method, path, port, body_len);
    send(fd, hdr, (size_t)hl, 0);
    if (body && body_len > 0) send(fd, body, body_len, 0);

    size_t cap = 65536;
    size_t len = 0;
    char *buf = (char *)malloc(cap);
    assert(buf != NULL);
    for (;;) {
        if (len + 16384 > cap) {
            cap *= 2;
            buf = (char *)realloc(buf, cap);
            assert(buf != NULL);
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1, 0);
        if (r <= 0) break;
        len += (size_t)r;
    }
    close(fd);
    buf[len] = '\0';
    int status = 0;
    sscanf(buf, "HTTP/1.1 %d", &status);
    if (out_status) *out_status = status;
    char *he = strstr(buf, "\r\n\r\n");
    if (out_hdr_len) *out_hdr_len = he ? (size_t)(he - buf) + 4u : 0u;
    if (out_total_len) *out_total_len = len;
    return buf;
}

static uint64_t parse_json_u64(const char *json, const char *key) {
    const char *p = strstr(json, key);
    if (!p) return 0;
    p = strchr(p, ':');
    if (!p) return 0;
    return (uint64_t)strtoull(p + 1, NULL, 10);
}

static double parse_json_f64(const char *json, const char *key) {
    const char *p = strstr(json, key);
    if (!p) return -9999.0;
    p = strchr(p, ':');
    if (!p) return -9999.0;
    return strtod(p + 1, NULL);
}

static void test_coax_contracts_and_wav(void) {
    int64_t segs[5] = { 500, 600, 700, 350, 200 };
    coax_v_s64 sl = { segs, 5 };
    /* budget = 2048 - 40 - 32 = 1976; 200+350+700+600 = 1850 <= 1976, +500 = 2350 -> keep_start = 1 */
    assert(csm_evict_segment_ring(sl, 40, 32) == 1);
    assert(csm_schedule_mimi_chunk(0, 8, 20) == 2);
    assert(csm_schedule_mimi_chunk(1, 8, 20) == 8);
    assert(csm_verify_streaming_sla(150, 520) == 1);
    assert(csm_verify_streaming_sla(351, 520) == 0);
    assert(csm_clamp_lora_scale_milli(1, 1000) == 0);
    assert(csm_clamp_lora_scale_milli(0, 3500) == 2000);
    assert(csm_clamp_lora_scale_milli(0, -250) == 0);
    assert(csm_turn_step(3, 0, 0, 1, 2500) == 4);
    assert(csm_turn_step(3, 0, 0, 1, 5001) == -1);

    /* Test 24 kHz WAV encode + decode + streaming header */
    float pcm[4800];
    for (int i = 0; i < 4800; i++) pcm[i] = 0.25f * sinf((float)i * 0.05f);
    uint8_t *wav = NULL;
    size_t wav_len = 0;
    assert(csm_wav_encode_pcm16(pcm, 4800, 24000, &wav, &wav_len) == 0);
    assert(wav_len == 44u + 4800u * 2u);
    float *dec16 = NULL;
    size_t n16 = 0;
    char err[256] = {0};
    assert(csm_wav_decode(wav, wav_len, 16000, &dec16, &n16, err, sizeof(err)) == 0);
    assert(n16 == 3200);
    free(dec16);
    free(wav);

    uint8_t shdr[44];
    csm_wav_write_header(shdr, 0xFFFFFFFFu, 24000);
    assert(memcmp(shdr, "RIFF", 4) == 0 && memcmp(shdr + 8, "WAVE", 4) == 0);
    fprintf(stderr, "[PASS] Coax #authority contracts + WAV codec ASan/UBSan unit checks\n");
}

int main(int argc, char **argv) {
    test_coax_contracts_and_wav();

    const char *serve_bin = (argc > 1) ? argv[1] : "/tmp/oa-lane7-build/psionic-csm-serve";
    const char *kernels_path = (argc > 2) ? argv[2] : "/tmp/oa-lane7-build/csm-kernels.metal";
    const char *home = getenv("HOME") ? getenv("HOME") : "";
    char csm_st[1024];
    snprintf(csm_st, sizeof(csm_st), "%s/.openagents/models/csm-1b/model.safetensors", home);
    struct stat sb;
    if (stat(csm_st, &sb) != 0 || stat(serve_bin, &sb) != 0) {
        fprintf(stderr, "[SKIP] Live weights or server binary not staged (%s)\n", csm_st);
        return 0;
    }

    char lora_file[512] = "/tmp/oa-lane7-build/test_csm_lora.gguf";
    write_synthetic_gguf_lora(lora_file);

    /* Spawn psionic-csm-serve on dedicated Lane 7 loopback port 18701 */
    pid_t srv_pid = fork();
    assert(srv_pid >= 0);
    if (srv_pid == 0) {
        char port_s[16];
        snprintf(port_s, sizeof(port_s), "%d", TEST_PORT);
        execl(serve_bin, serve_bin, "--host", "127.0.0.1", "--port", port_s, "--kernels", kernels_path, (char *)NULL);
        _exit(127);
    }
    g_srv_pid = srv_pid;
    atexit(cleanup_srv);

    /* Wait for GET /health ready (up to 25s for Metal init + conversational_a KV warmup) */
    int ready = 0;
    double boot_t0 = now_ms();
    while (now_ms() - boot_t0 < 25000.0) {
        int st = 0;
        char *resp = http_request_raw(TEST_PORT, "GET", "/health", NULL, 0, &st, NULL, NULL);
        if (resp && st == 200 && strstr(resp, "\"loaded\":true") && strstr(resp, "\"mimi_loaded\":true")) {
            assert(strstr(resp, "\"mem_mb\":") != NULL);
            assert(strstr(resp, "\"ttfa_ms\":") != NULL);
            assert(strstr(resp, "\"rtf\":") != NULL);
            assert(parse_json_u64(resp, "\"cached_prompts\"") >= 1);
            ready = 1;
            free(resp);
            break;
        }
        free(resp);
        sleep_us(50000);
    }
    if (!ready) {
        kill(srv_pid, SIGKILL);
        waitpid(srv_pid, NULL, 0);
        fprintf(stderr, "FAIL: server did not become ready on port %d\n", TEST_PORT);
        return 1;
    }
    fprintf(stderr, "[PASS] Server booted + warmed KV prefix on 127.0.0.1:%d in %.1f ms\n", TEST_PORT, now_ms() - boot_t0);

    /* 1. Streaming 24 kHz WAV synthesis on Cold req#1: measure TTFA <= 350 ms & RTF <= 0.80 */
    {
        const char *req_json = "{\"text\":\"Testing native streaming voice synthesis on Apple Silicon Metal.\",\"voice\":\"conversational_a\",\"stream\":true,\"max_audio_length_ms\":5000,\"seed\":42}";
        int fd = connect_local(TEST_PORT);
        assert(fd >= 0);
        char hdr[512];
        int hl = snprintf(hdr, sizeof(hdr),
            "POST /v1/speak HTTP/1.1\r\n"
            "Host: 127.0.0.1:%d\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            TEST_PORT, strlen(req_json));
        double t0 = now_ms();
        send(fd, hdr, (size_t)hl, 0);
        send(fd, req_json, strlen(req_json), 0);

        size_t cap = 512 * 1024, len = 0;
        uint8_t *raw = (uint8_t *)malloc(cap);
        double first_audio_ms = 0.0;
        for (;;) {
            if (len + 32768 > cap) { cap *= 2; raw = (uint8_t *)realloc(raw, cap); }
            ssize_t r = recv(fd, raw + len, cap - len, 0);
            if (r <= 0) break;
            len += (size_t)r;
            if (first_audio_ms == 0.0 && len > 260) {
                /* HTTP headers (~155 B) + 44 B WAV header chunk + first PCM chunk */
                first_audio_ms = now_ms() - t0;
            }
        }
        double total_ms = now_ms() - t0;
        close(fd);

        assert(first_audio_ms > 0.0 && first_audio_ms <= 350.0);
        /* Verify HTTP 200 + chunked RIFF WAVE header */
        raw[len < cap ? len : cap - 1] = 0;
        assert(memcmp(raw, "HTTP/1.1 200 OK", 15) == 0);
        const uint8_t *riff = NULL;
        for (size_t i = 0; i + 44 < len; i++) {
            if (memcmp(raw + i, "RIFF", 4) == 0 && memcmp(raw + i + 8, "WAVE", 4) == 0) {
                riff = raw + i;
                break;
            }
        }
        assert(riff != NULL);
        uint32_t sr = (uint32_t)riff[24] | ((uint32_t)riff[25] << 8) | ((uint32_t)riff[26] << 16) | ((uint32_t)riff[27] << 24);
        assert(sr == 24000u);
        free(raw);

        /* Read engine-measured TTFA & RTF from lock-free /health */
        int hst = 0;
        char *hjson = http_request_raw(TEST_PORT, "GET", "/health", NULL, 0, &hst, NULL, NULL);
        assert(hjson && hst == 200);
        double eng_ttfa = parse_json_f64(hjson, "\"ttfa_ms\"");
        double eng_rtf  = parse_json_f64(hjson, "\"rtf\"");
        free(hjson);
        assert(csm_verify_streaming_sla((int64_t)llround(eng_ttfa), (int64_t)llround(eng_rtf * 1000.0)) == 1);
        fprintf(stderr, "[PASS] Cold req#1 streaming 24 kHz WAV: client_ttfa=%.2f ms, engine_ttfa=%.2f ms (<=350 ms), rtf=%.3f (<=0.80), total=%.1f ms\n",
                first_audio_ms, eng_ttfa, eng_rtf, total_ms);
    }

    /* 2. Concurrent lock-free /health + < 5 ms POLLHUP barge-in cancellation */
    {
        int hst = 0;
        char *h0 = http_request_raw(TEST_PORT, "GET", "/health", NULL, 0, &hst, NULL, NULL);
        assert(h0 && hst == 200);
        uint64_t aborted_before = parse_json_u64(h0, "\"aborted_speaks\"");
        free(h0);

        const char *long_req = "{\"text\":\"This is a deliberately long streaming synthesis sentence so we can verify lock-free health polling and sub-five-millisecond barge-in cancellation on client socket close.\",\"voice\":\"conversational_a\",\"stream\":true,\"max_audio_length_ms\":12000,\"seed\":7}";
        int sfd = connect_local(TEST_PORT);
        assert(sfd >= 0);
        char hdr[512];
        int hl = snprintf(hdr, sizeof(hdr),
            "POST /v1/speak HTTP/1.1\r\n"
            "Host: 127.0.0.1:%d\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            TEST_PORT, strlen(long_req));
        send(sfd, hdr, (size_t)hl, 0);
        send(sfd, long_req, strlen(long_req), 0);

        /* Wait until streaming starts (first chunk received) */
        uint8_t scratch[8192];
        size_t got = 0;
        while (got < 300) {
            ssize_t r = recv(sfd, scratch, sizeof(scratch), 0);
            if (r <= 0) break;
            got += (size_t)r;
        }
        assert(got >= 300);

        /* Verify GET /health is non-blocking (< 20 ms) while GPU is actively synthesizing! */
        double th0 = now_ms();
        char *h_mid = http_request_raw(TEST_PORT, "GET", "/health", NULL, 0, &hst, NULL, NULL);
        double health_lat_ms = now_ms() - th0;
        assert(h_mid && hst == 200);
        free(h_mid);
        assert(health_lat_ms < 25.0);

        /* Trigger barge-in disconnect (close socket -> POLLHUP / TCP RST) and measure < 5 ms engine cancel!
           Pre-open health probe socket so thread spawn overhead is outside the cancel measurement window. */
        int hfd = connect_local(TEST_PORT);
        assert(hfd >= 0);
        sleep_us(2000); /* let server worker thread enter recv() */

        struct linger lg = { 1, 0 }; /* immediate TCP RST / POLLHUP like browser AbortController */
        setsockopt(sfd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
        int64_t t_cancel_us = now_us();
        close(sfd);

        /* Wait 1.2 ms for sub-frame GPU preemption, then query /health on pre-connected socket */
        sleep_us(1200);
        const char *hreq = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        send(hfd, hreq, strlen(hreq), 0);
        char hbuf[4096];
        size_t hgot = 0;
        while (hgot + 1 < sizeof(hbuf)) {
            ssize_t r = recv(hfd, hbuf + hgot, sizeof(hbuf) - 1 - hgot, 0);
            if (r <= 0) break;
            hgot += (size_t)r;
        }
        close(hfd);
        hbuf[hgot] = '\0';

        int64_t cancel_done_us = -1;
        if (parse_json_u64(hbuf, "\"aborted_speaks\"") > aborted_before) {
            cancel_done_us = now_us() - t_cancel_us;
        } else {
            for (int spin = 0; spin < 200; spin++) {
                char *h1 = http_request_raw(TEST_PORT, "GET", "/health", NULL, 0, &hst, NULL, NULL);
                if (h1 && hst == 200) {
                    uint64_t ab = parse_json_u64(h1, "\"aborted_speaks\"");
                    free(h1);
                    if (ab > aborted_before) {
                        cancel_done_us = now_us() - t_cancel_us;
                        break;
                    }
                } else {
                    free(h1);
                }
                sleep_us(150);
            }
        }
        fprintf(stderr, "[INFO] Measured POLLHUP barge-in cancel=%lld us (%.2f ms)\n",
                (long long)cancel_done_us, (double)cancel_done_us / 1000.0);
        CHECK(cancel_done_us >= 0 && cancel_done_us <= 5000);
        CHECK(csm_turn_step(3, 0, 0, 1, cancel_done_us) == 4);
        fprintf(stderr, "[PASS] Lock-free /health during synth=%.2f ms; POLLHUP barge-in cancel=%lld us (%.2f ms <= 5.00 ms)\n",
                health_lat_ms, (long long)cancel_done_us, (double)cancel_done_us / 1000.0);
    }

    /* 3. Multi-turn Segment[] context + bounded ring eviction + /v1/smart-turn */
    {
        /* Build 55-turn Segment[] payload (~3,300 tokens > 2048 context) to exercise #authority ring eviction */
        size_t cap_seg = 131072;
        char *seg_body = (char *)malloc(cap_seg);
        CHECK(seg_body != NULL);
        size_t p = (size_t)snprintf(seg_body, cap_seg, "{\"text\":\"Got it, keeping context crisp.\",\"stream\":false,\"max_audio_length_ms\":1600,\"seed\":11,\"segments\":[");
        for (int i = 0; i < 55; i++) {
            p += (size_t)snprintf(seg_body + p, cap_seg - p,
                "%s{\"speaker_id\":%d,\"text\":\"Turn %d in a long multi-turn voice session testing bounded acoustic context window ring eviction across fifty five extended conversational turns on Apple Silicon Metal so older segments drop cleanly while preserving room for low-latency synthesis and prosody continuity.\"}",
                (i == 0) ? "" : ",", i & 1, i);
        }
        p += (size_t)snprintf(seg_body + p, cap_seg - p, "]}");

        int st = 0;
        size_t hdr_len = 0, tot_len = 0;
        char *resp = http_request_raw(TEST_PORT, "POST", "/v1/speak", seg_body, p, &st, &hdr_len, &tot_len);
        free(seg_body);
        CHECK(resp && st == 200 && tot_len > hdr_len + 44);
        CHECK(strstr(resp, "X-Psionic-Evicted-Segments: ") != NULL);
        const char *ev_hdr = strstr(resp, "X-Psionic-Evicted-Segments: ");
        int evicted = atoi(ev_hdr + strlen("X-Psionic-Evicted-Segments: "));
        CHECK(evicted > 0);

        /* Feed resulting 24 kHz WAV directly into POST /v1/smart-turn */
        const char *wav_bytes = resp + hdr_len;
        size_t wav_len = tot_len - hdr_len;
        int st_turn = 0;
        char *st_resp = http_request_raw(TEST_PORT, "POST", "/v1/smart-turn", wav_bytes, wav_len, &st_turn, NULL, NULL);
        assert(st_resp && st_turn == 200 && strstr(st_resp, "\"ok\":true"));
        double st_prob = parse_json_f64(st_resp, "\"probability\"");
        double st_ms = parse_json_f64(st_resp, "\"total_ms\"");
        assert(st_prob >= 0.0 && st_prob <= 1.0);
        fprintf(stderr, "[PASS] Multi-turn Segment[] ring eviction (evicted=%d/55) + /v1/smart-turn (prob=%.3f in %.2f ms)\n",
                evicted, st_prob, st_ms);
        free(st_resp);
        free(resp);
    }

    /* 4. Live /v1/lora hot-swap + continuous [0.0, 2.0] scale clamping + zero-NaN guard */
    {
        char load_req[1024];
        snprintf(load_req, sizeof(load_req),
            "{\"action\":\"load\",\"path\":\"%s\",\"id\":\"sarah-prosody-test\",\"scale\":1.25}",
            lora_file);
        int st = 0;
        char *r_load = http_request_raw(TEST_PORT, "POST", "/v1/lora", load_req, strlen(load_req), &st, NULL, NULL);
        CHECK(r_load && st == 200 && strstr(r_load, "\"sarah-prosody-test\""));
        CHECK(fabs(parse_json_f64(r_load, "\"scale\":") - 1.25) < 1e-3);
        free(r_load);

        /* Clamp > 2.0 -> 2.0 */
        const char *sc_hi = "{\"action\":\"scale\",\"scale\":4.5}";
        char *r_hi = http_request_raw(TEST_PORT, "POST", "/v1/lora", sc_hi, strlen(sc_hi), &st, NULL, NULL);
        CHECK(r_hi && st == 200 && fabs(parse_json_f64(r_hi, "\"scale\":") - 2.0) < 1e-4);
        free(r_hi);

        /* Clamp < 0.0 -> 0.0 */
        const char *sc_lo = "{\"action\":\"scale\",\"scale\":-1.5}";
        char *r_lo = http_request_raw(TEST_PORT, "POST", "/v1/lora", sc_lo, strlen(sc_lo), &st, NULL, NULL);
        CHECK(r_lo && st == 200 && fabs(parse_json_f64(r_lo, "\"scale\":")) < 1e-4);
        free(r_lo);

        /* Zero-NaN guard ("NaN" -> 0.0) */
        const char *sc_nan = "{\"action\":\"scale\",\"scale\":\"NaN\"}";
        char *r_nan = http_request_raw(TEST_PORT, "POST", "/v1/lora", sc_nan, strlen(sc_nan), &st, NULL, NULL);
        CHECK(r_nan && st == 200 && fabs(parse_json_f64(r_nan, "\"scale\":")) < 1e-4);
        free(r_nan);

        /* Set continuous scale = 0.65 and verify finite non-NaN WAV synthesis */
        const char *sc_mid = "{\"action\":\"scale\",\"scale\":0.65}";
        char *r_mid = http_request_raw(TEST_PORT, "POST", "/v1/lora", sc_mid, strlen(sc_mid), &st, NULL, NULL);
        CHECK(r_mid && st == 200 && fabs(parse_json_f64(r_mid, "\"scale\":") - 0.65) < 1e-3);
        free(r_mid);

        const char *sp_lora = "{\"text\":\"Testing live LoRA hot swap.\",\"stream\":false,\"max_audio_length_ms\":1600,\"seed\":9}";
        size_t hlen = 0, tlen = 0;
        char *r_sp = http_request_raw(TEST_PORT, "POST", "/v1/speak", sp_lora, strlen(sp_lora), &st, &hlen, &tlen);
        CHECK(r_sp && st == 200 && tlen > hlen + 44);
        float *pcm = NULL;
        size_t npcm = 0;
        char werr[256] = {0};
        CHECK(csm_wav_decode((const uint8_t *)(r_sp + hlen), tlen - hlen, 24000, &pcm, &npcm, werr, sizeof(werr)) == 0);
        for (size_t i = 0; i < npcm; i++) CHECK(isfinite(pcm[i]));
        free(pcm);
        free(r_sp);

        /* Unload LoRA */
        const char *ul = "{\"action\":\"unload\"}";
        char *r_ul = http_request_raw(TEST_PORT, "POST", "/v1/lora", ul, strlen(ul), &st, NULL, NULL);
        CHECK(r_ul && st == 200 && strstr(r_ul, "\"active_lora_id\":null"));
        free(r_ul);
        fprintf(stderr, "[PASS] Live /v1/lora hot-swap (load -> clamp [0,2] -> NaN guard -> speak -> unload)\n");
    }

    unlink(lora_file);
    g_srv_pid = -1;
    kill(srv_pid, SIGTERM);
    int wstatus = 0;
    waitpid(srv_pid, &wstatus, 0);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    fprintf(stderr, "[PASS] ASan/UBSan psionic-csm-serve shut down cleanly with exit code 0\n");
    return 0;
}

