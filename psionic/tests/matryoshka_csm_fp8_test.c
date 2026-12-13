/* Firm reason: 5 (C11 + ASan/UBSan verification suite for #authority Matryoshka FP8 embeddings, dual-queue /v1/embeddings server, and native FP8 CSM-1B weights/KV + concurrent /v1/ws/speak streaming). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif
#define _POSIX_C_SOURCE 200809L

#include "../platform/csm-engine.h"
#include "matryoshka-embed-coax.h"

#include <arpa/inet.h>
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static pid_t g_child_embed = 0;
static pid_t g_child_csm = 0;

static void cleanup_children(void) {
    if (g_child_embed > 0) { kill(g_child_embed, SIGTERM); waitpid(g_child_embed, NULL, 0); g_child_embed = 0; }
    if (g_child_csm > 0)   { kill(g_child_csm, SIGTERM);   waitpid(g_child_csm, NULL, 0);   g_child_csm = 0; }
}

static void on_sigabrt(int sig) {
    (void)sig;
    cleanup_children();
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static float f32_from_bf16(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t bf16_from_f32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static uint8_t fp8_e4m3_from_f32(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint8_t sign = (bits >> 31) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7eu);
    if (ax < 0.0009765625f) return sign;
    if (ax < 0.015625f) {
        int m = (int)lrintf(ax * 512.0f);
        if (m <= 0) return sign;
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)m);
    }
    uint32_t abits = bits & 0x7fffffffu;
    int e4 = (int)(abits >> 23) - 120;
    uint32_t mant23 = abits & 0x7fffffu;
    uint32_t m3 = mant23 >> 20;
    uint32_t rem = mant23 & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3++;
        if (m3 == 8u) { m3 = 0u; e4++; }
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) return (uint8_t)(sign | 0x7eu);
    return (uint8_t)(sign | ((uint8_t)e4 << 3) | (uint8_t)m3);
}

static float f32_from_fp8_e4m3(uint8_t c) {
    uint32_t sign = ((uint32_t)(c & 0x80u)) << 24;
    uint32_t exp = (c >> 3) & 0x0fu;
    uint32_t man = c & 0x07u;
    if (exp == 0u) {
        if (man == 0u) return 0.0f;
        float m = (float)man * 0.001953125f;
        return sign ? -m : m;
    }
    if (exp == 15u && man == 7u) return sign ? -448.0f : 448.0f;
    uint32_t u = sign | ((exp + 120u) << 23) | (man << 20);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static double vec_cosine(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

/* ---- Minimal Loopback HTTP & WebSocket Client Helpers ---- */
static int tcp_connect_local(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv = { 10, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int nodelay = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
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

static int wait_port_ready(int port, int max_wait_ms) {
    double deadline = now_ms() + (double)max_wait_ms;
    while (now_ms() < deadline) {
        int fd = tcp_connect_local(port);
        if (fd >= 0) {
            const char *req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            (void)send(fd, req, strlen(req), 0);
            char buf[512];
            ssize_t r = recv(fd, buf, sizeof(buf) - 1, 0);
            close(fd);
            if (r > 0) {
                buf[r] = '\0';
                if (strstr(buf, "200 OK") != NULL) return 0;
            }
        }
        struct timespec ts = { 0, 20 * 1000 * 1000 };
        nanosleep(&ts, NULL);
    }
    return -1;
}

static char *http_request(int port, const char *method, const char *path, const char *extra_hdr, const char *body, int *out_status) {
    int fd = tcp_connect_local(port);
    if (fd < 0) return NULL;
    size_t blen = body ? strlen(body) : 0;
    char hdr[1024];
    int hl = snprintf(hdr, sizeof(hdr),
        "%s %s HTTP/1.1\r\n"
        "Host: 127.0.0.1:%d\r\n"
        "Content-Type: application/json\r\n"
        "%s"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        method, path, port, extra_hdr ? extra_hdr : "", blen);
    if (send(fd, hdr, (size_t)hl, 0) != hl) { close(fd); return NULL; }
    if (blen > 0 && send(fd, body, blen, 0) != (ssize_t)blen) { close(fd); return NULL; }

    size_t cap = 65536, len = 0;
    char *resp = (char *)malloc(cap);
    while (1) {
        if (len + 4096 > cap) {
            cap *= 2;
            resp = (char *)realloc(resp, cap);
        }
        ssize_t r = recv(fd, resp + len, cap - len - 1, 0);
        if (r <= 0) break;
        len += (size_t)r;
    }
    close(fd);
    resp[len] = '\0';
    if (out_status) {
        int st = 0;
        sscanf(resp, "HTTP/%*s %d", &st);
        *out_status = st;
    }
    return resp;
}

/* ---- Test 1: Coax #authority Matryoshka Prefix Truncation & FP8 Parity ---- */
static void test_matryoshka_coax_authority(void) {
    assert(me_valid_dim(128, 1024) == 1);
    assert(me_valid_dim(256, 1024) == 1);
    assert(me_valid_dim(512, 1024) == 1);
    assert(me_valid_dim(1024, 1024) == 1);
    assert(me_valid_dim(1024, 512) == 0);
    assert(me_valid_dim(0, 1024) == 0);
    assert(me_valid_dim(384, 1024) == 0);
    assert(me_valid_dim(768, 1024) == 0);
    assert(me_valid_dim(2048, 2048) == 0);

    assert(me_classify_queue(0, 1, 256) == 1);    /* auto -> interactive_rag */
    assert(me_classify_queue(0, 32, 4096) == 2);  /* auto -> repo_index_batch */
    assert(me_classify_queue(2, 1, 64) == 2);     /* explicit repo_index_batch */
    assert(me_verify_queue_sla(1, 8500, 1000) == 0);
    assert(me_verify_queue_sla(1, 13000, 1000) != 0);
    assert(me_verify_queue_sla(2, 50000, 65000) == 0);
    assert(me_verify_queue_sla(2, 50000, 40000) != 0);

    /* Generate 24 structured multi-scale embeddings (1024-dim) where early Matryoshka prefixes carry dominant variance */
    const int N = 24;
    const int D = 1024;
    float *raw_bf16 = (float *)calloc((size_t)N * D, sizeof(float));
    float *raw_fp8  = (float *)calloc((size_t)N * D, sizeof(float));
    uint64_t seed = 0x123456789abcdef0ULL;
    for (int i = 0; i < N; i++) {
        int topic = i & 3;
        float strength = 0.35f + 0.12f * (float)(i >> 2);
        for (int g = 0; g < D / 128; g++) {
            float weight = (g == 0) ? 1.0f : (0.25f / (float)(g + 1));
            float amax = 0.0f;
            float grp[128];
            for (int k = 0; k < 128; k++) {
                float noise = (((float)(int32_t)((xorshift64(&seed) & 0xffffu) - 32768)) / 32768.0f) * 0.15f;
                float sig = strength * cosf((float)(k + g * 128) * 0.07f * (float)(topic + 1) + (float)i * 0.23f);
                float v = (sig + noise) * weight;
                grp[k] = f32_from_bf16(bf16_from_f32(v));
                raw_bf16[i * D + g * 128 + k] = grp[k];
                if (fabsf(grp[k]) > amax) amax = fabsf(grp[k]);
            }
            float sc = amax / 448.0f;
            float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            for (int k = 0; k < 128; k++) {
                raw_fp8[i * D + g * 128 + k] = f32_from_fp8_e4m3(fp8_e4m3_from_f32(grp[k] * inv)) * sc;
            }
        }
    }

    float *bf16_full = (float *)calloc((size_t)N * D, sizeof(float));
    coax_v_f32 s_bf = { raw_bf16, N * D };
    coax_v_f32 d_bf_full = { bf16_full, N * D };
    assert(me_truncate_l2_norm_f32(s_bf, N, D, D, d_bf_full, 0) == 0);

    const int dims[4] = {128, 256, 512, 1024};
    for (int di = 0; di < 4; di++) {
        int dim = dims[di];
        float *bf_d  = (float *)calloc((size_t)N * dim, sizeof(float));
        float *fp8_d = (float *)calloc((size_t)N * dim, sizeof(float));
        coax_v_f32 s_fp = { raw_fp8, N * D };
        coax_v_f32 v_bf_d  = { bf_d,  N * dim };
        coax_v_f32 v_fp8_d = { fp8_d, N * dim };
        assert(me_truncate_l2_norm_f32(s_bf, N, D, dim, v_bf_d, 0) == 0);
        assert(me_truncate_l2_norm_f32(s_fp, N, D, dim, v_fp8_d, 0) == 0);

        double csum = 0.0;
        for (int i = 0; i < N; i++) {
            double n2 = 0.0;
            for (int k = 0; k < dim; k++) n2 += (double)fp8_d[i * dim + k] * (double)fp8_d[i * dim + k];
            assert(fabs(sqrt(n2) - 1.0) < 1e-4);
            coax_v_f32 va = { bf_d + i * dim, dim };
            coax_v_f32 vb = { fp8_d + i * dim, dim };
            csum += me_cosine_f32(va, vb, dim);
        }
        double mean_cos = csum / (double)N;
        int64_t rank_vs_same = me_pairwise_rank_preservation_bps(v_bf_d, v_fp8_d, N, dim, dim);
        int64_t cos_bps = (int64_t)llround(mean_cos * 10000.0);
        if (cos_bps > 10000) cos_bps = 10000;
        assert(mean_cos >= 0.999);
        assert(rank_vs_same >= 9900);
        assert(me_verify_parity_gate(cos_bps, rank_vs_same) == 0);
        free(bf_d);
        free(fp8_d);
    }

    free(bf16_full);
    free(raw_bf16);
    free(raw_fp8);
    printf("[PASS] test_matryoshka_coax_authority (dims 128..1024 L2 norm + >=99%% FP8 rank parity)\n");
}

/* ---- Test 2: Live psionic-embed-serve OpenAI /v1/embeddings + Dual Queue ---- */
static void test_embed_serve_http(const char *embed_bin) {
    const int port = 19821;
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        execl(embed_bin, embed_bin, "--host", "127.0.0.1", "--port", "19821", "--init-mrl-fixture", "2", (char *)NULL);
        _exit(127);
    }
    g_child_embed = pid;

    if (wait_port_ready(port, 25000) != 0) {
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        fprintf(stderr, "psionic-embed-serve failed to start on port %d\n", port);
        assert(0);
    }

    int status = 0;
    char *hresp = http_request(port, "GET", "/health", NULL, NULL, &status);
    assert(hresp && status == 200);
    assert(strstr(hresp, "\"dtype\":\"fp8_e4m3\"") != NULL);
    assert(strstr(hresp, "[128,256,512,1024]") != NULL);
    free(hresp);

    const int dims[4] = {128, 256, 512, 1024};
    for (int di = 0; di < 4; di++) {
        char body[256];
        snprintf(body, sizeof(body),
                 "{\"model\":\"qwen3-embedding-0.6b\",\"input\":\"Matryoshka prefix truncation test\",\"dimensions\":%d}",
                 dims[di]);
        char *r = http_request(port, "POST", "/v1/embeddings", NULL, body, &status);
        assert(r && status == 200);
        assert(strstr(r, "X-Psionic-Queue: interactive_rag") != NULL);
        const char *eb = strstr(r, "\"embedding\":[");
        assert(eb != NULL);
        eb += 13;
        int cnt = 0;
        double norm2 = 0.0;
        while (*eb && *eb != ']') {
            char *next = NULL;
            double v = strtod(eb, &next);
            if (next == eb) break;
            norm2 += v * v;
            cnt++;
            eb = next;
            while (*eb == ',' || *eb == ' ') eb++;
        }
        assert(cnt == dims[di]);
        assert(fabs(sqrt(norm2) - 1.0) < 1e-3);
        free(r);
    }

    /* Base64 encoding_format check */
    {
        char *r = http_request(port, "POST", "/v1/embeddings", NULL,
            "{\"model\":\"qwen3-embedding-0.6b\",\"input\":\"base64 check\",\"dimensions\":128,\"encoding_format\":\"base64\"}",
            &status);
        assert(r && status == 200);
        assert(strstr(r, "\"object\":\"embedding\"") != NULL);
        free(r);
    }

    /* Invalid dimension rejection */
    {
        char *r = http_request(port, "POST", "/v1/embeddings", NULL,
            "{\"model\":\"qwen3-embedding-0.6b\",\"input\":\"bad dim\",\"dimensions\":400}",
            &status);
        assert(r && status == 400);
        free(r);
    }

    /* Batch queue routing */
    {
        char *r = http_request(port, "POST", "/v1/embeddings", "X-Psionic-Queue: repo_index_batch\r\n",
            "{\"model\":\"qwen3-embedding-0.6b\",\"input\":[\"chunk one\",\"chunk two\",\"chunk three\"],\"dimensions\":256}",
            &status);
        assert(r && status == 200);
        assert(strstr(r, "X-Psionic-Queue: repo_index_batch") != NULL);
        assert(strstr(r, "\"index\":2") != NULL);
        free(r);
    }

    /* Metrics verification */
    {
        char *m = http_request(port, "GET", "/metrics", NULL, NULL, &status);
        assert(m && status == 200);
        assert(strstr(m, "psionic_embed_requests_total{queue=\"interactive_rag\"} 5") != NULL);
        assert(strstr(m, "psionic_embed_requests_total{queue=\"repo_index_batch\"} 1") != NULL);
        free(m);
    }

    kill(pid, SIGTERM);
    waitpid(pid, NULL, 0);
    g_child_embed = 0;
    printf("[PASS] test_embed_serve_http (OpenAI /v1/embeddings float+base64, dims 128..1024, dual queues)\n");
}

/* ---- Test 3: CSM-1B FP8 Weights + FP8 KV Parity & ~2x Memory Reduction ---- */
typedef struct {
    CsmEngine *eng;
    const char *text;
    int slot_id;
    int underruns;
    int num_frames;
    double ttfa_ms;
    int rc;
} SpeakWorkerArg;

static int noop_chunk_cb(const float *pcm, size_t n, int frame_idx, void *ctx) {
    (void)frame_idx; (void)ctx;
    for (size_t i = 0; i < n; i += 64) {
        if (isnan(pcm[i]) || isinf(pcm[i])) return -1;
    }
    return 0;
}

static void *speak_worker_fn(void *arg_v) {
    SpeakWorkerArg *a = (SpeakWorkerArg *)arg_v;
    CsmSpeakOptions o;
    memset(&o, 0, sizeof(o));
    o.voice = "none";
    o.use_default_prompt = 0;
    o.temperature = 0.0f;
    o.topk = 1;
    o.max_audio_length_ms = 320;
    o.stream_chunk_frames = 2;
    o.seed = 42;
    CsmSpeakResult res;
    char err[256] = {0};
    a->rc = csm_engine_speak(a->eng, a->text, &o, noop_chunk_cb, NULL, 1, &res, err, sizeof(err));
    a->slot_id = res.slot_id;
    a->underruns = res.underruns;
    a->num_frames = res.num_frames;
    a->ttfa_ms = res.ttfa_ms;
    csm_speak_result_free(&res);
    return NULL;
}

static void test_csm_fp8_parity_and_slots(void) {
    char err[512] = {0};
    CsmOpenOptions opt_bf16 = { .quant_mode = CSM_QUANT_BF16, .kv_fp8 = 2, .max_slots = 4, .synthetic_layers = 1 };
    CsmOpenOptions opt_fp8  = { .quant_mode = CSM_QUANT_FP8_E4M3, .kv_fp8 = 1, .max_slots = 8, .synthetic_layers = 1 };

    CsmEngine *eng_bf16 = csm_engine_open_ex(NULL, NULL, NULL, NULL, NULL, &opt_bf16, err, sizeof(err));
    assert(eng_bf16 != NULL);
    CsmEngine *eng_fp8  = csm_engine_open_ex(NULL, NULL, NULL, NULL, NULL, &opt_fp8, err, sizeof(err));
    assert(eng_fp8 != NULL);

    CsmEngineInfo ib, iq;
    csm_engine_get_info(eng_bf16, &ib);
    csm_engine_get_info(eng_fp8, &iq);

    /* Verify ~2x KV cache slot memory cut (34,603,008 bytes FP8 vs 67,108,864 bytes BF16) and ~2x weight cut */
    assert(strcmp(iq.weight_dtype, "fp8_e4m3") == 0);
    assert(strcmp(iq.kv_dtype, "fp8_e4m3") == 0);
    assert(iq.kv_slot_bytes == 34603008ULL);
    assert(ib.kv_slot_bytes == 67108864ULL);
    assert((double)ib.kv_slot_bytes / (double)iq.kv_slot_bytes > 1.93);
    assert((double)iq.weight_bytes / (double)ib.weight_bytes < 0.55);
    assert(iq.max_slots == 8 && ib.max_slots == 4);

    /* Extract hidden states & cb0 logits on identical input and assert >= 0.995 cosine parity */
    float (*h_bf16)[CSM_BACKBONE_DIM] = calloc(CSM_BACKBONE_LAYERS, sizeof(*h_bf16));
    float (*h_fp8)[CSM_BACKBONE_DIM]  = calloc(CSM_BACKBONE_LAYERS, sizeof(*h_fp8));
    float *lg_bf16 = calloc(CSM_AUDIO_VOCAB, sizeof(float));
    float *lg_fp8  = calloc(CSM_AUDIO_VOCAB, sizeof(float));

    CsmSpeakOptions ho;
    memset(&ho, 0, sizeof(ho));
    ho.voice = "none";
    ho.use_default_prompt = 0;
    assert(csm_engine_extract_hidden(eng_bf16, "Native FP8 speech LLM parity check.", &ho, h_bf16, lg_bf16, err, sizeof(err)) == 0);
    assert(csm_engine_extract_hidden(eng_fp8,  "Native FP8 speech LLM parity check.", &ho, h_fp8,  lg_fp8,  err, sizeof(err)) == 0);

    double cos_h0 = vec_cosine(h_bf16[0], h_fp8[0], CSM_BACKBONE_DIM);
    double cos_lg = vec_cosine(lg_bf16, lg_fp8, CSM_AUDIO_VOCAB);
    assert(cos_h0 >= 0.995);
    assert(cos_lg >= 0.990);

    free(h_bf16); free(h_fp8); free(lg_bf16); free(lg_fp8);

    /* Concurrent multi-slot synthesis on eng_fp8 */
    SpeakWorkerArg w0 = { .eng = eng_fp8, .text = "First concurrent speech stream." };
    SpeakWorkerArg w1 = { .eng = eng_fp8, .text = "Second concurrent speech stream." };
    pthread_t t0, t1;
    pthread_create(&t0, NULL, speak_worker_fn, &w0);
    pthread_create(&t1, NULL, speak_worker_fn, &w1);
    pthread_join(t0, NULL);
    pthread_join(t1, NULL);
    assert(w0.rc == 0 && w1.rc == 0);
    assert(w0.num_frames == 4 && w1.num_frames == 4);
    assert(w0.underruns == 0 && w1.underruns == 0);

    csm_engine_close(eng_fp8);
    csm_engine_close(eng_bf16);
    printf("[PASS] test_csm_fp8_parity_and_slots (cos_h=%.5f cos_lg=%.5f kv_ratio=%.2fx 0 underruns)\n",
           cos_h0, cos_lg, (double)ib.kv_slot_bytes / (double)iq.kv_slot_bytes);
}

/* ---- Test 4: Live psionic-csm-serve Concurrent /v1/ws/speak WebSockets ---- */
typedef struct {
    int port;
    int turn_seq;
    int binary_chunks;
    double ttfb_ms;
    int underruns;
    int ok;
} WsClientArg;

static int send_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t w = send(fd, p, len, 0);
        if (w <= 0) return -1;
        p += w;
        len -= (size_t)w;
    }
    return 0;
}

static int recv_exact_fd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        ssize_t r = recv(fd, p, len, 0);
        if (r <= 0) return -1;
        p += r;
        len -= (size_t)r;
    }
    return 0;
}

static void *ws_client_worker(void *arg_v) {
    WsClientArg *a = (WsClientArg *)arg_v;
    int fd = tcp_connect_local(a->port);
    if (fd < 0) return NULL;

    const char *upg =
        "GET /v1/ws/speak HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n";
    if (send_all_fd(fd, upg, strlen(upg)) != 0) { close(fd); return NULL; }

    /* Read HTTP 101 headers byte-by-byte until \r\n\r\n so we don't consume WS frames */
    char hdr[1024];
    size_t hlen = 0;
    while (hlen + 1 < sizeof(hdr)) {
        if (recv(fd, hdr + hlen, 1, 0) != 1) { close(fd); return NULL; }
        hlen++;
        hdr[hlen] = '\0';
        if (hlen >= 4 && memcmp(hdr + hlen - 4, "\r\n\r\n", 4) == 0) break;
    }
    if (strstr(hdr, "101 Switching Protocols") == NULL) { close(fd); return NULL; }

    /* Send masked RFC 6455 text frame */
    char payload[256];
    int plen = snprintf(payload, sizeof(payload),
        "{\"text\":\"Live WebSocket stream %d\",\"voice\":\"none\",\"use_default_prompt\":false,"
        "\"max_audio_length_ms\":320,\"stream_chunk_frames\":2,\"turn_seq\":%d,\"seed\":99}",
        a->turn_seq, a->turn_seq);
    uint8_t frame[512];
    size_t flen = 0;
    frame[flen++] = 0x81u;
    if (plen < 126) {
        frame[flen++] = (uint8_t)(0x80u | plen);
    } else {
        frame[flen++] = 0x80u | 126u;
        frame[flen++] = (uint8_t)((plen >> 8) & 0xffu);
        frame[flen++] = (uint8_t)(plen & 0xffu);
    }
    uint8_t mask[4] = { 0x12u, 0x34u, 0x56u, 0x78u };
    memcpy(frame + flen, mask, 4); flen += 4;
    for (int i = 0; i < plen; i++) frame[flen++] = (uint8_t)payload[i] ^ mask[i & 3];

    double t0 = now_ms();
    if (send_all_fd(fd, frame, flen) != 0) { close(fd); return NULL; }

    while (1) {
        uint8_t h2[2];
        if (recv_exact_fd(fd, h2, 2) != 0) break;
        uint8_t op = h2[0] & 0x0fu;
        uint64_t rl = h2[1] & 0x7fu;
        if (rl == 126) {
            uint8_t e2[2];
            if (recv_exact_fd(fd, e2, 2) != 0) break;
            rl = ((uint64_t)e2[0] << 8) | e2[1];
        } else if (rl == 127) {
            uint8_t e8[8];
            if (recv_exact_fd(fd, e8, 8) != 0) break;
            rl = 0;
            for (int i = 0; i < 8; i++) rl = (rl << 8) | e8[i];
        }
        uint8_t *buf = (uint8_t *)malloc((size_t)rl + 1);
        if (rl > 0 && recv_exact_fd(fd, buf, (size_t)rl) != 0) { free(buf); break; }
        buf[rl] = '\0';
        if (op == 0x02u) {
            assert(rl >= 12 && memcmp(buf, "OAV1", 4) == 0);
            if (a->binary_chunks == 0) a->ttfb_ms = now_ms() - t0;
            a->binary_chunks++;
        } else if (op == 0x01u) {
            if (strstr((const char *)buf, "\"type\":\"done\"") != NULL) {
                const char *up = strstr((const char *)buf, "\"underruns\":");
                a->underruns = up ? atoi(up + 12) : -1;
                a->ok = 1;
                free(buf);
                break;
            }
        }
        free(buf);
    }

    uint8_t close_f[6] = { 0x88u, 0x80u, 0, 0, 0, 0 };
    (void)send_all_fd(fd, close_f, sizeof(close_f));
    close(fd);
    return NULL;
}

static void test_csm_serve_ws_concurrent(const char *csm_bin) {
    const int port = 19822;
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        execl(csm_bin, csm_bin, "--host", "127.0.0.1", "--port", "19822",
              "--quant", "fp8", "--kv-dtype", "fp8", "--max-slots", "8", "--synthetic-layers", "1", (char *)NULL);
        _exit(127);
    }
    g_child_csm = pid;

    if (wait_port_ready(port, 25000) != 0) {
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        fprintf(stderr, "psionic-csm-serve failed to start on port %d\n", port);
        assert(0);
    }

    int status = 0;
    char *h = http_request(port, "GET", "/health", NULL, NULL, &status);
    assert(h && status == 200);
    assert(strstr(h, "\"weight_dtype\":\"fp8_e4m3\"") != NULL);
    assert(strstr(h, "\"kv_dtype\":\"fp8_e4m3\"") != NULL);
    assert(strstr(h, "\"max_slots\":8") != NULL);
    free(h);

    WsClientArg cw = { .port = port, .turn_seq = 99 };
    (void)ws_client_worker(&cw);

    WsClientArg c0 = { .port = port, .turn_seq = 1 };
    WsClientArg c1 = { .port = port, .turn_seq = 2 };
    pthread_t t0, t1;
    pthread_create(&t0, NULL, ws_client_worker, &c0);
    pthread_create(&t1, NULL, ws_client_worker, &c1);
    pthread_join(t0, NULL);
    pthread_join(t1, NULL);

    kill(pid, SIGTERM);
    waitpid(pid, NULL, 0);
    g_child_csm = 0;

    assert(c0.ok == 1 && c1.ok == 1);
    assert(c0.binary_chunks >= 2 && c1.binary_chunks >= 2);
    assert(c0.underruns == 0 && c1.underruns == 0);
    printf("[PASS] test_csm_serve_ws_concurrent (2x /v1/ws/speak ttfb=[%.1fms, %.1fms] underruns=[%d, %d])\n",
           c0.ttfb_ms, c1.ttfb_ms, c0.underruns, c1.underruns);
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGABRT, on_sigabrt);
    atexit(cleanup_children);
    const char *env_embed = getenv("PSIONIC_EMBED_BIN");
    const char *env_csm   = getenv("PSIONIC_CSM_BIN");
    const char *embed_bin = (argc > 1) ? argv[1] : (env_embed && env_embed[0] ? env_embed : "/tmp/oa-rc12/psionic-embed-serve");
    const char *csm_bin   = (argc > 2) ? argv[2] : (env_csm && env_csm[0] ? env_csm : "/tmp/oa-rc12/psionic-csm-serve");

    test_matryoshka_coax_authority();
    test_embed_serve_http(embed_bin);
    test_csm_fp8_parity_and_slots();
    test_csm_serve_ws_concurrent(csm_bin);

    printf("ALL MATRYOSHKA + CSM FP8 TESTS PASSED\n");
    return 0;
}
