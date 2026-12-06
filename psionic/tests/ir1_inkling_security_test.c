/* Firm reason: 5 (strict C11 -Wall -Wextra -Werror ASan/UBSan loopback E2E test for
   Issue #1193 IR1 in psionic/platform/inkling-serve.c: verifies #authority Host/Origin
   HTTP 403 lockdown, per-tenant salted prefix isolation + --zdr TTL expiry, and <50ms
   client-disconnect release of sess_mu mid-decode across BOTH streaming and non-streaming requests). */
#define INKLING_SERVE_NO_MAIN 1
#define INKLING_CUSTOM_CACHE_HOOKS 1
#include "../platform/inkling-serve.c"

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

/* ---- Lightweight Deterministic Mock InkSession ---- */

#define MOCK_INK_VOCAB 320
#define MOCK_INK_SNAPS 4

struct InkSession {
    InkHParams      hp;
    InkMemoryBudget budget;
    int             max_ctx;
    int             pos;
    int32_t         live_tokens[4096];
    int             live_len;
    float           logits[MOCK_INK_VOCAB];
    uint64_t        cur_salt_id;
    uint64_t        live_salt_id;
    int64_t         cur_now_ms;
    int64_t         cache_ttl_ms;
    int             zdr_mode;
    InkAtomicInt    step_sleep_ms;
    InkAtomicInt    step_calls;
    InkAtomicInt    zeroized_snaps;
    struct {
        int      valid;
        int      pos;
        int      has_logits;
        uint64_t salt_id;
        int64_t  expires_at_ms;
        int32_t  tokens[4096];
        float    logits[MOCK_INK_VOCAB];
    } snaps[MOCK_INK_SNAPS];
};

static const char *mock_tok_table(int32_t id) {
    switch (id) {
        case 256: return "<|message_system|>";
        case 257: return "<|message_user|>";
        case 258: return "<|message_model|>";
        case 259: return "<|content_thinking|>";
        case 260: return "<|content_text|>";
        case 261: return "<|content_invoke_tool_json|>";
        case 262: return "<|content_invoke_tool_text|>";
        case 263: return "<|content_tool_error|>";
        case 264: return "<|end_message|>";
        case 265: return "<|end_of_turn|>";
        default:  return NULL;
    }
}

const char *ink_backend_name(const InkSession *s) { (void)s; return "psionic-mock-ink"; }
int ink_probe_hw(InkHwProbe *out) { memset(out, 0, sizeof(*out)); out->ok = 1; return 0; }
const InkMemoryBudget *ink_memory_budget(const InkSession *s) { return s ? &s->budget : NULL; }
const InkHParams      *ink_hparams(const InkSession *s)       { return s ? &s->hp : NULL; }
int                    ink_vocab_size(const InkSession *s)    { (void)s; return MOCK_INK_VOCAB; }
int                    ink_vocab_unpadded(const InkSession *s){ (void)s; return MOCK_INK_VOCAB; }
int                    ink_pos(const InkSession *s)           { return s ? s->pos : 0; }
int                    ink_max_ctx(const InkSession *s)       { return s ? s->max_ctx : 0; }
int32_t                ink_bos_token(const InkSession *s)     { (void)s; return 1; }
int32_t                ink_eos_token(const InkSession *s)     { (void)s; return 265; }
int                    ink_is_eog(const InkSession *s, int32_t id) { (void)s; return id == 265; }
const char            *ink_error(const InkSession *s)         { (void)s; return "mock error"; }
double                 ink_last_gpu_seconds(const InkSession *s) { (void)s; return 0.001; }
const float           *ink_logits(const InkSession *s)        { return s ? s->logits : NULL; }
const float           *ink_hidden(const InkSession *s)        { (void)s; return NULL; }
void ink_set_telemetry_enabled(InkSession *s, int en, int st) { (void)s; (void)en; (void)st; }
int  ink_get_last_telemetry(const InkSession *s, InkTelemetrySample *out) { (void)s; (void)out; return 0; }
void ink_set_prediction(InkSession *s, const int32_t *t, int n) { (void)s; (void)t; (void)n; }

int ink_open_lora(const char *gguf, const char *kern, const char *lora, int max_ctx, int lc,
                  InkSession **out, char *err, size_t err_cap) {
    (void)gguf; (void)kern; (void)lora; (void)lc; (void)err; (void)err_cap;
    InkSession *s = (InkSession *)calloc(1, sizeof(*s));
    if (!s) return 1;
    s->max_ctx = (max_ctx > 0 && max_ctx <= 4096) ? max_ctx : 4096;
    s->hp.n_vocab = MOCK_INK_VOCAB;
    s->hp.n_vocab_unpadded = MOCK_INK_VOCAB;
    s->hp.eos_token = 265;
    *out = s;
    return 0;
}

void ink_close(InkSession *s) { free(s); }

void ink_reset(InkSession *s) {
    if (!s) return;
    if (s->zdr_mode && s->live_len > 0) {
        psionic_secure_zero(s->live_tokens, (size_t)s->live_len * sizeof(int32_t));
    }
    s->pos = 0;
    s->live_len = 0;
    s->live_salt_id = s->cur_salt_id;
}

void ink_session_set_cache_policy(InkSession *s, uint64_t req_salt_id, int64_t now_ms, int64_t ttl_ms, int zdr_mode) {
    if (!s) return;
    s->cur_salt_id = req_salt_id;
    s->cur_now_ms = now_ms;
    s->cache_ttl_ms = (ttl_ms > 0) ? ttl_ms : 0;
    s->zdr_mode = zdr_mode ? 1 : 0;
    if (s->pos == 0) s->live_salt_id = req_salt_id;
}

int ink_prefix_sweep_expired(InkSession *s, int64_t now_ms) {
    if (!s) return 0;
    int64_t eff = (now_ms > 0) ? now_ms : s->cur_now_ms;
    if (eff <= 0) return 0;
    int swept = 0;
    for (int i = 0; i < MOCK_INK_SNAPS; i++) {
        if (s->snaps[i].valid && s->snaps[i].expires_at_ms > 0 && eff >= s->snaps[i].expires_at_ms) {
            psionic_secure_zero(&s->snaps[i], sizeof(s->snaps[i]));
            ink_atomic_store(&s->zeroized_snaps, ink_atomic_load(&s->zeroized_snaps) + 1);
            swept++;
        }
    }
    return swept;
}

void ink_prefix_save(InkSession *s, const int32_t *tokens, int n_tokens, int save_logits) {
    if (!s || !tokens || n_tokens <= 0 || n_tokens != s->pos || n_tokens > s->max_ctx) return;
    (void)ink_prefix_sweep_expired(s, s->cur_now_ms);
    int slot = 0;
    for (int i = 0; i < MOCK_INK_SNAPS; i++) {
        if (!s->snaps[i].valid || (s->snaps[i].salt_id == s->cur_salt_id && s->snaps[i].pos == n_tokens)) {
            slot = i;
            break;
        }
    }
    memcpy(s->snaps[slot].tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    memcpy(s->snaps[slot].logits, s->logits, sizeof(s->logits));
    s->snaps[slot].pos = n_tokens;
    s->snaps[slot].has_logits = (save_logits == 1) ? 1 : 0;
    s->snaps[slot].salt_id = s->cur_salt_id;
    s->snaps[slot].expires_at_ms = (s->cache_ttl_ms > 0 && s->cur_now_ms > 0) ? (s->cur_now_ms + s->cache_ttl_ms) : 0;
    s->snaps[slot].valid = 1;
    s->live_salt_id = s->cur_salt_id;
}

int ink_prefix_restore(InkSession *s, const int32_t *tokens, int n_tokens) {
    if (!s) return 0;
    (void)ink_prefix_sweep_expired(s, s->cur_now_ms);
    if (!tokens || n_tokens <= 0) { ink_reset(s); return 0; }
    int best = -1;
    for (int i = 0; i < MOCK_INK_SNAPS; i++) {
        if (!s->snaps[i].valid) continue;
        if (s->snaps[i].salt_id != s->cur_salt_id || s->live_salt_id != s->cur_salt_id) continue;
        if (s->snaps[i].expires_at_ms > 0 && s->cur_now_ms >= s->snaps[i].expires_at_ms) continue;
        int sp = s->snaps[i].pos;
        if (sp <= 0 || sp > n_tokens || sp > s->live_len) continue;
        if (sp == n_tokens && !s->snaps[i].has_logits) continue;
        if (memcmp(s->snaps[i].tokens, tokens, (size_t)sp * sizeof(int32_t)) != 0) continue;
        if (best < 0 || sp > s->snaps[best].pos) best = i;
    }
    if (best < 0) { ink_reset(s); return 0; }
    s->pos = s->snaps[best].pos;
    if (s->pos == n_tokens && s->snaps[best].has_logits) {
        memcpy(s->logits, s->snaps[best].logits, sizeof(s->logits));
    }
    return s->pos;
}

int32_t ink_find_token(const InkSession *s, const char *name) {
    (void)s;
    for (int32_t id = 256; id <= 265; id++) {
        const char *t = mock_tok_table(id);
        if (t && strcmp(t, name) == 0) return id;
    }
    return -1;
}

const char *ink_token_str(const InkSession *s, int32_t id) {
    (void)s;
    return mock_tok_table(id);
}

int ink_decode_piece(const InkSession *s, int32_t id, char *out, int cap) {
    (void)s;
    const char *sp = mock_tok_table(id);
    if (sp) {
        int n = (int)strlen(sp);
        if (n > cap) n = cap;
        memcpy(out, sp, (size_t)n);
        return n;
    }
    if (id >= 0 && id < 256 && cap >= 1) {
        out[0] = (char)id;
        return 1;
    }
    return 0;
}

int ink_encode(const InkSession *s, const char *text, size_t len, int32_t *out, int max_out, int parse_special) {
    (void)s;
    int n = 0;
    size_t i = 0;
    while (i < len && n < max_out) {
        int matched = 0;
        if (parse_special && text[i] == '<') {
            for (int32_t id = 256; id <= 265; id++) {
                const char *sp = mock_tok_table(id);
                size_t sl = strlen(sp);
                if (i + sl <= len && memcmp(text + i, sp, sl) == 0) {
                    out[n++] = id;
                    i += sl;
                    matched = 1;
                    break;
                }
            }
        }
        if (!matched) {
            out[n++] = (int32_t)(unsigned char)text[i++];
        }
    }
    return n;
}

static void mock_ink_update_logits(InkSession *s) {
    for (int i = 0; i < MOCK_INK_VOCAB; i++) s->logits[i] = -20.0f;
    int slow = ink_atomic_load(&s->step_sleep_ms) > 0;
    if (slow) {
        /* Emit <|message_model|><|content_text|>x x x ... so decode stays active until disconnected */
        if (s->pos >= 1 && s->live_tokens[s->pos - 1] == 258) s->logits[260] = 30.0f;
        else if (s->pos >= 1 && (s->live_tokens[s->pos - 1] == 260 || s->live_tokens[s->pos - 1] == 'x')) s->logits['x'] = 30.0f;
        else s->logits[258] = 30.0f;
    } else {
        /* Emit <|message_model|><|content_text|>OK<|end_message|><|end_of_turn|> */
        int32_t prev1 = (s->pos >= 1) ? s->live_tokens[s->pos - 1] : -1;
        int32_t prev2 = (s->pos >= 2) ? s->live_tokens[s->pos - 2] : -1;
        if (prev2 == 'O' && prev1 == 'K') s->logits[264] = 30.0f;
        else if (prev1 == 264) s->logits[265] = 30.0f;
        else if (prev1 == 'O') s->logits['K'] = 30.0f;
        else if (prev1 == 260) s->logits['O'] = 30.0f;
        else if (prev1 == 258) s->logits[260] = 30.0f;
        else s->logits[258] = 30.0f;
    }
}

int ink_prefill(InkSession *s, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    if (!s || !tokens || s->pos + n_tokens > s->max_ctx) return 1;
    memcpy(s->live_tokens + s->pos, tokens, (size_t)n_tokens * sizeof(int32_t));
    s->pos += n_tokens;
    s->live_len = s->pos;
    if (compute_last_logits) mock_ink_update_logits(s);
    return 0;
}

int ink_step(InkSession *s, int32_t token_id, int compute_logits) {
    if (!s || s->pos + 1 > s->max_ctx) return 1;
    int sl = ink_atomic_load(&s->step_sleep_ms);
    if (sl > 0) {
        struct timespec ts = { 0, (long)sl * 1000000L };
        nanosleep(&ts, NULL);
    }
    ink_atomic_store(&s->step_calls, ink_atomic_load(&s->step_calls) + 1);
    s->live_tokens[s->pos++] = token_id;
    s->live_len = s->pos;
    if (compute_logits) mock_ink_update_logits(s);
    return 0;
}

int ink_verify_draft(InkSession *s, const int32_t *tokens, int n_tokens,
                     const InkSampleParams *p, uint64_t *rng, int32_t *out_next) {
    (void)n_tokens;
    if (ink_step(s, tokens[0], 1) != 0) return -1;
    *out_next = ink_sample(s, p, rng);
    return 0;
}

int32_t ink_sample(const InkSession *s, const InkSampleParams *p, uint64_t *rng) {
    (void)p; (void)rng;
    int best = 0;
    for (int i = 1; i < MOCK_INK_VOCAB; i++) {
        if (s->logits[i] > s->logits[best]) best = i;
    }
    return (int32_t)best;
}

/* ---- Accept Thread & Loopback HTTP Helpers ---- */

typedef struct {
    Server *sv;
    int     srv_fd;
    InkAtomicInt stop;
} InkAcceptCtx;

static void *ink_accept_loop(void *arg) {
    InkAcceptCtx *ctx = (InkAcceptCtx *)arg;
    while (!ink_atomic_load(&ctx->stop)) {
        int pr = sock_poll_read(ctx->srv_fd, 25);
        if (pr <= 0) continue;
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int cfd = (int)accept(ctx->srv_fd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) continue;
        sock_nodelay(cfd);
        ConnArg *ca = (ConnArg *)malloc(sizeof(*ca));
        ca->sv = ctx->sv;
        ca->cfd = cfd;
        if (ink_spawn_detached(conn_thread, ca) != 0) {
            free(ca);
            sock_close(cfd);
        }
    }
    return NULL;
}

static int connect_local(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    sock_nodelay(fd);
    return fd;
}

static int ink_http_req(int port, const char *method, const char *path,
                        const char *host_override, const char *extra_hdrs,
                        const char *body, int *out_status, Buf *out_resp) {
    int fd = connect_local(port);
    if (fd < 0) return -1;
    size_t blen = body ? strlen(body) : 0;
    char req_hdr[1024];
    char def_host[64];
    snprintf(def_host, sizeof(def_host), "127.0.0.1:%d", port);
    int hn = snprintf(req_hdr, sizeof(req_hdr),
                      "%s %s HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n"
                      "%sContent-Length: %zu\r\nConnection: close\r\n\r\n",
                      method, path, host_override ? host_override : def_host,
                      extra_hdrs ? extra_hdrs : "", blen);
    if (hn <= 0 || send_all(fd, req_hdr, (size_t)hn) != 0 || (blen > 0 && send_all(fd, body, blen) != 0)) {
        close(fd);
        return -1;
    }
    char tmp[4096];
    ssize_t n;
    while ((n = recv(fd, tmp, sizeof(tmp), 0)) > 0) {
        buf_append(out_resp, tmp, (size_t)n);
    }
    close(fd);
    if (!out_resp->data || sscanf(out_resp->data, "HTTP/%*s %d", out_status) != 1) return -1;
    return 0;
}

static int parse_ink_cached_tokens(const Buf *resp) {
    if (!resp || !resp->data) return -1;
    const char *p = strstr(resp->data, "\"cached_tokens\":");
    return p ? atoi(p + 16) : -1;
}

int main(void) {
    (void)stop_signals;
    (void)sock_error;
    (void)sock_reuse_port;
    signal(SIGPIPE, SIG_IGN);
    CHECK(sock_start() == 0);

    Server sv;
    memset(&sv, 0, sizeof(sv));
    ink_mutex_init(&sv.sess_mu);
    ink_mutex_init(&sv.state_mu);
    ink_mutex_init(&sv.telem_mu);
    ink_cond_init(&sv.telem_cv);
    sv.max_ctx = 4096;
    sv.model_id = "inkling-2-mini-test";
    sv.model_name = "inkling-mock.gguf";
    sv.lora_name = "";
    sv.bind_host = "127.0.0.1";
    sv.allow_host = "pylon.internal";
    sv.allow_origin = "https://console.openagents.com";
    sv.zdr_mode = 1;
    sv.cache_ttl_sec = 1;
    sv.max_body_bytes = 4 * 1024 * 1024;
    sv.rng = 0x9E3779B97F4A7C15ULL;
    CHECK(psionic_load_or_gen_master_key(NULL, sv.cache_master_key, NULL, 0) == 0);

    char err[256] = {0};
    CHECK(ink_open_lora("mock", "mock", NULL, 4096, 0, &sv.sess, err, sizeof(err)) == 0);
    CHECK(vocab_table_build(&sv) == 0);
    sv.engine = ink_backend_name(sv.sess);
    sv.tok_user = ink_find_token(sv.sess, "<|message_user|>");
    sv.tok_model = ink_find_token(sv.sess, "<|message_model|>");
    sv.tok_thinking = ink_find_token(sv.sess, "<|content_thinking|>");
    sv.tok_text = ink_find_token(sv.sess, "<|content_text|>");
    sv.tok_invoke_tool = ink_find_token(sv.sess, "<|content_invoke_tool_json|>");
    sv.tok_invoke_tool_text = ink_find_token(sv.sess, "<|content_invoke_tool_text|>");
    sv.tok_tool_error = ink_find_token(sv.sess, "<|content_tool_error|>");
    sv.tok_end_msg = ink_find_token(sv.sess, "<|end_message|>");
    sv.tok_eog = ink_eos_token(sv.sess);

    int srv_fd = (int)socket(AF_INET, SOCK_STREAM, 0);
    CHECK(srv_fd >= 0);
    int yes = 1;
    setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    CHECK(bind(srv_fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
    CHECK(listen(srv_fd, 32) == 0);
    socklen_t alen = sizeof(addr);
    CHECK(getsockname(srv_fd, (struct sockaddr *)&addr, &alen) == 0);
    int port = (int)ntohs(addr.sin_port);

    InkAcceptCtx actx = { &sv, srv_fd, 0 };
    pthread_t ath;
    CHECK(pthread_create(&ath, NULL, ink_accept_loop, &actx) == 0);

    /* 1. Host & Origin #authority lockdown */
    int status = 0;
    Buf resp = {0};
    CHECK(ink_http_req(port, "GET", "/health", "evil.example:18794", NULL, NULL, &status, &resp) == 0);
    CHECK(status == 403);
    buf_free(&resp);

    CHECK(ink_http_req(port, "GET", "/health", NULL, "Origin: https://evil.example\r\n", NULL, &status, &resp) == 0);
    CHECK(status == 403);
    buf_free(&resp);

    CHECK(ink_http_req(port, "GET", "/health", NULL, "Origin: null\r\n", NULL, &status, &resp) == 0);
    CHECK(status == 403);
    buf_free(&resp);

    CHECK(ink_http_req(port, "GET", "/health", NULL, "Origin: http://127.0.0.1:5173\r\n", NULL, &status, &resp) == 0);
    CHECK(status == 200);
    CHECK(strstr(resp.data, "Access-Control-Allow-Origin: http://127.0.0.1:5173\r\n") != NULL);
    CHECK(strstr(resp.data, "\"zdr\":true") != NULL);
    buf_free(&resp);

    /* 2. Cross-tenant salted prefix isolation + --zdr 1s TTL expiry */
    static const char *k_ink_body =
        "{\"model\":\"inkling-2-mini-test\",\"max_tokens\":8,\"temperature\":0.0,"
        "\"reasoning_effort\":\"none\","
        "\"messages\":[{\"role\":\"system\",\"content\":\"Tenant private system context for Inkling.\"},"
        "{\"role\":\"user\",\"content\":\"Say OK.\"}]}";

    CHECK(ink_http_req(port, "POST", "/v1/chat/completions", NULL,
                       "X-Psionic-Cache-Salt: ink-tenant-a\r\n", k_ink_body, &status, &resp) == 0);
    CHECK(status == 200 && parse_ink_cached_tokens(&resp) == 0);
    buf_free(&resp);

    CHECK(ink_http_req(port, "POST", "/v1/chat/completions", NULL,
                       "X-Psionic-Cache-Salt: ink-tenant-a\r\n", k_ink_body, &status, &resp) == 0);
    CHECK(status == 200);
    int ink_ta_cached = parse_ink_cached_tokens(&resp);
    CHECK(ink_ta_cached > 20);
    buf_free(&resp);

    /* Tenant B with different salt -> cached_tokens == 0! */
    CHECK(ink_http_req(port, "POST", "/v1/chat/completions", NULL,
                       "X-Psionic-Cache-Salt: ink-tenant-b\r\n", k_ink_body, &status, &resp) == 0);
    CHECK(status == 200 && parse_ink_cached_tokens(&resp) == 0);
    buf_free(&resp);

    /* Wait 1.1s for --zdr 1s TTL expiry -> Tenant B repeat misses and zeroizes expired slot! */
    struct timespec wait_ttl = { 1, 120000000L };
    nanosleep(&wait_ttl, NULL);
    CHECK(ink_http_req(port, "POST", "/v1/chat/completions", NULL,
                       "X-Psionic-Cache-Salt: ink-tenant-b\r\n", k_ink_body, &status, &resp) == 0);
    CHECK(status == 200 && parse_ink_cached_tokens(&resp) == 0);
    CHECK(ink_atomic_load(&sv.sess->zeroized_snaps) > 0);
    buf_free(&resp);

    /* 3. Mid-decode client disconnect <50ms sess_mu release in BOTH stream:true AND stream:false!
          (With step_sleep_ms=8 and max_tokens=128, an uncancelled non-streaming loop would hold
          sess_mu for 128*8 = 1024 ms or 16*8 = 128 ms; per-step polling releases in ~8-15 ms!) */
    ink_atomic_store(&sv.sess->step_sleep_ms, 8);
    for (int mode = 0; mode < 2; mode++) {
        int is_stream = (mode == 0) ? 1 : 0;
        ink_atomic_store(&sv.sess->step_calls, 0);

        int sfd = connect_local(port);
        CHECK(sfd >= 0);
        char slow_body[256];
        snprintf(slow_body, sizeof(slow_body),
                 "{\"model\":\"inkling-2-mini-test\",\"stream\":%s,\"max_tokens\":128,"
                 "\"reasoning_effort\":\"none\",\"messages\":[{\"role\":\"user\",\"content\":\"Stream x\"}]}",
                 is_stream ? "true" : "false");
        char shdr[512];
        int shn = snprintf(shdr, sizeof(shdr),
                           "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n"
                           "Content-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
                           port, strlen(slow_body));
        CHECK(send_all(sfd, shdr, (size_t)shn) == 0);
        CHECK(send_all(sfd, slow_body, strlen(slow_body)) == 0);

        /* Wait until decode has stepped at least 2 tokens (so sess_mu is actively held mid-decode) */
        for (int w = 0; w < 200 && ink_atomic_load(&sv.sess->step_calls) < 2; w++) {
            struct timespec ts = { 0, 2000000L };
            nanosleep(&ts, NULL);
        }
        CHECK(ink_atomic_load(&sv.sess->step_calls) >= 2);

        /* Abruptly close client socket and measure exact time to acquire sv.sess_mu! */
        double t_disc = now_sec();
        close(sfd);
        /* Give kernel 2 ms to deliver FIN to loopback peer before contending on sess_mu */
        {
            struct timespec ts = { 0, 2000000L };
            nanosleep(&ts, NULL);
        }
        ink_mutex_lock(&sv.sess_mu);
        double rel_ms = (now_sec() - t_disc) * 1000.0;
        ink_mutex_unlock(&sv.sess_mu);

        fprintf(stderr, "[ir1-inkling] mid-decode disconnect (stream=%s) released sess_mu in %.2f ms (< 50 ms)\n",
                is_stream ? "true" : "false", rel_ms);
        CHECK(rel_ms < 50.0);
    }

    ink_atomic_store(&actx.stop, 1);
    sock_close_listener(srv_fd);
    pthread_join(ath, NULL);
    /* Wait briefly for detached worker thread cleanup */
    for (int w = 0; w < 50; w++) {
        ink_mutex_lock(&sv.state_mu);
        int inf = sv.in_flight;
        ink_mutex_unlock(&sv.state_mu);
        if (inf == 0) break;
        struct timespec ts = { 0, 2000000L };
        nanosleep(&ts, NULL);
    }
    ink_mutex_lock(&sv.sess_mu);
    vocab_table_free(&sv);
    ink_close(sv.sess);
    sv.sess = NULL;
    ink_mutex_unlock(&sv.sess_mu);
    ink_cond_destroy(&sv.telem_cv);
    ink_mutex_destroy(&sv.telem_mu);
    ink_mutex_destroy(&sv.sess_mu);
    ink_mutex_destroy(&sv.state_mu);
    psionic_secure_zero(sv.cache_master_key, sizeof(sv.cache_master_key));

    fprintf(stderr, "ALL ir1_inkling_security_test CHECKS PASSED (ASan/UBSan clean)!\n");
    return 0;
}
