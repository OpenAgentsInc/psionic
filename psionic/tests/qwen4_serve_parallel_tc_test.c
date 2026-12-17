/* Firm reason: 5 (strict C11 -Wall -Wextra -Werror loopback integration test for openagents#14785
   in psionic/platform/qwen4-serve.c: verifies that default parallel_tool_calls=true prevents
   deterministic XML scaffold skip from force-injecting <|im_end|> after the 1st/2nd tool call
   so 3/3 parallel `agent` calls succeed, while explicit parallel_tool_calls=false still closes
   deterministically after 1 call). */
#define QWEN4_SERVE_NO_MAIN 1
#include "../platform/qwen4-serve.c"

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

struct Qwen4Session {
    Qwen4GGUF         gguf;
    Qwen4Tokenizer    tok;
    Qwen4EngineBudget budget;
    int               max_ctx;
    int               pos;
    int               logits_valid_at;
    int32_t          *live_tokens;
    int               live_len;
    float            *logits;
};

static const char k_b64_alpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static void b64_encode_small(const uint8_t *in, size_t len, char *out) {
    size_t w = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = (uint32_t)in[i] << 16;
        if (i + 1 < len) v |= (uint32_t)in[i + 1] << 8;
        if (i + 2 < len) v |= (uint32_t)in[i + 2];
        out[w++] = k_b64_alpha[(v >> 18) & 63];
        out[w++] = k_b64_alpha[(v >> 12) & 63];
        out[w++] = (i + 1 < len) ? k_b64_alpha[(v >> 6) & 63] : '=';
        out[w++] = (i + 2 < len) ? k_b64_alpha[v & 63] : '=';
    }
    out[w] = '\0';
}

static int build_synthetic_tiktoken_file(const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    char b64[16];
    for (int r = 0; r < QWEN4_NUM_BASE_TOKENS; r++) {
        if (r < 256) {
            /* Match Qwen4 BPE where '\n' (0x0a) has token ID 198 so plan_xml_skip_tokens Case 2 runs. */
            uint8_t b = (r == 198) ? (uint8_t)'\n' : ((r == '\n') ? (uint8_t)198 : (uint8_t)r);
            b64_encode_small(&b, 1, b64);
        } else {
            uint8_t seq[4] = {
                0x80u,
                (uint8_t)((r >> 12) & 0x7fu),
                (uint8_t)((r >> 6) & 0x3fu),
                (uint8_t)(r & 0x3fu)
            };
            b64_encode_small(seq, 4, b64);
        }
        fprintf(fp, "%s %d\n", b64, r);
    }
    fclose(fp);
    return 0;
}

static void mock_compute_logits(Qwen4Session *s) {
    for (int i = 0; i < QWEN4_VOCAB_SIZE; i++) s->logits[i] = -20.0f;
    int32_t want = QWEN4_TOK_IM_END;

    int gen_think_close = -1;
    for (int p = s->pos - 1; p >= 0 && p >= s->pos - 1024; p--) {
        if (s->live_tokens[p] == QWEN4_TOK_THINK_OPEN) break;
        if (s->live_tokens[p] == QWEN4_TOK_THINK_CLOSE && p > 0 && s->live_tokens[p - 1] != QWEN4_TOK_THINK_OPEN) {
            gen_think_close = p;
            break;
        }
    }
    if (gen_think_close < 0) {
        want = QWEN4_TOK_THINK_CLOSE;
    } else {
        int after_close = gen_think_close + 1;
        int closed_calls = 0;
        int last_open = -1;
        int last_close = -1;
        for (int p = after_close; p < s->pos; p++) {
            if (s->live_tokens[p] == QWEN4_TOK_TOOL_CALL_OPEN) last_open = p;
            else if (s->live_tokens[p] == QWEN4_TOK_TOOL_CALL_CLOSE) {
                last_close = p;
                closed_calls++;
            }
        }
            if (closed_calls >= 3) {
                want = QWEN4_TOK_IM_END;
            } else if (last_open < 0 || last_close > last_open) {
                int need_nl = (s->pos == after_close) || (last_close == s->pos - 1);
                want = need_nl ? 198 : QWEN4_TOK_TOOL_CALL_OPEN;
            } else {
                const char *bodies[3] = {
                    "\n<function=agent>\n<parameter=description>\nFirst\n</parameter>\n<parameter=prompt>\nExplore root\n</parameter>\n</function>\n",
                    "\n<function=agent>\n<parameter=description>\nSecond\n</parameter>\n<parameter=prompt>\nExplore apps\n</parameter>\n</function>\n",
                    "\n<function=agent>\n<parameter=description>\nThird\n</parameter>\n<parameter=prompt>\nExplore packages\n</parameter>\n</function>\n"
                };
                const char *b = bodies[closed_calls];
                size_t blen = strlen(b);
                int rel = s->pos - (last_open + 1);
                if (rel >= 0 && (size_t)rel < blen) {
                    unsigned char ch = (unsigned char)b[rel];
                    want = (ch == '\n') ? 198 : (int32_t)ch;
                } else {
                    want = QWEN4_TOK_TOOL_CALL_CLOSE;
                }
            }
    }

    s->logits[want] = 40.0f;
    s->logits_valid_at = s->pos;
}

static Qwen4Session *mock_session_create(const char *tik_path, int max_ctx, char *err, size_t err_bytes) {
    Qwen4Session *s = (Qwen4Session *)calloc(1, sizeof(Qwen4Session));
    if (!s) return NULL;
    s->max_ctx = max_ctx;
    if (qwen4_tokenizer_load_tiktoken(&s->tok, tik_path, err, err_bytes) != QWEN4_OK) {
        free(s);
        return NULL;
    }
    s->live_tokens = (int32_t *)calloc((size_t)s->max_ctx, sizeof(int32_t));
    s->logits = (float *)calloc(QWEN4_VOCAB_SIZE, sizeof(float));
    s->logits_valid_at = -1;
    return s;
}

void qwen4_session_close(Qwen4Session *s) {
    if (!s) return;
    qwen4_tokenizer_free(&s->tok);
    free(s->live_tokens);
    free(s->logits);
    free(s);
}

void qwen4_session_reset(Qwen4Session *s) {
    if (!s) return;
    s->pos = 0;
    s->live_len = 0;
    s->logits_valid_at = -1;
}

const char               *qwen4_backend_name(const Qwen4Session *s)        { (void)s; return "psionic-mock"; }
const Qwen4EngineBudget  *qwen4_session_budget(const Qwen4Session *s)      { return s ? &s->budget : NULL; }
const Qwen4GGUF          *qwen4_session_gguf(const Qwen4Session *s)        { return s ? &s->gguf : NULL; }
const Qwen4Tokenizer     *qwen4_session_tokenizer(const Qwen4Session *s)   { return s ? &s->tok : NULL; }
const char               *qwen4_session_error(const Qwen4Session *s)       { (void)s; return "mock error"; }
int                       qwen4_session_pos(const Qwen4Session *s)         { return s ? s->pos : 0; }
int                       qwen4_session_max_ctx(const Qwen4Session *s)     { return s ? s->max_ctx : 0; }
int                       qwen4_session_vocab_size(const Qwen4Session *s)  { (void)s; return QWEN4_VOCAB_SIZE; }
int                       qwen4_session_mtp_ready(const Qwen4Session *s)   { (void)s; return 0; }
int                       qwen4_session_dflash_ready(const Qwen4Session *s){ (void)s; return 0; }
int                       qwen4_session_vision_ready(const Qwen4Session *s){ (void)s; return 0; }
const Qwen4VisionEncoder *qwen4_session_vision(const Qwen4Session *s)      { (void)s; return NULL; }
int64_t                   qwen4_allocated_bytes(const Qwen4Session *s)     { return s ? (64LL * 1024LL * 1024LL) : 0; }
const float              *qwen4_logits(const Qwen4Session *s)              { return s ? s->logits : NULL; }
int                       qwen4_session_fork_state(Qwen4Session *d, const Qwen4Session *s) { (void)d; (void)s; return -1; }

int qwen4_session_load_lora(Qwen4Session *s, const char *p, const char *id, float sc, char *e, size_t eb) {
    (void)s; (void)p; (void)id; (void)sc; snprintf(e, eb, "disabled"); return -1;
}
void        qwen4_session_unload_lora(Qwen4Session *s)             { (void)s; }
const char *qwen4_session_active_lora_id(const Qwen4Session *s)    { (void)s; return NULL; }
const char *qwen4_session_active_lora_path(const Qwen4Session *s)  { (void)s; return NULL; }
float       qwen4_session_active_lora_scale(const Qwen4Session *s) { (void)s; return 1.0f; }

int qwen4_vision_encode_image(const Qwen4VisionEncoder *enc, const char *url, int64_t min_p, int64_t max_p,
                              float **out_embd, Qwen4VisionGrid *out_grid, char *err, size_t err_cap) {
    (void)enc; (void)url; (void)min_p; (void)max_p; (void)out_embd; (void)out_grid;
    snprintf(err, err_cap, "disabled"); return -1;
}
int qwen4_vision_mrope_positions(const int32_t *ids, size_t n_ids, const Qwen4VisionSpan *spans, size_t n_spans,
                                 int64_t start_pos, int32_t *pt, int32_t *ph, int32_t *pw, Qwen4MropePlan *out) {
    (void)ids; (void)n_ids; (void)spans; (void)n_spans; (void)start_pos; (void)pt; (void)ph; (void)pw; (void)out;
    return -1;
}
int  qwen4_prefix_slot_count(const Qwen4Session *s)                      { (void)s; return 0; }
void qwen4_prefix_preserve_resident(Qwen4Session *s)                     { (void)s; }
void qwen4_prefix_save(Qwen4Session *s, const int32_t *t, int n)         { (void)s; (void)t; (void)n; }
int  qwen4_prefix_restore(Qwen4Session *s, const int32_t *t, int n)      { (void)s; (void)t; (void)n; return 0; }
void qwen4_set_prefill_progress_cb(Qwen4Session *s, Qwen4PrefillProgressFn cb, void *ctx) {
    (void)s; (void)cb; (void)ctx;
}

int qwen4_prefill_multimodal(Qwen4Session *s, const int32_t *tokens, const uint8_t *mask,
                             const float *ov, const Qwen4MropePos *mrope, int n_tokens, int compute_last_logits) {
    (void)mask; (void)ov; (void)mrope;
    if (!s || !tokens || n_tokens < 0 || s->pos + n_tokens > s->max_ctx) return -1;
    for (int i = 0; i < n_tokens; i++) s->live_tokens[s->pos++] = tokens[i];
    s->live_len = s->pos;
    if (compute_last_logits && s->pos > 0) mock_compute_logits(s);
    else s->logits_valid_at = -1;
    return 0;
}
int qwen4_prefill(Qwen4Session *s, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    return qwen4_prefill_multimodal(s, tokens, NULL, NULL, NULL, n_tokens, compute_last_logits);
}
int qwen4_step(Qwen4Session *s, int32_t token_id, int compute_logits) {
    return qwen4_prefill(s, &token_id, 1, compute_logits);
}
int qwen4_step_mtp(Qwen4Session *s, int32_t current_token, int draft_k,
                   const Qwen4SampleParams *sp, uint64_t *rng, int32_t *out_acc, int32_t *out_bonus) {
    (void)draft_k; (void)out_acc;
    if (qwen4_step(s, current_token, 1) != 0) return -1;
    *out_bonus = qwen4_sample(s, sp, rng);
    return 0;
}
int32_t qwen4_sample(const Qwen4Session *s, const Qwen4SampleParams *p, uint64_t *rng_state) {
    (void)p; (void)rng_state;
    int best = 0;
    for (int i = 1; i < QWEN4_VOCAB_SIZE; i++) {
        if (s->logits[i] > s->logits[best]) best = i;
    }
    return (int32_t)best;
}

typedef struct {
    ServerState *sv;
    int          lfd;
} ServerRunner;

static void *server_thread_fn(void *arg) {
    ServerRunner *sr = (ServerRunner *)arg;
    q4_server_run_loop(sr->sv, sr->lfd);
    return NULL;
}

static int http_post_json(int port, const char *body, int *out_status, Buf *out_raw) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = htons((uint16_t)port);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        close(fd);
        return -1;
    }
    Buf req = {0};
    buf_addf(&req,
             "POST /v1/chat/completions HTTP/1.1\r\n"
             "Host: 127.0.0.1:%d\r\n"
             "Content-Type: application/json\r\n"
             "Content-Length: %zu\r\n"
             "Connection: close\r\n\r\n%s",
             port, strlen(body), body);
    if (write_all(fd, req.data, req.len) != 0) {
        buf_free(&req);
        close(fd);
        return -1;
    }
    buf_free(&req);

    char tmp[4096];
    ssize_t n = 0;
    while ((n = recv(fd, tmp, sizeof(tmp), 0)) > 0) {
        buf_add(out_raw, tmp, (size_t)n);
    }
    close(fd);
    if (!out_raw->data || sscanf(out_raw->data, "HTTP/%*s %d", out_status) != 1) return -1;
    return 0;
}

static const char *http_body_ptr(const Buf *raw) {
    if (!raw || !raw->data) return "";
    const char *p = strstr(raw->data, "\r\n\r\n");
    return p ? (p + 4) : raw->data;
}

static int count_substr(const char *hay, const char *needle) {
    int c = 0;
    size_t nl = strlen(needle);
    for (const char *p = hay; (p = strstr(p, needle)) != NULL; p += nl) c++;
    return c;
}

int main(void) {
    (void)on_sigint;
    signal(SIGPIPE, SIG_IGN);

    char tmp_dir[] = "/tmp/psionic-qwen4-14785-XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);
    char tik_path[512];
    snprintf(tik_path, sizeof(tik_path), "%s/tiktoken.txt", tmp_dir);
    CHECK(build_synthetic_tiktoken_file(tik_path) == 0);

    char err[256] = {0};
    Qwen4Session *sess = mock_session_create(tik_path, 16384, err, sizeof(err));
    CHECK(sess != NULL);

    ServerState sv;
    CHECK(q4_server_init_state(&sv, sess, tik_path, "qwen4-35b-a3b-14785", 0, 0, NULL, err, sizeof(err)) == 0);

    int port = 0;
    int lfd = q4_server_bind_listen("127.0.0.1", 0, &port);
    CHECK(lfd >= 0 && port > 0);

    ServerRunner runner = { &sv, lfd };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, server_thread_fn, &runner) == 0);

    const char *agent_tools =
        "[{\"type\":\"function\",\"function\":{\"name\":\"agent\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"description\":{\"type\":\"string\"},"
        "\"prompt\":{\"type\":\"string\"}},"
        "\"required\":[\"description\",\"prompt\"]}}}]";

    /* 1. Default (parallel_tool_calls omitted) -> MUST preserve 3/3 parallel tool calls under xml_skip=1 */
    {
        Buf req = {0}, resp = {0};
        buf_addf(&req,
                 "{\"messages\":[{\"role\":\"user\",\"content\":\"spawn three\"}],"
                 "\"tools\":%s,\"max_tokens\":512,\"cache_prompt\":false}",
                 agent_tools);
        int st = 0;
        CHECK(http_post_json(port, req.data, &st, &resp) == 0);
        CHECK(st == 200);
        const char *b = http_body_ptr(&resp);
        int n = count_substr(b, "\"name\":\"agent\"");
        const char *xs = strstr(b, "\"xmlSkippedTokens\":");
        int xskip = xs ? atoi(xs + 19) : 0;
        fprintf(stderr, "[14785] default (parallel_tool_calls omitted): calls=%d xmlSkippedTokens=%d (expected 3, >0)\n", n, xskip);
        CHECK(n == 3);
        CHECK(xskip > 0);
        CHECK(strstr(b, "Explore root") != NULL);
        CHECK(strstr(b, "Explore apps") != NULL);
        CHECK(strstr(b, "Explore packages") != NULL);
        buf_free(&req);
        buf_free(&resp);
    }

    /* 2. Explicit parallel_tool_calls=true -> MUST preserve 3/3 parallel tool calls */
    {
        Buf req = {0}, resp = {0};
        buf_addf(&req,
                 "{\"messages\":[{\"role\":\"user\",\"content\":\"spawn three explicit\"}],"
                 "\"tools\":%s,\"parallel_tool_calls\":true,\"max_tokens\":512,\"cache_prompt\":false}",
                 agent_tools);
        int st = 0;
        CHECK(http_post_json(port, req.data, &st, &resp) == 0);
        CHECK(st == 200);
        const char *b = http_body_ptr(&resp);
        int n = count_substr(b, "\"name\":\"agent\"");
        fprintf(stderr, "[14785] explicit parallel_tool_calls=true: calls=%d (expected 3)\n", n);
        CHECK(n == 3);
        buf_free(&req);
        buf_free(&resp);
    }

    /* 3. Explicit parallel_tool_calls=false -> XML scaffold skip closes deterministically after 1 call */
    {
        Buf req = {0}, resp = {0};
        buf_addf(&req,
                 "{\"messages\":[{\"role\":\"user\",\"content\":\"spawn one\"}],"
                 "\"tools\":%s,\"parallel_tool_calls\":false,\"max_tokens\":512,\"cache_prompt\":false}",
                 agent_tools);
        int st = 0;
        CHECK(http_post_json(port, req.data, &st, &resp) == 0);
        CHECK(st == 200);
        const char *b = http_body_ptr(&resp);
        int n = count_substr(b, "\"name\":\"agent\"");
        fprintf(stderr, "[14785] explicit parallel_tool_calls=false: calls=%d (expected 1)\n", n);
        CHECK(n == 1);
        buf_free(&req);
        buf_free(&resp);
    }

    q4_atomic_store_int(&sv.stop_flag, 1);
    pthread_join(th, NULL);
    q4_sock_close(lfd);
    q4_server_destroy_state(&sv);
    qwen4_session_close(sess);
    unlink(tik_path);
    rmdir(tmp_dir);

    fprintf(stderr, "PASS qwen4_serve_parallel_tc_test\n");
    return 0;
}
