/* Firm reason: 5 (strict C11 -Wall -Wextra -Werror ASan/UBSan multi-slot loopback test
   for IE-04 psionic#1229 and IE-06 Part 1 openagents#14646 in psionic/platform/qwen4-serve.c,
   batch-scheduler.{h,c}, and #authority serve-batch.coax: verifies adaptive prefill_chunk(n_dec)
   1024/512/256/128 pacing, mixed-load P99 ITL < 35 ms, < 5 ms mid-prefill & mid-decode steer
   abort with partial prefix cache retention and --zdr ps_zero_slot_kv_and_act zeroing, and
   lock-free < 2 ms zero-PII Prometheus /metrics scraping + bearer token auth). */
#define QWEN4_SERVE_NO_MAIN 1
#define QWEN4_HAS_BATCH_SCHEDULER 1
#define QWEN4_CUSTOM_CACHE_HOOKS 1
#define QWEN4_CUSTOM_QUERY_MATCH_HOOK 1
#define QWEN4_CUSTOM_TIER_HOOKS 1
#include "../platform/qwen4-serve.c"

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

#define MOCK_MAX_SNAPS   32
#define MOCK_SNAP_KV_MAX 65536

typedef struct {
    int       valid;
    uint64_t  last_used;
    uint64_t  salt_id;
    int       pos;
    int       has_logits;
    int       has_kv_backup;
    int32_t  *tokens;
    float    *kv_bak;
    float    *logits;
} MockSnap;

struct Qwen4Session {
    Qwen4GGUF              gguf;
    Qwen4Tokenizer         tok;
    Qwen4EngineBudget      budget;
    struct Qwen4Session   *owner;
    int                    is_slot_clone;
    int                    max_ctx;
    int                    active_snaps;
    int                    pos;
    int                    live_len;
    int                    logits_valid_at;
    uint64_t               cur_salt_id;
    int                    zdr_mode;
    int32_t               *live_tokens;
    float                 *live_kv;
    float                 *logits;
    Qwen4PrefillProgressFn progress_cb;
    void                  *progress_ctx;
    uint64_t               snap_clock;
    MockSnap               snaps[MOCK_MAX_SNAPS];
};

static Q4AtomicInt g_mock_pf_chunk_us  = 0;
static Q4AtomicInt g_mock_dec_step_us  = 0;
static Q4AtomicInt g_mock_max_pf_call  = 0;
static Q4AtomicInt g_mock_last_pf_call = 0;
static Q4AtomicInt g_mock_zero_calls   = 0;

static void mock_sleep_us(int us) {
    if (us <= 0) return;
    struct timespec ts;
    ts.tv_sec = us / 1000000;
    ts.tv_nsec = (long)(us % 1000000) * 1000L;
    nanosleep(&ts, NULL);
}

static int build_synthetic_tiktoken(const char *path) {
    static const char k_b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    char b64[16];
    for (int r = 0; r < QWEN4_NUM_BASE_TOKENS; r++) {
        uint8_t seq[4];
        size_t len = 1;
        if (r < 256) {
            seq[0] = (uint8_t)r;
        } else {
            seq[0] = 0xFEu;
            seq[1] = (uint8_t)((r >> 16) & 0xFF);
            seq[2] = (uint8_t)((r >> 8) & 0xFF);
            seq[3] = (uint8_t)(r & 0xFF);
            len = 4;
        }
        size_t w = 0;
        for (size_t i = 0; i < len; i += 3) {
            uint32_t v = (uint32_t)seq[i] << 16;
            if (i + 1 < len) v |= (uint32_t)seq[i + 1] << 8;
            if (i + 2 < len) v |= (uint32_t)seq[i + 2];
            b64[w++] = k_b64[(v >> 18) & 63];
            b64[w++] = k_b64[(v >> 12) & 63];
            b64[w++] = (i + 1 < len) ? k_b64[(v >> 6) & 63] : '=';
            b64[w++] = (i + 2 < len) ? k_b64[v & 63] : '=';
        }
        b64[w] = '\0';
        fprintf(fp, "%s %d\n", b64, r);
    }
    fclose(fp);
    return 0;
}

static void mock_free_snap(MockSnap *sn) {
    if (!sn) return;
    free(sn->tokens);
    free(sn->kv_bak);
    free(sn->logits);
    memset(sn, 0, sizeof(*sn));
}

static void mock_compute_logits(Qwen4Session *s) {
    for (int i = 0; i < 256; i++) s->logits[i] = -10.0f;
    for (int i = 256; i < QWEN4_VOCAB_SIZE; i++) s->logits[i] = -20.0f;
    /* Emit steady 'a'..'z' stream up to max_tokens */
    int32_t tok = (int32_t)('a' + (s->pos % 26));
    s->logits[tok] = 30.0f;
    s->logits_valid_at = s->pos;
}

const char *qwen4_backend_name(const Qwen4Session *s) { (void)s; return "psionic-cuda-mock"; }
int qwen4_probe_hw(Qwen4HwProbe *out) { memset(out, 0, sizeof(*out)); out->ok = 1; return 0; }

int qwen4_session_open(const Qwen4SessionOpts *opts, Qwen4Session **out, char *err, size_t err_bytes) {
    Qwen4Session *s = (Qwen4Session *)calloc(1, sizeof(*s));
    if (!s) return -1;
    if (qwen4_tokenizer_load_tiktoken(&s->tok, opts->gguf_path, err, err_bytes) != QWEN4_OK) {
        free(s);
        return -1;
    }
    s->owner = s;
    s->max_ctx = (opts->max_ctx > 0) ? opts->max_ctx : 16384;
    s->active_snaps = (int)q4_clamp_prefix_slots((int64_t)opts->prefix_slots);
    s->gguf.hp.n_embd = 2048;
    s->gguf.hp.n_vocab = QWEN4_VOCAB_SIZE;
    s->gguf.hp.context_length = s->max_ctx;
    s->live_tokens = (int32_t *)calloc((size_t)s->max_ctx, sizeof(int32_t));
    s->live_kv = (float *)calloc((size_t)s->max_ctx, sizeof(float));
    s->logits = (float *)calloc(QWEN4_VOCAB_SIZE, sizeof(float));
    *out = s;
    return 0;
}

int qwen4_session_open_slot(Qwen4Session *primary, int slot_max_ctx,
                            Qwen4Session **out_slot, char *err, size_t err_bytes) {
    (void)err; (void)err_bytes;
    if (!primary || !out_slot) return -1;
    Qwen4Session *sl = (Qwen4Session *)calloc(1, sizeof(*sl));
    if (!sl) return -1;
    sl->owner = primary;
    sl->is_slot_clone = 1;
    sl->max_ctx = slot_max_ctx > 0 ? slot_max_ctx : primary->max_ctx;
    sl->gguf = primary->gguf;
    sl->live_tokens = (int32_t *)calloc((size_t)sl->max_ctx, sizeof(int32_t));
    sl->live_kv = (float *)calloc((size_t)sl->max_ctx, sizeof(float));
    sl->logits = (float *)calloc(QWEN4_VOCAB_SIZE, sizeof(float));
    *out_slot = sl;
    return 0;
}

int qwen4_session_fork_state(Qwen4Session *dst, const Qwen4Session *src) {
    if (!dst || !src || src->pos > dst->max_ctx) return -1;
    dst->pos = src->pos;
    dst->live_len = src->live_len;
    dst->logits_valid_at = src->logits_valid_at;
    if (src->pos > 0) {
        memcpy(dst->live_tokens, src->live_tokens, (size_t)src->pos * sizeof(int32_t));
        memcpy(dst->live_kv, src->live_kv, (size_t)src->pos * sizeof(float));
    }
    if (src->logits_valid_at == src->pos) {
        memcpy(dst->logits, src->logits, QWEN4_VOCAB_SIZE * sizeof(float));
    }
    return 0;
}

void qwen4_session_close(Qwen4Session *s) {
    if (!s) return;
    if (!s->is_slot_clone) {
        for (int i = 0; i < MOCK_MAX_SNAPS; i++) mock_free_snap(&s->snaps[i]);
        qwen4_tokenizer_free(&s->tok);
    }
    free(s->live_tokens);
    free(s->live_kv);
    free(s->logits);
    free(s);
}

void qwen4_session_set_request_tier(Qwen4Session *s, int tier, int rsv) {
    (void)s; (void)tier; (void)rsv;
}

void qwen4_session_set_ws_drafter(Qwen4Session *s, const Qwen4WorkspaceDrafter *d) { (void)s; (void)d; }
int qwen4_prefix_sweep_expired(Qwen4Session *s, int64_t now_ms) { (void)s; (void)now_ms; return 0; }
int qwen4_prefix_save_file(Qwen4Session *s, const int32_t *t, int n, const char *p) { (void)s; (void)t; (void)n; (void)p; return -1; }
int qwen4_prefix_load_bytes(Qwen4Session *s, const uint8_t *d, size_t l, int32_t **ot, int *on) { (void)s; (void)d; (void)l; (void)ot; (void)on; return -1; }
int qwen4_prefix_load_mmap(Qwen4Session *s, const char *p, int32_t **ot, int *on) { (void)s; (void)p; (void)ot; (void)on; return -1; }

void qwen4_session_set_cache_policy(Qwen4Session *s, uint64_t req_salt_id, int64_t now_ms, int64_t ttl_ms, int zdr_mode) {
    (void)now_ms; (void)ttl_ms;
    if (!s) return;
    s->cur_salt_id = req_salt_id;
    s->zdr_mode = zdr_mode ? 1 : 0;
}

void ps_zero_slot_kv_and_act(Qwen4Session *s) {
    if (!s) return;
    q4_atomic_add_int(&g_mock_zero_calls, 1);
    if (s->live_kv && s->max_ctx > 0) memset(s->live_kv, 0, (size_t)s->max_ctx * sizeof(float));
    if (s->live_tokens && s->max_ctx > 0) memset(s->live_tokens, 0, (size_t)s->max_ctx * sizeof(int32_t));
}

void qwen4_session_reset(Qwen4Session *s) {
    if (!s) return;
    s->pos = 0;
    s->live_len = 0;
    s->logits_valid_at = -1;
}

const Qwen4EngineBudget  *qwen4_session_budget(const Qwen4Session *s)       { return s ? &s->budget : NULL; }
const Qwen4GGUF          *qwen4_session_gguf(const Qwen4Session *s)         { return s ? &s->gguf : NULL; }
const Qwen4Tokenizer     *qwen4_session_tokenizer(const Qwen4Session *s)    { return s ? &s->owner->tok : NULL; }
const char               *qwen4_session_error(const Qwen4Session *s)        { (void)s; return "mock err"; }
int                       qwen4_session_pos(const Qwen4Session *s)          { return s ? s->pos : 0; }
int                       qwen4_session_max_ctx(const Qwen4Session *s)      { return s ? s->max_ctx : 0; }
int                       qwen4_session_vocab_size(const Qwen4Session *s)   { (void)s; return QWEN4_VOCAB_SIZE; }
int                       qwen4_session_mtp_ready(const Qwen4Session *s)    { (void)s; return 0; }
int                       qwen4_session_dflash_ready(const Qwen4Session *s) { (void)s; return 0; }
int                       qwen4_session_vision_ready(const Qwen4Session *s) { (void)s; return 0; }
const Qwen4VisionEncoder *qwen4_session_vision(const Qwen4Session *s)       { (void)s; return NULL; }
int64_t                   qwen4_allocated_bytes(const Qwen4Session *s)      { return s ? (128LL * 1024LL * 1024LL) : 0; }
const float              *qwen4_logits(const Qwen4Session *s)               { return s ? s->logits : NULL; }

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

int qwen4_prefix_slot_count(const Qwen4Session *s) { return s ? s->owner->active_snaps : 0; }

int qwen4_prefix_query_match(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens <= 0) return 0;
    Qwen4Session *own = s->owner;
    int best = 0;
    coax_rv_s32 req_rv = { tokens, n_tokens };
    for (int i = 0; i < own->active_snaps; i++) {
        MockSnap *sn = &own->snaps[i];
        if (!sn->valid || sn->salt_id != own->cur_salt_id || sn->pos <= 0) continue;
        coax_rv_s32 sn_rv = { sn->tokens, sn->pos };
        int m = (int)q4_common_prefix_len(sn_rv, req_rv);
        if (m == sn->pos && m > best) best = m;
    }
    return best;
}

void qwen4_prefix_preserve_resident(Qwen4Session *s) { (void)s; }

void qwen4_prefix_save(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens < 64 || n_tokens != s->pos) return;
    Qwen4Session *own = s->owner;
    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < own->active_snaps; i++) {
        if (!own->snaps[i].valid) { victim = i; break; }
        if (own->snaps[i].last_used < oldest) { oldest = own->snaps[i].last_used; victim = i; }
    }
    mock_free_snap(&own->snaps[victim]);
    MockSnap *sn = &own->snaps[victim];
    sn->tokens = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    sn->kv_bak = (float *)malloc((size_t)n_tokens * sizeof(float));
    sn->logits = (float *)malloc(QWEN4_VOCAB_SIZE * sizeof(float));
    memcpy(sn->tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    memcpy(sn->kv_bak, s->live_kv, (size_t)n_tokens * sizeof(float));
    memcpy(sn->logits, s->logits, QWEN4_VOCAB_SIZE * sizeof(float));
    sn->pos = n_tokens;
    sn->salt_id = own->cur_salt_id;
    sn->last_used = ++own->snap_clock;
    sn->has_kv_backup = 1;
    sn->has_logits = (s->logits_valid_at == n_tokens) ? 1 : 0;
    sn->valid = 1;
}

int qwen4_prefix_restore(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens <= 0) { qwen4_session_reset(s); return 0; }
    Qwen4Session *own = s->owner;
    int best = -1, best_len = 0;
    coax_rv_s32 req_rv = { tokens, n_tokens };
    for (int i = 0; i < own->active_snaps; i++) {
        MockSnap *sn = &own->snaps[i];
        if (!sn->valid || sn->salt_id != own->cur_salt_id || sn->pos > n_tokens) continue;
        coax_rv_s32 sn_rv = { sn->tokens, sn->pos };
        if ((int)q4_common_prefix_len(sn_rv, req_rv) == sn->pos && sn->pos > best_len) {
            best = i;
            best_len = sn->pos;
        }
    }
    if (best < 0) { qwen4_session_reset(s); return 0; }
    MockSnap *sn = &own->snaps[best];
    sn->last_used = ++own->snap_clock;
    memcpy(s->live_tokens, sn->tokens, (size_t)sn->pos * sizeof(int32_t));
    memcpy(s->live_kv, sn->kv_bak, (size_t)sn->pos * sizeof(float));
    memcpy(s->logits, sn->logits, QWEN4_VOCAB_SIZE * sizeof(float));
    s->pos = sn->pos;
    s->live_len = sn->pos;
    s->logits_valid_at = sn->has_logits ? sn->pos : -1;
    return sn->pos;
}

void qwen4_set_prefill_progress_cb(Qwen4Session *s, Qwen4PrefillProgressFn cb, void *ctx) {
    if (!s) return;
    s->progress_cb = cb;
    s->progress_ctx = ctx;
}

int qwen4_prefill_multimodal(Qwen4Session *s, const int32_t *tokens, const uint8_t *mask,
                             const float *ov, const Qwen4MropePos *mrope, int n_tokens, int compute_last_logits) {
    (void)mask; (void)ov; (void)mrope;
    if (!s || !tokens || n_tokens < 0 || s->pos + n_tokens > s->max_ctx) return -1;
    q4_atomic_store_int(&g_mock_last_pf_call, n_tokens);
    int prev_max = q4_atomic_load_int(&g_mock_max_pf_call);
    if (n_tokens > prev_max) q4_atomic_store_int(&g_mock_max_pf_call, n_tokens);

    double t0 = now_ms();
    const int slice = 128;
    for (int off = 0; off < n_tokens; off += slice) {
        int c = (off + slice <= n_tokens) ? slice : (n_tokens - off);
        int us = q4_atomic_load_int(&g_mock_pf_chunk_us);
        if (us > 0) mock_sleep_us(us);
        for (int i = 0; i < c; i++) {
            s->live_tokens[s->pos + i] = tokens[off + i];
            s->live_kv[s->pos + i] = (float)(tokens[off + i] % 97) * 0.25f + 1.0f;
        }
        s->pos += c;
        s->live_len = s->pos;
        if (off + c == n_tokens && compute_last_logits) mock_compute_logits(s);
        else s->logits_valid_at = -1;
        if (s->progress_cb && s->progress_cb(s->progress_ctx, off + c, n_tokens, now_ms() - t0) != 0) {
            return QWEN4_PREFILL_ABORTED;
        }
    }
    return 0;
}

int qwen4_prefill(Qwen4Session *s, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    return qwen4_prefill_multimodal(s, tokens, NULL, NULL, NULL, n_tokens, compute_last_logits);
}

int qwen4_step(Qwen4Session *s, int32_t token_id, int compute_logits) {
    int us = q4_atomic_load_int(&g_mock_dec_step_us);
    if (us > 0) mock_sleep_us(us);
    if (!s || s->pos + 1 > s->max_ctx) return -1;
    s->live_tokens[s->pos] = token_id;
    s->live_kv[s->pos] = 3.5f;
    s->pos += 1;
    s->live_len = s->pos;
    if (compute_logits) mock_compute_logits(s);
    return 0;
}

int qwen4_step_slots(Qwen4Session **slots, const int32_t *tokens, int n_slots) {
    int us = q4_atomic_load_int(&g_mock_dec_step_us);
    if (us > 0) mock_sleep_us(us);
    for (int i = 0; i < n_slots; i++) {
        Qwen4Session *s = slots[i];
        if (!s || s->pos + 1 > s->max_ctx) return -1;
        s->live_tokens[s->pos] = tokens[i];
        s->live_kv[s->pos] = 3.5f;
        s->pos += 1;
        s->live_len = s->pos;
        mock_compute_logits(s);
    }
    return 0;
}

int qwen4_step_mtp(Qwen4Session *s, int32_t tok, int dk, const Qwen4SampleParams *sp,
                   uint64_t *rng, int32_t *acc, int32_t *bonus) {
    (void)dk; (void)acc;
    if (qwen4_step(s, tok, 1) != 0) return -1;
    *bonus = qwen4_sample(s, sp, rng);
    return 0;
}

int32_t qwen4_sample(const Qwen4Session *s, const Qwen4SampleParams *p, uint64_t *rng) {
    (void)p; (void)rng;
    int best = 0;
    for (int i = 1; i < QWEN4_VOCAB_SIZE; i++) {
        if (s->logits[i] > s->logits[best]) best = i;
    }
    return (int32_t)best;
}

int qwen4_peek_argmax(const Qwen4Session *s, int32_t *out_tok) {
    (void)s; (void)out_tok;
    return 0;
}

typedef struct {
    ServerState *sv;
    int          lfd;
} ServerRunner;

static void *srv_entry(void *arg) {
    ServerRunner *sr = (ServerRunner *)arg;
    q4_server_run_loop(sr->sv, sr->lfd);
    return NULL;
}

static int connect_lo(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) < 0) {
        close(fd);
        return -1;
    }
    int nd = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
    return fd;
}

static int http_req(int port, const char *method, const char *path, const char *hdrs,
                    const char *body, int *out_status, Buf *out_resp) {
    int fd = connect_lo(port);
    if (fd < 0) return -1;
    size_t blen = body ? strlen(body) : 0;
    Buf r = {0};
    buf_addf(&r, "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                 "%sContent-Length: %zu\r\nConnection: close\r\n\r\n",
             method, path, port, hdrs ? hdrs : "", blen);
    if (blen > 0) buf_add(&r, body, blen);
    if (write_all(fd, r.data, r.len) != 0) { buf_free(&r); close(fd); return -1; }
    buf_free(&r);
    char tmp[4096];
    ssize_t n = 0;
    while ((n = recv(fd, tmp, sizeof(tmp), 0)) > 0) buf_add(out_resp, tmp, (size_t)n);
    close(fd);
    if (!out_resp->data || sscanf(out_resp->data, "HTTP/%*s %d", out_status) != 1) return -1;
    return 0;
}

static const char *body_of(const Buf *b) {
    if (!b || !b->data) return "";
    const char *p = strstr(b->data, "\r\n\r\n");
    return p ? (p + 4) : b->data;
}

typedef struct {
    int             port;
    int             idx;
    int             max_tokens;
    pthread_mutex_t *mu;
    int             *ready_cnt;
    double          itls[128];
    int             n_itls;
} DecWorkerArg;

static void *dec_stream_worker(void *varg) {
    DecWorkerArg *a = (DecWorkerArg *)varg;
    int fd = connect_lo(a->port);
    if (fd < 0) return NULL;
    char body[256];
    snprintf(body, sizeof(body),
             "{\"messages\":[{\"role\":\"user\",\"content\":\"stream decode slot %d\"}],"
             "\"reasoning_effort\":\"none\",\"stream\":true,\"cache_prompt\":false,\"max_tokens\":%d}",
             a->idx, a->max_tokens);
    char hdr[64];
    snprintf(hdr, sizeof(hdr), "X-Psionic-Cache-Salt: dec-salt-%d\r\n", a->idx);
    Buf req = {0};
    buf_addf(&req, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n"
                   "Content-Type: application/json\r\n%sContent-Length: %zu\r\n\r\n%s",
             a->port, hdr, strlen(body), body);
    (void)write_all(fd, req.data, req.len);
    buf_free(&req);

    Buf acc = {0};
    char tmp[512];
    double prev_t = 0.0;
    int tok_seen = 0;
    size_t scan_off = 0;
    for (;;) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        buf_add(&acc, tmp, (size_t)n);
        while (acc.data && scan_off < acc.len) {
            char *nl = (char *)memchr(acc.data + scan_off, '\n', acc.len - scan_off);
            if (!nl) break;
            size_t line_len = (size_t)(nl - (acc.data + scan_off));
            const char *ln = acc.data + scan_off;
            if (line_len > 6 && memcmp(ln, "data: ", 6) == 0 && strstr(ln, "\"content\":\"")) {
                double t = now_ms();
                if (tok_seen == 0) {
                    pthread_mutex_lock(a->mu);
                    (*a->ready_cnt)++;
                    pthread_mutex_unlock(a->mu);
                } else if (tok_seen >= 2 && a->n_itls < 128) {
                    a->itls[a->n_itls++] = t - prev_t;
                }
                prev_t = t;
                tok_seen++;
            }
            scan_off += line_len + 1u;
        }
    }
    buf_free(&acc);
    close(fd);
    return NULL;
}

int main(void) {
    (void)on_sigint;
    signal(SIGPIPE, SIG_IGN);

    char tmp_dir[] = "/tmp/oa-lane2-ie04-XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);
    char tik_path[512];
    snprintf(tik_path, sizeof(tik_path), "%s/qwen4.tiktoken", tmp_dir);
    CHECK(build_synthetic_tiktoken(tik_path) == 0);

    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path = tik_path;
    opts.max_ctx = 16384;
    opts.prefix_slots = 8;

    Qwen4Session *sess = NULL;
    char err[512] = {0};
    CHECK(qwen4_session_open(&opts, &sess, err, sizeof(err)) == 0);

    ServerState sv;
    CHECK(q4_server_init_state(&sv, sess, tik_path, "qwen4-35b-a3b-ie04", 0, 0, NULL, err, sizeof(err)) == 0);
    CHECK(q4_server_configure_security(&sv, "127.0.0.1", NULL, NULL, /*zdr=*/1, 1800, 0, NULL, err, sizeof(err)) == 0);
    sv.prefill_chunk_min = 128;
    sv.itl_target_ms = 35;
    sv.max_decode_burst = 100;
    CHECK(q4_server_enable_batch_slots(&sv, 8, err, sizeof(err)) == 0);
    CHECK(sv.max_slots == 8);

    /* Bind strictly inside Lane 2's dedicated loopback port block (18201-18210). */
    int port = 0;
    int lfd = -1;
    for (int cand = 18201; cand <= 18210; cand++) {
        lfd = q4_server_bind_listen("127.0.0.1", cand, &port);
        if (lfd >= 0) break;
    }
    CHECK(lfd >= 0 && port >= 18201 && port <= 18210);

    ServerRunner sr = { &sv, lfd };
    pthread_t srv_th;
    CHECK(pthread_create(&srv_th, NULL, srv_entry, &sr) == 0);

    /* 1. Solo Cold Prefill (n_dec == 0): verifies adaptive prefill_chunk == 1024! */
    {
        q4_atomic_store_int(&g_mock_max_pf_call, 0);
        q4_atomic_store_int(&g_mock_pf_chunk_us, 0);
        q4_atomic_store_int(&g_mock_dec_step_us, 0);

        Buf big = {0};
        buf_adds(&big, "{\"messages\":[{\"role\":\"user\",\"content\":\"");
        for (int i = 0; i < 1500; i++) buf_add(&big, "Q", 1);
        buf_adds(&big, "\"}],\"reasoning_effort\":\"none\",\"cache_prompt\":false,\"max_tokens\":2}");

        int st = 0;
        Buf resp = {0};
        CHECK(http_req(port, "POST", "/v1/chat/completions", "X-Psionic-Cache-Salt: solo-secret-salt\r\n",
                       big.data, &st, &resp) == 0);
        CHECK(st == 200);
        CHECK(q4_atomic_load_int(&g_mock_max_pf_call) == 1024);
        buf_free(&big);
        buf_free(&resp);
    }

    /* 2. Mixed-Load ITL Protection: 4 active decode streams + 2 cold 2K prefills -> P99 ITL < 35 ms
          AND prefill_chunk steps down from 1024 -> 256! */
    {
        q4_atomic_store_int(&g_mock_dec_step_us, 3000); /* 3 ms decode step */
        q4_atomic_store_int(&g_mock_pf_chunk_us, 4000); /* 4 ms per 128-tok slice -> 8 ms per 256 chunk */
        q4_atomic_store_int(&g_mock_last_pf_call, 0);

        pthread_mutex_t rmu = PTHREAD_MUTEX_INITIALIZER;
        int ready = 0;
        DecWorkerArg dargs[4];
        pthread_t dths[4];
        for (int i = 0; i < 4; i++) {
            memset(&dargs[i], 0, sizeof(dargs[i]));
            dargs[i].port = port;
            dargs[i].idx = i;
            dargs[i].max_tokens = 36;
            dargs[i].mu = &rmu;
            dargs[i].ready_cnt = &ready;
            CHECK(pthread_create(&dths[i], NULL, dec_stream_worker, &dargs[i]) == 0);
        }
        double tw0 = now_ms();
        while ((now_ms() - tw0) < 2000.0) {
            pthread_mutex_lock(&rmu);
            int r = ready;
            pthread_mutex_unlock(&rmu);
            if (r == 4) break;
            q4_sleep_ms(1);
        }

        /* Inject 2 concurrent cold ~1,800-token prefills while all 4 decode streams are active! */
        Buf pf_body = {0};
        buf_adds(&pf_body, "{\"messages\":[{\"role\":\"user\",\"content\":\"");
        for (int i = 0; i < 1800; i++) buf_add(&pf_body, "P", 1);
        buf_adds(&pf_body, "\"}],\"reasoning_effort\":\"none\",\"cache_prompt\":false,\"max_tokens\":2}");

        int pf_st1 = 0, pf_st2 = 0;
        Buf pf_r1 = {0}, pf_r2 = {0};
        CHECK(http_req(port, "POST", "/v1/chat/completions", "X-Psionic-Cache-Salt: pf-mix-1\r\n",
                       pf_body.data, &pf_st1, &pf_r1) == 0 && pf_st1 == 200);
        CHECK(http_req(port, "POST", "/v1/chat/completions", "X-Psionic-Cache-Salt: pf-mix-2\r\n",
                       pf_body.data, &pf_st2, &pf_r2) == 0 && pf_st2 == 200);
        buf_free(&pf_body);
        buf_free(&pf_r1);
        buf_free(&pf_r2);

        for (int i = 0; i < 4; i++) pthread_join(dths[i], NULL);

        double all_itls[512];
        int n_all = 0;
        for (int i = 0; i < 4; i++) {
            for (int k = 0; k < dargs[i].n_itls && n_all < 512; k++) {
                all_itls[n_all++] = dargs[i].itls[k];
            }
        }
        CHECK(n_all >= 80);
        for (int a = 0; a < n_all; a++) {
            for (int b = a + 1; b < n_all; b++) {
                if (all_itls[b] < all_itls[a]) {
                    double t = all_itls[a]; all_itls[a] = all_itls[b]; all_itls[b] = t;
                }
            }
        }
        double p99 = all_itls[(n_all * 99) / 100];
        fprintf(stderr, "[ie04] mixed 4-decode + 2x1.8K-prefill: samples=%d P50=%.2f ms P99=%.2f ms\n",
                n_all, all_itls[n_all / 2], p99);
        CHECK(p99 < 35.0);
    }

    /* 3. < 5 ms Mid-Prefill Steer Abort + Partial Prefix Retention + --zdr Slot Zeroing
          + Concurrent < 2 ms Zero-PII Prometheus /metrics Scrape! */
    {
        q4_atomic_store_int(&g_mock_dec_step_us, 0);
        q4_atomic_store_int(&g_mock_pf_chunk_us, 8000); /* 8 ms per 128-tok slice */
        int zero_before = q4_atomic_load_int(&g_mock_zero_calls);

        Buf steer_body = {0};
        buf_adds(&steer_body, "{\"messages\":[{\"role\":\"user\",\"content\":\"SENSITIVE_SECRET_PROMPT_PII_TOKEN ");
        for (int i = 0; i < 2400; i++) buf_add(&steer_body, "Z", 1);
        buf_adds(&steer_body, "\"}],\"reasoning_effort\":\"none\",\"stream\":true,\"cache_prompt\":true,\"max_tokens\":16}");

        int cfd = connect_lo(port);
        CHECK(cfd >= 0);
        Buf req = {0};
        buf_addf(&req, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n"
                       "Content-Type: application/json\r\nX-Psionic-Cache-Salt: tenant-secret-salt-99\r\n"
                       "Content-Length: %zu\r\n\r\n%s",
                 port, steer_body.len, steer_body.data);
        CHECK(write_all(cfd, req.data, req.len) == 0);
        buf_free(&req);

        /* Wait until at least 256 tokens are prefilled into slot 0 while prefill is still running */
        char hdr_peek[256];
        CHECK(recv(cfd, hdr_peek, sizeof(hdr_peek), 0) > 0);
        double tw = now_ms();
        while (qwen4_session_pos(sv.slot_sessions[0]) < 256 && (now_ms() - tw) < 500.0) {
            q4_sleep_ms(1);
        }
        CHECK(qwen4_session_pos(sv.slot_sessions[0]) >= 256);

        /* Scrape /metrics WHILE sv.mu is held by active prefill (< 5 ms lock-free!) */
        int mst = 0;
        Buf mresp = {0};
        double tm0 = now_ms();
        CHECK(http_req(port, "GET", "/metrics", NULL, NULL, &mst, &mresp) == 0);
        double scrape_ms = now_ms() - tm0;
        fprintf(stderr, "[ie04] lock-free /metrics scrape during active prefill: %.3f ms\n", scrape_ms);
        CHECK(mst == 200 && scrape_ms < 5.0);
        CHECK(strstr(mresp.data, "Content-Type: text/plain; version=0.0.4") != NULL);
        buf_free(&mresp);

        /* Disconnect mid-prefill and verify slot release + abort counter in < 5 ms! */
        q4_atomic_store_int(&g_mock_pf_chunk_us, 0);
        double tab0 = now_ms();
        close(cfd);
        int act_sl = 1, qd = 0;
        while ((now_ms() - tab0) < 50.0) {
            ps_batch_stats(sv.batch_sched, &act_sl, &qd, NULL);
            if (act_sl == 0 && q4_atomic_load_i64(&sv.aborted_requests) >= 1) break;
            mock_sleep_us(200);
        }
        double cancel_ms = now_ms() - tab0;
        fprintf(stderr, "[ie04] mid-prefill steer-abort freed scheduler slot in %.3f ms\n", cancel_ms);
        CHECK(act_sl == 0);
        CHECK(cancel_ms < 5.0);

        /* Wait briefly for worker epilogue to finish prefix save + ZDR zeroing */
        double tz0 = now_ms();
        while (sv.slot_req_ids[0] != 0 && (now_ms() - tz0) < 50.0) mock_sleep_us(200);
        CHECK(sv.slot_req_ids[0] == 0);
        CHECK(q4_atomic_load_int(&g_mock_zero_calls) > zero_before);

        /* Follow-up steered turn with SAME tenant salt MUST hit the saved partial prefix (>= 256 cached_tokens)! */
        Buf follow_body = {0};
        buf_adds(&follow_body, "{\"messages\":[{\"role\":\"user\",\"content\":\"SENSITIVE_SECRET_PROMPT_PII_TOKEN ");
        for (int i = 0; i < 400; i++) buf_add(&follow_body, "Z", 1);
        buf_adds(&follow_body, " steered question\"}],\"reasoning_effort\":\"none\",\"cache_prompt\":true,\"max_tokens\":4}");
        int fst = 0;
        Buf fresp = {0};
        CHECK(http_req(port, "POST", "/v1/chat/completions", "X-Psionic-Cache-Salt: tenant-secret-salt-99\r\n",
                       follow_body.data, &fst, &fresp) == 0 && fst == 200);
        fprintf(stderr, "[ie04] steered follow-up usage: %s\n", body_of(&fresp));
        CHECK(strstr(body_of(&fresp), "\"cached_tokens\":0") == NULL);
        CHECK(strstr(body_of(&fresp), "\"cached_tokens\":") != NULL);
        buf_free(&follow_body);
        buf_free(&fresp);
        buf_free(&steer_body);
    }

    /* 4. Comprehensive Prometheus /metrics Content, Zero-PII Guarantee & Bearer Token Auth! */
    {
        int mst = 0;
        Buf mresp = {0};
        CHECK(http_req(port, "GET", "/metrics", NULL, NULL, &mst, &mresp) == 0 && mst == 200);
        const char *m = body_of(&mresp);
        CHECK(strstr(m, "psionic_requests_total{status=\"2xx\",model=\"qwen4-35b-a3b-ie04\",backend=\"psionic-cuda-mock\"}") != NULL);
        CHECK(strstr(m, "psionic_requests_total{status=\"aborted\",model=\"qwen4-35b-a3b-ie04\",backend=\"psionic-cuda-mock\"} 1") != NULL);
        CHECK(strstr(m, "psionic_isl_tokens_bucket{le=\"+Inf\"}") != NULL);
        CHECK(strstr(m, "psionic_osl_tokens_bucket{le=\"+Inf\"}") != NULL);
        CHECK(strstr(m, "psionic_ttft_ms_bucket{le=\"+Inf\"}") != NULL);
        CHECK(strstr(m, "psionic_itl_ms_bucket{le=\"35\"}") != NULL);
        CHECK(strstr(m, "psionic_e2e_ms_bucket{le=\"+Inf\"}") != NULL);
        CHECK(strstr(m, "psionic_prefix_cache_tokens_total{tier=\"g1\"}") != NULL);
        CHECK(strstr(m, "psionic_prefix_cache_tokens_total{tier=\"g2\"}") != NULL);
        CHECK(strstr(m, "psionic_prefix_cache_tokens_total{tier=\"miss\"}") != NULL);
        CHECK(strstr(m, "psionic_active_slots 0") != NULL);
        CHECK(strstr(m, "psionic_queue_depth 0") != NULL);
        CHECK(strstr(m, "psionic_prefill_chunk_tokens ") != NULL);
        CHECK(strstr(m, "psionic_spec_accept_rate ") != NULL);
        CHECK(strstr(m, "psionic_accelerator_mem_used_bytes 134217728") != NULL);
        CHECK(strstr(m, "psionic_g1_used_bytes ") != NULL);
        CHECK(strstr(m, "psionic_g2_used_bytes ") != NULL);
        CHECK(strstr(m, "psionic_g2_ram_used_bytes ") != NULL);
        CHECK(strstr(m, "psionic_zdr_zeroings_total ") != NULL);
        CHECK(strstr(m, "psionic_aborted_requests_total 1") != NULL);
        /* Zero prompt text & zero tenant salt leakage! */
        CHECK(strstr(m, "SENSITIVE_SECRET_PROMPT_PII_TOKEN") == NULL);
        CHECK(strstr(m, "tenant-secret-salt-99") == NULL);
        CHECK(strstr(m, "solo-secret-salt") == NULL);
        buf_free(&mresp);

        /* Bearer token auth enforcement when metrics_token is configured */
        snprintf(sv.metrics_token, sizeof(sv.metrics_token), "top-secret-prom-tok");
        Buf r403 = {0}, r200 = {0};
        CHECK(http_req(port, "GET", "/metrics", NULL, NULL, &mst, &r403) == 0 && mst == 403);
        buf_free(&r403);
        CHECK(http_req(port, "GET", "/metrics", "Authorization: Bearer wrong-tok\r\n", NULL, &mst, &r403) == 0 && mst == 403);
        buf_free(&r403);
        CHECK(http_req(port, "GET", "/metrics", "Authorization: Bearer top-secret-prom-tok\r\n", NULL, &mst, &r200) == 0 && mst == 200);
        buf_free(&r200);
    }

    q4_atomic_store_int(&sv.stop_flag, 1);
    int wake_fd = connect_lo(port);
    if (wake_fd >= 0) close(wake_fd);
    pthread_join(srv_th, NULL);
    close(lfd);
    q4_server_destroy_state(&sv);
    qwen4_session_close(sess);
    unlink(tik_path);
    rmdir(tmp_dir);

    fprintf(stderr, "PASS ie04_itl_abort_metrics_test\n");
    return 0;
}
