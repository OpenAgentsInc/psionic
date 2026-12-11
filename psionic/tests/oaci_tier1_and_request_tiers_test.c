/* Firm reason: 5 (strict C11 -Wall -Wextra -Werror ASan/UBSan loopback E2E test for
   OpenAgentsInc/psionic#1213 Slice 1: OACI v1 Tier 1 confidential inference over live HTTP
   (/v1/oaci/keys & /v1/oaci/chat/completions), 14-step fail-closed admission, padded response
   frames + P-256 signed blind_usage, ps_zero_slot_kv_and_act 0-byte residue verification,
   owner-first Request Tiers LOCAL > TRUSTED > MESH, 16:1 aging, local_kv_reserve_percent,
   tier-ordered eviction, and cross-scope/cross-tier/@private L1 & PSQ4ENC3 cache isolation). */
#define QWEN4_SERVE_NO_MAIN 1
#define QWEN4_CUSTOM_CACHE_HOOKS 1
#define QWEN4_CUSTOM_TIER_HOOKS 1
#define PSIONIC_HAS_OACI_COAX 1
#include "batch-coax.h"
#include "../platform/qwen4-serve.c"

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

/* ---- Deterministic Mock Qwen4Session with Canary GPU/Recurrent/KV/Scratch Buffers ---- */

#define MOCK_MAX_SNAPS    64
#define MOCK_GDN_SSM_N    256
#define MOCK_GDN_CONV_N   128
#define MOCK_PLE_CONV_N   128
#define MOCK_MTP_H_N      128
#define MOCK_SCRATCH_N    256

typedef struct {
    int       valid;
    uint64_t  last_used;
    uint64_t  salt_id;
    int64_t   expires_at_ms;
    int       request_tier;
    int       pos;
    int       has_logits;
    int       has_kv_backup;
    int32_t  *tokens;
    float    *kv_bak;
    float    *logits;
} MockSnap;

struct Qwen4Session {
    Qwen4GGUF         gguf;
    Qwen4Tokenizer    tok;
    Qwen4EngineBudget budget;
    int               max_ctx;
    int               active_snaps;
    int               pos;
    int               logits_valid_at;
    int32_t          *live_tokens;
    int               live_len;
    float            *live_kv;
    float             gdn_ssm[MOCK_GDN_SSM_N];
    float             gdn_conv[MOCK_GDN_CONV_N];
    float             ple_conv[MOCK_PLE_CONV_N];
    float             mtp_h_nextn[MOCK_MTP_H_N];
    float             scratch_act[MOCK_SCRATCH_N];
    float            *logits;

    uint64_t          snap_clock;
    uint64_t          cur_salt_id;
    uint64_t          live_salt_id;
    int64_t           cur_now_ms;
    int64_t           cache_ttl_ms;
    int               zdr_mode;
    int               cur_request_tier;
    int               local_kv_reserve_percent;
    int               zero_epilogue_calls;
    MockSnap          snaps[MOCK_MAX_SNAPS];
};

static int build_synthetic_tiktoken_file(const char *path) {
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

static void mock_free_snap(MockSnap *sn, int zeroize) {
    if (!sn) return;
    if (zeroize) {
        if (sn->tokens && sn->pos > 0) psionic_secure_zero(sn->tokens, (size_t)sn->pos * sizeof(int32_t));
        if (sn->kv_bak && sn->pos > 0) psionic_secure_zero(sn->kv_bak, (size_t)sn->pos * sizeof(float));
        if (sn->logits) psionic_secure_zero(sn->logits, (size_t)QWEN4_VOCAB_SIZE * sizeof(float));
    }
    free(sn->tokens);
    free(sn->kv_bak);
    free(sn->logits);
    psionic_secure_zero(sn, sizeof(*sn));
}

const char *qwen4_backend_name(const Qwen4Session *s) { (void)s; return "psionic-mock-oaci"; }
int qwen4_probe_hw(Qwen4HwProbe *out) { memset(out, 0, sizeof(*out)); out->ok = 1; return 0; }

int qwen4_session_open(const Qwen4SessionOpts *opts, Qwen4Session **out, char *err, size_t err_bytes) {
    Qwen4Session *s = (Qwen4Session *)calloc(1, sizeof(*s));
    if (!s) return -1;
    if (qwen4_tokenizer_load_tiktoken(&s->tok, opts->gguf_path, err, err_bytes) != QWEN4_OK) {
        free(s);
        return -1;
    }
    s->max_ctx = (opts->max_ctx > 0) ? opts->max_ctx : 4096;
    s->active_snaps = (int)q4_clamp_prefix_slots((int64_t)opts->prefix_slots);
    s->gguf.hp.n_embd = 2048;
    s->gguf.hp.n_vocab = QWEN4_VOCAB_SIZE;
    s->gguf.hp.context_length = s->max_ctx;
    s->logits_valid_at = -1;
    s->live_tokens = (int32_t *)calloc((size_t)s->max_ctx, sizeof(int32_t));
    s->live_kv = (float *)calloc((size_t)s->max_ctx, sizeof(float));
    s->logits = (float *)calloc(QWEN4_VOCAB_SIZE, sizeof(float));
    *out = s;
    return 0;
}

void qwen4_session_close(Qwen4Session *s) {
    if (!s) return;
    for (int i = 0; i < MOCK_MAX_SNAPS; i++) mock_free_snap(&s->snaps[i], 1);
    qwen4_tokenizer_free(&s->tok);
    free(s->live_tokens);
    free(s->live_kv);
    free(s->logits);
    free(s);
}

void ps_zero_slot_kv_and_act(Qwen4Session *s) {
    if (!s) return;
    s->zero_epilogue_calls++;
    if (s->live_kv && s->max_ctx > 0) psionic_secure_zero(s->live_kv, (size_t)s->max_ctx * sizeof(float));
    psionic_secure_zero(s->gdn_ssm, sizeof(s->gdn_ssm));
    psionic_secure_zero(s->gdn_conv, sizeof(s->gdn_conv));
    psionic_secure_zero(s->ple_conv, sizeof(s->ple_conv));
    psionic_secure_zero(s->mtp_h_nextn, sizeof(s->mtp_h_nextn));
    psionic_secure_zero(s->scratch_act, sizeof(s->scratch_act));
    if (s->logits) psionic_secure_zero(s->logits, (size_t)QWEN4_VOCAB_SIZE * sizeof(float));
    if (s->live_tokens && s->max_ctx > 0) psionic_secure_zero(s->live_tokens, (size_t)s->max_ctx * sizeof(int32_t));
    s->pos = 0;
    s->live_len = 0;
    s->logits_valid_at = -1;
}

void qwen4_session_reset(Qwen4Session *s) {
    if (!s) return;
    if (s->zdr_mode) {
        ps_zero_slot_kv_and_act(s);
    } else {
        s->pos = 0;
        s->live_len = 0;
        s->logits_valid_at = -1;
    }
    s->live_salt_id = s->cur_salt_id;
}

const Qwen4EngineBudget  *qwen4_session_budget(const Qwen4Session *s)      { return s ? &s->budget : NULL; }
const Qwen4GGUF          *qwen4_session_gguf(const Qwen4Session *s)        { return s ? &s->gguf : NULL; }
const Qwen4Tokenizer     *qwen4_session_tokenizer(const Qwen4Session *s)   { return s ? &s->tok : NULL; }
const char               *qwen4_session_error(const Qwen4Session *s)       { (void)s; return "mock"; }
int                       qwen4_session_pos(const Qwen4Session *s)         { return s ? s->pos : 0; }
int                       qwen4_session_max_ctx(const Qwen4Session *s)     { return s ? s->max_ctx : 0; }
int                       qwen4_session_vocab_size(const Qwen4Session *s)  { (void)s; return QWEN4_VOCAB_SIZE; }
int                       qwen4_session_mtp_ready(const Qwen4Session *s)   { (void)s; return 0; }
int                       qwen4_session_dflash_ready(const Qwen4Session *s){ (void)s; return 0; }
int                       qwen4_session_vision_ready(const Qwen4Session *s){ (void)s; return 0; }
const Qwen4VisionEncoder *qwen4_session_vision(const Qwen4Session *s)      { (void)s; return NULL; }
int64_t                   qwen4_allocated_bytes(const Qwen4Session *s)     { return s ? (64LL << 20) : 0; }
const float              *qwen4_logits(const Qwen4Session *s)              { return s ? s->logits : NULL; }
int                       qwen4_prefix_slot_count(const Qwen4Session *s)   { return s ? s->active_snaps : 0; }
void                      qwen4_session_set_ws_drafter(Qwen4Session *s, const Qwen4WorkspaceDrafter *d) { (void)s; (void)d; }
void                      qwen4_set_prefill_progress_cb(Qwen4Session *s, Qwen4PrefillProgressFn cb, void *ctx) { (void)s; (void)cb; (void)ctx; }
int  qwen4_session_load_lora(Qwen4Session *s, const char *p, const char *id, float sc, char *err, size_t cap) { (void)s;(void)p;(void)id;(void)sc; snprintf(err, cap, "off"); return -1; }
void qwen4_session_unload_lora(Qwen4Session *s) { (void)s; }
const char *qwen4_session_active_lora_id(const Qwen4Session *s)   { (void)s; return NULL; }
const char *qwen4_session_active_lora_path(const Qwen4Session *s) { (void)s; return NULL; }
float       qwen4_session_active_lora_scale(const Qwen4Session *s){ (void)s; return 1.0f; }
int qwen4_vision_encode_image(const Qwen4VisionEncoder *e, const char *u, int64_t a, int64_t b, float **o, Qwen4VisionGrid *g, char *err, size_t c) { (void)e;(void)u;(void)a;(void)b;(void)o;(void)g; snprintf(err, c, "off"); return -1; }
int qwen4_vision_mrope_positions(const int32_t *i, size_t n, const Qwen4VisionSpan *sp, size_t ns, int64_t p, int32_t *pt, int32_t *ph, int32_t *pw, Qwen4MropePlan *o) { (void)i;(void)n;(void)sp;(void)ns;(void)p;(void)pt;(void)ph;(void)pw;(void)o; return -1; }
int qwen4_prefix_save_file(Qwen4Session *s, const int32_t *t, int n, const char *p) { (void)s;(void)t;(void)n;(void)p; return -1; }
int qwen4_prefix_load_bytes(Qwen4Session *s, const uint8_t *d, size_t l, int32_t **o, int *n) { (void)s;(void)d;(void)l;(void)o;(void)n; return -1; }
int qwen4_prefix_load_mmap(Qwen4Session *s, const char *p, int32_t **o, int *n) { (void)s;(void)p;(void)o;(void)n; return -1; }
int qwen4_peek_argmax(const Qwen4Session *s, int32_t *out_tok) { (void)s; (void)out_tok; return 0; }
int qwen4_step_mtp(Qwen4Session *s, int32_t c, int dk, const Qwen4SampleParams *p, uint64_t *r, int32_t *a, int32_t *b) { (void)s;(void)c;(void)dk;(void)p;(void)r;(void)a;(void)b; return -1; }

void qwen4_session_set_cache_policy(Qwen4Session *s, uint64_t req_salt_id, int64_t now_ms, int64_t ttl_ms, int zdr_mode) {
    if (!s) return;
    s->cur_salt_id = req_salt_id;
    s->cur_now_ms = now_ms;
    s->cache_ttl_ms = (ttl_ms > 0) ? ttl_ms : 0;
    s->zdr_mode = zdr_mode ? 1 : 0;
    if (s->pos == 0) s->live_salt_id = req_salt_id;
}

void qwen4_session_set_request_tier(Qwen4Session *s, int request_tier, int local_kv_reserve_percent) {
    if (!s) return;
    s->cur_request_tier = (int)pg_clamp_tier((int64_t)request_tier);
    s->local_kv_reserve_percent = (int)pg_clamp_reserve_pct((int64_t)local_kv_reserve_percent);
}

int qwen4_prefix_sweep_expired(Qwen4Session *s, int64_t now_ms) {
    (void)s; (void)now_ms;
    return 0;
}

static void mock_build_slots(const Qwen4Session *s, const int32_t *req, int req_len,
                             coax_t_Q4PrefixSlot out[MOCK_MAX_SNAPS]) {
    int n_slots = qwen4_prefix_slot_count(s);
    coax_rv_s32 req_rv = { req, (req && req_len > 0) ? (int64_t)req_len : 0 };
    coax_rv_s32 live_rv = { s->live_tokens, (s->live_tokens && s->live_len > 0) ? (int64_t)s->live_len : 0 };
    for (int i = 0; i < n_slots; i++) {
        const MockSnap *sn = &s->snaps[i];
        coax_t_Q4PrefixSlot m;
        memset(&m, 0, sizeof(m));
        if (sn->valid && sn->pos > 0 && sn->tokens) {
            coax_rv_s32 sn_rv = { sn->tokens, (int64_t)sn->pos };
            m.valid = 1;
            m.pos = sn->pos;
            m.last_used = (int64_t)sn->last_used;
            m.has_logits = sn->has_logits ? 1 : 0;
            m.has_kv_backup = sn->has_kv_backup ? 1 : 0;
            m.kv_live = (s->live_len >= sn->pos && s->live_salt_id == sn->salt_id &&
                         q4_common_prefix_len(live_rv, sn_rv) == sn->pos) ? 1 : 0;
            m.common_prefix = req ? q4_common_prefix_len(sn_rv, req_rv) : 0;
            m.salt_id = sn->salt_id;
            m.expires_at_ms = sn->expires_at_ms;
            m.request_tier = (int64_t)sn->request_tier;
        }
        out[i] = m;
    }
}

void qwen4_prefix_preserve_resident(Qwen4Session *s) { (void)s; }

void qwen4_prefix_save(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens <= 0 || n_tokens != s->pos) return;
    int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[MOCK_MAX_SNAPS];
    mock_build_slots(s, tokens, n_tokens, slots);
    coax_rv_t_Q4PrefixSlot srv = { slots, (int64_t)n_slots };
    int64_t reserve_slots = pg_local_reserve_pages((int64_t)n_slots, (int64_t)s->local_kv_reserve_percent);
    coax_t_Q4PrefixSavePlan plan = q4_prefix_plan_save_tiered(
        srv, (int64_t)n_slots, (int64_t)n_tokens, (int64_t)s->max_ctx,
        s->cur_salt_id, s->cur_now_ms, (int64_t)s->cur_request_tier, reserve_slots);
    if (plan.action == 0 || plan.slot < 0 || plan.slot >= n_slots) return;

    MockSnap next;
    memset(&next, 0, sizeof(next));
    next.valid = 1;
    next.pos = n_tokens;
    next.last_used = ++s->snap_clock;
    next.salt_id = s->cur_salt_id;
    next.request_tier = s->cur_request_tier;
    next.tokens = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    next.kv_bak = (float *)malloc((size_t)n_tokens * sizeof(float));
    next.logits = (float *)malloc((size_t)QWEN4_VOCAB_SIZE * sizeof(float));
    if (!next.tokens || !next.kv_bak || !next.logits) {
        mock_free_snap(&next, 1);
        return;
    }
    memcpy(next.tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    memcpy(next.kv_bak, s->live_kv, (size_t)n_tokens * sizeof(float));
    memcpy(next.logits, s->logits, (size_t)QWEN4_VOCAB_SIZE * sizeof(float));
    next.has_kv_backup = 1;
    next.has_logits = 1;
    mock_free_snap(&s->snaps[plan.slot], s->zdr_mode);
    s->snaps[plan.slot] = next;
    s->live_salt_id = s->cur_salt_id;
}

int qwen4_prefix_restore(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens <= 0) { qwen4_session_reset(s); return 0; }
    int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[MOCK_MAX_SNAPS];
    mock_build_slots(s, tokens, n_tokens, slots);
    coax_rv_t_Q4PrefixSlot srv = { slots, (int64_t)n_slots };
    coax_t_Q4PrefixRestorePlan plan = q4_prefix_plan_restore_salted(
        srv, (int64_t)n_slots, (int64_t)n_tokens, 1, s->cur_salt_id, s->cur_now_ms);
    if (!plan.hit || plan.slot < 0 || plan.slot >= n_slots) {
        qwen4_session_reset(s);
        return 0;
    }
    MockSnap *sn = &s->snaps[plan.slot];
    sn->last_used = ++s->snap_clock;
    memcpy(s->live_tokens, sn->tokens, (size_t)sn->pos * sizeof(int32_t));
    memcpy(s->live_kv, sn->kv_bak, (size_t)sn->pos * sizeof(float));
    memcpy(s->logits, sn->logits, (size_t)QWEN4_VOCAB_SIZE * sizeof(float));
    s->pos = sn->pos;
    s->live_len = sn->pos;
    s->live_salt_id = sn->salt_id;
    s->logits_valid_at = sn->pos;
    return sn->pos;
}

static void mock_touch_buffers(Qwen4Session *s, int pos, int32_t tok_id) {
    s->live_tokens[pos] = tok_id;
    s->live_kv[pos] = 1.25f + (float)(pos % 17);
    for (int i = 0; i < MOCK_GDN_SSM_N; i++)  s->gdn_ssm[i] = 0.5f + (float)((tok_id + i) % 13);
    for (int i = 0; i < MOCK_GDN_CONV_N; i++) s->gdn_conv[i] = 0.25f + (float)(i + 1);
    for (int i = 0; i < MOCK_PLE_CONV_N; i++) s->ple_conv[i] = 0.75f + (float)(i + 1);
    for (int i = 0; i < MOCK_MTP_H_N; i++)    s->mtp_h_nextn[i] = 1.5f + (float)(i + 1);
    for (int i = 0; i < MOCK_SCRATCH_N; i++)  s->scratch_act[i] = 2.0f + (float)(i + 1);
}

static void mock_compute_logits(Qwen4Session *s) {
    for (int i = 0; i < QWEN4_VOCAB_SIZE; i++) s->logits[i] = -10.0f;
    int32_t want = 'O';
    if (s->pos >= 2 && s->live_tokens[s->pos - 2] == 'O' && s->live_tokens[s->pos - 1] == 'K') {
        want = QWEN4_TOK_IM_END;
    } else if (s->pos >= 1 && s->live_tokens[s->pos - 1] == 'O') {
        want = 'K';
    }
    s->logits[want] = 42.0f;
    s->logits_valid_at = s->pos;
}

int qwen4_prefill(Qwen4Session *s, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    if (!s || !tokens || n_tokens <= 0 || s->pos + n_tokens > s->max_ctx) return -1;
    for (int i = 0; i < n_tokens; i++) {
        mock_touch_buffers(s, s->pos, tokens[i]);
        s->pos++;
    }
    s->live_len = s->pos;
    if (compute_last_logits) mock_compute_logits(s);
    return 0;
}

int qwen4_prefill_multimodal(Qwen4Session *s, const int32_t *t, const uint8_t *m, const float *e, const Qwen4MropePos *p, int n, int c) {
    (void)m; (void)e; (void)p;
    return qwen4_prefill(s, t, n, c);
}

int qwen4_step(Qwen4Session *s, int32_t tok, int compute_logits) {
    if (!s || s->pos >= s->max_ctx) return -1;
    mock_touch_buffers(s, s->pos, tok);
    s->pos++;
    s->live_len = s->pos;
    if (compute_logits) mock_compute_logits(s);
    return 0;
}

int32_t qwen4_sample(const Qwen4Session *s, const Qwen4SampleParams *p, uint64_t *rng) {
    (void)p; (void)rng;
    int32_t best = 0;
    float best_v = -1e30f;
    for (int i = 0; i < QWEN4_VOCAB_SIZE; i++) {
        if (s->logits[i] > best_v) { best_v = s->logits[i]; best = i; }
    }
    return best;
}

/* ---- Loopback HTTP Test Client Helpers ---- */

typedef struct {
    ServerState *sv;
    int          lfd;
} LoopThreadArg;

static void *loop_server_thread(void *arg) {
    LoopThreadArg *a = (LoopThreadArg *)arg;
    q4_server_run_loop(a->sv, a->lfd);
    return NULL;
}

static int http_roundtrip(int port, const char *method, const char *path,
                          const char *extra_hdrs, const char *body,
                          int *out_status, Buf *out_body) {
    memset(out_body, 0, sizeof(*out_body));
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) { close(fd); return -1; }

    size_t blen = body ? strlen(body) : 0u;
    Buf req = {0};
    buf_addf(&req, "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n%sContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
             method, path, port, extra_hdrs ? extra_hdrs : "", blen);
    if (blen > 0u) buf_add(&req, body, blen);
    if (write_all(fd, req.data, req.len) != 0) { buf_free(&req); close(fd); return -1; }
    buf_free(&req);

    Buf raw = {0};
    char tmp[4096];
    for (;;) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        buf_add(&raw, tmp, (size_t)n);
    }
    close(fd);
    if (!raw.data || raw.len < 12u) { buf_free(&raw); return -1; }
    int st = 0;
    if (sscanf(raw.data, "HTTP/1.%*d %d", &st) != 1) { buf_free(&raw); return -1; }
    *out_status = st;
    const char *sep = strstr(raw.data, "\r\n\r\n");
    if (sep) {
        size_t off = (size_t)(sep - raw.data) + 4u;
        buf_add(out_body, raw.data + off, raw.len - off);
    }
    buf_free(&raw);
    return 0;
}

static size_t count_nonzero_bytes(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    size_t nz = 0;
    for (size_t i = 0; i < n; i++) if (b[i] != 0u) nz++;
    return nz;
}

static int build_oaci_http_request(const uint8_t kem_pub[1216],
                                   const char *aad_json,
                                   const char *override_aad_sha_hex,
                                   const char *inner_plain_json,
                                   int corrupt_box_tail,
                                   int zero_x25519_eph,
                                   Buf *out_http_body,
                                   coax_t_OaciSessionKeys *out_cli_keys) {
    memset(out_http_body, 0, sizeof(*out_http_body));
    uint8_t obj16[16], rand88[88];
    if (psionic_csprng_bytes(obj16, sizeof(obj16)) != 0 ||
        psionic_csprng_bytes(rand88, sizeof(rand88)) != 0) return -1;
    size_t plen = strlen(inner_plain_json);
    size_t alen = strlen(aad_json);
    uint8_t box[4096 + 1400];
    coax_rv_u8 c_pub = { kem_pub, 1216 };
    coax_rv_u8 c_obj = { obj16, 16 };
    coax_rv_u8 c_aad = { (const uint8_t *)aad_json, (int64_t)alen };
    coax_rv_u8 c_pl  = { (const uint8_t *)inner_plain_json, (int64_t)plen };
    coax_rv_u8 c_rnd = { rand88, 88 };
    coax_v_u8  c_box = { box, (int64_t)sizeof(box) };
    coax_v_t_OaciSessionKeys c_ck = { out_cli_keys, 1 };
    int64_t blen = oaci_seal_request_tier1(c_pub, 1, c_obj, c_aad, c_pl, c_rnd, c_box, c_ck);
    if (blen <= 0) return -1;
    if (corrupt_box_tail) box[blen - 1] ^= 0x01u;
    if (zero_x25519_eph) memset(box + 39, 0, 32u);

    char box_b64[9000];
    char aad_b64[2048];
    psionic_b64_encode_buf(box, (size_t)blen, box_b64, sizeof(box_b64));
    psionic_b64_encode_buf((const uint8_t *)aad_json, alen, aad_b64, sizeof(aad_b64));

    buf_adds(out_http_body, "{\"routing_aad\":");
    buf_add(out_http_body, aad_json, alen);
    buf_adds(out_http_body, ",\"routing_aad_raw_b64\":");
    buf_add_json_str(out_http_body, aad_b64, strlen(aad_b64));
    if (override_aad_sha_hex) {
        buf_adds(out_http_body, ",\"routing_aad_sha256\":");
        buf_add_json_str(out_http_body, override_aad_sha_hex, strlen(override_aad_sha_hex));
    }
    buf_adds(out_http_body, ",\"oa3e_box_b64\":");
    buf_add_json_str(out_http_body, box_b64, strlen(box_b64));
    buf_adds(out_http_body, "}");
    return 0;
}

int main(void) {
    (void)on_sigint;
    char tok_path[256];
    snprintf(tok_path, sizeof(tok_path), "/tmp/oa_slice1_tok_%d.tiktoken", (int)getpid());
    CHECK(build_synthetic_tiktoken_file(tok_path) == 0);

    /* ============================================================================
       PART 1: #authority Request Tiers, 16:1 Aging, Local KV Reserve & Tier Eviction
       ============================================================================ */
    CHECK(pg_cap_peer_tier(2, 0) == 0);
    CHECK(pg_cap_peer_tier(1, 2) == 1); /* peer cannot raise above host_tier */
    CHECK(pg_cap_peer_tier(0, 2) == 0);

    /* 100 total pages, 40% local KV reserve -> non-local budget = 60 pages */
    CHECK(pg_local_reserve_pages(100, 40) == 40);
    CHECK(pg_local_reserve_pages(100, 95) == 90); /* clamped at 90% */
    CHECK(pg_tier_can_allocate(2, 40, 40, 100, 60, 40) == 1);
    CHECK(pg_tier_can_allocate(1, 1, 40, 100, 60, 40) == 0);
    CHECK(pg_tier_can_allocate(0, 1, 40, 100, 60, 40) == 0);

    /* 16:1 aging bound: waiting behind own tier never ages; 16 higher admits promote +1 */
    coax_t_PgTierQueueItem q[4];
    memset(q, 0, sizeof(q));
    q[0] = (coax_t_PgTierQueueItem){ .valid = 1, .tier = 0, .need_pages = 5, .wait_higher_admits = 0, .order = 1 };
    q[1] = (coax_t_PgTierQueueItem){ .valid = 1, .tier = 1, .need_pages = 5, .wait_higher_admits = 0, .order = 2 };
    q[2] = (coax_t_PgTierQueueItem){ .valid = 1, .tier = 2, .need_pages = 5, .wait_higher_admits = 0, .order = 3 };
    q[3] = (coax_t_PgTierQueueItem){ .valid = 1, .tier = 2, .need_pages = 5, .wait_higher_admits = 0, .order = 4 };
    coax_rv_t_PgTierQueueItem q_rv = { q, 4 };
    coax_v_t_PgTierQueueItem q_v = { q, 4 };
    CHECK(pg_tier_pick_next(q_rv, 50, 100, 0, 40) == 2);
    CHECK(pg_tier_record_admit(q_v, 2) == 2);
    CHECK(q[0].wait_higher_admits == 1 && q[1].wait_higher_admits == 1 && q[3].wait_higher_admits == 0);
    q[3].valid = 0;
    q[0].wait_higher_admits = 15;
    CHECK(pg_tier_pick_next(q_rv, 50, 100, 0, 40) == 1); /* TRUSTED still beats MESH at 15 */
    q[0].wait_higher_admits = 32;
    CHECK(pg_tier_pick_next(q_rv, 50, 100, 0, 40) == 0); /* Promoted MESH (rank 2) beats TRUSTED (rank 1) */
    CHECK(pg_tier_pick_next(q_rv, 40, 100, 58, 40) == -1); /* Promoted MESH still cannot breach 40% local reserve */

    /* Tier-ordered eviction: MESH -> TRUSTED -> LOCAL */
    _Bool ev_v[3] = { 1, 1, 1 };
    _Bool ev_p[3] = { 0, 0, 0 };
    int64_t ev_t[3] = { 2, 1, 0 };
    int64_t ev_s[3] = { 1, 2, 999 };
    coax_rv_bool rv_v = { ev_v, 3 }, rv_p = { ev_p, 3 };
    coax_rv_s64  rv_t = { ev_t, 3 }, rv_s = { ev_s, 3 };
    CHECK(pg_tier_pick_evict_victim(rv_v, rv_p, rv_t, rv_s) == 2);
    ev_v[2] = 0;
    CHECK(pg_tier_pick_evict_victim(rv_v, rv_p, rv_t, rv_s) == 1);
    ev_v[1] = 0;
    CHECK(pg_tier_pick_evict_victim(rv_v, rv_p, rv_t, rv_s) == 0);

    /* ============================================================================
       PART 2: Live Loopback OACI v1 Tier 1 Blind Inference + 14-Step Admission +
               GPU/Buffer Zeroization Verification
       ============================================================================ */
    Qwen4SessionOpts sopts;
    memset(&sopts, 0, sizeof(sopts));
    sopts.gguf_path = tok_path;
    sopts.max_ctx = 4096;
    sopts.prefix_slots = 4;
    Qwen4Session *sess = NULL;
    char err[256] = {0};
    CHECK(qwen4_session_open(&sopts, &sess, err, sizeof(err)) == 0);

    ServerState sv;
    CHECK(q4_server_init_state(&sv, sess, tok_path, "qwen4-test", 0, 0, NULL, err, sizeof(err)) == 0);
    CHECK(q4_server_configure_security(&sv, "127.0.0.1", NULL, NULL, 1 /* zdr */, 60, 0, NULL, err, sizeof(err)) == 0);
    uint8_t model_merkle[32];
    for (int i = 0; i < 32; i++) model_merkle[i] = (uint8_t)(0x30 + i);
    char mmr_hex[65];
    psionic_hex_encode_bytes(model_merkle, 32u, mmr_hex);
    CHECK(q4_server_enable_oaci(&sv, 1 /* Tier 1 open */, model_merkle, NULL) == 0);

    int bound_port = 0;
    int lfd = q4_server_bind_listen("127.0.0.1", 0, &bound_port);
    CHECK(lfd >= 0 && bound_port > 0);
    LoopThreadArg targ = { &sv, lfd };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, loop_server_thread, &targ) == 0);

    /* 2A: Fetch /v1/oaci/keys */
    int st = 0;
    Buf resp = {0};
    CHECK(http_roundtrip(bound_port, "GET", "/v1/oaci/keys", NULL, NULL, &st, &resp) == 0);
    CHECK(st == 200);
    char *kem_b64 = js_get_str_alloc(resp.data, resp.data + resp.len, "oa3e_kem_pk_b64");
    char *sig_pk_b64 = js_get_str_alloc(resp.data, resp.data + resp.len, "receipt_sig_pk_b64");
    CHECK(kem_b64 && sig_pk_b64);
    uint8_t kem_pub[1216], sig_pk[65];
    size_t klen = 0, slen = 0;
    CHECK(psionic_b64_decode_buf(kem_b64, strlen(kem_b64), kem_pub, sizeof(kem_pub), &klen) == 0 && klen == 1216u);
    CHECK(psionic_b64_decode_buf(sig_pk_b64, strlen(sig_pk_b64), sig_pk, sizeof(sig_pk), &slen) == 0 && slen == 65u);
    free(kem_b64);
    free(sig_pk_b64);
    buf_free(&resp);

    /* 2B: Happy-path OA3E Tier 1 blind request -> padded response -> P-256 verified blind_usage -> 0-byte GPU residue */
    int64_t now = wall_epoch_ms();
    char aad_ok[1024], inner_ok[1024];
    snprintf(aad_ok, sizeof(aad_ok),
             "{\"v\":\"openagents.oaci.v1\",\"request_id\":\"oaci-req-001\",\"min_tier\":\"open\","
             "\"model_merkle_root\":\"%s\",\"lora_sha256\":null,\"max_tokens\":16,\"prompt_token_bound\":256,"
             "\"traits\":{\"tools\":false,\"vision\":false,\"reasoning\":false},"
             "\"cache_policy\":\"memory_only\",\"isolation\":\"standard\",\"pad_bucket_bytes\":256,"
             "\"zdr_required\":true,\"issued_at_ms\":%" PRId64 ",\"expires_at_ms\":%" PRId64 "}",
             mmr_hex, now, now + 120000LL);
    snprintf(inner_ok, sizeof(inner_ok),
             "{\"_oaci_bind\":{\"request_id\":\"oaci-req-001\",\"model_merkle_root\":\"%s\","
             "\"lora_sha256\":null,\"max_tokens\":16,\"cache_policy\":\"memory_only\"},"
             "\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"hello confidential world\"}]}",
             mmr_hex);

    Buf hbody = {0};
    coax_t_OaciSessionKeys cli_keys;
    memset(&cli_keys, 0, sizeof(cli_keys));
    CHECK(build_oaci_http_request(kem_pub, aad_ok, NULL, inner_ok, 0, 0, &hbody, &cli_keys) == 0);

    int prev_zero_calls = sess->zero_epilogue_calls;
    CHECK(http_roundtrip(bound_port, "POST", "/v1/oaci/chat/completions", NULL, hbody.data, &st, &resp) == 0);
    CHECK(st == 200);
    /* Verify mandatory slot-retirement zeroization ran and left ZERO non-zero bytes in EVERY buffer! */
    CHECK(sess->zero_epilogue_calls > prev_zero_calls);
    CHECK(count_nonzero_bytes(sess->live_kv, (size_t)sess->max_ctx * sizeof(float)) == 0);
    CHECK(count_nonzero_bytes(sess->gdn_ssm, sizeof(sess->gdn_ssm)) == 0);
    CHECK(count_nonzero_bytes(sess->gdn_conv, sizeof(sess->gdn_conv)) == 0);
    CHECK(count_nonzero_bytes(sess->ple_conv, sizeof(sess->ple_conv)) == 0);
    CHECK(count_nonzero_bytes(sess->mtp_h_nextn, sizeof(sess->mtp_h_nextn)) == 0);
    CHECK(count_nonzero_bytes(sess->scratch_act, sizeof(sess->scratch_act)) == 0);
    CHECK(count_nonzero_bytes(sess->logits, (size_t)QWEN4_VOCAB_SIZE * sizeof(float)) == 0);
    CHECK(count_nonzero_bytes(sess->live_tokens, (size_t)sess->max_ctx * sizeof(int32_t)) == 0);

    /* Decrypt padded response frame 0 & encrypted_usage frame 1 and verify P-256 blind_usage signature */
    const char *fr0 = NULL, *fr1 = NULL;
    CHECK(js_obj_get(resp.data, resp.data + resp.len, "frames_b64", &fr0, &fr1));
    const char *q0 = strchr(fr0, '"');
    CHECK(q0 && q0 < fr1);
    const char *q1 = strchr(q0 + 1, '"');
    CHECK(q1 && q1 < fr1);
    uint8_t frame0[1024], frame_u[1024];
    size_t f0_len = 0, fu_len = 0;
    CHECK(psionic_b64_decode_buf(q0 + 1, (size_t)(q1 - (q0 + 1)), frame0, sizeof(frame0), &f0_len) == 0);
    CHECK(f0_len == 24u + 256u + 16u); /* exact 256-byte bucket padded frame! */

    uint8_t dec0[512];
    coax_rv_u8 c_kr = { cli_keys.k_resp.e, 32 };
    coax_rv_u8 c_np = { cli_keys.n_resp_prefix.e, 16 };
    coax_rv_u8 c_id = { (const uint8_t *)"oaci-req-001", 12 };
    coax_rv_u8 c_f0 = { frame0, (int64_t)f0_len };
    coax_v_u8  c_d0 = { dec0, sizeof(dec0) };
    int64_t d0_len = oaci_open_resp_chunk(c_kr, c_np, c_id, 0, 0, 256, c_f0, c_d0);
    CHECK(d0_len > 0);
    dec0[d0_len] = '\0';
    CHECK(strstr((const char *)dec0, "\"content\":\"OK\"") != NULL);

    char *eu_b64 = js_get_str_alloc(resp.data, resp.data + resp.len, "encrypted_usage_b64");
    char *sig_b64 = js_get_str_alloc(resp.data, resp.data + resp.len, "blind_usage_sig_b64");
    CHECK(eu_b64 && sig_b64);
    CHECK(psionic_b64_decode_buf(eu_b64, strlen(eu_b64), frame_u, sizeof(frame_u), &fu_len) == 0);
    uint8_t dec_u[512];
    coax_rv_u8 c_fu = { frame_u, (int64_t)fu_len };
    coax_v_u8  c_du = { dec_u, sizeof(dec_u) };
    int64_t du_len = oaci_open_resp_chunk(c_kr, c_np, c_id, 1, 1, 256, c_fu, c_du);
    CHECK(du_len > 0);
    dec_u[du_len] = '\0';
    CHECK(strstr((const char *)dec_u, "\"completion_tokens\":2") != NULL);

    uint8_t sig64[64];
    size_t sig_dec_len = 0;
    CHECK(psionic_b64_decode_buf(sig_b64, strlen(sig_b64), sig64, sizeof(sig64), &sig_dec_len) == 0 && sig_dec_len == 64u);
    const char *bu0 = NULL, *bu1 = NULL;
    CHECK(js_obj_get(resp.data, resp.data + resp.len, "blind_usage", &bu0, &bu1));
    coax_t_OaciBlindUsage bu;
    memset(&bu, 0, sizeof(bu));
    bu.request_id_len = 12;
    memcpy(bu.request_id.e, "oaci-req-001", 12u);
    CHECK(oaci_sha256_raw((const uint8_t *)aad_ok, strlen(aad_ok), bu.routing_aad_sha256.e) == 0);
    bu.at_level = 1;
    memcpy(bu.model_merkle_root.e, model_merkle, 32u);
    bu.prompt_tokens = (uint64_t)js_get_num(bu0, bu1, "prompt_tokens", 0.0);
    bu.completion_tokens = (uint64_t)js_get_num(bu0, bu1, "completion_tokens", 0.0);
    bu.cached_tokens = 0;
    bu.finish_reason = 0;
    bu.chunk_count = 1;
    CHECK(oaci_sha256_raw(frame0, f0_len, bu.frames_sha256.e) == 0);
    CHECK(oaci_sha256_raw(frame_u, fu_len, bu.sealed_usage_sha256.e) == 0);
    bu.issued_at_ms = (uint64_t)js_get_num(bu0, bu1, "issued_at_ms", 0.0);
    coax_rv_u8 c_spk = { sig_pk, 65 };
    coax_rv_u8 c_s64 = { sig64, 64 };
    CHECK(oaci_verify_blind_usage(bu, c_spk, c_s64) == 1);
    free(eu_b64);
    free(sig_b64);
    buf_free(&resp);

    /* 2C: Replay of identical request_id -> Step 4 replay_duplicate! */
    CHECK(http_roundtrip(bound_port, "POST", "/v1/oaci/chat/completions", NULL, hbody.data, &st, &resp) == 0);
    CHECK(strstr(resp.data, "replay_duplicate") != NULL);
    buf_free(&resp);
    buf_free(&hbody);

    /* 2D: Tampered AAD hash -> Step 8 aad_mismatch (400) */
    char aad_tamp[1024];
    snprintf(aad_tamp, sizeof(aad_tamp),
             "{\"v\":\"openagents.oaci.v1\",\"request_id\":\"oaci-req-002\",\"min_tier\":\"open\","
             "\"model_merkle_root\":\"%s\",\"lora_sha256\":null,\"max_tokens\":16,\"prompt_token_bound\":256,"
             "\"traits\":{\"tools\":false,\"vision\":false,\"reasoning\":false},"
             "\"cache_policy\":\"memory_only\",\"isolation\":\"standard\",\"pad_bucket_bytes\":256,"
             "\"zdr_required\":true,\"issued_at_ms\":%" PRId64 ",\"expires_at_ms\":%" PRId64 "}",
             mmr_hex, now, now + 120000LL);
    CHECK(build_oaci_http_request(kem_pub, aad_tamp,
          "0000000000000000000000000000000000000000000000000000000000000000", inner_ok, 0, 0, &hbody, &cli_keys) == 0);
    CHECK(http_roundtrip(bound_port, "POST", "/v1/oaci/chat/completions", NULL, hbody.data, &st, &resp) == 0);
    CHECK(st == 400 && strstr(resp.data, "aad_mismatch") != NULL);
    buf_free(&resp);
    buf_free(&hbody);

    /* 2E: Stale clock (> 300s skew) -> Step 3 stale_request (400) */
    char aad_stale[1024];
    snprintf(aad_stale, sizeof(aad_stale),
             "{\"v\":\"openagents.oaci.v1\",\"request_id\":\"oaci-req-003\",\"min_tier\":\"open\","
             "\"model_merkle_root\":\"%s\",\"lora_sha256\":null,\"max_tokens\":16,\"prompt_token_bound\":256,"
             "\"traits\":{\"tools\":false,\"vision\":false,\"reasoning\":false},"
             "\"cache_policy\":\"memory_only\",\"isolation\":\"standard\",\"pad_bucket_bytes\":256,"
             "\"zdr_required\":true,\"issued_at_ms\":%" PRId64 ",\"expires_at_ms\":%" PRId64 "}",
             mmr_hex, now - 400000LL, now + 120000LL);
    CHECK(build_oaci_http_request(kem_pub, aad_stale, NULL, inner_ok, 0, 0, &hbody, &cli_keys) == 0);
    CHECK(http_roundtrip(bound_port, "POST", "/v1/oaci/chat/completions", NULL, hbody.data, &st, &resp) == 0);
    CHECK(st == 400 && strstr(resp.data, "stale_request") != NULL);
    buf_free(&resp);
    buf_free(&hbody);

    /* 2F: Wrong model_merkle_root -> Step 5 model_mismatch (409) */
    char aad_mm[1024];
    snprintf(aad_mm, sizeof(aad_mm),
             "{\"v\":\"openagents.oaci.v1\",\"request_id\":\"oaci-req-004\",\"min_tier\":\"open\","
             "\"model_merkle_root\":\"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff\","
             "\"lora_sha256\":null,\"max_tokens\":16,\"prompt_token_bound\":256,"
             "\"traits\":{\"tools\":false,\"vision\":false,\"reasoning\":false},"
             "\"cache_policy\":\"memory_only\",\"isolation\":\"standard\",\"pad_bucket_bytes\":256,"
             "\"zdr_required\":true,\"issued_at_ms\":%" PRId64 ",\"expires_at_ms\":%" PRId64 "}",
             now, now + 120000LL);
    CHECK(build_oaci_http_request(kem_pub, aad_mm, NULL, inner_ok, 0, 0, &hbody, &cli_keys) == 0);
    CHECK(http_roundtrip(bound_port, "POST", "/v1/oaci/chat/completions", NULL, hbody.data, &st, &resp) == 0);
    CHECK(st == 409 && strstr(resp.data, "model_mismatch") != NULL);
    buf_free(&resp);
    buf_free(&hbody);

    /* 2G: Small-order X25519 ephemeral -> Step 7 invalid_kem (400) */
    char aad_kem[1024];
    snprintf(aad_kem, sizeof(aad_kem),
             "{\"v\":\"openagents.oaci.v1\",\"request_id\":\"oaci-req-005\",\"min_tier\":\"open\","
             "\"model_merkle_root\":\"%s\",\"lora_sha256\":null,\"max_tokens\":16,\"prompt_token_bound\":256,"
             "\"traits\":{\"tools\":false,\"vision\":false,\"reasoning\":false},"
             "\"cache_policy\":\"memory_only\",\"isolation\":\"standard\",\"pad_bucket_bytes\":256,"
             "\"zdr_required\":true,\"issued_at_ms\":%" PRId64 ",\"expires_at_ms\":%" PRId64 "}",
             mmr_hex, now, now + 120000LL);
    CHECK(build_oaci_http_request(kem_pub, aad_kem, NULL, inner_ok, 0, 1, &hbody, &cli_keys) == 0);
    CHECK(http_roundtrip(bound_port, "POST", "/v1/oaci/chat/completions", NULL, hbody.data, &st, &resp) == 0);
    CHECK(st == 400 && strstr(resp.data, "invalid_kem") != NULL);
    buf_free(&resp);
    buf_free(&hbody);

    /* 2H: Post-decryption oracle-collapsed content_unsupported (400) on _oaci_bind mismatch & undeclared tools & bound exceeded */
    char aad_post[1024], inner_bad[1024];
    snprintf(aad_post, sizeof(aad_post),
             "{\"v\":\"openagents.oaci.v1\",\"request_id\":\"oaci-req-006\",\"min_tier\":\"open\","
             "\"model_merkle_root\":\"%s\",\"lora_sha256\":null,\"max_tokens\":16,\"prompt_token_bound\":4,"
             "\"traits\":{\"tools\":false,\"vision\":false,\"reasoning\":false},"
             "\"cache_policy\":\"memory_only\",\"isolation\":\"standard\",\"pad_bucket_bytes\":256,"
             "\"zdr_required\":true,\"issued_at_ms\":%" PRId64 ",\"expires_at_ms\":%" PRId64 "}",
             mmr_hex, now, now + 120000LL);
    snprintf(inner_bad, sizeof(inner_bad),
             "{\"_oaci_bind\":{\"request_id\":\"oaci-req-006\",\"model_merkle_root\":\"%s\","
             "\"lora_sha256\":null,\"max_tokens\":16,\"cache_policy\":\"memory_only\"},"
             "\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"this prompt has far more than 4 tokens\"}]}",
             mmr_hex);
    CHECK(build_oaci_http_request(kem_pub, aad_post, NULL, inner_bad, 0, 0, &hbody, &cli_keys) == 0);
    CHECK(http_roundtrip(bound_port, "POST", "/v1/oaci/chat/completions", NULL, hbody.data, &st, &resp) == 0);
    CHECK(st == 400 && strstr(resp.data, "content_unsupported") != NULL);
    /* Must also zeroize buffers on refusal path! */
    CHECK(count_nonzero_bytes(sess->gdn_ssm, sizeof(sess->gdn_ssm)) == 0);
    buf_free(&resp);
    buf_free(&hbody);

    /* 2I: Insufficient tier (min_tier: hardened-os on Tier 1 endpoint) -> Step 2 posture_insufficient (503) */
    char aad_tier[1024];
    snprintf(aad_tier, sizeof(aad_tier),
             "{\"v\":\"openagents.oaci.v1\",\"request_id\":\"oaci-req-007\",\"min_tier\":\"hardened-os\","
             "\"model_merkle_root\":\"%s\",\"lora_sha256\":null,\"max_tokens\":16,\"prompt_token_bound\":256,"
             "\"traits\":{\"tools\":false,\"vision\":false,\"reasoning\":false},"
             "\"cache_policy\":\"memory_only\",\"isolation\":\"standard\",\"pad_bucket_bytes\":256,"
             "\"zdr_required\":true,\"issued_at_ms\":%" PRId64 ",\"expires_at_ms\":%" PRId64 "}",
             mmr_hex, now, now + 120000LL);
    CHECK(build_oaci_http_request(kem_pub, aad_tier, NULL, inner_ok, 0, 0, &hbody, &cli_keys) == 0);
    CHECK(http_roundtrip(bound_port, "POST", "/v1/oaci/chat/completions", NULL, hbody.data, &st, &resp) == 0);
    CHECK(st == 503 && strstr(resp.data, "posture_insufficient") != NULL);
    buf_free(&resp);
    buf_free(&hbody);

    /* ============================================================================
       PART 3: Cross-Scope, Cross-Tier & @private Zero Cache Leakage + PSQ4ENC3 L3
       ============================================================================ */
    /* Enable multi-scope/tier isolation with 50% local KV reserve (2 of 4 slots protected for LOCAL) */
    q4_server_configure_tiers(&sv, PSIONIC_REQ_TIER_LOCAL, 50, "mesh-work");
    const char *chat_body =
        "{\"model\":\"qwen4-test\",\"max_tokens\":8,\"enable_thinking\":false,\"temperature\":0.0,\"cache_prompt\":true,\"messages\":["
        "{\"role\":\"system\",\"content\":\"You are a deterministic Psionic verification assistant for shared-serving prefix cache isolation.\"},"
        "{\"role\":\"user\",\"content\":\"shared prefix isolation test prompt 1234567890\"}]}";
    const char *chat_followup =
        "{\"model\":\"qwen4-test\",\"max_tokens\":8,\"enable_thinking\":false,\"temperature\":0.0,\"cache_prompt\":true,\"messages\":["
        "{\"role\":\"system\",\"content\":\"You are a deterministic Psionic verification assistant for shared-serving prefix cache isolation.\"},"
        "{\"role\":\"user\",\"content\":\"shared prefix isolation test prompt 1234567890\"},"
        "{\"role\":\"assistant\",\"content\":\"OK\"},"
        "{\"role\":\"user\",\"content\":\"follow-up turn checking prefix hit and isolation\"}]}";
    const char *chat_priv_followup =
        "{\"model\":\"qwen4-test@private\",\"max_tokens\":8,\"enable_thinking\":false,\"temperature\":0.0,\"cache_prompt\":true,\"messages\":["
        "{\"role\":\"system\",\"content\":\"You are a deterministic Psionic verification assistant for shared-serving prefix cache isolation.\"},"
        "{\"role\":\"user\",\"content\":\"shared prefix isolation test prompt 1234567890\"},"
        "{\"role\":\"assistant\",\"content\":\"OK\"},"
        "{\"role\":\"user\",\"content\":\"follow-up turn checking prefix hit and isolation\"}]}";

    /* Turn 1: mesh-work LOCAL -> miss (cached_tokens == 0), populates LOCAL slot */
    CHECK(http_roundtrip(bound_port, "POST", "/v1/chat/completions", "X-Mesh-Request-Tier: local\r\n", chat_body, &st, &resp) == 0);
    CHECK(st == 200 && strstr(resp.data, "\"cached_tokens\":0") != NULL);
    buf_free(&resp);

    /* Turn 2: SAME mesh-work LOCAL multi-turn continuation -> HIT (cached_tokens > 0)! */
    CHECK(http_roundtrip(bound_port, "POST", "/v1/chat/completions", "X-Mesh-Request-Tier: local\r\n", chat_followup, &st, &resp) == 0);
    CHECK(st == 200 && strstr(resp.data, "\"cached_tokens\":0") == NULL);
    buf_free(&resp);

    /* Turn 3: SAME prompt, DIFFERENT tier (X-Mesh-Request-Tier: trusted) -> MUST MISS (cached_tokens == 0)! */
    CHECK(http_roundtrip(bound_port, "POST", "/v1/chat/completions", "X-Mesh-Request-Tier: trusted\r\n", chat_followup, &st, &resp) == 0);
    CHECK(st == 200 && strstr(resp.data, "\"cached_tokens\":0") != NULL);
    buf_free(&resp);

    /* Turn 4: SAME prompt, DIFFERENT tier (X-Mesh-Request-Tier: mesh) -> MUST MISS (cached_tokens == 0)! */
    CHECK(http_roundtrip(bound_port, "POST", "/v1/chat/completions", "X-Mesh-Request-Tier: mesh\r\n", chat_followup, &st, &resp) == 0);
    CHECK(st == 200 && strstr(resp.data, "\"cached_tokens\":0") != NULL);
    buf_free(&resp);

    /* Turn 5: SAME prompt, @private suffix -> MUST MISS (cached_tokens == 0)! */
    CHECK(http_roundtrip(bound_port, "POST", "/v1/chat/completions", "X-Mesh-Request-Tier: local\r\n", chat_priv_followup, &st, &resp) == 0);
    CHECK(st == 200 && strstr(resp.data, "\"cached_tokens\":0") != NULL);
    buf_free(&resp);

    /* Turn 6: Switch host membership_scope_id to "mesh-lab", SAME prompt & LOCAL tier -> MUST MISS (cached_tokens == 0)! */
    q4_server_configure_tiers(&sv, PSIONIC_REQ_TIER_LOCAL, 50, "mesh-lab");
    CHECK(http_roundtrip(bound_port, "POST", "/v1/chat/completions", "X-Mesh-Request-Tier: local\r\n", chat_followup, &st, &resp) == 0);
    CHECK(st == 200 && strstr(resp.data, "\"cached_tokens\":0") != NULL);
    buf_free(&resp);

    /* Verify PSQ4ENC3 L3 unlinkable filenames never collide across scope, tier, or @private */
    PsionicTenantCtx tc_w_loc, tc_l_loc, tc_w_mesh, tc_w_priv;
    CHECK(psionic_derive_scoped_tenant_from_http(sv.cache_master_key, NULL, 0, "u1", "mesh-work", 2, 0, &tc_w_loc) == 0);
    CHECK(psionic_derive_scoped_tenant_from_http(sv.cache_master_key, NULL, 0, "u1", "mesh-lab",  2, 0, &tc_l_loc) == 0);
    CHECK(psionic_derive_scoped_tenant_from_http(sv.cache_master_key, NULL, 0, "u1", "mesh-work", 0, 0, &tc_w_mesh) == 0);
    CHECK(psionic_derive_scoped_tenant_from_http(sv.cache_master_key, NULL, 0, "u1", "mesh-work", 2, 1, &tc_w_priv) == 0);
    uint8_t ch32[32];
    for (int i = 0; i < 32; i++) ch32[i] = (uint8_t)(0x60 + i);
    char fn1[40], fn2[40], fn3[40], fn4[40];
    CHECK(psionic_l3_filename_v3(&tc_w_loc,  "mesh-work", ch32, fn1) == 0);
    CHECK(psionic_l3_filename_v3(&tc_l_loc,  "mesh-lab",  ch32, fn2) == 0);
    CHECK(psionic_l3_filename_v3(&tc_w_mesh, "mesh-work", ch32, fn3) == 0);
    CHECK(psionic_l3_filename_v3(&tc_w_priv, "mesh-work", ch32, fn4) == 0);
    CHECK(strcmp(fn1, fn2) != 0 && strcmp(fn1, fn3) != 0 && strcmp(fn1, fn4) != 0 && strcmp(fn3, fn4) != 0);

    /* Clean shutdown */
    q4_atomic_store_int(&sv.stop_flag, 1);
    pthread_join(th, NULL);
    q4_sock_close(lfd);
    q4_server_destroy_state(&sv);
    qwen4_session_close(sess);
    unlink(tok_path);

    fprintf(stderr, "ALL oaci_tier1_and_request_tiers_test CHECKS PASSED (ASan/UBSan clean)!\n");
    return 0;
}
