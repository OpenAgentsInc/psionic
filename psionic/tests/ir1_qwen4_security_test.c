/* Firm reason: 5 (strict C11 -Wall -Wextra -Werror ASan/UBSan loopback E2E security test
   for Issue #1193 IR1 in psionic/platform/qwen4-serve.c, psionic-serve-security.h, and
   #authority http-guard.coax + cache-security.coax + prefix-lru.coax: verifies Host/Origin
   HTTP 403 lockdown + dynamic CORS echoing, cross-tenant salted prefix isolation, --zdr TTL
   sweeping + RAM zeroization + zero-disk-write guarantee, and 0700/0600 multi-chunk PSQ4ENC2
   v2 authenticated encryption with cosine=1.00000000 cold restore and tamper/key refusal). */
#define QWEN4_SERVE_NO_MAIN 1
#define QWEN4_CUSTOM_CACHE_HOOKS 1
#include "../platform/qwen4-serve.c"

#include <dirent.h>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

/* ---- Deterministic Salted Mock Qwen4Session Exercising #authority prefix-lru.coax ---- */

#define MOCK_MAX_SNAPS    64
#define MOCK_SNAP_KV_MAX  262144
#define MOCK_STATE_DIM    16

typedef struct {
    int       valid;
    uint64_t  last_used;
    uint64_t  salt_id;
    int64_t   expires_at_ms;
    int       pos;
    int       has_logits;
    int       has_kv_backup;
    int32_t  *tokens;
    double    rec_state[MOCK_STATE_DIM];
    float    *kv_bak;
    float    *logits;
} MockSnap;

typedef struct {
    char     magic[8];
    uint32_t version;
    int32_t  n_tokens;
    int32_t  has_logits;
    double   rec_state[MOCK_STATE_DIM];
} MockBinSnapHdr;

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
    double            rec_state[MOCK_STATE_DIM];
    float            *logits;

    uint64_t          snap_clock;
    uint64_t          cur_salt_id;
    uint64_t          live_salt_id;
    int64_t           cur_now_ms;
    int64_t           cache_ttl_ms;
    int               zdr_mode;
    int               zeroized_snaps;
    MockSnap          snaps[MOCK_MAX_SNAPS];

    Qwen4PrefillProgressFn progress_cb;
    void                  *progress_ctx;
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
            uint8_t b = (uint8_t)r;
            b64_encode_small(&b, 1, b64);
        } else {
            uint8_t seq[4] = {
                0xFEu,
                (uint8_t)((r >> 16) & 0xFF),
                (uint8_t)((r >> 8) & 0xFF),
                (uint8_t)(r & 0xFF)
            };
            b64_encode_small(seq, 4, b64);
        }
        fprintf(fp, "%s %d\n", b64, r);
    }
    fclose(fp);
    return 0;
}

static void mock_advance_token(Qwen4Session *s, int pos, int32_t tok_id) {
    s->live_tokens[pos] = tok_id;
    s->live_kv[pos] = (float)((tok_id % 997) + 1) * 0.015625f + (float)(pos % 13) * 0.125f;
    for (int d = 0; d < MOCK_STATE_DIM; d++) {
        double decay = 0.985 + 0.0005 * (double)d;
        double drive = sin((double)(tok_id + 17 * (d + 1)) * 0.013) + cos((double)(pos + d) * 0.007);
        s->rec_state[d] = s->rec_state[d] * decay + drive;
    }
}

static void mock_compute_logits(Qwen4Session *s) {
    const int V = QWEN4_VOCAB_SIZE;
    double kv_acc = 0.0;
    int kv_stride = (s->pos > 64) ? (s->pos / 32) : 1;
    for (int p = 0; p < s->pos; p += kv_stride) {
        kv_acc += (double)s->live_kv[p] * (double)((p % 7) + 1);
    }
    for (int i = 0; i < 512; i++) {
        double v = s->rec_state[i % MOCK_STATE_DIM] * 0.3 + sin(kv_acc + (double)i * 0.11) * 0.2 - 5.0;
        s->logits[i] = (float)v;
    }
    for (int i = 512; i < V; i++) s->logits[i] = -20.0f;

    int32_t want = 'O';
    if (s->pos >= 2 && s->live_tokens[s->pos - 2] == 'O' && s->live_tokens[s->pos - 1] == 'K') {
        want = QWEN4_TOK_IM_END;
    } else if (s->pos >= 1 && s->live_tokens[s->pos - 1] == 'O') {
        want = 'K';
    }
    s->logits[want] = 40.0f;
    s->logits_valid_at = s->pos;
}

static void mock_free_snap_ex(Qwen4Session *s, MockSnap *sn, int zeroize) {
    if (!sn) return;
    if (sn->valid && zeroize && s) s->zeroized_snaps++;
    if (sn->tokens && sn->pos > 0) psionic_secure_zero(sn->tokens, (size_t)sn->pos * sizeof(int32_t));
    if (zeroize) {
        psionic_secure_zero(sn->rec_state, sizeof(sn->rec_state));
        if (sn->kv_bak && sn->pos > 0) psionic_secure_zero(sn->kv_bak, (size_t)sn->pos * sizeof(float));
        if (sn->logits) psionic_secure_zero(sn->logits, (size_t)QWEN4_VOCAB_SIZE * sizeof(float));
    }
    free(sn->tokens);
    free(sn->kv_bak);
    free(sn->logits);
    psionic_secure_zero(sn, sizeof(*sn));
}

const char *qwen4_backend_name(const Qwen4Session *s) { (void)s; return "psionic-mock"; }
int qwen4_probe_hw(Qwen4HwProbe *out) { memset(out, 0, sizeof(*out)); out->ok = 1; return 0; }

int qwen4_session_open(const Qwen4SessionOpts *opts, Qwen4Session **out, char *err, size_t err_bytes) {
    Qwen4Session *s = (Qwen4Session *)calloc(1, sizeof(*s));
    if (!s) return -1;
    if (qwen4_tokenizer_load_tiktoken(&s->tok, opts->gguf_path, err, err_bytes) != QWEN4_OK) {
        free(s);
        return -1;
    }
    s->max_ctx = (opts->max_ctx > 0) ? opts->max_ctx : 32768;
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
    for (int i = 0; i < MOCK_MAX_SNAPS; i++) mock_free_snap_ex(s, &s->snaps[i], s->zdr_mode);
    qwen4_tokenizer_free(&s->tok);
    free(s->live_tokens);
    free(s->live_kv);
    free(s->logits);
    free(s);
}

void qwen4_session_reset(Qwen4Session *s) {
    if (!s) return;
    if (s->zdr_mode && s->live_tokens && s->live_len > 0) {
        psionic_secure_zero(s->live_tokens, (size_t)s->live_len * sizeof(int32_t));
    }
    s->pos = 0;
    s->live_len = 0;
    s->live_salt_id = s->cur_salt_id;
    s->logits_valid_at = -1;
    memset(s->rec_state, 0, sizeof(s->rec_state));
    for (int i = 0; i < 64 && i < s->max_ctx; i++) s->live_kv[i] = -999.0f;
}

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

int qwen4_session_load_lora(Qwen4Session *s, const char *p, const char *id, float sc, char *err, size_t cap) {
    (void)s; (void)p; (void)id; (void)sc; snprintf(err, cap, "disabled"); return -1;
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

int qwen4_prefix_slot_count(const Qwen4Session *s) { return s ? s->active_snaps : 0; }
void qwen4_session_set_ws_drafter(Qwen4Session *s, const Qwen4WorkspaceDrafter *d) { (void)s; (void)d; }

void qwen4_session_set_cache_policy(Qwen4Session *s, uint64_t req_salt_id, int64_t now_ms, int64_t ttl_ms, int zdr_mode) {
    if (!s) return;
    s->cur_salt_id = req_salt_id;
    s->cur_now_ms = now_ms;
    s->cache_ttl_ms = (ttl_ms > 0) ? ttl_ms : 0;
    s->zdr_mode = zdr_mode ? 1 : 0;
    if (s->pos == 0) s->live_salt_id = req_salt_id;
}

int qwen4_prefix_sweep_expired(Qwen4Session *s, int64_t now_ms) {
    if (!s) return 0;
    int64_t eff_now = (now_ms > 0) ? now_ms : s->cur_now_ms;
    if (eff_now <= 0) return 0;
    int n_slots = qwen4_prefix_slot_count(s);
    int swept = 0;
    for (int i = 0; i < n_slots; i++) {
        MockSnap *sn = &s->snaps[i];
        if (!sn->valid) continue;
        coax_t_Q4PrefixSlot m;
        memset(&m, 0, sizeof(m));
        m.valid = 1;
        m.pos = sn->pos;
        m.salt_id = sn->salt_id;
        m.expires_at_ms = sn->expires_at_ms;
        if (q4_slot_expired(m, eff_now)) {
            mock_free_snap_ex(s, sn, 1);
            swept++;
        }
    }
    return swept;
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
            m.kv_live = (s->live_len >= sn->pos &&
                         s->live_salt_id == sn->salt_id &&
                         q4_common_prefix_len(live_rv, sn_rv) == sn->pos) ? 1 : 0;
            m.common_prefix = req ? q4_common_prefix_len(sn_rv, req_rv) : 0;
            m.salt_id = sn->salt_id;
            m.expires_at_ms = sn->expires_at_ms;
        }
        out[i] = m;
    }
}

void qwen4_prefix_preserve_resident(Qwen4Session *s) {
    if (!s || s->pos <= 0 || !s->live_tokens || s->live_len < s->pos || s->pos > MOCK_SNAP_KV_MAX) return;
    (void)qwen4_prefix_sweep_expired(s, s->cur_now_ms);
    int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[MOCK_MAX_SNAPS];
    _Bool matches[MOCK_MAX_SNAPS];
    mock_build_slots(s, s->live_tokens, s->pos, slots);
    for (int i = 0; i < n_slots; i++) {
        matches[i] = (slots[i].valid && slots[i].common_prefix == slots[i].pos) ? 1 : 0;
    }
    coax_rv_t_Q4PrefixSlot srv = { slots, n_slots };
    coax_rv_bool mrv = { matches, n_slots };
    if (q4_resident_needs_backup_salted(srv, n_slots, s->pos, s->live_salt_id, s->cur_now_ms, mrv)) {
        uint64_t saved_salt = s->cur_salt_id;
        s->cur_salt_id = s->live_salt_id;
        qwen4_prefix_save(s, s->live_tokens, s->pos);
        s->cur_salt_id = saved_salt;
    }
}

void qwen4_prefix_save(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens <= 0 || n_tokens != s->pos || n_tokens > s->max_ctx) return;
    (void)qwen4_prefix_sweep_expired(s, s->cur_now_ms);
    int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[MOCK_MAX_SNAPS];
    mock_build_slots(s, tokens, n_tokens, slots);
    coax_rv_t_Q4PrefixSlot srv = { slots, n_slots };
    coax_t_Q4PrefixSavePlan plan = q4_prefix_plan_save_salted(
        srv, n_slots, n_tokens, s->max_ctx, s->cur_salt_id, s->cur_now_ms);
    if (plan.action == 0 || plan.slot < 0 || plan.slot >= n_slots) return;

    MockSnap next_sn;
    memset(&next_sn, 0, sizeof(next_sn));
    next_sn.tokens = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    memcpy(next_sn.tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    memcpy(next_sn.rec_state, s->rec_state, sizeof(next_sn.rec_state));
    if (s->logits_valid_at == n_tokens) {
        next_sn.logits = (float *)malloc(QWEN4_VOCAB_SIZE * sizeof(float));
        memcpy(next_sn.logits, s->logits, QWEN4_VOCAB_SIZE * sizeof(float));
        next_sn.has_logits = 1;
    }
    if (plan.save_kv_backup && n_tokens <= MOCK_SNAP_KV_MAX) {
        next_sn.kv_bak = (float *)malloc((size_t)n_tokens * sizeof(float));
        memcpy(next_sn.kv_bak, s->live_kv, (size_t)n_tokens * sizeof(float));
        next_sn.has_kv_backup = 1;
    }
    next_sn.pos = n_tokens;
    next_sn.last_used = ++s->snap_clock;
    next_sn.salt_id = s->cur_salt_id;
    next_sn.expires_at_ms = (s->cache_ttl_ms > 0 && s->cur_now_ms > 0) ? (s->cur_now_ms + s->cache_ttl_ms) : 0;
    next_sn.valid = 1;
    s->live_salt_id = s->cur_salt_id;

    int sl = (int)plan.slot;
    mock_free_snap_ex(s, &s->snaps[sl], s->zdr_mode);
    s->snaps[sl] = next_sn;
}

int qwen4_prefix_restore(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s) return 0;
    (void)qwen4_prefix_sweep_expired(s, s->cur_now_ms);
    if (!tokens || n_tokens <= 0) {
        qwen4_prefix_preserve_resident(s);
        qwen4_session_reset(s);
        return 0;
    }
    int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[MOCK_MAX_SNAPS];
    mock_build_slots(s, tokens, n_tokens, slots);
    coax_rv_t_Q4PrefixSlot srv = { slots, n_slots };
    coax_t_Q4PrefixRestorePlan plan = q4_prefix_plan_restore_salted(
        srv, n_slots, n_tokens, 1, s->cur_salt_id, s->cur_now_ms);
    if (!plan.hit || plan.slot < 0 || plan.slot >= n_slots) {
        if (plan.preserve_resident) qwen4_prefix_preserve_resident(s);
        qwen4_session_reset(s);
        return 0;
    }
    int best = (int)plan.slot;
    s->snaps[best].last_used = ++s->snap_clock;
    if (plan.preserve_resident && n_slots > 1) {
        qwen4_prefix_preserve_resident(s);
    }
    MockSnap *sn = &s->snaps[best];
    memcpy(s->rec_state, sn->rec_state, sizeof(s->rec_state));
    if (plan.need_kv_upload && sn->has_kv_backup) {
        memcpy(s->live_kv, sn->kv_bak, (size_t)sn->pos * sizeof(float));
        memcpy(s->live_tokens, sn->tokens, (size_t)sn->pos * sizeof(int32_t));
    }
    s->live_len = sn->pos;
    s->pos = sn->pos;
    s->live_salt_id = sn->salt_id;
    if (sn->has_logits && sn->logits) {
        memcpy(s->logits, sn->logits, QWEN4_VOCAB_SIZE * sizeof(float));
        s->logits_valid_at = sn->pos;
    } else {
        s->logits_valid_at = -1;
    }
    sn->last_used = ++s->snap_clock;
    return sn->pos;
}

/* Strong binary state save/load hooks (> 8 KB payload so multi-chunk PSQ4ENC2 framing is exercised!) */
int qwen4_prefix_save_file(Qwen4Session *s, const int32_t *tokens, int n_tokens, const char *path) {
    if (!s || !tokens || n_tokens <= 0 || n_tokens != s->pos || !path || !path[0]) return -1;
    qwen4_prefix_save(s, tokens, n_tokens);
    char tmp_path[1024];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", path, (int)getpid());
    FILE *fp = psionic_fopen_0600_write(tmp_path);
    if (!fp) return -1;

    MockBinSnapHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "MOCKQ4B1", 8);
    hdr.version = 1u;
    hdr.n_tokens = n_tokens;
    hdr.has_logits = (s->logits_valid_at == n_tokens) ? 1 : 0;
    memcpy(hdr.rec_state, s->rec_state, sizeof(hdr.rec_state));

    /* Include 2048 floats (8192 bytes) of logits slice so payload spans >= 3 XChaCha20-Poly1305 chunks */
    int ok = 1;
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) ok = 0;
    if (ok && fwrite(tokens, sizeof(int32_t), (size_t)n_tokens, fp) != (size_t)n_tokens) ok = 0;
    if (ok && fwrite(s->live_kv, sizeof(float), (size_t)n_tokens, fp) != (size_t)n_tokens) ok = 0;
    if (ok && hdr.has_logits && fwrite(s->logits, sizeof(float), 2048u, fp) != 2048u) ok = 0;
    if (fclose(fp) != 0) ok = 0;
    if (!ok || rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    (void)chmod(path, 0600);
    return 0;
}

int qwen4_prefix_load_bytes(Qwen4Session *s, const uint8_t *data, size_t len, int32_t **out_tokens, int *out_n_tokens) {
    if (out_tokens) *out_tokens = NULL;
    if (out_n_tokens) *out_n_tokens = 0;
    if (!s || !data || len < sizeof(MockBinSnapHdr)) return -1;

    MockBinSnapHdr hdr;
    memcpy(&hdr, data, sizeof(hdr));
    if (memcmp(hdr.magic, "MOCKQ4B1", 8) != 0 || hdr.version != 1u ||
        hdr.n_tokens <= 0 || hdr.n_tokens > s->max_ctx) {
        return -1;
    }
    size_t want = sizeof(MockBinSnapHdr) + (size_t)hdr.n_tokens * sizeof(int32_t) +
                  (size_t)hdr.n_tokens * sizeof(float) + (hdr.has_logits ? (2048u * sizeof(float)) : 0u);
    if (len != want) return -1;

    size_t cur = sizeof(MockBinSnapHdr);
    int32_t *tok_copy = (int32_t *)malloc((size_t)hdr.n_tokens * sizeof(int32_t));
    if (!tok_copy) return -1;
    memcpy(tok_copy, data + cur, (size_t)hdr.n_tokens * sizeof(int32_t));
    cur += (size_t)hdr.n_tokens * sizeof(int32_t);

    memcpy(s->live_tokens, tok_copy, (size_t)hdr.n_tokens * sizeof(int32_t));
    memcpy(s->live_kv, data + cur, (size_t)hdr.n_tokens * sizeof(float));
    cur += (size_t)hdr.n_tokens * sizeof(float);
    memcpy(s->rec_state, hdr.rec_state, sizeof(s->rec_state));
    s->pos = hdr.n_tokens;
    s->live_len = hdr.n_tokens;
    s->live_salt_id = s->cur_salt_id;
    if (hdr.has_logits) {
        for (int i = 0; i < QWEN4_VOCAB_SIZE; i++) s->logits[i] = -20.0f;
        memcpy(s->logits, data + cur, 2048u * sizeof(float));
        s->logits_valid_at = hdr.n_tokens;
    } else {
        s->logits_valid_at = -1;
    }
    qwen4_prefix_save(s, tok_copy, hdr.n_tokens);
    if (out_tokens) *out_tokens = tok_copy;
    else free(tok_copy);
    if (out_n_tokens) *out_n_tokens = hdr.n_tokens;
    return 0;
}

int qwen4_prefix_load_mmap(Qwen4Session *s, const char *path, int32_t **out_tokens, int *out_n_tokens) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); return -1; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    int rc = (got == (size_t)sz) ? qwen4_prefix_load_bytes(s, buf, got, out_tokens, out_n_tokens) : -1;
    free(buf);
    return rc;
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
    for (int i = 0; i < n_tokens; i++) {
        mock_advance_token(s, s->pos + i, tokens[i]);
    }
    s->pos += n_tokens;
    s->live_len = s->pos;
    if (compute_last_logits) mock_compute_logits(s);
    else s->logits_valid_at = -1;
    return 0;
}

int qwen4_prefill(Qwen4Session *s, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    return qwen4_prefill_multimodal(s, tokens, NULL, NULL, NULL, n_tokens, compute_last_logits);
}

int qwen4_step(Qwen4Session *s, int32_t token_id, int compute_logits) {
    if (s->pos + 1 > s->max_ctx) return -1;
    mock_advance_token(s, s->pos, token_id);
    s->pos += 1;
    s->live_len = s->pos;
    if (compute_logits) mock_compute_logits(s);
    else s->logits_valid_at = -1;
    return 0;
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

/* ---- Loopback Socket & Filesystem Helpers ---- */

typedef struct {
    ServerState *sv;
    int          lfd;
} ServerRunner;

static void *server_thread_fn(void *arg) {
    ServerRunner *sr = (ServerRunner *)arg;
    q4_server_run_loop(sr->sv, sr->lfd);
    return NULL;
}

static int connect_loopback(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int http_custom_request(int port, const char *method, const char *path,
                               const char *host_hdr_override, const char *extra_hdrs,
                               const char *body, int *out_status, Buf *out_resp) {
    int fd = connect_loopback(port);
    if (fd < 0) return -1;
    size_t blen = body ? strlen(body) : 0;
    Buf req = {0};
    char def_host[64];
    snprintf(def_host, sizeof(def_host), "127.0.0.1:%d", port);
    const char *use_host = host_hdr_override ? host_hdr_override : def_host;
    buf_addf(&req, "%s %s HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n"
                   "%sContent-Length: %zu\r\nConnection: close\r\n\r\n",
             method, path, use_host, extra_hdrs ? extra_hdrs : "", blen);
    if (blen > 0) buf_add(&req, body, blen);
    if (write_all(fd, req.data, req.len) != 0) {
        buf_free(&req);
        close(fd);
        return -1;
    }
    buf_free(&req);
    char tmp[4096];
    ssize_t n = 0;
    while ((n = recv(fd, tmp, sizeof(tmp), 0)) > 0) {
        buf_add(out_resp, tmp, (size_t)n);
    }
    close(fd);
    if (!out_resp->data || sscanf(out_resp->data, "HTTP/%*s %d", out_status) != 1) return -1;
    return 0;
}

static int parse_cached_tokens_from_resp(const Buf *resp) {
    if (!resp || !resp->data) return -1;
    const char *p = strstr(resp->data, "\"cached_tokens\":");
    if (!p) return -1;
    return atoi(p + 16);
}

static int count_files_in_dir(const char *dir_path) {
    DIR *dp = opendir(dir_path);
    if (!dp) return 0;
    int count = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        count++;
    }
    closedir(dp);
    return count;
}

/* Removed single-file helper in favor of full directory audit in Phase 2 */

static void rm_rf_temp(const char *dir_path) {
    DIR *dp = opendir(dir_path);
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
            char sub[1024];
            snprintf(sub, sizeof(sub), "%s/%s", dir_path, de->d_name);
            struct stat st;
            if (stat(sub, &st) == 0 && S_ISDIR(st.st_mode)) rm_rf_temp(sub);
            else unlink(sub);
        }
        closedir(dp);
    }
    rmdir(dir_path);
}

static double cosine_similarity_512(const float *a, const float *b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < 512; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return dot / (sqrt(na) * sqrt(nb));
}

int main(void) {
    (void)on_sigint;
    signal(SIGPIPE, SIG_IGN);

    char tmp_dir[] = "/tmp/psionic-ir1-qwen4-XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);

    char tik_path[512], key1_path[512], key2_path[512], enc_cache_dir[512], zdr_cache_dir[512], cap_dir[512];
    snprintf(tik_path, sizeof(tik_path), "%s/qwen4.tiktoken", tmp_dir);
    snprintf(key1_path, sizeof(key1_path), "%s/master1.key", tmp_dir);
    snprintf(key2_path, sizeof(key2_path), "%s/master2.key", tmp_dir);
    snprintf(enc_cache_dir, sizeof(enc_cache_dir), "%s/enc_cache", tmp_dir);
    snprintf(zdr_cache_dir, sizeof(zdr_cache_dir), "%s/zdr_cache", tmp_dir);
    snprintf(cap_dir, sizeof(cap_dir), "%s/cap", tmp_dir);
    CHECK(build_synthetic_tiktoken_file(tik_path) == 0);

    {
        FILE *kf1 = psionic_fopen_0600_write(key1_path);
        CHECK(kf1 != NULL);
        fprintf(kf1, "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n");
        fclose(kf1);
        FILE *kf2 = psionic_fopen_0600_write(key2_path);
        CHECK(kf2 != NULL);
        fprintf(kf2, "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210\n");
        fclose(kf2);
    }

    static const char *k_shared_chat_body =
        "{\"model\":\"qwen4-35b-a3b-test\",\"max_tokens\":8,\"enable_thinking\":false,\"temperature\":0.0,"
        "\"messages\":["
        "{\"role\":\"system\",\"content\":\"CONFIDENTIAL_SYSTEM_SENTINEL_ALPHA_9981: You are an isolated tenant inference worker handling sensitive repository secrets.\"},"
        "{\"role\":\"user\",\"content\":\"Verify deterministic prefix isolation across multi-tenant sessions and reply OK.\"}"
        "]}";

    /* =========================================================================
       PHASE 1: Host/Origin HTTP 403 Lockdown, Dynamic CORS, & Multi-Tenant Salt Isolation
       ========================================================================= */
    {
        Qwen4SessionOpts opts = {0};
        opts.gguf_path = tik_path;
        opts.max_ctx = 16384;
        opts.prefix_slots = 4;

        Qwen4Session *sess = NULL;
        char err[512] = {0};
        CHECK(qwen4_session_open(&opts, &sess, err, sizeof(err)) == 0);

        ServerState sv;
        CHECK(q4_server_init_state(&sv, sess, tik_path, "qwen4-35b-a3b-test", 0, 0, NULL, err, sizeof(err)) == 0);
        snprintf(sv.prefix_cache_dir, sizeof(sv.prefix_cache_dir), "%s", enc_cache_dir);
        CHECK(q4_server_configure_security(&sv, "127.0.0.1", "pylon.internal", "https://console.openagents.com",
                                           0, 0, 1, key1_path, err, sizeof(err)) == 0);

        int port = 0;
        int lfd = q4_server_bind_listen("127.0.0.1", 0, &port);
        CHECK(lfd >= 0 && port > 0);
        ServerRunner sr = { &sv, lfd };
        pthread_t srv_th;
        CHECK(pthread_create(&srv_th, NULL, server_thread_fn, &sr) == 0);

        /* 1a. Host & Origin DNS-rebinding / browser CSRF lockdown */
        int status = 0;
        Buf resp = {0};
        CHECK(http_custom_request(port, "GET", "/health", "evil.example:8091", NULL, NULL, &status, &resp) == 0);
        CHECK(status == 403);
        CHECK(strstr(resp.data, "Access-Control-Allow-Origin: *") == NULL);
        buf_free(&resp);

        CHECK(http_custom_request(port, "GET", "/health", "127.0.0.1.evil.example", NULL, NULL, &status, &resp) == 0);
        CHECK(status == 403);
        buf_free(&resp);

        CHECK(http_custom_request(port, "GET", "/health", NULL, "Origin: https://evil.example\r\n", NULL, &status, &resp) == 0);
        CHECK(status == 403);
        buf_free(&resp);

        CHECK(http_custom_request(port, "GET", "/health", NULL, "Origin: null\r\n", NULL, &status, &resp) == 0);
        CHECK(status == 403);
        buf_free(&resp);

        /* Allowed loopback Origin echoes exact Origin + Vary: Origin (never '*') */
        CHECK(http_custom_request(port, "GET", "/health", NULL, "Origin: http://localhost:3000\r\n", NULL, &status, &resp) == 0);
        CHECK(status == 200);
        CHECK(strstr(resp.data, "Access-Control-Allow-Origin: http://localhost:3000\r\n") != NULL);
        CHECK(strstr(resp.data, "Vary: Origin\r\n") != NULL);
        CHECK(strstr(resp.data, "Access-Control-Allow-Origin: *") == NULL);
        CHECK(strstr(resp.data, "\"disk_cache_encrypted\":true") != NULL);
        buf_free(&resp);

        /* Explicit --allow-host & --allow-origin admitted; mismatched origin rejected */
        CHECK(http_custom_request(port, "GET", "/health", "pylon.internal:443",
                                  "Origin: https://console.openagents.com\r\n", NULL, &status, &resp) == 0);
        CHECK(status == 200);
        CHECK(strstr(resp.data, "Access-Control-Allow-Origin: https://console.openagents.com\r\n") != NULL);
        buf_free(&resp);

        CHECK(http_custom_request(port, "GET", "/health", "pylon.internal:443",
                                  "Origin: https://attacker.openagents.com\r\n", NULL, &status, &resp) == 0);
        CHECK(status == 403);
        buf_free(&resp);

        /* 1b. Cross-tenant salted prefix isolation + workspace drafter isolation */
        /* Tenant A Turn 1 (cold) -> cached_tokens == 0 */
        CHECK(http_custom_request(port, "POST", "/v1/chat/completions", NULL,
                                  "X-Psionic-Cache-Salt: tenant-alpha\r\n", k_shared_chat_body, &status, &resp) == 0);
        CHECK(status == 200);
        CHECK(parse_cached_tokens_from_resp(&resp) == 0);
        buf_free(&resp);

        /* Tenant A Turn 2 (repeat) -> hits Tenant A prefix! */
        CHECK(http_custom_request(port, "POST", "/v1/chat/completions", NULL,
                                  "X-Psionic-Cache-Salt: tenant-alpha\r\n", k_shared_chat_body, &status, &resp) == 0);
        CHECK(status == 200);
        int ta_cached = parse_cached_tokens_from_resp(&resp);
        CHECK(ta_cached > 40);
        buf_free(&resp);

        /* Tenant B with byte-identical prompt & different X-Psionic-Cache-Salt -> MUST observe cached_tokens == 0! */
        CHECK(http_custom_request(port, "POST", "/v1/chat/completions", NULL,
                                  "X-Psionic-Cache-Salt: tenant-beta\r\n", k_shared_chat_body, &status, &resp) == 0);
        CHECK(status == 200);
        CHECK(parse_cached_tokens_from_resp(&resp) == 0);
        buf_free(&resp);

        /* Tenant C with Authorization: Bearer token -> MUST observe cached_tokens == 0! */
        CHECK(http_custom_request(port, "POST", "/v1/chat/completions", NULL,
                                  "Authorization: Bearer sk-tenant-gamma-secret-991\r\n", k_shared_chat_body, &status, &resp) == 0);
        CHECK(status == 200);
        CHECK(parse_cached_tokens_from_resp(&resp) == 0);
        buf_free(&resp);

        /* Tenant A returns for Turn 3 -> its backed-up tenant-alpha slot is STILL intact! */
        CHECK(http_custom_request(port, "POST", "/v1/chat/completions", NULL,
                                  "X-Psionic-Cache-Salt: tenant-alpha\r\n", k_shared_chat_body, &status, &resp) == 0);
        CHECK(status == 200);
        CHECK(parse_cached_tokens_from_resp(&resp) == ta_cached);
        buf_free(&resp);

        fprintf(stderr, "[ir1-qwen4] Phase 1 PASS: Host/Origin 403 lockdown + cross-tenant isolation (ta_cached=%d, tb=0, tc=0)\n", ta_cached);

        /* Shut down Server 1 cleanly so we test COLD restart from encrypted .q4p on disk! */
        q4_atomic_store_int(&sv.stop_flag, 1);
        q4_sock_close(lfd);
        pthread_join(srv_th, NULL);
        q4_server_destroy_state(&sv);
        qwen4_session_close(sess);
    }

    /* =========================================================================
       PHASE 2: 0700/0600 Permissions, PSQ4ENC2 Ciphertext Inspection, Cold Restore
                Cosine=1.00000000 Parity, Wrong-Key Refusal, & 1-Bit Tamper Refusal
       ========================================================================= */
    {
        struct stat st_dir;
        CHECK(stat(enc_cache_dir, &st_dir) == 0);
        CHECK((st_dir.st_mode & 0777) == 0700);

        /* Cold Server 2 with SAME master key: Tenant D misses, Tenant A cold-restores from encrypted .q4p! */
        Qwen4SessionOpts opts = {0};
        opts.gguf_path = tik_path;
        opts.max_ctx = 16384;
        opts.prefix_slots = 4;
        Qwen4Session *sess2 = NULL, *ref_sess = NULL;
        char err[512] = {0};
        CHECK(qwen4_session_open(&opts, &sess2, err, sizeof(err)) == 0);
        CHECK(qwen4_session_open(&opts, &ref_sess, err, sizeof(err)) == 0);

        ServerState sv2;
        CHECK(q4_server_init_state(&sv2, sess2, tik_path, "qwen4-35b-a3b-test", 0, 0, NULL, err, sizeof(err)) == 0);
        snprintf(sv2.prefix_cache_dir, sizeof(sv2.prefix_cache_dir), "%s", enc_cache_dir);
        CHECK(q4_server_configure_security(&sv2, "127.0.0.1", NULL, NULL, 0, 0, 1, key1_path, err, sizeof(err)) == 0);

        PsionicTenantCtx tc_wrong, tc_alpha;
        CHECK(psionic_derive_tenant_from_parts(sv2.cache_master_key, "", "tenant-delta", &tc_wrong) == 0);
        CHECK(psionic_derive_tenant_from_parts(sv2.cache_master_key, "", "tenant-alpha", &tc_alpha) == 0);

        /* Audit EVERY .q4p file in enc_cache_dir:
           - all files must be exact 0600, >8KB multi-chunk PSQ4ENC2, with 0 plaintext leakage
           - tc_wrong (tenant-delta) must fail closed on 100% of files
           - tc_alpha must open only Tenant A's file(s) and fail closed on Tenant B & Tenant C's files! */
        char q4p_file[768] = {0};
        int total_q4p = 0, alpha_opens = 0, alpha_refused = 0, loaded_n = 0;
        {
            DIR *dp = opendir(enc_cache_dir);
            CHECK(dp != NULL);
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                size_t nl = strlen(de->d_name);
                if (nl <= 4 || strcmp(de->d_name + nl - 4, ".q4p") != 0) continue;
                total_q4p++;
                char cand[768];
                snprintf(cand, sizeof(cand), "%s/%s", enc_cache_dir, de->d_name);
                struct stat st_f;
                CHECK(stat(cand, &st_f) == 0);
                CHECK((st_f.st_mode & 0777) == 0600);
                CHECK(st_f.st_size > (off_t)(80 + 8192));

                FILE *cfp = fopen(cand, "rb");
                CHECK(cfp != NULL);
                size_t csz = (size_t)st_f.st_size;
                uint8_t *cbuf = (uint8_t *)malloc(csz);
                CHECK(cbuf != NULL && fread(cbuf, 1, csz, cfp) == csz);
                fclose(cfp);
                CHECK(memcmp(cbuf, "PSQ4ENC2", 8) == 0);
                for (size_t i = 0; i + 8 <= csz; i++) {
                    CHECK(memcmp(cbuf + i, "MOCKQ4B1", 8) != 0);
                    CHECK(memcmp(cbuf + i, "PSQ4SNP1", 8) != 0);
                    CHECK(memcmp(cbuf + i, "CONFIDEN", 8) != 0);
                }
                free(cbuf);

                int tmp_n = 0;
                CHECK(load_prefix_snapshot_for_tenant(&sv2, &tc_wrong, cand, &tmp_n) != 0);
                CHECK(tmp_n == 0);

                qwen4_session_reset(sess2);
                apply_request_tenant_policy_locked(&sv2, &tc_alpha, wall_epoch_ms());
                if (load_prefix_snapshot_for_tenant(&sv2, &tc_alpha, cand, &tmp_n) == 0 && tmp_n > 0) {
                    alpha_opens++;
                    snprintf(q4p_file, sizeof(q4p_file), "%s", cand);
                } else {
                    alpha_refused++;
                }
            }
            closedir(dp);
        }
        CHECK(total_q4p >= 3 && alpha_opens >= 1 && alpha_refused >= 2);
        /* Reset sess2 back to completely cold before starting Server 2! */
        for (int si = 0; si < MOCK_MAX_SNAPS; si++) mock_free_snap_ex(sess2, &sess2->snaps[si], 1);
        qwen4_session_reset(sess2);

        struct stat st_file;
        CHECK(stat(q4p_file, &st_file) == 0);
        FILE *efp = fopen(q4p_file, "rb");
        CHECK(efp != NULL);
        size_t esz = (size_t)st_file.st_size;
        uint8_t *ebuf = (uint8_t *)malloc(esz);
        CHECK(ebuf != NULL && fread(ebuf, 1, esz, efp) == esz);
        fclose(efp);

        int port2 = 0;
        int lfd2 = q4_server_bind_listen("127.0.0.1", 0, &port2);
        CHECK(lfd2 >= 0);
        ServerRunner sr2 = { &sv2, lfd2 };
        pthread_t srv_th2;
        CHECK(pthread_create(&srv_th2, NULL, server_thread_fn, &sr2) == 0);

        int status = 0;
        Buf resp = {0};
        /* Tenant D cold on Server 2 -> cached_tokens == 0 */
        CHECK(http_custom_request(port2, "POST", "/v1/chat/completions", NULL,
                                  "X-Psionic-Cache-Salt: tenant-delta\r\n", k_shared_chat_body, &status, &resp) == 0);
        CHECK(status == 200 && parse_cached_tokens_from_resp(&resp) == 0);
        buf_free(&resp);

        /* Tenant A cold on Server 2 -> auto-loads & decrypts Tenant A's PSQ4ENC2 .q4p from disk! */
        CHECK(http_custom_request(port2, "POST", "/v1/chat/completions", NULL,
                                  "X-Psionic-Cache-Salt: tenant-alpha\r\n", k_shared_chat_body, &status, &resp) == 0);
        CHECK(status == 200);
        int cold_disk_cached = parse_cached_tokens_from_resp(&resp);
        CHECK(cold_disk_cached > 40);
        buf_free(&resp);

        q4_atomic_store_int(&sv2.stop_flag, 1);
        q4_sock_close(lfd2);
        pthread_join(srv_th2, NULL);

        /* Verify exact cosine == 1.00000000 logit parity between decrypted .q4p state and fresh prefill */
        qwen4_session_reset(sess2);
        apply_request_tenant_policy_locked(&sv2, &tc_alpha, wall_epoch_ms());
        CHECK(load_prefix_snapshot_for_tenant(&sv2, &tc_alpha, q4p_file, &loaded_n) == 0 && loaded_n > 0);
        CHECK(qwen4_prefill(ref_sess, sess2->live_tokens, loaded_n, 1) == 0);
        double cos_sim = cosine_similarity_512(qwen4_logits(sess2), qwen4_logits(ref_sess));
        CHECK(fabs(cos_sim - 1.0) < 1e-7);

        /* Verify wrong master key file fails closed */
        ServerState sv_badkey;
        CHECK(q4_server_init_state(&sv_badkey, ref_sess, tik_path, "qwen4-35b-a3b-test", 0, 0, NULL, err, sizeof(err)) == 0);
        CHECK(q4_server_configure_security(&sv_badkey, "127.0.0.1", NULL, NULL, 0, 0, 1, key2_path, err, sizeof(err)) == 0);
        PsionicTenantCtx tc_badkey;
        CHECK(psionic_derive_tenant_from_parts(sv_badkey.cache_master_key, "", "tenant-alpha", &tc_badkey) == 0);
        CHECK(load_prefix_snapshot_for_tenant(&sv_badkey, &tc_badkey, q4p_file, &loaded_n) != 0);
        q4_server_destroy_state(&sv_badkey);

        /* Verify 1-bit header tamper AND 1-bit chunk-2 ciphertext tamper BOTH fail closed atomically */
        char tamper_hdr_path[768], tamper_body_path[768], downgrade_path[768];
        snprintf(tamper_hdr_path, sizeof(tamper_hdr_path), "%s/tamper_hdr.q4p", tmp_dir);
        snprintf(tamper_body_path, sizeof(tamper_body_path), "%s/tamper_body.q4p", tmp_dir);
        snprintf(downgrade_path, sizeof(downgrade_path), "%s/downgrade_plain.q4p", tmp_dir);

        ebuf[20] ^= 0x01u; /* flip 1 bit in authenticated header */
        FILE *tf1 = psionic_fopen_0600_write(tamper_hdr_path);
        CHECK(tf1 && fwrite(ebuf, 1, esz, tf1) == esz && fclose(tf1) == 0);
        ebuf[20] ^= 0x01u;

        ebuf[80 + 4200] ^= 0x80u; /* flip 1 bit inside chunk #1 ciphertext */
        FILE *tf2 = psionic_fopen_0600_write(tamper_body_path);
        CHECK(tf2 && fwrite(ebuf, 1, esz, tf2) == esz && fclose(tf2) == 0);
        free(ebuf);

        CHECK(load_prefix_snapshot_for_tenant(&sv2, &tc_alpha, tamper_hdr_path, &loaded_n) != 0);
        CHECK(load_prefix_snapshot_for_tenant(&sv2, &tc_alpha, tamper_body_path, &loaded_n) != 0);

        /* Verify plaintext downgrade file is refused when encrypt_disk_cache == 1 */
        CHECK(qwen4_prefix_save_file(ref_sess, ref_sess->live_tokens, ref_sess->pos, downgrade_path) == 0);
        CHECK(load_prefix_snapshot_for_tenant(&sv2, &tc_alpha, downgrade_path, &loaded_n) != 0);

        fprintf(stderr, "[ir1-qwen4] Phase 2 PASS: 0700/0600 modes, PSQ4ENC2 cold restore (cached=%d, cosine=%.8f), tamper/wrong-key/downgrade refused\n",
                cold_disk_cached, cos_sim);

        psionic_secure_zero(&tc_wrong, sizeof(tc_wrong));
        psionic_secure_zero(&tc_alpha, sizeof(tc_alpha));
        psionic_secure_zero(&tc_badkey, sizeof(tc_badkey));
        q4_server_destroy_state(&sv2);
        qwen4_session_close(sess2);
        qwen4_session_close(ref_sess);
    }

    /* =========================================================================
       PHASE 3: --zdr Zero-Data-Retention Mode (Capture Refusal, 0 Disk Writes,
                1-Second TTL Expiry, & Host RAM Zeroization)
       ========================================================================= */
    {
        Qwen4SessionOpts opts = {0};
        opts.gguf_path = tik_path;
        opts.max_ctx = 16384;
        opts.prefix_slots = 4;
        Qwen4Session *zsess = NULL;
        char err[512] = {0};
        CHECK(qwen4_session_open(&opts, &zsess, err, sizeof(err)) == 0);

        /* --zdr MUST refuse --capture-jsonl */
        ServerState sv_forbid;
        CHECK(q4_server_init_state(&sv_forbid, zsess, tik_path, "qwen4-zdr", 0, 0, cap_dir, err, sizeof(err)) == 0);
        CHECK(q4_server_configure_security(&sv_forbid, "127.0.0.1", NULL, NULL, 1, 1, 0, NULL, err, sizeof(err)) != 0);
        q4_server_destroy_state(&sv_forbid);

        /* Now start valid --zdr server with --cache-ttl-sec 1 */
        ServerState zsv;
        CHECK(q4_server_init_state(&zsv, zsess, tik_path, "qwen4-zdr", 0, 0, NULL, err, sizeof(err)) == 0);
        snprintf(zsv.prefix_cache_dir, sizeof(zsv.prefix_cache_dir), "%s", zdr_cache_dir);
        CHECK(q4_server_configure_security(&zsv, "127.0.0.1", NULL, NULL, 1, 1, 0, NULL, err, sizeof(err)) == 0);
        CHECK(zsv.prefix_cache_dir[0] == '\0');

        int zport = 0;
        int zlfd = q4_server_bind_listen("127.0.0.1", 0, &zport);
        CHECK(zlfd >= 0);
        ServerRunner zsr = { &zsv, zlfd };
        pthread_t zth;
        CHECK(pthread_create(&zth, NULL, server_thread_fn, &zsr) == 0);

        int status = 0;
        Buf resp = {0};
        CHECK(http_custom_request(zport, "GET", "/health", NULL, NULL, NULL, &status, &resp) == 0);
        CHECK(status == 200 && strstr(resp.data, "\"zdr\":true") != NULL && strstr(resp.data, "\"cache_ttl_sec\":1") != NULL);
        buf_free(&resp);

        static const char *k_followup_chat_body =
            "{\"model\":\"qwen4-35b-a3b-test\",\"max_tokens\":8,\"enable_thinking\":false,\"temperature\":0.0,"
            "\"messages\":["
            "{\"role\":\"system\",\"content\":\"CONFIDENTIAL_SYSTEM_SENTINEL_ALPHA_9981: You are an isolated tenant inference worker handling sensitive repository secrets.\"},"
            "{\"role\":\"user\",\"content\":\"Verify deterministic prefix isolation across multi-tenant sessions and reply OK.\"},"
            "{\"role\":\"assistant\",\"content\":\"OK\"},"
            "{\"role\":\"user\",\"content\":\"Follow-up turn 2: confirm RAM slot hit before TTL and miss after TTL.\"}"
            "]}";

        /* Turn 1 + immediate multi-turn Turn 2 (< 1s TTL) -> RAM hit, other tenant misses, 0 files on disk! */
        CHECK(http_custom_request(zport, "POST", "/v1/chat/completions", NULL,
                                  "X-Psionic-Cache-Salt: zdr-user\r\n", k_shared_chat_body, &status, &resp) == 0);
        CHECK(status == 200 && parse_cached_tokens_from_resp(&resp) == 0);
        buf_free(&resp);

        CHECK(http_custom_request(zport, "POST", "/v1/chat/completions", NULL,
                                  "X-Psionic-Cache-Salt: zdr-user\r\n", k_followup_chat_body, &status, &resp) == 0);
        CHECK(status == 200 && parse_cached_tokens_from_resp(&resp) > 250);
        buf_free(&resp);

        CHECK(http_custom_request(zport, "POST", "/v1/chat/completions", NULL,
                                  "X-Psionic-Cache-Salt: other-zdr-user\r\n", k_followup_chat_body, &status, &resp) == 0);
        CHECK(status == 200 && parse_cached_tokens_from_resp(&resp) == 0);
        buf_free(&resp);

        struct stat st_zdr;
        CHECK(stat(zdr_cache_dir, &st_zdr) != 0);
        CHECK(count_files_in_dir(zdr_cache_dir) == 0);

        /* Wait 1.1s for --cache-ttl-sec 1 expiration -> Turn 3 MUST miss and sweep/zeroize expired slots! */
        q4_sleep_ms(1100);
        int z_before = zsess->zeroized_snaps;
        CHECK(http_custom_request(zport, "POST", "/v1/chat/completions", NULL,
                                  "X-Psionic-Cache-Salt: zdr-user\r\n", k_followup_chat_body, &status, &resp) == 0);
        CHECK(status == 200 && parse_cached_tokens_from_resp(&resp) == 0);
        CHECK(zsess->zeroized_snaps > z_before);
        buf_free(&resp);

        fprintf(stderr, "[ir1-qwen4] Phase 3 PASS: --zdr refused capture, 0 disk files, 1s TTL expired & zeroized %d RAM slots\n",
                zsess->zeroized_snaps);

        q4_atomic_store_int(&zsv.stop_flag, 1);
        q4_sock_close(zlfd);
        pthread_join(zth, NULL);
        q4_server_destroy_state(&zsv);
        qwen4_session_close(zsess);
    }

    rm_rf_temp(tmp_dir);
    fprintf(stderr, "ALL ir1_qwen4_security_test CHECKS PASSED (ASan/UBSan clean)!\n");
    return 0;
}
