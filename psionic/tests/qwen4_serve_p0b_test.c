/* Firm reason: 5 (pure-C11 unit & loopback socket integration test for Issue #1182 P0B
   upgrades in psionic/platform/qwen4-serve.c and psionic/lib/qwen4/{prefix-lru,chat-encode,tool-parse}.coax:
   verifies <50ms client-disconnect abort during prefill & decode with partial prefix retention,
   lock-free <15ms /health & /v1/models + HTTP 503 engine_busy fail-fast admission, 4-slot
   coalescing LRU prefix cache across >8192-token contexts + cache_prompt:false resident KV
   preservation with cosine=1.00000000 logit parity, adaptive reasoning_effort + deterministic
   \n</think>\n budget closer, empty tools:[] sanitization + tool_choice none/required/named
   enforcement + Zod scalar coercion, and --capture-jsonl ATIF v1.6 TrainingTrace recording). */
#define QWEN4_SERVE_NO_MAIN 1
#include "../platform/qwen4-serve.c"

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

/* ---- Deterministic Mock Qwen4Session Exercising Real #authority prefix-lru.coax ---- */

#define MOCK_MAX_SNAPS    64
#define MOCK_SNAP_KV_MAX  262144
#define MOCK_STATE_DIM    16

typedef struct {
    int       valid;
    uint64_t  last_used;
    int       pos;
    int       has_logits;
    int       has_kv_backup;
    int32_t  *tokens;
    double    rec_state[MOCK_STATE_DIM];
    float    *kv_bak;
    float    *logits;
} MockSnap;

enum {
    MOCK_GEN_STATIC_STOP = 0,
    MOCK_GEN_SLOW_STREAM = 1,
    MOCK_GEN_ENDLESS_THINK_THEN_TOOL = 2,
    MOCK_GEN_PREFER_TOOL_OPEN = 3,
    MOCK_GEN_POST_THINK_TEXT_UNLESS_FORCED = 4,
    MOCK_GEN_EXEC_CALL_SEAM2 = 5
};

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
    MockSnap          snaps[MOCK_MAX_SNAPS];
    int               save_calls;
    int               last_save_action;
    int               last_save_slot;

    Qwen4PrefillProgressFn progress_cb;
    void                  *progress_ctx;

    Q4AtomicInt       gen_mode;
    Q4AtomicInt       prefill_chunk_sleep_ms;
    Q4AtomicInt       decode_step_sleep_ms;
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

/* Exact causal recurrence + KV state transition so prefix restore vs full prefill checks true state parity! */
static void mock_advance_token(Qwen4Session *s, int pos, int32_t tok_id) {
    s->live_tokens[pos] = tok_id;
    s->live_kv[pos] = (float)((tok_id % 997) + 1) * 0.015625f + (float)(pos % 13) * 0.125f;
    for (int d = 0; d < MOCK_STATE_DIM; d++) {
        double decay = 0.985 + 0.0005 * (double)d;
        double drive = sin((double)(tok_id + 17 * (d + 1)) * 0.013) + cos((double)(pos + d) * 0.007);
        s->rec_state[d] = s->rec_state[d] * decay + drive;
    }
}

static int tail_matches_ascii(const Qwen4Session *s, const char *ascii) {
    size_t n = strlen(ascii);
    if ((size_t)s->pos < n) return 0;
    int start = s->pos - (int)n;
    for (size_t i = 0; i < n; i++) {
        if (s->live_tokens[start + (int)i] != (int32_t)(unsigned char)ascii[i]) return 0;
    }
    return 1;
}

static int find_last_special_pos(const Qwen4Session *s, int32_t special_id) {
    for (int p = s->pos - 1; p >= 0 && p >= s->pos - 512; p--) {
        if (s->live_tokens[p] == QWEN4_TOK_IM_START) break;
        if (s->live_tokens[p] == special_id) return p;
    }
    return -1;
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

    int mode = q4_atomic_load_int(&s->gen_mode);
    int32_t want = QWEN4_TOK_IM_END;

    if (mode == MOCK_GEN_STATIC_STOP) {
        if (s->pos >= 2 && s->live_tokens[s->pos - 2] == 'O' && s->live_tokens[s->pos - 1] == 'K') {
            want = QWEN4_TOK_IM_END;
        } else if (s->pos >= 1 && s->live_tokens[s->pos - 1] == 'O') {
            want = 'K';
        } else {
            want = 'O';
        }
    } else if (mode == MOCK_GEN_SLOW_STREAM) {
        int x_run = 0;
        for (int p = s->pos - 1; p >= 0 && s->live_tokens[p] == 'x' && x_run < 128; p--) x_run++;
        want = (x_run < 128) ? (int32_t)'x' : QWEN4_TOK_IM_END;
    } else if (mode == MOCK_GEN_ENDLESS_THINK_THEN_TOOL) {
        int gen_think_close = -1;
        for (int p = s->pos - 1; p >= 0 && p >= s->pos - 300; p--) {
            if (s->live_tokens[p] == QWEN4_TOK_THINK_OPEN) break;
            if (s->live_tokens[p] == QWEN4_TOK_THINK_CLOSE && p > 0 && s->live_tokens[p - 1] != QWEN4_TOK_THINK_OPEN) {
                gen_think_close = p;
                break;
            }
        }
        if (gen_think_close < 0) {
            /* Never close <think> on its own: server's 0.3 budget closer MUST close it! */
            want = 't';
        } else {
            /* After \n</think>\n, emit <tool_call> + XML body + </tool_call> + <|im_end|> */
            int after_nl = gen_think_close + 1;
            if (after_nl < s->pos && s->live_tokens[after_nl] == '\n') after_nl++;
            const char *body = "\n<function=read_file>\n<parameter=limit>\n\"42\"\n</parameter>\n<parameter=follow>\nTrue\n</parameter>\n</function>\n";
            size_t blen = strlen(body);
            int rel = s->pos - after_nl;
            if (rel == 0) want = QWEN4_TOK_TOOL_CALL_OPEN;
            else if (rel >= 1 && (size_t)(rel - 1) < blen) want = (unsigned char)body[rel - 1];
            else if ((size_t)(rel - 1) == blen) want = QWEN4_TOK_TOOL_CALL_CLOSE;
            else want = QWEN4_TOK_IM_END;
        }
    } else if (mode == MOCK_GEN_PREFER_TOOL_OPEN) {
        /* Rank QWEN4_TOK_TOOL_CALL_OPEN #1 (+50.0) and 'O'/'K'/<|im_end|> #2 (+20.0) */
        s->logits[QWEN4_TOK_TOOL_CALL_OPEN] = 50.0f;
        int32_t second = 'O';
        if (s->pos >= 2 && s->live_tokens[s->pos - 2] == 'O' && s->live_tokens[s->pos - 1] == 'K') {
            second = QWEN4_TOK_IM_END;
        } else if (s->pos >= 1 && s->live_tokens[s->pos - 1] == 'O') {
            second = 'K';
        }
        s->logits[second] = 20.0f;
        s->logits_valid_at = s->pos;
        return;
    } else if (mode == MOCK_GEN_POST_THINK_TEXT_UNLESS_FORCED) {
        int open_tc = find_last_special_pos(s, QWEN4_TOK_TOOL_CALL_OPEN);
        int close_tc = find_last_special_pos(s, QWEN4_TOK_TOOL_CALL_CLOSE);
        if (close_tc > open_tc && open_tc >= 0) {
            want = QWEN4_TOK_IM_END;
        } else if (open_tc >= 0) {
            const char *named_pref = "\n<function=write_file>\n";
            const char *req_pref = "\n<function=";
            size_t np_len = strlen(named_pref);
            size_t rp_len = strlen(req_pref);
            int after_open = s->pos - (open_tc + 1);
            int is_write = (after_open >= (int)np_len &&
                            s->live_tokens[open_tc + 1 + 11] == 'w');
            if (is_write) {
                const char *rem = "<parameter=path>\na.txt\n</parameter>\n</function>\n";
                size_t rlen = strlen(rem);
                int idx = after_open - (int)np_len;
                if (idx >= 0 && (size_t)idx < rlen) want = (unsigned char)rem[idx];
                else want = QWEN4_TOK_TOOL_CALL_CLOSE;
            } else if (after_open >= (int)rp_len) {
                const char *rem = "read_file>\n<parameter=limit>\n10\n</parameter>\n</function>\n";
                size_t rlen = strlen(rem);
                int idx = after_open - (int)rp_len;
                if (idx >= 0 && (size_t)idx < rlen) want = (unsigned char)rem[idx];
                else want = QWEN4_TOK_TOOL_CALL_CLOSE;
            } else {
                want = '\n';
            }
        } else {
            if (s->pos >= 1 && s->live_tokens[s->pos - 1] == QWEN4_TOK_THINK_OPEN) {
                want = QWEN4_TOK_THINK_CLOSE;
            } else if (s->pos >= 1 && s->live_tokens[s->pos - 1] == QWEN4_TOK_THINK_CLOSE &&
                       !(s->pos >= 2 && s->live_tokens[s->pos - 2] == QWEN4_TOK_THINK_OPEN)) {
                want = '\n';
            } else if (tail_matches_ascii(s, "Nope")) {
                want = QWEN4_TOK_IM_END;
            } else if (s->pos >= 1 && s->live_tokens[s->pos - 1] == 'N') {
                want = 'o';
            } else if (s->pos >= 1 && s->live_tokens[s->pos - 1] == 'o') {
                want = 'p';
            } else if (s->pos >= 1 && s->live_tokens[s->pos - 1] == 'p') {
                want = 'e';
            } else {
                want = 'N';
            }
        }
    } else if (mode == MOCK_GEN_EXEC_CALL_SEAM2) {
        /* Emits `<exec_call module="oa-exec-conf-lint">[14,14,6,6,0,0]</exec_call>` after </think>\n;
           once `qwen4-serve.c` prefills `<exec_return ...>` or `<exec_refuse .../>` into `s->live_tokens`
           with 0 extra HTTP turns, emits ` DONE` + `<|im_end|>`. */
        if (s->pos >= 1 && s->live_tokens[s->pos - 1] == QWEN4_TOK_THINK_OPEN) {
            want = QWEN4_TOK_THINK_CLOSE;
        } else if (s->pos >= 1 && s->live_tokens[s->pos - 1] == QWEN4_TOK_THINK_CLOSE) {
            want = '\n';
        } else if (tail_matches_ascii(s, " DONE")) {
            want = QWEN4_TOK_IM_END;
        } else if (tail_matches_ascii(s, "</exec_return>") || tail_matches_ascii(s, "/>")) {
            want = ' ';
        } else if (tail_matches_ascii(s, " ") && (s->pos >= 3 && (s->live_tokens[s->pos - 2] == '>')) ) {
            want = 'D';
        } else if (tail_matches_ascii(s, " D")) {
            want = 'O';
        } else if (tail_matches_ascii(s, " DO")) {
            want = 'N';
        } else if (tail_matches_ascii(s, " DON")) {
            want = 'E';
        } else {
            const char *span = "<exec_call module=\"oa-exec-conf-lint\">[14,14,6,6,0,0]</exec_call>";
            size_t slen = strlen(span);
            int start_idx = -1;
            for (int p = s->pos - 1; p >= 1; p--) {
                if (s->live_tokens[p - 1] == QWEN4_TOK_THINK_CLOSE && s->live_tokens[p] == '\n') {
                    start_idx = p + 1;
                    break;
                }
            }
            int rel = (start_idx >= 0) ? (s->pos - start_idx) : 0;
            if (rel >= 0 && (size_t)rel < slen) want = (unsigned char)span[rel];
            else want = QWEN4_TOK_IM_END;
        }
    }

    s->logits[want] = 40.0f;
    s->logits_valid_at = s->pos;
}

static void mock_free_snap(MockSnap *sn) {
    if (!sn) return;
    free(sn->tokens);
    free(sn->kv_bak);
    free(sn->logits);
    memset(sn, 0, sizeof(*sn));
}

const char *qwen4_backend_name(const Qwen4Session *s) { (void)s; return "psionic-mock"; }

int qwen4_probe_hw(Qwen4HwProbe *out) {
    memset(out, 0, sizeof(*out));
    out->ok = 1;
    snprintf(out->backend, sizeof(out->backend), "psionic-mock");
    snprintf(out->device_name, sizeof(out->device_name), "Mock GPU");
    out->recommended_ctx = 32768;
    return 0;
}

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
    s->budget.ple_mmap_mb = 0;
    s->logits_valid_at = -1;
    s->live_tokens = (int32_t *)calloc((size_t)s->max_ctx, sizeof(int32_t));
    s->live_kv = (float *)calloc((size_t)s->max_ctx, sizeof(float));
    s->logits = (float *)calloc(QWEN4_VOCAB_SIZE, sizeof(float));
    *out = s;
    return 0;
}

void qwen4_session_close(Qwen4Session *s) {
    if (!s) return;
    for (int i = 0; i < MOCK_MAX_SNAPS; i++) mock_free_snap(&s->snaps[i]);
    qwen4_tokenizer_free(&s->tok);
    free(s->live_tokens);
    free(s->live_kv);
    free(s->logits);
    free(s);
}

void qwen4_session_reset(Qwen4Session *s) {
    if (!s) return;
    s->pos = 0;
    s->live_len = 0;
    s->logits_valid_at = -1;
    memset(s->rec_state, 0, sizeof(s->rec_state));
    /* Poison live_kv[0..64) so unbacked restores cannot accidentally succeed from stale memory! */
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

int qwen4_session_load_lora(Qwen4Session *s, const char *lora_path, const char *lora_id,
                            float scale, char *err, size_t err_bytes) {
    (void)s; (void)lora_path; (void)lora_id; (void)scale;
    snprintf(err, err_bytes, "lora disabled in mock");
    return -1;
}
void        qwen4_session_unload_lora(Qwen4Session *s)             { (void)s; }
const char *qwen4_session_active_lora_id(const Qwen4Session *s)    { (void)s; return NULL; }
const char *qwen4_session_active_lora_path(const Qwen4Session *s)  { (void)s; return NULL; }
float       qwen4_session_active_lora_scale(const Qwen4Session *s) { (void)s; return 1.0f; }

int qwen4_vision_encode_image(const Qwen4VisionEncoder *enc, const char *url, int64_t min_p, int64_t max_p,
                              float **out_embd, Qwen4VisionGrid *out_grid, char *err, size_t err_cap) {
    (void)enc; (void)url; (void)min_p; (void)max_p; (void)out_embd; (void)out_grid;
    snprintf(err, err_cap, "vision disabled in mock");
    return -1;
}

int qwen4_vision_mrope_positions(const int32_t *ids, size_t n_ids, const Qwen4VisionSpan *spans, size_t n_spans,
                                 int64_t start_pos, int32_t *pt, int32_t *ph, int32_t *pw, Qwen4MropePlan *out) {
    (void)ids; (void)n_ids; (void)spans; (void)n_spans; (void)start_pos; (void)pt; (void)ph; (void)pw; (void)out;
    return -1;
}

int qwen4_prefix_slot_count(const Qwen4Session *s) {
    return s ? s->active_snaps : 0;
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
            m.kv_live = (s->live_len >= sn->pos && q4_common_prefix_len(live_rv, sn_rv) == sn->pos) ? 1 : 0;
            m.common_prefix = req ? q4_common_prefix_len(sn_rv, req_rv) : 0;
        }
        out[i] = m;
    }
}

void qwen4_prefix_preserve_resident(Qwen4Session *s) {
    if (!s || s->pos <= 0 || !s->live_tokens || s->live_len < s->pos || s->pos > MOCK_SNAP_KV_MAX) return;
    int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[MOCK_MAX_SNAPS];
    _Bool matches[MOCK_MAX_SNAPS];
    mock_build_slots(s, s->live_tokens, s->pos, slots);
    for (int i = 0; i < n_slots; i++) {
        matches[i] = (slots[i].valid && slots[i].common_prefix == slots[i].pos) ? 1 : 0;
    }
    coax_rv_t_Q4PrefixSlot srv = { slots, n_slots };
    coax_rv_bool mrv = { matches, n_slots };
    if (q4_resident_needs_backup(srv, n_slots, s->pos, mrv)) {
        qwen4_prefix_save(s, s->live_tokens, s->pos);
    }
}

void qwen4_prefix_save(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens <= 0 || n_tokens != s->pos || n_tokens > s->max_ctx) return;
    int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[MOCK_MAX_SNAPS];
    mock_build_slots(s, tokens, n_tokens, slots);
    coax_rv_t_Q4PrefixSlot srv = { slots, n_slots };
    coax_t_Q4PrefixSavePlan plan = q4_prefix_plan_save(srv, n_slots, n_tokens, s->max_ctx);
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
    next_sn.valid = 1;

    int sl = (int)plan.slot;
    mock_free_snap(&s->snaps[sl]);
    s->snaps[sl] = next_sn;
    s->save_calls++;
    s->last_save_action = (int)plan.action;
    s->last_save_slot = sl;
}

int qwen4_prefix_restore(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s) return 0;
    if (!tokens || n_tokens <= 0) {
        qwen4_prefix_preserve_resident(s);
        qwen4_session_reset(s);
        return 0;
    }
    int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[MOCK_MAX_SNAPS];
    mock_build_slots(s, tokens, n_tokens, slots);
    coax_rv_t_Q4PrefixSlot srv = { slots, n_slots };
    coax_t_Q4PrefixRestorePlan plan = q4_prefix_plan_restore(srv, n_slots, n_tokens, 1);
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
    if (sn->has_logits && sn->logits) {
        memcpy(s->logits, sn->logits, QWEN4_VOCAB_SIZE * sizeof(float));
        s->logits_valid_at = sn->pos;
    } else {
        s->logits_valid_at = -1;
    }
    sn->last_used = ++s->snap_clock;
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
    double t0 = now_ms();
    const int chunk_sz = 256;
    for (int off = 0; off < n_tokens; off += chunk_sz) {
        int c = (off + chunk_sz <= n_tokens) ? chunk_sz : (n_tokens - off);
        int pf_sleep = q4_atomic_load_int(&s->prefill_chunk_sleep_ms);
        if (pf_sleep > 0) q4_sleep_ms(pf_sleep);
        for (int i = 0; i < c; i++) {
            mock_advance_token(s, s->pos + i, tokens[off + i]);
        }
        s->pos += c;
        s->live_len = s->pos;
        if (off + c == n_tokens && compute_last_logits) {
            mock_compute_logits(s);
        } else {
            s->logits_valid_at = -1;
        }
        if (s->progress_cb) {
            if (s->progress_cb(s->progress_ctx, off + c, n_tokens, now_ms() - t0) != 0) {
                return QWEN4_PREFILL_ABORTED;
            }
        }
    }
    return 0;
}

int qwen4_prefill(Qwen4Session *s, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    return qwen4_prefill_multimodal(s, tokens, NULL, NULL, NULL, n_tokens, compute_last_logits);
}

int qwen4_step(Qwen4Session *s, int32_t token_id, int compute_logits) {
    int sl = q4_atomic_load_int(&s->decode_step_sleep_ms);
    if (sl > 0) q4_sleep_ms(sl);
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

/* ---- Loopback HTTP Client Helpers ---- */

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
    int nd = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
    return fd;
}

static int http_raw_request(int port, const char *method, const char *path,
                            const char *extra_hdrs, const char *body,
                            int *out_status, Buf *out_resp) {
    int fd = connect_loopback(port);
    if (fd < 0) return -1;
    size_t blen = body ? strlen(body) : 0;
    Buf req = {0};
    buf_addf(&req, "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                   "%sContent-Length: %zu\r\nConnection: close\r\n\r\n",
             method, path, port, extra_hdrs ? extra_hdrs : "", blen);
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

static const char *http_body_ptr(const Buf *resp) {
    if (!resp || !resp->data) return "";
    const char *sep = strstr(resp->data, "\r\n\r\n");
    return sep ? (sep + 4) : resp->data;
}

static double cosine_similarity(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return dot / (sqrt(na) * sqrt(nb));
}

/* ---- Main Test Suite ---- */

int main(void) {
    (void)on_sigint;
    signal(SIGPIPE, SIG_IGN);

    char tmp_dir[] = "/tmp/psionic-qwen4-p0b-XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);
    char tik_path[512], cap_dir[512], trace_file[600];
    snprintf(tik_path, sizeof(tik_path), "%s/qwen4.tiktoken", tmp_dir);
    snprintf(cap_dir, sizeof(cap_dir), "%s/captures", tmp_dir);
    snprintf(trace_file, sizeof(trace_file), "%s/traces.jsonl", cap_dir);
    CHECK(build_synthetic_tiktoken_file(tik_path) == 0);

    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path = tik_path;
    opts.max_ctx = 32768;
    opts.prefix_slots = 4;

    Qwen4Session *sess = NULL;
    char err[512] = {0};
    CHECK(qwen4_session_open(&opts, &sess, err, sizeof(err)) == 0);
    CHECK(qwen4_prefix_slot_count(sess) == 4);

    ServerState sv;
    CHECK(q4_server_init_state(&sv, sess, tik_path, "qwen4-35b-a3b-test", 0, 0, cap_dir, err, sizeof(err)) == 0);
    CHECK(strlen(sv.model_sha256) == 64);

    int port = 0;
    int lfd = q4_server_bind_listen("127.0.0.1", 0, &port);
    CHECK(lfd >= 0 && port > 0 && port != 8093);

    ServerRunner sr = { &sv, lfd };
    pthread_t srv_th;
    CHECK(pthread_create(&srv_th, NULL, server_thread_fn, &sr) == 0);

    /* ---------------------------------------------------------------------
     * 1. Test 0.1a: Streaming Abort-on-Disconnect Mid-Decode (< 50 ms) + Prefix Save
     * --------------------------------------------------------------------- */
    {
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_SLOW_STREAM);
        q4_atomic_store_int(&sess->prefill_chunk_sleep_ms, 0);
        q4_atomic_store_int(&sess->decode_step_sleep_ms, 12);
        int saves_before = sess->save_calls;

        int cfd = connect_loopback(port);
        CHECK(cfd >= 0);
        const char *body = "{\"messages\":[{\"role\":\"user\",\"content\":\"stream abort decode test\"}],"
                           "\"reasoning_effort\":\"none\",\"stream\":true,\"max_tokens\":80}";
        Buf req = {0};
        buf_addf(&req, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 port, strlen(body), body);
        CHECK(write_all(cfd, req.data, req.len) == 0);
        buf_free(&req);

        /* Wait until at least 2 streamed 'x' token chunks arrive, then abort abruptly! */
        Buf sse = {0};
        char rbuf[1024];
        while (sse.len < 16384) {
            ssize_t r = recv(cfd, rbuf, sizeof(rbuf), 0);
            if (r <= 0) break;
            buf_add(&sse, rbuf, (size_t)r);
            const char *first_x = sse.data ? strstr(sse.data, "\"content\":\"x\"") : NULL;
            if (first_x && strstr(first_x + 13, "\"content\":\"x\"")) break;
        }
        CHECK(sse.data != NULL && strstr(sse.data, "\"content\":\"x\"") != NULL);
        buf_free(&sse);

        double t_abort0 = now_ms();
        close(cfd);
        while (q4_atomic_load_int(&sv.engine_busy) != 0 && (now_ms() - t_abort0) < 250.0) {
            q4_sleep_ms(1);
        }
        double abort_ms = now_ms() - t_abort0;
        fprintf(stderr, "[p0b] 0.1a mid-decode abort released sv->mu in %.2f ms (saved_pos=%d)\n",
                abort_ms, sess->snaps[0].pos);
        CHECK(q4_atomic_load_int(&sv.engine_busy) == 0);
        CHECK(abort_ms < 50.0);
        /* Partial decoded prefix was still saved cleanly into Slot 0! */
        CHECK(sess->save_calls == saves_before + 1);
        CHECK(sess->snaps[0].valid && sess->snaps[0].pos > 20);
        q4_atomic_store_int(&sess->decode_step_sleep_ms, 0);
    }

    /* ---------------------------------------------------------------------
     * 2. Test 0.1b + Admission: Mid-Prefill Non-Blocking /health (< 15 ms),
     *    HTTP 503 engine_busy Fail-Fast, & Mid-Prefill Abort!
     * --------------------------------------------------------------------- */
    {
        /* Build a 1,200-char user message (~1,250 tokens = 5 chunks * 30 ms = 150 ms prefill) */
        Buf big_body = {0};
        buf_adds(&big_body, "{\"messages\":[{\"role\":\"user\",\"content\":\"");
        for (int i = 0; i < 1200; i++) buf_add(&big_body, "A", 1);
        buf_adds(&big_body, "\"}],\"reasoning_effort\":\"none\",\"stream\":true,\"max_tokens\":8}");

        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_STATIC_STOP);
        q4_atomic_store_int(&sess->prefill_chunk_sleep_ms, 30);

        int slow_fd = connect_loopback(port);
        CHECK(slow_fd >= 0);
        Buf req = {0};
        buf_addf(&req, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 port, big_body.len, big_body.data);
        CHECK(write_all(slow_fd, req.data, req.len) == 0);
        buf_free(&req);
        buf_free(&big_body);

        char sbuf[512];
        ssize_t sr = recv(slow_fd, sbuf, sizeof(sbuf) - 1, 0);
        CHECK(sr > 0);
        while (!q4_atomic_load_int(&sv.engine_busy)) q4_sleep_ms(1);

        /* Concurrent GET /health must respond lock-free in < 15 ms with engine_busy: true! */
        int st = 0;
        Buf hresp = {0};
        double th0 = now_ms();
        CHECK(http_raw_request(port, "GET", "/health", NULL, NULL, &st, &hresp) == 0);
        double health_ms = now_ms() - th0;
        fprintf(stderr, "[p0b] 0.1b lock-free /health during active prefill: %.2f ms -> %s\n",
                health_ms, http_body_ptr(&hresp));
        CHECK(st == 200 && health_ms < 15.0);
        CHECK(strstr(http_body_ptr(&hresp), "\"engine_busy\":true") != NULL);
        CHECK(strstr(http_body_ptr(&hresp), "\"aborted_requests\":1") != NULL);
        buf_free(&hresp);

        /* Concurrent GET /v1/models also responds immediately */
        Buf mresp = {0};
        CHECK(http_raw_request(port, "GET", "/v1/models", NULL, NULL, &st, &mresp) == 0);
        CHECK(st == 200 && strstr(http_body_ptr(&mresp), "qwen4-35b-a3b-test") != NULL);
        buf_free(&mresp);

        /* Fail-fast callers receive HTTP 503 engine_busy immediately via X-OpenAgents-Fail-Fast: 1,
           X-Psionic-Wait: 0, and body nonblocking: true! */
        const char *mini = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}";
        Buf b503 = {0};
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", "X-OpenAgents-Fail-Fast: 1\r\n", mini, &st, &b503) == 0);
        CHECK(st == 503 && strstr(http_body_ptr(&b503), "\"type\":\"engine_busy\"") != NULL);
        CHECK(strstr(b503.data, "Retry-After: 1") != NULL);
        buf_free(&b503);

        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", "X-Psionic-Wait: 0\r\n", mini, &st, &b503) == 0);
        CHECK(st == 503 && strstr(http_body_ptr(&b503), "\"engine_busy\"") != NULL);
        buf_free(&b503);

        const char *mini_nb = "{\"input\":\"hi\",\"nonblocking\":true,\"max_output_tokens\":4}";
        CHECK(http_raw_request(port, "POST", "/v1/responses", NULL, mini_nb, &st, &b503) == 0);
        CHECK(st == 503 && strstr(http_body_ptr(&b503), "\"engine_busy\"") != NULL);
        buf_free(&b503);

        /* Abort slow_fd mid-prefill and verify partial prefill chunk was saved and lock released < 50 ms! */
        double tp_abort = now_ms();
        close(slow_fd);
        while (q4_atomic_load_int(&sv.engine_busy) != 0 && (now_ms() - tp_abort) < 250.0) {
            q4_sleep_ms(1);
        }
        double pf_abort_ms = now_ms() - tp_abort;
        fprintf(stderr, "[p0b] 0.1c mid-prefill abort released sv->mu in %.2f ms\n", pf_abort_ms);
        CHECK(q4_atomic_load_int(&sv.engine_busy) == 0 && pf_abort_ms < 50.0);
        CHECK(q4_atomic_load_i64(&sv.aborted_requests) == 2);
        q4_atomic_store_int(&sess->prefill_chunk_sleep_ms, 0);
    }

    /* ---------------------------------------------------------------------
     * 3. Test 0.2: 4-Slot Coalescing LRU + >8192-Token QSA KV Cliff Fix +
     *    cache_prompt:false Resident Preservation + cosine=1.00000000 Parity!
     * --------------------------------------------------------------------- */
    {
        for (int i = 0; i < MOCK_MAX_SNAPS; i++) mock_free_snap(&sess->snaps[i]);
        qwen4_session_reset(sess);
        sess->save_calls = 0;
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_STATIC_STOP);

        /* Main Coding Session Turn 1: 9,000-byte user prompt (> old 8,192 QSA KV cliff!) */
        Buf p_main = {0};
        for (int i = 0; i < 9000; i++) {
            char ch = (char)('a' + (i % 26));
            buf_add(&p_main, &ch, 1);
        }

        Buf t1_req = {0};
        buf_addf(&t1_req, "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],"
                          "\"reasoning_effort\":\"none\",\"max_tokens\":8}", p_main.data);
        int st = 0;
        Buf t1_resp = {0};
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, t1_req.data, &st, &t1_resp) == 0);
        CHECK(st == 200 && strstr(http_body_ptr(&t1_resp), "\"content\":\"OK\"") != NULL);
        /* Verify single save per turn (no duplicate post-prefill + post-decode slot burn!) and >8192 KV backup! */
        CHECK(sess->save_calls == 1);
        CHECK(sess->snaps[0].valid && sess->snaps[0].pos > 9000 && sess->snaps[0].has_kv_backup == 1);
        CHECK(!sess->snaps[1].valid);
        int turn1_saved_pos = sess->snaps[0].pos;
        buf_free(&t1_req);
        buf_free(&t1_resp);

        /* Side Call 1: OpenCode Title Generation (short prompt, cache_prompt: true -> Slot 1) */
        const char *title_req = "{\"messages\":[{\"role\":\"system\",\"content\":\"Title generator\"},"
                                "{\"role\":\"user\",\"content\":\"Name this chat\"}],\"reasoning_effort\":\"off\",\"max_tokens\":8}";
        Buf side_resp = {0};
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, title_req, &st, &side_resp) == 0);
        CHECK(st == 200);
        CHECK(sess->snaps[0].valid && sess->snaps[0].pos == turn1_saved_pos);
        CHECK(sess->snaps[1].valid && sess->snaps[1].pos < 200);
        buf_free(&side_resp);

        /* Side Call 2: OpenCode Compaction Summary with `cache_prompt: false` (resets live GPU KV!) */
        const char *comp_req = "{\"messages\":[{\"role\":\"user\",\"content\":\"Summarize context\"}],"
                               "\"reasoning_effort\":\"off\",\"cache_prompt\":false,\"max_tokens\":8}";
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, comp_req, &st, &side_resp) == 0);
        CHECK(st == 200);
        buf_free(&side_resp);

        /* Main Coding Session Turn 2: extends Turn 1 -> must hit 100% of Turn 1 (>9,000 tokens) AND coalesce into Slot 0! */
        Buf t2_req = {0};
        buf_addf(&t2_req, "{\"messages\":[{\"role\":\"user\",\"content\":\"%s\"},"
                          "{\"role\":\"assistant\",\"content\":\"OK\"},"
                          "{\"role\":\"user\",\"content\":\"Now run unit tests\"}],"
                          "\"reasoning_effort\":\"none\",\"max_tokens\":8}", p_main.data);
        Buf t2_resp = {0};
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, t2_req.data, &st, &t2_resp) == 0);
        CHECK(st == 200);
        char want_cached[64];
        snprintf(want_cached, sizeof(want_cached), "\"cached_tokens\":%d", turn1_saved_pos);
        fprintf(stderr, "[p0b] 0.2 interleaved >8K Turn 2 usage: want %s in %s\n", want_cached, http_body_ptr(&t2_resp));
        CHECK(strstr(http_body_ptr(&t2_resp), want_cached) != NULL);
        /* Coalesced IN PLACE into Slot 0 (action == Q4_LRU_ACT_COALESCE == 2, slot == 0)! */
        CHECK(sess->last_save_action == 2 && sess->last_save_slot == 0);
        CHECK(!sess->snaps[2].valid);

        /* Verify exact cosine = 1.00000000 logit parity between >8192-token cached restore+delta and fresh prefill! */
        int full_len = sess->snaps[0].pos;
        int32_t *seq_copy = (int32_t *)malloc((size_t)full_len * sizeof(int32_t));
        memcpy(seq_copy, sess->snaps[0].tokens, (size_t)full_len * sizeof(int32_t));

        int restored = qwen4_prefix_restore(sess, seq_copy, full_len);
        CHECK(restored == full_len);
        for (int si = 0; si < MOCK_MAX_SNAPS; si++) mock_free_snap(&sess->snaps[si]);
        qwen4_session_reset(sess);
        CHECK(qwen4_prefill(sess, seq_copy, 9000, 1) == 0);
        qwen4_prefix_save(sess, seq_copy, 9000);
        qwen4_session_reset(sess); /* Wipe live GPU KV so restore MUST upload 9000-token host KV backup! */
        restored = qwen4_prefix_restore(sess, seq_copy, full_len);
        CHECK(restored == 9000);
        CHECK(qwen4_prefill(sess, seq_copy + 9000, full_len - 9000, 1) == 0);
        float *cached_lg = (float *)malloc(512 * sizeof(float));
        memcpy(cached_lg, qwen4_logits(sess), 512 * sizeof(float));

        qwen4_session_reset(sess);
        CHECK(qwen4_prefill(sess, seq_copy, full_len, 1) == 0);
        double cos_sim = cosine_similarity(cached_lg, qwen4_logits(sess), 512);
        fprintf(stderr, "[p0b] 0.2 >8K QSA KV restore vs uncached prefill cosine = %.8f\n", cos_sim);
        CHECK(fabs(cos_sim - 1.0) < 1e-7);

        /* Verify resident unbacked >0 session is automatically snapshotted before cache_prompt:false reset! */
        int unbacked_len = full_len;
        for (int si = 0; si < 4; si++) mock_free_snap(&sess->snaps[si]);
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, comp_req, &st, &side_resp) == 0);
        CHECK(st == 200);
        int found_preserved = 0;
        for (int si = 0; si < 4; si++) {
            if (sess->snaps[si].valid && sess->snaps[si].pos == unbacked_len && sess->snaps[si].has_kv_backup) {
                found_preserved = 1;
            }
        }
        CHECK(found_preserved == 1);

        free(cached_lg);
        free(seq_copy);
        buf_free(&p_main);
        buf_free(&t2_req);
        buf_free(&t2_resp);
        buf_free(&side_resp);
    }

    /* ---------------------------------------------------------------------
     * 4. Test 0.3: Adaptive reasoning_effort ("none", "medium", "auto") &
     *    Deterministic \n</think>\n Budget Closer + Zod Scalar Coercion!
     * --------------------------------------------------------------------- */
    {
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_ENDLESS_THINK_THEN_TOOL);
        const char *req_budget =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Read top 42 lines\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{"
            "\"limit\":{\"type\":\"integer\"},\"follow\":{\"type\":\"boolean\"}}}}}],"
            "\"reasoning_effort\":\"low\",\"max_tokens\":420}";
        int st = 0;
        Buf resp = {0};
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, req_budget, &st, &resp) == 0);
        fprintf(stderr, "[p0b] 0.3 <think> budget closer response: %s\n", http_body_ptr(&resp));
        CHECK(st == 200);
        /* Must finish with tool_calls (NOT length!) and coerced typed JSON arguments! */
        CHECK(strstr(http_body_ptr(&resp), "\"finish_reason\":\"tool_calls\"") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "\"name\":\"read_file\"") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "\\\"limit\\\": 42") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "\\\"follow\\\": true") != NULL);
        buf_free(&resp);

        /* Also verify reasoning_effort: "medium" and "auto" are accepted cleanly */
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_STATIC_STOP);
        const char *req_med = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"medium\",\"max_tokens\":16}";
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, req_med, &st, &resp) == 0);
        CHECK(st == 200);
        buf_free(&resp);

        const char *req_auto = "{\"messages\":[{\"role\":\"user\",\"content\":\"title\"}],\"reasoning_effort\":\"auto\",\"max_tokens\":16}";
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, req_auto, &st, &resp) == 0);
        CHECK(st == 200 && strstr(http_body_ptr(&resp), "\"reasoning_tokens\":0") != NULL);
        buf_free(&resp);
    }

    /* ---------------------------------------------------------------------
     * 5. Test 0.4: Empty tools:[] Sanitization & tool_choice ("none", "required", named)
     * --------------------------------------------------------------------- */
    {
        int st = 0;
        Buf resp = {0};

        /* 5a: Empty tools: [] with tool_choice: "required" must reject with HTTP 400! */
        const char *req_bad_tc = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[],\"tool_choice\":\"required\"}";
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, req_bad_tc, &st, &resp) == 0);
        CHECK(st == 400);
        buf_free(&resp);

        /* 5b: Empty tools: [] on summary turn succeeds and matches no-tools token count (omits ~250-token <tools> XML block) */
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_STATIC_STOP);
        const char *req_no_tools = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning_effort\":\"none\",\"max_tokens\":8}";
        Buf resp_nt = {0};
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, req_no_tools, &st, &resp_nt) == 0);
        CHECK(st == 200);
        const char *u_nt = strstr(http_body_ptr(&resp_nt), "\"usage\":{");
        CHECK(u_nt != NULL);
        int pt_no_tools = (int)js_get_num(u_nt + 8, resp_nt.data + resp_nt.len, "prompt_tokens", -1.0);
        buf_free(&resp_nt);
        CHECK(pt_no_tools > 20 && pt_no_tools < 100);

        const char *req_emp_tools = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[   ],\"reasoning_effort\":\"none\",\"max_tokens\":8}";
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, req_emp_tools, &st, &resp) == 0);
        CHECK(st == 200);
        const char *u_et = strstr(http_body_ptr(&resp), "\"usage\":{");
        CHECK(u_et != NULL);
        int pt_emp_tools = (int)js_get_num(u_et + 8, resp.data + resp.len, "prompt_tokens", -2.0);
        CHECK(pt_emp_tools == pt_no_tools);
        buf_free(&resp);

        /* 5c: tool_choice: "none" suppresses QWEN4_TOK_TOOL_CALL_OPEN (248058) even when ranked #1! */
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_PREFER_TOOL_OPEN);
        const char *req_tc_none =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Summarize without tools\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}}],"
            "\"tool_choice\":\"none\",\"reasoning_effort\":\"none\",\"max_tokens\":16}";
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, req_tc_none, &st, &resp) == 0);
        fprintf(stderr, "[p0b] 0.4a tool_choice=none response: %s\n", http_body_ptr(&resp));
        CHECK(st == 200);
        CHECK(strstr(http_body_ptr(&resp), "\"tool_calls\"") == NULL);
        CHECK(strstr(http_body_ptr(&resp), "\"content\":\"OK\"") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "\"finish_reason\":\"stop\"") != NULL);
        buf_free(&resp);

        /* 5d: tool_choice: "required" forces <tool_call>\n<function= after </think>\n when model tries text! */
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_POST_THINK_TEXT_UNLESS_FORCED);
        const char *req_tc_req =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Must call a tool\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
            "\"parameters\":{\"properties\":{\"limit\":{\"type\":\"integer\"}}}}}],"
            "\"tool_choice\":\"required\",\"reasoning_effort\":\"low\",\"max_tokens\":128}";
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, req_tc_req, &st, &resp) == 0);
        fprintf(stderr, "[p0b] 0.4b tool_choice=required response: %s\n", http_body_ptr(&resp));
        CHECK(st == 200);
        CHECK(strstr(http_body_ptr(&resp), "\"finish_reason\":\"tool_calls\"") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "\"name\":\"read_file\"") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "\\\"limit\\\": 10") != NULL);
        buf_free(&resp);

        /* 5e: Named tool_choice {"type":"function","function":{"name":"write_file"}} forces exact function! */
        const char *req_tc_named =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Write output\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"write_file\","
            "\"parameters\":{\"properties\":{\"path\":{\"type\":\"string\"}}}}}],"
            "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"write_file\"}},"
            "\"reasoning_effort\":\"none\",\"max_tokens\":128}";
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions",
                               "X-OpenCode-Session-Id: ses_opencode_99\r\nX-Psionic-Parent-Call-Id: call_parent_42\r\n",
                               req_tc_named, &st, &resp) == 0);
        fprintf(stderr, "[p0b] 0.4c tool_choice=write_file response: %s\n", http_body_ptr(&resp));
        CHECK(st == 200);
        CHECK(strstr(http_body_ptr(&resp), "\"finish_reason\":\"tool_calls\"") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "\"name\":\"write_file\"") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "\\\"path\\\": \\\"a.txt\\\"") != NULL);
        buf_free(&resp);

        /* 5f: >8 KiB (20 KiB) echoed assistant tool_calls[].function.arguments succeeds (HTTP 200)! */
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_STATIC_STOP);
        {
            Buf big_req = {0};
            buf_adds(&big_req,
                     "{\"messages\":[{\"role\":\"user\",\"content\":\"write file\"},"
                     "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_big_1\","
                     "\"type\":\"function\",\"function\":{\"name\":\"write\",\"arguments\":\"{\\\"filePath\\\":\\\"big.c\\\",\\\"content\\\":\\\"");
            for (int k = 0; k < 20000; k++) {
                char ch = (char)('a' + (k % 26));
                buf_add(&big_req, &ch, 1);
            }
            buf_adds(&big_req,
                     "\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_big_1\",\"content\":\"ok\"},"
                     "{\"role\":\"user\",\"content\":\"next step\"}],\"reasoning_effort\":\"none\",\"max_tokens\":8}");
            CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, big_req.data, &st, &resp) == 0);
            buf_free(&big_req);
            fprintf(stderr, "[p0b] 0.4d 20KiB echoed tool arguments HTTP status=%d\n", st);
            CHECK(st == 200);
            CHECK(strstr(http_body_ptr(&resp), "\"content\":\"OK\"") != NULL);
            buf_free(&resp);
        }

        /* 5g: Tool-free request preserves literal <tool_call> token in content instead of entering phase=3! */
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_PREFER_TOOL_OPEN);
        {
            const char *req_lit_tc =
                "{\"messages\":[{\"role\":\"user\",\"content\":\"Emit literal tag\"}],"
                "\"reasoning_effort\":\"none\",\"max_tokens\":2}";
            CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, req_lit_tc, &st, &resp) == 0);
            fprintf(stderr, "[p0b] 0.4e tool-free literal <tool_call> response: %s\n", http_body_ptr(&resp));
            CHECK(st == 200);
            CHECK(strstr(http_body_ptr(&resp), "\"tool_calls\"") == NULL);
            CHECK(strstr(http_body_ptr(&resp), "\"content\":\"<tool_call><tool_call>\"") != NULL);
            buf_free(&resp);
        }

        /* 5h: 30-turn (>300 segments, exceeding initial seg_cap=256) multi-turn tool history grows seg_cap on Q4_ERR_CAP (8)! */
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_STATIC_STOP);
        {
            Buf deep_req = {0};
            buf_adds(&deep_req, "{\"messages\":[{\"role\":\"user\",\"content\":\"build project\"}");
            for (int t = 0; t < 30; t++) {
                buf_addf(&deep_req,
                         ",{\"role\":\"assistant\",\"reasoning_content\":\"step %d\",\"content\":\"\","
                         "\"tool_calls\":[{\"id\":\"c_%d\",\"type\":\"function\","
                         "\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"ls\\\"}\"}}]}"
                         ",{\"role\":\"tool\",\"tool_call_id\":\"c_%d\",\"content\":\"ok %d\"}",
                         t, t, t, t);
            }
            buf_adds(&deep_req, "],\"reasoning_effort\":\"high\",\"max_tokens\":8}");
            CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, deep_req.data, &st, &resp) == 0);
            buf_free(&deep_req);
            fprintf(stderr, "[p0b] 0.4f 30-turn (>300 segs) HTTP status=%d body=%s\n", st, http_body_ptr(&resp));
            CHECK(st == 200);
            CHECK(strstr(http_body_ptr(&resp), "\"reasoning_content\":\"OK\"") != NULL);
            buf_free(&resp);
        }
    }

    /* ---------------------------------------------------------------------
     * 6. Test 0.5 + Upstream Parity: --capture-jsonl <dir> ATIF v1.6 TrainingTrace
     *    + /v1/prefix-prewarm & /v1/workspace-context routes!
     * --------------------------------------------------------------------- */
    {
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_STATIC_STOP);
        int st = 0;
        Buf resp = {0};
        const char *resp_api_body =
            "{\"input\":\"Hello from responses API\",\"reasoning\":{\"effort\":\"none\"},"
            "\"metadata\":{\"session_id\":\"ses_resp_meta\",\"parent_call_id\":\"call_meta_1\"},\"max_output_tokens\":12}";
        CHECK(http_raw_request(port, "POST", "/v1/responses", NULL, resp_api_body, &st, &resp) == 0);
        CHECK(st == 200 && strstr(http_body_ptr(&resp), "\"output_text\":\"OK\"") != NULL);
        buf_free(&resp);

        const char *ws_body = "{\"files\":[{\"path\":\"src/a.c\",\"content\":\"int add(int x, int y) { return x + y; }\"}]}";
        CHECK(http_raw_request(port, "POST", "/v1/workspace-context", NULL, ws_body, &st, &resp) == 0);
        CHECK(st == 200 && strstr(http_body_ptr(&resp), "\"ingested_files\":1") != NULL);
        buf_free(&resp);

        CHECK(http_raw_request(port, "GET", "/health", NULL, NULL, &st, &resp) == 0);
        CHECK(st == 200 && strstr(http_body_ptr(&resp), "\"workspace_files\":1") != NULL);
        buf_free(&resp);

        CHECK(http_raw_request(port, "GET", "/props", NULL, NULL, &st, &resp) == 0);
        CHECK(st == 200 && strstr(http_body_ptr(&resp), "\"ok\":true") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "\"supports_tools\":true") != NULL);
        buf_free(&resp);

        char snap_path[600];
        snprintf(snap_path, sizeof(snap_path), "%s/prewarm.q4p", tmp_dir);
        sv.prefix_snapshot_save = snap_path;
        const char *pw_body = "{\"messages\":[{\"role\":\"system\",\"content\":\"You are a helpful coding agent.\"}]}";
        CHECK(http_raw_request(port, "POST", "/v1/prefix-prewarm", NULL, pw_body, &st, &resp) == 0);
        CHECK(st == 200 && strstr(http_body_ptr(&resp), "\"saved_to_disk\":true") != NULL);
        buf_free(&resp);
        int loaded_toks = 0;
        q4_mutex_lock(&sv.mu);
        CHECK(load_prefix_snapshot_mmap(&sv, snap_path, &loaded_toks) == 0 && loaded_toks > 0);
        q4_mutex_unlock(&sv.mu);
        unlink(snap_path);
        sv.prefix_snapshot_save = NULL;

        FILE *tf = fopen(trace_file, "rb");
        CHECK(tf != NULL);
        fseek(tf, 0, SEEK_END);
        long tsz = ftell(tf);
        fseek(tf, 0, SEEK_SET);
        CHECK(tsz > 200);
        char *tbuf = (char *)malloc((size_t)tsz + 1u);
        CHECK(fread(tbuf, 1, (size_t)tsz, tf) == (size_t)tsz);
        tbuf[tsz] = '\0';
        fclose(tf);

        /* Verify JSONL trace records contain all required P0B / ATIF v1.6 fields */
        CHECK(strstr(tbuf, "\"schema\":\"psionic.training_trace.v1\"") != NULL);
        CHECK(strstr(tbuf, "\"atif_version\":\"1.6\"") != NULL);
        CHECK(strstr(tbuf, "\"session_id\":\"ses_opencode_99\"") != NULL);
        CHECK(strstr(tbuf, "\"parent_call_id\":\"call_parent_42\"") != NULL);
        CHECK(strstr(tbuf, "\"session_id\":\"ses_resp_meta\"") != NULL);
        CHECK(strstr(tbuf, "\"parent_call_id\":\"call_meta_1\"") != NULL);
        CHECK(strstr(tbuf, "\"endpoint\":\"/v1/chat/completions\"") != NULL);
        CHECK(strstr(tbuf, "\"endpoint\":\"/v1/responses\"") != NULL);
        CHECK(strstr(tbuf, "\"prompt_token_ids\":[") != NULL);
        CHECK(strstr(tbuf, "\"completion_token_ids\":[") != NULL);
        CHECK(strstr(tbuf, "\"behavior_logprobs\":[") != NULL);
        CHECK(strstr(tbuf, "\"finish_reason\":\"tool_calls\"") != NULL);
        CHECK(strstr(tbuf, "\"finish_reason\":\"aborted\"") != NULL);
        CHECK(strstr(tbuf, "\"cached_tokens\":") != NULL);
        CHECK(strstr(tbuf, "\"think_tokens\":") != NULL);
        CHECK(strstr(tbuf, "\"engine\":\"psionic-mock\"") != NULL);
        CHECK(strstr(tbuf, sv.model_sha256) != NULL);

        /* Verify every line in traces.jsonl starts with '{' and ends with '}' before '\n' */
        int line_cnt = 0;
        char *lp = tbuf;
        while (*lp) {
            char *nl = strchr(lp, '\n');
            CHECK(nl != NULL && nl > lp);
            CHECK(lp[0] == '{' && nl[-1] == '}');
            line_cnt++;
            lp = nl + 1;
        }
        fprintf(stderr, "[p0b] 0.5 verified %d atomic JSONL TrainingTrace lines in %s\n", line_cnt, trace_file);
        CHECK(line_cnt >= 8);
        free(tbuf);
    }

    /* ---------------------------------------------------------------------
     * 7. Agent Q Seam-2 Native In-Slot `<exec_call>` Class-E Execution + 1-Bit Tamper Refusal
     * --------------------------------------------------------------------- */
    {
        char mod_root[600], mod_sub[640], mf_file[700], wt_file[700];
        snprintf(mod_root, sizeof(mod_root), "%s/mods", tmp_dir);
        snprintf(mod_sub, sizeof(mod_sub), "%s/m10", mod_root);
        CHECK(q4_mkdir_p(mod_sub) == 0);

        /* Construct a minimal exact `exec-vm-v1` F64 `oa-exec-conf-lint` safetensors artifact
           (D=8, L=0, inputs=6, outputs=3: readout checks `ob - cb == 0` -> out=[1, ob-cb, ok-ck] at [14,14,6,6,0,0]) */
        const char *st_hdr =
            "{\"__metadata__\":{\"dtype\":\"F64\",\"format\":\"exec-vm-v1\",\"inputs\":\"6\",\"layers\":\"0\",\"outputs\":\"3\",\"width\":\"8\"},"
            "\"readout.W_out\":{\"data_offsets\":[0,192],\"dtype\":\"F64\",\"shape\":[3,8]}}";
        uint64_t hlen = (uint64_t)strlen(st_hdr);
        double w_out[24];
        memset(w_out, 0, sizeof(w_out));
        /* Row 0: 1.0 * x[0] (bias=1) -> 1; Row 1: x[1] - x[2] (ob - cb); Row 2: x[3] - x[4] (ok - ck) */
        w_out[0 * 8 + 0] = 1.0;
        w_out[1 * 8 + 1] = 1.0; w_out[1 * 8 + 2] = -1.0;
        w_out[2 * 8 + 3] = 1.0; w_out[2 * 8 + 4] = -1.0;

        size_t st_total = 8u + (size_t)hlen + sizeof(w_out);
        uint8_t *st_bytes = (uint8_t *)malloc(st_total);
        CHECK(st_bytes != NULL);
        for (int b = 0; b < 8; b++) st_bytes[b] = (uint8_t)((hlen >> (b * 8)) & 0xffu);
        memcpy(st_bytes + 8u, st_hdr, (size_t)hlen);
        memcpy(st_bytes + 8u + (size_t)hlen, w_out, sizeof(w_out));

        char wt_sha[65];
        sha256_hex_bytes(st_bytes, st_total, wt_sha);

        snprintf(wt_file, sizeof(wt_file), "%s/weights.safetensors", mod_sub);
        FILE *wf = fopen(wt_file, "wb");
        CHECK(wf != NULL);
        CHECK(fwrite(st_bytes, 1, st_total, wf) == st_total);
        fclose(wf);

        snprintf(mf_file, sizeof(mf_file), "%s/manifest.json", mod_sub);
        FILE *mf = fopen(mf_file, "wb");
        CHECK(mf != NULL);
        fprintf(mf, "{\"name\":\"oa-exec-conf-lint\",\"weight_digest\":\"%s\"}\n", wt_sha);
        fclose(mf);

        sv.exec_modules_dir = mod_root;
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_EXEC_CALL_SEAM2);

        int st = 0;
        Buf resp = {0};
        const char *exec_req =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Verify config lint\"}],"
            "\"reasoning_effort\":\"low\",\"max_tokens\":256}";
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, exec_req, &st, &resp) == 0);
        fprintf(stderr, "[p0b] Seam-2 exec_call response: %s\n", http_body_ptr(&resp));
        CHECK(st == 200);
        CHECK(strstr(http_body_ptr(&resp), "<exec_return module=\\\"oa-exec-conf-lint\\\" ok=\\\"true\\\" receipt=\\\"sha256:") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "[1,0,0]</exec_return> DONE") != NULL);
        buf_free(&resp);

        /* Flip 1 bit in weights.safetensors -> MUST fail closed with weight_digest_mismatch! */
        st_bytes[st_total - 1u] ^= 0x01u;
        wf = fopen(wt_file, "wb");
        CHECK(wf != NULL);
        CHECK(fwrite(st_bytes, 1, st_total, wf) == st_total);
        fclose(wf);

        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, exec_req, &st, &resp) == 0);
        fprintf(stderr, "[p0b] Seam-2 tampered response: %s\n", http_body_ptr(&resp));
        CHECK(st == 200);
        CHECK(strstr(http_body_ptr(&resp), "<exec_refuse module=\\\"oa-exec-conf-lint\\\" code=\\\"weight_digest_mismatch\\\"") != NULL);
        CHECK(strstr(http_body_ptr(&resp), "/> DONE") != NULL);
        buf_free(&resp);

        sv.exec_modules_dir = NULL;
        free(st_bytes);
        unlink(wt_file);
        unlink(mf_file);
        rmdir(mod_sub);
        rmdir(mod_root);
    }

    /* ---------------------------------------------------------------------
     * 9. Test IR6 (#1198): In-place reasoning_effort escalation (medium -> high -> medium)
     *    retains 100% of resident GDN + QSA prefix cache AND upgrades think_budget 1024 -> 4096!
     * --------------------------------------------------------------------- */
    {
        q4_atomic_store_int(&sess->gen_mode, MOCK_GEN_ENDLESS_THINK_THEN_TOOL);
        int st = 0;
        Buf resp1 = {0}, resp2 = {0}, resp3 = {0};

        /* Invalid anchor_effort ("off") must reject cleanly with HTTP 400 */
        const char *bad_anch =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"fix E0406\"}],"
            "\"reasoning_effort\":\"high\",\"anchor_effort\":\"off\",\"max_tokens\":64}";
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, bad_anch, &st, &resp1) == 0);
        CHECK(st == 400);
        buf_free(&resp1);

        const char *tools_spec =
            "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{"
            "\"limit\":{\"type\":\"integer\"},\"follow\":{\"type\":\"boolean\"}}}}}]";

        /* Turn 1: Stage-1 Qwen4 @ medium (think_budget = 1024) on a >2K-token coding prompt */
        Buf hist = {0};
        buf_adds(&hist, "{\"role\":\"user\",\"content\":\"IR6_STAGE1_CTX ");
        for (int k = 0; k < 256; k++) buf_adds(&hist, "alpha beta gamma delta ");
        buf_adds(&hist, "\"}");

        Buf t1_req = {0};
        buf_addf(&t1_req, "{\"messages\":[%s],\"tools\":%s,\"reasoning_effort\":\"medium\",\"max_tokens\":4096}",
                 hist.data, tools_spec);
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, t1_req.data, &st, &resp1) == 0);
        CHECK(st == 200);
        int turn1_saved = sess->snaps[sess->last_save_slot].pos;
        CHECK(turn1_saved > 2000);
        const char *rt1_s = strstr(http_body_ptr(&resp1), "\"reasoning_tokens\":");
        CHECK(rt1_s != NULL && atoi(rt1_s + 19) == 1025);
        const char *m1_0 = NULL, *m1_1 = NULL;
        const char *ch1_0 = NULL, *ch1_1 = NULL;
        const char *b1 = http_body_ptr(&resp1), *b1_end = resp1.data + resp1.len;
        CHECK(js_obj_get(b1, b1_end, "choices", &ch1_0, &ch1_1));
        const char *el1 = js_skip_ws(ch1_0 + 1, ch1_1);
        const char *el1_end = js_skip_value(el1, ch1_1);
        CHECK(js_obj_get(el1, el1_end, "message", &m1_0, &m1_1));
        const char *id1 = strstr(m1_0, "\"id\":\"");
        CHECK(id1 != NULL && id1 < m1_1);
        id1 += 6;
        const char *id1_e = strchr(id1, '"');
        CHECK(id1_e != NULL && id1_e < m1_1);

        /* Append Turn 1 assistant message + compiler-error tool result */
        buf_adds(&hist, ",");
        buf_add(&hist, m1_0, (size_t)(m1_1 - m1_0));
        buf_adds(&hist, ",{\"role\":\"tool\",\"tool_call_id\":\"");
        buf_add(&hist, id1, (size_t)(id1_e - id1));
        buf_adds(&hist, "\",\"content\":\"psionic/lib/route.coax:42:5: error[E0406]: assertion failed\"}");
        buf_free(&resp1);

        /* Turn 2: Stage-2 in-place escalation to reasoning_effort="high" (in_place_effort=true, max_tokens=16384) */
        Buf t2_req = {0};
        buf_addf(&t2_req, "{\"messages\":[%s],\"tools\":%s,\"reasoning_effort\":\"high\",\"in_place_effort\":true,\"max_tokens\":16384}",
                 hist.data, tools_spec);
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, t2_req.data, &st, &resp2) == 0);
        CHECK(st == 200);
        const char *cd2 = strstr(http_body_ptr(&resp2), "\"cached_tokens\":");
        const char *rt2_s = strstr(http_body_ptr(&resp2), "\"reasoning_tokens\":");
        CHECK(cd2 != NULL && rt2_s != NULL);
        int cached_t2 = atoi(cd2 + 16);
        int rtok_t2 = atoi(rt2_s + 19);
        fprintf(stderr, "[ir6] Turn 1 saved=%d (slot=%d) -> Turn 2 cached_tokens=%d, reasoning_tokens=%d\n",
                turn1_saved, sess->last_save_slot, cached_t2, rtok_t2);
        if (cached_t2 != turn1_saved) {
            for (int si = 0; si < 4; si++) {
                if (!sess->snaps[si].valid) continue;
                int cp = 0;
                while (cp < sess->snaps[si].pos && cp < sess->pos &&
                       sess->snaps[si].tokens[cp] == sess->live_tokens[cp]) cp++;
                fprintf(stderr, "[ir6-dbg] snap[%d] pos=%d cp=%d snap[cp]=%d live[cp]=%d\n",
                        si, sess->snaps[si].pos, cp,
                        cp < sess->snaps[si].pos ? sess->snaps[si].tokens[cp] : -1,
                        cp < sess->pos ? sess->live_tokens[cp] : -1);
            }
        }
        CHECK(cached_t2 == turn1_saved);
        CHECK(rtok_t2 == 4097);
        int turn2_saved = sess->snaps[sess->last_save_slot].pos;
        CHECK(turn2_saved > turn1_saved);

        const char *m2_0 = NULL, *m2_1 = NULL, *ch2_0 = NULL, *ch2_1 = NULL;
        const char *b2 = http_body_ptr(&resp2), *b2_end = resp2.data + resp2.len;
        CHECK(js_obj_get(b2, b2_end, "choices", &ch2_0, &ch2_1));
        const char *el2 = js_skip_ws(ch2_0 + 1, ch2_1);
        const char *el2_end = js_skip_value(el2, ch2_1);
        CHECK(js_obj_get(el2, el2_end, "message", &m2_0, &m2_1));
        const char *id2 = strstr(m2_0, "\"id\":\"");
        CHECK(id2 != NULL && id2 < m2_1);
        id2 += 6;
        const char *id2_e = strchr(id2, '"');
        CHECK(id2_e != NULL && id2_e < m2_1);

        buf_adds(&hist, ",");
        buf_add(&hist, m2_0, (size_t)(m2_1 - m2_0));
        buf_adds(&hist, ",{\"role\":\"tool\",\"tool_call_id\":\"");
        buf_add(&hist, id2, (size_t)(id2_e - id2));
        buf_adds(&hist, "\",\"content\":\"115 checks, 115 passed, 0 failed\"}");
        buf_free(&resp2);

        /* Turn 3: Stage-1 return to reasoning_effort="medium" -> 100% Turn 1 + Turn 2 cache hit & budget back to 1024! */
        Buf t3_req = {0};
        buf_addf(&t3_req, "{\"messages\":[%s],\"tools\":%s,\"reasoning_effort\":\"medium\",\"max_tokens\":4096}",
                 hist.data, tools_spec);
        CHECK(http_raw_request(port, "POST", "/v1/chat/completions", NULL, t3_req.data, &st, &resp3) == 0);
        CHECK(st == 200);
        const char *cd3 = strstr(http_body_ptr(&resp3), "\"cached_tokens\":");
        const char *rt3_s = strstr(http_body_ptr(&resp3), "\"reasoning_tokens\":");
        CHECK(cd3 != NULL && rt3_s != NULL);
        int cached_t3 = atoi(cd3 + 16);
        int rtok_t3 = atoi(rt3_s + 19);
        fprintf(stderr, "[ir6] Turn 2 saved=%d -> Turn 3 cached_tokens=%d (100%% hit), reasoning_tokens=%d (medium budget 1024)\n",
                turn2_saved, cached_t3, rtok_t3);
        CHECK(cached_t3 == turn2_saved);
        CHECK(rtok_t3 == 1025);
        buf_free(&resp3);

        buf_free(&hist);
        buf_free(&t1_req);
        buf_free(&t2_req);
        buf_free(&t3_req);
    }

    /* Cleanly stop server thread and tear down */
    q4_atomic_store_int(&sv.stop_flag, 1);
    pthread_join(srv_th, NULL);
    q4_sock_close(lfd);
    q4_server_destroy_state(&sv);
    qwen4_session_close(sess);

    unlink(trace_file);
    rmdir(cap_dir);
    unlink(tik_path);
    rmdir(tmp_dir);

    fprintf(stderr, "ALL qwen4_serve_p0b_test CHECKS PASSED!\n");
    return 0;
}
