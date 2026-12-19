/* Firm reason: 5 (strict C11 -Wall -Wextra -Werror + ASan/UBSan integration test for AC-08 /
   openagents#14853: verifies --zdr 0 B lockout & HTTP 400 refusal, cross-salt_id HTTP 404
   isolation, 64 MiB / 1,024-entry LRU + 1 h TTL eviction with pre-free zeroization proof,
   item_reference & /v1/responses/compact round-trip, and 10-round live HTTP loopback
   previous_response_id tool-calling parity + O(dL) pre-tokenized prefix reuse). */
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
    int32_t          *last_prompt_tokens;
    int               last_prompt_len;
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

static int32_t byte_to_mock_tok(unsigned char ch) {
    if (ch == '\n') return 198;
    if (ch == 198) return (int32_t)'\n';
    return (int32_t)ch;
}

/* Deterministic mock model:
   Counts how many `<tool_response>` (`QWEN4_TOK_TOOL_RESPONSE_OPEN`) blocks appear in the prompt:
   - For rounds 0..8 (< 9 tool responses so far), emits `<think>plan_R</think>\n<tool_call>\n<function=step_tool>\n<parameter=round>\nR\n</parameter>\n</function>\n</tool_call><|im_end|>`.
   - Once 9 tool responses have been observed (round 9, the 10th turn), emits `<think>done</think>\nFINAL_10_ROUND_OK<|im_end|>`. */
static void mock_compute_logits(Qwen4Session *s) {
    for (int i = 0; i < QWEN4_VOCAB_SIZE; i++) s->logits[i] = -20.0f;
    int32_t want = QWEN4_TOK_IM_END;

    /* Locate start of current assistant generation (`<|im_start|>assistant\n<think>`) */
    int cur_think_open = -1;
    for (int p = s->pos - 1; p >= 0; p--) {
        if (s->live_tokens[p] == QWEN4_TOK_IM_END) break;
        if (s->live_tokens[p] == QWEN4_TOK_THINK_OPEN) {
            cur_think_open = p;
            break;
        }
    }

    int scan_end = (cur_think_open >= 0) ? cur_think_open : s->pos;
    int first_im_end = 0;
    for (int p = 0; p < scan_end; p++) {
        if (s->live_tokens[p] == QWEN4_TOK_IM_END) { first_im_end = p + 1; break; }
    }
    int tool_resp_count = 0;
    for (int p = first_im_end; p < scan_end; p++) {
        if (s->live_tokens[p] == QWEN4_TOK_TOOL_CALL_CLOSE) tool_resp_count++;
    }

    if (cur_think_open >= 0) {
        int gen_think_close = -1;
        for (int p = cur_think_open + 1; p < s->pos; p++) {
            if (s->live_tokens[p] == QWEN4_TOK_THINK_CLOSE) {
                gen_think_close = p;
                break;
            }
        }
        char think_txt[32];
        snprintf(think_txt, sizeof(think_txt), "plan_%d", tool_resp_count + 1);
        size_t tlen = strlen(think_txt);
        if (gen_think_close < 0) {
            int rel = s->pos - (cur_think_open + 1);
            if (rel >= 0 && (size_t)rel < tlen) {
                want = byte_to_mock_tok((unsigned char)think_txt[rel]);
            } else {
                want = QWEN4_TOK_THINK_CLOSE;
            }
        } else if (tool_resp_count >= 9) {
            const char *ans = "\nFINAL_10_ROUND_OK";
            size_t alen = strlen(ans);
            int rel = s->pos - (gen_think_close + 1);
            if (rel >= 0 && (size_t)rel < alen) {
                want = byte_to_mock_tok((unsigned char)ans[rel]);
            } else {
                want = QWEN4_TOK_IM_END;
            }
        } else {
            int after_close = gen_think_close + 1;
            int tc_open = -1;
            int tc_close = -1;
            for (int p = after_close; p < s->pos; p++) {
                if (s->live_tokens[p] == QWEN4_TOK_TOOL_CALL_OPEN) tc_open = p;
                else if (s->live_tokens[p] == QWEN4_TOK_TOOL_CALL_CLOSE) tc_close = p;
            }
            if (tc_close >= 0) {
                want = QWEN4_TOK_IM_END;
            } else if (tc_open < 0) {
                want = (s->pos == after_close) ? 198 : QWEN4_TOK_TOOL_CALL_OPEN;
            } else {
                char body[128];
                snprintf(body, sizeof(body),
                         "\n<function=step_tool>\n<parameter=round>\nstep_%d\n</parameter>\n</function>\n",
                         tool_resp_count + 1);
                size_t blen = strlen(body);
                int rel = s->pos - (tc_open + 1);
                if (rel >= 0 && (size_t)rel < blen) {
                    want = byte_to_mock_tok((unsigned char)body[rel]);
                } else {
                    want = QWEN4_TOK_TOOL_CALL_CLOSE;
                }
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
    s->last_prompt_tokens = (int32_t *)calloc((size_t)s->max_ctx, sizeof(int32_t));
    s->logits = (float *)calloc(QWEN4_VOCAB_SIZE, sizeof(float));
    s->logits_valid_at = -1;
    return s;
}

void qwen4_session_close(Qwen4Session *s) {
    if (!s) return;
    qwen4_tokenizer_free(&s->tok);
    free(s->live_tokens);
    free(s->last_prompt_tokens);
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
int                       qwen4_session_open_slot(Qwen4Session *p, int m, Qwen4Session **o, char *e, size_t eb) {
    (void)p; (void)m; if (o) *o = NULL; if (e && eb > 0) snprintf(e, eb, "mock"); return -1;
}
int                       qwen4_step_slots(Qwen4Session **sl, const int32_t *t, int n) { (void)sl; (void)t; (void)n; return -1; }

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
int  qwen4_prefix_restore(Qwen4Session *s, const int32_t *t, int n) {
    (void)t; (void)n;
    if (s) { s->pos = 0; s->live_len = 0; s->logits_valid_at = -1; }
    return 0;
}
void qwen4_set_prefill_progress_cb(Qwen4Session *s, Qwen4PrefillProgressFn cb, void *ctx) {
    (void)s; (void)cb; (void)ctx;
}

int qwen4_prefill_multimodal(Qwen4Session *s, const int32_t *tokens, const uint8_t *mask,
                             const float *ov, const Qwen4MropePos *mrope, int n_tokens, int compute_last_logits) {
    (void)mask; (void)ov; (void)mrope;
    if (!s || !tokens || n_tokens < 0 || s->pos + n_tokens > s->max_ctx) return -1;
    int was_zero = (s->pos == 0);
    for (int i = 0; i < n_tokens; i++) s->live_tokens[s->pos++] = tokens[i];
    s->live_len = s->pos;
    if (was_zero && n_tokens > 0) {
        memcpy(s->last_prompt_tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
        s->last_prompt_len = n_tokens;
    }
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

static int http_request_raw(int port, const char *method, const char *path,
                            const char *extra_hdrs, const char *body,
                            int *out_status, Buf *out_raw) {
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
    size_t blen = body ? strlen(body) : 0u;
    Buf req = {0};
    buf_addf(&req,
             "%s %s HTTP/1.1\r\n"
             "Host: 127.0.0.1:%d\r\n"
             "%s"
             "%s"
             "Content-Length: %zu\r\n"
             "Connection: close\r\n\r\n",
             method, path, port,
             blen > 0 ? "Content-Type: application/json\r\n" : "",
             extra_hdrs ? extra_hdrs : "",
             blen);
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

typedef struct {
    size_t checked_buffers;
    size_t checked_bytes;
    size_t nonzero_bytes;
} ZeroAuditCtx;

static void zero_audit_hook(const void *ptr, size_t len, void *ctx) {
    ZeroAuditCtx *zc = (ZeroAuditCtx *)ctx;
    const uint8_t *b = (const uint8_t *)ptr;
    zc->checked_buffers++;
    zc->checked_bytes += len;
    for (size_t i = 0; i < len; i++) {
        if (b[i] != 0u) zc->nonzero_bytes++;
    }
}

/* Extracts `id`, first `call_id` / `name` / `arguments`, and `output_text` from a non-streaming `/v1/responses` JSON body. */
static int parse_nonstream_resp(const char *json, char *out_resp_id, size_t id_cap,
                                char *out_call_id, size_t cid_cap,
                                char *out_fn_name, size_t fn_cap,
                                char *out_fn_args, size_t args_cap,
                                char *out_text, size_t txt_cap) {
    const char *end = json + strlen(json);
    char *rid = js_get_str_alloc(json, end, "id");
    if (!rid) return -1;
    snprintf(out_resp_id, id_cap, "%s", rid);
    free(rid);

    out_call_id[0] = '\0';
    out_fn_name[0] = '\0';
    out_fn_args[0] = '\0';
    out_text[0] = '\0';

    char *ot = js_get_str_alloc(json, end, "output_text");
    if (ot) {
        snprintf(out_text, txt_cap, "%s", ot);
        free(ot);
    }

    const char *o0 = NULL, *o1 = NULL;
    if (js_obj_get(json, end, "output", &o0, &o1) && o0 && *js_skip_ws(o0, o1) == '[') {
        const char *p = js_skip_ws(o0, o1) + 1;
        while (p < o1) {
            p = js_skip_ws(p, o1);
            if (p >= o1 || *p == ']') break;
            const char *ee = js_skip_value(p, o1);
            if (!ee || *p != '{') break;
            char *tp = js_get_str_alloc(p, ee, "type");
            if (tp && strcmp(tp, "function_call") == 0 && !out_call_id[0]) {
                char *cid = js_get_str_alloc(p, ee, "call_id");
                char *nm  = js_get_str_alloc(p, ee, "name");
                char *ag  = js_get_str_alloc(p, ee, "arguments");
                if (cid) snprintf(out_call_id, cid_cap, "%s", cid);
                if (nm)  snprintf(out_fn_name, fn_cap, "%s", nm);
                if (ag)  snprintf(out_fn_args, args_cap, "%s", ag);
                free(cid); free(nm); free(ag);
            }
            free(tp);
            p = js_skip_ws(ee, o1);
            if (p < o1 && *p == ',') p++;
        }
    }
    return 0;
}

/* Parses SSE stream from `/v1/responses` (`stream: true`) to extract `response.id`, streamed `call_id`/`name`/`arguments`, and streamed `output_text`. */
static int parse_sse_resp(const char *sse_body, char *out_resp_id, size_t id_cap,
                          char *out_call_id, size_t cid_cap,
                          char *out_fn_name, size_t fn_cap,
                          char *out_fn_args, size_t args_cap,
                          Buf *out_text) {
    out_resp_id[0] = '\0';
    out_call_id[0] = '\0';
    out_fn_name[0] = '\0';
    out_fn_args[0] = '\0';
    const char *p = sse_body;
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        while (len > 0 && (p[len - 1] == '\r' || p[len - 1] == ' ')) len--;
        if (len > 6 && strncmp(p, "data: ", 6) == 0) {
            const char *d = p + 6;
            size_t dlen = len - 6;
            if (!(dlen == 6 && memcmp(d, "[DONE]", 6) == 0) && *d == '{') {
                const char *dend = d + dlen;
                char *tp = js_get_str_alloc(d, dend, "type");
                if (tp && (strcmp(tp, "response.created") == 0 || strcmp(tp, "response.completed") == 0)) {
                    const char *r0 = NULL, *r1 = NULL;
                    if (js_obj_get(d, dend, "response", &r0, &r1)) {
                        char *rid = js_get_str_alloc(r0, r1, "id");
                        if (rid) {
                            snprintf(out_resp_id, id_cap, "%s", rid);
                            free(rid);
                        }
                    }
                } else if (tp && strcmp(tp, "response.output_text.delta") == 0) {
                    char *dl = js_get_str_alloc(d, dend, "delta");
                    if (dl) { buf_adds(out_text, dl); free(dl); }
                } else if (tp && strcmp(tp, "response.function_call_arguments.done") == 0) {
                    char *cid = js_get_str_alloc(d, dend, "call_id");
                    char *nm  = js_get_str_alloc(d, dend, "name");
                    char *ag  = js_get_str_alloc(d, dend, "arguments");
                    if (cid) snprintf(out_call_id, cid_cap, "%s", cid);
                    if (nm)  snprintf(out_fn_name, fn_cap, "%s", nm);
                    if (ag)  snprintf(out_fn_args, args_cap, "%s", ag);
                    free(cid); free(nm); free(ag);
                }
                free(tp);
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
    if (out_call_id[0] && out_text->data && is_ascii_ws_only(out_text->data, out_text->len)) {
        out_text->len = 0;
        out_text->data[0] = '\0';
    }
    return out_resp_id[0] ? 0 : -1;
}

int main(void) {
    (void)on_sigint;
    signal(SIGPIPE, SIG_IGN);

    char tmp_dir[] = "/tmp/psionic-ac08-XXXXXX";
    CHECK(mkdtemp(tmp_dir) != NULL);
    char tik_path[512];
    snprintf(tik_path, sizeof(tik_path), "%s/tiktoken.txt", tmp_dir);
    CHECK(build_synthetic_tiktoken_file(tik_path) == 0);

    const char *step_tools =
        "[{\"type\":\"function\",\"name\":\"step_tool\","
        "\"description\":\"Execute step\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"round\":{\"type\":\"string\"}},\"required\":[\"round\"]}}]";

    /* =========================================================================
       1. Mandatory --zdr 0 B heap lockout & HTTP 400 refusal on live loopback
       ========================================================================= */
    {
        char err[256] = {0};
        Qwen4Session *zsess = mock_session_create(tik_path, 16384, err, sizeof(err));
        CHECK(zsess != NULL);

        ServerState zsv;
        CHECK(q4_server_init_state(&zsv, zsess, tik_path, "qwen4-35b-a3b-zdr", 0, 0, NULL, err, sizeof(err)) == 0);
        CHECK(q4_resp_store_heap_bytes(&zsv.resp_store) == 0u);
        CHECK(q4_server_configure_security(&zsv, "127.0.0.1", NULL, NULL, 1, 60, 0, NULL, err, sizeof(err)) == 0);
        /* Even if someone passes store_mib=64 under zdr=1, #authority forces capacity=0 and 0 B allocated */
        CHECK(q4_resp_store_configure(&zsv.resp_store, 1, 64) == 0);
        CHECK(zsv.resp_store.cfg.capacity_bytes == 0);
        CHECK(zsv.resp_store.meta == NULL && zsv.resp_store.payloads == NULL);
        CHECK(q4_resp_store_heap_bytes(&zsv.resp_store) == 0u);

        int zport = 0;
        int zlfd = q4_server_bind_listen("127.0.0.1", 0, &zport);
        CHECK(zlfd >= 0 && zport > 0);
        ServerRunner zrunner = { &zsv, zlfd };
        pthread_t zth;
        CHECK(pthread_create(&zth, NULL, server_thread_fn, &zrunner) == 0);

        /* GET /props and /server_info must advertise responses_store:false, responses_compact:false */
        Buf props = {0};
        int st = 0;
        CHECK(http_request_raw(zport, "GET", "/props", NULL, NULL, &st, &props) == 0);
        CHECK(st == 200);
        const char *pb = http_body_ptr(&props);
        CHECK(strstr(pb, "\"zdr\":true") != NULL);
        CHECK(strstr(pb, "\"responses_store\":false") != NULL);
        CHECK(strstr(pb, "\"responses_compact\":false") != NULL);
        CHECK(strstr(pb, "\"responses_store_mib\":0") != NULL);
        buf_free(&props);

        /* POST /v1/responses with store:true -> HTTP 400 zdr_disallows_response_store */
        Buf r1 = {0};
        CHECK(http_request_raw(zport, "POST", "/v1/responses", NULL,
                               "{\"model\":\"qwen4-35b-a3b-zdr\",\"store\":true,\"stream\":false,\"input\":\"hello\"}",
                               &st, &r1) == 0);
        CHECK(st == 400);
        CHECK(strstr(http_body_ptr(&r1), "zdr_disallows_response_store") != NULL);
        CHECK(q4_resp_store_heap_bytes(&zsv.resp_store) == 0u);
        buf_free(&r1);

        /* POST /v1/responses with previous_response_id -> HTTP 400 zdr_disallows_response_store */
        Buf r2 = {0};
        CHECK(http_request_raw(zport, "POST", "/v1/responses", NULL,
                               "{\"model\":\"qwen4-35b-a3b-zdr\",\"store\":false,\"stream\":false,"
                               "\"previous_response_id\":\"resp_0123456789abcdef0123456789abcdef\",\"input\":\"hi\"}",
                               &st, &r2) == 0);
        CHECK(st == 400);
        CHECK(strstr(http_body_ptr(&r2), "zdr_disallows_response_store") != NULL);
        buf_free(&r2);

        /* POST /v1/responses/compact -> HTTP 400 zdr_disallows_response_store */
        Buf r3 = {0};
        CHECK(http_request_raw(zport, "POST", "/v1/responses/compact", NULL,
                               "{\"model\":\"qwen4-35b-a3b-zdr\",\"input\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                               &st, &r3) == 0);
        CHECK(st == 400);
        CHECK(strstr(http_body_ptr(&r3), "zdr_disallows_response_store") != NULL);
        buf_free(&r3);

        /* Stateless store:false without previous_response_id still works under --zdr with 0 B store allocation */
        Buf r4 = {0};
        CHECK(http_request_raw(zport, "POST", "/v1/responses", NULL,
                               "{\"model\":\"qwen4-35b-a3b-zdr\",\"store\":false,\"stream\":false,"
                               "\"max_output_tokens\":64,\"input\":\"stateless ok\"}",
                               &st, &r4) == 0);
        CHECK(st == 200);
        CHECK(strstr(http_body_ptr(&r4), "\"store\":false") != NULL);
        CHECK(q4_resp_store_heap_bytes(&zsv.resp_store) == 0u);
        buf_free(&r4);

        q4_atomic_store_int(&zsv.stop_flag, 1);
        pthread_join(zth, NULL);
        q4_sock_close(zlfd);
        q4_server_destroy_state(&zsv);
        qwen4_session_close(zsess);
        fprintf(stderr, "[ac08] 1/6 --zdr 0 B lockout & HTTP 400 refusals verified\n");
    }

    /* =========================================================================
       2. Direct 64 MiB cap, 1,024-entry LRU, & 1 h TTL eviction + 0x00 zeroing
       ========================================================================= */
    {
        Q4ResponsesStore st;
        ZeroAuditCtx zc = {0, 0, 0};
        q4_resp_store_init(&st, 0, 64);
        st.on_before_free = zero_audit_hook;
        st.on_before_free_ctx = &zc;

        int64_t t0 = 1700000000000LL;
        uint64_t salt_a = 0x1111222233334444ULL;

        /* Insert 1,024 entries at capacity boundary */
        char first_id[48] = {0};
        for (int i = 0; i < 1024; i++) {
            char rid[48];
            snprintf(rid, sizeof(rid), "resp_%032x", (unsigned)(i + 1));
            if (i == 0) snprintf(first_id, sizeof(first_id), "%s", rid);
            const char *secret_in = "[{\"id\":\"in_1\",\"type\":\"message\",\"role\":\"user\",\"content\":\"SENSITIVE_PAYLOAD_ALPHA\"}]";
            const char *secret_out = "[{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"TOP_SECRET_REPLY\"}]}]";
            int32_t toks[4] = { 101, 202, 303, 404 };
            CHECK(q4_resp_store_put(&st, rid, salt_a, t0 + i, 1,
                                    "sys_secret", 10, NULL, 0,
                                    secret_in, strlen(secret_in),
                                    secret_out, strlen(secret_out),
                                    NULL, 0, toks, 4, 2, 1, 0) == COAX_RspStatus_ok);
        }
        CHECK(q4_resp_store_active_count(&st, t0 + 1024) == 1024);

        /* 1,025th insert evicts slot 0 (`first_id`) and zeroes all freed buffers */
        CHECK(q4_resp_store_put(&st, "resp_00000000000000000000000000000500", salt_a, t0 + 1025, 1,
                                "sys", 3, NULL, 0, "[]", 2, "[]", 2, NULL, 0, NULL, 0, 2, 1, 0) == COAX_RspStatus_ok);
        /* Note: 0x500 == 1280 > 1024, so it is a fresh key */
        CHECK(q4_resp_store_active_count(&st, t0 + 1025) == 1024);
        CHECK(zc.checked_buffers >= 4 && zc.nonzero_bytes == 0);

        int hst = 0;
        CHECK(q4_resp_store_lookup_copy(&st, first_id, salt_a, t0 + 1026, NULL, NULL, &hst) == COAX_RspStatus_not_found);
        CHECK(hst == 404);

        /* Enforce 64 MiB byte cap: insert nine 8 MiB payloads (72 MiB > 64 MiB) -> used_bytes stays <= 64 MiB */
        size_t big_len = 8u * 1024u * 1024u;
        char *big_json = (char *)malloc(big_len + 32u);
        CHECK(big_json != NULL);
        memcpy(big_json, "[\"", 2u);
        memset(big_json + 2u, 'X', big_len - 4u);
        memcpy(big_json + big_len - 2u, "\"]", 3u);

        for (int b = 0; b < 9; b++) {
            char bid[48];
            snprintf(bid, sizeof(bid), "resp_bbbb000000000000000000000000%04x", (unsigned)b);
            CHECK(q4_resp_store_put(&st, bid, salt_a, t0 + 2000 + b, 1,
                                    NULL, 0, NULL, 0, big_json, big_len, "[]", 2,
                                    NULL, 0, NULL, 0, 2, 1, 0) == COAX_RspStatus_ok);
            CHECK(q4_resp_store_used_bytes(&st) <= (64LL * 1024LL * 1024LL));
        }
        /* Only 7 or 8 of the 8 MiB entries can coexist inside 64 MiB; b=0 MUST have been evicted & zeroed */
        CHECK(q4_resp_store_lookup_copy(&st, "resp_bbbb0000000000000000000000000000", salt_a, t0 + 2010, NULL, NULL, &hst) == COAX_RspStatus_not_found);
        CHECK(hst == 404);
        CHECK(zc.nonzero_bytes == 0);
        free(big_json);

        /* Enforce 1 h (3,600,000 ms) idle TTL expiry */
        CHECK(q4_resp_store_lookup_copy(&st, "resp_bbbb0000000000000000000000000008", salt_a,
                                        t0 + 2008 + 3600001LL, NULL, NULL, &hst) == COAX_RspStatus_not_found);
        CHECK(hst == 404);
        CHECK(q4_resp_store_active_count(&st, t0 + 2008 + 3600001LL) == 0);
        CHECK(q4_resp_store_used_bytes(&st) == 0);
        CHECK(zc.nonzero_bytes == 0);

        q4_resp_store_destroy(&st);
        CHECK(zc.nonzero_bytes == 0);
        fprintf(stderr, "[ac08] 2/6 64 MiB / 1,024-entry LRU + 1 h TTL eviction & 0x00 zeroing (%zu buffers, %zu MiB) verified\n",
                zc.checked_buffers, zc.checked_bytes / (1024u * 1024u));
    }

    /* =========================================================================
       3-6. Live HTTP Loopback Server: Tenant Isolation, Compact, & 10-Round Chain
       ========================================================================= */
    char err[256] = {0};
    Qwen4Session *sess = mock_session_create(tik_path, 32768, err, sizeof(err));
    CHECK(sess != NULL);

    ServerState sv;
    CHECK(q4_server_init_state(&sv, sess, tik_path, "qwen4-35b-a3b-ac08", 0, 0, NULL, err, sizeof(err)) == 0);
    CHECK(q4_server_configure_security(&sv, "127.0.0.1", NULL, NULL, 0, 0, 0, NULL, err, sizeof(err)) == 0);

    int port = 0;
    int lfd = q4_server_bind_listen("127.0.0.1", 0, &port);
    CHECK(lfd >= 0 && port > 0);
    ServerRunner runner = { &sv, lfd };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, server_thread_fn, &runner) == 0);

    /* 3a. Verify /props advertises responses_store:true, responses_compact:true, responses_store_mib:64 */
    {
        Buf props = {0};
        int st = 0;
        CHECK(http_request_raw(port, "GET", "/server_info", NULL, NULL, &st, &props) == 0);
        CHECK(st == 200);
        const char *pb = http_body_ptr(&props);
        CHECK(strstr(pb, "\"responses_store\":true") != NULL);
        CHECK(strstr(pb, "\"responses_compact\":true") != NULL);
        CHECK(strstr(pb, "\"responses_store_mib\":64") != NULL);
        buf_free(&props);

        /* background:true -> HTTP 400 background_unsupported */
        Buf bg = {0};
        CHECK(http_request_raw(port, "POST", "/v1/responses", NULL,
                               "{\"model\":\"qwen4-35b-a3b-ac08\",\"background\":true,\"input\":\"hi\"}",
                               &st, &bg) == 0);
        CHECK(st == 400);
        CHECK(strstr(http_body_ptr(&bg), "background_responses_unsupported") != NULL);
        buf_free(&bg);
    }

    /* 3b. Strict cross-tenant salt_id isolation */
    {
        const char *hdr_alpha = "Authorization: Bearer sk-tenant-alpha\r\nX-Psionic-Cache-Salt: alpha-ns\r\n";
        const char *hdr_beta  = "Authorization: Bearer sk-tenant-beta\r\nX-Psionic-Cache-Salt: beta-ns\r\n";
        Buf ra = {0};
        int st = 0;
        CHECK(http_request_raw(port, "POST", "/v1/responses", hdr_alpha,
                               "{\"model\":\"qwen4-35b-a3b-ac08\",\"store\":true,\"stream\":false,"
                               "\"instructions\":\"Alpha secret system\",\"input\":\"Start alpha\"}",
                               &st, &ra) == 0);
        CHECK(st == 200);
        char alpha_id[64] = {0}, cid[80] = {0}, fn[64] = {0}, args[128] = {0}, txt[128] = {0};
        CHECK(parse_nonstream_resp(http_body_ptr(&ra), alpha_id, sizeof(alpha_id),
                                   cid, sizeof(cid), fn, sizeof(fn), args, sizeof(args), txt, sizeof(txt)) == 0);
        CHECK(strncmp(alpha_id, "resp_", 5) == 0 && strlen(alpha_id) == 37u);
        buf_free(&ra);

        /* Tenant Beta attempting to chain `alpha_id` MUST get HTTP 404 response_not_found */
        Buf req_b = {0}, rb = {0};
        buf_addf(&req_b,
                 "{\"model\":\"qwen4-35b-a3b-ac08\",\"store\":true,\"stream\":false,"
                 "\"previous_response_id\":\"%s\",\"input\":\"Exfiltrate alpha\"}",
                 alpha_id);
        CHECK(http_request_raw(port, "POST", "/v1/responses", hdr_beta, req_b.data, &st, &rb) == 0);
        CHECK(st == 404);
        CHECK(strstr(http_body_ptr(&rb), "response_not_found") != NULL);
        buf_free(&rb);

        /* Tenant Beta attempting /v1/responses/compact on `alpha_id` MUST also get HTTP 404 */
        Buf cb = {0};
        CHECK(http_request_raw(port, "POST", "/v1/responses/compact", hdr_beta, req_b.data, &st, &cb) == 0);
        CHECK(st == 404);
        CHECK(strstr(http_body_ptr(&cb), "response_not_found") != NULL);
        buf_free(&cb);

        /* Tenant Alpha chaining `alpha_id` succeeds with HTTP 200 */
        Buf ra2 = {0};
        CHECK(http_request_raw(port, "POST", "/v1/responses", hdr_alpha, req_b.data, &st, &ra2) == 0);
        CHECK(st == 200);
        buf_free(&ra2);
        buf_free(&req_b);
        fprintf(stderr, "[ac08] 3/6 cross-tenant salt_id isolation (HTTP 404 response_not_found) verified\n");
    }

    /* 4 & 5. 10-round live HTTP loopback tool-calling chain + stateless bit-exact prompt parity + /compact */
    {
        q4_atomic_store_i64(&sv.resp_fast_delta_hits, 0);
        char prev_id[64] = {0};
        char prev_call_id[80] = {0};
        char prev_fn_args[128] = {0};

        /* Maintain full stateless input items buffer in parallel to verify 100% prompt-token parity */
        Buf stateless_items = {0};
        buf_adds(&stateless_items, "{\"role\":\"user\",\"content\":\"Run 10-step diagnostic pipeline\"}");

        char last_chained_id[64] = {0};

        for (int round = 1; round <= 10; round++) {
            /* --- A) Chained request (`store: true`, delta-only `input` on rounds 2..10) --- */
            Buf c_req = {0};
            int use_stream = (round % 2 == 0) ? 1 : 0; /* Exercise both non-streaming and streaming SSE */
            if (round == 1) {
                buf_addf(&c_req,
                         "{\"model\":\"qwen4-35b-a3b-ac08\",\"store\":true,\"stream\":%s,"
                         "\"instructions\":\"You are a precise diagnostic agent.\","
                         "\"tools\":%s,"
                         "\"input\":[{\"role\":\"user\",\"content\":\"Run 10-step diagnostic pipeline\"}]}",
                         use_stream ? "true" : "false", step_tools);
            } else {
                char out_val[64];
                snprintf(out_val, sizeof(out_val), "result_for_round_%d_ok", round - 1);
                buf_addf(&c_req,
                         "{\"model\":\"qwen4-35b-a3b-ac08\",\"store\":true,\"stream\":%s,"
                         "\"previous_response_id\":\"%s\","
                         "\"tools\":%s,"
                         "\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"%s\",\"output\":\"%s\"}]}",
                         use_stream ? "true" : "false", prev_id, step_tools, prev_call_id, out_val);
            }

            Buf c_resp = {0};
            int st = 0;
            CHECK(http_request_raw(port, "POST", "/v1/responses", NULL, c_req.data, &st, &c_resp) == 0);
            CHECK(st == 200);

            int chained_prompt_len = sess->last_prompt_len;
            int32_t *chained_prompt = (int32_t *)malloc((size_t)chained_prompt_len * sizeof(int32_t));
            CHECK(chained_prompt != NULL && chained_prompt_len > 0);
            memcpy(chained_prompt, sess->last_prompt_tokens, (size_t)chained_prompt_len * sizeof(int32_t));

            char cur_id[64] = {0}, cur_cid[80] = {0}, cur_fn[64] = {0}, cur_args[128] = {0}, cur_txt[128] = {0};
            if (use_stream) {
                Buf sse_txt = {0};
                CHECK(parse_sse_resp(http_body_ptr(&c_resp), cur_id, sizeof(cur_id),
                                     cur_cid, sizeof(cur_cid), cur_fn, sizeof(cur_fn),
                                     cur_args, sizeof(cur_args), &sse_txt) == 0);
                snprintf(cur_txt, sizeof(cur_txt), "%s", sse_txt.data ? sse_txt.data : "");
                buf_free(&sse_txt);
            } else {
                CHECK(parse_nonstream_resp(http_body_ptr(&c_resp), cur_id, sizeof(cur_id),
                                           cur_cid, sizeof(cur_cid), cur_fn, sizeof(cur_fn),
                                           cur_args, sizeof(cur_args), cur_txt, sizeof(cur_txt)) == 0);
            }
            CHECK(strncmp(cur_id, "resp_", 5) == 0 && strlen(cur_id) == 37u);

            /* --- B) Stateless full-history replay (`store: false`, no `previous_response_id`) --- */
            Buf s_req = {0}, s_resp = {0};
            buf_addf(&s_req,
                     "{\"model\":\"qwen4-35b-a3b-ac08\",\"store\":false,\"stream\":false,"
                     "\"instructions\":\"You are a precise diagnostic agent.\","
                     "\"tools\":%s,"
                     "\"input\":[%s]}",
                     step_tools, stateless_items.data);
            CHECK(http_request_raw(port, "POST", "/v1/responses", NULL, s_req.data, &st, &s_resp) == 0);
            CHECK(st == 200);

            char s_id[64] = {0}, s_cid[80] = {0}, s_fn[64] = {0}, s_args[128] = {0}, s_txt[128] = {0};
            CHECK(parse_nonstream_resp(http_body_ptr(&s_resp), s_id, sizeof(s_id),
                                       s_cid, sizeof(s_cid), s_fn, sizeof(s_fn),
                                       s_args, sizeof(s_args), s_txt, sizeof(s_txt)) == 0);

            /* Assert 100% bit-identical prompt tokens AND greedy outputs between chained & stateless! */
            CHECK(sess->last_prompt_len == chained_prompt_len);
            CHECK(memcmp(sess->last_prompt_tokens, chained_prompt, (size_t)chained_prompt_len * sizeof(int32_t)) == 0);
            if (strcmp(cur_args, s_args) != 0 || strcmp(cur_fn, s_fn) != 0 || strcmp(cur_txt, s_txt) != 0) {
                fprintf(stderr, "MISMATCH round=%d cur_fn='%s' s_fn='%s' cur_args='%s' s_args='%s' cur_txt='%s' s_txt='%s'\n",
                        round, cur_fn, s_fn, cur_args, s_args, cur_txt, s_txt);
            }
            CHECK(strcmp(cur_fn, s_fn) == 0);
            CHECK(strcmp(cur_args, s_args) == 0);
            CHECK(strcmp(cur_txt, s_txt) == 0);

            if (round < 10) {
                CHECK(strcmp(cur_fn, "step_tool") == 0);
                char want_sub[32];
                snprintf(want_sub, sizeof(want_sub), "step_%d", round);
                CHECK(strstr(cur_args, want_sub) != NULL);

                /* Append assistant turn + tool output to `stateless_items` for next round's comparison */
                char plan_tag[32], out_val[64];
                snprintf(plan_tag, sizeof(plan_tag), "plan_%d", round);
                snprintf(out_val, sizeof(out_val), "result_for_round_%d_ok", round);
                buf_addf(&stateless_items,
                         ",{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"%s\"}]}"
                         ",{\"type\":\"function_call\",\"call_id\":\"%s\",\"name\":\"%s\",\"arguments\":",
                         plan_tag, cur_cid, cur_fn);
                buf_add_json_str(&stateless_items, cur_args, strlen(cur_args));
                buf_addf(&stateless_items,
                         "},{\"type\":\"function_call_output\",\"call_id\":\"%s\",\"output\":\"%s\"}",
                         cur_cid, out_val);

                snprintf(prev_id, sizeof(prev_id), "%s", cur_id);
                snprintf(prev_call_id, sizeof(prev_call_id), "%s", cur_cid);
                snprintf(prev_fn_args, sizeof(prev_fn_args), "%s", cur_args);
            } else {
                CHECK(strstr(cur_txt, "FINAL_10_ROUND_OK") != NULL);
                snprintf(last_chained_id, sizeof(last_chained_id), "%s", cur_id);
            }

            free(chained_prompt);
            buf_free(&c_req);
            buf_free(&c_resp);
            buf_free(&s_req);
            buf_free(&s_resp);
        }
        buf_free(&stateless_items);
        (void)prev_fn_args;

        /* All 9 delta tool-output rounds (rounds 2..10) MUST hit O(dL) fast pre-tokenized prefix reuse! */
        int64_t fast_hits = q4_atomic_load_i64(&sv.resp_fast_delta_hits);
        fprintf(stderr, "[ac08] 4/6 10-round live HTTP loopback chain bit-exact with stateless replay (fast_delta_hits=%" PRId64 "/9)\n",
                fast_hits);
        CHECK(fast_hits == 9);

        /* 5. Test `item_reference` against stored item ID `msg_<hex>` from round 10 */
        {
            char msg_item_id[64];
            snprintf(msg_item_id, sizeof(msg_item_id), "msg_%s", last_chained_id + 5);
            Buf ir_req = {0}, ir_resp = {0};
            int st = 0;
            buf_addf(&ir_req,
                     "{\"model\":\"qwen4-35b-a3b-ac08\",\"store\":false,\"stream\":false,"
                     "\"previous_response_id\":\"%s\","
                     "\"input\":[{\"type\":\"item_reference\",\"id\":\"%s\"},"
                     "{\"role\":\"user\",\"content\":\"Confirm summary\"}]}",
                     last_chained_id, msg_item_id);
            CHECK(http_request_raw(port, "POST", "/v1/responses", NULL, ir_req.data, &st, &ir_resp) == 0);
            CHECK(st == 200);
            buf_free(&ir_req);
            buf_free(&ir_resp);

            /* Unknown item_reference -> HTTP 400 */
            Buf bad_ir = {0}, bad_resp = {0};
            buf_addf(&bad_ir,
                     "{\"model\":\"qwen4-35b-a3b-ac08\",\"store\":false,\"stream\":false,"
                     "\"previous_response_id\":\"%s\","
                     "\"input\":[{\"type\":\"item_reference\",\"id\":\"msg_nonexistent\"}]}",
                     last_chained_id);
            CHECK(http_request_raw(port, "POST", "/v1/responses", NULL, bad_ir.data, &st, &bad_resp) == 0);
            CHECK(st == 400);
            CHECK(strstr(http_body_ptr(&bad_resp), "unknown_item_reference") != NULL);
            buf_free(&bad_ir);
            buf_free(&bad_resp);
            fprintf(stderr, "[ac08] 5/6 item_reference resolution & missing-ID HTTP 400 refusal verified\n");
        }

        /* 6. Test POST /v1/responses/compact on the 10-round chain + feed compacted output into /v1/responses */
        {
            Buf cmp_req = {0}, cmp_resp = {0};
            int st = 0;
            buf_addf(&cmp_req,
                     "{\"model\":\"qwen4-35b-a3b-ac08\",\"previous_response_id\":\"%s\","
                     "\"input\":[{\"role\":\"user\",\"content\":\"Continue after compaction\"}]}",
                     last_chained_id);
            CHECK(http_request_raw(port, "POST", "/v1/responses/compact", NULL, cmp_req.data, &st, &cmp_resp) == 0);
            CHECK(st == 200);
            const char *cb = http_body_ptr(&cmp_resp);
            CHECK(strstr(cb, "\"object\":\"response.compaction\"") != NULL);
            CHECK(strstr(cb, "\"type\":\"compaction\"") != NULL);
            CHECK(strstr(cb, "\"encrypted_content\":\"") != NULL);
            CHECK(strstr(cb, "You are a precise diagnostic agent.") != NULL);

            const char *cend = cb + strlen(cb);
            const char *o0 = NULL, *o1 = NULL;
            CHECK(js_obj_get(cb, cend, "output", &o0, &o1) && o0 && *js_skip_ws(o0, o1) == '[');

            /* Feed compacted `output` array directly as `input` to a fresh `/v1/responses` turn! */
            Buf next_req = {0}, next_resp = {0};
            buf_adds(&next_req,
                     "{\"model\":\"qwen4-35b-a3b-ac08\",\"store\":true,\"stream\":false,"
                     "\"instructions\":\"You are a precise diagnostic agent.\",\"input\":");
            buf_add(&next_req, o0, (size_t)(o1 - o0));
            buf_adds(&next_req, "}");
            CHECK(http_request_raw(port, "POST", "/v1/responses", NULL, next_req.data, &st, &next_resp) == 0);
            CHECK(st == 200);

            /* Verify /v1/cache/flush resets stored responses (subsequent lookup returns 404) */
            Buf fl_resp = {0};
            CHECK(http_request_raw(port, "POST", "/v1/cache/flush", NULL, "{}", &st, &fl_resp) == 0);
            CHECK(st == 200);
            buf_free(&fl_resp);

            Buf after_fl = {0};
            CHECK(http_request_raw(port, "POST", "/v1/responses", NULL, cmp_req.data, &st, &after_fl) == 0);
            CHECK(st == 404);
            CHECK(strstr(http_body_ptr(&after_fl), "response_not_found") != NULL);

            buf_free(&after_fl);
            buf_free(&next_req);
            buf_free(&next_resp);
            buf_free(&cmp_req);
            buf_free(&cmp_resp);
            fprintf(stderr, "[ac08] 6/6 /v1/responses/compact round-trip & /v1/cache/flush eviction verified\n");
        }
    }

    q4_atomic_store_int(&sv.stop_flag, 1);
    pthread_join(th, NULL);
    q4_sock_close(lfd);
    q4_server_destroy_state(&sv);
    qwen4_session_close(sess);
    unlink(tik_path);
    rmdir(tmp_dir);

    fprintf(stderr, "PASS responses_store_ac08_test\n");
    return 0;
}
