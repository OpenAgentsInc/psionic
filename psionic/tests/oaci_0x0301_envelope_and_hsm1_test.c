/* Firm reason: 5 (strict C11 -Wall -Wextra -Werror ASan/UBSan loopback E2E test for
   OO-02 OACI 0x0301 Layout A oa3e_envelope_b64 + SSE + SHRINCS receipts & binding,
   OO-07 IR7 top-128 quantized logit commitment pqp_top128_cpu_commit, and
   OO-11 Mode S2 /v1/internal/hsm1/forward multi-stage HTTP GPU split execution). */
#define QWEN4_SERVE_NO_MAIN 1
#define QWEN4_CUSTOM_CACHE_HOOKS 1
#define QWEN4_CUSTOM_TIER_HOOKS 1
#define QWEN4_CUSTOM_STAGE_HOOKS 1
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

#define MOCK_HC_DIM 64

struct Qwen4Session {
    Qwen4GGUF         gguf;
    Qwen4Tokenizer    tok;
    Qwen4EngineBudget budget;
    int               max_ctx;
    int               n_layers;
    int               layer_start;
    int               layer_end;
    int               pos;
    int               logits_valid_at;
    float             state_acc[MOCK_HC_DIM];
    float            *logits;
    int               zero_epilogue_calls;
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

const char *qwen4_backend_name(const Qwen4Session *s) { (void)s; return "psionic-mock-s2"; }
int qwen4_probe_hw(Qwen4HwProbe *out) { memset(out, 0, sizeof(*out)); out->ok = 1; return 0; }

int qwen4_session_open(const Qwen4SessionOpts *opts, Qwen4Session **out, char *err, size_t err_bytes) {
    Qwen4Session *s = (Qwen4Session *)calloc(1, sizeof(*s));
    if (!s) return -1;
    if (qwen4_tokenizer_load_tiktoken(&s->tok, opts->gguf_path, err, err_bytes) != QWEN4_OK) {
        free(s);
        return -1;
    }
    s->max_ctx = (opts->max_ctx > 0) ? opts->max_ctx : 4096;
    s->n_layers = 40;
    s->layer_start = opts->layer_start;
    s->layer_end = (opts->layer_end > 0) ? opts->layer_end : 40;
    s->gguf.hp.n_embd = 2048;
    s->gguf.hp.n_vocab = QWEN4_VOCAB_SIZE;
    s->gguf.hp.context_length = s->max_ctx;
    s->logits_valid_at = -1;
    s->logits = (float *)calloc(QWEN4_VOCAB_SIZE, sizeof(float));
    *out = s;
    return 0;
}

void qwen4_session_close(Qwen4Session *s) {
    if (!s) return;
    free(s->logits);
    qwen4_tokenizer_free(&s->tok);
    free(s);
}

void qwen4_session_reset(Qwen4Session *s) {
    if (!s) return;
    s->pos = 0;
    s->logits_valid_at = -1;
    memset(s->state_acc, 0, sizeof(s->state_acc));
}

int qwen4_session_hc_dim(const Qwen4Session *s) { (void)s; return MOCK_HC_DIM; }
int qwen4_session_n_layers(const Qwen4Session *s) { return s ? s->n_layers : 40; }
const Qwen4GGUF *qwen4_session_gguf(const Qwen4Session *s) { return &s->gguf; }
const Qwen4Tokenizer *qwen4_session_tokenizer(const Qwen4Session *s) { return &s->tok; }
const Qwen4EngineBudget *qwen4_session_budget(const Qwen4Session *s) { return &s->budget; }
const Qwen4VisionEncoder *qwen4_session_vision(const Qwen4Session *s) { (void)s; return NULL; }
int qwen4_session_mtp_ready(const Qwen4Session *s) { (void)s; return 0; }
int qwen4_session_dflash_ready(const Qwen4Session *s) { (void)s; return 0; }
int qwen4_session_vision_ready(const Qwen4Session *s) { (void)s; return 0; }
int qwen4_session_max_ctx(const Qwen4Session *s) { return s->max_ctx; }
int qwen4_session_pos(const Qwen4Session *s) { return s->pos; }
int qwen4_session_vocab_size(const Qwen4Session *s) { (void)s; return QWEN4_VOCAB_SIZE; }
int64_t qwen4_allocated_bytes(const Qwen4Session *s) { (void)s; return 64LL * 1024LL * 1024LL; }
const char *qwen4_session_error(const Qwen4Session *s) { (void)s; return ""; }
void qwen4_set_prefill_progress_cb(Qwen4Session *s, Qwen4PrefillProgressFn fn, void *ud) { (void)s; (void)fn; (void)ud; }
int qwen4_session_load_lora(Qwen4Session *s, const char *p, const char *id, float sc, char *e, size_t eb) {
    (void)s; (void)p; (void)id; (void)sc; (void)e; (void)eb; return -1;
}
void qwen4_session_unload_lora(Qwen4Session *s) { (void)s; }
const char *qwen4_session_active_lora_path(const Qwen4Session *s) { (void)s; return NULL; }
const char *qwen4_session_active_lora_id(const Qwen4Session *s) { (void)s; return NULL; }
float qwen4_session_active_lora_scale(const Qwen4Session *s) { (void)s; return 0.0f; }
int qwen4_prefix_slot_count(const Qwen4Session *s) { (void)s; return 0; }
void qwen4_prefix_preserve_resident(Qwen4Session *s) { (void)s; }
void qwen4_prefix_save(Qwen4Session *s, const int32_t *t, int n) { (void)s; (void)t; (void)n; }
int qwen4_prefix_restore(Qwen4Session *s, const int32_t *t, int n) { (void)t; (void)n; qwen4_session_reset(s); return 0; }
void qwen4_session_set_cache_policy(Qwen4Session *s, uint64_t salt, int64_t now, int64_t ttl, int zdr) {
    (void)s; (void)salt; (void)now; (void)ttl; (void)zdr;
}
int qwen4_prefix_sweep_expired(Qwen4Session *s, int64_t now) { (void)s; (void)now; return 0; }
int qwen4_prefix_save_file(Qwen4Session *s, const int32_t *t, int n, const char *p) { (void)s; (void)t; (void)n; (void)p; return -1; }
int qwen4_prefix_load_bytes(Qwen4Session *s, const uint8_t *d, size_t l, int32_t **ot, int *on) {
    (void)s; (void)d; (void)l; (void)ot; (void)on; return -1;
}
int qwen4_prefix_load_mmap(Qwen4Session *s, const char *p, int32_t **ot, int *on) {
    (void)s; (void)p; (void)ot; (void)on; return -1;
}
void qwen4_session_set_ws_drafter(Qwen4Session *s, const Qwen4WorkspaceDrafter *d) { (void)s; (void)d; }
void qwen4_session_set_request_tier(Qwen4Session *s, int rt, int rsv) { (void)s; (void)rt; (void)rsv; }

void ps_zero_slot_kv_and_act(Qwen4Session *s) {
    if (!s) return;
    psionic_secure_zero(s->state_acc, sizeof(s->state_acc));
    psionic_secure_zero(s->logits, (size_t)QWEN4_VOCAB_SIZE * sizeof(float));
    s->pos = 0;
    s->logits_valid_at = -1;
    s->zero_epilogue_calls++;
}

/* Exact associative layer-slice recurrent transition so [0..20) + [20..40) == [0..40) to 0 ULP! */
int qwen4_forward_stage(Qwen4Session *s, const int32_t *tokens, const float *in_res_hc,
                        int seq_pos, int n_tokens, int compute_last_logits, float *out_res_hc) {
    if (!s || n_tokens <= 0 || seq_pos != s->pos) return -1;
    if (s->layer_start == 0) {
        if (!tokens) return -1;
    } else {
        if (!in_res_hc) return -1;
    }

    float cur[MOCK_HC_DIM];
    for (int r = 0; r < n_tokens; r++) {
        int abs_pos = seq_pos + r;
        if (s->layer_start == 0) {
            int32_t tid = tokens[r];
            for (int d = 0; d < MOCK_HC_DIM; d++) {
                cur[d] = (float)(((tid * 17 + abs_pos * 13 + d * 7) % 31) - 15) * 0.125f;
            }
        } else {
            memcpy(cur, in_res_hc + (size_t)r * MOCK_HC_DIM, sizeof(cur));
        }

        for (int il = s->layer_start; il < s->layer_end; il++) {
            float scale = 1.0f + (float)((il % 5) + 1) * 0.03125f;
            float bias = (float)((il % 7) - 3) * 0.0625f;
            for (int d = 0; d < MOCK_HC_DIM; d++) {
                cur[d] = cur[d] * scale + bias;
            }
        }

        if (out_res_hc) {
            memcpy(out_res_hc + (size_t)r * MOCK_HC_DIM, cur, sizeof(cur));
        }
    }

    memcpy(s->state_acc, cur, sizeof(cur));
    s->pos = seq_pos + n_tokens;

    if (s->layer_end == s->n_layers && compute_last_logits) {
        for (int v = 0; v < QWEN4_VOCAB_SIZE; v++) {
            s->logits[v] = -12.0f + (float)(v % 11) * 0.01f;
        }
        float sum = 0.0f;
        for (int d = 0; d < MOCK_HC_DIM; d++) sum += cur[d];
        int pick_idx = (int)(((uint32_t)(int32_t)(sum * 8.0f) + (uint32_t)s->pos) % 5u);
        const char *word = "SPLIT";
        int32_t win_tok = (int32_t)(unsigned char)word[pick_idx];
        if (s->pos >= 9000) win_tok = QWEN4_TOK_IM_END;
        s->logits[win_tok] = 9.5f;
        s->logits_valid_at = s->pos;
    }
    return 0;
}

int qwen4_set_external_logits(Qwen4Session *s, const float *logits, int n_vocab) {
    if (!s || !logits || n_vocab != QWEN4_VOCAB_SIZE) return -1;
    memcpy(s->logits, logits, (size_t)QWEN4_VOCAB_SIZE * sizeof(float));
    s->logits_valid_at = s->pos;
    return 0;
}

int qwen4_prefill(Qwen4Session *s, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    return qwen4_forward_stage(s, tokens, NULL, s->pos, n_tokens, compute_last_logits, NULL);
}

int qwen4_step(Qwen4Session *s, int32_t token_id, int compute_logits) {
    return qwen4_forward_stage(s, &token_id, NULL, s->pos, 1, compute_logits, NULL);
}

int qwen4_prefill_multimodal(Qwen4Session *s, const int32_t *t, const uint8_t *m, const float *e,
                             const Qwen4MropePos *mr, int n, int cl) {
    (void)m; (void)e; (void)mr;
    return qwen4_prefill(s, t, n, cl);
}

int qwen4_step_mtp(Qwen4Session *s, int32_t cur, int dk, const Qwen4SampleParams *sp,
                   uint64_t *rng, int32_t *acc, int32_t *bonus) {
    (void)s; (void)cur; (void)dk; (void)sp; (void)rng; (void)acc; (void)bonus;
    return -1;
}

const float *qwen4_logits(const Qwen4Session *s) {
    return (s && s->logits_valid_at == s->pos) ? s->logits : NULL;
}

int32_t qwen4_sample(const Qwen4Session *s, const Qwen4SampleParams *params, uint64_t *rng_state) {
    (void)params; (void)rng_state;
    const float *lg = qwen4_logits(s);
    if (!lg) return -1;
    int best = 0;
    for (int i = 1; i < QWEN4_VOCAB_SIZE; i++) {
        if (lg[i] > lg[best]) best = i;
    }
    return (int32_t)best;
}

typedef struct {
    ServerState *sv;
    int          lfd;
} LoopArg;

static void *loop_srv_fn(void *arg) {
    LoopArg *a = (LoopArg *)arg;
    q4_server_run_loop(a->sv, a->lfd);
    return NULL;
}

static int http_call(int port, const char *method, const char *path,
                     const char *extra_hdr, const void *body, size_t body_len,
                     int *out_status, Buf *out_hdrs, Buf *out_body) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    Buf req = {0};
    buf_addf(&req, "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n", method, path, port);
    if (extra_hdr && extra_hdr[0]) buf_adds(&req, extra_hdr);
    if (body && body_len > 0) {
        buf_addf(&req, "Content-Length: %zu\r\nConnection: close\r\n\r\n", body_len);
        buf_add(&req, (const char *)body, body_len);
    } else {
        buf_adds(&req, "Content-Length: 0\r\nConnection: close\r\n\r\n");
    }
    if (write_all(fd, req.data, req.len) != 0) {
        buf_free(&req);
        close(fd);
        return -1;
    }
    buf_free(&req);

    Buf raw = {0};
    char tmp[8192];
    ssize_t n = 0;
    while ((n = recv(fd, tmp, sizeof(tmp), 0)) > 0) {
        buf_add(&raw, tmp, (size_t)n);
    }
    close(fd);
    if (!raw.data) { buf_free(&raw); return -1; }
    const char *sep = strstr(raw.data, "\r\n\r\n");
    if (!sep) { buf_free(&raw); return -1; }
    int st = 0;
    if (sscanf(raw.data, "HTTP/1.1 %d", &st) != 1) { buf_free(&raw); return -1; }
    *out_status = st;
    if (out_hdrs) {
        out_hdrs->len = 0;
        buf_add(out_hdrs, raw.data, (size_t)(sep - raw.data) + 4u);
    }
    out_body->len = 0;
    size_t blen = raw.len - ((size_t)(sep - raw.data) + 4u);
    buf_add(out_body, sep + 4, blen);
    buf_free(&raw);
    return 0;
}

/* Seals a Layout A `oa3e_envelope` for Suite 0x0301 (X25519 + ML-KEM-1024 + HQC-256 + HW_PSK) across 4096B chunks */
static int seal_layout_a_0301(const uint8_t rx_pub8837[8837], const uint8_t hw_pk65[65],
                              const uint8_t *aad_bytes, size_t aad_len,
                              const uint8_t *plain, size_t plain_len,
                              Buf *out_env_b64, coax_t_OaciSessionKeys *out_keys) {
    uint8_t obj16[16], rand136[136], hw_eph_sk[32];
    for (int i = 0; i < 16; i++) obj16[i] = (uint8_t)(0x40 + i);
    for (int i = 0; i < 136; i++) rand136[i] = (uint8_t)(i * 23 + 0x58);
    memset(hw_eph_sk, 0, sizeof(hw_eph_sk));
    hw_eph_sk[0] = 0x51; hw_eph_sk[31] = 0x62;

    /* Use oaci_seal_request_ortho_xmh on empty plain to derive deterministic capsule + session keys */
    uint8_t dummy_box[16256];
    uint8_t dummy_plain = 0;
    coax_rv_u8 c_pub = { rx_pub8837, 8837 };
    coax_rv_u8 c_hw  = { hw_pk65, hw_pk65 ? 65 : 0 };
    coax_rv_u8 c_oob = { NULL, 0 };
    coax_rv_u8 c_obj = { obj16, 16 };
    coax_rv_u8 c_aad = { aad_bytes, (int64_t)aad_len };
    coax_rv_u8 c_pl0 = { &dummy_plain, 0 };
    coax_rv_u8 c_rnd = { rand136, 136 };
    coax_rv_u8 c_esk = { hw_pk65 ? hw_eph_sk : NULL, hw_pk65 ? 32 : 0 };
    coax_v_u8  c_bx  = { dummy_box, (int64_t)sizeof(dummy_box) };
    coax_v_t_OaciSessionKeys c_ks = { out_keys, 1 };
    if (oaci_seal_request_ortho_xmh(c_pub, c_hw, c_oob, 1, c_obj, 0, c_aad, c_pl0, c_rnd, c_esk, c_bx, c_ks) < 0) {
        return -1;
    }

    /* Compute 8-byte SHA3-256 kid of rx_pub8837 */
    coax_t_Sha3Sponge sp;
    memset(&sp, 0, sizeof(sp));
    coax_v_t_Sha3Sponge c_sp = { &sp, 1 };
    coax_v_u8 c_pub_mut = { (uint8_t *)(uintptr_t)rx_pub8837, 8837 };
    uint8_t kid32[32];
    coax_v_u8 c_k32 = { kid32, 32 };
    if (!sha3_256_init(c_sp) || !sha3_absorb(c_sp, c_pub_mut) || !sha3_final(c_sp, c_k32)) return -1;

    size_t tail_len = hw_pk65 ? 65u : 48u;
    size_t entry_end = 53u + 16021u + tail_len;
    size_t n_chunks = (plain_len == 0) ? 1u : ((plain_len + 4095u) / 4096u);
    size_t env_len = entry_end + 32u + plain_len + n_chunks * 16u;
    uint8_t *env = (uint8_t *)calloc(env_len, 1u);
    if (!env) return -1;

    memcpy(env, dummy_box, 39u);
    memcpy(env + 39u, kid32, 8u);
    memcpy(env + 47u, dummy_box + 39u, 6u + 16021u + (hw_pk65 ? 65u : 0u));

    /* header_hash32 = BLAKE3("oa.e2ee.v3.hdr" || hdr39 || recipient_entry) */
    uint8_t *hdr_in = (uint8_t *)malloc(14u + entry_end);
    memcpy(hdr_in, "oa.e2ee.v3.hdr", 14u);
    memcpy(hdr_in + 14u, env, entry_end);
    uint8_t hh32[32], ah32[32];
    coax_v_u8 c_hi = { hdr_in, (int64_t)(14u + entry_end) };
    coax_v_u8 c_hh = { hh32, 32 };
    (void)blake3_hash(c_hi, c_hh);
    free(hdr_in);

    uint8_t cmt_in[49];
    memcpy(cmt_in, "oa.e2ee.v3.commit", 17u);
    memcpy(cmt_in + 17u, hh32, 32u);
    coax_v_u8 c_kc = { out_keys->k_commit.e, 32 };
    coax_v_u8 c_ci = { cmt_in, 49 };
    coax_v_u8 c_co = { env + entry_end, 32 };
    (void)blake3_keyed_hash(c_kc, c_ci, c_co);

    coax_v_u8 c_am = { (uint8_t *)(uintptr_t)aad_bytes, (int64_t)aad_len };
    coax_v_u8 c_ah = { ah32, 32 };
    (void)blake3_hash(c_am, c_ah);

    size_t ct_off = entry_end + 32u;
    for (size_t k = 0; k < n_chunks; k++) {
        size_t ps = k * 4096u;
        size_t pe = (ps + 4096u < plain_len) ? (ps + 4096u) : plain_len;
        uint8_t isf = (k + 1u == n_chunks) ? 1u : 0u;
        uint8_t cki[57];
        memcpy(cki, "oa.e2ee.v3.chunk", 16u);
        memcpy(cki + 16u, hh32, 32u);
        for (int b = 0; b < 8; b++) cki[48 + b] = (uint8_t)((uint64_t)k >> (56 - b * 8));
        cki[56] = isf;
        uint8_t ck32[32];
        coax_v_u8 c_krq = { out_keys->k_req.e, 32 };
        coax_v_u8 c_cki = { cki, 57 };
        coax_v_u8 c_ck  = { ck32, 32 };
        (void)blake3_keyed_hash(c_krq, c_cki, c_ck);

        uint8_t caad[73], nonce24[24];
        memset(nonce24, 0, sizeof(nonce24));
        memcpy(caad, hh32, 32u);
        for (int b = 0; b < 8; b++) {
            uint8_t bv = (uint8_t)((uint64_t)k >> (56 - b * 8));
            caad[32 + b] = bv;
            nonce24[16 + b] = bv;
        }
        caad[40] = isf;
        memcpy(caad + 41u, ah32, 32u);

        coax_v_u8 c_n24 = { nonce24, 24 };
        coax_v_u8 c_cad = { caad, 73 };
        coax_v_u8 c_pt  = { (uint8_t *)(uintptr_t)(plain + ps), (int64_t)(pe - ps) };
        coax_v_u8 c_ct  = { env + ct_off, (int64_t)((pe - ps) + 16u) };
        if (!xcp_seal(c_ck, c_n24, c_cad, c_pt, c_ct, 0)) {
            free(env);
            return -1;
        }
        ct_off += (pe - ps) + 16u;
    }

    size_t b64_cap = ((env_len + 2u) / 3u) * 4u + 16u;
    char *b64 = (char *)malloc(b64_cap);
    psionic_b64_encode_buf(env, env_len, b64, b64_cap);
    out_env_b64->len = 0;
    buf_adds(out_env_b64, b64);
    free(b64);
    free(env);
    return 0;
}

int main(void) {
    (void)on_sigint;
    /* 1. Unit check IR7 BF16 RNE + -1 ULP sum_p <= 1.0 nudging on adversarial uniform tie logits */
    {
        float tie_logits[256];
        for (int i = 0; i < 256; i++) tie_logits[i] = (i < 128) ? 5.0f : -50.0f;
        uint8_t rec[768];
        CHECK(q4_pack_ir7_top128_record(tie_logits, 256, rec) == 0);
        double sum_p = 0.0;
        for (int k = 0; k < 128; k++) {
            uint32_t id = (uint32_t)rec[4 * k] | ((uint32_t)rec[4 * k + 1] << 8) |
                          ((uint32_t)rec[4 * k + 2] << 16) | ((uint32_t)rec[4 * k + 3] << 24);
            CHECK(id == (uint32_t)k);
            uint16_t bf = (uint16_t)rec[512 + 2 * k] | ((uint16_t)rec[512 + 2 * k + 1] << 8);
            double lp = q4_bf16_to_f64_exact(bf);
            CHECK(lp <= 0.0 && lp >= -87.0);
            sum_p += exp(lp);
        }
        CHECK(sum_p <= 1.0);
    }

    char tok_path[256];
    snprintf(tok_path, sizeof(tok_path), "/tmp/psionic-oaci-0301-test-%d.tiktoken", (int)getpid());
    CHECK(build_synthetic_tiktoken_file(tok_path) == 0);

    /* 2. Spin up Single-Stage [0..40) reference server AND 2-Stage Mode S2 [0..20) + [20..40) split servers */
    Qwen4SessionOpts o_ref = {0}, o_s0 = {0}, o_s1 = {0};
    o_ref.gguf_path = tok_path; o_ref.max_ctx = 16384; o_ref.layer_start = 0;  o_ref.layer_end = 40;
    o_s0.gguf_path  = tok_path; o_s0.max_ctx  = 16384; o_s0.layer_start  = 0;  o_s0.layer_end  = 20;
    o_s1.gguf_path  = tok_path; o_s1.max_ctx  = 16384; o_s1.layer_start  = 20; o_s1.layer_end  = 40;

    Qwen4Session *s_ref = NULL, *s_0 = NULL, *s_1 = NULL;
    char err[256] = {0};
    CHECK(qwen4_session_open(&o_ref, &s_ref, err, sizeof(err)) == 0);
    CHECK(qwen4_session_open(&o_s0,  &s_0,   err, sizeof(err)) == 0);
    CHECK(qwen4_session_open(&o_s1,  &s_1,   err, sizeof(err)) == 0);

    ServerState sv_ref, sv_0, sv_1;
    CHECK(q4_server_init_state(&sv_ref, s_ref, tok_path, "qwen4-test", 0, 0, NULL, err, sizeof(err)) == 0);
    CHECK(q4_server_init_state(&sv_0,   s_0,   tok_path, "qwen4-test", 0, 0, NULL, err, sizeof(err)) == 0);
    CHECK(q4_server_init_state(&sv_1,   s_1,   tok_path, "qwen4-test", 0, 0, NULL, err, sizeof(err)) == 0);
    CHECK(q4_server_configure_security(&sv_ref, "127.0.0.1", NULL, NULL, 0, 0, 0, NULL, err, sizeof(err)) == 0);
    CHECK(q4_server_configure_security(&sv_0,   "127.0.0.1", NULL, NULL, 0, 0, 0, NULL, err, sizeof(err)) == 0);
    CHECK(q4_server_configure_security(&sv_1,   "127.0.0.1", NULL, NULL, 0, 0, 0, NULL, err, sizeof(err)) == 0);

    uint8_t mmr[32], rel_id[32];
    for (int i = 0; i < 32; i++) { mmr[i] = (uint8_t)(0x40 + i); rel_id[i] = (uint8_t)(0x80 + i); }
    char mmr_hex[65];
    psionic_hex_encode_bytes(mmr, 32u, mmr_hex);

    /* Enable OACI 0x0301 at Tier 2 (hardened-os, requires HW_PSK!) on Stage 0 */
    CHECK(q4_server_enable_oaci_ex(&sv_0, 2 /* hardened-os */, 0x0301u, mmr, NULL, rel_id, "{\"v\":\"openagents.att.v2\"}") == 0);

    int port_ref = 0, port_0 = 0, port_1 = 0;
    int lfd_ref = q4_server_bind_listen("127.0.0.1", 0, &port_ref);
    int lfd_1   = q4_server_bind_listen("127.0.0.1", 0, &port_1);
    int lfd_0   = q4_server_bind_listen("127.0.0.1", 0, &port_0);
    CHECK(lfd_ref >= 0 && lfd_1 >= 0 && lfd_0 >= 0);

    sv_1.layer_start = 20; sv_1.layer_end = 40; sv_1.stage_index = 1; sv_1.topology_gen = 7u;
    sv_0.layer_start = 0;  sv_0.layer_end = 20; sv_0.stage_index = 0; sv_0.topology_gen = 7u;
    snprintf(sv_0.next_stage_url, sizeof(sv_0.next_stage_url), "http://127.0.0.1:%d", port_1);

    LoopArg a_ref = { &sv_ref, lfd_ref }, a_0 = { &sv_0, lfd_0 }, a_1 = { &sv_1, lfd_1 };
    pthread_t th_ref, th_0, th_1;
    CHECK(pthread_create(&th_ref, NULL, loop_srv_fn, &a_ref) == 0);
    CHECK(pthread_create(&th_1,   NULL, loop_srv_fn, &a_1) == 0);
    CHECK(pthread_create(&th_0,   NULL, loop_srv_fn, &a_0) == 0);

    /* 3. Verify Mode S2 0-ULP bit-exact parity across >64-token prefill + decode AND HSM1 fencing */
    {
        char long_prompt[128];
        for (int i = 0; i < 70; i++) long_prompt[i] = (char)('A' + (i % 26));
        long_prompt[70] = '\0';
        char req_json[256];
        snprintf(req_json, sizeof(req_json),
                 "{\"model\":\"qwen4-test\",\"prompt\":\"%s\",\"max_tokens\":6,\"temperature\":0}", long_prompt);

        int st_ref = 0, st_s2 = 0;
        Buf b_ref = {0}, b_s2 = {0};
        CHECK(http_call(port_ref, "POST", "/v1/completions", NULL, req_json, strlen(req_json), &st_ref, NULL, &b_ref) == 0);
        CHECK(http_call(port_0,   "POST", "/v1/completions", NULL, req_json, strlen(req_json), &st_s2,  NULL, &b_s2) == 0);
        CHECK(st_ref == 200 && st_s2 == 200);

        const char *c_r0 = NULL, *c_r1 = NULL, *c_s0 = NULL, *c_s1 = NULL;
        CHECK(js_obj_get(b_ref.data, b_ref.data + b_ref.len, "choices", &c_r0, &c_r1));
        CHECK(js_obj_get(b_s2.data,  b_s2.data + b_s2.len,   "choices", &c_s0, &c_s1));
        CHECK((size_t)(c_r1 - c_r0) == (size_t)(c_s1 - c_s0));
        CHECK(memcmp(c_r0, c_s0, (size_t)(c_r1 - c_r0)) == 0);
        buf_free(&b_ref);
        buf_free(&b_s2);

        /* Direct /v1/internal/hsm1/forward stale topology_gen == 6 -> HTTP 409 */
        coax_t_HsmFrameHeader stale_h;
        memset(&stale_h, 0, sizeof(stale_h));
        stale_h.topology_gen = 6u;
        stale_h.seq_pos = 0;
        stale_h.req_id = 99ULL;
        stale_h.stage_from = 0;
        stale_h.stage_to = 1;
        stale_h.layer_next = 20;
        stale_h.rows = 1;
        stale_h.hidden_dim = MOCK_HC_DIM;
        float dummy_res[MOCK_HC_DIM] = {0}, dummy_kv = 0.0f;
        uint8_t fbuf[512];
        coax_v_f32 cv_r = { dummy_res, MOCK_HC_DIM }, cv_k = { &dummy_kv, 0 };
        coax_v_u8  cv_f = { fbuf, (int64_t)sizeof(fbuf) };
        int64_t fl = hsm_frame_encode(stale_h, cv_r, cv_k, cv_f);
        CHECK(fl > 0);
        int st_f = 0;
        Buf hdr_f = {0}, body_f = {0};
        CHECK(http_call(port_1, "POST", "/v1/internal/hsm1/forward", "X-Psionic-Compute-Logits: 1\r\n",
                        fbuf, (size_t)fl, &st_f, &hdr_f, &body_f) == 0);
        CHECK(st_f == 409);
        buf_free(&hdr_f);
        buf_free(&body_f);
    }

    /* 4. Verify GET /v1/oaci/keys (0x0301, HW_PSK, SHRINCS binding_signature_b64) */
    uint8_t ortho_pub[8837], hw_pk[65], sh_pk[32];
    {
        int st = 0;
        Buf resp = {0};
        CHECK(http_call(port_0, "GET", "/v1/oaci/keys", NULL, NULL, 0, &st, NULL, &resp) == 0);
        CHECK(st == 200);
        CHECK((int)js_get_num(resp.data, resp.data + resp.len, "suite_id", 0.0) == 769);
        CHECK((int)js_get_num(resp.data, resp.data + resp.len, "binding_sig_alg", 0.0) == 2);
        CHECK(strstr(resp.data, "\"attestation_evidence\":{\"v\":\"openagents.att.v2\"}") != NULL);

        char *kem_b64 = js_get_str_alloc(resp.data, resp.data + resp.len, "oa3e_kem_pk_b64");
        char *hw_b64  = js_get_str_alloc(resp.data, resp.data + resp.len, "hw_psk_pk_b64");
        char *bsig_b64 = js_get_str_alloc(resp.data, resp.data + resp.len, "binding_signature_b64");
        const char *rv0 = NULL, *rv1 = NULL;
        CHECK(js_obj_get(resp.data, resp.data + resp.len, "receipt_verifier_keys", &rv0, &rv1));
        char *sh_b64 = js_get_str_alloc(rv0, rv1, "shrincs_pk_b64");
        CHECK(kem_b64 && hw_b64 && bsig_b64 && sh_b64);

        size_t kl = 0, hl = 0, sl = 0, bl = 0;
        uint8_t bsig[4321];
        CHECK(psionic_b64_decode_buf(kem_b64, strlen(kem_b64), ortho_pub, sizeof(ortho_pub), &kl) == 0 && kl == 8837u);
        CHECK(psionic_b64_decode_buf(hw_b64,  strlen(hw_b64),  hw_pk,     sizeof(hw_pk),     &hl) == 0 && hl == 65u);
        CHECK(psionic_b64_decode_buf(sh_b64,  strlen(sh_b64),  sh_pk,     sizeof(sh_pk),     &sl) == 0 && sl == 32u);
        CHECK(psionic_b64_decode_buf(bsig_b64, strlen(bsig_b64), bsig,    sizeof(bsig),      &bl) == 0 && bl == 659u);

        coax_t_SlhDsaWork ws;
        coax_v_t_SlhDsaWork c_ws = { &ws, 1 };
        coax_rv_u8 c_ep  = { sv_0.oaci.endpoint_id_pk, 32 };
        coax_rv_u8 c_kp  = { ortho_pub, 8837 };
        coax_rv_u8 c_hp  = { hw_pk, 65 };
        coax_rv_u8 c_rl  = { rel_id, 32 };
        coax_rv_u8 c_mm  = { mmr, 32 };
        uint8_t zero_lora[32] = {0};
        coax_rv_u8 c_lr  = { zero_lora, 32 };
        coax_rv_u8 c_spk = { sh_pk, 32 };
        coax_rv_u8 c_sig = { bsig, (int64_t)bl };
        CHECK(oaci_verify_binding_v2_shrincs(c_ep, c_kp, c_hp, c_rl, c_mm, c_lr, c_ws, c_spk, c_sig));

        free(kem_b64); free(hw_b64); free(bsig_b64); free(sh_b64);
        buf_free(&resp);
    }

    /* 5. Verify POST /v1/oaci/chat/completions (0x0301 Layout A multi-chunk >5 KiB prompt running OVER Mode S2 split + IR7 + SHRINCS SSE!) */
    {
        int64_t now = wall_epoch_ms();
        char aad_jcs[1024];
        snprintf(aad_jcs, sizeof(aad_jcs),
                 "{\"cache_policy\":\"memory_only\",\"crypto_policy\":{\"banned_family_mask\":0,\"require_orthogonal_pq\":true,\"require_pq_receipt\":true},"
                 "\"expires_at_ms\":%" PRId64 ",\"isolation\":\"standard\",\"issued_at_ms\":%" PRId64 ","
                 "\"lora_sha256\":null,\"max_tokens\":16,\"min_tier\":\"hardened-os\",\"model_merkle_root\":\"%s\","
                 "\"pad_bucket_bytes\":256,\"prompt_token_bound\":8192,\"request_id\":\"oaci-0301-s2-001\","
                 "\"traits\":{\"reasoning\":false,\"tools\":false,\"vision\":false},\"v\":\"openagents.oaci.v1\",\"zdr_required\":true}",
                 now + 120000LL, now, mmr_hex);

        Buf big_inner = {0};
        buf_addf(&big_inner,
                 "{\"_oaci_bind\":{\"request_id\":\"oaci-0301-s2-001\",\"model_merkle_root\":\"%s\","
                 "\"lora_sha256\":null,\"max_tokens\":16,\"cache_policy\":\"memory_only\"},"
                 "\"max_tokens\":4,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"",
                 mmr_hex);
        for (int i = 0; i < 5200; i++) {
            char c = (char)('a' + (i % 26));
            buf_add(&big_inner, &c, 1u);
        }
        buf_adds(&big_inner, "\"}]}");

        Buf env_b64 = {0};
        coax_t_OaciSessionKeys cli_keys;
        memset(&cli_keys, 0, sizeof(cli_keys));
        CHECK(seal_layout_a_0301(ortho_pub, hw_pk, (const uint8_t *)aad_jcs, strlen(aad_jcs),
                                 (const uint8_t *)big_inner.data, big_inner.len, &env_b64, &cli_keys) == 0);

        Buf wire = {0};
        buf_addf(&wire, "{\"routing_aad\":%s,\"routing_aad_jcs\":", aad_jcs);
        buf_add_json_str(&wire, aad_jcs, strlen(aad_jcs));
        buf_adds(&wire, ",\"oa3e_envelope_b64\":");
        buf_add_json_str(&wire, env_b64.data, env_b64.len);
        buf_adds(&wire, "}");

        int st = 0;
        Buf hdrs = {0}, sse = {0};
        CHECK(http_call(port_0, "POST", "/v1/oaci/chat/completions", "Accept: text/event-stream\r\n",
                        wire.data, wire.len, &st, &hdrs, &sse) == 0);
        if (st != 200) fprintf(stderr, "OACI chat status=%d body=%s\n", st, sse.data ? sse.data : "");
        CHECK(st == 200);
        CHECK(strstr(hdrs.data, "text/event-stream") != NULL);
        CHECK(strstr(sse.data, "\"type\":\"chunk\"") != NULL);
        CHECK(strstr(sse.data, "\"type\":\"encrypted_usage\"") != NULL);
        CHECK(strstr(sse.data, "\"type\":\"ir7_commit\"") != NULL);
        CHECK(strstr(sse.data, "\"type\":\"blind_usage\"") != NULL);
        CHECK(strstr(sse.data, "\"sig_alg\":2") != NULL);

        /* Verify decrypted chunk 0 is raw UTF-8 text (NOT wrapped in {"choices":...}) */
        const char *p_ch = strstr(sse.data, "\"type\":\"chunk\"");
        CHECK(p_ch != NULL);
        const char *l_beg = p_ch;
        while (l_beg > sse.data && *(l_beg - 1) != '{') l_beg--;
        l_beg--;
        const char *l_end = strchr(p_ch, '\n');
        char *f0_b64 = js_get_str_alloc(l_beg, l_end, "frame_b64");
        CHECK(f0_b64 != NULL);
        uint8_t f0_raw[4600], p0_unpad[4096];
        size_t f0_len = 0;
        CHECK(psionic_b64_decode_buf(f0_b64, strlen(f0_b64), f0_raw, sizeof(f0_raw), &f0_len) == 0);
        coax_rv_u8 c_kr = { cli_keys.k_resp.e, 32 };
        coax_rv_u8 c_np = { cli_keys.n_resp_prefix.e, 16 };
        const char *rid = "oaci-0301-s2-001";
        coax_rv_u8 c_id = { (const uint8_t *)rid, (int64_t)strlen(rid) };
        coax_rv_u8 c_fr = { f0_raw, (int64_t)f0_len };
        coax_v_u8  c_up = { p0_unpad, (int64_t)sizeof(p0_unpad) };
        int64_t ulen0 = oaci_open_resp_chunk(c_kr, c_np, c_id, 0, 0, 256, c_fr, c_up);
        CHECK(ulen0 == 4 && p0_unpad[0] != '{');

        /* Verify SHRINCS signature over blind_usage receipt (with non-null logit_commit_sha256!) */
        const char *p_bu = strstr(sse.data, "\"type\":\"blind_usage\"");
        CHECK(p_bu != NULL);
        const char *bu_beg = p_bu;
        while (bu_beg > sse.data && *(bu_beg - 1) != '{') bu_beg--;
        bu_beg--;
        const char *bu_end = strchr(p_bu, '\n');
        const char *rc0 = NULL, *rc1 = NULL;
        CHECK(js_obj_get(bu_beg, bu_end, "receipt", &rc0, &rc1));
        char *lc_hex = js_get_str_alloc(rc0, rc1, "logit_commit_sha256");
        char *fr_hex = js_get_str_alloc(rc0, rc1, "frames_sha256");
        char *su_hex = js_get_str_alloc(rc0, rc1, "sealed_usage_sha256");
        char *sig_b64 = js_get_str_alloc(bu_beg, bu_end, "signature_b64");
        CHECK(lc_hex && strlen(lc_hex) == 64u && fr_hex && su_hex && sig_b64);

        coax_t_OaciBlindUsage bu;
        memset(&bu, 0, sizeof(bu));
        bu.request_id_len = (int64_t)strlen(rid);
        memcpy(bu.request_id.e, rid, strlen(rid));
        (void)oaci_sha256_raw((const uint8_t *)aad_jcs, strlen(aad_jcs), bu.routing_aad_sha256.e);
        bu.at_level = 2;
        memcpy(bu.model_merkle_root.e, mmr, 32u);
        bu.prompt_tokens = (uint64_t)js_get_num(rc0, rc1, "prompt_tokens", 0.0);
        bu.completion_tokens = 4;
        bu.cached_tokens = 0;
        bu.finish_reason = 1; /* length */
        bu.chunk_count = 1;
        CHECK(psionic_hex_decode_exact(fr_hex, bu.frames_sha256.e, 32u) == 0);
        CHECK(psionic_hex_decode_exact(su_hex, bu.sealed_usage_sha256.e, 32u) == 0);
        bu.has_logit_commit = 1;
        CHECK(psionic_hex_decode_exact(lc_hex, bu.logit_commit_sha256.e, 32u) == 0);
        bu.issued_at_ms = (uint64_t)js_get_num(rc0, rc1, "issued_at_ms", 0.0);

        uint8_t sh_sig[4321];
        size_t sh_sig_len = 0;
        CHECK(psionic_b64_decode_buf(sig_b64, strlen(sig_b64), sh_sig, sizeof(sh_sig), &sh_sig_len) == 0 && sh_sig_len == 659u);
        coax_t_SlhDsaWork ws;
        coax_v_t_SlhDsaWork c_ws = { &ws, 1 };
        coax_rv_u8 c_spk = { sh_pk, 32 };
        coax_rv_u8 c_ssig = { sh_sig, (int64_t)sh_sig_len };
        CHECK(oaci_verify_blind_usage_shrincs(bu, c_ws, c_spk, c_ssig));

        free(f0_b64); free(lc_hex); free(fr_hex); free(su_hex); free(sig_b64);
        buf_free(&big_inner); buf_free(&env_b64); buf_free(&wire); buf_free(&hdrs); buf_free(&sse);
    }

    /* 6. Also verify POST /v1/oaci/completions endpoint */
    {
        int64_t now = wall_epoch_ms();
        char aad_jcs[1024], inner_cmpl[512];
        snprintf(aad_jcs, sizeof(aad_jcs),
                 "{\"cache_policy\":\"memory_only\",\"crypto_policy\":{\"banned_family_mask\":0,\"require_orthogonal_pq\":true,\"require_pq_receipt\":true},"
                 "\"expires_at_ms\":%" PRId64 ",\"isolation\":\"standard\",\"issued_at_ms\":%" PRId64 ","
                 "\"lora_sha256\":null,\"max_tokens\":16,\"min_tier\":\"hardened-os\",\"model_merkle_root\":\"%s\","
                 "\"pad_bucket_bytes\":256,\"prompt_token_bound\":256,\"request_id\":\"oaci-0301-cmpl-002\","
                 "\"traits\":{\"reasoning\":false,\"tools\":false,\"vision\":false},\"v\":\"openagents.oaci.v1\",\"zdr_required\":true}",
                 now + 120000LL, now, mmr_hex);
        snprintf(inner_cmpl, sizeof(inner_cmpl),
                 "{\"_oaci_bind\":{\"request_id\":\"oaci-0301-cmpl-002\",\"model_merkle_root\":\"%s\","
                 "\"lora_sha256\":null,\"max_tokens\":16,\"cache_policy\":\"memory_only\"},"
                 "\"max_tokens\":3,\"prompt\":\"raw prompt\"}",
                 mmr_hex);
        Buf env_b64 = {0}, wire = {0}, hdrs = {0}, sse = {0};
        coax_t_OaciSessionKeys cli_keys;
        memset(&cli_keys, 0, sizeof(cli_keys));
        CHECK(seal_layout_a_0301(ortho_pub, hw_pk, (const uint8_t *)aad_jcs, strlen(aad_jcs),
                                 (const uint8_t *)inner_cmpl, strlen(inner_cmpl), &env_b64, &cli_keys) == 0);
        buf_addf(&wire, "{\"routing_aad\":%s,\"routing_aad_jcs\":", aad_jcs);
        buf_add_json_str(&wire, aad_jcs, strlen(aad_jcs));
        buf_adds(&wire, ",\"oa3e_envelope_b64\":");
        buf_add_json_str(&wire, env_b64.data, env_b64.len);
        buf_adds(&wire, "}");
        int st = 0;
        CHECK(http_call(port_0, "POST", "/v1/oaci/completions", NULL, wire.data, wire.len, &st, &hdrs, &sse) == 0);
        CHECK(st == 200);
        CHECK(strstr(sse.data, "\"type\":\"ir7_commit\"") != NULL);
        CHECK(strstr(sse.data, "\"type\":\"blind_usage\"") != NULL);
        buf_free(&env_b64); buf_free(&wire); buf_free(&hdrs); buf_free(&sse);
    }

    /* 7. Verify coax.trust.v1 (.trust.json) SHA-256 auto-binding into openagents.att.v2.trust */
    {
        char trust_path[256], bad_trust_path[256];
        snprintf(trust_path, sizeof(trust_path), "/tmp/psionic-oaci-trust-%d.trust.json", (int)getpid());
        snprintf(bad_trust_path, sizeof(bad_trust_path), "/tmp/psionic-oaci-bad-trust-%d.trust.json", (int)getpid());
        const char *trust_doc =
            "{\"schema\":\"coax.trust.v1\",\"compiler\":{\"version\":\"coax0 0.53.0\",\"sha256\":\"deadbeef\"},"
            "\"summary\":{\"root_count\":1,\"reachable_procedures\":4,\"authority_procedures\":4,"
            "\"foreign_count\":0,\"unsafe_count\":0,\"wrapping_units\":0,\"equivalent_mutant_count\":0}}\n";
        FILE *tf = fopen(trust_path, "wb");
        CHECK(tf != NULL);
        CHECK(fwrite(trust_doc, 1u, strlen(trust_doc), tf) == strlen(trust_doc));
        fclose(tf);

        FILE *bf = fopen(bad_trust_path, "wb");
        CHECK(bf != NULL);
        const char *bad_doc = "{\"schema\":\"wrong.v0\"}\n";
        CHECK(fwrite(bad_doc, 1u, strlen(bad_doc), bf) == strlen(bad_doc));
        fclose(bf);

        /* Corrupt PSIONIC_TRUST_JSON must fail closed */
        PsionicOaciCtx tctx;
        memset(&tctx, 0, sizeof(tctx));
        CHECK(setenv("PSIONIC_TRUST_JSON", bad_trust_path, 1) == 0);
        CHECK(psionic_oaci_init_ex(&tctx, 2, 0x0301u, mmr, NULL, rel_id, "{\"v\":\"openagents.att.v2\"}", 4096, 32768) != 0);

        /* Valid PSIONIC_TRUST_JSON hashes receipt, signs openagents.att.v2.trust under SHRINCS, and binds into evidence JSON */
        CHECK(setenv("PSIONIC_TRUST_JSON", trust_path, 1) == 0);
        CHECK(psionic_oaci_init_ex(&tctx, 2, 0x0301u, mmr, NULL, rel_id, "{\"v\":\"openagents.att.v2\"}", 4096, 32768) == 0);
        CHECK(tctx.has_trust_sha256 == 1 && tctx.trust_binding_sig_len == 659u);
        CHECK(tctx.attestation_evidence_json != NULL);
        CHECK(strstr(tctx.attestation_evidence_json, "\"v\":\"openagents.att.v2\"") != NULL);
        CHECK(strstr(tctx.attestation_evidence_json, "\"trust_manifest_schema\":\"coax.trust.v1\"") != NULL);
        CHECK(strstr(tctx.attestation_evidence_json, "\"trust_binding_domain\":\"openagents.att.v2.trust\"") != NULL);

        char *ts_hex = js_get_str_alloc(tctx.attestation_evidence_json,
                                        tctx.attestation_evidence_json + tctx.attestation_evidence_len,
                                        "trust_sha256");
        char *tbs_b64 = js_get_str_alloc(tctx.attestation_evidence_json,
                                         tctx.attestation_evidence_json + tctx.attestation_evidence_len,
                                         "trust_binding_signature_b64");
        CHECK(ts_hex != NULL && tbs_b64 != NULL);
        uint8_t parsed_tsha[32], parsed_tbsig[4321];
        size_t parsed_tbsig_len = 0;
        CHECK(psionic_hex_decode_exact(ts_hex, parsed_tsha, 32u) == 0);
        CHECK(memcmp(parsed_tsha, tctx.trust_sha256, 32u) == 0);
        CHECK(psionic_b64_decode_buf(tbs_b64, strlen(tbs_b64), parsed_tbsig, sizeof(parsed_tbsig), &parsed_tbsig_len) == 0);
        CHECK(parsed_tbsig_len == tctx.trust_binding_sig_len);

        coax_t_SlhDsaWork tws;
        coax_v_t_SlhDsaWork c_tws = { &tws, 1 };
        coax_rv_u8 c_ep  = { tctx.endpoint_id_pk, 32 };
        coax_rv_u8 c_kpk = { tctx.kem_ortho_pub, 8837 };
        coax_rv_u8 c_hpk = { tctx.hw_psk_pk, 65 };
        coax_rv_u8 c_rel = { tctx.release_event_id, 32 };
        coax_rv_u8 c_mmr = { tctx.cfg.loaded_model_merkle_root.e, 32 };
        coax_rv_u8 c_lor = { tctx.cfg.loaded_lora_sha256.e, 32 };
        coax_rv_u8 c_tr  = { parsed_tsha, 32 };
        coax_rv_u8 c_spk = { tctx.shrincs_pk, 32 };
        coax_rv_u8 c_sig = { parsed_tbsig, (int64_t)parsed_tbsig_len };
        CHECK(oaci_verify_binding_v2_trust_shrincs(c_ep, c_kpk, c_hpk, c_rel, c_mmr, c_lor, c_tr, c_tws, c_spk, c_sig));

        parsed_tsha[0] ^= 1u;
        CHECK(!oaci_verify_binding_v2_trust_shrincs(c_ep, c_kpk, c_hpk, c_rel, c_mmr, c_lor, c_tr, c_tws, c_spk, c_sig));

        free(ts_hex);
        free(tbs_b64);
        psionic_oaci_destroy(&tctx);
        unsetenv("PSIONIC_TRUST_JSON");
        unlink(trust_path);
        unlink(bad_trust_path);
    }

    q4_atomic_store_int(&sv_0.stop_flag, 1);
    q4_atomic_store_int(&sv_1.stop_flag, 1);
    q4_atomic_store_int(&sv_ref.stop_flag, 1);
    pthread_join(th_0, NULL);
    pthread_join(th_1, NULL);
    pthread_join(th_ref, NULL);
    q4_sock_close(lfd_0);
    q4_sock_close(lfd_1);
    q4_sock_close(lfd_ref);
    q4_server_destroy_state(&sv_0);
    q4_server_destroy_state(&sv_1);
    q4_server_destroy_state(&sv_ref);
    qwen4_session_close(s_0);
    qwen4_session_close(s_1);
    qwen4_session_close(s_ref);
    unlink(tok_path);

    fprintf(stderr, "ALL oaci_0x0301_envelope_and_hsm1_test CHECKS PASSED (ASan/UBSan clean)!\n");
    return 0;
}
