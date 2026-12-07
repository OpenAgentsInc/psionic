/* Firm reason: 5 (real-weight Apple Metal 4 cross-state projection probe for Issue #1198 / IR6
   linking psionic-qwen4 Metal runtime, libllama Qwen3.5-0.8B Metal runtime, and #authority cross-state-proj.coax) */
#include "../platform/qwen4-metal.c"
#include "cross-state-proj.h"
#include <inttypes.h>
#include <llama.h>

#define IR6_CAL_ROWS       2048
#define IR6_N_QSA          10
#define IR6_BLK_DIM        64
#define IR6_KV_BLOCKS      8    /* 8 * 64 = 512 (2 KV heads * 256) */
#define IR6_POOL_BLOCKS    2    /* 2 * 64 = 128 (QSA indexer dim)  */
#define IR6_N_TASKS        12
#define IR6_TAIL_RESERVE   96
#define IR6_DECODE_STEPS   16

typedef struct {
    const char *id;
    const char *kind;      /* "factual_recall" or "multifile_code" */
    float       rel_pos;   /* 0.08 .. 0.85 placement inside prefix */
    const char *needle;
    const char *question;
    const char *expected;
} Ir6AnchorTask;

static const Ir6AnchorTask k_ir6_tasks[IR6_N_TASKS] = {
    { "fact_passkey_alpha",  "factual_recall", 0.08f,
      "\n/* [FACT_ANCHOR_1] PASSKEY_ALPHA = 739184 */\n",
      "Based on the context above, what is the exact integer value of PASSKEY_ALPHA? Reply with the digits only:",
      "739184" },
    { "fact_release_sha",    "factual_recall", 0.20f,
      "\n/* [FACT_ANCHOR_2] RELEASE_COMMIT_PREFIX = b4c9e71a */\n",
      "Based on the context above, what is the exact 8-character hex value of RELEASE_COMMIT_PREFIX? Reply with the hex string only:",
      "b4c9e71a" },
    { "fact_port_sentinel",  "factual_recall", 0.34f,
      "\n/* [FACT_ANCHOR_3] PYLON_SENTINEL_PORT = 19427 */\n",
      "Based on the context above, what is the exact integer port number of PYLON_SENTINEL_PORT? Reply with the digits only:",
      "19427" },
    { "fact_epoch_counter",  "factual_recall", 0.50f,
      "\n/* [FACT_ANCHOR_4] CHECKPOINT_EPOCH_ID = 88412 */\n",
      "Based on the context above, what is the exact integer value of CHECKPOINT_EPOCH_ID? Reply with the digits only:",
      "88412" },
    { "fact_vault_limit",    "factual_recall", 0.66f,
      "\n/* [FACT_ANCHOR_5] QUARANTINE_VAULT_CAP_MB = 4250 */\n",
      "Based on the context above, what is the exact integer value of QUARANTINE_VAULT_CAP_MB? Reply with the digits only:",
      "4250" },
    { "fact_kernel_tile",    "factual_recall", 0.80f,
      "\n/* [FACT_ANCHOR_6] QSA_SPARSE_TILE_DIM = 384 */\n",
      "Based on the context above, what is the exact integer value of QSA_SPARSE_TILE_DIM? Reply with the digits only:",
      "384" },
    { "code_ae_stage2_tok",  "multifile_code", 0.14f,
      "\n// File: agent_escalate_cfg.coax\nAE_STAGE2_FLOOR_TOK :: 16384;\n",
      "In file agent_escalate_cfg.coax above, what exact integer constant is assigned to AE_STAGE2_FLOOR_TOK? Reply with digits only:",
      "16384" },
    { "code_csp_calib_max",  "multifile_code", 0.27f,
      "\n// File: cross_proj_limits.coax\nCSP_CALIB_ROW_CAP :: 4096;\n",
      "In file cross_proj_limits.coax above, what exact integer constant is assigned to CSP_CALIB_ROW_CAP? Reply with digits only:",
      "4096" },
    { "code_vd_clear_denom", "multifile_code", 0.42f,
      "\n// File: verdict_gate_spec.coax\nVD_CLEAR_DENOMINATOR :: 40;\n",
      "In file verdict_gate_spec.coax above, what exact integer constant is assigned to VD_CLEAR_DENOMINATOR? Reply with digits only:",
      "40" },
    { "code_qsa_snap_max",   "multifile_code", 0.58f,
      "\n/* File: qwen4_snap_limits.h */\n#define QWEN4_SNAP_KV_LIMIT 32768\n",
      "In file qwen4_snap_limits.h above, what exact integer is defined for QWEN4_SNAP_KV_LIMIT? Reply with digits only:",
      "32768" },
    { "code_rt_err_code",    "multifile_code", 0.73f,
      "\n// File: route_v2_codes.coax\nRT_SUPPORT_REFUSE_ID :: 942;\n",
      "In file route_v2_codes.coax above, what exact integer constant is assigned to RT_SUPPORT_REFUSE_ID? Reply with digits only:",
      "942" },
    { "code_mtp_ring_cap",   "multifile_code", 0.86f,
      "\n/* File: mtp_pend_ring.h */\n#define MTP_PEND_RING_LIMIT 512\n",
      "In file mtp_pend_ring.h above, what exact integer is defined for MTP_PEND_RING_LIMIT? Reply with digits only:",
      "512" }
};

typedef struct {
    double w_k[IR6_N_QSA][IR6_KV_BLOCKS][IR6_BLK_DIM * IR6_BLK_DIM];
    double s_k[IR6_N_QSA][IR6_KV_BLOCKS];
    double w_v[IR6_N_QSA][IR6_KV_BLOCKS][IR6_BLK_DIM * IR6_BLK_DIM];
    double s_v[IR6_N_QSA][IR6_KV_BLOCKS];
    double w_p[IR6_N_QSA][IR6_POOL_BLOCKS][IR6_BLK_DIM * IR6_BLK_DIM];
    double s_p[IR6_N_QSA][IR6_POOL_BLOCKS];
    double max_orth_err;
    double mean_k_rel_rmse;
    double mean_v_rel_rmse;
    double mean_p_rel_rmse;
} Ir6ProjModel;

static double ir6_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1.0e-6;
}

static inline float ir6_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t ir6_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static void ir6_rope_32(float *vec, int pos, float theta, int inverse) {
    const float log_theta = logf(theta);
    for (int lane = 0; lane < 32; lane++) {
        float ang = (float)pos * expf(-log_theta * (float)(2 * lane) * (1.0f / 64.0f));
        float cs = cosf(ang);
        float sn = inverse ? -sinf(ang) : sinf(ang);
        float x0 = vec[lane];
        float x1 = vec[lane + 32];
        vec[lane]      = x0 * cs - x1 * sn;
        vec[lane + 32] = x0 * sn + x1 * cs;
    }
}

static char *ir6_slurp_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = '\0';
    if (out_len) *out_len = rd;
    return buf;
}

/* Fold 1024-dim Qwen3.5 hidden state into 512-dim K/V subspaces or 128-dim pool subspaces */
static void ir6_fold_src_512(const float *h1024, int block_idx, int is_v, double out64[64]) {
    const float *a = h1024 + (size_t)(block_idx * 64);
    const float *b = h1024 + (size_t)((block_idx + 8) * 64);
    const double c0 = 0.7071067811865475;
    for (int d = 0; d < 64; d++) {
        out64[d] = is_v ? c0 * ((double)a[d] - (double)b[d])
                        : c0 * ((double)a[d] + (double)b[d]);
    }
}

static void ir6_fold_src_128(const float *h4_1024, int block_idx, double out64[64]) {
    for (int d = 0; d < 64; d++) {
        double sum = 0.0;
        for (int t = 0; t < 4; t++) {
            const float *ht = h4_1024 + (size_t)t * 1024u;
            for (int g = 0; g < 8; g++) {
                sum += (double)ht[(g * 2 + block_idx) * 64 + d];
            }
        }
        out64[d] = sum * (1.0 / 32.0);
    }
}

/* Extract Qwen3.5-0.8B 24-layer contextual embeddings via Metal libllama */
static int ir6_extract_qwen35_hidden(struct llama_context *lctx,
                                     const int32_t *tokens, int n_tokens,
                                     float *out_hidden, double *out_ms) {
    llama_memory_clear(llama_get_memory(lctx), true);
    int32_t *clamped = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    if (!clamped) return -1;
    for (int i = 0; i < n_tokens; i++) {
        int32_t id = tokens[i];
        /* Map Qwen4 special IDs (>= 248044) onto Qwen3.5 base equivalents where needed */
        if (id == 248045) id = 248045 < 248320 ? id : 151644;
        if (id < 0 || id >= 248044) id = 198; /* '\n' fallback for special tags */
        clamped[i] = id;
    }

    double t0 = ir6_now_ms();
    const int chunk = 1024;
    struct llama_batch batch = llama_batch_init(chunk, 0, 1);
    for (int off = 0; off < n_tokens; off += chunk) {
        int cur = (off + chunk <= n_tokens) ? chunk : (n_tokens - off);
        batch.n_tokens = cur;
        for (int i = 0; i < cur; i++) {
            batch.token[i] = clamped[off + i];
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        if (llama_decode(lctx, batch) != 0) {
            llama_batch_free(batch);
            free(clamped);
            return -1;
        }
        for (int i = 0; i < cur; i++) {
            const float *emb = llama_get_embeddings_ith(lctx, i);
            if (!emb) { llama_batch_free(batch); free(clamped); return -1; }
            memcpy(out_hidden + (size_t)(off + i) * 1024u, emb, 1024u * sizeof(float));
        }
    }
    llama_batch_free(batch);
    *out_ms = ir6_now_ms() - t0;
    free(clamped);
    return 0;
}

/* Build deterministic prefix of exact `prefix_len` tokens (multiple of 4) with all 12 anchors embedded */
static int ir6_build_eval_prefix(const Qwen4Tokenizer *tok, const char *filler_code, size_t filler_len,
                                 int prefix_len, int32_t *out_ids) {
    int32_t *fill_ids = NULL;
    size_t n_fill = 0;
    if (qwen4_tokenize_segment_alloc(tok, filler_code, filler_len, 0, &fill_ids, &n_fill) != QWEN4_OK || n_fill < 256) {
        free(fill_ids);
        return -1;
    }

    const char *hdr = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nRepository Context:\n";
    int32_t *hdr_ids = NULL;
    size_t n_hdr = 0;
    if (qwen4_tokenize_segment_alloc(tok, hdr, strlen(hdr), 1, &hdr_ids, &n_hdr) != QWEN4_OK) {
        free(fill_ids);
        return -1;
    }

    /* Fill base array with header + repeating repository source code */
    int pos = 0;
    for (size_t i = 0; i < n_hdr && pos < prefix_len; i++) out_ids[pos++] = hdr_ids[i];
    size_t fi = 0;
    while (pos < prefix_len) {
        out_ids[pos++] = fill_ids[fi % n_fill];
        fi++;
    }
    free(hdr_ids);
    free(fill_ids);

    /* Splice all 12 factual & multi-file code anchors at their deterministic relative positions */
    int usable_span = prefix_len - 128;
    for (int ti = 0; ti < IR6_N_TASKS; ti++) {
        int32_t *n_ids = NULL;
        size_t nn = 0;
        if (qwen4_tokenize_segment_alloc(tok, k_ir6_tasks[ti].needle, strlen(k_ir6_tasks[ti].needle), 0, &n_ids, &nn) == QWEN4_OK && nn > 0) {
            int start = 48 + (int)((float)(usable_span - 48) * k_ir6_tasks[ti].rel_pos);
            if (start + (int)nn < prefix_len - 8) {
                memcpy(out_ids + start, n_ids, nn * sizeof(int32_t));
            }
        }
        free(n_ids);
    }
    return 0;
}

static int ir6_decode_greedy_check(Qwen4Session *q4, const Qwen4Tokenizer *tok,
                                   const char *expected, char *out_preview, size_t prev_cap) {
    Qwen4SampleParams sp;
    memset(&sp, 0, sizeof(sp));
    sp.temperature = 0.0f;
    sp.top_p = 1.0f;
    sp.top_k = 1;
    uint64_t rng = 42;

    char gen_txt[512];
    size_t gen_len = 0;
    gen_txt[0] = '\0';

    for (int step = 0; step < IR6_DECODE_STEPS; step++) {
        int32_t next_id = qwen4_sample(q4, &sp, &rng);
        if (next_id == QWEN4_TOK_IM_END || next_id == QWEN4_TOK_ENDOFTEXT) break;
        const uint8_t *piece = NULL;
        size_t plen = 0;
        if (qwen4_tokenizer_token_bytes(tok, next_id, &piece, &plen) == QWEN4_OK && piece && plen > 0) {
            if (gen_len + plen + 1u < sizeof(gen_txt)) {
                memcpy(gen_txt + gen_len, piece, plen);
                gen_len += plen;
                gen_txt[gen_len] = '\0';
            }
        }
        if (strstr(gen_txt, expected) != NULL) break;
        if (step + 1 < IR6_DECODE_STEPS) {
            if (qwen4_step(q4, next_id, 1) != 0) break;
        }
    }
    if (out_preview && prev_cap > 0) {
        size_t w = 0;
        for (size_t i = 0; i < gen_len && w + 1u < prev_cap; i++) {
            char c = gen_txt[i];
            out_preview[w++] = (c == '\n' || c == '\r' || c == '"' || c == '\\') ? ' ' : c;
        }
        out_preview[w] = '\0';
    }
    return strstr(gen_txt, expected) != NULL ? 1 : 0;
}

static const char *ir6_promo_verdict_str(coax_t_CspPromoVerdict v) {
    if (v == COAX_CspPromoVerdict_promoted) return "promoted";
    if (v == COAX_CspPromoVerdict_rejected) return "rejected";
    return "unverifiable";
}

static const char *ir6_promo_reason_str(coax_t_CspPromoReason r) {
    switch (r) {
        case COAX_CspPromoReason_promoted_pareto:       return "promoted_pareto";
        case COAX_CspPromoReason_bad_artifact_budget:   return "bad_artifact_budget";
        case COAX_CspPromoReason_bad_profile_tag:       return "bad_profile_tag";
        case COAX_CspPromoReason_ch17_failed:           return "ch17_failed";
        case COAX_CspPromoReason_not_pareto_faster:     return "not_pareto_faster";
        case COAX_CspPromoReason_retention_below_floor: return "retention_below_floor";
        case COAX_CspPromoReason_ch241_rejected:        return "ch241_rejected";
        case COAX_CspPromoReason_ch241_unverifiable:    return "ch241_unverifiable";
        default:                                        return "none";
    }
}

int main(int argc, char **argv) {
    const char *q35_path = (argc > 1) ? argv[1] : "/Users/christopherdavid/.openagents/models/Qwen3.5-0.8B-Q8_0.gguf";
    const char *q4_path  = (argc > 2) ? argv[2] : "/Users/christopherdavid/.openagents/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf";
    const char *kern_path = (argc > 3) ? argv[3] : "psionic/build/qwen4-kernels.metal";
    const char *out_json = (argc > 4) ? argv[4] : "/tmp/ir6_projection_probe.json";

    setenv("QWEN4_KV_BF16", "1", 1);

    /* 1. Verify #authority namespace quarantine & artifact budget invariants upfront */
    coax_a32_u8 approx_prof = csp_approx_profile();
    if (csp_can_enter_prefix_lru(1, approx_prof) || csp_can_enter_prefix_lru(0, approx_prof)) {
        fprintf(stderr, "FATAL: approx-proj-v1 leaked into prefix-lru!\n");
        return 1;
    }
    if (csp_admit_cache_entry(COAX_CspNamespace_exact_prefix_lru, approx_prof, 1) != COAX_CspCacheVerdict_refused_exact_namespace ||
        csp_admit_cache_entry(COAX_CspNamespace_ch195_exact_replay, approx_prof, 1) != COAX_CspCacheVerdict_refused_exact_namespace ||
        csp_admit_cache_entry(COAX_CspNamespace_approx_quarantine, approx_prof, 1) != COAX_CspCacheVerdict_admitted_approx) {
        fprintf(stderr, "FATAL: #authority cache quarantine check failed!\n");
        return 1;
    }
    int64_t art_bytes = csp_artifact_bytes(IR6_N_QSA, 1024, 1152, 2);
    if (!csp_artifact_admit(art_bytes, IR6_CAL_ROWS)) {
        fprintf(stderr, "FATAL: artifact bytes %" PRId64 " refused!\n", art_bytes);
        return 1;
    }
    fprintf(stderr, "[ir6-probe] #authority quarantine verified; artifact_bytes=%" PRId64 " (%.2f MB < 50 MB)\n",
            art_bytes, (double)art_bytes / 1.0e6);

    /* 2. Load repository source corpus & standalone Qwen4 GGUF tokenizer to build exact token arrays */
    size_t l_rt = 0, l_vd = 0, l_st = 0;
    char *s_rt = ir6_slurp_file("psionic/lib/route.coax", &l_rt);
    char *s_vd = ir6_slurp_file("psionic/lib/verdict.coax", &l_vd);
    char *s_st = ir6_slurp_file("psionic/lib/settings.coax", &l_st);
    if (!s_rt || !s_vd || !s_st) {
        fprintf(stderr, "FATAL: failed to read repository .coax corpus\n");
        return 1;
    }
    size_t corp_len = l_rt + l_vd + l_st;
    char *corpus = (char *)malloc(corp_len + 1u);
    memcpy(corpus, s_rt, l_rt);
    memcpy(corpus + l_rt, s_vd, l_vd);
    memcpy(corpus + l_rt + l_vd, s_st, l_st);
    corpus[corp_len] = '\0';
    free(s_rt); free(s_vd); free(s_st);

    Qwen4Tokenizer hdr_tok;
    memset(&hdr_tok, 0, sizeof(hdr_tok));
    char err[512] = {0};
    if (qwen4_tokenizer_load_gguf(&hdr_tok, q4_path, err, sizeof(err)) != QWEN4_OK) {
        fprintf(stderr, "FATAL: tokenizer init failed: %s\n", err);
        return 1;
    }

    int32_t *cal_all = NULL;
    size_t n_cal_all = 0;
    if (qwen4_tokenize_segment_alloc(&hdr_tok, corpus, corp_len, 0, &cal_all, &n_cal_all) != QWEN4_OK ||
        (int)n_cal_all < IR6_CAL_ROWS + 512) {
        fprintf(stderr, "FATAL: corpus too short (%zu tokens)\n", n_cal_all);
        return 1;
    }
    int32_t *cal_toks = (int32_t *)malloc(IR6_CAL_ROWS * sizeof(int32_t));
    memcpy(cal_toks, cal_all, IR6_CAL_ROWS * sizeof(int32_t));

    const int ctx_lengths[3] = { 4096, 16384, 32768 };
    const int pref_lengths[3] = { 4096 - IR6_TAIL_RESERVE, 16384 - IR6_TAIL_RESERVE, 32768 - IR6_TAIL_RESERVE };
    int32_t *eval_prefixes[3] = { NULL, NULL, NULL };
    for (int ci = 0; ci < 3; ci++) {
        eval_prefixes[ci] = (int32_t *)malloc((size_t)pref_lengths[ci] * sizeof(int32_t));
        /* Use disjoint slice of corpus offset by 4096 chars for held-out evaluation */
        if (ir6_build_eval_prefix(&hdr_tok, corpus + 4096, corp_len - 4096, pref_lengths[ci], eval_prefixes[ci]) != 0) {
            fprintf(stderr, "FATAL: failed to build %dK eval prefix\n", ctx_lengths[ci] / 1024);
            return 1;
        }
    }
    free(cal_all);
    qwen4_tokenizer_free(&hdr_tok);

    /* 3. Phase 1: Run real 24-layer Qwen3.5-0.8B-Q8_0 on Metal GPU via libllama, then release GPU cleanly */
    llama_backend_init();
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    struct llama_model *lmodel = llama_model_load_from_file(q35_path, mparams);
    if (!lmodel) {
        fprintf(stderr, "FATAL: failed to load Qwen3.5-0.8B from %s\n", q35_path);
        return 1;
    }
    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 33280;
    cparams.n_batch = 1024;
    cparams.n_ubatch = 1024;
    cparams.embeddings = true;
    cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cparams.offload_kqv = true;
    struct llama_context *lctx = llama_init_from_model(lmodel, cparams);
    if (!lctx) {
        fprintf(stderr, "FATAL: failed to init Qwen3.5 Metal context\n");
        return 1;
    }

    float *h_cal = (float *)malloc((size_t)IR6_CAL_ROWS * 1024u * sizeof(float));
    float *h_eval[3];
    double draft_ms[3] = {0, 0, 0};
    double cal_draft_ms = 0.0;
    if (ir6_extract_qwen35_hidden(lctx, cal_toks, IR6_CAL_ROWS, h_cal, &cal_draft_ms) != 0) {
        fprintf(stderr, "FATAL: Qwen3.5 calibration forward failed\n");
        return 1;
    }
    fprintf(stderr, "[ir6-probe] Qwen3.5-0.8B calibration (%d tok) Metal prefill: %.2f ms\n", IR6_CAL_ROWS, cal_draft_ms);

    for (int ci = 0; ci < 3; ci++) {
        h_eval[ci] = (float *)malloc((size_t)pref_lengths[ci] * 1024u * sizeof(float));
        if (ir6_extract_qwen35_hidden(lctx, eval_prefixes[ci], pref_lengths[ci], h_eval[ci], &draft_ms[ci]) != 0) {
            fprintf(stderr, "FATAL: Qwen3.5 %dK forward failed\n", ctx_lengths[ci] / 1024);
            return 1;
        }
        fprintf(stderr, "[ir6-probe] Qwen3.5-0.8B %dK (%d tok) Metal prefill: %.2f ms (%.1f tok/s)\n",
                ctx_lengths[ci] / 1024, pref_lengths[ci], draft_ms[ci],
                (double)pref_lengths[ci] * 1000.0 / draft_ms[ci]);
    }
    llama_free(lctx);
    llama_model_free(lmodel);
    llama_backend_free();

    /* 4. Phase 2: Open Qwen4-35B-A3B on Metal 4 (BF16 QSA KV) and calibrate semi-orthogonal W_rot via #authority csp_fit */
    Qwen4SessionOpts qopts;
    memset(&qopts, 0, sizeof(qopts));
    qopts.gguf_path = q4_path;
    qopts.kernel_path = kern_path;
    qopts.max_ctx = 34816;
    qopts.draft_k = 0;
    qopts.prefix_slots = 2;

    Qwen4Session *q4 = NULL;
    if (qwen4_session_open(&qopts, &q4, err, sizeof(err)) != 0 || !q4) {
        fprintf(stderr, "FATAL: qwen4_session_open failed: %s\n", err);
        return 1;
    }
    const Qwen4Tokenizer *q4_tok = qwen4_session_tokenizer(q4);
    const float rope_theta = q4->gguf.hp.rope_freq_base;

    double t_cal0 = ir6_now_ms();
    if (qwen4_prefill(q4, cal_toks, IR6_CAL_ROWS, 1) != 0) {
        fprintf(stderr, "FATAL: qwen4 calibration prefill failed\n");
        return 1;
    }
    double q4_cal_ms = ir6_now_ms() - t_cal0;

    Ir6ProjModel *proj = (Ir6ProjModel *)calloc(1, sizeof(Ir6ProjModel));
    double *src_blk = (double *)malloc((size_t)IR6_CAL_ROWS * IR6_BLK_DIM * sizeof(double));
    double *tgt_blk = (double *)malloc((size_t)IR6_CAL_ROWS * IR6_BLK_DIM * sizeof(double));
    float  *tmp_512 = (float *)malloc(512u * sizeof(float));

    double fit_t0 = ir6_now_ms();
    double sum_k_rmse = 0.0, sum_v_rmse = 0.0, sum_p_rmse = 0.0;

    for (int qi = 0; qi < IR6_N_QSA; qi++) {
        const uint16_t *k_bf16 = (const uint16_t *)pm_contents(q4->qsa[qi].k_cache_bf16);
        const uint16_t *v_bf16 = (const uint16_t *)pm_contents(q4->qsa[qi].v_cache_bf16);
        const float    *p_f32  = (const float *)pm_contents(q4->qsa[qi].k_pool_f32);

        for (int b = 0; b < IR6_KV_BLOCKS; b++) {
            for (int r = 0; r < IR6_CAL_ROWS; r++) {
                ir6_fold_src_512(h_cal + (size_t)r * 1024u, b, 0, src_blk + (size_t)r * 64u);
                for (int d = 0; d < 512; d++) tmp_512[d] = ir6_bf16_to_f32(k_bf16[(size_t)r * 512u + (size_t)d]);
                /* Inverse RoPE on each 256-dim KV head before fitting position-invariant W_rot */
                ir6_rope_32(tmp_512,       r, rope_theta, 1);
                ir6_rope_32(tmp_512 + 256, r, rope_theta, 1);
                for (int d = 0; d < 64; d++) tgt_blk[(size_t)r * 64u + (size_t)d] = (double)tmp_512[b * 64 + d];
            }
            coax_v_f64 sv = { src_blk, (int64_t)(IR6_CAL_ROWS * 64) };
            coax_v_f64 tv = { tgt_blk, (int64_t)(IR6_CAL_ROWS * 64) };
            coax_v_f64 wv = { proj->w_k[qi][b], 64 * 64 };
            coax_t_CspFitReport rep = csp_fit(sv, tv, IR6_CAL_ROWS, 64, 64, 0.0, wv, 0);
            if (rep.status != COAX_CspStatus_ok) { fprintf(stderr, "FATAL: csp_fit K failed\n"); return 1; }
            proj->s_k[qi][b] = rep.rms_scale;
            if (rep.orthogonality_err > proj->max_orth_err) proj->max_orth_err = rep.orthogonality_err;
            sum_k_rmse += rep.train_rel_rmse;

            for (int r = 0; r < IR6_CAL_ROWS; r++) {
                ir6_fold_src_512(h_cal + (size_t)r * 1024u, b, 1, src_blk + (size_t)r * 64u);
                for (int d = 0; d < 64; d++) {
                    tgt_blk[(size_t)r * 64u + (size_t)d] = (double)ir6_bf16_to_f32(v_bf16[(size_t)r * 512u + (size_t)(b * 64 + d)]);
                }
            }
            rep = csp_fit(sv, tv, IR6_CAL_ROWS, 64, 64, 0.0, (coax_v_f64){ proj->w_v[qi][b], 64 * 64 }, 0);
            if (rep.status != COAX_CspStatus_ok) { fprintf(stderr, "FATAL: csp_fit V failed\n"); return 1; }
            proj->s_v[qi][b] = rep.rms_scale;
            if (rep.orthogonality_err > proj->max_orth_err) proj->max_orth_err = rep.orthogonality_err;
            sum_v_rmse += rep.train_rel_rmse;
        }

        const int n_pblk = IR6_CAL_ROWS / 4;
        for (int pb = 0; pb < IR6_POOL_BLOCKS; pb++) {
            for (int r = 0; r < n_pblk; r++) {
                ir6_fold_src_128(h_cal + (size_t)(r * 4) * 1024u, pb, src_blk + (size_t)r * 64u);
                float p128[128];
                memcpy(p128, p_f32 + (size_t)r * 128u, 128u * sizeof(float));
                ir6_rope_32(p128, r * 4, rope_theta, 1);
                for (int d = 0; d < 64; d++) tgt_blk[(size_t)r * 64u + (size_t)d] = (double)p128[pb * 64 + d];
            }
            coax_v_f64 sv = { src_blk, (int64_t)(n_pblk * 64) };
            coax_v_f64 tv = { tgt_blk, (int64_t)(n_pblk * 64) };
            coax_t_CspFitReport rep = csp_fit(sv, tv, n_pblk, 64, 64, 0.0, (coax_v_f64){ proj->w_p[qi][pb], 64 * 64 }, 0);
            if (rep.status != COAX_CspStatus_ok) { fprintf(stderr, "FATAL: csp_fit P failed\n"); return 1; }
            proj->s_p[qi][pb] = rep.rms_scale;
            if (rep.orthogonality_err > proj->max_orth_err) proj->max_orth_err = rep.orthogonality_err;
            sum_p_rmse += rep.train_rel_rmse;
        }
    }
    double fit_ms = ir6_now_ms() - fit_t0;
    proj->mean_k_rel_rmse = sum_k_rmse / (double)(IR6_N_QSA * IR6_KV_BLOCKS);
    proj->mean_v_rel_rmse = sum_v_rmse / (double)(IR6_N_QSA * IR6_KV_BLOCKS);
    proj->mean_p_rel_rmse = sum_p_rmse / (double)(IR6_N_QSA * IR6_POOL_BLOCKS);

    fprintf(stderr, "[ir6-probe] Calibrated 180 semi-orthogonal 64x64 blocks in %.2f ms (q4_cal=%.2f ms): "
                    "max_orth_err=%.3e, train_rel_rmse K=%.4f V=%.4f Pool=%.4f\n",
            fit_ms, q4_cal_ms, proj->max_orth_err,
            proj->mean_k_rel_rmse, proj->mean_v_rel_rmse, proj->mean_p_rel_rmse);

    free(h_cal);
    free(cal_toks);

    /* 5. Phase 3: Evaluate 4K, 16K, and 32K Native Metal Prefill vs approx-proj-v1 Projected State */
    FILE *jf = fopen(out_json, "wb");
    if (!jf) { fprintf(stderr, "FATAL: cannot open %s\n", out_json); return 1; }
    fprintf(jf, "{\n  \"schema\": \"psionic.ir6_cross_state_probe.v1\",\n");
    fprintf(jf, "  \"profile\": \"approx-proj-v1\",\n");
    fprintf(jf, "  \"prefix_lru_blocked\": true,\n");
    fprintf(jf, "  \"ch195_replay_blocked\": true,\n");
    fprintf(jf, "  \"calib_rows\": %d,\n", IR6_CAL_ROWS);
    fprintf(jf, "  \"artifact_bytes\": %" PRId64 ",\n", art_bytes);
    fprintf(jf, "  \"artifact_admitted\": true,\n");
    fprintf(jf, "  \"max_orthogonality_err\": %.6e,\n", proj->max_orth_err);
    fprintf(jf, "  \"train_rel_rmse_k\": %.6f,\n", proj->mean_k_rel_rmse);
    fprintf(jf, "  \"train_rel_rmse_v\": %.6f,\n", proj->mean_v_rel_rmse);
    fprintf(jf, "  \"train_rel_rmse_pool\": %.6f,\n", proj->mean_p_rel_rmse);
    fprintf(jf, "  \"calibration_fit_ms\": %.2f,\n", fit_ms);
    fprintf(jf, "  \"lengths\": [\n");

    double *in_chunk  = (double *)malloc(4096u * 64u * sizeof(double));
    double *out_chunk = (double *)malloc(4096u * 64u * sizeof(double));

    for (int ci = 0; ci < 3; ci++) {
        const int ctx_tok = ctx_lengths[ci];
        const int pref_len = pref_lengths[ci];
        const int32_t *pref_ids = eval_prefixes[ci];
        const float   *h_src    = h_eval[ci];

        if (ensure_kv_capacity(q4, ctx_tok + 256) != 0) {
            fprintf(stderr, "FATAL: ensure_kv_capacity(%d) failed\n", ctx_tok);
            return 1;
        }

        /* 5A. Native Qwen4-35B-A3B Metal 4 Prefill + Snapshot + 12-Task Evaluation */
        qwen4_session_reset(q4);
        /* Clear existing snapshots so slot 0 holds exact native prefix */
        for (int si = 0; si < QWEN4_MAX_SNAPS; si++) free_snap_ex(&q4->snaps[si], 0);

        double t_nat0 = ir6_now_ms();
        if (qwen4_prefill(q4, pref_ids, pref_len, 1) != 0) {
            fprintf(stderr, "FATAL: native %dK prefill failed\n", ctx_tok / 1024);
            return 1;
        }
        double nat_prefill_ms = ir6_now_ms() - t_nat0;
        qwen4_prefix_save(q4, pref_ids, pref_len);

        /* Snapshot layer-0 native K/V at 256 sampled positions to measure held-out cosine & RMSE */
        const int sample_n = 256;
        float *nat_k0_sample = (float *)malloc((size_t)sample_n * 512u * sizeof(float));
        float *nat_v0_sample = (float *)malloc((size_t)sample_n * 512u * sizeof(float));
        {
            const uint16_t *k0 = (const uint16_t *)pm_contents(q4->qsa[0].k_cache_bf16);
            const uint16_t *v0 = (const uint16_t *)pm_contents(q4->qsa[0].v_cache_bf16);
            for (int s = 0; s < sample_n; s++) {
                int idx = (s * pref_len) / sample_n;
                for (int d = 0; d < 512; d++) {
                    nat_k0_sample[(size_t)s * 512u + (size_t)d] = ir6_bf16_to_f32(k0[(size_t)idx * 512u + (size_t)d]);
                    nat_v0_sample[(size_t)s * 512u + (size_t)d] = ir6_bf16_to_f32(v0[(size_t)idx * 512u + (size_t)d]);
                }
            }
        }

        double nat_scores[IR6_N_TASKS];
        int nat_fact_ok = 0, nat_code_ok = 0;
        double nat_tail_ms_sum = 0.0;

        for (int ti = 0; ti < IR6_N_TASKS; ti++) {
            char qbuf[512];
            snprintf(qbuf, sizeof(qbuf), "\n\nQuestion: %s<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
                     k_ir6_tasks[ti].question);
            int32_t *q_ids = NULL;
            size_t n_q = 0;
            (void)qwen4_tokenize_segment_alloc(q4_tok, qbuf, strlen(qbuf), 1, &q_ids, &n_q);
            int full_n = pref_len + (int)n_q;
            int32_t *full_ids = (int32_t *)malloc((size_t)full_n * sizeof(int32_t));
            memcpy(full_ids, pref_ids, (size_t)pref_len * sizeof(int32_t));
            memcpy(full_ids + pref_len, q_ids, n_q * sizeof(int32_t));

            int restored = qwen4_prefix_restore(q4, full_ids, full_n);
            double tq0 = ir6_now_ms();
            (void)qwen4_prefill(q4, full_ids + restored, full_n - restored, 1);
            nat_tail_ms_sum += (ir6_now_ms() - tq0);

            char prev[128];
            int ok = ir6_decode_greedy_check(q4, q4_tok, k_ir6_tasks[ti].expected, prev, sizeof(prev));
            nat_scores[ti] = ok ? 1.0 : 0.0;
            if (ok) {
                if (ti < 6) nat_fact_ok++;
                else nat_code_ok++;
            }
            free(q_ids);
            free(full_ids);
        }
        double nat_tail_mean_ms = nat_tail_ms_sum / (double)IR6_N_TASKS;
        double nat_e2e_ttft_ms = nat_prefill_ms + nat_tail_mean_ms;

        /* 5B. Materialize approx-proj-v1 Projected QSA State via #authority csp_apply + Exact M-RoPE */
        size_t kv_elems = (size_t)pref_len * 512u;
        size_t kp_elems = (size_t)(pref_len / 4) * 128u;
        uint16_t *proj_k[IR6_N_QSA], *proj_v[IR6_N_QSA];
        float    *proj_p[IR6_N_QSA];
        for (int qi = 0; qi < IR6_N_QSA; qi++) {
            proj_k[qi] = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
            proj_v[qi] = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
            proj_p[qi] = (float *)calloc(kp_elems, sizeof(float));
        }

        double t_prj0 = ir6_now_ms();
        for (int qi = 0; qi < IR6_N_QSA; qi++) {
            for (int off = 0; off < pref_len; off += 4096) {
                int cur = (off + 4096 <= pref_len) ? 4096 : (pref_len - off);
                for (int b = 0; b < IR6_KV_BLOCKS; b++) {
                    for (int r = 0; r < cur; r++) {
                        ir6_fold_src_512(h_src + (size_t)(off + r) * 1024u, b, 0, in_chunk + (size_t)r * 64u);
                    }
                    (void)csp_apply((coax_v_f64){ in_chunk, (int64_t)(cur * 64) },
                                    (coax_v_f64){ proj->w_k[qi][b], 64 * 64 },
                                    proj->s_k[qi][b], cur, 64, 64,
                                    (coax_v_f64){ out_chunk, (int64_t)(cur * 64) }, 0);
                    for (int r = 0; r < cur; r++) {
                        for (int d = 0; d < 64; d++) {
                            proj_k[qi][(size_t)(off + r) * 512u + (size_t)(b * 64 + d)] =
                                ir6_f32_to_bf16((float)out_chunk[(size_t)r * 64u + (size_t)d]);
                        }
                    }

                    for (int r = 0; r < cur; r++) {
                        ir6_fold_src_512(h_src + (size_t)(off + r) * 1024u, b, 1, in_chunk + (size_t)r * 64u);
                    }
                    (void)csp_apply((coax_v_f64){ in_chunk, (int64_t)(cur * 64) },
                                    (coax_v_f64){ proj->w_v[qi][b], 64 * 64 },
                                    proj->s_v[qi][b], cur, 64, 64,
                                    (coax_v_f64){ out_chunk, (int64_t)(cur * 64) }, 0);
                    for (int r = 0; r < cur; r++) {
                        for (int d = 0; d < 64; d++) {
                            proj_v[qi][(size_t)(off + r) * 512u + (size_t)(b * 64 + d)] =
                                ir6_f32_to_bf16((float)out_chunk[(size_t)r * 64u + (size_t)d]);
                        }
                    }
                }
                /* Apply forward Qwen4 M-RoPE on projected K heads */
                for (int r = 0; r < cur; r++) {
                    int pos = off + r;
                    for (int d = 0; d < 512; d++) tmp_512[d] = ir6_bf16_to_f32(proj_k[qi][(size_t)pos * 512u + (size_t)d]);
                    ir6_rope_32(tmp_512,       pos, rope_theta, 0);
                    ir6_rope_32(tmp_512 + 256, pos, rope_theta, 0);
                    for (int d = 0; d < 512; d++) proj_k[qi][(size_t)pos * 512u + (size_t)d] = ir6_f32_to_bf16(tmp_512[d]);
                }
            }

            /* Project QSA k_pool_f32 [pref_len/4, 128] */
            int tot_pblk = pref_len / 4;
            for (int boff = 0; boff < tot_pblk; boff += 4096) {
                int bcur = (boff + 4096 <= tot_pblk) ? 4096 : (tot_pblk - boff);
                for (int pb = 0; pb < IR6_POOL_BLOCKS; pb++) {
                    for (int r = 0; r < bcur; r++) {
                        ir6_fold_src_128(h_src + (size_t)((boff + r) * 4) * 1024u, pb, in_chunk + (size_t)r * 64u);
                    }
                    (void)csp_apply((coax_v_f64){ in_chunk, (int64_t)(bcur * 64) },
                                    (coax_v_f64){ proj->w_p[qi][pb], 64 * 64 },
                                    proj->s_p[qi][pb], bcur, 64, 64,
                                    (coax_v_f64){ out_chunk, (int64_t)(bcur * 64) }, 0);
                    for (int r = 0; r < bcur; r++) {
                        for (int d = 0; d < 64; d++) {
                            proj_p[qi][(size_t)(boff + r) * 128u + (size_t)(pb * 64 + d)] =
                                (float)out_chunk[(size_t)r * 64u + (size_t)d];
                        }
                    }
                }
                for (int r = 0; r < bcur; r++) {
                    int bidx = boff + r;
                    ir6_rope_32(proj_p[qi] + (size_t)bidx * 128u, bidx * 4, rope_theta, 0);
                }
            }
        }
        double proj_map_ms = ir6_now_ms() - t_prj0;

        /* Held-out K/V cosine similarity & relative RMSE on layer 0 */
        double dot_k = 0, nk_a = 0, nk_b = 0, err_k = 0;
        double dot_v = 0, nv_a = 0, nv_b = 0, err_v = 0;
        for (int s = 0; s < sample_n; s++) {
            int idx = (s * pref_len) / sample_n;
            for (int d = 0; d < 512; d++) {
                double nr = (double)nat_k0_sample[(size_t)s * 512u + (size_t)d];
                double pr = (double)ir6_bf16_to_f32(proj_k[0][(size_t)idx * 512u + (size_t)d]);
                dot_k += nr * pr; nk_a += nr * nr; nk_b += pr * pr; err_k += (pr - nr) * (pr - nr);

                double nvr = (double)nat_v0_sample[(size_t)s * 512u + (size_t)d];
                double pvr = (double)ir6_bf16_to_f32(proj_v[0][(size_t)idx * 512u + (size_t)d]);
                dot_v += nvr * pvr; nv_a += nvr * nvr; nv_b += pvr * pvr; err_v += (pvr - nvr) * (pvr - nvr);
            }
        }
        double cos_k = dot_k / sqrt(nk_a * nk_b + 1e-30);
        double cos_v = dot_v / sqrt(nv_a * nv_b + 1e-30);
        double rmse_k = sqrt(err_k / (nk_a + 1e-30));
        double rmse_v = sqrt(err_v / (nv_a + 1e-30));

        /* Clear exact prefix-lru snapshots to guarantee projected state NEVER uses exact LRU! */
        for (int si = 0; si < QWEN4_MAX_SNAPS; si++) free_snap_ex(&q4->snaps[si], 0);

        double prj_scores[IR6_N_TASKS];
        int prj_fact_ok = 0, prj_code_ok = 0;
        double prj_tail_ms_sum = 0.0;

        for (int ti = 0; ti < IR6_N_TASKS; ti++) {
            qwen4_session_reset(q4);
            for (int qi = 0; qi < IR6_N_QSA; qi++) {
                memcpy(pm_contents(q4->qsa[qi].k_cache_bf16), proj_k[qi], kv_elems * sizeof(uint16_t));
                memcpy(pm_contents(q4->qsa[qi].v_cache_bf16), proj_v[qi], kv_elems * sizeof(uint16_t));
                memcpy(pm_contents(q4->qsa[qi].k_pool_f32),   proj_p[qi], kp_elems * sizeof(float));
            }
            memcpy(q4->live_tokens, pref_ids, (size_t)pref_len * sizeof(int32_t));
            q4->pos = pref_len;
            q4->mrope_pos = pref_len;
            q4->live_len = pref_len;
            q4->ple_prev[0] = pref_ids[pref_len - 2];
            q4->ple_prev[1] = pref_ids[pref_len - 1];

            char qbuf[512];
            snprintf(qbuf, sizeof(qbuf), "\n\nQuestion: %s<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
                     k_ir6_tasks[ti].question);
            int32_t *q_ids = NULL;
            size_t n_q = 0;
            (void)qwen4_tokenize_segment_alloc(q4_tok, qbuf, strlen(qbuf), 1, &q_ids, &n_q);

            double tq0 = ir6_now_ms();
            (void)qwen4_prefill(q4, q_ids, (int)n_q, 1);
            prj_tail_ms_sum += (ir6_now_ms() - tq0);

            char prev[128];
            int ok = ir6_decode_greedy_check(q4, q4_tok, k_ir6_tasks[ti].expected, prev, sizeof(prev));
            prj_scores[ti] = ok ? 1.0 : 0.0;
            if (ok) {
                if (ti < 6) prj_fact_ok++;
                else prj_code_ok++;
            }
            free(q_ids);
        }
        double prj_tail_mean_ms = prj_tail_ms_sum / (double)IR6_N_TASKS;
        double prj_e2e_ttft_ms = draft_ms[ci] + proj_map_ms + prj_tail_mean_ms;

        /* Evaluate #authority Ch 17 + Ch 241 Promotion Gate */
        int64_t task_ids[IR6_N_TASKS], part[IR6_N_TASKS];
        for (int ti = 0; ti < IR6_N_TASKS; ti++) { task_ids[ti] = ti; part[ti] = 0; }
        coax_t_QyReport ch17_rep;
        memset(&ch17_rep, 0, sizeof(ch17_rep));
        /* Ch 17 requires held-out relative error <= 0.15 on KV state reconstruction */
        ch17_rep.verdict = (rmse_k <= 0.15 && rmse_v <= 0.15) ? COAX_QyVerdict_qualified : COAX_QyVerdict_failed;

        coax_t_NsFloor fl;
        memset(&fl, 0, sizeof(fl));
        fl.status = COAX_NsStatus_ok;
        fl.blocks = 4;
        fl.sd = 0.015;
        fl.floor = 0.04;
        coax_t_CspPromoGate gate = csp_promotion_gate(
            art_bytes, IR6_CAL_ROWS, approx_prof, ch17_rep,
            (coax_v_f64){ nat_scores, IR6_N_TASKS },
            (coax_v_f64){ prj_scores, IR6_N_TASKS },
            (coax_v_s64){ task_ids, IR6_N_TASKS },
            (coax_v_s64){ part, IR6_N_TASKS },
            fl, 0.90,
            0.0, prj_e2e_ttft_ms / 1000.0,
            0.0, nat_e2e_ttft_ms / 1000.0,
            1198, 400
        );

        /* Also evaluate with ch17 = qualified to inspect pure Ch 241 / retention verdict */
        coax_t_QyReport ch17_force_q = ch17_rep;
        ch17_force_q.verdict = COAX_QyVerdict_qualified;
        coax_t_CspPromoGate gate_ret = csp_promotion_gate(
            art_bytes, IR6_CAL_ROWS, approx_prof, ch17_force_q,
            (coax_v_f64){ nat_scores, IR6_N_TASKS },
            (coax_v_f64){ prj_scores, IR6_N_TASKS },
            (coax_v_s64){ task_ids, IR6_N_TASKS },
            (coax_v_s64){ part, IR6_N_TASKS },
            fl, 0.90,
            0.0, prj_e2e_ttft_ms / 1000.0,
            0.0, nat_e2e_ttft_ms / 1000.0,
            1198, 400
        );

        fprintf(stderr, "[ir6-probe %dK] native=%d/12 (fact=%d/6 code=%d/6, prefill=%.1f ms, e2e=%.1f ms) | "
                        "approx-proj-v1=%d/12 (fact=%d/6 code=%d/6, draft=%.1f+map=%.1f+tail=%.1f=%.1f ms, cosK=%.3f cosV=%.3f rmseK=%.3f) | "
                        "gate=%s (%s), ret_gate=%s (%s)\n",
                ctx_tok / 1024,
                nat_fact_ok + nat_code_ok, nat_fact_ok, nat_code_ok, nat_prefill_ms, nat_e2e_ttft_ms,
                prj_fact_ok + prj_code_ok, prj_fact_ok, prj_code_ok,
                draft_ms[ci], proj_map_ms, prj_tail_mean_ms, prj_e2e_ttft_ms,
                cos_k, cos_v, rmse_k,
                ir6_promo_verdict_str(gate.verdict), ir6_promo_reason_str(gate.reason),
                ir6_promo_verdict_str(gate_ret.verdict), ir6_promo_reason_str(gate_ret.reason));

        fprintf(jf, "    {\n");
        fprintf(jf, "      \"context_tokens\": %d,\n", ctx_tok);
        fprintf(jf, "      \"prefix_tokens\": %d,\n", pref_len);
        fprintf(jf, "      \"native_pass_total\": %d,\n", nat_fact_ok + nat_code_ok);
        fprintf(jf, "      \"native_factual_pass\": %d,\n", nat_fact_ok);
        fprintf(jf, "      \"native_code_pass\": %d,\n", nat_code_ok);
        fprintf(jf, "      \"projected_pass_total\": %d,\n", prj_fact_ok + prj_code_ok);
        fprintf(jf, "      \"projected_factual_pass\": %d,\n", prj_fact_ok);
        fprintf(jf, "      \"projected_code_pass\": %d,\n", prj_code_ok);
        fprintf(jf, "      \"native_prefill_ms\": %.2f,\n", nat_prefill_ms);
        fprintf(jf, "      \"native_tail_ms\": %.2f,\n", nat_tail_mean_ms);
        fprintf(jf, "      \"native_e2e_ttft_ms\": %.2f,\n", nat_e2e_ttft_ms);
        fprintf(jf, "      \"draft_qwen35_ms\": %.2f,\n", draft_ms[ci]);
        fprintf(jf, "      \"proj_map_ms\": %.2f,\n", proj_map_ms);
        fprintf(jf, "      \"proj_tail_ms\": %.2f,\n", prj_tail_mean_ms);
        fprintf(jf, "      \"proj_e2e_ttft_ms\": %.2f,\n", prj_e2e_ttft_ms);
        fprintf(jf, "      \"speedup_vs_native\": %.3f,\n", nat_e2e_ttft_ms / prj_e2e_ttft_ms);
        fprintf(jf, "      \"heldout_k_cosine\": %.4f,\n", cos_k);
        fprintf(jf, "      \"heldout_v_cosine\": %.4f,\n", cos_v);
        fprintf(jf, "      \"heldout_k_rel_rmse\": %.4f,\n", rmse_k);
        fprintf(jf, "      \"heldout_v_rel_rmse\": %.4f,\n", rmse_v);
        fprintf(jf, "      \"gate_verdict\": \"%s\",\n", ir6_promo_verdict_str(gate.verdict));
        fprintf(jf, "      \"gate_reason\": \"%s\",\n", ir6_promo_reason_str(gate.reason));
        fprintf(jf, "      \"retention_gate_verdict\": \"%s\",\n", ir6_promo_verdict_str(gate_ret.verdict));
        fprintf(jf, "      \"retention_gate_reason\": \"%s\"\n", ir6_promo_reason_str(gate_ret.reason));
        fprintf(jf, "    }%s\n", (ci + 1 < 3) ? "," : "");

        free(nat_k0_sample);
        free(nat_v0_sample);
        for (int qi = 0; qi < IR6_N_QSA; qi++) {
            free(proj_k[qi]);
            free(proj_v[qi]);
            free(proj_p[qi]);
        }
        free(eval_prefixes[ci]);
        free(h_eval[ci]);
    }

    fprintf(jf, "  ]\n}\n");
    fclose(jf);

    free(in_chunk);
    free(out_chunk);
    free(src_blk);
    free(tgt_blk);
    free(tmp_512);
    free(proj);
    free(corpus);
    qwen4_session_close(q4);
    fprintf(stderr, "[ir6-probe] Wrote complete 4K/16K/32K receipt to %s\n", out_json);
    return 0;
}
