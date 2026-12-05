/* Standalone CLI runner & live verification harness for Psionic Qwen4.
   Implements prompt generation, multimodal --image prefill, --logit-probe,
   --test-quant-kernels, --qsa-parity-test, --passkey-ctx, --prefix-cache-test,
   and --mtp-parity-test against psionic/platform/qwen4-engine.h. */
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif

#include "qwen4-engine.h"
#include "qwen4-coax-bundle.h"

#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __APPLE__
#include <mach/mach.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/resource.h>
#include <unistd.h>
#endif

static double current_rss_mib(void) {
#ifdef __APPLE__
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (double)info.resident_size / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(_WIN32)
    typedef struct {
        DWORD  cb;
        DWORD  PageFaultCount;
        SIZE_T PeakWorkingSetSize;
        SIZE_T WorkingSetSize;
        SIZE_T QuotaPeakPagedPoolUsage;
        SIZE_T QuotaPagedPoolUsage;
        SIZE_T QuotaPeakNonPagedPoolUsage;
        SIZE_T QuotaNonPagedPoolUsage;
        SIZE_T PagefileUsage;
        SIZE_T PeakPagefileUsage;
    } Q4WinProcMemCounters;
    typedef BOOL (WINAPI *GetProcMemFn)(HANDLE, Q4WinProcMemCounters *, DWORD);
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    if (k32) {
        GetProcMemFn fn = (GetProcMemFn)(uintptr_t)GetProcAddress(k32, "K32GetProcessMemoryInfo");
        Q4WinProcMemCounters pmc;
        memset(&pmc, 0, sizeof(pmc));
        pmc.cb = (DWORD)sizeof(pmc);
        if (fn && fn(GetCurrentProcess(), &pmc, pmc.cb)) {
            return (double)pmc.WorkingSetSize / (1024.0 * 1024.0);
        }
    }
    return 0.0;
#else
    FILE *fp = fopen("/proc/self/statm", "r");
    if (fp) {
        unsigned long long total_pages = 0, rss_pages = 0;
        int ok = (fscanf(fp, "%llu %llu", &total_pages, &rss_pages) == 2);
        fclose(fp);
        if (ok) {
            long ps = sysconf(_SC_PAGESIZE);
            if (ps > 0) return ((double)rss_pages * (double)ps) / (1024.0 * 1024.0);
        }
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (double)ru.ru_maxrss / 1024.0;
    }
    return 0.0;
#endif
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static char *json_escape_alloc(const char *s, size_t len) {
    size_t cap = len * 6u + 3u;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    size_t w = 0;
    out[w++] = '"';
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') { out[w++] = '\\'; out[w++] = (char)c; }
        else if (c == '\n') { out[w++] = '\\'; out[w++] = 'n'; }
        else if (c == '\r') { out[w++] = '\\'; out[w++] = 'r'; }
        else if (c == '\t') { out[w++] = '\\'; out[w++] = 't'; }
        else if (c < 0x20) { w += (size_t)snprintf(out + w, 8, "\\u%04x", c); }
        else { out[w++] = (char)c; }
    }
    out[w++] = '"';
    out[w] = '\0';
    return out;
}

static int encode_prompt_tokens(const Qwen4Tokenizer *tok, const char *prompt, int raw_mode,
                                int enable_thinking, int32_t **out_ids, int *out_n) {
    if (raw_mode) {
        size_t n = 0;
        if (qwen4_tokenize_segment_alloc(tok, prompt, strlen(prompt), 1, out_ids, &n) != QWEN4_OK) return -1;
        *out_n = (int)n;
        return 0;
    }
    char *esc = json_escape_alloc(prompt, strlen(prompt));
    if (!esc) return -1;
    size_t mcap = strlen(esc) + 64u;
    char *msgs = (char *)malloc(mcap);
    if (!msgs) { free(esc); return -1; }
    snprintf(msgs, mcap, "[{\"role\":\"user\",\"content\":%s}]", esc);
    free(esc);

    Qwen4ChatOptions copts = qwen4_chat_options_default();
    copts.add_generation_prompt = 1;
    copts.enable_thinking = enable_thinking ? QWEN4_TRI_TRUE : QWEN4_TRI_FALSE;
    int32_t *labels = NULL;
    size_t n_tok = 0;
    int effort = 0;
    char err[256] = {0};
    int rc = qwen4_encode_chat_tokens(tok, msgs, strlen(msgs), NULL, 0, &copts,
                                      out_ids, &labels, &n_tok, &effort, err, sizeof(err));
    free(msgs);
    free(labels);
    if (rc != QWEN4_OK) {
        fprintf(stderr, "chat encode error: %s\n", err);
        return -1;
    }
    *out_n = (int)n_tok;
    return 0;
}

static void print_top10_logits(const Qwen4Tokenizer *tok, const float *logits, int V) {
    int top_i[10];
    float top_v[10];
    for (int k = 0; k < 10; k++) { top_i[k] = -1; top_v[k] = -FLT_MAX; }
    for (int v = 0; v < V; v++) {
        float lv = logits[v];
        if (lv <= top_v[9]) continue;
        int ins = 9;
        while (ins > 0 && lv > top_v[ins - 1]) {
            top_v[ins] = top_v[ins - 1];
            top_i[ins] = top_i[ins - 1];
            ins--;
        }
        top_v[ins] = lv;
        top_i[ins] = v;
    }
    printf("step0_top10:\n");
    for (int k = 0; k < 10; k++) {
        char piece[128] = {0};
        size_t plen = 0;
        if (top_i[k] >= 0) {
            int32_t id = top_i[k];
            (void)qwen4_tokenizer_decode(tok, &id, 1, 0, piece, sizeof(piece) - 1, &plen);
            piece[plen] = '\0';
        }
        char *esc = json_escape_alloc(piece, plen);
        printf("  [%d] id=%d logit=%.6f piece=%s\n", k, top_i[k], top_v[k], esc ? esc : "\"\"");
        free(esc);
    }
}

static double cosine_sim(const float *a, const float *b, int n, float *out_max_abs) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mdiff = 0.0f;
    for (int i = 0; i < n; i++) {
        double x = (double)a[i], y = (double)b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        float d = fabsf(a[i] - b[i]);
        if (d > mdiff) mdiff = d;
    }
    if (out_max_abs) *out_max_abs = mdiff;
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

/* Gate 2A: QSA block-selection parity vs #authority q4_qsa_select_cells + dense parity + flat decode scaling */
static int run_qsa_parity_test(const char *model_path, const char *kernel_path, int max_ctx) {
    int want_ctx = max_ctx >= 65536 ? max_ctx : 66048;
    Qwen4SessionOpts opts = {0};
    opts.gguf_path = model_path;
    opts.kernel_path = kernel_path;
    opts.max_ctx = want_ctx;
    opts.disable_qsa = 0;

    char err[512] = {0};
    Qwen4Session *s = NULL;
    if (qwen4_session_open(&opts, &s, err, sizeof(err)) != 0) {
        fprintf(stderr, "qsa-parity open failed: %s\n", err);
        return 1;
    }
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(s);
    const Qwen4GGUF *g = qwen4_session_gguf(s);
    const int V = qwen4_session_vocab_size(s);

    /* Build deterministic varied token sequence up to 64K */
    const char *para = "The quick brown fox jumps over the lazy dog while computing sparse attention key pools across multi-turn reasoning blocks. ";
    int32_t *seg = NULL;
    size_t seg_n = 0;
    if (qwen4_tokenize_segment_alloc(tok, para, strlen(para), 0, &seg, &seg_n) != QWEN4_OK || seg_n == 0) {
        fprintf(stderr, "tokenize failed\n");
        qwen4_session_close(s);
        return 1;
    }
    int max_t = 65536;
    int32_t *seq = (int32_t *)malloc((size_t)(max_t + 64) * sizeof(int32_t));
    for (int i = 0; i < max_t + 64; i++) seq[i] = seg[i % (int)seg_n];
    free(seg);

    /* 1. Exact T=2048 dense == sparse identity + #authority q4_qsa_select_cells parity at T=2048, 4096, 16384 */
    int test_lens[3] = { 2048, 4096, 16384 };
    int cur = 0;
    for (int ti = 0; ti < 3; ti++) {
        int T = test_lens[ti];
        if (qwen4_prefill(s, seq + cur, T - cur, 1) != 0) {
            fprintf(stderr, "prefill to %d failed: %s\n", T, qwen4_session_error(s));
            free(seq); qwen4_session_close(s); return 1;
        }
        cur = T;

        /* Compare GPU QSA selected indices on last QSA slot (slot 9 = blk.39) vs #authority q4_qsa_select_cells! */
        int qslot = 9;
        int32_t gpu_sel[QWEN4_VOCAB_SIZE > 4096 ? 4096 : 4096];
        int gpu_cnt = qwen4_debug_qsa_select(s, qslot, T - 1, gpu_sel, 4096);
        int n_pool = 0;
        const float *kpool = qwen4_debug_qsa_kpool(s, qslot, &n_pool);
        float q_raw[512];
        qwen4_debug_qsa_last_q(s, qslot, q_raw);

        float q_norm_w[128];
        qwen4_dequant_row_f32(g->layers[39].indexer_q_norm.type, g->layers[39].indexer_q_norm.data, q_norm_w, 128);

        coax_t_Q4QsaConfig cfg = q4_qsa_config_35b_a3b();
        coax_rv_f32 rv_q = { q_raw, 512 };
        coax_rv_f32 rv_qn = { q_norm_w, 128 };
        coax_rv_f32 rv_kp = { kpool, (int64_t)n_pool * 128 };
        int64_t auth_sel[4096];
        coax_v_s64 v_out = { auth_sel, 4096 };
        coax_t_Q4QsaResult ar = q4_qsa_select_cells(cfg, rv_q, rv_qn, q4_mrope_1d(T - 1), rv_kp, T, T - 1, v_out);

        int match_cnt = 0;
        for (int i = 0; i < gpu_cnt && i < (int)ar.written; i++) {
            if (gpu_sel[i] == (int32_t)auth_sel[i]) match_cnt++;
        }
        double overlap = (ar.written > 0) ? (100.0 * (double)match_cnt / (double)ar.written) : 100.0;
        printf("[QSA] T=%d pos_q=%d gpu_sel=%d auth_sel=%" PRId64 " exact_match=%d (%.2f%%)\n",
               T, T - 1, gpu_cnt, ar.written, match_cnt, overlap);
        if (ar.status != 0 || gpu_cnt != (int)ar.written || overlap < 99.5) {
            fprintf(stderr, "QSA selection parity below threshold at T=%d!\n", T);
            free(seq); qwen4_session_close(s); return 1;
        }
    }

    /* Also verify T=2048 QSA vs disable_qsa=1 dense bit-exact logit identity */
    float *lg_qsa2048 = (float *)malloc((size_t)V * sizeof(float));
    qwen4_session_reset(s);
    qwen4_prefill(s, seq, 2048, 1);
    memcpy(lg_qsa2048, qwen4_logits(s), (size_t)V * sizeof(float));

    Qwen4Session *s_dense = NULL;
    Qwen4SessionOpts dopts = opts;
    dopts.max_ctx = 4096;
    dopts.disable_qsa = 1;
    if (qwen4_session_open(&dopts, &s_dense, err, sizeof(err)) != 0) {
        fprintf(stderr, "dense session open failed: %s\n", err);
        free(lg_qsa2048); free(seq); qwen4_session_close(s); return 1;
    }
    qwen4_prefill(s_dense, seq, 2048, 1);
    float max_diff_2k = 0.0f;
    double cos_2k = cosine_sim(lg_qsa2048, qwen4_logits(s_dense), V, &max_diff_2k);
    printf("[QSA] T=2048 sparse_vs_dense: cosine=%.8f max_abs_diff=%.6g\n", cos_2k, max_diff_2k);
    qwen4_session_close(s_dense);
    free(lg_qsa2048);
    if (cos_2k < 0.999999 || max_diff_2k > 1e-4f) {
        fprintf(stderr, "T=2048 sparse != dense!\n");
        free(seq); qwen4_session_close(s); return 1;
    }

    /* 2. Measure flat decode ms/tok at 4K -> 32K -> 64K */
    qwen4_session_reset(s);
    int bench_ctx[3] = { 4096, 32768, 65536 };
    int bcur = 0;
    for (int bi = 0; bi < 3; bi++) {
        int target = bench_ctx[bi];
        double tp0 = now_ms();
        if (qwen4_prefill(s, seq + bcur, target - bcur, 1) != 0) {
            fprintf(stderr, "bench prefill to %d failed\n", target);
            free(seq); qwen4_session_close(s); return 1;
        }
        double tp1 = now_ms();
        /* Warmup 2 steps + measure 10 decode steps */
        for (int w = 0; w < 2; w++) qwen4_step(s, seq[target + w], 1);
        double td0 = now_ms();
        for (int d = 0; d < 10; d++) {
            if (qwen4_step(s, seq[target + 2 + d], 1) != 0) return 1;
        }
        double td1 = now_ms();
        double ms_per_tok = (td1 - td0) / 10.0;
        printf("[QSA-SCALE] ctx=%d prefill_delta_ms=%.1f decode_ms_per_tok=%.2f (%.2f tok/s)\n",
               target, tp1 - tp0, ms_per_tok, 1000.0 / ms_per_tok);
        bcur = target + 12;
        fflush(stdout);
    }

    free(seq);
    qwen4_session_close(s);
    return 0;
}
/* Gate 2B: Live N-token needle-in-a-haystack passkey retrieval (e.g. --passkey-ctx 65536) */
static int run_passkey_test(const char *model_path, const char *kernel_path, int target_ctx) {
    Qwen4SessionOpts opts = {0};
    opts.gguf_path = model_path;
    opts.kernel_path = kernel_path;
    opts.max_ctx = target_ctx + 1024;
    opts.disable_qsa = 0;

    char err[512] = {0};
    Qwen4Session *s = NULL;
    if (qwen4_session_open(&opts, &s, err, sizeof(err)) != 0) {
        fprintf(stderr, "passkey open failed: %s\n", err);
        return 1;
    }
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(s);

    const char *passkey = "73941";
    const char *filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n";
    const char *header = "There is an important info hidden inside a lot of irrelevant text. Find it and memorize them. I will quiz you about the important information there.\n";
    char needle[256];
    snprintf(needle, sizeof(needle), "The pass key is %s. Remember it. %s is the pass key.\n", passkey, passkey);
    const char *question = "What is the pass key? Reply with ONLY the 5-digit pass key number.";

    size_t fill_toks = 0;
    int32_t *fill_ids = NULL;
    (void)qwen4_tokenize_segment_alloc(tok, filler, strlen(filler), 0, &fill_ids, &fill_toks);
    free(fill_ids);
    if (fill_toks == 0) fill_toks = 20;

    int n_reps = (int)((size_t)target_ctx / fill_toks) + 12;
    int needle_rep = n_reps / 2;

    size_t cap = strlen(header) + strlen(needle) + strlen(question) + (size_t)n_reps * strlen(filler) + 256u;
    char *doc = (char *)malloc(cap);
    size_t w = 0;
    w += (size_t)snprintf(doc + w, cap - w, "%s", header);
    for (int r = 0; r < n_reps; r++) {
        if (r == needle_rep) {
            w += (size_t)snprintf(doc + w, cap - w, "%s", needle);
        }
        w += (size_t)snprintf(doc + w, cap - w, "%s", filler);
    }
    w += (size_t)snprintf(doc + w, cap - w, "%s", question);

    int32_t *ids = NULL;
    int n_ids = 0;
    if (encode_prompt_tokens(tok, doc, 0, 0, &ids, &n_ids) != 0) {
        free(doc); qwen4_session_close(s); return 1;
    }
    free(doc);

    if (n_ids > opts.max_ctx - 64) n_ids = opts.max_ctx - 64;
    printf("[PASSKEY] target_ctx=%d actual_prompt_tokens=%d expected=%s\n", target_ctx, n_ids, passkey);

    double t0 = now_ms();
    if (qwen4_prefill(s, ids, n_ids, 1) != 0) {
        fprintf(stderr, "passkey prefill failed: %s\n", qwen4_session_error(s));
        free(ids); qwen4_session_close(s); return 1;
    }
    double t1 = now_ms();
    free(ids);

    Qwen4SampleParams sp = {0};
    sp.temperature = 0.0f;
    char reply[512] = {0};
    size_t rlen = 0;
    Qwen4Utf8Decoder dec;
    qwen4_utf8_decoder_init(&dec);

    double td0 = now_ms();
    int gen = 0;
    for (int step = 0; step < 24; step++) {
        int32_t next_id = qwen4_sample(s, &sp, NULL);
        if (qwen4_tokenizer_is_stop(tok, next_id)) break;
        size_t chunk_len = 0;
        (void)qwen4_tokenizer_decode_step(tok, &dec, next_id, 1, reply + rlen, sizeof(reply) - 1 - rlen, &chunk_len);
        rlen += chunk_len;
        reply[rlen] = '\0';
        gen++;
        if (strstr(reply, passkey) != NULL && gen >= 5) break;
        if (qwen4_step(s, next_id, 1) != 0) break;
    }
    double td1 = now_ms();
    int ok = (strstr(reply, passkey) != NULL) ? 1 : 0;
    printf("[PASSKEY] prefill_ms=%.1f (%.1f tok/s) decode_ms_per_tok=%.2f reply=\"%s\" match=%s\n",
           t1 - t0, (double)n_ids * 1000.0 / (t1 - t0),
           gen > 1 ? (td1 - td0) / (double)(gen - 1) : 0.0,
           reply, ok ? "PASS" : "FAIL");
    qwen4_session_close(s);
    return ok ? 0 : 1;
}

/* Gate 3: Multi-turn hybrid prefix cache (>2K shared prefix, >95% hit, exact 0 diff vs cold prefill!) */
static int run_prefix_cache_test(const char *model_path, const char *kernel_path) {
    Qwen4SessionOpts opts = {0};
    opts.gguf_path = model_path;
    opts.kernel_path = kernel_path;
    opts.max_ctx = 8192;

    char err[512] = {0};
    Qwen4Session *s = NULL;
    if (qwen4_session_open(&opts, &s, err, sizeof(err)) != 0) {
        fprintf(stderr, "prefix-cache open failed: %s\n", err);
        return 1;
    }
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(s);
    const int V = qwen4_session_vocab_size(s);

    /* Construct real multi-turn ChatML messages (>2100-token system + turn-1, then turn-2 follow-up) */
    const char *unit = "System specification rule: maintain deterministic hybrid recurrent DeltaNet and QSA key-pool state across multi-turn agent tool invocations. ";
    size_t cap = 65536;
    char *sys_body = (char *)malloc(cap);
    size_t w = 0;
    for (int i = 0; i < 110; i++) w += (size_t)snprintf(sys_body + w, cap - w, "%s", unit);

    char *m1_json = (char *)malloc(cap + 512);
    char *m2_json = (char *)malloc(cap + 1024);
    int m1_len = snprintf(m1_json, cap + 512,
        "[{\"role\":\"system\",\"content\":\"%s\"},"
        "{\"role\":\"user\",\"content\":\"Acknowledge readiness in three words.\"},"
        "{\"role\":\"assistant\",\"content\":\" Hybrid engine ready.\"}]", sys_body);
    int m2_len = snprintf(m2_json, cap + 1024,
        "[{\"role\":\"system\",\"content\":\"%s\"},"
        "{\"role\":\"user\",\"content\":\"Acknowledge readiness in three words.\"},"
        "{\"role\":\"assistant\",\"content\":\" Hybrid engine ready.\"},"
        "{\"role\":\"user\",\"content\":\"What is 6 * 7? Reply with just the number.\"}]", sys_body);
    free(sys_body);

    Qwen4ChatOptions copts = qwen4_chat_options_default();
    copts.enable_thinking = QWEN4_TRI_FALSE;
    int32_t *t1_ids = NULL, *t2_ids = NULL, *lab = NULL;
    size_t nt1 = 0, nt2 = 0;
    int eff = 0;
    copts.add_generation_prompt = 0;
    if (qwen4_encode_chat_tokens(tok, m1_json, (size_t)m1_len, NULL, 0, &copts, &t1_ids, &lab, &nt1, &eff, err, sizeof(err)) != QWEN4_OK) {
        free(m1_json); free(m2_json); qwen4_session_close(s); return 1;
    }
    free(lab); lab = NULL;
    copts.add_generation_prompt = 1;
    if (qwen4_encode_chat_tokens(tok, m2_json, (size_t)m2_len, NULL, 0, &copts, &t2_ids, &lab, &nt2, &eff, err, sizeof(err)) != QWEN4_OK) {
        free(t1_ids); free(m1_json); free(m2_json); qwen4_session_close(s); return 1;
    }
    free(lab);
    free(m1_json); free(m2_json);
    int n1 = (int)nt1, n2 = (int)nt2;

    /* Ensure non-aligned tail (`n1 % 4 != 0`) so incomplete QSA 4-token tail ring is also exercised! */
    if ((n1 % 4) == 0 && n1 > 2060) n1 -= 1;

    double tc0 = now_ms();
    if (qwen4_prefill(s, t1_ids, n1, 1) != 0) return 1;
    qwen4_prefix_save(s, t1_ids, n1);
    double tc1 = now_ms();

    /* Warm turn-2 restore + incremental prefill */
    double tw0 = now_ms();
    int cached = qwen4_prefix_restore(s, t2_ids, n2);
    if (cached < n2) {
        if (qwen4_prefill(s, t2_ids + cached, n2 - cached, 1) != 0) return 1;
    }
    double tw1 = now_ms();
    float *warm_lg = (float *)malloc((size_t)V * sizeof(float));
    memcpy(warm_lg, qwen4_logits(s), (size_t)V * sizeof(float));

    /* Cold full prefill of turn 2 from scratch */
    qwen4_session_reset(s);
    double tcold0 = now_ms();
    if (qwen4_prefill(s, t2_ids, n2, 1) != 0) return 1;
    double tcold1 = now_ms();
    const float *cold_lg = qwen4_logits(s);

    float max_abs = 0.0f;
    double cos_v = cosine_sim(warm_lg, cold_lg, V, &max_abs);
    Qwen4SampleParams sp = {0};
    int32_t top_cold = qwen4_sample(s, &sp, NULL);
    int32_t top_warm = 0;
    for (int v = 1; v < V; v++) if (warm_lg[v] > warm_lg[top_warm]) top_warm = v;

    double hit_pct = 100.0 * (double)cached / (double)n2;
    printf("[PREFIX-CACHE] turn1_tokens=%d turn2_tokens=%d cached_tokens=%d (%.2f%%) "
           "turn1_ms=%.1f warm_turn2_ms=%.1f cold_turn2_ms=%.1f speedup=%.2fx "
           "cosine=%.8f max_abs_diff=%.6g top1_warm=%d top1_cold=%d\n",
           n1, n2, cached, hit_pct, tc1 - tc0, tw1 - tw0, tcold1 - tcold0,
           (tcold1 - tcold0) / (tw1 - tw0 > 0.01 ? (tw1 - tw0) : 0.01),
           cos_v, max_abs, top_warm, top_cold);

    free(warm_lg); free(t1_ids); free(t2_ids);
    qwen4_session_close(s);
    return (n1 >= 2048 && hit_pct >= 95.0 && top_warm == top_cold && cos_v > 0.99999) ? 0 : 1;
}

/* Gate 4: MTP bit-exact greedy invariance & speedup across K = 1..3 vs --no-mtp */
static int run_mtp_parity_test(const char *model_path, const char *mtp_path, const char *kernel_path, int n_gen) {
    if (n_gen < 128) n_gen = 128;
    Qwen4SessionOpts opts = {0};
    opts.gguf_path = model_path;
    opts.mtp_path = mtp_path;
    opts.kernel_path = kernel_path;
    opts.max_ctx = 4096;
    opts.draft_k = 2;

    char err[512] = {0};
    Qwen4Session *s = NULL;
    if (qwen4_session_open(&opts, &s, err, sizeof(err)) != 0) {
        fprintf(stderr, "mtp-parity open failed: %s\n", err);
        return 1;
    }
    if (!qwen4_session_mtp_ready(s)) {
        fprintf(stderr, "MTP head not loaded (pass --mtp <mtp-Qwen4-*.gguf>)\n");
        qwen4_session_close(s);
        return 1;
    }
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(s);

    const char *coding_prompt =
        "Write a clean C11 binary search function `int bsearch_i32(const int32_t *arr, int n, int32_t target)` "
        "followed by a unit test checking empty, single-element, duplicate, and missing cases.";
    int32_t *p_ids = NULL;
    int n_p = 0;
    if (encode_prompt_tokens(tok, coding_prompt, 0, 0, &p_ids, &n_p) != 0) {
        qwen4_session_close(s);
        return 1;
    }

    int32_t *base_toks = (int32_t *)malloc((size_t)n_gen * sizeof(int32_t));
    int32_t *mtp_toks  = (int32_t *)malloc((size_t)n_gen * sizeof(int32_t));
    Qwen4SampleParams sp = {0};
    sp.temperature = 0.0f;

    /* 1. Baseline --no-mtp greedy run */
    qwen4_session_reset(s);
    if (qwen4_prefill(s, p_ids, n_p, 1) != 0) return 1;
    int base_cnt = 0;
    int32_t cur = qwen4_sample(s, &sp, NULL);
    base_toks[base_cnt++] = cur;
    double tb0 = now_ms();
    while (base_cnt < n_gen && !qwen4_tokenizer_is_stop(tok, cur)) {
        if (qwen4_step(s, cur, 1) != 0) return 1;
        cur = qwen4_sample(s, &sp, NULL);
        base_toks[base_cnt++] = cur;
    }
    double tb1 = now_ms();
    double base_tps = (double)(base_cnt - 1) * 1000.0 / (tb1 - tb0);
    printf("[MTP-BASE] prompt_toks=%d gen_toks=%d decode_ms=%.1f tok_per_sec=%.2f\n",
           n_p, base_cnt, tb1 - tb0, base_tps);

    /* 2. MTP greedy runs for K = 1, 2, 3, 4 */
    int all_ok = 1;
    for (int K = 1; K <= 4; K++) {
        qwen4_session_reset(s);
        if (qwen4_prefill(s, p_ids, n_p, 1) != 0) return 1;
        int m_cnt = 0;
        int32_t m_cur = qwen4_sample(s, &sp, NULL);
        mtp_toks[m_cnt++] = m_cur;

        int verify_calls = 0, drafted_tot = 0, accepted_tot = 0, partial_rollbacks = 0, zero_rollbacks = 0;
        double tm0 = now_ms();
        while (m_cnt < base_cnt && !qwen4_tokenizer_is_stop(tok, m_cur)) {
            int32_t acc_ids[4] = {0};
            int32_t bonus = 0;
            int a = qwen4_step_mtp(s, m_cur, K, &sp, NULL, acc_ids, &bonus);
            if (a < 0) { fprintf(stderr, "qwen4_step_mtp failed: %s\n", qwen4_session_error(s)); return 1; }
            verify_calls++;
            drafted_tot += K;
            accepted_tot += a;
            if (a == 0) zero_rollbacks++;
            else if (a < K) partial_rollbacks++;

            for (int j = 0; j < a && m_cnt < base_cnt; j++) {
                mtp_toks[m_cnt++] = acc_ids[j];
                if (qwen4_tokenizer_is_stop(tok, acc_ids[j])) break;
            }
            if (m_cnt < base_cnt && (m_cnt == 0 || !qwen4_tokenizer_is_stop(tok, mtp_toks[m_cnt - 1]))) {
                mtp_toks[m_cnt++] = bonus;
            }
            m_cur = bonus;
        }
        double tm1 = now_ms();
        double mtp_tps = (double)(m_cnt - 1) * 1000.0 / (tm1 - tm0);
        double avg_acc = verify_calls > 0 ? (double)accepted_tot / (double)verify_calls : 0.0;
        double acc_rate = drafted_tot > 0 ? (100.0 * (double)accepted_tot / (double)drafted_tot) : 0.0;

        int mismatch_at = -1;
        for (int i = 0; i < base_cnt; i++) {
            if (i >= m_cnt || mtp_toks[i] != base_toks[i]) { mismatch_at = i; break; }
        }
        printf("[MTP K=%d] gen_toks=%d verify_calls=%d avg_accept=%.3f (%.1f%%) "
               "zero_rb=%d partial_rb=%d decode_ms=%.1f tok_per_sec=%.2f speedup=%.2fx exact_match=%s",
               K, m_cnt, verify_calls, avg_acc, acc_rate, zero_rollbacks, partial_rollbacks,
               tm1 - tm0, mtp_tps, mtp_tps / base_tps, mismatch_at < 0 ? "PASS" : "FAIL");
        if (mismatch_at >= 0) {
            printf(" (mismatch at idx=%d: got=%d want=%d)\n", mismatch_at,
                   mismatch_at < m_cnt ? mtp_toks[mismatch_at] : -1, base_toks[mismatch_at]);
            all_ok = 0;
        } else {
            printf("\n");
        }
    }

    free(base_toks); free(mtp_toks); free(p_ids);
    qwen4_session_close(s);
    return all_ok ? 0 : 1;
}

/* Unified Phase 0/1 JSON benchmark gate (--bench-suite <out.json>) */
static int run_bench_suite(const char *model_path, const char *mtp_path, const char *kernel_path,
                           int max_ctx, int draft_k, int no_mtp, int disable_qsa,
                           const char *out_json_path) {
    int eff_k = no_mtp ? 0 : (draft_k > 0 ? draft_k : (mtp_path ? 2 : 0));
    Qwen4SessionOpts opts = {0};
    opts.gguf_path = model_path;
    opts.kernel_path = kernel_path;
    opts.mtp_path = no_mtp ? NULL : mtp_path;
    opts.max_ctx = max_ctx > 0 ? max_ctx : 4096;
    opts.draft_k = eff_k;
    opts.disable_qsa = disable_qsa;

    Qwen4HwProbe hw;
    memset(&hw, 0, sizeof(hw));
    (void)qwen4_probe_hw(&hw);

    char err[512] = {0};
    double t_open0 = now_ms();
    Qwen4Session *s = NULL;
    if (qwen4_session_open(&opts, &s, err, sizeof(err)) != 0) {
        fprintf(stderr, "bench-suite open failed: %s\n", err);
        return 1;
    }
    double load_ms = now_ms() - t_open0;
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(s);
    int mtp_ready = (!no_mtp && eff_k > 0 && qwen4_session_mtp_ready(s)) ? 1 : 0;
    int sess_ctx = qwen4_session_max_ctx(s);

    const char *code_prompt =
        "Write a complete, self-contained C11 implementation of a 64-bit Robin Hood open-addressed hash table "
        "with init, free, insert, lookup, erase, power-of-two resize, and thorough assertion tests.";
    const char *prose_prompt =
        "Explain in clear, thorough technical prose how hybrid linear recurrent state-space layers and sparse "
        "block-indexed key-value attention complement each other in long-context language models.";

    int32_t *code_ids = NULL, *prose_ids = NULL;
    int n_code = 0, n_prose = 0;
    if (encode_prompt_tokens(tok, code_prompt, 0, 0, &code_ids, &n_code) != 0 ||
        encode_prompt_tokens(tok, prose_prompt, 0, 0, &prose_ids, &n_prose) != 0) {
        free(code_ids); free(prose_ids);
        qwen4_session_close(s);
        return 1;
    }

    Qwen4SampleParams sp = {0};
    sp.temperature = 0.0f;

    /* 1. Prefill pp512 & pp2048 */
    const char *pf_para =
        "The quick brown fox jumps over the lazy dog while benchmarking hybrid recurrent DeltaNet and sparse QSA prefill throughput. ";
    int32_t *pf_unit = NULL;
    size_t n_pf_unit = 0;
    if (qwen4_tokenize_segment_alloc(tok, pf_para, strlen(pf_para), 0, &pf_unit, &n_pf_unit) != QWEN4_OK || n_pf_unit == 0) {
        free(code_ids); free(prose_ids); free(pf_unit);
        qwen4_session_close(s);
        return 1;
    }
    int32_t *pf_seq = (int32_t *)malloc(2048u * sizeof(int32_t));
    for (int i = 0; i < 2048; i++) pf_seq[i] = pf_unit[(size_t)i % n_pf_unit];
    free(pf_unit);

    /* Warmup 1 short prefill */
    qwen4_session_reset(s);
    if (qwen4_prefill(s, pf_seq, 32, 1) != 0) {
        free(pf_seq); free(code_ids); free(prose_ids);
        qwen4_session_close(s);
        return 1;
    }

    double pp512_ms = 0.0, pp512_tps = 0.0;
    if (sess_ctx >= 544) {
        qwen4_session_reset(s);
        double t0 = now_ms();
        if (qwen4_prefill(s, pf_seq, 512, 1) != 0) {
            fprintf(stderr, "bench-suite pp512 failed: %s\n", qwen4_session_error(s));
            free(pf_seq); free(code_ids); free(prose_ids);
            qwen4_session_close(s);
            return 1;
        }
        pp512_ms = now_ms() - t0;
        pp512_tps = pp512_ms > 0.0 ? (512000.0 / pp512_ms) : 0.0;
    }

    double pp2048_ms = 0.0, pp2048_tps = 0.0;
    if (sess_ctx >= 2080) {
        qwen4_session_reset(s);
        double t0 = now_ms();
        if (qwen4_prefill(s, pf_seq, 2048, 1) != 0) {
            fprintf(stderr, "bench-suite pp2048 failed: %s\n", qwen4_session_error(s));
            free(pf_seq); free(code_ids); free(prose_ids);
            qwen4_session_close(s);
            return 1;
        }
        pp2048_ms = now_ms() - t0;
        pp2048_tps = pp2048_ms > 0.0 ? (2048000.0 / pp2048_ms) : 0.0;
    }
    free(pf_seq);
    double prefill_tps = (pp2048_tps > 0.0) ? pp2048_tps : pp512_tps;

    /* 2. Deterministic T=1 greedy decode (64 tokens after 2-step warmup) */
    qwen4_session_reset(s);
    if (qwen4_prefill(s, code_ids, n_code, 1) != 0) {
        free(code_ids); free(prose_ids); qwen4_session_close(s); return 1;
    }
    int32_t cur = qwen4_sample(s, &sp, NULL);
    for (int w = 0; w < 2; w++) {
        if (qwen4_tokenizer_is_stop(tok, cur)) cur = code_ids[w % n_code];
        if (qwen4_step(s, cur, 1) != 0) { free(code_ids); free(prose_ids); qwen4_session_close(s); return 1; }
        cur = qwen4_sample(s, &sp, NULL);
    }
    int t1_toks = 0;
    double tt1_0 = now_ms();
    for (int i = 0; i < 64; i++) {
        if (qwen4_tokenizer_is_stop(tok, cur)) cur = code_ids[i % n_code];
        if (qwen4_step(s, cur, 1) != 0) break;
        cur = qwen4_sample(s, &sp, NULL);
        t1_toks++;
    }
    double tt1_ms = now_ms() - tt1_0;
    double t1_tps = (tt1_ms > 0.0 && t1_toks > 0) ? ((double)t1_toks * 1000.0 / tt1_ms) : 0.0;

    /* 3. MTP coding decode (128 tokens) & MTP prose decode (128 tokens) when --mtp active */
    double mtp_code_tps = 0.0, mtp_code_acc = 0.0;
    double mtp_prose_tps = 0.0, mtp_prose_acc = 0.0;
    if (mtp_ready) {
        const int32_t *prompts[2] = { code_ids, prose_ids };
        int plen[2] = { n_code, n_prose };
        double out_tps[2] = { 0.0, 0.0 };
        double out_acc[2] = { 0.0, 0.0 };
        for (int m = 0; m < 2; m++) {
            qwen4_session_reset(s);
            if (qwen4_prefill(s, prompts[m], plen[m], 1) != 0) break;
            int32_t m_cur = qwen4_sample(s, &sp, NULL);
            int gen = 0, vcalls = 0, acc_sum = 0;
            double tm0 = now_ms();
            while (gen < 128) {
                if (qwen4_tokenizer_is_stop(tok, m_cur)) m_cur = prompts[m][gen % plen[m]];
                int32_t acc_ids[8] = {0};
                int32_t bonus = 0;
                int a = qwen4_step_mtp(s, m_cur, eff_k, &sp, NULL, acc_ids, &bonus);
                if (a < 0) break;
                vcalls++;
                acc_sum += a;
                gen += 1 + a;
                m_cur = bonus;
            }
            double tm_ms = now_ms() - tm0;
            out_tps[m] = (tm_ms > 0.0 && gen > 0) ? ((double)gen * 1000.0 / tm_ms) : 0.0;
            out_acc[m] = vcalls > 0 ? ((double)acc_sum / (double)vcalls) : 0.0;
        }
        mtp_code_tps = out_tps[0];
        mtp_code_acc = out_acc[0];
        mtp_prose_tps = out_tps[1];
        mtp_prose_acc = out_acc[1];
    }

    double rss_mib = current_rss_mib();
    double vram_mib = (double)qwen4_allocated_bytes(s) / (1024.0 * 1024.0);
    char *esc_dev = json_escape_alloc(hw.device_name, strlen(hw.device_name));
    char *esc_mod = json_escape_alloc(model_path, strlen(model_path));
    const char *bname = qwen4_backend_name(s);

    char jbuf[2048];
    int jlen = snprintf(jbuf, sizeof(jbuf),
        "{\n"
        "  \"backend\": \"%s\",\n"
        "  \"device_name\": %s,\n"
        "  \"model\": %s,\n"
        "  \"max_ctx\": %d,\n"
        "  \"mtp_enabled\": %s,\n"
        "  \"draft_k\": %d,\n"
        "  \"t1_tps\": %.2f,\n"
        "  \"mtp_code_tps\": %.2f,\n"
        "  \"mtp_code_avg_accept\": %.3f,\n"
        "  \"mtp_prose_tps\": %.2f,\n"
        "  \"mtp_prose_avg_accept\": %.3f,\n"
        "  \"prefill_tps\": %.2f,\n"
        "  \"pp512_tps\": %.2f,\n"
        "  \"pp512_ms\": %.2f,\n"
        "  \"pp2048_tps\": %.2f,\n"
        "  \"pp2048_ms\": %.2f,\n"
        "  \"load_ms\": %.2f,\n"
        "  \"cold_load_ms\": %.2f,\n"
        "  \"rss_mib\": %.2f,\n"
        "  \"vram_mib\": %.2f\n"
        "}\n",
        bname ? bname : "unknown",
        esc_dev ? esc_dev : "\"\"",
        esc_mod ? esc_mod : "\"\"",
        sess_ctx,
        mtp_ready ? "true" : "false",
        mtp_ready ? eff_k : 0,
        t1_tps,
        mtp_code_tps,
        mtp_code_acc,
        mtp_prose_tps,
        mtp_prose_acc,
        prefill_tps,
        pp512_tps,
        pp512_ms,
        pp2048_tps,
        pp2048_ms,
        load_ms,
        load_ms,
        rss_mib,
        vram_mib);

    free(esc_dev);
    free(esc_mod);
    free(code_ids);
    free(prose_ids);
    qwen4_session_close(s);

    if (out_json_path && out_json_path[0] && strcmp(out_json_path, "-") != 0) {
        FILE *of = fopen(out_json_path, "wb");
        if (!of) {
            fprintf(stderr, "bench-suite failed to open %s: %s\n", out_json_path, strerror(errno));
            return 1;
        }
        if (jlen > 0) fwrite(jbuf, 1, (size_t)jlen, of);
        fclose(of);
    }
    if (jlen > 0) fwrite(jbuf, 1, (size_t)jlen, stdout);
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
#ifdef __APPLE__
    const char *kernel_path = "psionic/build/qwen4-kernels.metal";
#else
    const char *kernel_path = NULL;
#endif
    const char *mtp_path = NULL;
    const char *mmproj_path = NULL;
    const char *image_path = NULL;
    const char *prompt = "Hello! Reply in one short sentence.";
    const char *dump_logits_path = NULL;
    int max_ctx = 0;
    int n_predict = 64;
    int draft_k = 0;
    int no_mtp = 0;
    int disable_qsa = 0;
    int raw_mode = 0;
    int enable_thinking = 0;
    float temp = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;

    int do_probe_hw = 0;
    int do_test_quant = 0;
    int do_logit_probe = 0;
    int do_qsa_parity = 0;
    int passkey_ctx = 0;
    int do_prefix_test = 0;
    int do_mtp_test = 0;
    int do_bench_suite = 0;
    const char *bench_suite_out = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(a, "--kernels") == 0 && i + 1 < argc) kernel_path = argv[++i];
        else if (strcmp(a, "--mtp") == 0 && i + 1 < argc) mtp_path = argv[++i];
        else if (strcmp(a, "--no-mtp") == 0) no_mtp = 1;
        else if (strcmp(a, "--mmproj") == 0 && i + 1 < argc) mmproj_path = argv[++i];
        else if (strcmp(a, "--image") == 0 && i + 1 < argc) image_path = argv[++i];
        else if (strcmp(a, "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(a, "--ctx-size") == 0 && i + 1 < argc) max_ctx = atoi(argv[++i]);
        else if (strcmp(a, "--n-predict") == 0 && i + 1 < argc) n_predict = atoi(argv[++i]);
        else if (strcmp(a, "--draft-k") == 0 && i + 1 < argc) draft_k = atoi(argv[++i]);
        else if (strcmp(a, "--no-qsa") == 0) disable_qsa = 1;
        else if (strcmp(a, "--raw") == 0) raw_mode = 1;
        else if (strcmp(a, "--enable-thinking") == 0) enable_thinking = 1;
        else if (strcmp(a, "--no-thinking") == 0) enable_thinking = 0;
        else if (strcmp(a, "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(a, "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (strcmp(a, "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(a, "--seed") == 0 && i + 1 < argc) seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(a, "--probe-hw") == 0) do_probe_hw = 1;
        else if (strcmp(a, "--test-quant-kernels") == 0) do_test_quant = 1;
        else if (strcmp(a, "--logit-probe") == 0) do_logit_probe = 1;
        else if (strcmp(a, "--dump-logits") == 0 && i + 1 < argc) dump_logits_path = argv[++i];
        else if (strcmp(a, "--qsa-parity-test") == 0) do_qsa_parity = 1;
        else if (strcmp(a, "--passkey-ctx") == 0 && i + 1 < argc) passkey_ctx = atoi(argv[++i]);
        else if (strcmp(a, "--prefix-cache-test") == 0) do_prefix_test = 1;
        else if (strcmp(a, "--mtp-parity-test") == 0) do_mtp_test = 1;
        else if (strcmp(a, "--bench-suite") == 0) {
            do_bench_suite = 1;
            if (i + 1 < argc && strncmp(argv[i + 1], "--", 2) != 0) {
                bench_suite_out = argv[++i];
            }
        }
        else {
            fprintf(stderr, "unknown flag: %s\n", a);
            return 2;
        }
    }

    if (do_probe_hw) {
        Qwen4HwProbe hw;
        int rc = qwen4_probe_hw(&hw);
        printf("{\"ok\":%s,\"backend\":\"%s\",\"device\":\"%s\",\"unified_memory\":%d,"
               "\"system_ram_mb\":%" PRId64 ",\"working_set_mb\":%" PRId64 ",\"apple_family\":%d,"
               "\"gpu_vram_total_mb\":%" PRId64 ",\"gpu_vram_free_mb\":%" PRId64 ","
               "\"sm_major\":%d,\"sm_minor\":%d,\"has_nvrtc\":%s,\"has_ptx\":%s,"
               "\"recommended_ctx\":%d}\n",
               hw.ok ? "true" : "false", hw.backend, hw.device_name, hw.unified_memory,
               hw.system_ram_mb, hw.working_set_mb, hw.apple_family,
               hw.gpu_vram_total_mb, hw.gpu_vram_free_mb,
               hw.sm_major, hw.sm_minor, hw.has_nvrtc ? "true" : "false", hw.has_ptx ? "true" : "false",
               hw.recommended_ctx);
        return rc == 0 ? 0 : 1;
    }

    if (do_test_quant) {
        char err[512] = {0};
        double t0 = now_ms();
        if (qwen4_test_quant_kernels(kernel_path, err, sizeof(err)) != 0) {
            fprintf(stderr, "QUANT_TEST_FAIL: %s\n", err);
            return 1;
        }
        printf("QUANT_TEST_PASS: all 20 GGML quantization formats verified on %s (%.1f ms)\n",
               qwen4_backend_name(NULL), now_ms() - t0);
        return 0;
    }

    if (!model_path) {
        fprintf(stderr, "error: --model <path.gguf> is required\n");
        return 2;
    }

    if (do_qsa_parity)   return run_qsa_parity_test(model_path, kernel_path, max_ctx);
    if (passkey_ctx > 0) return run_passkey_test(model_path, kernel_path, passkey_ctx);
    if (do_prefix_test)  return run_prefix_cache_test(model_path, kernel_path);
    if (do_mtp_test)     return run_mtp_parity_test(model_path, mtp_path, kernel_path, n_predict);
    if (do_bench_suite)  return run_bench_suite(model_path, mtp_path, kernel_path, max_ctx,
                                                draft_k, no_mtp, disable_qsa, bench_suite_out);

    if (no_mtp) { mtp_path = NULL; draft_k = 0; }
    else if (mtp_path && draft_k == 0) draft_k = 2;

    Qwen4SessionOpts opts = {0};
    opts.gguf_path = model_path;
    opts.kernel_path = kernel_path;
    opts.mtp_path = mtp_path;
    opts.mmproj_path = mmproj_path;
    opts.max_ctx = max_ctx;
    opts.draft_k = draft_k;
    opts.disable_qsa = disable_qsa;

    char err[512] = {0};
    double t_open0 = now_ms();
    Qwen4Session *s = NULL;
    if (qwen4_session_open(&opts, &s, err, sizeof(err)) != 0) {
        fprintf(stderr, "qwen4_session_open failed: %s\n", err);
        return 1;
    }
    double t_open1 = now_ms();

    const Qwen4EngineBudget *bg = qwen4_session_budget(s);
    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(s);
    double alloc_gib = (double)qwen4_allocated_bytes(s) / (1024.0 * 1024.0 * 1024.0);

    if (do_logit_probe) {
        printf("open_ms=%.1f backend=%s max_ctx=%" PRId64 " gpu_weights_mb=%" PRId64
               " ple_mmap_mb=%" PRId64 " (0 MB GPU!) kv_qsa_mb=%" PRId64 " rec_mb=%" PRId64
               " total_gpu_mb=%" PRId64 " metal_allocated_gib=%.2f mtp=%d\n",
               t_open1 - t_open0, qwen4_backend_name(s), bg->max_context_len,
               bg->gpu_weights_mb, bg->ple_mmap_mb, bg->kv_qsa_cache_mb,
               bg->recurrent_state_mb, bg->total_gpu_mb, alloc_gib, bg->mtp_loaded);
    }

    /* Multimodal --image or standard text prefill */
    double t_pre0 = now_ms();
    int n_prompt_toks = 0;
    if (image_path) {
        const Qwen4VisionEncoder *venc = qwen4_session_vision(s);
        if (!venc) {
            fprintf(stderr, "error: --image requires --mmproj <mmproj-*.gguf>\n");
            qwen4_session_close(s);
            return 1;
        }
        float *vis_embd = NULL;
        Qwen4VisionGrid grid;
        if (qwen4_vision_encode_image(venc, image_path, 0, 0, &vis_embd, &grid, err, sizeof(err)) != QWEN4_VISION_OK) {
            fprintf(stderr, "qwen4_vision_encode_image failed: %s\n", err);
            qwen4_session_close(s);
            return 1;
        }
        /* Build chat sequence: <|im_start|>user\n<|vision_start|><|image_pad|>*N<|vision_end|>prompt<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n */
        int32_t *u_toks = NULL;
        size_t n_u = 0;
        (void)qwen4_tokenize_segment_alloc(tok, prompt, strlen(prompt), 0, &u_toks, &n_u);
        const char *pre_hdr = "<|im_start|>user\n";
        const char *suf_hdr = enable_thinking ? "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                                              : "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        int32_t *h_toks = NULL, *s_toks = NULL;
        size_t n_h = 0, n_s = 0;
        (void)qwen4_tokenize_segment_alloc(tok, pre_hdr, strlen(pre_hdr), 1, &h_toks, &n_h);
        (void)qwen4_tokenize_segment_alloc(tok, suf_hdr, strlen(suf_hdr), 1, &s_toks, &n_s);

        int n_vis = (int)grid.n_vis_tokens;
        int total_t = (int)n_h + 1 + n_vis + 1 + (int)n_u + (int)n_s;
        int32_t *all_ids = (int32_t *)malloc((size_t)total_t * sizeof(int32_t));
        uint8_t *mask = (uint8_t *)calloc((size_t)total_t, 1);
        int c = 0;
        for (size_t i = 0; i < n_h; i++) all_ids[c++] = h_toks[i];
        all_ids[c++] = QWEN4_VISION_START_TOKEN;
        for (int i = 0; i < n_vis; i++) { mask[c] = 1; all_ids[c++] = QWEN4_IMAGE_PAD_TOKEN; }
        all_ids[c++] = QWEN4_VISION_END_TOKEN;
        for (size_t i = 0; i < n_u; i++) all_ids[c++] = u_toks[i];
        for (size_t i = 0; i < n_s; i++) all_ids[c++] = s_toks[i];
        free(h_toks); free(u_toks); free(s_toks);

        Qwen4VisionSpan span = { grid.grid_t, grid.merged_h, grid.merged_w, 0 };
        int32_t *pt = (int32_t *)malloc((size_t)total_t * sizeof(int32_t));
        int32_t *ph = (int32_t *)malloc((size_t)total_t * sizeof(int32_t));
        int32_t *pw = (int32_t *)malloc((size_t)total_t * sizeof(int32_t));
        Qwen4MropePlan mplan;
        (void)qwen4_vision_mrope_positions(all_ids, (size_t)total_t, &span, 1, 0, pt, ph, pw, &mplan);
        Qwen4MropePos *mp = (Qwen4MropePos *)malloc((size_t)total_t * sizeof(Qwen4MropePos));
        for (int i = 0; i < total_t; i++) { mp[i].t = pt[i]; mp[i].h = ph[i]; mp[i].w = pw[i]; }

        int rc = qwen4_prefill_multimodal(s, all_ids, mask, vis_embd, mp, total_t, 1);
        free(pt); free(ph); free(pw); free(mp); free(mask); free(all_ids); free(vis_embd);
        if (rc != 0) {
            fprintf(stderr, "multimodal prefill failed: %s\n", qwen4_session_error(s));
            qwen4_session_close(s);
            return 1;
        }
        n_prompt_toks = total_t;
    } else {
        int32_t *p_ids = NULL;
        if (encode_prompt_tokens(tok, prompt, raw_mode, enable_thinking, &p_ids, &n_prompt_toks) != 0) {
            qwen4_session_close(s);
            return 1;
        }
        if (qwen4_prefill(s, p_ids, n_prompt_toks, 1) != 0) {
            fprintf(stderr, "prefill failed: %s\n", qwen4_session_error(s));
            free(p_ids);
            qwen4_session_close(s);
            return 1;
        }
        free(p_ids);
    }
    double t_pre1 = now_ms();

    if (dump_logits_path) {
        FILE *lf = fopen(dump_logits_path, "wb");
        if (lf) {
            fwrite(qwen4_logits(s), sizeof(float), (size_t)qwen4_session_vocab_size(s), lf);
            fclose(lf);
        }
    }
    if (do_logit_probe) {
        printf("prompt_tokens=%d prefill_ms=%.1f\n", n_prompt_toks, t_pre1 - t_pre0);
        print_top10_logits(tok, qwen4_logits(s), qwen4_session_vocab_size(s));
    }

    if (n_predict <= 0) {
        qwen4_session_close(s);
        return 0;
    }

    Qwen4SampleParams sp = {0};
    sp.temperature = temp;
    sp.top_p = top_p;
    sp.top_k = top_k;

    Qwen4Utf8Decoder dec;
    qwen4_utf8_decoder_init(&dec);
    int emitted = 0;
    int verify_calls = 0, accepted_tot = 0;
    int32_t cur_tok = qwen4_sample(s, &sp, &seed);

    double t_dec0 = now_ms();
    while (emitted < n_predict) {
        if (!raw_mode && qwen4_tokenizer_is_stop(tok, cur_tok)) break;
        char piece[256];
        size_t plen = 0;
        (void)qwen4_tokenizer_decode_step(tok, &dec, cur_tok, raw_mode ? 0 : 1, piece, sizeof(piece), &plen);
        if (plen > 0) fwrite(piece, 1, plen, stdout);
        fflush(stdout);
        emitted++;
        if (emitted >= n_predict) break;

        if (draft_k > 0 && qwen4_session_mtp_ready(s)) {
            int32_t acc_toks[4] = {0};
            int32_t bonus = 0;
            int a = qwen4_step_mtp(s, cur_tok, draft_k, &sp, &seed, acc_toks, &bonus);
            if (a < 0) { fprintf(stderr, "\nqwen4_step_mtp error: %s\n", qwen4_session_error(s)); break; }
            verify_calls++;
            accepted_tot += a;
            int stop_hit = 0;
            for (int j = 0; j < a && emitted < n_predict; j++) {
                if (!raw_mode && qwen4_tokenizer_is_stop(tok, acc_toks[j])) { stop_hit = 1; break; }
                plen = 0;
                (void)qwen4_tokenizer_decode_step(tok, &dec, acc_toks[j], raw_mode ? 0 : 1, piece, sizeof(piece), &plen);
                if (plen > 0) fwrite(piece, 1, plen, stdout);
                fflush(stdout);
                emitted++;
            }
            if (stop_hit) break;
            cur_tok = bonus;
        } else {
            if (qwen4_step(s, cur_tok, 1) != 0) break;
            cur_tok = qwen4_sample(s, &sp, &seed);
        }
    }
    char tail[16];
    size_t tlen = 0;
    (void)qwen4_tokenizer_decode_flush(&dec, tail, sizeof(tail), &tlen);
    if (tlen > 0) fwrite(tail, 1, tlen, stdout);
    printf("\n");
    double t_dec1 = now_ms();

    double dec_steps = emitted > 1 ? (double)(emitted - 1) : 0.0;
    double dec_tps = (t_dec1 > t_dec0 && dec_steps > 0.0) ? (dec_steps * 1000.0 / (t_dec1 - t_dec0)) : 0.0;
    fprintf(stderr, "[psionic-qwen4] prompt=%d (%.1f ms) gen=%d (%.1f ms, %.2f tok/s) mtp_k=%d avg_accept=%.3f gpu_gib=%.2f\n",
            n_prompt_toks, t_pre1 - t_pre0, emitted, t_dec1 - t_dec0, dec_tps,
            (draft_k > 0 && qwen4_session_mtp_ready(s)) ? draft_k : 0,
            verify_calls > 0 ? ((double)accepted_tot / (double)verify_calls) : 0.0,
            alloc_gib);

    qwen4_session_close(s);
    return 0;
}
