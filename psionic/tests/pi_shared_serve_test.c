/* Firm reason: 5 (unit tests for C11 psionic-prefix-pool and psionic-http-serve shared serving helpers). */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "psionic-prefix-pool.h"
#include "psionic-http-serve.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- ZDR Memory Zeroization Spy Allocator ---------------- */

typedef struct {
    int allocs;
    int frees;
    int zero_calls;
    int nonzero_on_free;
} SpyAllocState;

static void *spy_alloc(void *ctx, size_t bytes) {
    SpyAllocState *st = (SpyAllocState *)ctx;
    st->allocs++;
    void *p = malloc(bytes > 0 ? bytes : 1u);
    if (p && bytes > 0) memset(p, 0xCC, bytes);
    return p;
}

static void spy_free(void *ctx, void *ptr, size_t bytes) {
    SpyAllocState *st = (SpyAllocState *)ctx;
    st->frees++;
    if (ptr && bytes > 0) {
        const uint8_t *b = (const uint8_t *)ptr;
        for (size_t i = 0; i < bytes; i++) {
            if (b[i] != 0u) {
                st->nonzero_on_free++;
                break;
            }
        }
    }
    free(ptr);
}

static int spy_copy(void *ctx, void *dst, const void *src, size_t bytes) {
    (void)ctx;
    if (bytes > 0 && dst && src) memcpy(dst, src, bytes);
    return 0;
}

static void spy_zero(void *ctx, void *ptr, size_t bytes) {
    SpyAllocState *st = (SpyAllocState *)ctx;
    st->zero_calls++;
    ps_prefix_pool_zero_buffer(ptr, bytes);
}

static void test_prefix_pool_basic_and_salt_isolation(void) {
    PsPrefixPoolConfig cfg;
    ps_prefix_pool_config_default(&cfg);
    cfg.max_slots  = 4;
    cfg.max_tokens = 1024;
    cfg.g1_vram_mb = 4;
    cfg.g2_ram_mb  = 8;
    cfg.ttl_sec    = 0;
    cfg.zdr_mode   = 0;

    PsPrefixPool *pool = NULL;
    assert(ps_prefix_pool_create(&cfg, &pool) == 0 && pool != NULL);

    const int32_t p1[] = { 10, 20, 30, 40 };
    const int32_t p1_ext[] = { 10, 20, 30, 40, 50, 60 };
    const int32_t p_other[] = { 10, 20, 99, 40 };
    uint8_t blob1[64];
    memset(blob1, 0x5A, sizeof(blob1));

    assert(ps_prefix_pool_save(pool, 0x1111ULL, p1, 4, blob1, sizeof(blob1), 1000) == 0);

    /* Exact + prefix match for matching salt_id */
    uint8_t out[64];
    size_t out_n = 0;
    int matched = 0, tier = 0;
    assert(ps_prefix_pool_lookup(pool, 0x1111ULL, p1_ext, 6, 1010, out, sizeof(out), &out_n, &matched, &tier) == 1);
    assert(matched == 4);
    assert(out_n == sizeof(blob1));
    assert(tier == PS_PREFIX_TIER_G1);
    assert(memcmp(out, blob1, sizeof(blob1)) == 0);

    /* Cross-salt isolation: exact same tokens under different salt_id MUST miss! */
    matched = -1;
    assert(ps_prefix_pool_lookup(pool, 0x2222ULL, p1, 4, 1020, out, sizeof(out), &out_n, &matched, &tier) == 0);
    assert(matched == 0);

    /* Different tokens under same salt_id MUST miss */
    assert(ps_prefix_pool_lookup(pool, 0x1111ULL, p_other, 4, 1030, out, sizeof(out), &out_n, &matched, &tier) == 0);

    /* Buffer too small returns -2 and reports required size */
    assert(ps_prefix_pool_lookup(pool, 0x1111ULL, p1, 4, 1040, out, 16, &out_n, &matched, &tier) == -2);
    assert(out_n == sizeof(blob1));

    PsPrefixPoolStats st;
    ps_prefix_pool_stats(pool, &st);
    assert(st.active_slots == 1);
    assert(st.g1_slots == 1);
    assert(st.g1_hits == 1);
    assert(st.misses == 2);

    ps_prefix_pool_destroy(pool);
    printf("  [PASS] test_prefix_pool_basic_and_salt_isolation\n");
}

static void test_prefix_pool_lru_demotion_ttl_and_zdr(void) {
    SpyAllocState spy;
    memset(&spy, 0, sizeof(spy));

    PsPrefixPoolOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.ctx          = &spy;
    ops.alloc_g1     = spy_alloc;
    ops.free_g1      = spy_free;
    ops.copy_to_g1   = spy_copy;
    ops.copy_from_g1 = spy_copy;
    ops.zero_g1      = spy_zero;
    ops.alloc_g2     = spy_alloc;
    ops.free_g2      = spy_free;
    ops.zero_g2      = spy_zero;

    /* 1 MiB G1, 2 MiB G2, 2 max slots, 10s TTL, ZDR ON */
    PsPrefixPoolConfig cfg;
    ps_prefix_pool_config_default(&cfg);
    cfg.max_slots  = 3;
    cfg.max_tokens = 1024;
    cfg.g1_vram_mb = 1;
    cfg.g2_ram_mb  = 2;
    cfg.ttl_sec    = 10;
    cfg.zdr_mode   = 1;

    PsPrefixPool *pool = NULL;
    assert(ps_prefix_pool_create_ex(&cfg, &ops, &pool) == 0 && pool != NULL);

    /* Each blob is 600 KiB: 1 fits in G1 (1 MiB), 2nd demotes 1st to G2 (2 MiB). */
    size_t bsz = 600u * 1024u;
    uint8_t *b1 = (uint8_t *)malloc(bsz);
    uint8_t *b2 = (uint8_t *)malloc(bsz);
    uint8_t *b3 = (uint8_t *)malloc(bsz);
    uint8_t *b4 = (uint8_t *)malloc(bsz);
    uint8_t *rd = (uint8_t *)malloc(bsz);
    assert(b1 && b2 && b3 && b4 && rd);
    memset(b1, 0xA1, bsz);
    memset(b2, 0xB2, bsz);
    memset(b3, 0xC3, bsz);
    memset(b4, 0xD4, bsz);

    const int32_t t1[] = { 1, 2, 3 };
    const int32_t t2[] = { 4, 5, 6 };
    const int32_t t3[] = { 7, 8, 9 };
    const int32_t t4[] = { 10, 11, 12 };

    assert(ps_prefix_pool_save(pool, 77ULL, t1, 3, b1, bsz, 1000) == 0);
    assert(ps_prefix_pool_save(pool, 77ULL, t2, 3, b2, bsz, 1100) == 0);

    /* t1 should have demoted to G2 while t2 is in G1 */
    PsPrefixPoolStats st;
    ps_prefix_pool_stats(pool, &st);
    assert(st.g1_slots == 1);
    assert(st.g2_slots == 1);
    assert(st.g1_demotions == 1);

    /* Lookup t1 -> hits G2 and promotes back to G1 (demoting t2 to G2) */
    int matched = 0, tier = 0;
    size_t out_n = 0;
    assert(ps_prefix_pool_lookup(pool, 77ULL, t1, 3, 1200, rd, bsz, &out_n, &matched, &tier) == 1);
    assert(tier == PS_PREFIX_TIER_G2);
    assert(memcmp(rd, b1, bsz) == 0);
    ps_prefix_pool_stats(pool, &st);
    assert(st.g2_hits == 1);
    assert(st.g2_promotions == 1);

    /* Add t3 (3 slots full), then t4 -> must evict LRU (t2 was touched at 1100, t1 at 1200, t3 at 1300) */
    assert(ps_prefix_pool_save(pool, 77ULL, t3, 3, b3, bsz, 1300) == 0);
    assert(ps_prefix_pool_save(pool, 77ULL, t4, 3, b4, bsz, 1400) == 0);

    assert(ps_prefix_pool_lookup(pool, 77ULL, t2, 3, 1500, rd, bsz, &out_n, &matched, &tier) == 0);
    assert(ps_prefix_pool_lookup(pool, 77ULL, t1, 3, 1600, rd, bsz, &out_n, &matched, &tier) == 1);

    /* TTL expiry: ttl=10s -> at t=20000ms everything saved/touched <= 1600ms must expire! */
    int swept = ps_prefix_pool_sweep_expired(pool, 20000);
    assert(swept == 3);
    ps_prefix_pool_stats(pool, &st);
    assert(st.active_slots == 0);
    assert(st.ttl_sweeps == 3);
    assert(st.zdr_zeroings > 0);

    /* Verify ZDR zeroization spy saw ZERO non-zero bytes on EVERY freed buffer */
    ps_prefix_pool_destroy(pool);
    assert(spy.frees == spy.allocs);
    assert(spy.zero_calls >= spy.frees);
    assert(spy.nonzero_on_free == 0);

    free(b1); free(b2); free(b3); free(b4); free(rd);
    printf("  [PASS] test_prefix_pool_lru_demotion_ttl_and_zdr (allocs=%d zero_calls=%d nonzero_on_free=%d)\n",
           spy.allocs, spy.zero_calls, spy.nonzero_on_free);
}

typedef struct {
    PsPrefixPool *pool;
    uint64_t      salt;
} ThreadArg;

static void *pool_thread_fn(void *arg) {
    ThreadArg *ta = (ThreadArg *)arg;
    uint8_t blob[128], rd[128];
    memset(blob, (int)(ta->salt & 0xFFu), sizeof(blob));
    int32_t toks[4] = { (int32_t)ta->salt, 10, 20, 30 };
    for (int i = 0; i < 64; i++) {
        assert(ps_prefix_pool_save(ta->pool, ta->salt, toks, 4, blob, sizeof(blob), 1000 + i) == 0);
        int matched = 0, tier = 0;
        size_t n = 0;
        int rc = ps_prefix_pool_lookup(ta->pool, ta->salt, toks, 4, 1000 + i, rd, sizeof(rd), &n, &matched, &tier);
        if (rc == 1) {
            assert(n == sizeof(blob));
            assert(memcmp(rd, blob, sizeof(blob)) == 0);
        }
    }
    return NULL;
}

static void test_prefix_pool_thread_safety(void) {
    PsPrefixPoolConfig cfg;
    ps_prefix_pool_config_default(&cfg);
    cfg.max_slots = 16;
    cfg.g1_vram_mb = 4;
    cfg.g2_ram_mb = 4;
    cfg.zdr_mode = 1;

    PsPrefixPool *pool = NULL;
    assert(ps_prefix_pool_create(&cfg, &pool) == 0);

    pthread_t th[4];
    ThreadArg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].pool = pool;
        args[i].salt = (uint64_t)(100 + i);
        assert(pthread_create(&th[i], NULL, pool_thread_fn, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);

    ps_prefix_pool_destroy(pool);
    printf("  [PASS] test_prefix_pool_thread_safety\n");
}

static int mock_decode_tok(const void *ctx, int32_t tok_id, char *out, int cap) {
    (void)ctx;
    static const char *const k_vocab[6] = { "Hello", " world", "!", "\n", "foo", "bar" };
    if (tok_id >= 0 && tok_id < 6) {
        return snprintf(out, (size_t)cap, "%s", k_vocab[tok_id]);
    }
    return snprintf(out, (size_t)cap, "<%d>", (int)tok_id);
}

static void test_completions_parser_and_formatters(void) {
    /* 1. String prompt with all parameters */
    const char *j1 =
        "{"
        "\"model\":\"ckpt:sarah-v3\","
        "\"prompt\":\"The quick brown\\nfox\","
        "\"max_tokens\":64,"
        "\"temperature\":0.7,"
        "\"top_p\":0.9,"
        "\"top_k\":40,"
        "\"presence_penalty\":0.25,"
        "\"frequency_penalty\":0.5,"
        "\"stream\":true,"
        "\"echo\":true,"
        "\"logprobs\":5,"
        "\"stop\":[\"END\",\"\\n\\n\",\"###\"],"
        "\"cache_prompt\":false,"
        "\"seed\":42"
        "}";
    PsCompletionsReq req;
    char err[256] = {0};
    assert(ps_parse_completions_req(j1, strlen(j1), &req, err, sizeof(err)) == 0);
    assert(strcmp(req.model, "ckpt:sarah-v3") == 0);
    assert(req.lora_id && strcmp(req.lora_id, "sarah-v3") == 0);
    assert(req.has_prompt_text == 1 && req.has_prompt_ids == 0);
    assert(strcmp(req.prompt_text, "The quick brown\nfox") == 0);
    assert(req.max_tokens == 64);
    assert(fabsf(req.temperature - 0.7f) < 1e-5f);
    assert(fabsf(req.top_p - 0.9f) < 1e-5f);
    assert(req.top_k == 40);
    assert(fabsf(req.presence_penalty - 0.25f) < 1e-5f);
    assert(fabsf(req.frequency_penalty - 0.5f) < 1e-5f);
    assert(req.stream == 1);
    assert(req.echo == 1);
    assert(req.has_logprobs == 1 && req.logprobs == 5);
    assert(req.n_stops == 3);
    assert(strcmp(req.stops[0], "END") == 0);
    assert(strcmp(req.stops[1], "\n\n") == 0);
    assert(strcmp(req.stops[2], "###") == 0);
    assert(req.cache_prompt == 0);
    assert(req.has_seed == 1 && req.seed == 42ULL);

    /* Stop sequence detection & holdback */
    const char *stops[3] = { req.stops[0], req.stops[1], req.stops[2] };
    size_t match_pos = 0;
    assert(ps_find_stop_sequence("hello END world", 15, stops, req.stop_lens, 3, &match_pos) == 1);
    assert(match_pos == 6);
    assert(ps_max_stop_prefix_holdback("hello EN", 8, stops, req.stop_lens, 3) == 2);
    assert(ps_max_stop_prefix_holdback("hello ##", 8, stops, req.stop_lens, 3) == 2);
    assert(ps_max_stop_prefix_holdback("hello xy", 8, stops, req.stop_lens, 3) == 0);
    ps_completions_req_free(&req);

    /* 2. Integer token array prompt + explicit lora_id */
    const char *j2 = "{\"model\":\"inkling-2-mini-base\",\"prompt\":[101,202,303,404],\"lora_id\":\"custom-lora\",\"logprobs\":25}";
    assert(ps_parse_completions_req(j2, strlen(j2), &req, err, sizeof(err)) == 0);
    assert(req.has_prompt_ids == 1 && req.prompt_ids_len == 4);
    assert(req.prompt_ids[0] == 101 && req.prompt_ids[3] == 404);
    assert(req.lora_id && strcmp(req.lora_id, "custom-lora") == 0);
    assert(req.logprobs == PS_COMP_MAX_LOGPROBS); /* clamped to 20 */
    ps_completions_req_free(&req);

    /* 3. Exact log-softmax computation + SSE & non-streaming JSON formatting */
    const float logits[6] = { 1.0f, 3.0f, 2.0f, 0.0f, -1.0f, 0.5f };
    PsTokenLogprob lps[2];
    memset(lps, 0, sizeof(lps));
    lps[0].chosen_id = 0;
    lps[0].has_logprob = 0; /* echo token 0 -> null logprob */
    lps[0].text_offset = 0;
    snprintf(lps[0].chosen_text, sizeof(lps[0].chosen_text), "Hello");

    assert(ps_compute_token_logprobs(logits, 6, 1, 3, 5, mock_decode_tok, NULL, &lps[1]) == 0);
    assert(lps[1].chosen_id == 1);
    assert(lps[1].n_top == 3);
    assert(lps[1].top[0].token_id == 1);
    assert(lps[1].top[1].token_id == 2);
    assert(lps[1].top[2].token_id == 0);
    assert(lps[1].chosen_logprob < 0.0f && lps[1].chosen_logprob > -1.0f);
    assert(fabsf(lps[1].chosen_logprob - lps[1].top[0].logprob) < 1e-6f);

    PsCompUsage usage = { 1, 1, 0 };
    PsJsonBuf sse = {0};
    assert(ps_format_completions_sse_chunk(&sse, "cmpl-1", 1700000000, "inkling-2-mini-base",
                                           " world", 6, &lps[1], NULL, NULL) == 0);
    assert(strstr(sse.data, "\"object\":\"text_completion\"") != NULL);
    assert(strstr(sse.data, "\"text\":\" world\"") != NULL);
    assert(strstr(sse.data, "\"top_logprobs\":[{\" world\":") != NULL);
    assert(strstr(sse.data, "\"finish_reason\":null") != NULL);
    ps_jbuf_free(&sse);

    PsJsonBuf full = {0};
    assert(ps_format_completions_json(&full, "cmpl-1", 1700000000, "inkling-2-mini-base",
                                      "Hello world", 11, lps, 2, "stop", &usage) == 0);
    assert(strstr(full.data, "\"object\":\"text_completion\"") != NULL);
    assert(strstr(full.data, "\"tokens\":[\"Hello\",\" world\"]") != NULL);
    assert(strstr(full.data, "\"token_logprobs\":[null,") != NULL);
    assert(strstr(full.data, "\"text_offset\":[0,5]") != NULL);
    assert(strstr(full.data, "\"finish_reason\":\"stop\"") != NULL);
    assert(strstr(full.data, "\"total_tokens\":2") != NULL);
    ps_jbuf_free(&full);

    printf("  [PASS] test_completions_parser_and_formatters\n");
}

static void test_lora_admin_parser_and_health_caps(void) {
    PsLoraAdminReq lreq;
    char err[256] = {0};

    const char *j_load = "{\"action\":\"load\",\"lora_id\":\"ckpt-alpha\",\"path\":\"/models/alpha.safetensors\",\"manifest_path\":\"/models/alpha.psig\",\"scale\":0.75}";
    assert(ps_parse_lora_admin_req(j_load, strlen(j_load), &lreq, err, sizeof(err)) == 0);
    assert(lreq.action == PS_LORA_ACTION_LOAD);
    assert(strcmp(lreq.lora_id, "ckpt-alpha") == 0);
    assert(strcmp(lreq.path, "/models/alpha.safetensors") == 0);
    assert(strcmp(lreq.manifest_path, "/models/alpha.psig") == 0);
    assert(fabsf(lreq.scale - 0.75f) < 1e-5f);
    ps_lora_admin_req_free(&lreq);

    const char *j_unload = "{\"action\":\"unload\"}";
    assert(ps_parse_lora_admin_req(j_unload, strlen(j_unload), &lreq, err, sizeof(err)) == 0);
    assert(lreq.action == PS_LORA_ACTION_UNLOAD);
    ps_lora_admin_req_free(&lreq);

    const char *j_list = "{\"action\":\"list\"}";
    assert(ps_parse_lora_admin_req(j_list, strlen(j_list), &lreq, err, sizeof(err)) == 0);
    assert(lreq.action == PS_LORA_ACTION_LIST);
    ps_lora_admin_req_free(&lreq);

    const char *j_prefetch = "{\"action\":\"prefetch\",\"id\":\"ckpt-beta\",\"path\":\"/models/beta.gguf\",\"manifest\":\"/models/beta.psig\"}";
    assert(ps_parse_lora_admin_req(j_prefetch, strlen(j_prefetch), &lreq, err, sizeof(err)) == 0);
    assert(lreq.action == PS_LORA_ACTION_PREFETCH);
    assert(strcmp(lreq.lora_id, "ckpt-beta") == 0);
    assert(strcmp(lreq.manifest_path, "/models/beta.psig") == 0);
    assert(fabsf(lreq.scale - 1.0f) < 1e-5f);
    ps_lora_admin_req_free(&lreq);

    const char *j_bad = "{\"action\":\"bogus\"}";
    assert(ps_parse_lora_admin_req(j_bad, strlen(j_bad), &lreq, err, sizeof(err)) != 0);

    /* Health capability extension formatting */
    const char *warm[2] = { "ckpt-alpha", "ckpt-beta" };
    PsPrefixPoolStats pps;
    memset(&pps, 0, sizeof(pps));
    pps.max_slots = 64;
    pps.g1_budget_mb = 24576;
    pps.g2_budget_mb = 131072;
    pps.g1_hits = 99;
    pps.zdr_zeroings = 7;

    PsHealthCapabilities cap;
    memset(&cap, 0, sizeof(cap));
    cap.model_family          = "inkling2_mini_base";
    cap.base_model            = "inkling-2-mini-base";
    cap.supports_completions  = 1;
    cap.supports_vision       = 0;
    cap.supports_dynamic_lora = 1;
    cap.warm_loras            = warm;
    cap.n_warm_loras          = 2;
    cap.prefix_pool_stats     = &pps;

    PsJsonBuf hb = {0};
    ps_jbuf_adds(&hb, "{\"status\":\"ok\"");
    assert(ps_format_health_capabilities_fields(&hb, &cap) == 0);
    ps_jbuf_addc(&hb, '}');
    assert(strstr(hb.data, "\"model_family\":\"inkling2_mini_base\"") != NULL);
    assert(strstr(hb.data, "\"base_model\":\"inkling-2-mini-base\"") != NULL);
    assert(strstr(hb.data, "\"supports_completions\":true") != NULL);
    assert(strstr(hb.data, "\"supports_vision\":false") != NULL);
    assert(strstr(hb.data, "\"supports_dynamic_lora\":true") != NULL);
    assert(strstr(hb.data, "\"warm_loras\":[\"ckpt-alpha\",\"ckpt-beta\"]") != NULL);
    assert(strstr(hb.data, "\"prefix_pool_stats\":{\"max_slots\":64") != NULL);
    assert(strstr(hb.data, "\"zdr_zeroings\":7") != NULL);
    ps_jbuf_free(&hb);

    printf("  [PASS] test_lora_admin_parser_and_health_caps\n");
}

int main(void) {
    printf("Running pi_shared_serve_test...\n");
    test_prefix_pool_basic_and_salt_isolation();
    test_prefix_pool_lru_demotion_ttl_and_zdr();
    test_prefix_pool_thread_safety();
    test_completions_parser_and_formatters();
    test_lora_admin_parser_and_health_caps();
    printf("ALL pi_shared_serve_test PASSED\n");
    return 0;
}
