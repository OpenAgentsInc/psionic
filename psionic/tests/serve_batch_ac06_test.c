/* Firm reason: 5 (ASan/UBSan/TSan C11 verification & QoS benchmark for AC-06 / psionic#1278:
   verifies bit-identical parallel multi-slot sampling & draft rollback across C=1,4,16,32,
   mixed C=8 tail-first [0, n_head) TTFT reduction + WY-64 min_chunk=64 guard, and <0.5% probe share). */
#define _POSIX_C_SOURCE 200809L

#include "../platform/batch-scheduler.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AC06_VOCAB      4096
#define AC06_MAX_DRAFT  5
#define AC06_MAX_ROWS   (AC06_MAX_DRAFT + 1)
#define AC06_STEPS      20
#define AC06_ mask_words ((AC06_VOCAB + 31) / 32)

static void fill_deterministic_logits(float *dst, int vocab_size, int slot_idx, int step, int row) {
    uint64_t h = ((uint64_t)(slot_idx + 1) * 0x9e3779b97f4a7c15ULL) ^
                 ((uint64_t)(step + 17) * 0xbf58476d1ce4e5b9ULL) ^
                 ((uint64_t)(row + 3) * 0x94d049bb133111ebULL);
    for (int v = 0; v < vocab_size; v++) {
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        int32_t centered = (int32_t)(h & 0xFFFFu) - 32768;
        dst[v] = (float)centered * (1.0f / 8192.0f);
    }
    /* Plant strong structured peaks so greedy / top-k / draft matches are realistic. */
    int peak0 = (slot_idx * 97 + step * 31 + row * 13 + 3) % vocab_size;
    int peak1 = (slot_idx * 53 + step * 19 + row * 7 + 1) % vocab_size;
    dst[peak0] = 9.25f;
    dst[peak1] = 8.80f;
}

static void build_json_subset_bitmask(uint32_t *mask, int words, int vocab_size) {
    memset(mask, 0, (size_t)words * sizeof(uint32_t));
    for (int v = 0; v < vocab_size; v++) {
        if ((v % 7) == 3 || (v % 13) == 1) {
            mask[v >> 5] |= (1u << (v & 31));
        }
    }
}

static bool bitmask_allows(const uint32_t *mask, int tok) {
    return ((mask[tok >> 5] >> (tok & 31)) & 1u) != 0u;
}

static void test_parallel_sampler_bit_identity(void) {
    static const int slot_counts[4] = {1, 4, 16, 32};
    const int mask_words = (AC06_VOCAB + 31) / 32;
    uint32_t json_mask[(AC06_VOCAB + 31) / 32];
    build_json_subset_bitmask(json_mask, mask_words, AC06_VOCAB);

    PsSamplerPool *pool4 = NULL;
    PsSamplerPool *pool8 = NULL;
    assert(ps_sampler_pool_create(4, &pool4) == 0 && pool4 != NULL);
    assert(ps_sampler_pool_create(8, &pool8) == 0 && pool8 != NULL);

    float *step_logits = (float *)malloc((size_t)32 * AC06_MAX_ROWS * AC06_VOCAB * sizeof(float));
    assert(step_logits != NULL);

    for (int ci = 0; ci < 4; ci++) {
        const int C = slot_counts[ci];
        PsSlotSamplerState ser_st[32], par4_st[32], par8_st[32];
        PsSlotSamplerState ser_sv[32], par4_sv[32], par8_sv[32];

        for (int j = 0; j < C; j++) {
            int32_t prompt[24];
            for (int p = 0; p < 24; p++) prompt[p] = (j * 29 + p * 11 + 5) % AC06_VOCAB;
            int prof = j % 4;
            float temp   = (prof == 0) ? 0.0f  : ((prof == 1) ? 0.85f : ((prof == 2) ? 0.70f : 1.05f));
            float top_p  = (prof == 0) ? 1.0f  : ((prof == 1) ? 0.92f : ((prof == 2) ? 0.88f : 0.95f));
            int   top_k  = (prof == 0) ? 0     : ((prof == 1) ? 40    : ((prof == 2) ? 32    : 64));
            float min_p  = (prof == 1) ? 0.06f : 0.0f;
            float rep_p  = (prof == 1 || prof == 2) ? 1.18f : 1.0f;
            float pres_p = (prof == 1) ? 0.25f : 0.0f;
            uint64_t seed = 0x123456789abcdef0ULL + (uint64_t)(j * 10007 + C * 313);

            ps_slot_sampler_init(&ser_st[j],  seed, temp, top_p, top_k, min_p, rep_p, pres_p, prompt, 24);
            ps_slot_sampler_init(&par4_st[j], seed, temp, top_p, top_k, min_p, rep_p, pres_p, prompt, 24);
            ps_slot_sampler_init(&par8_st[j], seed, temp, top_p, top_k, min_p, pres_p == 0.0f ? rep_p : rep_p, pres_p, prompt, 24);
        }

        for (int step = 0; step < AC06_STEPS; step++) {
            int32_t drafts[32][AC06_MAX_DRAFT];
            PsSlotSampleJob ser_jobs[32];
            PsSlotSampleJob par4_jobs[32];
            PsSlotSampleJob par8_jobs[32];
            memset(ser_jobs, 0, sizeof(ser_jobs));
            memset(par4_jobs, 0, sizeof(par4_jobs));
            memset(par8_jobs, 0, sizeof(par8_jobs));

            for (int j = 0; j < C; j++) {
                int prof = j % 4;
                int dlen = (prof == 0) ? 5 : ((prof == 1) ? 4 : ((prof == 2) ? 2 : 0));
                float *slot_lg = step_logits + (size_t)j * AC06_MAX_ROWS * AC06_VOCAB;
                for (int r = 0; r <= dlen; r++) {
                    fill_deterministic_logits(slot_lg + (size_t)r * AC06_VOCAB, AC06_VOCAB, j, step, r);
                }
                /* Draft first (step % (dlen + 1)) positions matching peak0, then mismatch to exercise partial rejection! */
                int match_prefix = (dlen > 0) ? (step % (dlen + 1)) : 0;
                for (int r = 0; r < dlen; r++) {
                    int peak0 = (j * 97 + step * 31 + r * 13 + 3) % AC06_VOCAB;
                    drafts[j][r] = (r < match_prefix) ? peak0 : ((peak0 + 17) % AC06_VOCAB);
                }

                const uint32_t *bmask = (prof == 2) ? json_mask : NULL;
                int bwords = (prof == 2) ? mask_words : 0;
                int32_t banned = (prof == 2) ? 3 : -1; /* token 3 is in json_mask (3%7==3), explicitly ban it! */

                ser_jobs[j].state = &ser_st[j];
                ser_jobs[j].state_save = &ser_sv[j];
                ser_jobs[j].logits = slot_lg;
                ser_jobs[j].vocab_size = AC06_VOCAB;
                ser_jobs[j].n_rows = dlen + 1;
                ser_jobs[j].draft_tokens = dlen > 0 ? drafts[j] : NULL;
                ser_jobs[j].draft_len = dlen;
                ser_jobs[j].token_bitmask = bmask;
                ser_jobs[j].bitmask_words = bwords;
                ser_jobs[j].banned_token = banned;

                par4_jobs[j] = ser_jobs[j];
                par4_jobs[j].state = &par4_st[j];
                par4_jobs[j].state_save = &par4_sv[j];

                par8_jobs[j] = ser_jobs[j];
                par8_jobs[j].state = &par8_st[j];
                par8_jobs[j].state_save = &par8_sv[j];

                /* Serial reference: evaluate strictly 1 slot at a time with pool == NULL! */
                assert(ps_sampler_pool_sample_and_verify(NULL, &ser_jobs[j], 1) == 0);
            }

            /* Parallel multi-slot runs (4-thread and 8-thread pools): */
            assert(ps_sampler_pool_sample_and_verify(pool4, par4_jobs, C) == 0);
            assert(ps_sampler_pool_sample_and_verify(pool8, par8_jobs, C) == 0);

            for (int j = 0; j < C; j++) {
                assert(par4_jobs[j].error_code == 0 && par8_jobs[j].error_code == 0);
                assert(par4_jobs[j].n_emitted == ser_jobs[j].n_emitted);
                assert(par8_jobs[j].n_emitted == ser_jobs[j].n_emitted);
                assert(par4_jobs[j].n_draft_accepted == ser_jobs[j].n_draft_accepted);
                assert(par8_jobs[j].n_draft_accepted == ser_jobs[j].n_draft_accepted);

                for (int e = 0; e < ser_jobs[j].n_emitted; e++) {
                    int32_t tok = ser_jobs[j].accepted_tokens[e];
                    assert(par4_jobs[j].accepted_tokens[e] == tok);
                    assert(par8_jobs[j].accepted_tokens[e] == tok);
                    if ((j % 4) == 2) {
                        assert(bitmask_allows(json_mask, tok));
                        assert(tok != 3);
                    }
                }

                /* Exercise rollback snapshot on odd steps when n_emitted > 1 (e.g. accept_limit / stop truncation): */
                if ((step & 1) == 1 && ser_jobs[j].n_emitted > 1) {
                    int keep = ser_jobs[j].n_emitted - 1;
                    ps_slot_sampler_rollback(&ser_st[j],  &ser_sv[j],  ser_jobs[j].accepted_tokens,  keep);
                    ps_slot_sampler_rollback(&par4_st[j], &par4_sv[j], par4_jobs[j].accepted_tokens, keep);
                    ps_slot_sampler_rollback(&par8_st[j], &par8_sv[j], par8_jobs[j].accepted_tokens, keep);
                }

                /* Full sampler state bit-identity check (counter-RNG + recent token window): */
                assert(memcmp(&ser_st[j], &par4_st[j], sizeof(PsSlotSamplerState)) == 0);
                assert(memcmp(&ser_st[j], &par8_st[j], sizeof(PsSlotSamplerState)) == 0);
            }
        }
    }

    /* Also verify scheduler-integrated ps_batch_sample_logits_multi vs serial ps_batch_sample_logits across C=1,4,16,32: */
    for (int ci = 0; ci < 4; ci++) {
        const int C = slot_counts[ci];
        PsBatchConfig bcfg;
        memset(&bcfg, 0, sizeof(bcfg));
        bcfg.max_slots = C;
        bcfg.max_step_tokens = 256;
        bcfg.prefill_chunk = 64;
        bcfg.kv_budget_tokens = 32768;
        bcfg.sampler_threads = 4;

        PsBatchScheduler *sched_ser = NULL;
        PsBatchScheduler *sched_par = NULL;
        assert(ps_batch_create(&bcfg, &sched_ser) == 0);
        assert(ps_batch_create(&bcfg, &sched_par) == 0);

        PsBatchTicket *tk_ser[32], *tk_par[32];
        int32_t prompt[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        for (int j = 0; j < C; j++) {
            PsBatchRequest req;
            memset(&req, 0, sizeof(req));
            req.client_id = j % 4;
            req.client_fd = -1;
            req.prompt_tokens = prompt;
            req.prompt_len = 8;
            req.max_tokens = 16;
            req.temperature = (j % 3 == 0) ? 0.0f : 0.80f;
            req.top_p = 0.90f;
            req.top_k = 32;
            req.min_p = (j % 2 == 0) ? 0.05f : 0.0f;
            req.repeat_penalty = 1.15f;
            req.presence_penalty = 0.10f;
            req.seed = (uint64_t)(9001 + j * 37);
            assert(ps_batch_submit(sched_ser, &req, &tk_ser[j]) == 0);
            assert(ps_batch_submit(sched_par, &req, &tk_par[j]) == 0);
        }

        PsBatchStepPlan p_ser, p_par;
        int ns = ps_batch_step(sched_ser, &p_ser);
        int np = ps_batch_step(sched_par, &p_par);
        assert(ns == C && np == C);

        for (int step = 0; step < 8; step++) {
            PsBatchSlotSampleIn ins[32];
            int32_t par_out[32];
            int32_t ser_out[32];
            for (int j = 0; j < C; j++) {
                float *lg = step_logits + (size_t)j * AC06_VOCAB;
                fill_deterministic_logits(lg, AC06_VOCAB, j, step + 100, 0);
                ser_out[j] = ps_batch_sample_logits(sched_ser, p_ser.items[j].req_id, lg, AC06_VOCAB);
                memset(&ins[j], 0, sizeof(ins[j]));
                ins[j].req_id = p_par.items[j].req_id;
                ins[j].logits = lg;
                ins[j].vocab_size = AC06_VOCAB;
                ins[j].banned_token = -1;
            }
            assert(ps_batch_sample_logits_multi(sched_par, ins, par_out, C) == 0);
            for (int j = 0; j < C; j++) {
                assert(par_out[j] == ser_out[j]);
                bool fin_s = false, fin_p = false;
                (void)ps_batch_publish_token(sched_ser, p_ser.items[j].req_id, ser_out[j], false, &fin_s);
                (void)ps_batch_publish_token(sched_par, p_par.items[j].req_id, par_out[j], false, &fin_p);
            }
            if (step < 7) {
                (void)ps_batch_step(sched_ser, &p_ser);
                (void)ps_batch_step(sched_par, &p_par);
            }
        }

        for (int j = 0; j < C; j++) {
            ps_batch_ticket_release(sched_ser, tk_ser[j]);
            ps_batch_ticket_release(sched_par, tk_par[j]);
        }
        ps_batch_destroy(sched_ser);
        ps_batch_destroy(sched_par);
    }

    free(step_logits);
    ps_sampler_pool_destroy(pool8);
    ps_sampler_pool_destroy(pool4);
}

typedef struct {
    double short_ttft_ms;
    double decode_itl_p99_ms;
    int    sub64_partial_wy_chunks;
    int    short_emit_view_idx; /* 0 = head view [0, n_head), >0 = waited behind heavy prefill */
} MixedLoadMetrics;

/* Modeled Qwen4-35B-A3B hybrid WY-64 batch view execution cost (ms):
   - Base GPU launch + attention/MoE weight stream: 8.0 ms per batch view
   - Chunked WY-64 tensor-core prefill / batched decode row: 0.035 ms/token
   - Sub-64 partial recurrent GDN chunk fallback (< 64 tokens when !emit): +0.22 ms/token sequential penalty! */
static double modeled_view_ms(int view_tokens, int sub64_penalty_tokens) {
    if (view_tokens <= 0) return 0.0;
    return 8.0 + 0.035 * (double)view_tokens + 0.22 * (double)sub64_penalty_tokens;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static MixedLoadMetrics run_c8_mixed_benchmark(bool enable_ac06_qos) {
    MixedLoadMetrics m;
    memset(&m, 0, sizeof(m));
    m.short_ttft_ms = -1.0;
    m.short_emit_view_idx = -1;

    PsBatchConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_slots = 8;
    cfg.max_step_tokens = 512;
    cfg.prefill_chunk = 512;
    cfg.prefill_chunk_min = enable_ac06_qos ? 64 : 16;
    cfg.adaptive_prefill = true;
    cfg.kv_budget_tokens = 65536;
    cfg.num_clients = 2;
    cfg.client_weights[0] = 1;
    cfg.client_weights[1] = 1;
    cfg.target_tpot_ns = 32000000; /* 32 ms step budget keeps P99 decode ITL <= 35 ms envelope */
    cfg.base_step_ns = 16000000;
    cfg.row_ns = 35000;
    cfg.n_ubatch = enable_ac06_qos ? 512 : 0;
    cfg.wy_min_chunk = enable_ac06_qos ? 64 : 0;

    PsBatchScheduler *sched = NULL;
    assert(ps_batch_create(&cfg, &sched) == 0);

    int32_t *long_prompt = (int32_t *)malloc(4096 * sizeof(int32_t));
    assert(long_prompt != NULL);
    for (int i = 0; i < 4096; i++) long_prompt[i] = (i * 13 + 7) % 1024;
    int32_t short_prompt[48];
    for (int i = 0; i < 48; i++) short_prompt[i] = (i * 5 + 3) % 1024;

    PsBatchTicket *dec_tk = NULL;
    PsBatchTicket *mid_tk = NULL;
    PsBatchTicket *long_tks[7];
    PsBatchTicket *short_tk = NULL;

    /* 1. Admit 1 active decoder (slot 0) and 5 4,096-token prompts (slots 1..5),
       leaving 2 slots free while 5 heavy prefills are already ahead in run_order! */
    {
        PsBatchRequest r;
        memset(&r, 0, sizeof(r));
        r.client_id = 0;
        r.client_fd = -1;
        r.prompt_tokens = short_prompt;
        r.prompt_len = 16;
        r.max_tokens = 96;
        assert(ps_batch_submit(sched, &r, &dec_tk) == 0);

        for (int i = 0; i < 5; i++) {
            PsBatchRequest rl;
            memset(&rl, 0, sizeof(rl));
            rl.client_id = 0;
            rl.client_fd = -1;
            rl.prompt_tokens = long_prompt;
            rl.prompt_len = 4096;
            rl.max_tokens = 4;
            assert(ps_batch_submit(sched, &rl, &long_tks[i]) == 0);
        }

        /* Warmup step 0: dec_tk finishes its 16-tok prompt & enters decode; long_tks[0..4] are in slots 1..5. */
        PsBatchStepPlan p0;
        int n0 = ps_batch_step(sched, &p0);
        assert(n0 >= 1);
        for (int k = 0; k < n0; k++) {
            if (p0.items[k].emit) {
                bool fin = false;
                (void)ps_batch_publish_token(sched, p0.items[k].req_id, 42, false, &fin);
            }
        }
    }

    /* 2. Now arrive at C = 8: 1 420-token prompt (leaving <64 residual budget to test WY-64 guard!),
       2 more 4,096-token prefills (7 total 4,096-token prefills!), and 1 short 48-token tool-turn
       admitted into slot 7 behind all active 4,096-token prefills! */
    {
        PsBatchRequest rm;
        memset(&rm, 0, sizeof(rm));
        rm.client_id = 1;
        rm.client_fd = -1;
        rm.prompt_tokens = long_prompt;
        rm.prompt_len = 420; /* 457 tpot_cap - 420 = 37 < 64 residual tokens -> triggers sub-64 slice without WY-64 guard! */
        rm.max_tokens = 4;
        assert(ps_batch_submit(sched, &rm, &mid_tk) == 0);

        PsBatchRequest rs;
        memset(&rs, 0, sizeof(rs));
        rs.client_id = 1;
        rs.client_fd = -1;
        rs.prompt_tokens = short_prompt;
        rs.prompt_len = 48;
        rs.max_tokens = 4;
        assert(ps_batch_submit(sched, &rs, &short_tk) == 0);

        for (int i = 5; i < 7; i++) {
            PsBatchRequest rl;
            memset(&rl, 0, sizeof(rl));
            rl.client_id = 0;
            rl.client_fd = -1;
            rl.prompt_tokens = long_prompt;
            rl.prompt_len = 4096;
            rl.max_tokens = 4;
            assert(ps_batch_submit(sched, &rl, &long_tks[i]) == 0);
        }
    }

    double sim_clock_ms = 0.0;
    double short_arrive_ms = sim_clock_ms;
    double last_dec_emit_ms = sim_clock_ms;
    double itl_samples[512];
    int n_itl = 0;
    int64_t dec_req_id = -1;

    for (int guard = 0; guard < 300; guard++) {
        PsBatchStepPlan plan;
        int n = ps_batch_step(sched, &plan);
        if (n == 0) break;
        if (dec_req_id < 0 && plan.items[0].is_decode) {
            dec_req_id = plan.items[0].req_id;
        }

        /* Count any sub-64 partial WY-GDN chunks when used > 0: */
        int seen_used = 0;
        for (int k = 0; k < n; k++) {
            const PsBatchWorkItem *it = &plan.items[k];
            if (!it->is_decode && !it->emit && seen_used > 0 && it->count < 64) {
                m.sub64_partial_wy_chunks += 1;
            }
            seen_used += it->count;
        }

        /* Execute batch views via cb_batch_view_size(off, n_batch=512, step_tokens, n_head_tokens): */
        int off = 0;
        int view_idx = 0;
        int item_cursor = 0;
        while (off < plan.step_tokens) {
            int vsz = ps_batch_view_size(off, 512, plan.step_tokens,
                                         enable_ac06_qos ? plan.n_head_tokens : -1);
            assert(vsz > 0);
            int view_end = off + vsz;
            int tok_acc = 0;
            int sub64_pen = 0;
            for (int k = 0; k < n; k++) {
                int i_start = tok_acc;
                int i_end = tok_acc + plan.items[k].count;
                tok_acc = i_end;
                if (i_end <= off || i_start >= view_end) continue;
                if (!plan.items[k].is_decode && !plan.items[k].emit && plan.items[k].count < 64) {
                    sub64_pen += plan.items[k].count;
                }
            }
            sim_clock_ms += modeled_view_ms(vsz, sub64_pen);

            /* Emit all items whose last token lands inside [0, view_end): */
            int cum = 0;
            for (int k = 0; k < n; k++) {
                cum += plan.items[k].count;
                if (k < item_cursor) continue;
                if (cum <= view_end) {
                    const PsBatchWorkItem *it = &plan.items[k];
                    if (it->emit) {
                        if (!it->is_decode && it->prompt_len == 48 && m.short_ttft_ms < 0.0) {
                            m.short_ttft_ms = sim_clock_ms - short_arrive_ms;
                            m.short_emit_view_idx = view_idx;
                        }
                        if (it->req_id == dec_req_id && n_itl < 512) {
                            itl_samples[n_itl++] = sim_clock_ms - last_dec_emit_ms;
                            last_dec_emit_ms = sim_clock_ms;
                        }
                        bool fin = false;
                        (void)ps_batch_publish_token(sched, it->req_id, 77, false, &fin);
                    }
                    item_cursor = k + 1;
                }
            }
            off = view_end;
            view_idx += 1;
        }
    }

    assert(m.short_ttft_ms > 0.0);
    assert(n_itl > 0);
    qsort(itl_samples, (size_t)n_itl, sizeof(double), cmp_double_asc);
    int p99_idx = (99 * n_itl + 99) / 100 - 1;
    if (p99_idx < 0) p99_idx = 0;
    if (p99_idx >= n_itl) p99_idx = n_itl - 1;
    m.decode_itl_p99_ms = itl_samples[p99_idx];

    ps_batch_ticket_release(sched, dec_tk);
    ps_batch_ticket_release(sched, mid_tk);
    for (int i = 0; i < 7; i++) ps_batch_ticket_release(sched, long_tks[i]);
    ps_batch_ticket_release(sched, short_tk);
    ps_batch_destroy(sched);
    free(long_prompt);
    return m;
}

static void test_spec_probe_share_and_clock_invariance(void) {
    PsBatchConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_slots = 16;
    cfg.max_step_tokens = 1024;
    cfg.prefill_chunk = 256;
    cfg.kv_budget_tokens = 65536;
    cfg.enable_ngram = true;
    cfg.enable_mtp = true;
    cfg.max_k_ngram = 4;
    cfg.max_k_mtp = 4;
    cfg.spec_alpha = 0.35;
    cfg.spec_probe_every = 8;
    cfg.spec_probe_far_every = 4;
    cfg.spec_probe_share = 0.005;
    cfg.n_streams_no_draft = 12;

    PsBatchScheduler *s_fast = NULL;
    PsBatchScheduler *s_slow = NULL;
    assert(ps_batch_create(&cfg, &s_fast) == 0);
    assert(ps_batch_create(&cfg, &s_slow) == 0);

    /* 1. N = 1 lone-stream clock-invariance via C scheduler API: */
    for (int i = 0; i < 24; i++) {
        PsSpecChoice cf = ps_batch_spec_choose_step(s_fast, 1, 1, 0, 0.0);
        PsSpecChoice cs = ps_batch_spec_choose_step(s_slow, 1, 1, 0, 0.0);
        assert(cf.source == PS_SPEC_MTP && cf.k == 4 && !cf.is_probe);
        assert(cs.source == cf.source && cs.k == cf.k && !cs.is_probe);
        ps_batch_spec_observe(s_fast, 1, cf.source, cf.k, cf.k, 4.0, 0.2);
        ps_batch_spec_observe(s_slow, 1, cs.source, cs.k, 0, 180.0, 65.0);
    }

    /* 2. Prefill-inclusive n_busy_streams >= 12 pauses MTP while keeping ngram_lookup: */
    PsSpecChoice c_busy_neural = ps_batch_spec_choose_step(s_fast, 12, 2, 0, 0.0);
    assert(c_busy_neural.source == PS_SPEC_NONE && c_busy_neural.k == 0 && c_busy_neural.mtp_pause_catchup);
    PsSpecChoice c_busy_ngram = ps_batch_spec_choose_step(s_fast, 12, 2, 3, 0.85);
    assert(c_busy_ngram.source == PS_SPEC_NGRAM_LOOKUP && c_busy_ngram.k > 0 && c_busy_ngram.mtp_pause_catchup);

    /* 3. Multi-stream (N = 2) < 0.5% probe-share bound across prose (0% acc) -> code (100% acc) shift: */
    PsBatchScheduler *s_prb = NULL;
    assert(ps_batch_create(&cfg, &s_prb) == 0);
    for (int stp = 0; stp < 80; stp++) {
        PsSpecChoice ch = ps_batch_spec_choose_step(s_prb, 2, 2, 0, 0.0);
        double ret_tok = 0.0, prb_cost = 0.0;
        int n_prb = 0;
        ps_batch_spec_probe_stats(s_prb, &ret_tok, &prb_cost, &n_prb);
        assert(prb_cost <= 0.005 * ret_tok + 1e-12);
        ps_batch_spec_observe(s_prb, 2, ch.source, ch.k, 0, 12.0 + 1.2 * (double)ch.k, ch.k > 0 ? 1.5 : 0.0);
    }
    assert(ps_batch_spec_choose(s_prb, 2, 0, 0.0).k == 0);

    for (int stp = 0; stp < 280; stp++) {
        PsSpecChoice ch = ps_batch_spec_choose_step(s_prb, 2, 2, 0, 0.0);
        double ret_tok = 0.0, prb_cost = 0.0;
        int n_prb = 0;
        ps_batch_spec_probe_stats(s_prb, &ret_tok, &prb_cost, &n_prb);
        assert(prb_cost <= 0.005 * ret_tok);
        ps_batch_spec_observe(s_prb, 2, ch.source, ch.k, ch.k, 12.0 + 0.8 * (double)ch.k, ch.k > 0 ? 0.8 : 0.0);
    }
    double final_ret = 0.0, final_cost = 0.0;
    int final_probes = 0;
    ps_batch_spec_probe_stats(s_prb, &final_ret, &final_cost, &final_probes);
    PsSpecChoice recovered = ps_batch_spec_choose(s_prb, 2, 0, 0.0);
    assert(final_probes > 0 && final_cost <= 0.005 * final_ret);
    assert(recovered.source == PS_SPEC_MTP && recovered.k >= 3);

    printf("  [spec-policy] probes=%d returned=%.0f probe_cost=%.3f share=%.4f%% (cap 0.5000%%) recovered_k=%d\n",
           final_probes, final_ret, final_cost,
           final_ret > 0.0 ? (100.0 * final_cost / final_ret) : 0.0, recovered.k);

    ps_batch_destroy(s_prb);
    ps_batch_destroy(s_slow);
    ps_batch_destroy(s_fast);
}

int main(void) {
    test_parallel_sampler_bit_identity();
    printf("  [multi-sampler] C={1,4,16,32} greedy + counter-RNG + bitmask + rollback: 100%% bit-identical to serial\n");

    MixedLoadMetrics base_m = run_c8_mixed_benchmark(false);
    MixedLoadMetrics ac06_m = run_c8_mixed_benchmark(true);
    printf("  [c8-mixed-qos] baseline: short_48tok_ttft=%.2f ms (view=%d) decode_itl_p99=%.2f ms sub64_wy_chunks=%d\n",
           base_m.short_ttft_ms, base_m.short_emit_view_idx, base_m.decode_itl_p99_ms, base_m.sub64_partial_wy_chunks);
    printf("  [c8-mixed-qos] ac06_qos: short_48tok_ttft=%.2f ms (view=%d) decode_itl_p99=%.2f ms sub64_wy_chunks=%d (TTFT speedup %.2fx)\n",
           ac06_m.short_ttft_ms, ac06_m.short_emit_view_idx, ac06_m.decode_itl_p99_ms, ac06_m.sub64_partial_wy_chunks,
           base_m.short_ttft_ms / ac06_m.short_ttft_ms);

    assert(base_m.sub64_partial_wy_chunks > 0);
    assert(ac06_m.sub64_partial_wy_chunks == 0);
    assert(ac06_m.short_emit_view_idx == 0);
    assert(ac06_m.short_ttft_ms < base_m.short_ttft_ms * 0.50);
    assert(ac06_m.decode_itl_p99_ms <= 35.0);

    test_spec_probe_share_and_clock_invariance();
    printf("ok serve_batch_ac06_test\n");
    return 0;
}
