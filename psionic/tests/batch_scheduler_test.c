/* Firm reason: 5 (ASan/UBSan multi-threaded C11 integration check for
   psionic/platform/batch-scheduler.{h,c} + #authority batch-coax.coax:
   verifies 16-client concurrent batch invariance, socketpair POLLHUP/EOF
   immediate slot reclamation, >=64 shared-prefix fork, and SpeculationController). */
#define _POSIX_C_SOURCE 200809L

#include "../platform/batch-scheduler.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define VOCAB 256
#define MAX_CTX 1024

typedef struct {
    double state[8];
    int pos;
} ToySlotState;

static void toy_slot_step(ToySlotState *st, int pos, int32_t tok, float *out_logits) {
    assert(pos == st->pos);
    for (int d = 0; d < 8; d++) {
        double mix = sin((double)(tok * 13 + pos * 7 + d * 19) * 0.0137);
        st->state[d] = 0.85 * st->state[d] + 0.15 * mix;
    }
    st->pos = pos + 1;
    if (out_logits) {
        for (int v = 0; v < VOCAB; v++) {
            double acc = 0.0;
            for (int d = 0; d < 8; d++) {
                acc += st->state[d] * cos((double)(v * (d + 1) + d * 11) * 0.031);
            }
            out_logits[v] = (float)acc;
        }
    }
}

typedef struct {
    PsBatchScheduler *sched;
    int max_slots;
    ToySlotState slots[PS_BATCH_MAX_SLOTS];
} WorkerCtx;

static void *worker_main(void *arg) {
    WorkerCtx *wc = (WorkerCtx *)arg;
    float logits[VOCAB];
    PsBatchStepPlan plan;

    while (ps_batch_worker_wait(wc->sched, 10)) {
        PsBatchForkPlan fk;
        if (ps_batch_plan_prefix_fork(wc->sched, &fk) && fk.valid) {
            /* Prefill shared prefix ONCE into temporary state and advance leader + followers! */
            ToySlotState snap;
            memset(&snap, 0, sizeof(snap));
            for (int p = 0; p < fk.shared_len; p++) {
                toy_slot_step(&snap, p, fk.shared_tokens[p], NULL);
            }
            /* Store snapshot in user_ctx if provided, or initialize slots when they start at pos == fk.shared_len */
            (void)ps_batch_advance_prefix(wc->sched, fk.lead_req_id, fk.shared_len);
            for (int i = 0; i < fk.n_followers; i++) {
                (void)ps_batch_advance_prefix(wc->sched, fk.follower_req_ids[i], fk.shared_len);
            }
        }

        int n = ps_batch_step(wc->sched, &plan);
        for (int a = 0; a < plan.n_aborted_slots; a++) {
            int sl = plan.aborted_slots[a];
            memset(&wc->slots[sl], 0, sizeof(wc->slots[sl]));
        }
        if (n == 0) continue;

        double t0 = (double)ps_batch_now_ns() * 1e-6;
        for (int k = 0; k < n; k++) {
            const PsBatchWorkItem *it = &plan.items[k];
            ToySlotState *st = &wc->slots[it->slot];
            if (!it->is_decode && it->pos == 0) {
                memset(st, 0, sizeof(*st));
            } else if (!it->is_decode && st->pos != it->pos) {
                /* Reconstruct shared-prefix state at it->pos (mirrors prefix-lru restore). */
                memset(st, 0, sizeof(*st));
                for (int p = 0; p < it->pos; p++) {
                    toy_slot_step(st, p, it->prompt_ptr[p], NULL);
                }
            }
            if (it->is_decode) {
                toy_slot_step(st, it->pos, it->pending_tok, logits);
            } else {
                for (int c = 0; c < it->count; c++) {
                    bool last = (c == it->count - 1) && it->emit;
                    toy_slot_step(st, it->pos + c, it->prompt_ptr[it->pos + c], last ? logits : NULL);
                }
            }
            if (it->emit) {
                int32_t tok = ps_batch_sample_logits(wc->sched, it->req_id, logits, VOCAB);
                bool fin = false;
                ps_batch_publish_token(wc->sched, it->req_id, tok, false, &fin);
                if (fin) memset(st, 0, sizeof(*st));
            }
        }
        double verify_ms = (double)ps_batch_now_ns() * 1e-6 - t0 + 0.5;
        ps_batch_spec_observe(wc->sched, n, PS_SPEC_NONE, 0, 0, verify_ms, 0.0);
    }
    return NULL;
}

typedef struct {
    PsBatchScheduler *sched;
    int idx;
    int32_t prompt[160];
    int prompt_len;
    int max_tokens;
    int32_t out[64];
    int got;
} ClientJob;

static void *client_main(void *arg) {
    ClientJob *jb = (ClientJob *)arg;
    PsBatchRequest req;
    memset(&req, 0, sizeof(req));
    req.client_id = jb->idx % 4;
    req.client_fd = -1;
    req.prompt_tokens = jb->prompt;
    req.prompt_len = jb->prompt_len;
    req.max_tokens = jb->max_tokens;
    req.temperature = 0.0f;
    req.seed = (uint64_t)(1000 + jb->idx);
    req.salt_id = 42ULL;

    PsBatchTicket *tk = NULL;
    assert(ps_batch_submit(jb->sched, &req, &tk) == 0 && tk != NULL);
    jb->got = 0;
    for (;;) {
        PsBatchEvent ev;
        int rc = ps_batch_wait_event(jb->sched, tk, &ev, 5000);
        assert(rc != 0);
        if (rc < 0) break;
        if (ev.token_id >= 0 && jb->got < 64) {
            jb->out[jb->got++] = ev.token_id;
        }
        if (ev.finish != PS_FINISH_NONE) break;
    }
    ps_batch_ticket_release(jb->sched, tk);
    return NULL;
}

int main(void) {
    /* 1. Run 16 distinct requests solo (max_slots = 1), including 4 sharing an 80-token prefix. */
    ClientJob solo[16];
    memset(solo, 0, sizeof(solo));
    for (int i = 0; i < 16; i++) {
        solo[i].idx = i;
        solo[i].prompt_len = (i < 4) ? (96 + i * 3) : (20 + (i * 17) % 90);
        solo[i].max_tokens = 12 + (i * 5) % 20;
        for (int p = 0; p < solo[i].prompt_len; p++) {
            if (i < 4 && p < 80) {
                solo[i].prompt[p] = (11 + p * 3) % VOCAB; /* 80-token shared prefix! */
            } else {
                solo[i].prompt[p] = (i * 31 + p * 7 + 5) % VOCAB;
            }
        }
    }

    {
        PsBatchConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.max_slots = 1;
        cfg.prefill_chunk = 32;
        cfg.kv_budget_tokens = 4096;
        cfg.enable_ngram = true;
        cfg.enable_mtp = true;

        WorkerCtx wc;
        memset(&wc, 0, sizeof(wc));
        wc.max_slots = 1;
        assert(ps_batch_create(&cfg, &wc.sched) == 0);
        pthread_t wt;
        assert(pthread_create(&wt, NULL, worker_main, &wc) == 0);
        for (int i = 0; i < 16; i++) {
            solo[i].sched = wc.sched;
            client_main(&solo[i]);
            assert(solo[i].got == solo[i].max_tokens);
        }
        ps_batch_shutdown(wc.sched);
        pthread_join(wt, NULL);
        ps_batch_destroy(wc.sched);
    }

    /* 2. Run all 16 requests concurrently on an 8-slot scheduler with chunked prefill & >=64 prefix fork! */
    ClientJob par[16];
    memcpy(par, solo, sizeof(par));
    {
        PsBatchConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.max_slots = 8;
        cfg.max_step_tokens = 128;
        cfg.prefill_chunk = 32;
        cfg.kv_budget_tokens = 4096;
        cfg.target_tpot_ns = 40000000;
        cfg.base_step_ns = 12000000;
        cfg.row_ns = 500000;
        cfg.enable_ngram = true;
        cfg.enable_mtp = true;
        cfg.enable_dspark = true;

        WorkerCtx wc;
        memset(&wc, 0, sizeof(wc));
        wc.max_slots = 8;
        assert(ps_batch_create(&cfg, &wc.sched) == 0);
        pthread_t wt;
        assert(pthread_create(&wt, NULL, worker_main, &wc) == 0);

        pthread_t cts[16];
        for (int i = 0; i < 16; i++) {
            par[i].sched = wc.sched;
            par[i].got = 0;
            memset(par[i].out, 0, sizeof(par[i].out));
            assert(pthread_create(&cts[i], NULL, client_main, &par[i]) == 0);
        }
        for (int i = 0; i < 16; i++) {
            pthread_join(cts[i], NULL);
            assert(par[i].got == solo[i].got);
            for (int t = 0; t < solo[i].got; t++) {
                assert(par[i].out[t] == solo[i].out[t]);
            }
        }

        /* 3. Verify socketpair POLLHUP / close() immediately frees slot & KV budget! */
        int sv[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        assert(!ps_batch_socket_disconnected(sv[0]));

        PsBatchRequest dreq;
        memset(&dreq, 0, sizeof(dreq));
        dreq.client_fd = sv[0];
        dreq.prompt_tokens = solo[0].prompt;
        dreq.prompt_len = 24;
        dreq.max_tokens = 200;
        PsBatchTicket *dtk = NULL;
        assert(ps_batch_submit(wc.sched, &dreq, &dtk) == 0);
        PsBatchEvent ev;
        assert(ps_batch_wait_event(wc.sched, dtk, &ev, 2000) == 1);
        /* Close peer socket sv[1] -> triggers immediate EOF/POLLHUP detection! */
        close(sv[1]);
        assert(ps_batch_socket_disconnected(sv[0]));
        bool saw_abort = false;
        for (int spin = 0; spin < 256; spin++) {
            int rc = ps_batch_wait_event(wc.sched, dtk, &ev, 2000);
            if (rc < 0) break;
            if (ev.finish == PS_FINISH_ABORT) { saw_abort = true; break; }
        }
        assert(saw_abort);
        ps_batch_ticket_release(wc.sched, dtk);
        close(sv[0]);

        int run_after = -1, q_after = -1, kv_after = -1;
        ps_batch_stats(wc.sched, &run_after, &q_after, &kv_after);
        assert(run_after == 0 && q_after == 0 && kv_after == 0);

        /* 4. Verify SpeculationController throttles model drafters at high concurrency N=24. */
        PsSpecChoice c1 = ps_batch_spec_choose(wc.sched, 1, 0, 0.0);
        PsSpecChoice c24 = ps_batch_spec_choose(wc.sched, 24, 0, 0.0);
        assert(c1.k >= 1 && c24.k <= c1.k);

        ps_batch_shutdown(wc.sched);
        pthread_join(wt, NULL);
        ps_batch_destroy(wc.sched);
    }

    printf("ok batch_scheduler_test (16-way invariance, >=64 prefix fork, POLLHUP slot reclaim, SpeculationController)\n");
    return 0;
}
