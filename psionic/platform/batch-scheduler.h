/* Firm reason: 5 (thin thread-safe C11/C++14 OS condvar, socket POLLHUP probe, and
   ring-buffer wrapper around #authority psionic/lib/serve-batch.coax + spec-control.coax
   for qwen4-serve, inkling-serve, deepseek-tpu-serve, and ergo-tpu-serve). */
#ifndef PSIONIC_BATCH_SCHEDULER_H
#define PSIONIC_BATCH_SCHEDULER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef _WIN32
#include <pthread.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define PS_BATCH_MAX_SLOTS      96
#define PS_BATCH_MAX_POOL       192
#define PS_BATCH_RING_CAP       8192
#define PS_BATCH_MAX_STOP_IDS   8
#define PS_BATCH_SPEC_MAX_K     12

typedef enum {
    PS_SPEC_NONE         = 0,
    PS_SPEC_NGRAM_LOOKUP = 1,
    PS_SPEC_MTP          = 2,
    PS_SPEC_DSPARK       = 3,
    PS_SPEC_DFLASH2      = 4
} PsSpecSource;

typedef enum {
    PS_FINISH_NONE   = 0,
    PS_FINISH_LENGTH = 1,
    PS_FINISH_STOP   = 2,
    PS_FINISH_ABORT  = 3,
    PS_FINISH_ERROR  = 4
} PsFinishReason;

typedef struct {
    int max_slots;            /* 1..32 */
    int max_step_tokens;      /* max_slots..4096 (0 => auto max(512, max_slots*64)) */
    int prefill_chunk;        /* 1..max_step_tokens (0 => cb_live_default_chunk(max_slots)) */
    int kv_budget_tokens;     /* total KV token capacity across active slots */
    int state_overhead;       /* per-slot hybrid state charge in token units */
    int num_clients;          /* 1..8 (0 => default 8 equal-weight clients) */
    int client_weights[8];    /* 1..8 per client (0 => 1) */
    int64_t target_tpot_ns;   /* 0 => disabled; >0 => decode interactivity TPOT envelope */
    int64_t base_step_ns;     /* modeled 1-row step ns when target_tpot_ns > 0 */
    int64_t row_ns;           /* modeled marginal per-token ns when target_tpot_ns > 0 */
    /* SpeculationController initial configuration: */
    double spec_alpha;        /* 0 => default 0.20 */
    double ngram_bypass_conf; /* 0 => default 0.96 */
    bool enable_ngram;
    bool enable_mtp;
    bool enable_dspark;
    bool enable_dflash2;
    int max_k_ngram;          /* 1..8 (0 => 4) */
    int max_k_mtp;            /* 1..8 (0 => 2) */
    int max_k_dspark;         /* 1..8 (0 => 5) */
    int max_k_dflash2;        /* 1..8 (0 => 6) */
    double draft_ms_mtp;      /* initial T_draft estimate (ms) */
    double draft_ms_dspark;
    double draft_ms_dflash2;
    double init_base_ms;      /* 0 => default 14.0 ms */
    double init_gamma_ms;     /* 0 => default 1.2 ms */
    int prefill_chunk_min;    /* 0 => auto 128 when adaptive_prefill enabled */
    bool adaptive_prefill;    /* true => dynamic 4096..8192/512/256/128 chunking by active decode slots */
    int max_dec_burst;        /* max pure-decode steps between prefill chunks when over target_tpot_ns */
    bool high_vram_idle;      /* true => allow 8192-token idle prefill chunk when VRAM permits */
} PsBatchConfig;

typedef struct {
    int client_id;            /* 0..num_clients-1 */
    int client_fd;            /* >= 0 socket fd for POLLHUP disconnect check; -1 if none */
    const int32_t *prompt_tokens;
    int prompt_len;
    int max_tokens;
    float temperature;
    float top_p;
    int top_k;
    float min_p;
    float repeat_penalty;
    float presence_penalty;
    uint64_t seed;
    uint64_t salt_id;         /* tenant/cache isolation salt for shared-prefix fork */
    int num_stop_ids;
    int32_t stop_ids[PS_BATCH_MAX_STOP_IDS];
    void *user_ctx;           /* optional caller per-request context */
} PsBatchRequest;

typedef struct {
    int32_t token_id;
    int emitted_index;        /* 0-based index in completion */
    int cached_tokens;        /* prefix cache / shared-prefix fork tokens reused */
    PsFinishReason finish;    /* non-zero on final event */
    int64_t enqueue_ns;
    int64_t first_token_ns;
    int64_t event_ns;
} PsBatchEvent;

typedef struct {
    int slot;                 /* physical slot 0..max_slots-1 */
    int pool_idx;             /* scheduler pool index 0..63 */
    int64_t req_id;
    int pos;                  /* starting sequence position */
    int count;                /* tokens to process in this step */
    bool is_decode;           /* true => decode step at pos; false => prefill chunk [pos..pos+count) */
    bool emit;                /* true => last processed position emits a sampled token */
    int32_t pending_tok;      /* input token for single-token decode (last emitted token) */
    const int32_t *prompt_ptr;/* pointer to full prompt tokens [0..prompt_len) */
    int prompt_len;
    int max_tokens;
    int emitted_so_far;       /* emitted count BEFORE this step */
    uint64_t salt_id;
    void *user_ctx;
} PsBatchWorkItem;

typedef struct {
    int n_items;
    int step_tokens;
    int n_running_after;
    int n_queued_after;
    PsBatchWorkItem items[PS_BATCH_MAX_SLOTS];
    int n_aborted_slots;      /* slots freed BEFORE step due to POLLHUP / cancel */
    int aborted_slots[PS_BATCH_MAX_SLOTS];
    int n_retired_slots;      /* slots retired at end of step upon hitting max_tokens */
    int retired_slots[PS_BATCH_MAX_SLOTS];
    int prefill_chunk_limit;  /* dynamic prefill_chunk selected for this step */
} PsBatchStepPlan;

typedef struct {
    bool valid;
    int shared_len;           /* >= 64 shared prefix tokens (< each member's prompt_len) */
    uint64_t salt_id;
    const int32_t *shared_tokens;
    int64_t lead_req_id;
    int lead_pool_idx;
    int n_followers;
    int64_t follower_req_ids[PS_BATCH_MAX_SLOTS];
    int follower_pool_idxs[PS_BATCH_MAX_SLOTS];
} PsBatchForkPlan;

typedef struct {
    PsSpecSource source;
    int k;
    int bucket;
    double expected_tokens;
    double step_cost_ms;
    double tok_per_ms;
    double batch_tok_per_ms;
} PsSpecChoice;

typedef struct PsBatchTicket PsBatchTicket;
typedef struct PsBatchScheduler PsBatchScheduler;

/* Monotonic nanosecond clock helper. */
int64_t ps_batch_now_ns(void);

/* Non-blocking socket disconnect detector (POLLHUP / POLLERR / EOF FIN). */
bool ps_batch_socket_disconnected(int fd);

/* Lifecycle: create / signal shutdown / destroy scheduler. */
int ps_batch_create(const PsBatchConfig *cfg, PsBatchScheduler **out_sched);
void ps_batch_shutdown(PsBatchScheduler *sched);
void ps_batch_destroy(PsBatchScheduler *sched);

/* Submit a request from an HTTP worker thread; returns 0 and *out_ticket on admission to queue. */
int ps_batch_submit(PsBatchScheduler *sched, const PsBatchRequest *req, PsBatchTicket **out_ticket);

/* Block until the next emitted token event, finish, or timeout_ms (>0 ms, <0 infinite).
   Returns: 1 = event written to *out_ev, 0 = timeout, -1 = closed/shutdown. */
int ps_batch_wait_event(PsBatchScheduler *sched, PsBatchTicket *ticket, PsBatchEvent *out_ev, int timeout_ms);

/* Cancel an in-flight or queued ticket immediately (reclaiming KV & physical slot on next step). */
void ps_batch_cancel(PsBatchScheduler *sched, PsBatchTicket *ticket);

/* Release caller reference to ticket (cancels first if still active). */
void ps_batch_ticket_release(PsBatchScheduler *sched, PsBatchTicket *ticket);

/* Worker-side: block until work is queued/running or shutdown; returns false on shutdown. */
bool ps_batch_worker_wait(PsBatchScheduler *sched, int timeout_ms);

/* Worker-side: inspect waiting queue for >=64-token shared-prefix group (same salt_id)
   when at least 2 physical slots are free. Does not mutate state until ps_batch_commit_fork. */
bool ps_batch_plan_prefix_fork(PsBatchScheduler *sched, PsBatchForkPlan *out_fork);

/* Worker-side: advance filled cursor to shared_len (>=64) on a request after prefix restore/fork. */
int ps_batch_advance_prefix(PsBatchScheduler *sched, int64_t req_id, int shared_len);

typedef struct {
    int64_t        req_id;
    const int32_t *prompt_ptr;
    int            prompt_len;
    uint64_t       salt_id;
    void          *user_ctx;
} PsBatchUnfilledItem;

/* Worker-side: list queued/unfilled requests (filled == 0) so server can query prefix cache before stepping. */
int ps_batch_list_unfilled_queued(PsBatchScheduler *sched, PsBatchUnfilledItem *out, int cap);

/* Worker-side: record cached_tokens count reported back on PsBatchEvent for req_id. */
void ps_batch_set_cached_tokens(PsBatchScheduler *sched, int64_t req_id, int cached_tokens);

/* Worker-side: poll active/queued client sockets for POLLHUP, run #authority cb_live_step,
   and populate *out_plan. Returns number of work items (0 if idle). */
int ps_batch_step(PsBatchScheduler *sched, PsBatchStepPlan *out_plan);

/* Per-slot deterministic sampling (greedy argmax at temperature <= 0, isolated per-slot RNG
   at temperature > 0 with optional top_k, top_p, min_p, repeat_penalty, presence_penalty). */
bool ps_batch_is_pure_greedy(PsBatchScheduler *sched, int64_t req_id);
bool ps_batch_get_sample_cfg(PsBatchScheduler *sched, int64_t req_id,
                             float *out_temperature, float *out_top_p, int *out_top_k,
                             float *out_min_p, float *out_repeat_penalty,
                             float *out_presence_penalty, uint64_t *out_rng);
void ps_batch_set_rng(PsBatchScheduler *sched, int64_t req_id, uint64_t rng);
int32_t ps_batch_sample_logits(PsBatchScheduler *sched, int64_t req_id,
                               const float *logits, int vocab_size);

/* Worker-side: publish an emitted token for req_id. Automatically checks stop_ids & max_tokens;
   if finished (stop or max_tokens), reclaims scheduler slot immediately and sets *out_finished = true. */
int ps_batch_publish_token(PsBatchScheduler *sched, int64_t req_id, int32_t token_id,
                           bool is_extra_spec_token, bool *out_finished);

/* Worker-side: abort a request with PS_FINISH_ERROR (waking HTTP waiter & freeing slot). */
void ps_batch_fail_request(PsBatchScheduler *sched, int64_t req_id);

/* Worker-side: check if req_id was cancelled or its client socket disconnected. */
bool ps_batch_is_aborted(PsBatchScheduler *sched, int64_t req_id);

/* Worker-side: detach and abort an active request immediately mid-step. Returns >=0 physical slot if running, -1 otherwise. */
int ps_batch_abort_request(PsBatchScheduler *sched, int64_t req_id);

/* Worker-side: feed measured GPU decode & prefill nanosecond step timings into #authority adaptive pacing. */
void ps_batch_observe_step_timing(PsBatchScheduler *sched, int n_dec, int64_t dec_ns,
                                  int pf_tokens, int64_t pf_ns);

/* Thread-safe read of the latest dynamic prefill_chunk limit. */
int ps_batch_last_prefill_chunk(PsBatchScheduler *sched);

/* Fast CPU suffix N-gram draft proposer over a request's prompt + generated token history. */
int ps_batch_propose_ngram(PsBatchScheduler *sched, int64_t req_id, int max_k,
                           int32_t *out_drafts, double *out_conf);

/* Thread-safe wrappers around #authority SpeculationController (spec-control.coax). */
PsSpecChoice ps_batch_spec_choose(PsBatchScheduler *sched, int concurrency,
                                  int ngram_avail_k, double ngram_conf);
void ps_batch_spec_observe(PsBatchScheduler *sched, int concurrency, PsSpecSource source,
                           int drafted_k, int accepted_k, double verify_ms, double draft_ms);

/* Live telemetry snapshot. */
void ps_batch_stats(PsBatchScheduler *sched, int *out_running, int *out_queued, int *out_kv_used);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_BATCH_SCHEDULER_H */
