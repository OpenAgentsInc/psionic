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
#define PS_MULTI_SAMPLER_PAR_MIN_SLOTS 4
#define PS_MULTI_SAMPLER_MAX_THREADS   16
#define PS_SLOT_HIST_WINDOW            256
#define PS_SLOT_MAX_DRAFT              16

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
    int n_ubatch;             /* >0 => tail-first prompt finishing with tail_max = min(max(n_ubatch/8,4),64) into [0, n_head) */
    int wy_min_chunk;         /* >0 => hybrid recurrent chunk floor (e.g. 64 for WY-64 GDN); defers sub-min_chunk partial slices when used > 0 */
    int n_streams_no_draft;   /* 0 => default 12; -1 => unlimited; >0 => busy-stream ceiling pausing neural drafters & MTP catch-up */
    int spec_probe_every;     /* 0 => default 8; -1 => disabled; >0 => neighbor-probe step cadence */
    int spec_probe_far_every; /* 0 => default 4; -1 => disabled; >0 => shorter-K probe cadence */
    double spec_probe_share;  /* 0 => default 0.005 (0.5% max cumulative token loss from probes) */
    int sampler_threads;      /* 0 => default 4; >=1 => worker threads for C >= 4 parallel multi-slot sampling */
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
    int n_head_tokens;        /* [0, n_head_tokens) holds active decode + tail-finishing prompts; -1 when disabled */
    int n_head_items;         /* items[0..n_head_items) belong to the head view [0, n_head_tokens) */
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
    bool is_probe;
    bool mtp_pause_catchup;
    double expected_probe_loss;
} PsSpecChoice;

typedef struct {
    float    temperature;
    float    top_p;
    int      top_k;
    float    min_p;
    float    repeat_penalty;
    float    presence_penalty;
    uint64_t rng_seed;         /* immutable per-slot base seed */
    uint64_t rng_counter;      /* monotonic per-slot counter incremented by 1 per stochastic draw */
    int32_t  recent_tokens[PS_SLOT_HIST_WINDOW];
    int      recent_len;       /* 0..PS_SLOT_HIST_WINDOW */
    int      total_accepted;   /* total tokens accepted by this slot sampler */
} PsSlotSamplerState;

typedef struct {
    PsSlotSamplerState *state;          /* distinct per slot job (updated in-place with accepted tokens) */
    PsSlotSamplerState *state_save;     /* optional: receives pre-step snapshot of *state for draft rollback */
    const float        *logits;         /* contiguous [n_rows * vocab_size], or NULL when row_logits is used */
    const float *const *row_logits;     /* optional [0..n_rows) row pointers when rows are non-contiguous */
    int                 vocab_size;     /* >= 1 */
    int                 n_rows;         /* draft_len + 1 (>= 1) */
    const int32_t      *draft_tokens;   /* [0..draft_len) when draft_len > 0 */
    int                 draft_len;      /* 0 for 1-token decode; 1..PS_SLOT_MAX_DRAFT for spec verification */
    const uint32_t     *token_bitmask;  /* optional packed allowed-token bitset ((mask[v>>5] >> (v&31)) & 1u) */
    int                 bitmask_words;  /* number of uint32_t words in token_bitmask (0 if NULL) */
    int32_t             banned_token;   /* optional single disallowed token (< 0 if none) */
    int32_t             accepted_tokens[PS_SLOT_MAX_DRAFT + 1];
    int                 n_emitted;      /* 1..draft_len+1 on success */
    int                 n_draft_accepted; /* 0..draft_len */
    int                 error_code;     /* 0 = ok, < 0 = invalid input or empty constrained vocabulary */
} PsSlotSampleJob;

typedef struct {
    int64_t         req_id;
    const float    *logits;
    int             vocab_size;
    const uint32_t *token_bitmask;
    int             bitmask_words;
    int32_t         banned_token;
} PsBatchSlotSampleIn;

typedef struct PsSamplerPool PsSamplerPool;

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
int ps_batch_sample_logits_multi(PsBatchScheduler *sched, const PsBatchSlotSampleIn *ins,
                                 int32_t *out_tokens, int n_slots);

/* Reusable parallel multi-slot sampler & speculative verifier pool:
   - C < 4 (or n_threads <= 1): executes inline on caller thread with 0 condvar/wakeup overhead.
   - C >= 4 (and n_threads >= 2): executes across persistent worker threads + caller thread. */
int  ps_sampler_pool_create(int n_threads, PsSamplerPool **out_pool);
void ps_sampler_pool_destroy(PsSamplerPool *pool);
void ps_slot_sampler_init(PsSlotSamplerState *st, uint64_t seed, float temperature,
                          float top_p, int top_k, float min_p,
                          float repeat_penalty, float presence_penalty,
                          const int32_t *prompt_tokens, int prompt_len);
void ps_slot_sampler_accept(PsSlotSamplerState *st, int32_t token_id);
void ps_slot_sampler_rollback(PsSlotSamplerState *st, const PsSlotSamplerState *saved,
                              const int32_t *kept_tokens, int n_kept);
uint64_t ps_slot_counter_rng_u64(uint64_t rng_seed, uint64_t counter);
int  ps_sampler_pool_sample_and_verify(PsSamplerPool *pool, PsSlotSampleJob *jobs, int n_jobs);

/* Tail-first prompt finishing & WY-64 recurrent min_chunk QoS controls (#authority serve-batch.coax). */
int  ps_batch_set_prefill_qos(PsBatchScheduler *sched, int n_ubatch, int wy_min_chunk);
void ps_batch_ensure_default_qos(PsBatchScheduler *sched, int default_n_ubatch, int default_wy_min_chunk);
int  ps_batch_prompt_tail_max(int n_ubatch);
int  ps_batch_view_size(int off, int n_batch, int batch_size, int n_head);
int  ps_batch_prefill_grant(int avail, int used, int remaining, int min_chunk);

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
PsSpecChoice ps_batch_spec_choose_step(PsBatchScheduler *sched, int n_busy_streams,
                                       int concurrency, int ngram_avail_k, double ngram_conf);
void ps_batch_spec_observe(PsBatchScheduler *sched, int concurrency, PsSpecSource source,
                           int drafted_k, int accepted_k, double verify_ms, double draft_ms);
void ps_batch_spec_probe_stats(PsBatchScheduler *sched, double *out_returned_tokens,
                               double *out_probe_cost_tokens, int *out_n_probes);

/* Live telemetry snapshot. */
void ps_batch_stats(PsBatchScheduler *sched, int *out_running, int *out_queued, int *out_kv_used);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_BATCH_SCHEDULER_H */
