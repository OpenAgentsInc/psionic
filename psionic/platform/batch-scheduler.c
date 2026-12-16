/* Firm reason: 5 (thin thread-safe C11/C++14 OS condvar, socket POLLHUP probe, and
   event queue wrapper around #authority psionic/lib/serve-batch.coax + spec-control.coax
   for qwen4-serve, inkling-serve, deepseek-tpu-serve, and ergo-tpu-serve). */
#ifndef _WIN32
#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "batch-scheduler.h"
#include "batch-coax.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <windows.h>
#else
#include <poll.h>
#include <sys/socket.h>
#endif

struct PsBatchTicket {
#ifdef _WIN32
    CONDITION_VARIABLE cv;
#else
    pthread_cond_t cv;
#endif
    int ref_count;
    int64_t req_id;
    int pool_idx;
    int phys_slot;
    int client_id;
    int client_fd;
    uint64_t salt_id;
    void *user_ctx;

    int32_t *hist_tokens;     /* prompt_tokens followed by emitted tokens [prompt_len + max_tokens] */
    int prompt_len;
    int max_tokens;
    int hist_len;
    int emitted_count;
    int cached_tokens;
    int32_t pending_tok;

    float temperature;
    float top_p;
    int top_k;
    float min_p;
    float repeat_penalty;
    float presence_penalty;
    uint64_t rng_state;
    int num_stop_ids;
    int32_t stop_ids[PS_BATCH_MAX_STOP_IDS];

    int64_t enqueue_ns;
    int64_t first_token_ns;

    bool cancel_requested;
    bool cb_released;         /* true once cb_live_step retired or cb_live_release freed it */
    bool done;
    PsBatchTicket *next_retiring;

    PsBatchEvent *events;
    int ev_cap;
    int ev_head;
    int ev_count;
};

struct PsBatchScheduler {
#ifdef _WIN32
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE worker_cv;
#else
    pthread_mutex_t mu;
    pthread_cond_t worker_cv;
#endif
    bool shutdown_flag;
    coax_t_CbLiveState cb;
    coax_t_ScController sc;
    PsBatchTicket *by_pool[PS_BATCH_MAX_POOL];
    PsBatchTicket *retiring_head;
    float *sample_scratch;
    int *sample_idx;
    int sample_cap;
    double ewma_dec_ns;
    double ewma_pf_tok_ns;
};

/* ---- Portable Synchronization & Clock Helpers ----------------------------- */

static void bs_lock(PsBatchScheduler *s) {
#ifdef _WIN32
    EnterCriticalSection(&s->mu);
#else
    pthread_mutex_lock(&s->mu);
#endif
}

static void bs_unlock(PsBatchScheduler *s) {
#ifdef _WIN32
    LeaveCriticalSection(&s->mu);
#else
    pthread_mutex_unlock(&s->mu);
#endif
}

static void bs_signal_worker(PsBatchScheduler *s) {
#ifdef _WIN32
    WakeConditionVariable(&s->worker_cv);
#else
    pthread_cond_signal(&s->worker_cv);
#endif
}

static void bs_broadcast_worker(PsBatchScheduler *s) {
#ifdef _WIN32
    WakeAllConditionVariable(&s->worker_cv);
#else
    pthread_cond_broadcast(&s->worker_cv);
#endif
}

static void bs_signal_ticket(PsBatchTicket *t) {
#ifdef _WIN32
    WakeAllConditionVariable(&t->cv);
#else
    pthread_cond_broadcast(&t->cv);
#endif
}

static void bs_cond_wait_ms(
#ifdef _WIN32
    CONDITION_VARIABLE *cv, CRITICAL_SECTION *mu,
#else
    pthread_cond_t *cv, pthread_mutex_t *mu,
#endif
    int timeout_ms) {
#ifdef _WIN32
    DWORD dw = (timeout_ms < 0) ? INFINITE : (DWORD)timeout_ms;
    (void)SleepConditionVariableCS(cv, mu, dw);
#else
    if (timeout_ms < 0) {
        pthread_cond_wait(cv, mu);
        return;
    }
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    int64_t add_ns = (int64_t)timeout_ms * 1000000LL;
    ts.tv_sec += (time_t)(add_ns / 1000000000LL);
    ts.tv_nsec += (long)(add_ns % 1000000000LL);
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1000000000L;
    }
    (void)pthread_cond_timedwait(cv, mu, &ts);
#endif
}

int64_t ps_batch_now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (int64_t)((cnt.QuadPart / freq.QuadPart) * 1000000000LL +
                     ((cnt.QuadPart % freq.QuadPart) * 1000000000LL) / freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
#endif
}

bool ps_batch_socket_disconnected(int fd) {
    if (fd < 0) return false;
#ifdef _WIN32
    u_long avail = 0;
    if (ioctlsocket((SOCKET)fd, FIONREAD, &avail) != 0) return true;
    char b = 0;
    int r = recv((SOCKET)fd, &b, 1, MSG_PEEK);
    if (r == 0) return true;
    if (r < 0) {
        int err = WSAGetLastError();
        if (err != WSAEWOULDBLOCK) return true;
    }
    return false;
#else
    struct pollfd pfd;
    pfd.fd = fd;
#ifdef POLLRDHUP
    pfd.events = POLLIN | POLLRDHUP;
#else
    pfd.events = POLLIN;
#endif
    pfd.revents = 0;
    int rc = poll(&pfd, 1, 0);
    if (rc < 0) return errno != EINTR;
    if (rc == 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
#ifdef POLLRDHUP
    if (pfd.revents & POLLRDHUP) return true;
#endif
    if (pfd.revents & POLLIN) {
        char b = 0;
#ifdef MSG_DONTWAIT
        ssize_t n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
#else
        ssize_t n = recv(fd, &b, 1, MSG_PEEK);
#endif
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
#endif
}

static void bs_ticket_unref_locked(PsBatchTicket *t) {
    if (!t) return;
    t->ref_count -= 1;
    if (t->ref_count > 0) return;
#ifndef _WIN32
    pthread_cond_destroy(&t->cv);
#endif
    free(t->hist_tokens);
    free(t->events);
    free(t);
}

static void bs_push_event_locked(PsBatchTicket *t, int32_t tok, int idx, PsFinishReason fin, int64_t now) {
    if (t->ev_count >= t->ev_cap) return;
    int pos = (t->ev_head + t->ev_count) % t->ev_cap;
    t->events[pos].token_id = tok;
    t->events[pos].emitted_index = idx;
    t->events[pos].cached_tokens = t->cached_tokens;
    t->events[pos].finish = fin;
    t->events[pos].enqueue_ns = t->enqueue_ns;
    t->events[pos].first_token_ns = t->first_token_ns;
    t->events[pos].event_ns = now;
    t->ev_count += 1;
    bs_signal_ticket(t);
}

static PsBatchTicket *bs_find_ticket_locked(PsBatchScheduler *s, int64_t req_id) {
    if (req_id < 1) return NULL;
    for (int p = 0; p < PS_BATCH_MAX_POOL; p++) {
        PsBatchTicket *t = s->by_pool[p];
        if (t && t->req_id == req_id) return t;
    }
    for (PsBatchTicket *t = s->retiring_head; t != NULL; t = t->next_retiring) {
        if (t->req_id == req_id) return t;
    }
    return NULL;
}

static bool bs_unlink_retiring_locked(PsBatchScheduler *s, PsBatchTicket *target) {
    PsBatchTicket **pp = &s->retiring_head;
    while (*pp) {
        if (*pp == target) {
            *pp = target->next_retiring;
            target->next_retiring = NULL;
            return true;
        }
        pp = &(*pp)->next_retiring;
    }
    return false;
}

static uint64_t bs_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* ---- Scheduler Lifecycle -------------------------------------------------- */

int ps_batch_create(const PsBatchConfig *cfg, PsBatchScheduler **out_sched) {
    if (!cfg || !out_sched) return -1;
    *out_sched = NULL;

    coax_t_CbLiveConfig lcfg;
    memset(&lcfg, 0, sizeof(lcfg));
    lcfg.max_slots = cfg->max_slots;
    int def_chunk = cfg->adaptive_prefill
                    ? (cfg->high_vram_idle ? 8192 : 4096)
                    : (int)cb_live_default_chunk((int64_t)cfg->max_slots);
    int chunk = cfg->prefill_chunk > 0 ? cfg->prefill_chunk : def_chunk;
    int step_tok = cfg->max_step_tokens > 0 ? cfg->max_step_tokens : (chunk > cfg->max_slots * 64 ? chunk : cfg->max_slots * 64);
    if (step_tok > 8192) step_tok = 8192;
    if (step_tok < cfg->max_slots) step_tok = cfg->max_slots;
    if (chunk > step_tok) chunk = step_tok;
    lcfg.max_step_tokens = step_tok;
    lcfg.prefill_chunk = chunk;
    lcfg.adaptive_prefill = cfg->adaptive_prefill;
    lcfg.high_vram_idle = cfg->high_vram_idle;
    if (cfg->prefill_chunk_min > 0) {
        lcfg.prefill_chunk_min = cfg->prefill_chunk_min > chunk ? chunk : cfg->prefill_chunk_min;
    } else {
        lcfg.prefill_chunk_min = 0;
    }
    lcfg.max_dec_burst = cfg->max_dec_burst > 0 ? (cfg->max_dec_burst > 8192 ? 8192 : cfg->max_dec_burst) : 0;
    lcfg.kv_budget = cfg->kv_budget_tokens;
    lcfg.state_overhead = cfg->state_overhead;
    lcfg.clients = cfg->num_clients > 0 ? cfg->num_clients : 8;
    for (int c = 0; c < lcfg.clients && c < 8; c++) {
        lcfg.weight.e[c] = cfg->client_weights[c] > 0 ? cfg->client_weights[c] : 1;
    }
    lcfg.target_tpot_ns = cfg->target_tpot_ns;
    lcfg.base_step_ns = cfg->base_step_ns > 0 ? cfg->base_step_ns : (cfg->target_tpot_ns > 0 ? 12000000LL : 0LL);
    lcfg.row_ns = cfg->row_ns > 0 ? cfg->row_ns : (cfg->target_tpot_ns > 0 ? 80000LL : 0LL);

    coax_t_CbLiveState cb = cb_live_init(lcfg);
    if (cb.status != COAX_CbStatus_ok) return -2;

    coax_t_ScConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.alpha = cfg->spec_alpha > 0.0 ? cfg->spec_alpha : 0.20;
    scfg.ngram_bypass_conf = cfg->ngram_bypass_conf > 0.0 ? cfg->ngram_bypass_conf : 0.96;
    scfg.enabled.e[0] = true;
    scfg.enabled.e[1] = cfg->enable_ngram;
    scfg.enabled.e[2] = cfg->enable_mtp;
    scfg.enabled.e[3] = cfg->enable_dspark;
    scfg.enabled.e[4] = cfg->enable_dflash2;
    scfg.max_k.e[1] = cfg->max_k_ngram > 0 ? (cfg->max_k_ngram > 8 ? 8 : cfg->max_k_ngram) : 4;
    scfg.max_k.e[2] = cfg->max_k_mtp > 0 ? (cfg->max_k_mtp > 8 ? 8 : cfg->max_k_mtp) : 2;
    scfg.max_k.e[3] = cfg->max_k_dspark > 0 ? (cfg->max_k_dspark > 8 ? 8 : cfg->max_k_dspark) : 5;
    scfg.max_k.e[4] = cfg->max_k_dflash2 > 0 ? (cfg->max_k_dflash2 > 8 ? 8 : cfg->max_k_dflash2) : 6;
    scfg.init_draft_ms.e[1] = 0.0;
    scfg.init_draft_ms.e[2] = cfg->draft_ms_mtp >= 0.0 ? cfg->draft_ms_mtp : 1.5;
    scfg.init_draft_ms.e[3] = cfg->draft_ms_dspark >= 0.0 ? cfg->draft_ms_dspark : 2.5;
    scfg.init_draft_ms.e[4] = cfg->draft_ms_dflash2 >= 0.0 ? cfg->draft_ms_dflash2 : 2.0;
    scfg.init_accept = 0.72;

    double base0 = cfg->init_base_ms > 0.0 ? cfg->init_base_ms : 14.0;
    double gam0  = cfg->init_gamma_ms > 0.0 ? cfg->init_gamma_ms : 1.2;
    static const double b_mult[6] = {1.0, 1.10, 1.25, 1.55, 2.20, 3.60};
    static const double g_mult[6] = {1.0, 1.40, 2.20, 4.50, 9.50, 20.0};
    for (int b = 0; b < 6; b++) {
        scfg.init_base_ms.e[b] = base0 * b_mult[b];
        scfg.init_gamma_ms.e[b] = gam0 * g_mult[b];
    }
    coax_t_ScController sc = sc_init(scfg);
    if (sc.status != COAX_ScStatus_ok) return -3;

    PsBatchScheduler *s = (PsBatchScheduler *)calloc(1, sizeof(*s));
    if (!s) return -4;
#ifdef _WIN32
    InitializeCriticalSection(&s->mu);
    InitializeConditionVariable(&s->worker_cv);
#else
    pthread_mutex_init(&s->mu, NULL);
    pthread_cond_init(&s->worker_cv, NULL);
#endif
    s->cb = cb;
    s->sc = sc;
    s->ewma_dec_ns = (double)(lcfg.base_step_ns > 0 ? lcfg.base_step_ns : 15000000LL);
    s->ewma_pf_tok_ns = (double)(lcfg.row_ns > 0 ? lcfg.row_ns : 500000LL);
    *out_sched = s;
    return 0;
}

void ps_batch_shutdown(PsBatchScheduler *s) {
    if (!s) return;
    bs_lock(s);
    s->shutdown_flag = true;
    int64_t now = ps_batch_now_ns();
    for (int p = 0; p < PS_BATCH_MAX_POOL; p++) {
        PsBatchTicket *t = s->by_pool[p];
        if (t && !t->done) {
            t->done = true;
            bs_push_event_locked(t, -1, t->emitted_count, PS_FINISH_ABORT, now);
        }
    }
    for (PsBatchTicket *t = s->retiring_head; t != NULL; t = t->next_retiring) {
        if (!t->done) {
            t->done = true;
            bs_push_event_locked(t, -1, t->emitted_count, PS_FINISH_ABORT, now);
        }
    }
    bs_broadcast_worker(s);
    bs_unlock(s);
}

void ps_batch_destroy(PsBatchScheduler *s) {
    if (!s) return;
    ps_batch_shutdown(s);
    bs_lock(s);
    for (int p = 0; p < PS_BATCH_MAX_POOL; p++) {
        if (s->by_pool[p]) {
            PsBatchTicket *t = s->by_pool[p];
            s->by_pool[p] = NULL;
            bs_ticket_unref_locked(t);
        }
    }
    while (s->retiring_head) {
        PsBatchTicket *t = s->retiring_head;
        s->retiring_head = t->next_retiring;
        t->next_retiring = NULL;
        bs_ticket_unref_locked(t);
    }
    free(s->sample_scratch);
    free(s->sample_idx);
    bs_unlock(s);
#ifdef _WIN32
    DeleteCriticalSection(&s->mu);
#else
    pthread_cond_destroy(&s->worker_cv);
    pthread_mutex_destroy(&s->mu);
#endif
    free(s);
}

/* ---- Client Request Submission, Event Wait, & Cancellation ---------------- */

int ps_batch_submit(PsBatchScheduler *s, const PsBatchRequest *req, PsBatchTicket **out_ticket) {
    if (!s || !req || !out_ticket || !req->prompt_tokens || req->prompt_len < 1 || req->max_tokens < 1) {
        return -1;
    }
    *out_ticket = NULL;

    size_t hist_cap = (size_t)req->prompt_len + (size_t)req->max_tokens + 16u;
    int ev_cap = req->max_tokens + 8;
    if (ev_cap < 64) ev_cap = 64;

    PsBatchTicket *t = (PsBatchTicket *)calloc(1, sizeof(*t));
    if (!t) return -2;
    t->hist_tokens = (int32_t *)malloc(hist_cap * sizeof(int32_t));
    t->events = (PsBatchEvent *)calloc((size_t)ev_cap, sizeof(PsBatchEvent));
    if (!t->hist_tokens || !t->events) {
        free(t->hist_tokens);
        free(t->events);
        free(t);
        return -2;
    }
#ifdef _WIN32
    InitializeConditionVariable(&t->cv);
#else
    pthread_cond_init(&t->cv, NULL);
#endif
    memcpy(t->hist_tokens, req->prompt_tokens, (size_t)req->prompt_len * sizeof(int32_t));
    t->prompt_len = req->prompt_len;
    t->max_tokens = req->max_tokens;
    t->hist_len = req->prompt_len;
    t->pending_tok = req->prompt_tokens[req->prompt_len - 1];
    t->client_id = req->client_id >= 0 ? (req->client_id % (int)s->cb.cfg.clients) : 0;
    t->client_fd = req->client_fd;
    t->salt_id = req->salt_id;
    t->user_ctx = req->user_ctx;
    t->temperature = req->temperature;
    t->top_p = req->top_p > 0.0f ? req->top_p : 1.0f;
    t->top_k = req->top_k;
    t->min_p = req->min_p;
    t->repeat_penalty = req->repeat_penalty > 0.0f ? req->repeat_penalty : 1.0f;
    t->presence_penalty = req->presence_penalty;
    t->rng_state = req->seed ^ 0x9e3779b97f4a7c15ULL;
    if (t->rng_state == 0) t->rng_state = 0xdeadbeefcafebabeULL;
    t->num_stop_ids = req->num_stop_ids > PS_BATCH_MAX_STOP_IDS ? PS_BATCH_MAX_STOP_IDS : (req->num_stop_ids > 0 ? req->num_stop_ids : 0);
    for (int i = 0; i < t->num_stop_ids; i++) t->stop_ids[i] = req->stop_ids[i];
    t->ev_cap = ev_cap;
    t->phys_slot = -1;
    t->enqueue_ns = ps_batch_now_ns();
    t->ref_count = 2; /* 1 caller + 1 scheduler */

    bs_lock(s);
    if (s->shutdown_flag) {
        t->ref_count = 1;
        bs_ticket_unref_locked(t);
        bs_unlock(s);
        return -3;
    }
    coax_t_CbLiveState next = cb_live_submit(s->cb, (int64_t)t->client_id, (int64_t)req->prompt_len, (int64_t)req->max_tokens);
    if (next.last_status != COAX_CbStatus_ok || next.last_pool_idx < 0 || next.last_pool_idx >= PS_BATCH_MAX_POOL) {
        int err = (next.last_status == COAX_CbStatus_budget) ? -4 : -5;
        t->ref_count = 1;
        bs_ticket_unref_locked(t);
        bs_unlock(s);
        return err;
    }
    s->cb = next;
    t->req_id = next.last_req_id;
    t->pool_idx = (int)next.last_pool_idx;
    s->by_pool[t->pool_idx] = t;
    bs_signal_worker(s);
    bs_unlock(s);

    *out_ticket = t;
    return 0;
}

int ps_batch_wait_event(PsBatchScheduler *s, PsBatchTicket *t, PsBatchEvent *out_ev, int timeout_ms) {
    if (!s || !t || !out_ev) return -1;
    bs_lock(s);
    if (t->ev_count == 0 && !t->done && !t->cancel_requested && !s->shutdown_flag && timeout_ms != 0) {
        bs_cond_wait_ms(&t->cv, &s->mu, timeout_ms);
    }
    if (t->ev_count > 0) {
        *out_ev = t->events[t->ev_head];
        t->ev_head = (t->ev_head + 1) % t->ev_cap;
        t->ev_count -= 1;
        bs_unlock(s);
        return 1;
    }
    int rc = (t->done || t->cancel_requested || s->shutdown_flag) ? -1 : 0;
    bs_unlock(s);
    return rc;
}

static void bs_detach_pool_locked(PsBatchScheduler *s, int p, PsFinishReason fin, int64_t now);

void ps_batch_cancel(PsBatchScheduler *s, PsBatchTicket *t) {
    if (!s || !t) return;
    bs_lock(s);
    if (!t->done && !t->cancel_requested) {
        t->cancel_requested = true;
        int p = t->pool_idx;
        if (p >= 0 && p < PS_BATCH_MAX_POOL && s->by_pool[p] == t &&
            s->cb.phase.e[p] == COAX_CbSlotPhase_queued) {
            bs_detach_pool_locked(s, p, PS_FINISH_ABORT, ps_batch_now_ns());
        } else {
            bs_signal_ticket(t);
        }
        bs_signal_worker(s);
    }
    bs_unlock(s);
}

void ps_batch_ticket_release(PsBatchScheduler *s, PsBatchTicket *t) {
    if (!s || !t) return;
    bs_lock(s);
    if (!t->done && !t->cancel_requested) {
        t->cancel_requested = true;
        bs_signal_worker(s);
    }
    bs_ticket_unref_locked(t);
    bs_unlock(s);
}

/* ---- Worker Iteration Step, POLLHUP Sweep, & Shared-Prefix Fork ----------- */

bool ps_batch_worker_wait(PsBatchScheduler *s, int timeout_ms) {
    if (!s) return false;
    bs_lock(s);
    if (!s->shutdown_flag && s->cb.n_running == 0 && s->cb.n_queued == 0 && timeout_ms != 0) {
        bs_cond_wait_ms(&s->worker_cv, &s->mu, timeout_ms);
    }
    bool alive = !s->shutdown_flag;
    bs_unlock(s);
    return alive;
}

static void bs_detach_pool_locked(PsBatchScheduler *s, int p, PsFinishReason fin, int64_t now) {
    PsBatchTicket *t = s->by_pool[p];
    if (!t) return;
    if (!t->cb_released) {
        s->cb = cb_live_release(s->cb, t->req_id);
        t->cb_released = true;
    }
    if (!t->done) {
        t->done = true;
        if (fin != PS_FINISH_NONE) {
            bs_push_event_locked(t, -1, t->emitted_count, fin, now);
        } else {
            bs_signal_ticket(t);
        }
    }
    s->by_pool[p] = NULL;
    bs_ticket_unref_locked(t);
}

bool ps_batch_plan_prefix_fork(PsBatchScheduler *s, PsBatchForkPlan *out_fork) {
    if (!s || !out_fork) return false;
    memset(out_fork, 0, sizeof(*out_fork));

    bs_lock(s);
    int free_slots = (int)(s->cb.cfg.max_slots - s->cb.n_running);
    if (s->shutdown_flag || s->cb.n_queued < 2 || free_slots < 2) {
        bs_unlock(s);
        return false;
    }
    if (s->cb.cfg.adaptive_prefill && s->cb.n_running > 0) {
        for (int r = 0; r < (int)s->cb.n_running; r++) {
            int sl = (int)s->cb.run_order.e[r];
            int rp = (sl >= 0 && sl < PS_BATCH_MAX_SLOTS) ? (int)s->cb.phys_pool.e[sl] : -1;
            if (rp >= 0 && rp < PS_BATCH_MAX_POOL && s->cb.filled.e[rp] == s->cb.prompt_len.e[rp]) {
                bs_unlock(s);
                return false;
            }
        }
    }

    /* Pick the oldest waiting request (lowest seq) as candidate fork leader. */
    int lead_p = -1;
    int64_t best_seq = INT64_MAX;
    for (int p = 0; p < PS_BATCH_MAX_POOL; p++) {
        if (s->cb.phase.e[p] == COAX_CbSlotPhase_queued && s->by_pool[p] &&
            s->cb.filled.e[p] == 0 && s->cb.seq.e[p] < best_seq) {
            best_seq = s->cb.seq.e[p];
            lead_p = p;
        }
    }
    if (lead_p < 0) {
        bs_unlock(s);
        return false;
    }

    PsBatchTicket *lead_t = s->by_pool[lead_p];
    int64_t cand_shared[PS_BATCH_MAX_POOL];
    memset(cand_shared, 0, sizeof(cand_shared));
    coax_rv_s32 a_view = { lead_t->hist_tokens, (int64_t)lead_t->prompt_len };
    for (int p = 0; p < PS_BATCH_MAX_POOL; p++) {
        if (p == lead_p || s->cb.phase.e[p] != COAX_CbSlotPhase_queued || !s->by_pool[p]) continue;
        PsBatchTicket *ft = s->by_pool[p];
        if (ft->salt_id != lead_t->salt_id || s->cb.filled.e[p] != 0) continue;
        coax_rv_s32 b_view = { ft->hist_tokens, (int64_t)ft->prompt_len };
        cand_shared[p] = cb_live_common_prefix(a_view, b_view);
    }

    coax_rv_s64 cand_rv = { cand_shared, PS_BATCH_MAX_POOL };
    coax_t_CbForkPlan fp = cb_live_plan_fork(s->cb, (int64_t)lead_p, cand_rv);
    if (fp.status != COAX_CbStatus_ok || fp.n_followers < 1 || fp.shared_len < 64) {
        bs_unlock(s);
        return false;
    }

    out_fork->valid = true;
    out_fork->shared_len = (int)fp.shared_len;
    out_fork->salt_id = lead_t->salt_id;
    out_fork->shared_tokens = lead_t->hist_tokens;
    out_fork->lead_req_id = lead_t->req_id;
    out_fork->lead_pool_idx = lead_p;
    out_fork->n_followers = (int)fp.n_followers;
    for (int i = 0; i < out_fork->n_followers; i++) {
        int fp_idx = (int)fp.followers.e[i];
        out_fork->follower_pool_idxs[i] = fp_idx;
        out_fork->follower_req_ids[i] = s->by_pool[fp_idx] ? s->by_pool[fp_idx]->req_id : -1;
    }
    bs_unlock(s);
    return true;
}

int ps_batch_list_unfilled_queued(PsBatchScheduler *s, PsBatchUnfilledItem *out, int cap) {
    if (!s || !out || cap <= 0) return 0;
    bs_lock(s);
    int n = 0;
    if (!s->shutdown_flag) {
        for (int p = 0; p < PS_BATCH_MAX_POOL && n < cap; p++) {
            if ((s->cb.phase.e[p] == COAX_CbSlotPhase_queued ||
                 s->cb.phase.e[p] == COAX_CbSlotPhase_running) &&
                s->by_pool[p] && s->cb.filled.e[p] == 0) {
                PsBatchTicket *t = s->by_pool[p];
                out[n].req_id     = t->req_id;
                out[n].prompt_ptr = t->hist_tokens;
                out[n].prompt_len = t->prompt_len;
                out[n].salt_id    = t->salt_id;
                out[n].user_ctx   = t->user_ctx;
                n++;
            }
        }
    }
    bs_unlock(s);
    return n;
}

int ps_batch_advance_prefix(PsBatchScheduler *s, int64_t req_id, int shared_len) {
    if (!s || req_id < 1 || shared_len < 64) return -1;
    bs_lock(s);
    coax_t_CbLiveState next = cb_live_advance_prefix(s->cb, req_id, (int64_t)shared_len);
    if (next.last_status != COAX_CbStatus_ok) {
        bs_unlock(s);
        return -2;
    }
    s->cb = next;
    PsBatchTicket *t = bs_find_ticket_locked(s, req_id);
    if (t && shared_len > t->cached_tokens) t->cached_tokens = shared_len;
    bs_unlock(s);
    return 0;
}

void ps_batch_set_cached_tokens(PsBatchScheduler *s, int64_t req_id, int cached_tokens) {
    if (!s || req_id < 1 || cached_tokens < 0) return;
    bs_lock(s);
    PsBatchTicket *t = bs_find_ticket_locked(s, req_id);
    if (t) t->cached_tokens = cached_tokens;
    bs_unlock(s);
}

int ps_batch_step(PsBatchScheduler *s, PsBatchStepPlan *out_plan) {
    if (!s || !out_plan) return 0;
    memset(out_plan, 0, sizeof(*out_plan));

    bs_lock(s);
    if (s->shutdown_flag) {
        bs_unlock(s);
        return 0;
    }

    /* 1. Sweep cancelled or POLLHUP-disconnected tickets BEFORE planning GPU work! */
    int64_t now = ps_batch_now_ns();
    for (int p = 0; p < PS_BATCH_MAX_POOL; p++) {
        PsBatchTicket *t = s->by_pool[p];
        if (!t) continue;
        if (t->cb_released) {
            /* Retired on previous step's max_tokens boundary after final token publish: detach cleanly. */
            bs_detach_pool_locked(s, p, PS_FINISH_NONE, now);
            continue;
        }
        bool disc = t->cancel_requested || ps_batch_socket_disconnected(t->client_fd);
        if (disc) {
            int sl = (s->cb.phase.e[p] == COAX_CbSlotPhase_running) ? (int)s->cb.slot_of.e[p] : -1;
            if (sl >= 0 && out_plan->n_aborted_slots < PS_BATCH_MAX_SLOTS) {
                out_plan->aborted_slots[out_plan->n_aborted_slots++] = sl;
            }
            bs_detach_pool_locked(s, p, PS_FINISH_ABORT, now);
        }
    }

    if (s->cb.n_running == 0 && s->cb.n_queued == 0) {
        bs_unlock(s);
        return 0;
    }

    /* 2. Run #authority iteration-level scheduler step. */
    s->cb = cb_live_step(s->cb);
    out_plan->n_items = (int)s->cb.n_work;
    out_plan->step_tokens = (int)s->cb.step_tokens;
    out_plan->n_running_after = (int)s->cb.n_running;
    out_plan->n_queued_after = (int)s->cb.n_queued;
    out_plan->n_retired_slots = (int)s->cb.n_retired;
    out_plan->prefill_chunk_limit = (int)s->cb.last_prefill_chunk;
    for (int k = 0; k < out_plan->n_items; k++) {
        coax_t_CbLiveWork wk = s->cb.work.e[k];
        PsBatchWorkItem *it = &out_plan->items[k];
        PsBatchTicket *t = bs_find_ticket_locked(s, wk.req_id);
        it->slot = (int)wk.slot;
        it->pool_idx = (int)wk.pool_idx;
        it->req_id = wk.req_id;
        it->pos = (int)wk.pos;
        it->count = (int)wk.count;
        it->is_decode = wk.is_decode;
        it->emit = wk.emit;
        if (t) {
            t->phys_slot = (int)wk.slot;
            it->pending_tok = t->pending_tok;
            it->prompt_ptr = t->hist_tokens;
            it->prompt_len = t->prompt_len;
            it->max_tokens = t->max_tokens;
            it->emitted_so_far = t->emitted_count;
            it->salt_id = t->salt_id;
            it->user_ctx = t->user_ctx;
        }
    }
    for (int r = 0; r < out_plan->n_retired_slots; r++) {
        out_plan->retired_slots[r] = (int)s->cb.retired_slot.e[r];
        PsBatchTicket *rt = bs_find_ticket_locked(s, s->cb.retired_req.e[r]);
        if (rt) {
            rt->cb_released = true;
            if (rt->pool_idx >= 0 && rt->pool_idx < PS_BATCH_MAX_POOL && s->by_pool[rt->pool_idx] == rt) {
                s->by_pool[rt->pool_idx] = NULL;
                rt->pool_idx = -1;
                rt->next_retiring = s->retiring_head;
                s->retiring_head = rt;
            }
        }
    }
    bs_unlock(s);
    return out_plan->n_items;
}

/* ---- Per-Slot Isolated Sampling & Token Publication ----------------------- */

bool ps_batch_is_pure_greedy(PsBatchScheduler *s, int64_t req_id) {
    if (!s || req_id < 1) return false;
    bs_lock(s);
    PsBatchTicket *t = bs_find_ticket_locked(s, req_id);
    bool ok = false;
    if (t && !t->done) {
        bool need_pen = (t->repeat_penalty != 1.0f && t->repeat_penalty > 0.0f) || (t->presence_penalty != 0.0f);
        ok = (t->temperature <= 0.0f && !need_pen);
    }
    bs_unlock(s);
    return ok;
}

bool ps_batch_get_sample_cfg(PsBatchScheduler *s, int64_t req_id,
                             float *out_temperature, float *out_top_p, int *out_top_k,
                             float *out_min_p, float *out_repeat_penalty,
                             float *out_presence_penalty, uint64_t *out_rng) {
    if (!s || req_id < 1) return false;
    bs_lock(s);
    PsBatchTicket *t = bs_find_ticket_locked(s, req_id);
    bool ok = false;
    if (t && !t->done) {
        if (out_temperature)      *out_temperature      = t->temperature;
        if (out_top_p)            *out_top_p            = t->top_p;
        if (out_top_k)            *out_top_k            = t->top_k;
        if (out_min_p)            *out_min_p            = t->min_p;
        if (out_repeat_penalty)   *out_repeat_penalty   = t->repeat_penalty;
        if (out_presence_penalty) *out_presence_penalty = t->presence_penalty;
        if (out_rng)              *out_rng              = t->rng_state;
        ok = true;
    }
    bs_unlock(s);
    return ok;
}

void ps_batch_set_rng(PsBatchScheduler *s, int64_t req_id, uint64_t rng) {
    if (!s || req_id < 1) return;
    bs_lock(s);
    PsBatchTicket *t = bs_find_ticket_locked(s, req_id);
    if (t && !t->done) t->rng_state = rng;
    bs_unlock(s);
}

int32_t ps_batch_sample_logits(PsBatchScheduler *s, int64_t req_id,
                               const float *logits, int vocab_size) {
    if (!logits || vocab_size < 1) return 0;
    bs_lock(s);
    PsBatchTicket *t = s ? bs_find_ticket_locked(s, req_id) : NULL;
    if (!t) {
        bs_unlock(s);
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return (int32_t)best;
    }

    const bool need_pen = (t->repeat_penalty != 1.0f && t->repeat_penalty > 0.0f) || (t->presence_penalty != 0.0f);
    if (t->temperature <= 0.0f && !need_pen) {
        bs_unlock(s);
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return (int32_t)best;
    }

    if (s->sample_cap < vocab_size) {
        float *ns = (float *)realloc(s->sample_scratch, (size_t)vocab_size * sizeof(float));
        int *ni = (int *)realloc(s->sample_idx, (size_t)vocab_size * sizeof(int));
        if (!ns || !ni) {
            if (ns) s->sample_scratch = ns;
            if (ni) s->sample_idx = ni;
            bs_unlock(s);
            int best = 0;
            float best_v = logits[0];
            for (int i = 1; i < vocab_size; i++) {
                if (logits[i] > best_v) { best_v = logits[i]; best = i; }
            }
            return (int32_t)best;
        }
        s->sample_scratch = ns;
        s->sample_idx = ni;
        s->sample_cap = vocab_size;
    }

    float *buf = s->sample_scratch;
    memcpy(buf, logits, (size_t)vocab_size * sizeof(float));

    if (need_pen) {
        int start = t->hist_len > 256 ? t->hist_len - 256 : 0;
        for (int h = start; h < t->hist_len; h++) {
            int32_t id = t->hist_tokens[h];
            if (id < 0 || id >= vocab_size) continue;
            bool dup = false;
            for (int j = start; j < h; j++) {
                if (t->hist_tokens[j] == id) { dup = true; break; }
            }
            if (dup) continue;
            float v = buf[id];
            if (t->repeat_penalty != 1.0f && t->repeat_penalty > 0.0f) {
                v = (v > 0.0f) ? (v / t->repeat_penalty) : (v * t->repeat_penalty);
            }
            v -= t->presence_penalty;
            buf[id] = v;
        }
    }

    if (t->temperature <= 0.0f) {
        int best = 0;
        float best_v = buf[0];
        for (int i = 1; i < vocab_size; i++) {
            if (buf[i] > best_v) { best_v = buf[i]; best = i; }
        }
        bs_unlock(s);
        return (int32_t)best;
    }

    /* Single-pass O(V) top-K selection (bounded to 64 candidates) + softmax + top_p/min_p. */
    int k_cap = (t->top_k > 0 && t->top_k < 64) ? t->top_k : 64;
    if (k_cap > vocab_size) k_cap = vocab_size;
    int top_i[64];
    float top_v[64];
    int n_top = 0;
    float min_v = -1e38f;
    float inv_temp = 1.0f / t->temperature;
    for (int i = 0; i < vocab_size; i++) {
        float v = buf[i];
        if (n_top == k_cap && v <= min_v) continue;
        int pos = n_top < k_cap ? n_top++ : (k_cap - 1);
        while (pos > 0 && v > top_v[pos - 1]) {
            top_v[pos] = top_v[pos - 1];
            top_i[pos] = top_i[pos - 1];
            pos--;
        }
        top_v[pos] = v;
        top_i[pos] = i;
        if (n_top == k_cap) min_v = top_v[k_cap - 1];
    }
    k_cap = n_top;

    float max_l = buf[top_i[0]];
    double probs[64];
    double sum_p = 0.0;
    for (int c = 0; c < k_cap; c++) {
        probs[c] = exp((double)((buf[top_i[c]] - max_l) * inv_temp));
        sum_p += probs[c];
    }
    if (sum_p <= 0.0) {
        int32_t chosen = (int32_t)top_i[0];
        bs_unlock(s);
        return chosen;
    }
    for (int c = 0; c < k_cap; c++) probs[c] /= sum_p;

    double p0 = probs[0];
    double cum = 0.0;
    int kept = 0;
    for (int c = 0; c < k_cap; c++) {
        if (c > 0 && t->min_p > 0.0f && probs[c] < (double)t->min_p * p0) break;
        cum += probs[c];
        kept = c + 1;
        if (t->top_p < 1.0f && cum >= (double)t->top_p) break;
    }

    uint64_t rbits = bs_splitmix64(&t->rng_state);
    double u = ((double)(rbits >> 11) * (1.0 / 9007199254740992.0)) * cum;
    double acc = 0.0;
    int32_t chosen = (int32_t)top_i[0];
    for (int c = 0; c < kept; c++) {
        acc += probs[c];
        if (u <= acc) { chosen = (int32_t)top_i[c]; break; }
    }
    bs_unlock(s);
    return chosen;
}

int ps_batch_publish_token(PsBatchScheduler *s, int64_t req_id, int32_t token_id,
                           bool is_extra_spec_token, bool *out_finished) {
    if (out_finished) *out_finished = true;
    if (!s || req_id < 1) return -1;

    bs_lock(s);
    PsBatchTicket *t = bs_find_ticket_locked(s, req_id);
    if (!t || t->done) {
        bs_unlock(s);
        return -2;
    }

    int64_t now = ps_batch_now_ns();
    if (t->emitted_count == 0) t->first_token_ns = now;

    if (is_extra_spec_token && !t->cb_released) {
        s->cb = cb_live_advance_decode(s->cb, req_id, 1);
        if (s->cb.phase.e[t->pool_idx] == COAX_CbSlotPhase_free) {
            t->cb_released = true;
        }
    }

    bool hit_stop = false;
    for (int i = 0; i < t->num_stop_ids; i++) {
        if (t->stop_ids[i] == token_id) { hit_stop = true; break; }
    }

    int idx = t->emitted_count;
    t->emitted_count += 1;
    t->pending_tok = token_id;
    if (t->hist_len < t->prompt_len + t->max_tokens + 8) {
        t->hist_tokens[t->hist_len++] = token_id;
    }

    PsFinishReason fin = PS_FINISH_NONE;
    if (hit_stop) {
        fin = PS_FINISH_STOP;
    } else if (t->emitted_count >= t->max_tokens) {
        fin = PS_FINISH_LENGTH;
    }

    bs_push_event_locked(t, token_id, idx, fin, now);
    if (fin != PS_FINISH_NONE) {
        int p = t->pool_idx;
        if (!t->cb_released) {
            s->cb = cb_live_release(s->cb, req_id);
            t->cb_released = true;
        }
        t->done = true;
        if (p >= 0 && p < PS_BATCH_MAX_POOL && s->by_pool[p] == t) {
            s->by_pool[p] = NULL;
        } else {
            (void)bs_unlink_retiring_locked(s, t);
        }
        t->pool_idx = -1;
        bs_ticket_unref_locked(t);
        if (out_finished) *out_finished = true;
    } else {
        if (out_finished) *out_finished = false;
    }
    bs_unlock(s);
    return 0;
}

void ps_batch_fail_request(PsBatchScheduler *s, int64_t req_id) {
    if (!s || req_id < 1) return;
    bs_lock(s);
    PsBatchTicket *t = bs_find_ticket_locked(s, req_id);
    if (t) {
        if (t->pool_idx >= 0 && t->pool_idx < PS_BATCH_MAX_POOL && s->by_pool[t->pool_idx] == t) {
            bs_detach_pool_locked(s, t->pool_idx, PS_FINISH_ERROR, ps_batch_now_ns());
        } else {
            if (!t->done) {
                t->done = true;
                bs_push_event_locked(t, -1, t->emitted_count, PS_FINISH_ERROR, ps_batch_now_ns());
            }
            if (bs_unlink_retiring_locked(s, t)) {
                bs_ticket_unref_locked(t);
            }
        }
    }
    bs_unlock(s);
}

bool ps_batch_is_aborted(PsBatchScheduler *s, int64_t req_id) {
    if (!s || req_id < 1) return true;
    bs_lock(s);
    PsBatchTicket *t = bs_find_ticket_locked(s, req_id);
    if (!t || t->done || t->cancel_requested) {
        bs_unlock(s);
        return true;
    }
    int fd = t->client_fd;
    bs_unlock(s);
    if (fd >= 0 && ps_batch_socket_disconnected(fd)) {
        bs_lock(s);
        t = bs_find_ticket_locked(s, req_id);
        if (t && !t->done) {
            t->cancel_requested = true;
            bs_signal_ticket(t);
        }
        bs_unlock(s);
        return true;
    }
    return false;
}

int ps_batch_abort_request(PsBatchScheduler *s, int64_t req_id) {
    if (!s || req_id < 1) return -1;
    bs_lock(s);
    int sl = -1;
    PsBatchTicket *t = bs_find_ticket_locked(s, req_id);
    if (t) {
        int p = t->pool_idx;
        if (p >= 0 && p < PS_BATCH_MAX_POOL && s->by_pool[p] == t) {
            if (s->cb.phase.e[p] == COAX_CbSlotPhase_running) {
                sl = (int)s->cb.slot_of.e[p];
            }
            bs_detach_pool_locked(s, p, PS_FINISH_ABORT, ps_batch_now_ns());
        } else {
            if (!t->done) {
                t->done = true;
                bs_push_event_locked(t, -1, t->emitted_count, PS_FINISH_ABORT, ps_batch_now_ns());
            }
            if (bs_unlink_retiring_locked(s, t)) {
                bs_ticket_unref_locked(t);
            }
        }
    }
    bs_unlock(s);
    return sl;
}

void ps_batch_observe_step_timing(PsBatchScheduler *s, int n_dec, int64_t dec_ns,
                                  int pf_tokens, int64_t pf_ns) {
    if (!s) return;
    bs_lock(s);
    bool changed = false;
    if (n_dec > 0 && dec_ns > 0) {
        s->ewma_dec_ns = 0.75 * s->ewma_dec_ns + 0.25 * (double)dec_ns;
        changed = true;
    }
    if (pf_tokens > 0 && pf_ns > 0) {
        double per_tok = (double)pf_ns / (double)pf_tokens;
        if (per_tok < 1000.0) per_tok = 1000.0;
        s->ewma_pf_tok_ns = 0.75 * s->ewma_pf_tok_ns + 0.25 * per_tok;
        changed = true;
    }
    if (changed && s->cb.cfg.target_tpot_ns > 0) {
        int64_t row_ns = (int64_t)s->ewma_pf_tok_ns;
        if (row_ns < 1) row_ns = 1;
        int eff_dec = n_dec > 1 ? n_dec : 1;
        int64_t base_ns = (int64_t)s->ewma_dec_ns - (int64_t)(eff_dec - 1) * row_ns;
        if (base_ns < 1000) base_ns = 1000;
        coax_t_CbLiveState next = cb_live_update_timing(s->cb, base_ns, row_ns);
        if (next.last_status == COAX_CbStatus_ok) {
            s->cb = next;
        }
    }
    bs_unlock(s);
}

int ps_batch_last_prefill_chunk(PsBatchScheduler *s) {
    if (!s) return 0;
    bs_lock(s);
    int c = (s->cb.cfg.adaptive_prefill && s->cb.n_running == 0)
            ? (int)s->cb.cfg.prefill_chunk
            : (int)s->cb.last_prefill_chunk;
    bs_unlock(s);
    return c;
}

/* ---- N-Gram Lookup Proposer & SpeculationController Wrappers -------------- */

int ps_batch_propose_ngram(PsBatchScheduler *s, int64_t req_id, int max_k,
                           int32_t *out_drafts, double *out_conf) {
    if (out_conf) *out_conf = 0.0;
    if (!s || req_id < 1 || max_k < 1 || !out_drafts) return 0;
    if (max_k > PS_BATCH_SPEC_MAX_K) max_k = PS_BATCH_SPEC_MAX_K;

    bs_lock(s);
    PsBatchTicket *t = bs_find_ticket_locked(s, req_id);
    if (!t || t->hist_len < 6) {
        bs_unlock(s);
        return 0;
    }

    const int32_t *h = t->hist_tokens;
    const int n = t->hist_len;
    /* Search latest 5-gram, 4-gram, 3-gram match. */
    for (int ng = 5; ng >= 3; ng--) {
        if (n < ng + 2) continue;
        int matches = 0;
        int best_pos = -1;
        int scan_start = (n > 4096) ? (n - 4096) : 0;
        for (int i = n - ng - 1; i >= scan_start; i--) {
            bool eq = true;
            for (int j = 0; j < ng; j++) {
                if (h[i + j] != h[n - ng + j]) { eq = false; break; }
            }
            if (eq) {
                if (best_pos < 0) best_pos = i + ng;
                matches += 1;
                if (matches >= 4) break;
            }
        }
        if (best_pos > 0) {
            int avail = n - ng - best_pos;
            if (avail > max_k) avail = max_k;
            if (avail > 0) {
                for (int k = 0; k < avail; k++) out_drafts[k] = h[best_pos + k];
                if (out_conf) {
                    double base_c = (ng >= 5) ? 0.96 : ((ng == 4) ? 0.92 : 0.85);
                    double c = base_c + 0.02 * (double)(matches > 3 ? 3 : matches);
                    *out_conf = c > 0.99 ? 0.99 : c;
                }
                bs_unlock(s);
                return avail;
            }
        }
    }
    bs_unlock(s);
    return 0;
}

PsSpecChoice ps_batch_spec_choose(PsBatchScheduler *s, int concurrency,
                                  int ngram_avail_k, double ngram_conf) {
    PsSpecChoice out;
    memset(&out, 0, sizeof(out));
    if (!s || concurrency < 1) return out;
    if (concurrency > 32) concurrency = 32;
    if (ngram_avail_k < 0) ngram_avail_k = 0;
    if (ngram_avail_k > 8) ngram_avail_k = 8;
    if (ngram_conf < 0.0) ngram_conf = 0.0;
    if (ngram_conf > 1.0) ngram_conf = 1.0;

    bs_lock(s);
    coax_t_ScDecision d = sc_choose(s->sc, (int64_t)concurrency, (int64_t)ngram_avail_k, ngram_conf);
    bs_unlock(s);

    if (d.status == COAX_ScStatus_ok) {
        out.source = (PsSpecSource)d.source;
        out.k = (int)d.k;
        out.bucket = (int)d.bucket;
        out.expected_tokens = d.expected_tokens;
        out.step_cost_ms = d.step_cost_ms;
        out.tok_per_ms = d.tok_per_ms;
        out.batch_tok_per_ms = d.batch_tok_per_ms;
    }
    return out;
}

void ps_batch_spec_observe(PsBatchScheduler *s, int concurrency, PsSpecSource source,
                           int drafted_k, int accepted_k, double verify_ms, double draft_ms) {
    if (!s || concurrency < 1 || verify_ms <= 0.0) return;
    if (concurrency > 32) concurrency = 32;
    if (draft_ms < 0.0) draft_ms = 0.0;
    if (drafted_k > 8) drafted_k = 8;
    if (accepted_k > drafted_k) accepted_k = drafted_k;

    bs_lock(s);
    coax_t_ScController next = sc_observe_raw(
        s->sc, (int64_t)concurrency, (uint8_t)source,
        (int64_t)drafted_k, (int64_t)accepted_k, verify_ms, draft_ms);
    if (next.status == COAX_ScStatus_ok) {
        s->sc = next;
    }
    bs_unlock(s);
}

void ps_batch_stats(PsBatchScheduler *s, int *out_running, int *out_queued, int *out_kv_used) {
    if (!s) return;
    bs_lock(s);
    int run_act = 0;
    int q_act = 0;
    for (int p = 0; p < PS_BATCH_MAX_POOL; p++) {
        PsBatchTicket *t = s->by_pool[p];
        if (!t || t->done || t->cancel_requested) continue;
        if (s->cb.phase.e[p] == COAX_CbSlotPhase_running) run_act++;
        else if (s->cb.phase.e[p] == COAX_CbSlotPhase_queued) q_act++;
    }
    if (out_running) *out_running = run_act;
    if (out_queued)  *out_queued  = q_act;
    if (out_kv_used) *out_kv_used = (int)s->cb.kv_used;
    bs_unlock(s);
}
