/* Dedicated asynchronous Device-to-Host copy worker for NVIDIA Confidential Computing (#1267). */
#define _POSIX_C_SOURCE 200809L
#include "cuda-cc-worker.h"

#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>

typedef CRITICAL_SECTION   PcCcMutex;
typedef CONDITION_VARIABLE PcCcCond;
typedef HANDLE             PcCcThread;

static void pc_cc_mtx_init(PcCcMutex *m) { InitializeCriticalSection(m); }
static void pc_cc_mtx_destroy(PcCcMutex *m) { DeleteCriticalSection(m); }
static void pc_cc_mtx_lock(PcCcMutex *m) { EnterCriticalSection(m); }
static void pc_cc_mtx_unlock(PcCcMutex *m) { LeaveCriticalSection(m); }
static void pc_cc_cv_init(PcCcCond *c) { InitializeConditionVariable(c); }
static void pc_cc_cv_destroy(PcCcCond *c) { (void)c; }
static void pc_cc_cv_wait(PcCcCond *c, PcCcMutex *m) { SleepConditionVariableCS(c, m, INFINITE); }
static void pc_cc_cv_signal(PcCcCond *c) { WakeConditionVariable(c); }
static void pc_cc_cv_broadcast(PcCcCond *c) { WakeAllConditionVariable(c); }
#else
#include <pthread.h>

typedef pthread_mutex_t PcCcMutex;
typedef pthread_cond_t  PcCcCond;
typedef pthread_t       PcCcThread;

static void pc_cc_mtx_init(PcCcMutex *m) { pthread_mutex_init(m, NULL); }
static void pc_cc_mtx_destroy(PcCcMutex *m) { pthread_mutex_destroy(m); }
static void pc_cc_mtx_lock(PcCcMutex *m) { pthread_mutex_lock(m); }
static void pc_cc_mtx_unlock(PcCcMutex *m) { pthread_mutex_unlock(m); }
static void pc_cc_cv_init(PcCcCond *c) { pthread_cond_init(c, NULL); }
static void pc_cc_cv_destroy(PcCcCond *c) { pthread_cond_destroy(c); }
static void pc_cc_cv_wait(PcCcCond *c, PcCcMutex *m) { pthread_cond_wait(c, m); }
static void pc_cc_cv_signal(PcCcCond *c) { pthread_cond_signal(c); }
static void pc_cc_cv_broadcast(PcCcCond *c) { pthread_cond_broadcast(c); }
#endif

struct PcCopyDone {
    PcCcMutex mu;
    PcCcCond  cv;
    int       done;
    int       refs;
    PcStatus  status;
};

typedef struct {
    PcEvent       src_ready;
    PcCcD2HSlice  inline_slices[PC_CC_MAX_INLINE_SLICES];
    PcCcD2HSlice *heap_slices;
    size_t        n_slices;
    PcCcCopyFn    copy_fn;
    PcCcCleanupFn cleanup_fn;
    void         *user_ctx;
    PcCopyDone   *done;
} PcCcQueueItem;

struct PcAsyncD2HWorker {
    PcStream       d2h_stream;
    PcCcMutex      mu;
    PcCcCond       not_empty_cv;
    PcCcCond       not_full_cv;
    PcCcQueueItem *ring;
    size_t         cap;
    size_t         head;
    size_t         count;
    PcEvent       *ev_pool;
    size_t         ev_pool_count;
    void          *stage_bufs[PC_CC_MAX_STAGING_BUFFERS];
    PcEvent        stage_evs[PC_CC_MAX_STAGING_BUFFERS];
    size_t         n_stage_bufs;
    size_t         stage_buf_bytes;
    size_t         staging_total_bytes;
    size_t         cache_ram_limit_bytes;
    int            prefault_dst;
    void          *budget_ctx;
    int          (*reserve_budget)(void *ctx, size_t bytes);
    void         (*release_budget)(void *ctx, size_t bytes);
    uint64_t       staged_chunks;
    uint64_t       prefault_pages;
    int            stopping;
    int            thread_started;
    PcCcThread     thread;
};

static PcCopyDone *pc_cc_done_alloc(void) {
    PcCopyDone *d = (PcCopyDone *)calloc(1, sizeof(*d));
    if (!d) return NULL;
    pc_cc_mtx_init(&d->mu);
    pc_cc_cv_init(&d->cv);
    d->done   = 0;
    d->refs   = 2; /* 1 for worker, 1 for caller */
    d->status = PC_OK;
    return d;
}

static void pc_cc_done_complete(PcCopyDone *d, PcStatus st) {
    if (!d) return;
    int free_now = 0;
    pc_cc_mtx_lock(&d->mu);
    d->status = st;
    d->done   = 1;
    pc_cc_cv_broadcast(&d->cv);
    if (--d->refs == 0) free_now = 1;
    pc_cc_mtx_unlock(&d->mu);
    if (free_now) {
        pc_cc_cv_destroy(&d->cv);
        pc_cc_mtx_destroy(&d->mu);
        free(d);
    }
}

PcStatus pc_cc_done_wait(PcCopyDone *done) {
    if (!done) return PC_ARGUMENT;
    pc_cc_mtx_lock(&done->mu);
    while (!done->done) {
        pc_cc_cv_wait(&done->cv, &done->mu);
    }
    PcStatus st = done->status;
    pc_cc_mtx_unlock(&done->mu);
    return st;
}

int pc_cc_done_query(const PcCopyDone *done) {
    if (!done) return 1;
    PcCopyDone *m = (PcCopyDone *)(uintptr_t)done;
    pc_cc_mtx_lock(&m->mu);
    int r = m->done;
    pc_cc_mtx_unlock(&m->mu);
    return r;
}

void pc_cc_done_release(PcCopyDone *done) {
    if (!done) return;
    int free_now = 0;
    pc_cc_mtx_lock(&done->mu);
    if (--done->refs == 0) free_now = 1;
    pc_cc_mtx_unlock(&done->mu);
    if (free_now) {
        pc_cc_cv_destroy(&done->cv);
        pc_cc_mtx_destroy(&done->mu);
        free(done);
    }
}

PcStatus pc_cc_done_wait_and_release(PcCopyDone *done) {
    if (!done) return PC_ARGUMENT;
    PcStatus st = pc_cc_done_wait(done);
    pc_cc_done_release(done);
    return st;
}

static PcStatus pc_cc_acquire_event(PcAsyncD2HWorker *w, PcEvent *out_ev) {
    pc_cc_mtx_lock(&w->mu);
    if (w->ev_pool_count > 0) {
        *out_ev = w->ev_pool[--w->ev_pool_count];
        pc_cc_mtx_unlock(&w->mu);
        return PC_OK;
    }
    pc_cc_mtx_unlock(&w->mu);
    return pc_event(out_ev);
}

static void pc_cc_recycle_event(PcAsyncD2HWorker *w, PcEvent ev) {
    if (!ev) return;
    pc_cc_mtx_lock(&w->mu);
    if (!w->stopping && w->ev_pool_count < w->cap) {
        w->ev_pool[w->ev_pool_count++] = ev;
        pc_cc_mtx_unlock(&w->mu);
        return;
    }
    pc_cc_mtx_unlock(&w->mu);
    (void)pc_destroy_event(ev);
}

static PcStatus pc_cc_copy_slice_staged(PcAsyncD2HWorker *w, const PcCcD2HSlice *sl) {
    if (sl->bytes == 0) return PC_OK;
    if (w->n_stage_bufs == 0 || w->stage_buf_bytes == 0) {
        return pc_download_raw(sl->dst, sl->src, sl->bytes, w->d2h_stream);
    }
    uint8_t *dst_b = (uint8_t *)sl->dst;
    size_t chunk_cap = w->stage_buf_bytes;
    if (w->n_stage_bufs == 1u || sl->bytes <= chunk_cap) {
        size_t off = 0;
        while (off < sl->bytes) {
            size_t take = (sl->bytes - off > chunk_cap) ? chunk_cap : (sl->bytes - off);
            PcStatus st = pc_download_raw(w->stage_bufs[0], sl->src + (uint64_t)off, take, w->d2h_stream);
            if (st != PC_OK) return st;
            st = pc_stream_sync_raw(w->d2h_stream);
            if (st != PC_OK) return st;
            memcpy(dst_b + off, w->stage_bufs[0], take);
            __atomic_add_fetch(&w->staged_chunks, 1, __ATOMIC_RELAXED);
            off += take;
        }
        return PC_OK;
    }

    /* Double-buffered 2-slot pinned ring: overlap PCIe Gen5 DMA into `stage_bufs[cur]`
       with CPU copy-out from `stage_bufs[prev]` into pre-faulted pageable `dst_b`. */
    size_t n_chunks = (sl->bytes + chunk_cap - 1u) / chunk_cap;
    size_t first_len = chunk_cap;
    PcStatus st = pc_download_raw(w->stage_bufs[0], sl->src, first_len, w->d2h_stream);
    if (st != PC_OK) return st;
    st = pc_record(w->stage_evs[0], w->d2h_stream);
    if (st != PC_OK) return st;

    for (size_t c = 1u; c < n_chunks; c++) {
        size_t cur_slot  = c & 1u;
        size_t prev_slot = (c - 1u) & 1u;
        size_t cur_off   = c * chunk_cap;
        size_t cur_len   = (sl->bytes - cur_off > chunk_cap) ? chunk_cap : (sl->bytes - cur_off);
        size_t prev_off  = (c - 1u) * chunk_cap;
        size_t prev_len  = chunk_cap;

        st = pc_download_raw(w->stage_bufs[cur_slot], sl->src + (uint64_t)cur_off, cur_len, w->d2h_stream);
        if (st != PC_OK) return st;
        st = pc_record(w->stage_evs[cur_slot], w->d2h_stream);
        if (st != PC_OK) return st;

        st = pc_event_sync_raw(w->stage_evs[prev_slot]);
        if (st != PC_OK) return st;
        memcpy(dst_b + prev_off, w->stage_bufs[prev_slot], prev_len);
        __atomic_add_fetch(&w->staged_chunks, 1, __ATOMIC_RELAXED);
    }

    size_t last_slot = (n_chunks - 1u) & 1u;
    size_t last_off  = (n_chunks - 1u) * chunk_cap;
    size_t last_len  = sl->bytes - last_off;
    st = pc_event_sync_raw(w->stage_evs[last_slot]);
    if (st != PC_OK) return st;
    memcpy(dst_b + last_off, w->stage_bufs[last_slot], last_len);
    __atomic_add_fetch(&w->staged_chunks, 1, __ATOMIC_RELAXED);
    return PC_OK;
}

static void pc_cc_worker_loop(PcAsyncD2HWorker *w) {
    for (;;) {
        PcCcQueueItem item;
        pc_cc_mtx_lock(&w->mu);
        while (!w->stopping && w->count == 0) {
            pc_cc_cv_wait(&w->not_empty_cv, &w->mu);
        }
        /* Drain all accepted items on shutdown so no caller ever hangs. */
        if (w->count == 0) {
            pc_cc_mtx_unlock(&w->mu);
            return;
        }
        item = w->ring[w->head];
        memset(&w->ring[w->head], 0, sizeof(w->ring[w->head]));
        w->head = (w->head + 1u) % w->cap;
        w->count--;
        pc_cc_cv_signal(&w->not_full_cv);
        pc_cc_mtx_unlock(&w->mu);

        /* Pre-fault destination host checkpoint/prefix pages in parallel while producer GPU
           stream finishes computing so minor page faults never stall DMA or copy-out. */
        if (w->prefault_dst && !item.copy_fn) {
            const PcCcD2HSlice *pf_sl = item.heap_slices ? item.heap_slices : item.inline_slices;
            for (size_t i = 0; i < item.n_slices; i++) {
                if (pf_sl[i].bytes == 0 || !pf_sl[i].dst) continue;
                psionic_prefault_host_pages(pf_sl[i].dst, pf_sl[i].bytes);
                __atomic_add_fetch(&w->prefault_pages, (uint64_t)((pf_sl[i].bytes + 4095u) / 4096u), __ATOMIC_RELAXED);
            }
        }

        PcStatus err = PC_OK;
        /* Wait for producer readiness via both host event-sync (avoids holding driver
           stream lock while producer kernels execute) and stream event wait. */
        PcStatus ev_st = pc_event_sync_raw(item.src_ready);
        if (ev_st != PC_OK) err = ev_st;
        if (err == PC_OK) {
            PcStatus wt_st = pc_wait(w->d2h_stream, item.src_ready);
            if (wt_st != PC_OK) err = wt_st;
        }

        if (err == PC_OK) {
            if (item.copy_fn) {
                err = item.copy_fn(w->d2h_stream, item.user_ctx);
            } else {
                const PcCcD2HSlice *sl = item.heap_slices ? item.heap_slices : item.inline_slices;
                for (size_t i = 0; i < item.n_slices; i++) {
                    if (sl[i].bytes == 0) continue;
                    PcStatus cp_st = pc_cc_copy_slice_staged(w, &sl[i]);
                    if (cp_st != PC_OK) {
                        err = cp_st;
                        break;
                    }
                }
            }
        }

        /* Unconditional stream fence: even if a batch or callback failed after queueing
           partial copies, wait for all in-flight DMA into pageable buffers to finish
           BEFORE freeing captures/slices or signaling completion to the caller. */
        PcStatus sync_st = pc_stream_sync_raw(w->d2h_stream);
        if (sync_st != PC_OK && err == PC_OK) {
            err = sync_st;
        }

        if (item.cleanup_fn) {
            item.cleanup_fn(item.user_ctx);
        }
        free(item.heap_slices);
        pc_cc_recycle_event(w, item.src_ready);
        pc_cc_done_complete(item.done, err);
    }
}

#ifdef _WIN32
static unsigned __stdcall pc_cc_thread_entry(void *arg) {
    pc_cc_worker_loop((PcAsyncD2HWorker *)arg);
    return 0;
}
#else
static void *pc_cc_thread_entry(void *arg) {
    pc_cc_worker_loop((PcAsyncD2HWorker *)arg);
    return NULL;
}
#endif

PcStatus pc_cc_worker_create_staged(const PcCcWorkerStagedConfig *cfg, PcAsyncD2HWorker **out_worker) {
    if (!out_worker) return PC_ARGUMENT;
    *out_worker = NULL;

    size_t queue_cap = cfg ? cfg->queue_cap : 0u;
    if (queue_cap == 0) queue_cap = PC_CC_WORKER_DEFAULT_CAP;
    if (queue_cap < 4u) queue_cap = 4u;
    if (queue_cap > PC_CC_WORKER_MAX_CAP) queue_cap = PC_CC_WORKER_MAX_CAP;

    PcAsyncD2HWorker *w = (PcAsyncD2HWorker *)calloc(1, sizeof(*w));
    if (!w) return PC_MEMORY;
    w->cap = queue_cap;
    w->prefault_dst = (!cfg || cfg->prefault_dst) ? 1 : 0;
    w->cache_ram_limit_bytes = cfg ? cfg->cache_ram_limit_bytes : 0u;
    w->budget_ctx = cfg ? cfg->budget_ctx : NULL;
    w->reserve_budget = cfg ? cfg->reserve_budget : NULL;
    w->release_budget = cfg ? cfg->release_budget : NULL;
    pc_cc_mtx_init(&w->mu);
    pc_cc_cv_init(&w->not_empty_cv);
    pc_cc_cv_init(&w->not_full_cv);

    w->ring = (PcCcQueueItem *)calloc(queue_cap, sizeof(PcCcQueueItem));
    w->ev_pool = (PcEvent *)calloc(queue_cap, sizeof(PcEvent));
    if (!w->ring || !w->ev_pool) {
        pc_cc_worker_destroy(w);
        return PC_MEMORY;
    }

    PcStatus st = pc_stream(&w->d2h_stream);
    if (st != PC_OK) {
        pc_cc_worker_destroy(w);
        return st;
    }

    /* Allocate at most `<= 2` reusable page-locked (`cuMemAllocHost`) staging buffers,
       strictly bounded by and deducted from `--cache-ram` (`cache_ram_limit_bytes` / `reserve_budget`). */
    if (cfg && cfg->max_staging_buffers > 0u && !pc_is_confidential_compute()) {
        uint32_t want_bufs = cfg->max_staging_buffers;
        if (want_bufs > PC_CC_MAX_STAGING_BUFFERS) want_bufs = PC_CC_MAX_STAGING_BUFFERS;
        size_t bsz = (cfg->staging_buf_bytes > 0u) ? cfg->staging_buf_bytes : PC_CC_DEFAULT_STAGING_BYTES;
        bsz = (bsz + 4095u) & ~(size_t)4095u;
        if (w->cache_ram_limit_bytes > 0u) {
            /* Never let pinned staging exceed 50% (or total) of `--cache-ram` budget. */
            size_t max_stage_pool = w->cache_ram_limit_bytes / 2u;
            max_stage_pool &= ~(size_t)4095u;
            if (max_stage_pool < 4096u) {
                want_bufs = 0u;
            } else if ((size_t)want_bufs * bsz > max_stage_pool) {
                size_t per_buf = (max_stage_pool / (size_t)want_bufs) & ~(size_t)4095u;
                if (per_buf >= 4096u) {
                    bsz = per_buf;
                } else {
                    want_bufs = 1u;
                    bsz = max_stage_pool;
                }
            }
        }
        w->stage_buf_bytes = bsz;
        for (uint32_t b = 0; b < want_bufs; b++) {
            if (w->cache_ram_limit_bytes > 0u && w->staging_total_bytes + bsz > w->cache_ram_limit_bytes) {
                break;
            }
            if (w->reserve_budget && w->reserve_budget(w->budget_ctx, bsz) != 0) {
                break;
            }
            void *pbuf = NULL;
            if (pc_host_alloc(bsz, &pbuf) != PC_OK || !pbuf) {
                if (w->release_budget) w->release_budget(w->budget_ctx, bsz);
                break;
            }
            PcEvent sev = NULL;
            if (pc_event(&sev) != PC_OK || !sev) {
                (void)pc_host_free(pbuf);
                if (w->release_budget) w->release_budget(w->budget_ctx, bsz);
                break;
            }
            memset(pbuf, 0, bsz);
            w->stage_bufs[w->n_stage_bufs] = pbuf;
            w->stage_evs[w->n_stage_bufs] = sev;
            w->n_stage_bufs++;
            w->staging_total_bytes += bsz;
        }
        if (w->n_stage_bufs == 0u) {
            w->stage_buf_bytes = 0u;
        }
    }

#ifdef _WIN32
    uintptr_t th = _beginthreadex(NULL, 0, pc_cc_thread_entry, w, 0, NULL);
    if (th == 0) {
        pc_cc_worker_destroy(w);
        return PC_DRIVER;
    }
    w->thread = (HANDLE)th;
#else
    if (pthread_create(&w->thread, NULL, pc_cc_thread_entry, w) != 0) {
        pc_cc_worker_destroy(w);
        return PC_DRIVER;
    }
#endif
    w->thread_started = 1;
    *out_worker = w;
    return PC_OK;
}

PcStatus pc_cc_worker_create(size_t queue_cap, PcAsyncD2HWorker **out_worker) {
    PcCcWorkerStagedConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.queue_cap = queue_cap;
    cfg.prefault_dst = 1;
    return pc_cc_worker_create_staged(&cfg, out_worker);
}

size_t pc_cc_worker_staging_buffer_count(const PcAsyncD2HWorker *w) {
    return w ? w->n_stage_bufs : 0u;
}

size_t pc_cc_worker_staging_bytes(const PcAsyncD2HWorker *w) {
    return w ? w->staging_total_bytes : 0u;
}

uint64_t pc_cc_worker_staged_chunks(const PcAsyncD2HWorker *w) {
    return w ? __atomic_load_n(&w->staged_chunks, __ATOMIC_RELAXED) : 0ULL;
}

uint64_t pc_cc_worker_prefault_pages(const PcAsyncD2HWorker *w) {
    return w ? __atomic_load_n(&w->prefault_pages, __ATOMIC_RELAXED) : 0ULL;
}

void pc_cc_worker_destroy(PcAsyncD2HWorker *w) {
    if (!w) return;
    if (w->thread_started) {
        pc_cc_mtx_lock(&w->mu);
        w->stopping = 1;
        pc_cc_cv_broadcast(&w->not_empty_cv);
        pc_cc_cv_broadcast(&w->not_full_cv);
        pc_cc_mtx_unlock(&w->mu);
#ifdef _WIN32
        WaitForSingleObject(w->thread, INFINITE);
        CloseHandle(w->thread);
#else
        pthread_join(w->thread, NULL);
#endif
        w->thread_started = 0;
    }
    if (w->d2h_stream) {
        (void)pc_stream_sync_raw(w->d2h_stream);
    }
    for (size_t b = 0; b < w->n_stage_bufs; b++) {
        if (w->stage_evs[b]) {
            (void)pc_destroy_event(w->stage_evs[b]);
            w->stage_evs[b] = NULL;
        }
        if (w->stage_bufs[b]) {
            (void)pc_host_free(w->stage_bufs[b]);
            w->stage_bufs[b] = NULL;
            if (w->release_budget && w->stage_buf_bytes > 0u) {
                w->release_budget(w->budget_ctx, w->stage_buf_bytes);
            }
        }
    }
    w->n_stage_bufs = 0u;
    w->staging_total_bytes = 0u;
    if (w->ev_pool) {
        for (size_t i = 0; i < w->ev_pool_count; i++) {
            if (w->ev_pool[i]) (void)pc_destroy_event(w->ev_pool[i]);
        }
        free(w->ev_pool);
    }
    if (w->d2h_stream) {
        (void)pc_destroy_stream(w->d2h_stream);
    }
    free(w->ring);
    pc_cc_cv_destroy(&w->not_full_cv);
    pc_cc_cv_destroy(&w->not_empty_cv);
    pc_cc_mtx_destroy(&w->mu);
    free(w);
}

static PcStatus pc_cc_enqueue_item(PcAsyncD2HWorker *w, PcStream producer_stream, PcCcQueueItem *item, PcCopyDone **out_done) {
    PcEvent ev = NULL;
    PcStatus st = pc_cc_acquire_event(w, &ev);
    if (st != PC_OK) return st;
    st = pc_record(ev, producer_stream);
    if (st != PC_OK) {
        pc_cc_recycle_event(w, ev);
        return st;
    }

    PcCopyDone *done = pc_cc_done_alloc();
    if (!done) {
        pc_cc_recycle_event(w, ev);
        return PC_MEMORY;
    }
    item->src_ready = ev;
    item->done      = done;

    pc_cc_mtx_lock(&w->mu);
    while (!w->stopping && w->count >= w->cap) {
        pc_cc_cv_wait(&w->not_full_cv, &w->mu);
    }
    if (w->stopping) {
        pc_cc_mtx_unlock(&w->mu);
        pc_cc_recycle_event(w, ev);
        /* Release both worker + caller refs */
        pc_cc_done_release(done);
        pc_cc_done_release(done);
        return PC_DRIVER;
    }
    size_t tail = (w->head + w->count) % w->cap;
    w->ring[tail] = *item;
    w->count++;
    pc_cc_cv_signal(&w->not_empty_cv);
    pc_cc_mtx_unlock(&w->mu);

    *out_done = done;
    return PC_OK;
}

PcStatus pc_cc_worker_submit_d2h_batch(PcAsyncD2HWorker *w,
                                       PcStream producer_stream,
                                       const PcCcD2HSlice *slices,
                                       size_t n_slices,
                                       PcCopyDone **out_done) {
    if (!w || !out_done || (n_slices > 0 && !slices)) return PC_ARGUMENT;
    *out_done = NULL;
    for (size_t i = 0; i < n_slices; i++) {
        if (slices[i].bytes > 0 && (!slices[i].dst || !slices[i].src)) return PC_ARGUMENT;
    }

    PcCcQueueItem item;
    memset(&item, 0, sizeof(item));
    item.n_slices = n_slices;
    if (n_slices <= PC_CC_MAX_INLINE_SLICES) {
        if (n_slices > 0) memcpy(item.inline_slices, slices, n_slices * sizeof(PcCcD2HSlice));
    } else {
        item.heap_slices = (PcCcD2HSlice *)malloc(n_slices * sizeof(PcCcD2HSlice));
        if (!item.heap_slices) return PC_MEMORY;
        memcpy(item.heap_slices, slices, n_slices * sizeof(PcCcD2HSlice));
    }

    PcStatus st = pc_cc_enqueue_item(w, producer_stream, &item, out_done);
    if (st != PC_OK) {
        free(item.heap_slices);
    }
    return st;
}

PcStatus pc_cc_worker_submit_d2h(PcAsyncD2HWorker *w,
                                 PcStream producer_stream,
                                 void *dst,
                                 PcBuffer src,
                                 size_t bytes,
                                 PcCopyDone **out_done) {
    PcCcD2HSlice sl;
    sl.dst   = dst;
    sl.src   = src;
    sl.bytes = bytes;
    return pc_cc_worker_submit_d2h_batch(w, producer_stream, &sl, 1u, out_done);
}

PcStatus pc_cc_worker_submit_fn(PcAsyncD2HWorker *w,
                                PcStream producer_stream,
                                PcCcCopyFn copy_fn,
                                PcCcCleanupFn cleanup_fn,
                                void *user_ctx,
                                PcCopyDone **out_done) {
    if (!w || !copy_fn || !out_done) return PC_ARGUMENT;
    *out_done = NULL;
    PcCcQueueItem item;
    memset(&item, 0, sizeof(item));
    item.copy_fn    = copy_fn;
    item.cleanup_fn = cleanup_fn;
    item.user_ctx   = user_ctx;
    return pc_cc_enqueue_item(w, producer_stream, &item, out_done);
}

PcStatus pc_cc_worker_d2h_sync(PcAsyncD2HWorker *w,
                               PcStream producer_stream,
                               void *dst,
                               PcBuffer src,
                               size_t bytes) {
    if (bytes == 0) return PC_OK;
    PcCopyDone *done = NULL;
    PcStatus st = pc_cc_worker_submit_d2h(w, producer_stream, dst, src, bytes, &done);
    if (st != PC_OK) return st;
    return pc_cc_done_wait_and_release(done);
}

PcStatus pc_cc_worker_d2h_batch_sync(PcAsyncD2HWorker *w,
                                     PcStream producer_stream,
                                     const PcCcD2HSlice *slices,
                                     size_t n_slices) {
    PcCopyDone *done = NULL;
    PcStatus st = pc_cc_worker_submit_d2h_batch(w, producer_stream, slices, n_slices, &done);
    if (st != PC_OK) return st;
    return pc_cc_done_wait_and_release(done);
}
