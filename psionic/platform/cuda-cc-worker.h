/* Dedicated asynchronous Device-to-Host copy worker for NVIDIA Confidential Computing (#1267).
   Under NVIDIA CC / Protected PCIe, cuMemcpyDtoHAsync is forced synchronous on encrypted bounce
   buffers and blocks the calling thread at issue time. Offloading D2H readbacks onto a dedicated
   worker thread with its own private non-blocking copy stream keeps the main submission thread
   enqueueing subsequent GPU work without stalling, while guaranteeing that every copy (including
   partial failures) is stream-synchronized before completion is signaled. */
#ifndef PSIONIC_CUDA_CC_WORKER_H
#define PSIONIC_CUDA_CC_WORKER_H

#include "cuda-host.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PC_CC_WORKER_DEFAULT_CAP   64u
#define PC_CC_WORKER_MAX_CAP     4096u
#define PC_CC_MAX_INLINE_SLICES     4u

typedef struct PcAsyncD2HWorker PcAsyncD2HWorker;
typedef struct PcCopyDone       PcCopyDone;

typedef struct {
    void    *dst;
    PcBuffer src;
    size_t   bytes;
} PcCcD2HSlice;

typedef PcStatus (*PcCcCopyFn)(PcStream d2h_stream, void *user_ctx);
typedef void     (*PcCcCleanupFn)(void *user_ctx);

/* Creates a dedicated D2H worker with its own private non-blocking CUDA copy stream
   and bounded FIFO queue (`queue_cap == 0` uses PC_CC_WORKER_DEFAULT_CAP). */
PcStatus pc_cc_worker_create(size_t queue_cap, PcAsyncD2HWorker **out_worker);

/* Gracefully drains all accepted submissions, joins the worker thread, and frees CUDA handles. */
void pc_cc_worker_destroy(PcAsyncD2HWorker *worker);

/* Records `src_ready` on `producer_stream` and enqueues a D2H copy (or multi-slice batch / callback)
   to execute on the worker's private stream. Caller owns one reference on `*out_done` and must
   release it via `pc_cc_done_release` or `pc_cc_done_wait_and_release`. */
PcStatus pc_cc_worker_submit_d2h(PcAsyncD2HWorker *worker,
                                 PcStream producer_stream,
                                 void *dst,
                                 PcBuffer src,
                                 size_t bytes,
                                 PcCopyDone **out_done);

PcStatus pc_cc_worker_submit_d2h_batch(PcAsyncD2HWorker *worker,
                                       PcStream producer_stream,
                                       const PcCcD2HSlice *slices,
                                       size_t n_slices,
                                       PcCopyDone **out_done);

PcStatus pc_cc_worker_submit_fn(PcAsyncD2HWorker *worker,
                                PcStream producer_stream,
                                PcCcCopyFn copy_fn,
                                PcCcCleanupFn cleanup_fn,
                                void *user_ctx,
                                PcCopyDone **out_done);

/* Blocks until the copy and its private-stream fence complete; returns copy PcStatus. */
PcStatus pc_cc_done_wait(PcCopyDone *done);
int      pc_cc_done_query(const PcCopyDone *done);
void     pc_cc_done_release(PcCopyDone *done);
PcStatus pc_cc_done_wait_and_release(PcCopyDone *done);

/* Convenience wrappers that submit to `worker` and wait + release `PcCopyDone`. */
PcStatus pc_cc_worker_d2h_sync(PcAsyncD2HWorker *worker,
                               PcStream producer_stream,
                               void *dst,
                               PcBuffer src,
                               size_t bytes);

PcStatus pc_cc_worker_d2h_batch_sync(PcAsyncD2HWorker *worker,
                                     PcStream producer_stream,
                                     const PcCcD2HSlice *slices,
                                     size_t n_slices);

#ifdef __cplusplus
}
#endif

#endif
