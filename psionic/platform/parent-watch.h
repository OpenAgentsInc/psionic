/* Firm reason: 5 (thin OS parent-process exit watcher over macOS kqueue EVFILT_PROC,
   Linux pidfd_open, and Win32 SYNCHRONIZE handle; holds no product logic) */
/*
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef PSIONIC_PARENT_WATCH_H
#define PSIONIC_PARENT_WATCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*PsionicParentExitFn)(int64_t parent_pid, void *user_ctx);

typedef struct PsionicParentWatch {
    int64_t             parent_pid;
    PsionicParentExitFn on_exit;
    void               *user_ctx;
    int                 started;
    int                 triggered;
    void               *impl;
} PsionicParentWatch;

/* Parse a `--parent-pid` CLI argument string strictly (`> 0` decimal integer).
   Returns 0 on success (writing `*out_pid`), or -1 on invalid input. */
int psionic_parent_watch_parse_pid(const char *arg, int64_t *out_pid);

/* Start watching `parent_pid` (`<= 0` is a no-op returning 0).
   If `parent_pid` has already exited (or is a zombie) before/during attach,
   immediately sets `pw->triggered = 1`, logs to stderr, invokes `on_exit`,
   and returns 0 without spawning a background thread.
   Returns 0 on success, -1 on fatal OS setup error. */
int psionic_parent_watch_start(PsionicParentWatch *pw,
                               int64_t parent_pid,
                               PsionicParentExitFn on_exit,
                               void *user_ctx);

/* Register a bound TCP listening socket (`listen_fd`, `bind_host`, `bound_port`)
   so parent death immediately wakes any blocked `poll()`/`accept()` via
   `shutdown(SHUT_RDWR)` + a non-blocking loopback TCP connect poke (`< 1 ms`).
   If `bound_port <= 0`, queries `getsockname(listen_fd, ...)` automatically.
   If parent exit already fired before `set_listener`, wakes immediately. */
void psionic_parent_watch_set_listener(PsionicParentWatch *pw,
                                       int listen_fd,
                                       const char *bind_host,
                                       int bound_port);

/* Return 1 if parent exit has been observed, 0 otherwise. */
int psionic_parent_watch_triggered(const PsionicParentWatch *pw);

/* Disarm listener, signal the background watcher thread (if running), join it,
   and release all OS handles/memory. Safe to call multiple times or on a
   zero-initialized `PsionicParentWatch`. */
void psionic_parent_watch_stop(PsionicParentWatch *pw);

/* Notify parent-watch that Phase-2 OS kernel confinement (Seatbelt / seccomp-bpf)
   is active so listener wakeup relies strictly on `shutdown(listen_fd, SHUT_RDWR)`
   + `pthread_kill(..., SIGTERM)` without invoking `socket()` or `connect()`. */
void psionic_parent_watch_notify_confined(void);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_PARENT_WATCH_H */
