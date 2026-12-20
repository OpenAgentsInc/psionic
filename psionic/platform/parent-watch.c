/* Firm reason: 5 (thin OS parent-process exit watcher over macOS kqueue EVFILT_PROC,
   Linux pidfd_open, and Win32 SYNCHRONIZE handle; holds no product logic) */
/*
 * SPDX-License-Identifier: Apache-2.0
 */
#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <sys/socket.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libproc.h>
#include <sys/event.h>
#include <sys/proc.h>
#include <sys/time.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#ifndef SYS_pidfd_open
#if defined(__x86_64__) || defined(__aarch64__)
#define SYS_pidfd_open 434
#endif
#endif
#endif
#endif

#include "parent-watch.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int psionic_parent_watch_parse_pid(const char *arg, int64_t *out_pid) {
    if (!arg || !out_pid || arg[0] < '1' || arg[0] > '9') return -1;
#ifdef _WIN32
    const uint64_t max_pid = 0xFFFFFFFEULL;
#else
    const uint64_t max_pid = (uint64_t)INT_MAX;
#endif
    uint64_t acc = 0;
    for (size_t i = 0; arg[i] != '\0'; i++) {
        if (arg[i] < '0' || arg[i] > '9') return -1;
        uint64_t d = (uint64_t)(arg[i] - '0');
        if (acc > (max_pid - d) / 10ULL) return -1;
        acc = acc * 10ULL + d;
    }
    if (acc == 0) return -1;
    *out_pid = (int64_t)acc;
    return 0;
}

static void pw_normalize_wake_host(const char *bind_host, char out_host[64]) {
    if (!bind_host || !bind_host[0] ||
        strcmp(bind_host, "0.0.0.0") == 0 ||
        strcmp(bind_host, "::") == 0 ||
        strcmp(bind_host, "[::]") == 0 ||
        strcmp(bind_host, "*") == 0) {
        memcpy(out_host, "127.0.0.1", 10);
        return;
    }
    size_t n = strlen(bind_host);
    if (n >= 64) {
        memcpy(out_host, "127.0.0.1", 10);
        return;
    }
    memcpy(out_host, bind_host, n + 1);
}

static int pw_query_bound_port(int listen_fd) {
    if (listen_fd < 0) return 0;
    struct sockaddr_storage ss;
    memset(&ss, 0, sizeof(ss));
#ifdef _WIN32
    int slen = (int)sizeof(ss);
    if (getsockname((SOCKET)(uintptr_t)listen_fd, (struct sockaddr *)&ss, &slen) != 0) return 0;
#else
    socklen_t slen = (socklen_t)sizeof(ss);
    if (getsockname(listen_fd, (struct sockaddr *)&ss, &slen) != 0) return 0;
#endif
    if (ss.ss_family == AF_INET) {
        return (int)ntohs(((const struct sockaddr_in *)&ss)->sin_port);
    }
    if (ss.ss_family == AF_INET6) {
        return (int)ntohs(((const struct sockaddr_in6 *)&ss)->sin6_port);
    }
    return 0;
}

#ifndef _WIN32
static _Atomic int g_pw_confined = 0;
#endif

static void pw_poke_listener(int listen_fd,
                             const char *wake_host,
                             int bound_port
#ifndef _WIN32
                             , int has_listener_tid,
                             pthread_t listener_tid
#endif
) {
#ifdef _WIN32
    if (listen_fd >= 0) {
        (void)shutdown((SOCKET)(uintptr_t)listen_fd, SD_BOTH);
    }
    if (bound_port > 0 && bound_port <= 65535) {
        SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s != INVALID_SOCKET) {
            u_long nb = 1;
            (void)ioctlsocket(s, FIONBIO, &nb);
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_port = htons((uint16_t)bound_port);
            if (!wake_host || inet_pton(AF_INET, wake_host, &addr.sin_addr) != 1) {
                (void)inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            }
            if (connect(s, (const struct sockaddr *)&addr, (int)sizeof(addr)) != 0 &&
                WSAGetLastError() == WSAEWOULDBLOCK) {
                WSAPOLLFD pfd;
                pfd.fd = s;
                pfd.events = POLLWRNORM;
                pfd.revents = 0;
                (void)WSAPoll(&pfd, 1, 5);
            }
            closesocket(s);
        }
    }
#else
    if (listen_fd >= 0) {
        (void)shutdown(listen_fd, SHUT_RDWR);
    }
    if (atomic_load_explicit(&g_pw_confined, memory_order_acquire) != 0) {
        if (has_listener_tid) {
            (void)pthread_kill(listener_tid, SIGTERM);
        }
        return;
    }
    if (bound_port > 0 && bound_port <= 65535) {
        int s = socket(AF_INET, SOCK_STREAM, 0);
        if (s >= 0) {
            int fl = fcntl(s, F_GETFL, 0);
            if (fl >= 0) (void)fcntl(s, F_SETFL, fl | O_NONBLOCK);
            int fdfl = fcntl(s, F_GETFD, 0);
            if (fdfl >= 0) (void)fcntl(s, F_SETFD, fdfl | FD_CLOEXEC);
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_port = htons((uint16_t)bound_port);
            if (!wake_host || inet_pton(AF_INET, wake_host, &addr.sin_addr) != 1) {
                (void)inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            }
            if (connect(s, (const struct sockaddr *)&addr, sizeof(addr)) < 0 && errno == EINPROGRESS) {
                struct pollfd pfd;
                pfd.fd = s;
                pfd.events = POLLOUT;
                pfd.revents = 0;
                (void)poll(&pfd, 1, 5);
            }
            close(s);
        }
    }
#endif
}

#ifdef _WIN32

typedef struct PsionicParentWatchImpl {
    CRITICAL_SECTION    mu;
    HANDLE              proc_handle;
    HANDLE              stop_event;
    HANDLE              thread_handle;
    int                 thread_running;
    volatile LONG       triggered;
    int64_t             parent_pid;
    PsionicParentExitFn on_exit;
    void               *user_ctx;
    int                 listen_fd;
    int                 bound_port;
    int                 has_listener_thread;
    pthread_t           listener_thread;
    char                wake_host[64];
} PsionicParentWatchImpl;

static void pw_fire_exit(PsionicParentWatch *pw, PsionicParentWatchImpl *impl) {
    if (InterlockedCompareExchange(&impl->triggered, 1, 0) != 0) return;
    pw->triggered = 1;
    fprintf(stderr,
            "[psionic-parent-watch] parent process %lld exited; initiating clean shutdown\n",
            (long long)impl->parent_pid);
    fflush(stderr);
    if (impl->on_exit) {
        impl->on_exit(impl->parent_pid, impl->user_ctx);
    }
    EnterCriticalSection(&impl->mu);
    int lfd = impl->listen_fd;
    int port = impl->bound_port;
    char host[64];
    memcpy(host, impl->wake_host, sizeof(host));
    LeaveCriticalSection(&impl->mu);
    if (lfd >= 0 || port > 0) {
        pw_poke_listener(lfd, host, port);
    }
}

static DWORD WINAPI pw_win_thread(LPVOID arg) {
    PsionicParentWatch *pw = (PsionicParentWatch *)arg;
    PsionicParentWatchImpl *impl = (PsionicParentWatchImpl *)pw->impl;
    HANDLE handles[2];
    handles[0] = impl->proc_handle;
    handles[1] = impl->stop_event;
    DWORD rc = WaitForMultipleObjects(2, handles, FALSE, INFINITE);
    if (rc == WAIT_OBJECT_0) {
        pw_fire_exit(pw, impl);
    }
    return 0;
}

int psionic_parent_watch_start(PsionicParentWatch *pw,
                               int64_t parent_pid,
                               PsionicParentExitFn on_exit,
                               void *user_ctx) {
    if (!pw) return -1;
    memset(pw, 0, sizeof(*pw));
    pw->parent_pid = parent_pid;
    pw->on_exit = on_exit;
    pw->user_ctx = user_ctx;
    if (parent_pid <= 0) return 0;
    if ((uint64_t)parent_pid > 0xFFFFFFFEULL || (DWORD)parent_pid == GetCurrentProcessId()) {
        return -1;
    }

    PsionicParentWatchImpl *impl = (PsionicParentWatchImpl *)calloc(1, sizeof(*impl));
    if (!impl) return -1;
    InitializeCriticalSection(&impl->mu);
    impl->parent_pid = parent_pid;
    impl->on_exit = on_exit;
    impl->user_ctx = user_ctx;
    impl->listen_fd = -1;
    impl->bound_port = 0;
    memcpy(impl->wake_host, "127.0.0.1", 10);
    pw->impl = impl;
    pw->started = 1;

    HANDLE proc = OpenProcess(SYNCHRONIZE, FALSE, (DWORD)parent_pid);
    if (!proc) {
        DWORD err = GetLastError();
        if (err == ERROR_INVALID_PARAMETER) {
            pw_fire_exit(pw, impl);
            return 0;
        }
        DeleteCriticalSection(&impl->mu);
        free(impl);
        pw->impl = NULL;
        pw->started = 0;
        return -1;
    }

    if (WaitForSingleObject(proc, 0) == WAIT_OBJECT_0) {
        CloseHandle(proc);
        pw_fire_exit(pw, impl);
        return 0;
    }

    HANDLE stop_ev = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (!stop_ev) {
        CloseHandle(proc);
        DeleteCriticalSection(&impl->mu);
        free(impl);
        pw->impl = NULL;
        pw->started = 0;
        return -1;
    }

    impl->proc_handle = proc;
    impl->stop_event = stop_ev;
    HANDLE th = CreateThread(NULL, 256 * 1024, pw_win_thread, pw, 0, NULL);
    if (!th) {
        CloseHandle(stop_ev);
        CloseHandle(proc);
        DeleteCriticalSection(&impl->mu);
        free(impl);
        pw->impl = NULL;
        pw->started = 0;
        return -1;
    }
    impl->thread_handle = th;
    impl->thread_running = 1;
    return 0;
}

void psionic_parent_watch_set_listener(PsionicParentWatch *pw,
                                       int listen_fd,
                                       const char *bind_host,
                                       int bound_port) {
    if (!pw || !pw->impl) return;
    PsionicParentWatchImpl *impl = (PsionicParentWatchImpl *)pw->impl;
    int eff_port = bound_port > 0 ? bound_port : pw_query_bound_port(listen_fd);
    char host[64];
    pw_normalize_wake_host(bind_host, host);

    EnterCriticalSection(&impl->mu);
    impl->listen_fd = listen_fd;
    impl->bound_port = eff_port;
    memcpy(impl->wake_host, host, sizeof(host));
    LONG already = InterlockedCompareExchange(&impl->triggered, 0, 0);
    LeaveCriticalSection(&impl->mu);

    if (already != 0) {
        pw_poke_listener(listen_fd, host, eff_port);
    }
}

int psionic_parent_watch_triggered(const PsionicParentWatch *pw) {
    if (!pw) return 0;
    if (!pw->impl) return pw->triggered ? 1 : 0;
    PsionicParentWatchImpl *impl = (PsionicParentWatchImpl *)pw->impl;
    return InterlockedCompareExchange(&impl->triggered, 0, 0) != 0 ? 1 : 0;
}

void psionic_parent_watch_stop(PsionicParentWatch *pw) {
    if (!pw || !pw->impl) return;
    PsionicParentWatchImpl *impl = (PsionicParentWatchImpl *)pw->impl;
    EnterCriticalSection(&impl->mu);
    impl->listen_fd = -1;
    impl->bound_port = 0;
    LeaveCriticalSection(&impl->mu);

    if (impl->thread_running) {
        if (impl->stop_event) SetEvent(impl->stop_event);
        WaitForSingleObject(impl->thread_handle, INFINITE);
        CloseHandle(impl->thread_handle);
        impl->thread_handle = NULL;
        impl->thread_running = 0;
    }
    if (impl->stop_event) {
        CloseHandle(impl->stop_event);
        impl->stop_event = NULL;
    }
    if (impl->proc_handle) {
        CloseHandle(impl->proc_handle);
        impl->proc_handle = NULL;
    }
    DeleteCriticalSection(&impl->mu);
    free(impl);
    pw->impl = NULL;
    pw->started = 0;
}

void psionic_parent_watch_notify_confined(void) {}

#else /* POSIX (__APPLE__, __linux__, etc.) */

void psionic_parent_watch_notify_confined(void) {
    atomic_store_explicit(&g_pw_confined, 1, memory_order_release);
}

typedef struct PsionicParentWatchImpl {
    pthread_mutex_t     mu;
    pthread_t           thread;
    int                 thread_running;
    _Atomic int         triggered;
    _Atomic int         stop_requested;
    int64_t             parent_pid;
    PsionicParentExitFn on_exit;
    void               *user_ctx;
    int                 listen_fd;
    int                 bound_port;
    int                 has_listener_thread;
    pthread_t           listener_thread;
    char                wake_host[64];
    int                 stop_pipe[2];
#if defined(__APPLE__)
    int                 kq_fd;
    int                 use_kqueue;
#elif defined(__linux__)
    int                 pidfd;
    unsigned long long  proc_starttime0;
    int                 direct_parent;
#else
    int                 direct_parent;
#endif
} PsionicParentWatchImpl;

static void pw_set_cloexec(int fd) {
    if (fd < 0) return;
    int fl = fcntl(fd, F_GETFD, 0);
    if (fl >= 0) (void)fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
}

static int pw_init_stop_pipe(int stop_pipe[2]) {
    if (pipe(stop_pipe) != 0) return -1;
    pw_set_cloexec(stop_pipe[0]);
    pw_set_cloexec(stop_pipe[1]);
    for (int i = 0; i < 2; i++) {
        int fl = fcntl(stop_pipe[i], F_GETFL, 0);
        if (fl >= 0) (void)fcntl(stop_pipe[i], F_SETFL, fl | O_NONBLOCK);
    }
    return 0;
}

#if defined(__APPLE__)
static int pw_apple_pid_dead(pid_t pid) {
    if (kill(pid, 0) != 0 && errno == ESRCH) return 1;
    struct proc_bsdinfo pbi;
    memset(&pbi, 0, sizeof(pbi));
    int n = proc_pidinfo((int)pid, PROC_PIDTBSDINFO, 0, &pbi, (int)sizeof(pbi));
    if (n <= 0 && errno == ESRCH) return 1;
    if (n == (int)sizeof(pbi) && pbi.pbi_status == SZOMB) return 1;
    return 0;
}
#elif defined(__linux__)
/* Reads `/proc/<pid>/stat` process state ('R','S','Z','X',...) and field 22 (`starttime`).
   Returns 0 if `/proc/<pid>/stat` was parsed, -1 if the process no longer exists. */
static int pw_linux_read_proc_stat(pid_t pid, char *out_state, unsigned long long *out_starttime) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/stat", (int)pid);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    char buf[1024];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return -1;
    buf[n] = '\0';

    const char *rparen = strrchr(buf, ')');
    if (!rparen || rparen[1] != ' ' || rparen[2] == '\0') return -1;
    const char *p = rparen + 2;
    if (out_state) *out_state = *p;

    /* Field 3 is `state` at `p`; field 22 (`starttime`) is 19 space-separated tokens later. */
    for (int field = 3; field < 22; field++) {
        while (*p != '\0' && *p != ' ') p++;
        while (*p == ' ') p++;
        if (*p == '\0') return -1;
    }
    char *end = NULL;
    unsigned long long st = strtoull(p, &end, 10);
    if (end == p) return -1;
    if (out_starttime) *out_starttime = st;
    return 0;
}

static int pw_linux_pid_dead(pid_t pid, int direct_parent, unsigned long long starttime0) {
    if (direct_parent && getppid() != pid) return 1;
    if (kill(pid, 0) != 0 && errno == ESRCH) return 1;
    char st = '\0';
    unsigned long long cur_start = 0;
    if (pw_linux_read_proc_stat(pid, &st, &cur_start) != 0) return 1;
    if (st == 'Z' || st == 'X' || st == 'x') return 1;
    if (starttime0 != 0 && cur_start != 0 && cur_start != starttime0) return 1;
    return 0;
}
#else
static int pw_posix_pid_dead(pid_t pid, int direct_parent) {
    if (direct_parent && getppid() != pid) return 1;
    return (kill(pid, 0) != 0 && errno == ESRCH) ? 1 : 0;
}
#endif

static void pw_fire_exit(PsionicParentWatch *pw, PsionicParentWatchImpl *impl) {
    int expected = 0;
    if (!atomic_compare_exchange_strong_explicit(
            &impl->triggered, &expected, 1, memory_order_acq_rel, memory_order_acquire)) {
        return;
    }
    pw->triggered = 1;
    fprintf(stderr,
            "[psionic-parent-watch] parent process %lld exited; initiating clean shutdown\n",
            (long long)impl->parent_pid);
    fflush(stderr);
    if (impl->on_exit) {
        impl->on_exit(impl->parent_pid, impl->user_ctx);
    }
    pthread_mutex_lock(&impl->mu);
    int lfd = impl->listen_fd;
    int port = impl->bound_port;
    int has_ltid = impl->has_listener_thread;
    pthread_t ltid = impl->listener_thread;
    char host[64];
    memcpy(host, impl->wake_host, sizeof(host));
    pthread_mutex_unlock(&impl->mu);
    if (lfd >= 0 || port > 0 || has_ltid) {
        pw_poke_listener(lfd, host, port, has_ltid, ltid);
    }
}

static void *pw_posix_thread(void *arg) {
    PsionicParentWatch *pw = (PsionicParentWatch *)arg;
    PsionicParentWatchImpl *impl = (PsionicParentWatchImpl *)pw->impl;
    const pid_t pid = (pid_t)impl->parent_pid;

#if defined(__APPLE__)
    if (impl->use_kqueue && impl->kq_fd >= 0) {
        while (!atomic_load_explicit(&impl->stop_requested, memory_order_acquire)) {
            struct kevent ev;
            memset(&ev, 0, sizeof(ev));
            int n = kevent(impl->kq_fd, NULL, 0, &ev, 1, NULL);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) continue;
            if (atomic_load_explicit(&impl->stop_requested, memory_order_acquire) ||
                ev.filter == EVFILT_USER) {
                break;
            }
            if (ev.filter == EVFILT_PROC) {
                pw_fire_exit(pw, impl);
                break;
            }
        }
        return NULL;
    }
    while (!atomic_load_explicit(&impl->stop_requested, memory_order_acquire)) {
        if (pw_apple_pid_dead(pid)) {
            pw_fire_exit(pw, impl);
            break;
        }
        struct pollfd pfd;
        pfd.fd = impl->stop_pipe[0];
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, 25);
        if (pr > 0) break;
    }
    return NULL;

#elif defined(__linux__)
    if (impl->pidfd >= 0) {
        while (!atomic_load_explicit(&impl->stop_requested, memory_order_acquire)) {
            struct pollfd pfds[2];
            pfds[0].fd = impl->pidfd;
            pfds[0].events = POLLIN;
            pfds[0].revents = 0;
            pfds[1].fd = impl->stop_pipe[0];
            pfds[1].events = POLLIN;
            pfds[1].revents = 0;
            int pr = poll(pfds, 2, -1);
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (atomic_load_explicit(&impl->stop_requested, memory_order_acquire) ||
                (pfds[1].revents & POLLIN)) {
                break;
            }
            if (pfds[0].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) {
                pw_fire_exit(pw, impl);
                break;
            }
        }
        return NULL;
    }
    while (!atomic_load_explicit(&impl->stop_requested, memory_order_acquire)) {
        if (pw_linux_pid_dead(pid, impl->direct_parent, impl->proc_starttime0)) {
            pw_fire_exit(pw, impl);
            break;
        }
        struct pollfd pfd;
        pfd.fd = impl->stop_pipe[0];
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, 25);
        if (pr > 0) break;
    }
    return NULL;

#else
    while (!atomic_load_explicit(&impl->stop_requested, memory_order_acquire)) {
        if (pw_posix_pid_dead(pid, impl->direct_parent)) {
            pw_fire_exit(pw, impl);
            break;
        }
        struct pollfd pfd;
        pfd.fd = impl->stop_pipe[0];
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, 25);
        if (pr > 0) break;
    }
    return NULL;
#endif
}

static void pw_cleanup_impl(PsionicParentWatchImpl *impl) {
#if defined(__APPLE__)
    if (impl->kq_fd >= 0) {
        close(impl->kq_fd);
        impl->kq_fd = -1;
    }
#elif defined(__linux__)
    if (impl->pidfd >= 0) {
        close(impl->pidfd);
        impl->pidfd = -1;
    }
#endif
    for (int i = 0; i < 2; i++) {
        if (impl->stop_pipe[i] >= 0) {
            close(impl->stop_pipe[i]);
            impl->stop_pipe[i] = -1;
        }
    }
    pthread_mutex_destroy(&impl->mu);
    free(impl);
}

int psionic_parent_watch_start(PsionicParentWatch *pw,
                               int64_t parent_pid,
                               PsionicParentExitFn on_exit,
                               void *user_ctx) {
    if (!pw) return -1;
    memset(pw, 0, sizeof(*pw));
    pw->parent_pid = parent_pid;
    pw->on_exit = on_exit;
    pw->user_ctx = user_ctx;
    if (parent_pid <= 0) return 0;
    if (parent_pid > (int64_t)INT_MAX || (pid_t)parent_pid == getpid()) return -1;

    PsionicParentWatchImpl *impl = (PsionicParentWatchImpl *)calloc(1, sizeof(*impl));
    if (!impl) return -1;
    pthread_mutex_init(&impl->mu, NULL);
    atomic_init(&impl->triggered, 0);
    atomic_init(&impl->stop_requested, 0);
    impl->parent_pid = parent_pid;
    impl->on_exit = on_exit;
    impl->user_ctx = user_ctx;
    impl->listen_fd = -1;
    impl->bound_port = 0;
    memcpy(impl->wake_host, "127.0.0.1", 10);
    impl->stop_pipe[0] = -1;
    impl->stop_pipe[1] = -1;
#if defined(__APPLE__)
    impl->kq_fd = -1;
    impl->use_kqueue = 0;
#elif defined(__linux__)
    impl->pidfd = -1;
    impl->proc_starttime0 = 0;
    impl->direct_parent = (getppid() == (pid_t)parent_pid) ? 1 : 0;
#else
    impl->direct_parent = (getppid() == (pid_t)parent_pid) ? 1 : 0;
#endif
    pw->impl = impl;
    pw->started = 1;

    const pid_t pid = (pid_t)parent_pid;

#if defined(__APPLE__)
    if (pw_apple_pid_dead(pid)) {
        pw_fire_exit(pw, impl);
        return 0;
    }
    int kq = kqueue();
    if (kq >= 0) {
        pw_set_cloexec(kq);
        struct kevent uev;
        EV_SET(&uev, 1, EVFILT_USER, EV_ADD | EV_ENABLE | EV_CLEAR, 0, 0, NULL);
        if (kevent(kq, &uev, 1, NULL, 0, NULL) == 0) {
            struct kevent pev;
            EV_SET(&pev, (uintptr_t)pid, EVFILT_PROC, EV_ADD | EV_ENABLE | EV_ONESHOT, NOTE_EXIT, 0, NULL);
            if (kevent(kq, &pev, 1, NULL, 0, NULL) == 0) {
                /* Post-registration check closes the spawn-to-attach race window completely. */
                struct timespec zts = { 0, 0 };
                struct kevent rev;
                memset(&rev, 0, sizeof(rev));
                int nr = kevent(kq, NULL, 0, &rev, 1, &zts);
                if ((nr > 0 && rev.filter == EVFILT_PROC) || pw_apple_pid_dead(pid)) {
                    close(kq);
                    pw_fire_exit(pw, impl);
                    return 0;
                }
                impl->kq_fd = kq;
                impl->use_kqueue = 1;
            } else if (errno == ESRCH) {
                close(kq);
                pw_fire_exit(pw, impl);
                return 0;
            } else {
                close(kq);
            }
        } else {
            close(kq);
        }
    }
    if (!impl->use_kqueue) {
        if (pw_init_stop_pipe(impl->stop_pipe) != 0) {
            pw_cleanup_impl(impl);
            pw->impl = NULL;
            pw->started = 0;
            return -1;
        }
        if (pw_apple_pid_dead(pid)) {
            pw_fire_exit(pw, impl);
            return 0;
        }
    }

#elif defined(__linux__)
    char st0 = '\0';
    if (pw_linux_read_proc_stat(pid, &st0, &impl->proc_starttime0) != 0 ||
        st0 == 'Z' || st0 == 'X' || st0 == 'x') {
        pw_fire_exit(pw, impl);
        return 0;
    }
    if (pw_init_stop_pipe(impl->stop_pipe) != 0) {
        pw_cleanup_impl(impl);
        pw->impl = NULL;
        pw->started = 0;
        return -1;
    }
#ifdef SYS_pidfd_open
    int pfd = (int)syscall(SYS_pidfd_open, pid, 0);
    if (pfd >= 0) {
        pw_set_cloexec(pfd);
        struct pollfd check_pfd;
        check_pfd.fd = pfd;
        check_pfd.events = POLLIN;
        check_pfd.revents = 0;
        if (poll(&check_pfd, 1, 0) > 0 ||
            pw_linux_pid_dead(pid, impl->direct_parent, impl->proc_starttime0)) {
            close(pfd);
            pw_fire_exit(pw, impl);
            return 0;
        }
        impl->pidfd = pfd;
    } else if (errno == ESRCH) {
        pw_fire_exit(pw, impl);
        return 0;
    }
#endif
    if (impl->pidfd < 0 && pw_linux_pid_dead(pid, impl->direct_parent, impl->proc_starttime0)) {
        pw_fire_exit(pw, impl);
        return 0;
    }

#else
    if (pw_posix_pid_dead(pid, impl->direct_parent)) {
        pw_fire_exit(pw, impl);
        return 0;
    }
    if (pw_init_stop_pipe(impl->stop_pipe) != 0) {
        pw_cleanup_impl(impl);
        pw->impl = NULL;
        pw->started = 0;
        return -1;
    }
#endif

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 512 * 1024);
    int rc = pthread_create(&impl->thread, &attr, pw_posix_thread, pw);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        pw_cleanup_impl(impl);
        pw->impl = NULL;
        pw->started = 0;
        return -1;
    }
    impl->thread_running = 1;
    return 0;
}

void psionic_parent_watch_set_listener(PsionicParentWatch *pw,
                                       int listen_fd,
                                       const char *bind_host,
                                       int bound_port) {
    if (!pw || !pw->impl) return;
    PsionicParentWatchImpl *impl = (PsionicParentWatchImpl *)pw->impl;
    int eff_port = bound_port > 0 ? bound_port : pw_query_bound_port(listen_fd);
    char host[64];
    pw_normalize_wake_host(bind_host, host);

    pthread_mutex_lock(&impl->mu);
    impl->listen_fd = listen_fd;
    impl->bound_port = eff_port;
    impl->listener_thread = pthread_self();
    impl->has_listener_thread = 1;
    memcpy(impl->wake_host, host, sizeof(host));
    int already = atomic_load_explicit(&impl->triggered, memory_order_acquire);
    pthread_mutex_unlock(&impl->mu);

    if (already) {
        pw_poke_listener(listen_fd, host, eff_port, 1, pthread_self());
    }
}

int psionic_parent_watch_triggered(const PsionicParentWatch *pw) {
    if (!pw) return 0;
    if (!pw->impl) return pw->triggered ? 1 : 0;
    const PsionicParentWatchImpl *impl = (const PsionicParentWatchImpl *)pw->impl;
    return atomic_load_explicit(&impl->triggered, memory_order_acquire) ? 1 : 0;
}

void psionic_parent_watch_stop(PsionicParentWatch *pw) {
    if (!pw || !pw->impl) return;
    PsionicParentWatchImpl *impl = (PsionicParentWatchImpl *)pw->impl;

    pthread_mutex_lock(&impl->mu);
    impl->listen_fd = -1;
    impl->bound_port = 0;
    impl->has_listener_thread = 0;
    pthread_mutex_unlock(&impl->mu);

    atomic_store_explicit(&impl->stop_requested, 1, memory_order_release);
    if (impl->thread_running) {
#if defined(__APPLE__)
        if (impl->use_kqueue && impl->kq_fd >= 0) {
            struct kevent uev;
            EV_SET(&uev, 1, EVFILT_USER, 0, NOTE_TRIGGER, 0, NULL);
            (void)kevent(impl->kq_fd, &uev, 1, NULL, 0, NULL);
        }
#endif
        if (impl->stop_pipe[1] >= 0) {
            const char c = 'x';
            ssize_t wr = write(impl->stop_pipe[1], &c, 1);
            (void)wr;
        }
        (void)pthread_join(impl->thread, NULL);
        impl->thread_running = 0;
    }
    pw_cleanup_impl(impl);
    pw->impl = NULL;
    pw->started = 0;
}

#endif /* _WIN32 */
