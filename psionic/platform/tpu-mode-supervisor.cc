/* Firm reason: 5 (thin POSIX flock / fork / exec / waitpid / TCP socket platform
   wrapper for oa-tpu-mode-supervisor; delegates all dual-mode TPU scheduling and
   hysteresis decisions to Coax #authority tpu_supervisor_step in mode-supervisor-policy.coax). */
#define _DEFAULT_SOURCE
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include "qwen4-serve-tpu-coax.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <inttypes.h>
#include <string>
#include <thread>

static volatile sig_atomic_t g_sup_stop = 0;
static volatile sig_atomic_t g_sup_usr1 = 0;

struct SupPromSnap {
    std::atomic<int> mode_code{2}; /* 0=SERVE_PRIMARY, 1=SERVE_SPILLOVER, 2=TRAIN_PRIMARY, 3=TRAIN_BACKFILL */
    std::atomic<int64_t> flips_total{0};
    std::atomic<int64_t> dwell_ms{0};
    std::atomic<int64_t> last_flip_ms{0};
    std::atomic<int> local_active_slots{0};
    std::atomic<int> local_queued_reqs{0};
    std::atomic<int64_t> local_hbm_bytes{0};
    std::atomic<int> us_active_slots{0};
    std::atomic<int> us_queued_reqs{0};
};

static bool sup_metrics_authorized(int fd, const std::string &hdrs, const std::string &token) {
    if (!token.empty()) {
        size_t pos = 0;
        while (pos < hdrs.size()) {
            size_t eol = hdrs.find("\r\n", pos);
            if (eol == std::string::npos) eol = hdrs.size();
            if (eol > pos + 14 && strncasecmp(hdrs.c_str() + pos, "Authorization:", 14) == 0) {
                size_t v0 = pos + 14;
                while (v0 < eol && (hdrs[v0] == ' ' || hdrs[v0] == '\t')) v0++;
                if (eol - v0 >= 7 && strncasecmp(hdrs.c_str() + v0, "Bearer ", 7) == 0) {
                    v0 += 7;
                    while (v0 < eol && (hdrs[v0] == ' ' || hdrs[v0] == '\t')) v0++;
                    std::string got = hdrs.substr(v0, eol - v0);
                    unsigned char diff = (got.size() == token.size()) ? 0u : 1u;
                    size_t n = got.size() < token.size() ? got.size() : token.size();
                    for (size_t i = 0; i < n; i++) diff |= (unsigned char)got[i] ^ (unsigned char)token[i];
                    if (diff == 0u && !token.empty()) return true;
                }
            }
            if (eol == hdrs.size()) break;
            pos = eol + 2;
        }
        return false;
    }
    struct sockaddr_storage ss{};
    socklen_t slen = sizeof(ss);
    if (getpeername(fd, (struct sockaddr *)&ss, &slen) != 0) return false;
    if (ss.ss_family == AF_INET) {
        const struct sockaddr_in *sin = (const struct sockaddr_in *)&ss;
        return ((ntohl(sin->sin_addr.s_addr) >> 24) & 0xFFu) == 127u;
    }
    return false;
}

static void sup_metrics_server_loop(int lfd, const SupPromSnap *snap, std::string token) {
    while (!g_sup_stop) {
        struct pollfd pfd{};
        pfd.fd = lfd;
        pfd.events = POLLIN;
        if (poll(&pfd, 1, 250) <= 0 || !(pfd.revents & POLLIN)) continue;
        int cfd = accept(lfd, nullptr, nullptr);
        if (cfd < 0) continue;
        struct timeval tv{}; tv.tv_sec = 2; tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        char buf[2048];
        ssize_t nr = recv(cfd, buf, sizeof(buf) - 1, 0);
        if (nr > 0) {
            buf[nr] = '\0';
            std::string req(buf, (size_t)nr);
            bool is_metrics = (req.compare(0, 12, "GET /metrics") == 0);
            if (!is_metrics) {
                const char *nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                (void)send(cfd, nf, strlen(nf), 0);
            } else if (!sup_metrics_authorized(cfd, req, token)) {
                const char *fb = "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: 23\r\nConnection: close\r\n\r\n{\"error\":\"forbidden\"}\n";
                (void)send(cfd, fb, strlen(fb), 0);
            } else {
                int mc = snap->mode_code.load(std::memory_order_relaxed);
                char body[2048];
                int bl = snprintf(body, sizeof(body),
                    "# HELP psionic_tpu_supervisor_mode Active dual-mode Cloud TPU supervisor state.\n"
                    "# TYPE psionic_tpu_supervisor_mode gauge\n"
                    "psionic_tpu_supervisor_mode{state=\"SERVE_PRIMARY\"} %d\n"
                    "psionic_tpu_supervisor_mode{state=\"SERVE_SPILLOVER\"} %d\n"
                    "psionic_tpu_supervisor_mode{state=\"TRAIN_PRIMARY\"} %d\n"
                    "psionic_tpu_supervisor_mode{state=\"TRAIN_BACKFILL\"} %d\n"
                    "# HELP psionic_tpu_mode_flips_total Total dual-mode Cloud TPU supervisor state transitions.\n"
                    "# TYPE psionic_tpu_mode_flips_total counter\n"
                    "psionic_tpu_mode_flips_total %" PRId64 "\n"
                    "# HELP psionic_tpu_supervisor_dwell_seconds Seconds elapsed in current supervisor state.\n"
                    "# TYPE psionic_tpu_supervisor_dwell_seconds gauge\n"
                    "psionic_tpu_supervisor_dwell_seconds %.3f\n"
                    "# HELP psionic_tpu_supervisor_last_flip_seconds Duration of most recent TRAIN<->SERVE mode flip.\n"
                    "# TYPE psionic_tpu_supervisor_last_flip_seconds gauge\n"
                    "psionic_tpu_supervisor_last_flip_seconds %.3f\n"
                    "# HELP psionic_active_slots Currently active inference batch slots on local TPU.\n"
                    "# TYPE psionic_active_slots gauge\n"
                    "psionic_active_slots %d\n"
                    "# HELP psionic_queue_depth Queued requests on local TPU.\n"
                    "# TYPE psionic_queue_depth gauge\n"
                    "psionic_queue_depth %d\n"
                    "# HELP psionic_accelerator_mem_used_bytes Local TPU HBM bytes in use.\n"
                    "# TYPE psionic_accelerator_mem_used_bytes gauge\n"
                    "psionic_accelerator_mem_used_bytes %" PRId64 "\n",
                    mc == 0 ? 1 : 0, mc == 1 ? 1 : 0, mc == 2 ? 1 : 0, mc == 3 ? 1 : 0,
                    snap->flips_total.load(std::memory_order_relaxed),
                    (double)snap->dwell_ms.load(std::memory_order_relaxed) * 1e-3,
                    (double)snap->last_flip_ms.load(std::memory_order_relaxed) * 1e-3,
                    snap->local_active_slots.load(std::memory_order_relaxed),
                    snap->local_queued_reqs.load(std::memory_order_relaxed),
                    snap->local_hbm_bytes.load(std::memory_order_relaxed));
                if (bl > 0) {
                    char hdr[384];
                    int hl = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
                        "Cache-Control: no-store\r\n"
                        "Content-Length: %d\r\n"
                        "Connection: close\r\n\r\n", bl);
                    if (hl > 0) (void)send(cfd, hdr, (size_t)hl, 0);
                    (void)send(cfd, body, (size_t)bl, 0);
                }
            }
        }
        ::close(cfd);
    }
    ::close(lfd);
}

static void sup_on_sig(int sig) {
    if (sig == SIGUSR1) g_sup_usr1 = 1;
    else if (sig == SIGUSR2) g_sup_usr1 = 0;
    else g_sup_stop = sig;
}

static double mono_sec() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void sleep_ms(int ms) {
    if (ms <= 0) return;
    struct timespec ts{};
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&ts, nullptr);
}

struct HealthMetrics {
    bool ok = false;
    int active_slots = 0;
    int queued_reqs = 0;
    int ttft_ms_x100 = 0;
    double hbm_used_gib = 0.0;
};

static bool extract_json_num(const std::string &s, const char *key, double &out) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    p = s.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    char *ep = nullptr;
    double v = strtod(s.c_str() + p + 1, &ep);
    if (ep == s.c_str() + p + 1) return false;
    out = v;
    return true;
}

/* Bounded non-blocking TCP HTTP GET probe (2.0s hard socket timeout) */
static HealthMetrics probe_http_health(const std::string &url, int timeout_ms) {
    HealthMetrics hm{};
    if (url.empty()) return hm;
    std::string rest = url;
    if (rest.compare(0, 7, "http://") == 0) rest = rest.substr(7);
    size_t sl = rest.find('/');
    std::string hostport = (sl == std::string::npos) ? rest : rest.substr(0, sl);
    std::string path = (sl == std::string::npos) ? "/health" : rest.substr(sl);
    std::string host = hostport;
    std::string port = "8080";
    size_t cl = hostport.find(':');
    if (cl != std::string::npos) {
        host = hostport.substr(0, cl);
        port = hostport.substr(cl + 1);
    }

    struct addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) return hm;

    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) { freeaddrinfo(res); return hm; }
    int fl = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    int cr = connect(fd, res->ai_addr, res->ai_addrlen);
    freeaddrinfo(res);
    if (cr != 0 && errno != EINPROGRESS) { ::close(fd); return hm; }
    if (cr != 0) {
        struct pollfd pfd{}; pfd.fd = fd; pfd.events = POLLOUT;
        if (poll(&pfd, 1, timeout_ms) <= 0) { ::close(fd); return hm; }
        int serr = 0; socklen_t slen = sizeof(serr);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &serr, &slen) != 0 || serr != 0) { ::close(fd); return hm; }
    }
    fcntl(fd, F_SETFL, fl);
    struct timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + hostport + "\r\nConnection: close\r\n\r\n";
    if (send(fd, req.data(), req.size(), 0) <= 0) { ::close(fd); return hm; }

    std::string resp;
    char buf[2048];
    while (resp.size() < 32768) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, (size_t)n);
    }
    ::close(fd);

    if (resp.find("200 OK") == std::string::npos || resp.find("\"status\":\"ok\"") == std::string::npos) return hm;
    hm.ok = true;
    double v = 0.0;
    if (extract_json_num(resp, "active_slots", v)) hm.active_slots = (int)llround(v);
    if (extract_json_num(resp, "queued_requests", v)) hm.queued_reqs = (int)llround(v);
    if (extract_json_num(resp, "ttft_p95_ms", v)) hm.ttft_ms_x100 = (int)llround(v * 100.0);
    if (extract_json_num(resp, "hbm_used_gib", v)) hm.hbm_used_gib = v;
    return hm;
}

static pid_t spawn_shell_cmd(const std::string &cmd, const std::string &log_path) {
    /* Supervisor holds exclusive /run/psionic-tpu.lock; clear stale /tmp/libtpu_lockfile before child PJRT open. */
    (void)::unlink("/tmp/libtpu_lockfile");
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        setpgid(0, 0);
        if (!log_path.empty()) {
            int lfd = ::open(log_path.c_str(), O_CREAT | O_WRONLY | O_APPEND, 0644);
            if (lfd >= 0) {
                dup2(lfd, STDOUT_FILENO);
                dup2(lfd, STDERR_FILENO);
                if (lfd > 2) ::close(lfd);
            }
        }
        execl("/bin/sh", "sh", "-c", ("exec " + cmd).c_str(), (char *)nullptr);
        _exit(127);
    }
    return pid;
}

static int stop_child_graceful(pid_t &pid, double timeout_sec, double &elapsed_out) {
    elapsed_out = 0.0;
    if (pid <= 0) return 0;
    double t0 = mono_sec();
    kill(-pid, SIGTERM);
    kill(pid, SIGTERM);
    int status = 0;
    while (mono_sec() - t0 < timeout_sec) {
        pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) {
            elapsed_out = mono_sec() - t0;
            pid = -1;
            (void)::unlink("/tmp/libtpu_lockfile");
            return WIFEXITED(status) ? WEXITSTATUS(status) : (128 + WTERMSIG(status));
        }
        sleep_ms(100);
    }
    fprintf(stderr, "[supervisor] Child pid=%d exceeded %.1fs SIGTERM grace -> sending SIGKILL\n", (int)pid, timeout_sec);
    kill(-pid, SIGKILL);
    kill(pid, SIGKILL);
    (void)waitpid(pid, &status, 0);
    (void)::unlink("/tmp/libtpu_lockfile");
    elapsed_out = mono_sec() - t0;
    pid = -1;
    return 137;
}

static const char *mode_name(uint8_t m) {
    if (m == (uint8_t)COAX_TpuFleetMode_train_primary) return "TRAIN_PRIMARY";
    if (m == (uint8_t)COAX_TpuFleetMode_serve_spillover) return "SERVE_SPILLOVER";
    return "SERVE_STANDING";
}

int main(int argc, char **argv) {
    struct sigaction sa{};
    sa.sa_handler = sup_on_sig;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGUSR1, &sa, nullptr);
    sigaction(SIGUSR2, &sa, nullptr);

    coax_t_TpuSupervisorPolicyCfg pcfg = tpu_supervisor_default_cfg();
    std::string lock_file = "/run/psionic-tpu.lock";
    std::string status_json = "/tmp/oa-tpu-supervisor-status.json";
    std::string force_file = "/tmp/oa-tpu-force-spillover";
    std::string us_health_url = "http://10.206.0.31:8080/health";
    std::string local_health_url = "http://127.0.0.1:8080/health";
    std::string train_cmd;
    std::string serve_cmd;
    std::string train_log = "/tmp/oa-sup-train.log";
    std::string serve_log = "/tmp/oa-sup-serve.log";
    int poll_ms = 5000;
    double flush_timeout_sec = 15.0;
    double serve_boot_timeout_sec = 45.0;
    bool exit_when_standing = false;
    int metrics_port = 0;
    std::string metrics_host = "127.0.0.1";
    std::string metrics_token;
    if (const char *et = getenv("PSIONIC_METRICS_TOKEN")) {
        if (*et) metrics_token = et;
    }

    for (int i = 1; i < argc; i++) {
        auto need = [&](const char *f) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", f); exit(1); }
            return argv[++i];
        };
        if (strcmp(argv[i], "--lock-file") == 0) lock_file = need("--lock-file");
        else if (strcmp(argv[i], "--status-json") == 0) status_json = need("--status-json");
        else if (strcmp(argv[i], "--force-spillover-file") == 0) force_file = need("--force-spillover-file");
        else if (strcmp(argv[i], "--us-health-url") == 0) us_health_url = need("--us-health-url");
        else if (strcmp(argv[i], "--local-health-url") == 0) local_health_url = need("--local-health-url");
        else if (strcmp(argv[i], "--train-cmd") == 0) train_cmd = need("--train-cmd");
        else if (strcmp(argv[i], "--serve-cmd") == 0) serve_cmd = need("--serve-cmd");
        else if (strcmp(argv[i], "--train-log") == 0) train_log = need("--train-log");
        else if (strcmp(argv[i], "--serve-log") == 0) serve_log = need("--serve-log");
        else if (strcmp(argv[i], "--poll-ms") == 0) poll_ms = atoi(need("--poll-ms"));
        else if (strcmp(argv[i], "--saturate-polls") == 0) pcfg.saturate_polls = atoi(need("--saturate-polls"));
        else if (strcmp(argv[i], "--calm-polls") == 0) pcfg.calm_polls = atoi(need("--calm-polls"));
        else if (strcmp(argv[i], "--min-serve-sec") == 0) pcfg.min_serve_sec = atoi(need("--min-serve-sec"));
        else if (strcmp(argv[i], "--spill-active-slots") == 0) pcfg.spill_active_slots = atoi(need("--spill-active-slots"));
        else if (strcmp(argv[i], "--spill-queued") == 0) pcfg.spill_queued_reqs = atoi(need("--spill-queued"));
        else if (strcmp(argv[i], "--spill-ttft-ms") == 0) pcfg.spill_ttft_ms_x100 = (int)llround(atof(need("--spill-ttft-ms")) * 100.0);
        else if (strcmp(argv[i], "--calm-active-slots") == 0) pcfg.calm_active_slots = atoi(need("--calm-active-slots"));
        else if (strcmp(argv[i], "--no-serve-after-train") == 0) pcfg.serve_after_train = false;
        else if (strcmp(argv[i], "--exit-when-standing") == 0) exit_when_standing = true;
        else if (strcmp(argv[i], "--flush-timeout-sec") == 0) flush_timeout_sec = atof(need("--flush-timeout-sec"));
        else if (strcmp(argv[i], "--metrics-port") == 0) metrics_port = atoi(need("--metrics-port"));
        else if (strcmp(argv[i], "--metrics-host") == 0) metrics_host = need("--metrics-host");
        else if (strcmp(argv[i], "--metrics-token") == 0) metrics_token = need("--metrics-token");
        else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 1;
        }
    }

    if (train_cmd.empty() || serve_cmd.empty() || !tpu_supervisor_cfg_valid(pcfg)) {
        fprintf(stderr, "usage: oa-tpu-mode-supervisor --train-cmd CMD --serve-cmd CMD [options]\n");
        return 1;
    }

    int lock_fd = ::open(lock_file.c_str(), O_CREAT | O_RDWR, 0644);
    if (lock_fd < 0 && lock_file == "/run/psionic-tpu.lock") {
        lock_file = "/tmp/psionic-tpu.lock";
        lock_fd = ::open(lock_file.c_str(), O_CREAT | O_RDWR, 0644);
    }
    if (lock_fd < 0 || flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        fprintf(stderr, "[supervisor] REFUSED: cannot acquire exclusive TPU lock %s (%s)\n",
                lock_file.c_str(), strerror(errno));
        return 2;
    }

    uint8_t mode = (uint8_t)COAX_TpuFleetMode_train_primary;
    int sat_streak = 0, calm_streak = 0, transitions = 0;
    double mode_enter_sec = mono_sec();
    double last_flush_sec = 0.0, last_serve_boot_sec = 0.0, last_total_flip_sec = 0.0;
    int last_train_rc = -1;

    SupPromSnap prom_snap{};
    std::thread metrics_thr;
    if (metrics_port > 0) {
        int mfd = socket(AF_INET, SOCK_STREAM, 0);
        if (mfd >= 0) {
            int one = 1;
            setsockopt(mfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            struct sockaddr_in msin{};
            msin.sin_family = AF_INET;
            msin.sin_port = htons((uint16_t)metrics_port);
            if (inet_pton(AF_INET, metrics_host.c_str(), &msin.sin_addr) != 1) msin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            if (bind(mfd, (struct sockaddr *)&msin, sizeof(msin)) == 0 && listen(mfd, 32) == 0) {
                fprintf(stderr, "[supervisor] Prometheus /metrics listening on http://%s:%d/metrics\n",
                        metrics_host.c_str(), metrics_port);
                metrics_thr = std::thread(sup_metrics_server_loop, mfd, &prom_snap, metrics_token);
            } else {
                fprintf(stderr, "[supervisor] WARN: failed binding --metrics-port %d (%s)\n", metrics_port, strerror(errno));
                ::close(mfd);
            }
        }
    }

    pid_t child_pid = spawn_shell_cmd(train_cmd, train_log);
    if (child_pid <= 0) { fprintf(stderr, "[supervisor] failed spawning train_cmd\n"); return 1; }
    fprintf(stderr, "[supervisor] Started in TRAIN_PRIMARY (pid=%d, lock=%s)\n", (int)child_pid, lock_file.c_str());

    auto write_status = [&](const HealthMetrics &us, const HealthMetrics &loc) {
        int mcode = (mode == (uint8_t)COAX_TpuFleetMode_train_primary) ? 2 :
                    ((mode == (uint8_t)COAX_TpuFleetMode_serve_spillover) ? 1 : 0);
        prom_snap.mode_code.store(mcode, std::memory_order_relaxed);
        prom_snap.flips_total.store((int64_t)transitions, std::memory_order_relaxed);
        prom_snap.dwell_ms.store((int64_t)llround((mono_sec() - mode_enter_sec) * 1000.0), std::memory_order_relaxed);
        prom_snap.last_flip_ms.store((int64_t)llround(last_total_flip_sec * 1000.0), std::memory_order_relaxed);
        prom_snap.local_active_slots.store(loc.active_slots, std::memory_order_relaxed);
        prom_snap.local_queued_reqs.store(loc.queued_reqs, std::memory_order_relaxed);
        prom_snap.local_hbm_bytes.store((int64_t)llround(loc.hbm_used_gib * 1073741824.0), std::memory_order_relaxed);
        prom_snap.us_active_slots.store(us.active_slots, std::memory_order_relaxed);
        prom_snap.us_queued_reqs.store(us.queued_reqs, std::memory_order_relaxed);
        std::string tmp = status_json + ".tmp";
        FILE *f = fopen(tmp.c_str(), "wb");
        if (!f) return;
        fprintf(f,
            "{\"mode\":\"%s\",\"child_pid\":%d,\"transitions\":%d,"
            "\"dwell_sec\":%.1f,\"sat_streak\":%d,\"calm_streak\":%d,"
            "\"last_flush_sec\":%.3f,\"last_serve_boot_sec\":%.3f,\"last_total_flip_sec\":%.3f,"
            "\"last_train_exit_code\":%d,"
            "\"us\":{\"ok\":%s,\"active_slots\":%d,\"queued_requests\":%d,\"ttft_p95_ms\":%.2f},"
            "\"local\":{\"ok\":%s,\"active_slots\":%d,\"queued_requests\":%d,\"hbm_used_gib\":%.3f}}\n",
            mode_name(mode), (int)child_pid, transitions,
            mono_sec() - mode_enter_sec, sat_streak, calm_streak,
            last_flush_sec, last_serve_boot_sec, last_total_flip_sec,
            last_train_rc,
            us.ok ? "true" : "false", us.active_slots, us.queued_reqs, (double)us.ttft_ms_x100 / 100.0,
            loc.ok ? "true" : "false", loc.active_slots, loc.queued_reqs, loc.hbm_used_gib);
        fclose(f);
        (void)rename(tmp.c_str(), status_json.c_str());
    };

    auto boot_serve_and_wait_ready = [&](double &boot_sec_out) -> bool {
        double t0 = mono_sec();
        child_pid = spawn_shell_cmd(serve_cmd, serve_log);
        if (child_pid <= 0) return false;
        while (mono_sec() - t0 < serve_boot_timeout_sec && !g_sup_stop) {
            int st = 0;
            if (waitpid(child_pid, &st, WNOHANG) == child_pid) {
                child_pid = -1;
                return false;
            }
            HealthMetrics loc = probe_http_health(local_health_url, 1000);
            if (loc.ok) {
                boot_sec_out = mono_sec() - t0;
                return true;
            }
            sleep_ms(250);
        }
        return false;
    };

    while (!g_sup_stop) {
        bool train_done_clean = false;
        if (child_pid > 0) {
            int st = 0;
            pid_t r = waitpid(child_pid, &st, WNOHANG);
            if (r == child_pid) {
                int rc = WIFEXITED(st) ? WEXITSTATUS(st) : (128 + WTERMSIG(st));
                child_pid = -1;
                if (mode == (uint8_t)COAX_TpuFleetMode_train_primary) {
                    last_train_rc = rc;
                    fprintf(stderr, "[supervisor] Training child exited with code %d\n", rc);
                    if (rc == 0) {
                        train_done_clean = true;
                        if (!pcfg.serve_after_train) {
                            HealthMetrics du{}, dl{};
                            write_status(du, dl);
                            break;
                        }
                    } else {
                        fprintf(stderr, "[supervisor] Training failed unexpectedly (rc=%d) -> promoting to SERVE_STANDING safety fallback\n", rc);
                        train_done_clean = true;
                    }
                } else {
                    fprintf(stderr, "[supervisor] Serve child exited unexpectedly (rc=%d) -> restarting serve\n", rc);
                    double bsec = 0.0;
                    (void)boot_serve_and_wait_ready(bsec);
                }
            }
        }

        HealthMetrics us = probe_http_health(us_health_url, 2000);
        HealthMetrics loc{};
        if (mode != (uint8_t)COAX_TpuFleetMode_train_primary) {
            loc = probe_http_health(local_health_url, 1500);
        }
        bool forced = (g_sup_usr1 != 0) || (!force_file.empty() && access(force_file.c_str(), F_OK) == 0);

        coax_t_TpuSupervisorStepInput inp{};
        inp.mode = mode;
        inp.us_probe_ok = us.ok;
        inp.us_active_slots = us.active_slots;
        inp.us_queued_reqs = us.queued_reqs;
        inp.us_ttft_ms_x100 = us.ttft_ms_x100;
        inp.local_active_slots = loc.active_slots;
        inp.local_queued_reqs = loc.queued_reqs;
        inp.force_spillover = forced;
        inp.train_finished_clean = train_done_clean;
        inp.mode_dwell_sec = (int)(mono_sec() - mode_enter_sec);
        inp.consecutive_saturated = sat_streak;
        inp.consecutive_calm = calm_streak;

        coax_t_TpuSupervisorDecision dec = tpu_supervisor_step(pcfg, inp);
        sat_streak = (int)dec.next_saturated_streak;
        calm_streak = (int)dec.next_calm_streak;

        if (dec.action == (uint8_t)COAX_TpuFleetAction_flip_to_serve) {
            double t_flip0 = mono_sec();
            fprintf(stderr, "[supervisor] FLIP TRAIN_PRIMARY -> SERVE_SPILLOVER (us_active=%d queued=%d ttft=%.1fms forced=%d)\n",
                    us.active_slots, us.queued_reqs, (double)us.ttft_ms_x100 / 100.0, (int)forced);
            last_train_rc = stop_child_graceful(child_pid, flush_timeout_sec, last_flush_sec);
            double bsec = 0.0;
            if (!boot_serve_and_wait_ready(bsec)) {
                fprintf(stderr, "[supervisor] ERROR: serve failed to boot within %.1fs!\n", serve_boot_timeout_sec);
                return 1;
            }
            last_serve_boot_sec = bsec;
            last_total_flip_sec = mono_sec() - t_flip0;
            mode = (uint8_t)COAX_TpuFleetMode_serve_spillover;
            mode_enter_sec = mono_sec();
            transitions++;
            loc = probe_http_health(local_health_url, 1500);
            fprintf(stderr, "[supervisor] SERVE_SPILLOVER LIVE in %.2fs (flush=%.2fs, train_rc=%d, boot=%.2fs, pid=%d)\n",
                    last_total_flip_sec, last_flush_sec, last_train_rc, last_serve_boot_sec, (int)child_pid);
        } else if (dec.action == (uint8_t)COAX_TpuFleetAction_flip_to_train) {
            fprintf(stderr, "[supervisor] FLIP SERVE_SPILLOVER -> TRAIN_PRIMARY after %.1fs calm cooldown\n",
                    mono_sec() - mode_enter_sec);
            double stop_s = 0.0;
            (void)stop_child_graceful(child_pid, 10.0, stop_s);
            child_pid = spawn_shell_cmd(train_cmd, train_log);
            mode = (uint8_t)COAX_TpuFleetMode_train_primary;
            mode_enter_sec = mono_sec();
            transitions++;
            fprintf(stderr, "[supervisor] Resumed TRAIN_PRIMARY (pid=%d,serve_stop=%.2fs)\n", (int)child_pid, stop_s);
        } else if (dec.action == (uint8_t)COAX_TpuFleetAction_promote_standing_serve) {
            fprintf(stderr, "[supervisor] Training complete -> promoting node to SERVE_STANDING\n");
            double bsec = 0.0;
            if (!boot_serve_and_wait_ready(bsec)) {
                fprintf(stderr, "[supervisor] ERROR: standing serve failed to boot!\n");
                return 1;
            }
            last_serve_boot_sec = bsec;
            mode = (uint8_t)COAX_TpuFleetMode_serve_standing;
            mode_enter_sec = mono_sec();
            transitions++;
            loc = probe_http_health(local_health_url, 1500);
            write_status(us, loc);
            fprintf(stderr, "[supervisor] SERVE_STANDING LIVE in %.2fs (pid=%d)\n", bsec, (int)child_pid);
            if (exit_when_standing) {
                fprintf(stderr, "[supervisor] --exit-when-standing set; detaching standing serve pid=%d and exiting 0\n", (int)child_pid);
                flock(lock_fd, LOCK_UN);
                ::close(lock_fd);
                return 0;
            }
        }

        write_status(us, loc);
        sleep_ms(poll_ms);
    }

    if (child_pid > 0) {
        double stop_s = 0.0;
        (void)stop_child_graceful(child_pid, flush_timeout_sec, stop_s);
    }
    g_sup_stop = 1;
    if (metrics_thr.joinable()) metrics_thr.join();
    flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    return 0;
}
