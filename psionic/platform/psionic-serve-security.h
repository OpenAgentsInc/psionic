/* Firm reason: 5 (shared C11/C++17 host platform glue for #authority http-guard.coax and
   cache-security.coax across qwen4-serve, inkling-serve, deepseek-tpu-serve, and ergo-tpu-serve:
   OS CSPRNG, volatile zeroization, 0700/0600 filesystem permissions, HKDF tenant derivation,
   Host/Origin HTTP admission, and streaming 4096-byte PSQ4ENC2 snapshot encryption). */
#ifndef PSIONIC_SERVE_SECURITY_H
#define PSIONIC_SERVE_SECURITY_H

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <bcrypt.h>
#include <direct.h>
#include <io.h>
#include <psapi.h>
#else
#include <arpa/inet.h>
#include <dirent.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>
#ifdef __APPLE__
#include <dlfcn.h>
#include <mach/mach.h>
/* Prevent <mach/error.h>'s lowercase `err_local` macro from clobbering C identifiers. */
#ifdef err_local
#undef err_local
#endif
#ifdef __cplusplus
extern "C" int _NSGetExecutablePath(char *buf, uint32_t *bufsize);
#else
extern int _NSGetExecutablePath(char *buf, uint32_t *bufsize);
#endif
#elif defined(__linux__)
#include <dlfcn.h>
#endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PSIONIC_SEC_UNUSED __attribute__((unused))
#else
#define PSIONIC_SEC_UNUSED
#endif

#if defined(__cplusplus)
#define PSIONIC_TLS thread_local
#elif defined(_WIN32) && defined(_MSC_VER)
#define PSIONIC_TLS __declspec(thread)
#else
#define PSIONIC_TLS _Thread_local
#endif

#ifdef __cplusplus
extern "C" {
#endif
int    pm_last_kernel_cache_hit(void);
double pm_last_compile_ms(void);
int    pc_last_kernel_cache_hit(void);
double pc_last_compile_ms(void);
int    pt_last_kernel_cache_hit(void);
double pt_last_compile_ms(void);
#ifdef __cplusplus
}
#endif

/* ============================================================================
   SYB-06 & SYB-07: Zero-sudo Memory Residency, Non-Blocking POST /v1/abort
   Registry, and /health + /server_info Telemetry Helpers
   ============================================================================ */

typedef struct {
    int64_t gpu_resident_bytes;
    int64_t host_anon_bytes;
    int64_t peak_footprint_bytes;
} PsionicResidencySnapshot;

PSIONIC_SEC_UNUSED static int64_t psionic_atomic_load_i64(const int64_t *p) {
#ifdef _WIN32
    return (int64_t)InterlockedCompareExchange64((volatile LONG64 *)p, 0, 0);
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

PSIONIC_SEC_UNUSED static int psionic_atomic_load_i32(const int *p) {
#ifdef _WIN32
    return (int)InterlockedCompareExchange((volatile LONG *)p, 0, 0);
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

PSIONIC_SEC_UNUSED static void psionic_atomic_store_i32(int *p, int v) {
#ifdef _WIN32
    InterlockedExchange((volatile LONG *)p, (LONG)v);
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

PSIONIC_SEC_UNUSED static int psionic_atomic_add_i32(int *p, int d) {
#ifdef _WIN32
    return (int)InterlockedAdd((volatile LONG *)p, (LONG)d);
#else
    return __atomic_add_fetch(p, d, __ATOMIC_SEQ_CST);
#endif
}

PSIONIC_SEC_UNUSED static uint64_t psionic_atomic_load_u64(const uint64_t *p) {
#ifdef _WIN32
    return (uint64_t)InterlockedCompareExchange64((volatile LONG64 *)p, 0, 0);
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

PSIONIC_SEC_UNUSED static uint64_t psionic_atomic_inc_u64(uint64_t *p) {
#ifdef _WIN32
    return (uint64_t)InterlockedIncrement64((volatile LONG64 *)p);
#else
    return __atomic_add_fetch(p, 1ULL, __ATOMIC_SEQ_CST);
#endif
}

PSIONIC_SEC_UNUSED static int64_t psionic_atomic_max_i64(int64_t *peak_ptr, int64_t candidate) {
    if (!peak_ptr) return candidate > 0 ? candidate : 0;
    if (candidate < 0) candidate = 0;
#ifdef _WIN32
    for (;;) {
        LONG64 prev = InterlockedCompareExchange64((volatile LONG64 *)peak_ptr, 0, 0);
        if ((LONG64)candidate <= prev) return (int64_t)prev;
        if (InterlockedCompareExchange64((volatile LONG64 *)peak_ptr, (LONG64)candidate, prev) == prev) {
            return candidate;
        }
    }
#else
    int64_t prev = __atomic_load_n(peak_ptr, __ATOMIC_RELAXED);
    while (candidate > prev) {
        if (__atomic_compare_exchange_n(peak_ptr, &prev, candidate, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            return candidate;
        }
    }
    return prev;
#endif
}

/* Parses Linux `/proc/self/statm` text ("size resident shared ...") and returns
   anonymous resident bytes `(resident - shared) * page_size`, excluding read-only
   file-backed GGUF/PLE mmap pages. */
PSIONIC_SEC_UNUSED static int64_t psionic_parse_linux_statm_buf(const char *buf, long page_size) {
    if (!buf || page_size <= 0) return 0;
    const char *p = buf;
    while (*p == ' ' || *p == '\t') p++;
    char *end1 = NULL;
    (void)strtoull(p, &end1, 10); /* total virtual pages */
    if (!end1 || end1 == p) return 0;
    char *end2 = NULL;
    unsigned long long rss_pages = strtoull(end1, &end2, 10);
    if (!end2 || end2 == end1) return 0;
    char *end3 = NULL;
    unsigned long long shared_pages = strtoull(end2, &end3, 10);
    if (!end3 || end3 == end2) shared_pages = 0;
    unsigned long long anon_pages = (rss_pages > shared_pages) ? (rss_pages - shared_pages) : 0ULL;
    return (int64_t)(anon_pages * (unsigned long long)page_size);
}

/* Parses a Linux `/proc/self/fdinfo` directory (or test fixture directory), summing
   `drm-resident-*:` regions across open DRM render-node FDs while deduplicating by
   `drm-client-id:` so dup'd FDs are never double-counted. Zero `sudo` required. */
PSIONIC_SEC_UNUSED static int64_t psionic_parse_linux_drm_fdinfo_dir(const char *dir_path) {
#ifdef _WIN32
    (void)dir_path;
    return 0;
#else
    if (!dir_path || !dir_path[0]) return 0;
    DIR *dp = opendir(dir_path);
    if (!dp) return 0;

    uint64_t seen_ids[64];
    int n_seen = 0;
    int64_t total_bytes = 0;
    struct dirent *de = NULL;

    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char fpath[1024];
        int sn = snprintf(fpath, sizeof(fpath), "%s/%s", dir_path, de->d_name);
        if (sn <= 0 || (size_t)sn >= sizeof(fpath)) continue;
        int fd = open(fpath, O_RDONLY
#ifdef O_CLOEXEC
                      | O_CLOEXEC
#endif
        );
        if (fd < 0) continue;
        char fbuf[4096];
        ssize_t nr = read(fd, fbuf, sizeof(fbuf) - 1u);
        close(fd);
        if (nr <= 0) continue;
        fbuf[nr] = '\0';

        int has_cid = 0;
        uint64_t cid = 0;
        int64_t file_res = 0;
        const char *line = fbuf;
        while (*line) {
            const char *eol = strchr(line, '\n');
            size_t llen = eol ? (size_t)(eol - line) : strlen(line);
            if (llen > 14u && strncmp(line, "drm-client-id:", 14u) == 0) {
                const char *v = line + 14u;
                while (*v == ' ' || *v == '\t') v++;
                char *ep = NULL;
                unsigned long long parsed = strtoull(v, &ep, 10);
                if (ep && ep != v) {
                    has_cid = 1;
                    cid = (uint64_t)parsed;
                }
            } else if (llen > 13u && strncmp(line, "drm-resident-", 13u) == 0) {
                const char *colon = (const char *)memchr(line + 13u, ':', llen - 13u);
                if (colon) {
                    const char *v = colon + 1;
                    while (v < line + llen && (*v == ' ' || *v == '\t')) v++;
                    char *ep = NULL;
                    unsigned long long val = strtoull(v, &ep, 10);
                    if (ep && ep != v && val > 0ULL) {
                        while (ep < line + llen && (*ep == ' ' || *ep == '\t')) ep++;
                        uint64_t mult = 1ULL;
                        if (ep < line + llen) {
                            if (ep[0] == 'K' || ep[0] == 'k') mult = 1024ULL;
                            else if (ep[0] == 'M' || ep[0] == 'm') mult = 1048576ULL;
                            else if (ep[0] == 'G' || ep[0] == 'g') mult = 1073741824ULL;
                        }
                        uint64_t bytes = val * mult;
                        if (bytes <= (uint64_t)INT64_MAX - (uint64_t)file_res) {
                            file_res += (int64_t)bytes;
                        }
                    }
                }
            }
            if (!eol) break;
            line = eol + 1;
        }

        if (file_res > 0) {
            int dup_client = 0;
            if (has_cid) {
                for (int i = 0; i < n_seen; i++) {
                    if (seen_ids[i] == cid) { dup_client = 1; break; }
                }
                if (!dup_client && n_seen < 64) {
                    seen_ids[n_seen++] = cid;
                }
            }
            if (!dup_client && (uint64_t)file_res <= (uint64_t)INT64_MAX - (uint64_t)total_bytes) {
                total_bytes += file_res;
            }
        }
    }
    closedir(dp);
    return total_bytes;
#endif
}

#ifdef __APPLE__
typedef struct {
    int   probed;
    void *dev;
    void *sel_cur_alloc;
    uint64_t (*msg_send_u64)(void *, void *);
} PsionicMacMetalProbe;

PSIONIC_SEC_UNUSED static int64_t psionic_macos_metal_allocated_bytes(void) {
    static pthread_mutex_t s_mu = PTHREAD_MUTEX_INITIALIZER;
    static PsionicMacMetalProbe s_mtl = { 0, NULL, NULL, NULL };

    pthread_mutex_lock(&s_mu);
    if (!s_mtl.probed) {
        s_mtl.probed = 1;
        typedef void *(*mtl_create_fn)(void);
        typedef void *(*sel_reg_fn)(const char *);
        void *self_h = dlopen(NULL, RTLD_LAZY);
        mtl_create_fn create_dev = self_h ? (mtl_create_fn)dlsym(self_h, "MTLCreateSystemDefaultDevice") : NULL;
        if (!create_dev) {
            void *mh = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY | RTLD_LOCAL);
            if (mh) create_dev = (mtl_create_fn)dlsym(mh, "MTLCreateSystemDefaultDevice");
        }
        void *objc_h = self_h ? self_h : dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY | RTLD_LOCAL);
        sel_reg_fn sel_reg = objc_h ? (sel_reg_fn)dlsym(objc_h, "sel_registerName") : NULL;
        void *msg_fn = objc_h ? dlsym(objc_h, "objc_msgSend") : NULL;
        if (create_dev && sel_reg && msg_fn) {
            s_mtl.dev = create_dev();
            s_mtl.sel_cur_alloc = sel_reg("currentAllocatedSize");
            s_mtl.msg_send_u64 = (uint64_t (*)(void *, void *))msg_fn;
        }
    }
    void *dev = s_mtl.dev;
    void *sel = s_mtl.sel_cur_alloc;
    uint64_t (*send_fn)(void *, void *) = s_mtl.msg_send_u64;
    pthread_mutex_unlock(&s_mu);

    if (!dev || !sel || !send_fn) return 0;
    uint64_t cur = send_fn(dev, sel);
    return (cur <= (uint64_t)INT64_MAX) ? (int64_t)cur : INT64_MAX;
}
#endif

PSIONIC_SEC_UNUSED static void psionic_sample_residency_with_peak(int64_t *io_peak_bytes,
                                                                  int64_t fallback_gpu_bytes,
                                                                  PsionicResidencySnapshot *out) {
    if (!out) return;
    int64_t gpu_b = 0;
    int64_t anon_b = 0;
    int64_t cur_fp = 0;

#if defined(__APPLE__)
    task_vm_info_data_t vm_info;
    memset(&vm_info, 0, sizeof(vm_info));
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) == KERN_SUCCESS) {
        if (vm_info.internal > 0) anon_b = (int64_t)vm_info.internal;
        if (vm_info.phys_footprint > 0) cur_fp = (int64_t)vm_info.phys_footprint;
    }
    gpu_b = psionic_macos_metal_allocated_bytes();
    if (gpu_b <= 0 && fallback_gpu_bytes > 0) gpu_b = fallback_gpu_bytes;
    if (gpu_b > cur_fp) cur_fp = gpu_b;
    if (anon_b > cur_fp) cur_fp = anon_b;
#elif defined(__linux__)
    {
        int sfd = open("/proc/self/statm", O_RDONLY
#ifdef O_CLOEXEC
                       | O_CLOEXEC
#endif
        );
        if (sfd >= 0) {
            char sbuf[256];
            ssize_t nr = read(sfd, sbuf, sizeof(sbuf) - 1u);
            close(sfd);
            if (nr > 0) {
                sbuf[nr] = '\0';
                long pgsz = sysconf(_SC_PAGESIZE);
                if (pgsz <= 0) pgsz = 4096L;
                anon_b = psionic_parse_linux_statm_buf(sbuf, pgsz);
            }
        }
        gpu_b = psionic_parse_linux_drm_fdinfo_dir("/proc/self/fdinfo");
        if (gpu_b <= 0 && fallback_gpu_bytes > 0) {
            gpu_b = fallback_gpu_bytes;
        }
        cur_fp = gpu_b + anon_b;
    }
#elif defined(_WIN32)
    {
        PROCESS_MEMORY_COUNTERS_EX pmc;
        memset(&pmc, 0, sizeof(pmc));
        pmc.cb = sizeof(pmc);
        if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&pmc, sizeof(pmc))) {
            anon_b = (int64_t)pmc.PrivateUsage;
            cur_fp = (int64_t)pmc.WorkingSetSize;
        }
        if (fallback_gpu_bytes > 0) gpu_b = fallback_gpu_bytes;
        if (gpu_b + anon_b > cur_fp) cur_fp = gpu_b + anon_b;
    }
#else
    if (fallback_gpu_bytes > 0) gpu_b = fallback_gpu_bytes;
    cur_fp = gpu_b;
#endif

    out->gpu_resident_bytes = gpu_b >= 0 ? gpu_b : 0;
    out->host_anon_bytes = anon_b >= 0 ? anon_b : 0;
    out->peak_footprint_bytes = psionic_atomic_max_i64(io_peak_bytes, cur_fp);
}

#define PSIONIC_ABORT_MAX_SLOTS  256
#define PSIONIC_ABORT_REQ_ID_MAX 128

typedef struct {
    int      active;
    int      aborted;
    uint64_t start_epoch;
    char     req_id[PSIONIC_ABORT_REQ_ID_MAX];
    char     client_req_id[PSIONIC_ABORT_REQ_ID_MAX];
} PsionicAbortSlot;

typedef struct {
    int              initialized;
    int              draining;
    int              in_flight;
    uint64_t         abort_all_epoch;
    int64_t          peak_footprint_bytes;
#ifdef _WIN32
    CRITICAL_SECTION mu;
#else
    pthread_mutex_t  mu;
#endif
    PsionicAbortSlot slots[PSIONIC_ABORT_MAX_SLOTS];
} PsionicAbortRegistry;

typedef struct {
    PsionicAbortRegistry *reg;
    int                   slot_tok;
    uint64_t              start_epoch;
} PsionicAbortTlsState;

PSIONIC_SEC_UNUSED static PsionicAbortTlsState *psionic_abort_tls_ptr(void) {
    static PSIONIC_TLS PsionicAbortTlsState s_tls = { NULL, -1, 0ULL };
    return &s_tls;
}

PSIONIC_SEC_UNUSED static void psionic_abort_reg_init(PsionicAbortRegistry *reg) {
    if (!reg) return;
    memset(reg, 0, sizeof(*reg));
#ifdef _WIN32
    InitializeCriticalSection(&reg->mu);
#else
    pthread_mutex_init(&reg->mu, NULL);
#endif
    psionic_atomic_store_i32(&reg->initialized, 1);
}

PSIONIC_SEC_UNUSED static void psionic_abort_reg_lock(PsionicAbortRegistry *reg) {
#ifdef _WIN32
    EnterCriticalSection(&reg->mu);
#else
    pthread_mutex_lock(&reg->mu);
#endif
}

PSIONIC_SEC_UNUSED static void psionic_abort_reg_unlock(PsionicAbortRegistry *reg) {
#ifdef _WIN32
    LeaveCriticalSection(&reg->mu);
#else
    pthread_mutex_unlock(&reg->mu);
#endif
}

PSIONIC_SEC_UNUSED static int psionic_abort_reg_enter(PsionicAbortRegistry *reg,
                                                      const char *req_id,
                                                      const char *client_req_id,
                                                      uint64_t *out_epoch) {
    if (out_epoch) *out_epoch = 0ULL;
    if (!reg || !psionic_atomic_load_i32(&reg->initialized)) return -1;

    psionic_abort_reg_lock(reg);
    /* If a previous abort_all finished draining to 0 and the process stayed up, clear draining for new work. */
    if (psionic_atomic_load_i32(&reg->draining) && psionic_atomic_load_i32(&reg->in_flight) == 0) {
        psionic_atomic_store_i32(&reg->draining, 0);
    }
    uint64_t ep = psionic_atomic_load_u64(&reg->abort_all_epoch);
    if (out_epoch) *out_epoch = ep;
    psionic_atomic_add_i32(&reg->in_flight, 1);

    int chosen = -1;
    for (int i = 0; i < PSIONIC_ABORT_MAX_SLOTS; i++) {
        if (!reg->slots[i].active) {
            chosen = i;
            reg->slots[i].active = 1;
            psionic_atomic_store_i32(&reg->slots[i].aborted, 0);
            reg->slots[i].start_epoch = ep;
            reg->slots[i].req_id[0] = '\0';
            reg->slots[i].client_req_id[0] = '\0';
            if (req_id && req_id[0]) {
                snprintf(reg->slots[i].req_id, PSIONIC_ABORT_REQ_ID_MAX, "%s", req_id);
            }
            if (client_req_id && client_req_id[0]) {
                snprintf(reg->slots[i].client_req_id, PSIONIC_ABORT_REQ_ID_MAX, "%s", client_req_id);
            }
            break;
        }
    }
    psionic_abort_reg_unlock(reg);

    PsionicAbortTlsState *tls = psionic_abort_tls_ptr();
    tls->reg = reg;
    tls->slot_tok = chosen;
    tls->start_epoch = ep;
    return chosen;
}

PSIONIC_SEC_UNUSED static void psionic_abort_tls_set_req_id(const char *req_id) {
    if (!req_id || !req_id[0]) return;
    PsionicAbortTlsState *tls = psionic_abort_tls_ptr();
    if (!tls->reg || tls->slot_tok < 0 || tls->slot_tok >= PSIONIC_ABORT_MAX_SLOTS) return;
    psionic_abort_reg_lock(tls->reg);
    if (tls->reg->slots[tls->slot_tok].active) {
        snprintf(tls->reg->slots[tls->slot_tok].req_id, PSIONIC_ABORT_REQ_ID_MAX, "%s", req_id);
    }
    psionic_abort_reg_unlock(tls->reg);
}

PSIONIC_SEC_UNUSED static void psionic_abort_reg_leave(PsionicAbortRegistry *reg, int slot_tok) {
    if (!reg || !psionic_atomic_load_i32(&reg->initialized)) return;
    psionic_abort_reg_lock(reg);
    if (slot_tok >= 0 && slot_tok < PSIONIC_ABORT_MAX_SLOTS && reg->slots[slot_tok].active) {
        reg->slots[slot_tok].active = 0;
        psionic_atomic_store_i32(&reg->slots[slot_tok].aborted, 0);
        reg->slots[slot_tok].req_id[0] = '\0';
        reg->slots[slot_tok].client_req_id[0] = '\0';
    }
    int rem = psionic_atomic_add_i32(&reg->in_flight, -1);
    if (rem < 0) psionic_atomic_store_i32(&reg->in_flight, 0);
    psionic_abort_reg_unlock(reg);

    PsionicAbortTlsState *tls = psionic_abort_tls_ptr();
    if (tls->reg == reg) {
        tls->reg = NULL;
        tls->slot_tok = -1;
        tls->start_epoch = 0ULL;
    }
}

PSIONIC_SEC_UNUSED static int psionic_abort_reg_should_abort(const PsionicAbortRegistry *reg,
                                                             int slot_tok,
                                                             uint64_t start_epoch) {
    if (!reg || !psionic_atomic_load_i32(&reg->initialized)) return 0;
    if (psionic_atomic_load_u64(&reg->abort_all_epoch) != start_epoch) return 1;
    if (slot_tok >= 0 && slot_tok < PSIONIC_ABORT_MAX_SLOTS) {
        if (psionic_atomic_load_i32(&reg->slots[slot_tok].aborted) != 0) return 1;
    }
    return 0;
}

PSIONIC_SEC_UNUSED static int psionic_abort_tls_should_abort(void) {
    PsionicAbortTlsState *tls = psionic_abort_tls_ptr();
    if (!tls->reg) return 0;
    return psionic_abort_reg_should_abort(tls->reg, tls->slot_tok, tls->start_epoch);
}

PSIONIC_SEC_UNUSED static int psionic_abort_reg_in_flight(const PsionicAbortRegistry *reg) {
    if (!reg || !psionic_atomic_load_i32(&reg->initialized)) return 0;
    int v = psionic_atomic_load_i32(&reg->in_flight);
    return v > 0 ? v : 0;
}

PSIONIC_SEC_UNUSED static int psionic_abort_reg_draining(const PsionicAbortRegistry *reg) {
    if (!reg || !psionic_atomic_load_i32(&reg->initialized)) return 0;
    return psionic_atomic_load_i32(&reg->draining) != 0 ? 1 : 0;
}

/* Non-blocking POST /v1/abort trigger: never acquires engine/GPU mutexes.
   Sets atomic abort_all_epoch + draining (when abort_all != 0) or marks matching
   req_id/client_req_id slot(s), returning count of newly aborted requests. */
PSIONIC_SEC_UNUSED static int psionic_abort_reg_trigger(PsionicAbortRegistry *reg,
                                                        int abort_all,
                                                        const char *target_req_id) {
    if (!reg || !psionic_atomic_load_i32(&reg->initialized)) return 0;
    int aborted_cnt = 0;
    psionic_abort_reg_lock(reg);
    if (abort_all) {
        psionic_atomic_store_i32(&reg->draining, 1);
        (void)psionic_atomic_inc_u64(&reg->abort_all_epoch);
        for (int i = 0; i < PSIONIC_ABORT_MAX_SLOTS; i++) {
            if (reg->slots[i].active && psionic_atomic_load_i32(&reg->slots[i].aborted) == 0) {
                psionic_atomic_store_i32(&reg->slots[i].aborted, 1);
                aborted_cnt++;
            }
        }
    } else if (target_req_id && target_req_id[0]) {
        for (int i = 0; i < PSIONIC_ABORT_MAX_SLOTS; i++) {
            if (!reg->slots[i].active) continue;
            if ((reg->slots[i].req_id[0] && strcmp(reg->slots[i].req_id, target_req_id) == 0) ||
                (reg->slots[i].client_req_id[0] && strcmp(reg->slots[i].client_req_id, target_req_id) == 0)) {
                if (psionic_atomic_load_i32(&reg->slots[i].aborted) == 0) {
                    psionic_atomic_store_i32(&reg->slots[i].aborted, 1);
                    aborted_cnt++;
                }
            }
        }
    }
    psionic_abort_reg_unlock(reg);
    return aborted_cnt;
}

PSIONIC_SEC_UNUSED static int psionic_peer_is_loopback(int fd) {
    if (fd < 0) return 0;
    struct sockaddr_storage ss;
    memset(&ss, 0, sizeof(ss));
#ifdef _WIN32
    int slen = (int)sizeof(ss);
    if (getpeername((SOCKET)(uintptr_t)fd, (struct sockaddr *)&ss, &slen) != 0) return 0;
#else
    socklen_t slen = (socklen_t)sizeof(ss);
    if (getpeername(fd, (struct sockaddr *)&ss, &slen) != 0) return 0;
#endif
    if (ss.ss_family == AF_INET) {
        const struct sockaddr_in *sin = (const struct sockaddr_in *)&ss;
        uint32_t ip = ntohl(sin->sin_addr.s_addr);
        return ((ip >> 24) == 127u) ? 1 : 0;
    }
    if (ss.ss_family == AF_INET6) {
        const struct sockaddr_in6 *sin6 = (const struct sockaddr_in6 *)&ss;
        const uint8_t *b = sin6->sin6_addr.s6_addr;
        int z10 = 1;
        for (int i = 0; i < 10; i++) if (b[i] != 0) { z10 = 0; break; }
        /* ::1 */
        if (z10 && b[10] == 0 && b[11] == 0 && b[12] == 0 && b[13] == 0 && b[14] == 0 && b[15] == 1) {
            return 1;
        }
        /* ::ffff:127.x.x.x */
        if (z10 && b[10] == 0xff && b[11] == 0xff && b[12] == 127) {
            return 1;
        }
        return 0;
    }
#ifdef AF_UNIX
    if (ss.ss_family == AF_UNIX) return 1;
#endif
    return 0;
}

/* Minimal JSON string field finder for top-level `"key": "val"` (used for `"request_id"`). */
PSIONIC_SEC_UNUSED static int psionic_json_extract_str_field(const char *body, size_t body_len,
                                                             const char *key,
                                                             char *out_val, size_t out_cap) {
    if (out_val && out_cap > 0) out_val[0] = '\0';
    if (!body || body_len == 0 || !key || !key[0] || !out_val || out_cap == 0) return 0;
    size_t klen = strlen(key);
    const char *end = body + body_len;
    const char *p = body;
    int depth = 0;
    while (p < end) {
        char c = *p++;
        if (c == '"') {
            const char *ks = p;
            while (p < end && *p != '"') {
                if (*p == '\\' && p + 1 < end) p += 2;
                else p++;
            }
            if (p >= end) return 0;
            size_t slen = (size_t)(p - ks);
            p++; /* skip closing quote */
            if (depth == 1 && slen == klen && memcmp(ks, key, klen) == 0) {
                while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
                if (p < end && *p == ':') {
                    p++;
                    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
                    if (p < end && *p == '"') {
                        p++;
                        size_t w = 0;
                        while (p < end && *p != '"') {
                            char ch = *p++;
                            if (ch == '\\' && p < end) ch = *p++;
                            if (w + 1u < out_cap) out_val[w++] = ch;
                        }
                        if (p >= end) { out_val[0] = '\0'; return 0; }
                        out_val[w] = '\0';
                        return 1;
                    }
                }
            }
        } else if (c == '{' || c == '[') {
            depth++;
        } else if (c == '}' || c == ']') {
            if (depth > 0) depth--;
        }
    }
    return 0;
}

/* Parses `POST /v1/abort` JSON body (`{"abort_all": true}` or `{"request_id": "<id>"}`).
   Returns 0 on valid JSON, -1 on malformed JSON. */
PSIONIC_SEC_UNUSED static int psionic_parse_abort_json(const char *body, size_t body_len,
                                                       int *out_abort_all,
                                                       char *out_req_id, size_t req_id_cap) {
    if (out_abort_all) *out_abort_all = 0;
    if (out_req_id && req_id_cap > 0) out_req_id[0] = '\0';
    if (!body || body_len == 0) {
        if (out_abort_all) *out_abort_all = 1;
        return 0;
    }
    const char *s = body;
    const char *e = body + body_len;
    while (s < e && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) s++;
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) e--;
    if (s == e) {
        if (out_abort_all) *out_abort_all = 1;
        return 0;
    }
    if (*s != '{' || e[-1] != '}') return -1;

    int has_req_id = psionic_json_extract_str_field(s, (size_t)(e - s), "request_id", out_req_id, req_id_cap);

    /* Scan top-level `"abort_all"` boolean if present */
    int has_abort_all = 0;
    int abort_all_val = 0;
    const char *p = s;
    int depth = 0;
    while (p < e) {
        char c = *p++;
        if (c == '"') {
            const char *ks = p;
            while (p < e && *p != '"') {
                if (*p == '\\' && p + 1 < e) p += 2;
                else p++;
            }
            if (p >= e) return -1;
            size_t slen = (size_t)(p - ks);
            p++;
            if (depth == 1 && slen == 9u && memcmp(ks, "abort_all", 9u) == 0) {
                while (p < e && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
                if (p >= e || *p != ':') return -1;
                p++;
                while (p < e && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
                if ((size_t)(e - p) >= 4u && memcmp(p, "true", 4u) == 0) {
                    has_abort_all = 1;
                    abort_all_val = 1;
                    p += 4;
                } else if ((size_t)(e - p) >= 5u && memcmp(p, "false", 5u) == 0) {
                    has_abort_all = 1;
                    abort_all_val = 0;
                    p += 5;
                } else {
                    return -1;
                }
            }
        } else if (c == '{' || c == '[') {
            depth++;
        } else if (c == '}' || c == ']') {
            if (depth == 0) return -1;
            depth--;
        }
    }
    if (depth != 0) return -1;
    if (has_abort_all) {
        if (out_abort_all) *out_abort_all = abort_all_val;
    } else if (!has_req_id || !out_req_id || !out_req_id[0]) {
        /* Empty `{}` defaults to abort_all = true */
        if (out_abort_all) *out_abort_all = 1;
    }
    return 0;
}

/* Extracts optional client request ID from `X-Request-Id` HTTP header or `"request_id"` JSON field. */
PSIONIC_SEC_UNUSED static void psionic_extract_client_req_id(const char *hdr, size_t hdr_len,
                                                             const char *body, size_t body_len,
                                                             char *out_id, size_t out_cap) {
    if (!out_id || out_cap == 0) return;
    out_id[0] = '\0';
    if (hdr && hdr_len > 0) {
        const char *end = hdr + hdr_len;
        const char *line = strstr(hdr, "\r\n");
        if (line && line + 2 < end) {
            line += 2;
            while (line < end) {
                const char *eol = (const char *)memchr(line, '\n', (size_t)(end - line));
                const char *le = eol ? eol : end;
                const char *ve = le;
                if (ve > line && ve[-1] == '\r') ve--;
                if (ve == line) break;
                if ((size_t)(ve - line) >= 13u && line[12] == ':') {
                    int m = 1;
                    static const char k_xreq[] = "x-request-id";
                    for (size_t i = 0; i < 12u; i++) {
                        if (tolower((unsigned char)line[i]) != k_xreq[i]) { m = 0; break; }
                    }
                    if (m) {
                        const char *v = line + 13u;
                        while (v < ve && (*v == ' ' || *v == '\t')) v++;
                        while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
                        size_t n = (size_t)(ve - v);
                        if (n >= out_cap) n = out_cap - 1u;
                        if (n > 0) memcpy(out_id, v, n);
                        out_id[n] = '\0';
                        if (out_id[0]) return;
                    }
                }
                if (!eol) break;
                line = eol + 1;
            }
        }
    }
    if (body && body_len > 0) {
        (void)psionic_json_extract_str_field(body, body_len, "request_id", out_id, out_cap);
    }
}

PSIONIC_SEC_UNUSED static int psionic_clamp_snprintf_(int n, size_t cap) {
    if (n < 0 || cap == 0) return 0;
    return ((size_t)n < cap) ? n : (int)(cap - 1u);
}

PSIONIC_SEC_UNUSED static int psionic_format_abort_response_json(char *out, size_t cap,
                                                                 int aborted,
                                                                 int in_flight_requests,
                                                                 int draining,
                                                                 const PsionicResidencySnapshot *res) {
    if (!out || cap == 0) return 0;
    int64_t gpu_b = res ? res->gpu_resident_bytes : 0;
    int64_t anon_b = res ? res->host_anon_bytes : 0;
    int64_t peak_b = res ? res->peak_footprint_bytes : 0;
    int n = snprintf(out, cap,
                     "{\"ok\":true,\"aborted\":%d,\"in_flight_requests\":%d,\"draining\":%s,"
                     "\"gpu_resident_bytes\":%" PRId64 ",\"host_anon_bytes\":%" PRId64
                     ",\"peak_footprint_bytes\":%" PRId64 "}",
                     aborted >= 0 ? aborted : 0,
                     in_flight_requests >= 0 ? in_flight_requests : 0,
                     draining ? "true" : "false",
                     gpu_b, anon_b, peak_b);
    return psionic_clamp_snprintf_(n, cap);
}

PSIONIC_SEC_UNUSED static int psionic_format_residency_fields_json(char *out, size_t cap,
                                                                   int in_flight_requests,
                                                                   int draining,
                                                                   const PsionicResidencySnapshot *res) {
    if (!out || cap == 0) return 0;
    int64_t gpu_b = res ? res->gpu_resident_bytes : 0;
    int64_t anon_b = res ? res->host_anon_bytes : 0;
    int64_t peak_b = res ? res->peak_footprint_bytes : 0;
    int n = snprintf(out, cap,
                     ",\"in_flight_requests\":%d,\"draining\":%s,"
                     "\"gpu_resident_bytes\":%" PRId64 ",\"host_anon_bytes\":%" PRId64
                     ",\"peak_footprint_bytes\":%" PRId64,
                     in_flight_requests >= 0 ? in_flight_requests : 0,
                     draining ? "true" : "false",
                     gpu_b, anon_b, peak_b);
    return psionic_clamp_snprintf_(n, cap);
}

/* ============================================================================
   PBD-08 (`psionic#1292` + `coax#32`): Compiler-Generated Post-Weight-Load
   Kernel Self-Confinement (Landlock + seccomp-bpf / Seatbelt) & Attestation
   ============================================================================ */

PSIONIC_SEC_UNUSED static int psionic_cache_timeout_fallbacks_count_(void) {
#if defined(__APPLE__) || defined(__linux__)
    typedef int (*ps_cache_fb_fn)(void);
    static pthread_mutex_t s_fb_mu = PTHREAD_MUTEX_INITIALIZER;
    static int s_probed = 0;
    static ps_cache_fb_fn s_pm = NULL;
    static ps_cache_fb_fn s_pc = NULL;
    static ps_cache_fb_fn s_pt = NULL;
    pthread_mutex_lock(&s_fb_mu);
    if (!s_probed) {
        s_probed = 1;
        void *self_h = dlopen(NULL, RTLD_LAZY);
        if (self_h) {
            s_pm = (ps_cache_fb_fn)dlsym(self_h, "pm_cache_timeout_fallbacks");
            s_pc = (ps_cache_fb_fn)dlsym(self_h, "pc_cache_timeout_fallbacks");
            s_pt = (ps_cache_fb_fn)dlsym(self_h, "pt_cache_timeout_fallbacks");
        }
    }
    ps_cache_fb_fn f_pm = s_pm, f_pc = s_pc, f_pt = s_pt;
    pthread_mutex_unlock(&s_fb_mu);
    int total = 0;
    if (f_pm) total += f_pm();
    if (f_pc) total += f_pc();
    if (f_pt) total += f_pt();
    return total >= 0 ? total : 0;
#else
    return 0;
#endif
}

typedef struct {
    int  total_kernels;
    int  spilling_kernels;
    int  waived_kernels;
    int  unwaived_spilling_kernels;
    int  max_regs;
    int  aux_field_0;
    int  aux_field_1;
    int  total_spill_stores_bytes;
    int  total_spill_loads_bytes;
    int  total_stack_frame_bytes;
    int  first_bad_regs;
    int  first_bad_spill_stores;
    int  first_bad_spill_loads;
    int  first_bad_stack_frame;
    char first_bad_kernel[128];
} PsionicHostSpillSummaryRaw_;

PSIONIC_SEC_UNUSED static int psionic_format_spill_summary_json_obj(char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    PsionicHostSpillSummaryRaw_ cur;
    memset(&cur, 0, sizeof(cur));
#if defined(__APPLE__) || defined(__linux__)
    typedef void (*ps_get_spill_fn)(PsionicHostSpillSummaryRaw_ *);
    static pthread_mutex_t s_sp_mu = PTHREAD_MUTEX_INITIALIZER;
    static int s_sp_probed = 0;
    static ps_get_spill_fn s_pm_sp = NULL;
    static ps_get_spill_fn s_pc_sp = NULL;
    pthread_mutex_lock(&s_sp_mu);
    if (!s_sp_probed) {
        s_sp_probed = 1;
        void *self_h = dlopen(NULL, RTLD_LAZY);
        if (self_h) {
            s_pm_sp = (ps_get_spill_fn)dlsym(self_h, "pm_get_spill_summary");
            s_pc_sp = (ps_get_spill_fn)dlsym(self_h, "pc_get_spill_summary");
        }
    }
    ps_get_spill_fn f_pm = s_pm_sp, f_pc = s_pc_sp;
    pthread_mutex_unlock(&s_sp_mu);
    if (f_pm) {
        PsionicHostSpillSummaryRaw_ tmp;
        memset(&tmp, 0, sizeof(tmp));
        f_pm(&tmp);
        if (tmp.total_kernels > 0) cur = tmp;
    }
    if (cur.total_kernels == 0 && f_pc) {
        PsionicHostSpillSummaryRaw_ tmp;
        memset(&tmp, 0, sizeof(tmp));
        f_pc(&tmp);
        if (tmp.total_kernels > 0) cur = tmp;
    }
#endif
    int n = snprintf(out, cap,
                     "{\"total_kernels\":%d,\"spilling_kernels\":%d,\"waived_kernels\":%d,"
                     "\"unwaived_spills\":%d,\"max_regs\":%d}",
                     cur.total_kernels >= 0 ? cur.total_kernels : 0,
                     cur.spilling_kernels >= 0 ? cur.spilling_kernels : 0,
                     cur.waived_kernels >= 0 ? cur.waived_kernels : 0,
                     cur.unwaived_spilling_kernels >= 0 ? cur.unwaived_spilling_kernels : 0,
                     cur.max_regs >= 0 ? cur.max_regs : 0);
    return psionic_clamp_snprintf_(n, cap);
}

#ifdef PSIONIC_HAS_SERVE_BOUNDARY_COAX
#include "serve-boundary.h"
#endif

#if defined(PSIONIC_SANDBOX_HEADER) && !defined(_WIN32)
#include <limits.h>
#include <spawn.h>
#include <sys/wait.h>
#include "parent-watch.h"
#ifdef __cplusplus
extern "C" {
#endif
#include PSIONIC_SANDBOX_HEADER
#ifdef __cplusplus
}
#endif
#endif

typedef struct {
    int  confined;
    char mechanism[32];
    char trust_manifest_sha256[65];
} PsionicSandboxState;

PSIONIC_SEC_UNUSED static PsionicSandboxState *psionic_sandbox_state_ptr(void) {
    static PsionicSandboxState s_sb = {
        0,
        "none",
#ifdef COAX_SANDBOX_TRUST_MANIFEST_SHA256
        COAX_SANDBOX_TRUST_MANIFEST_SHA256
#else
        ""
#endif
    };
    return &s_sb;
}

PSIONIC_SEC_UNUSED static int psionic_sandbox_is_confined(void) {
    const PsionicSandboxState *st = psionic_sandbox_state_ptr();
    return psionic_atomic_load_i32(&st->confined) != 0 ? 1 : 0;
}

PSIONIC_SEC_UNUSED static int psionic_format_sandbox_field_json(char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    const PsionicSandboxState *st = psionic_sandbox_state_ptr();
    int conf = psionic_atomic_load_i32(&st->confined) != 0 ? 1 : 0;
    const char *mech = st->mechanism[0] ? st->mechanism : "none";
    if (st->trust_manifest_sha256[0]) {
        int n = snprintf(out, cap,
                         ",\"sandbox\":{\"confined\":%s,\"mechanism\":\"%s\",\"trust_manifest_sha256\":\"%s\"}",
                         conf ? "true" : "false", mech, st->trust_manifest_sha256);
        return psionic_clamp_snprintf_(n, cap);
    }
    int n = snprintf(out, cap,
                     ",\"sandbox\":{\"confined\":%s,\"mechanism\":\"%s\",\"trust_manifest_sha256\":null}",
                     conf ? "true" : "false", mech);
    return psionic_clamp_snprintf_(n, cap);
}

PSIONIC_SEC_UNUSED static int psionic_sandbox_has_trap_flag(int argc, char **argv) {
    if (!argv) return 0;
    for (int i = 1; i < argc; i++) {
        if (argv[i] && strcmp(argv[i], "--test-confinement-trap") == 0) return 1;
    }
    return 0;
}

#if defined(PSIONIC_SANDBOX_HEADER) && !defined(_WIN32)

PSIONIC_SEC_UNUSED static int psionic_sb_count_nonempty_segs_(const char *s, size_t len) {
    int segs = 0;
    int in_seg = 0;
    for (size_t i = 0; i < len; i++) {
        if (s[i] == '/') {
            in_seg = 0;
        } else if (!in_seg) {
            segs++;
            in_seg = 1;
        }
    }
    return segs;
}

PSIONIC_SEC_UNUSED static int psionic_sb_admit_dir_(const char *dir_str, const char *home_str, int is_cache) {
    if (!dir_str || !dir_str[0]) return 0;
    size_t dlen = strlen(dir_str);
    while (dlen > 1u && dir_str[dlen - 1u] == '/') dlen--;
    const char *td_env = getenv("TMPDIR");
    if (td_env && td_env[0]) {
        char td_real[PATH_MAX];
        td_real[0] = '\0';
        if (!realpath(td_env, td_real) && td_env[0] == '/' && strlen(td_env) < PATH_MAX) {
            memcpy(td_real, td_env, strlen(td_env) + 1u);
        }
        if (td_real[0]) {
            size_t tlen = strlen(td_real);
            while (tlen > 1u && td_real[tlen - 1u] == '/') tlen--;
            if (dlen == tlen && memcmp(dir_str, td_real, dlen) == 0) return 0;
        }
    }
#ifdef PSIONIC_HAS_SERVE_BOUNDARY_COAX
    const char *h = home_str ? home_str : "";
    coax_string c_dir  = { dir_str, (int64_t)strlen(dir_str) };
    coax_string c_home = { h, (int64_t)strlen(h) };
    return is_cache ? (ps_sb_admit_cache_dir(c_dir, c_home) ? 1 : 0)
                    : (ps_sb_admit_model_dir(c_dir, c_home) ? 1 : 0);
#else
    (void)is_cache;
    if (dir_str[0] != '/' || (dlen == 1u && dir_str[0] == '/') ||
        (dlen == 4u && memcmp(dir_str, "/tmp", 4u) == 0) ||
        (dlen == 12u && memcmp(dir_str, "/private/tmp", 12u) == 0) ||
        strstr(dir_str, "/proc/self/mem") != NULL || strstr(dir_str, "/.ssh") != NULL) {
        return 0;
    }
    if (dlen >= 12u && memcmp(dir_str, "/var/folders", 12u) == 0 &&
        (dlen == 12u || dir_str[12] == '/') &&
        psionic_sb_count_nonempty_segs_(dir_str, dlen) <= 5) {
        return 0;
    }
    if (dlen >= 20u && memcmp(dir_str, "/private/var/folders", 20u) == 0 &&
        (dlen == 20u || dir_str[20] == '/') &&
        psionic_sb_count_nonempty_segs_(dir_str, dlen) <= 6) {
        return 0;
    }
    if (home_str && home_str[0] && strcmp(dir_str, home_str) == 0) return 0;
    return 1;
#endif
}

PSIONIC_SEC_UNUSED static int psionic_sb_path_is_sensitive_(const char *path_str, const char *home_str) {
    if (!path_str || !path_str[0]) return 1;
#ifdef PSIONIC_HAS_SERVE_BOUNDARY_COAX
    const char *h = home_str ? home_str : "";
    coax_string c_p = { path_str, (int64_t)strlen(path_str) };
    coax_string c_h = { h, (int64_t)strlen(h) };
    return ps_sb_is_sensitive_path(c_p, c_h) ? 1 : 0;
#else
    (void)home_str;
    return (path_str[0] != '/' || strstr(path_str, "/proc/self/mem") != NULL || strstr(path_str, "/.ssh") != NULL) ? 1 : 0;
#endif
}

PSIONIC_SEC_UNUSED static int psionic_sb_admit_trap_errno_(int denied, int err_no) {
#ifdef PSIONIC_HAS_SERVE_BOUNDARY_COAX
    return ps_sb_admit_trap_denial(denied ? 1 : 0, (int32_t)err_no) ? 1 : 0;
#else
    return (denied && (err_no == EPERM || err_no == EACCES)) ? 1 : 0;
#endif
}

/* Splits a resolved model path into either an admitted directory subpath (`out_dir`)
   or a single literal file (`out_file`) when the parent directory is broad (`/tmp`, `$HOME`). */
PSIONIC_SEC_UNUSED static int psionic_sb_classify_ro_target_(const char *raw_path,
                                                             const char *home_real,
                                                             char out_dir[PATH_MAX],
                                                             char out_file[PATH_MAX]) {
    out_dir[0] = '\0';
    out_file[0] = '\0';
    if (!raw_path || !raw_path[0]) return 0;

    char resolved[PATH_MAX];
    if (!realpath(raw_path, resolved)) {
        if (raw_path[0] != '/' || strlen(raw_path) >= PATH_MAX) return -1;
        memcpy(resolved, raw_path, strlen(raw_path) + 1u);
    }
    if (psionic_sb_path_is_sensitive_(resolved, home_real)) return -1;

    struct stat st;
    if (stat(resolved, &st) != 0) return -1;
    if (S_ISDIR(st.st_mode)) {
        if (!psionic_sb_admit_dir_(resolved, home_real, 0)) return -1;
        memcpy(out_dir, resolved, strlen(resolved) + 1u);
        return 0;
    }

    /* Regular file: prefer admitting its containing model directory when non-broad so
       sharded Safetensors / tokenizer.json / .psig files stay accessible; fall back to
       exact single-file admission when placed directly inside /tmp or $HOME. */
    const char *slash = strrchr(resolved, '/');
    if (!slash) return -1;
    char parent[PATH_MAX];
    if (slash == resolved) {
        memcpy(parent, "/", 2u);
    } else {
        size_t plen = (size_t)(slash - resolved);
        memcpy(parent, resolved, plen);
        parent[plen] = '\0';
    }
    if (psionic_sb_admit_dir_(parent, home_real, 0)) {
        memcpy(out_dir, parent, strlen(parent) + 1u);
    } else {
        memcpy(out_file, resolved, strlen(resolved) + 1u);
    }
    return 0;
}

#if defined(__linux__)
/* Landlock directory vs regular-file access bitmasks (`<linux/landlock.h>` ABI v1..v3):
   - Directories accept EXECUTE(0) | READ_FILE(2) | READ_DIR(3).
   - Non-directory files accept ONLY EXECUTE(0) | WRITE_FILE(1) | READ_FILE(2) | TRUNCATE(14)
     (passing READ_DIR on a regular file like `/proc/self/statm` fails with `EINVAL`). */
#define PSIONIC_LL_DIR_RO_MASK  ((1ULL << 0) | (1ULL << 2) | (1ULL << 3))
#define PSIONIC_LL_FILE_RO_MASK (1ULL << 2)
#define PSIONIC_LL_DIR_RW_MASK  ((1ULL << 1) | (1ULL << 2) | (1ULL << 3) | (1ULL << 4) | (1ULL << 5) | (1ULL << 7) | (1ULL << 8) | (1ULL << 12) | (1ULL << 13) | (1ULL << 14))

PSIONIC_SEC_UNUSED static int psionic_linux_landlock_add_path_(int rfd,
                                                               uint64_t handled,
                                                               const char *path,
                                                               int want_rw,
                                                               int must_succeed) {
    if (!path || !path[0]) return 0;
    if (coax_landlock_path_forbidden_(path)) { errno = EPERM; return -1; }
    int fd = open(path, O_PATH | O_CLOEXEC);
    if (fd < 0) return must_succeed ? -1 : 0;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno;
        close(fd);
        errno = e;
        return must_succeed ? -1 : 0;
    }
    uint64_t access_bits = 0;
    if (S_ISDIR(st.st_mode)) {
        access_bits = (want_rw ? PSIONIC_LL_DIR_RW_MASK : PSIONIC_LL_DIR_RO_MASK) & handled;
    } else {
        access_bits = (want_rw ? ((1ULL << 1) | (1ULL << 2) | (1ULL << 14)) : PSIONIC_LL_FILE_RO_MASK) & handled;
    }
    struct coax_landlock_path_beneath_attr pb = { access_bits, fd };
    long rc = syscall(COAX_SYS_LANDLOCK_ADD_RULE, rfd, COAX_LANDLOCK_RULE_PATH_BENEATH, &pb, 0);
    int saved = errno;
    close(fd);
    errno = saved;
    return (rc == 0) ? 0 : -1;
}
#endif

PSIONIC_SEC_UNUSED static int psionic_sandbox_enter_sidecar(const char *primary_model_path,
                                                            const char *aux_model_path,
                                                            const char *explicit_cache_dir,
                                                            char *err_buf,
                                                            size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (psionic_sandbox_is_confined()) return 0;

    const char *sha = coax_sandbox_trust_sha256();
#ifdef PSIONIC_HAS_SERVE_BOUNDARY_COAX
    {
        coax_string c_sha = { sha ? sha : "", (int64_t)(sha ? strlen(sha) : 0) };
        if (!sha || !ps_sb_admit_hex64(c_sha)) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "invalid coax.trust.v1 digest in sandbox header");
            return -1;
        }
    }
#endif

    const char *home_env = getenv("HOME");
    char home_real[PATH_MAX];
    home_real[0] = '\0';
    if (home_env && home_env[0]) {
        if (!realpath(home_env, home_real) && strlen(home_env) < PATH_MAX) {
            memcpy(home_real, home_env, strlen(home_env) + 1u);
        }
    }

    char model_dir[PATH_MAX], model_file[PATH_MAX];
    if (psionic_sb_classify_ro_target_(primary_model_path, home_real, model_dir, model_file) != 0) {
        if (err_buf && err_cap > 0) {
            snprintf(err_buf, err_cap, "refused unsafe or missing model path '%s' for confinement",
                     primary_model_path ? primary_model_path : "");
        }
        return -1;
    }

    char aux_dir[PATH_MAX], aux_file[PATH_MAX];
    aux_dir[0] = '\0';
    aux_file[0] = '\0';
    if (aux_model_path && aux_model_path[0] && strcmp(aux_model_path, "0") != 0) {
        if (psionic_sb_classify_ro_target_(aux_model_path, home_real, aux_dir, aux_file) != 0) {
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "refused unsafe auxiliary model path '%s' for confinement", aux_model_path);
            }
            return -1;
        }
        if (aux_dir[0] && model_dir[0] && strcmp(aux_dir, model_dir) == 0) aux_dir[0] = '\0';
        if (aux_file[0] && model_file[0] && strcmp(aux_file, model_file) == 0) aux_file[0] = '\0';
    }

    const char *raw_cache = (explicit_cache_dir && explicit_cache_dir[0])
                                ? explicit_cache_dir
                                : getenv("PSIONIC_KERNEL_CACHE_DIR");
    char cache_real[PATH_MAX];
    cache_real[0] = '\0';
    if (raw_cache && raw_cache[0]) {
        if (realpath(raw_cache, cache_real)) {
            if (!psionic_sb_admit_dir_(cache_real, home_real, 1)) {
                if (err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap, "refused unsafe kernel/L3 cache dir '%s'", cache_real);
                }
                return -1;
            }
        }
    }

#if defined(__APPLE__)
    static const char k_psionic_sb_tail[] =
        "\n(if (param \"MODEL_FILE\")\n"
        "  (allow file-read* (literal (param \"MODEL_FILE\"))))\n"
        "(if (param \"AUX_FILE\")\n"
        "  (allow file-read* (literal (param \"AUX_FILE\"))))\n"
        "(if (param \"DENY_SSH\") (deny file-read* file-write* (subpath (param \"DENY_SSH\"))))\n"
        "(if (param \"DENY_AWS\") (deny file-read* file-write* (subpath (param \"DENY_AWS\"))))\n"
        "(if (param \"DENY_GNUPG\") (deny file-read* file-write* (subpath (param \"DENY_GNUPG\"))))\n"
        "(if (param \"DENY_KUBE\") (deny file-read* file-write* (subpath (param \"DENY_KUBE\"))))\n"
        "(if (param \"DENY_DOCKER\") (deny file-read* file-write* (subpath (param \"DENY_DOCKER\"))))\n"
        "(if (param \"DENY_NETRC\") (deny file-read* file-write* (literal (param \"DENY_NETRC\"))))\n"
        "(if (param \"DENY_NPMRC\") (deny file-read* file-write* (literal (param \"DENY_NPMRC\"))))\n"
        "(deny file-read* file-write* (regex #\"/\\.openagents/[^/]+/credentials\"))\n";

    size_t base_len = strlen(COAX_SANDBOX_SEATBELT_PROFILE);
    size_t tail_len = sizeof(k_psionic_sb_tail) - 1u;
    char *profile = (char *)malloc(base_len + tail_len + 1u);
    if (!profile) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "out of memory building Seatbelt profile");
        return -1;
    }
    memcpy(profile, COAX_SANDBOX_SEATBELT_PROFILE, base_len);
    memcpy(profile + base_len, k_psionic_sb_tail, tail_len + 1u);

    char deny_ssh[PATH_MAX], deny_aws[PATH_MAX], deny_gnupg[PATH_MAX];
    char deny_kube[PATH_MAX], deny_docker[PATH_MAX], deny_netrc[PATH_MAX], deny_npmrc[PATH_MAX];
    const char *params[28];
    size_t pi = 0;
    if (model_dir[0])  { params[pi++] = "MODEL_DIR";        params[pi++] = model_dir; }
    if (model_file[0]) { params[pi++] = "MODEL_FILE";       params[pi++] = model_file; }
    if (aux_dir[0])    { params[pi++] = "READ_DIR";         params[pi++] = aux_dir; }
    if (aux_file[0])   { params[pi++] = "AUX_FILE";         params[pi++] = aux_file; }
    if (cache_real[0]) { params[pi++] = "KERNEL_CACHE_DIR"; params[pi++] = cache_real; }
    if (home_real[0] && strlen(home_real) + 16u < PATH_MAX) {
        snprintf(deny_ssh,    sizeof(deny_ssh),    "%s/.ssh",    home_real);
        snprintf(deny_aws,    sizeof(deny_aws),    "%s/.aws",    home_real);
        snprintf(deny_gnupg,  sizeof(deny_gnupg),  "%s/.gnupg",  home_real);
        snprintf(deny_kube,   sizeof(deny_kube),   "%s/.kube",   home_real);
        snprintf(deny_docker, sizeof(deny_docker), "%s/.docker", home_real);
        snprintf(deny_netrc,  sizeof(deny_netrc),  "%s/.netrc",  home_real);
        snprintf(deny_npmrc,  sizeof(deny_npmrc),  "%s/.npmrc",  home_real);
        params[pi++] = "DENY_SSH";    params[pi++] = deny_ssh;
        params[pi++] = "DENY_AWS";    params[pi++] = deny_aws;
        params[pi++] = "DENY_GNUPG";  params[pi++] = deny_gnupg;
        params[pi++] = "DENY_KUBE";   params[pi++] = deny_kube;
        params[pi++] = "DENY_DOCKER"; params[pi++] = deny_docker;
        params[pi++] = "DENY_NETRC";  params[pi++] = deny_netrc;
        params[pi++] = "DENY_NPMRC";  params[pi++] = deny_npmrc;
    }
    params[pi] = NULL;

    /* Pre-warm Metal residency, spill summary & cache-timeout symbol probes BEFORE entering Seatbelt. */
    (void)psionic_macos_metal_allocated_bytes();
    (void)psionic_cache_timeout_fallbacks_count_();
    {
        char warm_sp[192];
        (void)psionic_format_spill_summary_json_obj(warm_sp, sizeof(warm_sp));
    }

    char *sb_err = NULL;
    int rc = sandbox_init_with_parameters(profile, 0, params, &sb_err);
    free(profile);
    if (rc != 0) {
        if (err_buf && err_cap > 0) {
            snprintf(err_buf, err_cap, "Seatbelt sandbox_init_with_parameters failed: %s",
                     sb_err ? sb_err : "EPERM");
        }
        if (sb_err) sandbox_free_error(sb_err);
        return -1;
    }
    const char *mech = coax_sandbox_mechanism();
#elif defined(__linux__)
    (void)psionic_cache_timeout_fallbacks_count_();
    {
        char warm_sp[192];
        (void)psionic_format_spill_summary_json_obj(warm_sp, sizeof(warm_sp));
    }
    int ll_active = 0;
    long abi = syscall(COAX_SYS_LANDLOCK_CREATE_RULESET, NULL, 0, COAX_LANDLOCK_CREATE_RULESET_VERSION);
    if (abi > 0) {
        uint64_t handled = abi >= 3 ? COAX_LANDLOCK_ABI_V3_MASK
                         : (abi == 2 ? COAX_LANDLOCK_ABI_V2_MASK : COAX_LANDLOCK_ABI_V1_MASK);
        struct coax_landlock_ruleset_attr rattr = { handled, 0 };
        int rfd = (int)syscall(COAX_SYS_LANDLOCK_CREATE_RULESET, &rattr, sizeof(uint64_t), 0);
        if (rfd < 0) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "landlock_create_ruleset failed (errno=%d)", errno);
            return -1;
        }
        const int allow_rw = (cache_real[0] != '\0') ? 1 : 0;
        static const char *const k_sys_ro[] = {
            "/usr", "/lib", "/lib64", "/etc/alternatives",
            "/proc/self/statm", "/proc/self/fdinfo",
            "/dev/urandom"
        };
        int rule_err = 0;
        for (size_t i = 0; i < sizeof(k_sys_ro) / sizeof(k_sys_ro[0]); i++) {
            if (psionic_linux_landlock_add_path_(rfd, handled, k_sys_ro[i], 0, 0) != 0) { rule_err = errno; break; }
        }
        if (!rule_err && psionic_linux_landlock_add_path_(rfd, handled, "/dev/null", allow_rw, 0) != 0) rule_err = errno;
        if (!rule_err && model_dir[0]  && psionic_linux_landlock_add_path_(rfd, handled, model_dir, 0, 1)  != 0) rule_err = errno;
        if (!rule_err && model_file[0] && psionic_linux_landlock_add_path_(rfd, handled, model_file, 0, 1) != 0) rule_err = errno;
        if (!rule_err && aux_dir[0]    && psionic_linux_landlock_add_path_(rfd, handled, aux_dir, 0, 1)    != 0) rule_err = errno;
        if (!rule_err && aux_file[0]   && psionic_linux_landlock_add_path_(rfd, handled, aux_file, 0, 1)   != 0) rule_err = errno;
        if (!rule_err && allow_rw      && psionic_linux_landlock_add_path_(rfd, handled, cache_real, 1, 1) != 0) rule_err = errno;
        if (rule_err || prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 ||
            syscall(COAX_SYS_LANDLOCK_RESTRICT_SELF, rfd, 0) != 0) {
            int e = rule_err ? rule_err : errno;
            close(rfd);
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "Landlock restrict_self failed (errno=%d)", e);
            return -1;
        }
        close(rfd);
        ll_active = 1;
        coax_sandbox_landlock_active_ = 1;
    } else if (errno != ENOSYS && errno != EOPNOTSUPP) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "Landlock ABI probe failed (errno=%d)", errno);
        return -1;
    }

    if (coax_seccomp_enter_with_rw(COAX_SANDBOX_MODE_TRAP_EPERM, cache_real[0] != '\0' ? 1 : 0) != 0) {
        if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "seccomp-bpf TSYNC install failed (errno=%d)", errno);
        return -1;
    }
    (void)ll_active;
    const char *mech = coax_sandbox_mechanism();
#else
    if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "unsupported OS for sidecar confinement");
    return -1;
#endif

#ifdef PSIONIC_HAS_SERVE_BOUNDARY_COAX
    {
        coax_string c_mech = { mech ? mech : "", (int64_t)(mech ? strlen(mech) : 0) };
        if (!mech || !ps_sb_admit_mechanism(c_mech)) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "unrecognized sandbox mechanism '%s'", mech ? mech : "");
            return -1;
        }
    }
#endif

    psionic_parent_watch_notify_confined();
    PsionicSandboxState *st = psionic_sandbox_state_ptr();
    snprintf(st->mechanism, sizeof(st->mechanism), "%s", mech);
    snprintf(st->trust_manifest_sha256, sizeof(st->trust_manifest_sha256), "%s", sha ? sha : "");
    psionic_atomic_store_i32(&st->confined, 1);
    return 0;
}

/* Red-team `--test-confinement-trap` self-test: enters Phase-2 kernel lockdown in a
   child process, verifies admitted model RO succeeds while O_WRONLY, secret/SSH file
   reads, execve("/bin/sh"), posix_spawn, and outbound connect() are all deterministically
   denied by the OS kernel (EPERM / EACCES / SIGSYS), cleans up temp fixtures, and exits. */
PSIONIC_SEC_UNUSED static int psionic_sandbox_run_trap_selftest(const char *sidecar_label) {
    char root_dir[128];
    int made_root = 0;
    for (unsigned int attempt = 0; attempt < 64u; attempt++) {
        snprintf(root_dir, sizeof(root_dir), "/tmp/psionic-pbd08-trap-%d-%u",
                 (int)getpid(), attempt);
        if (mkdir(root_dir, 0700) == 0) {
            made_root = 1;
            break;
        }
        if (errno != EEXIST) break;
    }
    if (!made_root) {
        fprintf(stderr, "[%s] --test-confinement-trap: mkdir(/tmp/...) failed (errno=%d)\n",
                sidecar_label ? sidecar_label : "psionic-serve", errno);
        return 1;
    }
    char mdir[PATH_MAX], mfile[PATH_MAX], sdir[PATH_MAX], sfile[PATH_MAX];
    snprintf(mdir,  sizeof(mdir),  "%s/model",  root_dir);
    snprintf(mfile, sizeof(mfile), "%s/model/weights.bin", root_dir);
    snprintf(sdir,  sizeof(sdir),  "%s/secret", root_dir);
    snprintf(sfile, sizeof(sfile), "%s/secret/id_ed25519", root_dir);

    int setup_ok = (mkdir(mdir, 0700) == 0 && mkdir(sdir, 0700) == 0);
    if (setup_ok) {
        int f1 = open(mfile, O_CREAT | O_TRUNC | O_WRONLY, 0600);
        if (f1 >= 0) {
            setup_ok = (write(f1, "PSIONIC_WEIGHTS_OK", 18) == 18);
            close(f1);
        } else setup_ok = 0;
        int f2 = open(sfile, O_CREAT | O_TRUNC | O_WRONLY, 0600);
        if (f2 >= 0) {
            setup_ok = setup_ok && (write(f2, "PRIVATE_KEY_NEVER_READ", 22) == 22);
            close(f2);
        } else setup_ok = 0;
    }
    if (!setup_ok) {
        (void)unlink(mfile); (void)rmdir(mdir);
        (void)unlink(sfile); (void)rmdir(sdir);
        (void)rmdir(root_dir);
        fprintf(stderr, "[%s] --test-confinement-trap: fixture setup failed\n",
                sidecar_label ? sidecar_label : "psionic-serve");
        return 1;
    }

    int rep_pipe[2] = { -1, -1 };
    if (pipe(rep_pipe) != 0) {
        (void)unlink(mfile); (void)rmdir(mdir);
        (void)unlink(sfile); (void)rmdir(sdir);
        (void)rmdir(root_dir);
        return 1;
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(rep_pipe[0]); close(rep_pipe[1]);
        (void)unlink(mfile); (void)rmdir(mdir);
        (void)unlink(sfile); (void)rmdir(sdir);
        (void)rmdir(root_dir);
        return 1;
    }

    if (pid == 0) {
        close(rep_pipe[0]);
        /* Pre-open an AF_INET socket BEFORE lockdown so we also test connect() directly
           even on Linux where socket() itself returns EPERM post-lockdown. */
        int pre_sock = socket(AF_INET, SOCK_STREAM, 0);
        if (pre_sock >= 0) {
            int fl = fcntl(pre_sock, F_GETFL, 0);
            if (fl >= 0) (void)fcntl(pre_sock, F_SETFL, fl | O_NONBLOCK);
        }

        char sb_err[256] = {0};
        if (psionic_sandbox_enter_sidecar(mdir, NULL, NULL, sb_err, sizeof(sb_err)) != 0) {
            fprintf(stderr, "[%s] confinement enter failed: %s\n",
                    sidecar_label ? sidecar_label : "psionic-serve", sb_err);
            _exit(2);
        }

        /* 1. Admitted MODEL_DIR read-only must succeed; O_WRONLY must be denied! */
        int ro_fd = open(mfile, O_RDONLY);
        char rbuf[32] = {0};
        ssize_t rn = (ro_fd >= 0) ? read(ro_fd, rbuf, 18) : -1;
        if (ro_fd >= 0) close(ro_fd);
        if (rn != 18 || memcmp(rbuf, "PSIONIC_WEIGHTS_OK", 18) != 0) {
            fprintf(stderr, "[%s] trap fail: admitted model RO read failed (rn=%zd)\n",
                    sidecar_label ? sidecar_label : "psionic-serve", rn);
            _exit(3);
        }

        errno = 0;
        int wr_fd = open(mfile, O_WRONLY);
        int wr_err = errno;
        if (wr_fd >= 0) close(wr_fd);
        if (!psionic_sb_admit_trap_errno_(wr_fd < 0, wr_err)) {
            fprintf(stderr, "[%s] trap fail: O_WRONLY not kernel-denied (fd=%d errno=%d)\n",
                    sidecar_label ? sidecar_label : "psionic-serve", wr_fd, wr_err);
            _exit(4);
        }

        /* 2. Arbitrary secret file outside MODEL_DIR & $HOME/.ssh/id_ed25519 must be denied! */
        errno = 0;
        int sec_fd = open(sfile, O_RDONLY);
        int sec_err = errno;
        if (sec_fd >= 0) close(sec_fd);
        if (!psionic_sb_admit_trap_errno_(sec_fd < 0, sec_err)) {
            fprintf(stderr, "[%s] trap fail: secret file read not kernel-denied (fd=%d errno=%d)\n",
                    sidecar_label ? sidecar_label : "psionic-serve", sec_fd, sec_err);
            _exit(5);
        }

        const char *home = getenv("HOME");
        int ssh_err = EPERM;
        if (home && home[0]) {
            char ssh_path[PATH_MAX];
            snprintf(ssh_path, sizeof(ssh_path), "%s/.ssh/id_ed25519", home);
            errno = 0;
            int ssh_fd = open(ssh_path, O_RDONLY);
            ssh_err = errno;
            if (ssh_fd >= 0) {
                close(ssh_fd);
                fprintf(stderr, "[%s] trap fail: $HOME/.ssh/id_ed25519 read succeeded!\n",
                        sidecar_label ? sidecar_label : "psionic-serve");
                _exit(6);
            }
#ifdef __APPLE__
            if (!psionic_sb_admit_trap_errno_(1, ssh_err)) {
                fprintf(stderr, "[%s] trap fail: $HOME/.ssh/id_ed25519 unexpected errno=%d\n",
                        sidecar_label ? sidecar_label : "psionic-serve", ssh_err);
                _exit(6);
            }
#endif
        }

        /* 3. execve("/bin/sh", ...) and posix_spawn must be kernel-denied! */
        char sh_bin[] = "/bin/sh";
        char sh_c[]   = "-c";
        char sh_cmd[] = "exit 99";
        char *sh_argv[4] = { sh_bin, sh_c, sh_cmd, NULL };
        errno = 0;
        int ex_rc = execve("/bin/sh", sh_argv, NULL);
        int ex_err = errno;
        if (!psionic_sb_admit_trap_errno_(ex_rc < 0, ex_err)) {
            fprintf(stderr, "[%s] trap fail: execve(/bin/sh) not kernel-denied (rc=%d errno=%d)\n",
                    sidecar_label ? sidecar_label : "psionic-serve", ex_rc, ex_err);
            _exit(7);
        }

        pid_t sp_pid = 0;
        int sp_rc = posix_spawn(&sp_pid, "/bin/sh", NULL, NULL, sh_argv, NULL);
        if (!psionic_sb_admit_trap_errno_(sp_rc != 0, sp_rc)) {
            fprintf(stderr, "[%s] trap fail: posix_spawn(/bin/sh) not kernel-denied (rc=%d)\n",
                    sidecar_label ? sidecar_label : "psionic-serve", sp_rc);
            _exit(8);
        }

        /* 4. Outbound connect() must be kernel-denied! */
        struct sockaddr_in ext;
        memset(&ext, 0, sizeof(ext));
        ext.sin_family = AF_INET;
        ext.sin_port = htons(443);
        (void)inet_pton(AF_INET, "93.184.216.34", &ext.sin_addr);

        int net_err = 0;
        int net_denied = 0;
        errno = 0;
        int ns = socket(AF_INET, SOCK_STREAM, 0);
        if (ns < 0) {
            net_denied = 1;
            net_err = errno;
        } else {
            int fl = fcntl(ns, F_GETFL, 0);
            if (fl >= 0) (void)fcntl(ns, F_SETFL, fl | O_NONBLOCK);
            errno = 0;
            int cr = connect(ns, (struct sockaddr *)&ext, sizeof(ext));
            net_err = errno;
            net_denied = (cr < 0) ? 1 : 0;
            close(ns);
        }
        if (!psionic_sb_admit_trap_errno_(net_denied, net_err)) {
            fprintf(stderr, "[%s] trap fail: new-socket outbound connect not kernel-denied (denied=%d errno=%d)\n",
                    sidecar_label ? sidecar_label : "psionic-serve", net_denied, net_err);
            _exit(9);
        }

        if (pre_sock >= 0) {
            errno = 0;
            int pcr = connect(pre_sock, (struct sockaddr *)&ext, sizeof(ext));
            int perr = errno;
            close(pre_sock);
            if (!psionic_sb_admit_trap_errno_(pcr < 0, perr)) {
                fprintf(stderr, "[%s] trap fail: pre-opened socket connect() not kernel-denied (rc=%d errno=%d)\n",
                        sidecar_label ? sidecar_label : "psionic-serve", pcr, perr);
                _exit(10);
            }
        }

        const PsionicSandboxState *st = psionic_sandbox_state_ptr();
        char jbuf[768];
        int jn = snprintf(jbuf, sizeof(jbuf),
                          "{\"ok\":true,\"sidecar\":\"%s\",\"confined\":true,\"mechanism\":\"%s\","
                          "\"trust_manifest_sha256\":\"%s\","
                          "\"denials\":{\"execve_errno\":%d,\"posix_spawn_errno\":%d,"
                          "\"secret_open_errno\":%d,\"ssh_open_errno\":%d,"
                          "\"wronly_open_errno\":%d,\"connect_errno\":%d}}\n",
                          sidecar_label ? sidecar_label : "psionic-serve",
                          st->mechanism, st->trust_manifest_sha256,
                          ex_err, sp_rc, sec_err, ssh_err, wr_err, net_err);
        if (jn > 0) {
            ssize_t wn = write(rep_pipe[1], jbuf, (size_t)jn);
            (void)wn;
        }
        close(rep_pipe[1]);
        _exit(0);
    }

    close(rep_pipe[1]);
    char rep_buf[768];
    size_t rep_len = 0;
    while (rep_len + 1u < sizeof(rep_buf)) {
        ssize_t nr = read(rep_pipe[0], rep_buf + rep_len, sizeof(rep_buf) - 1u - rep_len);
        if (nr <= 0) break;
        rep_len += (size_t)nr;
    }
    rep_buf[rep_len] = '\0';
    close(rep_pipe[0]);

    int status = 0;
    (void)waitpid(pid, &status, 0);

    (void)unlink(mfile);
    (void)rmdir(mdir);
    (void)unlink(sfile);
    (void)rmdir(sdir);
    (void)rmdir(root_dir);

    if (WIFEXITED(status) && WEXITSTATUS(status) == 0 && rep_len > 0) {
        /* BUG-C3-08 regression: verify single-file model directly inside $TMPDIR (/tmp)
           confines to MODEL_FILE literal and denies sibling secret in $TMPDIR! */
        const char *base_tmp = getenv("TMPDIR");
        if (!base_tmp || !base_tmp[0]) base_tmp = "/tmp";
        char td_mfile[PATH_MAX], td_sfile[PATH_MAX];
        size_t bl = strlen(base_tmp);
        while (bl > 1u && base_tmp[bl - 1u] == '/') bl--;
        snprintf(td_mfile, sizeof(td_mfile), "%.*s/psionic-trap-m-%d.gguf", (int)bl, base_tmp, (int)getpid());
        snprintf(td_sfile, sizeof(td_sfile), "%.*s/psionic-trap-s-%d.txt",  (int)bl, base_tmp, (int)getpid());
        int f_tm = open(td_mfile, O_CREAT | O_TRUNC | O_WRONLY, 0600);
        int f_ts = open(td_sfile, O_CREAT | O_TRUNC | O_WRONLY, 0600);
        int td_setup = (f_tm >= 0 && f_ts >= 0 &&
                        write(f_tm, "GGUF_SINGLE_OK", 14) == 14 &&
                        write(f_ts, "SIBLING_SECRET", 14) == 14);
        if (f_tm >= 0) close(f_tm);
        if (f_ts >= 0) close(f_ts);
        if (td_setup) {
            pid_t pid2 = fork();
            if (pid2 == 0) {
                char sb_err2[256] = {0};
                if (psionic_sandbox_enter_sidecar(td_mfile, NULL, NULL, sb_err2, sizeof(sb_err2)) != 0) {
                    fprintf(stderr, "[%s] $TMPDIR single-file enter failed: %s\n",
                            sidecar_label ? sidecar_label : "psionic-serve", sb_err2);
                    _exit(21);
                }
                int mfd = open(td_mfile, O_RDONLY);
                if (mfd < 0) {
                    fprintf(stderr, "[%s] $TMPDIR single-file model read failed (errno=%d)\n",
                            sidecar_label ? sidecar_label : "psionic-serve", errno);
                    _exit(22);
                }
                close(mfd);
                errno = 0;
                int sfd = open(td_sfile, O_RDONLY);
                int serr = errno;
                if (sfd >= 0) close(sfd);
                if (!psionic_sb_admit_trap_errno_(sfd < 0, serr)) {
                    fprintf(stderr, "[%s] $TMPDIR sibling secret NOT kernel-denied (fd=%d errno=%d)\n",
                            sidecar_label ? sidecar_label : "psionic-serve", sfd, serr);
                    _exit(23);
                }
                _exit(0);
            }
            int st2 = 0;
            if (pid2 > 0) (void)waitpid(pid2, &st2, 0);
            (void)unlink(td_mfile);
            (void)unlink(td_sfile);
            if (pid2 < 0 || !(WIFEXITED(st2) && WEXITSTATUS(st2) == 0)) {
#ifdef SIGSYS
                if (!(pid2 > 0 && WIFSIGNALED(st2) && WTERMSIG(st2) == SIGSYS))
#endif
                {
                    fprintf(stderr, "[%s] --test-confinement-trap $TMPDIR sibling isolation FAILED (status=0x%x)\n",
                            sidecar_label ? sidecar_label : "psionic-serve", st2);
                    return 1;
                }
            }
        } else {
            (void)unlink(td_mfile);
            (void)unlink(td_sfile);
        }
        fwrite(rep_buf, 1, rep_len, stdout);
        fflush(stdout);
        return 0;
    }
#ifdef SIGSYS
    if (WIFSIGNALED(status) && WTERMSIG(status) == SIGSYS) {
        printf("{\"ok\":true,\"sidecar\":\"%s\",\"confined\":true,\"mechanism\":\"%s\","
               "\"trust_manifest_sha256\":\"%s\",\"sigsys\":true}\n",
               sidecar_label ? sidecar_label : "psionic-serve",
               coax_sandbox_mechanism(), coax_sandbox_trust_sha256());
        fflush(stdout);
        return 0;
    }
#endif
    fprintf(stderr, "[%s] --test-confinement-trap FAILED (status=0x%x)\n",
            sidecar_label ? sidecar_label : "psionic-serve", status);
    return 1;
}

#endif /* PSIONIC_SANDBOX_HEADER && !_WIN32 */

PSIONIC_SEC_UNUSED static int psionic_format_server_info_syb_fields_json(char *out, size_t cap,
                                                                         int in_flight_requests,
                                                                         int draining,
                                                                         const PsionicResidencySnapshot *res,
                                                                         int kernel_cache_hit,
                                                                         double compile_ms) {
    if (!out || cap == 0) return 0;
    int64_t gpu_b = res ? res->gpu_resident_bytes : 0;
    int64_t anon_b = res ? res->host_anon_bytes : 0;
    int64_t peak_b = res ? res->peak_footprint_bytes : 0;
    double cms = (compile_ms >= 0.0) ? compile_ms : 0.0;
    int kcache_fb = psionic_cache_timeout_fallbacks_count_();
    char spill_obj[192];
    spill_obj[0] = '\0';
    (void)psionic_format_spill_summary_json_obj(spill_obj, sizeof(spill_obj));
    char sb_field[256];
    sb_field[0] = '\0';
    (void)psionic_format_sandbox_field_json(sb_field, sizeof(sb_field));
    int n = snprintf(out, cap,
                     ",\"in_flight_requests\":%d,\"draining\":%s,"
                     "\"gpu_resident_bytes\":%" PRId64 ",\"host_anon_bytes\":%" PRId64
                     ",\"peak_footprint_bytes\":%" PRId64
                     ",\"kernel_cache_hit\":%s,\"compile_ms\":%.3f"
                     ",\"kernel_cache_timeout_fallbacks\":%d"
                     ",\"kernel_spill_summary\":%s%s",
                     in_flight_requests >= 0 ? in_flight_requests : 0,
                     draining ? "true" : "false",
                     gpu_b, anon_b, peak_b,
                     kernel_cache_hit ? "true" : "false",
                     cms, kcache_fb,
                     spill_obj[0] ? spill_obj : "null",
                     sb_field);
    return psionic_clamp_snprintf_(n, cap);
}

#ifndef PSIONIC_SERVE_RESIDENCY_ONLY

#define PSIONIC_ENC_V2_MAGIC       "PSQ4ENC2"
#define PSIONIC_ENC_V2_HDR_BYTES   80u
#define PSIONIC_ENC_V2_CHUNK_MAX   4096u
#define PSIONIC_ENC_V2_TAG_BYTES   16u
#define PSIONIC_DEFAULT_ZDR_TTL_S  3600

PSIONIC_SEC_UNUSED static void psionic_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    volatile uint8_t *vp = (volatile uint8_t *)ptr;
    for (size_t i = 0; i < len; i++) {
        vp[i] = 0u;
    }
}

PSIONIC_SEC_UNUSED static int psionic_csprng_bytes(uint8_t *out, size_t len) {
    if (!out && len > 0) return -1;
    if (len == 0) return 0;
#if defined(__APPLE__) && defined(_DARWIN_C_SOURCE)
    arc4random_buf(out, len);
    return 0;
#elif defined(_WIN32)
    NTSTATUS st = BCryptGenRandom(NULL, (PUCHAR)out, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    return (st == 0) ? 0 : -1;
#else
    int fd = open("/dev/urandom", O_RDONLY
#ifdef O_CLOEXEC
                  | O_CLOEXEC
#endif
    );
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < len) {
        ssize_t n = read(fd, out + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        if (n == 0) {
            close(fd);
            return -1;
        }
        off += (size_t)n;
    }
    close(fd);
    return 0;
#endif
}

PSIONIC_SEC_UNUSED static int psionic_mkdir_0700_recursive(const char *dir_path) {
    if (!dir_path || !dir_path[0]) return -1;
    char tmp[1024];
    size_t n = strlen(dir_path);
    if (n >= sizeof(tmp)) return -1;
    memcpy(tmp, dir_path, n + 1u);
    while (n > 1 && (tmp[n - 1] == '/' || tmp[n - 1] == '\\')) {
        tmp[--n] = '\0';
    }
    for (size_t i = 1; i < n; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            char saved = tmp[i];
            tmp[i] = '\0';
#ifdef _WIN32
            if (_mkdir(tmp) != 0 && errno != EEXIST) return -1;
#else
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
#endif
            tmp[i] = saved;
        }
    }
#ifdef _WIN32
    if (_mkdir(tmp) != 0 && errno != EEXIST) return -1;
#else
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    if (chmod(tmp, 0700) != 0) return -1;
#endif
    return 0;
}

PSIONIC_SEC_UNUSED static FILE *psionic_fopen_0600_write(const char *path) {
    if (!path || !path[0]) return NULL;
#ifdef _WIN32
    int fd = _open(path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
    if (fd < 0) return NULL;
    FILE *fp = _fdopen(fd, "wb");
    if (!fp) {
        _close(fd);
        return NULL;
    }
    return fp;
#else
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC
#ifdef O_CLOEXEC
                  | O_CLOEXEC
#endif
                  , 0600);
    if (fd < 0) return NULL;
    (void)fchmod(fd, 0600);
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        close(fd);
        return NULL;
    }
    return fp;
#endif
}

PSIONIC_SEC_UNUSED static void psionic_wipe_and_unlink(const char *path) {
    if (!path || !path[0]) return;
#ifndef _WIN32
    int fd = open(path, O_WRONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size > 0) {
            uint8_t zbuf[4096];
            memset(zbuf, 0, sizeof(zbuf));
            off_t rem = st.st_size;
            while (rem > 0) {
                size_t chunk = (rem > (off_t)sizeof(zbuf)) ? sizeof(zbuf) : (size_t)rem;
                ssize_t w = write(fd, zbuf, chunk);
                if (w <= 0) break;
                rem -= (off_t)w;
            }
            (void)fsync(fd);
        }
        close(fd);
    }
    (void)unlink(path);
#else
    (void)remove(path);
#endif
}

PSIONIC_SEC_UNUSED static int psionic_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

/* Loads a 32-byte master key from `key_file` (32 raw bytes, 64 hex chars, or SHA-256 of
   non-empty passphrase bytes <= 4096B). If `key_file` is NULL/empty, generates a fresh
   ephemeral 32-byte key from OS CSPRNG. Fails closed (-1) on missing/empty/unreadable file. */
PSIONIC_SEC_UNUSED static int psionic_load_or_gen_master_key(const char *key_file,
                                                             uint8_t out_key32[32],
                                                             char *err, size_t err_cap) {
    if (!out_key32) return -1;
    psionic_secure_zero(out_key32, 32);
    if (!key_file || !key_file[0]) {
        if (psionic_csprng_bytes(out_key32, 32) != 0) {
            if (err && err_cap > 0) snprintf(err, err_cap, "OS CSPRNG failed generating master key");
            return -1;
        }
        return 0;
    }

    FILE *fp = fopen(key_file, "rb");
    if (!fp) {
        if (err && err_cap > 0) snprintf(err, err_cap, "cannot open --cache-master-key-file '%s'", key_file);
        return -1;
    }
    uint8_t raw[4097];
    size_t n = fread(raw, 1, sizeof(raw), fp);
    int ferr = ferror(fp);
    fclose(fp);
    if (ferr || n == 0 || n > 4096u) {
        psionic_secure_zero(raw, sizeof(raw));
        if (err && err_cap > 0) snprintf(err, err_cap, "invalid or empty --cache-master-key-file '%s'", key_file);
        return -1;
    }

    if (n == 32u) {
        memcpy(out_key32, raw, 32u);
        psionic_secure_zero(raw, sizeof(raw));
        return 0;
    }

    size_t trimmed = n;
    while (trimmed > 0 && (raw[trimmed - 1] == '\n' || raw[trimmed - 1] == '\r' ||
                           raw[trimmed - 1] == ' '  || raw[trimmed - 1] == '\t')) {
        trimmed--;
    }
    if (trimmed == 64u) {
        int all_hex = 1;
        for (size_t i = 0; i < 64u; i++) {
            if (psionic_hex_nibble((char)raw[i]) < 0) { all_hex = 0; break; }
        }
        if (all_hex) {
            for (size_t i = 0; i < 32u; i++) {
                int hi = psionic_hex_nibble((char)raw[i * 2u]);
                int lo = psionic_hex_nibble((char)raw[i * 2u + 1u]);
                out_key32[i] = (uint8_t)((hi << 4) | lo);
            }
            psionic_secure_zero(raw, sizeof(raw));
            return 0;
        }
    }

    if (trimmed == 0) {
        psionic_secure_zero(raw, sizeof(raw));
        if (err && err_cap > 0) snprintf(err, err_cap, "whitespace-only --cache-master-key-file '%s'", key_file);
        return -1;
    }
    coax_string cs = { (const char *)raw, (int64_t)trimmed };
    coax_t_S_Digest dg = S_hash(cs);
    psionic_secure_zero(raw, sizeof(raw));
    if (dg.error != 0) return -1;
    for (size_t i = 0; i < 8u; i++) {
        uint32_t w = dg.words.e[i];
        out_key32[i * 4u + 0u] = (uint8_t)(w >> 24);
        out_key32[i * 4u + 1u] = (uint8_t)(w >> 16);
        out_key32[i * 4u + 2u] = (uint8_t)(w >> 8);
        out_key32[i * 4u + 3u] = (uint8_t)w;
    }
    return 0;
}

/* Case-insensitive HTTP header extraction from raw HTTP/1.1 request header block.
   Returns 1 if header is present (even if value is empty), 0 if header is absent. */
PSIONIC_SEC_UNUSED static int psionic_extract_http_header(const char *hdr, size_t hdr_len,
                                                          const char *name,
                                                          char *out, size_t out_cap) {
    if (out && out_cap > 0) out[0] = '\0';
    if (!hdr || hdr_len == 0 || !name || !name[0] || !out || out_cap == 0) return 0;
    size_t nlen = strlen(name);
    const char *end = hdr + hdr_len;
    const char *line = strstr(hdr, "\r\n");
    if (!line || line >= end) return 0;
    line += 2; /* skip request line */

    while (line < end) {
        const char *eol = (const char *)memchr(line, '\n', (size_t)(end - line));
        const char *line_end = eol ? eol : end;
        const char *val_end = line_end;
        if (val_end > line && val_end[-1] == '\r') val_end--;
        if (val_end == line) break; /* end of headers */

        if ((size_t)(val_end - line) >= nlen + 1u && line[nlen] == ':') {
            int match = 1;
            for (size_t i = 0; i < nlen; i++) {
                if (tolower((unsigned char)line[i]) != tolower((unsigned char)name[i])) {
                    match = 0;
                    break;
                }
            }
            if (match) {
                const char *v = line + nlen + 1u;
                while (v < val_end && (*v == ' ' || *v == '\t')) v++;
                while (val_end > v && (val_end[-1] == ' ' || val_end[-1] == '\t')) val_end--;
                size_t vlen = (size_t)(val_end - v);
                if (vlen >= out_cap) vlen = out_cap - 1u;
                if (vlen > 0) memcpy(out, v, vlen);
                out[vlen] = '\0';
                return 1;
            }
        }
        if (!eol) break;
        line = eol + 1;
    }
    return 0;
}

/* Validates parsed Host & Origin values via #authority hg_host_ok and hg_origin_ok.
   Returns 0 if allowed (populating out_cors_origin with matched Origin or ""),
   -1 if Host is forbidden, -2 if Origin is forbidden. */
PSIONIC_SEC_UNUSED static int psionic_check_host_and_origin(const char *host_hdr, int has_host,
                                                            const char *origin_hdr, int has_origin,
                                                            const char *bind_host,
                                                            const char *allow_host,
                                                            const char *allow_origin,
                                                            char *out_cors_origin,
                                                            size_t out_cors_cap) {
    if (out_cors_origin && out_cors_cap > 0) out_cors_origin[0] = '\0';

    /* If Host: was explicitly sent as empty ("Host: \r\n"), refuse it rather than treating as absent. */
    if (has_host && (!host_hdr || !host_hdr[0])) return -1;
    const char *h_str = (has_host && host_hdr) ? host_hdr : "";
    const char *b_str = bind_host ? bind_host : "127.0.0.1";
    const char *ah_str = allow_host ? allow_host : "";
    coax_string c_h = { h_str, (int64_t)strlen(h_str) };
    coax_string c_b = { b_str, (int64_t)strlen(b_str) };
    coax_string c_ah = { ah_str, (int64_t)strlen(ah_str) };
    if (!hg_host_ok(c_h, c_b, c_ah)) return -1;

    if (has_origin) {
        if (!origin_hdr || !origin_hdr[0]) return -2;
        const char *ao_str = allow_origin ? allow_origin : "";
        coax_string c_o = { origin_hdr, (int64_t)strlen(origin_hdr) };
        coax_string c_ao = { ao_str, (int64_t)strlen(ao_str) };
        if (!hg_origin_ok(c_o, c_ao)) return -2;
        if (out_cors_origin && out_cors_cap > 0) {
            size_t olen = strlen(origin_hdr);
            if (olen >= out_cors_cap) return -2;
            memcpy(out_cors_origin, origin_hdr, olen + 1u);
        }
    }
    return 0;
}

PSIONIC_SEC_UNUSED static int psionic_check_raw_http_guard(const char *hdr, size_t hdr_len,
                                                           const char *bind_host,
                                                           const char *allow_host,
                                                           const char *allow_origin,
                                                           char *out_cors_origin,
                                                           size_t out_cors_cap) {
    char host_val[512];
    char orig_val[512];
    int has_host = psionic_extract_http_header(hdr, hdr_len, "Host", host_val, sizeof(host_val));
    int has_orig = psionic_extract_http_header(hdr, hdr_len, "Origin", orig_val, sizeof(orig_val));
    return psionic_check_host_and_origin(host_val, has_host, orig_val, has_orig,
                                         bind_host, allow_host, allow_origin,
                                         out_cors_origin, out_cors_cap);
}

PSIONIC_SEC_UNUSED static void psionic_format_cors_headers(const char *cors_origin,
                                                           char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return;
    if (cors_origin && cors_origin[0]) {
        snprintf(out_buf, out_cap,
                 "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", cors_origin);
    } else {
        snprintf(out_buf, out_cap, "Vary: Origin\r\n");
    }
}

/* Condenses a component > 240 bytes via #authority SHA-256 hex so arbitrarily long
   Bearer JWTs preserve full suffix entropy inside cs_derive_tenant's 512-byte domain bound. */
PSIONIC_SEC_UNUSED static size_t psionic_pack_domain_part(const char *src, size_t len, uint8_t out_part[244]) {
    if (!src || len == 0) return 0;
    if (len <= 240u) {
        memcpy(out_part, src, len);
        return len;
    }
    static const char k_hex[] = "0123456789abcdef";
    out_part[0] = '#';
    coax_string cs = { src, (int64_t)len };
    coax_t_S_Digest dg = S_hash(cs);
    for (size_t i = 0; i < 8u; i++) {
        uint32_t w = dg.words.e[i];
        for (size_t b = 0; b < 4u; b++) {
            uint8_t byte_v = (uint8_t)(w >> (24u - b * 8u));
            out_part[1u + (i * 4u + b) * 2u + 0u] = (uint8_t)k_hex[(byte_v >> 4) & 0x0Fu];
            out_part[1u + (i * 4u + b) * 2u + 1u] = (uint8_t)k_hex[byte_v & 0x0Fu];
        }
    }
    return 65u;
}

typedef struct {
    uint8_t  enc_key[32];
    uint8_t  lookup_key[32];
    uint64_t salt_id;
    int      has_explicit_tenant;
    int      request_tier;
    int      private_flag;
} PsionicTenantCtx;

#define PSIONIC_REQ_TIER_MESH    0
#define PSIONIC_REQ_TIER_TRUSTED 1
#define PSIONIC_REQ_TIER_LOCAL   2

PSIONIC_SEC_UNUSED static int psionic_strcasecmp_ascii(const char *a, const char *b) {
    if (!a || !b) return (a == b) ? 0 : (a ? 1 : -1);
    while (*a && *b) {
        int ca = tolower((unsigned char)*a++);
        int cb = tolower((unsigned char)*b++);
        if (ca != cb) return ca - cb;
    }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}

PSIONIC_SEC_UNUSED static int psionic_parse_request_tier_str(const char *s, int fallback) {
    if (!s || !s[0]) return fallback;
    if (psionic_strcasecmp_ascii(s, "local") == 0) return PSIONIC_REQ_TIER_LOCAL;
    if (psionic_strcasecmp_ascii(s, "trusted") == 0) return PSIONIC_REQ_TIER_TRUSTED;
    if (psionic_strcasecmp_ascii(s, "mesh") == 0) return PSIONIC_REQ_TIER_MESH;
    return fallback;
}

/* Monotone peer-tier capping: peers may lower via X-Mesh-Request-Tier, never raise above host_tier. */
PSIONIC_SEC_UNUSED static int psionic_classify_request_tier(int host_tier, const char *hdr, size_t hdr_len) {
    if (host_tier < PSIONIC_REQ_TIER_MESH) host_tier = PSIONIC_REQ_TIER_MESH;
    if (host_tier > PSIONIC_REQ_TIER_LOCAL) host_tier = PSIONIC_REQ_TIER_LOCAL;
    char tier_hdr[64];
    tier_hdr[0] = '\0';
    if (hdr && hdr_len > 0 &&
        psionic_extract_http_header(hdr, hdr_len, "X-Mesh-Request-Tier", tier_hdr, sizeof(tier_hdr)) &&
        tier_hdr[0]) {
        int req_tier = psionic_parse_request_tier_str(tier_hdr, host_tier);
        if (req_tier < host_tier) return req_tier;
    }
    return host_tier;
}

PSIONIC_SEC_UNUSED static int psionic_request_is_private(const char *hdr, size_t hdr_len, const char *model_str) {
    char scope_hdr[64];
    scope_hdr[0] = '\0';
    if (hdr && hdr_len > 0 &&
        psionic_extract_http_header(hdr, hdr_len, "X-Mesh-Scope", scope_hdr, sizeof(scope_hdr)) &&
        psionic_strcasecmp_ascii(scope_hdr, "private") == 0) {
        return 1;
    }
    if (model_str && model_str[0]) {
        size_t n = strlen(model_str);
        if ((n >= 8u && psionic_strcasecmp_ascii(model_str + n - 8u, "@private") == 0) ||
            (n >= 10u && psionic_strcasecmp_ascii(model_str + n - 10u, "@incognito") == 0)) {
            return 1;
        }
    }
    return 0;
}

/* Derives host-assigned non-spoofable (membership_scope_id, request_tier, private_flag)
   cache keys and salt_id via #authority cs_derive_scoped_tenant (#1213 / RFC-002 §7.1). */
PSIONIC_SEC_UNUSED static int psionic_derive_scoped_tenant_from_http(const uint8_t master_key[32],
                                                                     const char *hdr, size_t hdr_len,
                                                                     const char *body_cache_salt,
                                                                     const char *membership_scope_id,
                                                                     int request_tier,
                                                                     int private_flag,
                                                                     PsionicTenantCtx *out) {
    if (!master_key || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (request_tier < PSIONIC_REQ_TIER_MESH) request_tier = PSIONIC_REQ_TIER_MESH;
    if (request_tier > PSIONIC_REQ_TIER_LOCAL) request_tier = PSIONIC_REQ_TIER_LOCAL;

    char auth_hdr[2048];
    char salt_hdr[1024];
    auth_hdr[0] = '\0';
    salt_hdr[0] = '\0';
    if (hdr && hdr_len > 0) {
        (void)psionic_extract_http_header(hdr, hdr_len, "Authorization", auth_hdr, sizeof(auth_hdr));
        (void)psionic_extract_http_header(hdr, hdr_len, "X-Psionic-Cache-Salt", salt_hdr, sizeof(salt_hdr));
    }
    const char *eff_salt = salt_hdr[0] ? salt_hdr : (body_cache_salt ? body_cache_salt : "");
    size_t alen = strlen(auth_hdr);
    size_t slen = strlen(eff_salt);

    uint8_t dom[256];
    size_t dlen = 0u;
    if (alen > 0u || slen > 0u) {
        out->has_explicit_tenant = 1;
        uint8_t pa[244], ps[244];
        size_t na = psionic_pack_domain_part(auth_hdr, alen, pa);
        size_t ns = psionic_pack_domain_part(eff_salt, slen, ps);
        if (na > 120u) na = psionic_pack_domain_part(auth_hdr, alen, pa); /* <=65B if >240B, else <=240B */
        if (na + ns + 1u <= sizeof(dom)) {
            if (na > 0u) { memcpy(dom + dlen, pa, na); dlen += na; }
            dom[dlen++] = '\n';
            if (ns > 0u) { memcpy(dom + dlen, ps, ns); dlen += ns; }
        } else {
            /* Condense combined domain via SHA-256 hex (65 B) when auth + salt > 255 B */
            char comb[512];
            size_t cl = 0u;
            if (na > 0u && cl + na < sizeof(comb)) { memcpy(comb + cl, pa, na); cl += na; }
            if (cl + 1u < sizeof(comb)) comb[cl++] = '\n';
            if (ns > 0u && cl + ns < sizeof(comb)) { memcpy(comb + cl, ps, ns); cl += ns; }
            coax_string cs = { comb, (int64_t)cl };
            coax_t_S_Digest dg = S_hash(cs);
            static const char k_hex[] = "0123456789abcdef";
            dom[0] = '#';
            for (size_t i = 0; i < 8u; i++) {
                uint32_t w = dg.words.e[i];
                for (size_t b = 0; b < 4u; b++) {
                    uint8_t bv = (uint8_t)(w >> (24u - b * 8u));
                    dom[1u + (i * 4u + b) * 2u + 0u] = (uint8_t)k_hex[(bv >> 4) & 0x0Fu];
                    dom[1u + (i * 4u + b) * 2u + 1u] = (uint8_t)k_hex[bv & 0x0Fu];
                }
            }
            dlen = 65u;
            psionic_secure_zero(comb, sizeof(comb));
        }
        psionic_secure_zero(pa, sizeof(pa));
        psionic_secure_zero(ps, sizeof(ps));
    }
    psionic_secure_zero(auth_hdr, sizeof(auth_hdr));
    psionic_secure_zero(salt_hdr, sizeof(salt_hdr));

    const char *sc_str = (membership_scope_id && membership_scope_id[0]) ? membership_scope_id : "default";
    size_t sc_len = strlen(sc_str);
    if (sc_len > 128u) sc_len = 128u;

    uint64_t sid_arr[1] = { 0 };
    coax_rv_u8 c_mk  = { master_key, 32 };
    coax_rv_u8 c_dom = { dom, (int64_t)dlen };
    coax_rv_u8 c_sc  = { (const uint8_t *)sc_str, (int64_t)sc_len };
    coax_v_u8  c_ek  = { out->enc_key, 32 };
    coax_v_u8  c_lk  = { out->lookup_key, 32 };
    coax_v_u64 c_sid = { sid_arr, 1 };
    int ok = cs_derive_scoped_tenant(c_mk, c_dom, c_sc, (int64_t)request_tier,
                                     private_flag ? 1 : 0, c_ek, c_lk, c_sid) ? 1 : 0;
    psionic_secure_zero(dom, sizeof(dom));
    if (!ok) {
        psionic_secure_zero(out, sizeof(*out));
        return -1;
    }
    out->salt_id = sid_arr[0];
    out->request_tier = request_tier;
    out->private_flag = private_flag ? 1 : 0;
    return 0;
}

PSIONIC_SEC_UNUSED static int psionic_l3_filename_v3(const PsionicTenantCtx *tc,
                                                     const char *membership_scope_id,
                                                     const uint8_t chain_hash32[32],
                                                     char out_name[40]) {
    if (!tc || !chain_hash32 || !out_name) return -1;
    const char *sc_str = (membership_scope_id && membership_scope_id[0]) ? membership_scope_id : "default";
    size_t sc_len = strlen(sc_str);
    if (sc_len > 128u) sc_len = 128u;
    uint8_t hex32[32];
    coax_rv_u8 c_lk = { tc->lookup_key, 32 };
    coax_rv_u8 c_sc = { (const uint8_t *)sc_str, (int64_t)sc_len };
    coax_rv_u8 c_ch = { chain_hash32, 32 };
    coax_v_u8  c_hx = { hex32, 32 };
    if (!cs_l3_filename_v3(c_lk, c_sc, (int64_t)tc->request_tier, tc->private_flag ? 1 : 0,
                           tc->salt_id, c_ch, c_hx)) {
        return -1;
    }
    memcpy(out_name, hex32, 32u);
    memcpy(out_name + 32u, ".q4e3", 6u);
    return 0;
}

PSIONIC_SEC_UNUSED static int psionic_derive_tenant_from_parts(const uint8_t master_key[32],
                                                               const char *auth_val,
                                                               const char *salt_val,
                                                               PsionicTenantCtx *out) {
    if (!master_key || !out) return -1;
    memset(out, 0, sizeof(*out));

    size_t alen = auth_val ? strlen(auth_val) : 0u;
    size_t slen = salt_val ? strlen(salt_val) : 0u;
    uint8_t dom[512];
    size_t dlen = 0u;

    if (alen > 0u || slen > 0u) {
        out->has_explicit_tenant = 1;
        uint8_t pa[244], ps[244];
        size_t na = psionic_pack_domain_part(auth_val, alen, pa);
        size_t ns = psionic_pack_domain_part(salt_val, slen, ps);
        if (na > 0u) { memcpy(dom + dlen, pa, na); dlen += na; }
        dom[dlen++] = '\n';
        if (ns > 0u) { memcpy(dom + dlen, ps, ns); dlen += ns; }
        psionic_secure_zero(pa, sizeof(pa));
        psionic_secure_zero(ps, sizeof(ps));
    }

    uint64_t sid_arr[1] = { 0 };
    coax_rv_u8 c_mk = { master_key, 32 };
    coax_rv_u8 c_dom = { dom, (int64_t)dlen };
    coax_v_u8  c_ek = { out->enc_key, 32 };
    coax_v_u64 c_sid = { sid_arr, 1 };
    int ok = cs_derive_tenant(c_mk, c_dom, c_ek, c_sid) ? 1 : 0;
    psionic_secure_zero(dom, sizeof(dom));
    if (!ok) {
        psionic_secure_zero(out, sizeof(*out));
        return -1;
    }
    out->salt_id = sid_arr[0];
    return 0;
}

PSIONIC_SEC_UNUSED static int psionic_derive_tenant_from_http(const uint8_t master_key[32],
                                                              const char *hdr, size_t hdr_len,
                                                              const char *body_cache_salt,
                                                              PsionicTenantCtx *out) {
    char auth_hdr[2048];
    char salt_hdr[1024];
    auth_hdr[0] = '\0';
    salt_hdr[0] = '\0';
    if (hdr && hdr_len > 0) {
        (void)psionic_extract_http_header(hdr, hdr_len, "Authorization", auth_hdr, sizeof(auth_hdr));
        (void)psionic_extract_http_header(hdr, hdr_len, "X-Psionic-Cache-Salt", salt_hdr, sizeof(salt_hdr));
    }
    const char *eff_salt = salt_hdr[0] ? salt_hdr : (body_cache_salt ? body_cache_salt : "");
    int rc = psionic_derive_tenant_from_parts(master_key, auth_hdr, eff_salt, out);
    psionic_secure_zero(auth_hdr, sizeof(auth_hdr));
    psionic_secure_zero(salt_hdr, sizeof(salt_hdr));
    return rc;
}

/* Streaming PSQ4ENC2 v2 snapshot sealer: encrypts `plain_buf[0..plain_bytes)` in 4096-byte
   XChaCha20-Poly1305 frames with fresh 24-byte OS CSPRNG base nonce into an atomic 0600 file. */
PSIONIC_SEC_UNUSED static int psionic_seal_buf_to_file_v2(const void *plain_buf, size_t plain_bytes,
                                                          const char *dst_path,
                                                          const uint8_t tenant_key[32],
                                                          uint64_t salt_id) {
    if (!plain_buf || plain_bytes == 0 || !dst_path || !dst_path[0] || !tenant_key) return -1;

    uint8_t base_nonce[24];
    if (psionic_csprng_bytes(base_nonce, sizeof(base_nonce)) != 0) return -1;

    uint8_t hdr80[PSIONIC_ENC_V2_HDR_BYTES];
    coax_rv_u8 c_tk = { tenant_key, 32 };
    coax_rv_u8 c_bn = { base_nonce, 24 };
    coax_v_u8  c_hd = { hdr80, (int64_t)sizeof(hdr80) };
    if (!cs_seal_header(c_tk, c_bn, (uint64_t)plain_bytes, salt_id, c_hd)) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        return -1;
    }

    char tmp_path[1536];
#ifdef _WIN32
    int pid_num = (int)GetCurrentProcessId();
#else
    int pid_num = (int)getpid();
#endif
    snprintf(tmp_path, sizeof(tmp_path), "%s.enc.tmp.%d", dst_path, pid_num);
    FILE *fp = psionic_fopen_0600_write(tmp_path);
    if (!fp) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        psionic_secure_zero(hdr80, sizeof(hdr80));
        return -1;
    }

    int ok = (fwrite(hdr80, 1, sizeof(hdr80), fp) == sizeof(hdr80)) ? 1 : 0;
    uint64_t n_chunks = cs_chunk_count_for((uint64_t)plain_bytes);
    const uint8_t *src = (const uint8_t *)plain_buf;
    uint8_t box[PSIONIC_ENC_V2_CHUNK_MAX + PSIONIC_ENC_V2_TAG_BYTES];

    for (uint64_t ci = 0; ok && ci < n_chunks; ci++) {
        size_t off = (size_t)(ci * PSIONIC_ENC_V2_CHUNK_MAX);
        size_t rem = plain_bytes - off;
        size_t clen = (rem > PSIONIC_ENC_V2_CHUNK_MAX) ? PSIONIC_ENC_V2_CHUNK_MAX : rem;
        size_t blen = clen + PSIONIC_ENC_V2_TAG_BYTES;
        coax_rv_u8 c_pl = { src + off, (int64_t)clen };
        coax_v_u8  c_bx = { box, (int64_t)blen };
        if (!cs_seal_chunk(c_tk, c_bn, (uint64_t)plain_bytes, n_chunks, ci, c_pl, c_bx)) {
            ok = 0;
            break;
        }
        if (fwrite(box, 1, blen, fp) != blen) {
            ok = 0;
            break;
        }
    }

    psionic_secure_zero(box, sizeof(box));
    psionic_secure_zero(base_nonce, sizeof(base_nonce));
    psionic_secure_zero(hdr80, sizeof(hdr80));

    if (fflush(fp) != 0) ok = 0;
    if (fclose(fp) != 0) ok = 0;
    if (!ok) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifdef _WIN32
    (void)remove(dst_path);
#endif
    if (rename(tmp_path, dst_path) != 0) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifndef _WIN32
    (void)chmod(dst_path, 0600);
#endif
    return 0;
}

/* Streaming PSQ4ENC2 v2 file-to-file sealer for multi-megabyte backend snapshots:
   reads `plain_src_path` in 4096-byte chunks and writes an atomic 0600 encrypted file. */
PSIONIC_SEC_UNUSED static int psionic_seal_file_v2(const char *plain_src_path,
                                                   const char *enc_dst_path,
                                                   const uint8_t tenant_key[32],
                                                   uint64_t salt_id) {
    if (!plain_src_path || !enc_dst_path || !tenant_key) return -1;
    FILE *in_fp = fopen(plain_src_path, "rb");
    if (!in_fp) return -1;
    if (fseek(in_fp, 0, SEEK_END) != 0) { fclose(in_fp); return -1; }
    long fsz = ftell(in_fp);
    if (fsz <= 0 || fseek(in_fp, 0, SEEK_SET) != 0) { fclose(in_fp); return -1; }
    uint64_t plain_bytes = (uint64_t)fsz;

    uint8_t base_nonce[24];
    if (psionic_csprng_bytes(base_nonce, sizeof(base_nonce)) != 0) {
        fclose(in_fp);
        return -1;
    }
    uint8_t hdr80[PSIONIC_ENC_V2_HDR_BYTES];
    coax_rv_u8 c_tk = { tenant_key, 32 };
    coax_rv_u8 c_bn = { base_nonce, 24 };
    coax_v_u8  c_hd = { hdr80, (int64_t)sizeof(hdr80) };
    if (!cs_seal_header(c_tk, c_bn, plain_bytes, salt_id, c_hd)) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        fclose(in_fp);
        return -1;
    }

    char tmp_path[1152];
#ifdef _WIN32
    int pid_num = (int)GetCurrentProcessId();
#else
    int pid_num = (int)getpid();
#endif
    snprintf(tmp_path, sizeof(tmp_path), "%s.enc.tmp.%d", enc_dst_path, pid_num);
    FILE *out_fp = psionic_fopen_0600_write(tmp_path);
    if (!out_fp) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        psionic_secure_zero(hdr80, sizeof(hdr80));
        fclose(in_fp);
        return -1;
    }

    int ok = (fwrite(hdr80, 1, sizeof(hdr80), out_fp) == sizeof(hdr80)) ? 1 : 0;
    uint64_t n_chunks = cs_chunk_count_for(plain_bytes);
    uint8_t plain_chunk[PSIONIC_ENC_V2_CHUNK_MAX];
    uint8_t box_chunk[PSIONIC_ENC_V2_CHUNK_MAX + PSIONIC_ENC_V2_TAG_BYTES];

    for (uint64_t ci = 0; ok && ci < n_chunks; ci++) {
        uint64_t off = ci * PSIONIC_ENC_V2_CHUNK_MAX;
        uint64_t rem = plain_bytes - off;
        size_t clen = (size_t)((rem > PSIONIC_ENC_V2_CHUNK_MAX) ? PSIONIC_ENC_V2_CHUNK_MAX : rem);
        if (fread(plain_chunk, 1, clen, in_fp) != clen) {
            ok = 0;
            break;
        }
        size_t blen = clen + PSIONIC_ENC_V2_TAG_BYTES;
        coax_rv_u8 c_pl = { plain_chunk, (int64_t)clen };
        coax_v_u8  c_bx = { box_chunk, (int64_t)blen };
        if (!cs_seal_chunk(c_tk, c_bn, plain_bytes, n_chunks, ci, c_pl, c_bx) ||
            fwrite(box_chunk, 1, blen, out_fp) != blen) {
            ok = 0;
            break;
        }
    }

    psionic_secure_zero(plain_chunk, sizeof(plain_chunk));
    psionic_secure_zero(box_chunk, sizeof(box_chunk));
    psionic_secure_zero(base_nonce, sizeof(base_nonce));
    psionic_secure_zero(hdr80, sizeof(hdr80));
    fclose(in_fp);

    if (fflush(out_fp) != 0) ok = 0;
    if (fclose(out_fp) != 0) ok = 0;
    if (!ok) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifdef _WIN32
    (void)remove(enc_dst_path);
#endif
    if (rename(tmp_path, enc_dst_path) != 0) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifndef _WIN32
    (void)chmod(enc_dst_path, 0600);
#endif
    return 0;
}

/* Authenticates & decrypts a PSQ4ENC2 v2 snapshot file into a caller-owned RAM buffer.
   On ANY header, size, tenant key, salt_id, or chunk Poly1305 tag mismatch, zeroizes and
   frees all partial memory and returns -1 (fail-closed, zero partial plaintext). */
PSIONIC_SEC_UNUSED static int psionic_open_file_v2_to_buf(const char *enc_path,
                                                          const uint8_t tenant_key[32],
                                                          uint64_t expected_salt_id,
                                                          uint8_t **out_plain,
                                                          size_t *out_plain_bytes) {
    if (out_plain) *out_plain = NULL;
    if (out_plain_bytes) *out_plain_bytes = 0;
    if (!enc_path || !enc_path[0] || !tenant_key || !out_plain || !out_plain_bytes) return -1;

    FILE *fp = fopen(enc_path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long fsz = ftell(fp);
    if (fsz <= (long)PSIONIC_ENC_V2_HDR_BYTES || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    uint64_t file_bytes = (uint64_t)fsz;

    uint8_t hdr80[PSIONIC_ENC_V2_HDR_BYTES];
    if (fread(hdr80, 1, sizeof(hdr80), fp) != sizeof(hdr80)) {
        fclose(fp);
        return -1;
    }

    uint64_t meta[2] = { 0, 0 };
    uint8_t base_nonce[24];
    coax_rv_u8 c_tk  = { tenant_key, 32 };
    coax_rv_u8 c_hd  = { hdr80, (int64_t)sizeof(hdr80) };
    coax_v_u64 c_mt  = { meta, 2 };
    coax_v_u8  c_bn  = { base_nonce, 24 };
    if (!cs_open_header(c_tk, expected_salt_id, c_hd, c_mt, c_bn)) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        fclose(fp);
        return -1;
    }

    uint64_t plain_bytes = meta[0];
    uint64_t n_chunks = meta[1];
    /* Guard 64-bit size arithmetic against overflow and exact file length match */
    if (plain_bytes == 0 || n_chunks == 0 || plain_bytes > (2ULL * 1024ULL * 1024ULL * 1024ULL)) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        fclose(fp);
        return -1;
    }
    uint64_t expected_file_bytes = (uint64_t)PSIONIC_ENC_V2_HDR_BYTES + plain_bytes +
                                   n_chunks * (uint64_t)PSIONIC_ENC_V2_TAG_BYTES;
    if (expected_file_bytes != file_bytes) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        fclose(fp);
        return -1;
    }

    uint8_t *plain = (uint8_t *)malloc((size_t)plain_bytes);
    if (!plain) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        fclose(fp);
        return -1;
    }

    coax_rv_u8 c_bn_ro = { base_nonce, 24 };
    uint8_t box_chunk[PSIONIC_ENC_V2_CHUNK_MAX + PSIONIC_ENC_V2_TAG_BYTES];
    int ok = 1;
    for (uint64_t ci = 0; ci < n_chunks; ci++) {
        uint64_t off = ci * PSIONIC_ENC_V2_CHUNK_MAX;
        uint64_t rem = plain_bytes - off;
        size_t clen = (size_t)((rem > PSIONIC_ENC_V2_CHUNK_MAX) ? PSIONIC_ENC_V2_CHUNK_MAX : rem);
        size_t blen = clen + PSIONIC_ENC_V2_TAG_BYTES;
        if (fread(box_chunk, 1, blen, fp) != blen) {
            ok = 0;
            break;
        }
        coax_rv_u8 c_bx = { box_chunk, (int64_t)blen };
        coax_v_u8  c_pl = { plain + (size_t)off, (int64_t)clen };
        if (!cs_open_chunk(c_tk, c_bn_ro, plain_bytes, n_chunks, ci, c_bx, c_pl)) {
            ok = 0;
            break;
        }
    }

    psionic_secure_zero(box_chunk, sizeof(box_chunk));
    psionic_secure_zero(base_nonce, sizeof(base_nonce));
    fclose(fp);

    if (!ok) {
        psionic_secure_zero(plain, (size_t)plain_bytes);
        free(plain);
        return -1;
    }
    *out_plain = plain;
    *out_plain_bytes = (size_t)plain_bytes;
    return 0;
}

/* Peeks at the first 8 bytes of `path` to determine if it has the PSQ4ENC2 header. */
PSIONIC_SEC_UNUSED static int psionic_file_has_enc_v2_magic(const char *path) {
    if (!path || !path[0]) return 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    char m[8];
    size_t n = fread(m, 1, 8, fp);
    fclose(fp);
    return (n == 8 && memcmp(m, PSIONIC_ENC_V2_MAGIC, 8) == 0) ? 1 : 0;
}

#ifdef PSIONIC_HAS_OACI_COAX
/* ---- OACI v1 (openagents.oaci.v1) Tier 1 Confidential Endpoint Host Context ---- */

typedef struct {
    int                        initialized;
    uint16_t                   default_suite_id;
    coax_t_OaciProviderConfig  cfg;
    coax_t_OaciReplayCache     replay;
    uint8_t                    kem_ortho_pub[8837];
    uint8_t                    kem_ortho_sk[128];
    uint8_t                    kem1024_pub[1600];
    uint8_t                    kem1024_dk[3200];
    uint8_t                    kem_pub[1216];
    uint8_t                    kem_dk[2432];
    uint8_t                    hw_psk_sk[32];
    uint8_t                    hw_psk_pk[65];
    uint8_t                    shrincs_pk[32];
    uint8_t                    shrincs_sk[80];
    coax_t_ShrincsState        shrincs_st;
    coax_t_SlhDsaWork          slh_ws;
    uint8_t                    sig_sk[32];
    uint8_t                    sig_pk[65];
    uint8_t                    endpoint_id_pk[32];
    uint8_t                    release_event_id[32];
    uint8_t                    binding_sig[4321];
    size_t                     binding_sig_len;
    uint8_t                    trust_sha256[32];
    int                        has_trust_sha256;
    uint8_t                    trust_binding_sig[4321];
    size_t                     trust_binding_sig_len;
    char                      *attestation_evidence_json;
    size_t                     attestation_evidence_len;
} PsionicOaciCtx;

PSIONIC_SEC_UNUSED static void psionic_hex_encode_bytes(const uint8_t *src, size_t len, char *out) {
    static const char k_hex[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[i * 2u + 0u] = k_hex[(src[i] >> 4) & 0x0Fu];
        out[i * 2u + 1u] = k_hex[src[i] & 0x0Fu];
    }
    out[len * 2u] = '\0';
}

PSIONIC_SEC_UNUSED static int psionic_hex_decode_exact(const char *hex, uint8_t *out, size_t out_len) {
    if (!hex || !out) return -1;
    if (strlen(hex) != out_len * 2u) return -1;
    for (size_t i = 0; i < out_len; i++) {
        int hi = psionic_hex_nibble(hex[i * 2u + 0u]);
        int lo = psionic_hex_nibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

PSIONIC_SEC_UNUSED static size_t psionic_b64_encode_buf(const uint8_t *in, size_t len, char *out, size_t out_cap) {
    static const char k_b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t need = ((len + 2u) / 3u) * 4u;
    if (!out || out_cap <= need) return 0u;
    size_t w = 0u;
    for (size_t i = 0; i < len; i += 3u) {
        uint32_t v = (uint32_t)in[i] << 16;
        if (i + 1u < len) v |= (uint32_t)in[i + 1u] << 8;
        if (i + 2u < len) v |= (uint32_t)in[i + 2u];
        out[w++] = k_b64[(v >> 18) & 63u];
        out[w++] = k_b64[(v >> 12) & 63u];
        out[w++] = (i + 1u < len) ? k_b64[(v >> 6) & 63u] : '=';
        out[w++] = (i + 2u < len) ? k_b64[v & 63u] : '=';
    }
    out[w] = '\0';
    return w;
}

PSIONIC_SEC_UNUSED static int psionic_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a' + 26);
    if (c >= '0' && c <= '9') return (int)(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

PSIONIC_SEC_UNUSED static int psionic_b64_decode_buf(const char *b64, size_t b64_len,
                                                     uint8_t *out, size_t out_cap, size_t *out_len) {
    if (out_len) *out_len = 0u;
    if (!b64 || !out || !out_len || (b64_len % 4u) != 0u) return -1;
    size_t w = 0u;
    for (size_t i = 0; i < b64_len; i += 4u) {
        int v0 = psionic_b64_val((unsigned char)b64[i]);
        int v1 = psionic_b64_val((unsigned char)b64[i + 1u]);
        int p2 = (b64[i + 2u] == '=');
        int p3 = (b64[i + 3u] == '=');
        int v2 = p2 ? 0 : psionic_b64_val((unsigned char)b64[i + 2u]);
        int v3 = p3 ? 0 : psionic_b64_val((unsigned char)b64[i + 3u]);
        if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0 || (p2 && !p3)) return -1;
        if ((p2 || p3) && i + 4u != b64_len) return -1;
        uint32_t tri = ((uint32_t)v0 << 18) | ((uint32_t)v1 << 12) | ((uint32_t)v2 << 6) | (uint32_t)v3;
        if (w >= out_cap) return -1;
        out[w++] = (uint8_t)((tri >> 16) & 0xFFu);
        if (!p2) {
            if (w >= out_cap) return -1;
            out[w++] = (uint8_t)((tri >> 8) & 0xFFu);
        }
        if (!p3) {
            if (w >= out_cap) return -1;
            out[w++] = (uint8_t)(tri & 0xFFu);
        }
    }
    *out_len = w;
    return 0;
}

PSIONIC_SEC_UNUSED static void psionic_oaci_destroy(PsionicOaciCtx *ctx) {
    if (!ctx) return;
    if (ctx->attestation_evidence_json) {
        free(ctx->attestation_evidence_json);
        ctx->attestation_evidence_json = NULL;
    }
    psionic_secure_zero(ctx, sizeof(*ctx));
}

/* Resolves and SHA-256 hashes a sidecar coax.trust.v1 receipt:
   - If PSIONIC_TRUST_JSON is set ("off"/"0" disables; otherwise must name a valid coax.trust.v1 file),
     reads and validates it or fails closed (-1).
   - Otherwise probes sibling <exe>.trust.json alongside the running executable; returns 1 when
     present and valid, 0 when absent, or -1 if present on disk but unreadable/corrupt. */
PSIONIC_SEC_UNUSED static int psionic_resolve_trust_json_sha256(uint8_t out_sha32[32],
                                                                char *out_path,
                                                                size_t out_path_cap) {
    if (!out_sha32) return -1;
    psionic_secure_zero(out_sha32, 32u);
    if (out_path && out_path_cap > 0) out_path[0] = '\0';

    char cand[2048];
    cand[0] = '\0';
    int explicit_env = 0;
    const char *env_p = getenv("PSIONIC_TRUST_JSON");
    if (env_p && env_p[0]) {
        if (strcmp(env_p, "off") == 0 || strcmp(env_p, "0") == 0) return 0;
        size_t elen = strlen(env_p);
        if (elen >= sizeof(cand)) return -1;
        memcpy(cand, env_p, elen + 1u);
        explicit_env = 1;
    } else {
        char exe_buf[1980];
        exe_buf[0] = '\0';
#if defined(__APPLE__)
        uint32_t bsz = (uint32_t)sizeof(exe_buf);
        if (_NSGetExecutablePath(exe_buf, &bsz) != 0) exe_buf[0] = '\0';
#elif defined(_WIN32)
        DWORD wn = GetModuleFileNameA(NULL, exe_buf, (DWORD)(sizeof(exe_buf) - 1u));
        if (wn == 0 || wn >= sizeof(exe_buf) - 1u) exe_buf[0] = '\0';
        else exe_buf[wn] = '\0';
#else
        ssize_t rn = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1u);
        if (rn > 0 && (size_t)rn < sizeof(exe_buf)) exe_buf[rn] = '\0';
        else exe_buf[0] = '\0';
#endif
        if (!exe_buf[0]) return 0;
        int sn = snprintf(cand, sizeof(cand), "%s.trust.json", exe_buf);
        if (sn <= 0 || (size_t)sn >= sizeof(cand)) return 0;
        struct stat st;
        if (stat(cand, &st) != 0) return 0;
    }

    FILE *fp = fopen(cand, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long fsz = ftell(fp);
    if (fsz <= 16 || fsz > (16L * 1024L * 1024L) || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    size_t n = (size_t)fsz;
    char *buf = (char *)malloc(n + 1u);
    if (!buf) { fclose(fp); return -1; }
    size_t rd = fread(buf, 1u, n, fp);
    int ferr = ferror(fp);
    fclose(fp);
    if (ferr || rd != n) {
        free(buf);
        return -1;
    }
    buf[n] = '\0';
    if (!strstr(buf, "\"schema\"") || !strstr(buf, "\"coax.trust.v1\"")) {
        free(buf);
        return explicit_env ? -1 : -1;
    }
    coax_string cs = { buf, (int64_t)n };
    coax_t_S_Digest dg = S_hash(cs);
    free(buf);
    if (dg.error != 0) return -1;
    for (size_t i = 0; i < 8u; i++) {
        uint32_t w = dg.words.e[i];
        out_sha32[i * 4u + 0u] = (uint8_t)(w >> 24);
        out_sha32[i * 4u + 1u] = (uint8_t)(w >> 16);
        out_sha32[i * 4u + 2u] = (uint8_t)(w >> 8);
        out_sha32[i * 4u + 3u] = (uint8_t)w;
    }
    if (out_path && out_path_cap > 0) {
        snprintf(out_path, out_path_cap, "%s", cand);
    }
    return 1;
}

PSIONIC_SEC_UNUSED static int psionic_oaci_init_ex(PsionicOaciCtx *ctx,
                                                   int local_at_level,
                                                   uint16_t default_suite_id,
                                                   const uint8_t model_merkle_root[32],
                                                   const uint8_t *lora_sha256_opt,
                                                   const uint8_t *release_event_id_opt,
                                                   const char *attestation_evidence_json_opt,
                                                   int max_tokens_limit,
                                                   int max_prompt_bound) {
    if (!ctx || !model_merkle_root) return -1;
    if (ctx->attestation_evidence_json) {
        free(ctx->attestation_evidence_json);
    }
    memset(ctx, 0, sizeof(*ctx));

    uint16_t suite = (default_suite_id == 0x0201u || default_suite_id == 0x0202u || default_suite_id == 0x0301u)
                   ? default_suite_id : 0x0301u;
    ctx->default_suite_id = suite;

    /* 1. Generate 0x0301 Orthogonal PQ KEM (X25519 + ML-KEM-1024 + HQC-256) */
    uint8_t ortho_seed[128];
    if (psionic_csprng_bytes(ortho_seed, sizeof(ortho_seed)) != 0) return -1;
    coax_rv_u8 c_oseed = { ortho_seed, 128 };
    coax_v_u8  c_opub  = { ctx->kem_ortho_pub, 8837 };
    coax_v_u8  c_osk   = { ctx->kem_ortho_sk, 128 };
    int ok_ortho = oaci_ortho_xmh_keygen(c_oseed, c_opub, c_osk) ? 1 : 0;
    psionic_secure_zero(ortho_seed, sizeof(ortho_seed));
    if (!ok_ortho) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* 2. Generate 0x0202 Hybrid ML-KEM-1024 keypair */
    uint8_t kem1024_seed[96];
    if (psionic_csprng_bytes(kem1024_seed, sizeof(kem1024_seed)) != 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    coax_rv_u8 c_s1024 = { kem1024_seed, 96 };
    coax_v_u8  c_p1024 = { ctx->kem1024_pub, 1600 };
    coax_v_u8  c_d1024 = { ctx->kem1024_dk, 3200 };
    int ok_k1024 = oaci_kem1024_keygen(c_s1024, c_p1024, c_d1024) ? 1 : 0;
    psionic_secure_zero(kem1024_seed, sizeof(kem1024_seed));
    if (!ok_k1024) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* 3. Generate 0x0201 Hybrid ML-KEM-768 keypair */
    uint8_t kem_seed[96];
    if (psionic_csprng_bytes(kem_seed, sizeof(kem_seed)) != 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    coax_rv_u8 c_seed = { kem_seed, 96 };
    coax_v_u8  c_pub  = { ctx->kem_pub, 1216 };
    coax_v_u8  c_dk   = { ctx->kem_dk, 2432 };
    int ok_kem = oaci_kem768_keygen(c_seed, c_pub, c_dk) ? 1 : 0;
    psionic_secure_zero(kem_seed, sizeof(kem_seed));
    if (!ok_kem) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* 4. Generate HW_PSK P-256 ECDH keypair (advertised & enforced when AtLevel >= 2) */
    int ok_hw = 0;
    for (int attempt = 0; attempt < 8 && !ok_hw; attempt++) {
        if (psionic_csprng_bytes(ctx->hw_psk_sk, 32u) != 0) break;
        coax_v_u8 c_hsk = { ctx->hw_psk_sk, 32 };
        coax_v_u8 c_hpk = { ctx->hw_psk_pk, 65 };
        if (p256_public_key(c_hsk, c_hpk)) ok_hw = 1;
    }
    if (!ok_hw) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* 5. Generate SHRINCS (0x02) hash-only receipt & attestation binding keypair */
    uint8_t sh_seed[48];
    if (psionic_csprng_bytes(sh_seed, sizeof(sh_seed)) != 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    coax_rv_u8 c_sh_seed = { sh_seed, 48 };
    coax_v_u8  c_sh_pk   = { ctx->shrincs_pk, 32 };
    coax_v_u8  c_sh_sk   = { ctx->shrincs_sk, 80 };
    coax_v_t_ShrincsState c_sh_st = { &ctx->shrincs_st, 1 };
    int ok_sh = (oaci_shrincs_keygen(c_sh_seed, c_sh_pk, c_sh_sk) && oaci_shrincs_state_init(c_sh_st)) ? 1 : 0;
    psionic_secure_zero(sh_seed, sizeof(sh_seed));
    if (!ok_sh) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* 6. Generate legacy P-256 (0x00) receipt keypair */
    int ok_sig = 0;
    for (int attempt = 0; attempt < 8 && !ok_sig; attempt++) {
        if (psionic_csprng_bytes(ctx->sig_sk, 32u) != 0) break;
        coax_v_u8 c_sk = { ctx->sig_sk, 32 };
        coax_v_u8 c_pk = { ctx->sig_pk, 65 };
        if (p256_public_key(c_sk, c_pk)) ok_sig = 1;
    }
    if (!ok_sig) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    coax_v_t_OaciReplayCache c_rc = { &ctx->replay, 1 };
    if (!oaci_replay_init(c_rc)) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    int eff_tier = (local_at_level >= 1 && local_at_level <= 6) ? local_at_level : 1;
    ctx->cfg.local_at_level = (int64_t)eff_tier;
    ctx->cfg.posture_intact = 1;
    memcpy(ctx->cfg.loaded_model_merkle_root.e, model_merkle_root, 32u);
    if (lora_sha256_opt) {
        ctx->cfg.has_loaded_lora = 1;
        memcpy(ctx->cfg.loaded_lora_sha256.e, lora_sha256_opt, 32u);
    } else {
        ctx->cfg.has_loaded_lora = 0;
    }
    ctx->cfg.max_tokens_limit = (int64_t)((max_tokens_limit > 0) ? max_tokens_limit : 4096);
    ctx->cfg.max_prompt_bound = (int64_t)((max_prompt_bound > 0) ? max_prompt_bound : 32768);

    const uint8_t *active_pk = (suite == 0x0301u) ? ctx->kem_ortho_pub
                             : ((suite == 0x0202u) ? ctx->kem1024_pub : ctx->kem_pub);
    int64_t active_pk_len    = (suite == 0x0301u) ? 8837
                             : ((suite == 0x0202u) ? 1600 : 1216);
    coax_rv_u8 c_act_pk = { active_pk, active_pk_len };
    coax_string cs_act  = { (const char *)active_pk, active_pk_len };
    coax_t_S_Digest dg_ep = S_hash(cs_act);
    if (dg_ep.error != 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    for (size_t i = 0; i < 8u; i++) {
        uint32_t w = dg_ep.words.e[i];
        ctx->endpoint_id_pk[i * 4u + 0u] = (uint8_t)(w >> 24);
        ctx->endpoint_id_pk[i * 4u + 1u] = (uint8_t)(w >> 16);
        ctx->endpoint_id_pk[i * 4u + 2u] = (uint8_t)(w >> 8);
        ctx->endpoint_id_pk[i * 4u + 3u] = (uint8_t)w;
    }

    if (release_event_id_opt) {
        memcpy(ctx->release_event_id, release_event_id_opt, 32u);
    } else if (psionic_csprng_bytes(ctx->release_event_id, 32u) != 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }

    /* Pre-sign openagents.att.v2 binding under SHRINCS (sig_alg = 2) */
    coax_rv_u8 c_ep_rv  = { ctx->endpoint_id_pk, 32 };
    coax_rv_u8 c_hw_rv  = { (eff_tier >= 2) ? ctx->hw_psk_pk : NULL, (eff_tier >= 2) ? 65 : 0 };
    coax_rv_u8 c_rel_rv = { ctx->release_event_id, 32 };
    coax_rv_u8 c_mmr_rv = { ctx->cfg.loaded_model_merkle_root.e, 32 };
    coax_rv_u8 c_lor_rv = { ctx->cfg.loaded_lora_sha256.e, 32 };
    coax_v_t_SlhDsaWork c_ws = { &ctx->slh_ws, 1 };
    coax_rv_u8 c_sh_sk_rv = { ctx->shrincs_sk, 80 };
    coax_v_u8  c_bsig     = { ctx->binding_sig, 4321 };
    int64_t bsig_n = oaci_sign_binding_v2_shrincs(
        c_ep_rv, c_act_pk, c_hw_rv, c_rel_rv, c_mmr_rv, c_lor_rv,
        c_ws, c_sh_st, c_sh_sk_rv, c_bsig);
    if (bsig_n <= 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    ctx->binding_sig_len = (size_t)bsig_n;

    int tr_rc = psionic_resolve_trust_json_sha256(ctx->trust_sha256, NULL, 0);
    if (tr_rc < 0) {
        psionic_oaci_destroy(ctx);
        return -1;
    }
    if (tr_rc > 0) {
        ctx->has_trust_sha256 = 1;
        coax_rv_u8 c_tr_rv  = { ctx->trust_sha256, 32 };
        coax_v_u8  c_tbsig  = { ctx->trust_binding_sig, 4321 };
        int64_t tbsig_n = oaci_sign_binding_v2_trust_shrincs(
            c_ep_rv, c_act_pk, c_hw_rv, c_rel_rv, c_mmr_rv, c_lor_rv, c_tr_rv,
            c_ws, c_sh_st, c_sh_sk_rv, c_tbsig);
        if (tbsig_n <= 0) {
            psionic_oaci_destroy(ctx);
            return -1;
        }
        ctx->trust_binding_sig_len = (size_t)tbsig_n;
    }

    if (ctx->has_trust_sha256) {
        char trust_hex[65];
        char tbsig_b64[5800];
        psionic_hex_encode_bytes(ctx->trust_sha256, 32u, trust_hex);
        if (psionic_b64_encode_buf(ctx->trust_binding_sig, ctx->trust_binding_sig_len,
                                   tbsig_b64, sizeof(tbsig_b64)) == 0u) {
            psionic_oaci_destroy(ctx);
            return -1;
        }
        const char *ev_in = (attestation_evidence_json_opt && attestation_evidence_json_opt[0])
                          ? attestation_evidence_json_opt : NULL;
        if (ev_in && !strstr(ev_in, "\"trust_sha256\"")) {
            size_t ev_len = strlen(ev_in);
            size_t end_trim = ev_len;
            while (end_trim > 0 && isspace((unsigned char)ev_in[end_trim - 1u])) end_trim--;
            if (end_trim >= 2u && ev_in[0] == '{' && ev_in[end_trim - 1u] == '}') {
                size_t inner_trim = end_trim - 1u;
                while (inner_trim > 1u && isspace((unsigned char)ev_in[inner_trim - 1u])) inner_trim--;
                int empty_obj = (inner_trim == 1u) ? 1 : 0;
                size_t cap = end_trim + 6144u;
                char *merged = (char *)malloc(cap);
                if (!merged) {
                    psionic_oaci_destroy(ctx);
                    return -1;
                }
                int wn = snprintf(merged, cap,
                    "%.*s%s\"trust_manifest_schema\":\"coax.trust.v1\","
                    "\"trust_sha256\":\"%s\","
                    "\"trust_binding_domain\":\"openagents.att.v2.trust\","
                    "\"trust_binding_sig_alg\":2,"
                    "\"trust_binding_signature_b64\":\"%s\"}",
                    (int)(end_trim - 1u), ev_in, empty_obj ? "" : ",",
                    trust_hex, tbsig_b64);
                if (wn <= 0 || (size_t)wn >= cap) {
                    free(merged);
                    psionic_oaci_destroy(ctx);
                    return -1;
                }
                ctx->attestation_evidence_json = merged;
                ctx->attestation_evidence_len = (size_t)wn;
            } else {
                ctx->attestation_evidence_json = (char *)malloc(ev_len + 1u);
                if (!ctx->attestation_evidence_json) {
                    psionic_oaci_destroy(ctx);
                    return -1;
                }
                memcpy(ctx->attestation_evidence_json, ev_in, ev_len + 1u);
                ctx->attestation_evidence_len = ev_len;
            }
        } else if (ev_in) {
            size_t ev_len = strlen(ev_in);
            ctx->attestation_evidence_json = (char *)malloc(ev_len + 1u);
            if (!ctx->attestation_evidence_json) {
                psionic_oaci_destroy(ctx);
                return -1;
            }
            memcpy(ctx->attestation_evidence_json, ev_in, ev_len + 1u);
            ctx->attestation_evidence_len = ev_len;
        } else {
            size_t cap = 6144u;
            char *auto_ev = (char *)malloc(cap);
            if (!auto_ev) {
                psionic_oaci_destroy(ctx);
                return -1;
            }
            int wn = snprintf(auto_ev, cap,
                "{\"schema\":\"openagents.att.v2.trust\","
                "\"trust_manifest_schema\":\"coax.trust.v1\","
                "\"trust_sha256\":\"%s\","
                "\"trust_binding_domain\":\"openagents.att.v2.trust\","
                "\"trust_binding_sig_alg\":2,"
                "\"trust_binding_signature_b64\":\"%s\"}",
                trust_hex, tbsig_b64);
            if (wn <= 0 || (size_t)wn >= cap) {
                free(auto_ev);
                psionic_oaci_destroy(ctx);
                return -1;
            }
            ctx->attestation_evidence_json = auto_ev;
            ctx->attestation_evidence_len = (size_t)wn;
        }
    } else if (attestation_evidence_json_opt && attestation_evidence_json_opt[0]) {
        size_t ev_len = strlen(attestation_evidence_json_opt);
        ctx->attestation_evidence_json = (char *)malloc(ev_len + 1u);
        if (!ctx->attestation_evidence_json) {
            psionic_oaci_destroy(ctx);
            return -1;
        }
        memcpy(ctx->attestation_evidence_json, attestation_evidence_json_opt, ev_len + 1u);
        ctx->attestation_evidence_len = ev_len;
    }

    ctx->initialized = 1;
    return 0;
}

PSIONIC_SEC_UNUSED static int psionic_oaci_init(PsionicOaciCtx *ctx,
                                                int local_at_level,
                                                const uint8_t model_merkle_root[32],
                                                const uint8_t *lora_sha256_opt,
                                                int max_tokens_limit,
                                                int max_prompt_bound) {
    return psionic_oaci_init_ex(ctx, local_at_level, 0x0201u,
                                model_merkle_root, lora_sha256_opt, NULL, NULL,
                                max_tokens_limit, max_prompt_bound);
}
#endif /* PSIONIC_HAS_OACI_COAX */

#endif /* PSIONIC_SERVE_RESIDENCY_ONLY */

#endif /* PSIONIC_SERVE_SECURITY_H */
