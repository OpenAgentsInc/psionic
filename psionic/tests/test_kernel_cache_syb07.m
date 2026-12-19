/* Firm reason: 5 (native Objective-C/C11 hardware & mock-PJRT integration harness for
   SYB-07 psionic#1286: links metal-host.m, tpu-host.c, and compiled #authority
   cache-security.coax + memory-budget.coax to verify cold-vs-warm MTLBinaryArchive
   speedup, 0-ULP GPU output identity, tamper/truncation/wrong-arch/driver-bump
   rejection, <8 GiB 1-worker compile throttle, and 4-process atomic cache races). */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "metal-host.h"
#include "tpu-host.h"
#include "syb07_coax.h"

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            fprintf(stderr, "FAIL %s:%d: %s (pm_log=%s pt_log=%s)\n",                   \
                    __FILE__, __LINE__, #cond, pm_log(), pt_log());                     \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

static double mono_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec * 1e-6;
}

static char *slurp_file(const char *path, size_t *out_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return NULL;
    }
    size_t n = (size_t)st.st_size;
    char *buf = (char *)malloc(n + 1);
    if (!buf) {
        close(fd);
        return NULL;
    }
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, buf + got, n - got);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(fd);
    if (got != n) {
        free(buf);
        return NULL;
    }
    buf[n] = '\0';
    if (out_len) *out_len = n;
    return buf;
}

static int write_exact_file(const char *path, const void *data, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    const uint8_t *p = (const uint8_t *)data;
    size_t wr = 0;
    while (wr < len) {
        ssize_t w = write(fd, p + wr, len - wr);
        if (w < 0) { if (errno == EINTR) continue; close(fd); return -1; }
        wr += (size_t)w;
    }
    if (fsync(fd) != 0 || close(fd) != 0) return -1;
    return 0;
}

static int find_single_pskc(const char *dir_path, const char *prefix, char *out_path, size_t cap, int *out_tmp_cnt) {
    if (out_tmp_cnt) *out_tmp_cnt = 0;
    out_path[0] = '\0';
    DIR *d = opendir(dir_path);
    if (!d) return 0;
    int count = 0;
    size_t pfx_len = strlen(prefix);
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (strstr(ent->d_name, ".tmp.") != NULL || strstr(ent->d_name, ".open.") != NULL ||
            strstr(ent->d_name, ".raw.") != NULL) {
            if (out_tmp_cnt) (*out_tmp_cnt)++;
            continue;
        }
        size_t nl = strlen(ent->d_name);
        if (nl > 5 && strcmp(ent->d_name + nl - 5, ".pskc") == 0 &&
            strncmp(ent->d_name, prefix, pfx_len) == 0) {
            snprintf(out_path, cap, "%s/%s", dir_path, ent->d_name);
            count++;
        }
    }
    closedir(d);
    return count;
}

static int extract_metal_kernels(const char *src, char names[][64], int max_names) {
    int cnt = 0;
    const char *p = src;
    while (cnt < max_names && (p = strstr(p, "kernel void ")) != NULL) {
        p += 12;
        while (*p == ' ' || *p == '\t') p++;
        int k = 0;
        while ((p[k] >= 'a' && p[k] <= 'z') || (p[k] >= 'A' && p[k] <= 'Z') ||
               (p[k] >= '0' && p[k] <= '9') || p[k] == '_') {
            if (k < 63) names[cnt][k] = p[k];
            k++;
        }
        if (k > 0) {
            names[cnt][k < 63 ? k : 63] = '\0';
            cnt++;
        }
        p += k;
    }
    return cnt;
}

/* Self-contained test kernel using exact Coax metal-compute ABI:
   buffer(0): { uint64_t items; uint64_t in_addr; uint64_t in_cnt; uint64_t out_addr; uint64_t out_cnt; }
   buffer(1): { atomic_uint failed_checks; atomic_uint line; } */
static const char *k_dispatch_msl_tail =
    "\nstruct Syb07Args { ulong n; device const float *x; ulong x_n; device float *y; ulong y_n; };\n"
    "kernel void syb07_fma_parity(constant Syb07Args &a [[buffer(0)]],\n"
    "                             device uint *errs [[buffer(1)]],\n"
    "                             uint tid [[thread_position_in_grid]]) {\n"
    "    if ((ulong)tid >= a.n) return;\n"
    "    errs[0] = 0u; errs[1] = 0u;\n"
    "    float v = a.x[tid];\n"
    "    a.y[tid] = fma(v, 1.75f, -0.625f) + (float)(tid & 15u) * 0.125f;\n"
    "}\n";

static int run_metal_compile_and_dispatch(const char *combined_src, size_t combined_len,
                                          const char *const *knames, int n_kernels,
                                          uint32_t out_bits[256], double *out_pso_ms,
                                          double *out_total_ms, int *out_hit) {
    PmDeviceInfo info;
    if (pm_open(&info) != PM_OK) return -1;

    double t0 = mono_ms();
    PmModule mod = NULL;
    double lib_s = 0.0;
    if (pm_compile_fast(combined_src, combined_len, "syb07-suite", &mod, &lib_s) != PM_OK) {
        fprintf(stderr, "pm_compile_fast failed: %s\n", pm_log());
        return -2;
    }
    double t_pso0 = mono_ms();
    PmKernel *ks = (PmKernel *)calloc((size_t)n_kernels, sizeof(PmKernel));
    if (!ks) { pm_unload(mod); return -3; }
    if (pm_kernels_batch(mod, knames, n_kernels, ks) != PM_OK) {
        fprintf(stderr, "pm_kernels_batch failed: %s\n", pm_log());
        free(ks);
        pm_unload(mod);
        return -4;
    }
    double t1 = mono_ms();
    if (out_pso_ms) *out_pso_ms = t1 - t_pso0;
    if (out_total_ms) *out_total_ms = t1 - t0;
    if (out_hit) *out_hit = pm_last_kernel_cache_hit();

    /* Dispatch the last kernel (`syb07_fma_parity`) and capture exact IEEE-754 output bits. */
    PmKernel k_test = ks[n_kernels - 1];
    PmBuffer b_in = NULL, b_out = NULL;
    if (pm_alloc(256u * sizeof(float), &b_in) != PM_OK ||
        pm_alloc(256u * sizeof(float), &b_out) != PM_OK) {
        if (b_in) pm_free(b_in);
        if (b_out) pm_free(b_out);
        for (int i = 0; i < n_kernels; i++) pm_kernel_free(ks[i]);
        free(ks);
        pm_unload(mod);
        return -5;
    }
    float *in_ptr = (float *)pm_contents(b_in);
    for (int i = 0; i < 256; i++) {
        in_ptr[i] = (float)(i - 128) * 0.03125f + 0.5f;
    }
    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) return -6;
    PmArg args[2];
    memset(args, 0, sizeof args);
    args[0].kind = PM_ARG_VIEW; args[0].buffer = b_in;  args[0].offset = 0; args[0].count = 256;
    args[1].kind = PM_ARG_VIEW; args[1].buffer = b_out; args[1].offset = 0; args[1].count = 256;
    if (pm_launch(batch, k_test, 256, 1, 64, args, 2) != PM_OK) return -7;
    double gpu_s = 0.0;
    if (pm_wait(batch, &gpu_s) != PM_OK) return -8;

    memcpy(out_bits, pm_contents(b_out), 256u * sizeof(uint32_t));
    pm_free(b_in);
    pm_free(b_out);
    for (int i = 0; i < n_kernels; i++) pm_kernel_free(ks[i]);
    free(ks);
    pm_unload(mod);
    return 0;
}

static char *build_combined_shader(const char *metal_path, size_t *out_len,
                                   char name_storage[][64], const char **name_ptrs,
                                   int *out_kcount) {
    size_t base_len = 0;
    char *base_src = slurp_file(metal_path, &base_len);
    if (!base_src) return NULL;
    size_t tail_len = strlen(k_dispatch_msl_tail);
    char *combined = (char *)malloc(base_len + tail_len + 64);
    if (!combined) { free(base_src); return NULL; }
    memcpy(combined, base_src, base_len);
    memcpy(combined + base_len, k_dispatch_msl_tail, tail_len + 1);
    free(base_src);

    int n = extract_metal_kernels(combined, name_storage, 64);
    for (int i = 0; i < n; i++) name_ptrs[i] = name_storage[i];
    *out_len = base_len + tail_len;
    *out_kcount = n;
    return combined;
}

/* Child worker mode for clean cross-process cold/warm timing and 4-way race test. */
static int child_worker_main(const char *metal_path, const char *cache_dir, const char *result_file) {
    setenv("PSIONIC_KERNEL_CACHE", "1", 1);
    setenv("PSIONIC_KERNEL_CACHE_DIR", cache_dir, 1);
    unsetenv("PSIONIC_NO_SHADER_CACHE");

    char kstorage[64][64];
    const char *kptrs[64];
    size_t clen = 0;
    int kcnt = 0;
    char *csrc = build_combined_shader(metal_path, &clen, kstorage, kptrs, &kcnt);
    CHECK(csrc != NULL && kcnt >= 2);

    uint32_t bits[256] = {0};
    double pso_ms = 0.0, total_ms = 0.0;
    int hit = -1;
    int rc = run_metal_compile_and_dispatch(csrc, clen, kptrs, kcnt, bits, &pso_ms, &total_ms, &hit);
    free(csrc);
    CHECK(rc == 0);

    if (result_file && result_file[0]) {
        FILE *fp = fopen(result_file, "wb");
        CHECK(fp != NULL);
        CHECK(fwrite(&hit, sizeof hit, 1, fp) == 1);
        CHECK(fwrite(&pso_ms, sizeof pso_ms, 1, fp) == 1);
        CHECK(fwrite(&total_ms, sizeof total_ms, 1, fp) == 1);
        CHECK(fwrite(bits, sizeof(uint32_t), 256, fp) == 256);
        CHECK(fclose(fp) == 0);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 5 && strcmp(argv[1], "--worker") == 0) {
        return child_worker_main(argv[2], argv[3], argv[4]);
    }
    if (argc != 4) {
        fprintf(stderr, "usage: %s <decision-metal.metal> <libmock_pjrt.dylib> <work-tmp-dir>\n", argv[0]);
        return 2;
    }
    const char *metal_path = argv[1];
    const char *mock_pjrt  = argv[2];
    const char *tmp_root   = argv[3];

    PmDeviceInfo dev_info;
    if (pm_open(&dev_info) == PM_ABSENT) {
        printf("SKIP: no Metal device present\n");
        return 0;
    }

    /* 1. Verify #authority memory-budget.coax & low-RAM (< 8 GiB) 1-worker compile throttle. */
    {
        const int64_t GIB = 1073741824LL;
        coax_t_MbCompilePlan p_lo = mb_plan_compile_workers(8 * GIB - 1, 0, 0, true, 8);
        coax_t_MbCompilePlan p_hi = mb_plan_compile_workers(8 * GIB, 0, 0, true, 8);
        CHECK(p_lo.ok && p_lo.workers == 1 && p_lo.low_ram_throttled && p_lo.purge_arenas);
        CHECK(p_hi.ok && p_hi.workers == 8 && !p_hi.low_ram_throttled && !p_hi.purge_arenas);

        char thr_dir[512];
        snprintf(thr_dir, sizeof thr_dir, "%s/throttle-cache", tmp_root);
        setenv("PSIONIC_KERNEL_CACHE", "0", 1);
        setenv("PSIONIC_COMPILE_WORKERS", "6", 1);
        setenv("PSIONIC_HOST_HEADROOM_BYTES", "4294967296", 1); /* 4 GiB < 8 GiB */

        char kstorage[64][64];
        const char *kptrs[64];
        size_t clen = 0;
        int kcnt = 0;
        char *csrc = build_combined_shader(metal_path, &clen, kstorage, kptrs, &kcnt);
        CHECK(csrc != NULL && kcnt >= 5);

        uint32_t ref_bits[256] = {0};
        double pso_ms = 0.0, tot_ms = 0.0;
        int hit = -1;
        /* Compile 2 kernels with PSIONIC_KERNEL_CACHE=0 under <8 GiB headroom -> workers forced to 1! */
        const char *two_names[2] = { kptrs[0], kptrs[kcnt - 1] };
        CHECK(run_metal_compile_and_dispatch(csrc, clen, two_names, 2, ref_bits, &pso_ms, &tot_ms, &hit) == 0);
        CHECK(hit == 0);
        CHECK(pm_last_compile_workers() == 1);

        /* Raise headroom to 16 GiB (>= 8 GiB) -> honors PSIONIC_COMPILE_WORKERS=6! */
        setenv("PSIONIC_HOST_HEADROOM_BYTES", "17179869184", 1);
        uint32_t hi_bits[256] = {0};
        CHECK(run_metal_compile_and_dispatch(csrc, clen, two_names, 2, hi_bits, &pso_ms, &tot_ms, &hit) == 0);
        CHECK(pm_last_compile_workers() == 6);
        CHECK(memcmp(ref_bits, hi_bits, sizeof ref_bits) == 0);

        unsetenv("PSIONIC_COMPILE_WORKERS");
        unsetenv("PSIONIC_HOST_HEADROOM_BYTES");
        free(csrc);
    }

    /* 2. Cross-process cold miss vs warm hit benchmark + 0-ULP identity + mode 0700 + #authority header check. */
    uint32_t cold_bits[256] = {0}, warm_bits[256] = {0}, nocache_bits[256] = {0};
    double cold_pso_ms = 0.0, cold_tot_ms = 0.0;
    double warm_pso_ms = 0.0, warm_tot_ms = 0.0;
    char bench_dir[512], cold_res[512], warm_res[512];
    snprintf(bench_dir, sizeof bench_dir, "%s/bench-cache", tmp_root);
    snprintf(cold_res, sizeof cold_res, "%s/cold.bin", tmp_root);
    snprintf(warm_res, sizeof warm_res, "%s/warm.bin", tmp_root);

    /* Uncached reference output for 0-ULP check */
    {
        setenv("PSIONIC_KERNEL_CACHE", "0", 1);
        char kstorage[64][64];
        const char *kptrs[64];
        size_t clen = 0;
        int kcnt = 0;
        char *csrc = build_combined_shader(metal_path, &clen, kstorage, kptrs, &kcnt);
        CHECK(csrc != NULL);
        int hit = -1;
        CHECK(run_metal_compile_and_dispatch(csrc, clen, kptrs, kcnt, nocache_bits, NULL, NULL, &hit) == 0);
        CHECK(hit == 0);
        free(csrc);
    }

    /* Run #1: Fresh OS process targeting empty bench_dir (cold miss) */
    {
        pid_t pid = fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            execl(argv[0], argv[0], "--worker", metal_path, bench_dir, cold_res, (char *)NULL);
            _exit(127);
        }
        int status = 0;
        CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);

        int cold_hit = -1;
        FILE *fp = fopen(cold_res, "rb");
        CHECK(fp != NULL);
        CHECK(fread(&cold_hit, sizeof cold_hit, 1, fp) == 1);
        CHECK(fread(&cold_pso_ms, sizeof cold_pso_ms, 1, fp) == 1);
        CHECK(fread(&cold_tot_ms, sizeof cold_tot_ms, 1, fp) == 1);
        CHECK(fread(cold_bits, sizeof(uint32_t), 256, fp) == 256);
        fclose(fp);
        CHECK(cold_hit == 0);
        CHECK(memcmp(cold_bits, nocache_bits, sizeof cold_bits) == 0);
    }

    /* Verify mode 0700 on created cache dir AND verify .pskc directly with #authority cache-security.coax! */
    char pskc_path[640];
    int tmp_left = -1;
    CHECK(find_single_pskc(bench_dir, "metal-", pskc_path, sizeof pskc_path, &tmp_left) == 1);
    CHECK(tmp_left == 0);
    {
        struct stat dst;
        CHECK(stat(bench_dir, &dst) == 0 && (dst.st_mode & 0777) == 0700);

        size_t flen = 0;
        uint8_t *fbytes = (uint8_t *)slurp_file(pskc_path, &flen);
        CHECK(fbytes != NULL && flen > 136u);
        CHECK(memcmp(fbytes, "PSKCACH1", 8) == 0);
        uint32_t arch_code = (uint32_t)fbytes[20] | ((uint32_t)fbytes[21] << 8) |
                             ((uint32_t)fbytes[22] << 16) | ((uint32_t)fbytes[23] << 24);
        uint64_t drv_stamp = 0;
        for (int i = 0; i < 8; i++) drv_stamp |= ((uint64_t)fbytes[24 + i]) << (i * 8);
        const uint8_t *key32 = fbytes + 40;
        const uint8_t *psha32 = fbytes + 72;
        size_t plen = flen - 136u;
        CHECK(cs_kcache_verify_entry(2, 3, arch_code, drv_stamp,
                                     (coax_rv_u8){key32, 32},
                                     (coax_rv_u8){fbytes, 136},
                                     (uint64_t)plen,
                                     (coax_rv_u8){psha32, 32}) == true);
        free(fbytes);
    }

    /* Run #2: Second fresh OS process targeting populated bench_dir (warm hit) */
    {
        pid_t pid = fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            execl(argv[0], argv[0], "--worker", metal_path, bench_dir, warm_res, (char *)NULL);
            _exit(127);
        }
        int status = 0;
        CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);

        int warm_hit = -1;
        FILE *fp = fopen(warm_res, "rb");
        CHECK(fp != NULL);
        CHECK(fread(&warm_hit, sizeof warm_hit, 1, fp) == 1);
        CHECK(fread(&warm_pso_ms, sizeof warm_pso_ms, 1, fp) == 1);
        CHECK(fread(&warm_tot_ms, sizeof warm_tot_ms, 1, fp) == 1);
        CHECK(fread(warm_bits, sizeof(uint32_t), 256, fp) == 256);
        fclose(fp);
        CHECK(warm_hit == 1);
        /* 0-ULP bit-exact identity against fresh uncached compilation! */
        CHECK(memcmp(warm_bits, nocache_bits, sizeof warm_bits) == 0);
        printf("[SYB-07 Metal] cold_pso_ms=%.2f warm_pso_ms=%.2f (%.1f%% reduction) | cold_total_ms=%.2f warm_total_ms=%.2f\n",
               cold_pso_ms, warm_pso_ms,
               cold_pso_ms > 0.0 ? (100.0 * (cold_pso_ms - warm_pso_ms) / cold_pso_ms) : 0.0,
               cold_tot_ms, warm_tot_ms);
        CHECK(warm_pso_ms <= 0.5 * cold_pso_ms);
        CHECK(warm_tot_ms <= 0.5 * cold_tot_ms);
    }

    /* 3. Tamper, Truncation, Wrong-Arch, and Driver-Bump rejection -> clean fallback to fresh compile! */
    {
        setenv("PSIONIC_KERNEL_CACHE", "1", 1);
        setenv("PSIONIC_KERNEL_CACHE_DIR", bench_dir, 1);

        char kstorage[64][64];
        const char *kptrs[64];
        size_t clen = 0;
        int kcnt = 0;
        char *csrc = build_combined_shader(metal_path, &clen, kstorage, kptrs, &kcnt);
        CHECK(csrc != NULL);

        size_t orig_len = 0;
        uint8_t *orig_blob = (uint8_t *)slurp_file(pskc_path, &orig_len);
        CHECK(orig_blob != NULL && orig_len > 200u);

        /* (a) 1-bit payload tamper */
        uint8_t *tampered = (uint8_t *)malloc(orig_len);
        CHECK(tampered != NULL);
        memcpy(tampered, orig_blob, orig_len);
        tampered[150] ^= 0x01u;
        CHECK(write_exact_file(pskc_path, tampered, orig_len) == 0);
        uint32_t out_b[256] = {0};
        int hit = -1;
        CHECK(run_metal_compile_and_dispatch(csrc, clen, kptrs, kcnt, out_b, NULL, NULL, &hit) == 0);
        CHECK(hit == 0 && memcmp(out_b, nocache_bits, sizeof out_b) == 0);

        /* (b) Truncated blob (-37 bytes) */
        CHECK(write_exact_file(pskc_path, orig_blob, orig_len - 37u) == 0);
        hit = -1;
        CHECK(run_metal_compile_and_dispatch(csrc, clen, kptrs, kcnt, out_b, NULL, NULL, &hit) == 0);
        CHECK(hit == 0 && memcmp(out_b, nocache_bits, sizeof out_b) == 0);

        /* (c) Forged valid-HMAC header with wrong arch_code (99) */
        uint64_t drv_stamp = 0;
        for (int i = 0; i < 8; i++) drv_stamp |= ((uint64_t)orig_blob[24 + i]) << (i * 8);
        memcpy(tampered, orig_blob, orig_len);
        CHECK(cs_kcache_seal_header(2, 3, 99u, drv_stamp, (uint64_t)(orig_len - 136u),
                                    (coax_rv_u8){orig_blob + 40, 32},
                                    (coax_rv_u8){orig_blob + 72, 32},
                                    (coax_v_u8){tampered, 136}) == true);
        CHECK(write_exact_file(pskc_path, tampered, orig_len) == 0);
        hit = -1;
        CHECK(run_metal_compile_and_dispatch(csrc, clen, kptrs, kcnt, out_b, NULL, NULL, &hit) == 0);
        CHECK(hit == 0 && memcmp(out_b, nocache_bits, sizeof out_b) == 0);

        /* (d) Forged valid-HMAC header with bumped driver_stamp (+1) */
        uint32_t orig_arch = (uint32_t)orig_blob[20] | ((uint32_t)orig_blob[21] << 8) |
                             ((uint32_t)orig_blob[22] << 16) | ((uint32_t)orig_blob[23] << 24);
        memcpy(tampered, orig_blob, orig_len);
        CHECK(cs_kcache_seal_header(2, 3, orig_arch, drv_stamp + 1ULL, (uint64_t)(orig_len - 136u),
                                    (coax_rv_u8){orig_blob + 40, 32},
                                    (coax_rv_u8){orig_blob + 72, 32},
                                    (coax_v_u8){tampered, 136}) == true);
        CHECK(write_exact_file(pskc_path, tampered, orig_len) == 0);
        hit = -1;
        CHECK(run_metal_compile_and_dispatch(csrc, clen, kptrs, kcnt, out_b, NULL, NULL, &hit) == 0);
        CHECK(hit == 0 && memcmp(out_b, nocache_bits, sizeof out_b) == 0);

        /* Subsequent run after auto-heal must be a clean warm hit! */
        hit = -1;
        CHECK(run_metal_compile_and_dispatch(csrc, clen, kptrs, kcnt, out_b, NULL, NULL, &hit) == 0);
        CHECK(hit == 1 && memcmp(out_b, nocache_bits, sizeof out_b) == 0);

        free(tampered);
        free(orig_blob);
        free(csrc);
    }

    /* 4. 4-process parallel startup race on a brand-new empty PSIONIC_KERNEL_CACHE_DIR! */
    {
        char race_dir[512];
        snprintf(race_dir, sizeof race_dir, "%s/race4-cache", tmp_root);
        int gate_pipe[2];
        CHECK(pipe(gate_pipe) == 0);

        pid_t pids[4];
        char res_files[4][512];
        for (int i = 0; i < 4; i++) {
            snprintf(res_files[i], sizeof res_files[i], "%s/race_%d.bin", tmp_root, i);
            pid_t p = fork();
            CHECK(p >= 0);
            if (p == 0) {
                close(gate_pipe[1]);
                char go = 0;
                (void)read(gate_pipe[0], &go, 1);
                close(gate_pipe[0]);
                execl(argv[0], argv[0], "--worker", metal_path, race_dir, res_files[i], (char *)NULL);
                _exit(127);
            }
            pids[i] = p;
        }
        close(gate_pipe[0]);
        /* Release all 4 processes simultaneously! */
        CHECK(write(gate_pipe[1], "GGGG", 4) == 4);
        close(gate_pipe[1]);

        for (int i = 0; i < 4; i++) {
            int st = 0;
            CHECK(waitpid(pids[i], &st, 0) == pids[i] && WIFEXITED(st) && WEXITSTATUS(st) == 0);
            int r_hit = -1;
            double r_pso = 0.0, r_tot = 0.0;
            uint32_t r_bits[256] = {0};
            FILE *fp = fopen(res_files[i], "rb");
            CHECK(fp != NULL);
            CHECK(fread(&r_hit, sizeof r_hit, 1, fp) == 1);
            CHECK(fread(&r_pso, sizeof r_pso, 1, fp) == 1);
            CHECK(fread(&r_tot, sizeof r_tot, 1, fp) == 1);
            CHECK(fread(r_bits, sizeof(uint32_t), 256, fp) == 256);
            fclose(fp);
            CHECK(memcmp(r_bits, nocache_bits, sizeof r_bits) == 0);
        }
        char race_pskc[640];
        int leftover_tmp = -1;
        CHECK(find_single_pskc(race_dir, "metal-", race_pskc, sizeof race_pskc, &leftover_tmp) == 1);
        CHECK(leftover_tmp == 0);
        printf("[SYB-07 Concurrency] 4 parallel startups on empty cache dir completed: 0 crashes, 0 corrupt reads, 0 temp leaks\n");
    }

    /* 5. Cloud TPU PJRT (tpu-host.c + mock_pjrt) persistent PSKCACH1 cache & ABI-bump invalidation! */
    {
        char tpu_dir[512];
        snprintf(tpu_dir, sizeof tpu_dir, "%s/tpu-cache", tmp_root);
        setenv("OA_LIBTPU_PATH", mock_pjrt, 1);
        setenv("PSIONIC_KERNEL_CACHE", "1", 1);
        setenv("PSIONIC_KERNEL_CACHE_DIR", tpu_dir, 1);
        setenv("PSIONIC_TPU_ABI_FINGERPRINT", "libtpu_v1_0_build_100", 1);

        static const char *k_mlir =
            "module @syb07_smoke {\n"
            "  func.func public @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {\n"
            "    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>\n"
            "    return %0 : tensor<4xf32>\n"
            "  }\n"
            "}\n";

        PtDeviceInfo tinfo;
        CHECK(pt_open(&tinfo) == PT_OK);
        PtExecutable ex1 = NULL;
        double cs1 = 0.0;
        CHECK(pt_compile_mlir(k_mlir, strlen(k_mlir), NULL, 0, &ex1, &cs1) == PT_OK);
        CHECK(pt_last_kernel_cache_hit() == 0);
        CHECK(pt_executable_destroy(ex1) == PT_OK);
        CHECK(pt_close() == PT_OK);

        char tpu_pskc[640];
        int tpu_tmp = -1;
        CHECK(find_single_pskc(tpu_dir, "tpu-", tpu_pskc, sizeof tpu_pskc, &tpu_tmp) == 1 && tpu_tmp == 0);

        /* Warm restart -> DeserializeAndLoad hit! */
        CHECK(pt_open(&tinfo) == PT_OK);
        PtExecutable ex2 = NULL;
        CHECK(pt_compile_mlir(k_mlir, strlen(k_mlir), NULL, 0, &ex2, &cs1) == PT_OK);
        CHECK(pt_last_kernel_cache_hit() == 1);

        float ha[4] = {1.25f, -3.5f, 7.0f, 0.5f};
        float hb[4] = {0.75f, 4.5f, -2.0f, 1.5f};
        float hgot[4] = {0};
        int64_t dims[1] = {4};
        PtBuffer ba = NULL, bb = NULL, bout = NULL;
        CHECK(pt_upload_buffer(0, ha, PJRT_Buffer_Type_F32, dims, 1, &ba) == PT_OK);
        CHECK(pt_upload_buffer(0, hb, PJRT_Buffer_Type_F32, dims, 1, &bb) == PT_OK);
        PtBuffer args0[2] = {ba, bb};
        PtBuffer const *alists[1] = {args0};
        PtBuffer outs0[1] = {NULL};
        PtBuffer *olists[1] = {outs0};
        CHECK(pt_execute(ex2, 1, 2, alists, 1, olists, NULL, 0, 1, NULL) == PT_OK);
        bout = outs0[0];
        CHECK(pt_download_buffer(bout, hgot, sizeof hgot) == PT_OK);
        CHECK(hgot[0] == 2.0f && hgot[1] == 1.0f && hgot[2] == 5.0f && hgot[3] == 2.0f);
        CHECK(pt_buffer_destroy(bout) == PT_OK);
        CHECK(pt_buffer_destroy(ba) == PT_OK);
        CHECK(pt_buffer_destroy(bb) == PT_OK);
        CHECK(pt_executable_destroy(ex2) == PT_OK);

        /* ABI fingerprint bump -> cache invalidated cleanly! */
        setenv("PSIONIC_TPU_ABI_FINGERPRINT", "libtpu_v1_1_build_101", 1);
        setenv("PSIONIC_HOST_HEADROOM_BYTES", "4294967296", 1);
        PtExecutable ex3 = NULL;
        CHECK(pt_compile_mlir(k_mlir, strlen(k_mlir), NULL, 0, &ex3, &cs1) == PT_OK);
        CHECK(pt_last_kernel_cache_hit() == 0);
        CHECK(pt_last_compile_workers() == 1);
        CHECK(pt_executable_destroy(ex3) == PT_OK);
        CHECK(pt_close() == PT_OK);

        unsetenv("PSIONIC_HOST_HEADROOM_BYTES");
        unsetenv("PSIONIC_TPU_ABI_FINGERPRINT");
        printf("[SYB-07 TPU PJRT] cold->warm DeserializeAndLoad hit, 0-ULP execute, ABI-bump invalidation, and <8 GiB 1-worker throttle verified\n");
    }

    /* 6. PBD-07 (psionic#1291): Bounded 120s fail-open manifest.lock timeout & I/O watchdog! */
    {
        CHECK(cs_kcache_clamp_timeout_ms(0) == 120000);
        CHECK(cs_kcache_clamp_timeout_ms(-5) == 120000);
        CHECK(cs_kcache_clamp_timeout_ms(500) == 500);
        CHECK(cs_kcache_clamp_timeout_ms(700000) == 600000);
        int64_t slp_val = -1;
        coax_v_s64 slp_s = { &slp_val, 1 };
        CHECK(cs_kcache_lock_step(1, 0, 500, 0, slp_s) == 1 && slp_val == 1);
        CHECK(cs_kcache_lock_step(1, 495, 500, 5, slp_s) == 1 && slp_val == 5);
        CHECK(cs_kcache_lock_step(1, 500, 500, 5, slp_s) == 2 && slp_val == 0);
        CHECK(cs_kcache_lock_step(3, 0, 120000, 0, slp_s) == 2 && slp_val == 0);

        char kstorage[64][64];
        const char *kptrs[64];
        size_t clen = 0;
        int kcnt = 0;
        char *csrc = build_combined_shader(metal_path, &clen, kstorage, kptrs, &kcnt);
        CHECK(csrc != NULL && kcnt >= 2);
        const char *two_names[2] = { kptrs[0], kptrs[kcnt - 1] };

        char lock_dir[512], lock_file[576];
        snprintf(lock_dir, sizeof lock_dir, "%s/pbd07-locked-cache", tmp_root);
        CHECK(mkdir(lock_dir, 0700) == 0);
        snprintf(lock_file, sizeof lock_file, "%s/manifest.lock", lock_dir);

        int rdy_pipe[2], rel_pipe[2];
        CHECK(pipe(rdy_pipe) == 0 && pipe(rel_pipe) == 0);
        pid_t holder = fork();
        CHECK(holder >= 0);
        if (holder == 0) {
            close(rdy_pipe[0]);
            close(rel_pipe[1]);
            int lfd = open(lock_file, O_RDWR | O_CREAT, 0600);
            if (lfd < 0 || flock(lfd, LOCK_EX | LOCK_NB) != 0) _exit(2);
            if (write(rdy_pipe[1], "L", 1) != 1) _exit(3);
            close(rdy_pipe[1]);
            char ch = 0;
            (void)read(rel_pipe[0], &ch, 1);
            (void)flock(lfd, LOCK_UN);
            close(lfd);
            close(rel_pipe[0]);
            _exit(0);
        }
        close(rdy_pipe[1]);
        close(rel_pipe[0]);
        char lch = 0;
        CHECK(read(rdy_pipe[0], &lch, 1) == 1 && lch == 'L');
        close(rdy_pipe[0]);

        setenv("PSIONIC_KERNEL_CACHE", "1", 1);
        setenv("PSIONIC_KERNEL_CACHE_DIR", lock_dir, 1);
        setenv("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", "500", 1);

        int pm_fb0 = pm_cache_timeout_fallbacks();
        uint32_t lock_bits[256] = {0};
        double l_pso_ms = 0.0, l_tot_ms = 0.0;
        int l_hit = -1;
        double tw0 = mono_ms();
        CHECK(run_metal_compile_and_dispatch(csrc, clen, two_names, 2, lock_bits, &l_pso_ms, &l_tot_ms, &l_hit) == 0);
        double pm_lock_ms = mono_ms() - tw0;
        CHECK(l_hit == 0);
        CHECK(memcmp(lock_bits, nocache_bits, sizeof lock_bits) == 0);
        CHECK(pm_cache_timeout_fallbacks() - pm_fb0 == 1);
        CHECK(pm_lock_ms >= 450.0 && pm_lock_ms < 1000.0);

        static const char *k_tpu_mlir =
            "module @pbd07_lock {\n"
            "  func.func public @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {\n"
            "    %0 = stablehlo.add %arg0, %arg1 : tensor<4xf32>\n"
            "    return %0 : tensor<4xf32>\n"
            "  }\n"
            "}\n";
        setenv("OA_LIBTPU_PATH", mock_pjrt, 1);
        PtDeviceInfo tinfo;
        CHECK(pt_open(&tinfo) == PT_OK);
        int pt_fb0 = pt_cache_timeout_fallbacks();
        PtExecutable tex = NULL;
        double tcs = 0.0;
        double t_tpu0 = mono_ms();
        CHECK(pt_compile_mlir(k_tpu_mlir, strlen(k_tpu_mlir), NULL, 0, &tex, &tcs) == PT_OK);
        double pt_lock_ms = mono_ms() - t_tpu0;
        CHECK(pt_last_kernel_cache_hit() == 0);
        CHECK(pt_cache_timeout_fallbacks() - pt_fb0 == 1);
        CHECK(pt_lock_ms >= 450.0 && pt_lock_ms < 1000.0);
        CHECK(pt_executable_destroy(tex) == PT_OK);
        CHECK(pt_close() == PT_OK);

        CHECK(write(rel_pipe[1], "U", 1) == 1);
        close(rel_pipe[1]);
        int hst = 0;
        CHECK(waitpid(holder, &hst, 0) == holder && WIFEXITED(hst) && WEXITSTATUS(hst) == 0);

        /* Immediate fail-open on read-only directory (EACCES/EROFS path) with 0 stall! */
        char ro_dir[512];
        snprintf(ro_dir, sizeof ro_dir, "%s/pbd07-readonly-cache", tmp_root);
        CHECK(mkdir(ro_dir, 0500) == 0);
        setenv("PSIONIC_KERNEL_CACHE_DIR", ro_dir, 1);
        setenv("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", "5000", 1);

        int pm_fb1 = pm_cache_timeout_fallbacks();
        double tro0 = mono_ms();
        CHECK(run_metal_compile_and_dispatch(csrc, clen, two_names, 2, lock_bits, &l_pso_ms, &l_tot_ms, &l_hit) == 0);
        double pm_ro_ms = mono_ms() - tro0;
        CHECK(pm_cache_timeout_fallbacks() - pm_fb1 == 1);
        CHECK(pm_ro_ms < 400.0);
        CHECK(chmod(ro_dir, 0700) == 0);
        unsetenv("PSIONIC_KERNEL_CACHE_TIMEOUT_MS");
        free(csrc);

        printf("[PBD-07 Watchdog] manifest.lock 500ms timeout fail-open: Metal=%.1f ms (fallbacks=+1), TPU=%.1f ms (fallbacks=+1), RO-dir=%.1f ms\n",
               pm_lock_ms, pt_lock_ms, pm_ro_ms);
    }

    printf("ALL SYB-07 KERNEL CACHE & LOW-RAM THROTTLE CHECKS PASSED\n");
    return 0;
}
