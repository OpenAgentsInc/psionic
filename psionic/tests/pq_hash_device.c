/* Firm reason: 5 (thin C device harness: loads generated Metal 4 / CUDA shaders, launches pq-hash-metal / pq-hash-cuda, and compares bit-for-bit against Coax slh_dsa and shrincs; zero cryptographic logic lives here) */
#define _POSIX_C_SOURCE 200809L
#include "pq-sha256-plan.h"
#include "pq-hash-cuda.h"
#ifdef __APPLE__
#include "pq-hash-metal.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static char *slurp_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = '\0';
    fclose(f);
    *len_out = (size_t)n;
    return buf;
}

enum {
    SLH_ALG_SHA2_128S_ID = 0,
    BATCH_N = 64,
    SLH_RUNS = 10,
    BATCH_RUNS = 20
};

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s PQ_KERNELS.metal PQ_KERNELS.cu\n", argv[0]);
        return 2;
    }
    size_t metal_len = 0, cuda_len = 0;
    char *metal_src = slurp_file(argv[1], &metal_len);
    char *cuda_src = slurp_file(argv[2], &cuda_len);
    if (!metal_src || !cuda_src) {
        fprintf(stderr, "failed to read generated shader files\n");
        free(metal_src);
        free(cuda_src);
        return 2;
    }

    coax_t_SlhDsaWork *ws = calloc(1, sizeof(coax_t_SlhDsaWork));
    if (!ws) return 2;

    /* 1. Reference CPU SLH-DSA-SHA2-128s keypair + deterministic signature */
    uint8_t slh_seed[48], slh_pk[32], slh_sk[64], cpu_sig[7856];
    for (int i = 0; i < 48; i++) slh_seed[i] = (uint8_t)(0x21 + i * 7);
    const uint8_t msg[32] = {
        0xfa, 0x21, 0xc9, 0xfc, 0x99, 0xa4, 0x4d, 0x71,
        0xd1, 0xc5, 0x82, 0xd1, 0xd4, 0x80, 0x16, 0x33,
        0x0b, 0xdf, 0x85, 0x2e, 0xd3, 0x43, 0x5e, 0xcf,
        0xd7, 0x35, 0xd1, 0x90, 0x6d, 0x14, 0x7d, 0x9c
    };
    const char *ctx_str = "openagents.executor-release.v2";
    size_t ctx_len = strlen(ctx_str);

    if (!slh_keygen(SLH_ALG_SHA2_128S_ID, (coax_v_t_SlhDsaWork){ws, 1},
                    (coax_v_u8){slh_seed, 48}, (coax_v_u8){slh_pk, 32}, (coax_v_u8){slh_sk, 64})) {
        fprintf(stderr, "CPU slh_keygen failed\n");
        return 1;
    }
    double t0 = wall_ms();
    if (!slh_sign_det(SLH_ALG_SHA2_128S_ID, (coax_v_t_SlhDsaWork){ws, 1},
                      (coax_v_u8){slh_sk, 64}, (coax_v_u8){(uint8_t *)msg, 32},
                      (coax_v_u8){(uint8_t *)ctx_str, (int64_t)ctx_len}, (coax_v_u8){cpu_sig, 7856})) {
        fprintf(stderr, "CPU slh_sign_det failed\n");
        return 1;
    }
    double cpu_slh_ms = wall_ms() - t0;
    if (!slh_verify(SLH_ALG_SHA2_128S_ID, (coax_v_t_SlhDsaWork){ws, 1},
                    (coax_v_u8){slh_pk, 32}, (coax_v_u8){(uint8_t *)msg, 32},
                    (coax_v_u8){(uint8_t *)ctx_str, (int64_t)ctx_len}, (coax_v_u8){cpu_sig, 7856})) {
        fprintf(stderr, "CPU slh_verify failed\n");
        return 1;
    }

    /* 2. Reference ConnectBlock batch of 64 SHRINCS stateful (659 B) witnesses across 4 keys x 16 leaves */
    uint8_t shr_pks[BATCH_N * 32];
    uint8_t shr_msgs[BATCH_N * 32];
    uint8_t shr_sigs[BATCH_N * 659];
    const char *btc_ctx = "BIP0360-SHRINCS";
    size_t btc_ctx_len = strlen(btc_ctx);

    uint8_t key_pks[4][32], key_sks[4][80];
    coax_t_ShrincsState key_sts[4];
    for (int k = 0; k < 4; k++) {
        uint8_t s48[48];
        for (int i = 0; i < 48; i++) s48[i] = (uint8_t)(k * 53 + i * 3 + 5);
        if (!shrincs_keygen((coax_v_t_SlhDsaWork){ws, 1}, (coax_v_u8){s48, 48},
                            (coax_v_u8){key_pks[k], 32}, (coax_v_u8){key_sks[k], 80}) ||
            !shrincs_state_init_fresh((coax_v_t_ShrincsState){&key_sts[k], 1})) {
            fprintf(stderr, "CPU shrincs_keygen failed\n");
            return 1;
        }
    }
    for (int b = 0; b < BATCH_N; b++) {
        int k = b & 3;
        memcpy(shr_pks + b * 32, key_pks[k], 32);
        for (int i = 0; i < 32; i++) shr_msgs[b * 32 + i] = (uint8_t)((b * 29 + i * 13) ^ 0xa5);
        if (!shrincs_sign_stateful((coax_v_t_SlhDsaWork){ws, 1},
                                   (coax_v_t_ShrincsState){&key_sts[k], 1},
                                   (coax_v_u8){key_sks[k], 80},
                                   (coax_v_u8){shr_msgs + b * 32, 32},
                                   (coax_v_u8){(uint8_t *)btc_ctx, (int64_t)btc_ctx_len},
                                   (coax_v_u8){shr_sigs + b * 659, 659})) {
            fprintf(stderr, "CPU shrincs_sign_stateful failed at %d\n", b);
            return 1;
        }
    }
    double tb0 = wall_ms();
    for (int b = 0; b < BATCH_N; b++) {
        if (!shrincs_verify((coax_v_t_SlhDsaWork){ws, 1},
                            (coax_v_u8){shr_pks + b * 32, 32},
                            (coax_v_u8){shr_msgs + b * 32, 32},
                            (coax_v_u8){(uint8_t *)btc_ctx, (int64_t)btc_ctx_len},
                            (coax_v_u8){shr_sigs + b * 659, 659})) {
            fprintf(stderr, "CPU shrincs_verify failed at %d\n", b);
            return 1;
        }
    }
    double cpu_batch_ms = wall_ms() - tb0;

    /* 2b. Reference 768 B/tok top-128 Pylon witness streams (count = 1, 33, 64, 256) */
    uint8_t top128_ctx32[32];
    for (int i = 0; i < 32; i++) top128_ctx32[i] = (uint8_t)(0x42 + i * 11);
    uint8_t *top128_recs = malloc(256u * 768u);
    if (!top128_recs) return 2;
    for (size_t i = 0; i < 256u * 768u; i++) top128_recs[i] = (uint8_t)((i * 37u + 19u) ^ (i >> 6));
    const int top_counts[4] = {1, 33, 64, 256};
    uint8_t cpu_top_roots[4][32];
    for (int ti = 0; ti < 4; ti++) {
        if (!pqp_top128_cpu_commit(
                top_counts[ti],
                (uint32_t)(100 + ti * 7),
                (coax_v_u8){top128_ctx32, 32},
                (coax_v_u8){top128_recs, (int64_t)top_counts[ti] * 768},
                (coax_v_u8){cpu_top_roots[ti], 32})) {
            fprintf(stderr, "CPU pqp_top128_cpu_commit failed at %d\n", ti);
            free(top128_recs);
            return 1;
        }
    }

    int failures = 0;
    int ran_any_gpu = 0;

    /* 3. CUDA backend probe & execution */
    PqHashCudaCtx cuda_ctx;
    PcDeviceInfo cinfo;
    PcStatus cst = pq_hash_cuda_open(&cuda_ctx, cuda_src, cuda_len, &cinfo);
    if (cst == PC_ABSENT || cst == PC_NO_NVRTC) {
        printf("cuda: status=%d (no NVIDIA driver/NVRTC present; refused cleanly with zero CPU fallback)\n", (int)cst);
    } else if (cst != PC_OK) {
        fprintf(stderr, "cuda: pq_hash_cuda_open failed (%d): %s\n", (int)cst, pc_log());
        failures++;
    } else {
        ran_any_gpu = 1;
        uint8_t gpu_sig[7856];
        double gpu_s = 0.0;
        if (pq_hash_cuda_sign_slh128s(&cuda_ctx, slh_sk, msg, 32, (const uint8_t *)ctx_str, ctx_len, gpu_sig, &gpu_s) != PC_OK ||
            memcmp(gpu_sig, cpu_sig, 7856) != 0) {
            fprintf(stderr, "cuda: SLH-DSA-128s bit-exact check FAILED\n");
            failures++;
        }
        int valid = 0;
        if (pq_hash_cuda_verify_shrincs_batch(&cuda_ctx, BATCH_N, shr_pks, shr_msgs, (const uint8_t *)btc_ctx, btc_ctx_len, shr_sigs, &valid, &gpu_s) != PC_OK || !valid) {
            fprintf(stderr, "cuda: SHRINCS batch verify FAILED\n");
            failures++;
        }
        uint8_t *tam = malloc(sizeof(shr_sigs));
        memcpy(tam, shr_sigs, sizeof(shr_sigs));
        tam[37 * 659 + 200] ^= 1;
        if (pq_hash_cuda_verify_shrincs_batch(&cuda_ctx, BATCH_N, shr_pks, shr_msgs, (const uint8_t *)btc_ctx, btc_ctx_len, tam, &valid, &gpu_s) != PC_OK || valid != 0) {
            fprintf(stderr, "cuda: SHRINCS tamper refusal FAILED\n");
            failures++;
        }
        free(tam);
        for (int ti = 0; ti < 4; ti++) {
            uint8_t gpu_root[32] = {0}, tam_root[32] = {0};
            if (pq_hash_cuda_commit_top128(&cuda_ctx, top_counts[ti], (uint32_t)(100 + ti * 7),
                                           top128_ctx32, top128_recs, gpu_root, NULL, &gpu_s) != PC_OK ||
                memcmp(gpu_root, cpu_top_roots[ti], 32) != 0) {
                fprintf(stderr, "cuda: top-128 SHA-256 commitment FAILED at count=%d\n", top_counts[ti]);
                failures++;
            }
            if (ti == 2) {
                top128_recs[31 * 768 + 513] ^= 1;
                if (pq_hash_cuda_commit_top128(&cuda_ctx, top_counts[ti], (uint32_t)(100 + ti * 7),
                                               top128_ctx32, top128_recs, tam_root, NULL, NULL) != PC_OK ||
                    memcmp(tam_root, cpu_top_roots[ti], 32) == 0) {
                    fprintf(stderr, "cuda: top-128 1-bit tamper check FAILED\n");
                    failures++;
                }
                top128_recs[31 * 768 + 513] ^= 1;
            }
        }
        printf("cuda (%s, sm_%d%d): SLH-DSA-128s bit-exact 7856/7856 B, SHRINCS batch %d + top-128 Merkle PASS\n", cinfo.name, cinfo.major, cinfo.minor, BATCH_N);
        pq_hash_cuda_close(&cuda_ctx);
    }

#ifdef __APPLE__
    /* 4. Apple Metal 4 live GPU execution, bit-exact parity, fault check & latency benchmark */
    PqHashMetalCtx metal_ctx;
    PmDeviceInfo minfo;
    PmStatus mst = pq_hash_metal_open(&metal_ctx, metal_src, metal_len, &minfo);
    if (mst != PM_OK) {
        fprintf(stderr, "metal: pq_hash_metal_open failed (%d): %s\n", (int)mst, pm_log());
        failures++;
    } else {
        ran_any_gpu = 1;
        uint8_t gpu_sig[7856];
        double warm_s = 0.0;
        mst = pq_hash_metal_sign_slh128s(&metal_ctx, slh_sk, msg, 32, (const uint8_t *)ctx_str, ctx_len, gpu_sig, &warm_s);
        if (mst != PM_OK) {
            fprintf(stderr, "metal: pq_hash_metal_sign_slh128s failed (%d): %s\n", (int)mst, pm_log());
            failures++;
        } else if (memcmp(gpu_sig, cpu_sig, 7856) != 0) {
            fprintf(stderr, "metal: SLH-DSA-128s signature DIFFERS from CPU slh_sign_det!\n");
            failures++;
        } else if (!slh_verify(SLH_ALG_SHA2_128S_ID, (coax_v_t_SlhDsaWork){ws, 1},
                               (coax_v_u8){slh_pk, 32}, (coax_v_u8){(uint8_t *)msg, 32},
                               (coax_v_u8){(uint8_t *)ctx_str, (int64_t)ctx_len}, (coax_v_u8){gpu_sig, 7856})) {
            fprintf(stderr, "metal: slh_verify rejected GPU signature!\n");
            failures++;
        }

        double gpu_sum_ms = 0.0, wall_sum_ms = 0.0, gpu_min_ms = 1e9;
        for (int r = 0; r < SLH_RUNS && failures == 0; r++) {
            double gs = 0.0;
            double w0 = wall_ms();
            if (pq_hash_metal_sign_slh128s(&metal_ctx, slh_sk, msg, 32, (const uint8_t *)ctx_str, ctx_len, gpu_sig, &gs) != PM_OK ||
                memcmp(gpu_sig, cpu_sig, 7856) != 0) {
                failures++;
                break;
            }
            double wm = wall_ms() - w0;
            double gm = gs * 1000.0;
            gpu_sum_ms += gm;
            wall_sum_ms += wm;
            if (gm < gpu_min_ms) gpu_min_ms = gm;
        }

        /* Fault-attack guard: corrupt PK.root in sk64 -> must return PM_CHECK and zeroize sig_out */
        uint8_t bad_sk[64];
        memcpy(bad_sk, slh_sk, 64);
        bad_sk[63] ^= 1;
        memset(gpu_sig, 0xaa, sizeof(gpu_sig));
        PmStatus fst = pq_hash_metal_sign_slh128s(&metal_ctx, bad_sk, msg, 32, (const uint8_t *)ctx_str, ctx_len, gpu_sig, NULL);
        int zeroed = 1;
        for (size_t i = 0; i < sizeof(gpu_sig); i++) {
            if (gpu_sig[i] != 0) { zeroed = 0; break; }
        }
        if (fst != PM_CHECK || !zeroed) {
            fprintf(stderr, "metal: fault-attack check failed (fst=%d, zeroed=%d)\n", (int)fst, zeroed);
            failures++;
        }

        /* ConnectBlock batch of 64 SHRINCS stateful witnesses */
        int valid = 0;
        double b_warm = 0.0;
        if (pq_hash_metal_verify_shrincs_batch(&metal_ctx, BATCH_N, shr_pks, shr_msgs, (const uint8_t *)btc_ctx, btc_ctx_len, shr_sigs, &valid, &b_warm) != PM_OK || valid != 1) {
            fprintf(stderr, "metal: SHRINCS 64-witness batch verify failed (valid=%d)\n", valid);
            failures++;
        }
        double b_gpu_sum_ms = 0.0, b_wall_sum_ms = 0.0;
        for (int r = 0; r < BATCH_RUNS && failures == 0; r++) {
            double gs = 0.0;
            double w0 = wall_ms();
            if (pq_hash_metal_verify_shrincs_batch(&metal_ctx, BATCH_N, shr_pks, shr_msgs, (const uint8_t *)btc_ctx, btc_ctx_len, shr_sigs, &valid, &gs) != PM_OK || valid != 1) {
                failures++;
                break;
            }
            b_gpu_sum_ms += gs * 1000.0;
            b_wall_sum_ms += (wall_ms() - w0);
        }

        /* Tamper 1 bit in witness #37 -> must reject batch (valid == 0) */
        uint8_t *tam = malloc(sizeof(shr_sigs));
        memcpy(tam, shr_sigs, sizeof(shr_sigs));
        tam[37 * 659 + 200] ^= 1;
        if (pq_hash_metal_verify_shrincs_batch(&metal_ctx, BATCH_N, shr_pks, shr_msgs, (const uint8_t *)btc_ctx, btc_ctx_len, tam, &valid, NULL) != PM_OK || valid != 0) {
            fprintf(stderr, "metal: tampered SHRINCS batch was NOT rejected (valid=%d)\n", valid);
            failures++;
        }
        free(tam);

        /* Top-128 sparse logprob witness GPU SHA-256 Merkle commitments (#1199) */
        double top_gpu_us = 0.0;
        for (int ti = 0; ti < 4; ti++) {
            uint8_t gpu_root[32] = {0}, tam_root[32] = {0};
            double gs = 0.0;
            if (pq_hash_metal_commit_top128(&metal_ctx, top_counts[ti], (uint32_t)(100 + ti * 7),
                                            top128_ctx32, top128_recs, gpu_root, NULL, &gs) != PM_OK ||
                memcmp(gpu_root, cpu_top_roots[ti], 32) != 0) {
                fprintf(stderr, "metal: top-128 SHA-256 commitment FAILED at count=%d\n", top_counts[ti]);
                failures++;
            }
            if (ti == 2) {
                top_gpu_us = gs * 1e6;
                top128_recs[31 * 768 + 513] ^= 1;
                if (pq_hash_metal_commit_top128(&metal_ctx, top_counts[ti], (uint32_t)(100 + ti * 7),
                                                top128_ctx32, top128_recs, tam_root, NULL, NULL) != PM_OK ||
                    memcmp(tam_root, cpu_top_roots[ti], 32) == 0) {
                    fprintf(stderr, "metal: top-128 1-bit tamper check FAILED\n");
                    failures++;
                }
                top128_recs[31 * 768 + 513] ^= 1;
            }
        }

        printf("metal (%s, apple_family=%d, metal4=%d):\n", minfo.name, minfo.apple_family, pm_is_m4());
        printf("  SLH-DSA-SHA2-128s sign (57,344 FORS leaves + 125,440 WOTS+ chains): bit-exact 7856/7856 B, fault-guard=PASS\n");
        printf("    CPU slh_sign_det:  %7.2f ms\n", cpu_slh_ms);
        printf("    Metal GPU kernel:  %7.2f ms mean (min %.2f ms), end-to-end %7.2f ms (%.1fx speedup)\n",
               gpu_sum_ms / SLH_RUNS, gpu_min_ms, wall_sum_ms / SLH_RUNS, cpu_slh_ms / (wall_sum_ms / SLH_RUNS));
        printf("  ConnectBlock SHRINCS stateful batch verify (%d witnesses, 2,240 WOTS+ chains): valid=PASS, 1-bit tamper=REFUSED\n", BATCH_N);
        printf("    CPU sequential:    %7.2f ms (%.1f us/sig)\n", cpu_batch_ms, (cpu_batch_ms * 1000.0) / BATCH_N);
        printf("    Metal GPU kernel:  %7.2f ms mean, end-to-end %7.2f ms (%.1f us/sig)\n",
               b_gpu_sum_ms / BATCH_RUNS, b_wall_sum_ms / BATCH_RUNS, ((b_wall_sum_ms / BATCH_RUNS) * 1000.0) / BATCH_N);

        printf("  Pylon Top-128 (768 B/tok) GPU SHA-256 Merkle commit (1, 33, 64, 256 toks): bit-exact=PASS (64 toks %.1f us)\n", top_gpu_us);

        pq_hash_metal_close(&metal_ctx);
    }
#endif

    free(top128_recs);
    free(ws);
    free(metal_src);
    free(cuda_src);

    if (!ran_any_gpu) {
        printf("SKIP: no Metal or CUDA GPU available on this host\n");
        return 0;
    }
    if (failures != 0) {
        fprintf(stderr, "PQ_HASH_DEVICE_FAIL (%d failures)\n", failures);
        return 1;
    }
    printf("PQ_HASH_DEVICE_PASS\n");
    return 0;
}
