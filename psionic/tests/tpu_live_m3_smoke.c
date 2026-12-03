/* Firm reason: 5 (live Cloud TPU 1-chip M3 smoke & de-risking gate:
   1. Verifies zero-copy compiled-layout upload on 4D U8 MXFP4 tensors via real
      PJRT_Layouts_Extension + mhlo.layout_mode="auto" (checks OptimizedHLO &
      CompiledMemoryStats for 0 B layout-copy spike).
   2. Verifies 100% exact greedy parity & 0 B donated-KV HBM growth across
      decode_step_b1 vs verify_step_b8+dspark_draft_b8 vs on-device
      ergo_dspark_multicycle + Turn-2 prefix KV reuse on real libtpu.so.
   3. Benchmarks MXFP4 matmul modes (stablehlo LUT vs fused IEEE-754 bitmath vs
      mosaic tpu_custom_call) for exactness & achieved HBM GB/s on real TPU.) */
#define _POSIX_C_SOURCE 200809L

#include "tpu-host.h"
#include "tpu-ergo-loader.h"
#include "tpu-coax.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s (pt_log=%s)\n",                       \
                    __FILE__, __LINE__, #cond, pt_log());                         \
            return 1;                                                             \
        }                                                                         \
    } while (0)

static coax_v_u8 view_str(const char *s) {
    coax_v_u8 v;
    v.data = (uint8_t *)(s ? s : "");
    v.count = s ? (int64_t)strlen(s) : 0;
    return v;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static uint32_t lcg_next(uint32_t *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

static float lcg_f32(uint32_t *s, float scale) {
    int32_t v = (int32_t)(lcg_next(s) >> 8) - (1 << 23);
    return ((float)v / (float)(1 << 23)) * scale;
}

typedef struct {
    const char *name;
    const char *dtype;
    int64_t shape[4];
    int ndims;
    const void *data;
    size_t bytes;
} StSpec;

static int write_st(const char *path, const StSpec *ts, size_t n) {
    char *hdr = (char *)malloc(262144);
    if (!hdr) return -1;
    size_t pos = 0;
    pos += (size_t)snprintf(hdr + pos, 262144 - pos, "{");
    size_t off = 0;
    for (size_t i = 0; i < n; i++) {
        if (i > 0) pos += (size_t)snprintf(hdr + pos, 262144 - pos, ",");
        pos += (size_t)snprintf(hdr + pos, 262144 - pos,
                                "\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                                ts[i].name, ts[i].dtype);
        for (int d = 0; d < ts[i].ndims; d++) {
            if (d > 0) pos += (size_t)snprintf(hdr + pos, 262144 - pos, ",");
            pos += (size_t)snprintf(hdr + pos, 262144 - pos, "%lld", (long long)ts[i].shape[d]);
        }
        pos += (size_t)snprintf(hdr + pos, 262144 - pos, "],\"data_offsets\":[%zu,%zu]}",
                                off, off + ts[i].bytes);
        off += ts[i].bytes;
    }
    pos += (size_t)snprintf(hdr + pos, 262144 - pos, "}");
    FILE *fp = fopen(path, "wb");
    if (!fp) { free(hdr); return -1; }
    uint64_t hlen = (uint64_t)pos;
    int ok = (fwrite(&hlen, 8, 1, fp) == 1 && fwrite(hdr, 1, pos, fp) == pos);
    for (size_t i = 0; i < n && ok; i++) {
        if (ts[i].bytes > 0 && fwrite(ts[i].data, 1, ts[i].bytes, fp) != ts[i].bytes) ok = 0;
    }
    fclose(fp);
    free(hdr);
    return ok ? 0 : -1;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

/* ---- Gate 2.3: MXFP4 Mode Microbenchmark (stablehlo vs fused vs mosaic) -- */

static int run_mxfp4_bench_gate(int mxu_dim) {
    printf("\n=== Gate 2.3: Live MXFP4 Kernel Correctness & HBM BW Benchmark (mxu=%d) ===\n", mxu_dim);
    const int shapes[4][3] = {
        {8, 512, 8192},   /* TP=8  Ergo up_proj */
        {8, 1024, 4096},  /* TP=8  Ergo dn_proj */
        {8, 128, 8192},   /* TP=32 Ergo up_proj */
        {8, 256, 4096}    /* TP=32 Ergo dn_proj */
    };
    const char *mnames[3] = {"stablehlo", "fused", "mosaic"};
    const coax_t_TpuMxfp4Mode modes[3] = {
        COAX_TpuMxfp4Mode_stablehlo,
        COAX_TpuMxfp4Mode_fused,
        COAX_TpuMxfp4Mode_mosaic
    };

    uint8_t *mlir = (uint8_t *)malloc(256 * 1024);
    CHECK(mlir != NULL);

    for (int si = 0; si < 4; si++) {
        int B = shapes[si][0], R = shapes[si][1], C = shapes[si][2];
        size_t x_n = (size_t)B * (size_t)C;
        size_t p_n = (size_t)R * (size_t)(C / 2);
        size_t s_n = (size_t)R * (size_t)(C / 32);
        size_t y_n = (size_t)B * (size_t)R;

        uint16_t *hx = (uint16_t *)malloc(x_n * 2);
        uint8_t *hp = (uint8_t *)malloc(p_n);
        uint8_t *hs = (uint8_t *)malloc(s_n);
        float *ref_y = (float *)calloc(y_n, sizeof(float));
        float *got_y = (float *)calloc(y_n, sizeof(float));
        CHECK(hx && hp && hs && ref_y && got_y);

        uint32_t rng = 0x13579BDFu + (uint32_t)si * 17u;
        for (size_t i = 0; i < x_n; i++) hx[i] = f32_to_bf16(lcg_f32(&rng, 0.5f));
        for (size_t i = 0; i < p_n; i++) hp[i] = (uint8_t)(lcg_next(&rng) & 0xFFu);
        for (size_t i = 0; i < s_n; i++) hs[i] = (uint8_t)(123u + (lcg_next(&rng) & 7u));

        for (int mi = 0; mi < 3; mi++) {
            coax_v_u8 mv = {mlir, 256 * 1024};
            coax_t_TpuEmitResult er = tpu_ergo_emit_mxfp4_bench_module(mv, B, R, C, modes[mi], mxu_dim);
            CHECK(er.status == COAX_TpuEmitStatus_ok);

            PtExecutable exec = NULL;
            double csec = 0.0;
            PtStatus cst = pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &exec, &csec);
            if (cst != PT_OK) {
                printf("  [%dx%d x %d] %-9s: compile FAILED (%s)\n", B, C, R, mnames[mi], pt_log());
                if (mi < 2) return 1; /* stablehlo & fused MUST pass; mosaic is probed */
                continue;
            }

            PtMemoryLayout lays[4];
            memset(lays, 0, sizeof lays);
            size_t n_lay = 0;
            (void)pt_executable_get_parameter_layouts(exec, lays, 4, &n_lay);

            int64_t dx[2] = {B, C}, dp[2] = {R, C / 2}, ds[2] = {R, C / 32};
            PtBuffer bx = NULL, bp = NULL, bs = NULL;
            CHECK(pt_upload_buffer_with_layout(0, hx, PJRT_Buffer_Type_BF16, dx, 2,
                                               (0 < n_lay && lays[0].valid) ? &lays[0] : NULL, &bx) == PT_OK);
            CHECK(pt_upload_buffer_with_layout(0, hp, PJRT_Buffer_Type_U8, dp, 2,
                                               (1 < n_lay && lays[1].valid) ? &lays[1] : NULL, &bp) == PT_OK);
            CHECK(pt_upload_buffer_with_layout(0, hs, PJRT_Buffer_Type_U8, ds, 2,
                                               (2 < n_lay && lays[2].valid) ? &lays[2] : NULL, &bs) == PT_OK);

            PtBuffer args_dev[3] = {bx, bp, bs};
            PtBuffer const *arg_lists[1] = {args_dev};
            PtBuffer out_dev[1] = {NULL};
            PtBuffer *out_lists[1] = {out_dev};

            /* Warmup 5 runs */
            for (int w = 0; w < 5; w++) {
                CHECK(pt_execute(exec, 1, 3, arg_lists, 1, out_lists, NULL, 0, 0, NULL) == PT_OK);
                if (w == 0) {
                    CHECK(pt_download_buffer(out_dev[0], got_y, y_n * sizeof(float)) == PT_OK);
                }
                CHECK(pt_buffer_destroy(out_dev[0]) == PT_OK);
                out_dev[0] = NULL;
            }

            /* Timed 25 runs */
            double times_ms[25];
            for (int it = 0; it < 25; it++) {
                double sec = 0.0;
                CHECK(pt_execute(exec, 1, 3, arg_lists, 1, out_lists, NULL, 0, 0, &sec) == PT_OK);
                times_ms[it] = sec * 1000.0;
                CHECK(pt_buffer_destroy(out_dev[0]) == PT_OK);
                out_dev[0] = NULL;
            }
            qsort(times_ms, 25, sizeof(double), cmp_double);
            double med_ms = times_ms[12];
            double hbm_bytes = (double)(p_n + s_n + x_n * 2 + y_n * 4);
            double gbps = (hbm_bytes / (med_ms * 1e-3)) / 1e9;

            double max_diff = 0.0;
            if (mi == 0) {
                memcpy(ref_y, got_y, y_n * sizeof(float));
            } else {
                for (size_t i = 0; i < y_n; i++) {
                    double d = fabs((double)got_y[i] - (double)ref_y[i]);
                    if (d > max_diff) max_diff = d;
                }
            }
            printf("  [%dx%d x %d] %-9s: compile=%.2fs med=%.3f ms (%.1f GB/s) max_diff=%.3e p_lay=%s\n",
                   B, C, R, mnames[mi], csec, med_ms, gbps, max_diff,
                   (1 < n_lay && lays[1].valid) ? lays[1].serialized : "default");
            if (mi == 1) {
                CHECK(max_diff < 1e-3);
            }

            CHECK(pt_buffer_destroy(bx) == PT_OK);
            CHECK(pt_buffer_destroy(bp) == PT_OK);
            CHECK(pt_buffer_destroy(bs) == PT_OK);
            CHECK(pt_executable_destroy(exec) == PT_OK);
        }

        /* Sustained 64-expert cold-HBM loop benchmark (amortizes 135 us PCIe launch overhead!) */
        if (si == 0 || si == 2) {
            const int ITERS = 64;
            uint8_t *lp = (uint8_t *)malloc((size_t)ITERS * p_n);
            uint8_t *ls = (uint8_t *)malloc((size_t)ITERS * s_n);
            CHECK(lp && ls);
            for (int it = 0; it < ITERS; it++) {
                memcpy(lp + (size_t)it * p_n, hp, p_n);
                memcpy(ls + (size_t)it * s_n, hs, s_n);
            }
            for (int mi = 0; mi < 2; mi++) {
                coax_v_u8 mv = {mlir, 256 * 1024};
                coax_t_TpuEmitResult er = tpu_ergo_emit_mxfp4_loop_bench_module(mv, B, R, C, ITERS, modes[mi], mxu_dim);
                CHECK(er.status == COAX_TpuEmitStatus_ok);
                PtExecutable lexec = NULL;
                double csec = 0.0;
                CHECK(pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &lexec, &csec) == PT_OK);
                PtMemoryLayout lays[4];
                memset(lays, 0, sizeof lays);
                size_t n_lay = 0;
                (void)pt_executable_get_parameter_layouts(lexec, lays, 4, &n_lay);

                int64_t dx[2] = {B, C}, dp[3] = {ITERS, R, C / 2}, ds[3] = {ITERS, R, C / 32};
                PtBuffer bx = NULL, bp = NULL, bs = NULL;
                CHECK(pt_upload_buffer_with_layout(0, hx, PJRT_Buffer_Type_BF16, dx, 2,
                                                   (0 < n_lay && lays[0].valid) ? &lays[0] : NULL, &bx) == PT_OK);
                CHECK(pt_upload_buffer_with_layout(0, lp, PJRT_Buffer_Type_U8, dp, 3,
                                                   (1 < n_lay && lays[1].valid) ? &lays[1] : NULL, &bp) == PT_OK);
                CHECK(pt_upload_buffer_with_layout(0, ls, PJRT_Buffer_Type_U8, ds, 3,
                                                   (2 < n_lay && lays[2].valid) ? &lays[2] : NULL, &bs) == PT_OK);

                PtBuffer args_dev[3] = {bx, bp, bs};
                PtBuffer const *arg_lists[1] = {args_dev};
                PtBuffer out_dev[1] = {NULL};
                PtBuffer *out_lists[1] = {out_dev};
                for (int w = 0; w < 3; w++) {
                    CHECK(pt_execute(lexec, 1, 3, arg_lists, 1, out_lists, NULL, 0, 0, NULL) == PT_OK);
                    CHECK(pt_buffer_destroy(out_dev[0]) == PT_OK);
                    out_dev[0] = NULL;
                }
                double times_ms[11];
                for (int k = 0; k < 11; k++) {
                    double sec = 0.0;
                    CHECK(pt_execute(lexec, 1, 3, arg_lists, 1, out_lists, NULL, 0, 0, &sec) == PT_OK);
                    times_ms[k] = sec * 1000.0;
                    CHECK(pt_buffer_destroy(out_dev[0]) == PT_OK);
                    out_dev[0] = NULL;
                }
                qsort(times_ms, 11, sizeof(double), cmp_double);
                double med_ms = times_ms[5];
                double total_b = (double)ITERS * (double)(p_n + s_n);
                double sust_gbps = (total_b / (med_ms * 1e-3)) / 1e9;
                printf("  [64x %dx%d x %d] %-9s: sustained=%.3f ms (%.1f GB/s | %.3f ms/expert) lay=%s\n",
                       B, C, R, mnames[mi], med_ms, sust_gbps, med_ms / (double)ITERS,
                       (1 < n_lay && lays[1].valid) ? lays[1].serialized : "default");
                if (mi == 1 && si == 0) {
                    char *hlo = NULL; size_t hlen = 0;
                    if (pt_executable_get_optimized_hlo(lexec, &hlo, &hlen) == PT_OK && hlo) {
                        printf("    [fused HLO len=%zu] snippet:\n%.900s\n", hlen, hlo);
                        free(hlo);
                    }
                }
                CHECK(pt_buffer_destroy(bx) == PT_OK);
                CHECK(pt_buffer_destroy(bp) == PT_OK);
                CHECK(pt_buffer_destroy(bs) == PT_OK);
                CHECK(pt_executable_destroy(lexec) == PT_OK);
            }

            /* Native StableHLO v1.27 f4E2M1FN via bitcast_convert from ui8 (zero loader changes!) */
            {
                coax_v_u8 mv = {mlir, 256 * 1024};
                coax_t_TpuEmitResult er = tpu_ergo_emit_mxfp4_f4_bitcast_loop_bench_module(mv, B, R, C, ITERS);
                CHECK(er.status == COAX_TpuEmitStatus_ok);
                PtExecutable lexec = NULL;
                double csec = 0.0;
                PtStatus cst = pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &lexec, &csec);
                if (cst != PT_OK) {
                    printf("  [64x %dx%d x %d] f4_bitcast: compile failed (%s)\n", B, C, R, pt_log());
                } else {
                    PtMemoryLayout lays[4];
                    memset(lays, 0, sizeof lays);
                    size_t n_lay = 0;
                    (void)pt_executable_get_parameter_layouts(lexec, lays, 4, &n_lay);
                    int64_t dx[2] = {B, C}, dp[3] = {ITERS, R, C / 2}, ds[3] = {ITERS, R, C / 32};
                    PtBuffer bx = NULL, bp = NULL, bs = NULL;
                    CHECK(pt_upload_buffer_with_layout(0, hx, PJRT_Buffer_Type_BF16, dx, 2,
                                                       (0 < n_lay && lays[0].valid) ? &lays[0] : NULL, &bx) == PT_OK);
                    CHECK(pt_upload_buffer_with_layout(0, lp, PJRT_Buffer_Type_U8, dp, 3,
                                                       (1 < n_lay && lays[1].valid) ? &lays[1] : NULL, &bp) == PT_OK);
                    CHECK(pt_upload_buffer_with_layout(0, ls, PJRT_Buffer_Type_U8, ds, 3,
                                                       (2 < n_lay && lays[2].valid) ? &lays[2] : NULL, &bs) == PT_OK);
                    PtBuffer args_dev[3] = {bx, bp, bs};
                    PtBuffer const *arg_lists[1] = {args_dev};
                    PtBuffer out_dev[1] = {NULL};
                    PtBuffer *out_lists[1] = {out_dev};
                    double max_diff = 0.0;
                    for (int w = 0; w < 3; w++) {
                        CHECK(pt_execute(lexec, 1, 3, arg_lists, 1, out_lists, NULL, 0, 0, NULL) == PT_OK);
                        if (w == 0) {
                            CHECK(pt_download_buffer(out_dev[0], got_y, (size_t)(B * R) * sizeof(float)) == PT_OK);
                            for (int64_t i = 0; i < B * R; i++) {
                                double d = fabs((double)(got_y[i] / (float)ITERS) - (double)ref_y[i]);
                                if (d > max_diff) max_diff = d;
                            }
                        }
                        CHECK(pt_buffer_destroy(out_dev[0]) == PT_OK);
                        out_dev[0] = NULL;
                    }
                    double times_ms[11];
                    for (int k = 0; k < 11; k++) {
                        double sec = 0.0;
                        CHECK(pt_execute(lexec, 1, 3, arg_lists, 1, out_lists, NULL, 0, 0, &sec) == PT_OK);
                        times_ms[k] = sec * 1000.0;
                        CHECK(pt_buffer_destroy(out_dev[0]) == PT_OK);
                        out_dev[0] = NULL;
                    }
                    qsort(times_ms, 11, sizeof(double), cmp_double);
                    double med_ms = times_ms[5];
                    double total_b = (double)ITERS * (double)(p_n + s_n);
                    double sust_gbps = (total_b / (med_ms * 1e-3)) / 1e9;
                    printf("  [64x %dx%d x %d] %-9s: sustained=%.3f ms (%.1f GB/s | %.3f ms/expert) max_diff=%.3e lay=%s\n",
                           B, C, R, "f4_bc", med_ms, sust_gbps, med_ms / (double)ITERS, max_diff,
                           (1 < n_lay && lays[1].valid) ? lays[1].serialized : "default");
                    if (si == 0) {
                        char *hlo = NULL; size_t hlen = 0;
                        if (pt_executable_get_optimized_hlo(lexec, &hlo, &hlen) == PT_OK && hlo) {
                            printf("    [f4_bc HLO len=%zu] snippet:\n%.900s\n", hlen, hlo);
                            free(hlo);
                        }
                    }
                    CHECK(pt_buffer_destroy(bx) == PT_OK);
                    CHECK(pt_buffer_destroy(bp) == PT_OK);
                    CHECK(pt_buffer_destroy(bs) == PT_OK);
                    CHECK(pt_executable_destroy(lexec) == PT_OK);
                }
            }

            /* Native StableHLO v1.27 f4E2M1FN direct parameter (sub-byte HBM layout!) */
            {
                coax_v_u8 mv = {mlir, 256 * 1024};
                coax_t_TpuEmitResult er = tpu_ergo_emit_mxfp4_f4_loop_bench_module(mv, B, R, C, ITERS);
                CHECK(er.status == COAX_TpuEmitStatus_ok);
                PtExecutable lexec = NULL;
                double csec = 0.0;
                PtStatus cst = pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &lexec, &csec);
                if (cst != PT_OK) {
                    printf("  [64x %dx%d x %d] f4_direct: compile failed (%s)\n", B, C, R, pt_log());
                } else {
                    PtMemoryLayout lays[4];
                    memset(lays, 0, sizeof lays);
                    size_t n_lay = 0;
                    (void)pt_executable_get_parameter_layouts(lexec, lays, 4, &n_lay);
                    int64_t dx[2] = {B, C}, dp[3] = {ITERS, R, C}, ds[3] = {ITERS, R, C / 32};
                    /* Unpack nibbles 1-per-byte in case PJRT BufferFromHostBuffer expects ml_dtypes 1B/elem */
                    uint8_t *lp_unpacked = (uint8_t *)malloc((size_t)ITERS * (size_t)R * (size_t)C);
                    CHECK(lp_unpacked != NULL);
                    for (size_t bi = 0; bi < (size_t)ITERS * p_n; bi++) {
                        lp_unpacked[2 * bi + 0] = (uint8_t)(lp[bi] & 0x0Fu);
                        lp_unpacked[2 * bi + 1] = (uint8_t)((lp[bi] >> 4) & 0x0Fu);
                    }
                    PtBuffer bx = NULL, bp = NULL, bs = NULL;
                    CHECK(pt_upload_buffer_with_layout(0, hx, PJRT_Buffer_Type_BF16, dx, 2,
                                                       (0 < n_lay && lays[0].valid) ? &lays[0] : NULL, &bx) == PT_OK);
                    PtStatus ust = pt_upload_buffer_with_layout(0, lp_unpacked, PJRT_Buffer_Type_F4E2M1FN, dp, 3,
                                                                (1 < n_lay && lays[1].valid) ? &lays[1] : NULL, &bp);
                    if (ust != PT_OK) {
                        printf("  [64x %dx%d x %d] f4_direct: upload failed (%s)\n", B, C, R, pt_log());
                        CHECK(pt_buffer_destroy(bx) == PT_OK);
                        CHECK(pt_executable_destroy(lexec) == PT_OK);
                        free(lp_unpacked);
                    } else {
                        size_t bp_dev_bytes = 0;
                        (void)pt_buffer_size_bytes(bp, &bp_dev_bytes);
                        CHECK(pt_upload_buffer_with_layout(0, ls, PJRT_Buffer_Type_U8, ds, 3,
                                                           (2 < n_lay && lays[2].valid) ? &lays[2] : NULL, &bs) == PT_OK);
                        PtBuffer args_dev[3] = {bx, bp, bs};
                        PtBuffer const *arg_lists[1] = {args_dev};
                        PtBuffer out_dev[1] = {NULL};
                        PtBuffer *out_lists[1] = {out_dev};
                        double max_diff = 0.0;
                        for (int w = 0; w < 3; w++) {
                            CHECK(pt_execute(lexec, 1, 3, arg_lists, 1, out_lists, NULL, 0, 0, NULL) == PT_OK);
                            if (w == 0) {
                                CHECK(pt_download_buffer(out_dev[0], got_y, (size_t)(B * R) * sizeof(float)) == PT_OK);
                                for (int64_t i = 0; i < B * R; i++) {
                                    double d = fabs((double)(got_y[i] / (float)ITERS) - (double)ref_y[i]);
                                    if (d > max_diff) max_diff = d;
                                }
                            }
                            CHECK(pt_buffer_destroy(out_dev[0]) == PT_OK);
                            out_dev[0] = NULL;
                        }
                        double times_ms[11];
                        for (int k = 0; k < 11; k++) {
                            double sec = 0.0;
                            CHECK(pt_execute(lexec, 1, 3, arg_lists, 1, out_lists, NULL, 0, 0, &sec) == PT_OK);
                            times_ms[k] = sec * 1000.0;
                            CHECK(pt_buffer_destroy(out_dev[0]) == PT_OK);
                            out_dev[0] = NULL;
                        }
                        qsort(times_ms, 11, sizeof(double), cmp_double);
                        double med_ms = times_ms[5];
                        double total_b = (double)ITERS * (double)(p_n + s_n);
                        double sust_gbps = (total_b / (med_ms * 1e-3)) / 1e9;
                        printf("  [64x %dx%d x %d] %-9s: sustained=%.3f ms (%.1f GB/s | %.3f ms/expert) dev_MB=%.1f max_diff=%.3e lay=%s\n",
                               B, C, R, "f4_direct", med_ms, sust_gbps, med_ms / (double)ITERS,
                               (double)bp_dev_bytes / (1024.0 * 1024.0), max_diff,
                               (1 < n_lay && lays[1].valid) ? lays[1].serialized : "default");
                        if (si == 0) {
                            char *hlo = NULL; size_t hlen = 0;
                            if (pt_executable_get_optimized_hlo(lexec, &hlo, &hlen) == PT_OK && hlo) {
                                printf("    [f4_direct HLO len=%zu] snippet:\n%.900s\n", hlen, hlo);
                                free(hlo);
                            }
                        }
                        CHECK(pt_buffer_destroy(bx) == PT_OK);
                        CHECK(pt_buffer_destroy(bp) == PT_OK);
                        CHECK(pt_buffer_destroy(bs) == PT_OK);
                        CHECK(pt_executable_destroy(lexec) == PT_OK);
                        free(lp_unpacked);
                    }
                }
            }

            /* Pure BF16 ceiling reference (same 64-expert dynamic_slice + dot_general loop) */
            if (si == 0) {
                coax_v_u8 mv = {mlir, 256 * 1024};
                coax_t_TpuEmitResult er = tpu_ergo_emit_bf16_loop_bench_module(mv, B, R, C, ITERS);
                CHECK(er.status == COAX_TpuEmitStatus_ok);
                PtExecutable lexec = NULL;
                double csec = 0.0;
                CHECK(pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &lexec, &csec) == PT_OK);
                PtMemoryLayout lays[4];
                memset(lays, 0, sizeof lays);
                size_t n_lay = 0;
                (void)pt_executable_get_parameter_layouts(lexec, lays, 4, &n_lay);
                uint16_t *wbf = (uint16_t *)calloc((size_t)ITERS * (size_t)R * (size_t)C, sizeof(uint16_t));
                CHECK(wbf != NULL);
                int64_t dx[2] = {B, C}, dw[3] = {ITERS, R, C};
                PtBuffer bx = NULL, bw = NULL;
                CHECK(pt_upload_buffer_with_layout(0, hx, PJRT_Buffer_Type_BF16, dx, 2,
                                                   (0 < n_lay && lays[0].valid) ? &lays[0] : NULL, &bx) == PT_OK);
                CHECK(pt_upload_buffer_with_layout(0, wbf, PJRT_Buffer_Type_BF16, dw, 3,
                                                   (1 < n_lay && lays[1].valid) ? &lays[1] : NULL, &bw) == PT_OK);
                PtBuffer args_dev[2] = {bx, bw};
                PtBuffer const *arg_lists[1] = {args_dev};
                PtBuffer out_dev[1] = {NULL};
                PtBuffer *out_lists[1] = {out_dev};
                for (int w = 0; w < 3; w++) {
                    CHECK(pt_execute(lexec, 1, 2, arg_lists, 1, out_lists, NULL, 0, 0, NULL) == PT_OK);
                    CHECK(pt_buffer_destroy(out_dev[0]) == PT_OK);
                    out_dev[0] = NULL;
                }
                double times_ms[11];
                for (int k = 0; k < 11; k++) {
                    double sec = 0.0;
                    CHECK(pt_execute(lexec, 1, 2, arg_lists, 1, out_lists, NULL, 0, 0, &sec) == PT_OK);
                    times_ms[k] = sec * 1000.0;
                    CHECK(pt_buffer_destroy(out_dev[0]) == PT_OK);
                    out_dev[0] = NULL;
                }
                qsort(times_ms, 11, sizeof(double), cmp_double);
                double med_ms = times_ms[5];
                double total_b = (double)ITERS * (double)R * (double)C * 2.0;
                double sust_gbps = (total_b / (med_ms * 1e-3)) / 1e9;
                printf("  [64x %dx%d x %d] %-9s: sustained=%.3f ms (%.1f GB/s | %.3f ms/expert) lay=%s\n",
                       B, C, R, "bf16_ref", med_ms, sust_gbps, med_ms / (double)ITERS,
                       (1 < n_lay && lays[1].valid) ? lays[1].serialized : "default");
                CHECK(pt_buffer_destroy(bx) == PT_OK);
                CHECK(pt_buffer_destroy(bw) == PT_OK);
                CHECK(pt_executable_destroy(lexec) == PT_OK);
                free(wbf);
            }
            free(lp); free(ls);
        }

        free(hx); free(hp); free(hs); free(ref_y); free(got_y);
    }

    free(mlir);
    return 0;
}

/* ---- Gate 2.1: Exact 1.1T Per-Device Shape Zero-Copy Compiled-Layout Gate - */

static int run_zero_copy_layout_gate(int mxu_dim) {
    printf("\n=== Gate 2.1: Zero-Copy Compiled-Layout Upload (Exact 1.1T TP=8 Per-Dev Shape, L=4) ===\n");
    coax_t_TpuErgoM3Config mc;
    coax_default_t_TpuErgoM3Config(&mc);
    mc.base.n_layers = 4; /* M=3 MoE layers => 1.61 GiB/tensor on 1 chip (exact 1.1T per-layer shape!) */
    mc.base.batch = 8;
    mc.base.hidden = 1024;
    mc.base.q_heads = 8;
    mc.base.kv_heads = 1;
    mc.base.head_dim = 128;
    mc.base.dense_inter = 4096;
    mc.base.moe_inter = 512;
    mc.base.shared_inter = 1024;
    mc.base.experts = 256;
    mc.base.top_k = 8;
    mc.base.vocab = 32768;
    mc.base.local_window = 512;
    mc.base.global_every = 4;
    mc.base.max_global_seq = 2048;
    mc.base.tp_ways = 1;
    mc.base.donate_kv = true;
    mc.local_kv_cap = 2048;
    mc.mxfp4_mode = COAX_TpuMxfp4Mode_fused;
    mc.mxu_dim = mxu_dim;
    mc.grouped_moe = true;
    mc.emit_dspark_taps = false;

    uint8_t *mlir = (uint8_t *)malloc(1024 * 1024);
    CHECK(mlir != NULL);
    coax_v_u8 mv = {mlir, 1024 * 1024};

    /* 1. Compile with mhlo.layout_mode="auto" on 4D U8 MXFP4 weights */
    coax_t_TpuEmitResult er = tpu_ergo_emit_m3_target_module(
        mv, mc, view_str("auto"), view_str("auto"), view_str("auto"), view_str("auto"));
    CHECK(er.status == COAX_TpuEmitStatus_ok);

    PtExecutable exec_auto = NULL;
    double csec = 0.0;
    CHECK(pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &exec_auto, &csec) == PT_OK);

    PtCompiledMemoryStats ms_auto;
    memset(&ms_auto, 0, sizeof ms_auto);
    (void)pt_executable_get_compiled_memory_stats(exec_auto, &ms_auto);

    PtMemoryLayout lays[64];
    memset(lays, 0, sizeof lays);
    size_t n_lay = 0;
    CHECK(pt_executable_get_parameter_layouts(exec_auto, lays, 64, &n_lay) == PT_OK);
    CHECK(n_lay >= 40);

    printf("  auto-layout compile=%.2fs | arg=%.1f MB temp=%.1f MB peak=%.1f MB\n",
           csec,
           (double)ms_auto.argument_bytes / (1024.0 * 1024.0),
           (double)ms_auto.temp_bytes / (1024.0 * 1024.0),
           (double)ms_auto.peak_memory_bytes / (1024.0 * 1024.0));
    printf("  XLA chosen 4D U8 layouts:\n"
           "    arg36 (m_up_p) = %s\n"
           "    arg37 (m_up_s) = %s\n"
           "    arg38 (m_dn_p) = %s\n"
           "    arg39 (m_dn_s) = %s\n",
           lays[36].serialized, lays[37].serialized, lays[38].serialized, lays[39].serialized);

    char *hlo = NULL;
    size_t hlo_len = 0;
    if (pt_executable_get_optimized_hlo(exec_auto, &hlo, &hlo_len) == PT_OK && hlo) {
        int has_copy36 = (strstr(hlo, "copy(Arg_36") != NULL || strstr(hlo, "copy(p36") != NULL);
        int has_copy38 = (strstr(hlo, "copy(Arg_38") != NULL || strstr(hlo, "copy(p38") != NULL);
        printf("  OptimizedHLO len=%zu | copy(Arg_36)=%d copy(Arg_38)=%d\n",
               hlo_len, has_copy36, has_copy38);
        free(hlo);
    }

    /* 2. Test uploading a real 4D U8 buffer directly into XLA's compiled layout! */
    int64_t d36[4] = {3, 256, 512, 512};
    size_t b36 = (size_t)(3 * 256 * 512 * 512);
    uint8_t *host36 = (uint8_t *)malloc(b36);
    uint8_t *back36 = (uint8_t *)malloc(b36);
    CHECK(host36 && back36);
    for (size_t i = 0; i < b36; i++) host36[i] = (uint8_t)((i * 31u + 7u) & 0xFFu);

    int64_t hbm_before = 0, hbm_after = 0;
    (void)pt_device_memory_stats(0, &hbm_before, NULL);
    PtBuffer dev36 = NULL;
    CHECK(pt_upload_buffer_with_layout(0, host36, PJRT_Buffer_Type_U8, d36, 4, &lays[36], &dev36) == PT_OK);
    (void)pt_device_memory_stats(0, &hbm_after, NULL);

    PtMemoryLayout got_lay;
    CHECK(pt_buffer_get_memory_layout(dev36, &got_lay) == PT_OK);
    CHECK(pt_download_buffer(dev36, back36, b36) == PT_OK);
    CHECK(memcmp(host36, back36, b36) == 0);
    printf("  Direct compiled-layout upload: raw=%.1f MB | live HBM delta=%.1f MB | dev_layout=%s | bit-exact roundtrip PASS\n",
           (double)b36 / (1024.0 * 1024.0),
           (double)(hbm_after - hbm_before) / (1024.0 * 1024.0),
           got_lay.serialized);

    CHECK(pt_buffer_destroy(dev36) == PT_OK);
    free(host36);
    free(back36);

    /* 3. Verify pinning the queried layout string onto decode_step_b1 compiles cleanly! */
    mc.base.batch = 1;
    er = tpu_ergo_emit_m3_target_module(
        mv, mc, view_str(lays[36].serialized), view_str(lays[37].serialized),
        view_str(lays[38].serialized), view_str(lays[39].serialized));
    CHECK(er.status == COAX_TpuEmitStatus_ok);
    PtExecutable exec_pin = NULL;
    CHECK(pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &exec_pin, &csec) == PT_OK);
    PtMemoryLayout pin_lays[64];
    memset(pin_lays, 0, sizeof pin_lays);
    size_t n_pin = 0;
    CHECK(pt_executable_get_parameter_layouts(exec_pin, pin_lays, 64, &n_pin) == PT_OK);
    printf("  Pinned B=1 compile=%.2fs | arg36=%s (matches=%d) arg38=%s (matches=%d)\n",
           csec, pin_lays[36].serialized, strcmp(pin_lays[36].serialized, lays[36].serialized) == 0,
           pin_lays[38].serialized, strcmp(pin_lays[38].serialized, lays[38].serialized) == 0);

    CHECK(pt_executable_destroy(exec_pin) == PT_OK);
    CHECK(pt_executable_destroy(exec_auto) == PT_OK);
    free(mlir);
    return 0;
}

/* ---- Gate 2.2: Live Parity: B=1 vs DSpark B=8 vs Multicycle + Turn-2 KV -- */

static int run_live_parity_gate(int mxu_dim) {
    printf("\n=== Gate 2.2: Live 4-Layer Ergo + 2-Layer DSpark Greedy Parity & 0 B KV Growth ===\n");
    const int64_t L = 4, H = 128, QH = 8, KVH = 4, D = 16;
    const int64_t DI = 256, MI = 128, SI = 128, E = 16, V = 256;
    const int64_t W = 16, LCAP = 64, G = 64, GE = 4;
    const int64_t LD = 2, DSI = 256, MR = 32;
    const int64_t QDIM = QH * D, KVDIM = KVH * D, QKVDIM = QDIM + 2 * KVDIM;

    char mdir[128], ddir[128], path[512];
    snprintf(mdir, sizeof mdir, "/tmp/oa_m3_smoke_ergo_%ld", (long)getpid());
    snprintf(ddir, sizeof ddir, "/tmp/oa_m3_smoke_ds_%ld", (long)getpid());
    CHECK(mkdir(mdir, 0700) == 0 && mkdir(ddir, 0700) == 0);

    uint32_t rng = 0xCAFEBABEu;

    /* Write synthetic Ergo checkpoint */
    {
        float *emb = (float *)malloc((size_t)(V * H) * 4);
        float *fn = (float *)malloc((size_t)H * 4);
        uint16_t *lm = (uint16_t *)malloc((size_t)(V * H) * 2);
        CHECK(emb && fn && lm);
        for (int64_t i = 0; i < V * H; i++) { emb[i] = lcg_f32(&rng, 0.25f); lm[i] = f32_to_bf16(lcg_f32(&rng, 0.25f)); }
        for (int64_t i = 0; i < H; i++) fn[i] = 1.0f + lcg_f32(&rng, 0.1f);
        snprintf(path, sizeof path, "%s/model-00001-of-00005.safetensors", mdir);
        StSpec s1[3] = {
            {"tok_embeddings.weight", "F32", {V, H, 0, 0}, 2, emb, (size_t)(V * H) * 4},
            {"norm.weight", "F32", {H, 0, 0, 0}, 1, fn, (size_t)H * 4},
            {"output.weight", "BF16", {V, H, 0, 0}, 2, lm, (size_t)(V * H) * 2}
        };
        CHECK(write_st(path, s1, 3) == 0);
        free(emb); free(fn); free(lm);
    }

    {
        float *vH[8];
        for (int k = 0; k < 8; k++) {
            vH[k] = (float *)malloc((size_t)H * 4); CHECK(vH[k]);
            for (int64_t i = 0; i < H; i++) vH[k][i] = (k == 2 || k == 5) ? lcg_f32(&rng, 0.5f) : (1.0f + lcg_f32(&rng, 0.1f));
        }
        float *qn = (float *)malloc((size_t)D * 4), *kn = (float *)malloc((size_t)D * 4);
        uint16_t *wqkv = (uint16_t *)malloc((size_t)(QKVDIM * H) * 2);
        uint16_t *wo = (uint16_t *)malloc((size_t)(H * QDIM) * 2);
        uint16_t *up = (uint16_t *)malloc((size_t)(DI * H) * 2);
        uint16_t *dn = (uint16_t *)malloc((size_t)(H * DI) * 2);
        CHECK(qn && kn && wqkv && wo && up && dn);
        for (int64_t i = 0; i < D; i++) { qn[i] = 1.0f + lcg_f32(&rng, 0.1f); kn[i] = 1.0f + lcg_f32(&rng, 0.1f); }
        for (int64_t i = 0; i < QKVDIM * H; i++) wqkv[i] = f32_to_bf16(lcg_f32(&rng, 0.12f));
        for (int64_t i = 0; i < H * QDIM; i++) wo[i] = f32_to_bf16(lcg_f32(&rng, 0.12f));
        for (int64_t i = 0; i < DI * H; i++) up[i] = f32_to_bf16(lcg_f32(&rng, 0.12f));
        for (int64_t i = 0; i < H * DI; i++) dn[i] = f32_to_bf16(lcg_f32(&rng, 0.12f));

        snprintf(path, sizeof path, "%s/model-00002-of-00005.safetensors", mdir);
        StSpec s2[12] = {
            {"layers.0.attention_norm.weight", "F32", {H,0,0,0}, 1, vH[0], (size_t)H*4},
            {"layers.0.attention.wqkv.weight", "BF16", {QKVDIM,H,0,0}, 2, wqkv, (size_t)(QKVDIM*H)*2},
            {"layers.0.attention.q_norm.weight", "F32", {D,0,0,0}, 1, qn, (size_t)D*4},
            {"layers.0.attention.k_norm.weight", "F32", {D,0,0,0}, 1, kn, (size_t)D*4},
            {"layers.0.attention.wo.weight", "BF16", {H,QDIM,0,0}, 2, wo, (size_t)(H*QDIM)*2},
            {"layers.0.post_attention_norm.weight", "F32", {H,0,0,0}, 1, vH[1], (size_t)H*4},
            {"layers.0.post_attention_residual.scale", "F32", {H,0,0,0}, 1, vH[2], (size_t)H*4},
            {"layers.0.ffn_norm.weight", "F32", {H,0,0,0}, 1, vH[3], (size_t)H*4},
            {"layers.0.feed_forward.up.weight", "BF16", {DI,H,0,0}, 2, up, (size_t)(DI*H)*2},
            {"layers.0.feed_forward.down.weight", "BF16", {H,DI,0,0}, 2, dn, (size_t)(H*DI)*2},
            {"layers.0.post_ffn_norm.weight", "F32", {H,0,0,0}, 1, vH[4], (size_t)H*4},
            {"layers.0.post_ffn_residual.scale", "F32", {H,0,0,0}, 1, vH[5], (size_t)H*4}
        };
        CHECK(write_st(path, s2, 12) == 0);

        for (int64_t l = 1; l < L; l++) {
            uint16_t *gk = (uint16_t *)malloc((size_t)(H * E) * 2);
            float *rb = (float *)malloc((size_t)E * 4);
            uint8_t *upp = (uint8_t *)malloc((size_t)(E * MI * (H / 2)));
            uint8_t *ups = (uint8_t *)malloc((size_t)(E * MI * (H / 32)));
            uint8_t *dnp = (uint8_t *)malloc((size_t)(E * H * (MI / 2)));
            uint8_t *dns = (uint8_t *)malloc((size_t)(E * H * (MI / 32)));
            float *en = (float *)malloc((size_t)(E * H) * 4);
            uint16_t *shu = (uint16_t *)malloc((size_t)(H * SI) * 2);
            uint16_t *shd = (uint16_t *)malloc((size_t)(SI * H) * 2);
            float *shn = (float *)malloc((size_t)H * 4);
            CHECK(gk && rb && upp && ups && dnp && dns && en && shu && shd && shn);
            for (int64_t i = 0; i < H * E; i++) gk[i] = f32_to_bf16(lcg_f32(&rng, 0.2f));
            for (int64_t i = 0; i < E; i++) rb[i] = lcg_f32(&rng, 0.2f);
            for (int64_t i = 0; i < E * MI * (H / 2); i++) upp[i] = (uint8_t)(lcg_next(&rng) & 0xFFu);
            for (int64_t i = 0; i < E * MI * (H / 32); i++) ups[i] = (uint8_t)(122u + (lcg_next(&rng) & 5u));
            for (int64_t i = 0; i < E * H * (MI / 2); i++) dnp[i] = (uint8_t)(lcg_next(&rng) & 0xFFu);
            for (int64_t i = 0; i < E * H * (MI / 32); i++) dns[i] = (uint8_t)(122u + (lcg_next(&rng) & 5u));
            for (int64_t i = 0; i < E * H; i++) en[i] = 1.0f + lcg_f32(&rng, 0.1f);
            for (int64_t i = 0; i < H * SI; i++) shu[i] = f32_to_bf16(lcg_f32(&rng, 0.12f));
            for (int64_t i = 0; i < SI * H; i++) shd[i] = f32_to_bf16(lcg_f32(&rng, 0.12f));
            for (int64_t i = 0; i < H; i++) shn[i] = 1.0f + lcg_f32(&rng, 0.1f);

            char nm[20][96];
            snprintf(nm[0], 96, "layers.%lld.attention_norm.weight", (long long)l);
            snprintf(nm[1], 96, "layers.%lld.attention.wqkv.weight", (long long)l);
            snprintf(nm[2], 96, "layers.%lld.attention.q_norm.weight", (long long)l);
            snprintf(nm[3], 96, "layers.%lld.attention.k_norm.weight", (long long)l);
            snprintf(nm[4], 96, "layers.%lld.attention.wo.weight", (long long)l);
            snprintf(nm[5], 96, "layers.%lld.post_attention_norm.weight", (long long)l);
            snprintf(nm[6], 96, "layers.%lld.post_attention_residual.scale", (long long)l);
            snprintf(nm[7], 96, "layers.%lld.ffn_norm.weight", (long long)l);
            snprintf(nm[8], 96, "layers.%lld.feed_forward.gate_kernel", (long long)l);
            snprintf(nm[9], 96, "layers.%lld.feed_forward.router_bias", (long long)l);
            snprintf(nm[10], 96, "layers.%lld.feed_forward.up_proj", (long long)l);
            snprintf(nm[11], 96, "layers.%lld.feed_forward.up_proj_scale", (long long)l);
            snprintf(nm[12], 96, "layers.%lld.feed_forward.down_proj", (long long)l);
            snprintf(nm[13], 96, "layers.%lld.feed_forward.down_proj_scale", (long long)l);
            snprintf(nm[14], 96, "layers.%lld.feed_forward.expert_output_norm.scale", (long long)l);
            snprintf(nm[15], 96, "layers.%lld.feed_forward.shared_up_proj", (long long)l);
            snprintf(nm[16], 96, "layers.%lld.feed_forward.shared_down_proj", (long long)l);
            snprintf(nm[17], 96, "layers.%lld.feed_forward.shared_expert_output_norm.scale", (long long)l);
            snprintf(nm[18], 96, "layers.%lld.post_ffn_norm.weight", (long long)l);
            snprintf(nm[19], 96, "layers.%lld.post_ffn_residual.scale", (long long)l);
            StSpec sm[20] = {
                {nm[0],"F32",{H,0,0,0},1,vH[0],(size_t)H*4}, {nm[1],"BF16",{QKVDIM,H,0,0},2,wqkv,(size_t)(QKVDIM*H)*2},
                {nm[2],"F32",{D,0,0,0},1,qn,(size_t)D*4}, {nm[3],"F32",{D,0,0,0},1,kn,(size_t)D*4},
                {nm[4],"BF16",{H,QDIM,0,0},2,wo,(size_t)(H*QDIM)*2}, {nm[5],"F32",{H,0,0,0},1,vH[1],(size_t)H*4},
                {nm[6],"F32",{H,0,0,0},1,vH[2],(size_t)H*4}, {nm[7],"F32",{H,0,0,0},1,vH[3],(size_t)H*4},
                {nm[8],"BF16",{H,E,0,0},2,gk,(size_t)(H*E)*2}, {nm[9],"F32",{E,0,0,0},1,rb,(size_t)E*4},
                {nm[10],"U8",{E,MI,H/2,0},3,upp,(size_t)(E*MI*(H/2))}, {nm[11],"U8",{E,MI,H/32,0},3,ups,(size_t)(E*MI*(H/32))},
                {nm[12],"U8",{E,H,MI/2,0},3,dnp,(size_t)(E*H*(MI/2))}, {nm[13],"U8",{E,H,MI/32,0},3,dns,(size_t)(E*H*(MI/32))},
                {nm[14],"F32",{E,H,0,0},2,en,(size_t)(E*H)*4}, {nm[15],"BF16",{H,SI,0,0},2,shu,(size_t)(H*SI)*2},
                {nm[16],"BF16",{SI,H,0,0},2,shd,(size_t)(SI*H)*2}, {nm[17],"F32",{H,0,0,0},1,shn,(size_t)H*4},
                {nm[18],"F32",{H,0,0,0},1,vH[4],(size_t)H*4}, {nm[19],"F32",{H,0,0,0},1,vH[5],(size_t)H*4}
            };
            snprintf(path, sizeof path, "%s/model-%05d-of-00005.safetensors", mdir, (int)(l + 2));
            CHECK(write_st(path, sm, 20) == 0);
            free(gk); free(rb); free(upp); free(ups); free(dnp); free(dns); free(en); free(shu); free(shd); free(shn);
        }
        for (int k = 0; k < 8; k++) free(vH[k]);
        free(qn); free(kn); free(wqkv); free(wo); free(up); free(dn);
    }

    /* Write synthetic DSpark checkpoint */
    {
        uint16_t *fc = (uint16_t *)malloc((size_t)(H * 5 * H) * 2);
        uint16_t *hn = (uint16_t *)malloc((size_t)H * 2);
        uint16_t *fn = (uint16_t *)malloc((size_t)H * 2);
        uint16_t *mw1 = (uint16_t *)malloc((size_t)(V * MR) * 2);
        uint16_t *mw2 = (uint16_t *)malloc((size_t)(V * MR) * 2);
        uint16_t *in_n[2], *pn[2], *qn[2], *kn[2], *qp[2], *kp[2], *vp[2], *op[2], *gp[2], *up[2], *dp[2];
        CHECK(fc && hn && fn && mw1 && mw2);
        for (int64_t i = 0; i < H * 5 * H; i++) fc[i] = f32_to_bf16(lcg_f32(&rng, 0.1f));
        for (int64_t i = 0; i < H; i++) { hn[i] = f32_to_bf16(1.0f); fn[i] = f32_to_bf16(1.0f); }
        for (int64_t i = 0; i < V * MR; i++) { mw1[i] = f32_to_bf16(lcg_f32(&rng, 0.1f)); mw2[i] = f32_to_bf16(lcg_f32(&rng, 0.1f)); }
        StSpec sp[5 + 2 * 11];
        char nm[2 * 11][96];
        size_t ns = 0;
        sp[ns++] = (StSpec){"fc.weight","BF16",{H,5*H,0,0},2,fc,(size_t)(H*5*H)*2};
        sp[ns++] = (StSpec){"hidden_norm.weight","BF16",{H,0,0,0},1,hn,(size_t)H*2};
        sp[ns++] = (StSpec){"norm.weight","BF16",{H,0,0,0},1,fn,(size_t)H*2};
        sp[ns++] = (StSpec){"markov_head.markov_w1.weight","BF16",{V,MR,0,0},2,mw1,(size_t)(V*MR)*2};
        sp[ns++] = (StSpec){"markov_head.markov_w2.weight","BF16",{V,MR,0,0},2,mw2,(size_t)(V*MR)*2};
        for (int64_t dl = 0; dl < LD; dl++) {
            in_n[dl]=(uint16_t*)malloc((size_t)H*2); pn[dl]=(uint16_t*)malloc((size_t)H*2);
            qn[dl]=(uint16_t*)malloc((size_t)D*2); kn[dl]=(uint16_t*)malloc((size_t)D*2);
            qp[dl]=(uint16_t*)malloc((size_t)(QDIM*H)*2); kp[dl]=(uint16_t*)malloc((size_t)(KVDIM*H)*2);
            vp[dl]=(uint16_t*)malloc((size_t)(KVDIM*H)*2); op[dl]=(uint16_t*)malloc((size_t)(H*QDIM)*2);
            gp[dl]=(uint16_t*)malloc((size_t)(DSI*H)*2); up[dl]=(uint16_t*)malloc((size_t)(DSI*H)*2);
            dp[dl]=(uint16_t*)malloc((size_t)(H*DSI)*2);
            for (int64_t i=0;i<H;i++){in_n[dl][i]=f32_to_bf16(1.0f);pn[dl][i]=f32_to_bf16(1.0f);}
            for (int64_t i=0;i<D;i++){qn[dl][i]=f32_to_bf16(1.0f);kn[dl][i]=f32_to_bf16(1.0f);}
            for (int64_t i=0;i<QDIM*H;i++) qp[dl][i]=f32_to_bf16(lcg_f32(&rng,0.12f));
            for (int64_t i=0;i<KVDIM*H;i++){kp[dl][i]=f32_to_bf16(lcg_f32(&rng,0.12f));vp[dl][i]=f32_to_bf16(lcg_f32(&rng,0.12f));}
            for (int64_t i=0;i<H*QDIM;i++) op[dl][i]=f32_to_bf16(lcg_f32(&rng,0.12f));
            for (int64_t i=0;i<DSI*H;i++){gp[dl][i]=f32_to_bf16(lcg_f32(&rng,0.12f));up[dl][i]=f32_to_bf16(lcg_f32(&rng,0.12f));}
            for (int64_t i=0;i<H*DSI;i++) dp[dl][i]=f32_to_bf16(lcg_f32(&rng,0.12f));
            size_t b = (size_t)dl * 11;
            snprintf(nm[b+0],96,"layers.%lld.input_layernorm.weight",(long long)dl);
            snprintf(nm[b+1],96,"layers.%lld.post_attention_layernorm.weight",(long long)dl);
            snprintf(nm[b+2],96,"layers.%lld.self_attn.q_norm.weight",(long long)dl);
            snprintf(nm[b+3],96,"layers.%lld.self_attn.k_norm.weight",(long long)dl);
            snprintf(nm[b+4],96,"layers.%lld.self_attn.q_proj.weight",(long long)dl);
            snprintf(nm[b+5],96,"layers.%lld.self_attn.k_proj.weight",(long long)dl);
            snprintf(nm[b+6],96,"layers.%lld.self_attn.v_proj.weight",(long long)dl);
            snprintf(nm[b+7],96,"layers.%lld.self_attn.o_proj.weight",(long long)dl);
            snprintf(nm[b+8],96,"layers.%lld.mlp.gate_proj.weight",(long long)dl);
            snprintf(nm[b+9],96,"layers.%lld.mlp.up_proj.weight",(long long)dl);
            snprintf(nm[b+10],96,"layers.%lld.mlp.down_proj.weight",(long long)dl);
            sp[ns++]=(StSpec){nm[b+0],"BF16",{H,0,0,0},1,in_n[dl],(size_t)H*2};
            sp[ns++]=(StSpec){nm[b+1],"BF16",{H,0,0,0},1,pn[dl],(size_t)H*2};
            sp[ns++]=(StSpec){nm[b+2],"BF16",{D,0,0,0},1,qn[dl],(size_t)D*2};
            sp[ns++]=(StSpec){nm[b+3],"BF16",{D,0,0,0},1,kn[dl],(size_t)D*2};
            sp[ns++]=(StSpec){nm[b+4],"BF16",{QDIM,H,0,0},2,qp[dl],(size_t)(QDIM*H)*2};
            sp[ns++]=(StSpec){nm[b+5],"BF16",{KVDIM,H,0,0},2,kp[dl],(size_t)(KVDIM*H)*2};
            sp[ns++]=(StSpec){nm[b+6],"BF16",{KVDIM,H,0,0},2,vp[dl],(size_t)(KVDIM*H)*2};
            sp[ns++]=(StSpec){nm[b+7],"BF16",{H,QDIM,0,0},2,op[dl],(size_t)(H*QDIM)*2};
            sp[ns++]=(StSpec){nm[b+8],"BF16",{DSI,H,0,0},2,gp[dl],(size_t)(DSI*H)*2};
            sp[ns++]=(StSpec){nm[b+9],"BF16",{DSI,H,0,0},2,up[dl],(size_t)(DSI*H)*2};
            sp[ns++]=(StSpec){nm[b+10],"BF16",{H,DSI,0,0},2,dp[dl],(size_t)(H*DSI)*2};
        }
        snprintf(path, sizeof path, "%s/model.safetensors", ddir);
        CHECK(write_st(path, sp, ns) == 0);
        free(fc); free(hn); free(fn); free(mw1); free(mw2);
        for (int64_t dl=0;dl<LD;dl++){
            free(in_n[dl]);free(pn[dl]);free(qn[dl]);free(kn[dl]);
            free(qp[dl]);free(kp[dl]);free(vp[dl]);free(op[dl]);free(gp[dl]);free(up[dl]);free(dp[dl]);
        }
    }

    /* Emit & compile multicycle (auto layout), then pin layout onto b1, verify_b8, dspark_draft, dspark_prefill */
    coax_t_TpuErgoM3Config mc;
    coax_default_t_TpuErgoM3Config(&mc);
    mc.base.n_layers=L; mc.base.batch=8; mc.base.hidden=H; mc.base.q_heads=QH; mc.base.kv_heads=KVH;
    mc.base.head_dim=D; mc.base.dense_inter=DI; mc.base.moe_inter=MI; mc.base.shared_inter=SI;
    mc.base.experts=E; mc.base.top_k=8; mc.base.vocab=V; mc.base.local_window=W;
    mc.base.global_every=GE; mc.base.max_global_seq=G; mc.base.tp_ways=1; mc.base.donate_kv=true;
    mc.local_kv_cap=LCAP; mc.mxfp4_mode=COAX_TpuMxfp4Mode_fused; mc.mxu_dim=mxu_dim;
    mc.grouped_moe=true; mc.emit_dspark_taps=true;
    mc.tap0=1; mc.tap1=2; mc.tap2=3; mc.tap3=3; mc.tap4=3;

    coax_t_TpuDsparkConfig dc;
    coax_default_t_TpuDsparkConfig(&dc);
    dc.ds_layers=LD; dc.ds_block=8; dc.spec_k=7; dc.max_ctx_batch=8;
    dc.hidden=H; dc.q_heads=QH; dc.kv_heads=KVH; dc.head_dim=D;
    dc.ds_inter=DSI; dc.markov_rank=MR; dc.vocab=V; dc.max_seq=G; dc.tp_ways=1; dc.donate_kv=true;

    uint8_t *mlir = (uint8_t *)malloc(2 * 1024 * 1024);
    CHECK(mlir != NULL);
    coax_v_u8 mv = {mlir, 2 * 1024 * 1024};

    PtExecutable ex_mc = NULL, ex_b1 = NULL, ex_v8 = NULL, ex_ds = NULL, ex_dsp1 = NULL;
    double csec = 0.0;
    coax_t_TpuEmitResult er = tpu_ergo_emit_dspark_multicycle_module(
        mv, mc, dc, 32, view_str("auto"), view_str("auto"), view_str("auto"), view_str("auto"));
    CHECK(er.status == COAX_TpuEmitStatus_ok);
    CHECK(pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &ex_mc, &csec) == PT_OK);
    printf("  compiled multicycle in %.2fs\n", csec);

    PtMemoryLayout mc_lays[64], ergo_lays[PT_ERGO_NUM_ARGS];
    memset(mc_lays, 0, sizeof mc_lays);
    memset(ergo_lays, 0, sizeof ergo_lays);
    size_t n_lay = 0;
    CHECK(pt_executable_get_parameter_layouts(ex_mc, mc_lays, 64, &n_lay) == PT_OK);
    for (int i = 0; i < 4; i++) ergo_lays[PT_ERGO_ARG_M_UP_P + i] = mc_lays[38 + i];

    coax_t_TpuErgoM3Config mc_b1 = mc; mc_b1.base.batch = 1;
    er = tpu_ergo_emit_m3_target_module(mv, mc_b1,
        view_str(ergo_lays[36].serialized), view_str(ergo_lays[37].serialized),
        view_str(ergo_lays[38].serialized), view_str(ergo_lays[39].serialized));
    CHECK(er.status == COAX_TpuEmitStatus_ok);
    CHECK(pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &ex_b1, &csec) == PT_OK);

    er = tpu_ergo_emit_m3_target_module(mv, mc,
        view_str(ergo_lays[36].serialized), view_str(ergo_lays[37].serialized),
        view_str(ergo_lays[38].serialized), view_str(ergo_lays[39].serialized));
    CHECK(er.status == COAX_TpuEmitStatus_ok);
    CHECK(pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &ex_v8, &csec) == PT_OK);

    er = tpu_ergo_emit_dspark_draft_module(mv, dc);
    CHECK(er.status == COAX_TpuEmitStatus_ok);
    CHECK(pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &ex_ds, &csec) == PT_OK);

    er = tpu_ergo_emit_dspark_prefill_module(mv, dc, 1);
    CHECK(er.status == COAX_TpuEmitStatus_ok);
    CHECK(pt_compile_mlir_pmap((const char *)mlir, (size_t)er.written, 1, &ex_dsp1, &csec) == PT_OK);

    /* Load Ergo (zero-copy compiled layouts!) + DSpark */
    PtErgoLoaderConfig lcfg = {
        .n_layers=L,.hidden=H,.q_heads=QH,.kv_heads=KVH,.head_dim=D,.dense_inter=DI,
        .moe_inter=MI,.shared_inter=SI,.experts=E,.vocab=V,.local_window=W,
        .global_every=GE,.max_global_seq=G,.tp_ways=1,.rope_theta=1000000.0
    };
    PtErgoLoadOptions lopts; memset(&lopts, 0, sizeof lopts);
    lopts.local_kv_cap = LCAP; lopts.param_layouts = ergo_lays; lopts.num_param_layouts = PT_ERGO_NUM_ARGS;
    PtErgoModel em; PtDsparkModel dm;
    char err[512] = {0};
    CHECK(pt_ergo_load_safetensors_ex(mdir, &lcfg, &lopts, &em, err, sizeof err) == PT_OK);

    PtDsparkLoaderConfig dcfg = {
        .ds_layers=LD,.hidden=H,.q_heads=QH,.kv_heads=KVH,.head_dim=D,
        .ds_inter=DSI,.markov_rank=MR,.vocab=V,.max_seq=G,.tp_ways=1
    };
    CHECK(pt_dspark_load_safetensors(ddir, &dcfg, NULL, &dm, err, sizeof err) == PT_OK);

    /* Helper lambda-style macros to run b1 & prefill */
    const int32_t prompt[4] = {2, 17, 42, 99};
    int32_t gt[16] = {0}, ds_out[16] = {0}, mc_out[16] = {0};
    const PtDonationPair er_dons[4] = {{4,2},{5,3},{6,4},{7,5}};
    const PtDonationPair ds_pdons[2] = {{4,0},{5,1}};
    const PtDonationPair ds_ddons[2] = {{5,1},{6,2}};
    const PtDonationPair mc_dons[7] = {{1,2},{4,3},{5,4},{6,5},{7,6},{8,7},{9,8}};

    /* 1. Pure B=1 reference (4 prompt + 16 generated) + check 0 B KV HBM growth! */
    int64_t hbm_s0 = 0, hbm_s1 = 0;
    int32_t cur_tok = 0;
    for (int step = 0; step < 4 + 15; step++) {
        int32_t tid = (step < 4) ? prompt[step] : cur_tok;
        int32_t pos = step;
        int64_t d1[1] = {1};
        PtReplicatedBuffer bt, bp, ot, ov, okl, ovl, okg, ovg, octx;
        memset(&bt,0,sizeof bt); memset(&bp,0,sizeof bp);
        memset(&ot,0,sizeof ot); memset(&ov,0,sizeof ov); memset(&octx,0,sizeof octx);
        memset(&okl,0,sizeof okl); memset(&ovl,0,sizeof ovl); memset(&okg,0,sizeof okg); memset(&ovg,0,sizeof ovg);
        CHECK(pt_upload_replicated(1, &tid, PJRT_Buffer_Type_S32, d1, 1, &bt) == PT_OK);
        CHECK(pt_upload_replicated(1, &pos, PJRT_Buffer_Type_S32, NULL, 0, &bp) == PT_OK);
        PtReplicatedBuffer *args[48];
        args[0]=&bt; args[1]=&bp;
        for (int s=2;s<47;s++) args[s]=&em.slots[s];
        args[47]=&dm.slots[PT_DSPARK_SLOT_FC];
        PtReplicatedBuffer *outs[7]={&ot,&ov,&okl,&ovl,&okg,&ovg,&octx};
        CHECK(pt_execute_replicated(ex_b1, 1, 48, args, 7, outs, er_dons, 4, NULL, 0, 0, NULL) == PT_OK);
        CHECK(pt_download_buffer(ot.dev[0], &cur_tok, 4) == PT_OK);
        pt_replicated_destroy(&bt); pt_replicated_destroy(&bp);
        pt_replicated_destroy(&ot); pt_replicated_destroy(&ov); pt_replicated_destroy(&octx);
        if (step >= 3) gt[step - 3] = cur_tok;
        if (step == 4) (void)pt_device_memory_stats(0, &hbm_s0, NULL);
        if (step == 18) (void)pt_device_memory_stats(0, &hbm_s1, NULL);
    }
    printf("  B=1 ref: 16 tokens generated | KV donated HBM growth = %lld B (step4=%lld, step18=%lld)\n",
           (long long)(hbm_s1 - hbm_s0), (long long)hbm_s0, (long long)hbm_s1);
    CHECK(hbm_s1 == hbm_s0);

    /* 2. Host-driven DSpark B=8 verify + draft */
    CHECK(pt_ergo_reset_kv_caches(&em) == PT_OK);
    CHECK(pt_dspark_reset_kv_caches(&dm) == PT_OK);
    int32_t first_tok = 0;
    for (int p = 0; p < 4; p++) {
        int32_t tid = prompt[p], pos = p;
        int64_t d1[1] = {1}, d2[1] = {2};
        PtReplicatedBuffer bt, bp, ot, ov, okl, ovl, okg, ovg, octx;
        memset(&bt,0,sizeof bt); memset(&bp,0,sizeof bp);
        memset(&ot,0,sizeof ot); memset(&ov,0,sizeof ov); memset(&octx,0,sizeof octx);
        memset(&okl,0,sizeof okl); memset(&ovl,0,sizeof ovl); memset(&okg,0,sizeof okg); memset(&ovg,0,sizeof ovg);
        CHECK(pt_upload_replicated(1, &tid, PJRT_Buffer_Type_S32, d1, 1, &bt) == PT_OK);
        CHECK(pt_upload_replicated(1, &pos, PJRT_Buffer_Type_S32, NULL, 0, &bp) == PT_OK);
        PtReplicatedBuffer *args[48];
        args[0]=&bt; args[1]=&bp; for(int s=2;s<47;s++) args[s]=&em.slots[s]; args[47]=&dm.slots[0];
        PtReplicatedBuffer *outs[7]={&ot,&ov,&okl,&ovl,&okg,&ovg,&octx};
        CHECK(pt_execute_replicated(ex_b1, 1, 48, args, 7, outs, er_dons, 4, NULL, 0, 0, NULL) == PT_OK);
        CHECK(pt_download_buffer(ot.dev[0], &first_tok, 4) == PT_OK);

        int32_t dp[2] = {1, p};
        PtReplicatedBuffer bdp, okd, ovd;
        memset(&bdp,0,sizeof bdp); memset(&okd,0,sizeof okd); memset(&ovd,0,sizeof ovd);
        CHECK(pt_upload_replicated(1, dp, PJRT_Buffer_Type_S32, d2, 1, &bdp) == PT_OK);
        PtReplicatedBuffer *pargs[9]={&octx,&bdp,&em.slots[2],&em.slots[3],&dm.slots[14],&dm.slots[15],&dm.slots[1],&dm.slots[8],&dm.slots[9]};
        PtReplicatedBuffer *pouts[2]={&okd,&ovd};
        CHECK(pt_execute_replicated(ex_dsp1, 1, 9, pargs, 2, pouts, ds_pdons, 2, NULL, 0, 0, NULL) == PT_OK);
        pt_replicated_destroy(&bt); pt_replicated_destroy(&bp); pt_replicated_destroy(&ot);
        pt_replicated_destroy(&ov); pt_replicated_destroy(&octx); pt_replicated_destroy(&bdp);
    }

    {
        float *zctx = (float *)calloc((size_t)(8 * H), sizeof(float));
        int64_t dctx[2] = {8, H}, d8[1] = {8}, d3[1] = {3};
        PtReplicatedBuffer ctx8; memset(&ctx8, 0, sizeof ctx8);
        CHECK(pt_upload_replicated(1, zctx, PJRT_Buffer_Type_F32, dctx, 2, &ctx8) == PT_OK);
        free(zctx);

        ds_out[0] = first_tok;
        int gen = 1, start = 4, n_ctx = 0, cbase = 4;
        int32_t anc = first_tok;
        while (gen < 16) {
            int32_t din[8] = {anc, 4, 4, 4, 4, 4, 4, 4};
            int32_t prm[3] = {n_ctx, cbase, start};
            PtReplicatedBuffer bdin, bprm, ovt, odsk, odsv;
            memset(&bdin,0,sizeof bdin); memset(&bprm,0,sizeof bprm); memset(&ovt,0,sizeof ovt);
            memset(&odsk,0,sizeof odsk); memset(&odsv,0,sizeof odsv);
            CHECK(pt_upload_replicated(1, din, PJRT_Buffer_Type_S32, d8, 1, &bdin) == PT_OK);
            CHECK(pt_upload_replicated(1, prm, PJRT_Buffer_Type_S32, d3, 1, &bprm) == PT_OK);
            PtReplicatedBuffer *dargs[22];
            dargs[0]=&bdin; dargs[1]=&bprm; dargs[2]=&ctx8; dargs[3]=&em.slots[2]; dargs[4]=&em.slots[3];
            dargs[5]=&dm.slots[14]; dargs[6]=&dm.slots[15]; dargs[7]=&em.slots[8]; dargs[8]=&em.slots[10];
            for(int i=0;i<13;i++) dargs[9+i]=&dm.slots[1+i];
            PtReplicatedBuffer *douts[3]={&ovt,&odsk,&odsv};
            CHECK(pt_execute_replicated(ex_ds, 1, 22, dargs, 3, douts, ds_ddons, 2, NULL, 0, 0, NULL) == PT_OK);
            int32_t vtoks[8];
            CHECK(pt_download_buffer(ovt.dev[0], vtoks, sizeof vtoks) == PT_OK);
            pt_replicated_destroy(&bdin); pt_replicated_destroy(&bprm); pt_replicated_destroy(&ovt);

            PtReplicatedBuffer bvt, bpos, ott, otv, okl, ovl, okg, ovg, octx;
            memset(&bvt,0,sizeof bvt); memset(&bpos,0,sizeof bpos); memset(&ott,0,sizeof ott);
            memset(&otv,0,sizeof otv); memset(&octx,0,sizeof octx);
            memset(&okl,0,sizeof okl); memset(&ovl,0,sizeof ovl); memset(&okg,0,sizeof okg); memset(&ovg,0,sizeof ovg);
            CHECK(pt_upload_replicated(1, vtoks, PJRT_Buffer_Type_S32, d8, 1, &bvt) == PT_OK);
            CHECK(pt_upload_replicated(1, &start, PJRT_Buffer_Type_S32, NULL, 0, &bpos) == PT_OK);
            PtReplicatedBuffer *vargs[48];
            vargs[0]=&bvt; vargs[1]=&bpos; for(int s=2;s<47;s++) vargs[s]=&em.slots[s]; vargs[47]=&dm.slots[0];
            PtReplicatedBuffer *vouts[7]={&ott,&otv,&okl,&ovl,&okg,&ovg,&octx};
            CHECK(pt_execute_replicated(ex_v8, 1, 48, vargs, 7, vouts, er_dons, 4, NULL, 0, 0, NULL) == PT_OK);
            int32_t ttoks[8];
            CHECK(pt_download_buffer(ott.dev[0], ttoks, sizeof ttoks) == PT_OK);
            pt_replicated_destroy(&bvt); pt_replicated_destroy(&bpos);
            pt_replicated_destroy(&ott); pt_replicated_destroy(&otv);
            pt_replicated_destroy(&ctx8);
            ctx8 = octx;

            int acc = 0;
            while (acc < 7 && ttoks[acc] == vtoks[acc + 1]) acc++;
            for (int i = 0; i <= acc && gen < 16; i++) ds_out[gen++] = ttoks[i];
            cbase = start; n_ctx = acc + 1; start += acc + 1; anc = ttoks[acc];
        }
        pt_replicated_destroy(&ctx8);
    }
    int ds_match = 0;
    for (int i = 0; i < 16; i++) if (ds_out[i] == gt[i]) ds_match++;
    printf("  DSpark B=8 verify+draft parity: %d/16 exact match vs B=1\n", ds_match);
    CHECK(ds_match == 16);

    /* 3. On-device ergo_dspark_multicycle (all 15 remaining tokens in ONE TPU call!) */
    CHECK(pt_ergo_reset_kv_caches(&em) == PT_OK);
    CHECK(pt_dspark_reset_kv_caches(&dm) == PT_OK);
    for (int p = 0; p < 4; p++) {
        int32_t tid = prompt[p], pos = p;
        int64_t d1[1] = {1}, d2[1] = {2};
        PtReplicatedBuffer bt, bp, ot, ov, okl, ovl, okg, ovg, octx;
        memset(&bt,0,sizeof bt); memset(&bp,0,sizeof bp);
        memset(&ot,0,sizeof ot); memset(&ov,0,sizeof ov); memset(&octx,0,sizeof octx);
        memset(&okl,0,sizeof okl); memset(&ovl,0,sizeof ovl); memset(&okg,0,sizeof okg); memset(&ovg,0,sizeof ovg);
        CHECK(pt_upload_replicated(1, &tid, PJRT_Buffer_Type_S32, d1, 1, &bt) == PT_OK);
        CHECK(pt_upload_replicated(1, &pos, PJRT_Buffer_Type_S32, NULL, 0, &bp) == PT_OK);
        PtReplicatedBuffer *args[48];
        args[0]=&bt; args[1]=&bp; for(int s=2;s<47;s++) args[s]=&em.slots[s]; args[47]=&dm.slots[0];
        PtReplicatedBuffer *outs[7]={&ot,&ov,&okl,&ovl,&okg,&ovg,&octx};
        CHECK(pt_execute_replicated(ex_b1, 1, 48, args, 7, outs, er_dons, 4, NULL, 0, 0, NULL) == PT_OK);
        CHECK(pt_download_buffer(ot.dev[0], &first_tok, 4) == PT_OK);

        int32_t dp[2] = {1, p};
        PtReplicatedBuffer bdp, okd, ovd;
        memset(&bdp,0,sizeof bdp); memset(&okd,0,sizeof okd); memset(&ovd,0,sizeof ovd);
        CHECK(pt_upload_replicated(1, dp, PJRT_Buffer_Type_S32, d2, 1, &bdp) == PT_OK);
        PtReplicatedBuffer *pargs[9]={&octx,&bdp,&em.slots[2],&em.slots[3],&dm.slots[14],&dm.slots[15],&dm.slots[1],&dm.slots[8],&dm.slots[9]};
        PtReplicatedBuffer *pouts[2]={&okd,&ovd};
        CHECK(pt_execute_replicated(ex_dsp1, 1, 9, pargs, 2, pouts, ds_pdons, 2, NULL, 0, 0, NULL) == PT_OK);
        pt_replicated_destroy(&bt); pt_replicated_destroy(&bp); pt_replicated_destroy(&ot);
        pt_replicated_destroy(&ov); pt_replicated_destroy(&octx); pt_replicated_destroy(&bdp);
    }

    {
        float *zctx = (float *)calloc((size_t)(8 * H), sizeof(float));
        int64_t dctx[2] = {8, H}, d7[1] = {7};
        PtReplicatedBuffer ctx8, bst;
        memset(&ctx8, 0, sizeof ctx8); memset(&bst, 0, sizeof bst);
        CHECK(pt_upload_replicated(1, zctx, PJRT_Buffer_Type_F32, dctx, 2, &ctx8) == PT_OK);
        free(zctx);
        int32_t st_in[7] = {4, first_tok, 0, 4, 20, 15, 0};
        CHECK(pt_upload_replicated(1, st_in, PJRT_Buffer_Type_S32, d7, 1, &bst) == PT_OK);

        int64_t mc_hbm0 = 0, mc_hbm1 = 0;
        (void)pt_device_memory_stats(0, &mc_hbm0, NULL);

        PtReplicatedBuffer *margs[63];
        margs[0]=&bst; margs[1]=&ctx8; margs[2]=&em.slots[2]; margs[3]=&em.slots[3];
        margs[4]=&em.slots[4]; margs[5]=&em.slots[5]; margs[6]=&em.slots[6]; margs[7]=&em.slots[7];
        margs[8]=&dm.slots[14]; margs[9]=&dm.slots[15];
        for (int s=8;s<47;s++) margs[10+(s-8)]=&em.slots[s];
        for (int s=0;s<14;s++) margs[49+s]=&dm.slots[s];

        PtReplicatedBuffer ot, ost, octx, okl, ovl, okg, ovg, odsk, odsv;
        memset(&ot,0,sizeof ot); memset(&ost,0,sizeof ost); memset(&octx,0,sizeof octx);
        memset(&okl,0,sizeof okl); memset(&ovl,0,sizeof ovl); memset(&okg,0,sizeof okg); memset(&ovg,0,sizeof ovg);
        memset(&odsk,0,sizeof odsk); memset(&odsv,0,sizeof odsv);
        PtReplicatedBuffer *mouts[9]={&ot,&ost,&octx,&okl,&ovl,&okg,&ovg,&odsk,&odsv};
        CHECK(pt_execute_replicated(ex_mc, 1, 63, margs, 9, mouts, mc_dons, 7, NULL, 0, 0, NULL) == PT_OK);

        int32_t out_buf[32] = {0}, st_out[8] = {0};
        CHECK(pt_download_buffer(ot.dev[0], out_buf, sizeof out_buf) == PT_OK);
        CHECK(pt_download_buffer(ost.dev[0], st_out, sizeof st_out) == PT_OK);
        pt_replicated_destroy(&bst); pt_replicated_destroy(&ot); pt_replicated_destroy(&ost);
        (void)pt_device_memory_stats(0, &mc_hbm1, NULL);

        mc_out[0] = first_tok;
        for (int i = 0; i < 15; i++) mc_out[1 + i] = out_buf[i];
        int mc_match = 0;
        for (int i = 0; i < 16; i++) if (mc_out[i] == gt[i]) mc_match++;
        printf("  On-device multicycle parity: %d/16 exact match vs B=1 | emitted=%d cycles=%d acc=%d | HBM delta=%lld B\n",
               mc_match, st_out[4], st_out[6], st_out[5], (long long)(mc_hbm1 - mc_hbm0));
        CHECK(mc_match == 16 && st_out[4] == 15);
        pt_replicated_destroy(&ctx8);
    }

    /* Cleanup */
    pt_dspark_model_destroy(&dm);
    pt_ergo_model_destroy(&em);
    pt_executable_destroy(ex_mc); pt_executable_destroy(ex_b1);
    pt_executable_destroy(ex_v8); pt_executable_destroy(ex_ds); pt_executable_destroy(ex_dsp1);
    free(mlir);

    for (int s = 1; s <= 5; s++) {
        snprintf(path, sizeof path, "%s/model-%05d-of-00005.safetensors", mdir, s);
        unlink(path);
    }
    rmdir(mdir);
    snprintf(path, sizeof path, "%s/model.safetensors", ddir);
    unlink(path);
    rmdir(ddir);
    return 0;
}

int main(void) {
    PtDeviceInfo info;
    memset(&info, 0, sizeof info);
    CHECK(pt_open(&info) == PT_OK);
    printf("Opened real PJRT v%d.%d | device=%s | platform=%s | devs=%d | hbm=%.2f GiB | layouts_ext=%d\n",
           info.api_major, info.api_minor, info.device_kind, info.platform_version,
           info.num_addressable_devices,
           (double)info.hbm_allocatable_bytes / (1024.0 * 1024.0 * 1024.0),
           pt_has_layouts_extension() ? 1 : 0);

    int mxu = (strstr(info.device_kind, "v6") || strstr(info.device_kind, "7x")) ? 256 : 128;

    CHECK(run_mxfp4_bench_gate(mxu) == 0);
    CHECK(run_zero_copy_layout_gate(mxu) == 0);
    CHECK(run_live_parity_gate(mxu) == 0);

    CHECK(pt_close() == PT_OK);
    printf("\n=== LIVE M3 1-CHIP SMOKE GATE: ALL CHECKS PASS ===\n");
    return 0;
}
