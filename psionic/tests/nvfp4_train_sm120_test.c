/* Firm reason: 5 (C11 cuda-host.h driver harness for #authority psionic/lib/quant/nvfp4-train.coax on sm_120a:
   loads the coax-emitted .ptxb bundle, verifies L1 PTX/SASS/zero-spill purity, L2 numerical parity vs Coax CPU,
   L3 4096^3 & 8192^3 Tensor Core roofline TFLOP/s, and L4 240-step zealot-probe-15m WSD BPB & DiLoCo replay). */
#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../platform/cuda-host.h"
#include "nvfp4-train-cpu.h"

#define NVT_OP_DY       1u
#define NVT_OP_DGRAD_W  2u
#define NVT_OP_WGRAD_DY 3u
#define NVT_OP_WGRAD_X  4u

#define CHECK_PC(expr) do { \
    PcStatus _st = (expr); \
    if (_st != PC_OK) { \
        fprintf(stderr, "[FAIL] %s:%d: %s -> PcStatus=%d (%s)\n", \
                __FILE__, __LINE__, #expr, (int)_st, pc_log()); \
        exit(1); \
    } \
} while (0)

#define CHECK_TRUE(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        exit(1); \
    } \
} while (0)

typedef struct {
    PcDeviceInfo info;
    PcModule mod;
    PcStream stream;
    PcEvent ev0;
    PcEvent ev1;
    PcKernel k_tok_outer;
    PcKernel k_act_46;
    PcKernel k_amax_chunks;
    PcKernel k_w_outer;
    PcKernel k_w_s6;
    PcKernel k_mxfp8_rows;
    PcKernel k_mxfp8_trans;
    PcKernel k_deq_t_mxfp8;
    PcKernel k_nvfp4_gemm;
    PcKernel k_mxfp8_gemm;
    PcKernel k_bf16_rows;
    PcKernel k_bf16_trans;
    PcKernel k_bf16_gemm;
} NvtGpu;

typedef struct {
    int handwritten_cu_files;
    int ptx_rcp_approx;
    int ptx_mxf4nvf4;
    int ptx_mxf8f6f4;
    int sass_qmma;
    int sass_omma;
    int spill_bytes;
    int stack_bytes;
    int max_regs;
    int total_kernels;
} L1Metrics;

static char *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t rd = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    if (rd != (size_t)sz) { free(buf); return NULL; }
    buf[rd] = '\0';
    if (out_len) *out_len = rd;
    return buf;
}

static int count_substr(const char *hay, const char *needle) {
    int cnt = 0;
    size_t nlen = strlen(needle);
    if (nlen == 0) return 0;
    const char *p = hay;
    while ((p = strstr(p, needle)) != NULL) {
        cnt++;
        p += nlen;
    }
    return cnt;
}

static bool is_legacy_ergo_cu(const char *name) {
    static const char *const legacy[6] = {
        "ergo-cuda.cu",
        "ergo-tp-submoe.cu",
        "ergo-tp16-dspark.cu",
        "ergo-tp16-fast.cu",
        "ergo-tp16.cu",
        "ergo-tp8pp2.cu"
    };
    for (int i = 0; i < 6; i++) {
        if (strcmp(name, legacy[i]) == 0) return true;
    }
    return false;
}

static int count_cu_files_rec(const char *dir_path, bool allow_legacy_ergo) {
    DIR *d = opendir(dir_path);
    CHECK_TRUE(d != NULL, "cannot open required repo directory %s: %s", dir_path, strerror(errno));
    int total = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (strcmp(ent->d_name, "build") == 0) continue;
        char sub[1024];
        int nw = snprintf(sub, sizeof(sub), "%s/%s", dir_path, ent->d_name);
        if (nw <= 0 || (size_t)nw >= sizeof(sub)) continue;
        struct stat st;
        if (stat(sub, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            total += count_cu_files_rec(sub, false);
        } else if (S_ISREG(st.st_mode)) {
            size_t len = strlen(ent->d_name);
            if (len > 3 && strcmp(ent->d_name + len - 3, ".cu") == 0) {
                if (!(allow_legacy_ergo && is_legacy_ergo_cu(ent->d_name))) {
                    total++;
                }
            }
        }
    }
    closedir(d);
    return total;
}

static void assert_dir_exists(const char *path) {
    struct stat st;
    CHECK_TRUE(stat(path, &st) == 0 && S_ISDIR(st.st_mode), "missing required directory %s", path);
}

static int verify_repo_zero_cu(const char *repo_root) {
    char qdir[1024], tdir[1024], pdir[1024], ldir[1024];
    snprintf(qdir, sizeof(qdir), "%s/psionic/lib/quant", repo_root);
    snprintf(ldir, sizeof(ldir), "%s/psionic/lib", repo_root);
    snprintf(tdir, sizeof(tdir), "%s/psionic/tests", repo_root);
    snprintf(pdir, sizeof(pdir), "%s/psionic/platform", repo_root);
    assert_dir_exists(qdir);
    assert_dir_exists(tdir);
    assert_dir_exists(pdir);
    int cu = 0;
    cu += count_cu_files_rec(ldir, false);
    cu += count_cu_files_rec(tdir, false);
    cu += count_cu_files_rec(pdir, true);
    CHECK_TRUE(cu == 0,
               "expected 0 non-legacy .cu files in psionic/{lib,platform,tests}, got %d", cu);
    return cu;
}

static void verify_level1_purity(const char *repo_root, const char *build_dir, L1Metrics *out) {
    memset(out, 0, sizeof(*out));
    out->handwritten_cu_files = verify_repo_zero_cu(repo_root);

    char ptx_path[1024], log_path[1024], sass_path[1024];
    snprintf(ptx_path, sizeof(ptx_path), "%s/obj/nvfp4-train-sm120a.ptx", build_dir);
    snprintf(log_path, sizeof(log_path), "%s/obj/ptxas-sm120a.log", build_dir);
    snprintf(sass_path, sizeof(sass_path), "%s/obj/nvfp4-train-sm120a.sass", build_dir);

    size_t ptx_len = 0, log_len = 0, sass_len = 0;
    char *ptx = read_entire_file(ptx_path, &ptx_len);
    CHECK_TRUE(ptx != NULL && ptx_len > 0, "missing sm_120a PTX at %s", ptx_path);
    out->ptx_rcp_approx = count_substr(ptx, "rcp.approx");
    out->ptx_mxf4nvf4 = count_substr(
        ptx, "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3");
    out->ptx_mxf8f6f4 = count_substr(
        ptx, "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0");
    free(ptx);
    CHECK_TRUE(out->ptx_rcp_approx == 0, "expected 0 rcp.approx in sm_120a PTX, got %d", out->ptx_rcp_approx);
    CHECK_TRUE(out->ptx_mxf4nvf4 >= 1 && out->ptx_mxf8f6f4 >= 1,
               "missing sm_120a block_scale MMA in PTX (mxf4nvf4=%d, mxf8f6f4=%d)",
               out->ptx_mxf4nvf4, out->ptx_mxf8f6f4);

    char *ptxas_log = read_entire_file(log_path, &log_len);
    CHECK_TRUE(ptxas_log != NULL && log_len > 0, "missing ptxas log at %s", log_path);
    PcSpillSummary sp;
    CHECK_PC(pc_verify_ptxas_log_zero_spill(ptxas_log, log_len, 1, &sp));
    free(ptxas_log);
    out->spill_bytes = sp.total_spill_stores_bytes + sp.total_spill_loads_bytes;
    out->stack_bytes = sp.total_stack_frame_bytes;
    out->max_regs = sp.max_regs;
    out->total_kernels = sp.total_kernels;
    CHECK_TRUE(out->spill_bytes == 0 && out->stack_bytes == 0 && out->total_kernels == 13,
               "spill=%d stack=%d kernels=%d", out->spill_bytes, out->stack_bytes, out->total_kernels);

    char *sass = read_entire_file(sass_path, &sass_len);
    CHECK_TRUE(sass != NULL && sass_len > 0, "missing SASS dump at %s", sass_path);
    out->sass_qmma = count_substr(sass, "QMMA.");
    out->sass_omma = count_substr(sass, "OMMA.");
    free(sass);
    CHECK_TRUE(out->sass_qmma + out->sass_omma >= 2,
               "expected native Blackwell QMMA/OMMA in SASS, got QMMA=%d OMMA=%d",
               out->sass_qmma, out->sass_omma);

    printf("[L1 PASS] %d .cu files | rcp.approx=%d | spill=%dB stack=%dB max_regs=%d kernels=%d | "
           "PTX(mxf4nvf4=%d, mxf8f6f4=%d) | SASS(QMMA=%d, OMMA=%d)\n",
           out->handwritten_cu_files, out->ptx_rcp_approx, out->spill_bytes, out->stack_bytes,
           out->max_regs, out->total_kernels, out->ptx_mxf4nvf4, out->ptx_mxf8f6f4,
           out->sass_qmma, out->sass_omma);
}

static PcStatus nvt_gpu_open(NvtGpu *g, const char *ptxb_path) {
    memset(g, 0, sizeof(*g));
    PcStatus st = pc_open(&g->info);
    if (st != PC_OK) return st;
    size_t blen = 0;
    char *bdata = read_entire_file(ptxb_path, &blen);
    CHECK_TRUE(bdata != NULL && blen > 0, "missing .ptxb bundle at %s", ptxb_path);
    double comp_s = 0.0;
    CHECK_PC(pc_compile_bytes(bdata, blen, "nvfp4_train_sm120a", &g->mod, &comp_s));
    free(bdata);
    if (g->info.major == 12 && g->info.minor == 0) {
        CHECK_PC(pc_verify_no_ptx_jit());
    }
    CHECK_PC(pc_stream(&g->stream));
    CHECK_PC(pc_event(&g->ev0));
    CHECK_PC(pc_event(&g->ev1));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_token_outer_scale", &g->k_tok_outer));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_act_tiles_46", &g->k_act_46));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_amax_chunks", &g->k_amax_chunks));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_weight_outer_finalize", &g->k_w_outer));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_weight_tiles_s6", &g->k_w_s6));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_mxfp8_sr_rows", &g->k_mxfp8_rows));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_mxfp8_sr_transpose", &g->k_mxfp8_trans));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_nvfp4_dequant_t_mxfp8_sr", &g->k_deq_t_mxfp8));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_nvfp4_gemm_mma", &g->k_nvfp4_gemm));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_mxfp8_gemm_mma", &g->k_mxfp8_gemm));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_bf16_pack_rows", &g->k_bf16_rows));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_bf16_pack_transpose", &g->k_bf16_trans));
    CHECK_PC(pc_kernel(g->mod, "nvt_k_bf16_gemm_mma", &g->k_bf16_gemm));
    return PC_OK;
}

static void nvt_gpu_close(NvtGpu *g) {
    if (g->ev0) pc_destroy_event(g->ev0);
    if (g->ev1) pc_destroy_event(g->ev1);
    if (g->stream) pc_destroy_stream(g->stream);
    if (g->mod) pc_unload(g->mod);
    memset(g, 0, sizeof(*g));
}

static inline PcArg arg_int(int64_t v) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_INT; a.i = v; return a;
}
static inline PcArg arg_u32(uint32_t v) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_U32; a.i = (int64_t)v; return a;
}
static inline PcArg arg_view(PcBuffer buf, int64_t count) {
    PcArg a; memset(&a, 0, sizeof(a)); a.kind = PC_ARG_VIEW; a.data = buf; a.count = count; return a;
}

static void gpu_quant_act_46(NvtGpu *g, int64_t m, int64_t k,
                             PcBuffer d_x, PcBuffer d_xo, PcBuffer d_xp, PcBuffer d_xs) {
    int64_t nb16 = k / 16;
    PcArg a0[4] = {arg_int(m), arg_int(k), arg_view(d_x, m * k), arg_view(d_xo, m)};
    CHECK_PC(pc_launch_groups(g->k_tok_outer, m, 128, a0, 4, g->stream));
    PcArg a1[6] = {arg_int(m), arg_int(k), arg_view(d_x, m * k), arg_view(d_xo, m),
                   arg_view(d_xp, m * (k / 2)), arg_view(d_xs, m * nb16)};
    CHECK_PC(pc_launch(g->k_act_46, m * nb16, 128, a1, 6, g->stream));
}

static void gpu_quant_w_s6(NvtGpu *g, int64_t n, int64_t k,
                           PcBuffer d_w, PcBuffer d_wc, PcBuffer d_wo, PcBuffer d_wp, PcBuffer d_ws) {
    int64_t total = n * k;
    int64_t chunk = 4096;
    int64_t n_chunks = (total + chunk - 1) / chunk;
    PcArg a0[4] = {arg_int(total), arg_int(chunk), arg_view(d_w, total), arg_view(d_wc, n_chunks)};
    CHECK_PC(pc_launch_groups(g->k_amax_chunks, n_chunks, 128, a0, 4, g->stream));
    PcArg a1[5] = {arg_int(n_chunks), arg_int(0), arg_view(d_wc, n_chunks), arg_view(d_wc, n_chunks), arg_view(d_wo, 1)};
    CHECK_PC(pc_launch(g->k_w_outer, 1, 32, a1, 5, g->stream));
    int64_t tiles = total / 16;
    PcArg a2[6] = {arg_int(tiles), arg_int(0), arg_view(d_w, total), arg_view(d_wo, 1),
                   arg_view(d_wp, total / 2), arg_view(d_ws, tiles)};
    CHECK_PC(pc_launch(g->k_w_s6, tiles, 128, a2, 6, g->stream));
}

static void gpu_nvfp4_gemm(NvtGpu *g, int64_t m, int64_t n, int64_t k,
                           PcBuffer d_xp, PcBuffer d_xs, PcBuffer d_xo,
                           PcBuffer d_wp, PcBuffer d_ws, PcBuffer d_wo,
                           PcBuffer d_y, int block_threads) {
    int64_t warps = ((m + 15) / 16) * ((n + 31) / 32);
    int64_t nb16 = k / 16;
    PcArg args[10] = {
        arg_int(m), arg_int(n), arg_int(k),
        arg_view(d_xp, m * (k / 2)), arg_view(d_xs, m * nb16), arg_view(d_xo, m),
        arg_view(d_wp, n * (k / 2)), arg_view(d_ws, n * nb16), arg_view(d_wo, 1),
        arg_view(d_y, m * n)
    };
    CHECK_PC(pc_launch_warps(g->k_nvfp4_gemm, warps, block_threads, args, 10, g->stream));
}

static void gpu_mxfp8_sr_rows(NvtGpu *g, int64_t rows, int64_t cols, int64_t pad32,
                              uint64_t seed, uint64_t step, uint32_t layer, uint32_t op,
                              PcBuffer d_src, PcBuffer d_e4, PcBuffer d_ue) {
    int64_t nb32 = pad32 / 32;
    PcArg args[10] = {
        arg_int(rows), arg_int(cols), arg_int(pad32),
        arg_int((int64_t)seed), arg_int((int64_t)step), arg_u32(layer), arg_u32(op),
        arg_view(d_src, rows * cols), arg_view(d_e4, rows * pad32), arg_view(d_ue, rows * nb32)
    };
    CHECK_PC(pc_launch(g->k_mxfp8_rows, rows * nb32, 128, args, 10, g->stream));
}

static void gpu_mxfp8_sr_trans(NvtGpu *g, int64_t rows, int64_t cols, int64_t pad32,
                               uint64_t seed, uint64_t step, uint32_t layer, uint32_t op,
                               PcBuffer d_src, PcBuffer d_e4, PcBuffer d_ue) {
    int64_t nb32 = pad32 / 32;
    PcArg args[10] = {
        arg_int(rows), arg_int(cols), arg_int(pad32),
        arg_int((int64_t)seed), arg_int((int64_t)step), arg_u32(layer), arg_u32(op),
        arg_view(d_src, rows * cols), arg_view(d_e4, cols * pad32), arg_view(d_ue, cols * nb32)
    };
    CHECK_PC(pc_launch(g->k_mxfp8_trans, cols * nb32, 128, args, 10, g->stream));
}

static void gpu_deq_t_mxfp8_sr(NvtGpu *g, int64_t src_rows, int64_t src_cols, int64_t pad32, int64_t per_row,
                               uint64_t seed, uint64_t step, uint32_t layer, uint32_t op,
                               PcBuffer d_pk, PcBuffer d_sc, PcBuffer d_out, int64_t out_cnt,
                               PcBuffer d_e4, PcBuffer d_ue) {
    int64_t nb32 = pad32 / 32;
    PcArg args[13] = {
        arg_int(src_rows), arg_int(src_cols), arg_int(pad32), arg_int(per_row),
        arg_int((int64_t)seed), arg_int((int64_t)step), arg_u32(layer), arg_u32(op),
        arg_view(d_pk, src_rows * (src_cols / 2)), arg_view(d_sc, src_rows * (src_cols / 16)),
        arg_view(d_out, out_cnt),
        arg_view(d_e4, src_cols * pad32), arg_view(d_ue, src_cols * nb32)
    };
    CHECK_PC(pc_launch(g->k_deq_t_mxfp8, src_cols * nb32, 128, args, 13, g->stream));
}

static void gpu_mxfp8_gemm(NvtGpu *g, int64_t a_rows, int64_t b_rows, int64_t k32,
                           PcBuffer d_ae, PcBuffer d_as, PcBuffer d_be, PcBuffer d_bs,
                           PcBuffer d_y, int block_threads) {
    int64_t warps = ((a_rows + 15) / 16) * ((b_rows + 31) / 32);
    int64_t nb32 = k32 / 32;
    PcArg args[8] = {
        arg_int(a_rows), arg_int(b_rows), arg_int(k32),
        arg_view(d_ae, a_rows * k32), arg_view(d_as, a_rows * nb32),
        arg_view(d_be, b_rows * k32), arg_view(d_bs, b_rows * nb32),
        arg_view(d_y, a_rows * b_rows)
    };
    CHECK_PC(pc_launch_warps(g->k_mxfp8_gemm, warps, block_threads, args, 8, g->stream));
}

static void gpu_bf16_pack_rows(NvtGpu *g, int64_t rows, int64_t cols, int64_t pad16, PcBuffer d_src, PcBuffer d_dst) {
    int64_t pairs = rows * (pad16 / 2);
    PcArg args[5] = {arg_int(rows), arg_int(cols), arg_int(pad16), arg_view(d_src, rows * cols), arg_view(d_dst, pairs)};
    CHECK_PC(pc_launch(g->k_bf16_rows, pairs, 128, args, 5, g->stream));
}

static void gpu_bf16_pack_trans(NvtGpu *g, int64_t rows, int64_t cols, int64_t pad16, PcBuffer d_src, PcBuffer d_dst) {
    int64_t pairs = cols * (pad16 / 2);
    PcArg args[5] = {arg_int(rows), arg_int(cols), arg_int(pad16), arg_view(d_src, rows * cols), arg_view(d_dst, pairs)};
    CHECK_PC(pc_launch(g->k_bf16_trans, pairs, 128, args, 5, g->stream));
}

static void gpu_bf16_gemm(NvtGpu *g, int64_t a_rows, int64_t b_rows, int64_t k16,
                          PcBuffer d_a, PcBuffer d_b, PcBuffer d_y) {
    int64_t warps = ((a_rows + 15) / 16) * ((b_rows + 31) / 32);
    PcArg args[6] = {
        arg_int(a_rows), arg_int(b_rows), arg_int(k16),
        arg_view(d_a, a_rows * (k16 / 2)), arg_view(d_b, b_rows * (k16 / 2)), arg_view(d_y, a_rows * b_rows)
    };
    CHECK_PC(pc_launch_warps(g->k_bf16_gemm, warps, 128, args, 6, g->stream));
}

typedef struct {
    double max_nvfp4_rel_err;
    double max_mxfp8_rel_err;
    double mse46_over_mse6;
    double sr_max_sigma;
    int extreme_nan_or_nonzero_orth;
} L2Metrics;

static float host_dequant_nvfp4(uint8_t pk_byte, int odd, uint8_t sb_byte, float outer) {
    static const float tab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint32_t nib = odd ? ((uint32_t)pk_byte >> 4) : ((uint32_t)pk_byte & 15u);
    float v = tab[nib & 7u];
    if (nib & 8u) v = -v;
    uint32_t c = (uint32_t)sb_byte & 0x7Fu;
    float s = 0.0f;
    if (c > 0 && c < 8) s = (float)c * 0.001953125f;
    else if (c >= 8 && c < 0x7Fu) {
        uint32_t bits = (0x3C00u + (c << 4)) << 16;
        memcpy(&s, &bits, 4);
    }
    return v * (s * outer);
}

static float host_dequant_e4m3(uint8_t b, uint8_t ue) {
    uint32_t c = (uint32_t)b & 0x7Fu;
    float v = 0.0f;
    if (c > 0 && c < 8) v = (float)c * 0.001953125f;
    else if (c >= 8 && c < 0x7Fu) {
        uint32_t bits = (0x3C00u + (c << 4)) << 16;
        memcpy(&v, &bits, 4);
    }
    if (b & 0x80u) v = -v;
    float sc = 0.0f;
    if (ue == 0u) { uint32_t u0 = 0x00400000u; memcpy(&sc, &u0, 4); }
    else if (ue < 0xFFu) { uint32_t u1 = ((uint32_t)ue) << 23; memcpy(&sc, &u1, 4); }
    return v * sc;
}

static void verify_level2_parity(NvtGpu *g, L2Metrics *out) {
    memset(out, 0, sizeof(*out));
    const int64_t shapes[][3] = {
        {1, 1, 64}, {1, 32, 64}, {1, 65, 64},
        {17, 32, 64}, {17, 65, 128}, {64, 64, 128},
        {129, 65, 96}, {4096, 4096, 4096}
    };
    const int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));

    for (int si = 0; si < n_shapes; si++) {
        int64_t m = shapes[si][0], n = shapes[si][1], k = shapes[si][2];
        bool is_4k = (m == 4096);
        int64_t nb16 = k / 16, k32 = ((k + 31) / 32) * 32, nb32 = k32 / 32;
        float *hx = (float *)malloc((size_t)(m * k) * sizeof(float));
        float *hw = (float *)malloc((size_t)(n * k) * sizeof(float));
        float *hy_gpu = (float *)malloc((size_t)(m * n) * sizeof(float));
        float *hy_ref = (float *)malloc((size_t)(is_4k ? (8 * n) : (m * n)) * sizeof(float));
        uint64_t st = (uint64_t)(0x13579BDFULL + (uint64_t)si * 99991ULL);
        for (int64_t i = 0; i < m * k; i++) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            hx[i] = (float)((int32_t)((st >> 33) % 257) - 128) * 0.03125f;
        }
        for (int64_t i = 0; i < n * k; i++) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            hw[i] = (float)((int32_t)((st >> 33) % 257) - 128) * 0.015625f;
        }

        PcBuffer d_x = 0, d_w = 0, d_xo = 0, d_xp = 0, d_xs = 0, d_wc = 0, d_wo = 0, d_wp = 0, d_ws = 0, d_y = 0;
        PcBuffer d_ae = 0, d_as = 0, d_be = 0, d_bs = 0;
        int64_t n_wc = (n * k + 4095) / 4096;
        CHECK_PC(pc_alloc((size_t)(m * k) * 4u, &d_x));
        CHECK_PC(pc_alloc((size_t)(n * k) * 4u, &d_w));
        CHECK_PC(pc_alloc((size_t)m * 4u, &d_xo));
        CHECK_PC(pc_alloc((size_t)(m * (k / 2)), &d_xp));
        CHECK_PC(pc_alloc((size_t)(m * nb16), &d_xs));
        CHECK_PC(pc_alloc((size_t)n_wc * 4u, &d_wc));
        CHECK_PC(pc_alloc(4u, &d_wo));
        CHECK_PC(pc_alloc((size_t)(n * (k / 2)), &d_wp));
        CHECK_PC(pc_alloc((size_t)(n * nb16), &d_ws));
        CHECK_PC(pc_alloc((size_t)(m * n) * 4u, &d_y));
        CHECK_PC(pc_alloc((size_t)(m * k32), &d_ae));
        CHECK_PC(pc_alloc((size_t)(m * nb32), &d_as));
        CHECK_PC(pc_alloc((size_t)(n * k32), &d_be));
        CHECK_PC(pc_alloc((size_t)(n * nb32), &d_bs));

        CHECK_PC(pc_upload(d_x, hx, (size_t)(m * k) * 4u, g->stream));
        CHECK_PC(pc_upload(d_w, hw, (size_t)(n * k) * 4u, g->stream));
        gpu_quant_act_46(g, m, k, d_x, d_xo, d_xp, d_xs);
        gpu_quant_w_s6(g, n, k, d_w, d_wc, d_wo, d_wp, d_ws);

        uint8_t *hxp = (uint8_t *)malloc((size_t)(m * (k / 2)));
        uint8_t *hxs = (uint8_t *)malloc((size_t)(m * nb16));
        float   *hxo = (float *)malloc((size_t)m * 4u);
        uint8_t *hwp = (uint8_t *)malloc((size_t)(n * (k / 2)));
        uint8_t *hws = (uint8_t *)malloc((size_t)(n * nb16));
        float    hwo = 0.0f;
        CHECK_PC(pc_download(hxp, d_xp, (size_t)(m * (k / 2)), g->stream));
        CHECK_PC(pc_download(hxs, d_xs, (size_t)(m * nb16), g->stream));
        CHECK_PC(pc_download(hxo, d_xo, (size_t)m * 4u, g->stream));
        CHECK_PC(pc_download(hwp, d_wp, (size_t)(n * (k / 2)), g->stream));
        CHECK_PC(pc_download(hws, d_ws, (size_t)(n * nb16), g->stream));
        CHECK_PC(pc_download(&hwo, d_wo, 4u, g->stream));
        CHECK_PC(pc_sync_stream(g->stream));

        const int64_t check_rows_4k[8] = {0, 1, 15, 16, 127, 128, 2047, 4095};
        if (!is_4k) {
            int64_t wps = ((m + 15) / 16) * ((n + 31) / 32);
            for (int64_t wp = 0; wp < wps; wp++) {
                nvt_k_nvfp4_gemm_mma(
                    wp, m, n, k,
                    (coax_v_u8){hxp, m * (k / 2)}, (coax_v_u8){hxs, m * nb16}, (coax_v_f32){hxo, m},
                    (coax_v_u8){hwp, n * (k / 2)}, (coax_v_u8){hws, n * nb16}, (coax_v_f32){&hwo, 1},
                    (coax_v_f32){hy_ref, m * n});
            }
        } else {
            for (int ri = 0; ri < 8; ri++) {
                int64_t r = check_rows_4k[ri];
                int64_t nt32 = (n + 31) / 32;
                for (int64_t ct = 0; ct < nt32; ct++) {
                    nvt_k_nvfp4_gemm_mma(
                        ct, 1, n, k,
                        (coax_v_u8){hxp + r * (k / 2), k / 2}, (coax_v_u8){hxs + r * nb16, nb16}, (coax_v_f32){hxo + r, 1},
                        (coax_v_u8){hwp, n * (k / 2)}, (coax_v_u8){hws, n * nb16}, (coax_v_f32){&hwo, 1},
                        (coax_v_f32){hy_ref + ri * n, n});
                }
            }
        }

        int bt_list[2] = {128, 64};
        int n_bt = is_4k ? 1 : 2;
        for (int bi = 0; bi < n_bt; bi++) {
            gpu_nvfp4_gemm(g, m, n, k, d_xp, d_xs, d_xo, d_wp, d_ws, d_wo, d_y, bt_list[bi]);
            CHECK_PC(pc_download(hy_gpu, d_y, (size_t)(m * n) * 4u, g->stream));
            CHECK_PC(pc_sync_stream(g->stream));
            int64_t r_cnt = is_4k ? 8 : m;
            for (int64_t ri = 0; ri < r_cnt; ri++) {
                int64_t r = is_4k ? check_rows_4k[ri] : ri;
                for (int64_t c = 0; c < n; c++) {
                    double gv = (double)hy_gpu[r * n + c];
                    double rv = (double)hy_ref[ri * n + c];
                    double rel = fabs(gv - rv) / (1.0 + fabs(rv));
                    if (rel > out->max_nvfp4_rel_err) out->max_nvfp4_rel_err = rel;
                    CHECK_TRUE(rel <= 1.0e-5, "NVFP4 mismatch shape=(%lld,%lld,%lld) bt=%d [%lld,%lld]: gpu=%g ref=%g rel=%g",
                               (long long)m, (long long)n, (long long)k, bt_list[bi], (long long)r, (long long)c, gv, rv, rel);
                }
            }
        }

        gpu_mxfp8_sr_rows(g, m, k, k32, 0x20261228ULL, (uint64_t)si, 1u, NVT_OP_DY, d_x, d_ae, d_as);
        gpu_mxfp8_sr_rows(g, n, k, k32, 0x20261228ULL, (uint64_t)si, 1u, NVT_OP_DGRAD_W, d_w, d_be, d_bs);
        uint8_t *hae = (uint8_t *)malloc((size_t)(m * k32));
        uint8_t *has = (uint8_t *)malloc((size_t)(m * nb32));
        uint8_t *hbe = (uint8_t *)malloc((size_t)(n * k32));
        uint8_t *hbs = (uint8_t *)malloc((size_t)(n * nb32));
        CHECK_PC(pc_download(hae, d_ae, (size_t)(m * k32), g->stream));
        CHECK_PC(pc_download(has, d_as, (size_t)(m * nb32), g->stream));
        CHECK_PC(pc_download(hbe, d_be, (size_t)(n * k32), g->stream));
        CHECK_PC(pc_download(hbs, d_bs, (size_t)(n * nb32), g->stream));
        CHECK_PC(pc_sync_stream(g->stream));

        if (!is_4k) {
            int64_t wps = ((m + 15) / 16) * ((n + 31) / 32);
            for (int64_t wp = 0; wp < wps; wp++) {
                nvt_k_mxfp8_gemm_mma(
                    wp, m, n, k32,
                    (coax_v_u8){hae, m * k32}, (coax_v_u8){has, m * nb32},
                    (coax_v_u8){hbe, n * k32}, (coax_v_u8){hbs, n * nb32},
                    (coax_v_f32){hy_ref, m * n});
            }
        } else {
            for (int ri = 0; ri < 8; ri++) {
                int64_t r = check_rows_4k[ri];
                int64_t nt32 = (n + 31) / 32;
                for (int64_t ct = 0; ct < nt32; ct++) {
                    nvt_k_mxfp8_gemm_mma(
                        ct, 1, n, k32,
                        (coax_v_u8){hae + r * k32, k32}, (coax_v_u8){has + r * nb32, nb32},
                        (coax_v_u8){hbe, n * k32}, (coax_v_u8){hbs, n * nb32},
                        (coax_v_f32){hy_ref + ri * n, n});
                }
            }
        }

        for (int bi = 0; bi < n_bt; bi++) {
            gpu_mxfp8_gemm(g, m, n, k32, d_ae, d_as, d_be, d_bs, d_y, bt_list[bi]);
            CHECK_PC(pc_download(hy_gpu, d_y, (size_t)(m * n) * 4u, g->stream));
            CHECK_PC(pc_sync_stream(g->stream));
            int64_t r_cnt = is_4k ? 8 : m;
            for (int64_t ri = 0; ri < r_cnt; ri++) {
                int64_t r = is_4k ? check_rows_4k[ri] : ri;
                for (int64_t c = 0; c < n; c++) {
                    double gv = (double)hy_gpu[r * n + c];
                    double rv = (double)hy_ref[ri * n + c];
                    double rel = fabs(gv - rv) / (1.0 + fabs(rv));
                    if (rel > out->max_mxfp8_rel_err) out->max_mxfp8_rel_err = rel;
                    CHECK_TRUE(rel <= 1.0e-5, "MXFP8 mismatch shape=(%lld,%lld,%lld) bt=%d [%lld,%lld]: gpu=%g ref=%g rel=%g",
                               (long long)m, (long long)n, (long long)k, bt_list[bi], (long long)r, (long long)c, gv, rv, rel);
                }
            }
        }

        free(hae); free(has); free(hbe); free(hbs);
        free(hxp); free(hxs); free(hxo); free(hwp); free(hws);
        free(hx); free(hw); free(hy_gpu); free(hy_ref);
        pc_free(d_x); pc_free(d_w); pc_free(d_xo); pc_free(d_xp); pc_free(d_xs);
        pc_free(d_wc); pc_free(d_wo); pc_free(d_wp); pc_free(d_ws); pc_free(d_y);
        pc_free(d_ae); pc_free(d_as); pc_free(d_be); pc_free(d_bs);
    }

    /* Gate 2 3D-2a & 3D-2b live GPU extreme 6e25 / UE8M0=246 orthogonal-zero checks (0 * Inf == 0, never NaN) */
    {
        float x_big[32], w_big[32], y_big[4];
        memset(x_big, 0, sizeof(x_big)); memset(w_big, 0, sizeof(w_big));
        x_big[0] = 6.0e25f; w_big[0] = 6.0e25f;
        PcBuffer dx = 0, dw = 0, dxo = 0, dxp = 0, dxs = 0, dwc = 0, dwo = 0, dwp = 0, dws = 0, dy = 0;
        CHECK_PC(pc_alloc(sizeof(x_big), &dx)); CHECK_PC(pc_alloc(sizeof(w_big), &dw));
        CHECK_PC(pc_alloc(8u, &dxo)); CHECK_PC(pc_alloc(16u, &dxp)); CHECK_PC(pc_alloc(2u, &dxs));
        CHECK_PC(pc_alloc(4u, &dwc)); CHECK_PC(pc_alloc(4u, &dwo)); CHECK_PC(pc_alloc(16u, &dwp)); CHECK_PC(pc_alloc(2u, &dws));
        CHECK_PC(pc_alloc(sizeof(y_big), &dy));
        CHECK_PC(pc_upload(dx, x_big, sizeof(x_big), g->stream));
        CHECK_PC(pc_upload(dw, w_big, sizeof(w_big), g->stream));
        gpu_quant_act_46(g, 2, 16, dx, dxo, dxp, dxs);
        gpu_quant_w_s6(g, 2, 16, dw, dwc, dwo, dwp, dws);
        for (int bi = 0; bi < 2; bi++) {
            int bt = (bi == 0) ? 128 : 64;
            gpu_nvfp4_gemm(g, 2, 2, 16, dxp, dxs, dxo, dwp, dws, dwo, dy, bt);
            CHECK_PC(pc_download(y_big, dy, sizeof(y_big), g->stream));
            CHECK_PC(pc_sync_stream(g->stream));
            if (!(isinf(y_big[0]) && y_big[0] > 0.0f && y_big[1] == 0.0f && y_big[2] == 0.0f && y_big[3] == 0.0f &&
                  !isnan(y_big[1]) && !isnan(y_big[2]) && !isnan(y_big[3]))) {
                out->extreme_nan_or_nonzero_orth++;
            }
        }

        float amx[64], bmx[64], ymx[4];
        PcBuffer da = 0, db = 0, dae = 0, das = 0, dbe = 0, dbs = 0;
        CHECK_PC(pc_alloc(sizeof(amx), &da)); CHECK_PC(pc_alloc(sizeof(bmx), &db));
        CHECK_PC(pc_alloc(64u, &dae)); CHECK_PC(pc_alloc(2u, &das));
        CHECK_PC(pc_alloc(64u, &dbe)); CHECK_PC(pc_alloc(2u, &dbs));
        for (int mode = 0; mode < 2; mode++) {
            memset(amx, 0, sizeof(amx)); memset(bmx, 0, sizeof(bmx));
            amx[0] = (mode == 0) ? 3.0e20f : INFINITY;
            bmx[0] = (mode == 0) ? 3.0e20f : INFINITY;
            CHECK_PC(pc_upload(da, amx, sizeof(amx), g->stream));
            CHECK_PC(pc_upload(db, bmx, sizeof(bmx), g->stream));
            gpu_mxfp8_sr_rows(g, 2, 32, 32, 0x77ULL, (uint64_t)(mode + 1), 0u, NVT_OP_DY, da, dae, das);
            if (mode == 0) gpu_mxfp8_sr_rows(g, 2, 32, 32, 0x77ULL, 1ULL, 0u, NVT_OP_DGRAD_W, db, dbe, dbs);
            else gpu_mxfp8_sr_trans(g, 32, 2, 32, 0x77ULL, 2ULL, 0u, NVT_OP_WGRAD_DY, db, dbe, dbs);
            for (int bi = 0; bi < 2; bi++) {
                int bt = (bi == 0) ? 128 : 64;
                gpu_mxfp8_gemm(g, 2, 2, 32, dae, das, dbe, dbs, dy, bt);
                CHECK_PC(pc_download(ymx, dy, sizeof(ymx), g->stream));
                CHECK_PC(pc_sync_stream(g->stream));
                if (!(isinf(ymx[0]) && ymx[0] > 0.0f && ymx[1] == 0.0f && ymx[2] == 0.0f && ymx[3] == 0.0f &&
                      !isnan(ymx[1]) && !isnan(ymx[2]) && !isnan(ymx[3]))) {
                    out->extreme_nan_or_nonzero_orth++;
                }
            }
        }
        pc_free(da); pc_free(db); pc_free(dae); pc_free(das); pc_free(dbe); pc_free(dbs);
        pc_free(dx); pc_free(dw); pc_free(dxo); pc_free(dxp); pc_free(dxs);
        pc_free(dwc); pc_free(dwo); pc_free(dwp); pc_free(dws); pc_free(dy);

        /* Gate 2 Warp-1 / Warp-2 sm_extreme[2][4] regression on 64x64x128 MXFP8 CTA:
           Warp 0 (A rows 0..31) is all 0.0f (UE8M0 <= 190), while A row 32 (Warp 1) and
           B col 0 (Warp 2) hold orthogonal 6.0e25f / +Inf entries across k=0..127 (and B col 2
           holds a non-orthogonal 6.0e25f / +Inf entry so [32,2] == +Inf while all other 4,095
           outputs must be exact 0.0f with 0 NaNs). */
        {
            const int64_t m64 = 64, n64 = 64, k128 = 128, nb = 4;
            float *ha64 = (float *)calloc((size_t)(m64 * k128), sizeof(float));
            float *hb64 = (float *)calloc((size_t)(n64 * k128), sizeof(float));
            float *hy64 = (float *)calloc((size_t)(m64 * n64), sizeof(float));
            PcBuffer d_a64 = 0, d_b64 = 0, d_ae64 = 0, d_as64 = 0, d_be64 = 0, d_bs64 = 0, d_y64 = 0;
            CHECK_PC(pc_alloc((size_t)(m64 * k128) * 4u, &d_a64));
            CHECK_PC(pc_alloc((size_t)(n64 * k128) * 4u, &d_b64));
            CHECK_PC(pc_alloc((size_t)(m64 * k128), &d_ae64));
            CHECK_PC(pc_alloc((size_t)(m64 * nb), &d_as64));
            CHECK_PC(pc_alloc((size_t)(n64 * k128), &d_be64));
            CHECK_PC(pc_alloc((size_t)(n64 * nb), &d_bs64));
            CHECK_PC(pc_alloc((size_t)(m64 * n64) * 4u, &d_y64));

            for (int mode = 0; mode < 2; mode++) {
                float big_v = (mode == 0) ? 6.0e25f : INFINITY;
                memset(ha64, 0, (size_t)(m64 * k128) * 4u);
                memset(hb64, 0, (size_t)(n64 * k128) * 4u);
                /* A row 32 (Warp 1 in load_stage): big_v at k=0 (stage 0) and k=64 (stage 1) */
                ha64[32 * k128 + 0]  = big_v;
                ha64[32 * k128 + 64] = big_v;
                /* B col 0 (Warp 2 in load_stage): orthogonal big_v at k=1 (stage 0) and k=65 (stage 1) */
                hb64[0 * k128 + 1]   = big_v;
                hb64[0 * k128 + 65]  = big_v;
                /* B col 2 (Warp 2 in load_stage): aligned big_v at k=0 so out[32,2] == +Inf */
                hb64[2 * k128 + 0]   = big_v;

                CHECK_PC(pc_upload(d_a64, ha64, (size_t)(m64 * k128) * 4u, g->stream));
                CHECK_PC(pc_upload(d_b64, hb64, (size_t)(n64 * k128) * 4u, g->stream));
                gpu_mxfp8_sr_rows(g, m64, k128, k128, 0x9191ULL, (uint64_t)(mode + 1), 0u, NVT_OP_DY, d_a64, d_ae64, d_as64);
                gpu_mxfp8_sr_rows(g, n64, k128, k128, 0x9191ULL, (uint64_t)(mode + 1), 0u, NVT_OP_DGRAD_W, d_b64, d_be64, d_bs64);

                for (int rep = 0; rep < 8; rep++) {
                    gpu_mxfp8_gemm(g, m64, n64, k128, d_ae64, d_as64, d_be64, d_bs64, d_y64, 128);
                    CHECK_PC(pc_download(hy64, d_y64, (size_t)(m64 * n64) * 4u, g->stream));
                    CHECK_PC(pc_sync_stream(g->stream));
                    for (int64_t r = 0; r < m64; r++) {
                        for (int64_t c = 0; c < n64; c++) {
                            float v = hy64[r * n64 + c];
                            if (r == 32 && c == 2) {
                                if (!(isinf(v) && v > 0.0f)) out->extreme_nan_or_nonzero_orth++;
                            } else {
                                if (isnan(v) || v != 0.0f) out->extreme_nan_or_nonzero_orth++;
                            }
                        }
                    }
                }
            }

            pc_free(d_a64); pc_free(d_b64); pc_free(d_ae64); pc_free(d_as64);
            pc_free(d_be64); pc_free(d_bs64); pc_free(d_y64);
            free(ha64); free(hb64); free(hy64);
        }

        CHECK_TRUE(out->extreme_nan_or_nonzero_orth == 0, "extreme 6e25 / UE8M0=246 0*Inf check failed (%d)",
                   out->extreme_nan_or_nonzero_orth);
    }

    /* Live GPU '4/6' MSE <= '6' MSE & 4,096-draw Philox SR unbiasedness + 0-bit-diff replay */
    {
        float cliff[64 * 16];
        uint32_t st = 98765u;
        for (int tr = 0; tr < 64; tr++) {
            float s6 = 0.5f + (float)(tr % 9) * 0.25f;
            for (int j = 0; j < 16; j++) {
                st = (st * 1103515245u + 12345u) & 0x7FFFFFFFu;
                float mag = (4.35f + (float)(st % 55u) * 0.01f) * s6;
                if (j == (tr & 15)) mag = 6.0f * s6;
                cliff[tr * 16 + j] = (st & 16u) ? -mag : mag;
            }
        }
        PcBuffer dx = 0, dxo = 0, dxp46 = 0, dxs46 = 0, dxp6 = 0, dxs6 = 0;
        CHECK_PC(pc_alloc(sizeof(cliff), &dx));
        CHECK_PC(pc_alloc(64u * 4u, &dxo));
        CHECK_PC(pc_alloc(64u * 8u, &dxp46)); CHECK_PC(pc_alloc(64u, &dxs46));
        CHECK_PC(pc_alloc(64u * 8u, &dxp6));  CHECK_PC(pc_alloc(64u, &dxs6));
        CHECK_PC(pc_upload(dx, cliff, sizeof(cliff), g->stream));
        gpu_quant_act_46(g, 64, 16, dx, dxo, dxp46, dxs46);
        float hxo[64]; uint8_t hp46[512], hs46[64], hp6[512], hs6[64];
        CHECK_PC(pc_download(hxo, dxo, sizeof(hxo), g->stream));
        CHECK_PC(pc_download(hp46, dxp46, sizeof(hp46), g->stream));
        CHECK_PC(pc_download(hs46, dxs46, sizeof(hs46), g->stream));
        CHECK_PC(pc_sync_stream(g->stream));
        for (int tr = 0; tr < 64; tr++) {
            PcBuffer dtr_o = 0;
            CHECK_PC(pc_alloc(4u, &dtr_o));
            CHECK_PC(pc_upload(dtr_o, &hxo[tr], 4u, g->stream));
            PcArg a6[6] = {arg_int(1), arg_int(tr), arg_view(dx + (uint64_t)(tr * 64), 16), arg_view(dtr_o, 1),
                           arg_view(dxp6, 512), arg_view(dxs6, 64)};
            CHECK_PC(pc_launch(g->k_w_s6, 1, 32, a6, 6, g->stream));
            CHECK_PC(pc_sync_stream(g->stream));
            pc_free(dtr_o);
        }
        CHECK_PC(pc_download(hp6, dxp6, sizeof(hp6), g->stream));
        CHECK_PC(pc_download(hs6, dxs6, sizeof(hs6), g->stream));
        CHECK_PC(pc_sync_stream(g->stream));
        double sse46 = 0.0, sse6 = 0.0;
        for (int tr = 0; tr < 64; tr++) {
            double r46 = 0.0, r6 = 0.0;
            for (int j = 0; j < 16; j++) {
                double q46 = (double)host_dequant_nvfp4(hp46[tr * 8 + (j >> 1)], j & 1, hs46[tr], hxo[tr]);
                double q6  = (double)host_dequant_nvfp4(hp6[tr * 8 + (j >> 1)],  j & 1, hs6[tr],  hxo[tr]);
                double xj  = (double)cliff[tr * 16 + j];
                r46 += (q46 - xj) * (q46 - xj);
                r6  += (q6 - xj) * (q6 - xj);
            }
            CHECK_TRUE(r46 <= r6 + 1e-12, "row %d mse46=%g > mse6=%g", tr, r46, r6);
            sse46 += r46; sse6 += r6;
        }
        out->mse46_over_mse6 = sse46 / sse6;
        CHECK_TRUE(sse46 * 4.0 < sse6, "expected 4x cliff MSE reduction, got ratio=%g", out->mse46_over_mse6);
        pc_free(dx); pc_free(dxo); pc_free(dxp46); pc_free(dxs46); pc_free(dxp6); pc_free(dxs6);

        float blk[32]; memset(blk, 0, sizeof(blk));
        blk[0] = 112.0f; blk[1] = 0.265625f; blk[2] = -0.83f; blk[3] = 0.00077f;
        PcBuffer db = 0, de = 0, ds = 0, de2 = 0, ds2 = 0;
        CHECK_PC(pc_alloc(sizeof(blk), &db));
        CHECK_PC(pc_alloc(32u, &de));  CHECK_PC(pc_alloc(1u, &ds));
        CHECK_PC(pc_alloc(32u, &de2)); CHECK_PC(pc_alloc(1u, &ds2));
        CHECK_PC(pc_upload(db, blk, sizeof(blk), g->stream));
        double sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
        uint8_t he[32], hs = 0, he2[32], hs2 = 0;
        for (int step = 0; step < 4096; step++) {
            gpu_mxfp8_sr_rows(g, 1, 32, 32, 0x20261225CAFEF00DULL, (uint64_t)step, 5u, NVT_OP_DY, db, de, ds);
            CHECK_PC(pc_download(he, de, 32u, g->stream));
            CHECK_PC(pc_download(&hs, ds, 1u, g->stream));
            if (step == 1337) {
                gpu_mxfp8_sr_rows(g, 1, 32, 32, 0x20261225CAFEF00DULL, 1337ULL, 5u, NVT_OP_DY, db, de2, ds2);
                CHECK_PC(pc_download(he2, de2, 32u, g->stream));
                CHECK_PC(pc_download(&hs2, ds2, 1u, g->stream));
            }
            CHECK_PC(pc_sync_stream(g->stream));
            if (step == 1337) {
                CHECK_TRUE(hs == hs2 && memcmp(he, he2, 32u) == 0, "MXFP8 SR replay bit-diff at step 1337");
            }
            sum1 += (double)host_dequant_e4m3(he[1], hs);
            sum2 += (double)host_dequant_e4m3(he[2], hs);
            sum3 += (double)host_dequant_e4m3(he[3], hs);
        }
        double z1 = fabs(sum1 / 4096.0 - (double)blk[1]) / sqrt(0.5 * 0.5 * 0.03125 * 0.03125 / 4096.0);
        double p2 = ((double)(-blk[2]) - 0.8125) / 0.0625;
        double z2 = fabs(sum2 / 4096.0 - (double)blk[2]) / sqrt(p2 * (1.0 - p2) * 0.0625 * 0.0625 / 4096.0);
        double g3 = 1.0 / 2048.0, p3 = ((double)blk[3] - g3) / g3;
        double z3 = fabs(sum3 / 4096.0 - (double)blk[3]) / sqrt(p3 * (1.0 - p3) * g3 * g3 / 4096.0);
        out->sr_max_sigma = fmax(z1, fmax(z2, z3));
        CHECK_TRUE(out->sr_max_sigma <= 3.0, "Philox SR z-score exceeded 3 sigma: %g", out->sr_max_sigma);
        pc_free(db); pc_free(de); pc_free(ds); pc_free(de2); pc_free(ds2);
    }

    printf("[L2 PASS] max_nvfp4_rel_err=%.3e | max_mxfp8_rel_err=%.3e | mse46/mse6=%.4f | "
           "sr_max_z=%.3f sigma | extreme_3D_failures=%d\n",
           out->max_nvfp4_rel_err, out->max_mxfp8_rel_err, out->mse46_over_mse6,
           out->sr_max_sigma, out->extreme_nan_or_nonzero_orth);
}

typedef struct {
    double copy_bw_gbps;
    double peak_4k_fp16_tc_tflops;
    double sustained_8k_fp16_tc_tflops;
    double bf16_4k_tflops;
    double nvfp4_4k_tflops;
    double mxfp8_4k_tflops;
    double bf16_8k_tflops;
    double nvfp4_8k_tflops;
    double mxfp8_8k_tflops;
    double sm_clock_mhz;
    double sm120_bf16_ceiling_tflops;
    double sm120_fp8_ceiling_tflops;
    double sm120_fp4_ceiling_tflops;
    double nvfp4_pct_fp4_ceiling_4k;
    double mxfp8_pct_fp8_ceiling_4k;
    double nvfp4_pct_bf16_ceiling_4k;
    double mxfp8_pct_bf16_ceiling_4k;
    double nvfp4_vs_bf16_speedup_4k;
    double mxfp8_vs_bf16_speedup_4k;
} L3Metrics;

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static void bench_cube_gemms(NvtGpu *g, int64_t dim, double *out_bf16, double *out_nvfp4, double *out_mxfp8) {
    int64_t m = dim, n = dim, k = dim;
    int64_t nb16 = k / 16, nb32 = k / 32;
    PcBuffer d_bf_a = 0, d_bf_b = 0;
    PcBuffer d_xp = 0, d_xs = 0, d_xo = 0, d_wp = 0, d_ws = 0, d_wo = 0;
    PcBuffer d_ae = 0, d_as = 0, d_be = 0, d_bs = 0, d_y = 0;

    CHECK_PC(pc_alloc((size_t)(m * (k / 2)) * 4u, &d_bf_a));
    CHECK_PC(pc_alloc((size_t)(n * (k / 2)) * 4u, &d_bf_b));
    CHECK_PC(pc_alloc((size_t)(m * (k / 2)), &d_xp));
    CHECK_PC(pc_alloc((size_t)(m * nb16), &d_xs));
    CHECK_PC(pc_alloc((size_t)m * 4u, &d_xo));
    CHECK_PC(pc_alloc((size_t)(n * (k / 2)), &d_wp));
    CHECK_PC(pc_alloc((size_t)(n * nb16), &d_ws));
    CHECK_PC(pc_alloc(4u, &d_wo));
    CHECK_PC(pc_alloc((size_t)(m * k), &d_ae));
    CHECK_PC(pc_alloc((size_t)(m * nb32), &d_as));
    CHECK_PC(pc_alloc((size_t)(n * k), &d_be));
    CHECK_PC(pc_alloc((size_t)(n * nb32), &d_bs));
    CHECK_PC(pc_alloc((size_t)(m * n) * 4u, &d_y));

    CHECK_PC(pc_fill(d_bf_a, 0x3C003C00u, (size_t)(m * (k / 2)), g->stream));
    CHECK_PC(pc_fill(d_bf_b, 0x3C003C00u, (size_t)(n * (k / 2)), g->stream));
    CHECK_PC(pc_fill(d_xp, 0x22222222u, (size_t)(m * (k / 2)) / 4u, g->stream));
    CHECK_PC(pc_fill(d_xs, 0x38383838u, (size_t)(m * nb16) / 4u, g->stream));
    CHECK_PC(pc_fill(d_xo, 0x3F800000u, (size_t)m, g->stream));
    CHECK_PC(pc_fill(d_wp, 0x22222222u, (size_t)(n * (k / 2)) / 4u, g->stream));
    CHECK_PC(pc_fill(d_ws, 0x38383838u, (size_t)(n * nb16) / 4u, g->stream));
    CHECK_PC(pc_fill(d_wo, 0x3F800000u, 1u, g->stream));
    CHECK_PC(pc_fill(d_ae, 0x38383838u, (size_t)(m * k) / 4u, g->stream));
    CHECK_PC(pc_fill(d_as, 0x7F7F7F7Fu, (size_t)(m * nb32) / 4u, g->stream));
    CHECK_PC(pc_fill(d_be, 0x38383838u, (size_t)(n * k) / 4u, g->stream));
    CHECK_PC(pc_fill(d_bs, 0x7F7F7F7Fu, (size_t)(n * nb32) / 4u, g->stream));
    CHECK_PC(pc_sync_stream(g->stream));

    const double flops = 2.0 * (double)m * (double)n * (double)k;
    double times[7];

    for (int w = 0; w < 3; w++) gpu_bf16_gemm(g, m, n, k, d_bf_a, d_bf_b, d_y);
    CHECK_PC(pc_sync_stream(g->stream));
    for (int it = 0; it < 7; it++) {
        CHECK_PC(pc_record(g->ev0, g->stream));
        gpu_bf16_gemm(g, m, n, k, d_bf_a, d_bf_b, d_y);
        CHECK_PC(pc_record(g->ev1, g->stream));
        CHECK_PC(pc_sync_stream(g->stream));
        CHECK_PC(pc_event_seconds(g->ev0, g->ev1, &times[it]));
    }
    qsort(times, 7, sizeof(double), cmp_double_asc);
    *out_bf16 = (flops / times[3]) * 1.0e-12;

    for (int w = 0; w < 3; w++) gpu_nvfp4_gemm(g, m, n, k, d_xp, d_xs, d_xo, d_wp, d_ws, d_wo, d_y, 128);
    CHECK_PC(pc_sync_stream(g->stream));
    for (int it = 0; it < 7; it++) {
        CHECK_PC(pc_record(g->ev0, g->stream));
        gpu_nvfp4_gemm(g, m, n, k, d_xp, d_xs, d_xo, d_wp, d_ws, d_wo, d_y, 128);
        CHECK_PC(pc_record(g->ev1, g->stream));
        CHECK_PC(pc_sync_stream(g->stream));
        CHECK_PC(pc_event_seconds(g->ev0, g->ev1, &times[it]));
    }
    qsort(times, 7, sizeof(double), cmp_double_asc);
    *out_nvfp4 = (flops / times[3]) * 1.0e-12;

    for (int w = 0; w < 3; w++) gpu_mxfp8_gemm(g, m, n, k, d_ae, d_as, d_be, d_bs, d_y, 128);
    CHECK_PC(pc_sync_stream(g->stream));
    for (int it = 0; it < 7; it++) {
        CHECK_PC(pc_record(g->ev0, g->stream));
        gpu_mxfp8_gemm(g, m, n, k, d_ae, d_as, d_be, d_bs, d_y, 128);
        CHECK_PC(pc_record(g->ev1, g->stream));
        CHECK_PC(pc_sync_stream(g->stream));
        CHECK_PC(pc_event_seconds(g->ev0, g->ev1, &times[it]));
    }
    qsort(times, 7, sizeof(double), cmp_double_asc);
    *out_mxfp8 = (flops / times[3]) * 1.0e-12;

    pc_free(d_bf_a); pc_free(d_bf_b);
    pc_free(d_xp); pc_free(d_xs); pc_free(d_xo); pc_free(d_wp); pc_free(d_ws); pc_free(d_wo);
    pc_free(d_ae); pc_free(d_as); pc_free(d_be); pc_free(d_bs); pc_free(d_y);
}

static void verify_level3_roofline(NvtGpu *g, double sm_clock_mhz, L3Metrics *out) {
    memset(out, 0, sizeof(*out));
    PcRooflineProbe probe;
    memset(&probe, 0, sizeof(probe));
    CHECK_PC(pc_probe_roofline(&probe));
    CHECK_TRUE(probe.ok == 1, "pc_probe_roofline failed: %s", probe.error);
    out->copy_bw_gbps = probe.bandwidth_gbs;
    out->peak_4k_fp16_tc_tflops = probe.peak_tflops_4k;
    out->sustained_8k_fp16_tc_tflops = probe.sustained_tflops_8k;

    bench_cube_gemms(g, 4096, &out->bf16_4k_tflops, &out->nvfp4_4k_tflops, &out->mxfp8_4k_tflops);
    bench_cube_gemms(g, 8192, &out->bf16_8k_tflops, &out->nvfp4_8k_tflops, &out->mxfp8_8k_tflops);

    out->sm_clock_mhz = (sm_clock_mhz > 0.0) ? sm_clock_mhz : 2430.0;
    double clk_ghz = out->sm_clock_mhz * 1.0e-3;
    /* Blackwell sm_120a (GB202) dense Tensor Core FP32-accumulate architectural rates per SM:
       BF16/FP16->FP32: 1024 FLOP/clk/SM; MXFP8->FP32: 2048 FLOP/clk/SM; NVFP4->FP32: 4096 FLOP/clk/SM. */
    out->sm120_bf16_ceiling_tflops = (double)g->info.sms * 1024.0 * clk_ghz * 1.0e-3;
    out->sm120_fp8_ceiling_tflops  = (double)g->info.sms * 2048.0 * clk_ghz * 1.0e-3;
    out->sm120_fp4_ceiling_tflops  = (double)g->info.sms * 4096.0 * clk_ghz * 1.0e-3;

    double best_nvfp4 = fmax(out->nvfp4_4k_tflops, out->nvfp4_8k_tflops);
    double best_mxfp8 = fmax(out->mxfp8_4k_tflops, out->mxfp8_8k_tflops);
    out->nvfp4_pct_fp4_ceiling_4k  = 100.0 * best_nvfp4 / out->sm120_fp4_ceiling_tflops;
    out->mxfp8_pct_fp8_ceiling_4k  = 100.0 * best_mxfp8 / out->sm120_fp8_ceiling_tflops;
    out->nvfp4_pct_bf16_ceiling_4k = 100.0 * best_nvfp4 / out->sm120_bf16_ceiling_tflops;
    out->mxfp8_pct_bf16_ceiling_4k = 100.0 * best_mxfp8 / out->sm120_bf16_ceiling_tflops;
    out->nvfp4_vs_bf16_speedup_4k  = out->nvfp4_4k_tflops / out->bf16_4k_tflops;
    out->mxfp8_vs_bf16_speedup_4k  = out->mxfp8_4k_tflops / out->bf16_4k_tflops;

    CHECK_TRUE(out->nvfp4_4k_tflops > out->bf16_4k_tflops && out->nvfp4_4k_tflops > 53.18,
               "NVFP4 4K TFLOP/s (%.2f) must beat BF16 MMA (%.2f / 53.18)", out->nvfp4_4k_tflops, out->bf16_4k_tflops);
    CHECK_TRUE(out->mxfp8_4k_tflops > out->bf16_4k_tflops && out->mxfp8_4k_tflops > 53.18,
               "MXFP8 4K TFLOP/s (%.2f) must beat BF16 MMA (%.2f / 53.18)", out->mxfp8_4k_tflops, out->bf16_4k_tflops);
    CHECK_TRUE(out->nvfp4_8k_tflops > out->bf16_8k_tflops && out->mxfp8_8k_tflops > out->bf16_8k_tflops,
               "8K NVFP4 (%.2f) & MXFP8 (%.2f) must beat BF16 MMA (%.2f)",
               out->nvfp4_8k_tflops, out->mxfp8_8k_tflops, out->bf16_8k_tflops);

    printf("[L3 PASS] copy_bw=%.2f GB/s | 4K TFLOP/s: BF16=%.2f NVFP4=%.2f (%.2fx BF16, %.1f%% FP4 ceil) "
           "MXFP8=%.2f (%.2fx BF16, %.1f%% FP8 ceil) | 8K TFLOP/s: BF16=%.2f NVFP4=%.2f MXFP8=%.2f\n",
           out->copy_bw_gbps, out->bf16_4k_tflops, out->nvfp4_4k_tflops, out->nvfp4_vs_bf16_speedup_4k,
           out->nvfp4_pct_fp4_ceiling_4k, out->mxfp8_4k_tflops, out->mxfp8_vs_bf16_speedup_4k,
           out->mxfp8_pct_fp8_ceiling_4k, out->bf16_8k_tflops, out->nvfp4_8k_tflops, out->mxfp8_8k_tflops);
}

/* ---- Level 4: 240-Step zealot-probe-15m (15,309,312 params) Miniature WSD + DiLoCo Replay ---- */
#define ZP_LAYERS  6
#define ZP_D       512
#define ZP_H       8
#define ZP_KVH     4
#define ZP_HD      64
#define ZP_KVD     256
#define ZP_FF      1024
#define ZP_FF2     2048
#define ZP_VOCAB   1120
#define ZP_B       2
#define ZP_S       64
#define ZP_TOK     (ZP_B * ZP_S)
#define ZP_STEPS   240

typedef struct {
    int64_t params;
    int steps;
    double step0_bpb;
    double bf16_bpb;
    double nvfp4_46_mxfp8_sr_bpb;
    double delta_vs_bf16_bpb;
    int64_t diloco_replay_bit_diffs;
} L4Metrics;

typedef struct {
    PcBuffer d_x, d_w, d_dy, d_dx, d_dw, d_y;
    PcBuffer d_xo, d_xp, d_xs, d_wc_a, d_wc_b, d_wo, d_wp, d_ws;
    PcBuffer d_ae, d_as, d_be, d_bs;
    PcBuffer d_bfa, d_bfb;
} ZpLinearGpu;

static void zp_linear_gpu_init(ZpLinearGpu *lg) {
    memset(lg, 0, sizeof(*lg));
    CHECK_PC(pc_alloc(ZP_TOK * ZP_FF2 * 4u, &lg->d_x));
    CHECK_PC(pc_alloc(ZP_FF2 * ZP_D * 4u, &lg->d_w));
    CHECK_PC(pc_alloc(ZP_TOK * ZP_FF2 * 4u, &lg->d_dy));
    CHECK_PC(pc_alloc(ZP_TOK * ZP_FF2 * 4u, &lg->d_dx));
    CHECK_PC(pc_alloc(ZP_FF2 * ZP_D * 4u, &lg->d_dw));
    CHECK_PC(pc_alloc(ZP_TOK * ZP_FF2 * 4u, &lg->d_y));
    CHECK_PC(pc_alloc(ZP_TOK * 4u, &lg->d_xo));
    CHECK_PC(pc_alloc(ZP_TOK * (ZP_FF / 2), &lg->d_xp));
    CHECK_PC(pc_alloc(ZP_TOK * (ZP_FF / 16), &lg->d_xs));
    CHECK_PC(pc_alloc(512u * 4u, &lg->d_wc_a));
    CHECK_PC(pc_alloc(512u * 4u, &lg->d_wc_b));
    CHECK_PC(pc_alloc(4u, &lg->d_wo));
    CHECK_PC(pc_alloc(ZP_FF2 * (ZP_D / 2), &lg->d_wp));
    CHECK_PC(pc_alloc(ZP_FF2 * (ZP_D / 16), &lg->d_ws));
    CHECK_PC(pc_alloc(ZP_FF2 * ZP_FF2, &lg->d_ae));
    CHECK_PC(pc_alloc(ZP_FF2 * (ZP_FF2 / 32), &lg->d_as));
    CHECK_PC(pc_alloc(ZP_FF2 * ZP_FF2, &lg->d_be));
    CHECK_PC(pc_alloc(ZP_FF2 * (ZP_FF2 / 32), &lg->d_bs));
    CHECK_PC(pc_alloc(ZP_FF2 * (ZP_FF2 / 2) * 4u, &lg->d_bfa));
    CHECK_PC(pc_alloc(ZP_FF2 * (ZP_FF2 / 2) * 4u, &lg->d_bfb));
}

static void zp_linear_gpu_free(ZpLinearGpu *lg) {
    pc_free(lg->d_x); pc_free(lg->d_w); pc_free(lg->d_dy); pc_free(lg->d_dx); pc_free(lg->d_dw); pc_free(lg->d_y);
    pc_free(lg->d_xo); pc_free(lg->d_xp); pc_free(lg->d_xs); pc_free(lg->d_wc_a); pc_free(lg->d_wc_b);
    pc_free(lg->d_wo); pc_free(lg->d_wp); pc_free(lg->d_ws);
    pc_free(lg->d_ae); pc_free(lg->d_as); pc_free(lg->d_be); pc_free(lg->d_bs);
    pc_free(lg->d_bfa); pc_free(lg->d_bfb);
}

typedef struct {
    uint8_t *xp, *xs, *wp, *ws;
    float *xo, wo;
    float *x_f32, *w_f32;
} ZpSavedLinear;

static void zp_saved_alloc(ZpSavedLinear *s, int64_t m, int64_t n, int64_t k) {
    s->xp = (uint8_t *)malloc((size_t)(m * (k / 2)));
    s->xs = (uint8_t *)malloc((size_t)(m * (k / 16)));
    s->xo = (float *)malloc((size_t)m * 4u);
    s->wp = (uint8_t *)malloc((size_t)(n * (k / 2)));
    s->ws = (uint8_t *)malloc((size_t)(n * (k / 16)));
    s->wo = 1.0f;
    s->x_f32 = (float *)malloc((size_t)(m * k) * 4u);
    s->w_f32 = (float *)malloc((size_t)(n * k) * 4u);
}

static void zp_saved_free(ZpSavedLinear *s) {
    free(s->xp); free(s->xs); free(s->xo); free(s->wp); free(s->ws);
    free(s->x_f32); free(s->w_f32);
    memset(s, 0, sizeof(*s));
}

static void zp_linear_fwd(NvtGpu *g, ZpLinearGpu *lg, bool use_nvfp4, bool fused_gu,
                          int64_t m, int64_t n, int64_t k,
                          const float *x, const float *w, float *y, ZpSavedLinear *sv) {
    if (sv) {
        memcpy(sv->x_f32, x, (size_t)(m * k) * 4u);
        memcpy(sv->w_f32, w, (size_t)(n * k) * 4u);
    }
    CHECK_PC(pc_upload(lg->d_x, x, (size_t)(m * k) * 4u, g->stream));
    CHECK_PC(pc_upload(lg->d_w, w, (size_t)(n * k) * 4u, g->stream));
    if (!use_nvfp4) {
        gpu_bf16_pack_rows(g, m, k, k, lg->d_x, lg->d_bfa);
        gpu_bf16_pack_rows(g, n, k, k, lg->d_w, lg->d_bfb);
        gpu_bf16_gemm(g, m, n, k, lg->d_bfa, lg->d_bfb, lg->d_y);
    } else {
        gpu_quant_act_46(g, m, k, lg->d_x, lg->d_xo, lg->d_xp, lg->d_xs);
        if (fused_gu) {
            int64_t half_elems = (n / 2) * k, chunk = 4096;
            int64_t nc = (half_elems + chunk - 1) / chunk;
            PcArg a0[4] = {arg_int(half_elems), arg_int(chunk), arg_view(lg->d_w, half_elems), arg_view(lg->d_wc_a, nc)};
            CHECK_PC(pc_launch_groups(g->k_amax_chunks, nc, 128, a0, 4, g->stream));
            PcArg a1[4] = {arg_int(half_elems), arg_int(chunk),
                           arg_view(lg->d_w + (uint64_t)half_elems * 4u, half_elems), arg_view(lg->d_wc_b, nc)};
            CHECK_PC(pc_launch_groups(g->k_amax_chunks, nc, 128, a1, 4, g->stream));
            PcArg a2[5] = {arg_int(nc), arg_int(nc), arg_view(lg->d_wc_a, nc), arg_view(lg->d_wc_b, nc), arg_view(lg->d_wo, 1)};
            CHECK_PC(pc_launch(g->k_w_outer, 1, 32, a2, 5, g->stream));
            int64_t tiles = (n * k) / 16;
            PcArg a3[6] = {arg_int(tiles), arg_int(0), arg_view(lg->d_w, n * k), arg_view(lg->d_wo, 1),
                           arg_view(lg->d_wp, (n * k) / 2), arg_view(lg->d_ws, tiles)};
            CHECK_PC(pc_launch(g->k_w_s6, tiles, 128, a3, 6, g->stream));
        } else {
            gpu_quant_w_s6(g, n, k, lg->d_w, lg->d_wc_a, lg->d_wo, lg->d_wp, lg->d_ws);
        }
        gpu_nvfp4_gemm(g, m, n, k, lg->d_xp, lg->d_xs, lg->d_xo, lg->d_wp, lg->d_ws, lg->d_wo, lg->d_y, 128);
        if (sv) {
            CHECK_PC(pc_download(sv->xp, lg->d_xp, (size_t)(m * (k / 2)), g->stream));
            CHECK_PC(pc_download(sv->xs, lg->d_xs, (size_t)(m * (k / 16)), g->stream));
            CHECK_PC(pc_download(sv->xo, lg->d_xo, (size_t)m * 4u, g->stream));
            CHECK_PC(pc_download(sv->wp, lg->d_wp, (size_t)(n * (k / 2)), g->stream));
            CHECK_PC(pc_download(sv->ws, lg->d_ws, (size_t)(n * (k / 16)), g->stream));
            CHECK_PC(pc_download(&sv->wo, lg->d_wo, 4u, g->stream));
        }
    }
    CHECK_PC(pc_download(y, lg->d_y, (size_t)(m * n) * 4u, g->stream));
    CHECK_PC(pc_sync_stream(g->stream));
}

static void zp_linear_bwd(NvtGpu *g, ZpLinearGpu *lg, bool use_nvfp4,
                          uint64_t seed, uint64_t step, uint32_t layer_tag,
                          int64_t m, int64_t n, int64_t k,
                          const float *dy, const ZpSavedLinear *sv, float *dx, float *dw) {
    CHECK_PC(pc_upload(lg->d_dy, dy, (size_t)(m * n) * 4u, g->stream));
    if (!use_nvfp4) {
        CHECK_PC(pc_upload(lg->d_w, sv->w_f32, (size_t)(n * k) * 4u, g->stream));
        CHECK_PC(pc_upload(lg->d_x, sv->x_f32, (size_t)(m * k) * 4u, g->stream));
        gpu_bf16_pack_rows(g, m, n, n, lg->d_dy, lg->d_bfa);
        gpu_bf16_pack_trans(g, n, k, n, lg->d_w, lg->d_bfb);
        gpu_bf16_gemm(g, m, k, n, lg->d_bfa, lg->d_bfb, lg->d_dx);
        gpu_bf16_pack_trans(g, m, n, m, lg->d_dy, lg->d_bfa);
        gpu_bf16_pack_trans(g, m, k, m, lg->d_x, lg->d_bfb);
        gpu_bf16_gemm(g, n, k, m, lg->d_bfa, lg->d_bfb, lg->d_dw);
    } else {
        CHECK_PC(pc_upload(lg->d_wp, sv->wp, (size_t)(n * (k / 2)), g->stream));
        CHECK_PC(pc_upload(lg->d_ws, sv->ws, (size_t)(n * (k / 16)), g->stream));
        CHECK_PC(pc_upload(lg->d_wo, &sv->wo, 4u, g->stream));
        CHECK_PC(pc_upload(lg->d_xp, sv->xp, (size_t)(m * (k / 2)), g->stream));
        CHECK_PC(pc_upload(lg->d_xs, sv->xs, (size_t)(m * (k / 16)), g->stream));
        CHECK_PC(pc_upload(lg->d_xo, sv->xo, (size_t)m * 4u, g->stream));

        gpu_mxfp8_sr_rows(g, m, n, n, seed, step, layer_tag, NVT_OP_DY, lg->d_dy, lg->d_ae, lg->d_as);
        gpu_deq_t_mxfp8_sr(g, n, k, n, 0, seed, step, layer_tag, NVT_OP_DGRAD_W,
                           lg->d_wp, lg->d_ws, lg->d_wo, 1, lg->d_be, lg->d_bs);
        gpu_mxfp8_gemm(g, m, k, n, lg->d_ae, lg->d_as, lg->d_be, lg->d_bs, lg->d_dx, 128);

        gpu_mxfp8_sr_trans(g, m, n, m, seed, step, layer_tag, NVT_OP_WGRAD_DY, lg->d_dy, lg->d_ae, lg->d_as);
        gpu_deq_t_mxfp8_sr(g, m, k, m, 1, seed, step, layer_tag, NVT_OP_WGRAD_X,
                           lg->d_xp, lg->d_xs, lg->d_xo, m, lg->d_be, lg->d_bs);
        gpu_mxfp8_gemm(g, n, k, m, lg->d_ae, lg->d_as, lg->d_be, lg->d_bs, lg->d_dw, 128);
    }
    CHECK_PC(pc_download(dx, lg->d_dx, (size_t)(m * k) * 4u, g->stream));
    CHECK_PC(pc_download(dw, lg->d_dw, (size_t)(n * k) * 4u, g->stream));
    CHECK_PC(pc_sync_stream(g->stream));
}

typedef struct {
    int64_t total_params;
    float *master;
    float *grad;
    float *m1;
    float *m2;
    float *wte;
    float *rms_attn[ZP_LAYERS];
    float *wq[ZP_LAYERS], *wk[ZP_LAYERS], *wv[ZP_LAYERS], *wo[ZP_LAYERS];
    float *rms_ffn[ZP_LAYERS];
    float *w_gu[ZP_LAYERS], *w_down[ZP_LAYERS];
    float *rms_final;
    float *lm_head;
} ZpModel;

static void zp_bind_ptrs(ZpModel *mdl, float *base) {
    float *p = base;
    mdl->wte = p; p += ZP_VOCAB * ZP_D;
    for (int l = 0; l < ZP_LAYERS; l++) {
        mdl->rms_attn[l] = p; p += ZP_D;
        mdl->wq[l] = p;       p += ZP_D * ZP_D;
        mdl->wk[l] = p;       p += ZP_KVD * ZP_D;
        mdl->wv[l] = p;       p += ZP_KVD * ZP_D;
        mdl->wo[l] = p;       p += ZP_D * ZP_D;
        mdl->rms_ffn[l] = p;  p += ZP_D;
        mdl->w_gu[l] = p;     p += ZP_FF2 * ZP_D;
        mdl->w_down[l] = p;   p += ZP_D * ZP_FF;
    }
    mdl->rms_final = p; p += ZP_D;
    mdl->lm_head = p;   p += ZP_VOCAB * ZP_D;
    mdl->total_params = (int64_t)(p - base);
}

static void zp_model_init(ZpModel *mdl, uint64_t seed) {
    memset(mdl, 0, sizeof(*mdl));
    const int64_t expected = 15309312LL;
    mdl->master = (float *)calloc((size_t)expected, sizeof(float));
    mdl->grad   = (float *)calloc((size_t)expected, sizeof(float));
    mdl->m1     = (float *)calloc((size_t)expected, sizeof(float));
    mdl->m2     = (float *)calloc((size_t)expected, sizeof(float));
    zp_bind_ptrs(mdl, mdl->master);
    CHECK_TRUE(mdl->total_params == expected, "expected 15309312 params, got %lld", (long long)mdl->total_params);

    uint64_t st = seed;
    for (int64_t i = 0; i < mdl->total_params; i++) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        double u = ((double)((st >> 11) & 0x1FFFFFULL) / 2097151.0) * 2.0 - 1.0;
        mdl->master[i] = (float)(u * 0.025);
    }
    for (int l = 0; l < ZP_LAYERS; l++) {
        for (int j = 0; j < ZP_D; j++) { mdl->rms_attn[l][j] = 1.0f; mdl->rms_ffn[l][j] = 1.0f; }
    }
    for (int j = 0; j < ZP_D; j++) mdl->rms_final[j] = 1.0f;
}

static void zp_model_free(ZpModel *mdl) {
    free(mdl->master); free(mdl->grad); free(mdl->m1); free(mdl->m2);
    memset(mdl, 0, sizeof(*mdl));
}

static void rmsnorm_fwd(int64_t rows, int64_t d, const float *x, const float *g, float *y, float *rstd) {
    for (int64_t r = 0; r < rows; r++) {
        double ss = 0.0;
        const float *xr = x + r * d;
        for (int64_t j = 0; j < d; j++) ss += (double)xr[j] * (double)xr[j];
        float inv = (float)(1.0 / sqrt(ss / (double)d + 1.0e-5));
        rstd[r] = inv;
        float *yr = y + r * d;
        for (int64_t j = 0; j < d; j++) yr[j] = xr[j] * inv * g[j];
    }
}

static void rmsnorm_bwd(int64_t rows, int64_t d, const float *x, const float *g, const float *rstd,
                        const float *dy, float *dx_add, float *dg_add) {
    for (int64_t r = 0; r < rows; r++) {
        const float *xr = x + r * d, *dyr = dy + r * d;
        float inv = rstd[r];
        double dot = 0.0;
        for (int64_t j = 0; j < d; j++) {
            dg_add[j] += dyr[j] * xr[j] * inv;
            dot += (double)(dyr[j] * g[j]) * (double)xr[j];
        }
        float c = (float)(dot * (double)inv * (double)inv * (double)inv / (double)d);
        float *dxr = dx_add + r * d;
        for (int64_t j = 0; j < d; j++) dxr[j] += dyr[j] * g[j] * inv - xr[j] * c;
    }
}

static void rope_inplace(int64_t bsz, int64_t seq, int64_t heads, int64_t hd, float *t, bool inv_rot) {
    float sgn = inv_rot ? -1.0f : 1.0f;
    for (int64_t b = 0; b < bsz; b++) {
        for (int64_t s = 0; s < seq; s++) {
            float *row = t + (b * seq + s) * (heads * hd);
            for (int64_t i = 0; i < hd / 2; i++) {
                double freq = pow(10000.0, -2.0 * (double)i / (double)hd);
                float cs = (float)cos((double)s * freq), sn = sgn * (float)sin((double)s * freq);
                for (int64_t h = 0; h < heads; h++) {
                    float *p = row + h * hd;
                    float x0 = p[2 * i], x1 = p[2 * i + 1];
                    p[2 * i]     = x0 * cs - x1 * sn;
                    p[2 * i + 1] = x0 * sn + x1 * cs;
                }
            }
        }
    }
}

typedef struct {
    float x_emb[ZP_TOK * ZP_D];
    float h_in[ZP_LAYERS][ZP_TOK * ZP_D];
    float h_an[ZP_LAYERS][ZP_TOK * ZP_D];
    float rstd_a[ZP_LAYERS][ZP_TOK];
    float q_rot[ZP_LAYERS][ZP_TOK * ZP_D];
    float k_rot[ZP_LAYERS][ZP_TOK * ZP_KVD];
    float v_lin[ZP_LAYERS][ZP_TOK * ZP_KVD];
    float attn_p[ZP_LAYERS][ZP_B * ZP_H * ZP_S * ZP_S];
    float attn_o[ZP_LAYERS][ZP_TOK * ZP_D];
    float h_mid[ZP_LAYERS][ZP_TOK * ZP_D];
    float h_fn[ZP_LAYERS][ZP_TOK * ZP_D];
    float rstd_f[ZP_LAYERS][ZP_TOK];
    float gu_out[ZP_LAYERS][ZP_TOK * ZP_FF2];
    float swiglu[ZP_LAYERS][ZP_TOK * ZP_FF];
    float h_last[ZP_TOK * ZP_D];
    float rstd_final[ZP_TOK];
    float h_final[ZP_TOK * ZP_D];
    float logits[ZP_TOK * ZP_VOCAB];
    ZpSavedLinear sv_q[ZP_LAYERS], sv_k[ZP_LAYERS], sv_v[ZP_LAYERS], sv_o[ZP_LAYERS];
    ZpSavedLinear sv_gu[ZP_LAYERS], sv_dn[ZP_LAYERS], sv_lm;
} ZpStepWs;

static ZpStepWs *zp_ws_create(void) {
    ZpStepWs *ws = (ZpStepWs *)calloc(1u, sizeof(ZpStepWs));
    for (int l = 0; l < ZP_LAYERS; l++) {
        zp_saved_alloc(&ws->sv_q[l],  ZP_TOK, ZP_D,   ZP_D);
        zp_saved_alloc(&ws->sv_k[l],  ZP_TOK, ZP_KVD, ZP_D);
        zp_saved_alloc(&ws->sv_v[l],  ZP_TOK, ZP_KVD, ZP_D);
        zp_saved_alloc(&ws->sv_o[l],  ZP_TOK, ZP_D,   ZP_D);
        zp_saved_alloc(&ws->sv_gu[l], ZP_TOK, ZP_FF2, ZP_D);
        zp_saved_alloc(&ws->sv_dn[l], ZP_TOK, ZP_D,   ZP_FF);
    }
    zp_saved_alloc(&ws->sv_lm, ZP_TOK, ZP_VOCAB, ZP_D);
    return ws;
}

static void zp_ws_destroy(ZpStepWs *ws) {
    for (int l = 0; l < ZP_LAYERS; l++) {
        zp_saved_free(&ws->sv_q[l]); zp_saved_free(&ws->sv_k[l]);
        zp_saved_free(&ws->sv_v[l]); zp_saved_free(&ws->sv_o[l]);
        zp_saved_free(&ws->sv_gu[l]); zp_saved_free(&ws->sv_dn[l]);
    }
    zp_saved_free(&ws->sv_lm);
    free(ws);
}

static void zp_make_batch(uint64_t split_seed, int batch_idx, int32_t *toks, int32_t *tgts) {
    /* Structured Zipfian code-motif + in-context key->value recall stream over ZP_VOCAB=1120:
       each sequence binds 4 (key, value) pairs in the prefix and queries/interleaves them with
       deterministic 4-token syntax templates plus controlled stochastic branches (~2.8-3.5 BPB floor). */
    uint64_t st = split_seed ^ ((uint64_t)(batch_idx + 1) * 0x9E3779B97F4A7C15ULL);
    for (int b = 0; b < ZP_B; b++) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        int keys[4], vals[4];
        for (int p = 0; p < 4; p++) {
            keys[p] = 8 + p * 4 + (int)((st >> (p * 8)) & 3ULL);
            vals[p] = 32 + ((keys[p] * 5 + (int)((st >> (32 + p * 6)) & 7ULL)) & 31);
        }
        int seq_buf[ZP_S + 1];
        for (int p = 0; p < 4; p++) {
            seq_buf[p * 4 + 0] = 1;
            seq_buf[p * 4 + 1] = keys[p];
            seq_buf[p * 4 + 2] = 2;
            seq_buf[p * 4 + 3] = vals[p];
        }
        for (int s = 16; s < ZP_S + 1; s++) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            int slot = s & 3;
            int pick = (int)((st >> 36) & 3ULL);
            if (slot == 0) {
                seq_buf[s] = 3 + (int)((st >> 44) & 3ULL);
            } else if (slot == 1) {
                seq_buf[s] = keys[pick];
            } else if (slot == 2) {
                seq_buf[s] = 2;
            } else {
                int prev_k = seq_buf[s - 2];
                int v = 32;
                for (int p = 0; p < 4; p++) if (keys[p] == prev_k) v = vals[p];
                /* Small 8-way noisy suffix so Bayes floor is ~1.5-2.0 BPB rather than 0 */
                seq_buf[s] = v ^ (int)((st >> 50) & 7ULL);
            }
        }
        for (int s = 0; s < ZP_S; s++) {
            toks[b * ZP_S + s] = (int32_t)seq_buf[s];
            tgts[b * ZP_S + s] = (int32_t)seq_buf[s + 1];
        }
    }
}

static double zp_step_or_eval(NvtGpu *g, ZpLinearGpu *lg, ZpModel *mdl, ZpStepWs *ws,
                              bool use_nvfp4, bool train, uint64_t sr_seed, uint64_t step_idx,
                              const int32_t *toks, const int32_t *tgts) {
    const float scale_q = 1.0f / sqrtf((float)ZP_HD);
    for (int t = 0; t < ZP_TOK; t++) {
        memcpy(ws->x_emb + t * ZP_D, mdl->wte + toks[t] * ZP_D, ZP_D * 4u);
    }
    const float *cur = ws->x_emb;
    for (int l = 0; l < ZP_LAYERS; l++) {
        memcpy(ws->h_in[l], cur, ZP_TOK * ZP_D * 4u);
        rmsnorm_fwd(ZP_TOK, ZP_D, ws->h_in[l], mdl->rms_attn[l], ws->h_an[l], ws->rstd_a[l]);
        zp_linear_fwd(g, lg, use_nvfp4, false, ZP_TOK, ZP_D,   ZP_D, ws->h_an[l], mdl->wq[l], ws->q_rot[l], train ? &ws->sv_q[l] : NULL);
        zp_linear_fwd(g, lg, use_nvfp4, false, ZP_TOK, ZP_KVD, ZP_D, ws->h_an[l], mdl->wk[l], ws->k_rot[l], train ? &ws->sv_k[l] : NULL);
        zp_linear_fwd(g, lg, use_nvfp4, false, ZP_TOK, ZP_KVD, ZP_D, ws->h_an[l], mdl->wv[l], ws->v_lin[l], train ? &ws->sv_v[l] : NULL);
        rope_inplace(ZP_B, ZP_S, ZP_H,   ZP_HD, ws->q_rot[l], false);
        rope_inplace(ZP_B, ZP_S, ZP_KVH, ZP_HD, ws->k_rot[l], false);

        memset(ws->attn_o[l], 0, ZP_TOK * ZP_D * 4u);
        for (int b = 0; b < ZP_B; b++) {
            for (int h = 0; h < ZP_H; h++) {
                int kvh = h / (ZP_H / ZP_KVH);
                for (int sq = 0; sq < ZP_S; sq++) {
                    const float *qv = ws->q_rot[l] + (b * ZP_S + sq) * ZP_D + h * ZP_HD;
                    float *pr = ws->attn_p[l] + ((b * ZP_H + h) * ZP_S + sq) * ZP_S;
                    float mx = -1.0e30f;
                    for (int sk = 0; sk <= sq; sk++) {
                        const float *kv = ws->k_rot[l] + (b * ZP_S + sk) * ZP_KVD + kvh * ZP_HD;
                        float dot = 0.0f;
                        for (int d = 0; d < ZP_HD; d++) dot += qv[d] * kv[d];
                        pr[sk] = dot * scale_q;
                        if (pr[sk] > mx) mx = pr[sk];
                    }
                    float sm = 0.0f;
                    for (int sk = 0; sk <= sq; sk++) { pr[sk] = expf(pr[sk] - mx); sm += pr[sk]; }
                    for (int sk = 0; sk <= sq; sk++) pr[sk] /= sm;
                    for (int sk = sq + 1; sk < ZP_S; sk++) pr[sk] = 0.0f;
                    float *ov = ws->attn_o[l] + (b * ZP_S + sq) * ZP_D + h * ZP_HD;
                    for (int sk = 0; sk <= sq; sk++) {
                        const float *vv = ws->v_lin[l] + (b * ZP_S + sk) * ZP_KVD + kvh * ZP_HD;
                        float p = pr[sk];
                        for (int d = 0; d < ZP_HD; d++) ov[d] += p * vv[d];
                    }
                }
            }
        }
        float o_proj[ZP_TOK * ZP_D];
        zp_linear_fwd(g, lg, use_nvfp4, false, ZP_TOK, ZP_D, ZP_D, ws->attn_o[l], mdl->wo[l], o_proj, train ? &ws->sv_o[l] : NULL);
        for (int i = 0; i < ZP_TOK * ZP_D; i++) ws->h_mid[l][i] = ws->h_in[l][i] + o_proj[i];

        rmsnorm_fwd(ZP_TOK, ZP_D, ws->h_mid[l], mdl->rms_ffn[l], ws->h_fn[l], ws->rstd_f[l]);
        zp_linear_fwd(g, lg, use_nvfp4, true, ZP_TOK, ZP_FF2, ZP_D, ws->h_fn[l], mdl->w_gu[l], ws->gu_out[l], train ? &ws->sv_gu[l] : NULL);
        for (int t = 0; t < ZP_TOK; t++) {
            const float *gp = ws->gu_out[l] + t * ZP_FF2;
            const float *up = gp + ZP_FF;
            float *sw = ws->swiglu[l] + t * ZP_FF;
            for (int j = 0; j < ZP_FF; j++) {
                float sig = 1.0f / (1.0f + expf(-gp[j]));
                sw[j] = (gp[j] * sig) * up[j];
            }
        }
        float dn_out[ZP_TOK * ZP_D];
        zp_linear_fwd(g, lg, use_nvfp4, false, ZP_TOK, ZP_D, ZP_FF, ws->swiglu[l], mdl->w_down[l], dn_out, train ? &ws->sv_dn[l] : NULL);
        float *nxt = (l + 1 < ZP_LAYERS) ? ws->h_in[l + 1] : ws->h_last;
        for (int i = 0; i < ZP_TOK * ZP_D; i++) nxt[i] = ws->h_mid[l][i] + dn_out[i];
        cur = nxt;
    }

    rmsnorm_fwd(ZP_TOK, ZP_D, ws->h_last, mdl->rms_final, ws->h_final, ws->rstd_final);
    zp_linear_fwd(g, lg, false, false, ZP_TOK, ZP_VOCAB, ZP_D, ws->h_final, mdl->lm_head, ws->logits, train ? &ws->sv_lm : NULL);

    double total_nll = 0.0;
    float *dlogits = (float *)malloc(ZP_TOK * ZP_VOCAB * 4u);
    const float inv_tok = 1.0f / (float)ZP_TOK;
    for (int t = 0; t < ZP_TOK; t++) {
        const float *lg_row = ws->logits + t * ZP_VOCAB;
        float mx = lg_row[0];
        for (int v = 1; v < ZP_VOCAB; v++) if (lg_row[v] > mx) mx = lg_row[v];
        double sm = 0.0;
        for (int v = 0; v < ZP_VOCAB; v++) sm += exp((double)lg_row[v] - (double)mx);
        double lse = (double)mx + log(sm);
        int tgt = tgts[t];
        total_nll += lse - (double)lg_row[tgt];
        if (train) {
            float *dl = dlogits + t * ZP_VOCAB;
            for (int v = 0; v < ZP_VOCAB; v++) {
                float p = (float)exp((double)lg_row[v] - lse);
                dl[v] = (p - (v == tgt ? 1.0f : 0.0f)) * inv_tok;
            }
        }
    }
    double bpb = (total_nll / (double)ZP_TOK) / (2.0 * log(2.0));
    if (!train) {
        free(dlogits);
        return bpb;
    }

    memset(mdl->grad, 0, (size_t)mdl->total_params * 4u);
    ZpModel gptr; zp_bind_ptrs(&gptr, mdl->grad);

    float dh_final[ZP_TOK * ZP_D], dh[ZP_TOK * ZP_D];
    memset(dh, 0, sizeof(dh));
    zp_linear_bwd(g, lg, false, sr_seed, step_idx, 99u, ZP_TOK, ZP_VOCAB, ZP_D, dlogits, &ws->sv_lm, dh_final, gptr.lm_head);
    free(dlogits);
    rmsnorm_bwd(ZP_TOK, ZP_D, ws->h_last, mdl->rms_final, ws->rstd_final, dh_final, dh, gptr.rms_final);

    float dswiglu[ZP_TOK * ZP_FF], dgu[ZP_TOK * ZP_FF2], dfn[ZP_TOK * ZP_D];
    float d_attn_o[ZP_TOK * ZP_D], dq[ZP_TOK * ZP_D], dk[ZP_TOK * ZP_KVD], dv[ZP_TOK * ZP_KVD], dan[ZP_TOK * ZP_D], tmp_dx[ZP_TOK * ZP_D];

    for (int l = ZP_LAYERS - 1; l >= 0; l--) {
        uint32_t tag_base = (uint32_t)(l * 8);
        zp_linear_bwd(g, lg, use_nvfp4, sr_seed, step_idx, tag_base + 5u,
                      ZP_TOK, ZP_D, ZP_FF, dh, &ws->sv_dn[l], dswiglu, gptr.w_down[l]);
        for (int t = 0; t < ZP_TOK; t++) {
            const float *gp = ws->gu_out[l] + t * ZP_FF2;
            const float *up = gp + ZP_FF;
            const float *ds = dswiglu + t * ZP_FF;
            float *dg = dgu + t * ZP_FF2, *du = dg + ZP_FF;
            for (int j = 0; j < ZP_FF; j++) {
                float sig = 1.0f / (1.0f + expf(-gp[j]));
                float silu = gp[j] * sig;
                du[j] = ds[j] * silu;
                dg[j] = ds[j] * up[j] * sig * (1.0f + gp[j] * (1.0f - sig));
            }
        }
        zp_linear_bwd(g, lg, use_nvfp4, sr_seed, step_idx, tag_base + 4u,
                      ZP_TOK, ZP_FF2, ZP_D, dgu, &ws->sv_gu[l], dfn, gptr.w_gu[l]);
        rmsnorm_bwd(ZP_TOK, ZP_D, ws->h_mid[l], mdl->rms_ffn[l], ws->rstd_f[l], dfn, dh, gptr.rms_ffn[l]);

        zp_linear_bwd(g, lg, use_nvfp4, sr_seed, step_idx, tag_base + 3u,
                      ZP_TOK, ZP_D, ZP_D, dh, &ws->sv_o[l], d_attn_o, gptr.wo[l]);
        memset(dq, 0, sizeof(dq)); memset(dk, 0, sizeof(dk)); memset(dv, 0, sizeof(dv));
        for (int b = 0; b < ZP_B; b++) {
            for (int h = 0; h < ZP_H; h++) {
                int kvh = h / (ZP_H / ZP_KVH);
                for (int sq = 0; sq < ZP_S; sq++) {
                    const float *pr = ws->attn_p[l] + ((b * ZP_H + h) * ZP_S + sq) * ZP_S;
                    const float *dov = d_attn_o + (b * ZP_S + sq) * ZP_D + h * ZP_HD;
                    const float *qv = ws->q_rot[l] + (b * ZP_S + sq) * ZP_D + h * ZP_HD;
                    float dp[ZP_S];
                    float sum_pdp = 0.0f;
                    for (int sk = 0; sk <= sq; sk++) {
                        const float *vv = ws->v_lin[l] + (b * ZP_S + sk) * ZP_KVD + kvh * ZP_HD;
                        float *dvv = dv + (b * ZP_S + sk) * ZP_KVD + kvh * ZP_HD;
                        float dot = 0.0f;
                        for (int d = 0; d < ZP_HD; d++) {
                            dot += dov[d] * vv[d];
                            dvv[d] += pr[sk] * dov[d];
                        }
                        dp[sk] = dot;
                        sum_pdp += pr[sk] * dot;
                    }
                    float *dqv = dq + (b * ZP_S + sq) * ZP_D + h * ZP_HD;
                    for (int sk = 0; sk <= sq; sk++) {
                        float ds = pr[sk] * (dp[sk] - sum_pdp) * scale_q;
                        const float *kv = ws->k_rot[l] + (b * ZP_S + sk) * ZP_KVD + kvh * ZP_HD;
                        float *dkv = dk + (b * ZP_S + sk) * ZP_KVD + kvh * ZP_HD;
                        for (int d = 0; d < ZP_HD; d++) {
                            dqv[d] += ds * kv[d];
                            dkv[d] += ds * qv[d];
                        }
                    }
                }
            }
        }
        rope_inplace(ZP_B, ZP_S, ZP_H,   ZP_HD, dq, true);
        rope_inplace(ZP_B, ZP_S, ZP_KVH, ZP_HD, dk, true);
        memset(dan, 0, sizeof(dan));
        zp_linear_bwd(g, lg, use_nvfp4, sr_seed, step_idx, tag_base + 0u, ZP_TOK, ZP_D,   ZP_D, dq, &ws->sv_q[l], tmp_dx, gptr.wq[l]);
        for (int i = 0; i < ZP_TOK * ZP_D; i++) dan[i] += tmp_dx[i];
        zp_linear_bwd(g, lg, use_nvfp4, sr_seed, step_idx, tag_base + 1u, ZP_TOK, ZP_KVD, ZP_D, dk, &ws->sv_k[l], tmp_dx, gptr.wk[l]);
        for (int i = 0; i < ZP_TOK * ZP_D; i++) dan[i] += tmp_dx[i];
        zp_linear_bwd(g, lg, use_nvfp4, sr_seed, step_idx, tag_base + 2u, ZP_TOK, ZP_KVD, ZP_D, dv, &ws->sv_v[l], tmp_dx, gptr.wv[l]);
        for (int i = 0; i < ZP_TOK * ZP_D; i++) dan[i] += tmp_dx[i];

        float dh_prev[ZP_TOK * ZP_D];
        memcpy(dh_prev, dh, sizeof(dh_prev));
        rmsnorm_bwd(ZP_TOK, ZP_D, ws->h_in[l], mdl->rms_attn[l], ws->rstd_a[l], dan, dh_prev, gptr.rms_attn[l]);
        memcpy(dh, dh_prev, sizeof(dh));
    }
    for (int t = 0; t < ZP_TOK; t++) {
        float *gw = gptr.wte + toks[t] * ZP_D;
        const float *dh_t = dh + t * ZP_D;
        for (int j = 0; j < ZP_D; j++) gw[j] += dh_t[j];
    }
    return bpb;
}

static float zp_wsd_lr(int step) {
    const float peak_lr = 2.5e-3f;
    if (step < 24) {
        return peak_lr * ((float)(step + 1) / 24.0f);
    }
    if (step < 192) {
        return peak_lr;
    }
    double prog = (double)(step - 192 + 1) / 48.0;
    if (prog > 1.0) prog = 1.0;
    return (float)(peak_lr * (1.0 - sqrt(prog)));
}

static bool zp_is_1d_norm_param(const ZpModel *mdl, const float *ptr) {
    for (int l = 0; l < ZP_LAYERS; l++) {
        if (ptr >= mdl->rms_attn[l] && ptr < mdl->rms_attn[l] + ZP_D) return true;
        if (ptr >= mdl->rms_ffn[l]  && ptr < mdl->rms_ffn[l]  + ZP_D) return true;
    }
    if (ptr >= mdl->rms_final && ptr < mdl->rms_final + ZP_D) return true;
    return false;
}

static void zp_adamw_step(ZpModel *mdl, int step) {
    double gnorm2 = 0.0;
    for (int64_t i = 0; i < mdl->total_params; i++) {
        double g = (double)mdl->grad[i];
        gnorm2 += g * g;
    }
    double gnorm = sqrt(gnorm2);
    float clip = (gnorm > 1.0) ? (float)(1.0 / gnorm) : 1.0f;
    float lr = zp_wsd_lr(step);
    const float b1 = 0.9f, b2 = 0.95f, eps = 1.0e-8f, wd = 0.01f;
    float bc1 = 1.0f - powf(b1, (float)(step + 1));
    float bc2 = 1.0f - powf(b2, (float)(step + 1));

    for (int64_t i = 0; i < mdl->total_params; i++) {
        float g = mdl->grad[i] * clip;
        float m = b1 * mdl->m1[i] + (1.0f - b1) * g;
        float v = b2 * mdl->m2[i] + (1.0f - b2) * g * g;
        mdl->m1[i] = m;
        mdl->m2[i] = v;
        float mh = m / bc1;
        float vh = v / bc2;
        float w = mdl->master[i];
        if (!zp_is_1d_norm_param(mdl, &mdl->master[i])) {
            w -= lr * wd * w;
        }
        mdl->master[i] = w - lr * (mh / (sqrtf(vh) + eps));
    }
}

static double zp_eval_val_bpb(NvtGpu *g, ZpLinearGpu *lg, ZpModel *mdl, ZpStepWs *ws, bool use_nvfp4) {
    const int val_batches = 8;
    double sum_bpb = 0.0;
    int32_t toks[ZP_TOK], tgts[ZP_TOK];
    for (int vb = 0; vb < val_batches; vb++) {
        zp_make_batch(0x7A11DA7E20261228ULL, vb, toks, tgts);
        sum_bpb += zp_step_or_eval(g, lg, mdl, ws, use_nvfp4, false, 0ULL, 0ULL, toks, tgts);
    }
    return sum_bpb / (double)val_batches;
}

static void run_zp_240_steps(NvtGpu *g, ZpLinearGpu *lg, ZpModel *mdl, ZpStepWs *ws,
                             bool use_nvfp4, uint64_t sr_seed) {
    int32_t toks[ZP_TOK], tgts[ZP_TOK];
    for (int step = 0; step < ZP_STEPS; step++) {
        zp_make_batch(0x5EED1305CAFEBEEFULL, step, toks, tgts);
        (void)zp_step_or_eval(g, lg, mdl, ws, use_nvfp4, true, sr_seed, (uint64_t)step, toks, tgts);
        zp_adamw_step(mdl, step);
    }
}

static void verify_level4_wsd(NvtGpu *g, L4Metrics *out) {
    memset(out, 0, sizeof(*out));
    ZpLinearGpu lg;
    zp_linear_gpu_init(&lg);
    ZpStepWs *ws = zp_ws_create();

    const uint64_t init_seed = 0x2026122813050001ULL;
    const uint64_t sr_seed   = 0x20261228D110C0ULL;

    ZpModel mdl_bf16, mdl_nv_a, mdl_nv_b;
    zp_model_init(&mdl_bf16, init_seed);
    zp_model_init(&mdl_nv_a, init_seed);
    zp_model_init(&mdl_nv_b, init_seed);

    out->params = mdl_bf16.total_params;
    out->steps = ZP_STEPS;
    out->step0_bpb = zp_eval_val_bpb(g, &lg, &mdl_bf16, ws, false);

    run_zp_240_steps(g, &lg, &mdl_bf16, ws, false, sr_seed);
    out->bf16_bpb = zp_eval_val_bpb(g, &lg, &mdl_bf16, ws, false);

    run_zp_240_steps(g, &lg, &mdl_nv_a, ws, true, sr_seed);
    out->nvfp4_46_mxfp8_sr_bpb = zp_eval_val_bpb(g, &lg, &mdl_nv_a, ws, true);

    run_zp_240_steps(g, &lg, &mdl_nv_b, ws, true, sr_seed);

    int64_t bit_diffs = 0;
    const uint32_t *wa = (const uint32_t *)mdl_nv_a.master;
    const uint32_t *wb = (const uint32_t *)mdl_nv_b.master;
    for (int64_t i = 0; i < mdl_nv_a.total_params; i++) {
        if (wa[i] != wb[i]) bit_diffs++;
    }
    out->diloco_replay_bit_diffs = bit_diffs;
    out->delta_vs_bf16_bpb = out->nvfp4_46_mxfp8_sr_bpb - out->bf16_bpb;

    CHECK_TRUE(isfinite(out->bf16_bpb) && isfinite(out->nvfp4_46_mxfp8_sr_bpb),
               "non-finite BPB: bf16=%g nvfp4=%g", out->bf16_bpb, out->nvfp4_46_mxfp8_sr_bpb);
    CHECK_TRUE(out->bf16_bpb < out->step0_bpb - 1.0,
               "expected >1.0 BPB convergence over 240 WSD steps: step0=%.6f bf16=%.6f",
               out->step0_bpb, out->bf16_bpb);
    CHECK_TRUE(out->delta_vs_bf16_bpb <= 0.002,
               "NVFP4+MXFP8-SR BPB (%.6f) exceeded BF16 BPB (%.6f) + 0.002 (delta=%+.6f)",
               out->nvfp4_46_mxfp8_sr_bpb, out->bf16_bpb, out->delta_vs_bf16_bpb);
    CHECK_TRUE(out->diloco_replay_bit_diffs == 0,
               "expected 0 DiLoCo replay bit-diffs across %lld params, got %lld",
               (long long)out->params, (long long)out->diloco_replay_bit_diffs);

    printf("[L4 PASS] params=%lld steps=%d | step0_bpb=%.6f -> bf16_bpb=%.6f vs nvfp4_46_mxfp8_sr_bpb=%.6f "
           "(delta=%+.6f <= +0.002) | diloco_replay_bit_diffs=%lld / %lld\n",
           (long long)out->params, out->steps, out->step0_bpb, out->bf16_bpb,
           out->nvfp4_46_mxfp8_sr_bpb, out->delta_vs_bf16_bpb,
           (long long)out->diloco_replay_bit_diffs, (long long)out->params);

    zp_model_free(&mdl_bf16);
    zp_model_free(&mdl_nv_a);
    zp_model_free(&mdl_nv_b);
    zp_ws_destroy(ws);
    zp_linear_gpu_free(&lg);
}

static void write_receipt_json(const char *path, const char *host_name, const char *source_commit,
                               const NvtGpu *g, const L1Metrics *l1, const L2Metrics *l2,
                               const L3Metrics *l3, const L4Metrics *l4) {
    FILE *fp = fopen(path, "wb");
    CHECK_TRUE(fp != NULL, "failed to open receipt output %s: %s", path, strerror(errno));
    fprintf(fp,
        "{\n"
        "  \"schema\": \"psionic.quant.receipt.v1\",\n"
        "  \"milestone\": \"ZP-08\",\n"
        "  \"issue\": \"OpenAgentsInc/psionic#1305\",\n"
        "  \"source_commit\": \"%s\",\n"
        "  \"host\": \"%s\",\n"
        "  \"device_name\": \"%s\",\n"
        "  \"sm_arch\": \"sm_120a\",\n"
        "  \"sms\": %d,\n"
        "  \"backend\": \"coax-cuda-sm120a-block-scale-ptxb\",\n"
        "  \"handwritten_cu_files\": %d,\n"
        "  \"ptx_rcp_approx_count\": %d,\n"
        "  \"register_spill_bytes\": %d,\n"
        "  \"stack_frame_bytes\": %d,\n"
        "  \"max_registers_per_thread\": %d,\n"
        "  \"ptx_mxf4nvf4_mma_count\": %d,\n"
        "  \"ptx_mxf8f6f4_mma_count\": %d,\n"
        "  \"sass_qmma_count\": %d,\n"
        "  \"sass_omma_count\": %d,\n"
        "  \"parity\": {\n"
        "    \"max_nvfp4_rel_err_vs_authority\": %.6e,\n"
        "    \"max_mxfp8_rel_err_vs_authority\": %.6e,\n"
        "    \"cliff_mse46_over_mse6\": %.6f,\n"
        "    \"philox_sr_max_sigma_4096\": %.4f,\n"
        "    \"extreme_6e25_ue8m0_246_orth_zero_failures\": %d\n"
        "  },\n"
        "  \"roofline\": {\n"
        "    \"copy_bw_gbps\": %.2f,\n"
        "    \"peak_4k_fp16_tc_tflops\": %.2f,\n"
        "    \"sustained_8k_fp16_tc_tflops\": %.2f,\n"
        "    \"sm_clock_mhz\": %.1f,\n"
        "    \"sm120_bf16_f32acc_ceiling_tflops\": %.2f,\n"
        "    \"sm120_mxfp8_f32acc_ceiling_tflops\": %.2f,\n"
        "    \"sm120_nvfp4_f32acc_ceiling_tflops\": %.2f,\n"
        "    \"coax_cuda_bf16_mma_4k_tflops\": %.2f,\n"
        "    \"coax_cuda_nvfp4_mma_4k_tflops\": %.2f,\n"
        "    \"coax_cuda_mxfp8_mma_4k_tflops\": %.2f,\n"
        "    \"coax_cuda_bf16_mma_8k_tflops\": %.2f,\n"
        "    \"coax_cuda_nvfp4_mma_8k_tflops\": %.2f,\n"
        "    \"coax_cuda_mxfp8_mma_8k_tflops\": %.2f,\n"
        "    \"nvfp4_pct_of_sm120_fp4_ceiling\": %.2f,\n"
        "    \"mxfp8_pct_of_sm120_fp8_ceiling\": %.2f,\n"
        "    \"nvfp4_pct_of_sm120_bf16_ceiling\": %.2f,\n"
        "    \"mxfp8_pct_of_sm120_bf16_ceiling\": %.2f,\n"
        "    \"nvfp4_speedup_vs_bf16_4k\": %.2f,\n"
        "    \"mxfp8_speedup_vs_bf16_4k\": %.2f\n"
        "  },\n"
        "  \"copy_bw_gbps\": %.2f,\n"
        "  \"peak_4k_fp16_tc_tflops\": %.2f,\n"
        "  \"sustained_8k_fp16_tc_tflops\": %.2f,\n"
        "  \"coax_cuda_bf16_mma_tflops\": %.2f,\n"
        "  \"coax_cuda_nvfp4_mma_tflops\": %.2f,\n"
        "  \"coax_cuda_mxfp8_mma_tflops\": %.2f,\n"
        "  \"zealot_probe_15m_240step_wsd\": {\n"
        "    \"params\": %lld,\n"
        "    \"steps\": %d,\n"
        "    \"step0_bpb\": %.6f,\n"
        "    \"bf16_bpb\": %.6f,\n"
        "    \"nvfp4_46_mxfp8_sr_bpb\": %.6f,\n"
        "    \"delta_vs_bf16_bpb\": %.6f,\n"
        "    \"max_allowed_delta_bpb\": 0.002,\n"
        "    \"diloco_replay_bit_diffs\": %lld,\n"
        "    \"passed\": true\n"
        "  }\n"
        "}\n",
        source_commit, host_name, g->info.name, g->info.sms,
        l1->handwritten_cu_files, l1->ptx_rcp_approx, l1->spill_bytes, l1->stack_bytes,
        l1->max_regs, l1->ptx_mxf4nvf4, l1->ptx_mxf8f6f4, l1->sass_qmma, l1->sass_omma,
        l2->max_nvfp4_rel_err, l2->max_mxfp8_rel_err, l2->mse46_over_mse6,
        l2->sr_max_sigma, l2->extreme_nan_or_nonzero_orth,
        l3->copy_bw_gbps, l3->peak_4k_fp16_tc_tflops, l3->sustained_8k_fp16_tc_tflops,
        l3->sm_clock_mhz, l3->sm120_bf16_ceiling_tflops, l3->sm120_fp8_ceiling_tflops, l3->sm120_fp4_ceiling_tflops,
        l3->bf16_4k_tflops, l3->nvfp4_4k_tflops, l3->mxfp8_4k_tflops,
        l3->bf16_8k_tflops, l3->nvfp4_8k_tflops, l3->mxfp8_8k_tflops,
        l3->nvfp4_pct_fp4_ceiling_4k, l3->mxfp8_pct_fp8_ceiling_4k,
        l3->nvfp4_pct_bf16_ceiling_4k, l3->mxfp8_pct_bf16_ceiling_4k,
        l3->nvfp4_vs_bf16_speedup_4k, l3->mxfp8_vs_bf16_speedup_4k,
        l3->copy_bw_gbps, l3->peak_4k_fp16_tc_tflops, l3->sustained_8k_fp16_tc_tflops,
        l3->bf16_4k_tflops, l3->nvfp4_4k_tflops, l3->mxfp8_4k_tflops,
        (long long)l4->params, l4->steps, l4->step0_bpb, l4->bf16_bpb,
        l4->nvfp4_46_mxfp8_sr_bpb, l4->delta_vs_bf16_bpb, (long long)l4->diloco_replay_bit_diffs);
    fclose(fp);
}

int main(int argc, char **argv) {
    const char *repo_root = ".";
    const char *build_dir = "psionic/build/nvfp4-train";
    const char *source_commit = "HEAD";
    const char *host_name = "psionic-rtx6000-pylon";
    const char *receipt_out = NULL;
    double sm_clock_mhz = 2430.0;
    bool allow_absent = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--repo-root") == 0 && i + 1 < argc) repo_root = argv[++i];
        else if (strcmp(argv[i], "--build-dir") == 0 && i + 1 < argc) build_dir = argv[++i];
        else if (strcmp(argv[i], "--source-commit") == 0 && i + 1 < argc) source_commit = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host_name = argv[++i];
        else if (strcmp(argv[i], "--receipt-out") == 0 && i + 1 < argc) receipt_out = argv[++i];
        else if (strcmp(argv[i], "--sm-clock-mhz") == 0 && i + 1 < argc) sm_clock_mhz = atof(argv[++i]);
        else if (strcmp(argv[i], "--allow-absent") == 0) allow_absent = true;
        else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }

    char ptxb_path[1024];
    snprintf(ptxb_path, sizeof(ptxb_path), "%s/nvfp4-train-cuda.ptxb", build_dir);

    PcDeviceInfo probe_info;
    PcStatus open_st = pc_open(&probe_info);
    if (open_st == PC_ABSENT && allow_absent) {
        int cu = verify_repo_zero_cu(repo_root);
        printf("[SKIP] NVIDIA CUDA driver absent (--allow-absent); repo .cu check=%d, CPU build verified cleanly.\n", cu);
        return 0;
    }
    CHECK_PC(open_st);
    printf("[GPU] %s (sm_%d%d, %d SMs, %.2f GiB free / %.2f GiB total)\n",
           probe_info.name, probe_info.major, probe_info.minor, probe_info.sms,
           (double)probe_info.free_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)probe_info.total_bytes / (1024.0 * 1024.0 * 1024.0));

    L1Metrics l1;
    verify_level1_purity(repo_root, build_dir, &l1);

    NvtGpu gpu;
    CHECK_PC(nvt_gpu_open(&gpu, ptxb_path));
    CHECK_TRUE(gpu.info.major == 12 && gpu.info.minor == 0,
               "expected Blackwell sm_120 device, got sm_%d%d", gpu.info.major, gpu.info.minor);

    L2Metrics l2;
    verify_level2_parity(&gpu, &l2);

    L3Metrics l3;
    verify_level3_roofline(&gpu, sm_clock_mhz, &l3);

    L4Metrics l4;
    verify_level4_wsd(&gpu, &l4);

    if (receipt_out) {
        write_receipt_json(receipt_out, host_name, source_commit, &gpu, &l1, &l2, &l3, &l4);
        printf("[RECEIPT] wrote %s\n", receipt_out);
    }

    nvt_gpu_close(&gpu);
    printf("[ALL 4 LEVELS PASSED] ZP-08 sm_120a block-scaled NVFP4 + MXFP8-SR verified.\n");
    return 0;
}
