/* Firm reason: 2 (AC-07 / psionic#1279 live NVIDIA CUDA hardware + compute-sanitizer verification
   suite for multi-slot shared-KV per-sequence block masks q4_fa_multislot_chunk_map and
   masked-chunk-skipping FlashAttention q4_fa_multislot_flash_tile4 across 4x4K, 4x8K, and 4x32K). */
#define _POSIX_C_SOURCE 200809L
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda-host.h"
#include "qwen4-coax-bundle.h"

extern const char *qwen4_cuda_fa_skip_cu_source(size_t *out_len);

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static uint32_t f32_to_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    return u;
}

static uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = f32_to_bits(v);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float v = 0.0f;
    memcpy(&v, &u, 4);
    return v;
}

static void cpu_dense_multislot_fa_ref(int n_kv,
                                       int n_q,
                                       const int32_t *cell_slot,
                                       const int32_t *cell_pos,
                                       const int32_t *query_slot,
                                       const int32_t *query_pos,
                                       const float *q_rot,
                                       const float *q_gate_in,
                                       const uint16_t *k_u16,
                                       const uint16_t *v_u16,
                                       float *out_ref) {
    const double scale = 0.0625; /* 1 / sqrt(256) */
    for (int tq = 0; tq < n_q; tq++) {
        const int32_t qs = query_slot[tq];
        const int32_t qp = query_pos[tq];
        for (int hq = 0; hq < 16; hq++) {
            const int hk = hq >> 3;
            const float *qr = q_rot + ((size_t)tq * 16u + (size_t)hq) * 256u;
            const float *qg = q_gate_in + (size_t)tq * 8192u + (size_t)hq * 512u + 256u;
            float *dst      = out_ref + ((size_t)tq * 16u + (size_t)hq) * 256u;

            double m_val = -1.0e300;
            double l_val = 0.0;
            double acc[256];
            for (int d = 0; d < 256; d++) acc[d] = 0.0;

            for (int ks = 0; ks < n_kv; ks++) {
                if (cell_slot[ks] != qs || cell_pos[ks] < 0 || cell_pos[ks] > qp) continue;
                const uint16_t *kp = k_u16 + ((size_t)ks * 2u + (size_t)hk) * 256u;
                const uint16_t *vp = v_u16 + ((size_t)ks * 2u + (size_t)hk) * 256u;
                double dot = 0.0;
                for (int d = 0; d < 256; d++) {
                    dot += (double)(qr[d] * (float)scale) * (double)bf16_to_f32(kp[d]);
                }
                double m_new = (dot > m_val) ? dot : m_val;
                double alpha = (l_val == 0.0) ? 0.0 : exp(m_val - m_new);
                double beta  = exp(dot - m_new);
                m_val = m_new;
                l_val = l_val * alpha + beta;
                for (int d = 0; d < 256; d++) {
                    acc[d] = acc[d] * alpha + beta * (double)bf16_to_f32(vp[d]);
                }
            }
            double inv_l = (l_val > 0.0) ? (1.0 / l_val) : 0.0;
            for (int d = 0; d < 256; d++) {
                float gv = 1.0f / (1.0f + expf(-qg[d]));
                dst[d] = (float)(acc[d] * inv_l) * gv;
            }
        }
    }
}

static void run_case(PcStream st, PcKernel k_map, PcKernel k_fa,
                     const char *label, int seq_len, int n_q,
                     const int32_t *q_slot, const int32_t *q_pos,
                     int expected_active_t0, int expected_skipped_t0,
                     int check_ref) {
    const int N_SLOTS = 4;
    const int N_KV    = N_SLOTS * seq_len;
    const int N_BLKS  = N_KV / 32;
    const int WPS     = (N_BLKS + 31) / 32;
    const int Q_TILE  = 8;
    const int N_QT    = (n_q + Q_TILE - 1) / Q_TILE;
    const size_t KV_ELEMS = (size_t)N_KV * 2u * 256u;

    int32_t  *cell_slot = (int32_t *)malloc((size_t)N_KV * sizeof(int32_t));
    int32_t  *cell_pos  = (int32_t *)malloc((size_t)N_KV * sizeof(int32_t));
    int32_t  *blk_min   = (int32_t *)malloc((size_t)N_BLKS * sizeof(int32_t));
    uint32_t *slot_bm   = (uint32_t *)calloc((size_t)(N_SLOTS * WPS), sizeof(uint32_t));
    uint16_t *k_u16     = (uint16_t *)malloc(KV_ELEMS * sizeof(uint16_t));
    uint16_t *v_u16     = (uint16_t *)malloc(KV_ELEMS * sizeof(uint16_t));
    float    *q_rot     = (float *)malloc((size_t)n_q * 4096u * sizeof(float));
    float    *q_gate    = (float *)malloc((size_t)n_q * 8192u * sizeof(float));
    float    *h_on      = (float *)malloc((size_t)n_q * 4096u * sizeof(float));
    float    *h_off     = (float *)malloc((size_t)n_q * 4096u * sizeof(float));
    float    *h_ref     = check_ref ? (float *)malloc((size_t)n_q * 4096u * sizeof(float)) : NULL;
    int32_t  *h_cnt_on  = (int32_t *)calloc((size_t)N_QT, sizeof(int32_t));
    int32_t  *h_cnt_off = (int32_t *)calloc((size_t)N_QT, sizeof(int32_t));

    int seq_cur[4] = {0, 0, 0, 0};
    for (int b = 0; b < N_BLKS; b++) {
        int owner = ((b >> 2) * 3 + (b & 3)) & 3;
        blk_min[b] = seq_cur[owner];
        for (int j = 0; j < 32; j++) {
            int c = b * 32 + j;
            cell_slot[c] = owner;
            cell_pos[c]  = seq_cur[owner]++;
        }
    }
    coax_rv_s32 rv_cs = { cell_slot, N_KV };
    coax_v_u32  v_bm  = { slot_bm,   N_SLOTS * WPS };
    CHECK(fa_build_slot_block_bitmap(N_SLOTS, N_KV, 32, rv_cs, v_bm) == COAX_Q4AttnStatus_ok, "bitmap");

    for (size_t i = 0; i < KV_ELEMS; i++) {
        k_u16[i] = f32_to_bf16_rne((float)(((int)(i * 7u + 3u) % 19) - 9) * 0.125f);
        v_u16[i] = f32_to_bf16_rne((float)(((int)(i * 5u + 2u) % 23) - 11) * 0.125f);
    }
    for (size_t i = 0; i < (size_t)n_q * 4096u; i++) q_rot[i]  = (float)(((int)(i * 17u + 1u) % 29) - 14) * 0.0625f;
    for (size_t i = 0; i < (size_t)n_q * 8192u; i++) q_gate[i] = (float)(((int)(i * 9u + 4u) % 17) - 8) * 0.25f;

    PcBuffer d_bm = 0, d_bmin = 0, d_cs = 0, d_cp = 0, d_qs = 0, d_qp = 0;
    PcBuffer d_act_on = 0, d_cnt_on = 0, d_act_off = 0, d_cnt_off = 0;
    PcBuffer d_q = 0, d_qg = 0, d_k = 0, d_v = 0, d_out_on = 0, d_out_off = 0;

    CHECK(pc_alloc((size_t)(N_SLOTS * WPS) * 4u, &d_bm) == PC_OK, "alloc bm");
    CHECK(pc_alloc((size_t)N_BLKS * 4u, &d_bmin) == PC_OK, "alloc bmin");
    CHECK(pc_alloc((size_t)N_KV * 4u, &d_cs) == PC_OK, "alloc cs");
    CHECK(pc_alloc((size_t)N_KV * 4u, &d_cp) == PC_OK, "alloc cp");
    CHECK(pc_alloc((size_t)n_q * 4u, &d_qs) == PC_OK, "alloc qs");
    CHECK(pc_alloc((size_t)n_q * 4u, &d_qp) == PC_OK, "alloc qp");
    CHECK(pc_alloc((size_t)(N_QT * N_BLKS) * 4u, &d_act_on) == PC_OK, "alloc act_on");
    CHECK(pc_alloc((size_t)N_QT * 4u, &d_cnt_on) == PC_OK, "alloc cnt_on");
    CHECK(pc_alloc((size_t)(N_QT * N_BLKS) * 4u, &d_act_off) == PC_OK, "alloc act_off");
    CHECK(pc_alloc((size_t)N_QT * 4u, &d_cnt_off) == PC_OK, "alloc cnt_off");
    CHECK(pc_alloc((size_t)n_q * 4096u * 4u, &d_q) == PC_OK, "alloc q");
    CHECK(pc_alloc((size_t)n_q * 8192u * 4u, &d_qg) == PC_OK, "alloc qg");
    CHECK(pc_alloc(KV_ELEMS * 2u, &d_k) == PC_OK, "alloc k");
    CHECK(pc_alloc(KV_ELEMS * 2u, &d_v) == PC_OK, "alloc v");
    CHECK(pc_alloc((size_t)n_q * 4096u * 4u, &d_out_on) == PC_OK, "alloc out_on");
    CHECK(pc_alloc((size_t)n_q * 4096u * 4u, &d_out_off) == PC_OK, "alloc out_off");

    CHECK(pc_upload(d_bm, slot_bm, (size_t)(N_SLOTS * WPS) * 4u, st) == PC_OK, "up bm");
    CHECK(pc_upload(d_bmin, blk_min, (size_t)N_BLKS * 4u, st) == PC_OK, "up bmin");
    CHECK(pc_upload(d_cs, cell_slot, (size_t)N_KV * 4u, st) == PC_OK, "up cs");
    CHECK(pc_upload(d_cp, cell_pos, (size_t)N_KV * 4u, st) == PC_OK, "up cp");
    CHECK(pc_upload(d_qs, q_slot, (size_t)n_q * 4u, st) == PC_OK, "up qs");
    CHECK(pc_upload(d_qp, q_pos, (size_t)n_q * 4u, st) == PC_OK, "up qp");
    CHECK(pc_upload(d_q, q_rot, (size_t)n_q * 4096u * 4u, st) == PC_OK, "up q");
    CHECK(pc_upload(d_qg, q_gate, (size_t)n_q * 8192u * 4u, st) == PC_OK, "up qg");
    CHECK(pc_upload(d_k, k_u16, KV_ELEMS * 2u, st) == PC_OK, "up k");
    CHECK(pc_upload(d_v, v_u16, KV_ELEMS * 2u, st) == PC_OK, "up v");

    PcArg am_on[14] = {
        {PC_ARG_INT, n_q, 0, 0, 0}, {PC_ARG_INT, Q_TILE, 0, 0, 0}, {PC_ARG_INT, N_BLKS, 0, 0, 0},
        {PC_ARG_INT, N_SLOTS, 0, 0, 0}, {PC_ARG_INT, WPS, 0, 0, 0}, {PC_ARG_INT, N_BLKS, 0, 0, 0},
        {PC_ARG_INT, 1, 0, 0, 0}, {PC_ARG_INT, 1, 0, 0, 0},
        {PC_ARG_VIEW, 0, 0, d_bm, (int64_t)N_SLOTS * WPS},
        {PC_ARG_VIEW, 0, 0, d_bmin, N_BLKS},
        {PC_ARG_VIEW, 0, 0, d_qs, n_q},
        {PC_ARG_VIEW, 0, 0, d_qp, n_q},
        {PC_ARG_VIEW, 0, 0, d_act_on, (int64_t)N_QT * N_BLKS},
        {PC_ARG_VIEW, 0, 0, d_cnt_on, N_QT}
    };
    PcArg am_off[14];
    memcpy(am_off, am_on, sizeof(am_on));
    am_off[6].i = 0; /* blk_part = 0 */
    am_off[7].i = 0; /* skip_on  = 0 (dense full-scan) */
    am_off[12].data = d_act_off;
    am_off[13].data = d_cnt_off;

    CHECK(pc_launch_groups_smem(k_map, N_QT, 256, 0, am_on, 14, st) == PC_OK, "launch map on");
    CHECK(pc_launch_groups_smem(k_map, N_QT, 256, 0, am_off, 14, st) == PC_OK, "launch map off");

    PcArg af_on[25] = {
        {PC_ARG_INT, n_q, 0, 0, 0}, {PC_ARG_INT, Q_TILE, 0, 0, 0}, {PC_ARG_INT, N_KV, 0, 0, 0},
        {PC_ARG_INT, 32, 0, 0, 0},  {PC_ARG_INT, 16, 0, 0, 0},     {PC_ARG_INT, 2, 0, 0, 0},
        {PC_ARG_INT, 256, 0, 0, 0}, {PC_ARG_INT, 1, 0, 0, 0},      {PC_ARG_INT, N_BLKS, 0, 0, 0},
        {PC_ARG_INT, 3, 0, 0, 0},
        {PC_ARG_VIEW, 0, 0, d_q, (int64_t)n_q * 4096},
        {PC_ARG_VIEW, 0, 0, d_qg, (int64_t)n_q * 8192},
        {PC_ARG_INT, 8192, 0, 0, 0},
        {PC_ARG_VIEW, 0, 0, d_k, (int64_t)KV_ELEMS},
        {PC_ARG_VIEW, 0, 0, d_v, (int64_t)KV_ELEMS},
        {PC_ARG_VIEW, 0, 0, d_cs, N_KV},
        {PC_ARG_VIEW, 0, 0, d_cp, N_KV},
        {PC_ARG_VIEW, 0, 0, d_qs, n_q},
        {PC_ARG_VIEW, 0, 0, d_qp, n_q},
        {PC_ARG_VIEW, 0, 0, d_act_on, (int64_t)N_QT * N_BLKS},
        {PC_ARG_VIEW, 0, 0, d_cnt_on, N_QT},
        {PC_ARG_VIEW, 0, 0, d_out_on, 1},
        {PC_ARG_VIEW, 0, 0, d_out_on, 1},
        {PC_ARG_VIEW, 0, 0, d_out_on, 1},
        {PC_ARG_VIEW, 0, 0, d_out_on, (int64_t)n_q * 4096}
    };
    PcArg af_off[25];
    memcpy(af_off, af_on, sizeof(af_on));
    af_off[19].data = d_act_off;
    af_off[20].data = d_cnt_off;
    af_off[21].data = d_out_off;
    af_off[22].data = d_out_off;
    af_off[23].data = d_out_off;
    af_off[24].data = d_out_off;

    CHECK(pc_launch_groups_smem(k_fa, (int64_t)n_q * 2, 256, 0, af_on, 25, st) == PC_OK, "launch fa on");
    CHECK(pc_launch_groups_smem(k_fa, (int64_t)n_q * 2, 256, 0, af_off, 25, st) == PC_OK, "launch fa off");
    CHECK(pc_download(h_cnt_on, d_cnt_on, (size_t)N_QT * 4u, st) == PC_OK, "dl cnt_on");
    CHECK(pc_download(h_cnt_off, d_cnt_off, (size_t)N_QT * 4u, st) == PC_OK, "dl cnt_off");
    CHECK(pc_download(h_on, d_out_on, (size_t)n_q * 4096u * 4u, st) == PC_OK, "dl out_on");
    CHECK(pc_download(h_off, d_out_off, (size_t)n_q * 4096u * 4u, st) == PC_OK, "dl out_off");
    CHECK(pc_sync_stream(st) == PC_OK, "sync");

    int skipped_t0 = N_BLKS - h_cnt_on[0];
    CHECK(h_cnt_off[0] == N_BLKS, "%s: expected dense active=%d, got %d", label, N_BLKS, h_cnt_off[0]);
    CHECK(h_cnt_on[0] == expected_active_t0 && skipped_t0 == expected_skipped_t0,
          "%s: expected active=%d skipped=%d, got active=%d skipped=%d",
          label, expected_active_t0, expected_skipped_t0, h_cnt_on[0], skipped_t0);

    for (int i = 0; i < n_q * 4096; i++) {
        CHECK(f32_to_bits(h_on[i]) == f32_to_bits(h_off[i]),
              "%s: 0-ULP mismatch at %d (%g vs %g)", label, i, h_on[i], h_off[i]);
    }

    float max_ref_err = 0.0f;
    if (check_ref) {
        cpu_dense_multislot_fa_ref(N_KV, n_q, cell_slot, cell_pos, q_slot, q_pos,
                                   q_rot, q_gate, k_u16, v_u16, h_ref);
        for (int i = 0; i < n_q * 4096; i++) {
            float d = fabsf(h_on[i] - h_ref[i]);
            if (d > max_ref_err) max_ref_err = d;
        }
        CHECK(max_ref_err < 5.0e-6f, "%s: max_ref_err=%g >= 5e-6", label, max_ref_err);
    }

    printf("[PASS] %s: active=%d/%d skipped=%d/%d (100%% non-owner skipped), 0-ULP vs dense, max_fp64_err=%.2e\n",
           label, h_cnt_on[0], N_BLKS, skipped_t0, N_BLKS, (double)max_ref_err);

    pc_free(d_out_off); pc_free(d_out_on); pc_free(d_v); pc_free(d_k); pc_free(d_qg); pc_free(d_q);
    pc_free(d_cnt_off); pc_free(d_act_off); pc_free(d_cnt_on); pc_free(d_act_on);
    pc_free(d_qp); pc_free(d_qs); pc_free(d_cp); pc_free(d_cs); pc_free(d_bmin); pc_free(d_bm);
    free(h_cnt_off); free(h_cnt_on); free(h_ref); free(h_off); free(h_on);
    free(q_gate); free(q_rot); free(v_u16); free(k_u16);
    free(slot_bm); free(blk_min); free(cell_pos); free(cell_slot);
}

int main(void) {
    PcDeviceInfo dev;
    if (pc_open(&dev) != PC_OK) {
        printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    printf("GPU: %s (sm_%d%d, l2=%.1f MiB)\n", dev.name, dev.major, dev.minor, (double)dev.l2_bytes / 1048576.0);

    size_t cu_len = 0;
    const char *cu_src = qwen4_cuda_fa_skip_cu_source(&cu_len);
    PcModule mod = NULL;
    double sec = 0.0;
    CHECK(pc_compile(cu_src, cu_len, "q4_fa_multislot_skip.cu", &mod, &sec) == PC_OK,
          "pc_compile failed: %s", pc_log());
    PcKernel k_map = NULL, k_fa = NULL;
    CHECK(pc_kernel(mod, "q4_fa_multislot_chunk_map", &k_map) == PC_OK, "k_map");
    CHECK(pc_kernel(mod, "q4_fa_multislot_flash_tile4", &k_fa) == PC_OK, "k_fa");
    PcStream st = NULL;
    CHECK(pc_stream(&st) == PC_OK, "pc_stream");

    const int32_t qs_4k[3]  = {1, 1, 1};
    const int32_t qp_4k[3]  = {4093, 4094, 4095};
    run_case(st, k_map, k_fa, "4x4K (16,384 cells, n_q=3 ragged)", 4096, 3, qs_4k, qp_4k, 128, 384, 1);

    const int32_t qs_8k[3]  = {2, 2, 2};
    const int32_t qp_8k[3]  = {8189, 8190, 8191};
    run_case(st, k_map, k_fa, "4x8K (32,768 cells, n_q=3 ragged)", 8192, 3, qs_8k, qp_8k, 256, 768, 1);

    const int32_t qs_32k[2] = {3, 3};
    const int32_t qp_32k[2] = {32766, 32767};
    run_case(st, k_map, k_fa, "4x32K (131,072 cells, n_q=2 ragged)", 32768, 2, qs_32k, qp_32k, 1024, 3072, 1);

    pc_destroy_stream(st);
    pc_unload(mod);
    printf("PASS: attention_ac07_cuda_test live CUDA multi-slot FA (4x4K, 4x8K, 4x32K)\n");
    return 0;
}
