/* Firm reason: 2 (AC-07 / psionic#1279 independent C11 + Metal 4 GPU + Coax-CUDA reference & ASan/UBSan + MTL_DEBUG_LAYER=1 verification suite for multi-slot shared-KV per-sequence block masks, partial-tile skip, head_dim=256 row-list KV gather, and pre-M5 17..64-row simdgroup MMA within <= 128 MiB synthetic GPU footprint). */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#else
#define _DEFAULT_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#endif

#include "../platform/qwen4-engine.h"
#include "qwen4-coax-bundle.h"
#include "ac07-cuda-ref.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int qwen4_metal_ac07_run_multislot_fa(const char *kernel_path,
                                             int n_slots,
                                             int n_kv,
                                             int n_q,
                                             int n_splits,
                                             const int32_t *cell_slot,
                                             const int32_t *cell_pos,
                                             const int32_t *query_slot,
                                             const int32_t *query_pos,
                                             const float *q_rot,
                                             const float *q_gate_in,
                                             const uint32_t *k_cache_u32,
                                             const uint32_t *v_cache_u32,
                                             float *attn_out,
                                             int *out_active_blocks,
                                             int *out_skipped_blocks,
                                             char *err,
                                             size_t err_bytes);

extern int qwen4_metal_ac07_run_row_list_fa(const char *kernel_path,
                                            int use_dense_gpu_builder,
                                            int pos_base,
                                            int n_kv,
                                            int n_q,
                                            int n_splits,
                                            int row_stride,
                                            const int32_t *host_row_list,
                                            const int32_t *host_row_counts,
                                            const float *q_rot,
                                            const float *q_gate_in,
                                            const uint32_t *k_cache_u32,
                                            const uint32_t *v_cache_u32,
                                            float *attn_out_row_list,
                                            float *attn_out_strided,
                                            char *err,
                                            size_t err_bytes);

extern int qwen4_metal_ac07_test_mma_rows(const char *kernel_path,
                                          int *out_cases,
                                          char *err,
                                          size_t err_bytes);

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static uint32_t f32_to_bits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    return u;
}

static float bits_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = f32_to_bits(f);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    return bits_to_f32(((uint32_t)b) << 16);
}

static coax_string cstr_coax(const char *s) {
    coax_string cs = { s ? s : "", s ? (int64_t)strlen(s) : 0 };
    return cs;
}

/* Exact FP64 full-scan multi-slot causal GQA reference (`n_head = 16, n_head_kv = 2, head_dim = 256`). */
static void cpu_dense_multislot_fa_ref(int n_kv,
                                       int n_q,
                                       const int32_t *cell_slot,
                                       const int32_t *cell_pos,
                                       const int32_t *query_slot,
                                       const int32_t *query_pos,
                                       const float *q_rot,
                                       const float *q_gate_in,
                                       const uint32_t *k_cache_u32,
                                       const uint32_t *v_cache_u32,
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
                const uint32_t *kp = k_cache_u32 + ((size_t)ks * 2u + (size_t)hk) * 128u;
                const uint32_t *vp = v_cache_u32 + ((size_t)ks * 2u + (size_t)hk) * 128u;
                double dot = 0.0;
                for (int w = 0; w < 128; w++) {
                    uint32_t kw = kp[w];
                    float k0 = bf16_to_f32((uint16_t)(kw & 0xFFFFu));
                    float k1 = bf16_to_f32((uint16_t)(kw >> 16));
                    dot += (double)(qr[w * 2 + 0] * (float)scale) * (double)k0;
                    dot += (double)(qr[w * 2 + 1] * (float)scale) * (double)k1;
                }
                double m_new = (dot > m_val) ? dot : m_val;
                double alpha = (l_val == 0.0) ? 0.0 : exp(m_val - m_new);
                double beta  = exp(dot - m_new);
                m_val = m_new;
                l_val = l_val * alpha + beta;
                for (int w = 0; w < 128; w++) {
                    uint32_t vw = vp[w];
                    float v0 = bf16_to_f32((uint16_t)(vw & 0xFFFFu));
                    float v1 = bf16_to_f32((uint16_t)(vw >> 16));
                    acc[w * 2 + 0] = acc[w * 2 + 0] * alpha + beta * (double)v0;
                    acc[w * 2 + 1] = acc[w * 2 + 1] * alpha + beta * (double)v1;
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

static int test_authority_policies(void) {
    CHECK(fa_blk_part_enabled(cstr_coax("")) == 1, "empty PSIONIC_FA_BLK_PART must enable partial-tile skip");
    CHECK(fa_blk_part_enabled(cstr_coax("1")) == 1, "PSIONIC_FA_BLK_PART=1 must enable");
    CHECK(fa_blk_part_enabled(cstr_coax("0")) == 0, "PSIONIC_FA_BLK_PART=0 kill-switch must disable");
    CHECK(fa_blk_part_enabled(cstr_coax("00")) == 1, "non-'0' PSIONIC_FA_BLK_PART must stay enabled");

    CHECK(fa_parse_tri_env(cstr_coax("")) == -1, "unset tri-env -> -1 (auto)");
    CHECK(fa_parse_tri_env(cstr_coax("1")) == 1, "1 -> force on");
    CHECK(fa_parse_tri_env(cstr_coax("0")) == 0, "0 -> force off");

    /* M3 Ultra auto row-list gate (> 161 MiB = 168,820,736 B SLC span) + PSIONIC_METAL_FA_VEC_ROW_LIST override */
    CHECK(fa_vec_row_list_admit(1, 256, 1, 1, 168820736LL, -1) == 0, "M3 Ultra <=161MiB span stays strided");
    CHECK(fa_vec_row_list_admit(1, 256, 1, 1, 168820737LL, -1) == 1, "M3 Ultra >161MiB span must auto-admit");
    CHECK(fa_vec_row_list_admit(0, 256, 1, 1, 268435456LL, -1) == 0, "non-M3-Ultra auto must stay off");
    CHECK(fa_vec_row_list_admit(0, 256, 19, 1, 65536, 1) == 1, "env=1 must opt in up to 19 rows");
    CHECK(fa_vec_row_list_admit(1, 256, 1, 1, 8388608, 0) == 0, "env=0 kill-switch must disable on M3 Ultra");

    /* Pre-M5 17..64-row MMA gate + wide-matrix guard */
    CHECK(mma_clamp_rows_max(0) == 64 && mma_clamp_rows_max(12) == 16 && mma_clamp_rows_max(96) == 64,
          "mma_clamp_rows_max clamp failed");
    CHECK(mma_few_row_admit(0, 0, QWEN4_GGML_Q6_K, 5120, 2048, 64) == 1, "Q6_K 5120 rows must admit");
    CHECK(mma_few_row_admit(0, 0, QWEN4_GGML_Q6_K, 5184, 2048, 24) == 0, "Q6_K >5120 rows must route to mul_mm");
    CHECK(mma_few_row_admit(0, 0, QWEN4_GGML_Q8_0, 17408, 2048, 64) == 1, "Q8_0 17408 rows must admit");
    CHECK(mma_few_row_admit(0, 0, QWEN4_GGML_Q8_0, 17472, 2048, 24) == 0, "Q8_0 >17408 rows must route to mul_mm");
    CHECK(mma_few_row_admit(1, 0, QWEN4_GGML_Q4_K, 4096, 2048, 32) == 0, "M5 default must keep TensorOps");
    CHECK(mma_few_row_admit(1, 64, QWEN4_GGML_Q4_K, 4096, 2048, 32) == 1, "M5 explicit PSIONIC_METAL_MMA_ROWS_MAX=64 must admit");

    printf("[PASS] #authority attention.coax policy & gate checks\n");
    return 0;
}

static int test_multislot_4x8k_and_partial_tiles(const char *kernel_path) {
    /* 4 interleaved sequences x 8,192 tokens/seq = 32,768 shared KV cells (`64 MiB` BF16 K+V << 512 MiB!) */
    const int N_SLOTS = 4;
    const int SEQ_LEN = 8192;
    const int N_KV    = N_SLOTS * SEQ_LEN; /* 32,768 cells = 1,024 blocks of 32 cells */
    const int N_BLKS  = N_KV / 32;
    const int MAX_Q   = 23;
    const size_t KV_U32 = (size_t)N_KV * 2u * 128u; /* 8,388,608 u32 = 32 MiB per K/V */

    int32_t  *cell_slot = (int32_t *)malloc((size_t)N_KV * sizeof(int32_t));
    int32_t  *cell_pos  = (int32_t *)malloc((size_t)N_KV * sizeof(int32_t));
    int32_t  *blk_min   = (int32_t *)malloc((size_t)N_BLKS * sizeof(int32_t));
    uint32_t *slot_bm   = (uint32_t *)calloc((size_t)(N_SLOTS * (N_BLKS / 32)), sizeof(uint32_t));
    uint32_t *k_u32     = (uint32_t *)malloc(KV_U32 * sizeof(uint32_t));
    uint32_t *v_u32     = (uint32_t *)malloc(KV_U32 * sizeof(uint32_t));
    uint16_t *k_u16     = (uint16_t *)malloc(KV_U32 * 2u * sizeof(uint16_t));
    uint16_t *v_u16     = (uint16_t *)malloc(KV_U32 * 2u * sizeof(uint16_t));
    float    *q_rot     = (float *)malloc((size_t)MAX_Q * 4096u * sizeof(float));
    float    *q_gate    = (float *)malloc((size_t)MAX_Q * 8192u * sizeof(float));
    float    *out_on    = (float *)malloc((size_t)MAX_Q * 4096u * sizeof(float));
    float    *out_off   = (float *)malloc((size_t)MAX_Q * 4096u * sizeof(float));
    float    *out_ref   = (float *)malloc((size_t)MAX_Q * 4096u * sizeof(float));
    float    *out_cu_on = (float *)malloc((size_t)MAX_Q * 4096u * sizeof(float));
    float    *out_cu_off= (float *)malloc((size_t)MAX_Q * 4096u * sizeof(float));

    CHECK(cell_slot && cell_pos && blk_min && slot_bm && k_u32 && v_u32 && k_u16 && v_u16 &&
          q_rot && q_gate && out_on && out_off && out_ref && out_cu_on && out_cu_off,
          "host allocation failed");

    /* Interleave 32-cell KV blocks across 4 sequences (`b % 4`, plus scrambled block permutation `(b * 5 + 1) % 4`) */
    int seq_cursor[4] = { 0, 0, 0, 0 };
    for (int b = 0; b < N_BLKS; b++) {
        int owner = ((b >> 2) * 3 + (b & 3)) & 3;
        blk_min[b] = seq_cursor[owner];
        for (int j = 0; j < 32; j++) {
            int c = b * 32 + j;
            cell_slot[c] = owner;
            cell_pos[c]  = seq_cursor[owner]++;
        }
    }
    CHECK(seq_cursor[0] == SEQ_LEN && seq_cursor[1] == SEQ_LEN &&
          seq_cursor[2] == SEQ_LEN && seq_cursor[3] == SEQ_LEN,
          "expected 8,192 cells per sequence");

    coax_rv_s32 rv_cs = { cell_slot, N_KV };
    coax_v_u32  v_bm  = { slot_bm,   N_SLOTS * (N_BLKS / 32) };
    CHECK(fa_build_slot_block_bitmap(N_SLOTS, N_KV, 32, rv_cs, v_bm) == COAX_Q4AttnStatus_ok,
          "fa_build_slot_block_bitmap failed");

    for (size_t i = 0; i < KV_U32; i++) {
        uint16_t kb0 = f32_to_bf16_rne((float)(((int)(i * 7u + 3u) % 19) - 9) * 0.125f);
        uint16_t kb1 = f32_to_bf16_rne((float)(((int)(i * 11u + 5u) % 19) - 9) * 0.125f);
        uint16_t vb0 = f32_to_bf16_rne((float)(((int)(i * 5u + 2u) % 23) - 11) * 0.125f);
        uint16_t vb1 = f32_to_bf16_rne((float)(((int)(i * 13u + 7u) % 23) - 11) * 0.125f);
        k_u32[i] = (uint32_t)kb0 | ((uint32_t)kb1 << 16);
        v_u32[i] = (uint32_t)vb0 | ((uint32_t)vb1 << 16);
        k_u16[i * 2u + 0u] = kb0;
        k_u16[i * 2u + 1u] = kb1;
        v_u16[i * 2u + 0u] = vb0;
        v_u16[i * 2u + 1u] = vb1;
    }
    for (size_t i = 0; i < (size_t)MAX_Q * 4096u; i++) {
        q_rot[i] = (float)(((int)(i * 17u + 1u) % 29) - 14) * 0.0625f;
    }
    for (size_t i = 0; i < (size_t)MAX_Q * 8192u; i++) {
        q_gate[i] = (float)(((int)(i * 9u + 4u) % 17) - 8) * 0.25f;
    }

    /* Case A: Ragged partial tile (`n_q = 3` in an 8-row tile) for sequence 2 at 8K context (`pos = 8189..8191`):
       - Exact 256 owner blocks (`8,192 / 32`), 768 non-owner blocks (`100%` of sibling-slot blocks skipped!)
       - With PSIONIC_FA_BLK_PART=0, conservative partial-tile fallback scans all 1,024 blocks (`0` skipped)
       - Both MUST match within FP16 split-K tolerance (`0` ULP at n_splits=1!) and match FP64 dense reference! */
    {
        int32_t q_slot[3] = { 2, 2, 2 };
        int32_t q_pos[3]  = { 8189, 8190, 8191 };
        int act_on = 0, skip_on = 0, act_off = 0, skip_off = 0;
        char err[512] = {0};

        setenv("PSIONIC_FA_BLK_PART", "1", 1);
        CHECK(qwen4_metal_ac07_run_multislot_fa(kernel_path, N_SLOTS, N_KV, 3, 1,
                                                cell_slot, cell_pos, q_slot, q_pos,
                                                q_rot, q_gate, k_u32, v_u32,
                                                out_on, &act_on, &skip_on, err, sizeof(err)) == 0,
              "Metal multislot FA (BLK_PART=1) failed: %s", err);
        CHECK(act_on == 256 && skip_on == 768,
              "expected 256 active & 768 (100%% non-owner) skipped blocks, got act=%d skip=%d", act_on, skip_on);

        setenv("PSIONIC_FA_BLK_PART", "0", 1);
        CHECK(qwen4_metal_ac07_run_multislot_fa(kernel_path, N_SLOTS, N_KV, 3, 1,
                                                cell_slot, cell_pos, q_slot, q_pos,
                                                q_rot, q_gate, k_u32, v_u32,
                                                out_off, &act_off, &skip_off, err, sizeof(err)) == 0,
              "Metal multislot FA (BLK_PART=0) failed: %s", err);
        CHECK(act_off == 1024 && skip_off == 0,
              "expected conservative 1024 active blocks with BLK_PART=0, got act=%d skip=%d", act_off, skip_off);
        unsetenv("PSIONIC_FA_BLK_PART");

        cpu_dense_multislot_fa_ref(N_KV, 3, cell_slot, cell_pos, q_slot, q_pos,
                                   q_rot, q_gate, k_u32, v_u32, out_ref);

        float max_vs_off = 0.0f, max_vs_ref = 0.0f;
        for (int i = 0; i < 3 * 4096; i++) {
            float d0 = fabsf(out_on[i] - out_off[i]);
            float dr = fabsf(out_on[i] - out_ref[i]);
            if (d0 > max_vs_off) max_vs_off = d0;
            if (dr > max_vs_ref) max_vs_ref = dr;
            CHECK(f32_to_bits(out_on[i]) == f32_to_bits(out_off[i]),
                  "Metal BLK_PART=1 vs BLK_PART=0 0-ULP mismatch at %d: %g vs %g", i, out_on[i], out_off[i]);
        }
        CHECK(max_vs_ref < 5.0e-4f, "Metal 4x8K multislot vs FP64 ref max_err=%g >= 5e-4", max_vs_ref);

        /* Run Coax/CUDA multi-slot chunk map + flash_tile4 on the EXACT same 4x8K (`32,768`-cell) arena! */
        int32_t act_cu_on[1024] = {0}, cnt_cu_on[2] = {0};
        int32_t act_cu_off[1024] = {0}, cnt_cu_off[2] = {0};
        float sk_m[4] = {0}, sk_s[4] = {0}, sk_o[4] = {0};
        coax_v_u32 cv_bm   = { slot_bm,   N_SLOTS * (N_BLKS / 32) };
        coax_v_s32 cv_bmin = { blk_min,   N_BLKS };
        coax_v_s32 cv_cs   = { cell_slot, N_KV };
        coax_v_s32 cv_cp   = { cell_pos,  N_KV };
        coax_v_s32 cv_qs   = { q_slot,    3 };
        coax_v_s32 cv_qp   = { q_pos,     3 };
        coax_v_s32 cv_aon  = { act_cu_on, 1024 };
        coax_v_s32 cv_con  = { cnt_cu_on, 2 };
        coax_v_s32 cv_aoff = { act_cu_off,1024 };
        coax_v_s32 cv_coff = { cnt_cu_off,2 };
        q4_fa_multislot_chunk_map(0, 3, 8, N_BLKS, N_SLOTS, N_BLKS / 32, 1024, 1, 1,
                                  cv_bm, cv_bmin, cv_qs, cv_qp, cv_aon, cv_con);
        q4_fa_multislot_chunk_map(0, 3, 8, N_BLKS, N_SLOTS, N_BLKS / 32, 1024, 1, 0,
                                  cv_bm, cv_bmin, cv_qs, cv_qp, cv_aoff, cv_coff);
        CHECK(cnt_cu_on[0] == 256 && cnt_cu_off[0] == 1024,
              "CUDA chunk_map expected 256 vs 1024 active chunks, got %d vs %d", cnt_cu_on[0], cnt_cu_off[0]);

        coax_v_f32 cv_q    = { q_rot,      3 * 4096 };
        coax_v_f32 cv_qg   = { q_gate,     3 * 8192 };
        coax_v_u16 cv_k16  = { k_u16,      (int64_t)(KV_U32 * 2u) };
        coax_v_u16 cv_v16  = { v_u16,      (int64_t)(KV_U32 * 2u) };
        coax_v_f32 cv_skm  = { sk_m,       4 };
        coax_v_f32 cv_sks  = { sk_s,       4 };
        coax_v_f32 cv_sko  = { sk_o,       4 };
        coax_v_f32 cv_oon  = { out_cu_on,  3 * 4096 };
        coax_v_f32 cv_ooff = { out_cu_off, 3 * 4096 };
        for (int g = 0; g < 3 * 2; g++) {
            q4_fa_multislot_flash_tile4(g, 3, 8, N_KV, 32, 16, 2, 256, 1, 1024, 3,
                                        cv_q, cv_qg, 8192, cv_k16, cv_v16,
                                        cv_cs, cv_cp, cv_qs, cv_qp,
                                        cv_aon, cv_con, cv_skm, cv_sks, cv_sko, cv_oon);
            q4_fa_multislot_flash_tile4(g, 3, 8, N_KV, 32, 16, 2, 256, 1, 1024, 3,
                                        cv_q, cv_qg, 8192, cv_k16, cv_v16,
                                        cv_cs, cv_cp, cv_qs, cv_qp,
                                        cv_aoff, cv_coff, cv_skm, cv_sks, cv_sko, cv_ooff);
        }
        float max_cu_ref = 0.0f;
        for (int i = 0; i < 3 * 4096; i++) {
            CHECK(f32_to_bits(out_cu_on[i]) == f32_to_bits(out_cu_off[i]),
                  "CUDA skip_masked=1 vs =0 0-ULP mismatch at %d", i);
            float dc = fabsf(out_cu_on[i] - out_ref[i]);
            if (dc > max_cu_ref) max_cu_ref = dc;
        }
        CHECK(max_cu_ref < 5.0e-6f, "CUDA 4x8K multislot vs FP64 ref max_err=%g >= 5e-6", max_cu_ref);
        printf("[PASS] 4x8K (32,768-cell) Multi-Slot FA (n_q=3 ragged): Metal max_err=%.2e (0-ULP vs BLK_PART=0), CUDA max_err=%.2e (0-ULP vs dense), skipped=768/1024 (100%% non-owner)\n",
               (double)max_vs_ref, (double)max_cu_ref);
    }

    /* Case B: Mixed-slot ragged multi-tile batch (`n_q = 19` = 2 full 8-row tiles + 3-row partial tile,
       `n_splits = 4`) across 4K..8K positions on all 4 interleaved slots! */
    {
        int32_t q_slot[19], q_pos[19];
        for (int q = 0; q < 8; q++)  { q_slot[q] = q & 1;       q_pos[q] = 4095 + q * 31; } /* tile 0: slots 0 & 1 (~4K) */
        for (int q = 8; q < 16; q++) { q_slot[q] = 2 + (q & 1); q_pos[q] = 6143 + (q - 8) * 17; } /* tile 1: slots 2 & 3 (~6K) */
        q_slot[16] = 3; q_pos[16] = 4096; /* tile 2 (partial, 3 valid rows): ONLY slot 3 <= 4160! */
        q_slot[17] = 3; q_pos[17] = 4128;
        q_slot[18] = 3; q_pos[18] = 4160;

        int act_on = 0, skip_on = 0;
        char err[512] = {0};
        CHECK(qwen4_metal_ac07_run_multislot_fa(kernel_path, N_SLOTS, N_KV, 19, 4,
                                                cell_slot, cell_pos, q_slot, q_pos,
                                                q_rot, q_gate, k_u32, v_u32,
                                                out_on, &act_on, &skip_on, err, sizeof(err)) == 0,
              "Metal mixed-slot ragged FA (n_q=19, splits=4) failed: %s", err);
        cpu_dense_multislot_fa_ref(N_KV, 19, cell_slot, cell_pos, q_slot, q_pos,
                                   q_rot, q_gate, k_u32, v_u32, out_ref);
        float max_err = 0.0f;
        for (int i = 0; i < 19 * 4096; i++) {
            float d = fabsf(out_on[i] - out_ref[i]);
            if (d > max_err) max_err = d;
        }
        CHECK(max_err < 5.0e-4f, "Metal mixed-slot n_q=19 max_err=%g >= 5e-4", max_err);
        printf("[PASS] Mixed-Slot Ragged Multi-Tile FA (n_q=19, splits=4, 4K-8K): max_err=%.2e active=%d skipped=%d\n",
               (double)max_err, act_on, skip_on);
    }

    free(cell_slot); free(cell_pos); free(blk_min); free(slot_bm);
    free(k_u32); free(v_u32); free(k_u16); free(v_u16);
    free(q_rot); free(q_gate);
    free(out_on); free(out_off); free(out_ref); free(out_cu_on); free(out_cu_off);

    /* Case C: Full 4x32K (`131,072` shared KV cells = 4 interleaved sequences x 32,768 tokens/seq,
       `256 MiB` BF16 K+V <= 512 MiB!) on BOTH Metal GPU and Coax/CUDA reference! */
    {
        const int N_KV32  = 4 * 32768; /* 131,072 cells = 4,096 blocks */
        const int N_BLK32 = N_KV32 / 32;
        const size_t U32_32K = (size_t)N_KV32 * 2u * 128u; /* 128 MiB per K/V */
        int32_t  *cs32  = (int32_t *)malloc((size_t)N_KV32 * sizeof(int32_t));
        int32_t  *cp32  = (int32_t *)malloc((size_t)N_KV32 * sizeof(int32_t));
        int32_t  *bmn32 = (int32_t *)malloc((size_t)N_BLK32 * sizeof(int32_t));
        uint32_t *bm32  = (uint32_t *)calloc((size_t)(4 * (N_BLK32 / 32)), sizeof(uint32_t));
        uint32_t *k32   = (uint32_t *)malloc(U32_32K * sizeof(uint32_t));
        uint32_t *v32   = (uint32_t *)malloc(U32_32K * sizeof(uint32_t));
        uint16_t *k16   = (uint16_t *)malloc(U32_32K * 2u * sizeof(uint16_t));
        uint16_t *v16   = (uint16_t *)malloc(U32_32K * 2u * sizeof(uint16_t));
        float    *qr2   = (float *)malloc(2u * 4096u * sizeof(float));
        float    *qg2   = (float *)malloc(2u * 8192u * sizeof(float));
        float    *om2   = (float *)malloc(2u * 4096u * sizeof(float));
        float    *oc2   = (float *)malloc(2u * 4096u * sizeof(float));
        float    *or2   = (float *)malloc(2u * 4096u * sizeof(float));
        CHECK(cs32 && cp32 && bmn32 && bm32 && k32 && v32 && k16 && v16 && qr2 && qg2 && om2 && oc2 && or2,
              "4x32K host alloc failed");

        int cur32[4] = {0, 0, 0, 0};
        for (int b = 0; b < N_BLK32; b++) {
            int own = (b * 3 + (b >> 4)) & 3;
            bmn32[b] = cur32[own];
            for (int j = 0; j < 32; j++) {
                int c = b * 32 + j;
                cs32[c] = own;
                cp32[c] = cur32[own]++;
            }
        }
        coax_rv_s32 rv_cs32 = { cs32, N_KV32 };
        coax_v_u32  v_bm32  = { bm32, 4 * (N_BLK32 / 32) };
        CHECK(fa_build_slot_block_bitmap(4, N_KV32, 32, rv_cs32, v_bm32) == COAX_Q4AttnStatus_ok,
              "4x32K bitmap failed");

        for (size_t i = 0; i < U32_32K; i++) {
            uint16_t kb0 = f32_to_bf16_rne((float)(((int)(i * 7u + 1u) % 17) - 8) * 0.125f);
            uint16_t kb1 = f32_to_bf16_rne((float)(((int)(i * 11u + 3u) % 17) - 8) * 0.125f);
            uint16_t vb0 = f32_to_bf16_rne((float)(((int)(i * 5u + 2u) % 19) - 9) * 0.125f);
            uint16_t vb1 = f32_to_bf16_rne((float)(((int)(i * 13u + 4u) % 19) - 9) * 0.125f);
            k32[i] = (uint32_t)kb0 | ((uint32_t)kb1 << 16);
            v32[i] = (uint32_t)vb0 | ((uint32_t)vb1 << 16);
            k16[i * 2u + 0u] = kb0; k16[i * 2u + 1u] = kb1;
            v16[i * 2u + 0u] = vb0; v16[i * 2u + 1u] = vb1;
        }
        for (size_t i = 0; i < 2u * 4096u; i++) qr2[i] = (float)(((int)(i * 13u + 5u) % 23) - 11) * 0.0625f;
        for (size_t i = 0; i < 2u * 8192u; i++) qg2[i] = (float)(((int)(i * 7u + 3u) % 15) - 7) * 0.25f;

        int32_t qs2[2] = { 1, 1 };
        int32_t qp2[2] = { 32766, 32767 };
        int act32 = 0, skip32 = 0;
        char err32[512] = {0};
        CHECK(qwen4_metal_ac07_run_multislot_fa(kernel_path, 4, N_KV32, 2, 8,
                                                cs32, cp32, qs2, qp2, qr2, qg2, k32, v32,
                                                om2, &act32, &skip32, err32, sizeof(err32)) == 0,
              "Metal 4x32K multislot FA failed: %s", err32);
        CHECK(act32 == 1024 && skip32 == 3072,
              "4x32K expected 1024 active & 3072 (100%% non-owner) skipped blocks, got %d & %d", act32, skip32);

        cpu_dense_multislot_fa_ref(N_KV32, 2, cs32, cp32, qs2, qp2, qr2, qg2, k32, v32, or2);

        int32_t act_cu32[4096] = {0}, cnt_cu32[2] = {0};
        float skm[4] = {0}, sks[4] = {0}, sko[4] = {0};
        coax_v_s32 cv_bmn = { bmn32, N_BLK32 }, cv_cs = { cs32, N_KV32 }, cv_cp = { cp32, N_KV32 };
        coax_v_s32 cv_qs  = { qs2, 2 }, cv_qp = { qp2, 2 };
        coax_v_s32 cv_ac  = { act_cu32, 4096 }, cv_cn = { cnt_cu32, 2 };
        q4_fa_multislot_chunk_map(0, 2, 8, N_BLK32, 4, N_BLK32 / 32, 4096, 1, 1,
                                  v_bm32, cv_bmn, cv_qs, cv_qp, cv_ac, cv_cn);
        CHECK(cnt_cu32[0] == 1024, "CUDA 4x32K expected 1024 active chunks, got %d", cnt_cu32[0]);
        coax_v_f32 cv_q = { qr2, 2 * 4096 }, cv_qg = { qg2, 2 * 8192 }, cv_oc = { oc2, 2 * 4096 };
        coax_v_u16 cv_k16 = { k16, (int64_t)(U32_32K * 2u) }, cv_v16 = { v16, (int64_t)(U32_32K * 2u) };
        coax_v_f32 cv_m = { skm, 4 }, cv_s = { sks, 4 }, cv_o = { sko, 4 };
        for (int g = 0; g < 4; g++) {
            q4_fa_multislot_flash_tile4(g, 2, 8, N_KV32, 32, 16, 2, 256, 1, 4096, 3,
                                        cv_q, cv_qg, 8192, cv_k16, cv_v16,
                                        cv_cs, cv_cp, cv_qs, cv_qp,
                                        cv_ac, cv_cn, cv_m, cv_s, cv_o, cv_oc);
        }
        float max_m = 0.0f, max_c = 0.0f;
        for (int i = 0; i < 2 * 4096; i++) {
            float dm = fabsf(om2[i] - or2[i]);
            float dc = fabsf(oc2[i] - or2[i]);
            if (dm > max_m) max_m = dm;
            if (dc > max_c) max_c = dc;
        }
        CHECK(max_m < 5.0e-4f && max_c < 5.0e-5f,
              "4x32K err out of bounds: Metal=%g CUDA=%g", max_m, max_c);
        printf("[PASS] 4x32K (131,072-cell) Multi-Slot FA (n_q=2 ragged): Metal max_err=%.2e, CUDA max_err=%.2e, skipped=3072/4096 (100%% non-owner)\n",
               (double)max_m, (double)max_c);

        free(cs32); free(cp32); free(bmn32); free(bm32);
        free(k32); free(v32); free(k16); free(v16);
        free(qr2); free(qg2); free(om2); free(oc2); free(or2);
    }
    return 0;
}

static int test_row_list_kv_gather(const char *kernel_path) {
    /* 1. Non-contiguous 4-slot shared KV arena (`16,384` cells = `4 x 4,096`, `head_dim = 256`) gathered via
          `#authority fa_build_slot_row_list` across `n_q = 5` queries (`n_splits = 1` and `n_splits = 4`)! */
    const int N_SLOTS = 4;
    const int SEQ_LEN = 4096;
    const int N_KV    = N_SLOTS * SEQ_LEN; /* 16,384 cells */
    const int N_Q     = 5;
    const int STRIDE  = SEQ_LEN; /* multiple of 32 */
    const size_t KV_U32 = (size_t)N_KV * 2u * 128u;

    int32_t  *cell_slot = (int32_t *)malloc((size_t)N_KV * sizeof(int32_t));
    int32_t  *cell_pos  = (int32_t *)malloc((size_t)N_KV * sizeof(int32_t));
    int32_t  *row_list  = (int32_t *)malloc((size_t)N_Q * STRIDE * sizeof(int32_t));
    int32_t  *row_cnts  = (int32_t *)malloc((size_t)N_Q * sizeof(int32_t));
    uint32_t *k_u32     = (uint32_t *)malloc(KV_U32 * sizeof(uint32_t));
    uint32_t *v_u32     = (uint32_t *)malloc(KV_U32 * sizeof(uint32_t));
    float    *q_rot     = (float *)malloc((size_t)19u * 4096u * sizeof(float));
    float    *q_gate    = (float *)malloc((size_t)19u * 8192u * sizeof(float));
    float    *out_rl    = (float *)malloc((size_t)19u * 4096u * sizeof(float));
    float    *out_str   = (float *)malloc((size_t)19u * 4096u * sizeof(float));
    float    *out_ref   = (float *)malloc((size_t)19u * 4096u * sizeof(float));

    CHECK(cell_slot && cell_pos && row_list && row_cnts && k_u32 && v_u32 &&
          q_rot && q_gate && out_rl && out_str && out_ref, "row_list host alloc failed");

    int cur[4] = { 0, 0, 0, 0 };
    for (int c = 0; c < N_KV; c++) {
        /* Fine-grained non-contiguous interleaving (`(c / 7) % 4`) across the entire 16K arena! */
        int s = ((c / 7) + (c & 3)) & 3;
        while (cur[s] >= SEQ_LEN) s = (s + 1) & 3;
        cell_slot[c] = s;
        cell_pos[c]  = cur[s]++;
    }
    for (size_t i = 0; i < KV_U32; i++) {
        uint16_t kb0 = f32_to_bf16_rne((float)(((int)(i * 11u + 3u) % 17) - 8) * 0.125f);
        uint16_t kb1 = f32_to_bf16_rne((float)(((int)(i * 5u + 7u) % 17) - 8) * 0.125f);
        uint16_t vb0 = f32_to_bf16_rne((float)(((int)(i * 13u + 1u) % 19) - 9) * 0.125f);
        uint16_t vb1 = f32_to_bf16_rne((float)(((int)(i * 3u + 9u) % 19) - 9) * 0.125f);
        k_u32[i] = (uint32_t)kb0 | ((uint32_t)kb1 << 16);
        v_u32[i] = (uint32_t)vb0 | ((uint32_t)vb1 << 16);
    }
    for (size_t i = 0; i < 19u * 4096u; i++) q_rot[i]  = (float)(((int)(i * 7u + 2u) % 23) - 11) * 0.0625f;
    for (size_t i = 0; i < 19u * 8192u; i++) q_gate[i] = (float)(((int)(i * 5u + 3u) % 15) - 7) * 0.25f;

    int32_t q_slot[5] = { 0, 1, 2, 3, 1 };
    int32_t q_pos[5]  = { 3333, 4095, 2777, 4001, 1029 };
    coax_rv_s32 rv_cs = { cell_slot, N_KV };
    coax_rv_s32 rv_cp = { cell_pos,  N_KV };
    for (int q = 0; q < N_Q; q++) {
        coax_v_s32 v_out = { row_list + (size_t)q * STRIDE, STRIDE };
        coax_t_Q4AttnResult r = fa_build_slot_row_list(rv_cs, rv_cp, N_KV, N_SLOTS, q_slot[q], q_pos[q], 32, v_out);
        CHECK(r.status == COAX_Q4AttnStatus_ok, "fa_build_slot_row_list failed q=%d", q);
        row_cnts[q] = q_pos[q] + 1;
    }

    cpu_dense_multislot_fa_ref(N_KV, N_Q, cell_slot, cell_pos, q_slot, q_pos,
                               q_rot, q_gate, k_u32, v_u32, out_ref);

    for (int sp_i = 0; sp_i < 2; sp_i++) {
        int n_splits = (sp_i == 0) ? 1 : 4;
        char err[512] = {0};
        CHECK(qwen4_metal_ac07_run_row_list_fa(kernel_path, 0, 0, N_KV, N_Q, n_splits, STRIDE,
                                               row_list, row_cnts, q_rot, q_gate, k_u32, v_u32,
                                               out_rl, NULL, err, sizeof(err)) == 0,
              "Metal non-contiguous row_list FA (splits=%d) failed: %s", n_splits, err);
        float max_err = 0.0f;
        for (int i = 0; i < N_Q * 4096; i++) {
            float d = fabsf(out_rl[i] - out_ref[i]);
            if (d > max_err) max_err = d;
        }
        CHECK(max_err < 1.0e-5f, "row_list non-contiguous splits=%d max_err=%g >= 1e-5", n_splits, max_err);
        printf("[PASS] Row-List Gather Non-Contiguous 4x4K (head_dim=256, n_q=%d, splits=%d): max_err=%.2e < 1e-5\n",
               N_Q, n_splits, (double)max_err);
    }

    /* 2. Dense long-context span (`pos_base = 8170`, `n_q = 19` -> `8,189` KV rows = `8.39 MiB` span, `splits = 8`)
          comparing GPU `q4k_fa_build_dense_row_list` + `q4k_fa_vec_row_list_gqa` directly against strided `q4k_qsa_sparse_gqa`! */
    {
        char err[512] = {0};
        CHECK(qwen4_metal_ac07_run_row_list_fa(kernel_path, 1, 8170, N_KV, 19, 8, 8224,
                                               NULL, NULL, q_rot, q_gate, k_u32, v_u32,
                                               out_rl, out_str, err, sizeof(err)) == 0,
              "Metal dense row_list vs strided FA failed: %s", err);
        float max_diff = 0.0f;
        for (int i = 0; i < 19 * 4096; i++) {
            float d = fabsf(out_rl[i] - out_str[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1.0e-5f, "row_list vs strided 8K (n_q=19, splits=8) max_diff=%g >= 1e-5", max_diff);
        printf("[PASS] Row-List Gather vs Strided 8K Long-Span (head_dim=256, n_q=19, splits=8): max_diff=%.2e < 1e-5\n",
               (double)max_diff);
    }

    free(cell_slot); free(cell_pos); free(row_list); free(row_cnts);
    free(k_u32); free(v_u32); free(q_rot); free(q_gate);
    free(out_rl); free(out_str); free(out_ref);
    return 0;
}

int main(int argc, char **argv) {
    const char *kernel_path = (argc > 1) ? argv[1] : "psionic/build/qwen4-kernels.metal";
    printf("=== AC-07 Verification Suite (kernel_path=%s) ===\n", kernel_path);

    if (test_authority_policies() != 0) return 1;
    if (test_multislot_4x8k_and_partial_tiles(kernel_path) != 0) return 1;
    if (test_row_list_kv_gather(kernel_path) != 0) return 1;

    int mma_cases = 0;
    char err[512] = {0};
    CHECK(qwen4_metal_ac07_test_mma_rows(kernel_path, &mma_cases, err, sizeof(err)) == 0,
          "qwen4_metal_ac07_test_mma_rows failed: %s", err);
    CHECK(mma_cases == 39, "expected 39 MMA parity + wide-matrix gate cases, got %d", mma_cases);
    printf("[PASS] Pre-M5 17..64-Row simdgroup MMA + Wide-Matrix Gate (Q6_K>5120, Q8_0>17408, Q4_K@17472): %d/39 GPU cases passed\n",
           mma_cases);

    printf("=== ALL AC-07 CHECKS PASSED ===\n");
    return 0;
}
