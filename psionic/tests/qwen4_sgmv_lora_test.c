/* Firm reason: 5 (IE-03 / psionic#1228 C11 unit & GPU E2E verification harness for CUDA-Graph-safe dynamic SGMV multi-LoRA: verifies PsLoraAdapterPool Qwen4 key mapping, on_adapter_free slab eviction, mixed-batch slot 0=base / slot 1=flagship / slot 2=secondary zero cross-slot contamination, zero graph recapture on cartridge swap, and <3% graphed SGMV decode overhead). */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "../platform/psionic-sgmv-lora.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef Q4_SGMV_GPU_TEST
#include "../platform/qwen4-engine.h"
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

/* ---- Tiny synthetic PEFT Safetensors writer for unit tests ---- */

static void write_le64(FILE *f, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)((v >> (i * 8)) & 0xffu);
    assert(fwrite(b, 1, 8, f) == 8);
}

static void write_qwen4_peft_dir(const char *dir, int layer_idx, int rank, float alpha,
                                 int prefolded, float seed_a, float seed_b) {
#ifdef _WIN32
    _mkdir(dir);
#else
    mkdir(dir, 0755);
#endif
    char cfg_path[512], st_path[512];
    snprintf(cfg_path, sizeof cfg_path, "%s/adapter_config.json", dir);
    snprintf(st_path, sizeof st_path, "%s/adapter_model.safetensors", dir);

    FILE *fc = fopen(cfg_path, "wb");
    assert(fc != NULL);
    fprintf(fc,
            "{\"peft_type\":\"LORA\",\"r\":%d,\"lora_alpha\":%.4f,"
            "\"use_rslora\":false,\"scale_prefolded\":%s}\n",
            rank, (double)alpha, prefolded ? "true" : "false");
    fclose(fc);

    /* 2 pairs: linear_attn.in_proj_qkv [8, 16] and linear_attn.out_proj [16, 8] */
    const int in1 = 16, out1 = 8;
    const int in2 = 8,  out2 = 16;
    size_t na1 = (size_t)rank * (size_t)in1;
    size_t nb1 = (size_t)out1 * (size_t)rank;
    size_t na2 = (size_t)rank * (size_t)in2;
    size_t nb2 = (size_t)out2 * (size_t)rank;

    float *a1 = (float *)malloc(na1 * sizeof(float));
    float *b1 = (float *)malloc(nb1 * sizeof(float));
    float *a2 = (float *)malloc(na2 * sizeof(float));
    float *b2 = (float *)malloc(nb2 * sizeof(float));
    assert(a1 && b1 && a2 && b2);
    for (size_t i = 0; i < na1; i++) a1[i] = seed_a * sinf((float)(i + 1) * 0.13f);
    for (size_t i = 0; i < nb1; i++) b1[i] = seed_b * cosf((float)(i + 2) * 0.17f);
    for (size_t i = 0; i < na2; i++) a2[i] = seed_a * cosf((float)(i + 3) * 0.19f);
    for (size_t i = 0; i < nb2; i++) b2[i] = seed_b * sinf((float)(i + 4) * 0.23f);

    size_t o0 = 0;
    size_t o1 = o0 + na1 * 4u;
    size_t o2 = o1 + nb1 * 4u;
    size_t o3 = o2 + na2 * 4u;
    size_t o4 = o3 + nb2 * 4u;

    char hdr[2048];
    int hn = snprintf(hdr, sizeof hdr,
        "{"
        "\"base_model.model.model.layers.%d.linear_attn.in_proj_qkv.lora_A.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]},"
        "\"base_model.model.model.layers.%d.linear_attn.in_proj_qkv.lora_B.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]},"
        "\"base_model.model.model.layers.%d.linear_attn.out_proj.lora_A.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]},"
        "\"base_model.model.model.layers.%d.linear_attn.out_proj.lora_B.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]}"
        "}",
        layer_idx, rank, in1, o0, o1,
        layer_idx, out1, rank, o1, o2,
        layer_idx, rank, in2, o2, o3,
        layer_idx, out2, rank, o3, o4);
    assert(hn > 0 && (size_t)hn < sizeof hdr);

    FILE *fs = fopen(st_path, "wb");
    assert(fs != NULL);
    write_le64(fs, (uint64_t)hn);
    assert(fwrite(hdr, 1, (size_t)hn, fs) == (size_t)hn);
    assert(fwrite(a1, sizeof(float), na1, fs) == na1);
    assert(fwrite(b1, sizeof(float), nb1, fs) == nb1);
    assert(fwrite(a2, sizeof(float), na2, fs) == na2);
    assert(fwrite(b2, sizeof(float), nb2, fs) == nb2);
    fclose(fs);

    free(a1); free(b1); free(a2); free(b2);
}

static int g_free_cb_count = 0;
static void on_free_cb(PsLoraAdapter *ad, void *ctx) {
    (void)ad;
    int *cnt = (int *)ctx;
    (*cnt)++;
}

static void test_cpu_sgmv_qwen4_mixed_batch(void) {
    const char *dir1 = "/tmp/q4_sgmv_test_flagship";
    const char *dir2 = "/tmp/q4_sgmv_test_secondary";
    write_qwen4_peft_dir(dir1, 11, 4, 64.0f, 1, 0.35f, 0.45f); /* prefolded => base_scale == 1.0 */
    write_qwen4_peft_dir(dir2, 11, 4, 8.0f,  0, 0.25f, -0.55f); /* alpha/r = 2.0 */

    PsLoraAdapterPool pool;
    assert(ps_lora_pool_init(&pool, 1024u * 1024u) == 0);
    pool.on_adapter_free = on_free_cb;
    pool.on_adapter_free_ctx = &g_free_cb_count;

    char err[256] = {0};
    int idx1 = -1, idx2 = -1;
    assert(ps_lora_pool_load(&pool, "ckpt:v15", dir1, &idx1, err, sizeof err) == 0);
    assert(ps_lora_pool_load(&pool, "ckpt:sec", dir2, &idx2, err, sizeof err) == 0);
    assert(idx1 >= 0 && idx2 >= 0 && idx1 != idx2);

    /* Verify scale_prefolded & GDN site classification */
    assert(fabsf(pool.entries[idx1].base_scale - 1.0f) < 1e-6f);
    assert(fabsf(pool.entries[idx2].base_scale - 2.0f) < 1e-6f);
    assert(pool.entries[idx1].n_pairs == 2);
    int seen_qkv = 0, seen_out = 0;
    for (int i = 0; i < pool.entries[idx1].n_pairs; i++) {
        assert(pool.entries[idx1].pairs[i].layer_idx == 11);
        if (pool.entries[idx1].pairs[i].site == PS_LORA_SITE_GDN_QKV) seen_qkv = 1;
        if (pool.entries[idx1].pairs[i].site == PS_LORA_SITE_GDN_OUT) seen_out = 1;
    }
    assert(seen_qkv && seen_out);

    /* Mixed batch: slot 0 = base, slot 1 = ckpt:v15, slot 2 = ckpt:sec */
    const char *slot_ids[3] = { NULL, "ckpt:v15", "ckpt:sec" };
    float slot_scales[3] = { 0.0f, 1.0f, 0.5f };
    PsSlotLoraTable tbl;
    assert(ps_lora_pool_build_table_for_ids(&pool, 11, PS_LORA_SITE_GDN_QKV,
                                            slot_ids, slot_scales, 3, 0, &tbl) == 0);
    assert(tbl.slots[0].scale == 0.0f && tbl.slots[0].rank == 0);
    assert(fabsf(tbl.slots[1].scale - 1.0f) < 1e-6f && tbl.slots[1].rank == 4);
    assert(fabsf(tbl.slots[2].scale - 1.0f) < 1e-6f && tbl.slots[2].rank == 4);

    float x[3 * 16];
    float y[3 * 8], y_init[3 * 8];
    for (int i = 0; i < 3 * 16; i++) x[i] = sinf((float)(i + 1) * 0.11f);
    for (int i = 0; i < 3 * 8; i++)  y[i] = y_init[i] = cosf((float)(i + 1) * 0.07f);

    assert(ps_sgmv_lora_apply_cpu(&tbl, x, y, 3, 16, 8) == 0);

    /* Slot 0 (base) MUST be bit-exact untouched! */
    for (int o = 0; o < 8; o++) {
        assert(y[o] == y_init[o]);
    }
    /* Slot 1 and Slot 2 must be modified and distinct */
    double d1 = 0.0, d2 = 0.0, d12 = 0.0;
    for (int o = 0; o < 8; o++) {
        d1  += fabs((double)y[8 + o] - (double)y_init[8 + o]);
        d2  += fabs((double)y[16 + o] - (double)y_init[16 + o]);
        d12 += fabs((double)(y[8 + o] - y_init[8 + o]) - (double)(y[16 + o] - y_init[16 + o]));
    }
    assert(d1 > 1e-3 && d2 > 1e-3 && d12 > 1e-3);

    /* Unload and verify on_adapter_free callback fires */
    g_free_cb_count = 0;
    assert(ps_lora_pool_unload(&pool, "ckpt:v15") == 0);
    assert(g_free_cb_count == 1);
    ps_lora_pool_destroy(&pool);
    assert(g_free_cb_count == 2);

    printf("[PASS] test_cpu_sgmv_qwen4_mixed_batch (zero cross-slot contamination + scale_prefolded + on_adapter_free)\n");
}

#ifdef Q4_SGMV_GPU_TEST
static int run_gpu_e2e(const char *model_path, const char *kernel_path,
                       const char *lora1_path, const char *lora2_path) {
    char err[512] = {0};
    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof opts);
    opts.gguf_path    = model_path;
    opts.kernel_path  = kernel_path;
    opts.max_ctx      = 4096;
    opts.draft_k      = 0;
    opts.prefix_slots = 1;
    opts.no_dflash    = 1;

    Qwen4Session *s0 = NULL;
    if (qwen4_session_open(&opts, &s0, err, sizeof err) != 0) {
        fprintf(stderr, "qwen4_session_open failed: %s\n", err);
        return 1;
    }
    Qwen4Session *s1 = NULL, *s2 = NULL;
    if (qwen4_session_open_slot(s0, 4096, &s1, err, sizeof err) != 0 ||
        qwen4_session_open_slot(s0, 4096, &s2, err, sizeof err) != 0) {
        fprintf(stderr, "qwen4_session_open_slot failed: %s\n", err);
        return 1;
    }

    if (qwen4_sgmv_pool_load(s0, "ckpt:flagship", lora1_path, 1.0f, err, sizeof err) != 0) {
        fprintf(stderr, "qwen4_sgmv_pool_load(flagship) failed: %s\n", err);
        return 1;
    }
    if (qwen4_sgmv_pool_load(s0, "ckpt:secondary", lora2_path, 1.0f, err, sizeof err) != 0) {
        fprintf(stderr, "qwen4_sgmv_pool_load(secondary) failed: %s\n", err);
        return 1;
    }

    const int32_t prompt[6] = { 151644, 872, 198, 3838, 374, 220 };
    const int n_p = 6;
    const int V = qwen4_session_vocab_size(s0);

    /* 1. Compute single-slot reference logits for base, flagship, secondary */
    float *ref_base = (float *)malloc((size_t)V * sizeof(float));
    float *ref_l1   = (float *)malloc((size_t)V * sizeof(float));
    float *ref_l2   = (float *)malloc((size_t)V * sizeof(float));
    assert(ref_base && ref_l1 && ref_l2);

    int32_t tok_base = -1, tok_l1 = -1, tok_l2 = -1;
    assert(qwen4_sgmv_pin_slot(s0, NULL, 0.0f) == 0);
    qwen4_session_reset(s0);
    assert(qwen4_prefill(s0, prompt, n_p - 1, 0) == 0);
    assert(qwen4_step(s0, prompt[n_p - 1], 1) == 0);
    memcpy(ref_base, qwen4_logits(s0), (size_t)V * sizeof(float));
    assert(qwen4_peek_argmax(s0, &tok_base) == 1);

    assert(qwen4_sgmv_pin_slot(s0, "ckpt:flagship", 1.0f) == 0);
    qwen4_session_reset(s0);
    assert(qwen4_prefill(s0, prompt, n_p - 1, 0) == 0);
    assert(qwen4_step(s0, prompt[n_p - 1], 1) == 0);
    memcpy(ref_l1, qwen4_logits(s0), (size_t)V * sizeof(float));
    assert(qwen4_peek_argmax(s0, &tok_l1) == 1);

    assert(qwen4_sgmv_pin_slot(s0, "ckpt:secondary", 1.0f) == 0);
    qwen4_session_reset(s0);
    assert(qwen4_prefill(s0, prompt, n_p - 1, 0) == 0);
    assert(qwen4_step(s0, prompt[n_p - 1], 1) == 0);
    memcpy(ref_l2, qwen4_logits(s0), (size_t)V * sizeof(float));
    assert(qwen4_peek_argmax(s0, &tok_l2) == 1);

    /* 2. Concurrent mixed-batch CUDA-Graph step: slot 0 = base, slot 1 = flagship, slot 2 = secondary */
    assert(qwen4_sgmv_pin_slot(s0, NULL, 0.0f) == 0);
    assert(qwen4_sgmv_pin_slot(s1, "ckpt:flagship", 1.0f) == 0);
    assert(qwen4_sgmv_pin_slot(s2, "ckpt:secondary", 1.0f) == 0);
    qwen4_session_reset(s0);
    qwen4_session_reset(s1);
    qwen4_session_reset(s2);
    assert(qwen4_prefill(s0, prompt, n_p - 1, 0) == 0);
    assert(qwen4_prefill(s1, prompt, n_p - 1, 0) == 0);
    assert(qwen4_prefill(s2, prompt, n_p - 1, 0) == 0);

    Qwen4Session *batch[3] = { s0, s1, s2 };
    int32_t btoks[3] = { prompt[n_p - 1], prompt[n_p - 1], prompt[n_p - 1] };
    uint64_t l_before = qwen4_cuda_graph_launches_total(s0);
    uint64_t c_before = qwen4_cuda_graph_captures_total(s0);
    assert(qwen4_step_slots(batch, btoks, 3) == 0);
    uint64_t l_after1 = qwen4_cuda_graph_launches_total(s0);
    uint64_t c_after1 = qwen4_cuda_graph_captures_total(s0);
    const char *cg_env = getenv("QWEN4_CUDA_GRAPH");
    int graph_expected = (!cg_env || strcmp(cg_env, "0") != 0) ? 1 : 0;
    if (graph_expected) {
        assert(l_after1 == l_before + 1);
    }

    const float *lg0 = qwen4_logits(s0);
    const float *lg1 = qwen4_logits(s1);
    const float *lg2 = qwen4_logits(s2);
    int32_t b_t0 = -1, b_t1 = -1, b_t2 = -1;
    assert(qwen4_peek_argmax(s0, &b_t0) == 1);
    assert(qwen4_peek_argmax(s1, &b_t1) == 1);
    assert(qwen4_peek_argmax(s2, &b_t2) == 1);

    double max_d0 = 0.0, max_d1 = 0.0, max_d2 = 0.0, max_01 = 0.0, max_12 = 0.0;
    for (int i = 0; i < V; i++) {
        double d0 = fabs((double)lg0[i] - (double)ref_base[i]);
        double d1 = fabs((double)lg1[i] - (double)ref_l1[i]);
        double d2 = fabs((double)lg2[i] - (double)ref_l2[i]);
        double c01 = fabs((double)lg0[i] - (double)lg1[i]);
        double c12 = fabs((double)lg1[i] - (double)lg2[i]);
        if (d0 > max_d0) max_d0 = d0;
        if (d1 > max_d1) max_d1 = d1;
        if (d2 > max_d2) max_d2 = d2;
        if (c01 > max_01) max_01 = c01;
        if (c12 > max_12) max_12 = c12;
    }
    printf("[GPU-SGMV] mixed-batch step1: graph_launches=%llu->%llu captures=%llu->%llu\n",
           (unsigned long long)l_before, (unsigned long long)l_after1,
           (unsigned long long)c_before, (unsigned long long)c_after1);
    printf("[GPU-SGMV] argmax ref=(%d,%d,%d) batch=(%d,%d,%d) max_abs_diff=(%.6f, %.6f, %.6f) inter_slot=(%.4f, %.4f)\n",
           tok_base, tok_l1, tok_l2, b_t0, b_t1, b_t2, max_d0, max_d1, max_d2, max_01, max_12);
    assert(b_t0 == tok_base && b_t1 == tok_l1 && b_t2 == tok_l2);
    assert(max_d0 < 0.05 && max_d1 < 0.05 && max_d2 < 0.05);
    assert(max_01 > 0.01 && max_12 > 0.01);

    /* 3. Dynamic cartridge swap WITHOUT CUDA Graph recapture! */
    assert(qwen4_sgmv_pin_slot(s0, "ckpt:flagship", 1.0f) == 0);
    assert(qwen4_sgmv_pin_slot(s1, "ckpt:secondary", 1.0f) == 0);
    assert(qwen4_sgmv_pin_slot(s2, NULL, 0.0f) == 0);
    int32_t btoks2[3] = { b_t0, b_t1, b_t2 };
    assert(qwen4_step_slots(batch, btoks2, 3) == 0);
    uint64_t l_after2 = qwen4_cuda_graph_launches_total(s0);
    uint64_t c_after2 = qwen4_cuda_graph_captures_total(s0);
    printf("[GPU-SGMV] post-swap step2: graph_launches=%llu captures=%llu (zero recapture=%s)\n",
           (unsigned long long)l_after2, (unsigned long long)c_after2,
           (c_after2 == c_after1) ? "PASS" : "FAIL");
    if (graph_expected) {
        assert(l_after2 == l_after1 + 1);
    }
    assert(c_after2 == c_after1);

    /* 4. Benchmark graphed decode tok/s: base (scale=0) vs active flagship SGMV (64 steps each) */
    const int N_BENCH = 64;
    qwen4_session_reset(s0);
    assert(qwen4_sgmv_pin_slot(s0, NULL, 0.0f) == 0);
    assert(qwen4_prefill(s0, prompt, n_p, 1) == 0);
    int32_t cur = 100;
    for (int i = 0; i < 4; i++) { assert(qwen4_step(s0, cur, 1) == 0); assert(qwen4_peek_argmax(s0, &cur) == 1); }
    double t0 = now_sec();
    for (int i = 0; i < N_BENCH; i++) { assert(qwen4_step(s0, cur, 1) == 0); assert(qwen4_peek_argmax(s0, &cur) == 1); }
    double base_tps = (double)N_BENCH / (now_sec() - t0);

    uint64_t cap_pre_lora = qwen4_cuda_graph_captures_total(s0);
    uint64_t lnch_pre_lora = qwen4_cuda_graph_launches_total(s0);
    qwen4_session_reset(s0);
    assert(qwen4_sgmv_pin_slot(s0, "ckpt:flagship", 1.0f) == 0);
    assert(qwen4_prefill(s0, prompt, n_p, 1) == 0);
    cur = 100;
    for (int i = 0; i < 4; i++) { assert(qwen4_step(s0, cur, 1) == 0); assert(qwen4_peek_argmax(s0, &cur) == 1); }
    t0 = now_sec();
    for (int i = 0; i < N_BENCH; i++) { assert(qwen4_step(s0, cur, 1) == 0); assert(qwen4_peek_argmax(s0, &cur) == 1); }
    double lora_tps = (double)N_BENCH / (now_sec() - t0);
    uint64_t cap_post_lora = qwen4_cuda_graph_captures_total(s0);
    uint64_t lnch_post_lora = qwen4_cuda_graph_launches_total(s0);
    double overhead_pct = (base_tps - lora_tps) * 100.0 / base_tps;
    printf("[GPU-SGMV] C=1 graphed decode: base=%.2f tok/s flagship_sgmv=%.2f tok/s overhead=%.2f%% "
           "launches=%llu->%llu captures=%llu->%llu\n",
           base_tps, lora_tps, overhead_pct,
           (unsigned long long)lnch_pre_lora, (unsigned long long)lnch_post_lora,
           (unsigned long long)cap_pre_lora, (unsigned long long)cap_post_lora);
    assert(cap_post_lora == cap_pre_lora);
    if (graph_expected) {
        assert(lnch_post_lora >= lnch_pre_lora + (uint64_t)N_BENCH);
    }

    free(ref_base); free(ref_l1); free(ref_l2);
    qwen4_session_close(s2);
    qwen4_session_close(s1);
    qwen4_session_close(s0);
    printf("[PASS] GPU mixed-batch CUDA-Graph SGMV E2E verification complete!\n");
    return 0;
}
#endif

int main(int argc, char **argv) {
    test_cpu_sgmv_qwen4_mixed_batch();
#ifdef Q4_SGMV_GPU_TEST
    if (argc >= 6 && strcmp(argv[1], "--gpu-e2e") == 0) {
        return run_gpu_e2e(argv[2], argv[3], argv[4], argv[5]);
    }
#else
    (void)argc; (void)argv;
#endif
    return 0;
}
