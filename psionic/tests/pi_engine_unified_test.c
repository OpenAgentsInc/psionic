/* Firm reason: 5 (unit & parity test suite for shared Psionic Multi-LoRA SGMV pool, Blackwell CUDA common helpers, Inkling NVFP4/MXFP8 Safetensors loader, expanded GGUF LoRA binding, shared image I/O, and inkling2_vision ViT). */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "../platform/psionic-cuda-common.h"
#include "../platform/psionic-sgmv-lora.h"
#include "../platform/inkling-safetensors.h"
#include "../platform/psionic-image-io.h"
#include "../platform/inkling-vision.h"
#include "../platform/inkling-gguf.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- Binary & temp directory helpers ---- */

static void wr_le32(FILE *f, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xffu), (uint8_t)((v >> 8) & 0xffu),
        (uint8_t)((v >> 16) & 0xffu), (uint8_t)((v >> 24) & 0xffu)
    };
    assert(fwrite(b, 1, 4, f) == 4);
}

static void wr_le64(FILE *f, uint64_t v) {
    wr_le32(f, (uint32_t)(v & 0xffffffffu));
    wr_le32(f, (uint32_t)(v >> 32));
}

static void wr_gguf_str(FILE *f, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    wr_le64(f, n);
    if (n > 0) assert(fwrite(s, 1, (size_t)n, f) == (size_t)n);
}

static uint32_t f32_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    return u;
}

static int write_safetensors_2f32(const char *path,
                                  const char *name0, const int64_t s0[2], const float *d0, size_t n0,
                                  const char *name1, const int64_t s1[2], const float *d1, size_t n1) {
    size_t b0 = n0 * sizeof(float);
    size_t b1 = n1 * sizeof(float);
    char hdr[1024];
    int hlen = snprintf(hdr, sizeof hdr,
        "{\"%s\":{\"dtype\":\"F32\",\"shape\":[%lld,%lld],\"data_offsets\":[0,%zu]},"
        "\"%s\":{\"dtype\":\"F32\",\"shape\":[%lld,%lld],\"data_offsets\":[%zu,%zu]}}",
        name0, (long long)s0[0], (long long)s0[1], b0,
        name1, (long long)s1[0], (long long)s1[1], b0, b0 + b1);
    if (hlen <= 0 || (size_t)hlen >= sizeof hdr) return 1;

    FILE *f = fopen(path, "wb");
    if (!f) return 1;
    wr_le64(f, (uint64_t)hlen);
    assert(fwrite(hdr, 1, (size_t)hlen, f) == (size_t)hlen);
    assert(fwrite(d0, sizeof(float), n0, f) == n0);
    assert(fwrite(d1, sizeof(float), n1, f) == n1);
    fclose(f);
    return 0;
}

static void write_text_file(const char *path, const char *txt) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    size_t n = strlen(txt);
    assert(fwrite(txt, 1, n, f) == n);
    fclose(f);
}

/* ---- Test 1: PsLoraAdapterPool + PEFT Safetensors + rsLoRA + LRU + SGMV CPU Reference ---- */

static void test_sgmv_lora_pool(const char *tmp_root) {
    enum { R = 4, IN_D = 16, OUT_D = 12 };
    float A_a[R * IN_D], B_a[OUT_D * R];
    float A_b[R * IN_D], B_b[OUT_D * R];
    float A_c[R * IN_D], B_c[OUT_D * R];

    for (int i = 0; i < R * IN_D; i++) {
        A_a[i] = (float)((i % 7) - 3) * 0.125f;
        A_b[i] = (float)(((i * 3) % 9) - 4) * 0.1f;
        A_c[i] = (float)((i % 5) - 2) * 0.2f;
    }
    for (int i = 0; i < OUT_D * R; i++) {
        B_a[i] = (float)(((i * 5) % 11) - 5) * 0.08f;
        B_b[i] = (float)(((i * 2) % 7) - 3) * 0.15f;
        B_c[i] = (float)((i % 3) - 1) * 0.25f;
    }

    char dir_a[512], dir_b[512], dir_c[512], p[600];
    snprintf(dir_a, sizeof dir_a, "%s/lora_a", tmp_root);
    snprintf(dir_b, sizeof dir_b, "%s/lora_b", tmp_root);
    snprintf(dir_c, sizeof dir_c, "%s/lora_c", tmp_root);
    mkdir(dir_a, 0755);
    mkdir(dir_b, 0755);
    mkdir(dir_c, 0755);

    int64_t sa[2] = { R, IN_D };
    int64_t sb[2] = { OUT_D, R };

    snprintf(p, sizeof p, "%s/adapter_model.safetensors", dir_a);
    assert(write_safetensors_2f32(p,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", sa, A_a, R * IN_D,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", sb, B_a, OUT_D * R) == 0);
    snprintf(p, sizeof p, "%s/adapter_config.json", dir_a);
    write_text_file(p, "{\"r\": 4, \"lora_alpha\": 8.0, \"use_rslora\": false}");

    snprintf(p, sizeof p, "%s/adapter_model.safetensors", dir_b);
    assert(write_safetensors_2f32(p,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight", sa, A_b, R * IN_D,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight", sb, B_b, OUT_D * R) == 0);
    snprintf(p, sizeof p, "%s/adapter_config.json", dir_b);
    write_text_file(p, "{\"r\": 4, \"lora_alpha\": 6.0, \"use_rslora\": true}");

    snprintf(p, sizeof p, "%s/adapter_model.safetensors", dir_c);
    assert(write_safetensors_2f32(p,
        "model.layers.0.self_attn.q_proj.lora_A.weight", sa, A_c, R * IN_D,
        "model.layers.0.self_attn.q_proj.lora_B.weight", sb, B_c, OUT_D * R) == 0);
    snprintf(p, sizeof p, "%s/adapter_config.json", dir_c);
    write_text_file(p, "{\"r\": 4, \"lora_alpha\": 4.0, \"use_rslora\": false}");

    /* Each adapter is (4*16 + 12*4)*4 = 448 bytes. Set budget = 960 bytes (fits 2 adapters, not 3). */
    size_t one_bytes = (size_t)(R * IN_D + OUT_D * R) * sizeof(float);
    assert(one_bytes == 448u);

    PsLoraAdapterPool pool;
    assert(ps_lora_pool_init(&pool, 960u) == 0);

    char err[256] = "";
    int idx_a = -1, idx_b = -1, idx_c = -1;
    assert(ps_lora_pool_load(&pool, "ckpt:alpha", dir_a, &idx_a, err, sizeof err) == 0);
    assert(ps_lora_pool_load(&pool, "ckpt:beta",  dir_b, &idx_b, err, sizeof err) == 0);
    assert(idx_a >= 0 && idx_b >= 0 && idx_a != idx_b);

    /* Verify standard LoRA scale (8/4 = 2.0) and rsLoRA scale (6/sqrt(4) = 3.0) */
    assert(fabsf(pool.entries[idx_a].base_scale - 2.0f) < 1e-6f);
    assert(pool.entries[idx_a].use_rslora == 0);
    assert(fabsf(pool.entries[idx_b].base_scale - 3.0f) < 1e-6f);
    assert(pool.entries[idx_b].use_rslora == 1);

    /* Mixed batch: slot 0 = base (unpinned), slot 1 = ckpt:alpha, slot 2 = ckpt:beta */
    assert(ps_lora_pool_pin_slot(&pool, 0, NULL, 0.0f) == 0);
    assert(ps_lora_pool_pin_slot(&pool, 1, "ckpt:alpha", 1.0f) == 0);
    assert(ps_lora_pool_pin_slot(&pool, 2, "ckpt:beta",  1.0f) == 0);

    PsSlotLoraTable tbl;
    assert(ps_lora_pool_build_slot_table(&pool, 0, PS_LORA_SITE_ATTN_Q, 3, 0, &tbl) == 0);
    assert(tbl.slots[0].scale == 0.0f && tbl.slots[0].rank == 0);
    assert(fabsf(tbl.slots[1].scale - 2.0f) < 1e-6f && tbl.slots[1].rank == R);
    assert(fabsf(tbl.slots[2].scale - 3.0f) < 1e-6f && tbl.slots[2].rank == R);

    float x[3 * IN_D], y[3 * OUT_D], y0[3 * OUT_D];
    for (int i = 0; i < 3 * IN_D; i++)  x[i] = (float)((i % 13) - 6) * 0.2f;
    for (int i = 0; i < 3 * OUT_D; i++) { y[i] = (float)(i + 1) * 0.05f; y0[i] = y[i]; }

    assert(ps_sgmv_lora_apply_cpu(&tbl, x, y, 3, IN_D, OUT_D) == 0);

    /* Slot 0: base model zero-op -> exact bit-for-bit preservation */
    for (int o = 0; o < OUT_D; o++) {
        assert(f32_bits(y[o]) == f32_bits(y0[o]));
    }
    /* Slot 1 & Slot 2: brute-force float64 reference comparison < 1e-5 */
    const float *As[2] = { A_a, A_b };
    const float *Bs[2] = { B_a, B_b };
    const double scales[2] = { 2.0, 3.0 };
    double max_err = 0.0;
    for (int s = 1; s <= 2; s++) {
        double h[R];
        for (int k = 0; k < R; k++) {
            double acc = 0.0;
            for (int i = 0; i < IN_D; i++) acc += (double)As[s - 1][k * IN_D + i] * (double)x[s * IN_D + i];
            h[k] = acc;
        }
        for (int o = 0; o < OUT_D; o++) {
            double acc = 0.0;
            for (int k = 0; k < R; k++) acc += (double)Bs[s - 1][o * R + k] * h[k];
            double ref = (double)y0[s * OUT_D + o] + scales[s - 1] * acc;
            double diff = fabs((double)y[s * OUT_D + o] - ref);
            if (diff > max_err) max_err = diff;
        }
    }
    assert(max_err < 1e-5);

    /* Verify pinned adapter cannot be unloaded or evicted; unpin slot 1 (alpha), keep slot 2 (beta) pinned */
    assert(ps_lora_pool_unload(&pool, "ckpt:beta") != 0);
    assert(ps_lora_pool_pin_slot(&pool, 1, NULL, 0.0f) == 0);

    /* Loading ckpt:gamma under 960-byte budget must LRU-evict unpinned ckpt:alpha and keep pinned ckpt:beta */
    assert(ps_lora_pool_load(&pool, "ckpt:gamma", dir_c, &idx_c, err, sizeof err) == 0);
    assert(pool.evictions == 1);
    assert(ps_lora_pool_find(&pool, "ckpt:alpha") == -1);
    assert(ps_lora_pool_find(&pool, "ckpt:beta") >= 0);
    assert(ps_lora_pool_find(&pool, "ckpt:gamma") >= 0);

    char warm[8][PS_LORA_ID_MAX];
    int n_warm = ps_lora_pool_list_warm(&pool, warm, 8);
    assert(n_warm == 2);

    assert(ps_lora_pool_pin_slot(&pool, 2, NULL, 0.0f) == 0);
    assert(ps_lora_pool_unload(&pool, "ckpt:beta") == 0);
    assert(ps_lora_pool_find(&pool, "ckpt:beta") == -1);

    ps_lora_pool_destroy(&pool);
    printf("PASS test_sgmv_lora_pool (max_err=%.3e, evictions=1)\n", max_err);
}

/* ---- Test 2: Expanded Inkling GGUF LoRA (all 11 targets) ---- */

static void test_expanded_gguf_lora(const char *tmp_root) {
    static const char *const names[22] = {
        "token_embd.weight.lora_a", "token_embd.weight.lora_b",
        "output.weight.lora_a", "output.weight.lora_b",
        "blk.0.attn_q.weight.lora_a", "blk.0.attn_q.weight.lora_b",
        "blk.0.attn_k.weight.lora_a", "blk.0.attn_k.weight.lora_b",
        "blk.0.attn_v.weight.lora_a", "blk.0.attn_v.weight.lora_b",
        "blk.0.attn_r.weight.lora_a", "blk.0.attn_r.weight.lora_b",
        "blk.0.attn_output.weight.lora_a", "blk.0.attn_output.weight.lora_b",
        "blk.0.attn_gate.weight.lora_a", "blk.0.attn_gate.weight.lora_b",
        "blk.0.ffn_gate_up_exps.weight.lora_a", "blk.0.ffn_gate_up_exps.weight.lora_b",
        "blk.0.ffn_down_exps.weight.lora_a", "blk.0.ffn_down_exps.weight.lora_b",
        "blk.0.attn_res.weight.lora_a", "blk.0.attn_res.weight.lora_b"
    };
    char gpath[512];
    snprintf(gpath, sizeof gpath, "%s/inkling_full_lora.gguf", tmp_root);
    FILE *f = fopen(gpath, "wb");
    assert(f != NULL);

    /* GGUF v3 header: magic, version=3, n_tensors=22, n_kv=3 */
    wr_le32(f, 0x46554747u);
    wr_le32(f, 3u);
    wr_le64(f, 22u);
    wr_le64(f, 3u);

    /* KV 1: general.architecture = "inkling2_loop" */
    wr_gguf_str(f, "general.architecture"); wr_le32(f, 8u); wr_gguf_str(f, "inkling2_loop");
    /* KV 2: adapter.type = "lora" */
    wr_gguf_str(f, "adapter.type"); wr_le32(f, 8u); wr_gguf_str(f, "lora");
    /* KV 3: adapter.lora_alpha = 8.0f */
    wr_gguf_str(f, "adapter.lora_alpha"); wr_le32(f, 6u); wr_le32(f, f32_bits(8.0f));

    /* Each tensor is F32 [8, 2] or [2, 8] (16 floats = 64 bytes, 32-byte aligned) */
    uint64_t off = 0;
    for (int i = 0; i < 22; i++) {
        wr_gguf_str(f, names[i]);
        wr_le32(f, 2u); /* ndims = 2 */
        if ((i & 1) == 0) { wr_le64(f, 8u); wr_le64(f, 2u); } /* A: ne0=8 (in), ne1=2 (r) */
        else              { wr_le64(f, 2u); wr_le64(f, 8u); } /* B: ne0=2 (r), ne1=8 (out) */
        wr_le32(f, 0u); /* F32 */
        wr_le64(f, off);
        off += 64u;
    }
    long pos = ftell(f);
    size_t pad = (size_t)((32 - (pos & 31)) & 31);
    for (size_t i = 0; i < pad; i++) fputc(0, f);
    float dummy[16];
    for (int j = 0; j < 16; j++) dummy[j] = 0.25f;
    for (int i = 0; i < 22; i++) assert(fwrite(dummy, sizeof(float), 16, f) == 16);
    fclose(f);

    InkLora lora;
    char err[256] = "";
    assert(ink_lora_open(gpath, &lora, err, sizeof err) == 0);
    assert(lora.n_bound_tensors == 22);
    assert(lora.tok_embd_a.present && lora.tok_embd_b.present);
    assert(lora.output_a.present && lora.output_b.present);
    assert(lora.layers[0].attn_q_a.present && lora.layers[0].attn_q_b.present);
    assert(lora.layers[0].attn_k_a.present && lora.layers[0].attn_k_b.present);
    assert(lora.layers[0].attn_v_a.present && lora.layers[0].attn_v_b.present);
    assert(lora.layers[0].attn_r_a.present && lora.layers[0].attn_r_b.present);
    assert(lora.layers[0].attn_output_a.present && lora.layers[0].attn_output_b.present);
    assert(lora.layers[0].attn_gate_a.present && lora.layers[0].attn_gate_b.present);
    assert(lora.layers[0].ffn_gate_up_exps_a.present && lora.layers[0].ffn_gate_up_exps_b.present);
    assert(lora.layers[0].ffn_down_exps_a.present && lora.layers[0].ffn_down_exps_b.present);
    assert(lora.layers[0].attn_res_a.present && lora.layers[0].attn_res_b.present);
    ink_lora_close(&lora);

    /* Also load the GGUF LoRA through PsLoraAdapterPool! */
    PsLoraAdapterPool pool;
    assert(ps_lora_pool_init(&pool, 0) == 0);
    int pidx = -1;
    assert(ps_lora_pool_load(&pool, "gguf:full11", gpath, &pidx, err, sizeof err) == 0);
    assert(pidx >= 0 && pool.entries[pidx].format == PS_LORA_FMT_GGUF);
    assert(pool.entries[pidx].n_pairs == 11);
    ps_lora_pool_destroy(&pool);

    printf("PASS test_expanded_gguf_lora (22 tensors / 11 targets bound in InkLora & PsLoraAdapterPool)\n");
}

/* ---- Test 3: PsMultiSlotGraphBucket & CUDA Common Helpers ---- */

static PcStatus mock_graph_free(PcGraph g) {
    (void)g;
    return PC_OK;
}

static void test_cuda_common_helpers(void) {
    assert(ps_cuda_graph_bucket_index(0) == -1);
    assert(ps_cuda_graph_bucket_index(33) == -1);
    assert(ps_cuda_graph_bucket_size(ps_cuda_graph_bucket_index(1)) == 1);
    assert(ps_cuda_graph_bucket_size(ps_cuda_graph_bucket_index(2)) == 2);
    assert(ps_cuda_graph_bucket_size(ps_cuda_graph_bucket_index(3)) == 4);
    assert(ps_cuda_graph_bucket_size(ps_cuda_graph_bucket_index(8)) == 8);
    assert(ps_cuda_graph_bucket_size(ps_cuda_graph_bucket_index(12)) == 16);
    assert(ps_cuda_graph_bucket_size(ps_cuda_graph_bucket_index(32)) == 32);

    PsMultiSlotGraphBucket b;
    ps_cuda_graph_bucket_init(&b);
    int bsz = 0;
    assert(ps_cuda_graph_bucket_lookup(&b, 12, &bsz) == NULL && bsz == 16 && b.misses == 1);
    int dummy_g = 42;
    PcGraph replaced = NULL;
    assert(ps_cuda_graph_bucket_store(&b, 12, (PcGraph)&dummy_g, &replaced) == 4 && replaced == NULL);
    assert(ps_cuda_graph_bucket_lookup(&b, 16, &bsz) == (PcGraph)&dummy_g && b.hits == 1);

    ps_cuda_graph_bucket_invalidate(&b, mock_graph_free);
    assert(b.invalidations == 1);
    assert(ps_cuda_graph_bucket_lookup(&b, 16, &bsz) == NULL);

    uint8_t secret[32];
    memset(secret, 0xA5, sizeof secret);
    ps_cuda_secure_zero_host(secret, sizeof secret);
    for (size_t i = 0; i < sizeof secret; i++) assert(secret[i] == 0u);

    printf("PASS test_cuda_common_helpers\n");
}

/* ---- Test 4: Direct Inkling NVFP4 + MXFP8 Safetensors Loader & ch266 Parity ---- */

static void test_inkling_safetensors(const char *tmp_root) {
    char dir[512], st_path[600], cfg_path[600], qcfg_path[600];
    snprintf(dir, sizeof dir, "%s/inkling_base_mini", tmp_root);
    mkdir(dir, 0755);
    snprintf(st_path, sizeof st_path, "%s/model-00001-of-00001.safetensors", dir);
    snprintf(cfg_path, sizeof cfg_path, "%s/config.json", dir);
    snprintf(qcfg_path, sizeof qcfg_path, "%s/hf_quant_config.json", dir);

    write_text_file(cfg_path,
        "{\n"
        "  \"text_config\": {\n"
        "    \"hidden_size\": 2304,\n"
        "    \"num_hidden_layers\": 24,\n"
        "    \"num_attention_heads\": 16,\n"
        "    \"num_key_value_heads\": 8,\n"
        "    \"head_dim\": 128,\n"
        "    \"n_routed_experts\": 128,\n"
        "    \"num_experts_per_tok\": 8,\n"
        "    \"model_max_length\": 524288,\n"
        "    \"eos_token_id\": 199999,\n"
        "    \"loop_config\": { \"loop_start\": 6, \"loop_end\": 18, \"loop_count\": 3 }\n"
        "  },\n"
        "  \"vision_config\": {\n"
        "    \"hidden_size\": 1024,\n"
        "    \"num_hidden_layers\": 23,\n"
        "    \"num_attention_heads\": 16,\n"
        "    \"mlp_ratio\": 4.0,\n"
        "    \"native_patch_size\": 20,\n"
        "    \"adapter_merge_size\": 2,\n"
        "    \"projection_hidden_dim\": 4096,\n"
        "    \"posemb_grid_size\": 32,\n"
        "    \"layer_norm_eps\": 1e-5\n"
        "  }\n"
        "}\n");
    write_text_file(qcfg_path, "{\"quantization\": {\"quant_algo\": \"MIXED_PRECISION\"}}");

    float t0[16], t1[16];
    for (int i = 0; i < 16; i++) { t0[i] = (float)i * 0.5f; t1[i] = -(float)i * 0.25f; }
    int64_t sh[2] = { 4, 4 };
    assert(write_safetensors_2f32(st_path, "model.embed_tokens.weight", sh, t0, 16,
                                  "model.norm.weight", sh, t1, 16) == 0);

    InkSafetensors st;
    char err[256] = "";
    assert(ink_st_open(dir, &st, err, sizeof err) == 0);
    assert(st.hp.n_embd == 2304);
    assert(st.hp.n_phys == 24);
    assert(st.hp.n_expert == 128);
    assert(st.hp.n_expert_used == 8);
    assert(st.hp.n_slot == 48);
    assert(st.hp.eos_token == 199999);
    assert(st.model_max_length == 524288);
    assert(st.is_base_model == 1);
    assert(st.has_quant_config == 1);
    assert(st.vision.present == 1 && st.vision.hidden_size == 1024 && st.vision.num_hidden_layers == 23);
    assert(st.vision.native_patch_size == 20 && st.vision.adapter_merge_size == 2 && st.vision.projection_hidden_dim == 4096);

    /* ch266 layer classification: 0..19 NVFP4, 20..23 MXFP8 */
    for (int l = 0; l < 20; l++)  assert(st.layer_wfmt[l] == INK_WFMT_NVFP4);
    for (int l = 20; l < 24; l++) assert(st.layer_wfmt[l] == INK_WFMT_MXFP8);

    const InkStTensor *emb = ink_st_find(&st, "model.embed_tokens.weight");
    assert(emb != NULL && emb->dtype == INK_ST_DTYPE_F32 && emb->nbytes == 64);
    float rb[16];
    assert(ink_st_read_f32(emb, rb, 16) == 0);
    for (int i = 0; i < 16; i++) assert(rb[i] == t0[i]);
    ink_st_close(&st);

    /* ch266 exact NVFP4 test vector (psionic/lib/inkling-weights.coax:42-53) */
    const uint8_t nv_packed[16] = {
        0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
        0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe
    };
    const uint8_t nv_scales[2] = { 0x38, 0x40 }; /* 1.0, 2.0 */
    float out[65];
    for (int i = 0; i < 65; i++) out[i] = -7.0f;
    assert(ink_st_dequant_nvfp4(1, 32, nv_packed, sizeof nv_packed, nv_scales, sizeof nv_scales, 0.5f, out, 32) == INK_ST_OK);
    assert(f32_bits(out[0]) == 0x00000000u && out[1] == 0.25f && out[7] == 3.0f);
    assert(f32_bits(out[8]) == 0x80000000u && out[9] == -0.25f && out[15] == -3.0f);
    assert(out[16] == 0.0f && out[17] == 0.5f && out[23] == 6.0f && out[31] == -6.0f);
    assert(out[32] == -7.0f);

    /* ch266 exact MXFP8 test vector (psionic/lib/inkling-weights.coax:55-67) */
    uint8_t mx_data[64];
    memset(mx_data, 0x38, sizeof mx_data);
    mx_data[0] = 0x00; mx_data[1] = 0x80; mx_data[2] = 0x01; mx_data[3] = 0x3c; mx_data[4] = 0xfe;
    mx_data[32] = 0x38; mx_data[33] = 0xc0;
    const uint8_t mx_scales[2] = { 127, 128 };
    for (int i = 0; i < 65; i++) out[i] = -7.0f;
    assert(ink_st_dequant_mxfp8(1, 64, mx_data, sizeof mx_data, mx_scales, sizeof mx_scales, out, 64) == INK_ST_OK);
    assert(f32_bits(out[0]) == 0x00000000u && f32_bits(out[1]) == 0x80000000u);
    assert(out[2] == 0.001953125f && out[3] == 1.5f && out[4] == -448.0f);
    assert(out[32] == 2.0f && out[33] == -4.0f && out[64] == -7.0f);

    /* Fail-closed refusals must preserve destination sentinel (-7.0f) */
    for (int i = 0; i < 65; i++) out[i] = -7.0f;
    float nan_v = NAN, inf_v = INFINITY;
    uint8_t bad_nv_sc[1] = { 0x7f };
    uint8_t bad_nv_sc2[1] = { 0x80 };
    assert(ink_st_dequant_nvfp4(1, 15, nv_packed, 8, nv_scales, 1, 1.0f, out, 32) == INK_ST_SHAPE);
    assert(ink_st_dequant_nvfp4(1, 16, nv_packed, 7, nv_scales, 1, 1.0f, out, 32) == INK_ST_STORAGE);
    assert(ink_st_dequant_nvfp4(1, 16, nv_packed, 8, nv_scales, 1, 1.0f, out, 15) == INK_ST_CAPACITY);
    assert(ink_st_dequant_nvfp4(1, 16, nv_packed, 8, nv_scales, 1, 0.0f, out, 32) == INK_ST_SCALE);
    assert(ink_st_dequant_nvfp4(1, 16, nv_packed, 8, nv_scales, 1, -1.0f, out, 32) == INK_ST_SCALE);
    assert(ink_st_dequant_nvfp4(1, 16, nv_packed, 8, nv_scales, 1, nan_v, out, 32) == INK_ST_SCALE);
    assert(ink_st_dequant_nvfp4(1, 16, nv_packed, 8, nv_scales, 1, inf_v, out, 32) == INK_ST_SCALE);
    assert(ink_st_dequant_nvfp4(1, 16, nv_packed, 8, bad_nv_sc, 1, 1.0f, out, 32) == INK_ST_SCALE);
    assert(ink_st_dequant_nvfp4(1, 16, nv_packed, 8, bad_nv_sc2, 1, 1.0f, out, 32) == INK_ST_SCALE);

    uint8_t bad_mx_sc[1] = { 247 };
    uint8_t bad_mx_data[32];
    memset(bad_mx_data, 0x38, sizeof bad_mx_data);
    bad_mx_data[31] = 0x7f;
    assert(ink_st_dequant_mxfp8(1, 31, mx_data, 32, mx_scales, 1, out, 32) == INK_ST_SHAPE);
    assert(ink_st_dequant_mxfp8(1, 32, mx_data, 31, mx_scales, 1, out, 32) == INK_ST_STORAGE);
    assert(ink_st_dequant_mxfp8(1, 32, mx_data, 32, mx_scales, 1, out, 31) == INK_ST_CAPACITY);
    assert(ink_st_dequant_mxfp8(1, 32, mx_data, 32, bad_mx_sc, 1, out, 32) == INK_ST_SCALE);
    assert(ink_st_dequant_mxfp8(1, 32, bad_mx_data, 32, mx_scales, 1, out, 32) == INK_ST_CODE);
    bad_mx_data[31] = 0xff;
    assert(ink_st_dequant_mxfp8(1, 32, bad_mx_data, 32, mx_scales, 1, out, 32) == INK_ST_CODE);
    for (int i = 0; i < 65; i++) assert(out[i] == -7.0f);

    /* Fail-closed on truncated safetensors file */
    char bad_path[600];
    snprintf(bad_path, sizeof bad_path, "%s/truncated.safetensors", tmp_root);
    FILE *bf = fopen(bad_path, "wb");
    assert(bf != NULL);
    wr_le64(bf, 999999ULL); /* claims huge header in tiny file */
    const char *junk = "{\"a\":{}}";
    assert(fwrite(junk, 1, strlen(junk), bf) == strlen(junk));
    fclose(bf);
    assert(ink_st_open(bad_path, &st, err, sizeof err) != 0);

    printf("PASS test_inkling_safetensors (ch266 NVFP4+MXFP8 bit-exact + fail-closed)\n");
}

/* ---- Test 5: Shared Image I/O + 2-Layer Scaled ViT + 2x2 Merger + 4096->2304 Projector ---- */

static void test_image_io_and_vision(const char *tmp_root) {
    /* 1. Base64 data-URI decode of a valid 640x480 PNG IHDR header */
    /* Raw 26-byte PNG header: sig(8) + len=13(4) + "IHDR"(4) + w=640(4) + h=480(4) + bit=8 + color=2 */
    /* Base64 of: 89 50 4E 47 0D 0A 1A 0A 00 00 00 0D 49 48 44 52 00 00 02 80 00 00 01 E0 08 02 */
    const char *png_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAoAAAAHgCAI=";
    char mime[64] = "", err[256] = "";
    uint8_t *decoded = NULL;
    size_t decoded_len = 0;
    assert(ps_image_decode_data_uri(png_uri, strlen(png_uri), mime, sizeof mime, &decoded, &decoded_len, err, sizeof err) == 0);
    assert(strcmp(mime, "image/png") == 0 && decoded_len == 26);

    PsImageInfo info;
    assert(ps_image_sniff_header(decoded, decoded_len, &info) == 0);
    assert(info.format == PS_IMG_FMT_PNG && info.width == 640 && info.height == 480 && info.channels == 3);
    free(decoded);

    /* Also verify JPEG SOF0 header sniffer (1024x768, 3 components: 2 SOI + 2 marker + 17 len = 21 bytes) */
    const uint8_t jpeg_hdr[21] = {
        0xff, 0xd8,                         /* SOI */
        0xff, 0xc0, 0x00, 0x11, 0x08,       /* SOF0, len=17, precision=8 */
        0x03, 0x00,                         /* height = 768 */
        0x04, 0x00,                         /* width  = 1024 */
        0x03,                               /* 3 components */
        1, 0x11, 0,
        2, 0x11, 1,
        3, 0x11, 1
    };
    assert(ps_image_sniff_header(jpeg_hdr, sizeof jpeg_hdr, &info) == 0);
    assert(info.format == PS_IMG_FMT_JPEG && info.width == 1024 && info.height == 768 && info.channels == 3);

    /* Reject malformed data URI */
    assert(ps_image_decode_data_uri("data:text/plain;base64,SGVsbG8=", 30, mime, sizeof mime, &decoded, &decoded_len, err, sizeof err) != 0);

    /* 2. Inkling 40..4096px dimension validation */
    assert(ps_image_validate_inkling_dims(40, 40, err, sizeof err) == 0);
    assert(ps_image_validate_inkling_dims(4096, 4096, err, sizeof err) == 0);
    assert(ps_image_validate_inkling_dims(39, 40, err, sizeof err) != 0);
    assert(ps_image_validate_inkling_dims(40, 39, err, sizeof err) != 0);
    assert(ps_image_validate_inkling_dims(4097, 40, err, sizeof err) != 0);
    assert(ps_image_validate_inkling_dims(40, 4097, err, sizeof err) != 0);

    /* 3. End-to-end 2-layer scaled-down ViT + 2x2 merger + 4096->2304 projector forward */
    InkVisionConfig cfg;
    ink_vision_default_config(&cfg);
    cfg.hidden_size           = 16;
    cfg.num_hidden_layers     = 2;
    cfg.num_attention_heads   = 4;
    cfg.mlp_ratio             = 4.0f;
    cfg.intermediate_size     = 64;
    cfg.native_patch_size     = 20;
    cfg.adapter_merge_size    = 2;
    cfg.projection_hidden_dim = 4096;
    cfg.text_hidden_size      = 2304;
    cfg.posemb_grid_size      = 4;
    cfg.layer_norm_eps        = 1e-5f;

    InkVisionEncoder enc;
    assert(ink_vision_init_empty(&cfg, &enc, err, sizeof err) == 0);

    /* Populate deterministic non-zero weights so forward output is non-trivial & finite */
    size_t pdim = (size_t)cfg.native_patch_size * (size_t)cfg.native_patch_size * 3u;
    for (int o = 0; o < cfg.hidden_size; o++) {
        enc.patch_b[o] = 0.05f * (float)(o + 1);
        for (size_t i = 0; i < pdim; i++) {
            enc.patch_w[(size_t)o * pdim + i] = ((float)(((o + (int)i) % 7) - 3)) * 0.002f;
        }
    }
    for (int p = 0; p < cfg.posemb_grid_size * cfg.posemb_grid_size; p++) {
        for (int i = 0; i < cfg.hidden_size; i++) {
            enc.pos_embd[(size_t)p * (size_t)cfg.hidden_size + (size_t)i] = 0.01f * (float)((p + i) % 5);
        }
    }
    for (int l = 0; l < cfg.num_hidden_layers; l++) {
        InkVisionLayer *L = &enc.layers[l];
        int d = cfg.hidden_size, ff = cfg.intermediate_size;
        for (int i = 0; i < 3 * d * d; i++) L->qkv_w[i] = (float)(((i * 3 + l) % 11) - 5) * 0.02f;
        for (int i = 0; i < d * d; i++)     L->out_w[i] = (float)(((i * 5 + l) % 9) - 4) * 0.02f;
        for (int i = 0; i < ff * d; i++)    L->fc1_w[i] = (float)(((i * 7 + l) % 13) - 6) * 0.02f;
        for (int i = 0; i < d * ff; i++)    L->fc2_w[i] = (float)(((i * 2 + l) % 7) - 3) * 0.02f;
    }
    size_t mdim = (size_t)(cfg.adapter_merge_size * cfg.adapter_merge_size * cfg.hidden_size);
    for (int o = 0; o < cfg.projection_hidden_dim; o++) {
        enc.proj_fc1_b[o] = 0.01f;
        for (size_t i = 0; i < mdim; i++) {
            enc.proj_fc1_w[(size_t)o * mdim + i] = (float)(((o + (int)i) % 5) - 2) * 0.01f;
        }
    }
    for (int o = 0; o < cfg.text_hidden_size; o++) {
        enc.proj_fc2_b[o] = 0.005f;
        for (int i = 0; i < cfg.projection_hidden_dim; i++) {
            enc.proj_fc2_w[(size_t)o * (size_t)cfg.projection_hidden_dim + (size_t)i] =
                (float)(((o * 3 + i) % 7) - 3) * 0.0005f;
        }
    }

    /* 80x80 synthetic gradient RGB image -> 4x4=16 patches -> 2x2 merge -> 4 vision tokens x 2304 */
    enum { W = 80, H = 80 };
    uint8_t *rgb = (uint8_t *)malloc((size_t)W * (size_t)H * 3u);
    assert(rgb != NULL);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            uint8_t *px = rgb + ((size_t)y * (size_t)W + (size_t)x) * 3u;
            px[0] = (uint8_t)((x * 3) & 255);
            px[1] = (uint8_t)((y * 3) & 255);
            px[2] = (uint8_t)(((x + y) * 2) & 255);
        }
    }

    float *vis_embd = NULL;
    int n_vis = 0;
    assert(ink_vision_encode_rgb(&enc, rgb, W, H, &vis_embd, &n_vis, err, sizeof err) == 0);
    assert(n_vis == 4); /* (80/20)/2 * (80/20)/2 = 2 * 2 = 4 tokens */
    assert(vis_embd != NULL);

    double sum_abs = 0.0;
    for (int i = 0; i < n_vis * cfg.text_hidden_size; i++) {
        assert(isfinite(vis_embd[i]));
        sum_abs += fabs((double)vis_embd[i]);
    }
    assert(sum_abs > 1e-3);

    free(vis_embd);
    ink_vision_free(&enc);

    /* 4. Verify ink_vision_init_from_safetensors loads weights directly from InkSafetensors */
    char vdir[512], vst_path[600], vcfg_path[600];
    snprintf(vdir, sizeof vdir, "%s/vis_st", tmp_root);
    mkdir(vdir, 0755);
    snprintf(vst_path, sizeof vst_path, "%s/model-00001-of-00001.safetensors", vdir);
    snprintf(vcfg_path, sizeof vcfg_path, "%s/config.json", vdir);
    write_text_file(vcfg_path,
        "{\"text_config\":{\"hidden_size\":32,\"num_hidden_layers\":4,\"eos_token_id\":200006},"
        " \"vision_config\":{\"hidden_size\":8,\"num_hidden_layers\":1,\"num_attention_heads\":2,"
        " \"mlp_ratio\":2.0,\"native_patch_size\":20,\"adapter_merge_size\":2,"
        " \"projection_hidden_dim\":16,\"posemb_grid_size\":2,\"layer_norm_eps\":1e-5}}");
    float pb[8], proj2b[32];
    for (int i = 0; i < 8; i++) pb[i] = 0.25f;
    for (int i = 0; i < 32; i++) proj2b[i] = 0.125f * (float)(i + 1);
    int64_t spb[2] = { 1, 8 }, sp2b[2] = { 1, 32 };
    assert(write_safetensors_2f32(vst_path,
        "vision_model.embeddings.patch_embedding.bias", spb, pb, 8,
        "multi_modal_projector.linear_2.bias", sp2b, proj2b, 32) == 0);
    InkSafetensors vst;
    assert(ink_st_open(vdir, &vst, err, sizeof err) == 0);
    InkVisionEncoder venc;
    assert(ink_vision_init_from_safetensors(&vst, &venc, err, sizeof err) == 0);
    assert(venc.cfg.hidden_size == 8 && venc.cfg.text_hidden_size == 32);
    assert(venc.patch_b[0] == 0.25f && venc.proj_fc2_b[31] == 4.0f);
    assert(ink_vision_encode_rgb(&venc, rgb, W, H, &vis_embd, &n_vis, err, sizeof err) == 0);
    assert(n_vis == 4 && fabsf(vis_embd[31] - 4.0f) < 1e-5f);
    free(vis_embd);
    ink_vision_free(&venc);
    ink_st_close(&vst);
    free(rgb);
    printf("PASS test_image_io_and_vision (80x80 -> %d tokens x %d, sum_abs=%.3f, safetensors-init OK)\n",
           n_vis, cfg.text_hidden_size, sum_abs);
}

int main(void) {
    char tmp_root[128];
    snprintf(tmp_root, sizeof tmp_root, "/tmp/psionic_pi_test_%ld", (long)getpid());
    (void)mkdir(tmp_root, 0755);

    test_sgmv_lora_pool(tmp_root);
    test_expanded_gguf_lora(tmp_root);
    test_cuda_common_helpers();
    test_inkling_safetensors(tmp_root);
    test_image_io_and_vision(tmp_root);

    printf("ALL PI-03/PI-04/PI-05 UNIFIED ENGINE TESTS PASSED!\n");
    return 0;
}
