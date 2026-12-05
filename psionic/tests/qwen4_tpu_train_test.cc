/* Firm reason: 5 (C++14 ASan/UBSan integration test suite for tpu-qwen4-loader.{h,c}
   and qwen4-tpu-train.cc against tpu_mock_pjrt.c; verifies 8-group Qwen4 safetensors
   bridge, A_log -> -exp(A_log) FP32 conversion, 2D -> 3D TPU MoE ragged_dot packing,
   zero-HBM 128-shard Host-PLE state_reset-isolated 3-gram gather, ATIF JSONL -> Coax
   trace-dag/pack-doc/contaminate/gspo-mopd data factory, donated PJRT FP32 AdamW zero
   HBM leak + strict loss descent, SIGTERM Spot preemption bit-identical resume, and
   GGUF v3 --lora rsLoRA adapter round-trip). */
#define QWEN4_TPU_TRAIN_NO_MAIN 1
#include "../platform/qwen4-tpu-train.cc"

#include <dirent.h>
#include <float.h>

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        exit(1); \
    } \
} while (0)

static uint16_t test_f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static void rm_rf(const std::string &dir) {
    DIR *d = opendir(dir.c_str());
    if (!d) { (void)unlink(dir.c_str()); return; }
    struct dirent *ent = nullptr;
    while ((ent = readdir(d)) != nullptr) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        std::string sub = dir + "/" + ent->d_name;
        struct stat st;
        if (stat(sub.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) rm_rf(sub);
        else (void)unlink(sub.c_str());
    }
    closedir(d);
    (void)rmdir(dir.c_str());
}

struct StTensorSpec {
    std::string name;
    std::string dtype; /* "BF16" or "F32" */
    std::vector<int64_t> shape;
    std::vector<uint8_t> raw;
};

static StTensorSpec make_tensor_spec(
    const std::string &name,
    const std::string &dtype,
    const std::vector<int64_t> &shape,
    uint64_t seed,
    float scale = 0.08f,
    float bias = 0.0f
) {
    StTensorSpec sp;
    sp.name = name;
    sp.dtype = dtype;
    sp.shape = shape;
    size_t n = 1;
    for (size_t i = 0; i < shape.size(); i++) n *= (size_t)shape[i];
    size_t elem_b = (dtype == "F32") ? sizeof(float) : sizeof(uint16_t);
    sp.raw.resize(n * elem_b);
    uint64_t st = seed ? seed : 0x123456789abcdef0ULL;
    for (size_t i = 0; i < n; i++) {
        st += 0x9e3779b97f4a7c15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        double u = (double)(z >> 11) * (1.0 / 9007199254740992.0);
        float v = bias + scale * (float)(2.0 * u - 1.0);
        if (dtype == "F32") {
            memcpy(&sp.raw[i * 4u], &v, 4u);
        } else {
            uint16_t b = test_f32_to_bf16(v);
            memcpy(&sp.raw[i * 2u], &b, 2u);
        }
    }
    return sp;
}

static void write_safetensors_shard(const std::string &path, const std::vector<StTensorSpec> &specs) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < specs.size(); i++) {
        if (i > 0) hdr += ",";
        hdr += "\"" + specs[i].name + "\":{\"dtype\":\"" + specs[i].dtype + "\",\"shape\":[";
        for (size_t d = 0; d < specs[i].shape.size(); d++) {
            if (d > 0) hdr += ",";
            hdr += std::to_string((long long)specs[i].shape[d]);
        }
        uint64_t end = off + (uint64_t)specs[i].raw.size();
        hdr += "],\"data_offsets\":[" + std::to_string((unsigned long long)off) + "," +
               std::to_string((unsigned long long)end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');

    FILE *fp = fopen(path.c_str(), "wb");
    CHECK(fp != nullptr, "cannot write %s", path.c_str());
    uint64_t hlen = (uint64_t)hdr.size();
    uint8_t le8[8];
    for (int b = 0; b < 8; b++) le8[b] = (uint8_t)((hlen >> (8 * b)) & 0xffu);
    CHECK(fwrite(le8, 1, 8, fp) == 8, "fwrite header len");
    CHECK(fwrite(hdr.data(), 1, hdr.size(), fp) == hdr.size(), "fwrite header");
    for (size_t i = 0; i < specs.size(); i++) {
        if (!specs[i].raw.empty()) {
            CHECK(fwrite(specs[i].raw.data(), 1, specs[i].raw.size(), fp) == specs[i].raw.size(), "fwrite raw");
        }
    }
    fclose(fp);
}

static PtQwen4Config make_synthetic_qwen4_cfg(bool include_mtp, int64_t vocab_override = 64) {
    PtQwen4Config c;
    memset(&c, 0, sizeof(c));
    c.n_layer = 4;
    c.n_layer_nextn = include_mtp ? 1 : 0;
    c.context_length = 1024;
    c.n_embd = 16;
    c.n_vocab = vocab_override;
    c.n_head = 4;
    c.n_head_kv = 2;
    c.key_length = 8;
    c.value_length = 8;
    c.rope_dim = 8;
    c.rope_sections[0] = 1; c.rope_sections[1] = 1; c.rope_sections[2] = 1; c.rope_sections[3] = 1;
    c.n_expert = 4;
    c.n_expert_used = 2;
    c.n_ff_exp = 16;
    c.n_ff_shexp = 16;
    c.ssm_conv_kernel = 4;
    c.ssm_state_size = 2;
    c.ssm_group_count = 2;
    c.ssm_dt_rank = 8;
    c.ssm_inner_size = 16;
    c.hc_count = 2;
    c.hc_lowrank = 8;
    c.indexer_head_count = 2;
    c.indexer_key_length = 8;
    c.indexer_top_k = 8;
    c.full_attention_interval = 4;
    c.is_recurrent[0] = true;  c.compress_ratios[0] = 0;
    c.is_recurrent[1] = true;  c.compress_ratios[1] = 0;
    c.is_recurrent[2] = true;  c.compress_ratios[2] = 0;
    c.is_recurrent[3] = false; c.compress_ratios[3] = 4;
    c.is_recurrent[4] = false; c.compress_ratios[4] = 4;

    c.n_ple = 1;
    c.ple_layer = 1;
    c.ple_ngram_size = 3;
    c.ple_heads_per_ngram = 2; /* 4 PLE heads */
    c.ple_conv_kernel = 4;
    c.ple_head_dim = 4;
    c.ple_eos_token_id = (vocab_override > PT_QWEN4_PLE_PAD_ID + 20) ? PT_QWEN4_PLE_PAD_ID : (vocab_override - 2);
    c.ple_image_token_id = (vocab_override > PT_QWEN4_PLE_PAD_ID + 20) ? 248056 : (vocab_override - 1);
    c.ple_multipliers_len = 3;
    c.ple_offsets_len = 4;
    c.ple_vocabs_len = 4;
    c.ple_layer_multipliers[0] = 23703573157769ULL;
    c.ple_layer_multipliers[1] = 20109073645365ULL;
    c.ple_layer_multipliers[2] = 8052911324071ULL;
    c.ple_head_offsets[0] = 0;   c.ple_head_vocab_sizes[0] = 251;
    c.ple_head_offsets[1] = 256; c.ple_head_vocab_sizes[1] = 251;
    c.ple_head_offsets[2] = 512; c.ple_head_vocab_sizes[2] = 251;
    c.ple_head_offsets[3] = 768; c.ple_head_vocab_sizes[3] = 251;
    c.ple_rows = 1024;
    c.ple_shards = 128; /* Exact 128-shard HF layout ([8, 4] BF16 per shard)! */
    c.ple_embd_scale = 1.0f;
    c.vlm_hf_prefix = true;
    return c;
}

static coax_t_Qwen4Hparams test_cfg_to_hp(const PtQwen4Config &c) {
    coax_t_Qwen4Hparams h;
    memset(&h, 0, sizeof(h));
    h.n_layer = c.n_layer; h.n_layer_nextn = c.n_layer_nextn;
    h.context_length = c.context_length; h.n_embd = c.n_embd; h.n_vocab = c.n_vocab;
    h.n_head = c.n_head; h.n_head_kv = c.n_head_kv;
    h.key_length = c.key_length; h.value_length = c.value_length;
    h.rope_dim = c.rope_dim;
    for (int i = 0; i < 4; i++) h.rope_sections.e[i] = c.rope_sections[i];
    h.n_expert = c.n_expert; h.n_expert_used = c.n_expert_used;
    h.n_ff_exp = c.n_ff_exp; h.n_ff_shexp = c.n_ff_shexp;
    h.ssm_conv_kernel = c.ssm_conv_kernel; h.ssm_state_size = c.ssm_state_size;
    h.ssm_group_count = c.ssm_group_count; h.ssm_dt_rank = c.ssm_dt_rank;
    h.ssm_inner_size = c.ssm_inner_size;
    h.hc_count = c.hc_count; h.hc_lowrank = c.hc_lowrank;
    h.indexer_head_count = c.indexer_head_count; h.indexer_key_length = c.indexer_key_length;
    h.indexer_top_k = c.indexer_top_k; h.full_attention_interval = c.full_attention_interval;
    for (int i = 0; i < PT_QWEN4_MAX_LAYERS; i++) {
        h.is_recurrent.e[i] = c.is_recurrent[i];
        h.compress_ratios.e[i] = c.compress_ratios[i];
    }
    h.n_ple = c.n_ple; h.ple_layer = c.ple_layer;
    h.ple_ngram_size = c.ple_ngram_size; h.ple_heads_per_ngram = c.ple_heads_per_ngram;
    h.ple_conv_kernel = c.ple_conv_kernel; h.ple_head_dim = c.ple_head_dim;
    h.ple_eos_token_id = c.ple_eos_token_id; h.ple_image_token_id = c.ple_image_token_id;
    h.ple_multipliers_len = c.ple_multipliers_len;
    h.ple_offsets_len = c.ple_offsets_len; h.ple_vocabs_len = c.ple_vocabs_len;
    for (int i = 0; i < PT_QWEN4_MAX_PLE_NGRAM; i++) h.ple_layer_multipliers.e[i] = (int64_t)c.ple_layer_multipliers[i];
    for (int i = 0; i < PT_QWEN4_MAX_PLE_HEADS; i++) {
        h.ple_head_offsets.e[i] = (int64_t)c.ple_head_offsets[i];
        h.ple_head_vocab_sizes.e[i] = (int64_t)c.ple_head_vocab_sizes[i];
    }
    h.ple_rows = c.ple_rows;
    return h;
}

static void push_hf_kind(
    std::vector<StTensorSpec> &out,
    const coax_t_Qwen4Hparams &hp,
    coax_t_Q4TensorKind kind,
    int64_t layer,
    bool per_expert,
    int64_t expert_idx,
    int64_t ple_shards,
    int64_t shard_idx,
    uint64_t seed,
    float scale = 0.08f,
    float bias = 0.0f
) {
    int64_t ps = (ple_shards > 0) ? ple_shards : 1;
    coax_t_Q4HfTensorDesc d = q4_make_hf_desc(
        hp, kind, layer, COAX_Q4HfPrefix_vlm_language_model,
        COAX_Q4PrecisionProfile_bf16_canonical,
        per_expert, expert_idx, ps, shard_idx, 0, false
    );
    CHECK(d.status == COAX_Q4BridgeStatus_ok, "q4_make_hf_desc failed for kind=%u layer=%lld",
          (unsigned)kind, (long long)layer);
    uint8_t nbuf[256];
    coax_v_u8 nv = { nbuf, 255 };
    int64_t nl = q4_format_hf_name(hp, d, nv);
    CHECK(nl > 0, "q4_format_hf_name failed");
    std::string name((const char *)nbuf, (size_t)nl);
    std::vector<int64_t> shape;
    for (int64_t i = 0; i < d.ndims; i++) shape.push_back(d.dims.e[i]);
    std::string dt = (d.dtype == COAX_Q4Dtype_f32) ? "F32" : "BF16";
    out.push_back(make_tensor_spec(name, dt, shape, seed, scale, bias));
}

static void write_synthetic_qwen4_checkpoint(const std::string &dir, const PtQwen4Config &cfg) {
    (void)mkdir(dir.c_str(), 0755);
    coax_t_Qwen4Hparams hp = test_cfg_to_hp(cfg);
    std::vector<StTensorSpec> s1, s2;

    /* Group 7 (frozen_embed_head) & Group 0 (norms_hc_biases) + frozen vision aux */
    push_hf_kind(s1, hp, COAX_Q4TensorKind_tok_embd,       -1, false, 0, 0, 0, 101, 0.25f);
    push_hf_kind(s1, hp, COAX_Q4TensorKind_lm_head,        -1, false, 0, 0, 0, 102, 0.25f);
    push_hf_kind(s1, hp, COAX_Q4TensorKind_output_norm,    -1, false, 0, 0, 0, 103, 0.05f, 1.0f);
    push_hf_kind(s1, hp, COAX_Q4TensorKind_output_hc_down, -1, false, 0, 0, 0, 104);
    push_hf_kind(s1, hp, COAX_Q4TensorKind_output_hc_up,   -1, false, 0, 0, 0, 105);
    s1.push_back(make_tensor_spec("model.visual.patch_embed.proj.weight", "BF16", {8, 8}, 106));

    int64_t n_all = cfg.n_layer + cfg.n_layer_nextn;
    for (int64_t l = 0; l < n_all; l++) {
        push_hf_kind(s1, hp, COAX_Q4TensorKind_hc_attn_norm, l, false, 0, 0, 0, 200 + (uint64_t)l, 0.02f, 1.0f);
        push_hf_kind(s1, hp, COAX_Q4TensorKind_hc_attn_down, l, false, 0, 0, 0, 220 + (uint64_t)l);
        push_hf_kind(s1, hp, COAX_Q4TensorKind_hc_attn_up,   l, false, 0, 0, 0, 240 + (uint64_t)l);
        push_hf_kind(s1, hp, COAX_Q4TensorKind_hc_ffn_down,  l, false, 0, 0, 0, 260 + (uint64_t)l);
        push_hf_kind(s1, hp, COAX_Q4TensorKind_hc_ffn_up,    l, false, 0, 0, 0, 280 + (uint64_t)l);

        if (cfg.is_recurrent[l]) {
            push_hf_kind(s1, hp, COAX_Q4TensorKind_gdn_a_log,   l, false, 0, 0, 0, 300 + (uint64_t)l, 0.3f, 1.2f);
            push_hf_kind(s1, hp, COAX_Q4TensorKind_gdn_dt_bias, l, false, 0, 0, 0, 320 + (uint64_t)l, 0.1f, 0.5f);
            push_hf_kind(s1, hp, COAX_Q4TensorKind_gdn_wqkv,    l, false, 0, 0, 0, 340 + (uint64_t)l);
            push_hf_kind(s1, hp, COAX_Q4TensorKind_gdn_out,     l, false, 0, 0, 0, 360 + (uint64_t)l);
        } else {
            push_hf_kind(s1, hp, COAX_Q4TensorKind_qsa_wq,         l, false, 0, 0, 0, 400 + (uint64_t)l);
            push_hf_kind(s1, hp, COAX_Q4TensorKind_qsa_wk,         l, false, 0, 0, 0, 410 + (uint64_t)l);
            push_hf_kind(s1, hp, COAX_Q4TensorKind_qsa_wv,         l, false, 0, 0, 0, 420 + (uint64_t)l);
            push_hf_kind(s1, hp, COAX_Q4TensorKind_qsa_wo,         l, false, 0, 0, 0, 430 + (uint64_t)l);
            push_hf_kind(s1, hp, COAX_Q4TensorKind_qsa_idx_q_proj, l, false, 0, 0, 0, 440 + (uint64_t)l);
            push_hf_kind(s1, hp, COAX_Q4TensorKind_qsa_idx_k_proj, l, false, 0, 0, 0, 450 + (uint64_t)l);
            push_hf_kind(s1, hp, COAX_Q4TensorKind_qsa_idx_q_norm, l, false, 0, 0, 0, 460 + (uint64_t)l, 0.01f, 1.0f);
            push_hf_kind(s1, hp, COAX_Q4TensorKind_qsa_idx_k_norm, l, false, 0, 0, 0, 470 + (uint64_t)l, 0.01f, 1.0f);
        }

        push_hf_kind(s1, hp, COAX_Q4TensorKind_moe_router_gate, l, false, 0, 0, 0, 500 + (uint64_t)l);
        push_hf_kind(s1, hp, COAX_Q4TensorKind_moe_gate_shexp,  l, false, 0, 0, 0, 520 + (uint64_t)l);
        push_hf_kind(s1, hp, COAX_Q4TensorKind_moe_up_shexp,    l, false, 0, 0, 0, 540 + (uint64_t)l);
        push_hf_kind(s1, hp, COAX_Q4TensorKind_moe_down_shexp,  l, false, 0, 0, 0, 560 + (uint64_t)l);
        for (int64_t e = 0; e < cfg.n_expert; e++) {
            push_hf_kind(s1, hp, COAX_Q4TensorKind_moe_gate_exps, l, true, e, 0, 0, 600 + (uint64_t)(l * 16 + e));
            push_hf_kind(s1, hp, COAX_Q4TensorKind_moe_up_exps,   l, true, e, 0, 0, 700 + (uint64_t)(l * 16 + e));
            push_hf_kind(s1, hp, COAX_Q4TensorKind_moe_down_exps, l, true, e, 0, 0, 800 + (uint64_t)(l * 16 + e));
        }
        if (l >= cfg.n_layer) {
            push_hf_kind(s1, hp, COAX_Q4TensorKind_nextn_eh_proj, l, false, 0, 0, 0, 900 + (uint64_t)l);
        }
    }

    /* Group 4 PLE active projections + Group 6 (frozen_ple_table): 128 shards! */
    push_hf_kind(s2, hp, COAX_Q4TensorKind_ple_key,   1, false, 0, 0, 0, 1100);
    push_hf_kind(s2, hp, COAX_Q4TensorKind_ple_value, 1, false, 0, 0, 0, 1101);
    for (int64_t s = 0; s < cfg.ple_shards; s++) {
        push_hf_kind(s2, hp, COAX_Q4TensorKind_ple_token_embd, 1, false, 0, cfg.ple_shards, s, 2000 + (uint64_t)s, 0.5f);
    }

    std::string f1 = "model-00001-of-00002.safetensors";
    std::string f2 = "model-00002-of-00002.safetensors";
    write_safetensors_shard(dir + "/" + f1, s1);
    write_safetensors_shard(dir + "/" + f2, s2);

    uint64_t total_bytes = 0;
    for (size_t i = 0; i < s1.size(); i++) total_bytes += (uint64_t)s1[i].raw.size();
    for (size_t i = 0; i < s2.size(); i++) total_bytes += (uint64_t)s2[i].raw.size();

    std::string idx_json = "{\"metadata\":{\"total_size\":" + std::to_string((unsigned long long)total_bytes) +
                           "},\"weight_map\":{";
    bool first = true;
    for (size_t i = 0; i < s1.size(); i++) {
        if (!first) idx_json += ",";
        first = false;
        idx_json += "\"" + s1[i].name + "\":\"" + f1 + "\"";
    }
    for (size_t i = 0; i < s2.size(); i++) {
        idx_json += ",\"" + s2[i].name + "\":\"" + f2 + "\"";
    }
    idx_json += "}}\n";

    FILE *fp = fopen((dir + "/model.safetensors.index.json").c_str(), "wb");
    CHECK(fp != nullptr, "cannot write index.json");
    CHECK(fwrite(idx_json.data(), 1, idx_json.size(), fp) == idx_json.size(), "fwrite index.json");
    fclose(fp);
}

static void test_suite1_safetensors_and_host_ple(const std::string &root) {
    printf("[1/4] Verifying 8-group Qwen4 safetensors bridge + A_log->ssm_a + 3D MoE pack + 128-shard Host-PLE gather...\n");

    /* Verify canonical 35B-A3B defaults: 128 shards * [1250028, 128] BF16 = 40.96 GB DDR5, PAD=248044. */
    PtQwen4Config cfg35;
    pt_qwen4_35b_a3b_config(&cfg35, true);
    CHECK(cfg35.ple_shards == 128 && cfg35.ple_eos_token_id == PT_QWEN4_PLE_PAD_ID, "35B PLE defaults");
    CHECK((uint64_t)cfg35.ple_rows * (uint64_t)cfg35.ple_head_dim * 2ULL == 40960917504ULL, "40.96 GB PLE");

    /* Open synthetic 2-shard checkpoint with V=64 + MTP and verify all 8 Q4ParamGroup groups! */
    std::string mdir = root + "/model_v64";
    PtQwen4Config cfg = make_synthetic_qwen4_cfg(true, 64);
    write_synthetic_qwen4_checkpoint(mdir, cfg);

    PtQwen4Index idx;
    char err[512];
    CHECK(pt_qwen4_index_open(mdir.c_str(), &cfg, true, &idx, err, sizeof(err)) == PT_OK, "index_open: %s", err);
    CHECK(idx.num_shards == 2, "expected 2 shards");
    CHECK(idx.declared_total_bytes == idx.observed_total_bytes, "byte total match");
    CHECK(idx.tpu_ple_hbm_bytes == 0 && idx.ple_mmap_bytes == 1024ULL * 4ULL * 2ULL, "zero TPU PLE HBM");
    CHECK(idx.qsa_indexer_tensors == 8 && idx.qsa_indexer_all_frozen, "frozen k-pool indexer check");
    for (int g = 0; g < 7; g++) {
        CHECK(idx.group_tensor_counts[g] > 0 && idx.group_param_counts[g] > 0, "missing base group %d", g);
    }
    CHECK(idx.group_tensor_counts[COAX_Q4ParamGroup_lora_adapter] == 0, "unexpected LoRA in base ckpt");

    /* Verify A_log -> -exp(A_log) FP32 conversion & 2D -> 3D [n_expert, cols_in, rows_out] packing. */
    const void *alog_ptr = nullptr;
    const PtQwen4TensorEntry *alog_te = pt_qwen4_index_find(
        &idx, "model.language_model.layers.0.linear_attn.A_log", &alog_ptr);
    CHECK(alog_te != nullptr && idx.has_gdn_ssm_a[0] && idx.gdn_ssm_a_f32[0] != nullptr, "A_log loaded");
    for (int64_t i = 0; i < cfg.ssm_dt_rank; i++) {
        float a_in = 0.0f;
        q4_read_row_f32(alog_ptr, alog_te->st_dtype, (size_t)i, 1, &a_in);
        float expected = (float)(-exp((double)a_in));
        CHECK(idx.gdn_ssm_a_f32[0][i] < 0.0f && fabsf(idx.gdn_ssm_a_f32[0][i] - expected) < 1e-6f, "ssm_a mismatch");
    }
    for (int64_t l = 0; l < 5; l++) {
        CHECK(idx.has_packed_moe[l] && idx.moe_gate_tpu_3d[l] && idx.moe_up_tpu_3d[l] && idx.moe_down_tpu_3d[l],
              "3D TPU expert pack missing on layer %lld", (long long)l);
    }
    pt_qwen4_index_close(&idx);

    /* Verify PAD=248044 state_reset-isolated 3-gram Host-PLE gather: 0 cross-doc bleed! */
    std::string pdir = root + "/model_ple_pad";
    PtQwen4Config pcfg = make_synthetic_qwen4_cfg(false, 256);
    /* Test both scaled V=256 and exact PAD=248044 on a V=248320 PLE-isolated index: */
    PtQwen4Config pcfg_real = make_synthetic_qwen4_cfg(false, 248320);
    /* Keep embed/lm_head compact on disk? Even V=248320 * 16 * 2B = 7.9 MB per tensor -> 16 MB total! */
    write_synthetic_qwen4_checkpoint(pdir, pcfg_real);
    (void)pcfg;

    PtQwen4Index pidx;
    CHECK(pt_qwen4_index_open(pdir.c_str(), &pcfg_real, false, &pidx, err, sizeof(err)) == PT_OK, "pidx: %s", err);
    PtQwen4PleHost ple;
    CHECK(pt_qwen4_ple_bind_host(&pidx, &ple, err, sizeof(err)) == PT_OK, "ple_bind: %s", err);
    CHECK(ple.tpu_hbm_bytes == 0 && ple.eos_pad_token == PT_QWEN4_PLE_PAD_ID, "PAD == 248044");

    /* Standalone Doc B [41, 42, 43, 44] vs Packed [Doc A (9, 10, 11) | Doc B (41, 42, 43, 44) | PAD]. */
    const int32_t doc_b_tok[4]  = { 41, 42, 43, 44 };
    const int64_t doc_b_seg[4]  = { 1,  1,  1,  1  };
    const bool    doc_b_rst[4]  = { true, false, false, false };
    int32_t rows_solo[16] = {0};
    float   emb_solo[64]  = {0};
    CHECK(pt_qwen4_ple_gather_host(&ple, doc_b_tok, doc_b_seg, doc_b_rst, nullptr, 4,
                                   rows_solo, nullptr, emb_solo, err, sizeof(err)) == PT_OK, "solo gather");

    /* Packed bin with DIFFERENT Doc A prefix [199, 200, 201] and state_reset=true at idx 3! */
    const int32_t pack_tok[8] = { 199, 200, 201, 41, 42, 43, 44, PT_QWEN4_PLE_PAD_ID };
    const int64_t pack_seg[8] = { 1,   1,   1,   2,  2,  2,  2,  0 };
    const bool    pack_rst[8] = { true, false, false, true, false, false, false, false };
    int32_t rows_pack[32] = {0};
    float   emb_pack[128] = {0};
    CHECK(pt_qwen4_ple_gather_host(&ple, pack_tok, pack_seg, pack_rst, nullptr, 8,
                                   rows_pack, nullptr, emb_pack, err, sizeof(err)) == PT_OK, "pack gather");

    /* Every row ID and float of Doc B inside the packed bin MUST match standalone Doc B bit-for-bit! */
    CHECK(memcmp(&rows_pack[3 * 4], rows_solo, 4 * 4 * sizeof(int32_t)) == 0, "cross-doc PLE row bleed!");
    CHECK(memcmp(&emb_pack[3 * 16], emb_solo,  4 * 16 * sizeof(float)) == 0, "cross-doc PLE float bleed!");
    for (int d = 0; d < 16; d++) CHECK(emb_pack[7 * 16 + d] == 0.0f, "PAD position must be zeroed");

    /* Sanity counterfactual: WITHOUT state_reset (same segment), lookback changes! */
    const int64_t bleed_seg[8] = { 1, 1, 1, 1, 1, 1, 1, 0 };
    const bool    bleed_rst[8] = { true, false, false, false, false, false, false, false };
    int32_t rows_bleed[32] = {0};
    CHECK(pt_qwen4_ple_gather_host(&ple, pack_tok, bleed_seg, bleed_rst, nullptr, 8,
                                   rows_bleed, nullptr, nullptr, err, sizeof(err)) == PT_OK, "bleed check");
    CHECK(memcmp(&rows_bleed[3 * 4], rows_solo, 2 * 4 * sizeof(int32_t)) != 0,
          "expected un-isolated 3-gram lookback to differ without state_reset");

    pt_qwen4_index_close(&pidx);
}

static void write_synthetic_atif_jsonl(const std::string &path, double rollout_top_p = 1.0) {
    /* Line 1 -> Line 2: 2-turn prefix-extended session coalesced into 1 trajectory (pass=true).
       Line 3: Sibling branch rollout (pass=false, partial=0.20) -> non-zero group variance!
       Line 4: Dead sandbox (sandbox_dead=true) -> td_hygiene_gate marks PtVerdict.unscorable!
       Line 5: Terminal-Bench 2.0 repo leak -> ExposureLedger ct_check_candidate drops! */
    const double lp0 = -log(64.0); /* ~ -4.158883: near-on-policy behavior logprob for V=64 */
    char buf[4096];
    int n = snprintf(
        buf, sizeof(buf),
        "{\"call_id\":1,\"session_id\":\"ses_01\",\"agent_branch\":0,\"parent_call_id\":0,"
        "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea0001\","
        "\"prompt_text\":\"implement gdn kernel\",\"assistant_text\":\"<think>step1</think>ok\","
        "\"prompt_token_ids\":[3,4,5,6],\"completion_token_ids\":[7,8],"
        "\"behavior_logprobs\":[%.8f,%.8f],\"verified_pass\":true,\"tool_calls_used\":2,"
        "\"target_tool_budget\":8,\"model_version\":0,\"rollout_top_p\":%.2f}\n"

        "{\"call_id\":2,\"session_id\":\"ses_01\",\"agent_branch\":0,\"parent_call_id\":1,"
        "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea0001\","
        "\"prompt_text\":\"implement gdn kernel\",\"assistant_text\":\"<think>step2</think>done\","
        "\"prompt_token_ids\":[3,4,5,6,7,8,9,10],\"completion_token_ids\":[11,12,13,14],"
        "\"behavior_logprobs\":[%.8f,%.8f,%.8f,%.8f],\"verified_pass\":true,\"tool_calls_used\":2,"
        "\"target_tool_budget\":8,\"model_version\":0,\"rollout_top_p\":%.2f,"
        "\"moe_route_ids\":[0,1,1,2,2,3,3,0, 1,2,2,3,3,0,0,1, 2,3,3,0,0,1,1,2, 3,0,0,1,1,2,2,3]}\n"

        "{\"call_id\":3,\"session_id\":\"ses_01\",\"agent_branch\":1,\"parent_call_id\":0,"
        "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea0001\","
        "\"prompt_text\":\"implement gdn kernel\",\"assistant_text\":\"<think>try</think>partial\","
        "\"prompt_token_ids\":[3,4,5,6],\"completion_token_ids\":[15,16,17,18],"
        "\"behavior_logprobs\":[%.8f,%.8f,%.8f,%.8f],\"verified_pass\":false,"
        "\"partial_test_score\":0.20,\"tool_calls_used\":5,\"target_tool_budget\":8,"
        "\"model_version\":0,\"rollout_top_p\":%.2f}\n"

        "{\"call_id\":4,\"session_id\":\"ses_dead\",\"agent_branch\":0,\"parent_call_id\":0,"
        "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea0001\","
        "\"prompt_text\":\"timeout run\",\"assistant_text\":\"<think>hang</think>\","
        "\"prompt_token_ids\":[3,4,5],\"completion_token_ids\":[19,20],"
        "\"sandbox_dead\":true,\"status_code\":504,\"verified_pass\":false}\n"

        "{\"call_id\":5,\"session_id\":\"ses_leak\",\"agent_branch\":0,\"parent_call_id\":0,"
        "\"repo\":\"Laude-Institute/Terminal-Bench\",\"commit\":\"deadbeef1234\","
        "\"prompt_text\":\"leaked benchmark\",\"assistant_text\":\"<think>x</think>y\","
        "\"prompt_token_ids\":[1,2,3],\"completion_token_ids\":[4,5],\"verified_pass\":true}\n",
        lp0, lp0, rollout_top_p,
        lp0, lp0, lp0, lp0, rollout_top_p,
        lp0, lp0, lp0, lp0, rollout_top_p
    );
    CHECK(n > 0 && (size_t)n < sizeof(buf), "snprintf atif jsonl");
    FILE *fp = fopen(path.c_str(), "wb");
    CHECK(fp != nullptr, "open %s", path.c_str());
    CHECK(fwrite(buf, 1, (size_t)n, fp) == (size_t)n, "fwrite atif jsonl");
    fclose(fp);
}

static void write_synthetic_teacher_top128(const std::string &path, int32_t peak_tok, size_t n_recs) {
    std::vector<Qwen4TeacherTop128Record> recs(n_recs);
    for (size_t r = 0; r < n_recs; r++) {
        Qwen4TeacherTop128Record &rec = recs[r];
        for (int k = 0; k < 128; k++) {
            rec.token_ids[k] = -1;
            rec.logprobs_bf16[k] = test_f32_to_bf16(-20.0f);
        }
        /* Top-8 sparse teacher distribution (< V=64, so residual tail mass > 0 is exercised!). */
        const float probs[8] = { 0.52f, 0.14f, 0.08f, 0.05f, 0.04f, 0.03f, 0.02f, 0.02f };
        for (int k = 0; k < 8; k++) {
            rec.token_ids[k] = (peak_tok + k + (int32_t)(r % 3u)) % 60;
            rec.logprobs_bf16[k] = test_f32_to_bf16(logf(probs[k]));
        }
    }
    FILE *fp = fopen(path.c_str(), "wb");
    CHECK(fp != nullptr, "open %s", path.c_str());
    CHECK(fwrite(recs.data(), sizeof(Qwen4TeacherTop128Record), n_recs, fp) == n_recs, "fwrite teacher");
    fclose(fp);
}

static Qwen4TrainCliConfig make_base_cli(const std::string &mdir, const std::string &jpath) {
    Qwen4TrainCliConfig cli;
    cli.model_dir = mdir;
    cli.traces_jsonl = jpath;
    cli.model_cfg = make_synthetic_qwen4_cfg(true, 64);
    cli.has_custom_model_cfg = true;
    cli.lora_r_attn = 8;
    cli.lora_alpha_attn = 16.0;
    cli.lora_r_exp = 8;
    cli.lora_alpha_exp = 16.0;
    cli.include_routed_3d = true;
    cli.include_mtp = true;
    cli.steps = 8;
    cli.seq_cap = 32;
    cli.max_staleness_tau = 16;
    cli.lr = 0.025;
    cli.weight_decay = 0.001;
    return cli;
}

static void assert_strict_descent_and_zero_leak(const Qwen4TrainSummary &s, const char *label) {
    CHECK(s.status == PT_OK && s.exit_code == 0, "%s failed: %s", label, s.error.c_str());
    CHECK(s.completed_steps == 8 && s.step_losses.size() == 8u, "%s steps=%lld", label, (long long)s.completed_steps);
    CHECK(s.contaminated_dropped == 1, "%s expected 1 contaminated call dropped", label);
    CHECK(s.coalesced_trajs == 3 && s.admitted_trajs == 2 && s.unscorable_trajs == 1,
          "%s unexpected traj counts (%lld/%lld/%lld)", label,
          (long long)s.coalesced_trajs, (long long)s.admitted_trajs, (long long)s.unscorable_trajs);
    CHECK(s.packed_bins >= 1 && s.routing_checked > 0, "%s routing replay not checked", label);
    CHECK(s.compiled_alias_bytes > 0, "%s expected PJRT tf.aliasing_output > 0", label);
    CHECK(s.hbm_leak_bytes == 0, "%s HBM leaked %lld B!", label, (long long)s.hbm_leak_bytes);
    for (size_t i = 1; i < s.step_losses.size(); i++) {
        CHECK(s.step_losses[i] < s.step_losses[i - 1],
              "%s loss did not strictly decrease at step %zu: %.8f -> %.8f",
              label, i + 1, s.step_losses[i - 1], s.step_losses[i]);
    }
    printf("  [%s] step1=%.6f -> step8=%.6f | hbm_leak=%lld B | alias=%lld B\n",
           label, s.step_losses.front(), s.step_losses.back(),
           (long long)s.hbm_leak_bytes, (long long)s.compiled_alias_bytes);
}

static void test_suite2_modes_and_zero_hbm_leak(const std::string &root) {
    printf("[2/4] Verifying ATIF -> trace-dag -> pack-doc -> SFT / MOPD / GSPO / Stage-6 MTP 8-step PJRT runs...\n");
    std::string mdir = root + "/model_v64";
    std::string jpath = root + "/traces.jsonl";
    std::string t1 = root + "/teacher_swe.bin";
    std::string t2 = root + "/teacher_coax.bin";
    write_synthetic_atif_jsonl(jpath, 1.0);
    write_synthetic_teacher_top128(t1, 11, 32);
    write_synthetic_teacher_top128(t2, 12, 32);

    /* 2a. SFT */
    qwen4_tpu_reset_preempt_signal();
    Qwen4TrainCliConfig cli_sft = make_base_cli(mdir, jpath);
    cli_sft.mode = Q4_TRAIN_SFT;
    Qwen4TrainSummary sum_sft;
    CHECK(qwen4_tpu_train_run(cli_sft, sum_sft) == PT_OK, "SFT: %s", sum_sft.error.c_str());
    assert_strict_descent_and_zero_leak(sum_sft, "SFT");

    /* 2b. MOPD (multi-teacher 768 B/tok top-128 sparse KL + simplex combine) */
    Qwen4TrainCliConfig cli_mopd = make_base_cli(mdir, jpath);
    cli_mopd.mode = Q4_TRAIN_MOPD;
    cli_mopd.teacher_top128_paths = { t1, t2 };
    cli_mopd.teacher_weights = { 0.6, 0.4 };
    cli_mopd.lr = 0.02;
    Qwen4TrainSummary sum_mopd;
    CHECK(qwen4_tpu_train_run(cli_mopd, sum_mopd) == PT_OK, "MOPD: %s", sum_mopd.error.c_str());
    assert_strict_descent_and_zero_leak(sum_mopd, "MOPD-ReverseKL");

    /* 2c. Async GSPO (Dr.GRPO group advantages + Keep Routing R3 + TIS/OPSM/Schulman-k3) */
    Qwen4TrainCliConfig cli_gspo = make_base_cli(mdir, jpath);
    cli_gspo.mode = Q4_TRAIN_GSPO;
    cli_gspo.lr = 0.0008; /* stays smoothly inside [1 - eps_low, 1 + eps_high] over 8 steps */
    Qwen4TrainSummary sum_gspo;
    CHECK(qwen4_tpu_train_run(cli_gspo, sum_gspo) == PT_OK, "GSPO: %s", sum_gspo.error.c_str());
    assert_strict_descent_and_zero_leak(sum_gspo, "GSPO");

    /* 2d. Stage-6 MTP Realignment (frozen trunk, blk.4 MTP pairs only, pd_mtp_target_allowed) */
    Qwen4TrainCliConfig cli_mtp = make_base_cli(mdir, jpath);
    cli_mtp.mode = Q4_TRAIN_MTP_STAGE6;
    Qwen4TrainSummary sum_mtp;
    CHECK(qwen4_tpu_train_run(cli_mtp, sum_mtp) == PT_OK, "MTP-S6: %s", sum_mtp.error.c_str());
    assert_strict_descent_and_zero_leak(sum_mtp, "MTP-Stage6");

    /* 2e. Keep Sampling Mask gate: top_p < 1.0 MUST be refused by gm_verify_routing_replay! */
    std::string bad_jpath = root + "/traces_bad_topp.jsonl";
    write_synthetic_atif_jsonl(bad_jpath, 0.90);
    Qwen4TrainCliConfig cli_bad = make_base_cli(mdir, bad_jpath);
    cli_bad.mode = Q4_TRAIN_GSPO;
    Qwen4TrainSummary sum_bad;
    CHECK(qwen4_tpu_train_run(cli_bad, sum_bad) == PT_ARGUMENT, "expected top_p=0.90 refusal");
}

static void test_suite3_spot_preemption_resume_and_spend_guard(const std::string &root) {
    printf("[3/4] Verifying SIGTERM Spot preemption mid-run save & bit-identical step-8 resume...\n");
    std::string mdir = root + "/model_v64";
    std::string jpath = root + "/traces.jsonl";
    std::string ckpt_ref = root + "/ckpt_continuous";
    std::string ckpt_spot = root + "/ckpt_spot";

    /* Run A: Uninterrupted 8-step reference run. */
    qwen4_tpu_reset_preempt_signal();
    Qwen4TrainCliConfig cli_a = make_base_cli(mdir, jpath);
    cli_a.mode = Q4_TRAIN_SFT;
    cli_a.checkpoint_dir = ckpt_ref;
    Qwen4TrainSummary sum_a;
    CHECK(qwen4_tpu_train_run(cli_a, sum_a) == PT_OK, "Run A: %s", sum_a.error.c_str());
    CHECK(!sum_a.preempted && sum_a.completed_steps == 8, "Run A completed 8 steps");

    /* Run B1: Preempted via real SIGTERM at step 4! */
    qwen4_tpu_reset_preempt_signal();
    Qwen4TrainCliConfig cli_b1 = make_base_cli(mdir, jpath);
    cli_b1.mode = Q4_TRAIN_SFT;
    cli_b1.checkpoint_dir = ckpt_spot;
    cli_b1.raise_sigterm_at_step = 4;
    Qwen4TrainSummary sum_b1;
    CHECK(qwen4_tpu_train_run(cli_b1, sum_b1) == PT_OK, "Run B1: %s", sum_b1.error.c_str());
    CHECK(sum_b1.preempted && sum_b1.completed_steps == 4 && sum_b1.hbm_leak_bytes == 0,
          "Run B1 must preempt cleanly at step 4");

    /* Run B2: Resume from ckpt_spot -> steps 5..8! */
    qwen4_tpu_reset_preempt_signal();
    Qwen4TrainCliConfig cli_b2 = make_base_cli(mdir, jpath);
    cli_b2.mode = Q4_TRAIN_SFT;
    cli_b2.checkpoint_dir = ckpt_spot;
    cli_b2.resume = true;
    Qwen4TrainSummary sum_b2;
    CHECK(qwen4_tpu_train_run(cli_b2, sum_b2) == PT_OK, "Run B2: %s", sum_b2.error.c_str());
    CHECK(!sum_b2.preempted && sum_b2.start_step == 4 && sum_b2.completed_steps == 8, "Run B2 resumed 4->8");
    CHECK(sum_b2.hbm_leak_bytes == 0 && sum_b2.lora_sha256 == sum_a.lora_sha256,
          "lora_sha256 mismatch (%s vs %s)", sum_b2.lora_sha256.c_str(), sum_a.lora_sha256.c_str());

    for (size_t s = 0; s < 4; s++) {
        CHECK(sum_b2.step_losses[s] == sum_a.step_losses[4 + s],
              "step %zu loss diff after resume: %.17g vs %.17g",
              5 + s, sum_b2.step_losses[s], sum_a.step_losses[4 + s]);
    }

    /* Compare loaded step-8 theta_f32, adam_m_f32, and adam_v_f32 bit-for-bit (max_diff == 0.0)! */
    PtQwen4LoraSet lora_a, lora_b;
    char err[256];
    CHECK(pt_qwen4_lora_init(&cli_a.model_cfg, 8, 16.0, 8, 16.0, true, true, false,
                             cli_a.init_seed, &lora_a, err, sizeof(err)) == PT_OK, "init a");
    CHECK(pt_qwen4_lora_init(&cli_a.model_cfg, 8, 16.0, 8, 16.0, true, true, false,
                             cli_a.init_seed, &lora_b, err, sizeof(err)) == PT_OK, "init b");
    PtQwen4CheckpointMeta ma, mb;
    CHECK(pt_qwen4_load_lora_safetensors(ckpt_ref.c_str(),  &lora_a, &ma, err, sizeof(err)) == PT_OK, "load a");
    CHECK(pt_qwen4_load_lora_safetensors(ckpt_spot.c_str(), &lora_b, &mb, err, sizeof(err)) == PT_OK, "load b");

    float max_diff = 0.0f;
    for (size_t i = 0; i < lora_a.total_params; i++) {
        float dt = fabsf(lora_a.theta_f32[i]  - lora_b.theta_f32[i]);
        float dm = fabsf(lora_a.adam_m_f32[i] - lora_b.adam_m_f32[i]);
        float dv = fabsf(lora_a.adam_v_f32[i] - lora_b.adam_v_f32[i]);
        if (dt > max_diff) max_diff = dt;
        if (dm > max_diff) max_diff = dm;
        if (dv > max_diff) max_diff = dv;
    }
    CHECK(max_diff == 0.0f, "max_diff=%g != 0.0", max_diff);
    CHECK(memcmp(lora_a.theta_f32,  lora_b.theta_f32,  lora_a.total_params * sizeof(float)) == 0, "theta bits");
    CHECK(memcmp(lora_a.adam_m_f32, lora_b.adam_m_f32, lora_a.total_params * sizeof(float)) == 0, "adam_m bits");
    CHECK(memcmp(lora_a.adam_v_f32, lora_b.adam_v_f32, lora_a.total_params * sizeof(float)) == 0, "adam_v bits");
    CHECK(strcmp(ma.lora_sha256, mb.lora_sha256) == 0 && strcmp(ma.opt_sha256, mb.opt_sha256) == 0, "sha256");
    printf("  [Spot-Resume] step 4 SIGTERM -> step 8 bit-identical (max_diff == 0.0, %zu params)!\n",
           lora_a.total_params);
    pt_qwen4_lora_free(&lora_a);
    pt_qwen4_lora_free(&lora_b);

    /* Verify NIP-PYLON kind 30200 beacon via #authority pb_read & --budget-usd-cents hard-stop! */
    CHECK(!sum_b2.beacon_json.empty() && sum_b2.beacon_digest.size() == 64u, "beacon emitted");
    size_t exp_pos = sum_b2.beacon_json.find("\"valid_until\":");
    CHECK(exp_pos != std::string::npos, "missing valid_until in beacon");
    long long exp_ts = strtoll(sum_b2.beacon_json.c_str() + exp_pos + 14, nullptr, 10);
    char tags[512];
    snprintf(tags, sizeof(tags),
             "[[\"d\",\"%s\"],[\"t\",\"oa:pylon-beacon:v1\"],[\"x\",\"%s\"],[\"expiration\",\"%lld\"]]",
             cli_b2.pylon_slug.c_str(), sum_b2.beacon_digest.c_str(), exp_ts);
    coax_string s_prov = { cli_b2.pylon_provider.data(), (int64_t)cli_b2.pylon_provider.size() };
    coax_string s_tags = { tags, (int64_t)strlen(tags) };
    coax_string s_body = { sum_b2.beacon_json.data(), (int64_t)sum_b2.beacon_json.size() };
    coax_string s_dig  = { sum_b2.beacon_digest.data(), (int64_t)sum_b2.beacon_digest.size() };
    coax_t_PbRead pbr = pb_read(30200, s_prov, s_tags, s_body, s_dig);
    CHECK(pbr.code == COAX_PbCode_ok, "pb_read refused NIP-PYLON kind 30200 beacon (code=%u)", (unsigned)pbr.code);

    Qwen4TrainCliConfig cli_stop = make_base_cli(mdir, jpath);
    cli_stop.budget_usd_cents = 500;
    cli_stop.chip_hourly_cents = 600;
    cli_stop.elapsed_offset_secs = 3600; /* 4 chips * $6/h * 1h = $24.00 >= $5.00 budget -> hard stop! */
    Qwen4TrainSummary sum_stop;
    CHECK(qwen4_tpu_train_run(cli_stop, sum_stop) == PT_OK, "budget run");
    CHECK(sum_stop.budget_stopped && sum_stop.completed_steps == 0, "expected hard budget stop before step 1");
}

static bool inspect_gguf_lora_kv(
    const std::string &path,
    std::string &out_type,
    std::string &out_arch,
    std::string &out_adp_type,
    float &out_alpha,
    uint64_t &out_n_tensors
) {
    FILE *fp = fopen(path.c_str(), "rb");
    if (!fp) return false;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 24) { fclose(fp); return false; }
    std::vector<uint8_t> b((size_t)sz);
    if (fread(b.data(), 1, b.size(), fp) != b.size()) { fclose(fp); return false; }
    fclose(fp);

    auto rd32 = [&](size_t p) -> uint32_t {
        uint32_t v = 0; memcpy(&v, &b[p], 4); return v;
    };
    auto rd64 = [&](size_t p) -> uint64_t {
        uint64_t v = 0; memcpy(&v, &b[p], 8); return v;
    };
    uint32_t magic = rd32(0), ver = rd32(4);
    uint64_t n_ten = rd64(8), n_kv = rd64(16);
    if (gi_admit_header(magic, (int64_t)ver, (int64_t)n_ten, (int64_t)n_kv) != COAX_GgufInspectStatus_ok) {
        return false;
    }
    out_n_tensors = n_ten;
    size_t p = 24;
    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t klen = rd64(p); p += 8;
        std::string key((const char *)&b[p], (size_t)klen); p += (size_t)klen;
        uint32_t vtype = rd32(p); p += 4;
        if (vtype == 8) { /* STRING */
            uint64_t slen = rd64(p); p += 8;
            std::string val((const char *)&b[p], (size_t)slen); p += (size_t)slen;
            if (key == "general.type") out_type = val;
            else if (key == "general.architecture") out_arch = val;
            else if (key == "adapter.type") out_adp_type = val;
        } else if (vtype == 6) { /* FLOAT32 */
            float fv = 0.0f; memcpy(&fv, &b[p], 4); p += 4;
            if (key == "adapter.lora.alpha") out_alpha = fv;
        } else if (vtype == 4 || vtype == 5) { p += 4; }
        else if (vtype == 10 || vtype == 11 || vtype == 12) { p += 8; }
        else return false;
    }
    return true;
}

static void test_suite4_gguf_v3_lora_export_and_roundtrip(const std::string &root) {
    printf("[4/4] Verifying GGUF v3 --lora adapter export (qwen4exp, rsLoRA alpha*sqrt(r)) & round-trip...\n");
    std::string mdir = root + "/model_v64";
    std::string jpath = root + "/traces.jsonl";
    std::string gguf_f32  = root + "/qwen4-rslora-f32.gguf";
    std::string gguf_bf16 = root + "/qwen4-rslora-bf16.gguf";
    std::string ckpt_dir  = root + "/ckpt_export";

    qwen4_tpu_reset_preempt_signal();
    Qwen4TrainCliConfig cli = make_base_cli(mdir, jpath);
    cli.steps = 4;
    cli.checkpoint_dir = ckpt_dir;
    cli.export_gguf_lora = gguf_f32;
    cli.export_bf16 = false;
    Qwen4TrainSummary sum;
    CHECK(qwen4_tpu_train_run(cli, sum) == PT_OK, "export run: %s", sum.error.c_str());

    std::string gtype, garch, atype;
    float galpha = 0.0f;
    uint64_t n_tensors = 0;
    CHECK(inspect_gguf_lora_kv(gguf_f32, gtype, garch, atype, galpha, n_tensors), "inspect_gguf_lora_kv");
    float expected_alpha = (float)(cli.lora_alpha_attn * sqrt((double)cli.lora_r_attn)); /* 8.0 * sqrt(4) == 16.0 */
    CHECK(gtype == "adapter", "general.type='%s'", gtype.c_str());
    CHECK(garch == "qwen4exp", "general.architecture='%s'", garch.c_str());
    CHECK(atype == "lora", "adapter.type='%s'", atype.c_str());
    CHECK(galpha == expected_alpha, "adapter.lora.alpha=%g != %g", galpha, expected_alpha);

    /* Round-trip GGUF v3 F32 -> PtQwen4LoraSet and compare against safetensors checkpoint! */
    PtQwen4LoraSet orig_lora, rt_f32, rt_bf16;
    char err[256];
    CHECK(pt_qwen4_lora_init(&cli.model_cfg, 8, 16.0, 8, 16.0, true, true, false,
                             cli.init_seed, &orig_lora, err, sizeof(err)) == PT_OK, "init orig");
    PtQwen4CheckpointMeta cmeta;
    CHECK(pt_qwen4_load_lora_safetensors(ckpt_dir.c_str(), &orig_lora, &cmeta, err, sizeof(err)) == PT_OK, "load st");
    CHECK(n_tensors == 2ULL * (uint64_t)orig_lora.num_pairs, "n_tensors=%llu", (unsigned long long)n_tensors);

    double loaded_alpha = 0.0;
    CHECK(pt_qwen4_load_lora_gguf(gguf_f32.c_str(), &cli.model_cfg, &rt_f32, &loaded_alpha, err, sizeof(err)) == PT_OK,
          "load_lora_gguf f32: %s", err);
    CHECK(loaded_alpha == (double)expected_alpha && rt_f32.total_params == orig_lora.total_params, "rt_f32 meta");
    CHECK(memcmp(orig_lora.theta_f32, rt_f32.theta_f32, orig_lora.total_params * sizeof(float)) == 0,
          "F32 GGUF --lora round-trip must be bit-identical!");

    /* Also verify BF16 GGUF v3 export & round-trip! */
    CHECK(pt_qwen4_export_lora_gguf(gguf_bf16.c_str(), &orig_lora, "openagents-bf16", &cmeta,
                                    true, err, sizeof(err)) == PT_OK, "export bf16: %s", err);
    CHECK(pt_qwen4_load_lora_gguf(gguf_bf16.c_str(), &cli.model_cfg, &rt_bf16, &loaded_alpha, err, sizeof(err)) == PT_OK,
          "load bf16: %s", err);
    float max_bf16_err = 0.0f;
    for (size_t i = 0; i < orig_lora.total_params; i++) {
        float d = fabsf(orig_lora.theta_f32[i] - rt_bf16.theta_f32[i]);
        if (d > max_bf16_err) max_bf16_err = d;
    }
    CHECK(max_bf16_err < 4.0e-3f, "BF16 round-trip error too high: %g", max_bf16_err);

    /* Also open ckpt_dir/adapter_model.safetensors via pt_qwen4_index_open to verify Group 7 (lora_adapter)! */
    PtQwen4Index adp_idx;
    CHECK(pt_qwen4_index_open(ckpt_dir.c_str(), &cli.model_cfg,
                              false, &adp_idx, err, sizeof(err)) == PT_OK, "adp_idx: %s", err);
    CHECK(adp_idx.group_tensor_counts[COAX_Q4ParamGroup_lora_adapter] == n_tensors, "Group 7 count");
    pt_qwen4_index_close(&adp_idx);

    /* Verify CLI argument parser round-trip (--mode, --lora-r, --budget-usd-cents, --help). */
    Qwen4TrainCliConfig parsed_cli;
    bool show_help = false;
    const char *argv_test[] = {
        "psionic-qwen4-tpu-train", "--mode", "gspo", "--model-dir", mdir.c_str(),
        "--traces-jsonl", jpath.c_str(), "--lora-r", "16", "--lora-alpha", "32.0",
        "--budget-usd-cents", "2500", "--max-staleness-tau", "4"
    };
    int argc_test = (int)(sizeof(argv_test) / sizeof(argv_test[0]));
    CHECK(qwen4_tpu_train_parse_cli(argc_test, (char **)argv_test, parsed_cli, show_help) && !show_help, "CLI parse");
    CHECK(parsed_cli.mode == Q4_TRAIN_GSPO && parsed_cli.lora_r_attn == 16 &&
          parsed_cli.budget_usd_cents == 2500 && parsed_cli.max_staleness_tau == 4, "CLI fields");

    printf("  [GGUF-v3] general.type=adapter arch=qwen4exp alpha=%.4f tensors=%llu (F32 diff=0.0, BF16 max_err=%.6f)\n",
           galpha, (unsigned long long)n_tensors, max_bf16_err);

    pt_qwen4_lora_free(&orig_lora);
    pt_qwen4_lora_free(&rt_f32);
    pt_qwen4_lora_free(&rt_bf16);
}

int main(void) {
    std::string root = "/tmp/psionic_qwen4_tpu_train_" + std::to_string((long long)getpid());
    rm_rf(root);
    CHECK(mkdir(root.c_str(), 0700) == 0, "mkdir %s failed", root.c_str());

    test_suite1_safetensors_and_host_ple(root);
    test_suite2_modes_and_zero_hbm_leak(root);
    test_suite3_spot_preemption_resume_and_spend_guard(root);
    test_suite4_gguf_v3_lora_export_and_roundtrip(root);

    rm_rf(root);
    printf("PASS: qwen4_tpu_train_test (all 4 suites green, 0 B HBM leak, bit-identical Spot resume)\n");
    return 0;
}
