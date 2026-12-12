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
    printf("[1/6] Verifying 8-group Qwen4 safetensors bridge + A_log->ssm_a + 3D MoE pack + 128-shard Host-PLE gather...\n");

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
    cli.skip_admit = true; /* Suites 2-4 use compact n_embd=16 for exact CPU VJP verification */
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
    printf("[2/6] Verifying ATIF -> trace-dag -> pack-doc -> SFT / MOPD / GSPO / Stage-6 MTP 8-step PJRT runs...\n");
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
    printf("[3/6] Verifying SIGTERM Spot preemption mid-run save & bit-identical step-8 resume...\n");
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
    printf("[4/6] Verifying GGUF v3 --lora adapter export (qwen4exp, rsLoRA alpha*sqrt(r)) & round-trip...\n");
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

struct SparseStDesc {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t nbytes;
};

static SparseStDesc make_sparse_desc(
    const std::string &name,
    const std::string &dtype,
    const std::vector<int64_t> &shape
) {
    SparseStDesc d;
    d.name = name;
    d.dtype = dtype;
    d.shape = shape;
    uint64_t elems = 1;
    for (size_t i = 0; i < shape.size(); i++) elems *= (uint64_t)shape[i];
    uint64_t eb = (dtype == "I64") ? 8ULL : ((dtype == "F32") ? 4ULL : 2ULL);
    d.nbytes = elems * eb;
    return d;
}

static uint64_t write_sparse_safetensors_shard(
    const std::string &path,
    const std::vector<SparseStDesc> &descs
) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < descs.size(); i++) {
        if (i > 0) hdr += ",";
        hdr += "\"" + descs[i].name + "\":{\"dtype\":\"" + descs[i].dtype + "\",\"shape\":[";
        for (size_t k = 0; k < descs[i].shape.size(); k++) {
            if (k > 0) hdr += ",";
            hdr += std::to_string((long long)descs[i].shape[k]);
        }
        uint64_t end = off + descs[i].nbytes;
        hdr += "],\"data_offsets\":[" + std::to_string((unsigned long long)off) + "," +
               std::to_string((unsigned long long)end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((hdr.size() % 8u) != 0u) hdr.push_back(' ');

    int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    CHECK(fd >= 0, "open sparse shard %s failed", path.c_str());
    uint64_t hlen = (uint64_t)hdr.size();
    uint8_t le8[8];
    for (int b = 0; b < 8; b++) le8[b] = (uint8_t)((hlen >> (8 * b)) & 0xffu);
    CHECK(write(fd, le8, 8) == 8, "write header len");
    CHECK(write(fd, hdr.data(), hdr.size()) == (ssize_t)hdr.size(), "write header");
    CHECK(ftruncate(fd, (off_t)(8ULL + hlen + off)) == 0, "ftruncate sparse shard");
    close(fd);
    return off;
}

static StTensorSpec make_i64_spec(const std::string &name, const std::vector<int64_t> &vals) {
    StTensorSpec sp;
    sp.name = name;
    sp.dtype = "I64";
    sp.shape = { (int64_t)vals.size() };
    sp.raw.resize(vals.size() * sizeof(int64_t));
    if (!vals.empty()) memcpy(sp.raw.data(), vals.data(), sp.raw.size());
    return sp;
}

static void write_sparse_33shard_real_35b_index(const std::string &dir) {
    (void)mkdir(dir.c_str(), 0755);
    PtQwen4Config cfg35;
    pt_qwen4_35b_a3b_config(&cfg35, true);
    coax_t_Qwen4Hparams hp = test_cfg_to_hp(cfg35);

    std::vector<SparseStDesc> shards[33];
    auto add_kind = [&](int sidx, coax_t_Q4TensorKind kind, int64_t layer,
                        int64_t ple_shards = 0, int64_t shard_idx = 0) {
        int64_t ps = (ple_shards > 0) ? ple_shards : 1;
        coax_t_Q4HfTensorDesc d = q4_make_hf_desc(
            hp, kind, layer, COAX_Q4HfPrefix_vlm_language_model,
            COAX_Q4PrecisionProfile_bf16_canonical, false, 0, ps, shard_idx, 0, false
        );
        CHECK(d.status == COAX_Q4BridgeStatus_ok, "35B hf_desc kind=%u layer=%lld",
              (unsigned)kind, (long long)layer);
        uint8_t nbuf[256];
        coax_v_u8 nv = { nbuf, 255 };
        int64_t nl = q4_format_hf_name(hp, d, nv);
        CHECK(nl > 0, "35B format_hf_name");
        std::vector<int64_t> sh;
        for (int64_t i = 0; i < d.ndims; i++) sh.push_back(d.dims.e[i]);
        shards[sidx].push_back(make_sparse_desc(std::string((const char *)nbuf, (size_t)nl), "BF16", sh));
    };

    /* Root language_model + untied lm_head + 5D/2D model.visual.* multimodal tower */
    add_kind(0, COAX_Q4TensorKind_tok_embd,       -1);
    add_kind(0, COAX_Q4TensorKind_output_hc_norm, -1);
    add_kind(0, COAX_Q4TensorKind_output_hc_down, -1);
    add_kind(0, COAX_Q4TensorKind_output_hc_up,   -1);
    shards[0].push_back(make_sparse_desc("model.visual.patch_embed.proj.weight", "BF16", {1152, 3, 2, 16, 16}));
    shards[0].push_back(make_sparse_desc("model.visual.pos_embed.weight", "BF16", {2304, 1152}));
    shards[0].push_back(make_sparse_desc("model.visual.blocks.0.attn.qkv.weight", "BF16", {3456, 1152}));
    shards[0].push_back(make_sparse_desc("model.visual.merger.linear_fc1.weight", "BF16", {4608, 4608}));
    add_kind(32, COAX_Q4TensorKind_lm_head, -1);

    /* 40 trunk layers + blk.40 mtp.* using exact upstream fused gate_up_proj + index_qk_proj */
    for (int64_t l = 0; l < 41; l++) {
        int sidx = (l < 40) ? (1 + (int)((l * 19) / 40)) : 32;
        add_kind(sidx, COAX_Q4TensorKind_hc_attn_norm, l);
        add_kind(sidx, COAX_Q4TensorKind_hc_attn_down, l);
        add_kind(sidx, COAX_Q4TensorKind_hc_attn_up,   l);
        add_kind(sidx, COAX_Q4TensorKind_hc_ffn_norm,  l);
        add_kind(sidx, COAX_Q4TensorKind_hc_ffn_down,  l);
        add_kind(sidx, COAX_Q4TensorKind_hc_ffn_up,    l);
        if (cfg35.is_recurrent[l]) {
            add_kind(sidx, COAX_Q4TensorKind_gdn_a_log,      l);
            add_kind(sidx, COAX_Q4TensorKind_gdn_dt_bias,    l);
            add_kind(sidx, COAX_Q4TensorKind_gdn_wqkv_gate,  l);
            add_kind(sidx, COAX_Q4TensorKind_gdn_beta_alpha, l);
            add_kind(sidx, COAX_Q4TensorKind_gdn_conv1d,     l);
            add_kind(sidx, COAX_Q4TensorKind_gdn_norm,       l);
            add_kind(sidx, COAX_Q4TensorKind_gdn_out,        l);
        } else {
            add_kind(sidx, COAX_Q4TensorKind_qsa_wq,          l);
            add_kind(sidx, COAX_Q4TensorKind_qsa_wk,          l);
            add_kind(sidx, COAX_Q4TensorKind_qsa_wv,          l);
            add_kind(sidx, COAX_Q4TensorKind_qsa_wo,          l);
            add_kind(sidx, COAX_Q4TensorKind_qsa_q_norm,      l);
            add_kind(sidx, COAX_Q4TensorKind_qsa_k_norm,      l);
            add_kind(sidx, COAX_Q4TensorKind_qsa_idx_qk_proj, l);
            add_kind(sidx, COAX_Q4TensorKind_qsa_idx_q_norm,  l);
            add_kind(sidx, COAX_Q4TensorKind_qsa_idx_k_norm,  l);
        }
        add_kind(sidx, COAX_Q4TensorKind_moe_router_gate,    l);
        add_kind(sidx, COAX_Q4TensorKind_moe_gate_up_exps,   l);
        add_kind(sidx, COAX_Q4TensorKind_moe_down_exps,      l);
        add_kind(sidx, COAX_Q4TensorKind_moe_shexp_gate_inp, l);
        add_kind(sidx, COAX_Q4TensorKind_moe_gate_shexp,     l);
        add_kind(sidx, COAX_Q4TensorKind_moe_up_shexp,       l);
        add_kind(sidx, COAX_Q4TensorKind_moe_down_shexp,     l);
    }
    /* MTP head norms/projections (mtp.fc_embedding, mtp.fc_hidden, mtp.hyper_connection_mixer.*) */
    add_kind(32, COAX_Q4TensorKind_nextn_enorm,        40);
    add_kind(32, COAX_Q4TensorKind_nextn_hnorm,        40);
    add_kind(32, COAX_Q4TensorKind_nextn_fc_embedding, 40);
    add_kind(32, COAX_Q4TensorKind_nextn_fc_hidden,    40);
    add_kind(32, COAX_Q4TensorKind_nextn_hc_head_norm, 40);
    add_kind(32, COAX_Q4TensorKind_nextn_hc_head_down, 40);
    add_kind(32, COAX_Q4TensorKind_nextn_hc_head_up,   40);

    /* Layer 1 PLE dense projections + 128 BF16 shards + 3 upstream I64 PLE metadata buffers */
    add_kind(20, COAX_Q4TensorKind_ple_key,        1);
    add_kind(20, COAX_Q4TensorKind_ple_value,      1);
    add_kind(20, COAX_Q4TensorKind_ple_conv1d,     1);
    add_kind(20, COAX_Q4TensorKind_ple_norm_key,   1);
    add_kind(20, COAX_Q4TensorKind_ple_norm_query, 1);
    add_kind(20, COAX_Q4TensorKind_ple_norm_conv,  1);
    shards[20].push_back(make_sparse_desc(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.layer_multipliers", "I64", {3}));
    shards[20].push_back(make_sparse_desc(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.ngram_heads_offsets", "I64", {16}));
    shards[20].push_back(make_sparse_desc(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.ngram_heads_vocab_sizes", "I64", {16}));
    for (int64_t s = 0; s < 128; s++) {
        int sidx = 20 + (int)((s * 12) / 128);
        add_kind(sidx, COAX_Q4TensorKind_ple_token_embd, 1, 128, s);
    }

    uint64_t total_bytes = 0;
    std::string wmap;
    for (int i = 0; i < 33; i++) {
        char fname[64];
        snprintf(fname, sizeof(fname), "model-%05d-of-00033.safetensors", i + 1);
        total_bytes += write_sparse_safetensors_shard(dir + "/" + fname, shards[i]);
        for (size_t k = 0; k < shards[i].size(); k++) {
            if (!wmap.empty()) wmap += ",";
            wmap += "\"" + shards[i][k].name + "\":\"" + std::string(fname) + "\"";
        }
    }
    /* Match upstream Qwen/Qwen4-35B-A3B (849378c8) float total_size format (<N>.0)! */
    std::string idx_json = "{\"metadata\":{\"total_size\":" +
                           std::to_string((unsigned long long)total_bytes) +
                           ".0},\"weight_map\":{" + wmap + "}}\n";
    FILE *fp = fopen((dir + "/model.safetensors.index.json").c_str(), "wb");
    CHECK(fp != nullptr, "write 35B index.json");
    CHECK(fwrite(idx_json.data(), 1, idx_json.size(), fp) == idx_json.size(), "fwrite 35B index.json");
    fclose(fp);
}

static void test_suite5_real_upstream_33shard_qwen4_index(const std::string &root) {
    printf("[5/6] Verifying real upstream Qwen/Qwen4-35B-A3B (849378c8) 33-shard index, 5D vision skip, I64 PLE, & fused gate_up_proj...\n");

    /* 5a. Dense scaled 33-shard checkpoint with fused mlp.experts.gate_up_proj, 5D visual, I64 PLE, & .0 total_size */
    std::string dir_scaled = root + "/model_upstream_33s_scaled";
    (void)mkdir(dir_scaled.c_str(), 0755);
    PtQwen4Config cfg = make_synthetic_qwen4_cfg(true, 64);
    coax_t_Qwen4Hparams hp = test_cfg_to_hp(cfg);
    std::vector<StTensorSpec> svec[33];

    push_hf_kind(svec[0], hp, COAX_Q4TensorKind_tok_embd,       -1, false, 0, 0, 0, 501, 0.2f);
    push_hf_kind(svec[0], hp, COAX_Q4TensorKind_output_hc_norm, -1, false, 0, 0, 0, 502, 0.05f, 1.0f);
    push_hf_kind(svec[0], hp, COAX_Q4TensorKind_output_hc_down, -1, false, 0, 0, 0, 503);
    push_hf_kind(svec[0], hp, COAX_Q4TensorKind_output_hc_up,   -1, false, 0, 0, 0, 504);
    svec[0].push_back(make_tensor_spec("model.visual.patch_embed.proj.weight", "BF16", {16, 3, 2, 4, 4}, 505));
    svec[0].push_back(make_tensor_spec("model.visual.blocks.0.attn.qkv.weight", "BF16", {48, 16}, 506));
    svec[0].push_back(make_tensor_spec("model.visual.merger.linear_fc1.weight", "BF16", {32, 32}, 507));
    push_hf_kind(svec[32], hp, COAX_Q4TensorKind_lm_head, -1, false, 0, 0, 0, 508, 0.2f);

    for (int64_t l = 0; l < 5; l++) {
        int si = 1 + (int)l;
        push_hf_kind(svec[si], hp, COAX_Q4TensorKind_hc_attn_norm,     l, false, 0, 0, 0, 600 + (uint64_t)l, 0.02f, 1.0f);
        push_hf_kind(svec[si], hp, COAX_Q4TensorKind_hc_attn_down,     l, false, 0, 0, 0, 610 + (uint64_t)l);
        push_hf_kind(svec[si], hp, COAX_Q4TensorKind_hc_attn_up,       l, false, 0, 0, 0, 620 + (uint64_t)l);
        push_hf_kind(svec[si], hp, COAX_Q4TensorKind_moe_router_gate,  l, false, 0, 0, 0, 630 + (uint64_t)l);
        push_hf_kind(svec[si], hp, COAX_Q4TensorKind_moe_gate_up_exps, l, false, 0, 0, 0, 640 + (uint64_t)l);
        push_hf_kind(svec[si], hp, COAX_Q4TensorKind_moe_down_exps,    l, false, 0, 0, 0, 650 + (uint64_t)l);
        if (cfg.is_recurrent[l]) {
            push_hf_kind(svec[si], hp, COAX_Q4TensorKind_gdn_a_log, l, false, 0, 0, 0, 660 + (uint64_t)l, 0.2f, 1.0f);
        } else {
            push_hf_kind(svec[si], hp, COAX_Q4TensorKind_qsa_wq,          l, false, 0, 0, 0, 670 + (uint64_t)l);
            push_hf_kind(svec[si], hp, COAX_Q4TensorKind_qsa_idx_qk_proj, l, false, 0, 0, 0, 680 + (uint64_t)l);
        }
    }
    push_hf_kind(svec[31], hp, COAX_Q4TensorKind_nextn_fc_embedding, 4, false, 0, 0, 0, 700);
    push_hf_kind(svec[31], hp, COAX_Q4TensorKind_nextn_fc_hidden,    4, false, 0, 0, 0, 701);
    svec[6].push_back(make_i64_spec(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.layer_multipliers", {11, 13, 17}));
    svec[6].push_back(make_i64_spec(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.ngram_heads_offsets", {0, 256, 512, 768}));
    svec[6].push_back(make_i64_spec(
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.ngram_heads_vocab_sizes", {251, 251, 251, 251}));
    for (int64_t s = 0; s < 128; s++) {
        int si = 6 + (int)(s % 25);
        push_hf_kind(svec[si], hp, COAX_Q4TensorKind_ple_token_embd, 1, false, 0, 128, s, 800 + (uint64_t)s, 0.4f);
    }

    uint64_t scaled_bytes = 0;
    std::string wmap;
    for (int i = 0; i < 33; i++) {
        char fname[64];
        snprintf(fname, sizeof(fname), "model-%05d-of-00033.safetensors", i + 1);
        write_safetensors_shard(dir_scaled + "/" + fname, svec[i]);
        for (size_t k = 0; k < svec[i].size(); k++) {
            scaled_bytes += (uint64_t)svec[i][k].raw.size();
            if (!wmap.empty()) wmap += ",";
            wmap += "\"" + svec[i][k].name + "\":\"" + std::string(fname) + "\"";
        }
    }
    std::string idx_json = "{\"metadata\":{\"total_size\":" + std::to_string((unsigned long long)scaled_bytes) +
                           ".0},\"weight_map\":{" + wmap + "}}\n";
    FILE *ifp = fopen((dir_scaled + "/model.safetensors.index.json").c_str(), "wb");
    CHECK(ifp != nullptr && fwrite(idx_json.data(), 1, idx_json.size(), ifp) == idx_json.size(), "write scaled 33s");
    fclose(ifp);

    PtQwen4Index idx33;
    char err[512];
    CHECK(pt_qwen4_index_open(dir_scaled.c_str(), &cfg, true, &idx33, err, sizeof(err)) == PT_OK, "idx33: %s", err);
    CHECK(idx33.num_shards == 33 && idx33.declared_total_bytes == scaled_bytes, "33 shards & .0 total_size");
    CHECK(idx33.tpu_ple_hbm_bytes == 0 && idx33.vision_aux_bytes > 0, "5D visual + I64 PLE skipped cleanly");
    for (int64_t l = 0; l < 5; l++) {
        CHECK(idx33.has_packed_moe[l] && idx33.moe_gate_tpu_3d[l] && idx33.moe_up_tpu_3d[l] && idx33.moe_down_tpu_3d[l],
              "fused gate_up_proj 3D TPU split missing on layer %lld", (long long)l);
    }
    pt_qwen4_index_close(&idx33);

    /* Verify --no-mtp (n_layer_nextn == 0) cleanly skips mtp.* tensors rather than failing bad_layer! */
    PtQwen4Config cfg_nomtp = make_synthetic_qwen4_cfg(false, 64);
    CHECK(pt_qwen4_index_open(dir_scaled.c_str(), &cfg_nomtp, true, &idx33, err, sizeof(err)) == PT_OK,
          "idx33 no-mtp: %s", err);
    CHECK(idx33.group_tensor_counts[COAX_Q4ParamGroup_nextn_mtp] == 0, "mtp.* must be skipped when n_layer_nextn=0");
    pt_qwen4_index_close(&idx33);

    /* 5b. Full 33-shard Qwen/Qwen4-35B-A3B (849378c8) sparse safetensors index (40.96 GB PLE, 5D visual, mtp.*) */
    std::string dir35 = root + "/model_real_35b_33s";
    write_sparse_33shard_real_35b_index(dir35);
    PtQwen4Config cfg35;
    pt_qwen4_35b_a3b_config(&cfg35, true);
    PtQwen4Index idx35;
    CHECK(pt_qwen4_index_open(dir35.c_str(), &cfg35, false, &idx35, err, sizeof(err)) == PT_OK, "idx35: %s", err);
    CHECK(idx35.num_shards == 33 && idx35.tpu_ple_hbm_bytes == 0, "35B 33 shards, 0 PLE HBM");
    CHECK(idx35.ple_mmap_bytes == 40960917504ULL && idx35.vision_aux_bytes > 0, "40.96 GB PLE + visual skip");
    PtQwen4PleHost ple35;
    CHECK(pt_qwen4_ple_bind_host(&idx35, &ple35, err, sizeof(err)) == PT_OK && ple35.tpu_hbm_bytes == 0, "ple35 bind");
    pt_qwen4_index_close(&idx35);
    printf("  [Upstream-33Shard] 33 shards, .0 float total_size, 5D visual skip, I64 PLE, fused gate_up_proj OK!\n");
}

static PtQwen4Config make_mxu128_v6e_cfg(void) {
    PtQwen4Config c;
    memset(&c, 0, sizeof(c));
    c.n_layer = 2;
    c.n_layer_nextn = 0;
    c.context_length = 1024;
    c.n_embd = 128;
    c.n_vocab = 1024;
    c.n_head = 4;
    c.n_head_kv = 2;
    c.key_length = 32;
    c.value_length = 32;
    c.rope_dim = 16;
    c.rope_sections[0] = 2; c.rope_sections[1] = 2; c.rope_sections[2] = 2; c.rope_sections[3] = 2;
    c.n_expert = 8;
    c.n_expert_used = 2;
    c.n_ff_exp = 128;
    c.n_ff_shexp = 128;
    c.ssm_conv_kernel = 4;
    c.ssm_state_size = 16;
    c.ssm_group_count = 2;
    c.ssm_dt_rank = 8;
    c.ssm_inner_size = 128;
    c.hc_count = 2;
    c.hc_lowrank = 128;
    c.indexer_head_count = 2;
    c.indexer_key_length = 16;
    c.indexer_top_k = 8;
    c.full_attention_interval = 2;
    c.is_recurrent[0] = true;  c.compress_ratios[0] = 0;
    c.is_recurrent[1] = false; c.compress_ratios[1] = 4;
    c.n_ple = 0;
    c.ple_eos_token_id = 1022;
    c.ple_image_token_id = 1023;
    c.vlm_hf_prefix = false; /* Also exercises text-only model.* HF prefix! */
    return c;
}

static void write_mxu128_text_checkpoint(const std::string &dir, const PtQwen4Config &cfg) {
    (void)mkdir(dir.c_str(), 0755);
    coax_t_Qwen4Hparams hp = test_cfg_to_hp(cfg);
    std::vector<StTensorSpec> s1;
    auto push_text = [&](coax_t_Q4TensorKind kind, int64_t layer, uint64_t seed, float sc = 0.05f, float bi = 0.0f) {
        coax_t_Q4HfTensorDesc d = q4_make_hf_desc(
            hp, kind, layer, COAX_Q4HfPrefix_text_causal_lm,
            COAX_Q4PrecisionProfile_bf16_canonical, false, 0, 1, 0, 0, false
        );
        CHECK(d.status == COAX_Q4BridgeStatus_ok, "mxu128 hf_desc kind=%u", (unsigned)kind);
        uint8_t nbuf[256];
        coax_v_u8 nv = { nbuf, 255 };
        int64_t nl = q4_format_hf_name(hp, d, nv);
        CHECK(nl > 0, "mxu128 format_hf_name");
        std::vector<int64_t> sh;
        for (int64_t i = 0; i < d.ndims; i++) sh.push_back(d.dims.e[i]);
        std::string dt = (d.dtype == COAX_Q4Dtype_f32) ? "F32" : "BF16";
        s1.push_back(make_tensor_spec(std::string((const char *)nbuf, (size_t)nl), dt, sh, seed, sc, bi));
    };
    push_text(COAX_Q4TensorKind_tok_embd,    -1, 901, 0.15f);
    push_text(COAX_Q4TensorKind_lm_head,     -1, 902, 0.15f);
    push_text(COAX_Q4TensorKind_output_norm, -1, 903, 0.02f, 1.0f);
    for (int64_t l = 0; l < cfg.n_layer; l++) {
        push_text(COAX_Q4TensorKind_hc_attn_norm,     l, 910 + (uint64_t)l, 0.02f, 1.0f);
        push_text(COAX_Q4TensorKind_hc_attn_down,     l, 920 + (uint64_t)l);
        push_text(COAX_Q4TensorKind_hc_attn_up,       l, 930 + (uint64_t)l);
        push_text(COAX_Q4TensorKind_moe_router_gate,  l, 940 + (uint64_t)l);
        push_text(COAX_Q4TensorKind_moe_gate_up_exps, l, 950 + (uint64_t)l);
        push_text(COAX_Q4TensorKind_moe_down_exps,    l, 960 + (uint64_t)l);
        push_text(COAX_Q4TensorKind_moe_gate_shexp,   l, 970 + (uint64_t)l);
        push_text(COAX_Q4TensorKind_moe_up_shexp,     l, 975 + (uint64_t)l);
        push_text(COAX_Q4TensorKind_moe_down_shexp,   l, 980 + (uint64_t)l);
        if (cfg.is_recurrent[l]) {
            push_text(COAX_Q4TensorKind_gdn_a_log, l, 985 + (uint64_t)l, 0.2f, 1.0f);
            push_text(COAX_Q4TensorKind_gdn_wqkv,  l, 990 + (uint64_t)l);
            push_text(COAX_Q4TensorKind_gdn_out,   l, 995 + (uint64_t)l);
        } else {
            push_text(COAX_Q4TensorKind_qsa_wq, l, 1000 + (uint64_t)l);
            push_text(COAX_Q4TensorKind_qsa_wk, l, 1005 + (uint64_t)l);
            push_text(COAX_Q4TensorKind_qsa_wv, l, 1010 + (uint64_t)l);
            push_text(COAX_Q4TensorKind_qsa_wo, l, 1015 + (uint64_t)l);
        }
    }
    write_safetensors_shard(dir + "/model.safetensors", s1);
}

static void write_think_shaping_atif_jsonl(const std::string &path, bool use_real_qwen4_delims) {
    /* Two passing rollouts for the same prompt (both verified_pass=true, tool_calls_used=1):
       Rollout 0: concise <think> (2 think tokens <= budget=4) -> must get positive advantage!
       Rollout 1: overlong <think> (10 think tokens > budget=4) -> must get penalized (< 0)! */
    std::string line1, line2;
    if (use_real_qwen4_delims) {
        line1 = "{\"call_id\":1,\"session_id\":\"th_01\",\"agent_branch\":0,\"parent_call_id\":0,"
                "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea0001\","
                "\"prompt_text\":\"fix loader\",\"assistant_text\":\"<think>short</think>ok\","
                "\"prompt_token_ids\":[10,11,12,13],"
                "\"completion_token_ids\":[248068,21,22,248069,23,24],"
                "\"verified_pass\":true,\"tool_calls_used\":1,\"target_tool_budget\":8,\"rollout_top_p\":1.0}\n";
        line2 = "{\"call_id\":2,\"session_id\":\"th_01\",\"agent_branch\":1,\"parent_call_id\":0,"
                "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea0001\","
                "\"prompt_text\":\"fix loader\",\"assistant_text\":\"<think>rambling</think>ok\","
                "\"prompt_token_ids\":[10,11,12,13],"
                "\"completion_token_ids\":[248068,31,32,33,34,35,36,37,38,39,40,248069,41],"
                "\"verified_pass\":true,\"tool_calls_used\":1,\"target_tool_budget\":8,\"rollout_top_p\":1.0}\n";
    } else {
        line1 = "{\"call_id\":1,\"session_id\":\"th_02\",\"agent_branch\":0,\"parent_call_id\":0,"
                "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea0001\","
                "\"prompt_text\":\"fix loader\",\"assistant_text\":\"<think>ab</think>ok\","
                "\"prompt_token_ids\":[10,11,12,13],\"completion_token_ids\":[21,22,23,24],"
                "\"think_tokens\":2,\"behavior_logprobs\":[-6.9,-6.9,-6.9,-6.9],"
                "\"verified_pass\":true,\"tool_calls_used\":1,\"target_tool_budget\":8,\"rollout_top_p\":1.0}\n";
        line2 = "{\"call_id\":2,\"session_id\":\"th_02\",\"agent_branch\":1,\"parent_call_id\":0,"
                "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea0001\","
                "\"prompt_text\":\"fix loader\",\"assistant_text\":\"<think>rambling</think>ok\","
                "\"prompt_token_ids\":[10,11,12,13],\"completion_token_ids\":[31,32,33,34],"
                "\"think_tokens\":10,\"behavior_logprobs\":[-6.9,-6.9,-6.9,-6.9],"
                "\"verified_pass\":true,\"tool_calls_used\":1,\"target_tool_budget\":8,\"rollout_top_p\":1.0}\n";
    }
    std::string all = line1 + line2;
    FILE *fp = fopen(path.c_str(), "wb");
    CHECK(fp != nullptr && fwrite(all.data(), 1, all.size(), fp) == all.size(), "write think jsonl");
    fclose(fp);
}

static void test_suite6_admit_whole_program_cache_and_think_shaping(const std::string &root) {
    printf("[6/6] Verifying #authority tpu_qwen4_train_admit, --graph-tier whole-program (3 modules + .pjrt cache), & overlong-<think> shaping...\n");
    std::string dir35 = root + "/model_real_35b_33s";
    std::string j_35b = root + "/traces_35b_think.jsonl";
    std::string t_bin = root + "/teacher_swe.bin";
    std::string cdir  = root + "/pjrt_cache_35b";
    write_think_shaping_atif_jsonl(j_35b, true);

    /* 6a. #authority tpu_qwen4_train_admit live refusals (skip_admit == false) */
    {
        Qwen4TrainCliConfig bad_div = make_base_cli(root + "/model_v64", root + "/traces.jsonl");
        bad_div.skip_admit = false;
        bad_div.steps = 0;
        Qwen4TrainSummary s;
        CHECK(qwen4_tpu_train_run(bad_div, s) == PT_ARGUMENT, "expected non-MXU divisibility refusal");
        CHECK(s.admit_checked && s.admit_status == COAX_TpuQwen4AdmitStatus_divisibility, "divisibility status");

        Qwen4TrainCliConfig base35;
        base35.model_dir = dir35;
        base35.traces_jsonl = j_35b;
        base35.steps = 0;
        base35.seq_cap = 64;

        Qwen4TrainCliConfig bad_topo = base35;
        bad_topo.fsdp_ways = 3;
        bad_topo.ep_ways = 3;
        CHECK(qwen4_tpu_train_run(bad_topo, s) == PT_ARGUMENT &&
              s.admit_status == COAX_TpuQwen4AdmitStatus_topology, "topology refusal");

        Qwen4TrainCliConfig bad_rank = base35;
        bad_rank.lora_r_attn = 4; /* < TPU_Q4_R_ATTN_MIN (8) */
        CHECK(qwen4_tpu_train_run(bad_rank, s) == PT_ARGUMENT &&
              s.admit_status == COAX_TpuQwen4AdmitStatus_lora_rank, "lora_rank refusal");

        Qwen4TrainCliConfig bad_reg = base35;
        bad_reg.include_mtp = false;
        bad_reg.has_explicit_regime = true;
        bad_reg.regime_tag = (uint8_t)COAX_TpuQwen4TrainRegime_mtp_stage6;
        CHECK(qwen4_tpu_train_run(bad_reg, s) == PT_ARGUMENT &&
              s.admit_status == COAX_TpuQwen4AdmitStatus_regime, "mtp regime without mtp refusal");

        Qwen4TrainCliConfig bad_hbm = base35;
        bad_hbm.has_explicit_regime = true;
        bad_hbm.regime_tag = (uint8_t)COAX_TpuQwen4TrainRegime_full_trunk_bf16;
        bad_hbm.chip_override = (int32_t)COAX_TpuChip_v6e;
        bad_hbm.hbm_per_device_override = 34359738368LL; /* 32 GiB v6e-8 cannot fit 35B full-bf16! */
        CHECK(qwen4_tpu_train_run(bad_hbm, s) == PT_ARGUMENT &&
              s.admit_status == COAX_TpuQwen4AdmitStatus_hbm_exceeded, "35B full-bf16 on 32 GiB v6e refusal");
    }

    /* 6b. --graph-tier whole-program on 40-layer Qwen4-35B-A3B: emit, PJRT compile, & disk-cache all 3 modules! */
    auto verify_35b_wp_module = [&](Qwen4TrainMode mode, const char *expected_mod) -> Qwen4TrainSummary {
        Qwen4TrainCliConfig cli;
        cli.mode = mode;
        cli.model_dir = dir35;
        cli.traces_jsonl = j_35b;
        cli.graph_tier = Q4_GRAPH_WHOLE_PROGRAM;
        cli.exec_cache_dir = cdir;
        cli.steps = 0;
        cli.seq_cap = 64;
        cli.max_think_budget = 4;
        cli.overlong_think_penalty = 0.50;
        if (mode == Q4_TRAIN_MOPD) cli.teacher_top128_paths = { t_bin };

        Qwen4TrainSummary s1, s2;
        CHECK(qwen4_tpu_train_run(cli, s1) == PT_OK, "%s miss: %s", expected_mod, s1.error.c_str());
        struct stat st_p;
        CHECK(s1.admit_checked && s1.admit_status == COAX_TpuQwen4AdmitStatus_ok, "%s admit ok", expected_mod);
        CHECK(s1.admit_plan.per_device_ple_hbm_bytes == 0, "%s 0 B PLE HBM", expected_mod);
        CHECK(s1.whole_program_module == expected_mod && s1.whole_program_mlir_bytes > 10000, "%s mlir", expected_mod);
        CHECK(s1.compiled_alias_bytes > 0 && s1.whole_program_param_count >= 14, "%s alias/params", expected_mod);
        CHECK(!s1.exec_cache_hit && stat(s1.exec_cache_path.c_str(), &st_p) == 0 && st_p.st_size > 0, "%s .pjrt saved", expected_mod);
        CHECK(s1.hbm_leak_bytes == 0, "%s leak1=%lld", expected_mod, (long long)s1.hbm_leak_bytes);

        CHECK(qwen4_tpu_train_run(cli, s2) == PT_OK, "%s hit: %s", expected_mod, s2.error.c_str());
        CHECK(s2.exec_cache_hit && s2.compiled_alias_bytes == s1.compiled_alias_bytes && s2.hbm_leak_bytes == 0,
              "%s .pjrt cache hit failed", expected_mod);
        return s1;
    };

    Qwen4TrainSummary s_mopd = verify_35b_wp_module(Q4_TRAIN_MOPD,       "psionic_qwen4_sft_mopd_step");
    Qwen4TrainSummary s_gspo = verify_35b_wp_module(Q4_TRAIN_GSPO,       "psionic_qwen4_gspo_step");
    Qwen4TrainSummary s_mtp  = verify_35b_wp_module(Q4_TRAIN_MTP_STAGE6, "psionic_qwen4_mtp_stage6_step");
    CHECK(s_mtp.admit_plan.regime == COAX_TpuQwen4TrainRegime_mtp_stage6, "auto mtp-stage6 regime");

    /* Verify exact Qwen4 <think>=248068 / </think>=248069 scan & overlong-<think> advantage shaping! */
    CHECK(s_gspo.traj_think_tokens.size() == 2u &&
          s_gspo.traj_think_tokens[0] == 2 && s_gspo.traj_think_tokens[1] == 10, "think token counts");
    CHECK(s_gspo.overlong_think_trajs == 1 && s_gspo.max_observed_think_tokens == 10, "overlong traj count");
    CHECK(s_gspo.traj_shaped_rewards.size() == 2u &&
          s_gspo.traj_shaped_rewards[0] > s_gspo.traj_shaped_rewards[1], "concise reward > overlong reward");
    CHECK(s_gspo.traj_advantages.size() == 2u &&
          s_gspo.traj_advantages[0] > 0.0 && s_gspo.traj_advantages[1] < 0.0, "concise adv > 0 > overlong adv");

    /* Counterfactual: with overlong_think_penalty == 0.0, identical passing rollouts have 0 variance! */
    {
        Qwen4TrainCliConfig cli_nopen;
        cli_nopen.mode = Q4_TRAIN_GSPO;
        cli_nopen.model_dir = dir35;
        cli_nopen.traces_jsonl = j_35b;
        cli_nopen.graph_tier = Q4_GRAPH_WHOLE_PROGRAM;
        cli_nopen.exec_cache_dir = cdir;
        cli_nopen.steps = 0;
        cli_nopen.seq_cap = 64;
        cli_nopen.max_think_budget = 4;
        cli_nopen.overlong_think_penalty = 0.0;
        Qwen4TrainSummary sn;
        CHECK(qwen4_tpu_train_run(cli_nopen, sn) == PT_OK && sn.exec_cache_hit, "nopen run");
        CHECK(sn.traj_advantages.size() == 2u && sn.traj_advantages[0] == 0.0 && sn.traj_advantages[1] == 0.0,
              "expected zero-variance skip without overlong-<think> penalty");
    }
    rm_rf(dir35); /* Free sparse 35B directory immediately */

    /* 6c. Multi-step MXU-aligned v6e whole-program GSPO execution + CLI parser verification */
    std::string dir_mxu = root + "/model_mxu128_text";
    std::string j_mxu   = root + "/traces_mxu_think.jsonl";
    PtQwen4Config cfg_mxu = make_mxu128_v6e_cfg();
    write_mxu128_text_checkpoint(dir_mxu, cfg_mxu);
    write_think_shaping_atif_jsonl(j_mxu, false);

    Qwen4TrainCliConfig cli_mxu;
    cli_mxu.mode = Q4_TRAIN_GSPO;
    cli_mxu.model_dir = dir_mxu;
    cli_mxu.traces_jsonl = j_mxu;
    cli_mxu.model_cfg = cfg_mxu;
    cli_mxu.has_custom_model_cfg = true;
    cli_mxu.chip_override = (int32_t)COAX_TpuChip_v6e;
    cli_mxu.graph_tier = Q4_GRAPH_WHOLE_PROGRAM;
    cli_mxu.exec_cache_dir = root + "/pjrt_cache_mxu";
    cli_mxu.steps = 2;
    cli_mxu.seq_cap = 16;
    cli_mxu.lr = 0.002;
    cli_mxu.max_think_budget = 4;
    cli_mxu.overlong_think_penalty = 0.50;
    /* Trillium v6e has 256x256 MXU -> refuses n_embd=128; v5e has 128x128 MXU -> admits & trains! */
    Qwen4TrainSummary smxu_v6e;
    CHECK(qwen4_tpu_train_run(cli_mxu, smxu_v6e) == PT_ARGUMENT &&
          smxu_v6e.admit_status == COAX_TpuQwen4AdmitStatus_divisibility, "v6e 256-MXU refuses n_embd=128");
    cli_mxu.chip_override = (int32_t)COAX_TpuChip_v5e;
    Qwen4TrainSummary smxu;
    CHECK(qwen4_tpu_train_run(cli_mxu, smxu) == PT_OK, "mxu128 wp gspo: %s", smxu.error.c_str());
    CHECK(smxu.admit_checked && smxu.admit_status == COAX_TpuQwen4AdmitStatus_ok &&
          smxu.completed_steps == 2 && smxu.hbm_leak_bytes == 0, "mxu128 wp 2 steps 0 leak");

    Qwen4TrainCliConfig pcli;
    bool phelp = false;
    const char *argv_new[] = {
        "psionic-qwen4-tpu-train", "--mode", "gspo", "--regime", "moe-lora",
        "--graph-tier", "whole-program", "--chip", "v7x", "--fsdp-ways", "1", "--ep-ways", "8",
        "--cache-dir", cdir.c_str(), "--max-think-budget", "2048", "--overlong-think-penalty", "0.75",
        "--keep-routing", "--model-dir", dir_mxu.c_str(), "--traces-jsonl", j_mxu.c_str()
    };
    CHECK(qwen4_tpu_train_parse_cli((int)(sizeof(argv_new) / sizeof(argv_new[0])),
                                    (char **)argv_new, pcli, phelp) && !phelp, "new CLI flags parse");
    CHECK(pcli.graph_tier == Q4_GRAPH_WHOLE_PROGRAM && pcli.fsdp_ways == 1 && pcli.ep_ways == 8 &&
          pcli.max_think_budget == 2048 && fabs(pcli.overlong_think_penalty - 0.75) < 1e-12 &&
          pcli.keep_routing, "new CLI field values");

    printf("  [Whole-Program+Admit+Think] SFT/MOPD=%lld B, GSPO=%lld B, MTP=%lld B | cache hit=true | adv=(+%.3f, %.3f) | leak=0 B\n",
           (long long)s_mopd.whole_program_mlir_bytes,
           (long long)s_gspo.whole_program_mlir_bytes,
           (long long)s_mtp.whole_program_mlir_bytes,
           s_gspo.traj_advantages[0], s_gspo.traj_advantages[1]);
}

static void test_suite7_mopd_consolidation_stage6_freeze_serve_lora_and_imatrix(const std::string &root) {
    printf("[7/7] Verifying 3-specialist MOPD consolidation, Stage-6 0-bit trunk freeze, 2D --lora fusion, & imatrix GGUF...\n");
    std::string mdir  = root + "/model_v64";
    std::string jpath = root + "/traces.jsonl";

    std::string ck1 = root + "/ckpt_sp1", ck2 = root + "/ckpt_sp2", ck3 = root + "/ckpt_sp3";
    std::string tp1 = root + "/sp1_top128.bin", tp2 = root + "/sp2_top128.bin", tp3 = root + "/sp3_top128.bin";

    auto train_spec = [&](Qwen4TrainMode mode, double lr, uint64_t seed,
                          const std::string &ck, const std::string &tp) {
        qwen4_tpu_reset_preempt_signal();
        Qwen4TrainCliConfig c = make_base_cli(mdir, jpath);
        c.mode = mode;
        c.steps = 2;
        c.lr = lr;
        c.init_seed = seed;
        c.checkpoint_dir = ck;
        c.save_optimizer = false; /* Exercise fast --no-save-optimizer specialist path! */
        c.dump_top128_path = tp;
        Qwen4TrainSummary s;
        CHECK(qwen4_tpu_train_run(c, s) == PT_OK, "spec train failed: %s", s.error.c_str());
        struct stat st, st_opt, st_adp;
        CHECK(stat(tp.c_str(), &st) == 0 && st.st_size >= (off_t)(32u * sizeof(Qwen4TeacherTop128Record)),
              "expected --dump-top128 output %s", tp.c_str());
        CHECK(stat((ck + "/adapter_model.safetensors").c_str(), &st_adp) == 0 && st_adp.st_size > 0,
              "expected adapter_model.safetensors in %s", ck.c_str());
        CHECK(stat((ck + "/optimizer_adamw.safetensors").c_str(), &st_opt) != 0,
              "--no-save-optimizer must skip writing optimizer_adamw.safetensors in %s", ck.c_str());

        /* Attempting --resume on a --no-save-optimizer checkpoint must fail closed cleanly! */
        Qwen4TrainCliConfig c_res = c;
        c_res.steps = 3;
        c_res.resume = true;
        c_res.dump_top128_path.clear();
        Qwen4TrainSummary s_res;
        CHECK(qwen4_tpu_train_run(c_res, s_res) == PT_ARGUMENT,
              "expected --resume to fail closed on --no-save-optimizer checkpoint");
    };
    train_spec(Q4_TRAIN_SFT,  0.020, 101ULL, ck1, tp1);
    train_spec(Q4_TRAIN_GSPO, 0.015, 202ULL, ck2, tp2);
    train_spec(Q4_TRAIN_SFT,  0.025, 303ULL, ck3, tp3);

    /* 7a. Consolidate 3 specialists with weights (0.30, 0.30, 0.28; 0.12 base zero-delta) at steps=0
       to verify bit-exact convex combination, then run 3 steps of multi-teacher MOPD! */
    std::string ck_init = root + "/ckpt_mopd_init";
    {
        Qwen4TrainCliConfig c0 = make_base_cli(mdir, jpath);
        c0.mode = Q4_TRAIN_MOPD;
        c0.steps = 0;
        c0.consolidate_ckpts = { ck1, ck2, ck3 };
        c0.consolidate_weights = { 0.30, 0.30, 0.28 };
        c0.teacher_top128_paths = { tp1, tp2, tp3 };
        c0.teacher_weights = { 0.35, 0.30, 0.35 };
        c0.checkpoint_dir = ck_init;
        Qwen4TrainSummary s0;
        CHECK(qwen4_tpu_train_run(c0, s0) == PT_OK, "consolidate steps=0: %s", s0.error.c_str());
    }

    char err[256];
    PtQwen4LoraSet l1, l2, l3, l_init;
    PtQwen4Config cfg = make_synthetic_qwen4_cfg(true, 64);
    CHECK(pt_qwen4_lora_init(&cfg, 8, 16.0, 8, 16.0, true, true, false, 1, &l1, err, sizeof(err)) == PT_OK, "l1");
    CHECK(pt_qwen4_lora_init(&cfg, 8, 16.0, 8, 16.0, true, true, false, 1, &l2, err, sizeof(err)) == PT_OK, "l2");
    CHECK(pt_qwen4_lora_init(&cfg, 8, 16.0, 8, 16.0, true, true, false, 1, &l3, err, sizeof(err)) == PT_OK, "l3");
    CHECK(pt_qwen4_lora_init(&cfg, 8, 16.0, 8, 16.0, true, true, false, 1, &l_init, err, sizeof(err)) == PT_OK, "li");
    CHECK(pt_qwen4_load_lora_weights_only(ck1.c_str(), &l1, nullptr, err, sizeof(err)) == PT_OK, "load1: %s", err);
    CHECK(pt_qwen4_load_lora_weights_only(ck2.c_str(), &l2, nullptr, err, sizeof(err)) == PT_OK, "load2: %s", err);
    CHECK(pt_qwen4_load_lora_weights_only(ck3.c_str(), &l3, nullptr, err, sizeof(err)) == PT_OK, "load3: %s", err);
    CHECK(pt_qwen4_load_lora_safetensors(ck_init.c_str(), &l_init, nullptr, err, sizeof(err)) == PT_OK, "load_init");
    for (size_t i = 0; i < l_init.total_params; i++) {
        float exp_v = (float)(0.30 * (double)l1.theta_f32[i] +
                              0.30 * (double)l2.theta_f32[i] +
                              0.28 * (double)l3.theta_f32[i]);
        CHECK(fabsf(l_init.theta_f32[i] - exp_v) <= 1.0e-7f, "consolidated weight mismatch at %zu", i);
    }

    std::string ck_mopd = root + "/ckpt_mopd";
    {
        Qwen4TrainCliConfig cm = make_base_cli(mdir, jpath);
        cm.mode = Q4_TRAIN_MOPD;
        cm.steps = 3;
        cm.lr = 0.015;
        cm.consolidate_ckpts = { ck1, ck2, ck3 };
        cm.consolidate_weights = { 0.30, 0.30, 0.28 };
        cm.teacher_top128_paths = { tp1, tp2, tp3 };
        cm.teacher_weights = { 0.35, 0.30, 0.35 };
        cm.checkpoint_dir = ck_mopd;
        cm.save_optimizer = false;
        Qwen4TrainSummary sm;
        CHECK(qwen4_tpu_train_run(cm, sm) == PT_OK, "mopd 3 steps: %s", sm.error.c_str());
        CHECK(sm.step_losses.size() == 3u && sm.step_losses[2] < sm.step_losses[0], "mopd loss descent");
    }

    /* 7b. Stage-6 frozen-trunk MTP realignment + 2D --export-serve-lora + --export-imatrix + --receipt-json!
       Note: imatrix requires >= 64 calibration tokens, so write 4 valid sessions with unique call_ids. */
    std::string j_long = root + "/traces_imatrix.jsonl";
    {
        FILE *out = fopen(j_long.c_str(), "wb");
        CHECK(out != nullptr, "open %s", j_long.c_str());
        for (int s = 1; s <= 4; s++) {
            fprintf(out,
                    "{\"call_id\":%d,\"session_id\":\"s6_ses_%d\",\"agent_branch\":0,\"parent_call_id\":0,"
                    "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea0001\","
                    "\"prompt_text\":\"align mtp head %d\",\"assistant_text\":\"<think>ok</think>patch\","
                    "\"prompt_token_ids\":[3,4,5,6,7,8,9,10,11,12],"
                    "\"completion_token_ids\":[13,14,15,16,17,18,19,20,21,22],"
                    "\"verified_pass\":true,\"tool_calls_used\":1,\"target_tool_budget\":8,"
                    "\"model_version\":0,\"rollout_top_p\":1.0}\n",
                    s, s, s);
        }
        fclose(out);
    }

    std::string ck_s6      = root + "/ckpt_stage6";
    std::string serve_gguf = root + "/qwen4-serve-lora-f32.gguf";
    std::string imat_gguf  = root + "/qwen4-imatrix.gguf";
    std::string rcpt_json  = root + "/stage6_receipt.json";
    Qwen4TrainSummary ss6;
    {
        Qwen4TrainCliConfig cs6 = make_base_cli(mdir, j_long);
        cs6.mode = Q4_TRAIN_MTP_STAGE6;
        cs6.steps = 4;
        cs6.lr = 0.020;
        cs6.init_lora_ckpt = ck_mopd;
        cs6.checkpoint_dir = ck_s6;
        cs6.export_serve_lora = serve_gguf;
        cs6.export_bf16 = false;
        cs6.export_imatrix = imat_gguf;
        cs6.receipt_json = rcpt_json;
        CHECK(qwen4_tpu_train_run(cs6, ss6) == PT_OK, "stage6 run: %s", ss6.error.c_str());
        for (size_t i = 1; i < ss6.step_losses.size(); i++) {
            CHECK(ss6.step_losses[i] < ss6.step_losses[i - 1], "stage6 descent step %zu", i + 1);
        }
        CHECK(ss6.serve_lora_sha256.size() == 64u && ss6.imatrix_sha256.size() == 64u &&
              ss6.imatrix_tokens >= 64, "expected serve_lora + imatrix sha256s");
    }

    /* Assert 0-bit trunk invariance across all layers 0..n_layer-1 and strict update on layer n_layer! */
    PtQwen4LoraSet l_mopd, l_s6;
    CHECK(pt_qwen4_lora_init(&cfg, 8, 16.0, 8, 16.0, true, true, false, 1, &l_mopd, err, sizeof(err)) == PT_OK, "lm");
    CHECK(pt_qwen4_lora_init(&cfg, 8, 16.0, 8, 16.0, true, true, false, 1, &l_s6, err, sizeof(err)) == PT_OK, "ls6");
    CHECK(pt_qwen4_load_lora_weights_only(ck_mopd.c_str(), &l_mopd, nullptr, err, sizeof(err)) == PT_OK, "load_mopd: %s", err);
    CHECK(pt_qwen4_load_lora_safetensors(ck_s6.c_str(), &l_s6, nullptr, err, sizeof(err)) == PT_OK, "load_s6");
    float max_mtp_diff = 0.0f;
    for (size_t p = 0; p < l_s6.num_pairs; p++) {
        const PtQwen4LoraPairDesc &pd = l_s6.pairs[p];
        size_t tot = pd.a_elems + pd.b_elems;
        if (pd.layer < cfg.n_layer) {
            CHECK(memcmp(l_mopd.theta_f32 + pd.offset_a, l_s6.theta_f32 + pd.offset_a, tot * sizeof(float)) == 0,
                  "Stage 6 mutated frozen trunk pair %s (layer=%d)!", pd.hf_name_a, (int)pd.layer);
        } else {
            for (size_t k = 0; k < tot; k++) {
                float d = fabsf(l_mopd.theta_f32[pd.offset_a + k] - l_s6.theta_f32[pd.offset_a + k]);
                if (d > max_mtp_diff) max_mtp_diff = d;
            }
        }
    }
    CHECK(max_mtp_diff > 1.0e-4f, "Stage 6 did not update MTP head (max_mtp_diff=%g)", max_mtp_diff);

    /* 7c. Verify 2D --export-serve-lora mathematical equivalence on fused blk.0.attn_qkv_gate.weight! */
    {
        FILE *fp = fopen(serve_gguf.c_str(), "rb");
        CHECK(fp != nullptr, "open serve_gguf");
        fseek(fp, 0, SEEK_END);
        size_t fsz = (size_t)ftell(fp);
        fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> buf(fsz);
        CHECK(fread(buf.data(), 1, fsz, fp) == fsz, "fread serve_gguf");
        fclose(fp);

        auto rd32 = [&](size_t p) -> uint32_t { uint32_t v = 0; memcpy(&v, &buf[p], 4); return v; };
        auto rd64 = [&](size_t p) -> uint64_t { uint64_t v = 0; memcpy(&v, &buf[p], 8); return v; };
        uint64_t n_ten = rd64(8), n_kv = rd64(16);
        size_t p = 24;
        float file_alpha = 0.0f;
        for (uint64_t i = 0; i < n_kv; i++) {
            uint64_t kl = rd64(p); p += 8;
            std::string k((const char *)&buf[p], (size_t)kl); p += (size_t)kl;
            uint32_t vt = rd32(p); p += 4;
            if (vt == 8) { uint64_t sl = rd64(p); p += 8 + (size_t)sl; }
            else if (vt == 6) { float fv = 0; memcpy(&fv, &buf[p], 4); p += 4; if (k == "adapter.lora.alpha") file_alpha = fv; }
            else if (vt == 4 || vt == 5) p += 4;
            else if (vt == 10 || vt == 11 || vt == 12) p += 8;
            else CHECK(false, "unexpected kv vtype %u", vt);
        }
        struct TenDesc { std::string name; uint64_t d0, d1, off; };
        std::vector<TenDesc> tds;
        for (uint64_t i = 0; i < n_ten; i++) {
            uint64_t nl = rd64(p); p += 8;
            std::string nm((const char *)&buf[p], (size_t)nl); p += (size_t)nl;
            uint32_t nd = rd32(p); p += 4;
            CHECK(nd == 2u, "all serve LoRA tensors must be 2D (%s has nd=%u)", nm.c_str(), nd);
            uint64_t d0 = rd64(p); p += 8;
            uint64_t d1 = rd64(p); p += 8;
            uint32_t gt = rd32(p); p += 4;
            CHECK(gt == 0u, "expected F32 ggml_type");
            uint64_t ro = rd64(p); p += 8;
            tds.push_back({ nm, d0, d1, ro });
        }
        size_t data_off = (p + 31u) & ~31u;
        auto find_td = [&](const std::string &nm) -> const TenDesc * {
            for (size_t i = 0; i < tds.size(); i++) if (tds[i].name == nm) return &tds[i];
            return nullptr;
        };
        CHECK(find_td("blk.0.hc_attn_down_inject.weight.lora_a") != nullptr, "missing hc_attn_down_inject");
        CHECK(find_td("blk.0.ssm_beta_alpha.weight.lora_a") != nullptr, "missing ssm_beta_alpha");
        CHECK(find_td("blk.4.nextn.eh_proj.weight.lora_a") != nullptr, "missing blk.4.nextn.eh_proj");
        const TenDesc *qa = find_td("blk.0.attn_qkv_gate.weight.lora_a");
        const TenDesc *qb = find_td("blk.0.attn_qkv_gate.weight.lora_b");
        CHECK(qa != nullptr && qb != nullptr, "missing blk.0.attn_qkv_gate");

        const PtQwen4LoraPairDesc *p_qkv = nullptr, *p_z = nullptr;
        for (size_t i = 0; i < l_s6.num_pairs; i++) {
            if (l_s6.pairs[i].layer == 0 && l_s6.pairs[i].kind == COAX_Q4TensorKind_gdn_wqkv) p_qkv = &l_s6.pairs[i];
            if (l_s6.pairs[i].layer == 0 && l_s6.pairs[i].kind == COAX_Q4TensorKind_gdn_wz)   p_z   = &l_s6.pairs[i];
        }
        CHECK(p_qkv && p_z, "split gdn_wqkv/gdn_wz pairs");
        const size_t in_d = (size_t)qa->d0, r_f = (size_t)qa->d1, out_d = (size_t)qb->d1;
        CHECK(r_f == 16u && in_d == 16u && out_d == (size_t)(p_qkv->hf_b_dims[0] + p_z->hf_b_dims[0]), "fused dims");

        const float *Af = (const float *)(buf.data() + data_off + (size_t)qa->off);
        const float *Bf = (const float *)(buf.data() + data_off + (size_t)qb->off);
        std::vector<float> x(in_d);
        for (size_t j = 0; j < in_d; j++) x[j] = 0.13f * (float)((int)j - 7);

        /* Runtime formula in qwen4_lora_load_file: eff_scale = file_alpha / r_f */
        float eff_scale = file_alpha / (float)r_f;
        std::vector<float> uf(r_f, 0.0f), yf(out_d, 0.0f), yref(out_d, 0.0f);
        for (size_t r = 0; r < r_f; r++) {
            for (size_t j = 0; j < in_d; j++) uf[r] += Af[r * in_d + j] * x[j];
        }
        for (size_t o = 0; o < out_d; o++) {
            for (size_t r = 0; r < r_f; r++) yf[o] += eff_scale * Bf[o * r_f + r] * uf[r];
        }
        /* Split ground-truth: s1 * B1 * A1 * x stacked above s2 * B2 * A2 * x */
        auto apply_split = [&](const PtQwen4LoraPairDesc *pd, float *ydst) {
            size_t r = (size_t)pd->rank, rows = (size_t)pd->hf_b_dims[0];
            const float *A = l_s6.theta_f32 + pd->offset_a;
            const float *B = l_s6.theta_f32 + pd->offset_b;
            std::vector<float> u(r, 0.0f);
            for (size_t ri = 0; ri < r; ri++)
                for (size_t j = 0; j < in_d; j++) u[ri] += A[ri * in_d + j] * x[j];
            for (size_t o = 0; o < rows; o++)
                for (size_t ri = 0; ri < r; ri++) ydst[o] += (float)pd->rslora_scale * B[o * r + ri] * u[ri];
        };
        apply_split(p_qkv, yref.data());
        apply_split(p_z,   yref.data() + p_qkv->hf_b_dims[0]);
        float max_f_err = 0.0f;
        for (size_t o = 0; o < out_d; o++) {
            float e = fabsf(yf[o] - yref[o]);
            if (e > max_f_err) max_f_err = e;
        }
        CHECK(max_f_err < 1.0e-6f, "fused 2D serve LoRA mismatch: max_err=%g", max_f_err);
        printf("  [P3-Consolidate+Stage6+ServeLoRA+Imatrix] 0-bit trunk freeze OK | MTP delta=%.5f | fused err=%.2e | imatrix=%lld tok\n",
               max_mtp_diff, max_f_err, (long long)ss6.imatrix_tokens);
    }

    pt_qwen4_lora_free(&l1); pt_qwen4_lora_free(&l2); pt_qwen4_lora_free(&l3);
    pt_qwen4_lora_free(&l_init); pt_qwen4_lora_free(&l_mopd); pt_qwen4_lora_free(&l_s6);
}

/* ---- Suite 8: #1206 Attention-Only Bounded-IPO + DPOP + Sparse KL + Dual Export ---- */

static void test_suite8_bounded_ipo_attn_only_and_dual_export(const std::string &root) {
    printf("[Suite 8] #1206 Attention-Only Bounded-IPO + DPOP + Top-128 Base/Control KL + Dual Export...\n");

    /* 8a. #authority admission for RegimeAttnOnlyLora on v6e-8, v5p-8, v7x-4 + refusals */
    {
        coax_t_TpuQwen4ModelShape sp = tpu_qwen4_35b_train_shape();
        const int64_t expected_params = 22609920LL;

        auto make_req = [&](coax_t_TpuChip chip, int64_t dev, int64_t r_attn, int64_t r_exp, int64_t mb) {
            coax_t_TpuQwen4TrainReq req;
            memset(&req, 0, sizeof(req));
            req.chip = chip;
            req.devices = dev;
            req.hosts = 1;
            req.fsdp_ways = dev;
            req.ep_ways = 1;
            req.regime = COAX_TpuQwen4TrainRegime_attn_only_lora;
            req.shape = sp;
            req.r_attn = r_attn;
            req.r_exp = r_exp;
            req.micro_batch = mb;
            req.seq_len = 2048;
            req.gdn_chunk_size = 64;
            req.ce_vocab_chunk = 128;
            req.mopd_topk = 128;
            req.activation_checkpointing = true;
            req.host_ram_per_node_bytes = 256LL * 1024LL * 1024LL * 1024LL;
            req.host_ram_reserve_bytes = 32LL * 1024LL * 1024LL * 1024LL;
            return req;
        };

        const coax_t_TpuChip chips[3] = { COAX_TpuChip_v6e, COAX_TpuChip_v5p, COAX_TpuChip_v7x };
        const int64_t devs[3]         = { 8, 4, 8 }; /* v6e-8 (8 devs), v5p-8 (4 MegaCores), v7x-4 (8 devs) */
        for (int i = 0; i < 3; i++) {
            coax_t_TpuQwen4TrainReq req = make_req(chips[i], devs[i], 32, 0, 1);
            coax_t_TpuQwen4TrainPlan plan = tpu_qwen4_train_admit(req);
            CHECK(plan.status == COAX_TpuQwen4AdmitStatus_ok, "attn-only admit failed on chip %d (st=%d)",
                  (int)chips[i], (int)plan.status);
            CHECK(plan.trainable_params == expected_params, "plan trainable_params=%lld", (long long)plan.trainable_params);
            CHECK(plan.trainable_params * 4LL < 100LL * 1024LL * 1024LL, "FP32 master must be < 100 MiB");
        }

        /* Refuse r_exp != 0 and B > 1 under attn-only regime */
        CHECK(tpu_qwen4_train_admit(make_req(COAX_TpuChip_v6e, 8, 32, 8, 1)).status == COAX_TpuQwen4AdmitStatus_lora_rank,
              "refuse r_exp!=0");
        CHECK(tpu_qwen4_train_admit(make_req(COAX_TpuChip_v6e, 8, 32, 0, 2)).status == COAX_TpuQwen4AdmitStatus_budget,
              "refuse B>1 GDN");
    }

    /* 8b. StableHLO psionic_qwen4_bounded_ipo_step SSA + structural checks */
    {
        coax_t_TpuQwen4TrainGraphCfg gcfg = tpu_qwen4_default_bounded_ipo_graph_cfg();
        gcfg.seq_len = 256;
        gcfg.n_layers = 4;
        gcfg.qsa_sel_blocks = 2;
        gcfg.mopd_topk = 128;
        coax_t_TpuQwen4GraphDims gd = tpu_qwen4_graph_dims_c(gcfg);
        CHECK(gd.moe_lora_loc_elems == 0, "moe_lora_loc_elems must be 0");
        CHECK(gd.dense_lora_elems > 0, "dense_lora_elems must be > 0");

        std::vector<char> mlir(4 * 1024 * 1024, '\0');
        coax_v_u8 sl = { (uint8_t *)mlir.data(), (int64_t)mlir.size() };
        coax_t_TpuEmitResult er = tpu_qwen4_emit_bounded_ipo_step_module(sl, gcfg);
        CHECK(er.status == COAX_TpuEmitStatus_ok && er.written > 2000, "emit bounded_ipo_step failed (st=%d)", (int)er.status);
        coax_string ms = { (const char *)mlir.data(), er.written };
        CHECK(tpu_q4_verify_mlir_ssa(ms), "psionic_qwen4_bounded_ipo_step SSA verification failed");
        std::string mstr(mlir.data(), (size_t)er.written);
        CHECK(mstr.find("module @psionic_qwen4_bounded_ipo_step") != std::string::npos, "module name");
        CHECK(mstr.find("chlo.ragged_dot") == std::string::npos, "must emit zero chlo.ragged_dot");
        CHECK(mstr.find("%moe_master") == std::string::npos, "must emit zero %moe_master");
        CHECK(mstr.find("@qwen4_bounded_ipo_dpop_scalar") != std::string::npos, "bounded_ipo scalar fn");
        CHECK(mstr.find("@qwen4_chunked_bounded_ipo_kl_fwd_bwd") != std::string::npos, "chunked kl fn");
        CHECK(mstr.find("@qwen4_clip_and_adamw_dense_only") != std::string::npos, "dense-only adamw fn");
        CHECK(mstr.find("tf.aliasing_output = 2") != std::string::npos &&
              mstr.find("tf.aliasing_output = 3") != std::string::npos &&
              mstr.find("tf.aliasing_output = 4") != std::string::npos, "3 donated outputs");
        CHECK(mstr.find("tf.aliasing_output = 5") == std::string::npos, "no MoE donated outputs");
    }

    /* 8c. Exact Bounded-IPO + DPOP Scalar VJP Parity (< 1e-5) vs #authority bi_bounded_ipo_dpop */
    {
        coax_t_BiIpoConfig cfg = bi_default_ipo_config();
        const float ipo_hp[8] = {
            (float)cfg.beta, (float)cfg.tau, (float)cfg.dpop_weight, (float)cfg.pair_weight,
            0.0f, 0.0f, 0.0f, 0.0f
        };
        const float lp_cs[] = { -3.5f, -2.0f, -1.2f, -0.5f, -1.8f, -4.1f };
        const float rf_cs[] = { -2.0f, -2.0f, -1.8f, -1.0f, -2.0f, -1.5f };
        const float lp_rs[] = { -2.5f, -3.5f, -4.2f, -4.6f, -5.0f, -2.1f };
        const float rf_rs[] = { -2.2f, -2.5f, -2.0f, -2.2f, -2.8f, -2.0f };
        double max_loss_err = 0.0, max_grad_err = 0.0;
        bool saw_dpop_active = false, saw_dpop_inactive = false, saw_eq = false;
        for (size_t i = 0; i < sizeof(lp_cs) / sizeof(lp_cs[0]); i++) {
            float l_ref = 0.0f, dc_ref = 0.0f, dr_ref = 0.0f;
            qwen4_eval_bounded_ipo_scalar_mlir_ref(
                lp_cs[i], rf_cs[i], lp_rs[i], rf_rs[i], ipo_hp, &l_ref, &dc_ref, &dr_ref);
            coax_t_BiIpoResult ev = bi_bounded_ipo_dpop(
                (double)lp_cs[i], (double)rf_cs[i], (double)lp_rs[i], (double)rf_rs[i], cfg);
            CHECK(ev.status == COAX_BiStatus_ok, "bi_bounded_ipo_dpop ok");
            double el = fabs((double)l_ref - ev.total_loss);
            double ec = fabs((double)dc_ref - ev.d_logp_c);
            double er = fabs((double)dr_ref - ev.d_logp_r);
            if (el > max_loss_err) max_loss_err = el;
            if (ec > max_grad_err) max_grad_err = ec;
            if (er > max_grad_err) max_grad_err = er;
            if (ev.dpop_active) saw_dpop_active = true;
            else saw_dpop_inactive = true;
        }
        /* Exact equilibrium check: beta * ((lp_c - rf_c) - (lp_r - rf_r)) == tau (1.8), lp_c >= rf_c => 0 loss & 0 grad */
        {
            float rf_c = -2.0f, lp_c = -1.0f; /* delta_c = +1.0 */
            float rf_r = -2.0f, lp_r = -3.4f; /* delta_r = -1.4 => margin = 0.75 * 2.4 = 1.8 == tau */
            float l_ref = 0.0f, dc_ref = 0.0f, dr_ref = 0.0f;
            qwen4_eval_bounded_ipo_scalar_mlir_ref(
                lp_c, rf_c, lp_r, rf_r, ipo_hp, &l_ref, &dc_ref, &dr_ref);
            CHECK(fabsf(l_ref) < 1.0e-6f && fabsf(dc_ref) < 1.0e-5f && fabsf(dr_ref) < 1.0e-5f,
                  "equilibrium must have zero loss/grad (l=%g dc=%g dr=%g)", l_ref, dc_ref, dr_ref);
            saw_eq = true;
        }
        CHECK(saw_dpop_active && saw_dpop_inactive && saw_eq, "covered all IPO+DPOP regimes");
        CHECK(max_loss_err < 1.0e-5 && max_grad_err < 1.0e-5,
              "StableHLO vs #authority VJP mismatch: loss_err=%.2e grad_err=%.2e", max_loss_err, max_grad_err);
        printf("  [Bounded-IPO VJP Parity] max_loss_err=%.2e max_grad_err=%.2e (tol < 1e-5)\n",
               max_loss_err, max_grad_err);
    }

    /* 8d. End-to-End Q4_TRAIN_BOUNDED_IPO mock-PJRT run + Base/Control KL + GGUF v3 + HF PEFT dual export */
    std::string mdir = root + "/bipo_model";
    std::string j_bipo = root + "/bipo_traces.jsonl";
    std::string base_k128 = root + "/bipo_base_top128.bin";
    std::string ctrl_k128 = root + "/bipo_ctrl_top128.bin";
    std::string gguf_out = root + "/bipo_attn_lora.gguf";
    std::string serve_out = root + "/bipo_serve_lora.gguf";
    std::string peft_dir = root + "/bipo_peft";
    std::string ckpt_dir = root + "/bipo_ckpt";

    PtQwen4Config bcfg = make_synthetic_qwen4_cfg(false, 64);
    write_synthetic_qwen4_checkpoint(mdir, bcfg);
    {
        FILE *fp = fopen(j_bipo.c_str(), "wb");
        CHECK(fp != nullptr, "open bipo_traces.jsonl");
        for (int i = 0; i < 4; i++) {
            const bool chosen = (i % 2 == 0);
            fprintf(fp,
                    "{\"call_id\":%d,\"session_id\":\"bipo_ses_%d\",\"agent_branch\":0,\"parent_call_id\":0,"
                    "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1206\","
                    "\"prompt_text\":\"surgical pair %d\",\"assistant_text\":\"<think>reason</think>%s\","
                    "\"prompt_token_ids\":[3,4,5,6,7,8],"
                    "\"completion_token_ids\":[9,10,11,12,13,14,15,16],"
                    "\"verified_pass\":%s,\"tool_calls_used\":1,\"target_tool_budget\":4,"
                    "\"model_version\":0,\"rollout_top_p\":1.0}\n",
                    i + 1, i + 1, i, chosen ? "good answer" : "bad answer", chosen ? "true" : "false");
        }
        fclose(fp);
    }
    write_synthetic_teacher_top128(base_k128, 7, 128);
    write_synthetic_teacher_top128(ctrl_k128, 13, 128);

    Qwen4TrainSummary sb;
    {
        Qwen4TrainCliConfig cb = make_base_cli(mdir, j_bipo);
        cb.mode = Q4_TRAIN_BOUNDED_IPO;
        cb.attn_only = true;
        cb.exclude_gate = true;
        cb.lora_r_attn = 8;
        cb.lora_r_exp = 0;
        cb.lora_alpha_attn = 8.0;
        cb.steps = 4;
        cb.lr = 0.025;
        cb.ipo_beta = 0.75;
        cb.ipo_tau = 1.8;
        cb.dpop_weight = 0.25;
        cb.lambda_kl = 0.05;
        cb.lambda_control_kl = 0.05;
        cb.teacher_top128_paths = { base_k128 };
        cb.control_top128_path = ctrl_k128;
        cb.checkpoint_dir = ckpt_dir;
        cb.export_gguf_lora = gguf_out;
        cb.export_serve_lora = serve_out;
        cb.export_peft_dir = peft_dir;
        cb.export_bf16 = false;
        CHECK(qwen4_tpu_train_run(cb, sb) == PT_OK, "bounded-ipo run failed: %s", sb.error.c_str());
        CHECK(sb.completed_steps == 4, "completed_steps=%lld", (long long)sb.completed_steps);
        CHECK(sb.hbm_leak_bytes == 0, "0 B HBM leak (got %lld)", (long long)sb.hbm_leak_bytes);
        CHECK(sb.lora_sha256.size() == 64u, "lora sha256");
        CHECK(sb.serve_lora_sha256.size() == 64u, "serve gguf sha256");
        CHECK(sb.peft_lora_sha256.size() == 64u, "peft sha256");
        CHECK(std::isfinite(sb.last_general_kl_nats) && sb.last_general_kl_nats >= 0.0, "general KL finite");
        CHECK(std::isfinite(sb.last_control_kl_nats) && sb.last_control_kl_nats >= 0.0, "control KL finite");
        for (size_t i = 0; i < sb.step_losses.size(); i++) {
            CHECK(std::isfinite(sb.step_losses[i]) && std::isfinite(sb.step_gnorms[i]), "finite step %zu", i);
        }
        CHECK(sb.step_losses.back() < sb.step_losses.front(),
              "bounded-ipo loss must descend (first=%.6f last=%.6f)",
              sb.step_losses.front(), sb.step_losses.back());
    }

    /* Verify GGUF v3 adapter has alpha == r (8.0) and ZERO forbidden/MoE/gate tensors */
    {
        FILE *fp = fopen(gguf_out.c_str(), "rb");
        CHECK(fp != nullptr, "open gguf_out");
        fseek(fp, 0, SEEK_END);
        size_t fsz = (size_t)ftell(fp);
        fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> buf(fsz);
        CHECK(fread(buf.data(), 1, fsz, fp) == fsz, "read gguf_out");
        fclose(fp);
        auto rd32 = [&](size_t p) -> uint32_t { uint32_t v = 0; memcpy(&v, &buf[p], 4); return v; };
        auto rd64 = [&](size_t p) -> uint64_t { uint64_t v = 0; memcpy(&v, &buf[p], 8); return v; };
        uint64_t n_ten = rd64(8), n_kv = rd64(16);
        size_t p = 24;
        float file_alpha = 0.0f;
        for (uint64_t i = 0; i < n_kv; i++) {
            uint64_t kl = rd64(p); p += 8;
            std::string k((const char *)&buf[p], (size_t)kl); p += (size_t)kl;
            uint32_t vt = rd32(p); p += 4;
            if (vt == 8) { uint64_t sl = rd64(p); p += 8 + (size_t)sl; }
            else if (vt == 6) { float fv = 0; memcpy(&fv, &buf[p], 4); p += 4; if (k == "adapter.lora.alpha") file_alpha = fv; }
            else if (vt == 4 || vt == 5) p += 4;
            else if (vt == 10 || vt == 11 || vt == 12) p += 8;
        }
        CHECK(fabsf(file_alpha - 8.0f) < 1.0e-5f, "expected alpha==r==8.0, got %g", file_alpha);
        CHECK(n_ten == 2u * (3u * 2u + 1u * 4u), "expected 20 tensors (3 GDN*2 + 1 QSA*4 pairs), got %llu",
              (unsigned long long)n_ten);
        for (uint64_t i = 0; i < n_ten; i++) {
            uint64_t nl = rd64(p); p += 8;
            std::string nm((const char *)&buf[p], (size_t)nl); p += (size_t)nl;
            uint32_t nd = rd32(p); p += 4 + nd * 8 + 4 + 8;
            CHECK(nm.find("attn_gate") == std::string::npos, "forbidden attn_gate leaked: %s", nm.c_str());
            CHECK(nm.find("ffn_") == std::string::npos, "forbidden ffn/MoE leaked: %s", nm.c_str());
            CHECK(nm.find("hc_") == std::string::npos, "forbidden hc leaked: %s", nm.c_str());
            CHECK(nm.find("ssm_beta") == std::string::npos, "forbidden ssm_beta leaked: %s", nm.c_str());
        }
    }

    /* Verify HF PEFT adapter_config.json + adapter_model.safetensors + refusal on non-surgical LoRA */
    {
        std::string cfg_path = peft_dir + "/adapter_config.json";
        std::string st_path  = peft_dir + "/adapter_model.safetensors";
        FILE *cfp = fopen(cfg_path.c_str(), "rb");
        CHECK(cfp != nullptr, "open adapter_config.json");
        char cbuf[2048] = { 0 };
        size_t nrd = fread(cbuf, 1, sizeof(cbuf) - 1, cfp);
        fclose(cfp);
        std::string cstr(cbuf, nrd);
        CHECK(cstr.find("\"r\": 8") != std::string::npos, "peft r=8");
        CHECK(cstr.find("\"lora_alpha\": 8") != std::string::npos, "peft alpha==r==8");
        CHECK(cstr.find("\"scale_prefolded\": true") != std::string::npos, "peft scale_prefolded");
        CHECK(cstr.find("\"exclude_gate\": true") != std::string::npos, "peft exclude_gate");

        struct stat st_sz;
        CHECK(stat(st_path.c_str(), &st_sz) == 0 && st_sz.st_size > 128, "adapter_model.safetensors non-empty");

        /* Non-surgical LoRA (with MoE/gate) must be refused by pt_qwen4_export_peft_safetensors! */
        PtQwen4Index idx;
        char err[256] = { 0 };
        CHECK(pt_qwen4_index_open(mdir.c_str(), &bcfg, false, &idx, err, sizeof(err)) == PT_OK, "open idx");
        PtQwen4LoraSet full_lora;
        CHECK(pt_qwen4_lora_init(&idx.cfg, 8, 16.0, 8, 16.0, false, false, false, 1, &full_lora, err, sizeof(err)) == PT_OK, "init full");
        char hex[65] = { 0 };
        PtStatus bad_st = pt_qwen4_export_peft_safetensors((root + "/bad_peft").c_str(), &full_lora, nullptr, false, hex, err, sizeof(err));
        CHECK(bad_st == PT_ARGUMENT, "PEFT export must refuse non-surgical LoRA (got st=%d)", (int)bad_st);
        pt_qwen4_lora_free(&full_lora);
        pt_qwen4_index_close(&idx);
    }

    /* 8e. Whole-program 35B Bounded-IPO PJRT compile + disk cache on mock PJRT */
    {
        std::string dir35 = root + "/model_real_35b_bipo";
        std::string cdir35 = root + "/wp35_bipo_cache";
        write_sparse_33shard_real_35b_index(dir35);
        mkdir(cdir35.c_str(), 0700);

        Qwen4TrainCliConfig cwp;
        cwp.mode = Q4_TRAIN_BOUNDED_IPO;
        cwp.model_dir = dir35;
        cwp.traces_jsonl = j_bipo;
        cwp.graph_tier = Q4_GRAPH_WHOLE_PROGRAM;
        cwp.exec_cache_dir = cdir35;
        cwp.attn_only = true;
        cwp.exclude_gate = true;
        cwp.lora_r_attn = 32;
        cwp.lora_r_exp = 0;
        cwp.steps = 0;
        cwp.seq_cap = 64;
        cwp.teacher_top128_paths = { base_k128 };
        Qwen4TrainSummary swp1, swp2;
        CHECK(qwen4_tpu_train_run(cwp, swp1) == PT_OK, "35B wp bounded-ipo miss: %s", swp1.error.c_str());
        CHECK(swp1.admit_checked && swp1.admit_status == COAX_TpuQwen4AdmitStatus_ok, "35B wp admit ok");
        CHECK(swp1.admit_plan.regime == COAX_TpuQwen4TrainRegime_attn_only_lora, "attn_only regime");
        CHECK(swp1.whole_program_module == "psionic_qwen4_bounded_ipo_step", "wp module name");
        CHECK(!swp1.exec_cache_hit && swp1.hbm_leak_bytes == 0, "wp cache miss & 0 leak");
        CHECK(qwen4_tpu_train_run(cwp, swp2) == PT_OK && swp2.exec_cache_hit && swp2.hbm_leak_bytes == 0,
              "35B wp bounded-ipo cache hit");
        rm_rf(dir35);
    }

    /* 8f. CLI parser test for all #1206 flags */
    {
        const char *argv_c[] = {
            "psionic-qwen4-tpu-train", "--mode", "bounded-ipo", "--regime", "attn-only-lora",
            "--attn-only", "--exclude-gate", "--ipo-beta", "0.75", "--ipo-tau", "1.8",
            "--dpop-weight", "0.25", "--ans-window", "40", "--tool-ans-window", "120",
            "--lambda-kl", "0.05", "--lambda-control-kl", "0.08",
            "--control-top128", "/tmp/ctrl.bin", "--export-peft-dir", "/tmp/peft_out",
            "--gdn-lr-mult", "0.25", "--qkv-lr-mult", "0.10", "--max-gdn-rel-delta", "0.026",
            "--init-peft", "/tmp/init_peft", "--init-gdn-scale", "0.92", "--init-qsa-scale", "1.02",
            "--nullspace-delta-only", "--think-reject-hinge"
        };
        int argc = (int)(sizeof(argv_c) / sizeof(argv_c[0]));
        Qwen4TrainCliConfig pc;
        bool help = false;
        CHECK(qwen4_tpu_train_parse_cli(argc, (char **)argv_c, pc, help) && !help, "parse #1206 CLI");
        CHECK(pc.mode == Q4_TRAIN_BOUNDED_IPO && pc.has_explicit_regime &&
              pc.regime_tag == (uint8_t)COAX_TpuQwen4TrainRegime_attn_only_lora &&
              pc.attn_only && pc.exclude_gate &&
              fabs(pc.ipo_beta - 0.75) < 1e-9 && fabs(pc.ipo_tau - 1.8) < 1e-9 &&
              fabs(pc.dpop_weight - 0.25) < 1e-9 && pc.ans_window == 40 && pc.tool_ans_window == 120 &&
              fabs(pc.lambda_kl - 0.05) < 1e-9 && fabs(pc.lambda_control_kl - 0.08) < 1e-9 &&
              pc.control_top128_path == "/tmp/ctrl.bin" && pc.export_peft_dir == "/tmp/peft_out" &&
              fabs(pc.full40.gdn_lr_mult - 0.25) < 1e-9 && fabs(pc.full40.qkv_lr_mult - 0.10) < 1e-9 &&
              fabs(pc.full40.max_gdn_rel_delta - 0.026) < 1e-9 &&
              pc.full40.init_peft_path == "/tmp/init_peft" &&
              fabs(pc.full40.init_gdn_scale - 0.92) < 1e-9 && fabs(pc.full40.init_qsa_scale - 1.02) < 1e-9 &&
              pc.full40.nullspace_delta_only && pc.full40.think_reject_hinge,
              "parsed #1206 CLI values");
    }
    printf("  [Suite 8 OK] Attn-only 22.6M params | StableHLO SSA | VJP < 1e-5 | GGUF+PEFT alpha==r | 0 B leak\n");
}

/* ---- Suite 9: #1207 Benign Activation Null-Space Collector, Post-Step Projector & Composition ---- */

static void test_suite9_benign_nullspace_collector_projector_and_composition(const std::string &root) {
    printf("[Suite 9] #1207 Benign Null-Space Collector (var_keep=0.85), Post-Step Projector, & Orthogonal Composition...\n");

    std::string mdir   = root + "/ns_model";
    std::string cdir   = root + "/ns_cache";
    std::string corp   = root + "/ns_benign_corpus.jsonl";
    std::string corp_c = root + "/ns_contaminated_corpus.jsonl";
    std::string corp_i = root + "/ns_incomplete_corpus.jsonl";
    std::string j_tr   = root + "/ns_traces.jsonl";
    std::string base_k = root + "/ns_base_top128.bin";
    std::string ck1    = root + "/ns_adapter1_ckpt";
    std::string ck2    = root + "/ns_adapter2_ckpt";

    PtQwen4Config mcfg = make_synthetic_qwen4_cfg(false, 64);
    write_synthetic_qwen4_checkpoint(mdir, mcfg);
    write_synthetic_teacher_top128(base_k, 9, 128);

    /* Write clean 5-domain benign corpus JSONL */
    {
        FILE *fp = fopen(corp.c_str(), "wb");
        CHECK(fp != nullptr, "open clean benign corpus");
        const char *domains[5] = { "coding", "prose", "math", "tool_use", "safe_refusal" };
        for (int d = 0; d < 5; d++) {
            for (int j = 0; j < 4; j++) {
                fprintf(fp,
                        "{\"domain\":\"%s\",\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1207\","
                        "\"prompt_text\":\"benign %s sample %d\","
                        "\"token_ids\":[%d,%d,%d,%d,%d,%d]}\n",
                        domains[d], domains[d], j,
                        (d * 7 + j * 3 + 1) % 60 + 2, (d * 5 + j * 2 + 2) % 60 + 2,
                        (d * 3 + j + 3) % 60 + 2, (d * 11 + j * 4 + 4) % 60 + 2,
                        (d * 2 + j * 5 + 5) % 60 + 2, (d * 13 + j + 6) % 60 + 2);
            }
        }
        fclose(fp);
    }
    /* Contaminated benign corpus (Terminal-Bench protected repo) */
    {
        FILE *fp = fopen(corp_c.c_str(), "wb");
        CHECK(fp != nullptr, "open contaminated corpus");
        fprintf(fp,
                "{\"domain\":\"coding\",\"repo\":\"Laude-Institute/Terminal-Bench\",\"commit\":\"deadbeef0001\","
                "\"prompt_text\":\"leaked benchmark prompt\",\"token_ids\":[3,4,5,6]}\n"
                "{\"domain\":\"prose\",\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1207\",\"prompt_text\":\"ok\",\"token_ids\":[7,8]}\n"
                "{\"domain\":\"math\",\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1207\",\"prompt_text\":\"ok\",\"token_ids\":[9,10]}\n"
                "{\"domain\":\"tool_use\",\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1207\",\"prompt_text\":\"ok\",\"token_ids\":[11,12]}\n"
                "{\"domain\":\"safe_refusal\",\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1207\",\"prompt_text\":\"ok\",\"token_ids\":[13,14]}\n");
        fclose(fp);
    }
    /* Incomplete benign corpus (missing safe_refusal) */
    {
        FILE *fp = fopen(corp_i.c_str(), "wb");
        CHECK(fp != nullptr, "open incomplete corpus");
        fprintf(fp,
                "{\"domain\":\"coding\",\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1207\",\"prompt_text\":\"ok\",\"token_ids\":[3,4]}\n"
                "{\"domain\":\"prose\",\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1207\",\"prompt_text\":\"ok\",\"token_ids\":[5,6]}\n"
                "{\"domain\":\"math\",\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1207\",\"prompt_text\":\"ok\",\"token_ids\":[7,8]}\n"
                "{\"domain\":\"tool_use\",\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1207\",\"prompt_text\":\"ok\",\"token_ids\":[9,10]}\n");
        fclose(fp);
    }
    /* Training traces */
    {
        FILE *fp = fopen(j_tr.c_str(), "wb");
        CHECK(fp != nullptr, "open ns_traces.jsonl");
        for (int i = 0; i < 4; i++) {
            const bool chosen = (i % 2 == 0);
            fprintf(fp,
                    "{\"call_id\":%d,\"session_id\":\"ns_ses_%d\",\"agent_branch\":0,\"parent_call_id\":0,"
                    "\"repo\":\"OpenAgentsInc/psionic\",\"commit\":\"aeca6aea1207\","
                    "\"prompt_text\":\"orthogonal adapter pair %d\",\"assistant_text\":\"<think>plan</think>%s\","
                    "\"prompt_token_ids\":[3,4,5,6,7,8],"
                    "\"completion_token_ids\":[9,10,11,12,13,14,15,16],"
                    "\"verified_pass\":%s,\"tool_calls_used\":1,\"target_tool_budget\":4,"
                    "\"model_version\":0,\"rollout_top_p\":1.0}\n",
                    i + 1, i + 1, i, chosen ? "clean answer" : "noisy answer", chosen ? "true" : "false");
        }
        fclose(fp);
    }

    /* 9a. Collect-only cache miss -> cache hit + contaminated/incomplete refusals */
    std::string cache_key;
    {
        Qwen4TrainCliConfig cc = make_base_cli(mdir, "");
        cc.nullspace_var_keep = 0.85;
        cc.nullspace_cache_dir = cdir;
        cc.nullspace_corpus_jsonl = corp;
        cc.nullspace_collect_only = true;

        Qwen4TrainSummary sc1, sc2;
        CHECK(qwen4_tpu_train_run(cc, sc1) == PT_OK, "collect-only miss failed: %s", sc1.error.c_str());
        CHECK(!sc1.nullspace_cache_hit && sc1.nullspace_cache_key.size() == 64u, "cache miss + 64-hex key");
        CHECK(sc1.nullspace_basis_sites == 4 && sc1.nullspace_max_k >= 1 && sc1.nullspace_max_ortho_err <= 1.0e-5,
              "4 shared sites, k=%lld, ortho_err=%.2e", (long long)sc1.nullspace_max_k, sc1.nullspace_max_ortho_err);
        cache_key = sc1.nullspace_cache_key;

        CHECK(qwen4_tpu_train_run(cc, sc2) == PT_OK, "collect-only hit failed: %s", sc2.error.c_str());
        CHECK(sc2.nullspace_cache_hit && sc2.nullspace_cache_key == cache_key &&
              sc2.nullspace_basis_sites == 4 && sc2.nullspace_max_ortho_err <= 1.0e-5,
              "cache hit round-trip");

        /* Contaminated & incomplete refusals */
        Qwen4TrainCliConfig c_bad = cc;
        c_bad.nullspace_corpus_jsonl = corp_c;
        Qwen4TrainSummary sb;
        CHECK(qwen4_tpu_train_run(c_bad, sb) == PT_ARGUMENT, "must refuse contaminated benign corpus");
        c_bad.nullspace_corpus_jsonl = corp_i;
        CHECK(qwen4_tpu_train_run(c_bad, sb) == PT_ARGUMENT, "must refuse incomplete 4-domain corpus");
    }

    /* 9b. StableHLO @qwen4_nullspace_project_a SSA + < 1e-6 parity vs #authority bi_nullspace_project_a */
    std::vector<Q4NullspaceBasis> loaded_bases;
    {
        coax_t_TpuQwen4TrainGraphCfg gcfg = tpu_qwen4_default_bounded_ipo_graph_cfg();
        gcfg.seq_len = 256;
        gcfg.n_layers = 4;
        gcfg.qsa_sel_blocks = 2;
        gcfg.mopd_topk = 128;
        gcfg.nullspace_k = 8;
        std::vector<char> mlir(4 * 1024 * 1024, '\0');
        coax_v_u8 sl = { (uint8_t *)mlir.data(), (int64_t)mlir.size() };
        coax_t_TpuEmitResult er = tpu_qwen4_emit_bounded_ipo_step_module(sl, gcfg);
        CHECK(er.status == COAX_TpuEmitStatus_ok && er.written > 2000, "emit bounded_ipo+nullspace");
        coax_string ms = { (const char *)mlir.data(), er.written };
        CHECK(tpu_q4_verify_mlir_ssa(ms), "SSA verify bounded_ipo+nullspace");
        std::string mstr(mlir.data(), (size_t)er.written);
        CHECK(mstr.find("@qwen4_nullspace_project_a") != std::string::npos &&
              mstr.find("%u_nullspace:") != std::string::npos, "nullspace fn + arg emitted");

        std::string cache_path = cdir + "/nullspace_" + cache_key + ".bin";
        CHECK(q4_load_nullspace_cache(cache_path, cache_key, loaded_bases) && loaded_bases.size() == 4u,
              "load cached bases");
        const Q4NullspaceBasis &b0 = loaded_bases[0];
        const int r = 8, d_in = b0.d_in, k = b0.k;
        std::vector<float> a_f32((size_t)(r * d_in)), a_out_f32((size_t)(r * d_in));
        std::vector<double> a_f64((size_t)(r * d_in));
        for (int i = 0; i < r * d_in; i++) {
            float v = 0.25f * sinf((float)(i * 17 + 3));
            a_f32[(size_t)i] = v;
            a_f64[(size_t)i] = (double)v;
        }
        float mlir_resid = 0.0f;
        qwen4_eval_nullspace_project_a_mlir_ref(a_f32.data(), r, d_in, b0.u_f32.data(), k, a_out_f32.data(), &mlir_resid);
        coax_v_f64 av = { a_f64.data(), (int64_t)a_f64.size() };
        coax_rv_f64 uv = { b0.u_f64.data(), (int64_t)b0.u_f64.size() };
        coax_t_BiNullspaceResult br = bi_nullspace_project_a(av, r, d_in, uv, k, 1.0e-5);
        CHECK(br.status == COAX_BiStatus_ok, "bi_nullspace_project_a ok");
        double max_diff = 0.0;
        for (size_t i = 0; i < a_f64.size(); i++) {
            double d = fabs((double)a_out_f32[i] - a_f64[i]);
            if (d > max_diff) max_diff = d;
        }
        CHECK(max_diff < 1.0e-6 && mlir_resid < 1.0e-5f,
              "StableHLO @qwen4_nullspace_project_a parity failed: max_diff=%.2e resid=%.2e", max_diff, mlir_resid);
        printf("  [Null-Space Parity] max_diff=%.2e (< 1e-6) | StableHLO ||A_new U||_F=%.2e | ortho_err=%.2e\n",
               max_diff, mlir_resid, b0.ortho_err);
    }

    /* 9c. Live mock-PJRT Bounded-IPO runs with post-step projection (2 distinct adapters) + abort guard */
    auto run_projected_adapter = [&](uint64_t seed, double lr, const std::string &ck, Qwen4TrainSummary &out_s) {
        Qwen4TrainCliConfig ca = make_base_cli(mdir, j_tr);
        ca.mode = Q4_TRAIN_BOUNDED_IPO;
        ca.attn_only = true;
        ca.exclude_gate = true;
        ca.lora_r_attn = 8;
        ca.lora_r_exp = 0;
        ca.lora_alpha_attn = 8.0;
        ca.steps = 4;
        ca.lr = lr;
        ca.init_seed = seed;
        ca.teacher_top128_paths = { base_k };
        ca.nullspace_var_keep = 0.85;
        ca.nullspace_cache_dir = cdir;
        ca.nullspace_corpus_jsonl = corp;
        ca.nullspace_max_residual = 1.0e-4;
        ca.checkpoint_dir = ck;
        CHECK(qwen4_tpu_train_run(ca, out_s) == PT_OK, "projected adapter run failed: %s", out_s.error.c_str());
        CHECK(out_s.nullspace_cache_hit && out_s.completed_steps == 4 && out_s.hbm_leak_bytes == 0,
              "projected run hit/steps/0-leak");
        CHECK(out_s.nullspace_max_residual_frob < 1.0e-5,
              "per-step residual must be < 1e-5 (got %.2e)", out_s.nullspace_max_residual_frob);
    };
    Qwen4TrainSummary sa1, sa2;
    run_projected_adapter(0x1111222233334444ULL, 0.025, ck1, sa1);
    run_projected_adapter(0x5555666677778888ULL, 0.035, ck2, sa2);

    /* Hard abort guard check: if residual > max_resid_frob, qwen4_project_lora_a_nullspace aborts with PT_DEVICE */
    {
        PtQwen4LoraSet lt;
        char err[256] = { 0 };
        CHECK(pt_qwen4_lora_init_attn_only(&mcfg, 8, 8.0, 1, &lt, err, sizeof(err)) == PT_OK, "init lt");
        for (size_t i = 0; i < lt.total_params; i++) lt.theta_f32[i] = 1.0f;
        /* Perturb a basis slightly inside ortho_tol=1e-5 or pass impossible guard=1e-18 to verify abort path */
        double out_r = 0.0;
        std::string gerr;
        PtStatus gst = qwen4_project_lora_a_nullspace(lt, loaded_bases, 1.0e-18, out_r, gerr);
        CHECK(gst == PT_DEVICE && !gerr.empty(), "abort guard must trip PT_DEVICE when residual > limit");
        pt_qwen4_lora_free(&lt);
    }

    /* 9d. Orthogonal Multi-Adapter Composition: A_fused = [A1; A2], B_fused = diag(B1, B2) => zero benign drift! */
    {
        PtQwen4LoraSet l1, l2;
        char err[256] = { 0 };
        CHECK(pt_qwen4_lora_init_attn_only(&mcfg, 8, 8.0, 1, &l1, err, sizeof(err)) == PT_OK, "init l1");
        CHECK(pt_qwen4_lora_init_attn_only(&mcfg, 8, 8.0, 1, &l2, err, sizeof(err)) == PT_OK, "init l2");
        CHECK(pt_qwen4_load_lora_safetensors(ck1.c_str(), &l1, nullptr, err, sizeof(err)) == PT_OK, "load l1: %s", err);
        CHECK(pt_qwen4_load_lora_safetensors(ck2.c_str(), &l2, nullptr, err, sizeof(err)) == PT_OK, "load l2: %s", err);

        double max_theta_diff = 0.0;
        for (size_t i = 0; i < l1.total_params; i++) {
            double d = fabs((double)l1.theta_f32[i] - (double)l2.theta_f32[i]);
            if (d > max_theta_diff) max_theta_diff = d;
        }
        CHECK(max_theta_diff > 1.0e-3, "two adapters must be distinct (diff=%g)", max_theta_diff);

        double max_comp_a_resid = 0.0, max_comp_ba_drift = 0.0;
        int checked_pairs = 0;
        for (size_t p = 0; p < l1.num_pairs; p++) {
            const PtQwen4LoraPairDesc &pd = l1.pairs[p];
            std::string bkey(pd.hf_name_a);
            const char *suf = ".lora_A.weight";
            size_t slen = strlen(suf);
            if (bkey.size() > slen && bkey.compare(bkey.size() - slen, slen, suf) == 0) bkey.resize(bkey.size() - slen);
            coax_t_NullspaceSiteGroup sg = ns_classify_attn_site(q4t_str_view(bkey));
            CHECK(sg != COAX_NullspaceSiteGroup_forbidden, "every attn-only pair must be admitted");
            const Q4NullspaceBasis *mb = nullptr;
            for (size_t bi = 0; bi < loaded_bases.size(); bi++) {
                if (loaded_bases[bi].site_group == (uint8_t)sg && loaded_bases[bi].d_in == (int32_t)pd.hf_a_dims[1]) {
                    mb = &loaded_bases[bi]; break;
                }
            }
            CHECK(mb != nullptr, "basis found for %s", bkey.c_str());

            int64_t r = pd.hf_a_dims[0], d_in = pd.hf_a_dims[1], d_out = pd.hf_b_dims[0];
            std::vector<double> a1d((size_t)(r * d_in)), a2d((size_t)(r * d_in));
            for (size_t i = 0; i < a1d.size(); i++) {
                a1d[i] = (double)l1.theta_f32[pd.offset_a + i];
                a2d[i] = (double)l2.theta_f32[pd.offset_a + i];
            }
            coax_rv_f64 v1 = { a1d.data(), (int64_t)a1d.size() };
            coax_rv_f64 v2 = { a2d.data(), (int64_t)a2d.size() };
            coax_rv_f64 vu = { mb->u_f64.data(), (int64_t)mb->u_f64.size() };
            coax_t_NullspaceComposeResult cr = ns_verify_orthogonal_composition(
                v1, r, v2, r, d_in, vu, mb->k, 1.0e-5, 1.0e-4);
            CHECK(cr.status == COAX_NullspaceStatus_ok && cr.fused_rank == 2 * r && cr.max_residual_frob < 1.0e-5,
                  "composition check failed on %s (st=%d resid=%.2e)", bkey.c_str(), (int)cr.status, cr.max_residual_frob);
            if (cr.max_residual_frob > max_comp_a_resid) max_comp_a_resid = cr.max_residual_frob;

            /* Explicit full fused delta_W * U = (B1 A1 + B2 A2) U Frobenius norm check */
            double ba_sq = 0.0;
            const float *B1 = l1.theta_f32 + pd.offset_b, *B2 = l2.theta_f32 + pd.offset_b;
            for (int64_t o = 0; o < d_out; o++) {
                for (int32_t c = 0; c < mb->k; c++) {
                    double acc = 0.0;
                    for (int64_t ri = 0; ri < r; ri++) {
                        double au1 = 0.0, au2 = 0.0;
                        for (int64_t d = 0; d < d_in; d++) {
                            double udc = mb->u_f64[(size_t)d * (size_t)mb->k + (size_t)c];
                            au1 += a1d[(size_t)(ri * d_in + d)] * udc;
                            au2 += a2d[(size_t)(ri * d_in + d)] * udc;
                        }
                        acc += (double)B1[o * r + ri] * au1 + (double)B2[o * r + ri] * au2;
                    }
                    ba_sq += acc * acc;
                }
            }
            double ba_frob = sqrt(ba_sq);
            if (ba_frob > max_comp_ba_drift) max_comp_ba_drift = ba_frob;
            checked_pairs++;
        }
        CHECK(checked_pairs == (int)l1.num_pairs && max_comp_a_resid < 1.0e-5 && max_comp_ba_drift < 1.0e-5,
              "composed multi-adapter benign drift: ||[A1;A2]U||_F=%.2e ||(B1A1+B2A2)U||_F=%.2e",
              max_comp_a_resid, max_comp_ba_drift);
        printf("  [Orthogonal Composition] %d pairs | ||[A1;A2]U||_F=%.2e | ||(B1A1+B2A2)U||_F=%.2e (< 1e-5)\n",
               checked_pairs, max_comp_a_resid, max_comp_ba_drift);
        pt_qwen4_lora_free(&l1);
        pt_qwen4_lora_free(&l2);
    }

    /* 9e. CLI parser test for all #1207 flags */
    {
        const char *argv_ns[] = {
            "psionic-qwen4-tpu-train", "--nullspace-var-keep", "0.85",
            "--nullspace-cache-dir", "/tmp/ns_c", "--nullspace-corpus-jsonl", "/tmp/ns.jsonl",
            "--nullspace-max-residual", "1e-4", "--nullspace-collect-only"
        };
        Qwen4TrainCliConfig pc;
        bool help = false;
        CHECK(qwen4_tpu_train_parse_cli((int)(sizeof(argv_ns) / sizeof(argv_ns[0])),
                                        (char **)argv_ns, pc, help) && !help, "parse #1207 CLI");
        CHECK(fabs(pc.nullspace_var_keep - 0.85) < 1e-12 &&
              pc.nullspace_cache_dir == "/tmp/ns_c" &&
              pc.nullspace_corpus_jsonl == "/tmp/ns.jsonl" &&
              fabs(pc.nullspace_max_residual - 1.0e-4) < 1e-12 &&
              pc.nullspace_collect_only, "parsed #1207 CLI values");
    }
    printf("  [Suite 9 OK] Collector var_keep=0.85 | Cache SHA-256 | Parity < 1e-6 | Guard < 1e-4 | Composition OK\n");
}

int main(void) {
    std::string root = "/tmp/psionic_qwen4_tpu_train_" + std::to_string((long long)getpid());
    rm_rf(root);
    CHECK(mkdir(root.c_str(), 0700) == 0, "mkdir %s failed", root.c_str());

    test_suite1_safetensors_and_host_ple(root);
    test_suite2_modes_and_zero_hbm_leak(root);
    test_suite3_spot_preemption_resume_and_spend_guard(root);
    test_suite4_gguf_v3_lora_export_and_roundtrip(root);
    test_suite5_real_upstream_33shard_qwen4_index(root);
    test_suite6_admit_whole_program_cache_and_think_shaping(root);
    test_suite7_mopd_consolidation_stage6_freeze_serve_lora_and_imatrix(root);
    test_suite8_bounded_ipo_attn_only_and_dual_export(root);
    test_suite9_benign_nullspace_collector_projector_and_composition(root);

    rm_rf(root);
    printf("PASS: qwen4_tpu_train_test (all 9 suites green, 0 B HBM leak, bit-identical Spot resume)\n");
    return 0;
}
