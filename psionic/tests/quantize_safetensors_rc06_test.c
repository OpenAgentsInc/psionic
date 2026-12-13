/* Firm reason: 5 (end-to-end C11 & ASan/UBSan verification harness for RC-06 #1249 psionic-quantize-safetensors: tests 40-layer Qwen4 Safetensors streaming, L11-L24 surgical LoRA 26/40 outer-layer 0.0 FP64 delta, CU_TENSOR_MAP_SWIZZLE_64B TMA round-trip, Hopper FP8 <= 0.005 & Blackwell MXFP8+NVFP4 <= 0.020 KL gates, and Ed25519+ML-DSA-65 manifest verification + tamper refusal) */
#define PSIONIC_QUANTIZE_NO_MAIN 1
#include "../tools/psionic-quantize-safetensors.c"

#include <assert.h>

static uint16_t rc06_f32_to_bf16(float x) {
    uint32_t u = pq4_f32_to_bits(x);
    if ((u & 0x7fffffffu) == 0u) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

typedef struct {
    char        name[PQ4_MAX_NAME];
    Pq4Dtype    dt;
    int         ndims;
    int64_t     dims[8];
    const void *data;
    size_t      nbytes;
} Rc06MemTensor;

static int rc06_write_st_file(const char *path, const Rc06MemTensor *tensors, int n_tensors) {
    Pq4OutPlan pl;
    memset(&pl, 0, sizeof(pl));
    int cap = 0;
    for (int i = 0; i < n_tensors; i++) {
        if (pq4_out_plan_add(&pl, &cap, tensors[i].name, tensors[i].dt,
                             tensors[i].ndims, tensors[i].dims) != 0) {
            pq4_out_plan_free(&pl);
            return -1;
        }
    }
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { pq4_out_plan_free(&pl); return -1; }
    char err[256] = {0};
    if (pq4_write_safetensors_header(fd, &pl, "bf16-upstream-fixture", "none", 0, err, sizeof(err)) != 0) {
        close(fd); pq4_out_plan_free(&pl); return -1;
    }
    for (int i = 0; i < n_tensors; i++) {
        if (pq4_pwrite_exact(fd, tensors[i].data, tensors[i].nbytes,
                             pl.data_offset + pl.entries[i].rel_begin) != 0) {
            close(fd); pq4_out_plan_free(&pl); return -1;
        }
    }
    close(fd);
    pq4_out_plan_free(&pl);
    return 0;
}

static uint16_t *rc06_make_bf16_weights(int64_t elems, int64_t fan_in, uint64_t seed) {
    uint16_t *buf = (uint16_t *)malloc((size_t)elems * sizeof(uint16_t));
    assert(buf != NULL);
    double scale = 0.85 / sqrt((double)fan_in);
    uint64_t s = seed ^ 0x9e3779b97f4a7c15ULL;
    for (int64_t i = 0; i < elems; i++) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        uint64_t r = s * 2685821657736338717ULL;
        double u = ((double)((int64_t)(r & 0xffffu) - 32768) / 32768.0);
        buf[i] = rc06_f32_to_bf16((float)(u * scale));
    }
    return buf;
}

static void rc06_b64_encode(const uint8_t *src, size_t len, char *out) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t oi = 0;
    for (size_t i = 0; i < len; i += 3u) {
        uint32_t b0 = src[i];
        uint32_t b1 = (i + 1u < len) ? src[i + 1u] : 0u;
        uint32_t b2 = (i + 2u < len) ? src[i + 2u] : 0u;
        uint32_t tr = (b0 << 16) | (b1 << 8) | b2;
        out[oi++] = tbl[(tr >> 18) & 63u];
        out[oi++] = tbl[(tr >> 12) & 63u];
        out[oi++] = (i + 1u < len) ? tbl[(tr >> 6) & 63u] : '=';
        out[oi++] = (i + 2u < len) ? tbl[tr & 63u] : '=';
    }
    out[oi] = '\0';
}

/* Builds a 2-shard 40-layer miniature Qwen4 BF16 checkpoint + L11..L24 surgical LoRA. */
static void rc06_build_fixture(const char *base_dir, const char *lora_dir, int corrupt_outer_l5) {
    assert(pq4_mkdir_p(base_dir) == 0);
    assert(pq4_mkdir_p(lora_dir) == 0);
    char rec_dir[PQ4_MAX_PATH];
    snprintf(rec_dir, sizeof(rec_dir), "%s/receipts", lora_dir);
    assert(pq4_mkdir_p(rec_dir) == 0);

    const int n_layer = 40;
    const int64_t D = 128;
    const int64_t V = 320;      /* >= 276 + 44 base/special tokens, dvocab_rows = 64 */
    const int64_t E = 4;        /* 4 routed experts; 4 * 64 = 256 rows (divisible by 64!) */
    const int64_t FF_EXP = 128; /* cols for down_proj = 128 (divisible by 128!) */
    const int64_t GU_ROWS = 2 * FF_EXP; /* 256 */
    const int64_t SH_FF = 128;
    const int64_t LORA_R = 8;

    Rc06MemTensor *sh1 = (Rc06MemTensor *)calloc(512, sizeof(Rc06MemTensor));
    Rc06MemTensor *sh2 = (Rc06MemTensor *)calloc(512, sizeof(Rc06MemTensor));
    void **allocs      = (void **)calloc(2048, sizeof(void *));
    int n1 = 0, n2 = 0, na = 0;

    /* Root & Sensitivity Ladder tensors (put embed_tokens + layers 0..19 in shard 1; layers 20..39 + lm_head + visual + PLE in shard 2) */
    uint16_t *w_emb = rc06_make_bf16_weights(V * D, D, 101ULL);
    allocs[na++] = w_emb;
    sh1[n1++] = (Rc06MemTensor){ "model.language_model.embed_tokens.weight", PQ4_DT_BF16, 2, { V, D, 0, 0 }, w_emb, (size_t)(V * D * 2) };

    for (int il = 0; il < n_layer; il++) {
        Rc06MemTensor *dst = (il < 20) ? sh1 : sh2;
        int *nd = (il < 20) ? &n1 : &n2;
        int is_qsa = ((il % 4) == 3);
        char nm[PQ4_MAX_NAME];

        if (is_qsa) {
            /* q_proj [256, 128], k_proj [128, 128], v_proj [128, 128], o_proj [128, 128] */
            uint16_t *wq = rc06_make_bf16_weights(256 * D, D, 1000ULL + (uint64_t)il * 11ULL);
            uint16_t *wk = rc06_make_bf16_weights(128 * D, D, 1001ULL + (uint64_t)il * 11ULL);
            uint16_t *wv = rc06_make_bf16_weights(128 * D, D, 1002ULL + (uint64_t)il * 11ULL);
            uint16_t *wo = rc06_make_bf16_weights(D * 128, 128, 1003ULL + (uint64_t)il * 11ULL);
            allocs[na++] = wq; allocs[na++] = wk; allocs[na++] = wv; allocs[na++] = wo;

            snprintf(nm, sizeof(nm), "model.language_model.layers.%d.self_attn.q_proj.weight", il);
            dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { 256, D, 0, 0 }, wq, (size_t)(256 * D * 2) };
            strcpy(dst[*nd - 1].name, nm);

            snprintf(nm, sizeof(nm), "model.language_model.layers.%d.self_attn.k_proj.weight", il);
            dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { 128, D, 0, 0 }, wk, (size_t)(128 * D * 2) };
            strcpy(dst[*nd - 1].name, nm);

            snprintf(nm, sizeof(nm), "model.language_model.layers.%d.self_attn.v_proj.weight", il);
            dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { 128, D, 0, 0 }, wv, (size_t)(128 * D * 2) };
            strcpy(dst[*nd - 1].name, nm);

            snprintf(nm, sizeof(nm), "model.language_model.layers.%d.self_attn.o_proj.weight", il);
            dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { D, 128, 0, 0 }, wo, (size_t)(D * 128 * 2) };
            strcpy(dst[*nd - 1].name, nm);
        } else {
            /* GDN: in_proj_qkv [256, 128], in_proj_z [128, 128], out_proj [128, 128] */
            uint16_t *wqkv = rc06_make_bf16_weights(256 * D, D, 2000ULL + (uint64_t)il * 13ULL);
            uint16_t *wz   = rc06_make_bf16_weights(128 * D, D, 2001ULL + (uint64_t)il * 13ULL);
            uint16_t *wout = rc06_make_bf16_weights(D * 128, 128, 2002ULL + (uint64_t)il * 13ULL);
            allocs[na++] = wqkv; allocs[na++] = wz; allocs[na++] = wout;

            snprintf(nm, sizeof(nm), "model.language_model.layers.%d.linear_attn.in_proj_qkv.weight", il);
            dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { 256, D, 0, 0 }, wqkv, (size_t)(256 * D * 2) };
            strcpy(dst[*nd - 1].name, nm);

            snprintf(nm, sizeof(nm), "model.language_model.layers.%d.linear_attn.in_proj_z.weight", il);
            dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { 128, D, 0, 0 }, wz, (size_t)(128 * D * 2) };
            strcpy(dst[*nd - 1].name, nm);

            snprintf(nm, sizeof(nm), "model.language_model.layers.%d.linear_attn.out_proj.weight", il);
            dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { D, 128, 0, 0 }, wout, (size_t)(D * 128 * 2) };
            strcpy(dst[*nd - 1].name, nm);
        }

        /* Shared expert + Router gate (BF16 sensitivity ladder) + 3D Routed MoE */
        uint16_t *wsg = rc06_make_bf16_weights(SH_FF * D, D, 3000ULL + (uint64_t)il);
        uint16_t *wsu = rc06_make_bf16_weights(SH_FF * D, D, 3100ULL + (uint64_t)il);
        uint16_t *wsd = rc06_make_bf16_weights(D * SH_FF, SH_FF, 3200ULL + (uint64_t)il);
        uint16_t *wrt = rc06_make_bf16_weights(E * D, D, 3300ULL + (uint64_t)il);
        uint16_t *wgu = rc06_make_bf16_weights(E * GU_ROWS * D, D, 3400ULL + (uint64_t)il);
        uint16_t *wdn = rc06_make_bf16_weights(E * D * FF_EXP, FF_EXP, 3500ULL + (uint64_t)il);
        allocs[na++] = wsg; allocs[na++] = wsu; allocs[na++] = wsd;
        allocs[na++] = wrt; allocs[na++] = wgu; allocs[na++] = wdn;

        snprintf(nm, sizeof(nm), "model.language_model.layers.%d.mlp.shared_expert.gate_proj.weight", il);
        dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { SH_FF, D, 0, 0 }, wsg, (size_t)(SH_FF * D * 2) };
        strcpy(dst[*nd - 1].name, nm);

        snprintf(nm, sizeof(nm), "model.language_model.layers.%d.mlp.shared_expert.up_proj.weight", il);
        dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { SH_FF, D, 0, 0 }, wsu, (size_t)(SH_FF * D * 2) };
        strcpy(dst[*nd - 1].name, nm);

        snprintf(nm, sizeof(nm), "model.language_model.layers.%d.mlp.shared_expert.down_proj.weight", il);
        dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { D, SH_FF, 0, 0 }, wsd, (size_t)(D * SH_FF * 2) };
        strcpy(dst[*nd - 1].name, nm);

        snprintf(nm, sizeof(nm), "model.language_model.layers.%d.mlp.gate.weight", il);
        dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 2, { E, D, 0, 0 }, wrt, (size_t)(E * D * 2) };
        strcpy(dst[*nd - 1].name, nm);

        snprintf(nm, sizeof(nm), "model.language_model.layers.%d.mlp.experts.gate_up_proj", il);
        dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 3, { E, GU_ROWS, D, 0 }, wgu, (size_t)(E * GU_ROWS * D * 2) };
        strcpy(dst[*nd - 1].name, nm);

        snprintf(nm, sizeof(nm), "model.language_model.layers.%d.mlp.experts.down_proj", il);
        dst[(*nd)++] = (Rc06MemTensor){ "", PQ4_DT_BF16, 3, { E, D, FF_EXP, 0 }, wdn, (size_t)(E * D * FF_EXP * 2) };
        strcpy(dst[*nd - 1].name, nm);
    }

    /* Sensitivity Ladder: lm_head.weight, visual pos_embed, PLE I64 offsets */
    uint16_t *w_lm  = rc06_make_bf16_weights(V * D, D, 9001ULL);
    uint16_t *w_vis = rc06_make_bf16_weights(16 * D, D, 9002ULL);
    int64_t  *w_ple = (int64_t *)calloc(16, sizeof(int64_t));
    for (int i = 0; i < 16; i++) w_ple[i] = (int64_t)i * 1024;
    allocs[na++] = w_lm; allocs[na++] = w_vis; allocs[na++] = w_ple;

    sh2[n2++] = (Rc06MemTensor){ "lm_head.weight", PQ4_DT_BF16, 2, { V, D, 0, 0, 0, 0, 0, 0 }, w_lm, (size_t)(V * D * 2) };
    sh2[n2++] = (Rc06MemTensor){ "model.visual.patch_embed.proj.weight", PQ4_DT_BF16, 5, { 2, 2, 2, 4, 8, 0, 0, 0 }, w_vis, (size_t)(16 * D * 2) };
    sh2[n2++] = (Rc06MemTensor){ "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", PQ4_DT_I64, 1, { 16, 0, 0, 0, 0, 0, 0, 0 }, w_ple, 16 * 8u };

    char s1_path[PQ4_MAX_PATH], s2_path[PQ4_MAX_PATH], idx_path[PQ4_MAX_PATH], tik_path[PQ4_MAX_PATH];
    snprintf(s1_path, sizeof(s1_path), "%s/model-00001-of-00002.safetensors", base_dir);
    snprintf(s2_path, sizeof(s2_path), "%s/model-00002-of-00002.safetensors", base_dir);
    assert(rc06_write_st_file(s1_path, sh1, n1) == 0);
    assert(rc06_write_st_file(s2_path, sh2, n2) == 0);

    /* Write model.safetensors.index.json */
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", base_dir);
    FILE *ifp = fopen(idx_path, "wb");
    assert(ifp != NULL);
    fprintf(ifp, "{\n  \"metadata\": {\"total_size\": 1000000},\n  \"weight_map\": {\n");
    for (int i = 0; i < n1; i++) {
        fprintf(ifp, "    \"%s\": \"model-00001-of-00002.safetensors\",\n", sh1[i].name);
    }
    for (int i = 0; i < n2; i++) {
        fprintf(ifp, "    \"%s\": \"model-00002-of-00002.safetensors\"%s\n",
                sh2[i].name, (i + 1 < n2) ? "," : "");
    }
    fprintf(ifp, "  }\n}\n");
    fclose(ifp);

    /* Write tiktoken.model with base tokens 0..299 (ranks 256..280 ASCII priority, 281..299 binary 0xFF non-priority) */
    snprintf(tik_path, sizeof(tik_path), "%s/tiktoken.model", base_dir);
    FILE *tfp = fopen(tik_path, "wb");
    assert(tfp != NULL);
    for (int r = 0; r < 300; r++) {
        uint8_t tok[4];
        size_t tlen = 1;
        if (r < 256) {
            tok[0] = (uint8_t)r;
        } else if (r < 280) {
            tok[0] = 'f'; tok[1] = 'n'; tok[2] = (uint8_t)('0' + (r - 256) % 10); tlen = 3;
        } else {
            tok[0] = 0xffu; tok[1] = (uint8_t)r; tlen = 2; /* invalid UTF-8 -> non-priority */
        }
        char b64[16];
        rc06_b64_encode(tok, tlen, b64);
        fprintf(tfp, "%s %d\n", b64, r);
    }
    fclose(tfp);

    /* Write surgical v15_L11_24 LoRA adapter (200 F32 tensors across 40 layers; outer 26 layers have B == 0.0f) */
    Rc06MemTensor *lt = (Rc06MemTensor *)calloc(256, sizeof(Rc06MemTensor));
    int nl = 0;
    for (int il = 0; il < n_layer; il++) {
        int is_qsa = ((il % 4) == 3);
        int active = (il >= 11 && il <= 24) || (corrupt_outer_l5 && il == 5);
        const char *targets[4];
        int64_t t_rows[4], t_cols[4];
        int nt = 0;
        if (is_qsa) {
            targets[0] = "self_attn.q_proj"; t_rows[0] = 256; t_cols[0] = D;
            targets[1] = "self_attn.k_proj"; t_rows[1] = 128; t_cols[1] = D;
            targets[2] = "self_attn.v_proj"; t_rows[2] = 128; t_cols[2] = D;
            targets[3] = "self_attn.o_proj"; t_rows[3] = D;   t_cols[3] = 128;
            nt = 4;
        } else {
            targets[0] = "linear_attn.in_proj_qkv"; t_rows[0] = 256; t_cols[0] = D;
            targets[1] = "linear_attn.out_proj";    t_rows[1] = D;   t_cols[1] = 128;
            nt = 2;
        }
        for (int j = 0; j < nt; j++) {
            float *la = (float *)malloc((size_t)(LORA_R * t_cols[j]) * sizeof(float));
            float *lb = (float *)calloc((size_t)(t_rows[j] * LORA_R), sizeof(float));
            allocs[na++] = la; allocs[na++] = lb;
            for (int64_t k = 0; k < LORA_R * t_cols[j]; k++) {
                la[k] = 0.01f * cosf((float)(k + il * 7 + j));
            }
            if (active) {
                for (int64_t k = 0; k < t_rows[j] * LORA_R; k++) {
                    lb[k] = 0.005f * sinf((float)(k + il * 13 + j));
                }
            }
            char na_s[PQ4_MAX_NAME], nb_s[PQ4_MAX_NAME];
            snprintf(na_s, sizeof(na_s), "base_model.model.model.language_model.layers.%d.%s.lora_A.weight", il, targets[j]);
            snprintf(nb_s, sizeof(nb_s), "base_model.model.model.language_model.layers.%d.%s.lora_B.weight", il, targets[j]);
            lt[nl++] = (Rc06MemTensor){ "", PQ4_DT_F32, 2, { LORA_R, t_cols[j], 0, 0 }, la, (size_t)(LORA_R * t_cols[j] * 4) };
            strcpy(lt[nl - 1].name, na_s);
            lt[nl++] = (Rc06MemTensor){ "", PQ4_DT_F32, 2, { t_rows[j], LORA_R, 0, 0 }, lb, (size_t)(t_rows[j] * LORA_R * 4) };
            strcpy(lt[nl - 1].name, nb_s);
        }
    }
    assert(nl == 200);
    char lst_path[PQ4_MAX_PATH], lcfg_path[PQ4_MAX_PATH], lrec_path[PQ4_MAX_PATH];
    snprintf(lst_path, sizeof(lst_path), "%s/adapter_model.safetensors", lora_dir);
    assert(rc06_write_st_file(lst_path, lt, nl) == 0);

    snprintf(lcfg_path, sizeof(lcfg_path), "%s/adapter_config.json", lora_dir);
    FILE *cfp = fopen(lcfg_path, "wb");
    assert(cfp != NULL);
    fprintf(cfp, "{\"r\": 8, \"lora_alpha\": 8, \"use_rslora\": false, \"scale_prefolded\": true}\n");
    fclose(cfp);

    snprintf(lrec_path, sizeof(lrec_path), "%s/receipts/decontam_6gram_receipt.json", lora_dir);
    FILE *rfp = fopen(lrec_path, "wb");
    assert(rfp != NULL);
    fprintf(rfp, "{\"admitted_6gram_overlaps\": 0}\n");
    fclose(rfp);

    for (int i = 0; i < na; i++) free(allocs[i]);
    free(allocs);
    free(sh1);
    free(sh2);
    free(lt);
}

int main(void) {
    char root_tmp[PQ4_MAX_PATH];
    snprintf(root_tmp, sizeof(root_tmp), "%s/rc06-test-%ld",
             getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (long)getpid());
    assert(pq4_mkdir_p(root_tmp) == 0);

    char base_dir[PQ4_MAX_PATH], lora_dir[PQ4_MAX_PATH], bad_lora_dir[PQ4_MAX_PATH];
    char hp_dir[PQ4_MAX_PATH], bw_dir[PQ4_MAX_PATH], hp_nolo_dir[PQ4_MAX_PATH], keys_json[PQ4_MAX_PATH];
    snprintf(base_dir, sizeof(base_dir), "%s/bf16", root_tmp);
    snprintf(lora_dir, sizeof(lora_dir), "%s/lora_v15", root_tmp);
    snprintf(bad_lora_dir, sizeof(bad_lora_dir), "%s/lora_bad_l5", root_tmp);
    snprintf(hp_dir, sizeof(hp_dir), "%s/out_hopper_fp8", root_tmp);
    snprintf(bw_dir, sizeof(bw_dir), "%s/out_blackwell_nvfp4", root_tmp);
    snprintf(hp_nolo_dir, sizeof(hp_nolo_dir), "%s/out_hopper_nolo", root_tmp);
    snprintf(keys_json, sizeof(keys_json), "%s/keys.json", root_tmp);

    rc06_build_fixture(base_dir, lora_dir, 0);
    rc06_build_fixture(base_dir, bad_lora_dir, 1);

    /* 1. Export baseline (no LoRA) to verify 26/40 outer layers are bit-for-bit identical in quantized output! */
    Pq4ExportConfig cfg_nolo;
    memset(&cfg_nolo, 0, sizeof(cfg_nolo));
    cfg_nolo.in_dir = base_dir;
    cfg_nolo.out_hopper_fp8 = hp_nolo_dir;
    cfg_nolo.dvocab_rows = 64;
    cfg_nolo.calib_tokens = 64;
    cfg_nolo.eval_kl_tokens = 8;
    cfg_nolo.jobs = 4;
    char err[512] = {0};
    Pq4ExportReceipt rec_nolo;
    assert(pq4_run_export(&cfg_nolo, &rec_nolo, err, sizeof(err)) == 0);

    /* 2. Full export with surgical L11..L24 LoRA -> Hopper-FP8 + Blackwell-NVFP4 + PQ signing + KL gates */
    char lora_st_path[PQ4_MAX_PATH], expected_lora_sha[65];
    snprintf(lora_st_path, sizeof(lora_st_path), "%s/adapter_model.safetensors", lora_dir);
    assert(pq4_sha256_file_hex(lora_st_path, NULL, expected_lora_sha) == 0);

    Pq4ExportConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.in_dir = base_dir;
    cfg.lora_dir = lora_dir;
    cfg.expect_lora_sha256 = expected_lora_sha;
    cfg.active_lo = 11;
    cfg.active_hi = 24;
    cfg.out_hopper_fp8 = hp_dir;
    cfg.out_blackwell_nvfp4 = bw_dir;
    cfg.ephemeral_keys_json_out = keys_json;
    cfg.dvocab_rows = 64;
    cfg.calib_tokens = 64;
    cfg.eval_kl_tokens = 12;
    cfg.jobs = 4;

    Pq4ExportReceipt rec;
    if (pq4_run_export(&cfg, &rec, err, sizeof(err)) != 0) {
        fprintf(stderr, "rc06_test: pq4_run_export failed: %s\n", err);
        return 1;
    }
    assert(rec.ok == 1);
    assert(rec.shard_count == 2);
    assert(rec.n_layer == 40);
    assert(rec.active_lora_layers == 14);
    assert(rec.frozen_outer_layers == 26);
    assert(rec.max_outer_abs_delta_fp64 == 0.0);
    assert(rec.max_active_abs_delta_fp64 > 0.0);
    assert(rec.hopper_mean_kl_nats <= 0.005);
    assert(rec.hopper_dvocab_mean_kl_nats <= 0.005);
    assert(rec.blackwell_mean_kl_nats <= 0.020);
    assert(rec.blackwell_dvocab_mean_kl_nats <= 0.020);

    /* 3. Verify bit-exact 0.0 outer-layer delta across ALL 26 outer layers (0..10, 25..39) & non-zero L11..L24 delta! */
    Pq4BundleDir bd_hp, bd_nolo, bd_bw, bd_ref;
    assert(pq4_bundle_dir_open(hp_dir, &bd_hp, err, sizeof(err)) == 0);
    assert(pq4_bundle_dir_open(hp_nolo_dir, &bd_nolo, err, sizeof(err)) == 0);
    assert(pq4_bundle_dir_open(bw_dir, &bd_bw, err, sizeof(err)) == 0);
    assert(pq4_bundle_dir_open(base_dir, &bd_ref, err, sizeof(err)) == 0);

    /* Check 4096-byte page alignment on every shard */
    for (int s = 0; s < bd_hp.n_shards; s++) {
        assert((bd_hp.shards[s].data_offset % 4096ULL) == 0ULL);
        assert((bd_bw.shards[s].data_offset % 4096ULL) == 0ULL);
    }

    int active_changed = 0;
    for (int il = 0; il < 40; il++) {
        char tname[PQ4_MAX_NAME];
        if ((il % 4) == 3) {
            snprintf(tname, sizeof(tname), "model.language_model.layers.%d.self_attn.q_proj.weight", il);
        } else {
            snprintf(tname, sizeof(tname), "model.language_model.layers.%d.linear_attn.in_proj_qkv.weight", il);
        }
        int fd_a = -1, fd_b = -1;
        uint64_t off_a = 0, off_b = 0;
        const Pq4StTensor *ta = pq4_bundle_find(&bd_hp, tname, &fd_a, &off_a);
        const Pq4StTensor *tb = pq4_bundle_find(&bd_nolo, tname, &fd_b, &off_b);
        assert(ta != NULL && tb != NULL);
        size_t nb = (size_t)(ta->rel_end - ta->rel_begin);
        assert(nb == (size_t)(tb->rel_end - tb->rel_begin));
        uint8_t *ba = (uint8_t *)malloc(nb);
        uint8_t *bb = (uint8_t *)malloc(nb);
        assert(pq4_pread_exact(fd_a, ba, nb, off_a + ta->rel_begin) == 0);
        assert(pq4_pread_exact(fd_b, bb, nb, off_b + tb->rel_begin) == 0);
        if (il < 11 || il > 24) {
            assert(memcmp(ba, bb, nb) == 0);
        } else {
            if (memcmp(ba, bb, nb) != 0) active_changed++;
        }
        free(ba);
        free(bb);
    }
    assert(active_changed == 14);

    /* 4. Verify exact bit-level CU_TENSOR_MAP_SWIZZLE_64B TMA address mapping on Hopper FP8 & Blackwell NVFP4! */
    {
        int fd_hp = -1;
        uint64_t off_hp = 0;
        const Pq4StTensor *tq = pq4_bundle_find(&bd_hp, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", &fd_hp, &off_hp);
        assert(tq != NULL && tq->dtype == PQ4_DT_F8_E4M3 && tq->dims[0] == 256 && tq->dims[1] == 128);
        size_t nb = (size_t)(256 * 128);
        uint8_t *swz = (uint8_t *)malloc(nb);
        uint8_t *rm  = (uint8_t *)malloc(nb);
        assert(pq4_pread_exact(fd_hp, swz, nb, off_hp + tq->rel_begin) == 0);
        assert((uint8_t)fp8_swizzle64b_unpack_2d(256, 128, (coax_rv_u8){ swz, (int64_t)nb },
                                                 (coax_v_u8){ rm, (int64_t)nb }, false).status == 0);
        for (int r = 0; r < 256; r++) {
            for (int c = 0; c < 128; c++) {
                int64_t sw_off = fp8_swizzle64b_offset_2d(256, 128, r, c);
                assert(sw_off >= 0 && (size_t)sw_off < nb);
                assert(swz[sw_off] == rm[r * 128 + c]);
            }
        }
        free(swz);
        free(rm);

        int fd_bw = -1;
        uint64_t off_bw = 0;
        const Pq4StTensor *te = pq4_bundle_find(&bd_bw, "model.language_model.layers.0.mlp.experts.gate_up_proj", &fd_bw, &off_bw);
        assert(te != NULL && te->dtype == PQ4_DT_U8 && te->ndims == 3 &&
               te->dims[0] == 4 && te->dims[1] == 256 && te->dims[2] == 64);
        size_t enb = (size_t)(4 * 256 * 64);
        uint8_t *eswz = (uint8_t *)malloc(enb);
        uint8_t *erm  = (uint8_t *)malloc(enb);
        assert(pq4_pread_exact(fd_bw, eswz, enb, off_bw + te->rel_begin) == 0);
        assert((uint8_t)mxfp4_swizzle64b_unpack_bytes_2d(1024, 64, (coax_rv_u8){ eswz, (int64_t)enb },
                                                         (coax_v_u8){ erm, (int64_t)enb }, false).status == 0);
        for (int r = 0; r < 1024; r += 7) {
            for (int bc = 0; bc < 64; bc += 5) {
                int64_t boff = mxfp4_swizzle64b_byte_offset_2d(1024, 64, r, bc);
                assert(boff >= 0 && (size_t)boff < enb);
                assert(eswz[boff] == erm[r * 64 + bc]);
            }
        }
        free(eswz);
        free(erm);
    }

    /* 5. Verify Sensitivity Ladder tensors (lm_head.weight, visual, PLE I64) are bit-exact untouched! */
    const char *sens_names[3] = {
        "lm_head.weight",
        "model.visual.patch_embed.proj.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"
    };
    for (int k = 0; k < 3; k++) {
        int f_r = -1, f_h = -1, f_b = -1;
        uint64_t o_r = 0, o_h = 0, o_b = 0;
        const Pq4StTensor *tr = pq4_bundle_find(&bd_ref, sens_names[k], &f_r, &o_r);
        const Pq4StTensor *th = pq4_bundle_find(&bd_hp, sens_names[k], &f_h, &o_h);
        const Pq4StTensor *tb = pq4_bundle_find(&bd_bw, sens_names[k], &f_b, &o_b);
        assert(tr && th && tb);
        assert(tr->dtype == th->dtype && tr->dtype == tb->dtype);
        size_t nb = (size_t)(tr->rel_end - tr->rel_begin);
        uint8_t *br = (uint8_t *)malloc(nb);
        uint8_t *bh = (uint8_t *)malloc(nb);
        uint8_t *bb = (uint8_t *)malloc(nb);
        assert(pq4_pread_exact(f_r, br, nb, o_r + tr->rel_begin) == 0);
        assert(pq4_pread_exact(f_h, bh, nb, o_h + th->rel_begin) == 0);
        assert(pq4_pread_exact(f_b, bb, nb, o_b + tb->rel_begin) == 0);
        assert(memcmp(br, bh, nb) == 0 && memcmp(br, bb, nb) == 0);
        free(br); free(bh); free(bb);
    }

    /* 6. Verify dvocab_ids sorted order and priority inclusion */
    {
        int fd_id = -1;
        uint64_t off_id = 0;
        const Pq4StTensor *tid = pq4_bundle_find(&bd_hp, "lm_head.dvocab_ids", &fd_id, &off_id);
        assert(tid != NULL && tid->dtype == PQ4_DT_U32 && tid->dims[0] == 64);
        uint32_t ids[64];
        assert(pq4_pread_exact(fd_id, ids, sizeof(ids), off_id + tid->rel_begin) == 0);
        for (int i = 1; i < 64; i++) assert(ids[i] > ids[i - 1]);
        assert(ids[63] == 319u); /* special tokens 300..319 included */
    }

    pq4_bundle_dir_close(&bd_hp);
    pq4_bundle_dir_close(&bd_nolo);
    pq4_bundle_dir_close(&bd_bw);
    pq4_bundle_dir_close(&bd_ref);

    /* 7. Verify PQ psionic-tensor-manifest-v1 fail-closed tamper refusal (1-bit weight tamper & 1-bit PQ sig tamper) */
    {
        char sh_orig[PQ4_MAX_PATH], sh_tamper[PQ4_MAX_PATH], psig_orig[PQ4_MAX_PATH], psig_tamper[PQ4_MAX_PATH];
        snprintf(sh_orig, sizeof(sh_orig), "%s/model-00001-of-00002.safetensors", hp_dir);
        snprintf(psig_orig, sizeof(psig_orig), "%s/model-00001-of-00002.safetensors.psig", hp_dir);
        snprintf(sh_tamper, sizeof(sh_tamper), "%s/tampered.safetensors", root_tmp);
        snprintf(psig_tamper, sizeof(psig_tamper), "%s/tampered.safetensors.psig", root_tmp);

        PsionicTmVerifyInfo vinfo;
        assert(psionic_tm_verify_model_file(sh_orig, psig_orig, rec.ed25519_pubkey_hex,
                                            PSIONIC_TM_ALG_MLDSA65, rec.pq_pubkey_hex,
                                            &vinfo, err, sizeof(err)) == 0);

        uint8_t *sbytes = NULL, *pbytes = NULL;
        size_t slen = 0, plen = 0;
        assert(psionic_tm_read_file_bounded(sh_orig, 64u * 1024u * 1024u, &sbytes, &slen, err, sizeof(err)) == 0);
        assert(psionic_tm_read_file_bounded(psig_orig, 4u * 1024u * 1024u, &pbytes, &plen, err, sizeof(err)) == 0);

        /* Flip 1 bit in tensor payload */
        sbytes[slen - 17u] ^= 0x01u;
        FILE *tf = fopen(sh_tamper, "wb");
        assert(tf && fwrite(sbytes, 1, slen, tf) == slen && fclose(tf) == 0);
        sbytes[slen - 17u] ^= 0x01u;
        assert(psionic_tm_verify_model_file(sh_tamper, psig_orig, rec.ed25519_pubkey_hex,
                                            PSIONIC_TM_ALG_MLDSA65, rec.pq_pubkey_hex,
                                            &vinfo, err, sizeof(err)) != 0);

        /* Restore clean weights, flip 1 hex nibble in ML-DSA-65 signature at end of .psig */
        tf = fopen(sh_tamper, "wb");
        assert(tf && fwrite(sbytes, 1, slen, tf) == slen && fclose(tf) == 0);
        pbytes[plen - 5u] = (pbytes[plen - 5u] == 'a') ? 'b' : 'a';
        FILE *pf = fopen(psig_tamper, "wb");
        assert(pf && fwrite(pbytes, 1, plen, pf) == plen && fclose(pf) == 0);
        assert(psionic_tm_verify_model_file(sh_tamper, psig_tamper, rec.ed25519_pubkey_hex,
                                            PSIONIC_TM_ALG_MLDSA65, rec.pq_pubkey_hex,
                                            &vinfo, err, sizeof(err)) != 0);

        free(sbytes);
        free(pbytes);
    }

    /* 8. Verify fail-closed refusal on outer-layer LoRA leakage (L5 != 0) & 6-gram eval contamination */
    {
        Pq4ExportConfig bad_cfg = cfg;
        char bad_out[PQ4_MAX_PATH];
        snprintf(bad_out, sizeof(bad_out), "%s/out_bad", root_tmp);
        bad_cfg.lora_dir = bad_lora_dir;
        bad_cfg.expect_lora_sha256 = NULL;
        bad_cfg.out_hopper_fp8 = bad_out;
        bad_cfg.out_blackwell_nvfp4 = NULL;
        assert(pq4_run_export(&bad_cfg, NULL, err, sizeof(err)) != 0);

        Pq4ExportConfig contam_cfg = cfg;
        contam_cfg.out_hopper_fp8 = bad_out;
        contam_cfg.out_blackwell_nvfp4 = NULL;
        contam_cfg.eval_6gram_overlaps = 1;
        assert(pq4_run_export(&contam_cfg, NULL, err, sizeof(err)) != 0);
    }

    printf("ok   quantize_safetensors_rc06_test (Hopper FP8 mean_kl=%.6f, Blackwell NVFP4 mean_kl=%.6f, 26/40 outer delta=0.0, PQ ML-DSA-65 verified)\n",
           rec.hopper_mean_kl_nats, rec.blackwell_mean_kl_nats);
    return 0;
}
