/* Firm reason: 5 (C11 AddressSanitizer + UndefinedBehaviorSanitizer regression suite for
   psionic-zealot-gate-serve ZQ8L0001/ZCT1 and psionic-dragoon-serve DG_MAX_SEQ=2048 bounds). */
#include <stdbool.h>
#define main zg_serve_main
#include "zealot-gate-serve.c"
#undef main

#include "dragoon-model.h"
static double dg_now_ms(void) { return 0.0; }

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void test_dragoon_bounds(void) {
    DgModel m;
    memset(&m, 0, sizeof(m));
    DgEngine eng;
    memset(&eng, 0, sizeof(eng));

    int32_t prompt[DG_MAX_SEQ + 16];
    int32_t out[64];
    for (int i = 0; i < DG_MAX_SEQ + 16; i++) prompt[i] = 1;

    /* 1a. dg_generate must clamp max_seq_cap BEFORE checking prompt_len >= max_seq_cap */
    assert(dg_generate(&eng, &m, prompt, DG_MAX_SEQ, 16, DG_MAX_SEQ + 64, 1408, out, NULL) == 0);
    assert(dg_generate(&eng, &m, prompt, DG_MAX_SEQ + 10, 16, DG_MAX_SEQ + 64, 1408, out, NULL) == 0);
    assert(dg_generate(&eng, &m, prompt, 0, 16, DG_MAX_SEQ, 1408, out, NULL) == 0);
    assert(dg_generate(&eng, &m, prompt, 10, 16, 0, 1408, out, NULL) == 0);

    /* 1b. dg_forward_tile must reject invalid T / pos0 / pos0+T > DG_MAX_SEQ */
    assert(dg_forward_tile(&eng, &m, prompt, 0, 0, 1408, 1, 0) == -1);
    assert(dg_forward_tile(&eng, &m, prompt, -1, 0, 1408, 1, 0) == -1);
    assert(dg_forward_tile(&eng, &m, prompt, DG_PREFILL_TILE + 1, 0, 1408, 1, 0) == -1);
    assert(dg_forward_tile(&eng, &m, prompt, 1, -1, 1408, 1, 0) == -1);
    assert(dg_forward_tile(&eng, &m, prompt, 1, DG_MAX_SEQ, 1408, 1, 0) == -1);
    assert(dg_forward_tile(&eng, &m, prompt, 8, DG_MAX_SEQ - 4, 1408, 1, 0) == -1);
    printf("[pass] dragoon dg_generate & dg_forward_tile bounds\n");
}

static void test_zq8l_repack_scales(void) {
    float src_sc[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    int8_t src_cd[16];
    memset(src_cd, 10, sizeof(src_cd));
    float dst_sc[4] = {0};
    int8_t dst_cd[16] = {0};

    assert(zg_repack_in_out_to_out_in(src_sc, src_cd, 4, 4, dst_sc, dst_cd) == 0);

    /* NaN, +Inf, -Inf, negative scales must fail closed without float->int UB */
    src_sc[2] = NAN;
    assert(zg_repack_in_out_to_out_in(src_sc, src_cd, 4, 4, dst_sc, dst_cd) == -1);
    src_sc[2] = INFINITY;
    assert(zg_repack_in_out_to_out_in(src_sc, src_cd, 4, 4, dst_sc, dst_cd) == -1);
    src_sc[2] = -INFINITY;
    assert(zg_repack_in_out_to_out_in(src_sc, src_cd, 4, 4, dst_sc, dst_cd) == -1);
    src_sc[2] = -0.01f;
    assert(zg_repack_in_out_to_out_in(src_sc, src_cd, 4, 4, dst_sc, dst_cd) == -1);
    printf("[pass] ZQ8L0001 scale validation & UBSan-safe repack\n");
}

static void test_zq8l_forward_bounds(void) {
    ZgModel m;
    memset(&m, 0, sizeof(m));
    m.is_large = 1;
    int32_t toks[4] = {1, 2, 3, 4};
    int32_t docs[4] = {1, 1, 1, 1};
    int32_t cnds[4] = {0, 0, 0, 0};
    int32_t pos[4]  = {0, 1, 2, 3};
    float logits[26 * 4];

    assert(zg_cpu_forward_large_ex(&m, toks, docs, cnds, pos, 0, 0, 2816, logits) == -1);
    assert(zg_cpu_forward_large_ex(&m, toks, docs, cnds, pos, -3, 0, 2816, logits) == -1);
    assert(zg_cpu_forward_large_ex(&m, toks, docs, cnds, pos, ZG_MAX_SEQ + 1, 0, 2816, logits) == -1);

    assert(zg_forward_chunk_loop_ex(&m, 1, 2816, 1, toks, docs, cnds, pos, 0, 0, logits, NULL) == -1);
    assert(zg_forward_chunk_loop_ex(&m, 1, 2816, 1, toks, docs, cnds, pos, -1, 0, logits, NULL) == -1);
    assert(zg_forward_chunk_loop_ex(&m, 1, 2816, 1, toks, docs, cnds, pos, ZG_MAX_SEQ + 1, 0, logits, NULL) == -1);
    printf("[pass] ZQ8L0001 forward T bounds (cpu & dispatcher)\n");
}

static void write_crafted_zq8l_header(
    const char *path, uint32_t version, float eps, uint8_t rsv_byte, size_t total_len
) {
    uint8_t hdr[64];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, "ZQ8L0001", 8);
    uint32_t u32[7] = {version, 32768, 1024, 24, 16, 4, 2816};
    memcpy(hdr + 8, u32, sizeof(u32));
    memcpy(hdr + 36, &eps, sizeof(float));
    hdr[40] = rsv_byte;
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite(hdr, 1, 64, f) == 64);
    if (total_len > 64) {
        assert(fseeko(f, (off_t)(total_len - 1), SEEK_SET) == 0);
        uint8_t z = 0;
        assert(fwrite(&z, 1, 1, f) == 1);
    }
    fclose(f);
}

static void test_zq8l_header_validation(void) {
    char tmp[] = "/tmp/zq8l_hdr_test_XXXXXX";
    int fd = mkstemp(tmp);
    assert(fd >= 0);
    close(fd);

    ZgModel m;
    /* Bad version 0 and 99 */
    write_crafted_zq8l_header(tmp, 0, 1e-6f, 0, ZG_ZQ8L_EXPECTED_BYTES);
    assert(zg_load_model(&m, tmp, NULL, 1) == -1);
    write_crafted_zq8l_header(tmp, 99, 1e-6f, 0, ZG_ZQ8L_EXPECTED_BYTES);
    assert(zg_load_model(&m, tmp, NULL, 1) == -1);

    /* Bad eps: NaN, 0, negative, too large */
    write_crafted_zq8l_header(tmp, 5, NAN, 0, ZG_ZQ8L_EXPECTED_BYTES);
    assert(zg_load_model(&m, tmp, NULL, 1) == -1);
    write_crafted_zq8l_header(tmp, 5, 0.0f, 0, ZG_ZQ8L_EXPECTED_BYTES);
    assert(zg_load_model(&m, tmp, NULL, 1) == -1);
    write_crafted_zq8l_header(tmp, 5, -1e-6f, 0, ZG_ZQ8L_EXPECTED_BYTES);
    assert(zg_load_model(&m, tmp, NULL, 1) == -1);
    write_crafted_zq8l_header(tmp, 5, 0.25f, 0, ZG_ZQ8L_EXPECTED_BYTES);
    assert(zg_load_model(&m, tmp, NULL, 1) == -1);

    /* Non-zero reserved byte at offset 40 */
    write_crafted_zq8l_header(tmp, 5, 1e-6f, 1, ZG_ZQ8L_EXPECTED_BYTES);
    assert(zg_load_model(&m, tmp, NULL, 1) == -1);

    /* Truncated file */
    write_crafted_zq8l_header(tmp, 5, 1e-6f, 0, 4096);
    assert(zg_load_model(&m, tmp, NULL, 1) == -1);

    unlink(tmp);
    printf("[pass] ZQ8L0001 fail-closed header validation\n");
}

static void test_cartridge_find_strict(void) {
    ZgCartridgeBank bank;
    memset(&bank, 0, sizeof(bank));
    const char *ids[] = {
        "oa.zealot.exec-route.v3",
        "oa.zealot.route.v3.4c",
        "oa.zealot.verify.v3.4",
        "oa.zealot.flag-sec.v3.3",
        "oa.zealot.flag-bug.v3.3",
        "oa.zealot.evidence.v3",
        "oa.zealot.meta-attn.v3.2"
    };
    bank.count = (int)(sizeof(ids) / sizeof(ids[0]));
    for (int i = 0; i < bank.count; i++) {
        snprintf(bank.items[i].id, sizeof(bank.items[i].id), "%s", ids[i]);
    }

    /* Exact & canonical short aliases resolve cleanly without exec-route collision */
    const ZgCartridge *c = zg_cartridge_find(&bank, "route");
    assert(c != NULL && strcmp(c->id, "oa.zealot.route.v3.4c") == 0);
    c = zg_cartridge_find(&bank, "route.v3");
    assert(c != NULL && strcmp(c->id, "oa.zealot.route.v3.4c") == 0);
    c = zg_cartridge_find(&bank, "route.v3.4c");
    assert(c != NULL && strcmp(c->id, "oa.zealot.route.v3.4c") == 0);
    c = zg_cartridge_find(&bank, "exec-route");
    assert(c != NULL && strcmp(c->id, "oa.zealot.exec-route.v3") == 0);
    c = zg_cartridge_find(&bank, "flag_sec");
    assert(c != NULL && strcmp(c->id, "oa.zealot.flag-sec.v3.3") == 0);
    c = zg_cartridge_find(&bank, "oa.zealot.evidence.v3");
    assert(c != NULL && strcmp(c->id, "oa.zealot.evidence.v3") == 0);

    /* Raw substring / namespace / version / partial stem queries MUST return NULL */
    assert(zg_cartridge_find(&bank, "v3") == NULL);
    assert(zg_cartridge_find(&bank, "out") == NULL);
    assert(zg_cartridge_find(&bank, "flag") == NULL);
    assert(zg_cartridge_find(&bank, "e") == NULL);
    assert(zg_cartridge_find(&bank, "zealot") == NULL);
    assert(zg_cartridge_find(&bank, "oa") == NULL);
    assert(zg_cartridge_find(&bank, "") == NULL);
    printf("[pass] zg_cartridge_find strict alias resolution\n");
}

static void test_cls_query_token_contract(void) {
    /* route / exec-route / route-agy -> <|q:route|> (32752) */
    assert(zg_cls_query_token("oa.zealot.route.v3.4c") == 32752);
    assert(zg_cls_query_token("oa.zealot.route-agy.v2") == 32752);
    assert(zg_cls_query_token("oa.zealot.exec-route.v3") == 32752);
    /* verify (v2..v3.5) and non-route cls_3class -> <|q:watchdog|> (32754), NOT <|q:rsi|> (32756) */
    assert(zg_cls_query_token("oa.zealot.verify.v2") == 32754);
    assert(zg_cls_query_token("oa.zealot.verify.v3.2") == 32754);
    assert(zg_cls_query_token("oa.zealot.verify.v3.4") == 32754);
    assert(zg_cls_query_token("oa.zealot.verify.v3.5") == 32754);
    assert(zg_cls_query_token(NULL) == 32754);
    printf("[pass] zg_cls_query_token cls_3class/cls_4class contract\n");
}

static void test_lora_bqkv_1024_and_parity(void) {
    /* 1. Direct zg_apply_lora_delta_f32 verification across Q (0..767), K (768..895), V (896..1023)
       for both small T (<24 scalar) and large T (>=24 GCD parallel) paths. */
    const int R = 16;
    const int D_IN = 768;
    const int D_QKV = 1024;
    float *a_mat = (float *)calloc((size_t)R * D_IN, sizeof(float));
    float *b_qkv = (float *)calloc((size_t)D_QKV * R, sizeof(float));
    float *b_qonly = (float *)calloc((size_t)D_QKV * R, sizeof(float));
    assert(a_mat && b_qkv && b_qonly);

    for (int r = 0; r < R; r++) {
        for (int d = 0; d < D_IN; d++) {
            a_mat[(size_t)r * D_IN + d] = 0.05f * (float)(((r * 13 + d * 7) % 19) - 9);
        }
    }
    for (int d = 0; d < D_QKV; d++) {
        for (int r = 0; r < R; r++) {
            float v = 0.05f * (float)(((d * 11 + r * 5) % 23) - 11);
            b_qkv[(size_t)d * R + r] = v;
            b_qonly[(size_t)d * R + r] = (d < 768) ? v : 0.0f;
        }
    }

    const int ts[2] = {5, 32};
    for (int ti = 0; ti < 2; ti++) {
        int T = ts[ti];
        float *in_x  = (float *)calloc((size_t)T * D_IN, sizeof(float));
        float *out_f = (float *)calloc((size_t)T * D_QKV, sizeof(float));
        float *out_q = (float *)calloc((size_t)T * D_QKV, sizeof(float));
        float *out_z = (float *)calloc((size_t)T * D_QKV, sizeof(float));
        assert(in_x && out_f && out_q && out_z);
        for (int t = 0; t < T; t++) {
            for (int d = 0; d < D_IN; d++) {
                in_x[(size_t)t * D_IN + d] = 0.05f * (float)(((t * 17 + d * 3) % 13) - 6);
            }
            for (int d = 0; d < D_QKV; d++) {
                float base = 0.25f * (float)((t + d) % 7 - 3);
                out_f[(size_t)t * D_QKV + d] = base;
                out_q[(size_t)t * D_QKV + d] = base;
                out_z[(size_t)t * D_QKV + d] = base;
            }
        }

        zg_apply_lora_delta_f32(in_x, D_IN, out_f, D_QKV, a_mat, b_qkv, T, R, 1024);
        zg_apply_lora_delta_f32(in_x, D_IN, out_q, D_QKV, a_mat, b_qonly, T, R, 768);
        zg_apply_lora_delta_f32(in_x, D_IN, out_z, D_QKV, a_mat, b_qonly, T, R, 1024);

        /* Invalid bounds must safely no-op (ASan+UBSan) */
        zg_apply_lora_delta_f32(in_x, D_IN, out_z, D_QKV, a_mat, b_qkv, T, R, 0);
        zg_apply_lora_delta_f32(in_x, D_IN, out_z, D_QKV, a_mat, b_qkv, T, R, 1025);
        zg_apply_lora_delta_f32(in_x, D_IN, out_z, D_QKV, a_mat, b_qkv, T, 0, 1024);
        zg_apply_lora_delta_f32(in_x, D_IN, out_z, D_QKV, a_mat, b_qkv, T, 33, 1024);

        double max_err = 0.0, k_energy = 0.0, v_energy = 0.0;
        for (int t = 0; t < T; t++) {
            double u[16] = {0};
            for (int r = 0; r < R; r++) {
                double s = 0.0;
                for (int d = 0; d < D_IN; d++) {
                    s += (double)in_x[(size_t)t * D_IN + d] * (double)a_mat[(size_t)r * D_IN + d];
                }
                u[r] = s;
            }
            for (int d = 0; d < D_QKV; d++) {
                double ref_delta = 0.0;
                for (int r = 0; r < R; r++) ref_delta += u[r] * (double)b_qkv[(size_t)d * R + r];
                float base = 0.25f * (float)((t + d) % 7 - 3);
                double err = fabs((double)out_f[(size_t)t * D_QKV + d] - ((double)base + ref_delta));
                if (err > max_err) max_err = err;
                if (d >= 768 && d < 896) k_energy += ref_delta * ref_delta;
                if (d >= 896) v_energy += ref_delta * ref_delta;

                /* Q-only backward compatibility: d_out=768 and zeroed-KV d_out=1024 match bit-exact */
                assert(fabsf(out_q[(size_t)t * D_QKV + d] - out_z[(size_t)t * D_QKV + d]) < 1e-6f);
                if (d >= 768) {
                    assert(out_q[(size_t)t * D_QKV + d] == base);
                    assert(out_z[(size_t)t * D_QKV + d] == base);
                }
            }
        }
        assert(max_err < 1e-4);
        assert(k_energy > 1.0 && v_energy > 1.0);
        free(in_x); free(out_f); free(out_q); free(out_z);
    }

    /* 2. Synthetic 16-layer ZQ8 trunk forward pass verifying K/V-only B_qkv LoRA (rows 768..1023
       non-zero, Q rows 0..767 strictly zero) alters hidden states identically on CPU NEON & Metal 4. */
    int8_t *emb_c = (int8_t *)calloc(32768ULL * 768ULL, 1);
    float  *emb_s = (float  *)calloc(32768ULL, sizeof(float));
    float  *lnorm = (float  *)calloc(1666ULL, sizeof(float));
    float  *lsc   = (float  *)calloc(5132ULL, sizeof(float));
    int8_t *lcd   = (int8_t *)calloc(4334592ULL, 1);
    float  *fnorm = (float  *)calloc(768ULL, sizeof(float));
    assert(emb_c && emb_s && lnorm && lsc && lcd && fnorm);

    for (int id = 1; id <= 16; id++) {
        emb_s[id] = 0.01f;
        for (int d = 0; d < 768; d++) {
            emb_c[(size_t)id * 768 + d] = (int8_t)(((id * 31 + d * 17) % 121) - 60);
        }
    }
    for (int i = 0; i < 1664; i++) lnorm[i] = 1.0f;
    lnorm[1664] = 0.1f;
    for (int i = 0; i < 5132; i++) lsc[i] = 0.0004f;
    for (size_t i = 0; i < 4334592ULL; i++) {
        lcd[i] = (int8_t)((int)((i * 29ULL + 7ULL) % 41ULL) - 20);
    }
    for (int i = 0; i < 768; i++) fnorm[i] = 1.0f;

    ZgCartridgeBank bank;
    memset(&bank, 0, sizeof(bank));
    bank.base_trunk.mmap_fd = -1;
    bank.base_trunk.loaded = 1;
    bank.base_trunk.hdr.vocab_size = 32768;
    bank.base_trunk.hdr.d_model = 768;
    bank.base_trunk.hdr.n_layers = 16;
    bank.base_trunk.hdr.window = 256;
    bank.base_trunk.hdr.rope_theta = 10000.0f;
    bank.base_trunk.hdr.eps = 1e-6f;
    bank.base_trunk.emb_codes = emb_c;
    bank.base_trunk.emb_scales = emb_s;
    bank.base_trunk.final_norm = fnorm;
    for (int k = 0; k < 32; k++) {
        bank.base_trunk.inv_freq[k] = 1.0f / powf(10000.0f, (float)(2 * k) / 64.0f);
    }
    for (int l = 0; l < 16; l++) {
        bank.base_trunk.layers[l].norms    = lnorm;
        bank.base_trunk.layers[l].scales   = lsc;
        bank.base_trunk.layers[l].wqkv_i8  = lcd;
        bank.base_trunk.layers[l].wo_i8    = lcd + 1024ULL * 768ULL;
        bank.base_trunk.layers[l].wgate_i8 = lcd + 1792ULL * 768ULL;
        bank.base_trunk.layers[l].wffgu_i8 = lcd + 1804ULL * 768ULL;
        bank.base_trunk.layers[l].wfd_i8   = lcd + 4364ULL * 768ULL;
    }

    /* Cartridge with ZERO Q rows (0..767) and STRONG non-zero K/V rows (768..1023) at layer 4 */
    float *b_kv_only = (float *)calloc((size_t)D_QKV * R, sizeof(float));
    assert(b_kv_only);
    for (int d = 768; d < D_QKV; d++) {
        for (int r = 0; r < R; r++) {
            b_kv_only[(size_t)d * R + r] = 0.08f * (float)(((d * 13 + r * 7) % 19) - 9);
        }
    }
    ZgCartridge cart_kv;
    memset(&cart_kv, 0, sizeof(cart_kv));
    snprintf(cart_kv.id, sizeof(cart_kv.id), "oa.zealot.test-kv-1024.v1");
    cart_kv.lora[4].has_q = 1;
    cart_kv.lora[4].rank_q = R;
    cart_kv.lora[4].d_out_q = 1024;
    cart_kv.lora[4].aq = a_mat;
    cart_kv.lora[4].bq = b_kv_only;

    const int T = 8;
    int32_t toks[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t docs[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    int32_t cnds[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t pos[8]  = {0, 1, 2, 3, 4, 5, 6, 7};
    float *cpu_base = (float *)calloc((size_t)T * 768, sizeof(float));
    float *cpu_kv   = (float *)calloc((size_t)T * 768, sizeof(float));
    assert(cpu_base && cpu_kv);

    const ZgCartridge *active[1] = {&cart_kv};
    assert(zg_forward_cartridges_xn(NULL, &bank, NULL, 0, toks, docs, cnds, pos, T, T, cpu_base) == 0);
    assert(zg_forward_cartridges_xn(NULL, &bank, active, 1, toks, docs, cnds, pos, T, T, cpu_kv) == 0);

    double cpu_kv_delta = 0.0;
    for (int i = 0; i < T * 768; i++) {
        double d = fabs((double)cpu_kv[i] - (double)cpu_base[i]);
        if (d > cpu_kv_delta) cpu_kv_delta = d;
    }
    assert(cpu_kv_delta > 0.05);

#if defined(PSIONIC_ZEALOT_METAL)
    const char *shader_path = getenv("ZG_METAL_SHADER_PATH");
    if (!shader_path || !shader_path[0]) shader_path = "psionic/platform/zealot-gate-metal.metal";
    char merr[256] = {0};
    ZgMetalEngine *meng = zg_metal_open(shader_path, merr, sizeof(merr));
    if (meng) {
        ZgModel mm;
        memset(&mm, 0, sizeof(mm));
        mm.metal = meng;
        mm.default_ffn_dim = 1280;
        float *mtl_base = (float *)calloc((size_t)T * 768, sizeof(float));
        float *mtl_kv   = (float *)calloc((size_t)T * 768, sizeof(float));
        assert(mtl_base && mtl_kv);
        assert(zg_forward_cartridges_xn(&mm, &bank, NULL, 0, toks, docs, cnds, pos, T, T, mtl_base) == 0);
        assert(zg_forward_cartridges_xn(&mm, &bank, active, 1, toks, docs, cnds, pos, T, T, mtl_kv) == 0);

        double mtl_kv_delta = 0.0, dot = 0.0, n_cpu = 0.0, n_mtl = 0.0;
        double d_dot = 0.0, d_nc = 0.0, d_nm = 0.0, max_par = 0.0;
        for (int i = 0; i < T * 768; i++) {
            double dk = fabs((double)mtl_kv[i] - (double)mtl_base[i]);
            if (dk > mtl_kv_delta) mtl_kv_delta = dk;
            double dc = (double)cpu_kv[i], dm = (double)mtl_kv[i];
            dot += dc * dm; n_cpu += dc * dc; n_mtl += dm * dm;
            double ec = (double)cpu_kv[i] - (double)cpu_base[i];
            double em = (double)mtl_kv[i] - (double)mtl_base[i];
            d_dot += ec * em; d_nc += ec * ec; d_nm += em * em;
            double dp = fabs(dc - dm);
            if (dp > max_par) max_par = dp;
        }
        double cos_sim = dot / (sqrt(n_cpu) * sqrt(n_mtl) + 1e-12);
        double delta_cos = d_dot / (sqrt(d_nc) * sqrt(d_nm) + 1e-12);
        assert(mtl_kv_delta > 0.5);
        assert(cos_sim > 0.9995);
        assert(delta_cos > 0.999);
        assert(max_par < 0.1);

        /* Also verify Metal 4 backward compatibility: d_out=768 Q-only vs d_out=1024 zeroed K/V */
        ZgCartridge cart_q768 = cart_kv;
        cart_q768.lora[4].d_out_q = 768;
        cart_q768.lora[4].bq = b_qonly;
        ZgCartridge cart_q1024 = cart_kv;
        cart_q1024.lora[4].d_out_q = 1024;
        cart_q1024.lora[4].bq = b_qonly;
        float *mtl_q768  = (float *)calloc((size_t)T * 768, sizeof(float));
        float *mtl_q1024 = (float *)calloc((size_t)T * 768, sizeof(float));
        assert(mtl_q768 && mtl_q1024);
        const ZgCartridge *aq768[1] = {&cart_q768};
        const ZgCartridge *aq1024[1] = {&cart_q1024};
        assert(zg_forward_cartridges_xn(&mm, &bank, aq768, 1, toks, docs, cnds, pos, T, T, mtl_q768) == 0);
        assert(zg_forward_cartridges_xn(&mm, &bank, aq1024, 1, toks, docs, cnds, pos, T, T, mtl_q1024) == 0);
        for (int i = 0; i < T * 768; i++) {
            assert(fabsf(mtl_q768[i] - mtl_q1024[i]) < 1e-6f);
        }
        free(mtl_q768); free(mtl_q1024);

        printf("[pass] B_qkv 1024-row K/V LoRA Metal 4 <-> CPU NEON parity (kv_delta=%.4f, cos=%.6f, delta_cos=%.6f, max_diff=%.5f)\n",
               mtl_kv_delta, cos_sim, delta_cos, max_par);
        free(mtl_base); free(mtl_kv);
        zg_metal_close(meng);
    } else {
        fprintf(stderr, "[warn] Metal open skipped in unit test: %s\n", merr);
    }
#endif

    free(cpu_base); free(cpu_kv); free(b_kv_only);
    free(emb_c); free(emb_s); free(lnorm); free(lsc); free(lcd); free(fnorm);
    free(a_mat); free(b_qkv); free(b_qonly);
    printf("[pass] B_qkv 1024-row Q+K+V LoRA & Q-only backward compat (cpu_kv_delta=%.4f)\n", cpu_kv_delta);
}

static void test_json_unescape_utf8(void) {
    char buf[128];
    const char *aft = NULL;

    /* 1. Vitest symbols \u2713 (✓) and \u00d7 (×) + ASCII escapes */
    const char *s1 = "\"\\u2713 pass\\n\\u00d7 fail\\t\\b\\f\\\"\\\\\\/\"";
    int n1 = j_unescape_str(s1, s1 + strlen(s1), buf, sizeof(buf), &aft);
    const char *exp1 = "\xe2\x9c\x93 pass\n\xc3\x97 fail\t\b\f\"\\/";
    assert(n1 == (int)strlen(exp1));
    assert(strcmp(buf, exp1) == 0);
    assert(aft == s1 + strlen(s1));

    /* 2. UTF-16 surrogate pair \uD83D\uDE00 (U+1F600 -> F0 9F 98 80) */
    const char *s2 = "\"ok \\uD83D\\uDE00!\"";
    int n2 = j_unescape_str(s2, s2 + strlen(s2), buf, sizeof(buf), NULL);
    const char *exp2 = "ok \xf0\x9f\x98\x80!";
    assert(n2 == (int)strlen(exp2));
    assert(strcmp(buf, exp2) == 0);

    /* 3. Lone surrogate -> U+FFFD replacement char, malformed \uZZ -> safe no-OOB */
    const char *s3 = "\"\\uD800x\\u12\"";
    int n3 = j_unescape_str(s3, s3 + strlen(s3), buf, sizeof(buf), NULL);
    const char *exp3 = "\xef\xbf\xbd" "xu12";
    assert(n3 == (int)strlen(exp3));
    assert(strcmp(buf, exp3) == 0);

    /* 4. Tight buffer cap never splits a multi-byte UTF-8 sequence or overflows */
    char tiny[3] = {0};
    const char *s4 = "\"\\u2713\"";
    int n4 = j_unescape_str(s4, s4 + strlen(s4), tiny, sizeof(tiny), NULL);
    assert(n4 == 0 && tiny[0] == '\0');
    const char *s5 = "\"a\\u2713\"";
    int n5 = j_unescape_str(s5, s5 + strlen(s5), tiny, sizeof(tiny), NULL);
    assert(n5 == 1 && strcmp(tiny, "a") == 0);

    printf("[pass] JSON j_unescape_str RFC 8259 \\uXXXX + surrogate pairs + bounds\n");
}

int main(void) {
    test_dragoon_bounds();
    test_zq8l_repack_scales();
    test_zq8l_forward_bounds();
    test_zq8l_header_validation();
    test_cartridge_find_strict();
    test_cls_query_token_contract();
    test_lora_bqkv_1024_and_parity();
    test_json_unescape_utf8();
    printf("[ALL 8 SECURITY & BOUNDS TESTS PASSED]\n");
    return 0;
}
