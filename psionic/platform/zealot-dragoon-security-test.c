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

int main(void) {
    test_dragoon_bounds();
    test_zq8l_repack_scales();
    test_zq8l_forward_bounds();
    test_zq8l_header_validation();
    test_cartridge_find_strict();
    test_cls_query_token_contract();
    printf("[ALL 6 SECURITY & BOUNDS TESTS PASSED]\n");
    return 0;
}
