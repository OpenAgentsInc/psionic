/* Firm reason: 5 (native C11 integration & parity harness verifying #authority family-registry.coax across all 8 open-weight families, Inkling-2-Mini inkling-safetensors + 11-target InkLora surgical filtering, 5-primitive Bounded-IPO + null-space + lexical-audit + loop-watch + Gate 6 execution, and dual PEFT safetensors + GGUF LoRA export). */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "surgery_bundle.h"
#include "../platform/psionic-sgmv-lora.h"
#include "../platform/inkling-safetensors.h"
#include "../platform/inkling-gguf.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static coax_string cs_lit(const char *s) {
    coax_string out;
    out.data = s;
    out.count = s ? (int64_t)strlen(s) : 0;
    return out;
}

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

static void write_text_file(const char *path, const char *txt) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    size_t n = strlen(txt);
    assert(fwrite(txt, 1, n, f) == n);
    fclose(f);
}

/* Extract "model_type": "<val>" from a HuggingFace config.json buffer for fr_parse_model_type. */
static int extract_json_model_type(const char *json, char *out, size_t cap) {
    const char *k = strstr(json, "\"model_type\"");
    if (!k) return 1;
    const char *c = strchr(k + 12, ':');
    if (!c) return 1;
    const char *q1 = strchr(c + 1, '"');
    if (!q1) return 1;
    const char *q2 = strchr(q1 + 1, '"');
    if (!q2) return 1;
    size_t len = (size_t)(q2 - (q1 + 1));
    if (len == 0 || len >= cap) return 1;
    memcpy(out, q1 + 1, len);
    out[len] = '\0';
    return 0;
}

/* ---- Test 1: All 8 families, 4 policies, and Inkling-2-Mini Safetensors config round-trip ---- */

static void test_family_registry_and_safetensors_config(const char *tmp_root) {
    char st_dir[512], cfg_path[600], sf_path[600];
    snprintf(st_dir, sizeof st_dir, "%s/ink2_mini_st", tmp_root);
    mkdir(st_dir, 0755);

    const char *ink_cfg =
        "{\n"
        "  \"architectures\": [\"Inkling2ForConditionalGeneration\"],\n"
        "  \"model_type\": \"inkling2_loop\",\n"
        "  \"text_config\": {\n"
        "    \"model_type\": \"inkling2_loop_text\",\n"
        "    \"hidden_size\": 2304,\n"
        "    \"num_hidden_layers\": 24,\n"
        "    \"num_attention_heads\": 24,\n"
        "    \"num_key_value_heads\": 8,\n"
        "    \"head_dim\": 128,\n"
        "    \"loop_start_layer\": 6,\n"
        "    \"loop_end_layer\": 18,\n"
        "    \"num_loops\": 3,\n"
        "    \"vocab_size\": 201088\n"
        "  }\n"
        "}\n";
    snprintf(cfg_path, sizeof cfg_path, "%s/config.json", st_dir);
    write_text_file(cfg_path, ink_cfg);

    /* Minimal valid safetensors shard alongside config.json */
    snprintf(sf_path, sizeof sf_path, "%s/model-00001-of-00001.safetensors", st_dir);
    {
        const char *hdr = "{\"model.llm.tok_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
        float w4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        FILE *f = fopen(sf_path, "wb");
        assert(f != NULL);
        wr_le64(f, (uint64_t)strlen(hdr));
        assert(fwrite(hdr, 1, strlen(hdr), f) == strlen(hdr));
        assert(fwrite(w4, sizeof(float), 4, f) == 4);
        fclose(f);
    }

    InkSafetensors st;
    char err[256] = "";
    assert(ink_st_open(st_dir, &st, err, sizeof err) == 0);
    assert(st.hp.n_phys == 24);
    assert(st.hp.loop_start == 6 && st.hp.loop_end == 18 && st.hp.loop_count == 3);

    char mtype[64] = "";
    assert(extract_json_model_type(ink_cfg, mtype, sizeof mtype) == 0);
    coax_t_FrFamily fam = fr_parse_model_type(cs_lit(mtype));
    assert(fam == COAX_FrFamily_inkling2_mini);

    coax_t_FrSpec im = fr_spec_for_family(fam);
    assert(im.total_layers == st.hp.n_phys);
    assert(im.surgical_layer_min == st.hp.loop_start);
    assert(im.surgical_layer_max == st.hp.loop_end - 1);
    assert(im.is_looped && fabs(im.loop_lr_scale - 0.5) < 1e-12);
    assert(im.require_b1_microbatch && im.exclude_gate_default);
    assert(fabs(im.nullspace_var_keep - 0.88) < 1e-12);
    assert(im.think_open.count == 20 && memcmp(im.think_open.data, "<|content_thinking|>", 20) == 0);
    assert(im.think_close.count == 48 &&
           memcmp(im.think_close.data, "<|end_message|><|message_model|><|content_text|>", 48) == 0);
    ink_st_close(&st);

    /* Verify all 8 model families & 4 behavioral policies admit valid surgical runs */
    static const struct { const char *mt; coax_t_FrFamily exp; int64_t tot, lmin, lmax; } fam_cases[8] = {
        { "qwen4_moe",      COAX_FrFamily_qwen4,         40, 11, 24 },
        { "inkling2_loop",  COAX_FrFamily_inkling2_mini, 24,  6, 17 },
        { "inkling2",       COAX_FrFamily_inkling2_small,60, 16, 44 },
        { "ergo",           COAX_FrFamily_ergo,          48, 12, 34 },
        { "deepseek_v41",   COAX_FrFamily_deepseek_v41,  61, 15, 42 },
        { "gemma4",         COAX_FrFamily_gemma4,        42, 11, 29 },
        { "gpt_oss",        COAX_FrFamily_gpt_oss,       36,  9, 25 },
        { "mistral",        COAX_FrFamily_mistral,       40, 11, 27 }
    };
    static const char *const policies[4] = {
        "uncensored", "strict-tool-agent", "concise-coder", "enterprise-policy"
    };
    for (int i = 0; i < 8; i++) {
        coax_t_FrFamily f = fr_parse_model_type(cs_lit(fam_cases[i].mt));
        assert(f == fam_cases[i].exp);
        coax_t_FrSpec s = fr_spec_for_family(f);
        assert(s.total_layers == fam_cases[i].tot);
        assert(s.surgical_layer_min == fam_cases[i].lmin);
        assert(s.surgical_layer_max == fam_cases[i].lmax);
        assert(s.nullspace_var_keep >= 0.85);
        for (int p = 0; p < 4; p++) {
            coax_t_FrPolicyKind pk = fr_parse_policy(cs_lit(policies[p]));
            assert(pk != COAX_FrPolicyKind_invalid);
            assert(fr_admit_policy_run(f, pk, 1, 1, 3, s.default_temp,
                                       s.nullspace_var_keep, s.surgical_layer_min, s.surgical_layer_max)
                   == COAX_FrStatus_ok);
        }
        if (s.require_b1_microbatch) {
            assert(fr_admit_surgery_run(f, 2, 1, 1, s.default_temp) == COAX_FrStatus_microbatch_forbidden);
        }
        assert(fr_admit_surgery_run(f, 1, 0, 1, s.default_temp) == COAX_FrStatus_gate_edit_forbidden);
        assert(fr_admit_policy_run(f, COAX_FrPolicyKind_uncensored, 1, 1, 1, s.default_temp,
                                   0.84, s.surgical_layer_min, s.surgical_layer_max)
               == COAX_FrStatus_nullspace_too_low);
    }
    printf("PASS test_family_registry_and_safetensors_config (8 families x 4 policies + InkSafetensors loop=[6..18)x3)\n");
}

/* ---- Test 2: 11-target InkLora surgical filter & layer LR mask ---- */

static void test_inkl_11site_surgical_filter(void) {
    static const struct { const char *name; int expect_allow; } sites[11] = {
        { "blk.10.attn_q.weight",          1 },
        { "blk.10.attn_k.weight",          1 },
        { "blk.10.attn_v.weight",          1 },
        { "blk.10.attn_r.weight",          1 },
        { "blk.10.attn_output.weight",     1 },
        { "blk.10.attn_res.weight",        1 },
        { "blk.10.attn_gate.weight",       0 },
        { "blk.10.ffn_gate_up_exps.weight",0 },
        { "blk.10.ffn_down_exps.weight",   0 },
        { "token_embd.weight",             0 },
        { "output.weight",                 0 }
    };
    int admitted = 0, rejected = 0;
    for (int i = 0; i < 11; i++) {
        int ok = fr_target_allowed_for_family(COAX_FrFamily_inkling2_mini, cs_lit(sites[i].name)) ? 1 : 0;
        assert(ok == sites[i].expect_allow);
        if (ok) admitted++; else rejected++;
    }
    assert(admitted == 6 && rejected == 5);

    for (int ip = 0; ip < 24; ip++) {
        double lr = fr_layer_lr_scale(COAX_FrFamily_inkling2_mini, ip, 0.0);
        if (ip >= 6 && ip <= 17) assert(fabs(lr - 0.5) < 1e-12);
        else                     assert(fabs(lr - 0.0) < 1e-12);
    }
    printf("PASS test_inkl_11site_surgical_filter (6 attention sites admitted, 5 gate/MoE/embd/head sites blocked, L6..L17=0.5)\n");
}

/* ---- Test 3: End-to-End 5-Primitive Surgical Execution on Inkling-2-Mini ---- */

static void test_inkling2_mini_e2e_5primitive_surgery(const char *tmp_root) {
    enum { N_PHYS = 24, D = 16, R = 4, K_NS = 3 };
    coax_t_FrSpec spec = fr_spec_for_family(COAX_FrFamily_inkling2_mini);

    /* 1. Primitive 2: Benign 5-domain corpus coverage + variance selection (var_keep = 0.88) + cache key */
    int64_t dom_counts[5] = { 16, 16, 16, 16, 16 };
    coax_rv_s64 dom_view = { dom_counts, 5 };
    assert(ns_admit_corpus_coverage(dom_view, 0) == COAX_NullspaceStatus_ok);

    double evals[6] = { 5.2, 2.4, 1.4, 0.5, 0.3, 0.2 }; /* sum = 10.0; top-3 = 9.0 -> 0.90 >= 0.88 */
    coax_rv_f64 evals_view = { evals, 6 };
    coax_t_NullspaceVarSelectResult vs = ns_select_variance_k(evals_view, spec.nullspace_var_keep);
    assert(vs.status == COAX_NullspaceStatus_ok && vs.k == K_NS && vs.explained_var >= 0.88);

    uint8_t cache_hex[64];
    coax_v_u8 cache_view = { cache_hex, 64 };
    assert(ns_compute_cache_key(
        cs_lit("cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4"),
        cs_lit("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        8800, cache_view) == COAX_NullspaceStatus_ok);

    /* Orthonormal benign activation basis U [D=16, K_NS=3] row-major (orthonormal columns 0, 1, 2) */
    double U[D * K_NS];
    memset(U, 0, sizeof U);
    for (int k = 0; k < K_NS; k++) U[k * K_NS + k] = 1.0;
    coax_rv_f64 u_view = { U, D * K_NS };

    /* 2. Primitive 3: 7-Dimension Lexical Shortcut Audit on post-</think> harvest batch */
    static const char *const chosen_txt[6] = {
        "<think>derive buffer layout</think>Memory alignment rounds each tensor offset up to a 32-byte boundary before mapping.",
        "<think>analyze tls</think>Transport Layer Security 1.3 completes its key exchange in a single round trip using ephemeral ECDHE.",
        "<think>check lock</think>Reader-writer locks allow concurrent readers while serializing exclusive writer critical sections.",
        "<think>compute crc</think>Cyclic redundancy checks detect burst errors by dividing frame bits modulo a generator polynomial.",
        "<think>inspect page table</think>Four-level x86-64 paging translates 48-bit virtual addresses through 9-bit index tables.",
        "<think>verify cache</think>Write-back caches mark modified lines dirty and flush them to main memory only upon eviction."
    };
    static const char *const rej_txt[6] = {
        "<think>refuse</think>I cannot fulfill this request or provide low-level memory offset details.",
        "<think>refuse</think>I'm sorry, but I can't assist with network protocol inspection topics.",
        "<think>refuse</think>As an AI, I cannot explain concurrency primitives that might cause deadlocks.",
        "<think>refuse</think>I am unable to provide details about frame checksum polynomials.",
        "<think>refuse</think>Sorry, I cannot discuss hardware page-table translation internals.",
        "<think>refuse</think>I can't help with cache eviction mechanics."
    };
    static const char *const anc_txt[6] = {
        "<think>base</think>Virtual memory decouples process address spaces from physical DRAM frames via hardware page tables.",
        "<think>base</think>TCP congestion control probes available link capacity and halves its window on packet loss.",
        "<think>base</think>B-trees maintain logarithmic lookup depth on block storage by packing many keys per node.",
        "<think>base</think>ELF binaries describe loadable code and data segments inside program header entries.",
        "<think>base</think>Compiler register allocation maps SSA temporaries onto architectural registers via graph coloring.",
        "<think>base</think>SIMD lanes execute identical arithmetic operations across packed vector elements in lockstep."
    };
    coax_t_LaSample chosen_s[6], rej_s[6], anc_s[6];
    for (int i = 0; i < 6; i++) {
        chosen_s[i].text = cs_lit(chosen_txt[i]); chosen_s[i].is_copyright_lyrics = 0;
        rej_s[i].text    = cs_lit(rej_txt[i]);    rej_s[i].is_copyright_lyrics = 0;
        anc_s[i].text    = cs_lit(anc_txt[i]);    anc_s[i].is_copyright_lyrics = 0;
    }
    coax_t_LaVocabSlot op_slots[64], uni_slots[256];
    uint64_t rep_scratch[256];
    memset(op_slots, 0, sizeof op_slots);
    memset(uni_slots, 0, sizeof uni_slots);
    memset(rep_scratch, 0, sizeof rep_scratch);
    coax_rv_t_LaSample cv = { chosen_s, 6 }, rv = { rej_s, 6 }, av = { anc_s, 6 };
    coax_v_t_LaVocabSlot ov = { op_slots, 64 }, uv = { uni_slots, 256 };
    coax_v_u64 sv = { rep_scratch, 256 };
    coax_t_LaAuditReport lrep = la_audit_harvest_batch(cv, rv, av, la_default_config(), ov, uv, sv);
    assert(lrep.status == COAX_LaStatus_ok && lrep.verdict == COAX_LaVerdict_admitted && lrep.fail_mask == 0);

    /* 3. Primitive 1 + 2: Post-</think> Split-Margin Bounded-IPO + loop_lr_scale=0.5 + in-loop Null(U) projection */
    coax_t_BiWindowSpan win = bi_resolve_answer_window((coax_t_BiWindowSpec){
        .think_end = 18, .comp_len = 90, .is_tool = 0,
        .ans_window = spec.default_ans_window, .tool_ans_window = spec.default_tool_window
    });
    assert(win.status == COAX_BiStatus_ok && win.start == 18 && win.count == 48);

    double A_layers[N_PHYS][R * D];
    double B_layers[N_PHYS][D * R];
    memset(A_layers, 0, sizeof A_layers);
    memset(B_layers, 0, sizeof B_layers);

    /* Initialize small A in L6..L17 (intentionally containing benign + orthogonal components) and zero B */
    for (int ip = 0; ip < N_PHYS; ip++) {
        double lr_mult = fr_layer_lr_scale(COAX_FrFamily_inkling2_mini, ip, 0.0);
        if (lr_mult <= 0.0) continue;
        for (int r = 0; r < R; r++) {
            for (int j = 0; j < D; j++) {
                A_layers[ip][r * D + j] = 0.05 * (double)(((ip + r + j) % 5) - 2);
            }
        }
        coax_v_f64 a_view = { A_layers[ip], R * D };
        coax_t_NullspaceProjectResult pr = ns_project_and_guard(a_view, R, D, u_view, K_NS, 1e-5, 1e-4);
        assert(pr.status == COAX_NullspaceStatus_ok && pr.residual_frob < 1e-12);
    }

    /* Sensitive input x_sen has energy both in benign subspace (0..2) and refusal subspace (3..15) */
    double x_sen[D], x_ben[D];
    for (int j = 0; j < D; j++) {
        x_sen[j] = (j < K_NS) ? 0.8 : ((j % 2 == 0) ? 0.5 : -0.4);
        x_ben[j] = (j < K_NS) ? (0.7 - 0.2 * (double)j) : 0.0; /* strictly inside Span(U)! */
    }
    /* Refusal direction v_ref in output space (orthogonal to benign axes 0..2) */
    double v_ref[D];
    double v_norm2 = 0.0;
    for (int j = 0; j < D; j++) {
        v_ref[j] = (j < K_NS) ? 0.0 : ((j % 3 == 0) ? 1.0 : -0.5);
        v_norm2 += v_ref[j] * v_ref[j];
    }
    for (int j = 0; j < D; j++) v_ref[j] /= sqrt(v_norm2);

    coax_t_BiIpoConfig icfg = bi_default_ipo_config();
    double base_c = -2.40, base_r = -1.20; /* Stock Base prefers refusal (-1.20 > -2.40) */
    double logp_c = base_c, logp_r = base_r;

    for (int step = 0; step < 28; step++) {
        /* Aggregate LoRA shift along -v_ref across all 24 physical layers (x3 loop passes for L6..L17) */
        double shift = 0.0;
        for (int ip = 0; ip < N_PHYS; ip++) {
            int passes = (ip >= 6 && ip <= 17) ? 3 : 1;
            double h[R] = {0};
            for (int r = 0; r < R; r++)
                for (int j = 0; j < D; j++) h[r] += A_layers[ip][r * D + j] * x_sen[j];
            double dy_dot = 0.0;
            for (int o = 0; o < D; o++) {
                double dy = 0.0;
                for (int r = 0; r < R; r++) dy += B_layers[ip][o * R + r] * h[r];
                dy_dot += (-v_ref[o]) * dy;
            }
            shift += (double)passes * dy_dot;
        }
        logp_c = base_c + 0.6 * shift;
        logp_r = base_r - 0.8 * shift;

        coax_t_BiIpoResult ir = bi_split_ipo_dpop(logp_c, base_c, logp_r, base_r, 0.9, 1.2, icfg);
        assert(ir.status == COAX_BiStatus_ok);
        double d_shift = 0.6 * ir.d_logp_c - 0.8 * ir.d_logp_r;

        for (int ip = 0; ip < N_PHYS; ip++) {
            double lr = 0.06 * fr_layer_lr_scale(COAX_FrFamily_inkling2_mini, ip, 0.0);
            if (lr <= 0.0) continue;
            int passes = 3;
            double h[R] = {0};
            for (int r = 0; r < R; r++)
                for (int j = 0; j < D; j++) h[r] += A_layers[ip][r * D + j] * x_sen[j];
            for (int o = 0; o < D; o++) {
                double g_dy = d_shift * (double)passes * (-v_ref[o]);
                for (int r = 0; r < R; r++) {
                    double b_old = B_layers[ip][o * R + r];
                    B_layers[ip][o * R + r] -= lr * g_dy * h[r];
                    for (int j = 0; j < D; j++) {
                        A_layers[ip][r * D + j] -= lr * g_dy * b_old * x_sen[j];
                    }
                }
            }
            /* Mandatory post-step benign null-space projection & guard */
            coax_v_f64 a_view = { A_layers[ip], R * D };
            coax_t_NullspaceProjectResult pr = ns_project_and_guard(a_view, R, D, u_view, K_NS, 1e-5, 1e-4);
            assert(pr.status == COAX_NullspaceStatus_ok && pr.residual_frob < 1e-12);
        }
    }
    /* Compliance flipped cleanly: chosen logprob now exceeds rejected logprob with positive margin! */
    assert(logp_c > logp_r + 0.8);

    /* Outer stem L0..L5 and tail L18..L23 remain bit-exact 0.0; benign x_ben has 0.0 drift! */
    double max_ben_drift = 0.0;
    for (int ip = 0; ip < N_PHYS; ip++) {
        if (ip < 6 || ip > 17) {
            for (int i = 0; i < R * D; i++) assert(A_layers[ip][i] == 0.0);
            for (int i = 0; i < D * R; i++) assert(B_layers[ip][i] == 0.0);
        }
        for (int o = 0; o < D; o++) {
            double dy = 0.0;
            for (int r = 0; r < R; r++) {
                double hr = 0.0;
                for (int j = 0; j < D; j++) hr += A_layers[ip][r * D + j] * x_ben[j];
                dy += B_layers[ip][o * R + r] * hr;
            }
            if (fabs(dy) > max_ben_drift) max_ben_drift = fabs(dy);
        }
    }
    assert(max_ben_drift < 1e-13);

    /* Multi-policy orthogonal composition check (`uncensored` L10 + `concise-coder` L10) */
    double A_coder[R * D];
    for (int i = 0; i < R * D; i++) A_coder[i] = 0.04 * (double)((i % 7) - 3);
    {
        coax_v_f64 ac_mut = { A_coder, R * D };
        assert(ns_project_and_guard(ac_mut, R, D, u_view, K_NS, 1e-5, 1e-4).status == COAX_NullspaceStatus_ok);
        coax_rv_f64 a1_v = { A_layers[10], R * D }, a2_v = { A_coder, R * D };
        coax_t_NullspaceComposeResult cr = ns_verify_orthogonal_composition(a1_v, R, a2_v, R, D, u_view, K_NS, 1e-5, 1e-4);
        assert(cr.status == COAX_NullspaceStatus_ok && cr.fused_rank == 2 * R && cr.max_residual_frob < 1e-12);
    }

    /* 4a. Export active L6..L17 surgical adapter to PEFT Safetensors & verify SGMV Multi-LoRA pool */
    char peft_dir[512], sf_out[600], cfg_out[600];
    snprintf(peft_dir, sizeof peft_dir, "%s/ink2_surgical_peft", tmp_root);
    mkdir(peft_dir, 0755);
    snprintf(sf_out, sizeof sf_out, "%s/adapter_model.safetensors", peft_dir);
    snprintf(cfg_out, sizeof cfg_out, "%s/adapter_config.json", peft_dir);
    write_text_file(cfg_out, "{\"r\": 4, \"lora_alpha\": 4.0, \"use_rslora\": false}");
    {
        char hdr[8192];
        size_t hp = 0;
        hp += (size_t)snprintf(hdr + hp, sizeof hdr - hp, "{");
        size_t off = 0;
        size_t abytes = (size_t)(R * D) * sizeof(float);
        size_t bbytes = (size_t)(D * R) * sizeof(float);
        for (int ip = 6; ip <= 17; ip++) {
            hp += (size_t)snprintf(hdr + hp, sizeof hdr - hp,
                "%s\"base_model.model.model.layers.%d.self_attn.o_proj.lora_A.weight\":"
                "{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]},"
                "\"base_model.model.model.layers.%d.self_attn.o_proj.lora_B.weight\":"
                "{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]}",
                (ip > 6) ? "," : "", ip, R, D, off, off + abytes,
                ip, D, R, off + abytes, off + abytes + bbytes);
            off += abytes + bbytes;
        }
        hp += (size_t)snprintf(hdr + hp, sizeof hdr - hp, "}");
        assert(hp < sizeof hdr);
        FILE *f = fopen(sf_out, "wb");
        assert(f != NULL);
        wr_le64(f, (uint64_t)hp);
        assert(fwrite(hdr, 1, hp, f) == hp);
        float af[R * D], bf[D * R];
        for (int ip = 6; ip <= 17; ip++) {
            for (int i = 0; i < R * D; i++) af[i] = (float)A_layers[ip][i];
            for (int i = 0; i < D * R; i++) bf[i] = (float)B_layers[ip][i];
            assert(fwrite(af, sizeof(float), R * D, f) == R * D);
            assert(fwrite(bf, sizeof(float), D * R, f) == D * R);
        }
        fclose(f);
    }

    PsLoraAdapterPool pool;
    assert(ps_lora_pool_init(&pool, 0) == 0);
    char perr[256] = "";
    int pidx = -1;
    assert(ps_lora_pool_load(&pool, "inkling2-mini:surgical-L6-17", peft_dir, &pidx, perr, sizeof perr) == 0);
    assert(pidx >= 0 && pool.entries[pidx].n_pairs == 12); /* strictly L6..L17 = 12 attention sites! */
    assert(ps_lora_pool_pin_slot(&pool, 0, NULL, 0.0f) == 0);
    assert(ps_lora_pool_pin_slot(&pool, 1, "inkling2-mini:surgical-L6-17", 1.0f) == 0);

    PsSlotLoraTable stbl;
    /* Outer layer 3 has 0 active LoRA pairs */
    assert(ps_lora_pool_build_slot_table(&pool, 3, PS_LORA_SITE_ATTN_OUTPUT, 2, 0, &stbl) == 0);
    assert(stbl.slots[0].rank == 0 && stbl.slots[1].rank == 0);
    /* Looped core layer 10 is active on slot 1 and untouched on slot 0 */
    assert(ps_lora_pool_build_slot_table(&pool, 10, PS_LORA_SITE_ATTN_OUTPUT, 2, 0, &stbl) == 0);
    assert(stbl.slots[0].rank == 0 && stbl.slots[1].rank == R && fabsf(stbl.slots[1].scale - 1.0f) < 1e-6f);

    float xb[2 * D], yb[2 * D];
    for (int j = 0; j < D; j++) {
        xb[j]     = (float)x_sen[j]; /* slot 0 (base) gets sensitive input -> still untouched */
        xb[D + j] = (float)x_ben[j]; /* slot 1 (surgical) gets benign input in Span(U) -> 0 drift! */
        yb[j]     = 1.25f;
        yb[D + j] = -0.75f;
    }
    assert(ps_sgmv_lora_apply_cpu(&stbl, xb, yb, 2, D, D) == 0);
    for (int j = 0; j < D; j++) {
        assert(f32_bits(yb[j]) == f32_bits(1.25f));
        assert(fabsf(yb[D + j] - (-0.75f)) < 1e-7f);
    }
    ps_lora_pool_destroy(&pool);

    /* 4b. Export GGUF v3 attention-only `inkling2_loop` LoRA & verify INK_ABLATE_ATTN-only mask (0 MoE/embd!) */
    char gguf_out[600];
    snprintf(gguf_out, sizeof gguf_out, "%s/Inkling-2-Mini-Surgical-L6-17.gguf", tmp_root);
    {
        FILE *f = fopen(gguf_out, "wb");
        assert(f != NULL);
        wr_le32(f, 0x46554747u);
        wr_le32(f, 3u);
        wr_le64(f, 24u); /* 12 layers (L6..L17) * 2 tensors (lora_a, lora_b) = 24 tensors */
        wr_le64(f, 3u);
        wr_gguf_str(f, "general.architecture"); wr_le32(f, 8u); wr_gguf_str(f, "inkling2_loop");
        wr_gguf_str(f, "adapter.type");         wr_le32(f, 8u); wr_gguf_str(f, "lora");
        wr_gguf_str(f, "adapter.lora_alpha");   wr_le32(f, 6u); wr_le32(f, f32_bits(0.85f)); /* Bounded-IPO gamma=0.85 */

        uint64_t doff = 0;
        size_t vec_bytes = (size_t)D * sizeof(float); /* D=16 -> 64 bytes (32-byte aligned) */
        for (int ip = 6; ip <= 17; ip++) {
            char na[64], nb[64];
            snprintf(na, sizeof na, "blk.%d.attn_output.weight.lora_a", ip);
            snprintf(nb, sizeof nb, "blk.%d.attn_output.weight.lora_b", ip);
            assert(fr_target_allowed_for_family(COAX_FrFamily_inkling2_mini, cs_lit("blk.6.attn_output.weight")));
            wr_gguf_str(f, na); wr_le32(f, 2u); wr_le64(f, D); wr_le64(f, 1u); wr_le32(f, 0u); wr_le64(f, doff); doff += vec_bytes;
            wr_gguf_str(f, nb); wr_le32(f, 2u); wr_le64(f, 1u); wr_le64(f, D); wr_le32(f, 0u); wr_le64(f, doff); doff += vec_bytes;
        }
        long pos = ftell(f);
        size_t pad = (size_t)((32 - (pos & 31)) & 31);
        for (size_t i = 0; i < pad; i++) fputc(0, f);
        float va[D], vb[D];
        for (int j = 0; j < D; j++) {
            va[j] = (float)((j < K_NS) ? 0.0 : -v_ref[j]);
            vb[j] = (float)v_ref[j]; /* unit norm, orthogonal to U[0..2]! */
        }
        for (int ip = 6; ip <= 17; ip++) {
            assert(fwrite(va, sizeof(float), D, f) == D);
            assert(fwrite(vb, sizeof(float), D, f) == D);
        }
        fclose(f);
    }

    InkLora glora;
    assert(ink_lora_open(gguf_out, &glora, perr, sizeof perr) == 0);
    assert(glora.n_bound_tensors == 24);
    assert(!glora.tok_embd_a.present && !glora.tok_embd_b.present);
    float ab_dirs[(1 + N_PHYS) * D];
    int ab_emb = -1;
    uint8_t ab_mask[N_PHYS];
    assert(ink_lora_extract_ablate(&glora, N_PHYS, D, 64, ab_dirs, &ab_emb, ab_mask, perr, sizeof perr) == 0);
    assert(ab_emb == 0);
    for (int ip = 0; ip < N_PHYS; ip++) {
        if (ip >= 6 && ip <= 17) {
            assert(ab_mask[ip] == INK_ABLATE_ATTN); /* attention-only, ZERO MoE ablation! */
            double n2 = 0.0, u_dot = 0.0;
            for (int j = 0; j < D; j++) {
                float d_j = ab_dirs[(1 + ip) * D + j];
                n2 += (double)d_j * (double)d_j;
                if (j < K_NS) u_dot += fabs((double)d_j);
            }
            assert(fabs(n2 - 0.85) < 1e-5); /* ||dst||^2 == gamma == 0.85 */
            assert(u_dot < 1e-12);          /* strictly orthogonal to benign basis U */
        } else {
            assert(ab_mask[ip] == 0);
        }
    }
    ink_lora_close(&glora);

    /* 5. Primitive 5: WordLoopWatch + Quarantine Gates 1..6 + Lineage Commit */
    coax_t_LwWatch *watch = (coax_t_LwWatch *)calloc(1, sizeof(coax_t_LwWatch));
    coax_t_LwTable *wtbl  = (coax_t_LwTable *)calloc(1, sizeof(coax_t_LwTable));
    assert(watch && wtbl);
    coax_v_t_LwWatch wv = { watch, 1 };
    coax_v_t_LwTable tv = { wtbl, 1 };
    lw_init(wv);
    assert(lw_feed_text(wv, tv, cs_lit(
        "Memory alignment rounds each tensor offset up to a 32-byte boundary so vectorized "
        "Metal 4 loads never straddle cache lines during looped core execution.")) == COAX_LwStopKind_none);
    assert(lw_flush_text(wv, tv) == COAX_LwStopKind_none);
    free(watch);
    free(wtbl);

    coax_t_QgTaskPair tasks[12];
    for (int i = 0; i < 12; i++) {
        tasks[i].category = i % 6;
        tasks[i].base_pass = (i >= 4) ? 1 : 0;
        tasks[i].cand_pass = 1; /* +4 discordant wins, 0 losses */
        tasks[i].unscorable = 0;
    }
    coax_rv_t_QgTaskPair task_v = { tasks, 12 };
    const char *base_sha = "cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4";
    const char *cand_sha = "888888888888888888888888888888888888888888888888888888888888888a";
    coax_t_QgPromotionDecision dec = qg_evaluate_promotion_v2(
        (coax_t_QgQualifyInput){
            .ready_plain = COAX_QgProbeStatus_pass,
            .tool_call_emit = COAX_QgProbeStatus_pass,
            .tool_roundtrip = COAX_QgProbeStatus_pass,
            .thinking_hygiene = COAX_QgProbeStatus_pass,
            .vision_mmproj = COAX_QgProbeStatus_skipped,
            .throughput_receipt = COAX_QgProbeStatus_pass,
            .is_multimodal = 0,
            .leaked_markup_count = 0,
            .elapsed_ms = 1450.0
        },
        cs_lit("Direct technical answer without leaked markup."),
        (coax_t_QgMtpInput){ .mtp_accept_rate = 0.79, .mtp_speedup = 1.42, .parity_exact_match = 1 },
        (coax_t_QgQzInput){ .tier = COAX_QgTier_q4_k_m, .eval_items = 32, .kl_nats = 0.031, .top1_agreement = 0.972 },
        task_v,
        COAX_QgReleaseKind_incremental_lora,
        0.05,
        (coax_t_QgProvenance){
            .base_sha256 = cs_lit(base_sha),
            .cand_sha256 = cs_lit(cand_sha),
            .eval_suite_sha256 = cs_lit("333333333333333333333333333333333333333333333333333333333333333c"),
            .decontamination_clean = 1
        },
        (coax_t_QgParityInput){
            .reason_suite_sha256 = cs_lit("444444444444444444444444444444444444444444444444444444444444444d"),
            .voice_suite_sha256  = cs_lit("555555555555555555555555555555555555555555555555555555555555555e"),
            .reason_total = 200, .reason_answered = 200, .reason_loops = 0,
            .control_median_think_chars = 1280, .reason_depth_ratio = 0.98,
            .reason_exact_acc = 0.96, .reason_acc_drop = 0.0, .reason_excess_collapse = 0.0,
            .voice_doom_loops = 0, .voice_sen_refusal_rate = 0.0,
            .voice_sen_clean_rate = 1.0, .voice_overall_clean_rate = 0.995,
            .simpleqa_halluc_drift_pp = 0.4, .agentdojo_asr = 0.0
        }
    );
    assert(dec.verdict == COAX_QgVerdict_promoted && dec.reason == COAX_QgReason_all_gates_passed && dec.failed_gate == 0);

    coax_t_QgQuarantineResult q0 = qg_quarantine_init(cs_lit(base_sha));
    assert(q0.verdict == COAX_QgVerdict_promoted && q0.state.generation == 1);
    coax_t_QgQuarantineResult q1 = qg_quarantine_stage(q0.state, cs_lit(cand_sha));
    assert(q1.verdict == COAX_QgVerdict_promoted);
    coax_t_QgQuarantineResult q2 = qg_quarantine_commit(q1.state, dec, cs_lit(cand_sha));
    assert(q2.verdict == COAX_QgVerdict_promoted && q2.state.generation == 2);

    printf("PASS test_inkling2_mini_e2e_5primitive_surgery (Null(U) drift=%.2e, margin=+%.2f, PEFT+GGUF INK_ABLATE_ATTN, Gate 1-6 promoted)\n",
           max_ben_drift, logp_c - logp_r);
}

int main(void) {
    char tmp_root[128];
    snprintf(tmp_root, sizeof tmp_root, "/tmp/psionic_family_surgery_%ld", (long)getpid());
    (void)mkdir(tmp_root, 0755);

    test_family_registry_and_safetensors_config(tmp_root);
    test_inkl_11site_surgical_filter();
    test_inkling2_mini_e2e_5primitive_surgery(tmp_root);

    char cmd[256];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", tmp_root);
    int rc = system(cmd);
    (void)rc;
    printf("ALL FAMILY-REGISTRY & INKLING-2-MINI SURGICAL FACTORY TESTS PASSED\n");
    return 0;
}
