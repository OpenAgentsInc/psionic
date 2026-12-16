/* Firm reason: 5 (strict C++14 -Wall -Wextra -Werror ASan/UBSan unit & mock-PJRT
   integration test for psionic/lib/tpu/deepseek-v41-graph.coax, tpu-host.{h,c},
   tpu-pylon-beacon.h, and tpu_mock_pjrt.c across TP=8 and EP=64). */
#define _POSIX_C_SOURCE 200809L

#include "tpu-host.h"
#include "tpu-coax.h"
#include "tpu-deepseek-loader.h"
#define tpu_sha256_hex tpu_ds41_sha256_hex
#include "tpu-pylon-beacon.h"

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(stderr, "FAIL %s:%d: %s (pt_log=%s)\n",                           \
                    __FILE__, __LINE__, #cond, pt_log());                             \
            return 1;                                                                 \
        }                                                                             \
    } while (0)

static bool mlir_delimiters_balanced(const char *s, size_t n) {
    int braces = 0;
    int parens = 0;
    int angles = 0;
    bool in_quotes = false;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (c == '"') {
            in_quotes = !in_quotes;
            continue;
        }
        if (in_quotes) continue;
        if (c == '{') braces++;
        else if (c == '}') { if (--braces < 0) return false; }
        else if (c == '(') parens++;
        else if (c == ')') { if (--parens < 0) return false; }
        else if (c == '<') angles++;
        else if (c == '>') {
            if (i > 0 && s[i - 1] == '-') continue; /* '->' arrow */
            if (--angles < 0) return false;
        }
    }
    return !in_quotes && braces == 0 && parens == 0 && angles == 0;
}

static bool mlir_no_self_ssa_use(const std::string &mlir) {
    size_t pos = 0;
    while (pos < mlir.size()) {
        size_t nl = mlir.find('\n', pos);
        if (nl == std::string::npos) nl = mlir.size();
        std::string line = mlir.substr(pos, nl - pos);
        pos = nl + 1;
        size_t eq = line.find(" = ");
        if (eq == std::string::npos) continue;
        size_t pct = line.find('%');
        if (pct == std::string::npos || pct >= eq) continue;
        size_t end_id = pct + 1;
        while (end_id < eq && (isalnum((unsigned char)line[end_id]) || line[end_id] == '_')) end_id++;
        std::string lhs = line.substr(pct, end_id - pct);
        std::string rhs = line.substr(eq + 3);
        size_t hit = rhs.find(lhs);
        while (hit != std::string::npos) {
            size_t after = hit + lhs.size();
            if (after >= rhs.size() || (!isalnum((unsigned char)rhs[after]) && rhs[after] != '_')) {
                fprintf(stderr, "Self-SSA use on line: %s\n", line.c_str());
                return false;
            }
            hit = rhs.find(lhs, after);
        }
    }
    return true;
}

static bool mlir_no_enclosing_ssa_shadow(const std::string &mlir) {
    std::vector<std::set<std::string>> scopes(1);
    size_t pos = 0;
    while (pos < mlir.size()) {
        size_t nl = mlir.find('\n', pos);
        if (nl == std::string::npos) nl = mlir.size();
        std::string line = mlir.substr(pos, nl - pos);
        pos = nl + 1;
        if (line.find("func.func ") != std::string::npos) {
            scopes.assign(1, std::set<std::string>());
        }
        auto record_def = [&](const std::string &id) -> bool {
            for (const auto &sc : scopes) {
                if (sc.count(id)) {
                    fprintf(stderr, "Duplicate/shadowed SSA '%s' on line: %s\n", id.c_str(), line.c_str());
                    return false;
                }
            }
            scopes.back().insert(id);
            return true;
        };
        if (line.find("^bb0(") != std::string::npos) {
            size_t p = line.find("^bb0(") + 5;
            while (p < line.size() && line[p] != ')') {
                if (line[p] == '%') {
                    size_t e = p + 1;
                    while (e < line.size() && (isalnum((unsigned char)line[e]) || line[e] == '_')) e++;
                    if (!record_def(line.substr(p, e - p))) return false;
                    p = e;
                } else {
                    p++;
                }
            }
        } else {
            size_t eq = line.find(" = ");
            if (eq != std::string::npos) {
                size_t pct = line.find('%');
                if (pct != std::string::npos && pct < eq) {
                    size_t e = pct + 1;
                    while (e < eq && (isalnum((unsigned char)line[e]) || line[e] == '_')) e++;
                    if (!record_def(line.substr(pct, e - pct))) return false;
                }
            }
        }
        bool in_q = false;
        for (size_t i = 0; i < line.size(); i++) {
            if (line[i] == '"') { in_q = !in_q; continue; }
            if (in_q) continue;
            if (line[i] == '{') scopes.push_back(std::set<std::string>());
            else if (line[i] == '}' && scopes.size() > 1) scopes.pop_back();
        }
    }
    return true;
}

static int compile_and_check_exec(const std::string &mlir, int num_replicas,
                                  size_t expect_min_params, bool expect_alias,
                                  PtMemoryLayout *first_4d_layout_out) {
    CHECK(mlir_delimiters_balanced(mlir.data(), mlir.size()));
    CHECK(mlir_no_self_ssa_use(mlir));
    CHECK(mlir_no_enclosing_ssa_shadow(mlir));
    PtExecutable ex = nullptr;
    double sec = 0.0;
    CHECK(pt_compile_mlir_pmap(mlir.data(), mlir.size(), num_replicas, &ex, &sec) == PT_OK);
    CHECK(ex != nullptr);

    PtCompiledMemoryStats mstats;
    memset(&mstats, 0, sizeof(mstats));
    CHECK(pt_executable_get_compiled_memory_stats(ex, &mstats) == PT_OK);
    CHECK(mstats.generated_code_bytes > 0);
    if (expect_alias) {
        CHECK(mstats.alias_bytes > 0);
    } else {
        CHECK(mstats.alias_bytes == 0);
    }

    PtMemoryLayout layouts[128];
    size_t n_layouts = 0;
    CHECK(pt_executable_get_parameter_layouts(ex, layouts, 128, &n_layouts) == PT_OK);
    CHECK(n_layouts >= expect_min_params);
    if (first_4d_layout_out) {
        memset(first_4d_layout_out, 0, sizeof(*first_4d_layout_out));
        for (size_t i = 0; i < n_layouts; i++) {
            if (layouts[i].valid && strstr(layouts[i].serialized, "(4,1)") != nullptr) {
                *first_4d_layout_out = layouts[i];
                break;
            }
        }
    }

    char *opt_hlo = nullptr;
    size_t opt_len = 0;
    CHECK(pt_executable_get_optimized_hlo(ex, &opt_hlo, &opt_len) == PT_OK);
    CHECK(opt_hlo != nullptr && opt_len > 0);
    free(opt_hlo);

    uint8_t *ser = nullptr;
    size_t ser_len = 0;
    CHECK(pt_executable_serialize(ex, &ser, &ser_len) == PT_OK);
    CHECK(ser != nullptr && ser_len > 0);

    PtExecutable ex2 = nullptr;
    double dsec = 0.0;
    CHECK(pt_executable_deserialize_and_load(ser, ser_len, &ex2, &dsec) == PT_OK);
    CHECK(ex2 != nullptr);
    free(ser);

    CHECK(pt_executable_destroy(ex2) == PT_OK);
    CHECK(pt_executable_destroy(ex) == PT_OK);
    return 0;
}

static int test_all_ds41_modules_across_tp8_and_ep64(void) {
    std::vector<uint8_t> buf(1048576);
    coax_v_u8 out_v = { buf.data(), (int64_t)buf.size() };

    const char *lay_4d = "{2,3,1,0:T(8,128)(4,1)}";
    const char *lay_3d = "{2,1,0:T(8,128)(4,1)}";
    coax_string lay4_s = { lay_4d, (int64_t)strlen(lay_4d) };
    coax_string lay3_s = { lay_3d, (int64_t)strlen(lay_3d) };

    /* 1. 4-stream [B, 4, 5120] 20-iter Sinkhorn-Knopp Hyper-Connections */
    {
        coax_t_TpuEmitResult r = tpu_ds41_emit_hc_sinkhorn_module(out_v, 2, 5120, 4, 20);
        CHECK(r.status == COAX_TpuEmitStatus_ok && r.written > 1000);
        std::string mlir((const char *)buf.data(), (size_t)r.written);
        CHECK(mlir.find("1.0e-20") != std::string::npos);
        CHECK(mlir.find("1.0e-06") != std::string::npos);
        CHECK(mlir.find("tensor<2x4x5120xf32>") != std::string::npos);
        if (compile_and_check_exec(mlir, 1, 6, false, nullptr) != 0) return 1;
    }

    /* 2. [32, 32] UE8M0-scaled f8E4M3FN -> BF16 VPU unpack + dot_general */
    {
        coax_t_TpuEmitResult r = tpu_ds41_emit_fp8_block32_matmul(out_v, 2, 1280, 5120);
        CHECK(r.status == COAX_TpuEmitStatus_ok && r.written > 400);
        std::string mlir((const char *)buf.data(), (size_t)r.written);
        CHECK(mlir.find("tensor<1280x5120xf8E4M3FN>") != std::string::npos);
        CHECK(mlir.find("tensor<40x160xui8>") != std::string::npos);
        CHECK(mlir.find("dense<23>") != std::string::npos);
        CHECK(mlir.find("stablehlo.shift_left") != std::string::npos);
        CHECK(mlir.find("stablehlo.bitcast_convert") != std::string::npos);
        if (compile_and_check_exec(mlir, 1, 3, false, nullptr) != 0) return 1;
    }

    /* 3. Test BOTH TP=8 (384 experts, moe_inter/8 = 288) AND EP=64 (384/64 = 6 experts/chip)! */
    const int ep_modes[2] = { 1, 64 };
    for (int mi = 0; mi < 2; mi++) {
        coax_t_TpuDs41Config cfg;
        coax_default_t_TpuDs41Config(&cfg);
        cfg.n_layers = 40;
        cfg.batch = 2;
        cfg.tp_ways = 8;
        cfg.ep_ways = ep_modes[mi];
        cfg.donate_kv = true;

        CHECK(tpu_ds41_config_valid(cfg));
        int64_t reps = tpu_ds41_num_replicas(cfg);
        CHECK(reps == (ep_modes[mi] > 1 ? 64 : 8));
        CHECK(tpu_ds41_experts_per_replica(cfg) == (ep_modes[mi] > 1 ? 6 : 384));
        CHECK(tpu_ds41_teacher_record_bytes(cfg.teacher_topk) == 768);

        /* 3a. 384-expert top-6 sqrtsoftplus + swiglu_limit=10.0 MoE module */
        {
            coax_t_TpuEmitResult r = tpu_ds41_emit_moe_layer_module(out_v, cfg, lay3_s);
            CHECK(r.status == COAX_TpuEmitStatus_ok);
            std::string mlir((const char *)buf.data(), (size_t)r.written);
            CHECK(mlir.find("stablehlo.log_plus_one") != std::string::npos);
            CHECK(mlir.find("stablehlo.sqrt") != std::string::npos);
            CHECK(mlir.find("dense<1.5>") != std::string::npos);
            CHECK(mlir.find("dense<10.0>") != std::string::npos);
            CHECK(mlir.find("dense<-10.0>") != std::string::npos);
            if (cfg.ep_ways == 64) {
                CHECK(mlir.find("tensor<6x2304x2560xui8>") != std::string::npos);
            } else {
                CHECK(mlir.find("tensor<384x288x2560xui8>") != std::string::npos);
            }
            if (compile_and_check_exec(mlir, (int)reps, 16, false, nullptr) != 0) return 1;
        }

        /* 3b. MLA + Lightning Indexer Sparse Attention across window(0), source(2, 20), borrower(39) */
        const int test_layers[4] = { 0, 2, 20, 39 };
        for (int li = 0; li < 4; li++) {
            coax_t_TpuEmitResult r = tpu_ds41_emit_mla_sparse_attn_module(out_v, cfg, test_layers[li]);
            CHECK(r.status == COAX_TpuEmitStatus_ok);
            std::string mlir((const char *)buf.data(), (size_t)r.written);
            CHECK(mlir.find("tf.aliasing_output = 1 : i32") != std::string::npos);
            if (test_layers[li] >= 2) {
                CHECK(mlir.find("tensor<2x640x512xbf16>") != std::string::npos); /* 128 + 512 */
            }
            if (compile_and_check_exec(mlir, (int)reps, 26, true, nullptr) != 0) return 1;
        }

        /* 3c. Whole-program 40-layer decode_step & 32-token prefill_chunk (Engram [B,2,24,256] BF16) */
        {
            coax_t_TpuEmitResult r = tpu_ds41_emit_decode_step_module(out_v, cfg, lay4_s);
            CHECK(r.status == COAX_TpuEmitStatus_ok);
            std::string mlir((const char *)buf.data(), (size_t)r.written);
            CHECK(mlir.find("%engram_in: tensor<2x2x24x256xbf16>") != std::string::npos);
            CHECK(mlir.find("%eng_wkv_f8: tensor<2x25600x6144xf8E4M3FN>") != std::string::npos);
            CHECK(mlir.find("tf.aliasing_output = 4 : i32") != std::string::npos);
            CHECK(mlir.find("tf.aliasing_output = 5 : i32") != std::string::npos);
            CHECK(mlir.find("tf.aliasing_output = 6 : i32") != std::string::npos);
            CHECK(mlir.find("tf.aliasing_output = 7 : i32") != std::string::npos);
            CHECK(mlir.find("tensor<2x3x5120xbf16>") != std::string::npos);
            CHECK(mlir.find("tensor<2x128xi32>") != std::string::npos);
            CHECK(mlir.find("tensor<2x128xbf16>") != std::string::npos);
            if (cfg.ep_ways == 64) {
                CHECK(mlir.find("tensor<40x6x2304x2560xui8>") != std::string::npos);
                CHECK(mlir.find("tensor<2020x5120xbf16>") != std::string::npos);
            } else {
                CHECK(mlir.find("tensor<40x384x288x2560xui8>") != std::string::npos);
                CHECK(mlir.find("tensor<16160x5120xbf16>") != std::string::npos);
            }

            PtMemoryLayout pinned_lay;
            if (compile_and_check_exec(mlir, (int)reps, 57, true, &pinned_lay) != 0) return 1;
            CHECK(pinned_lay.valid && strcmp(pinned_lay.serialized, lay_4d) == 0);

            /* Verify batched chunked prefill (S=32, batch=1) shares exact 57-arg signature & donated KV! */
            coax_t_TpuDs41Config pf_cfg = cfg;
            pf_cfg.batch = 1;
            coax_t_TpuEmitResult r_pf = tpu_ds41_emit_prefill_chunk_module(out_v, pf_cfg, 32, lay4_s);
            CHECK(r_pf.status == COAX_TpuEmitStatus_ok);
            std::string mlir_pf((const char *)buf.data(), (size_t)r_pf.written);
            CHECK(mlir_pf.find("%tok_ids: tensor<32xi32>") != std::string::npos);
            CHECK(mlir_pf.find("%engram_in: tensor<32x2x24x256xbf16>") != std::string::npos);
            CHECK(mlir_pf.find("%win_kv: tensor<40x1x128x512xbf16> {tf.aliasing_output = 4 : i32}") != std::string::npos);
            if (compile_and_check_exec(mlir_pf, (int)reps, 57, true, nullptr) != 0) return 1;

            /* Verify donate_kv == false drops alias_bytes to 0 cleanly. */
            coax_t_TpuDs41Config no_don = cfg;
            no_don.donate_kv = false;
            coax_t_TpuEmitResult r_nd = tpu_ds41_emit_decode_step_module(out_v, no_don, lay4_s);
            CHECK(r_nd.status == COAX_TpuEmitStatus_ok);
            std::string mlir_nd((const char *)buf.data(), (size_t)r_nd.written);
            if (compile_and_check_exec(mlir_nd, (int)reps, 57, false, nullptr) != 0) return 1;

            /* Verify bf16_dense + engram_ici_sum decode_step & prefill_chunk preserve 57-arg ABI & compile! */
            coax_t_TpuDs41Config fast_cfg = cfg;
            fast_cfg.batch = 1;
            fast_cfg.bf16_dense = true;
            fast_cfg.engram_ici_sum = true;
            coax_t_TpuEmitResult r_fb = tpu_ds41_emit_decode_step_module(out_v, fast_cfg, lay4_s);
            CHECK(r_fb.status == COAX_TpuEmitStatus_ok);
            std::string mlir_fb((const char *)buf.data(), (size_t)r_fb.written);
            CHECK(mlir_fb.find("%eng_wkv_f8: tensor<2x25600x6144xbf16>") != std::string::npos);
            CHECK(mlir_fb.find("%eng_wkv_sc: tensor<1xui8>") != std::string::npos);
            CHECK(mlir_fb.find("%sh_w2_sc: tensor<1xui8>") != std::string::npos);
            CHECK(mlir_fb.find("%eng_ici =") != std::string::npos);
            CHECK(mlir_fb.find("f8E4M3FN") == std::string::npos);
            if (compile_and_check_exec(mlir_fb, (int)reps, 57, true, nullptr) != 0) return 1;

            coax_t_TpuEmitResult r_fp = tpu_ds41_emit_prefill_chunk_module(out_v, fast_cfg, 32, lay4_s);
            CHECK(r_fp.status == COAX_TpuEmitStatus_ok);
            std::string mlir_fp((const char *)buf.data(), (size_t)r_fp.written);
            CHECK(mlir_fp.find("%eng_ici =") != std::string::npos);
            CHECK(mlir_fp.find("f8E4M3FN") == std::string::npos);
            if (compile_and_check_exec(mlir_fp, (int)reps, 57, true, nullptr) != 0) return 1;
        }

        /* 3d. 3-layer DSpark block_size = 5 verifier + bf16_dense + kv_seed + V=6 target_verify */
        {
            coax_t_TpuEmitResult r = tpu_ds41_emit_dspark_verify_module(out_v, cfg, lay4_s);
            CHECK(r.status == COAX_TpuEmitStatus_ok);
            std::string mlir((const char *)buf.data(), (size_t)r.written);
            CHECK(mlir.find("dense<128799>") != std::string::npos);
            CHECK(mlir.find("tensor<1x5376xf32>") != std::string::npos);
            CHECK(mlir.find("tensor<2x6xi32>") != std::string::npos);
            CHECK(mlir.find("tensor<2x5xf32>") != std::string::npos);
            if (cfg.ep_ways == 64) {
                CHECK(mlir.find("tensor<3x2x2304x2560xui8>") != std::string::npos);
            } else {
                CHECK(mlir.find("tensor<3x128x288x2560xui8>") != std::string::npos);
            }
            if (compile_and_check_exec(mlir, (int)reps, 48, true, nullptr) != 0) return 1;

            coax_t_TpuDs41Config d1 = cfg;
            d1.batch = 1;
            d1.bf16_dense = true;
            coax_t_TpuEmitResult rd = tpu_ds41_emit_dspark_verify_module(out_v, d1, lay4_s);
            CHECK(rd.status == COAX_TpuEmitStatus_ok);
            std::string mlir_d((const char *)buf.data(), (size_t)rd.written);
            CHECK(mlir_d.find("f8E4M3FN") == std::string::npos);
            if (compile_and_check_exec(mlir_d, (int)reps, 48, true, nullptr) != 0) return 1;

            coax_t_TpuEmitResult rs = tpu_ds41_emit_dspark_kv_seed_module(out_v, d1, 5);
            CHECK(rs.status == COAX_TpuEmitStatus_ok);
            std::string mlir_s((const char *)buf.data(), (size_t)rs.written);
            CHECK(mlir_s.find("tf.aliasing_output = 0 : i32") != std::string::npos);
            if (compile_and_check_exec(mlir_s, (int)reps, 10, true, nullptr) != 0) return 1;

            coax_t_TpuEmitResult rv = tpu_ds41_emit_target_verify_module(out_v, d1, 6, 1, lay4_s);
            CHECK(rv.status == COAX_TpuEmitStatus_ok);
            std::string mlir_v((const char *)buf.data(), (size_t)rv.written);
            CHECK(mlir_v.find("%slot_pos_k: tensor<3xi32>") != std::string::npos);
            CHECK(mlir_v.find("tf.aliasing_output = 4 : i32") != std::string::npos);
            if (compile_and_check_exec(mlir_v, (int)reps, 57, true, nullptr) != 0) return 1;

            coax_t_TpuEmitResult rfu = tpu_ds41_emit_dspark_followup_module(out_v, d1, 6, lay4_s);
            CHECK(rfu.status == COAX_TpuEmitStatus_ok);
            std::string mlir_fu((const char *)buf.data(), (size_t)rfu.written);
            CHECK(mlir_fu.find("module @psionic_ds41_dspark_followup") != std::string::npos);
            CHECK(mlir_fu.find("tf.aliasing_output = 2 : i32") != std::string::npos);
            if (compile_and_check_exec(mlir_fu, (int)reps, 49, true, nullptr) != 0) return 1;

            coax_t_TpuEmitResult rvfu = tpu_ds41_emit_verify_and_followup_module(out_v, d1, 8, 8, lay4_s);
            CHECK(rvfu.status == COAX_TpuEmitStatus_ok);
            std::string mlir_vfu((const char *)buf.data(), (size_t)rvfu.written);
            CHECK(mlir_vfu.find("module @psionic_ds41_verify_and_followup") != std::string::npos);
            CHECK(mlir_vfu.find("tensor<20xi32>") != std::string::npos);
            CHECK(mlir_vfu.find("@ds41_lm_head_verify") != std::string::npos);
            CHECK(mlir_vfu.find("%emit_toks") != std::string::npos);
            CHECK(mlir_vfu.find("tf.aliasing_output = 6 : i32") != std::string::npos);
            if (compile_and_check_exec(mlir_vfu, (int)reps, 99, true, nullptr) != 0) return 1;

            coax_t_TpuDs41Config sdec = d1;
            sdec.fp8_moe = true;
            coax_t_TpuEmitResult rsd = tpu_ds41_emit_slotted_decode_pinned(out_v, sdec, 8, lay4_s, lay4_s, lay4_s, lay4_s, lay4_s, lay4_s);
            CHECK(rsd.status == COAX_TpuEmitStatus_ok);
            std::string mlir_sd((const char *)buf.data(), (size_t)rsd.written);
            if (compile_and_check_exec(mlir_sd, (int)reps, 57, true, nullptr) != 0) return 1;

            coax_t_TpuEmitResult rvfu_fm = tpu_ds41_emit_verify_and_followup_module(out_v, sdec, 8, 8, lay4_s);
            CHECK(rvfu_fm.status == COAX_TpuEmitStatus_ok);
            std::string mlir_vfu_fm((const char *)buf.data(), (size_t)rvfu_fm.written);
            if (compile_and_check_exec(mlir_vfu_fm, (int)reps, 99, true, nullptr) != 0) return 1;

            coax_t_TpuEmitResult rsd128 = tpu_ds41_emit_dspark_kv_seed_module(out_v, sdec, 128);
            CHECK(rsd128.status == COAX_TpuEmitStatus_ok);
            std::string mlir_sd128((const char *)buf.data(), (size_t)rsd128.written);
            if (compile_and_check_exec(mlir_sd128, (int)reps, 10, true, nullptr) != 0) return 1;
        }
    }

    /* 4. IR3 DPA x Wide EP (DEP) decode_step module + #authority tpu_ds_admit_dep */
    {
        coax_t_TpuDsAdmitRequest areq;
        coax_default_t_TpuDsAdmitRequest(&areq);
        areq.topology = tpu_ds_topology_v6e_16();
        areq.ep_ways = 16;
        areq.engram_mode = COAX_TpuDsEngramMode_host_mmap_engram;
        areq.shape = tpu_ds_v41_shape();
        areq.host_ram_reserve_bytes = 17179869184LL;
        areq.routed_weight_bytes = 288777830400LL;
        areq.non_routed_weight_bytes = 10817285568LL;
        areq.engram_weight_bytes = 202758032400LL;
        areq.dspark_bytes = 7932874632LL;
        areq.dspark_sharded = true;
        areq.xla_scratch_bytes = 2147483648LL;
        coax_t_TpuDsDepPlan dep = tpu_ds_admit_dep(areq, 16, 128, 4096, 128);
        CHECK(dep.admit.status == COAX_TpuDsAdmitStatus_ok && dep.intra_host_attn);
        CHECK(dep.batch_size == 16 && dep.dpa_ways == 2 && dep.local_batch == 8);

        coax_t_TpuDs41Config dcfg;
        coax_default_t_TpuDs41Config(&dcfg);
        dcfg.n_layers = 40;
        dcfg.batch = 16;
        dcfg.tp_ways = 8;
        dcfg.dpa_ways = 2;
        dcfg.ep_ways = 16;
        dcfg.max_comp_seq = 4096;
        dcfg.max_seq = 4096;
        dcfg.donate_kv = true;
        dcfg.bf16_dense = true;
        dcfg.engram_ici_sum = true;
        CHECK(tpu_ds41_config_valid(dcfg) && tpu_ds41_local_batch(dcfg) == 8);
        coax_t_TpuEmitResult dr = tpu_ds41_emit_dep_decode_step_module(out_v, dcfg, lay4_s);
        CHECK(dr.status == COAX_TpuEmitStatus_ok);
        std::string dmlir((const char *)buf.data(), (size_t)dr.written);
        CHECK(dmlir.find("module @psionic_ds41_dep_decode_step") != std::string::npos);
        CHECK(dmlir.find("%pos_vec: tensor<16xi32>") != std::string::npos);
        CHECK(dmlir.find("%win_kv: tensor<40x8x128x512xbf16> {tf.aliasing_output = 4 : i32}") != std::string::npos);
        if (compile_and_check_exec(dmlir, 16, 57, true, nullptr) != 0) return 1;
    }
    return 0;
}

static int test_donated_kv_and_ici_execution_on_pjrt(void) {
    const size_t ndev = (size_t)pt_addressable_device_count();
    CHECK(ndev == 8);

    std::vector<uint8_t> buf(65536);
    coax_v_u8 out_v = { buf.data(), (int64_t)buf.size() };

    /* 1. 8-device ICI collective execution (all_reduce + all_gather + replica_id) */
    {
        coax_t_TpuEmitResult r = tpu_ds41_emit_ici_gate_module(out_v, (int64_t)ndev, 2, 4);
        CHECK(r.status == COAX_TpuEmitStatus_ok);
        PtExecutable ex = nullptr;
        double sec = 0.0;
        CHECK(pt_compile_mlir_pmap((const char *)buf.data(), (size_t)r.written, (int)ndev, &ex, &sec) == PT_OK);

        const int64_t dims_x[2] = { 2, 4 * (int64_t)ndev };
        const int64_t dims_y[2] = { 2, 4 };
        PtReplicatedBuffer bx, by, oar, oag, orid;
        memset(&bx, 0, sizeof(bx));
        memset(&by, 0, sizeof(by));
        memset(&oar, 0, sizeof(oar));
        memset(&oag, 0, sizeof(oag));
        memset(&orid, 0, sizeof(orid));

        float shard_x[8][64];
        float shard_y[8][8];
        const void *px[8];
        const void *py[8];
        for (size_t d = 0; d < ndev; d++) {
            for (int k = 0; k < 64; k++) shard_x[d][k] = (float)(d + 1); /* sum across 8 devs = 36.0 */
            for (int k = 0; k < 8; k++)  shard_y[d][k] = (float)(100 * d + k);
            px[d] = shard_x[d];
            py[d] = shard_y[d];
        }

        CHECK(pt_upload_sharded(ndev, px, PJRT_Buffer_Type_F32, dims_x, 2, &bx) == PT_OK);
        CHECK(pt_upload_sharded(ndev, py, PJRT_Buffer_Type_F32, dims_y, 2, &by) == PT_OK);
        CHECK(pt_replicated_alloc(ndev, &oar) == PT_OK);
        CHECK(pt_replicated_alloc(ndev, &oag) == PT_OK);
        CHECK(pt_replicated_alloc(ndev, &orid) == PT_OK);

        PtReplicatedBuffer *args[2] = { &bx, &by };
        PtReplicatedBuffer *outs[3] = { &oar, &oag, &orid };
        int64_t non_don[2] = { 0, 1 };
        CHECK(pt_execute_replicated(ex, ndev, 2, args, 3, outs, nullptr, 0, non_don, 2, 1, &sec) == PT_OK);

        for (size_t d = 0; d < ndev; d++) {
            float got_ar[64] = {0};
            float got_ag[64] = {0};
            int32_t got_rid = 999;
            CHECK(pt_download_buffer(oar.dev[d], got_ar, sizeof(got_ar)) == PT_OK);
            CHECK(pt_download_buffer(oag.dev[d], got_ag, sizeof(got_ag)) == PT_OK);
            CHECK(pt_download_buffer(orid.dev[d], &got_rid, sizeof(got_rid)) == PT_OK);
            CHECK(fabsf(got_ar[0] - 36.0f) < 1e-5f);
            CHECK(fabsf(got_ag[4 * d] - (float)(100 * d)) < 1e-5f);
            CHECK(got_rid == (int32_t)d);
        }

        CHECK(pt_replicated_destroy(&orid) == PT_OK);
        CHECK(pt_replicated_destroy(&oag) == PT_OK);
        CHECK(pt_replicated_destroy(&oar) == PT_OK);
        CHECK(pt_replicated_destroy(&by) == PT_OK);
        CHECK(pt_replicated_destroy(&bx) == PT_OK);
        CHECK(pt_executable_destroy(ex) == PT_OK);
    }

    /* 2. Multi-step donated KV execution (sync + async) with flat HBM bytes_in_use */
    {
        coax_t_TpuEmitResult r = tpu_ds41_emit_kv_donation_gate_module(out_v, (int64_t)ndev, 64, 128, true);
        CHECK(r.status == COAX_TpuEmitStatus_ok);
        PtExecutable ex = nullptr;
        double sec = 0.0;
        CHECK(pt_compile_mlir_pmap((const char *)buf.data(), (size_t)r.written, (int)ndev, &ex, &sec) == PT_OK);

        const int64_t dims[2] = { 64, 128 };
        std::vector<float> init_kv(64 * 128, 1.0f);
        std::vector<float> delta_kv(64 * 128, 0.5f);
        PtReplicatedBuffer kv_buf, delta_buf, kv_out_slot;
        memset(&kv_buf, 0, sizeof(kv_buf));
        memset(&delta_buf, 0, sizeof(delta_buf));
        memset(&kv_out_slot, 0, sizeof(kv_out_slot));

        CHECK(pt_upload_replicated(ndev, init_kv.data(), PJRT_Buffer_Type_F32, dims, 2, &kv_buf) == PT_OK);
        CHECK(pt_upload_replicated(ndev, delta_kv.data(), PJRT_Buffer_Type_F32, dims, 2, &delta_buf) == PT_OK);
        CHECK(pt_replicated_alloc(ndev, &kv_out_slot) == PT_OK);

        int64_t steady_bytes = 0, limit_bytes = 0;
        CHECK(pt_device_memory_stats(0, &steady_bytes, &limit_bytes) == PT_OK);
        CHECK(steady_bytes > 0);

        PtDonationPair don = { 0, 0 };
        int64_t non_don[1] = { 1 };
        PtReplicatedBuffer *args[2] = { &kv_buf, &delta_buf };
        PtReplicatedBuffer *outs[1] = { &kv_out_slot };

        /* 4 synchronous steps + 4 non-blocking pipelined steps */
        for (int step = 0; step < 4; step++) {
            CHECK(pt_execute_replicated(ex, ndev, 2, args, 1, outs, &don, 1, non_don, 1, step + 1, &sec) == PT_OK);
            int64_t cur_bytes = 0;
            CHECK(pt_device_memory_stats(0, &cur_bytes, &limit_bytes) == PT_OK);
            CHECK(cur_bytes == steady_bytes); /* zero HBM growth from KV donation! */
        }

        PtEvent evs[8] = {nullptr};
        for (int step = 0; step < 4; step++) {
            CHECK(pt_execute_replicated_async(ex, ndev, 2, args, 1, outs, &don, 1, non_don, 1,
                                              step + 10, (step == 3) ? evs : nullptr) == PT_OK);
        }
        for (size_t d = 0; d < ndev; d++) {
            CHECK(pt_event_await(evs[d]) == PT_OK);
            CHECK(pt_event_destroy(evs[d]) == PT_OK);
        }

        std::vector<float> got(64 * 128, 0.0f);
        for (size_t d = 0; d < ndev; d++) {
            bool del = true;
            CHECK(pt_buffer_is_deleted(kv_buf.dev[d], &del) == PT_OK && !del);
            CHECK(pt_download_buffer(kv_buf.dev[d], got.data(), got.size() * sizeof(float)) == PT_OK);
            CHECK(fabsf(got[0] - 5.0f) < 1e-5f); /* 1.0 + 8 * 0.5 == 5.0 */
            CHECK(fabsf(got[got.size() - 1] - 5.0f) < 1e-5f);
        }

        CHECK(pt_replicated_destroy(&kv_out_slot) == PT_OK);
        CHECK(pt_replicated_destroy(&delta_buf) == PT_OK);
        CHECK(pt_replicated_destroy(&kv_buf) == PT_OK);
        CHECK(pt_executable_destroy(ex) == PT_OK);
    }

    return 0;
}

static int test_pylon_beacon_and_spend_guard(void) {
    TpuPylonTelemetryCfg bcfg;
    bcfg.chip_tag = (uint8_t)COAX_TpuChip_v7x;
    bcfg.devices = 64;
    bcfg.hosts = 8;
    bcfg.tp_ways = 8;
    bcfg.ep_ways = 64;
    bcfg.max_seq = 8192;
    bcfg.dspark = true;
    bcfg.provider = "f9308a019258c31049344f85f89d5229b531c845836f99b08601f113bce036f9";
    bcfg.pylon = "deepseek-v41-ep64";
    bcfg.label = "DeepSeek-V4.1-Flash-1017 EP64";
    bcfg.model_digest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    bcfg.generation = 1;
    bcfg.since_unix = 1791380000;
    bcfg.ttl_secs = 300;
    bcfg.total_slots = 4;
    bcfg.busy_slots = 1;
    bcfg.chip_hourly_cents = 600; /* 32 chips * 600 = 19,200 cents/hr */
    bcfg.budget_cents = 19200;

    std::string content, digest, http_json;
    coax_t_TpuBeaconResult res;
    CHECK(tpu_pylon_build_beacon(bcfg, 1791381800, content, digest, http_json, res)); /* 0.5 hr => 50% ok */
    CHECK(res.code == COAX_TpuBeaconCode_ok);
    CHECK(res.chips == 32 && res.spend.state == COAX_TpuSpendState_ok);
    CHECK(tpu_pylon_allows_inference(res.spend));
    CHECK(http_json.find("\"kind\":30200") != std::string::npos);

    /* 85%+ => drain (still allows in-flight inference, beacon status becomes draining) */
    CHECK(tpu_pylon_build_beacon(bcfg, 1791383200, content, digest, http_json, res));
    CHECK(res.spend.state == COAX_TpuSpendState_drain && res.status == COAX_PbStatus_draining);
    CHECK(tpu_pylon_allows_inference(res.spend));

    /* 100% => stop (HTTP 503 hard-stop!) */
    CHECK(tpu_pylon_build_beacon(bcfg, 1791383600, content, digest, http_json, res));
    CHECK(res.spend.state == COAX_TpuSpendState_stop && res.status == COAX_PbStatus_offline);
    CHECK(!tpu_pylon_allows_inference(res.spend));
    return 0;
}

struct GraphStTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

static GraphStTensor make_gst(const std::string &name, const std::string &dt,
                              const std::vector<int64_t> &sh, size_t eb, uint8_t seed) {
    GraphStTensor t;
    t.name = name;
    t.dtype = dt;
    t.shape = sh;
    size_t cnt = 1;
    for (size_t i = 0; i < sh.size(); i++) cnt *= (size_t)sh[i];
    t.bytes.resize(cnt * eb);
    if (dt == "F8_E8M0" || (dt == "U8" && name.find(".scale") != std::string::npos)) {
        for (size_t i = 0; i < t.bytes.size(); i++) t.bytes[i] = (uint8_t)(124u + ((i + seed) % 5u));
    } else if (dt == "BF16") {
        for (size_t i = 0; i < cnt; i++) {
            float v = (float)(((int)((i * 13u + seed) % 33u) - 16)) / 64.0f;
            if (name.find("norm") != std::string::npos) v = 1.0f + v * 0.25f;
            uint32_t bits = 0;
            memcpy(&bits, &v, 4);
            uint16_t bf = (uint16_t)(bits >> 16);
            memcpy(&t.bytes[i * 2], &bf, 2);
        }
    } else if (dt == "F32") {
        for (size_t i = 0; i < cnt; i++) {
            float v = (float)(((int)((i * 7u + seed) % 21u) - 10)) / 128.0f;
            memcpy(&t.bytes[i * 4], &v, 4);
        }
    } else {
        for (size_t i = 0; i < t.bytes.size(); i++) {
            t.bytes[i] = (uint8_t)(8u + ((i * 19u + seed) % 48u));
        }
    }
    return t;
}

static bool write_gst_shard(const std::string &path, const std::vector<GraphStTensor> &ts) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); i++) {
        if (i) hdr.push_back(',');
        hdr += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
        for (size_t d = 0; d < ts[i].shape.size(); d++) {
            if (d) hdr.push_back(',');
            hdr += std::to_string((long long)ts[i].shape[d]);
        }
        uint64_t nxt = off + (uint64_t)ts[i].bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string((unsigned long long)off) + "," +
               std::to_string((unsigned long long)nxt) + "]}";
        off = nxt;
    }
    hdr.push_back('}');
    FILE *fp = fopen(path.c_str(), "wb");
    if (!fp) return false;
    uint64_t hlen = (uint64_t)hdr.size();
    bool ok = (fwrite(&hlen, 8, 1, fp) == 1) && (fwrite(hdr.data(), 1, hdr.size(), fp) == hdr.size());
    for (size_t i = 0; ok && i < ts.size(); i++) {
        ok = ts[i].bytes.empty() || (fwrite(ts[i].bytes.data(), 1, ts[i].bytes.size(), fp) == ts[i].bytes.size());
    }
    fclose(fp);
    return ok;
}

static float bf16_to_f32_ref(uint16_t bf) {
    uint32_t u = ((uint32_t)bf) << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_bf16_ref(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_round_f32(float f) { return bf16_to_f32_ref(f32_to_bf16_ref(f)); }

static void rms_norm_ref(const float *x, const float *w, int64_t d, float *out) {
    float sq = 0.0f;
    for (int64_t i = 0; i < d; i++) sq += x[i] * x[i];
    float rs = 1.0f / sqrtf(sq / (float)d + 1.0e-20f);
    for (int64_t i = 0; i < d; i++) out[i] = x[i] * rs * w[i];
}

static void tail_rope_ref(float *v, int64_t heads, int64_t dim, int64_t rd, const float *cs, bool inv) {
    int64_t nope = dim - rd, hd = rd / 2;
    for (int64_t h = 0; h < heads; h++) {
        float *p = v + h * dim + nope;
        for (int64_t j = 0; j < hd; j++) {
            float x0 = p[2 * j], x1 = p[2 * j + 1];
            float c = cs[j], s = inv ? -cs[hd + j] : cs[hd + j];
            p[2 * j]     = x0 * c - x1 * s;
            p[2 * j + 1] = x1 * c + x0 * s;
        }
    }
}

static void deq_f8_blk32(const uint8_t *wf8, const uint8_t *wsc, int64_t rows, int64_t cols, std::vector<float> &out) {
    out.resize((size_t)(rows * cols));
    int64_t cblk = cols / 32;
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t c = 0; c < cols; c++) {
            uint16_t bf = 0;
            (void)pt_deepseek_f8e4m3_ue8m0_to_bf16(wf8[r * cols + c], wsc[(r / 32) * cblk + (c / 32)], &bf);
            out[(size_t)(r * cols + c)] = bf16_to_f32_ref(bf);
        }
    }
}

static void deq_fp4_blk32(const uint8_t *wp, const uint8_t *ws, int64_t rows, int64_t cols, std::vector<float> &out) {
    out.resize((size_t)(rows * cols));
    int64_t cblk = cols / 32, hp = cols / 2;
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t c = 0; c < cols; c++) {
            uint8_t b = wp[r * hp + (c / 2)];
            uint8_t nib = (c & 1) ? (b >> 4) : (b & 0xFu);
            float f = 0.0f;
            (void)pt_deepseek_fp4e2m1_ue8m0_to_f32(nib, ws[r * cblk + (c / 32)], &f);
            out[(size_t)(r * cols + c)] = bf16_round_f32(f);
        }
    }
}

static void matvec_bf16_ref(const float *x, const float *w_bf, int64_t rows, int64_t cols, float *y) {
    for (int64_t r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int64_t c = 0; c < cols; c++) acc += bf16_round_f32(x[c]) * w_bf[r * cols + c];
        y[r] = acc;
    }
}

/* Verify 8-replica hybrid TP=2 x EP=8 sharded weights (downloaded from PJRT) produce identical
   logits, greedy token IDs, and KV/Idx caches across step-by-step decode_step (pos=0..3) AND
   chunked prefill_chunk (S=4 at pos=0) vs. unsharded global reference math! */
static int verify_cpu_ref_vs_sharded_decode_and_prefill(
    const PtDeepseekLoaderConfig &cfg,
    const std::vector<GraphStTensor> &sh_bb,
    const std::vector<GraphStTensor> &sh_ep,
    const uint16_t *eng_4_24_256,
    const PtDeepseekTpuWeights *wt)
{
    auto find_t = [&](const std::string &nm) -> const GraphStTensor * {
        for (size_t i = 0; i < sh_bb.size(); i++) if (sh_bb[i].name == nm) return &sh_bb[i];
        for (size_t i = 0; i < sh_ep.size(); i++) if (sh_ep[i].name == nm) return &sh_ep[i];
        return nullptr;
    };
    auto get_f32 = [&](const std::string &nm) -> std::vector<float> {
        const GraphStTensor *t = find_t(nm);
        std::vector<float> v(t->bytes.size() / (t->dtype == "BF16" ? 2 : 4));
        if (t->dtype == "BF16") {
            for (size_t i = 0; i < v.size(); i++) {
                uint16_t b = 0; memcpy(&b, &t->bytes[i * 2], 2); v[i] = bf16_to_f32_ref(b);
            }
        } else {
            memcpy(v.data(), t->bytes.data(), t->bytes.size());
        }
        return v;
    };
    auto get_f8 = [&](const std::string &nm, int64_t r, int64_t c) -> std::vector<float> {
        std::vector<float> v;
        deq_f8_blk32(find_t(nm + ".weight")->bytes.data(), find_t(nm + ".scale")->bytes.data(), r, c, v);
        return v;
    };

    /* 1. Reconstruct global weights from the 8 uploaded PJRT device buffers (TP=2, EP=8) and verify
          exact bit-for-bit agreement with raw safetensors dequantization on every sharded slot! */
    const int64_t V = cfg.vocab, H = cfg.hidden, L = cfg.n_layers, D = cfg.head_dim, RD = cfg.qk_rope_dim;
    const int64_t QL = cfg.q_lora, OL = cfg.o_lora, G = cfg.o_groups, QH = cfg.q_heads;
    const int64_t E = cfg.experts, K = cfg.top_k, MI = cfg.moe_inter, IH = cfg.index_heads, ID = cfg.index_dim;
    const int64_t VL = V / 8, QH_L = QH / 2, G_L = G / 2, O_L = G_L * OL, IH_L = IH / 2, MI_SH = MI / 2, E_L = E / 8;

    std::vector<float> rope_win((size_t)(wt->max_seq * RD)), rope_yarn((size_t)(wt->max_seq * RD));
    CHECK(pt_download_buffer(wt->slots[PT_DS41_ARG_ROPE_WIN_CS].dev[0], rope_win.data(), rope_win.size() * 4) == PT_OK);
    CHECK(pt_download_buffer(wt->slots[PT_DS41_ARG_ROPE_YARN_CS].dev[0], rope_yarn.data(), rope_yarn.size() * 4) == PT_OK);

    std::vector<float> ref_emb = get_f32("embed.weight"), ref_head = get_f32("head.weight"), ref_fnorm = get_f32("norm.weight");
    for (int rep = 0; rep < 8; rep++) {
        std::vector<float> e_sh((size_t)(VL * H));
        std::vector<uint16_t> h_sh((size_t)(VL * H));
        CHECK(pt_download_buffer(wt->slots[PT_DS41_ARG_TOK_EMB].dev[rep], e_sh.data(), e_sh.size() * 4) == PT_OK);
        CHECK(pt_download_buffer(wt->slots[PT_DS41_ARG_LM_HEAD].dev[rep], h_sh.data(), h_sh.size() * 2) == PT_OK);
        for (int64_t i = 0; i < VL * H; i++) {
            CHECK(e_sh[(size_t)i] == ref_emb[(size_t)(rep * VL * H + i)]);
            CHECK(bf16_to_f32_ref(h_sh[(size_t)i]) == ref_head[(size_t)(rep * VL * H + i)]);
        }
    }

    /* 2. Execute reference global forward (mode=0) vs 8-replica hybrid TP=2/EP=8 step-by-step decode
          (mode=1) vs 8-replica hybrid TP=2/EP=8 S=4 prefill_chunk -> 2x decode_step handoff (mode=2) over 6 tokens! */
    const int32_t toks[6] = { 5, 37, 91, 114, 17, 203 };
    std::vector<float> logits_out[3][6];
    std::vector<uint16_t> win_cache_out[3], comp_cache_out[3], idxk_cache_out[3];

    /* Download per-device buffers once for the 8-replica simulator */
    auto dl_u8 = [&](int slot, int dev, size_t n) {
        std::vector<uint8_t> b(n);
        (void)pt_download_buffer(wt->slots[slot].dev[dev], b.data(), n);
        return b;
    };
    auto dl_u16 = [&](int slot, int dev, size_t n) {
        std::vector<uint16_t> b(n);
        (void)pt_download_buffer(wt->slots[slot].dev[dev], b.data(), n * 2);
        return b;
    };
    auto dl_f32 = [&](int slot, int dev, size_t n) {
        std::vector<float> b(n);
        (void)pt_download_buffer(wt->slots[slot].dev[dev], b.data(), n * 4);
        return b;
    };

    for (int mode = 0; mode < 3; mode++) {
        const int64_t W = wt->sliding_window, C = wt->max_comp_seq;
        std::vector<uint16_t> win_kv((size_t)(L * W * D), 0);
        std::vector<uint16_t> comp_kv((size_t)(C * D), 0);
        std::vector<uint16_t> idx_k((size_t)(C * ID), 0);
        std::vector<float> carry_kv((size_t)D, 0.0f), carry_sc((size_t)D, 0.0f);

        int n_calls = (mode == 2) ? 3 : 6;
        for (int call = 0; call < n_calls; call++) {
            int S = (mode == 2 && call == 0) ? 4 : 1;
            int pos0 = (mode == 2) ? (call == 0 ? 0 : 3 + call) : call;
            std::vector<float> hs((size_t)(S * 4 * H), 0.0f), pm((size_t)(S * 4), 0.0f);
            for (int s = 0; s < S; s++) {
                int32_t tid = toks[pos0 + s];
                if (mode == 0) {
                    for (int c = 0; c < 4; c++)
                        memcpy(&hs[(size_t)((s * 4 + c) * H)], &ref_emb[(size_t)(tid * H)], (size_t)H * 4);
                } else {
                    std::vector<float> emb_ar((size_t)H, 0.0f);
                    for (int rep = 0; rep < 8; rep++) {
                        std::vector<float> esh = dl_f32(PT_DS41_ARG_TOK_EMB, rep, (size_t)(VL * H));
                        if (tid >= rep * VL && tid < (rep + 1) * VL) {
                            for (int64_t j = 0; j < H; j++) emb_ar[(size_t)j] += esh[(size_t)((tid - rep * VL) * H + j)];
                        }
                    }
                    for (int c = 0; c < 4; c++)
                        memcpy(&hs[(size_t)((s * 4 + c) * H)], emb_ar.data(), (size_t)H * 4);
                }
                pm[(size_t)(s * 4 + 0)] = 1.0f;
            }

            for (int64_t l = 0; l < L; l++) {
                std::string lp = "layers." + std::to_string((long long)l) + ".";
                /* 2a. Layer 1 Engram injection */
                if (l == 1) {
                    std::vector<float> ew;
                    if (mode == 0) {
                        ew = get_f8("layers.1.engram.wkv", 5 * H, 24 * 256);
                    } else {
                        std::vector<uint8_t> wf = dl_u8(PT_DS41_ARG_ENG_WKV_F8, 0, (size_t)(2 * 5 * H * 24 * 256));
                        std::vector<uint8_t> ws = dl_u8(PT_DS41_ARG_ENG_WKV_SC, 0, (size_t)(2 * ((5 * H + 31) / 32) * (24 * 256 / 32)));
                        deq_f8_blk32(wf.data(), ws.data(), 5 * H, 24 * 256, ew);
                    }
                    std::vector<float> qkw = dl_f32(PT_DS41_ARG_ENG_QKW, 0, (size_t)(2 * 4 * H));
                    for (int s = 0; s < S; s++) {
                        std::vector<float> e_in(24 * 256), kv_proj((size_t)(5 * H));
                        for (int i = 0; i < 24 * 256; i++) e_in[(size_t)i] = bf16_to_f32_ref(eng_4_24_256[(pos0 + s) * 24 * 256 + i]);
                        matvec_bf16_ref(e_in.data(), ew.data(), 5 * H, 24 * 256, kv_proj.data());
                        for (int c = 0; c < 4; c++) {
                            float hsq = 0.0f, ksq = 0.0f, dot = 0.0f;
                            for (int64_t j = 0; j < H; j++) {
                                float hv = hs[(size_t)((s * 4 + c) * H + j)];
                                float kv = kv_proj[(size_t)(c * H + j)];
                                float wv = (mode == 0) ? (get_f32("layers.1.engram.q_weight")[(size_t)(c * H + j)] *
                                                          get_f32("layers.1.engram.k_weight")[(size_t)(c * H + j)])
                                                       : qkw[(size_t)(c * H + j)];
                                hsq += hv * hv; ksq += kv * kv; dot += hv * wv * kv;
                            }
                            float rstd = (1.0f / sqrtf(hsq / (float)H + 1.0e-20f)) * (1.0f / sqrtf(ksq / (float)H + 1.0e-20f));
                            float d = dot * rstd / sqrtf((float)H);
                            float a = fabsf(d) < 1.0e-6f ? 1.0e-6f : fabsf(d);
                            float z = (d < 0.0f) ? -sqrtf(a) : sqrtf(a);
                            float gate = 1.0f / (1.0f + expf(-z));
                            for (int64_t j = 0; j < H; j++)
                                hs[(size_t)((s * 4 + c) * H + j)] += gate * kv_proj[(size_t)(4 * H + j)];
                        }
                    }
                }

                /* Helper for 4-stream Sinkhorn-Knopp HC prepare + finish */
                auto hc_prep = [&](const std::vector<float> &x_in, const std::vector<float> &prev_p,
                                   const float *fn, const float *sc, const float *bs,
                                   std::vector<float> &sub_in, std::vector<float> &next_p,
                                   std::vector<float> &post_o, std::vector<float> &comb_o) {
                    sub_in.assign((size_t)(S * H), 0.0f);
                    next_p.resize((size_t)(S * 4)); post_o.resize((size_t)(S * 4)); comb_o.resize((size_t)(S * 16));
                    for (int s = 0; s < S; s++) {
                        const float *xs = &x_in[(size_t)(s * 4 * H)];
                        float sq = 0.0f;
                        for (int64_t j = 0; j < 4 * H; j++) sq += xs[j] * xs[j];
                        float rs = 1.0f / sqrtf(sq / (float)(4 * H) + 1.0e-20f);
                        float aff[24];
                        for (int m = 0; m < 24; m++) {
                            float pr = 0.0f;
                            for (int64_t j = 0; j < 4 * H; j++) pr += xs[j] * fn[m * 4 * H + j];
                            int grp = (m < 4) ? 0 : (m < 8 ? 1 : 2);
                            aff[m] = (pr * rs) * sc[grp] + bs[m];
                        }
                        for (int i = 0; i < 4; i++) {
                            next_p[(size_t)(s * 4 + i)] = 1.0f / (1.0f + expf(-aff[i])) + 1.0e-6f;
                            post_o[(size_t)(s * 4 + i)] = 2.0f / (1.0f + expf(-aff[4 + i]));
                        }
                        float *cb = &comb_o[(size_t)(s * 16)];
                        for (int r = 0; r < 4; r++) {
                            float mx = aff[8 + r * 4];
                            for (int c = 1; c < 4; c++) if (aff[8 + r * 4 + c] > mx) mx = aff[8 + r * 4 + c];
                            float sm = 0.0f;
                            for (int c = 0; c < 4; c++) { cb[r * 4 + c] = expf(aff[8 + r * 4 + c] - mx); sm += cb[r * 4 + c]; }
                            for (int c = 0; c < 4; c++) cb[r * 4 + c] = cb[r * 4 + c] / sm + 1.0e-6f;
                        }
                        auto col_norm = [&]() {
                            for (int c = 0; c < 4; c++) {
                                float sm = cb[c] + cb[4 + c] + cb[8 + c] + cb[12 + c] + 1.0e-6f;
                                for (int r = 0; r < 4; r++) cb[r * 4 + c] /= sm;
                            }
                        };
                        auto row_norm = [&]() {
                            for (int r = 0; r < 4; r++) {
                                float sm = cb[r * 4] + cb[r * 4 + 1] + cb[r * 4 + 2] + cb[r * 4 + 3] + 1.0e-6f;
                                for (int c = 0; c < 4; c++) cb[r * 4 + c] /= sm;
                            }
                        };
                        col_norm();
                        for (int it = 1; it < 20; it++) { row_norm(); col_norm(); }
                        for (int c = 0; c < 4; c++)
                            for (int64_t j = 0; j < H; j++)
                                sub_in[(size_t)(s * H + j)] += prev_p[(size_t)(s * 4 + c)] * xs[c * H + j];
                    }
                };
                auto hc_fin = [&](const std::vector<float> &res, const std::vector<float> &y,
                                  const std::vector<float> &post_o, const std::vector<float> &comb_o,
                                  std::vector<float> &out_h) {
                    out_h.assign((size_t)(S * 4 * H), 0.0f);
                    for (int s = 0; s < S; s++) {
                        for (int t = 0; t < 4; t++) {
                            for (int64_t j = 0; j < H; j++) {
                                float acc = post_o[(size_t)(s * 4 + t)] * y[(size_t)(s * H + j)];
                                for (int src = 0; src < 4; src++)
                                    acc += comb_o[(size_t)(s * 16 + src * 4 + t)] * res[(size_t)((s * 4 + src) * H + j)];
                                out_h[(size_t)((s * 4 + t) * H + j)] = acc;
                            }
                        }
                    }
                };

                /* 2b. Attention Sub-Block */
                std::vector<float> sub_a, attn_pre, attn_post, attn_comb, attn_y((size_t)(S * H), 0.0f);
                std::vector<float> hca_fn = get_f32(lp + "hc_attn_fn"), hca_sc = get_f32(lp + "hc_attn_scale"), hca_bs = get_f32(lp + "hc_attn_base");
                hc_prep(hs, pm, hca_fn.data(), hca_sc.data(), hca_bs.data(), sub_a, attn_pre, attn_post, attn_comb);

                std::vector<float> anorm = get_f32(lp + "attn_norm.weight"), qnorm = get_f32(lp + "attn.q_norm.weight"), kvnorm = get_f32(lp + "attn.kv_norm.weight");
                std::vector<float> wqa = get_f8(lp + "attn.wq_a", QL, H), wkv = get_f8(lp + "attn.wkv", D, H);
                std::vector<float> xn((size_t)(S * H)), qrn((size_t)(S * QL));
                for (int s = 0; s < S; s++) {
                    int p = pos0 + s;
                    const float *cs = (l < 2 ? rope_win : rope_yarn).data() + p * RD;
                    rms_norm_ref(&sub_a[(size_t)(s * H)], anorm.data(), H, &xn[(size_t)(s * H)]);
                    std::vector<float> qr_raw((size_t)QL), kv_raw((size_t)D), kv_n((size_t)D);
                    matvec_bf16_ref(&xn[(size_t)(s * H)], wqa.data(), QL, H, qr_raw.data());
                    rms_norm_ref(qr_raw.data(), qnorm.data(), QL, &qrn[(size_t)(s * QL)]);
                    matvec_bf16_ref(&xn[(size_t)(s * H)], wkv.data(), D, H, kv_raw.data());
                    rms_norm_ref(kv_raw.data(), kvnorm.data(), D, kv_n.data());
                    tail_rope_ref(kv_n.data(), 1, D, RD, cs, false);
                    for (int64_t j = 0; j < D; j++)
                        win_kv[(size_t)((l * W + (p % W)) * D + j)] = f32_to_bf16_ref(kv_n[(size_t)j]);
                }

                /* Layer 2 ratio-2 Compressor + Indexer K update */
                if (l == 2) {
                    std::vector<float> cwkv = get_f32(lp + "attn.compressor.wkv.weight");
                    std::vector<float> cwgt = get_f32(lp + "attn.compressor.wgate.weight");
                    std::vector<float> cnrm = get_f32(lp + "attn.compressor.norm.weight");
                    std::vector<float> iwk  = get_f32(lp + "attn.indexer.wk.weight");
                    std::vector<float> iknm = get_f32(lp + "attn.indexer.k_norm.weight");
                    for (int s = 0; s < S; s++) {
                        int p = pos0 + s;
                        std::vector<float> rlat((size_t)D), rsc((size_t)D);
                        matvec_bf16_ref(&xn[(size_t)(s * H)], cwkv.data(), D, H, rlat.data());
                        matvec_bf16_ref(&xn[(size_t)(s * H)], cwgt.data(), D, H, rsc.data());
                        if ((p & 1) == 0) {
                            carry_kv = rlat; carry_sc = rsc;
                        } else {
                            std::vector<float> pooled((size_t)D), lat((size_t)D), ik_r((size_t)ID), ik_n((size_t)ID);
                            for (int64_t j = 0; j < D; j++) {
                                float m = std::max(carry_sc[(size_t)j], rsc[(size_t)j]);
                                float w0 = expf(carry_sc[(size_t)j] - m), w1 = expf(rsc[(size_t)j] - m);
                                pooled[(size_t)j] = (carry_kv[(size_t)j] * w0 + rlat[(size_t)j] * w1) / (w0 + w1);
                            }
                            rms_norm_ref(pooled.data(), cnrm.data(), D, lat.data());
                            matvec_bf16_ref(lat.data(), iwk.data(), ID, D, ik_r.data());
                            rms_norm_ref(ik_r.data(), iknm.data(), ID, ik_n.data());
                            const float *cs_c = rope_yarn.data() + (p - 1) * RD;
                            tail_rope_ref(ik_n.data(), 1, ID, RD, cs_c, false);
                            tail_rope_ref(lat.data(), 1, D, RD, cs_c, false);
                            int cslot = p / 2;
                            for (int64_t j = 0; j < ID; j++) idx_k[(size_t)(cslot * ID + j)] = f32_to_bf16_ref(ik_n[(size_t)j]);
                            for (int64_t j = 0; j < D; j++)  comp_kv[(size_t)(cslot * D + j)] = f32_to_bf16_ref(lat[(size_t)j]);
                        }
                    }
                }

                /* Lightning Indexer + MQA Sink + Grouped Wo (global vs TP=2 sharded!) */
                int tp_cnt = (mode == 0) ? 1 : 2;
                int64_t qh_cur = (mode == 0) ? QH : QH_L, g_cur = (mode == 0) ? G : G_L, o_cur = g_cur * OL, ih_cur = (mode == 0) ? IH : IH_L;
                std::vector<float> iscores((size_t)(S * C), 0.0f);
                if (l == 2) {
                    for (int tp = 0; tp < tp_cnt; tp++) {
                        std::vector<float> iwqb, iwpr;
                        if (mode == 0) {
                            iwqb = get_f8(lp + "attn.indexer.wq_b", IH * ID, QL);
                            iwpr = get_f32(lp + "attn.indexer.weights_proj.weight");
                        } else {
                            std::vector<uint8_t> wf = dl_u8(PT_DS41_ARG_IDX_WQB_F8, tp, (size_t)(8 * IH_L * ID * QL));
                            std::vector<uint8_t> ws = dl_u8(PT_DS41_ARG_IDX_WQB_SC, tp, (size_t)(8 * ((IH_L * ID + 31) / 32) * (QL / 32)));
                            deq_f8_blk32(wf.data(), ws.data(), IH_L * ID, QL, iwqb);
                            std::vector<uint16_t> wp16 = dl_u16(PT_DS41_ARG_IDX_WPROJ_BF, tp, (size_t)(8 * IH_L * H));
                            iwpr.resize((size_t)(IH_L * H));
                            for (size_t i = 0; i < iwpr.size(); i++) iwpr[i] = bf16_to_f32_ref(wp16[i]);
                        }
                        for (int s = 0; s < S; s++) {
                            int p = pos0 + s;
                            std::vector<float> iq((size_t)(ih_cur * ID)), iw((size_t)ih_cur);
                            matvec_bf16_ref(&qrn[(size_t)(s * QL)], iwqb.data(), ih_cur * ID, QL, iq.data());
                            tail_rope_ref(iq.data(), ih_cur, ID, RD, rope_yarn.data() + p * RD, false);
                            for (size_t i = 0; i < iq.size(); i++) iq[i] = bf16_round_f32(iq[i]);
                            matvec_bf16_ref(&xn[(size_t)(s * H)], iwpr.data(), ih_cur, H, iw.data());
                            float wsc = 1.0f / sqrtf((float)(ID * IH));
                            for (int64_t c = 0; c < C; c++) {
                                for (int64_t h = 0; h < ih_cur; h++) {
                                    float dt = 0.0f;
                                    for (int64_t j = 0; j < ID; j++)
                                        dt += iq[(size_t)(h * ID + j)] * bf16_to_f32_ref(idx_k[(size_t)(c * ID + j)]);
                                    if (dt > 0.0f) iscores[(size_t)(s * C + c)] += dt * (iw[(size_t)h] * wsc);
                                }
                            }
                        }
                    }
                }

                for (int tp = 0; tp < tp_cnt; tp++) {
                    std::vector<float> wqb, woa, wob, asink;
                    if (mode == 0) {
                        wqb = get_f8(lp + "attn.wq_b", QH * D, QL);
                        woa = get_f8(lp + "attn.wo_a", G * OL, (QH / G) * D);
                        wob = get_f8(lp + "attn.wo_b", H, G * OL);
                        asink = get_f32(lp + "attn.attn_sink");
                    } else {
                        std::vector<uint8_t> qf = dl_u8(PT_DS41_ARG_WQ_B_F8, tp, (size_t)(L * QH_L * D * QL));
                        std::vector<uint8_t> qs = dl_u8(PT_DS41_ARG_WQ_B_SC, tp, (size_t)(L * ((QH_L * D + 31) / 32) * (QL / 32)));
                        deq_f8_blk32(&qf[(size_t)(l * QH_L * D * QL)], &qs[(size_t)(l * ((QH_L * D + 31) / 32) * (QL / 32))], QH_L * D, QL, wqb);
                        std::vector<uint16_t> oa16 = dl_u16(PT_DS41_ARG_WO_A_BF, tp, (size_t)(L * O_L * ((QH / G) * D)));
                        woa.resize((size_t)(O_L * ((QH / G) * D)));
                        for (size_t i = 0; i < woa.size(); i++) woa[i] = bf16_to_f32_ref(oa16[(size_t)(l * (int64_t)woa.size()) + i]);
                        std::vector<uint8_t> bf = dl_u8(PT_DS41_ARG_WO_B_F8, tp, (size_t)(L * H * O_L));
                        std::vector<uint8_t> bs = dl_u8(PT_DS41_ARG_WO_B_SC, tp, (size_t)(L * (H / 32) * (O_L / 32)));
                        deq_f8_blk32(&bf[(size_t)(l * H * O_L)], &bs[(size_t)(l * (H / 32) * (O_L / 32))], H, O_L, wob);
                        std::vector<float> sk_all = dl_f32(PT_DS41_ARG_ATTN_SINK, tp, (size_t)(L * QH_L));
                        asink.assign(&sk_all[(size_t)(l * QH_L)], &sk_all[(size_t)((l + 1) * QH_L)]);
                    }
                    for (int s = 0; s < S; s++) {
                        int p = pos0 + s;
                        const float *cs = (l < 2 ? rope_win : rope_yarn).data() + p * RD;
                        std::vector<float> q((size_t)(qh_cur * D));
                        matvec_bf16_ref(&qrn[(size_t)(s * QL)], wqb.data(), qh_cur * D, QL, q.data());
                        tail_rope_ref(q.data(), qh_cur, D, RD, cs, false);
                        for (size_t i = 0; i < q.size(); i++) q[i] = bf16_round_f32(q[i]);

                        /* Collect active window + compressed KV rows */
                        std::vector<std::vector<float> > kv_rows;
                        for (int w = 0; w <= std::min<int>(p, (int)W - 1); w++) {
                            std::vector<float> row((size_t)D);
                            for (int64_t j = 0; j < D; j++) row[(size_t)j] = bf16_to_f32_ref(win_kv[(size_t)((l * W + w) * D + j)]);
                            kv_rows.push_back(row);
                        }
                        if (l == 2) {
                            int clen = (p + 1) / 2;
                            std::vector<std::pair<float, int> > cand;
                            for (int c = 0; c < clen; c++) cand.push_back(std::make_pair(-iscores[(size_t)(s * C + c)], c));
                            std::sort(cand.begin(), cand.end());
                            int tk_sp = std::min<int>((int)cand.size(), 4);
                            for (int k = 0; k < tk_sp; k++) {
                                std::vector<float> row((size_t)D);
                                for (int64_t j = 0; j < D; j++) row[(size_t)j] = bf16_to_f32_ref(comp_kv[(size_t)(cand[(size_t)k].second * D + j)]);
                                kv_rows.push_back(row);
                            }
                        }

                        std::vector<float> o_ctx((size_t)(qh_cur * D), 0.0f);
                        float sm_scale = 1.0f / sqrtf((float)D);
                        for (int64_t h = 0; h < qh_cur; h++) {
                            std::vector<float> scs(kv_rows.size());
                            float mx = asink[(size_t)h];
                            for (size_t r = 0; r < kv_rows.size(); r++) {
                                float dt = 0.0f;
                                for (int64_t j = 0; j < D; j++) dt += q[(size_t)(h * D + j)] * kv_rows[r][(size_t)j];
                                scs[r] = dt * sm_scale;
                                if (scs[r] > mx) mx = scs[r];
                            }
                            float den = expf(asink[(size_t)h] - mx);
                            for (size_t r = 0; r < kv_rows.size(); r++) {
                                float wt_r = expf(scs[r] - mx);
                                den += wt_r;
                                for (int64_t j = 0; j < D; j++) o_ctx[(size_t)(h * D + j)] += wt_r * kv_rows[r][(size_t)j];
                            }
                            for (int64_t j = 0; j < D; j++) o_ctx[(size_t)(h * D + j)] /= den;
                        }
                        tail_rope_ref(o_ctx.data(), qh_cur, D, RD, cs, true);
                        int64_t g_dim = (QH / G) * D;
                        std::vector<float> o_low((size_t)o_cur), o_hi((size_t)H);
                        for (int64_t g = 0; g < g_cur; g++)
                            matvec_bf16_ref(&o_ctx[(size_t)(g * g_dim)], &woa[(size_t)(g * OL * g_dim)], OL, g_dim, &o_low[(size_t)(g * OL)]);
                        matvec_bf16_ref(o_low.data(), wob.data(), H, o_cur, o_hi.data());
                        for (int64_t j = 0; j < H; j++) attn_y[(size_t)(s * H + j)] += o_hi[(size_t)j];
                    }
                }

                std::vector<float> hs1;
                hc_fin(hs, attn_y, attn_post, attn_comb, hs1);

                /* 2c. MoE + Shared FFN Sub-Block (global vs EP=8 routed + TP=2 shared!) */
                std::vector<float> sub_f, ffn_pre, ffn_post, ffn_comb, ffn_y((size_t)(S * H), 0.0f);
                std::vector<float> hcf_fn = get_f32(lp + "hc_ffn_fn"), hcf_sc = get_f32(lp + "hc_ffn_scale"), hcf_bs = get_f32(lp + "hc_ffn_base");
                hc_prep(hs1, attn_pre, hcf_fn.data(), hcf_sc.data(), hcf_bs.data(), sub_f, ffn_pre, ffn_post, ffn_comb);

                std::vector<float> fnorm = get_f32(lp + "ffn_norm.weight"), gw = get_f32(lp + "ffn.gate.weight"), gb = get_f32(lp + "ffn.gate.bias");
                auto swiglu10 = [](float g, float u) -> float {
                    float gc = std::min(g, 10.0f);
                    float uc = std::max(-10.0f, std::min(u, 10.0f));
                    return (gc / (1.0f + expf(-gc))) * uc;
                };
                for (int s = 0; s < S; s++) {
                    std::vector<float> fn_x((size_t)H), glog((size_t)E), rsc((size_t)E);
                    rms_norm_ref(&sub_f[(size_t)(s * H)], fnorm.data(), H, fn_x.data());
                    matvec_bf16_ref(fn_x.data(), gw.data(), E, H, glog.data());
                    std::vector<std::pair<float, int> > picks;
                    for (int e = 0; e < (int)E; e++) {
                        float x = glog[(size_t)e];
                        float sp = (x > 0.0f ? x : 0.0f) + log1pf(expf(-fabsf(x)));
                        rsc[(size_t)e] = sqrtf(sp);
                        picks.push_back(std::make_pair(-(rsc[(size_t)e] + gb[(size_t)e]), e));
                    }
                    std::sort(picks.begin(), picks.end());
                    int top_e[2] = { picks[0].second, picks[1].second };
                    float wsum = rsc[(size_t)top_e[0]] + rsc[(size_t)top_e[1]] + 1.0e-20f;
                    float top_w[2] = { 1.5f * rsc[(size_t)top_e[0]] / wsum, 1.5f * rsc[(size_t)top_e[1]] / wsum };

                    if (mode == 0) {
                        for (int ki = 0; ki < (int)K; ki++) {
                            std::string ep_p = lp + "ffn.experts." + std::to_string(top_e[ki]) + ".";
                            std::vector<float> w1, w2, w3, g_v((size_t)MI), u_v((size_t)MI), a_v((size_t)MI), d_v((size_t)H);
                            deq_fp4_blk32(find_t(ep_p + "w1.weight")->bytes.data(), find_t(ep_p + "w1.scale")->bytes.data(), MI, H, w1);
                            deq_fp4_blk32(find_t(ep_p + "w3.weight")->bytes.data(), find_t(ep_p + "w3.scale")->bytes.data(), MI, H, w3);
                            deq_fp4_blk32(find_t(ep_p + "w2.weight")->bytes.data(), find_t(ep_p + "w2.scale")->bytes.data(), H, MI, w2);
                            matvec_bf16_ref(fn_x.data(), w1.data(), MI, H, g_v.data());
                            matvec_bf16_ref(fn_x.data(), w3.data(), MI, H, u_v.data());
                            for (int64_t j = 0; j < MI; j++) a_v[(size_t)j] = top_w[ki] * swiglu10(g_v[(size_t)j], u_v[(size_t)j]);
                            matvec_bf16_ref(a_v.data(), w2.data(), H, MI, d_v.data());
                            for (int64_t j = 0; j < H; j++) ffn_y[(size_t)(s * H + j)] += d_v[(size_t)j];
                        }
                        std::vector<float> sw1 = get_f8(lp + "ffn.shared_experts.w1", MI, H);
                        std::vector<float> sw3 = get_f8(lp + "ffn.shared_experts.w3", MI, H);
                        std::vector<float> sw2 = get_f8(lp + "ffn.shared_experts.w2", H, MI);
                        std::vector<float> sg((size_t)MI), su((size_t)MI), sa((size_t)MI), sd((size_t)H);
                        matvec_bf16_ref(fn_x.data(), sw1.data(), MI, H, sg.data());
                        matvec_bf16_ref(fn_x.data(), sw3.data(), MI, H, su.data());
                        for (int64_t j = 0; j < MI; j++) sa[(size_t)j] = swiglu10(sg[(size_t)j], su[(size_t)j]);
                        matvec_bf16_ref(sa.data(), sw2.data(), H, MI, sd.data());
                        for (int64_t j = 0; j < H; j++) ffn_y[(size_t)(s * H + j)] += sd[(size_t)j];
                    } else {
                        /* EP=8 routed experts all_reduce across 8 replicas */
                        for (int rep = 0; rep < 8; rep++) {
                            std::vector<uint8_t> w1p = dl_u8(PT_DS41_ARG_MOE_W1_P, rep, (size_t)(L * E_L * MI * (H / 2)));
                            std::vector<uint8_t> w1s = dl_u8(PT_DS41_ARG_MOE_W1_S, rep, (size_t)(L * E_L * MI * (H / 32)));
                            std::vector<uint8_t> w3p = dl_u8(PT_DS41_ARG_MOE_W3_P, rep, (size_t)(L * E_L * MI * (H / 2)));
                            std::vector<uint8_t> w3s = dl_u8(PT_DS41_ARG_MOE_W3_S, rep, (size_t)(L * E_L * MI * (H / 32)));
                            std::vector<uint8_t> w2p = dl_u8(PT_DS41_ARG_MOE_W2_P, rep, (size_t)(L * E_L * H * (MI / 2)));
                            std::vector<uint8_t> w2s = dl_u8(PT_DS41_ARG_MOE_W2_S, rep, (size_t)(L * E_L * H * (MI / 32)));
                            for (int ei = 0; ei < (int)E_L; ei++) {
                                int ge = rep * (int)E_L + ei;
                                float rw = (ge == top_e[0]) ? top_w[0] : ((ge == top_e[1]) ? top_w[1] : 0.0f);
                                if (rw == 0.0f) continue;
                                std::vector<float> w1, w2, w3, g_v((size_t)MI), u_v((size_t)MI), a_v((size_t)MI), d_v((size_t)H);
                                size_t o1p = (size_t)((l * E_L + ei) * MI * (H / 2)), o1s = (size_t)((l * E_L + ei) * MI * (H / 32));
                                size_t o2p = (size_t)((l * E_L + ei) * H * (MI / 2)), o2s = (size_t)((l * E_L + ei) * H * (MI / 32));
                                deq_fp4_blk32(&w1p[o1p], &w1s[o1s], MI, H, w1);
                                deq_fp4_blk32(&w3p[o1p], &w3s[o1s], MI, H, w3);
                                deq_fp4_blk32(&w2p[o2p], &w2s[o2s], H, MI, w2);
                                matvec_bf16_ref(fn_x.data(), w1.data(), MI, H, g_v.data());
                                matvec_bf16_ref(fn_x.data(), w3.data(), MI, H, u_v.data());
                                for (int64_t j = 0; j < MI; j++) a_v[(size_t)j] = rw * swiglu10(g_v[(size_t)j], u_v[(size_t)j]);
                                matvec_bf16_ref(a_v.data(), w2.data(), H, MI, d_v.data());
                                for (int64_t j = 0; j < H; j++) ffn_y[(size_t)(s * H + j)] += d_v[(size_t)j];
                            }
                        }
                        /* TP=2 shared expert all_reduce_grp across {0, 1} */
                        for (int tp = 0; tp < 2; tp++) {
                            std::vector<uint8_t> s1f = dl_u8(PT_DS41_ARG_SH_W1_F8, tp, (size_t)(L * MI_SH * H));
                            std::vector<uint8_t> s1s = dl_u8(PT_DS41_ARG_SH_W1_SC, tp, (size_t)(L * (MI_SH / 32) * (H / 32)));
                            std::vector<uint8_t> s3f = dl_u8(PT_DS41_ARG_SH_W3_F8, tp, (size_t)(L * MI_SH * H));
                            std::vector<uint8_t> s3s = dl_u8(PT_DS41_ARG_SH_W3_SC, tp, (size_t)(L * (MI_SH / 32) * (H / 32)));
                            std::vector<uint8_t> s2f = dl_u8(PT_DS41_ARG_SH_W2_F8, tp, (size_t)(L * H * MI_SH));
                            std::vector<uint8_t> s2s = dl_u8(PT_DS41_ARG_SH_W2_SC, tp, (size_t)(L * (H / 32) * (MI_SH / 32)));
                            std::vector<float> sw1, sw3, sw2, sg((size_t)MI_SH), su((size_t)MI_SH), sa((size_t)MI_SH), sd((size_t)H);
                            deq_f8_blk32(&s1f[(size_t)(l * MI_SH * H)], &s1s[(size_t)(l * (MI_SH / 32) * (H / 32))], MI_SH, H, sw1);
                            deq_f8_blk32(&s3f[(size_t)(l * MI_SH * H)], &s3s[(size_t)(l * (MI_SH / 32) * (H / 32))], MI_SH, H, sw3);
                            deq_f8_blk32(&s2f[(size_t)(l * H * MI_SH)], &s2s[(size_t)(l * (H / 32) * (MI_SH / 32))], H, MI_SH, sw2);
                            matvec_bf16_ref(fn_x.data(), sw1.data(), MI_SH, H, sg.data());
                            matvec_bf16_ref(fn_x.data(), sw3.data(), MI_SH, H, su.data());
                            for (int64_t j = 0; j < MI_SH; j++) sa[(size_t)j] = swiglu10(sg[(size_t)j], su[(size_t)j]);
                            matvec_bf16_ref(sa.data(), sw2.data(), H, MI_SH, sd.data());
                            for (int64_t j = 0; j < H; j++) ffn_y[(size_t)(s * H + j)] += sd[(size_t)j];
                        }
                    }
                }
                hc_fin(hs1, ffn_y, ffn_post, ffn_comb, hs);
                pm = ffn_pre;
            }

            /* Final HC collapse + RMSNorm + LM Head */
            for (int s = 0; s < S; s++) {
                std::vector<float> h_fin((size_t)H, 0.0f), h_n((size_t)H), lg((size_t)V);
                for (int c = 0; c < 4; c++)
                    for (int64_t j = 0; j < H; j++)
                        h_fin[(size_t)j] += pm[(size_t)(s * 4 + c)] * hs[(size_t)((s * 4 + c) * H + j)];
                rms_norm_ref(h_fin.data(), ref_fnorm.data(), H, h_n.data());
                if (mode == 0) {
                    matvec_bf16_ref(h_n.data(), ref_head.data(), V, H, lg.data());
                } else {
                    for (int rep = 0; rep < 8; rep++) {
                        std::vector<uint16_t> h16 = dl_u16(PT_DS41_ARG_LM_HEAD, rep, (size_t)(VL * H));
                        std::vector<float> h_sh((size_t)(VL * H));
                        for (size_t i = 0; i < h_sh.size(); i++) h_sh[i] = bf16_to_f32_ref(h16[i]);
                        matvec_bf16_ref(h_n.data(), h_sh.data(), VL, H, &lg[(size_t)(rep * VL)]);
                    }
                }
                logits_out[mode][pos0 + s] = lg;
            }
        }
        win_cache_out[mode] = win_kv;
        comp_cache_out[mode] = comp_kv;
        idxk_cache_out[mode] = idx_k;
    }

    /* 3. Assert strict mathematical parity across Global Ref (0), Sharded Decode (1), and Prefill->Decode Handoff (2)! */
    for (int t = 0; t < 6; t++) {
        int best0 = 0, best1 = 0, best2 = 0;
        for (int v = 0; v < (int)V; v++) {
            float l0 = logits_out[0][t][(size_t)v];
            float l1 = logits_out[1][t][(size_t)v];
            float l2 = logits_out[2][t][(size_t)v];
            CHECK(isfinite(l0) && isfinite(l1) && isfinite(l2));
            CHECK(fabsf(l0 - l1) < 1.0e-5f);
            CHECK(fabsf(l1 - l2) < 1.0e-5f);
            if (l0 > logits_out[0][t][(size_t)best0]) best0 = v;
            if (l1 > logits_out[1][t][(size_t)best1]) best1 = v;
            if (l2 > logits_out[2][t][(size_t)best2]) best2 = v;
        }
        CHECK(best0 == best1 && best1 == best2);
    }
    CHECK(win_cache_out[0] == win_cache_out[1] && win_cache_out[1] == win_cache_out[2]);
    CHECK(comp_cache_out[0] == comp_cache_out[1] && comp_cache_out[1] == comp_cache_out[2]);
    CHECK(idxk_cache_out[0] == idxk_cache_out[1] && idxk_cache_out[1] == idxk_cache_out[2]);
    return 0;
}

static int test_streaming_loader_and_single_shard_engram(void) {
    PtDeepseekLoaderConfig cfg;
    pt_deepseek_v41_default_config(&cfg);
    cfg.vocab = 256;          /* 256 / 8 = 32 per EP=8 replica */
    cfg.hidden = 64;
    cfg.n_layers = 3;         /* layer 0 window, layer 1 24-col Engram, layer 2 ratio-2 KV+Idx source */
    cfg.q_heads = 4;          /* qh_loc = 4 / 2 = 2, q_dim_loc = 128 (% 32 == 0) */
    cfg.kv_heads = 1;
    cfg.head_dim = 64;
    cfg.qk_rope_dim = 16;
    cfg.q_lora = 64;
    cfg.o_lora = 32;
    cfg.o_groups = 2;         /* g_loc = 2 / 2 = 1, o_loc = 32 (% 32 == 0), g_dim = 128 */
    cfg.experts = 16;         /* 16 / 8 = 2 experts per EP=8 replica */
    cfg.top_k = 2;
    cfg.moe_inter = 64;       /* mi_sh = 64 / 2 = 32 (% 32 == 0) */
    cfg.hc_mult = 4;
    cfg.index_heads = 4;      /* ih_loc = 2, iq_loc = 64 (% 32 == 0) */
    cfg.index_dim = 32;
    cfg.engram_layers[0] = 1;
    cfg.engram_layers[1] = 14; /* >= n_layers, skipped in 3-layer test */
    cfg.engram_vocab_size = 32;
    cfg.engram_compressed_vocab = 128;
    cfg.engram_rows[0] = 0;
    cfg.engram_rows[1] = 0;

    int64_t primes[2][24], offsets[2][24], erows[2] = {0, 0};
    CHECK(pt_deepseek_engram_derive_layout(&cfg, primes, offsets, erows) == PT_OK);

    char dir_c[256];
    snprintf(dir_c, sizeof(dir_c), "/tmp/oa_ds41_stream_test_%ld", (long)getpid());
    CHECK(mkdir(dir_c, 0700) == 0);
    std::string dir(dir_c);

    std::vector<GraphStTensor> sh_backbone, sh_eng_full, sh_eng_proj;
    GraphStTensor t_emb = make_gst("embed.weight", "BF16", {cfg.vocab, cfg.hidden}, 2, 1);
    sh_backbone.push_back(t_emb);
    sh_backbone.push_back(make_gst("norm.weight", "BF16", {cfg.hidden}, 2, 2));
    sh_backbone.push_back(make_gst("head.weight", "BF16", {cfg.vocab, cfg.hidden}, 2, 3));

    GraphStTensor l0_woa_w, l0_woa_s, l0_wob_w, l0_wob_s, l0_shw2_w;
    for (int64_t l = 0; l < cfg.n_layers; l++) {
        std::string p = "layers." + std::to_string((long long)l) + ".";
        int64_t Q = cfg.q_heads * cfg.head_dim;
        int64_t O = cfg.o_groups * cfg.o_lora;
        int64_t mix = (2 + cfg.hc_mult) * cfg.hc_mult;
        sh_backbone.push_back(make_gst(p + "hc_attn_fn", "F32", {mix, cfg.hc_mult * cfg.hidden}, 4, (uint8_t)(10 + l)));
        sh_backbone.push_back(make_gst(p + "hc_attn_scale", "F32", {3}, 4, 11));
        sh_backbone.push_back(make_gst(p + "hc_attn_base", "F32", {mix}, 4, 12));
        sh_backbone.push_back(make_gst(p + "hc_ffn_fn", "F32", {mix, cfg.hc_mult * cfg.hidden}, 4, 13));
        sh_backbone.push_back(make_gst(p + "hc_ffn_scale", "F32", {3}, 4, 14));
        sh_backbone.push_back(make_gst(p + "hc_ffn_base", "F32", {mix}, 4, 15));
        sh_backbone.push_back(make_gst(p + "attn_norm.weight", "BF16", {cfg.hidden}, 2, 16));
        sh_backbone.push_back(make_gst(p + "attn.wq_a.weight", "F8_E4M3", {cfg.q_lora, cfg.hidden}, 1, 17));
        sh_backbone.push_back(make_gst(p + "attn.wq_a.scale", "F8_E8M0", {cfg.q_lora / 32, cfg.hidden / 32}, 1, 18));
        sh_backbone.push_back(make_gst(p + "attn.q_norm.weight", "BF16", {cfg.q_lora}, 2, 19));
        sh_backbone.push_back(make_gst(p + "attn.wq_b.weight", "F8_E4M3", {Q, cfg.q_lora}, 1, 20));
        sh_backbone.push_back(make_gst(p + "attn.wq_b.scale", "F8_E8M0", {Q / 32, cfg.q_lora / 32}, 1, 21));
        sh_backbone.push_back(make_gst(p + "attn.wkv.weight", "F8_E4M3", {cfg.head_dim, cfg.hidden}, 1, 22));
        sh_backbone.push_back(make_gst(p + "attn.wkv.scale", "F8_E8M0", {cfg.head_dim / 32, cfg.hidden / 32}, 1, 23));
        sh_backbone.push_back(make_gst(p + "attn.kv_norm.weight", "BF16", {cfg.head_dim}, 2, 24));
        sh_backbone.push_back(make_gst(p + "attn.attn_sink", "F32", {cfg.q_heads}, 4, 25));
        GraphStTensor woa_w = make_gst(p + "attn.wo_a.weight", "F8_E4M3", {O, Q / cfg.o_groups}, 1, (uint8_t)(26 + l));
        GraphStTensor woa_s = make_gst(p + "attn.wo_a.scale", "F8_E8M0", {O / 32, (Q / cfg.o_groups) / 32}, 1, (uint8_t)(27 + l));
        GraphStTensor wob_w = make_gst(p + "attn.wo_b.weight", "F8_E4M3", {cfg.hidden, O}, 1, (uint8_t)(28 + l));
        GraphStTensor wob_s = make_gst(p + "attn.wo_b.scale", "F8_E8M0", {cfg.hidden / 32, O / 32}, 1, 29);
        sh_backbone.push_back(woa_w);
        sh_backbone.push_back(woa_s);
        sh_backbone.push_back(wob_w);
        sh_backbone.push_back(wob_s);
        sh_backbone.push_back(make_gst(p + "ffn_norm.weight", "BF16", {cfg.hidden}, 2, 30));
        sh_backbone.push_back(make_gst(p + "ffn.gate.weight", "BF16", {cfg.experts, cfg.hidden}, 2, 31));
        sh_backbone.push_back(make_gst(p + "ffn.gate.bias", "F32", {cfg.experts}, 4, 32));
        sh_backbone.push_back(make_gst(p + "ffn.shared_experts.w1.weight", "F8_E4M3", {cfg.moe_inter, cfg.hidden}, 1, 33));
        sh_backbone.push_back(make_gst(p + "ffn.shared_experts.w1.scale", "F8_E8M0", {cfg.moe_inter / 32, cfg.hidden / 32}, 1, 34));
        sh_backbone.push_back(make_gst(p + "ffn.shared_experts.w3.weight", "F8_E4M3", {cfg.moe_inter, cfg.hidden}, 1, 35));
        sh_backbone.push_back(make_gst(p + "ffn.shared_experts.w3.scale", "F8_E8M0", {cfg.moe_inter / 32, cfg.hidden / 32}, 1, 36));
        GraphStTensor shw2 = make_gst(p + "ffn.shared_experts.w2.weight", "F8_E4M3", {cfg.hidden, cfg.moe_inter}, 1, 37);
        sh_backbone.push_back(shw2);
        sh_backbone.push_back(make_gst(p + "ffn.shared_experts.w2.scale", "F8_E8M0", {cfg.hidden / 32, cfg.moe_inter / 32}, 1, 38));
        if (l == 0) { l0_woa_w = woa_w; l0_woa_s = woa_s; l0_wob_w = wob_w; l0_wob_s = wob_s; l0_shw2_w = shw2; }
        if (l == 2) {
            sh_backbone.push_back(make_gst(p + "attn.compressor.wkv.weight", "BF16", {cfg.head_dim, cfg.hidden}, 2, 40));
            sh_backbone.push_back(make_gst(p + "attn.compressor.wgate.weight", "BF16", {cfg.head_dim, cfg.hidden}, 2, 41));
            sh_backbone.push_back(make_gst(p + "attn.compressor.norm.weight", "BF16", {cfg.head_dim}, 2, 42));
            sh_backbone.push_back(make_gst(p + "attn.indexer.wk.weight", "BF16", {cfg.index_dim, cfg.head_dim}, 2, 43));
            sh_backbone.push_back(make_gst(p + "attn.indexer.k_norm.weight", "BF16", {cfg.index_dim}, 2, 44));
            sh_backbone.push_back(make_gst(p + "attn.indexer.wq_b.weight", "F8_E4M3", {cfg.index_heads * cfg.index_dim, cfg.q_lora}, 1, 45));
            sh_backbone.push_back(make_gst(p + "attn.indexer.wq_b.scale", "F8_E8M0", {(cfg.index_heads * cfg.index_dim) / 32, cfg.q_lora / 32}, 1, 46));
            sh_backbone.push_back(make_gst(p + "attn.indexer.weights_proj.weight", "BF16", {cfg.index_heads, cfg.hidden}, 2, 47));
        }
        for (int64_t e = 0; e < cfg.experts; e++) {
            std::string ep = p + "ffn.experts." + std::to_string((long long)e) + ".";
            sh_backbone.push_back(make_gst(ep + "w1.weight", "I8", {cfg.moe_inter, cfg.hidden / 2}, 1, (uint8_t)(50 + e)));
            sh_backbone.push_back(make_gst(ep + "w1.scale", "F8_E8M0", {cfg.moe_inter, cfg.hidden / 32}, 1, (uint8_t)(50 + e)));
            sh_backbone.push_back(make_gst(ep + "w2.weight", "I8", {cfg.hidden, cfg.moe_inter / 2}, 1, (uint8_t)(70 + e)));
            sh_backbone.push_back(make_gst(ep + "w2.scale", "F8_E8M0", {cfg.hidden, cfg.moe_inter / 32}, 1, (uint8_t)(70 + e)));
            sh_backbone.push_back(make_gst(ep + "w3.weight", "I8", {cfg.moe_inter, cfg.hidden / 2}, 1, (uint8_t)(90 + e)));
            sh_backbone.push_back(make_gst(ep + "w3.scale", "F8_E8M0", {cfg.moe_inter, cfg.hidden / 32}, 1, (uint8_t)(90 + e)));
        }
    }

    int64_t ekv_r = (cfg.hc_mult + 1) * cfg.hidden;
    int64_t ekv_c = 3 * cfg.engram_heads * cfg.engram_dim;
    GraphStTensor eq_t = make_gst("layers.1.engram.q_weight", "BF16", {cfg.hc_mult, cfg.hidden}, 2, 101);
    GraphStTensor ek_t = make_gst("layers.1.engram.k_weight", "BF16", {cfg.hc_mult, cfg.hidden}, 2, 102);
    GraphStTensor ew_t = make_gst("layers.1.engram.wkv.weight", "F8_E4M3", {ekv_r, ekv_c}, 1, 103);
    GraphStTensor es_t = make_gst("layers.1.engram.wkv.scale", "F8_E8M0", {ekv_r / 32, ekv_c / 32}, 1, 104);
    sh_eng_full.push_back(make_gst("layers.1.engram.embed.weight", "F8_E4M3", {erows[0], 256}, 1, 105));
    sh_eng_full.push_back(make_gst("layers.1.engram.embed.scale", "F8_E8M0", {erows[0], 8}, 1, 106));
    sh_eng_full.push_back(eq_t); sh_eng_full.push_back(ek_t); sh_eng_full.push_back(ew_t); sh_eng_full.push_back(es_t);
    sh_eng_proj.push_back(eq_t); sh_eng_proj.push_back(ek_t); sh_eng_proj.push_back(ew_t); sh_eng_proj.push_back(es_t);

    std::string f_bb = dir + "/model-00001-of-00002.safetensors";
    std::string f_eg = dir + "/model-00002-of-00002.safetensors";
    std::string f_ep = dir + "/eng_proj.safetensors";
    CHECK(write_gst_shard(f_bb, sh_backbone));
    CHECK(write_gst_shard(f_eg, sh_eng_full));
    CHECK(write_gst_shard(f_ep, sh_eng_proj));

    std::string wm = "{\n  \"weight_map\": {\n";
    bool first = true;
    for (size_t i = 0; i < sh_backbone.size(); i++) {
        if (!first) wm += ",\n";
        first = false;
        wm += "    \"" + sh_backbone[i].name + "\": \"model-00001-of-00002.safetensors\"";
    }
    for (size_t i = 0; i < sh_eng_full.size(); i++) {
        wm += ",\n    \"" + sh_eng_full[i].name + "\": \"model-00002-of-00002.safetensors\"";
    }
    wm += "\n  }\n}\n";
    {
        FILE *ifp = fopen((dir + "/model.safetensors.index.json").c_str(), "wb");
        CHECK(ifp != nullptr && fwrite(wm.data(), 1, wm.size(), ifp) == wm.size());
        fclose(ifp);
    }

    /* 1. Verify single-shard Host Engram opener (slot 0 = layer 1, including token_map pad_id mapping) + 24-col gather */
    PtDeepseekShardMap single_sh;
    PtDeepseekEngramHost single_eng;
    memset(&single_sh, 0, sizeof(single_sh));
    memset(&single_eng, 0, sizeof(single_eng));
    char err[512] = {0};
    std::vector<uint32_t> tmap((size_t)cfg.vocab);
    for (int64_t v = 0; v < cfg.vocab; v++) tmap[(size_t)v] = (uint32_t)((v * 7 + 3) % cfg.engram_compressed_vocab);
    cfg.engram_pad_id = 2;
    CHECK(pt_deepseek_engram_open_single_shard(f_eg.c_str(), &cfg, 0, tmap.data(), &single_sh, &single_eng, err, sizeof(err)) == PT_OK);
    CHECK(single_eng.pad_id == (int32_t)tmap[2]);
    const int32_t ng_toks[24] = {
        5, -1, -1, -1,
        37, 5, -1, -1,
        91, 37, 5, -1,
        114, 91, 37, 5,
        17, 114, 91, 37,
        203, 17, 114, 91
    };
    std::vector<uint16_t> ng_bf16(6 * 24 * 256);
    CHECK(pt_deepseek_engram_gather_all_orders_host(&single_eng, 1, ng_toks, 6, nullptr, ng_bf16.data()) == PT_OK);
    CHECK(pt_deepseek_engram_gather_all_orders_host(&single_eng, 14, ng_toks, 1, nullptr, ng_bf16.data()) == PT_ARGUMENT); /* slot 1 unbound on Node 0! */
    pt_deepseek_engram_close(&single_eng);
    pt_deepseek_shard_close(&single_sh);

    /* 2. Unlink model-00002 (101.5 GB Engram shard) and prove pt_deepseek_tpu_stream_load succeeds
          using ONLY model-00001 + compact eng_proj.safetensors across TP=2, EP=8! */
    (void)unlink(f_eg.c_str());

    PtDeepseekTpuLoadOptions lopts;
    memset(&lopts, 0, sizeof(lopts));
    lopts.tp_ways = 2;
    lopts.ep_ways = 8;
    lopts.kv_batch = 1;
    lopts.sliding_window = 128;
    lopts.max_comp_seq = 512;
    lopts.max_seq = 512;
    lopts.eng_proj_shard_path = f_ep.c_str();

    PtDeepseekTpuWeights weights;
    PtStatus lst = pt_deepseek_tpu_stream_load(dir.c_str(), &cfg, &lopts, &weights, err, sizeof(err));
    if (lst != PT_OK) {
        fprintf(stderr, "pt_deepseek_tpu_stream_load failed: %s\n", err);
    }
    CHECK(lst == PT_OK);
    CHECK(weights.num_local_devs == 8 && weights.bytes_per_device > 0);

    /* 3. Download uploaded PJRT buffers on dev 0 (rep=0, tp=0) and dev 1 (rep=1, tp=1)
          and verify exact reference math for wo_a dequant, wo_b/sh_w2 col-slice, eng_qkw, and EP experts! */
    std::vector<uint16_t> got_woa_tp0(3 * 32 * 128), got_woa_tp1(3 * 32 * 128);
    CHECK(pt_download_buffer(weights.slots[PT_DS41_ARG_WO_A_BF].dev[0], got_woa_tp0.data(), got_woa_tp0.size() * 2) == PT_OK);
    CHECK(pt_download_buffer(weights.slots[PT_DS41_ARG_WO_A_BF].dev[1], got_woa_tp1.data(), got_woa_tp1.size() * 2) == PT_OK);
    for (int r = 0; r < 32; r++) {
        for (int c = 0; c < 128; c++) {
            uint16_t want0 = 0, want1 = 0;
            CHECK(pt_deepseek_f8e4m3_ue8m0_to_bf16(l0_woa_w.bytes[(size_t)r * 128 + (size_t)c],
                                                   l0_woa_s.bytes[(size_t)(r / 32) * 4 + (size_t)(c / 32)], &want0));
            CHECK(pt_deepseek_f8e4m3_ue8m0_to_bf16(l0_woa_w.bytes[(size_t)(32 + r) * 128 + (size_t)c],
                                                   l0_woa_s.bytes[(size_t)((32 + r) / 32) * 4 + (size_t)(c / 32)], &want1));
            CHECK(got_woa_tp0[(size_t)r * 128 + (size_t)c] == want0);
            CHECK(got_woa_tp1[(size_t)r * 128 + (size_t)c] == want1);
        }
    }

    std::vector<uint8_t> got_wob_tp1(3 * 64 * 32);
    CHECK(pt_download_buffer(weights.slots[PT_DS41_ARG_WO_B_F8].dev[1], got_wob_tp1.data(), got_wob_tp1.size()) == PT_OK);
    for (int r = 0; r < 64; r++) {
        CHECK(memcmp(&got_wob_tp1[(size_t)r * 32], &l0_wob_w.bytes[(size_t)r * 64 + 32], 32) == 0);
    }

    std::vector<float> got_qkw(2 * 4 * 64);
    CHECK(pt_download_buffer(weights.slots[PT_DS41_ARG_ENG_QKW].dev[0], got_qkw.data(), got_qkw.size() * 4) == PT_OK);
    for (size_t i = 0; i < 4 * 64; i++) {
        uint16_t qbf = 0, kbf = 0;
        memcpy(&qbf, &eq_t.bytes[i * 2], 2);
        memcpy(&kbf, &ek_t.bytes[i * 2], 2);
        uint32_t qu = ((uint32_t)qbf) << 16, ku = ((uint32_t)kbf) << 16;
        float qf = 0.0f, kf = 0.0f;
        memcpy(&qf, &qu, 4); memcpy(&kf, &ku, 4);
        CHECK(fabsf(got_qkw[i] - qf * kf) < 1e-6f);
    }

    CHECK(verify_cpu_ref_vs_sharded_decode_and_prefill(cfg, sh_backbone, sh_eng_proj, ng_bf16.data(), &weights) == 0);
    const size_t f8_bpd = weights.bytes_per_device;
    CHECK(f8_bpd > 0);
    CHECK(pt_deepseek_tpu_weights_destroy(&weights) == PT_OK);

    /* 4. Verify bitwise FP4xUE8M0 formula + bf16_dense = true lossless CPU dequantization upload! */
    for (uint32_t sc = 1; sc <= 240u; sc++) {
        for (uint32_t nib = 0; nib < 16u; nib++) {
            uint32_t sgn = (nib & 8u) << 28;
            uint32_t mag = nib & 7u;
            uint32_t e2 = mag >> 1;
            uint32_t m1 = mag & 1u;
            uint32_t exp_raw = (e2 == 0u) ? 126u : (e2 + 126u);
            uint32_t mant = (e2 == 0u) ? 0u : (m1 << 22);
            uint32_t fb = (mag == 0u) ? sgn : (sgn | (exp_raw << 23) | mant);
            uint32_t sb = sc << 23;
            float fv = 0.0f, sv = 0.0f, ref_f = 0.0f;
            memcpy(&fv, &fb, 4); memcpy(&sv, &sb, 4);
            CHECK(pt_deepseek_fp4e2m1_ue8m0_to_f32((uint8_t)nib, (uint8_t)sc, &ref_f));
            CHECK(bf16_round_f32(fv * sv) == bf16_round_f32(ref_f));
        }
    }
    lopts.bf16_dense = true;
    PtDeepseekTpuWeights weights_bf;
    CHECK(pt_deepseek_tpu_stream_load(dir.c_str(), &cfg, &lopts, &weights_bf, err, sizeof(err)) == PT_OK);
    CHECK(weights_bf.bf16_dense && weights_bf.bytes_per_device > f8_bpd);
    std::vector<uint16_t> got_wob_bf_tp1(3 * 64 * 32);
    uint8_t got_wob_sc1 = 99;
    CHECK(pt_download_buffer(weights_bf.slots[PT_DS41_ARG_WO_B_F8].dev[1], got_wob_bf_tp1.data(), got_wob_bf_tp1.size() * 2) == PT_OK);
    CHECK(pt_download_buffer(weights_bf.slots[PT_DS41_ARG_WO_B_SC].dev[1], &got_wob_sc1, 1) == PT_OK);
    CHECK(got_wob_sc1 == 0);
    for (int r = 0; r < 64; r++) {
        for (int c = 0; c < 32; c++) {
            uint16_t want = 0;
            CHECK(pt_deepseek_f8e4m3_ue8m0_to_bf16(l0_wob_w.bytes[(size_t)r * 64 + 32 + (size_t)c],
                                                   l0_wob_s.bytes[(size_t)(r / 32) * 2 + 1], &want));
            CHECK(got_wob_bf_tp1[(size_t)r * 32 + (size_t)c] == want);
        }
    }
    std::vector<uint16_t> got_eng_bf((size_t)(2 * ekv_r * ekv_c));
    CHECK(pt_download_buffer(weights_bf.slots[PT_DS41_ARG_ENG_WKV_F8].dev[0], got_eng_bf.data(), got_eng_bf.size() * 2) == PT_OK);
    for (int64_t r = 0; r < ekv_r; r += 17) {
        for (int64_t c = 0; c < ekv_c; c += 29) {
            uint16_t want = 0;
            CHECK(pt_deepseek_f8e4m3_ue8m0_to_bf16(ew_t.bytes[(size_t)(r * ekv_c + c)],
                                                   es_t.bytes[(size_t)((r / 32) * (ekv_c / 32) + (c / 32))], &want));
            CHECK(got_eng_bf[(size_t)(r * ekv_c + c)] == want);
        }
    }
    CHECK(pt_deepseek_tpu_weights_destroy(&weights_bf) == PT_OK);

    lopts.fp8_moe = true;
    PtDeepseekTpuWeights weights_fm;
    CHECK(pt_deepseek_tpu_stream_load(dir.c_str(), &cfg, &lopts, &weights_fm, err, sizeof(err)) == PT_OK);
    CHECK(weights_fm.fp8_moe && weights_fm.fp8_moe_ovf == 0);
    const size_t e_slot = (size_t)(cfg.experts / lopts.ep_ways);
    std::vector<uint8_t> got_w1_f8((size_t)cfg.n_layers * e_slot * (size_t)cfg.moe_inter * (size_t)cfg.hidden);
    uint8_t got_w1_sc = 99;
    CHECK(pt_download_buffer(weights_fm.slots[PT_DS41_ARG_MOE_W1_P].dev[0], got_w1_f8.data(), got_w1_f8.size()) == PT_OK);
    CHECK(pt_download_buffer(weights_fm.slots[PT_DS41_ARG_MOE_W1_S].dev[0], &got_w1_sc, 1) == PT_OK);
    CHECK(got_w1_sc == 0);
    GraphStTensor e0_w1_w = make_gst("layers.0.ffn.experts.0.w1.weight", "I8", {cfg.moe_inter, cfg.hidden / 2}, 1, 50);
    GraphStTensor e0_w1_s = make_gst("layers.0.ffn.experts.0.w1.scale", "F8_E8M0", {cfg.moe_inter, cfg.hidden / 32}, 1, 50);
    for (int64_t r = 0; r < cfg.moe_inter; r++) {
        for (int64_t c = 0; c < cfg.hidden; c++) {
            uint8_t pb = e0_w1_w.bytes[(size_t)(r * (cfg.hidden / 2) + (c / 2))];
            uint8_t nib = (c & 1) ? (uint8_t)(pb >> 4) : (uint8_t)(pb & 0x0Fu);
            uint8_t sc = e0_w1_s.bytes[(size_t)(r * (cfg.hidden / 32) + (c / 32))];
            float want_f = 0.0f;
            CHECK(pt_deepseek_fp4e2m1_ue8m0_to_f32(nib, sc, &want_f));
            uint8_t f8 = got_w1_f8[(size_t)(r * cfg.hidden + c)];
            uint32_t s_bit = (uint32_t)(f8 >> 7), e_bits = (uint32_t)((f8 >> 2) & 0x1Fu), m_bits = (uint32_t)(f8 & 3u);
            float got_f = 0.0f;
            if (e_bits != 0u) {
                uint32_t u = (s_bit << 31) | ((e_bits + (127u - 15u)) << 23) | (m_bits << 21);
                memcpy(&got_f, &u, 4);
            } else if (m_bits != 0u) {
                got_f = ldexpf((float)m_bits, -16) * (s_bit ? -1.0f : 1.0f);
            }
            got_f *= 0.015625f;
            CHECK(fabsf(got_f - want_f) == 0.0f);
        }
    }
    CHECK(pt_deepseek_tpu_weights_destroy(&weights_fm) == PT_OK);
    (void)unlink(f_bb.c_str());
    (void)unlink(f_ep.c_str());
    (void)unlink((dir + "/model.safetensors.index.json").c_str());
    (void)rmdir(dir.c_str());
    return 0;
}

static int test_1m_tp_sharded_comp_kv_and_analytic_rope(void) {
    coax_t_TpuDs41Config cfg;
    coax_default_t_TpuDs41Config(&cfg);
    cfg.n_layers = 40;
    cfg.batch = 3;
    cfg.dpa_ways = 1;
    cfg.tp_ways = 8;
    cfg.ep_ways = 64;
    cfg.max_seq = 1048576;
    cfg.max_comp_seq = 1048576;
    cfg.bf16_dense = true;
    cfg.fp8_moe = true;
    cfg.engram_ici_sum = true;
    cfg.fast_argmax_only = true;
    cfg.tp_shard_comp_kv = true;
    CHECK(tpu_ds41_config_valid(cfg));
    CHECK(tpu_ds41_comp_kv_cap(cfg) == 131072);
    CHECK(tpu_ds41_cand_mask_cap(cfg) == 16384);
    CHECK(tpu_ds41_rope_rows(cfg) == 1);

    coax_t_TpuBudget b = tpu_ds41_admit_hbm(COAX_TpuChip_v5e, 64, 8, 64, 3LL * 1048576LL, 16909336576LL, true);
    CHECK(b.per_device_total_bytes > 0 && b.per_device_total_bytes <= b.per_device_limit_bytes);

    for (int comp = 0; comp < 2; comp++) {
        std::vector<float> ref_cs(8192u * 64u, 0.0f);
        std::vector<float> freq_row(64u, 0.0f);
        coax_v_f32 rv = { ref_cs.data(), (int64_t)ref_cs.size() };
        coax_v_f32 fv = { freq_row.data(), (int64_t)freq_row.size() };
        CHECK(tpu_ds41_precompute_yarn_rope(comp != 0, 64, 8192, rv));
        CHECK(tpu_ds41_precompute_rope_freqs(comp != 0, 64, fv));
        const int test_pos[4] = { 0, 1, 137, 8191 };
        for (int pi = 0; pi < 4; pi++) {
            int p = test_pos[pi];
            for (int j = 0; j < 32; j++) {
                float ang = (float)p * freq_row[(size_t)j];
                CHECK(fabsf(cosf(ang) - ref_cs[(size_t)p * 64u + (size_t)j]) < 2e-5f);
                CHECK(fabsf(sinf(ang) - ref_cs[(size_t)p * 64u + 32u + (size_t)j]) < 2e-5f);
            }
        }
    }

    std::vector<uint8_t> buf(4 * 1024 * 1024);
    coax_v_u8 out_v = { buf.data(), (int64_t)buf.size() };
    coax_string auto_s = { "auto", 4 };

    coax_t_TpuEmitResult r = tpu_ds41_emit_slotted_prefill_pinned(out_v, cfg, 128, 3, auto_s, auto_s, auto_s, auto_s, auto_s, auto_s);
    CHECK(r.status == COAX_TpuEmitStatus_ok && r.written > 10000);
    std::string pf_mlir((const char *)buf.data(), (size_t)r.written);
    CHECK(pf_mlir.find("tensor<4x3x131072x512xbf16>") != std::string::npos);
    CHECK(pf_mlir.find("tensor<1x64xf32>") != std::string::npos);
    CHECK(pf_mlir.find("%comp_sl") == std::string::npos);
    CHECK(pf_mlir.find("%comp_up") == std::string::npos);
    CHECK(pf_mlir.find("%skv_init") != std::string::npos);
    if (compile_and_check_exec(pf_mlir, 64, 50, true, nullptr) != 0) return 1;

    r = tpu_ds41_emit_slotted_decode_pinned(out_v, cfg, 3, auto_s, auto_s, auto_s, auto_s, auto_s, auto_s);
    CHECK(r.status == COAX_TpuEmitStatus_ok);
    if (compile_and_check_exec(std::string((const char *)buf.data(), (size_t)r.written), 64, 50, true, nullptr) != 0) return 1;

    r = tpu_ds41_emit_verify_and_followup_pinned(out_v, cfg, 12, 3, auto_s, auto_s, auto_s, auto_s, auto_s, auto_s,
                                                 auto_s, auto_s, auto_s, auto_s, auto_s, auto_s);
    CHECK(r.status == COAX_TpuEmitStatus_ok);
    if (compile_and_check_exec(std::string((const char *)buf.data(), (size_t)r.written), 64, 99, true, nullptr) != 0) return 1;

    coax_t_TpuDs41Config dcfg = cfg;
    dcfg.batch = 1;
    r = tpu_ds41_emit_dspark_kv_seed_module(out_v, dcfg, 128);
    CHECK(r.status == COAX_TpuEmitStatus_ok);
    if (compile_and_check_exec(std::string((const char *)buf.data(), (size_t)r.written), 64, 10, true, nullptr) != 0) return 1;
    return 0;
}

int main(int argc, char **argv) {
    std::string mock_path;
    if (argc >= 2 && argv[1][0] != '\0') {
        mock_path = argv[1];
    } else if (const char *env_p = getenv("OA_LIBTPU_PATH")) {
        if (env_p[0] != '\0') mock_path = env_p;
    }
    if (mock_path.empty()) {
        mock_path = argv[0];
    }

    /* 0. Missing libtpu.so refuses cleanly with PT_ABSENT (zero silent CPU fallback). */
    CHECK(setenv("OA_LIBTPU_PATH", "/nonexistent/psionic_ds41_missing_libtpu.so", 1) == 0);
    PtDeviceInfo absent_info;
    CHECK(pt_open(&absent_info) == PT_ABSENT);

    /* 1. Open mock PJRT runtime (8 addressable TPU v7x devices). */
    CHECK(setenv("OA_LIBTPU_PATH", mock_path.c_str(), 1) == 0);
    PtDeviceInfo info;
    CHECK(pt_open(&info) == PT_OK);
    CHECK(info.num_addressable_devices == 8);

    if (test_all_ds41_modules_across_tp8_and_ep64() != 0) { (void)pt_close(); return 1; }
    if (test_donated_kv_and_ici_execution_on_pjrt() != 0) { (void)pt_close(); return 1; }
    if (test_pylon_beacon_and_spend_guard() != 0) { (void)pt_close(); return 1; }
    if (test_streaming_loader_and_single_shard_engram() != 0) { (void)pt_close(); return 1; }
    if (test_1m_tp_sharded_comp_kv_and_analytic_rope() != 0) { (void)pt_close(); return 1; }

    /* Verify zero leaked PJRT device buffers across all 8 devices before closing. */
    for (int d = 0; d < info.num_addressable_devices; d++) {
        int64_t in_use = -1, limit = 0;
        CHECK(pt_device_memory_stats(d, &in_use, &limit) == PT_OK);
        CHECK(in_use == 0);
    }
    CHECK(pt_close() == PT_OK);

    printf("deepseek_v41_graph_test PASS (hc_sinkhorn, fp8_block32, moe_384_sqrtsoftplus_swiglu10, "
           "mla_sparse, decode_step+engram+top128, dspark_b5, TP=8 & EP=64, KV donation, zero leaks)\n");
    return 0;
}
