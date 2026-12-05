/* Firm reason: 5 (strict C++14 -Wall -Wextra -Werror ASan/UBSan unit & mock-PJRT
   integration test for psionic/lib/tpu/deepseek-v41-graph.coax, tpu-host.{h,c},
   tpu-pylon-beacon.h, and tpu_mock_pjrt.c across TP=8 and EP=64). */
#define _POSIX_C_SOURCE 200809L

#include "tpu-host.h"
#include "tpu-coax.h"
#define tpu_sha256_hex tpu_ds41_sha256_hex
#include "tpu-pylon-beacon.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static int compile_and_check_exec(const std::string &mlir, int num_replicas,
                                  size_t expect_min_params, bool expect_alias,
                                  PtMemoryLayout *first_4d_layout_out) {
    CHECK(mlir_delimiters_balanced(mlir.data(), mlir.size()));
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

    PtMemoryLayout layouts[64];
    size_t n_layouts = 0;
    CHECK(pt_executable_get_parameter_layouts(ex, layouts, 64, &n_layouts) == PT_OK);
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
                CHECK(mlir.find("tensor<2x640x512xf32>") != std::string::npos); /* 128 + 512 */
            }
            if (compile_and_check_exec(mlir, (int)reps, 26, true, nullptr) != 0) return 1;
        }

        /* 3c. Whole-program 40-layer decode_step (Engram [B,2,8,256] BF16 + [37,38,39] taps + top-128 teacher) */
        {
            coax_t_TpuEmitResult r = tpu_ds41_emit_decode_step_module(out_v, cfg, lay4_s);
            CHECK(r.status == COAX_TpuEmitStatus_ok);
            std::string mlir((const char *)buf.data(), (size_t)r.written);
            CHECK(mlir.find("%engram_in: tensor<2x2x8x256xbf16>") != std::string::npos);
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

            /* Verify donate_kv == false drops alias_bytes to 0 cleanly. */
            coax_t_TpuDs41Config no_don = cfg;
            no_don.donate_kv = false;
            coax_t_TpuEmitResult r_nd = tpu_ds41_emit_decode_step_module(out_v, no_don, lay4_s);
            CHECK(r_nd.status == COAX_TpuEmitStatus_ok);
            std::string mlir_nd((const char *)buf.data(), (size_t)r_nd.written);
            if (compile_and_check_exec(mlir_nd, (int)reps, 57, false, nullptr) != 0) return 1;
        }

        /* 3d. 3-layer DSpark block_size = 5 verifier */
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
        }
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
