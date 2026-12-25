/* Firm reason: 5 (C11 unit/smoke test for psionic/platform/tpu-host.{h,c} and
   Coax-emitted StableHLO MLIR from psionic/lib/tpu/stablehlo.coax: verifies
   PT_ABSENT refusal when libtpu.so is missing, ABI mismatch refusals,
   CompileOptionsProto protobuf encoding, PJRT_Device_MemoryStats + UNIMPLEMENTED
   handling, non-blocking pt_execute_async + pt_event_await, and full
   dlopen -> GetPjrtApi -> Compile -> Serialize -> DeserializeAndLoad -> Execute
   against a mock PJRT shared library built with official vendored pjrt_c_api.h). */
#define _POSIX_C_SOURCE 200809L
#include "tpu-host.h"
#include "tpu-coax.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s (pt_log=%s)\n",                       \
                    __FILE__, __LINE__, #cond, pt_log());                         \
            return 1;                                                             \
        }                                                                         \
    } while (0)

int main(int argc, char **argv) {
    if (argc != 2 || !argv[1][0]) {
        fprintf(stderr, "usage: %s <path-to-mock-pjrt-library>\n", argv[0]);
        return 2;
    }
    const char *mock_lib = argv[1];

    /* 0. Verify exact CompileOptionsProto protobuf wire encoding (pmap-style). */
    {
        uint8_t pb[256];
        size_t pb_len = 0;
        PtCompileOptions opts = {
            .num_replicas = 8,
            .num_partitions = 1,
            .use_spmd_partitioning = false,
            .device_ids = NULL,
            .num_device_ids = 0
        };
        CHECK(pt_serialize_compile_options(&opts, pb, sizeof pb, &pb_len) == PT_OK);
        /* Expected exact proto3 wire bytes:
           field 3 (0x1a), len 15 (0x0f):
             field 1 device_ordinal = -1: 0x08 + 9*0xff + 0x01 (11 bytes)
             field 4 num_replicas = 8:    0x20, 0x08 (2 bytes)
             field 5 num_partitions = 1:  0x28, 0x01 (2 bytes) */
        const uint8_t want[17] = {
            0x1a, 0x0f,
            0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
            0x20, 0x08,
            0x28, 0x01
        };
        CHECK(pb_len == sizeof want && memcmp(pb, want, sizeof want) == 0);

        /* With explicit 8-device assignment for v7x-4 pmap TP=8. */
        int64_t ids8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        opts.device_ids = ids8;
        opts.num_device_ids = 8;
        CHECK(pt_serialize_compile_options(&opts, pb, sizeof pb, &pb_len) == PT_OK);
        CHECK(pb_len > sizeof want && pb[0] == 0x1a);

        /* Mismatched device_ids length refuses cleanly. */
        opts.num_device_ids = 4;
        CHECK(pt_serialize_compile_options(&opts, pb, sizeof pb, &pb_len) == PT_ARGUMENT);
    }

    /* 1. Missing libtpu.so -> PT_ABSENT, zero silent CPU fallback. */
    unsetenv("OA_MOCK_PJRT_BAD_ABI");
    CHECK(setenv("OA_LIBTPU_PATH", "/nonexistent/psionic_missing_libtpu.so", 1) == 0);
    PtDeviceInfo info;
    CHECK(pt_open(&info) == PT_ABSENT);
    CHECK(pt_addressable_device_count() == 0);
    CHECK(strstr(pt_log(), "OA_LIBTPU_PATH") != NULL);

    PtExecutable dummy_exec = NULL;
    PtBuffer dummy_buf = NULL;
    float dummy_vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int64_t dims4[1] = {4};
    uint8_t *ser_bytes = NULL;
    size_t ser_len = 0;
    CHECK(pt_compile_mlir("module @x {}", 12, NULL, 0, &dummy_exec, NULL) == PT_ABSENT);
    CHECK(pt_upload_buffer(0, dummy_vals, PJRT_Buffer_Type_F32, dims4, 1, &dummy_buf) == PT_ABSENT);
    CHECK(pt_execute((PtExecutable)(uintptr_t)1, 1, 0, NULL, 0, NULL, NULL, 0, 0, NULL) == PT_ABSENT);
    CHECK(pt_execute_async((PtExecutable)(uintptr_t)1, 1, 0, NULL, 0, NULL, NULL, 0, 0, NULL) == PT_ABSENT);
    CHECK(pt_executable_serialize((PtExecutable)(uintptr_t)1, &ser_bytes, &ser_len) == PT_ABSENT);
    CHECK(pt_executable_deserialize_and_load((const uint8_t *)"x", 1, &dummy_exec, NULL) == PT_ABSENT);

    /* Default search path on hosts without /lib/libtpu.so also returns PT_ABSENT. */
    unsetenv("OA_LIBTPU_PATH");
    unsetenv("TPU_LIBRARY_PATH");
    if (pt_open(&info) == PT_OK) {
        CHECK(pt_close() == PT_OK);
    } else {
        CHECK(pt_addressable_device_count() == 0);
    }

    /* 2. ABI mismatch, zero-device, and MemoryStats UNIMPLEMENTED handling. */
    CHECK(setenv("OA_LIBTPU_PATH", mock_lib, 1) == 0);
    CHECK(setenv("OA_MOCK_PJRT_BAD_ABI", "major", 1) == 0);
    CHECK(pt_open(&info) == PT_ABI);
    CHECK(strstr(pt_log(), "major version") != NULL);

    CHECK(setenv("OA_MOCK_PJRT_BAD_ABI", "size", 1) == 0);
    CHECK(pt_open(&info) == PT_ABI);
    CHECK(strstr(pt_log(), "struct_size") != NULL);

    CHECK(setenv("OA_MOCK_PJRT_BAD_ABI", "no_devices", 1) == 0);
    CHECK(pt_open(&info) == PT_ABSENT);
    CHECK(strstr(pt_log(), "no addressable") != NULL);

    CHECK(setenv("OA_MOCK_PJRT_BAD_ABI", "memstats_unimpl", 1) == 0);
    CHECK(pt_open(&info) == PT_OK);
    CHECK(!info.memory_stats_available && info.hbm_allocatable_bytes == 0);
    PtMemoryStats unimpl_ms;
    CHECK(pt_device_memory_stats_full(0, &unimpl_ms) == PT_UNIMPLEMENTED && !unimpl_ms.available);
    CHECK(pt_close() == PT_OK);

    /* 3. Full PJRT lifecycle with Coax-emitted pmap StableHLO MLIR on mock v7x-4 (8 devices). */
    unsetenv("OA_MOCK_PJRT_BAD_ABI");
    CHECK(pt_open(&info) == PT_OK);
    CHECK(info.api_major == PJRT_API_MAJOR && info.api_minor == PJRT_API_MINOR);
    CHECK(info.num_devices == 8 && info.num_addressable_devices == 8);
    CHECK(pt_addressable_device_count() == 8);
    CHECK(info.memory_stats_available && info.hbm_allocatable_bytes == 94LL * 1024LL * 1024LL * 1024LL);
    CHECK(strcmp(info.platform_name, "tpu") == 0);
    CHECK(strcmp(info.device_kind, "TPU v7x (mock)") == 0);

    /* Coax #authority admission check via C ABI using LIVE PJRT_Device_MemoryStats allocatable HBM! */
    coax_t_TpuAdmitRequest req;
    memset(&req, 0, sizeof req);
    req.topology.chip = COAX_TpuChip_v7x;
    req.topology.devices = info.num_addressable_devices;
    req.topology.hosts = 1;
    req.topology.mesh.tp_ways = info.num_addressable_devices;
    req.topology.mesh.pp_ways = 1;
    req.topology.mesh.dp_ways = 1;
    req.shape = tpu_ergo_shape();
    req.hbm_per_device_bytes = info.hbm_allocatable_bytes; /* live allocatable HBM from MemoryStats */
    req.model_weight_bytes = 625993710592LL;
    req.kv_budget_bytes = 40000000000LL;
    req.dspark_bytes = 6480000000LL;
    req.dspark_sharded = true;
    req.xla_scratch_bytes = 4000000000LL;
    coax_t_TpuAdmitPlan plan = tpu_admit(req);
    CHECK(plan.status == COAX_TpuAdmitStatus_ok);
    CHECK(plan.q_heads_per_device == 8 && plan.kv_heads_per_device == 1 && plan.kv_replica_factor == 1);
    CHECK(plan.budget.per_device_hbm_bytes == info.hbm_allocatable_bytes);

    /* Emit full 2-layer Ergo dense + MoE pmap StableHLO MLIR (TP=8) and compile via pt_compile_mlir_pmap. */
    uint8_t ergo_mlir[32768];
    coax_t_TpuErgoEmitConfig ecfg = {
        .batch = 1, .hidden = 8192, .q_heads = 64, .kv_heads = 8, .head_dim = 128,
        .dense_inter = 32768, .moe_inter = 4096, .shared_inter = 8192,
        .experts = 256, .top_k = 8, .tp_ways = 8
    };
    coax_t_TpuEmitResult er = tpu_shlo_emit_ergo_module((coax_v_u8){ergo_mlir, (int64_t)sizeof ergo_mlir}, ecfg);
    CHECK(er.status == COAX_TpuEmitStatus_ok && er.written > 2000);

    PtExecutable ergo_exec = NULL;
    double compile_s = -1.0;
    CHECK(pt_compile_mlir_pmap((const char *)ergo_mlir, (size_t)er.written, 8, &ergo_exec, &compile_s) == PT_OK);
    CHECK(ergo_exec != NULL && compile_s >= 0.0);

    uint8_t *ergo_ser = NULL;
    size_t ergo_ser_len = 0;
    CHECK(pt_executable_serialize(ergo_exec, &ergo_ser, &ergo_ser_len) == PT_OK);
    CHECK(ergo_ser != NULL && ergo_ser_len > (size_t)er.written);
    CHECK(pt_executable_destroy(ergo_exec) == PT_OK);
    ergo_exec = NULL;

    double load_s = -1.0;
    CHECK(pt_executable_deserialize_and_load(ergo_ser, ergo_ser_len, &ergo_exec, &load_s) == PT_OK);
    CHECK(ergo_exec != NULL && load_s >= 0.0);
    free(ergo_ser);
    CHECK(pt_executable_destroy(ergo_exec) == PT_OK);

    /* Emit smoke add StableHLO MLIR, test sync execute AND non-blocking async execute + event await. */
    uint8_t smoke_mlir[1024];
    coax_t_TpuEmitResult sr = tpu_shlo_emit_smoke_add_module((coax_v_u8){smoke_mlir, (int64_t)sizeof smoke_mlir}, 4);
    CHECK(sr.status == COAX_TpuEmitStatus_ok && sr.written > 0);

    PtExecutable smoke_exec = NULL;
    CHECK(pt_compile_mlir((const char *)smoke_mlir, (size_t)sr.written, NULL, 0, &smoke_exec, NULL) == PT_OK);

    float host_a[4] = {1.5f, -2.0f, 3.25f, 4.0f};
    float host_b[4] = {0.5f, 5.0f, -0.25f, 6.0f};
    float expect[4] = {2.0f, 3.0f, 3.0f, 10.0f};
    PtBuffer buf_a = NULL, buf_b = NULL, buf_out = NULL;
    CHECK(pt_upload_buffer(0, host_a, PJRT_Buffer_Type_F32, dims4, 1, &buf_a) == PT_OK);
    CHECK(pt_upload_buffer(0, host_b, PJRT_Buffer_Type_F32, dims4, 1, &buf_b) == PT_OK);

    size_t sz_a = 0;
    CHECK(pt_buffer_size_bytes(buf_a, &sz_a) == PT_OK && sz_a == 16);
    int64_t used = 0, limit = 0;
    CHECK(pt_device_memory_stats(0, &used, &limit) == PT_OK && used == 32 && limit == info.hbm_allocatable_bytes);

    PtBuffer args_dev0[2] = {buf_a, buf_b};
    PtBuffer const *arg_lists[1] = {args_dev0};
    PtBuffer out_dev0[1] = {NULL};
    PtBuffer *out_lists[1] = {out_dev0};

    /* Non-blocking async execute with explicit event handle -> is_ready -> await -> destroy. */
    PtEvent async_ev[1] = {NULL};
    CHECK(pt_execute_async(smoke_exec, 1, 2, arg_lists, 1, out_lists, NULL, 0, 1, async_ev) == PT_OK);
    CHECK(out_dev0[0] != NULL && async_ev[0] != NULL);
    bool ready = true;
    CHECK(pt_event_is_ready(async_ev[0], &ready) == PT_OK && !ready);
    CHECK(pt_event_await(async_ev[0]) == PT_OK);
    CHECK(pt_event_is_ready(async_ev[0], &ready) == PT_OK && ready);
    CHECK(pt_event_destroy(async_ev[0]) == PT_OK);

    float got[4] = {0};
    CHECK(pt_download_buffer(out_dev0[0], got, sizeof got) == PT_OK);
    for (int i = 0; i < 4; i++) CHECK(fabsf(got[i] - expect[i]) < 1e-6f);
    CHECK(pt_buffer_destroy(out_dev0[0]) == PT_OK);
    out_dev0[0] = NULL;

    /* Fire-and-forget async execute (out_events == NULL), synchronized via D2H download. */
    CHECK(pt_execute_async(smoke_exec, 1, 2, arg_lists, 1, out_lists, NULL, 0, 2, NULL) == PT_OK);
    CHECK(out_dev0[0] != NULL);
    memset(got, 0, sizeof got);
    CHECK(pt_download_buffer(out_dev0[0], got, sizeof got) == PT_OK);
    for (int i = 0; i < 4; i++) CHECK(fabsf(got[i] - expect[i]) < 1e-6f);
    CHECK(pt_buffer_destroy(out_dev0[0]) == PT_OK);
    out_dev0[0] = NULL;

    /* Synchronous helper + serialize/deserialize round-trip with non_donatable_indices. */
    uint8_t *smoke_ser = NULL;
    size_t smoke_ser_len = 0;
    CHECK(pt_executable_serialize(smoke_exec, &smoke_ser, &smoke_ser_len) == PT_OK);
    CHECK(pt_executable_destroy(smoke_exec) == PT_OK);
    smoke_exec = NULL;

    CHECK(pt_executable_deserialize_and_load(smoke_ser, smoke_ser_len, &smoke_exec, NULL) == PT_OK);
    free(smoke_ser);

    int64_t non_donatable[1] = {0};
    double exec_s = -1.0;
    CHECK(pt_execute(smoke_exec, 1, 2, arg_lists, 1, out_lists, non_donatable, 1, 3, &exec_s) == PT_OK);
    CHECK(exec_s >= 0.0 && out_dev0[0] != NULL);
    buf_out = out_dev0[0];
    memset(got, 0, sizeof got);
    CHECK(pt_download_buffer(buf_out, got, sizeof got) == PT_OK);
    for (int i = 0; i < 4; i++) CHECK(fabsf(got[i] - expect[i]) < 1e-6f);

    CHECK(pt_buffer_destroy(buf_out) == PT_OK);
    CHECK(pt_buffer_destroy(buf_a) == PT_OK);
    CHECK(pt_buffer_destroy(buf_b) == PT_OK);
    CHECK(pt_device_memory_stats(0, &used, &limit) == PT_OK && used == 0);
    CHECK(pt_executable_destroy(smoke_exec) == PT_OK);

    /* 4. Multi-device (N=8) pmap ICI collectives + pt_upload_sharded + pt_execute_replicated. */
    {
        uint8_t ici_mlir[8192];
        coax_t_TpuEmitResult ir = tpu_ergo_emit_collective_test_module((coax_v_u8){ici_mlir, (int64_t)sizeof ici_mlir}, 2, 4, 8);
        CHECK(ir.status == COAX_TpuEmitStatus_ok && ir.written > 200);
        PtExecutable ici_exec = NULL;
        CHECK(pt_compile_mlir_pmap((const char *)ici_mlir, (size_t)ir.written, 8, &ici_exec, NULL) == PT_OK);

        float ar_shards[8][64];
        float ag_shards[8][8];
        const void *ar_ptrs[8];
        const void *ag_ptrs[8];
        for (int d = 0; d < 8; d++) {
            for (int i = 0; i < 64; i++) ar_shards[d][i] = (float)(d + 1) * 0.25f + (float)i * 0.01f;
            for (int i = 0; i < 8; i++) ag_shards[d][i] = (float)(d * 100 + i);
            ar_ptrs[d] = ar_shards[d];
            ag_ptrs[d] = ag_shards[d];
        }
        int64_t ar_dims[2] = {2, 32};
        int64_t ag_dims[2] = {2, 4};
        PtReplicatedBuffer rb_ar = {0}, rb_ag = {0}, ro_ar = {0}, ro_ag = {0}, ro_id = {0};
        CHECK(pt_upload_sharded(8, ar_ptrs, PJRT_Buffer_Type_F32, ar_dims, 2, &rb_ar) == PT_OK);
        CHECK(pt_upload_sharded(8, ag_ptrs, PJRT_Buffer_Type_F32, ag_dims, 2, &rb_ag) == PT_OK);
        CHECK(pt_replicated_alloc(8, &ro_ar) == PT_OK);
        CHECK(pt_replicated_alloc(8, &ro_ag) == PT_OK);
        CHECK(pt_replicated_alloc(8, &ro_id) == PT_OK);

        PtReplicatedBuffer *in_args[2] = {&rb_ar, &rb_ag};
        PtReplicatedBuffer *out_args[3] = {&ro_ar, &ro_ag, &ro_id};
        double ici_s = -1.0;
        CHECK(pt_execute_replicated(ici_exec, 8, 2, in_args, 3, out_args, NULL, 0, NULL, 0, 10, &ici_s) == PT_OK);
        CHECK(ici_s >= 0.0);

        for (int d = 0; d < 8; d++) {
            float got_ar[64] = {0}, got_ag[64] = {0};
            int32_t got_id = -1;
            CHECK(pt_download_buffer(ro_ar.dev[d], got_ar, sizeof got_ar) == PT_OK);
            CHECK(pt_download_buffer(ro_ag.dev[d], got_ag, sizeof got_ag) == PT_OK);
            CHECK(pt_download_buffer(ro_id.dev[d], &got_id, sizeof got_id) == PT_OK);
            CHECK(got_id == d);
            for (int i = 0; i < 64; i++) {
                float want = 0.0f;
                for (int r = 0; r < 8; r++) want += ar_shards[r][i];
                CHECK(fabsf(got_ar[i] - want) < 1e-4f);
            }
            for (int row = 0; row < 2; row++) {
                for (int r = 0; r < 8; r++) {
                    for (int c = 0; c < 4; c++) {
                        CHECK(fabsf(got_ag[row * 32 + r * 4 + c] - ag_shards[r][row * 4 + c]) < 1e-5f);
                    }
                }
            }
        }
        CHECK(pt_replicated_destroy(&rb_ar) == PT_OK);
        CHECK(pt_replicated_destroy(&rb_ag) == PT_OK);
        CHECK(pt_replicated_destroy(&ro_ar) == PT_OK);
        CHECK(pt_replicated_destroy(&ro_ag) == PT_OK);
        CHECK(pt_replicated_destroy(&ro_id) == PT_OK);
        CHECK(pt_executable_destroy(ici_exec) == PT_OK);
    }

    /* 5. Multi-device buffer donation (tf.aliasing_output) in-place swap across repeated steps! */
    {
        static const char donate_mlir[] =
            "module @psionic_donate_test attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 4 : i32} {\n"
            "  func.func @main(%acc: tensor<4xf32> {tf.aliasing_output = 0 : i32}, %inc: tensor<4xf32>) -> tensor<4xf32> {\n"
            "    %0 = stablehlo.add %acc, %inc : tensor<4xf32>\n"
            "    return %0 : tensor<4xf32>\n"
            "  }\n"
            "}\n";
        PtExecutable dexec = NULL;
        CHECK(pt_compile_mlir_pmap(donate_mlir, strlen(donate_mlir), 4, &dexec, NULL) == PT_OK);

        float init_acc[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float inc_val[4] = {0.5f, 1.0f, 1.5f, 2.0f};
        PtReplicatedBuffer rb_acc = {0}, rb_inc = {0}, ro_acc = {0};
        CHECK(pt_upload_replicated(4, init_acc, PJRT_Buffer_Type_F32, dims4, 1, &rb_acc) == PT_OK);
        CHECK(pt_upload_replicated(4, inc_val, PJRT_Buffer_Type_F32, dims4, 1, &rb_inc) == PT_OK);
        CHECK(pt_replicated_alloc(4, &ro_acc) == PT_OK);

        bool del = true;
        CHECK(pt_buffer_is_deleted(rb_acc.dev[0], &del) == PT_OK && !del);

        int64_t mem_before = 0;
        CHECK(pt_device_memory_stats(0, &mem_before, NULL) == PT_OK && mem_before == 32);

        PtReplicatedBuffer *dargs[2] = {&rb_acc, &rb_inc};
        PtReplicatedBuffer *douts[1] = {&ro_acc};
        PtDonationPair don[1] = {{.arg_index = 0, .out_index = 0}};

        /* Reject duplicate/invalid donations cleanly. */
        PtDonationPair bad_don[2] = {{0, 0}, {0, 0}};
        CHECK(pt_execute_replicated(dexec, 4, 2, dargs, 1, douts, bad_don, 2, NULL, 0, 20, NULL) == PT_ARGUMENT);

        /* Run 5 donated accumulation steps: HBM usage stays constant (32 B) and values accumulate! */
        for (int step = 1; step <= 5; step++) {
            CHECK(pt_execute_replicated(dexec, 4, 2, dargs, 1, douts, don, 1, NULL, 0, 20 + step, NULL) == PT_OK);
            CHECK(ro_acc.dev[0] == NULL); /* ownership moved cleanly into rb_acc */
            int64_t mem_now = 0;
            CHECK(pt_device_memory_stats(0, &mem_now, NULL) == PT_OK && mem_now == mem_before);
        }
        for (int d = 0; d < 4; d++) {
            float got_acc[4] = {0};
            CHECK(pt_download_buffer(rb_acc.dev[d], got_acc, sizeof got_acc) == PT_OK);
            for (int i = 0; i < 4; i++) {
                CHECK(fabsf(got_acc[i] - (init_acc[i] + 5.0f * inc_val[i])) < 1e-5f);
            }
        }
        CHECK(pt_replicated_destroy(&rb_acc) == PT_OK);
        CHECK(pt_replicated_destroy(&rb_inc) == PT_OK);
        CHECK(pt_replicated_destroy(&ro_acc) == PT_OK);
        CHECK(pt_executable_destroy(dexec) == PT_OK);
        for (int d = 0; d < 4; d++) {
            int64_t u = -1;
            CHECK(pt_device_memory_stats(d, &u, NULL) == PT_OK && u == 0);
        }
    }

    /* 6. Compile full 64-layer Amazon Ergo 1.1T decode_step_b1 & prefill_chunk from ergo-graph.coax! */
    {
        uint8_t *big_mlir = (uint8_t *)malloc(131072);
        CHECK(big_mlir != NULL);
        coax_t_TpuErgoGraphConfig gcfg = {
            .n_layers = 64, .batch = 1, .hidden = 8192, .q_heads = 64, .kv_heads = 8,
            .head_dim = 128, .dense_inter = 32768, .moe_inter = 4096, .shared_inter = 8192,
            .experts = 256, .top_k = 8, .vocab = 262144, .local_window = 512,
            .global_every = 4, .max_global_seq = 2048, .tp_ways = 8, .donate_kv = true
        };
        coax_t_TpuEmitResult gr = tpu_ergo_emit_decode_module((coax_v_u8){big_mlir, 131072}, gcfg);
        CHECK(gr.status == COAX_TpuEmitStatus_ok && gr.written > 12000);
        PtExecutable gexec = NULL;
        CHECK(pt_compile_mlir_pmap((const char *)big_mlir, (size_t)gr.written, 8, &gexec, NULL) == PT_OK);
        CHECK(pt_executable_destroy(gexec) == PT_OK);

        gcfg.batch = 128;
        gr = tpu_ergo_emit_prefill_module((coax_v_u8){big_mlir, 131072}, gcfg);
        CHECK(gr.status == COAX_TpuEmitStatus_ok && gr.written > 15000);
        CHECK(pt_compile_mlir_pmap((const char *)big_mlir, (size_t)gr.written, 8, &gexec, NULL) == PT_OK);
        CHECK(pt_executable_destroy(gexec) == PT_OK);
        free(big_mlir);
    }

    /* 7. Zero-copy compiled-layout query + upload + async pipelined execution! */
    {
        PtMemoryLayout parsed = {0};
        CHECK(pt_parse_xla_layout_string("{2,3,1,0:T(8,128)(4,1)}", 23, &parsed) == PT_OK);
        CHECK(parsed.valid && parsed.minor_to_major_size == 4);
        CHECK(parsed.minor_to_major[0] == 2 && parsed.minor_to_major[1] == 3 &&
              parsed.minor_to_major[2] == 1 && parsed.minor_to_major[3] == 0);
        CHECK(parsed.num_tiles == 2);
        CHECK(parsed.tile_dim_sizes[0] == 2 && parsed.tile_dims[0] == 8 && parsed.tile_dims[1] == 128);
        CHECK(parsed.tile_dim_sizes[1] == 2 && parsed.tile_dims[2] == 4 && parsed.tile_dims[3] == 1);
        CHECK(strcmp(parsed.serialized, "{2,3,1,0:T(8,128)(4,1)}") == 0);

        PtMemoryLayout bad_l = {0};
        CHECK(pt_parse_xla_layout_string("not-a-layout", 12, &bad_l) == PT_ARGUMENT);
        CHECK(pt_parse_xla_layout_string("{2,9,1,0}", 9, &bad_l) == PT_ARGUMENT);

        CHECK(pt_has_layouts_extension());

        /* Unpinned 4D u8 parameter causes internal layout-copy temp scratch spike;
           mhlo.layout_mode = "auto" exposes XLA's preferred {2,3,1,0:T(8,128)(4,1)} layout
           directly on @main with zero copy scratch! */
        static const char unpinned_mlir[] =
            "module @m_unpinned attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 8 : i32} {\n"
            "  func.func @main(%w: tensor<2x4x8x16xu8>, %x: tensor<4xf32>) -> tensor<4xf32> {\n"
            "    return %x : tensor<4xf32>\n"
            "  }\n"
            "}\n";
        static const char auto_mlir[] =
            "module @m_auto attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 8 : i32} {\n"
            "  func.func @main(%w: tensor<2x4x8x16xu8> {mhlo.layout_mode = \"auto\"}, %x: tensor<4xf32>) -> tensor<4xf32> {\n"
            "    return %x : tensor<4xf32>\n"
            "  }\n"
            "}\n";
        PtExecutable ex_unpinned = NULL, ex_auto = NULL;
        CHECK(pt_compile_mlir_pmap(unpinned_mlir, strlen(unpinned_mlir), 8, &ex_unpinned, NULL) == PT_OK);
        CHECK(pt_compile_mlir_pmap(auto_mlir, strlen(auto_mlir), 8, &ex_auto, NULL) == PT_OK);

        PtCompiledMemoryStats ms_unpinned = {0}, ms_auto = {0};
        CHECK(pt_executable_get_compiled_memory_stats(ex_unpinned, &ms_unpinned) == PT_OK);
        CHECK(pt_executable_get_compiled_memory_stats(ex_auto, &ms_auto) == PT_OK);
        CHECK(ms_unpinned.temp_bytes > ms_auto.temp_bytes * 1000);

        char *opt_hlo = NULL;
        size_t opt_len = 0;
        CHECK(pt_executable_get_optimized_hlo(ex_auto, &opt_hlo, &opt_len) == PT_OK);
        CHECK(opt_hlo != NULL && opt_len > 20 && strstr(opt_hlo, "@m_auto") != NULL);
        free(opt_hlo);

        int rep_map[8] = {0};
        size_t rep_cnt = 0;
        CHECK(pt_executable_replica_map(ex_auto, rep_map, 8, &rep_cnt) == PT_OK && rep_cnt == 8);
        for (int d = 0; d < 8; d++) CHECK(rep_map[d] == d);

        PtMemoryLayout param_layouts[4];
        size_t param_cnt = 0;
        CHECK(pt_executable_get_parameter_layouts(ex_auto, param_layouts, 4, &param_cnt) == PT_OK);
        CHECK(param_cnt == 2 && param_layouts[0].valid);
        CHECK(strcmp(param_layouts[0].serialized, "{2,3,1,0:T(8,128)(4,1)}") == 0);

        /* Upload 4D u8 MXFP4 tensor directly in XLA's compiled layout across 8 devices:
           verify exact HBM usage == 2*4*8*16 = 1024 B/dev (0 bytes of layout-copy overhead)
           and exact round-trip download! */
        uint8_t shards_u8[8][1024];
        const void *shard_ptrs[8];
        for (int d = 0; d < 8; d++) {
            for (int i = 0; i < 1024; i++) shards_u8[d][i] = (uint8_t)((d * 37 + i * 13) & 0xff);
            shard_ptrs[d] = shards_u8[d];
        }
        int64_t dims4d[4] = {2, 4, 8, 16};
        PtReplicatedBuffer rb_w = {0};
        CHECK(pt_upload_sharded_with_layout(8, shard_ptrs, PJRT_Buffer_Type_U8, dims4d, 4, &param_layouts[0], &rb_w) == PT_OK);

        for (int d = 0; d < 8; d++) {
            int64_t dev_used = -1;
            CHECK(pt_device_memory_stats(d, &dev_used, NULL) == PT_OK && dev_used == 1024);
            PtMemoryLayout bl = {0};
            CHECK(pt_buffer_get_memory_layout(rb_w.dev[d], &bl) == PT_OK && bl.valid);
            CHECK(strcmp(bl.serialized, "{2,3,1,0:T(8,128)(4,1)}") == 0);
            uint8_t roundtrip[1024] = {0};
            CHECK(pt_download_buffer(rb_w.dev[d], roundtrip, sizeof roundtrip) == PT_OK);
            CHECK(memcmp(roundtrip, shards_u8[d], sizeof roundtrip) == 0);
        }
        CHECK(pt_replicated_destroy(&rb_w) == PT_OK);
        CHECK(pt_executable_destroy(ex_unpinned) == PT_OK);
        CHECK(pt_executable_destroy(ex_auto) == PT_OK);

        /* Non-blocking pipelined pt_execute_replicated_async chaining 3 donated steps! */
        static const char pipe_mlir[] =
            "module @psionic_pipe_test attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 4 : i32} {\n"
            "  func.func @main(%acc: tensor<4xf32> {tf.aliasing_output = 0 : i32}, %inc: tensor<4xf32>) -> tensor<4xf32> {\n"
            "    %0 = stablehlo.add %acc, %inc : tensor<4xf32>\n"
            "    return %0 : tensor<4xf32>\n"
            "  }\n"
            "}\n";
        PtExecutable pexec = NULL;
        CHECK(pt_compile_mlir_pmap(pipe_mlir, strlen(pipe_mlir), 4, &pexec, NULL) == PT_OK);
        float p_init[4] = {10.0f, 20.0f, 30.0f, 40.0f};
        float p_inc[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        PtReplicatedBuffer p_acc = {0}, p_step = {0}, p_out = {0};
        CHECK(pt_upload_replicated(4, p_init, PJRT_Buffer_Type_F32, dims4, 1, &p_acc) == PT_OK);
        CHECK(pt_upload_replicated(4, p_inc, PJRT_Buffer_Type_F32, dims4, 1, &p_step) == PT_OK);
        CHECK(pt_replicated_alloc(4, &p_out) == PT_OK);
        PtReplicatedBuffer *p_args[2] = {&p_acc, &p_step};
        PtReplicatedBuffer *p_outs[1] = {&p_out};
        PtDonationPair p_don[1] = {{0, 0}};

        /* Enqueue 2 steps fire-and-forget (events == NULL), then 3rd step with events! */
        CHECK(pt_execute_replicated_async(pexec, 4, 2, p_args, 1, p_outs, p_don, 1, NULL, 0, 100, NULL) == PT_OK);
        CHECK(pt_execute_replicated_async(pexec, 4, 2, p_args, 1, p_outs, p_don, 1, NULL, 0, 101, NULL) == PT_OK);
        PtEvent p_ev[4] = {0};
        CHECK(pt_execute_replicated_async(pexec, 4, 2, p_args, 1, p_outs, p_don, 1, NULL, 0, 102, p_ev) == PT_OK);
        for (int d = 0; d < 4; d++) {
            bool rdy = true;
            CHECK(pt_event_is_ready(p_ev[d], &rdy) == PT_OK && !rdy);
            CHECK(pt_event_await(p_ev[d]) == PT_OK);
            CHECK(pt_event_destroy(p_ev[d]) == PT_OK);
            float p_got[4] = {0};
            CHECK(pt_download_buffer(p_acc.dev[d], p_got, sizeof p_got) == PT_OK);
            for (int i = 0; i < 4; i++) CHECK(fabsf(p_got[i] - (p_init[i] + 3.0f * p_inc[i])) < 1e-5f);
        }
        CHECK(pt_replicated_destroy(&p_acc) == PT_OK);
        CHECK(pt_replicated_destroy(&p_step) == PT_OK);
        CHECK(pt_replicated_destroy(&p_out) == PT_OK);
        CHECK(pt_executable_destroy(pexec) == PT_OK);
    }

    /* Compile refusal error propagation. */
    PtExecutable bad_exec = NULL;
    CHECK(pt_compile_mlir("not valid mlir", 14, NULL, 0, &bad_exec, NULL) == PT_COMPILE);
    CHECK(bad_exec == NULL && strstr(pt_log(), "invalid StableHLO") != NULL);

    /* Close resets state cleanly; subsequent calls return PT_ABSENT. */
    CHECK(pt_close() == PT_OK);
    CHECK(pt_addressable_device_count() == 0);
    CHECK(pt_compile_mlir((const char *)smoke_mlir, (size_t)sr.written, NULL, 0, &bad_exec, NULL) == PT_ABSENT);

    /* 8. Verify fallback PJRT_Buffer_GetMemoryLayout when Layouts extension is absent,
          and verify distributed TCP PJRT_KeyValueStore coordinator! */
    {
        CHECK(setenv("OA_MOCK_PJRT_BAD_ABI", "no_layouts_ext", 1) == 0);
        PtDistributedConfig dist = {
            .node_id = 0,
            .num_nodes = 2,
            .coord_host = "127.0.0.1",
            .coord_port = 18477
        };
        PtDeviceInfo dinfo;
        CHECK(pt_open_distributed(&dist, &dinfo) == PT_OK);
        CHECK(!pt_has_layouts_extension());
        CHECK(dinfo.process_index == 0);

        /* Exercise pt_coord_put + pt_coord_get over loopback TCP KV coordinator! */
        const char *kv_msg = "ergo-m3-sync-barrier-ok";
        CHECK(pt_coord_put("barrier_step_1", kv_msg, strlen(kv_msg)) == PT_OK);
        void *kv_out = NULL;
        size_t kv_len = 0;
        CHECK(pt_coord_get("barrier_step_1", 1000, &kv_out, &kv_len) == PT_OK);
        CHECK(kv_out != NULL && kv_len == strlen(kv_msg) && memcmp(kv_out, kv_msg, kv_len) == 0);
        free(kv_out);

        /* Verify custom layout upload + PJRT_Buffer_GetMemoryLayout fallback without extension. */
        PtMemoryLayout custom_l = {0};
        CHECK(pt_parse_xla_layout_string("{2,3,1,0:T(8,128)(4,1)}", 23, &custom_l) == PT_OK);
        uint8_t tiny4d[64] = {0};
        int64_t tdims[4] = {2, 2, 4, 4};
        PtBuffer cb = NULL;
        CHECK(pt_upload_buffer_with_layout(0, tiny4d, PJRT_Buffer_Type_U8, tdims, 4, &custom_l, &cb) == PT_OK);
        PtMemoryLayout got_l = {0};
        CHECK(pt_buffer_get_memory_layout(cb, &got_l) == PT_OK && got_l.valid);
        CHECK(strcmp(got_l.serialized, "{2,3,1,0:T(8,128)(4,1)}") == 0);
        CHECK(pt_buffer_destroy(cb) == PT_OK);
        CHECK(pt_close() == PT_OK);
        unsetenv("OA_MOCK_PJRT_BAD_ABI");
    }

    /* 9. ZP-01 (psionic#1299): Deterministic psionic.pjrt.exec.v1 cache (.pjrt + .sha256 sidecar,
          fail-closed fallback on corruption/truncation/driver-mismatch) & 0-alloc ring staging! */
    {
        char cdir[256], key_a[65], key_b[65], key_ver[65], key_kind[65], bin_p[384], sha_p[396];
        uint8_t raw_k[32];
        snprintf(cdir, sizeof cdir, "/tmp/zp01-host-cache-%d", (int)getpid());

        static const char cache_mlir[] =
            "module @zp01_cache_test attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 4 : i32} {\n"
            "  func.func @main(%acc: tensor<4xf32> {tf.aliasing_output = 0 : i32}, %inc: tensor<4xf32>) -> tensor<4xf32> {\n"
            "    %0 = stablehlo.add %acc, %inc : tensor<4xf32>\n"
            "    return %0 : tensor<4xf32>\n"
            "  }\n"
            "}\n";

        CHECK(setenv("OA_LIBTPU_PATH", mock_lib, 1) == 0);
        CHECK(pt_open(&info) == PT_OK);
        CHECK(pt_compute_exec_cache_key(cache_mlir, strlen(cache_mlir), 4, raw_k, key_a) == PT_OK);
        CHECK(pt_compute_exec_cache_key(cache_mlir, strlen(cache_mlir), 8, raw_k, key_b) == PT_OK);
        CHECK(strcmp(key_a, key_b) != 0); /* num_replicas_le64 included in SHA-256 */

        CHECK(pt_close() == PT_OK);
        CHECK(setenv("OA_MOCK_PJRT_PLATFORM_VERSION", "mock-libtpu-0.121", 1) == 0);
        CHECK(pt_open(&info) == PT_OK);
        CHECK(pt_compute_exec_cache_key(cache_mlir, strlen(cache_mlir), 4, raw_k, key_ver) == PT_OK);
        CHECK(strcmp(key_a, key_ver) != 0); /* platform_version included in SHA-256 */
        CHECK(pt_close() == PT_OK);
        unsetenv("OA_MOCK_PJRT_PLATFORM_VERSION");

        CHECK(setenv("OA_MOCK_PJRT_DEVICE_KIND", "TPU v6e (mock)", 1) == 0);
        CHECK(pt_open(&info) == PT_OK);
        CHECK(pt_compute_exec_cache_key(cache_mlir, strlen(cache_mlir), 4, raw_k, key_kind) == PT_OK);
        CHECK(strcmp(key_a, key_kind) != 0); /* device_kind included in SHA-256 */
        CHECK(pt_close() == PT_OK);
        unsetenv("OA_MOCK_PJRT_DEVICE_KIND");

        CHECK(pt_open(&info) == PT_OK);
        pt_reset_zp01_counters();

        /* Cold compile -> writes <key>.pjrt and <key>.pjrt.sha256 atomically. */
        PtExecutable cex = NULL;
        bool chit = true;
        double csec = -1.0;
        CHECK(pt_compile_or_load_cached_pmap(cache_mlir, strlen(cache_mlir), 4, cdir, &cex, &chit, &csec) == PT_OK);
        CHECK(cex != NULL && !chit && csec >= 0.0);
        CHECK(pt_pjrt_compile_count() == 1 && pt_pjrt_deserialize_count() == 0);
        CHECK(pt_executable_destroy(cex) == PT_OK);

        snprintf(bin_p, sizeof bin_p, "%s/%s.pjrt", cdir, key_a);
        snprintf(sha_p, sizeof sha_p, "%s/%s.pjrt.sha256", cdir, key_a);
        struct stat bst = {0}, sst = {0};
        CHECK(stat(bin_p, &bst) == 0 && bst.st_size > 16);
        CHECK(stat(sha_p, &sst) == 0 && sst.st_size >= 64);

        /* Warm reload -> cache hit, 0 PJRT_Client_Compile calls! */
        cex = NULL;
        chit = false;
        CHECK(pt_compile_or_load_cached_pmap(cache_mlir, strlen(cache_mlir), 4, cdir, &cex, &chit, &csec) == PT_OK);
        CHECK(cex != NULL && chit);
        CHECK(pt_pjrt_compile_count() == 1 && pt_pjrt_deserialize_count() == 1);

        /* Verify 0-alloc double-buffered ring staging & execution on the cached executable! */
        PtReplicatedBuffer r_acc = {0}, r_out = {0}, r_inc[2] = {{0}, {0}};
        PtEvent h2d_ev[2][4] = {{0}, {0}}, ex_ev[2][4] = {{0}, {0}};
        float init_v[4] = {2.0f, 4.0f, 6.0f, 8.0f};
        CHECK(pt_upload_replicated(4, init_v, PJRT_Buffer_Type_F32, dims4, 1, &r_acc) == PT_OK);
        CHECK(pt_replicated_alloc(4, &r_out) == PT_OK);
        CHECK(pt_replicated_alloc(4, &r_inc[0]) == PT_OK);
        CHECK(pt_replicated_alloc(4, &r_inc[1]) == PT_OK);

        float host_sh[2][4][4];
        const void *sh_ptrs[2][4];
        for (int sl = 0; sl < 2; sl++) {
            for (int d = 0; d < 4; d++) sh_ptrs[sl][d] = host_sh[sl][d];
        }
        for (int d = 0; d < 4; d++) {
            for (int i = 0; i < 4; i++) host_sh[0][d][i] = 1.0f;
        }
        CHECK(pt_stage_sharded_async(4, sh_ptrs[0], PJRT_Buffer_Type_F32, dims4, 1, &r_inc[0], h2d_ev[0]) == PT_OK);
        for (int d = 0; d < 4; d++) { CHECK(pt_event_await(h2d_ev[0][d]) == PT_OK); CHECK(pt_event_destroy(h2d_ev[0][d]) == PT_OK); h2d_ev[0][d] = NULL; }

        uint64_t alloc0 = pt_replicated_alloc_count();
        uint64_t destroy0 = pt_replicated_destroy_count();
        PtDonationPair don0[1] = {{0, 0}};
        int64_t non_don1[1] = {1};
        for (int s = 0; s < 10; s++) {
            int cur = s & 1, nxt = (s + 1) & 1;
            PtReplicatedBuffer *args2[2] = {&r_acc, &r_inc[cur]};
            PtReplicatedBuffer *outs1[1] = {&r_out};
            CHECK(pt_execute_replicated_async(cex, 4, 2, args2, 1, outs1, don0, 1, non_don1, 1, 500 + s, ex_ev[cur]) == PT_OK);
            if (s + 1 < 10) {
                for (int d = 0; d < 4; d++) {
                    if (ex_ev[nxt][d]) {
                        CHECK(pt_event_await(ex_ev[nxt][d]) == PT_OK);
                        CHECK(pt_event_destroy(ex_ev[nxt][d]) == PT_OK);
                        ex_ev[nxt][d] = NULL;
                    }
                    for (int i = 0; i < 4; i++) host_sh[nxt][d][i] = 1.0f;
                }
                CHECK(pt_stage_sharded_async(4, sh_ptrs[nxt], PJRT_Buffer_Type_F32, dims4, 1, &r_inc[nxt], h2d_ev[nxt]) == PT_OK);
                for (int d = 0; d < 4; d++) {
                    CHECK(pt_event_await(h2d_ev[nxt][d]) == PT_OK);
                    CHECK(pt_event_destroy(h2d_ev[nxt][d]) == PT_OK);
                    h2d_ev[nxt][d] = NULL;
                }
            }
            CHECK(pt_replicated_alloc_count() == alloc0);
            CHECK(pt_replicated_destroy_count() == destroy0);
        }
        for (int sl = 0; sl < 2; sl++) {
            for (int d = 0; d < 4; d++) {
                if (ex_ev[sl][d]) { CHECK(pt_event_await(ex_ev[sl][d]) == PT_OK); CHECK(pt_event_destroy(ex_ev[sl][d]) == PT_OK); }
            }
        }
        float final_v[4] = {0};
        CHECK(pt_download_buffer(r_acc.dev[0], final_v, sizeof final_v) == PT_OK);
        for (int i = 0; i < 4; i++) CHECK(fabsf(final_v[i] - (init_v[i] + 10.0f)) < 1e-5f);
        CHECK(pt_replicated_destroy(&r_acc) == PT_OK);
        CHECK(pt_replicated_destroy(&r_out) == PT_OK);
        CHECK(pt_replicated_destroy(&r_inc[0]) == PT_OK);
        CHECK(pt_replicated_destroy(&r_inc[1]) == PT_OK);
        CHECK(pt_executable_destroy(cex) == PT_OK);

        /* (a) 1-byte payload corruption -> SHA-256 mismatch -> fail-closed recompile (0 deserialize calls!) + auto-heal! */
        {
            FILE *fp = fopen(bin_p, "r+b");
            CHECK(fp != NULL);
            uint8_t b0 = 0;
            CHECK(fread(&b0, 1, 1, fp) == 1);
            b0 ^= 0xffu;
            CHECK(fseek(fp, 0, SEEK_SET) == 0 && fwrite(&b0, 1, 1, fp) == 1);
            fclose(fp);

            uint64_t comp_b = pt_pjrt_compile_count(), des_b = pt_pjrt_deserialize_count();
            CHECK(pt_compile_or_load_cached_pmap(cache_mlir, strlen(cache_mlir), 4, cdir, &cex, &chit, NULL) == PT_OK);
            CHECK(!chit && pt_pjrt_compile_count() == comp_b + 1 && pt_pjrt_deserialize_count() == des_b);
            CHECK(pt_executable_destroy(cex) == PT_OK);

            /* Subsequent call hits healed cache! */
            CHECK(pt_compile_or_load_cached_pmap(cache_mlir, strlen(cache_mlir), 4, cdir, &cex, &chit, NULL) == PT_OK);
            CHECK(chit && pt_pjrt_compile_count() == comp_b + 1 && pt_pjrt_deserialize_count() == des_b + 1);
            CHECK(pt_executable_destroy(cex) == PT_OK);
        }

        /* (b) Truncated payload -> fail-closed recompile! */
        {
            CHECK(truncate(bin_p, 5) == 0);
            uint64_t comp_b = pt_pjrt_compile_count(), des_b = pt_pjrt_deserialize_count();
            CHECK(pt_compile_or_load_cached_pmap(cache_mlir, strlen(cache_mlir), 4, cdir, &cex, &chit, NULL) == PT_OK);
            CHECK(!chit && pt_pjrt_compile_count() == comp_b + 1 && pt_pjrt_deserialize_count() == des_b);
            CHECK(pt_executable_destroy(cex) == PT_OK);
        }

        /* (c) Corrupted .sha256 sidecar -> fail-closed recompile! */
        {
            FILE *fp = fopen(sha_p, "wb");
            CHECK(fp != NULL);
            CHECK(fwrite("deadbeef\n", 1, 9, fp) == 9);
            fclose(fp);
            uint64_t comp_b = pt_pjrt_compile_count(), des_b = pt_pjrt_deserialize_count();
            CHECK(pt_compile_or_load_cached_pmap(cache_mlir, strlen(cache_mlir), 4, cdir, &cex, &chit, NULL) == PT_OK);
            CHECK(!chit && pt_pjrt_compile_count() == comp_b + 1 && pt_pjrt_deserialize_count() == des_b);
            CHECK(pt_executable_destroy(cex) == PT_OK);
        }

        /* (d) PJRT driver version check rejects deserialize -> fail-closed recompile! */
        {
            CHECK(setenv("OA_MOCK_PJRT_REJECT_DESERIALIZE", "1", 1) == 0);
            uint64_t comp_b = pt_pjrt_compile_count(), des_b = pt_pjrt_deserialize_count();
            CHECK(pt_compile_or_load_cached_pmap(cache_mlir, strlen(cache_mlir), 4, cdir, &cex, &chit, NULL) == PT_OK);
            CHECK(!chit && pt_pjrt_compile_count() == comp_b + 1 && pt_pjrt_deserialize_count() == des_b + 1);
            CHECK(pt_executable_destroy(cex) == PT_OK);
            unsetenv("OA_MOCK_PJRT_REJECT_DESERIALIZE");
        }

        CHECK(pt_close() == PT_OK);
        char lock_p[384];
        snprintf(lock_p, sizeof lock_p, "%s/manifest.lock", cdir);
        unlink(bin_p);
        unlink(sha_p);
        unlink(lock_p);
        rmdir(cdir);
    }

    printf("tpu-host PJRT C ABI test PASS: vendored pjrt_c_api.h + layouts extension, zero-copy layout upload, async pipelined execute, TCP KV coordinator, Coax admission(TP=8) + pmap StableHLO verified\n");
    return 0;
}
