/* Firm reason: 5 (zero-Python live Cloud TPU Shootout v3: zero-copy unrolled
   chlo.ragged_dot in BF16 & f8E5M2, straight-line NN f8E5M2 vs BF16 vs s8 peak HBM BW
   for EP=256 / TP2xEP256 / TP4xEP256, and zero-if MoE on v5p-128). */
#define _POSIX_C_SOURCE 200809L
#include "../platform/tpu-host.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static std::string make_group_str(int total, int grp_sz) {
    if (grp_sz > total) grp_sz = total;
    int ngrp = total / grp_sz;
    std::ostringstream os;
    os << "replica_groups = dense<[";
    for (int g = 0; g < ngrp; g++) {
        if (g > 0) os << ", ";
        os << "[";
        for (int i = 0; i < grp_sz; i++) {
            if (i > 0) os << ", ";
            os << (g * grp_sz + i);
        }
        os << "]";
    }
    os << "]> : tensor<" << ngrp << "x" << grp_sz << "xi64>";
    return os.str();
}

struct HostArgSpec {
    const void *data;
    PJRT_Buffer_Type dtype;
    std::vector<int64_t> dims;
    bool use_compiled_layout;
};

static bool bench_mlir_specs(
    const char *label, int tp_ways, int node_id, int n_local,
    const std::string &mlir,
    const std::vector<HostArgSpec> &specs,
    int n_outs,
    int warmup_iters, int bench_iters, double scale_layers_div = 1.0, double project_layers = 63.0
) {
    PtExecutable exec = nullptr;
    double csec = 0.0;
    PtStatus st = pt_compile_mlir_pmap(mlir.c_str(), mlir.size(), tp_ways, &exec, &csec);
    if (st != PT_OK) {
        if (node_id == 0) fprintf(stderr, "[so3] %-44s COMPILE_FAIL: %s\n", label, pt_log());
        return false;
    }
    PtCompiledMemoryStats ms;
    memset(&ms, 0, sizeof(ms));
    (void)pt_executable_get_compiled_memory_stats(exec, &ms);

    int n_args = (int)specs.size();
    std::vector<PtMemoryLayout> lays((size_t)n_args);
    memset(lays.data(), 0, sizeof(PtMemoryLayout) * (size_t)n_args);
    size_t n_lays = 0;
    (void)pt_executable_get_parameter_layouts(exec, lays.data(), (size_t)n_args, &n_lays);

    std::vector<PtReplicatedBuffer> bufs((size_t)n_args);
    std::vector<PtReplicatedBuffer *> arg_ptrs((size_t)n_args);
    for (int a = 0; a < n_args; a++) {
        memset(&bufs[(size_t)a], 0, sizeof(PtReplicatedBuffer));
        arg_ptrs[(size_t)a] = &bufs[(size_t)a];
        const HostArgSpec &sp = specs[(size_t)a];
        const PtMemoryLayout *use_lay = (sp.use_compiled_layout && (size_t)a < n_lays && lays[(size_t)a].valid) ? &lays[(size_t)a] : nullptr;
        PtStatus ust = pt_upload_replicated_with_layout(
            (size_t)n_local, sp.data, sp.dtype,
            sp.dims.empty() ? nullptr : sp.dims.data(), sp.dims.size(),
            use_lay, &bufs[(size_t)a]);
        if (ust != PT_OK) {
            if (node_id == 0) fprintf(stderr, "[so3] %-44s UPLOAD_FAIL(arg %d): %s\n", label, a, pt_log());
            for (int j = 0; j <= a; j++) pt_replicated_destroy(&bufs[(size_t)j]);
            pt_executable_destroy(exec);
            return false;
        }
    }

    std::vector<PtReplicatedBuffer> outs((size_t)n_outs);
    std::vector<PtReplicatedBuffer *> out_ptrs((size_t)n_outs);
    for (int i = 0; i < n_outs; i++) {
        memset(&outs[(size_t)i], 0, sizeof(PtReplicatedBuffer));
        out_ptrs[(size_t)i] = &outs[(size_t)i];
    }

    auto run_once = [&]() -> double {
        double t0 = pt_seconds();
        PtStatus est = pt_execute_replicated(exec, (size_t)n_local, (size_t)n_args, arg_ptrs.data(),
                                             (size_t)n_outs, out_ptrs.data(), nullptr, 0,
                                             nullptr, 0, 0, nullptr);
        double dt = (pt_seconds() - t0) * 1000.0;
        for (int i = 0; i < n_outs; i++) pt_replicated_destroy(&outs[(size_t)i]);
        if (est != PT_OK) return -1.0;
        return dt;
    };

    bool ok = true;
    for (int i = 0; i < warmup_iters; i++) {
        if (run_once() < 0.0) {
            if (node_id == 0) fprintf(stderr, "[so3] %-44s EXEC_FAIL: %s\n", label, pt_log());
            ok = false;
            break;
        }
    }
    std::vector<double> times;
    if (ok) {
        for (int i = 0; i < bench_iters; i++) {
            double dt = run_once();
            if (dt < 0.0) {
                if (node_id == 0) fprintf(stderr, "[so3] %-44s EXEC_FAIL: %s\n", label, pt_log());
                ok = false;
                break;
            }
            times.push_back(dt);
        }
    }
    if (ok && node_id == 0) {
        std::sort(times.begin(), times.end());
        double med = times[times.size() / 2];
        double min_t = times.front();
        double per_us = (med * 1000.0) / scale_layers_div;
        double proj_ms = (med / scale_layers_div) * project_layers;
        fprintf(stderr,
                "[so3] %-44s c=%4.2fs | med=%7.3f ms (min=%6.3f) | %6.1f us/L | x%.0fL=%6.3f ms | tmp=%5.1f MB\n",
                label, csec, med, min_t, per_us, project_layers, proj_ms,
                (double)ms.temp_bytes / (1024.0 * 1024.0));
        fflush(stderr);
    }
    for (int a = 0; a < n_args; a++) pt_replicated_destroy(&bufs[(size_t)a]);
    pt_executable_destroy(exec);
    return ok;
}

/* R1: Zero-Copy Unrolled chlo.ragged_dot (NO dynamic_slice! Separate 3D args per layer!)
   Tests BOTH BF16 and DIRECT mixed-precision / FP8 ragged_dot! */
static std::string emit_unrolled_ragged_dot(
    int tp, int M, int E, int BK, int moe_loc, int H,
    const char *xdt, const char *wdt, bool with_ar
) {
    std::ostringstream os;
    os << "module @rag_unroll attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = " << tp << " : i32} {\n";
    os << "  func.func @main(\n";
    os << "      %x0: tensor<" << BK << "x" << H << "xbf16>,\n";
    os << "      %gs: tensor<" << M << "x" << E << "xi32>";
    for (int l = 0; l < M; l++) {
        os << ",\n      %wu" << l << ": tensor<" << E << "x" << H << "x" << moe_loc << "x" << wdt << "> {mhlo.layout_mode = \"auto\"}";
        os << ",\n      %wd" << l << ": tensor<" << E << "x" << moe_loc << "x" << H << "x" << wdt << "> {mhlo.layout_mode = \"auto\"}";
    }
    os << ") -> tensor<" << BK << "x" << H << "xbf16> {\n";
    os << "    %zf = stablehlo.constant dense<0.0> : tensor<" << BK << "x" << moe_loc << "xf32>\n";
    std::string cur = "%x0";
    for (int l = 0; l < M; l++) {
        os << "    %g2_" << l << " = \"stablehlo.slice\"(%gs) {start_indices = array<i64: " << l << ", 0>, limit_indices = array<i64: " << (l + 1) << ", " << E << ">, strides = array<i64: 1, 1>} : (tensor<" << M << "x" << E << "xi32>) -> tensor<1x" << E << "xi32>\n";
        os << "    %g_" << l << " = stablehlo.reshape %g2_" << l << " : (tensor<1x" << E << "xi32>) -> tensor<" << E << "xi32>\n";
        std::string xin = cur;
        if (strcmp(xdt, "bf16") != 0) {
            os << "    %xc_" << l << " = stablehlo.convert " << cur << " : (tensor<" << BK << "x" << H << "xbf16>) -> tensor<" << BK << "x" << H << "x" << xdt << ">\n";
            xin = "%xc_" + std::to_string(l);
        }
        os << "    %u_" << l << " = \"chlo.ragged_dot\"(" << xin << ", %wu" << l << ", %g_" << l << ") {ragged_dot_dimension_numbers = #chlo.ragged_dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1], lhs_ragged_dimensions = [0], rhs_group_dimensions = [0]>} : (tensor<" << BK << "x" << H << "x" << xdt << ">, tensor<" << E << "x" << H << "x" << moe_loc << "x" << wdt << ">, tensor<" << E << "xi32>) -> tensor<" << BK << "x" << moe_loc << "xf32>\n";
        os << "    %up_" << l << " = stablehlo.maximum %u_" << l << ", %zf : tensor<" << BK << "x" << moe_loc << "xf32>\n";
        os << "    %uq_" << l << " = stablehlo.multiply %up_" << l << ", %up_" << l << " : tensor<" << BK << "x" << moe_loc << "xf32>\n";
        os << "    %ub_" << l << " = stablehlo.convert %uq_" << l << " : (tensor<" << BK << "x" << moe_loc << "xf32>) -> tensor<" << BK << "x" << moe_loc << "x" << xdt << ">\n";
        os << "    %d_" << l << " = \"chlo.ragged_dot\"(%ub_" << l << ", %wd" << l << ", %g_" << l << ") {ragged_dot_dimension_numbers = #chlo.ragged_dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1], lhs_ragged_dimensions = [0], rhs_group_dimensions = [0]>} : (tensor<" << BK << "x" << moe_loc << "x" << xdt << ">, tensor<" << E << "x" << moe_loc << "x" << H << "x" << wdt << ">, tensor<" << E << "xi32>) -> tensor<" << BK << "x" << H << "xf32>\n";
        os << "    %db_" << l << " = stablehlo.convert %d_" << l << " : (tensor<" << BK << "x" << H << "xf32>) -> tensor<" << BK << "x" << H << "xbf16>\n";
        if (with_ar && tp > 1) {
            os << "    %dr_" << l << " = \"stablehlo.all_reduce\"(%db_" << l << ") ({\n";
            os << "    ^bb0(%la: tensor<bf16>, %rv: tensor<bf16>):\n";
            os << "      %s = stablehlo.add %la, %rv : tensor<bf16>\n";
            os << "      stablehlo.return %s : tensor<bf16>\n";
            os << "    }) {" << make_group_str(tp, tp) << "} : (tensor<" << BK << "x" << H << "xbf16>) -> tensor<" << BK << "x" << H << "xbf16>\n";
            os << "    %nx_" << l << " = stablehlo.add " << cur << ", %dr_" << l << " : tensor<" << BK << "x" << H << "xbf16>\n";
        } else {
            os << "    %nx_" << l << " = stablehlo.add " << cur << ", %db_" << l << " : tensor<" << BK << "x" << H << "xbf16>\n";
        }
        cur = "%nx_" + std::to_string(l);
    }
    os << "    return " << cur << " : tensor<" << BK << "x" << H << "xbf16>\n";
    os << "  }\n}\n";
    return os.str();
}

/* R2: Flat 3D [M*E, K, N] chlo.ragged_dot inside a single while loop (ZERO dynamic_slice of 256 experts!)
   Wait: group_sizes has M*E entries (only 45 nonzero in layer mi!) — does ragged_dot skip zero-size groups in O(1)?! */
static std::string emit_flat_ragged_dot(
    int tp, int M, int E, int BK, int moe_loc, int H,
    const char *xdt, const char *wdt, bool with_ar
) {
    int ME = M * E;
    std::ostringstream os;
    os << "module @rag_flat attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = " << tp << " : i32} {\n";
    os << "  func.func @main(\n";
    os << "      %x0: tensor<" << BK << "x" << H << "xbf16>,\n";
    os << "      %gs: tensor<" << M << "x" << ME << "xi32>,\n";
    os << "      %wup: tensor<" << ME << "x" << H << "x" << moe_loc << "x" << wdt << "> {mhlo.layout_mode = \"auto\"},\n";
    os << "      %wdn: tensor<" << ME << "x" << moe_loc << "x" << H << "x" << wdt << "> {mhlo.layout_mode = \"auto\"}) -> tensor<" << BK << "x" << H << "xbf16> {\n";
    os << "    %z0 = stablehlo.constant dense<0> : tensor<i32>\n";
    os << "    %c1 = stablehlo.constant dense<1> : tensor<i32>\n";
    os << "    %cM = stablehlo.constant dense<" << M << "> : tensor<i32>\n";
    os << "    %lp:2 = \"stablehlo.while\"(%z0, %x0) ({\n";
    os << "    ^bb0(%ci: tensor<i32>, %ca: tensor<" << BK << "x" << H << "xbf16>):\n";
    os << "      %cnd = \"stablehlo.compare\"(%ci, %cM) {comparison_direction = #stablehlo<comparison_direction LT>, compare_type = #stablehlo<comparison_type SIGNED>} : (tensor<i32>, tensor<i32>) -> tensor<i1>\n";
    os << "      stablehlo.return %cnd : tensor<i1>\n";
    os << "    }, {\n";
    os << "    ^bb0(%mi: tensor<i32>, %ba: tensor<" << BK << "x" << H << "xbf16>):\n";
    os << "      %g2 = stablehlo.dynamic_slice %gs, %mi, %z0, sizes = [1, " << ME << "] : (tensor<" << M << "x" << ME << "xi32>, tensor<i32>, tensor<i32>) -> tensor<1x" << ME << "xi32>\n";
    os << "      %g1 = stablehlo.reshape %g2 : (tensor<1x" << ME << "xi32>) -> tensor<" << ME << "xi32>\n";
    std::string xin = "%ba";
    if (strcmp(xdt, "bf16") != 0) {
        os << "      %xc = stablehlo.convert %ba : (tensor<" << BK << "x" << H << "xbf16>) -> tensor<" << BK << "x" << H << "x" << xdt << ">\n";
        xin = "%xc";
    }
    os << "      %u = \"chlo.ragged_dot\"(" << xin << ", %wup, %g1) {ragged_dot_dimension_numbers = #chlo.ragged_dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1], lhs_ragged_dimensions = [0], rhs_group_dimensions = [0]>} : (tensor<" << BK << "x" << H << "x" << xdt << ">, tensor<" << ME << "x" << H << "x" << moe_loc << "x" << wdt << ">, tensor<" << ME << "xi32>) -> tensor<" << BK << "x" << moe_loc << "xf32>\n";
    os << "      %zf = stablehlo.constant dense<0.0> : tensor<" << BK << "x" << moe_loc << "xf32>\n";
    os << "      %up = stablehlo.maximum %u, %zf : tensor<" << BK << "x" << moe_loc << "xf32>\n";
    os << "      %uq = stablehlo.multiply %up, %up : tensor<" << BK << "x" << moe_loc << "xf32>\n";
    os << "      %ub = stablehlo.convert %uq : (tensor<" << BK << "x" << moe_loc << "xf32>) -> tensor<" << BK << "x" << moe_loc << "x" << xdt << ">\n";
    os << "      %d = \"chlo.ragged_dot\"(%ub, %wdn, %g1) {ragged_dot_dimension_numbers = #chlo.ragged_dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1], lhs_ragged_dimensions = [0], rhs_group_dimensions = [0]>} : (tensor<" << BK << "x" << moe_loc << "x" << xdt << ">, tensor<" << ME << "x" << moe_loc << "x" << H << "x" << wdt << ">, tensor<" << ME << "xi32>) -> tensor<" << BK << "x" << H << "xf32>\n";
    os << "      %db = stablehlo.convert %d : (tensor<" << BK << "x" << H << "xf32>) -> tensor<" << BK << "x" << H << "xbf16>\n";
    if (with_ar && tp > 1) {
        os << "      %dr = \"stablehlo.all_reduce\"(%db) ({\n";
        os << "      ^bb0(%la: tensor<bf16>, %rv: tensor<bf16>):\n";
        os << "        %s = stablehlo.add %la, %rv : tensor<bf16>\n";
        os << "        stablehlo.return %s : tensor<bf16>\n";
        os << "      }) {" << make_group_str(tp, tp) << "} : (tensor<" << BK << "x" << H << "xbf16>) -> tensor<" << BK << "x" << H << "xbf16>\n";
        os << "      %na = stablehlo.add %ba, %dr : tensor<" << BK << "x" << H << "xbf16>\n";
    } else {
        os << "      %na = stablehlo.add %ba, %db : tensor<" << BK << "x" << H << "xbf16>\n";
    }
    os << "      %ni = stablehlo.add %mi, %c1 : tensor<i32>\n";
    os << "      stablehlo.return %ni, %na : tensor<i32>, tensor<" << BK << "x" << H << "xbf16>\n";
    os << "    }) : (tensor<i32>, tensor<" << BK << "x" << H << "xbf16>) -> (tensor<i32>, tensor<" << BK << "x" << H << "xbf16>)\n";
    os << "    return %lp#1 : tensor<" << BK << "x" << H << "xbf16>\n";
    os << "  }\n}\n";
    return os.str();
}

/* R3: Straight-line NN (NO stablehlo.if! NO inner while!) EP=256 / TP2xEP256 / TP4xEP256!
   Measures true peak HBM BW of 1 expert in f8E5M2 vs BF16 vs s8 with NN [M, K, N] layout! */
static std::string emit_straight_ep_nn(
    int tp, int M, int B, int ml, int H,
    const char *wdt, bool direct_dot, bool with_ar, int ar_grp
) {
    bool is_bf16 = (strcmp(wdt, "bf16") == 0);
    std::ostringstream os;
    os << "module @ep_nn attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = " << tp << " : i32} {\n";
    os << "  func.func @main(\n";
    os << "      %x0: tensor<" << B << "x" << H << "xbf16>,\n";
    os << "      %wup: tensor<" << M << "x" << H << "x" << ml << "x" << wdt << "> {mhlo.layout_mode = \"auto\"},\n";
    os << "      %wdn: tensor<" << M << "x" << ml << "x" << H << "x" << wdt << "> {mhlo.layout_mode = \"auto\"}) -> tensor<" << B << "x" << H << "xbf16> {\n";
    os << "    %z0 = stablehlo.constant dense<0> : tensor<i32>\n";
    os << "    %c1 = stablehlo.constant dense<1> : tensor<i32>\n";
    os << "    %cM = stablehlo.constant dense<" << M << "> : tensor<i32>\n";
    os << "    %lp:2 = \"stablehlo.while\"(%z0, %x0) ({\n";
    os << "    ^bb0(%ci: tensor<i32>, %ca: tensor<" << B << "x" << H << "xbf16>):\n";
    os << "      %cnd = \"stablehlo.compare\"(%ci, %cM) {comparison_direction = #stablehlo<comparison_direction LT>, compare_type = #stablehlo<comparison_type SIGNED>} : (tensor<i32>, tensor<i32>) -> tensor<i1>\n";
    os << "      stablehlo.return %cnd : tensor<i1>\n";
    os << "    }, {\n";
    os << "    ^bb0(%mi: tensor<i32>, %ba: tensor<" << B << "x" << H << "xbf16>):\n";
    os << "      %u3 = stablehlo.dynamic_slice %wup, %mi, %z0, %z0, sizes = [1, " << H << ", " << ml << "] : (tensor<" << M << "x" << H << "x" << ml << "x" << wdt << ">, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x" << H << "x" << ml << "x" << wdt << ">\n";
    os << "      %u2 = stablehlo.reshape %u3 : (tensor<1x" << H << "x" << ml << "x" << wdt << ">) -> tensor<" << H << "x" << ml << "x" << wdt << ">\n";
    if (!is_bf16 && !direct_dot) {
        os << "      %uw = stablehlo.convert %u2 : (tensor<" << H << "x" << ml << "x" << wdt << ">) -> tensor<" << H << "x" << ml << "xbf16>\n";
        os << "      %u = stablehlo.dot_general %ba, %uw, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<" << B << "x" << H << "xbf16>, tensor<" << H << "x" << ml << "xbf16>) -> tensor<" << B << "x" << ml << "xf32>\n";
    } else {
        os << "      %u = stablehlo.dot_general %ba, %u2, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<" << B << "x" << H << "xbf16>, tensor<" << H << "x" << ml << "x" << wdt << ">) -> tensor<" << B << "x" << ml << "xf32>\n";
    }
    os << "      %zf = stablehlo.constant dense<0.0> : tensor<" << B << "x" << ml << "xf32>\n";
    os << "      %up = stablehlo.maximum %u, %zf : tensor<" << B << "x" << ml << "xf32>\n";
    os << "      %uq = stablehlo.multiply %up, %up : tensor<" << B << "x" << ml << "xf32>\n";
    os << "      %ub = stablehlo.convert %uq : (tensor<" << B << "x" << ml << "xf32>) -> tensor<" << B << "x" << ml << "xbf16>\n";
    os << "      %d3 = stablehlo.dynamic_slice %wdn, %mi, %z0, %z0, sizes = [1, " << ml << ", " << H << "] : (tensor<" << M << "x" << ml << "x" << H << "x" << wdt << ">, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x" << ml << "x" << H << "x" << wdt << ">\n";
    os << "      %d2 = stablehlo.reshape %d3 : (tensor<1x" << ml << "x" << H << "x" << wdt << ">) -> tensor<" << ml << "x" << H << "x" << wdt << ">\n";
    if (!is_bf16 && !direct_dot) {
        os << "      %dw = stablehlo.convert %d2 : (tensor<" << ml << "x" << H << "x" << wdt << ">) -> tensor<" << ml << "x" << H << "xbf16>\n";
        os << "      %d = stablehlo.dot_general %ub, %dw, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<" << B << "x" << ml << "xbf16>, tensor<" << ml << "x" << H << "xbf16>) -> tensor<" << B << "x" << H << "xf32>\n";
    } else {
        os << "      %d = stablehlo.dot_general %ub, %d2, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<" << B << "x" << ml << "xbf16>, tensor<" << ml << "x" << H << "x" << wdt << ">) -> tensor<" << B << "x" << H << "xf32>\n";
    }
    os << "      %db = stablehlo.convert %d : (tensor<" << B << "x" << H << "xf32>) -> tensor<" << B << "x" << H << "xbf16>\n";
    if (with_ar && ar_grp > 1) {
        os << "      %dr = \"stablehlo.all_reduce\"(%db) ({\n";
        os << "      ^bb0(%la: tensor<bf16>, %rv: tensor<bf16>):\n";
        os << "        %s = stablehlo.add %la, %rv : tensor<bf16>\n";
        os << "        stablehlo.return %s : tensor<bf16>\n";
        os << "      }) {" << make_group_str(tp, ar_grp) << "} : (tensor<" << B << "x" << H << "xbf16>) -> tensor<" << B << "x" << H << "xbf16>\n";
        os << "      %na = stablehlo.add %ba, %dr : tensor<" << B << "x" << H << "xbf16>\n";
    } else {
        os << "      %na = stablehlo.add %ba, %db : tensor<" << B << "x" << H << "xbf16>\n";
    }
    os << "      %ni = stablehlo.add %mi, %c1 : tensor<i32>\n";
    os << "      stablehlo.return %ni, %na : tensor<i32>, tensor<" << B << "x" << H << "xbf16>\n";
    os << "    }) : (tensor<i32>, tensor<" << B << "x" << H << "xbf16>) -> (tensor<i32>, tensor<" << B << "x" << H << "xbf16>)\n";
    os << "    return %lp#1 : tensor<" << B << "x" << H << "xbf16>\n";
    os << "  }\n}\n";
    return os.str();
}

int main(int argc, char **argv) {
    PtDistributedConfig dcfg;
    dcfg.node_id = 0; dcfg.num_nodes = 1; dcfg.coord_host = "127.0.0.1"; dcfg.coord_port = 29500;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--node-id") && i + 1 < argc) dcfg.node_id = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--num-nodes") && i + 1 < argc) dcfg.num_nodes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--coord-host") && i + 1 < argc) dcfg.coord_host = argv[++i];
        else if (!strcmp(argv[i], "--coord-port") && i + 1 < argc) dcfg.coord_port = atoi(argv[++i]);
    }
    PtDeviceInfo info;
    memset(&info, 0, sizeof(info));
    if (pt_open_distributed(&dcfg, &info) != PT_OK) {
        fprintf(stderr, "pt_open_distributed failed: %s\n", pt_log());
        return 1;
    }
    int tp = info.num_devices, n_local = info.num_addressable_devices, nid = dcfg.node_id;
    if (nid == 0) {
        fprintf(stderr, "[so3] opened %s | global=%d local=%d hbm=%.2f GiB\n",
                info.device_kind, tp, n_local, (double)info.hbm_allocatable_bytes / (1024.0 * 1024.0 * 1024.0));
        fflush(stderr);
    }
    const int H = 8192, E = 256;
    std::vector<uint16_t> x256((size_t)256 * H, 0x3c00);

    /* R1: Zero-Copy Unrolled chlo.ragged_dot (8 layers, NO dynamic_slice!) in BF16 & direct f8E5M2! */
    if (4096 % tp == 0) {
        int M = 8, moe_loc = 4096 / tp; /* 64 at TP=64 */
        /* B=8 -> BK=64 (45 unique), B=32 -> BK=256 (145 unique) */
        std::vector<int32_t> gs8((size_t)M * E, 0), gs32((size_t)M * E, 0);
        for (int l = 0; l < M; l++) {
            for (int u = 0; u < 45; u++) gs8[(size_t)l * E + ((l * 7 + u * 5) % E)] += 1;
            for (int u = 0; u < 19; u++) gs8[(size_t)l * E + ((l * 7 + u * 5) % E)] += 1;
            for (int u = 0; u < 145; u++) gs32[(size_t)l * E + ((l * 7 + u * 11) % E)] += 1;
            for (int u = 0; u < 111; u++) gs32[(size_t)l * E + ((l * 7 + u * 11) % E)] += 1;
        }
        /* BF16 */
        {
            std::vector<uint16_t> w1((size_t)E * H * moe_loc, 0x3c00);
            std::vector<HostArgSpec> sp8 = {{x256.data(), PJRT_Buffer_Type_BF16, {64, H}, false},
                                            {gs8.data(), PJRT_Buffer_Type_S32, {M, E}, false}};
            std::vector<HostArgSpec> sp32 = {{x256.data(), PJRT_Buffer_Type_BF16, {256, H}, false},
                                             {gs32.data(), PJRT_Buffer_Type_S32, {M, E}, false}};
            for (int l = 0; l < M; l++) {
                sp8.push_back({w1.data(), PJRT_Buffer_Type_BF16, {E, H, moe_loc}, true});
                sp8.push_back({w1.data(), PJRT_Buffer_Type_BF16, {E, moe_loc, H}, true});
                sp32.push_back({w1.data(), PJRT_Buffer_Type_BF16, {E, H, moe_loc}, true});
                sp32.push_back({w1.data(), PJRT_Buffer_Type_BF16, {E, moe_loc, H}, true});
            }
            bench_mlir_specs("R1a TP64 ZC-ragged BF16 B=8 (noAR)", tp, nid, n_local, emit_unrolled_ragged_dot(tp, M, E, 64, moe_loc, H, "bf16", "bf16", false), sp8, 1, 2, 5, (double)M, 63.0);
            bench_mlir_specs("R1b TP64 ZC-ragged BF16 B=8 (+AR64)", tp, nid, n_local, emit_unrolled_ragged_dot(tp, M, E, 64, moe_loc, H, "bf16", "bf16", true), sp8, 1, 2, 5, (double)M, 63.0);
            bench_mlir_specs("R1c TP64 ZC-ragged BF16 B=32 (+AR64)", tp, nid, n_local, emit_unrolled_ragged_dot(tp, M, E, 256, moe_loc, H, "bf16", "bf16", true), sp32, 1, 2, 5, (double)M, 63.0);
        }
        /* Direct f8E5M2 (mixed bf16 x f8E5M2 AND f8E5M2 x f8E5M2!) */
        {
            std::vector<uint8_t> w8((size_t)E * H * moe_loc, 0x3c);
            std::vector<HostArgSpec> sp8 = {{x256.data(), PJRT_Buffer_Type_BF16, {64, H}, false},
                                            {gs8.data(), PJRT_Buffer_Type_S32, {M, E}, false}};
            for (int l = 0; l < M; l++) {
                sp8.push_back({w8.data(), PJRT_Buffer_Type_F8E5M2, {E, H, moe_loc}, true});
                sp8.push_back({w8.data(), PJRT_Buffer_Type_F8E5M2, {E, moe_loc, H}, true});
            }
            bench_mlir_specs("R1d TP64 ZC-ragged bf16xf8E5M2 B=8 (+AR)", tp, nid, n_local, emit_unrolled_ragged_dot(tp, M, E, 64, moe_loc, H, "bf16", "f8E5M2", true), sp8, 1, 2, 5, (double)M, 63.0);
            bench_mlir_specs("R1e TP64 ZC-ragged f8xf8 B=8 (+AR)", tp, nid, n_local, emit_unrolled_ragged_dot(tp, M, E, 64, moe_loc, H, "f8E5M2", "f8E5M2", true), sp8, 1, 2, 5, (double)M, 63.0);
        }
        /* R2: Flat 3D [M*E, H, moe_loc] single while loop ragged_dot! */
        {
            int ME = M * E;
            std::vector<int32_t> fgs((size_t)M * ME, 0);
            for (int l = 0; l < M; l++) {
                for (int u = 0; u < 45; u++) fgs[(size_t)l * ME + l * E + ((l * 7 + u * 5) % E)] += 1;
                for (int u = 0; u < 19; u++) fgs[(size_t)l * ME + l * E + ((l * 7 + u * 5) % E)] += 1;
            }
            std::vector<uint16_t> wf((size_t)ME * H * moe_loc, 0x3c00);
            bench_mlir_specs("R2a TP64 flat-3D ragged BF16 B=8 (+AR)", tp, nid, n_local, emit_flat_ragged_dot(tp, M, E, 64, moe_loc, H, "bf16", "bf16", true),
                             {{x256.data(), PJRT_Buffer_Type_BF16, {64, H}, false},
                              {fgs.data(), PJRT_Buffer_Type_S32, {M, ME}, false},
                              {wf.data(), PJRT_Buffer_Type_BF16, {ME, H, moe_loc}, true},
                              {wf.data(), PJRT_Buffer_Type_BF16, {ME, moe_loc, H}, true}},
                             1, 2, 5, (double)M, 63.0);
        }
    }

    /* R3: Straight-line NN (NO if, NO inner while) for ml=4096 (EP256), ml=2048 (TP2xEP256), ml=1024 (TP4xEP256)! */
    {
        int M = 16;
        /* ml = 4096 (EP=256: 1 expert/core) */
        {
            int ml = 4096;
            std::vector<uint8_t> wf8((size_t)M * H * ml, 0x3c);
            bench_mlir_specs("R3a EP256-NN f8E5M2->bf16 B=8 (noAR)", tp, nid, n_local, emit_straight_ep_nn(tp, M, 8, ml, H, "f8E5M2", false, false, 1),
                             {{x256.data(), PJRT_Buffer_Type_BF16, {8, H}, false},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, H, ml}, true},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, ml, H}, true}},
                             1, 2, 5, (double)M, 63.0);
            bench_mlir_specs("R3b EP256-NN bf16xf8-direct B=8 (noAR)", tp, nid, n_local, emit_straight_ep_nn(tp, M, 8, ml, H, "f8E5M2", true, false, 1),
                             {{x256.data(), PJRT_Buffer_Type_BF16, {8, H}, false},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, H, ml}, true},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, ml, H}, true}},
                             1, 2, 5, (double)M, 63.0);
            bench_mlir_specs("R3c EP256-NN f8E5M2->bf16 B=32 (+AR64)", tp, nid, n_local, emit_straight_ep_nn(tp, M, 32, ml, H, "f8E5M2", false, true, tp),
                             {{x256.data(), PJRT_Buffer_Type_BF16, {32, H}, false},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, H, ml}, true},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, ml, H}, true}},
                             1, 2, 5, (double)M, 63.0);
            bench_mlir_specs("R3d EP256-NN f8E5M2->bf16 B=64 (+AR64)", tp, nid, n_local, emit_straight_ep_nn(tp, M, 64, ml, H, "f8E5M2", false, true, tp),
                             {{x256.data(), PJRT_Buffer_Type_BF16, {64, H}, false},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, H, ml}, true},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, ml, H}, true}},
                             1, 2, 5, (double)M, 63.0);
            std::vector<uint16_t> wbf((size_t)M * H * ml, 0x3c00);
            bench_mlir_specs("R3e EP256-NN BF16 B=32 (noAR)", tp, nid, n_local, emit_straight_ep_nn(tp, M, 32, ml, H, "bf16", true, false, 1),
                             {{x256.data(), PJRT_Buffer_Type_BF16, {32, H}, false},
                              {wbf.data(), PJRT_Buffer_Type_BF16, {M, H, ml}, true},
                              {wbf.data(), PJRT_Buffer_Type_BF16, {M, ml, H}, true}},
                             1, 2, 5, (double)M, 63.0);
        }
        /* ml = 2048 (TP2xEP256: 33.5 MB/expert!) & ml = 1024 (TP4xEP256: 16.8 MB/expert!) */
        for (int ml : {2048, 1024}) {
            std::vector<uint8_t> wf8((size_t)M * H * ml, 0x3c);
            char lb1[64], lb2[64];
            snprintf(lb1, sizeof(lb1), "R3f ml=%d-NN f8->bf16 B=32 (noAR)", ml);
            snprintf(lb2, sizeof(lb2), "R3g ml=%d-NN f8->bf16 B=32 (+AR64)", ml);
            bench_mlir_specs(lb1, tp, nid, n_local, emit_straight_ep_nn(tp, M, 32, ml, H, "f8E5M2", false, false, 1),
                             {{x256.data(), PJRT_Buffer_Type_BF16, {32, H}, false},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, H, ml}, true},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, ml, H}, true}},
                             1, 2, 5, (double)M, 63.0);
            bench_mlir_specs(lb2, tp, nid, n_local, emit_straight_ep_nn(tp, M, 32, ml, H, "f8E5M2", false, true, tp),
                             {{x256.data(), PJRT_Buffer_Type_BF16, {32, H}, false},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, H, ml}, true},
                              {wf8.data(), PJRT_Buffer_Type_F8E5M2, {M, ml, H}, true}},
                             1, 2, 5, (double)M, 63.0);
        }
    }

    pt_close();
    return 0;
}
