/* Firm reason: 5 (zero-Python C++14 Ironwood TPU7x StableHLO / PJRT driver for perplexity-ai/pplx-decider-v1.3 and pplx-decider-flash-v1.3 linking #authority pplx-decider-admit.coax + pplx-decider-graph.coax). */
#include "pplx-decider-tpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void print_usage(const char *prog) {
    std::fprintf(stderr,
        "Usage: %s [--kind 27b|4b] [--sharding dp2|tp2] [--seq N] [--locate] "
        "[--hbm-mib N] [--topo cand_binary|line_7class|line_4class|cls_3class] "
        "[--emit-mlir OUT.mlir | --verify-plan]\n", prog);
}

int main(int argc, char **argv) {
    uint8_t kind = 0;      /* 0=27B, 1=4B Flash */
    uint8_t sharding = 1;  /* 0=dp2, 1=tp2 */
    int64_t seq_len = 16384;
    int64_t hbm_mib = 96972; /* Ironwood tpu7x-standard-1t per-core HBM3E (94.7 GiB) */
    bool enable_locate = false;
    bool explicit_locate = false;
    int topo = -1;
    const char *emit_path = nullptr;
    bool verify_plan = false;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--kind") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            kind = (std::strcmp(v, "4b") == 0 || std::strcmp(v, "flash") == 0) ? 1 : 0;
        } else if (std::strcmp(argv[i], "--sharding") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            sharding = (std::strcmp(v, "dp2") == 0) ? 0 : 1;
        } else if (std::strcmp(argv[i], "--seq") == 0 && i + 1 < argc) {
            seq_len = std::strtoll(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--hbm-mib") == 0 && i + 1 < argc) {
            hbm_mib = std::strtoll(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--locate") == 0) {
            enable_locate = true;
            explicit_locate = true;
        } else if (std::strcmp(argv[i], "--topo") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (std::strcmp(v, "cand_binary") == 0) topo = 0;
            else if (std::strcmp(v, "line_7class") == 0) topo = 1;
            else if (std::strcmp(v, "line_4class") == 0) topo = 2;
            else if (std::strcmp(v, "cls_3class") == 0) topo = 3;
            else { print_usage(argv[0]); return 2; }
        } else if (std::strcmp(argv[i], "--emit-mlir") == 0 && i + 1 < argc) {
            emit_path = argv[++i];
        } else if (std::strcmp(argv[i], "--verify-plan") == 0) {
            verify_plan = true;
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

    if (topo >= 0 && !explicit_locate) {
        enable_locate = tpu_pplx_topo_uses_locate((uint8_t)topo);
    }

    coax_t_TpuPplxCfg cfg = tpu_pplx_default_cfg(kind, sharding, seq_len, enable_locate);
    coax_t_TpuPplxPlan plan = tpu_pplx_admit(cfg, hbm_mib);
    if (plan.status != COAX_TpuPplxAdmitStatus_ok) {
        std::fprintf(stderr, "pplx-decider-tpu: admission refused (status=%u, total_mib=%lld, hbm_mib=%lld)\n",
                     (unsigned)plan.status, (long long)plan.total_mib_per_core, (long long)hbm_mib);
        return 1;
    }

    coax_t_PplxTarget target = pplx_target(kind, plan.bucket_len);
    std::printf("{\"ok\":true,\"model\":\"%.*s\",\"sharding\":\"%s\",\"tp_ways\":%lld,\"dp_ways\":%lld,"
                "\"bucket_len\":%lld,\"enable_locate\":%s,\"backbone_mib_per_core\":%lld,"
                "\"locate_mib_per_core\":%lld,\"act_mib_per_core\":%lld,\"total_mib_per_core\":%lld,"
                "\"free_mib_per_core\":%lld,\"can_cohost_zealot_96m\":%s,\"can_cohost_zealot_350m\":%s}\n",
                (int)target.origin.count, target.origin.data,
                plan.tp_ways == 2 ? "tp2" : "dp2",
                (long long)plan.tp_ways, (long long)plan.dp_ways,
                (long long)plan.bucket_len, enable_locate ? "true" : "false",
                (long long)plan.backbone_mib_per_core, (long long)plan.locate_mib_per_core,
                (long long)plan.act_mib_per_core, (long long)plan.total_mib_per_core,
                (long long)plan.free_mib_per_core,
                plan.can_cohost_zealot_96m ? "true" : "false",
                plan.can_cohost_zealot_350m ? "true" : "false");

    if (emit_path || verify_plan) {
        std::vector<uint8_t> buf(65536);
        coax_v_u8 ov = { buf.data(), (int64_t)buf.size() };
        coax_t_TpuPplxEmitResult er = tpu_pplx_emit_module(ov, cfg, hbm_mib);
        if (er.status != COAX_TpuPplxEmitStatus_ok) {
            std::fprintf(stderr, "pplx-decider-tpu: StableHLO emission failed (status=%u)\n", (unsigned)er.status);
            return 1;
        }
        if (emit_path) {
            FILE *f = std::fopen(emit_path, "wb");
            if (!f) { std::fprintf(stderr, "cannot open %s\n", emit_path); return 1; }
            std::fwrite(buf.data(), 1, (size_t)er.written, f);
            std::fclose(f);
            std::fprintf(stderr, "pplx-decider-tpu: wrote %lld bytes StableHLO MLIR to %s\n",
                         (long long)er.written, emit_path);
        }
    }
    return 0;
}
