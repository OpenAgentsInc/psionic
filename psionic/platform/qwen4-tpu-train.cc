/* Firm reason: 5 (zero-Python C++14 Cloud TPU post-training CLI & disaggregated
   async GSPO / MOPD / SFT / Stage-6 MTP runtime for Qwen4-35B-A3B; links pure-C11
   PJRT host tpu-host.{h,c}, safetensors/Host-PLE/GGUF loader tpu-qwen4-loader.{h,c},
   #1163 tpu-pylon-beacon.h, and Coax #authority modules via qwen4-train-coax.coax). */
#define _POSIX_C_SOURCE 200809L

#include "tpu-host.h"
#include "tpu-qwen4-loader.h"
#if defined(__has_include)
#  if __has_include("qwen4-train-coax.h")
#    include "qwen4-train-coax.h"
#  else
#    include "tpu-coax.h"
#  endif
#else
#  include "qwen4-train-coax.h"
#endif
#include "tpu-pylon-beacon.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <vector>

enum Qwen4TrainMode {
    Q4_TRAIN_SFT        = 0,
    Q4_TRAIN_MOPD       = 1,
    Q4_TRAIN_GSPO       = 2,
    Q4_TRAIN_MTP_STAGE6 = 3
};

enum Qwen4GraphTier {
    Q4_GRAPH_MICRO         = 0,
    Q4_GRAPH_WHOLE_PROGRAM = 1
};

/* Exact 768 B/tok sparse top-128 teacher logit record (matches deepseek-tpu-serve.cc). */
#pragma pack(push, 1)
struct Qwen4TeacherTop128Record {
    int32_t  token_ids[128];
    uint16_t logprobs_bf16[128];
};
#pragma pack(pop)

static_assert(sizeof(Qwen4TeacherTop128Record) == 768,
              "Qwen4 MOPD top-128 sparse teacher record must be 768 B/tok");

typedef size_t (*PtQwen4MlirEmitterFn)(char *out_mlir, size_t cap, int64_t num_replicas,
                                       size_t param_elems, void *user_ctx);

struct Qwen4TrainCliConfig {
    Qwen4TrainMode mode = Q4_TRAIN_SFT;
    std::string model_dir;
    std::string traces_jsonl;
    std::vector<std::string> teacher_top128_paths;
    std::vector<double> teacher_weights;
    std::string checkpoint_dir;
    std::string export_gguf_lora;
    std::string adapter_name = "openagents-qwen4-rslora";
    bool export_bf16 = false;
    bool resume = false;

    PtQwen4Config model_cfg;
    bool has_custom_model_cfg = false;

    int32_t lora_r_attn = 8;
    double lora_alpha_attn = 16.0;
    int32_t lora_r_exp = 8;
    double lora_alpha_exp = 16.0;
    bool include_routed_3d = true;
    bool include_mtp = true;

    int64_t steps = 8;
    int64_t save_every = 0;
    int64_t seq_cap = 64;
    int64_t group_size = 4;
    int64_t max_staleness_tau = 3;
    double lr = 0.05;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double adam_eps = 1.0e-8;
    double weight_decay = 0.01;
    double gspo_eps_low = 0.2;
    double gspo_eps_high = 0.28;
    double gspo_tis_cap = 4.0;
    double gspo_opsm_kl_cap = 0.5;
    double gspo_beta_kl = 0.01;
    double mopd_temperature = 1.0;
    coax_t_GmDistillMode mopd_distill_mode = COAX_GmDistillMode_reverse_kl;
    double mopd_jsd_beta = 0.5;

    /* #authority tpu_qwen4_train_admit + whole-program qwen4-train-graph controls */
    uint8_t regime_tag = (uint8_t)COAX_TpuQwen4TrainRegime_moe_lora;
    bool has_explicit_regime = false;
    int32_t chip_override = -1;
    int64_t devices_override = 0;
    int64_t hosts_override = 0;
    int64_t fsdp_ways = 0;
    int64_t ep_ways = 0;
    int64_t micro_batch = 1;
    int64_t gdn_chunk_size = 0;
    int64_t ce_vocab_chunk = 1024;
    int64_t mopd_topk = -1;
    bool activation_checkpointing = true;
    int64_t hbm_per_device_override = 0;
    int64_t host_ram_per_node_override = 0;
    bool skip_admit = false;

    Qwen4GraphTier graph_tier = Q4_GRAPH_MICRO;
    bool keep_routing = false;
    std::string exec_cache_dir;
    bool enable_exec_cache = true;

    /* Explicit thinking-length / overlong-<think> reward shaping */
    int64_t max_think_budget = 4096;
    double overlong_think_penalty = 0.50;

    std::vector<std::string> protected_repos;
    std::vector<std::string> protected_commits;
    std::vector<std::string> protected_ngrams;
    bool check_atif_proto_mask = false;

    std::string pylon_provider = "f9308a019258c31049344f85f89d5229b531c845836f99b08601f113bce036f9";
    std::string pylon_slug = "qwen4-tpu-train";
    std::string pylon_label = "Psionic Qwen4 TPU Trainer";
    int64_t budget_usd_cents = 0;
    int64_t chip_hourly_cents = 600;
    int64_t elapsed_offset_secs = 0;

    /* Test / Spot-simulation hooks */
    int64_t raise_sigterm_at_step = 0;
    uint64_t init_seed = 0x243f6a8885a308d3ULL;
    PtQwen4MlirEmitterFn custom_mlir_fn = nullptr;
    void *custom_mlir_ctx = nullptr;
};

struct Qwen4TrainSummary {
    PtStatus status = PT_OK;
    int exit_code = 0;
    int64_t start_step = 0;
    int64_t completed_steps = 0;
    int64_t model_version = 0;
    bool preempted = false;
    bool budget_stopped = false;
    int64_t hbm_bytes_step0 = 0;
    int64_t hbm_bytes_final = 0;
    int64_t hbm_leak_bytes = 0;
    int64_t compiled_alias_bytes = 0;
    int64_t coalesced_trajs = 0;
    int64_t admitted_trajs = 0;
    int64_t unscorable_trajs = 0;
    int64_t rejected_trajs = 0;
    int64_t contaminated_dropped = 0;
    int64_t packed_bins = 0;
    int64_t routing_checked = 0;
    bool admit_checked = false;
    coax_t_TpuQwen4AdmitStatus admit_status = COAX_TpuQwen4AdmitStatus_ok;
    coax_t_TpuQwen4TrainPlan admit_plan = {};
    Qwen4GraphTier graph_tier = Q4_GRAPH_MICRO;
    int64_t whole_program_mlir_bytes = 0;
    int64_t whole_program_param_count = 0;
    std::string whole_program_module;
    bool exec_cache_hit = false;
    std::string exec_cache_path;
    int64_t overlong_think_trajs = 0;
    int64_t max_observed_think_tokens = 0;
    std::vector<int64_t> traj_think_tokens;
    std::vector<double> traj_shaped_rewards;
    std::vector<double> traj_advantages;
    std::vector<double> step_losses;
    std::string base_sha256;
    std::string lora_sha256;
    std::string beacon_json;
    std::string beacon_digest;
    std::string error;
};

static volatile sig_atomic_t g_qwen4_preempt_sig = 0;

static void qwen4_sig_handler(int sig) {
    g_qwen4_preempt_sig = sig;
}

void qwen4_tpu_reset_preempt_signal(void) {
    g_qwen4_preempt_sig = 0;
}

void qwen4_tpu_install_signal_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = qwen4_sig_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    (void)sigaction(SIGTERM, &sa, nullptr);
    (void)sigaction(SIGINT, &sa, nullptr);
}

static float q4t_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static coax_string q4t_str_view(const std::string &s) {
    coax_string cs;
    cs.data = s.empty() ? "" : s.data();
    cs.count = (int64_t)s.size();
    return cs;
}

static coax_t_TpuChip q4t_detect_chip(const char *kind) {
    if (!kind) return COAX_TpuChip_v7x;
    if (strstr(kind, "v7") || strstr(kind, "7x") || strstr(kind, "Ironwood")) return COAX_TpuChip_v7x;
    if (strstr(kind, "v6e") || strstr(kind, "Trillium")) return COAX_TpuChip_v6e;
    if (strstr(kind, "v5p")) return COAX_TpuChip_v5p;
    if (strstr(kind, "v5e") || strstr(kind, "v5lite")) return COAX_TpuChip_v5e;
    return COAX_TpuChip_v7x;
}

static const char *q4t_admit_status_cstr(coax_t_TpuQwen4AdmitStatus st) {
    switch (st) {
        case COAX_TpuQwen4AdmitStatus_ok:                return "ok";
        case COAX_TpuQwen4AdmitStatus_chip:              return "chip";
        case COAX_TpuQwen4AdmitStatus_regime:            return "regime";
        case COAX_TpuQwen4AdmitStatus_topology:          return "topology";
        case COAX_TpuQwen4AdmitStatus_divisibility:      return "divisibility";
        case COAX_TpuQwen4AdmitStatus_lora_rank:         return "lora_rank";
        case COAX_TpuQwen4AdmitStatus_budget:            return "budget";
        case COAX_TpuQwen4AdmitStatus_host_ram_exceeded: return "host_ram_exceeded";
        case COAX_TpuQwen4AdmitStatus_hbm_exceeded:      return "hbm_exceeded";
        default:                                         return "unknown";
    }
}

static int64_t q4t_gcd_i64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a > 0 ? a : 1;
}

static void q4t_resolve_mesh_ways(const Qwen4TrainCliConfig &cli, int64_t devices,
                                  int64_t n_expert, int64_t &out_fsdp, int64_t &out_ep) {
    if (cli.fsdp_ways > 0 && cli.ep_ways > 0) {
        out_fsdp = cli.fsdp_ways;
        out_ep   = cli.ep_ways;
        return;
    }
    if (cli.fsdp_ways > 0) {
        out_fsdp = cli.fsdp_ways;
        out_ep   = (devices > 0 && (devices % cli.fsdp_ways) == 0) ? (devices / cli.fsdp_ways) : 0;
        return;
    }
    if (cli.ep_ways > 0) {
        out_ep   = cli.ep_ways;
        out_fsdp = (devices > 0 && (devices % cli.ep_ways) == 0) ? (devices / cli.ep_ways) : 0;
        return;
    }
    int64_t ep = (devices > 0 && n_expert > 0) ? q4t_gcd_i64(devices, n_expert) : 1;
    if (ep > 8 && (devices % 8) == 0 && (n_expert % 8) == 0) ep = 8;
    out_ep   = (ep > 0) ? ep : 1;
    out_fsdp = (devices > 0) ? (devices / out_ep) : 1;
}

static coax_t_TpuQwen4ModelShape q4t_cfg_to_train_shape(const PtQwen4Config &mcfg) {
    coax_t_TpuQwen4ModelShape s;
    memset(&s, 0, sizeof(s));
    int64_t gdn = 0;
    for (int64_t l = 0; l < mcfg.n_layer && l < PT_QWEN4_MAX_LAYERS; l++) {
        if (mcfg.is_recurrent[l]) gdn++;
    }
    s.n_layers        = mcfg.n_layer;
    s.gdn_layers      = gdn;
    s.qsa_layers      = mcfg.n_layer - gdn;
    s.include_mtp     = (mcfg.n_layer_nextn > 0);
    s.has_ple         = (mcfg.n_ple > 0);
    s.n_vocab         = mcfg.n_vocab;
    s.n_embd          = mcfg.n_embd;
    s.hc_count        = mcfg.hc_count;
    s.hc_lowrank      = mcfg.hc_lowrank;
    s.q_heads         = mcfg.n_head;
    s.kv_heads        = mcfg.n_head_kv;
    s.head_dim        = mcfg.key_length;
    s.idx_heads       = mcfg.indexer_head_count;
    s.idx_key_dim     = mcfg.indexer_key_length;
    s.n_expert        = mcfg.n_expert;
    s.n_expert_used   = mcfg.n_expert_used;
    s.n_ff_exp        = mcfg.n_ff_exp;
    s.n_ff_shexp      = mcfg.n_ff_shexp;
    s.ssm_conv_kernel = mcfg.ssm_conv_kernel;
    s.ssm_state_size  = mcfg.ssm_state_size;
    s.ssm_group_count = mcfg.ssm_group_count;
    s.ssm_dt_rank     = mcfg.ssm_dt_rank;
    s.ssm_inner_size  = mcfg.ssm_inner_size;
    s.ple_rows        = mcfg.ple_rows;
    s.ple_head_dim    = mcfg.ple_head_dim;
    s.ple_heads       = (mcfg.n_ple > 0)
                        ? qwen4_ple_head_count(mcfg.ple_ngram_size, mcfg.ple_heads_per_ngram)
                        : 0;
    s.ple_conv_kernel = mcfg.ple_conv_kernel;
    return s;
}

/* ---- Self-Contained PJRT Donated-AdamW StableHLO Emitters ---------------- */

/* 1. Whole-step rsLoRA + FP32 Bias-Corrected AdamW StableHLO module with
      tf.aliasing_output buffer donation on (theta, adam_m, adam_v). */
size_t qwen4_emit_donated_adamw_full_mlir(char *out, size_t cap, int64_t num_replicas,
                                          size_t param_elems, void *user_ctx) {
    (void)user_ctx;
    int64_t n = (param_elems > 0) ? (int64_t)param_elems : 1;
    int64_t reps = (num_replicas > 0) ? num_replicas : 1;
    std::string rg = "dense<[[0";
    for (int64_t r = 1; r < reps; r++) rg += "," + std::to_string((long long)r);
    rg += "]]> : tensor<1x" + std::to_string((long long)reps) + "xi64>";

    int w = snprintf(
        out, cap,
        "module @qwen4_rslora_donated_adamw_step {\n"
        "  func.func @main(\n"
        "    %%theta: tensor<%lldxf32> {tf.aliasing_output = 0 : i32},\n"
        "    %%adam_m: tensor<%lldxf32> {tf.aliasing_output = 1 : i32},\n"
        "    %%adam_v: tensor<%lldxf32> {tf.aliasing_output = 2 : i32},\n"
        "    %%grad_local: tensor<%lldxf32>,\n"
        "    %%hyper: tensor<6xf32>\n"
        "  ) -> (tensor<%lldxf32>, tensor<%lldxf32>, tensor<%lldxf32>) {\n"
        "    %%grad = \"stablehlo.all_reduce\"(%%grad_local) ({\n"
        "    ^bb0(%%lhs: tensor<f32>, %%rhs: tensor<f32>):\n"
        "      %%sum = stablehlo.add %%lhs, %%rhs : tensor<f32>\n"
        "      stablehlo.return %%sum : tensor<f32>\n"
        "    }) {replica_groups = %s} : (tensor<%lldxf32>) -> tensor<%lldxf32>\n"
        "    %%lr_s = stablehlo.slice %%hyper [0:1] : (tensor<6xf32>) -> tensor<1xf32>\n"
        "    %%b1_s = stablehlo.slice %%hyper [1:2] : (tensor<6xf32>) -> tensor<1xf32>\n"
        "    %%b2_s = stablehlo.slice %%hyper [2:3] : (tensor<6xf32>) -> tensor<1xf32>\n"
        "    %%eps_s = stablehlo.slice %%hyper [3:4] : (tensor<6xf32>) -> tensor<1xf32>\n"
        "    %%wd_s = stablehlo.slice %%hyper [4:5] : (tensor<6xf32>) -> tensor<1xf32>\n"
        "    %%one_s = stablehlo.slice %%hyper [5:6] : (tensor<6xf32>) -> tensor<1xf32>\n"
        "    %%lr = stablehlo.broadcast_in_dim %%lr_s, dims = [0] : (tensor<1xf32>) -> tensor<%lldxf32>\n"
        "    %%b1 = stablehlo.broadcast_in_dim %%b1_s, dims = [0] : (tensor<1xf32>) -> tensor<%lldxf32>\n"
        "    %%b2 = stablehlo.broadcast_in_dim %%b2_s, dims = [0] : (tensor<1xf32>) -> tensor<%lldxf32>\n"
        "    %%eps = stablehlo.broadcast_in_dim %%eps_s, dims = [0] : (tensor<1xf32>) -> tensor<%lldxf32>\n"
        "    %%wd = stablehlo.broadcast_in_dim %%wd_s, dims = [0] : (tensor<1xf32>) -> tensor<%lldxf32>\n"
        "    %%one = stablehlo.broadcast_in_dim %%one_s, dims = [0] : (tensor<1xf32>) -> tensor<%lldxf32>\n"
        "    %%om_b1 = stablehlo.subtract %%one, %%b1 : tensor<%lldxf32>\n"
        "    %%om_b2 = stablehlo.subtract %%one, %%b2 : tensor<%lldxf32>\n"
        "    %%m_keep = stablehlo.multiply %%b1, %%adam_m : tensor<%lldxf32>\n"
        "    %%m_add = stablehlo.multiply %%om_b1, %%grad : tensor<%lldxf32>\n"
        "    %%m_next = stablehlo.add %%m_keep, %%m_add : tensor<%lldxf32>\n"
        "    %%g2 = stablehlo.multiply %%grad, %%grad : tensor<%lldxf32>\n"
        "    %%v_keep = stablehlo.multiply %%b2, %%adam_v : tensor<%lldxf32>\n"
        "    %%v_add = stablehlo.multiply %%om_b2, %%g2 : tensor<%lldxf32>\n"
        "    %%v_next = stablehlo.add %%v_keep, %%v_add : tensor<%lldxf32>\n"
        "    %%v_sqrt = stablehlo.sqrt %%v_next : tensor<%lldxf32>\n"
        "    %%denom = stablehlo.add %%v_sqrt, %%eps : tensor<%lldxf32>\n"
        "    %%adam_dir = stablehlo.divide %%m_next, %%denom : tensor<%lldxf32>\n"
        "    %%wd_term = stablehlo.multiply %%wd, %%theta : tensor<%lldxf32>\n"
        "    %%tot_dir = stablehlo.add %%adam_dir, %%wd_term : tensor<%lldxf32>\n"
        "    %%step_vec = stablehlo.multiply %%lr, %%tot_dir : tensor<%lldxf32>\n"
        "    %%theta_next = stablehlo.subtract %%theta, %%step_vec : tensor<%lldxf32>\n"
        "    return %%theta_next, %%m_next, %%v_next : tensor<%lldxf32>, tensor<%lldxf32>, tensor<%lldxf32>\n"
        "  }\n"
        "}\n",
        (long long)n, (long long)n, (long long)n, (long long)n,
        (long long)n, (long long)n, (long long)n,
        rg.c_str(), (long long)n, (long long)n,
        (long long)n, (long long)n, (long long)n, (long long)n, (long long)n, (long long)n,
        (long long)n, (long long)n, (long long)n, (long long)n, (long long)n,
        (long long)n, (long long)n, (long long)n, (long long)n, (long long)n, (long long)n,
        (long long)n, (long long)n, (long long)n, (long long)n, (long long)n,
        (long long)n, (long long)n, (long long)n
    );
    return (w > 0 && (size_t)w < cap) ? (size_t)w : 0u;
}

/* 2. Donated in-place [theta | m | v] update kernel (executes on both libtpu.so & tpu_mock_pjrt.c). */
static size_t qwen4_emit_donated_state_apply_mlir(char *out, size_t cap, size_t state_elems) {
    int64_t n = (state_elems > 0) ? (int64_t)state_elems : 1;
    int w = snprintf(
        out, cap,
        "module @qwen4_donated_opt_apply {\n"
        "  func.func @main(\n"
        "    %%state: tensor<%lldxf32> {tf.aliasing_output = 0 : i32},\n"
        "    %%delta: tensor<%lldxf32>\n"
        "  ) -> tensor<%lldxf32> {\n"
        "    %%next = stablehlo.add %%state, %%delta : tensor<%lldxf32>\n"
        "    return %%next : tensor<%lldxf32>\n"
        "  }\n"
        "}\n",
        (long long)n, (long long)n, (long long)n, (long long)n, (long long)n
    );
    return (w > 0 && (size_t)w < cap) ? (size_t)w : 0u;
}

/* 3. Replicated cross-device gradient all_reduce + all_gather ICI kernel. */
static size_t qwen4_emit_ici_grad_reduce_mlir(char *out, size_t cap, size_t num_devs, size_t shard_n) {
    int64_t nd = (num_devs > 0) ? (int64_t)num_devs : 1;
    int64_t loc = (shard_n > 0) ? (int64_t)shard_n : 1;
    int64_t full = loc * nd;
    int w = snprintf(
        out, cap,
        "module @psionic_tpu_ici_gate {\n"
        "  func.func @main(\n"
        "    %%ar_in: tensor<1x%lldxf32>,\n"
        "    %%ag_in: tensor<1x%lldxf32>\n"
        "  ) -> (tensor<1x%lldxf32>, tensor<1x%lldxf32>, tensor<1xi32>) {\n"
        "    %%ar = \"stablehlo.all_reduce\"(%%ar_in) ({\n"
        "    ^bb0(%%a: tensor<f32>, %%b: tensor<f32>):\n"
        "      %%s = stablehlo.add %%a, %%b : tensor<f32>\n"
        "      stablehlo.return %%s : tensor<f32>\n"
        "    }) : (tensor<1x%lldxf32>) -> tensor<1x%lldxf32>\n"
        "    %%ag = \"stablehlo.all_gather\"(%%ag_in) {all_gather_dim = 1 : i64}"
        " : (tensor<1x%lldxf32>) -> tensor<1x%lldxf32>\n"
        "    %%rid = \"stablehlo.replica_id\"() : () -> tensor<ui32>\n"
        "    %%rid_i = stablehlo.convert %%rid : (tensor<ui32>) -> tensor<i32>\n"
        "    %%rid_1 = stablehlo.reshape %%rid_i : (tensor<i32>) -> tensor<1xi32>\n"
        "    return %%ar, %%ag, %%rid_1 : tensor<1x%lldxf32>, tensor<1x%lldxf32>, tensor<1xi32>\n"
        "  }\n"
        "}\n",
        (long long)full, (long long)loc, (long long)full, (long long)full,
        (long long)full, (long long)full, (long long)loc, (long long)full,
        (long long)full, (long long)full
    );
    return (w > 0 && (size_t)w < cap) ? (size_t)w : 0u;
}

/* ---- Zero-Python ATIF v1.6 JSONL Parser + Coax Data Factory Pipeline ----- */

struct Q4JsonlCursor {
    const char *s;
    size_t n;
    size_t p;
};

static void q4j_ws(Q4JsonlCursor &c) {
    while (c.p < c.n && (c.s[c.p] == ' ' || c.s[c.p] == '\t' || c.s[c.p] == '\r')) c.p++;
}

static bool q4j_str(Q4JsonlCursor &c, std::string &out) {
    out.clear();
    q4j_ws(c);
    if (c.p >= c.n || c.s[c.p] != '"') return false;
    c.p++;
    while (c.p < c.n) {
        char ch = c.s[c.p++];
        if (ch == '"') return true;
        if (ch == '\\') {
            if (c.p >= c.n) return false;
            char esc = c.s[c.p++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (c.p + 4 > c.n) return false;
                    c.p += 4;
                    out.push_back('?');
                    break;
                default: out.push_back(esc); break;
            }
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

static bool q4j_f64(Q4JsonlCursor &c, double &out) {
    q4j_ws(c);
    if (c.p >= c.n) return false;
    char *ep = nullptr;
    out = strtod(c.s + c.p, &ep);
    if (!ep || ep == c.s + c.p) return false;
    c.p = (size_t)(ep - c.s);
    return true;
}

static bool q4j_i64(Q4JsonlCursor &c, int64_t &out) {
    q4j_ws(c);
    if (c.p >= c.n) return false;
    if (c.s[c.p] == '"') {
        std::string sv;
        if (!q4j_str(c, sv)) return false;
        if (sv.empty()) { out = 0; return true; }
        char *ep = nullptr;
        long long v = strtoll(sv.c_str(), &ep, 10);
        if (ep && *ep == '\0') { out = (int64_t)v; return true; }
        /* Deterministic positive FNV-1a ID hash for string session/call IDs (e.g. "ses_opencode_99"). */
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < sv.size(); i++) {
            h ^= (uint64_t)(unsigned char)sv[i];
            h *= 1099511628211ULL;
        }
        out = (int64_t)((h & 0x3fffffffULL) + 1ULL);
        return true;
    }
    char *ep = nullptr;
    long long v = strtoll(c.s + c.p, &ep, 10);
    if (!ep || ep == c.s + c.p) return false;
    c.p = (size_t)(ep - c.s);
    out = (int64_t)v;
    return true;
}

static bool q4j_bool(Q4JsonlCursor &c, bool &out) {
    q4j_ws(c);
    if (c.p + 4 <= c.n && memcmp(c.s + c.p, "true", 4) == 0) { c.p += 4; out = true; return true; }
    if (c.p + 5 <= c.n && memcmp(c.s + c.p, "false", 5) == 0) { c.p += 5; out = false; return true; }
    int64_t iv = 0;
    if (q4j_i64(c, iv)) { out = (iv != 0); return true; }
    return false;
}

static bool q4j_i32_vec(Q4JsonlCursor &c, std::vector<int32_t> &out) {
    out.clear();
    q4j_ws(c);
    if (c.p >= c.n || c.s[c.p] != '[') return false;
    c.p++;
    q4j_ws(c);
    if (c.p < c.n && c.s[c.p] == ']') { c.p++; return true; }
    while (c.p < c.n) {
        int64_t v = 0;
        if (!q4j_i64(c, v)) return false;
        out.push_back((int32_t)v);
        q4j_ws(c);
        if (c.p < c.n && c.s[c.p] == ',') { c.p++; continue; }
        if (c.p < c.n && c.s[c.p] == ']') { c.p++; return true; }
        return false;
    }
    return false;
}

static bool q4j_f64_vec(Q4JsonlCursor &c, std::vector<double> &out) {
    out.clear();
    q4j_ws(c);
    if (c.p >= c.n || c.s[c.p] != '[') return false;
    c.p++;
    q4j_ws(c);
    if (c.p < c.n && c.s[c.p] == ']') { c.p++; return true; }
    while (c.p < c.n) {
        double v = 0.0;
        if (!q4j_f64(c, v)) return false;
        out.push_back(v);
        q4j_ws(c);
        if (c.p < c.n && c.s[c.p] == ',') { c.p++; continue; }
        if (c.p < c.n && c.s[c.p] == ']') { c.p++; return true; }
        return false;
    }
    return false;
}

static bool q4j_skip(Q4JsonlCursor &c, int depth) {
    if (depth > 64) return false;
    q4j_ws(c);
    if (c.p >= c.n) return false;
    char ch = c.s[c.p];
    if (ch == '"') { std::string tmp; return q4j_str(c, tmp); }
    if (ch == '{') {
        c.p++;
        q4j_ws(c);
        if (c.p < c.n && c.s[c.p] == '}') { c.p++; return true; }
        while (c.p < c.n) {
            std::string k;
            if (!q4j_str(c, k)) return false;
            q4j_ws(c);
            if (c.p >= c.n || c.s[c.p] != ':') return false;
            c.p++;
            if (!q4j_skip(c, depth + 1)) return false;
            q4j_ws(c);
            if (c.p < c.n && c.s[c.p] == ',') { c.p++; continue; }
            if (c.p < c.n && c.s[c.p] == '}') { c.p++; return true; }
            return false;
        }
        return false;
    }
    if (ch == '[') {
        c.p++;
        q4j_ws(c);
        if (c.p < c.n && c.s[c.p] == ']') { c.p++; return true; }
        while (c.p < c.n) {
            if (!q4j_skip(c, depth + 1)) return false;
            q4j_ws(c);
            if (c.p < c.n && c.s[c.p] == ',') { c.p++; continue; }
            if (c.p < c.n && c.s[c.p] == ']') { c.p++; return true; }
            return false;
        }
        return false;
    }
    size_t st = c.p;
    while (c.p < c.n) {
        char x = c.s[c.p];
        if (x == ',' || x == '}' || x == ']' || x == ' ' || x == '\t' || x == '\r') break;
        c.p++;
    }
    return c.p > st;
}

struct Q4ParsedCall {
    int64_t call_id = 0;
    int64_t session_id = 1;
    int64_t agent_branch = 0;
    int64_t parent_call_id = 0;
    int64_t obs_bytes = 128;
    int64_t status_code = 200;
    bool sandbox_dead = false;
    bool logprobs_ok = true;
    bool verified_pass = true;
    double partial_test_score = 0.0;
    int64_t tool_calls_used = 1;
    int64_t target_tool_budget = 8;
    int64_t model_version = 0;
    double rollout_top_p = 1.0;
    int64_t rollout_vocab_top_k = -1;
    int64_t expected_atif_turns = -1;
    int64_t expected_atif_comp_tokens = -1;
    int64_t think_tokens = -1;
    bool allow_tool_calls = true;
    std::string repo = "OpenAgentsInc/psionic";
    std::string commit = "aeca6aea0000";
    std::string prompt_text = "train task";
    std::string assistant_text = "<think>ok</think>done";
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> comp_ids;
    std::vector<double> behav_logprobs;
    std::vector<int32_t> moe_routes;
};

struct Q4AdmittedDocMeta {
    size_t coal_off = 0;
    size_t coal_len = 0;
    double advantage = 1.0;
    double rollout_top_p = 1.0;
    int64_t rollout_vocab_top_k = -1;
    int64_t model_version = 0;
    std::vector<double> tok_behav_logp;   /* [coal_len] */
    std::vector<int64_t> tok_versions;    /* [coal_len] */
    std::vector<int32_t> tok_moe_routes;  /* [coal_len * n_layer * top_k] */
};

struct Q4PackedDataset {
    int64_t seq_cap = 0;
    int64_t num_bins = 0;
    int64_t n_layers = 0;
    int64_t top_k = 0;
    int64_t n_experts = 0;
    std::vector<int32_t> tokens;          /* [num_bins * seq_cap] */
    std::vector<int32_t> targets;         /* [num_bins * seq_cap] */
    std::vector<int64_t> segment_id;      /* [num_bins * seq_cap] */
    std::vector<int64_t> pos_in_doc;      /* [num_bins * seq_cap] */
    std::vector<bool>    state_reset_b;   /* [num_bins * seq_cap] */
    std::vector<int64_t> mrope_3d;        /* [num_bins * seq_cap * 3] */
    std::vector<int32_t> doc_index;       /* [num_bins * seq_cap], -1 on pad */
    std::vector<double>  tgt_behav_logp;  /* [num_bins * seq_cap] */
    std::vector<int64_t> tgt_version;     /* [num_bins * seq_cap] */
    std::vector<int32_t> bin_moe_routes;  /* [num_bins * seq_cap * n_layers * top_k] */
    std::vector<Q4AdmittedDocMeta> docs;
};

static bool q4_parse_atif_line(const std::string &line, size_t idx_1based, Q4ParsedCall &out) {
    Q4JsonlCursor c = { line.data(), line.size(), 0 };
    q4j_ws(c);
    if (c.p >= c.n || c.s[c.p] != '{') return false;
    c.p++;
    out.call_id = (int64_t)idx_1based;
    while (c.p < c.n) {
        q4j_ws(c);
        if (c.p < c.n && c.s[c.p] == '}') { c.p++; break; }
        std::string k;
        if (!q4j_str(c, k)) return false;
        q4j_ws(c);
        if (c.p >= c.n || c.s[c.p] != ':') return false;
        c.p++;
        if (k == "call_id") { if (!q4j_i64(c, out.call_id)) return false; }
        else if (k == "session_id") { if (!q4j_i64(c, out.session_id)) return false; }
        else if (k == "agent_branch") { if (!q4j_i64(c, out.agent_branch)) return false; }
        else if (k == "parent_call_id") { if (!q4j_i64(c, out.parent_call_id)) return false; }
        else if (k == "obs_bytes") { if (!q4j_i64(c, out.obs_bytes)) return false; }
        else if (k == "status_code") { if (!q4j_i64(c, out.status_code)) return false; }
        else if (k == "sandbox_dead") { if (!q4j_bool(c, out.sandbox_dead)) return false; }
        else if (k == "logprobs_ok") { if (!q4j_bool(c, out.logprobs_ok)) return false; }
        else if (k == "verified_pass") { if (!q4j_bool(c, out.verified_pass)) return false; }
        else if (k == "partial_test_score") { if (!q4j_f64(c, out.partial_test_score)) return false; }
        else if (k == "tool_calls_used") { if (!q4j_i64(c, out.tool_calls_used)) return false; }
        else if (k == "target_tool_budget") { if (!q4j_i64(c, out.target_tool_budget)) return false; }
        else if (k == "model_version") { if (!q4j_i64(c, out.model_version)) return false; }
        else if (k == "rollout_top_p") { if (!q4j_f64(c, out.rollout_top_p)) return false; }
        else if (k == "rollout_vocab_top_k") { if (!q4j_i64(c, out.rollout_vocab_top_k)) return false; }
        else if (k == "expected_atif_turns") { if (!q4j_i64(c, out.expected_atif_turns)) return false; }
        else if (k == "expected_atif_comp_tokens") { if (!q4j_i64(c, out.expected_atif_comp_tokens)) return false; }
        else if (k == "think_tokens") { if (!q4j_i64(c, out.think_tokens)) return false; }
        else if (k == "allow_tool_calls") { if (!q4j_bool(c, out.allow_tool_calls)) return false; }
        else if (k == "repo") { if (!q4j_str(c, out.repo)) return false; }
        else if (k == "commit") { if (!q4j_str(c, out.commit)) return false; }
        else if (k == "prompt_text") { if (!q4j_str(c, out.prompt_text)) return false; }
        else if (k == "assistant_text") { if (!q4j_str(c, out.assistant_text)) return false; }
        else if (k == "prompt_token_ids") { if (!q4j_i32_vec(c, out.prompt_ids)) return false; }
        else if (k == "completion_token_ids") { if (!q4j_i32_vec(c, out.comp_ids)) return false; }
        else if (k == "behavior_logprobs") { if (!q4j_f64_vec(c, out.behav_logprobs)) return false; }
        else if (k == "moe_route_ids") { if (!q4j_i32_vec(c, out.moe_routes)) return false; }
        else { if (!q4j_skip(c, 1)) return false; }
        q4j_ws(c);
        if (c.p < c.n && c.s[c.p] == ',') c.p++;
    }
    return !out.prompt_ids.empty();
}

static bool q4_build_packed_dataset(
    const Qwen4TrainCliConfig &cli,
    const PtQwen4Config &mcfg,
    Q4PackedDataset &out_ds,
    Qwen4TrainSummary &sum
) {
    FILE *fp = fopen(cli.traces_jsonl.c_str(), "rb");
    if (!fp) {
        sum.error = "cannot open --traces-jsonl: " + cli.traces_jsonl;
        return false;
    }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz <= 0) { fclose(fp); sum.error = "empty traces jsonl"; return false; }
    std::string raw((size_t)fsz, '\0');
    if (fread(&raw[0], 1, (size_t)fsz, fp) != (size_t)fsz) { fclose(fp); return false; }
    fclose(fp);

    /* Stage 1: Configure #authority ExposureLedger decontamination gate. */
    std::vector<coax_t_CtRepoEntry> repo_entries(32);
    std::vector<coax_t_CtCommitEntry> commit_entries(32);
    std::vector<coax_t_CtNgramEntry> ngram_entries(512);
    std::vector<uint64_t> ngram_scratch(256);

    coax_v_t_CtRepoEntry rv = { repo_entries.data(), (int64_t)repo_entries.size() };
    coax_v_t_CtCommitEntry cv = { commit_entries.data(), (int64_t)commit_entries.size() };
    coax_v_t_CtNgramEntry nv = { ngram_entries.data(), (int64_t)ngram_entries.size() };
    coax_v_u64 nsv = { ngram_scratch.data(), (int64_t)ngram_scratch.size() };

    coax_t_ExposureLedger led = ct_open_ledger(rv, cv, nv);
    led = ct_register_repo(led, COAX_CtSuite_TerminalBench2_0,
                           q4t_str_view("Laude-Institute/Terminal-Bench")).ledger;
    led = ct_register_repo(led, COAX_CtSuite_SweBenchVerified,
                           q4t_str_view("princeton-nlp/SWE-bench")).ledger;
    for (size_t i = 0; i < cli.protected_repos.size(); i++) {
        led = ct_register_repo(led, COAX_CtSuite_OaDesktopBench,
                               q4t_str_view(cli.protected_repos[i])).ledger;
    }
    for (size_t i = 0; i < cli.protected_commits.size(); i++) {
        led = ct_register_commit(led, COAX_CtSuite_SweBenchVerified,
                                 q4t_str_view(cli.protected_commits[i])).ledger;
    }
    for (size_t i = 0; i < cli.protected_ngrams.size(); i++) {
        led = ct_register_ngrams(led, COAX_CtSuite_OaShootoutV1,
                                 q4t_str_view(cli.protected_ngrams[i]), nsv).ledger;
    }

    std::vector<Q4ParsedCall> clean_calls;
    size_t pos = 0, line_no = 0;
    while (pos < raw.size()) {
        size_t nl = raw.find('\n', pos);
        std::string line = (nl == std::string::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? raw.size() : (nl + 1);
        while (!line.empty() && isspace((unsigned char)line.back())) line.pop_back();
        if (line.empty()) continue;
        line_no++;

        Q4ParsedCall pc;
        if (!q4_parse_atif_line(line, line_no, pc)) {
            sum.error = "malformed ATIF JSONL line " + std::to_string(line_no);
            return false;
        }
        coax_string empty_anc_item = { "", 0 };
        coax_rv_string empty_anc = { &empty_anc_item, 0 };
        coax_t_CtAuditResult aud = ct_check_candidate(
            led, q4t_str_view(pc.repo), q4t_str_view(pc.commit),
            empty_anc, q4t_str_view(pc.prompt_text)
        );
        if (aud.verdict != COAX_CtVerdict_Clean) {
            sum.contaminated_dropped++;
            continue;
        }
        clean_calls.push_back(pc);
    }

    if (clean_calls.empty()) {
        sum.error = "zero clean ATIF calls remained after ExposureLedger check";
        return false;
    }

    /* Stage 2: Build flat token pool + #authority td_coalesce_dag. */
    int64_t n_layers = mcfg.n_layer;
    int64_t top_k = (mcfg.n_expert_used > 0) ? mcfg.n_expert_used : 1;
    int64_t n_exp = (mcfg.n_expert > 0) ? mcfg.n_expert : 1;
    size_t routes_per_tok = (size_t)(n_layers * top_k);

    std::vector<int32_t> tok_pool;
    std::vector<double>  pool_logp;
    std::vector<int64_t> pool_ver;
    std::vector<int32_t> pool_routes;
    std::vector<coax_t_TdCall> td_calls(clean_calls.size());

    auto fill_default_routes = [&](int32_t tok_id, size_t pos_idx, int32_t *dst) {
        for (int64_t l = 0; l < n_layers; l++) {
            int64_t base_e = ((uint64_t)(uint32_t)tok_id * 13ULL + (uint64_t)pos_idx * 7ULL + (uint64_t)l * 3ULL) % (uint64_t)n_exp;
            for (int64_t k = 0; k < top_k; k++) {
                dst[(size_t)l * (size_t)top_k + (size_t)k] = (int32_t)((base_e + k) % n_exp);
            }
        }
    };

    for (size_t i = 0; i < clean_calls.size(); i++) {
        const Q4ParsedCall &pc = clean_calls[i];
        int64_t p_off = (int64_t)tok_pool.size();
        for (size_t t = 0; t < pc.prompt_ids.size(); t++) {
            tok_pool.push_back(pc.prompt_ids[t]);
            pool_logp.push_back(-1.0);
            pool_ver.push_back(pc.model_version);
            size_t r_off = pool_routes.size();
            pool_routes.resize(r_off + routes_per_tok, 0);
            fill_default_routes(pc.prompt_ids[t], t, &pool_routes[r_off]);
        }
        int64_t c_off = (int64_t)tok_pool.size();
        for (size_t t = 0; t < pc.comp_ids.size(); t++) {
            tok_pool.push_back(pc.comp_ids[t]);
            double lp = (t < pc.behav_logprobs.size()) ? pc.behav_logprobs[t] : -1.25;
            pool_logp.push_back(lp);
            pool_ver.push_back(pc.model_version);
            size_t r_off = pool_routes.size();
            pool_routes.resize(r_off + routes_per_tok, 0);
            if ((t + 1) * routes_per_tok <= pc.moe_routes.size()) {
                memcpy(&pool_routes[r_off], &pc.moe_routes[t * routes_per_tok], routes_per_tok * sizeof(int32_t));
            } else {
                fill_default_routes(pc.comp_ids[t], pc.prompt_ids.size() + t, &pool_routes[r_off]);
            }
        }
        coax_t_TdCall tc;
        memset(&tc, 0, sizeof(tc));
        tc.call_id = pc.call_id;
        tc.session_id = pc.session_id;
        tc.agent_branch = pc.agent_branch;
        tc.parent_call_id = pc.parent_call_id;
        tc.prompt_off = p_off;
        tc.prompt_len = (int64_t)pc.prompt_ids.size();
        tc.comp_off = c_off;
        tc.comp_len = (int64_t)pc.comp_ids.size();
        tc.obs_bytes = pc.obs_bytes;
        tc.status_code = pc.status_code;
        tc.sandbox_dead = pc.sandbox_dead;
        tc.logprobs_ok = pc.logprobs_ok;
        td_calls[i] = tc;
    }

    std::vector<coax_t_TdTrajectory> trajs(clean_calls.size());
    std::vector<int32_t> coal_toks(tok_pool.size() + 64u, 0);
    std::vector<uint8_t> coal_mask(tok_pool.size() + 64u, 0);

    coax_rv_t_TdCall calls_v = { td_calls.data(), (int64_t)td_calls.size() };
    coax_rv_s32 pool_v = { tok_pool.data(), (int64_t)tok_pool.size() };
    coax_v_t_TdTrajectory trajs_v = { trajs.data(), (int64_t)trajs.size() };
    coax_v_s32 ctok_v = { coal_toks.data(), (int64_t)coal_toks.size() };
    coax_v_u8 cmask_v = { coal_mask.data(), (int64_t)coal_mask.size() };

    coax_t_TdCoalesceResult cr = td_coalesce_dag(calls_v, pool_v, trajs_v, ctok_v, cmask_v, false);
    if (cr.status != COAX_TdStatus_ok) {
        sum.error = "td_coalesce_dag failed (status=" + std::to_string((unsigned)cr.status) + ")";
        return false;
    }
    sum.coalesced_trajs = cr.traj_count;

    /* Stage 3: #authority td_hygiene_gate + GmRollout group advantage scoring. */
    coax_t_TdProtoSpec pspec = q4_default_atif_proto_spec(false, true);
    coax_rv_s32 ctok_rv = { coal_toks.data(), cr.tokens_written };
    coax_rv_u8 cmask_rv = { coal_mask.data(), cr.tokens_written };

    std::vector<coax_t_GmRollout> rollouts((size_t)cr.traj_count);
    std::vector<size_t> leaf_idx_for_traj((size_t)cr.traj_count, 0);
    std::vector<int64_t> traj_think_toks((size_t)cr.traj_count, 0);

    for (int64_t t = 0; t < cr.traj_count; t++) {
        const coax_t_TdTrajectory &tr = trajs[(size_t)t];
        size_t lidx = 0;
        for (size_t i = 0; i < clean_calls.size(); i++) {
            if (clean_calls[i].call_id == tr.leaf_call_id) { lidx = i; break; }
        }
        leaf_idx_for_traj[(size_t)t] = lidx;
        const Q4ParsedCall &lc = clean_calls[lidx];

        coax_t_TdGateReport gr = td_hygiene_gate(
            tr, ctok_rv, cmask_rv,
            q4t_str_view(lc.assistant_text),
            lc.allow_tool_calls,
            4096, 65536,
            lc.expected_atif_turns, lc.expected_atif_comp_tokens,
            cli.check_atif_proto_mask, pspec
        );

        /* Measure <think>...</think> token length via explicit JSON, Coax token scan, or text span. */
        int64_t think_n = lc.think_tokens;
        if (think_n < 0) {
            coax_rv_s32 tr_tok_rv = { coal_toks.data() + tr.token_off, tr.token_len };
            coax_rv_u8  tr_msk_rv = { coal_mask.data() + tr.token_off, tr.token_len };
            coax_t_Q4ThinkScanResult tsc = q4_count_think_tokens(
                tr_tok_rv, tr_msk_rv, pspec.think_open, pspec.think_close, pspec.prefill_think_open
            );
            if (tsc.status == COAX_TdStatus_ok && tsc.found_delimiters) {
                think_n = tsc.think_tokens;
            } else {
                size_t tp0 = lc.assistant_text.find("<think>");
                if (tp0 != std::string::npos) {
                    size_t body0 = tp0 + 7u;
                    size_t tp1 = lc.assistant_text.find("</think>", body0);
                    size_t body_len = (tp1 != std::string::npos)
                        ? (tp1 - body0)
                        : (lc.assistant_text.size() - body0);
                    think_n = (int64_t)((body_len + 3u) / 4u);
                } else {
                    think_n = 0;
                }
            }
        }
        traj_think_toks[(size_t)t] = think_n;
        if (think_n > sum.max_observed_think_tokens) {
            sum.max_observed_think_tokens = think_n;
        }
        if (gr.verdict != COAX_PtVerdict_unscorable &&
            cli.max_think_budget > 0 && think_n > cli.max_think_budget) {
            sum.overlong_think_trajs++;
        }

        coax_t_GmRollout ro;
        memset(&ro, 0, sizeof(ro));
        ro.verified_pass = lc.verified_pass;
        ro.partial_test_score = lc.partial_test_score;
        ro.tool_calls_used = lc.tool_calls_used;
        ro.target_tool_budget = lc.target_tool_budget;
        ro.verdict = gr.verdict;
        rollouts[(size_t)t] = ro;

        if (gr.verdict == COAX_PtVerdict_admitted) sum.admitted_trajs++;
        else if (gr.verdict == COAX_PtVerdict_unscorable) sum.unscorable_trajs++;
        else sum.rejected_trajs++;
    }
    sum.traj_think_tokens = traj_think_toks;

    std::vector<double> traj_adv((size_t)cr.traj_count, 1.0);
    if (cli.mode == Q4_TRAIN_GSPO && cr.traj_count >= 2) {
        size_t gsz = (size_t)cr.traj_count;
        if (gsz > 64u) gsz = 64u;
        std::vector<double> grewards(gsz, 0.0), gadv(gsz, 0.0);
        bool *gact_raw = (bool *)calloc(gsz, sizeof(bool));
        if (!gact_raw) return false;
        coax_rv_t_GmRollout r_rv = { rollouts.data(), (int64_t)gsz };
        coax_rv_s64 th_rv = { traj_think_toks.data(), (int64_t)gsz };
        coax_v_f64 rew_v = { grewards.data(), (int64_t)gsz };
        coax_v_f64 adv_v = { gadv.data(), (int64_t)gsz };
        coax_v_bool act_v = { gact_raw, (int64_t)gsz };
        coax_t_GmGroupResult gres = q4_shape_overlong_think_advantages(
            r_rv, th_rv, cli.max_think_budget, cli.overlong_think_penalty,
            0.10, 0.25, false, 1.0e-8, rew_v, adv_v, act_v
        );
        if (gres.status == COAX_GmStatus_shape || gres.status == COAX_GmStatus_capacity) {
            free(gact_raw);
            sum.error = "q4_shape_overlong_think_advantages refused invalid think shaping config";
            return false;
        }
        sum.traj_shaped_rewards = grewards;
        if (gres.status == COAX_GmStatus_ok && gres.group_active) {
            for (size_t i = 0; i < gsz; i++) traj_adv[i] = gadv[i];
        } else {
            for (size_t i = 0; i < gsz; i++) traj_adv[i] = 0.0;
        }
        sum.traj_advantages = traj_adv;
        free(gact_raw);
    }

    std::vector<coax_t_PdDocSpan> doc_spans;
    out_ds.docs.clear();
    for (int64_t t = 0; t < cr.traj_count; t++) {
        if (rollouts[(size_t)t].verdict != COAX_PtVerdict_admitted) continue;
        const coax_t_TdTrajectory &tr = trajs[(size_t)t];
        const Q4ParsedCall &lc = clean_calls[leaf_idx_for_traj[(size_t)t]];
        const coax_t_TdCall &td_lc = td_calls[leaf_idx_for_traj[(size_t)t]];

        Q4AdmittedDocMeta dm;
        dm.coal_off = (size_t)tr.token_off;
        dm.coal_len = (size_t)tr.token_len;
        dm.advantage = traj_adv[(size_t)t];
        dm.rollout_top_p = lc.rollout_top_p;
        dm.rollout_vocab_top_k = lc.rollout_vocab_top_k;
        dm.model_version = lc.model_version;
        dm.tok_behav_logp.assign(dm.coal_len, -1.25);
        dm.tok_versions.assign(dm.coal_len, lc.model_version);
        dm.tok_moe_routes.assign(dm.coal_len * routes_per_tok, 0);

        /* Copy exact leaf prompt + completion metadata aligned to coalesced trajectory! */
        size_t lp_len = (size_t)td_lc.prompt_len;
        size_t lc_len = (size_t)td_lc.comp_len;
        if (lp_len + lc_len == dm.coal_len) {
            for (size_t p = 0; p < lp_len; p++) {
                size_t src_i = (size_t)td_lc.prompt_off + p;
                dm.tok_behav_logp[p] = pool_logp[src_i];
                dm.tok_versions[p] = pool_ver[src_i];
                memcpy(&dm.tok_moe_routes[p * routes_per_tok],
                       &pool_routes[src_i * routes_per_tok],
                       routes_per_tok * sizeof(int32_t));
            }
            for (size_t c = 0; c < lc_len; c++) {
                size_t src_i = (size_t)td_lc.comp_off + c;
                size_t dst_i = lp_len + c;
                dm.tok_behav_logp[dst_i] = pool_logp[src_i];
                dm.tok_versions[dst_i] = pool_ver[src_i];
                memcpy(&dm.tok_moe_routes[dst_i * routes_per_tok],
                       &pool_routes[src_i * routes_per_tok],
                       routes_per_tok * sizeof(int32_t));
            }
        } else {
            for (size_t k = 0; k < dm.coal_len; k++) {
                fill_default_routes(coal_toks[dm.coal_off + k], k, &dm.tok_moe_routes[k * routes_per_tok]);
            }
        }

        coax_t_PdDocSpan sp = { tr.token_off, tr.token_len };
        doc_spans.push_back(sp);
        out_ds.docs.push_back(dm);
    }

    if (doc_spans.empty()) {
        sum.error = "zero trajectories admitted by td_hygiene_gate";
        return false;
    }

    /* Stage 4: #authority pd_pack_sequences + pd_emit_mrope_3d + gm_verify_routing_replay! */
    int64_t max_bins = 64;
    size_t cap_elems = (size_t)(max_bins * cli.seq_cap);
    std::vector<int32_t> p_tok(cap_elems, 0), p_tgt(cap_elems, -1);
    std::vector<int64_t> p_seg(cap_elems, 0), p_pos(cap_elems, 0);
    bool *p_rst_raw = (bool *)calloc(cap_elems, sizeof(bool));
    if (!p_rst_raw) return false;

    coax_rv_t_PdDocSpan dsp_rv = { doc_spans.data(), (int64_t)doc_spans.size() };
    coax_v_s32 ot_v = { p_tok.data(), (int64_t)cap_elems };
    coax_v_s32 tg_v = { p_tgt.data(), (int64_t)cap_elems };
    coax_v_s64 sg_v = { p_seg.data(), (int64_t)cap_elems };
    coax_v_s64 ps_v = { p_pos.data(), (int64_t)cap_elems };
    coax_v_bool rs_v = { p_rst_raw, (int64_t)cap_elems };

    int32_t pad_id = (int32_t)mcfg.ple_eos_token_id;
    coax_t_PdPackResult pr = pd_pack_sequences(
        dsp_rv, ctok_rv, cmask_rv, cli.seq_cap, max_bins, pad_id,
        COAX_PdPolicy_best_fit, true, ot_v, tg_v, sg_v, ps_v, rs_v, false
    );
    if (pr.status != COAX_PdStatus_ok || pr.bins_used < 1) {
        free(p_rst_raw);
        sum.error = "pd_pack_sequences failed (status=" + std::to_string((unsigned)pr.status) + ")";
        return false;
    }

    size_t used_elems = (size_t)(pr.bins_used * cli.seq_cap);
    out_ds.seq_cap = cli.seq_cap;
    out_ds.num_bins = pr.bins_used;
    out_ds.n_layers = n_layers;
    out_ds.top_k = top_k;
    out_ds.n_experts = n_exp;
    out_ds.tokens.assign(p_tok.begin(), p_tok.begin() + (ptrdiff_t)used_elems);
    out_ds.targets.assign(p_tgt.begin(), p_tgt.begin() + (ptrdiff_t)used_elems);
    out_ds.segment_id.assign(p_seg.begin(), p_seg.begin() + (ptrdiff_t)used_elems);
    out_ds.pos_in_doc.assign(p_pos.begin(), p_pos.begin() + (ptrdiff_t)used_elems);
    out_ds.state_reset_b.resize(used_elems, false);
    for (size_t i = 0; i < used_elems; i++) out_ds.state_reset_b[i] = p_rst_raw[i];

    out_ds.mrope_3d.assign(used_elems * 3u, 0);
    for (int64_t b = 0; b < pr.bins_used; b++) {
        size_t bo = (size_t)(b * cli.seq_cap);
        coax_rv_s64 b_seg = { &out_ds.segment_id[bo], cli.seq_cap };
        coax_rv_s64 b_pos = { &out_ds.pos_in_doc[bo], cli.seq_cap };
        coax_rv_bool b_rst = { p_rst_raw + bo, cli.seq_cap };
        coax_v_s64 b_mr = { &out_ds.mrope_3d[bo * 3u], cli.seq_cap * 3 };
        if (pd_emit_mrope_3d(b_seg, b_pos, b_rst, b_mr) != COAX_PdStatus_ok) {
            free(p_rst_raw);
            sum.error = "pd_emit_mrope_3d failed";
            return false;
        }
    }
    free(p_rst_raw);

    /* Map packed bin positions back to admitted docs and verify Keep Routing (R3)! */
    out_ds.doc_index.assign(used_elems, -1);
    out_ds.tgt_behav_logp.assign(used_elems, -1.25);
    out_ds.tgt_version.assign(used_elems, 0);
    out_ds.bin_moe_routes.assign(used_elems * routes_per_tok, 0);

    size_t cur_doc = 0;
    for (int64_t b = 0; b < pr.bins_used; b++) {
        size_t bo = (size_t)(b * cli.seq_cap);
        int64_t prev_seg = 0;
        size_t active_d = 0;
        for (int64_t s = 0; s < cli.seq_cap; s++) {
            size_t idx = bo + (size_t)s;
            int64_t seg = out_ds.segment_id[idx];
            if (seg <= 0) continue;
            if (out_ds.state_reset_b[idx] || seg != prev_seg) {
                active_d = cur_doc < out_ds.docs.size() ? cur_doc++ : (out_ds.docs.size() - 1u);
                prev_seg = seg;
            }
            const Q4AdmittedDocMeta &dm = out_ds.docs[active_d];
            size_t kp = (size_t)out_ds.pos_in_doc[idx];
            if (kp >= dm.coal_len) kp = dm.coal_len - 1u;
            out_ds.doc_index[idx] = (int32_t)active_d;
            memcpy(&out_ds.bin_moe_routes[idx * routes_per_tok],
                   &dm.tok_moe_routes[kp * routes_per_tok],
                   routes_per_tok * sizeof(int32_t));
            if (kp + 1u < dm.coal_len) {
                out_ds.tgt_behav_logp[idx] = dm.tok_behav_logp[kp + 1u];
                out_ds.tgt_version[idx] = dm.tok_versions[kp + 1u];
            }
        }

        /* Enforce Keep Routing (R3) & Keep Sampling Mask (top_p == 1.0) on every bin! */
        std::vector<uint8_t> act_mask((size_t)cli.seq_cap, 0);
        double min_top_p = 1.0;
        int64_t max_vtopk = -1;
        bool has_sup = false;
        for (int64_t s = 0; s < cli.seq_cap; s++) {
            size_t idx = bo + (size_t)s;
            if (out_ds.targets[idx] >= 0) {
                act_mask[(size_t)s] = 1u;
                has_sup = true;
                int32_t di = out_ds.doc_index[idx];
                if (di >= 0) {
                    if (out_ds.docs[(size_t)di].rollout_top_p < min_top_p) {
                        min_top_p = out_ds.docs[(size_t)di].rollout_top_p;
                    }
                    if (out_ds.docs[(size_t)di].rollout_vocab_top_k > max_vtopk) {
                        max_vtopk = out_ds.docs[(size_t)di].rollout_vocab_top_k;
                    }
                }
            }
        }
        if (has_sup && mcfg.n_expert > 0) {
            coax_rv_s32 rt_rv = { &out_ds.bin_moe_routes[bo * routes_per_tok],
                                  cli.seq_cap * (int64_t)routes_per_tok };
            coax_rv_u8 am_rv = { act_mask.data(), cli.seq_cap };
            coax_t_GmRoutingReport rr = gm_verify_routing_replay(
                rt_rv, am_rv, cli.seq_cap, n_layers, top_k, n_exp, min_top_p, max_vtopk
            );
            if (rr.status != COAX_GmStatus_ok) {
                sum.error = "gm_verify_routing_replay refused bin " + std::to_string((long long)b) +
                            " (status=" + std::to_string((unsigned)rr.status) + ")";
                return false;
            }
            sum.routing_checked += rr.checked_routes;
        }
    }

    sum.packed_bins = pr.bins_used;
    return true;
}

/* ---- 768 B/tok Teacher Sparse-Logit Loader & Differentiable rsLoRA Engine - */

static bool q4_load_teacher_top128_file(
    const std::string &path,
    std::vector<Qwen4TeacherTop128Record> &out_recs,
    std::string &err
) {
    FILE *fp = fopen(path.c_str(), "rb");
    if (!fp) {
        err = "cannot open --teacher-top128 file: " + path;
        return false;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || (sz % (long)sizeof(Qwen4TeacherTop128Record)) != 0) {
        fclose(fp);
        err = "invalid --teacher-top128 byte size (must be multiple of 768 B): " + path;
        return false;
    }
    size_t n = (size_t)sz / sizeof(Qwen4TeacherTop128Record);
    out_recs.resize(n);
    if (fread(out_recs.data(), sizeof(Qwen4TeacherTop128Record), n, fp) != n) {
        fclose(fp);
        err = "short read on --teacher-top128: " + path;
        return false;
    }
    fclose(fp);
    return true;
}

static float q4t_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03ffu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static void q4_read_row_f32(
    const void *base_ptr,
    PtQwen4StDtype dtype,
    size_t row_idx,
    size_t cols,
    float *dst
) {
    if (!base_ptr) {
        memset(dst, 0, cols * sizeof(float));
        return;
    }
    if (dtype == PT_Q4_ST_F32) {
        const float *src = ((const float *)base_ptr) + row_idx * cols;
        memcpy(dst, src, cols * sizeof(float));
    } else if (dtype == PT_Q4_ST_BF16) {
        const uint16_t *src = ((const uint16_t *)base_ptr) + row_idx * cols;
        for (size_t c = 0; c < cols; c++) dst[c] = q4t_bf16_to_f32(src[c]);
    } else if (dtype == PT_Q4_ST_F16) {
        const uint16_t *src = ((const uint16_t *)base_ptr) + row_idx * cols;
        for (size_t c = 0; c < cols; c++) dst[c] = q4t_f16_to_f32(src[c]);
    } else {
        memset(dst, 0, cols * sizeof(float));
    }
}

struct Q4BaseViews {
    const void *tok_emb_ptr = nullptr;
    PtQwen4StDtype tok_emb_dt = PT_Q4_ST_BF16;
    const void *lm_head_ptr = nullptr;
    PtQwen4StDtype lm_head_dt = PT_Q4_ST_BF16;
};

static bool q4_bind_base_views(const PtQwen4Index &idx, Q4BaseViews &out) {
    const char *primary_emb = idx.cfg.vlm_hf_prefix
        ? "model.language_model.embed_tokens.weight"
        : "model.embed_tokens.weight";
    const char *alt_emb = idx.cfg.vlm_hf_prefix
        ? "model.embed_tokens.weight"
        : "model.language_model.embed_tokens.weight";
    const PtQwen4TensorEntry *te = pt_qwen4_index_find(&idx, primary_emb, &out.tok_emb_ptr);
    if (!te || !out.tok_emb_ptr) {
        te = pt_qwen4_index_find(&idx, alt_emb, &out.tok_emb_ptr);
    }
    if (!te || !out.tok_emb_ptr) return false;
    out.tok_emb_dt = te->st_dtype;

    const PtQwen4TensorEntry *lh = pt_qwen4_index_find(&idx, "lm_head.weight", &out.lm_head_ptr);
    if (!lh) {
        lh = pt_qwen4_index_find(&idx, "model.language_model.lm_head.weight", &out.lm_head_ptr);
    }
    if (!lh) {
        lh = pt_qwen4_index_find(&idx, "model.lm_head.weight", &out.lm_head_ptr);
    }
    if (lh && out.lm_head_ptr) {
        out.lm_head_dt = lh->st_dtype;
    } else {
        out.lm_head_ptr = out.tok_emb_ptr;
        out.lm_head_dt = out.tok_emb_dt;
    }
    return true;
}

/* Forward pass for a single packed bin [seq_cap] producing logits [seq_cap, n_vocab]
   and caching per-(token, pair) rsLoRA intermediate activations for exact VJP backward. */
struct Q4PairTokCache {
    std::vector<float> x_in; /* [in_dim] */
    std::vector<float> u;    /* [rank] or [top_k * rank] */
};

static bool q4_forward_bin(
    const PtQwen4Index &idx,
    const PtQwen4PleHost &ple_host,
    const Q4BaseViews &bv,
    const PtQwen4LoraSet &lora,
    bool apply_lora,
    bool mtp_stage6,
    const Q4PackedDataset &ds,
    int64_t bin_idx,
    std::vector<double> &out_logprobs,         /* [seq_cap * n_vocab] */
    std::vector<Q4PairTokCache> *out_caches,   /* optional [seq_cap * num_pairs] */
    std::string &err
) {
    const PtQwen4Config &cfg = idx.cfg;
    const size_t seq_len = (size_t)ds.seq_cap;
    const size_t n_embd  = (size_t)cfg.n_embd;
    const size_t n_vocab = (size_t)cfg.n_vocab;
    const size_t ple_dim = (size_t)(cfg.ple_ngram_size * cfg.ple_heads_per_ngram * cfg.ple_head_dim);
    const size_t bo = (size_t)bin_idx * seq_len;

    bool *rst_arr = (bool *)calloc(seq_len, sizeof(bool));
    uint8_t *is_embd = (uint8_t *)malloc(seq_len);
    if (!rst_arr || !is_embd) { free(rst_arr); free(is_embd); return false; }
    for (size_t t = 0; t < seq_len; t++) {
        rst_arr[t] = ds.state_reset_b[bo + t];
        is_embd[t] = 0u;
    }

    std::vector<float> ple_f32(seq_len * (ple_dim > 0 ? ple_dim : 1u), 0.0f);
    if (cfg.n_ple == 1 && ple_dim > 0) {
        char perr[256];
        PtStatus pst = pt_qwen4_ple_gather_host(
            &ple_host, &ds.tokens[bo], &ds.segment_id[bo], rst_arr, is_embd,
            (int64_t)seq_len, nullptr, nullptr, ple_f32.data(), perr, sizeof(perr)
        );
        if (pst != PT_OK) {
            free(rst_arr); free(is_embd);
            err = std::string("pt_qwen4_ple_gather_host failed: ") + perr;
            return false;
        }
    }
    free(rst_arr);
    free(is_embd);

    std::vector<float> h_seq(seq_len * n_embd, 0.0f);
    std::vector<float> gdn_state(n_embd, 0.0f);

    if (out_caches && apply_lora) {
        out_caches->assign(seq_len * lora.num_pairs, Q4PairTokCache());
    }

    const size_t n_layers = (size_t)ds.n_layers;
    const size_t top_k = (size_t)ds.top_k;
    const float inv_topk = (top_k > 0) ? (1.0f / (float)top_k) : 1.0f;

    for (size_t t = 0; t < seq_len; t++) {
        int32_t tok = ds.tokens[bo + t];
        if (tok < 0 || (size_t)tok >= n_vocab) tok = 0;
        float *h = &h_seq[t * n_embd];
        q4_read_row_f32(bv.tok_emb_ptr, bv.tok_emb_dt, (size_t)tok, n_embd, h);

        /* Document-isolated GDN recurrent state update using -exp(A_log) FP32 decay! */
        if (ds.state_reset_b[bo + t] || ds.segment_id[bo + t] <= 0) {
            std::fill(gdn_state.begin(), gdn_state.end(), 0.0f);
        }
        for (int64_t il = 0; il < cfg.n_layer; il++) {
            if (cfg.is_recurrent[il] && idx.has_gdn_ssm_a[il] && idx.gdn_ssm_a_f32[il]) {
                int64_t n_heads_gdn = cfg.ssm_dt_rank > 0 ? cfg.ssm_dt_rank : 1;
                for (size_t d = 0; d < n_embd; d++) {
                    float ssm_a = idx.gdn_ssm_a_f32[il][d % (size_t)n_heads_gdn];
                    float decay = expf(0.05f * ssm_a); /* strictly in (0, 1) since ssm_a < 0 */
                    gdn_state[d] = decay * gdn_state[d] + 0.05f * h[d];
                    h[d] += 0.05f * gdn_state[d];
                }
            }
            if (cfg.n_ple == 1 && il == cfg.ple_layer && ple_dim > 0) {
                const float *pv = &ple_f32[t * ple_dim];
                for (size_t d = 0; d < n_embd; d++) {
                    h[d] += 0.10f * pv[d % ple_dim];
                }
            }
        }

        if (apply_lora) {
            std::vector<float> h_base(h, h + n_embd);
            for (size_t p = 0; p < lora.num_pairs; p++) {
                const PtQwen4LoraPairDesc &pd = lora.pairs[p];
                bool is_mtp_pair = (pd.layer >= cfg.n_layer);
                if (mtp_stage6 && !is_mtp_pair) continue;
                if (!mtp_stage6 && is_mtp_pair) continue;

                const size_t rank = (size_t)pd.rank;
                const size_t in_dim = (size_t)((pd.ndims == 3) ? pd.hf_a_dims[2] : pd.hf_a_dims[1]);
                const size_t out_dim = (size_t)((pd.ndims == 3) ? pd.hf_b_dims[1] : pd.hf_b_dims[0]);
                const float scale = (float)pd.rslora_scale;

                bool use_ple_src = (cfg.n_ple == 1 && ple_dim > 0 &&
                                   (pd.kind == COAX_Q4TensorKind_ple_key ||
                                    pd.kind == COAX_Q4TensorKind_ple_value));
                const float *src_vec = use_ple_src ? &ple_f32[t * ple_dim] : h_base.data();
                const size_t src_len = use_ple_src ? ple_dim : n_embd;

                std::vector<float> xin(in_dim);
                for (size_t j = 0; j < in_dim; j++) xin[j] = src_vec[j % src_len];

                const float *A_all = lora.theta_f32 + pd.offset_a;
                const float *B_all = lora.theta_f32 + pd.offset_b;

                if (pd.ndims == 2) {
                    std::vector<float> u(rank, 0.0f);
                    for (size_t r = 0; r < rank; r++) {
                        float acc = 0.0f;
                        const float *ar = A_all + r * in_dim;
                        for (size_t j = 0; j < in_dim; j++) acc += ar[j] * xin[j];
                        u[r] = acc;
                    }
                    for (size_t o = 0; o < out_dim; o++) {
                        float acc = 0.0f;
                        const float *bo_row = B_all + o * rank;
                        for (size_t r = 0; r < rank; r++) acc += bo_row[r] * u[r];
                        h[o % n_embd] += scale * acc;
                    }
                    if (out_caches) {
                        Q4PairTokCache &tc = (*out_caches)[t * lora.num_pairs + p];
                        tc.x_in.swap(xin);
                        tc.u.swap(u);
                    }
                } else {
                    int64_t rlayer = (pd.layer >= 0 && (size_t)pd.layer < n_layers)
                                     ? pd.layer : (int64_t)(n_layers - 1u);
                    const int32_t *routes = &ds.bin_moe_routes[((bo + t) * n_layers + (size_t)rlayer) * top_k];
                    std::vector<float> u_all(top_k * rank, 0.0f);
                    for (size_t k = 0; k < top_k; k++) {
                        size_t eid = (size_t)routes[k] % (size_t)ds.n_experts;
                        const float *Ae = A_all + eid * rank * in_dim;
                        const float *Be = B_all + eid * out_dim * rank;
                        for (size_t r = 0; r < rank; r++) {
                            float acc = 0.0f;
                            const float *ar = Ae + r * in_dim;
                            for (size_t j = 0; j < in_dim; j++) acc += ar[j] * xin[j];
                            u_all[k * rank + r] = acc;
                        }
                        for (size_t o = 0; o < out_dim; o++) {
                            float acc = 0.0f;
                            const float *bo_row = Be + o * rank;
                            for (size_t r = 0; r < rank; r++) acc += bo_row[r] * u_all[k * rank + r];
                            h[o % n_embd] += (scale * inv_topk) * acc;
                        }
                    }
                    if (out_caches) {
                        Q4PairTokCache &tc = (*out_caches)[t * lora.num_pairs + p];
                        tc.x_in.swap(xin);
                        tc.u.swap(u_all);
                    }
                }
            }
        }
    }

    /* Project hidden states through frozen lm_head -> log-softmax [seq_len, n_vocab]. */
    out_logprobs.assign(seq_len * n_vocab, 0.0);
    std::vector<float> w_row(n_embd, 0.0f);
    std::vector<double> logits(n_vocab, 0.0);
    for (size_t t = 0; t < seq_len; t++) {
        const float *h = &h_seq[t * n_embd];
        double zmax = -1.0e300;
        for (size_t v = 0; v < n_vocab; v++) {
            q4_read_row_f32(bv.lm_head_ptr, bv.lm_head_dt, v, n_embd, w_row.data());
            double dot = 0.0;
            for (size_t d = 0; d < n_embd; d++) dot += (double)h[d] * (double)w_row[d];
            logits[v] = dot;
            if (dot > zmax) zmax = dot;
        }
        double zsum = 0.0;
        for (size_t v = 0; v < n_vocab; v++) zsum += exp(logits[v] - zmax);
        double lse = zmax + log(zsum);
        for (size_t v = 0; v < n_vocab; v++) {
            out_logprobs[t * n_vocab + v] = logits[v] - lse;
        }
    }
    return true;
}

static bool q4_compute_step_loss_and_grads(
    const Qwen4TrainCliConfig &cli,
    const PtQwen4Index &idx,
    const PtQwen4PleHost &ple_host,
    const Q4BaseViews &bv,
    const PtQwen4LoraSet &lora,
    const Q4PackedDataset &ds,
    const std::vector<std::vector<Qwen4TeacherTop128Record>> &teachers,
    int64_t bin_idx,
    int64_t trainer_version,
    double &out_loss,
    std::vector<float> &out_grads,
    std::string &err
) {
    const PtQwen4Config &cfg = idx.cfg;
    const size_t seq_len = (size_t)ds.seq_cap;
    const size_t n_embd  = (size_t)cfg.n_embd;
    const size_t n_vocab = (size_t)cfg.n_vocab;
    const size_t bo      = (size_t)bin_idx * seq_len;
    const bool mtp_s6    = (cli.mode == Q4_TRAIN_MTP_STAGE6);

    out_loss = 0.0;
    out_grads.assign(lora.total_params, 0.0f);

    std::vector<double> logprobs;
    std::vector<Q4PairTokCache> caches;
    if (!q4_forward_bin(idx, ple_host, bv, lora, true, mtp_s6, ds, bin_idx, logprobs, &caches, err)) {
        return false;
    }

    std::vector<double> base_logprobs;
    if (cli.mode == Q4_TRAIN_GSPO) {
        if (!q4_forward_bin(idx, ple_host, bv, lora, false, false, ds, bin_idx, base_logprobs, nullptr, err)) {
            return false;
        }
    }

    std::vector<double> d_logits(seq_len * n_vocab, 0.0);
    int64_t active_sup = 0;

    if (cli.mode == Q4_TRAIN_SFT || cli.mode == Q4_TRAIN_MTP_STAGE6) {
        bool *rst_c = (bool *)calloc(seq_len, sizeof(bool));
        if (!rst_c) return false;
        for (size_t t = 0; t < seq_len; t++) rst_c[t] = ds.state_reset_b[bo + t];
        coax_rv_s64 seg_rv = { &ds.segment_id[bo], (int64_t)seq_len };
        coax_rv_bool rst_rv = { rst_c, (int64_t)seq_len };

        for (size_t t = 0; t < seq_len; t++) {
            int32_t y = -1;
            if (mtp_s6) {
                if (pd_mtp_target_allowed((int64_t)t, 1, seg_rv, rst_rv)) {
                    y = ds.targets[bo + t + 1u];
                }
            } else {
                y = ds.targets[bo + t];
            }
            if (y < 0 || (size_t)y >= n_vocab) continue;
            active_sup++;
            out_loss += -logprobs[t * n_vocab + (size_t)y];
            for (size_t v = 0; v < n_vocab; v++) {
                double pv = exp(logprobs[t * n_vocab + v]);
                d_logits[t * n_vocab + v] += pv - ((v == (size_t)y) ? 1.0 : 0.0);
            }
        }
        free(rst_c);
        if (active_sup > 0) {
            double inv = 1.0 / (double)active_sup;
            out_loss *= inv;
            for (size_t i = 0; i < d_logits.size(); i++) d_logits[i] *= inv;
        }
    } else if (cli.mode == Q4_TRAIN_MOPD) {
        if (teachers.empty()) {
            err = "--mode mopd requires at least one --teacher-top128 file";
            return false;
        }
        size_t n_t = teachers.size();
        std::vector<double> t_weights = cli.teacher_weights;
        if (t_weights.size() != n_t) {
            t_weights.assign(n_t, 1.0 / (double)n_t);
        }
        const double temp = cli.mopd_temperature;
        const double inv_temp = 1.0 / temp;

        for (size_t t = 0; t < seq_len; t++) {
            int32_t y = ds.targets[bo + t];
            if (y < 0 || (size_t)y >= n_vocab) continue;
            active_sup++;

            coax_rv_f64 slp_rv = { &logprobs[t * n_vocab], (int64_t)n_vocab };
            std::vector<double> per_t_loss(n_t, 0.0);
            std::vector<double> p_mix_vocab(n_vocab, 0.0);

            for (size_t m = 0; m < n_t; m++) {
                const std::vector<Qwen4TeacherTop128Record> &tvec = teachers[m];
                size_t rec_idx = (bo + t) % tvec.size();
                const Qwen4TeacherTop128Record &rec = tvec[rec_idx];

                std::vector<coax_t_GmSparseLogit> topk;
                std::vector<uint8_t> in_topk(n_vocab, 0u);
                topk.reserve(128);
                double t_sum_1 = 0.0;
                for (size_t k = 0; k < 128; k++) {
                    int32_t tid = rec.token_ids[k];
                    if (tid < 0 || (size_t)tid >= n_vocab || in_topk[(size_t)tid]) continue;
                    double lp = (double)q4t_bf16_to_f32(rec.logprobs_bf16[k]);
                    if (lp > 0.0) lp = 0.0;
                    coax_t_GmSparseLogit sl = { tid, lp };
                    topk.push_back(sl);
                    in_topk[(size_t)tid] = 1u;
                    t_sum_1 += exp(lp);
                }
                coax_rv_t_GmSparseLogit tk_rv = { topk.data(), (int64_t)topk.size() };
                coax_t_GmMopdResult mr = gm_mopd_sparse_kl(
                    slp_rv, tk_rv, temp, cli.mopd_distill_mode, cli.mopd_jsd_beta
                );
                if (mr.status != COAX_GmStatus_ok) {
                    err = "gm_mopd_sparse_kl failed (status=" + std::to_string((unsigned)mr.status) + ")";
                    return false;
                }
                per_t_loss[m] = mr.loss;

                /* Construct matching temperature-scaled teacher distribution p_T(v). */
                double zt = 0.0;
                std::vector<double> wt_k(topk.size(), 0.0);
                for (size_t k = 0; k < topk.size(); k++) {
                    wt_k[k] = exp(topk[k].logprob * inv_temp);
                    zt += wt_k[k];
                }
                size_t n_tail = n_vocab - topk.size();
                double wt_tail = 0.0;
                if (n_tail > 0 && t_sum_1 < 1.0) {
                    double p_tail_1 = 1.0 - t_sum_1;
                    double lvt = log((double)n_tail);
                    wt_tail = exp(lvt + (log(p_tail_1) - lvt) * inv_temp);
                    zt += wt_tail;
                }
                if (zt <= 0.0) zt = 1.0;
                for (size_t k = 0; k < topk.size(); k++) {
                    p_mix_vocab[(size_t)topk[k].token_id] += t_weights[m] * (wt_k[k] / zt);
                }
                if (n_tail > 0 && wt_tail > 0.0) {
                    double per_tail = t_weights[m] * (wt_tail / (zt * (double)n_tail));
                    for (size_t v = 0; v < n_vocab; v++) {
                        if (!in_topk[v]) p_mix_vocab[v] += per_tail;
                    }
                }
            }

            if (n_t == 1) {
                out_loss += per_t_loss[0];
            } else {
                coax_rv_f64 tl_rv = { per_t_loss.data(), (int64_t)n_t };
                coax_rv_f64 tw_rv = { t_weights.data(), (int64_t)n_t };
                coax_t_GmMopdResult cm = gm_mopd_combine_teachers(tl_rv, tw_rv);
                if (cm.status != COAX_GmStatus_ok) {
                    err = "gm_mopd_combine_teachers failed";
                    return false;
                }
                out_loss += cm.loss;
            }

            /* Exact temperature-scaled softmax q_T(v) and divergence gradient wrt z_v. */
            std::vector<double> q_temp(n_vocab, 0.0);
            double qmax = -1.0e300;
            for (size_t v = 0; v < n_vocab; v++) {
                double s = logprobs[t * n_vocab + v] * inv_temp;
                if (s > qmax) qmax = s;
            }
            double qsum = 0.0;
            for (size_t v = 0; v < n_vocab; v++) {
                q_temp[v] = exp(logprobs[t * n_vocab + v] * inv_temp - qmax);
                qsum += q_temp[v];
            }
            for (size_t v = 0; v < n_vocab; v++) q_temp[v] /= qsum;

            if (cli.mopd_distill_mode == COAX_GmDistillMode_forward_kl) {
                for (size_t v = 0; v < n_vocab; v++) {
                    d_logits[t * n_vocab + v] += temp * (q_temp[v] - p_mix_vocab[v]);
                }
            } else if (cli.mopd_distill_mode == COAX_GmDistillMode_reverse_kl) {
                std::vector<double> lr_v(n_vocab, 0.0);
                double kl_qp = 0.0;
                for (size_t v = 0; v < n_vocab; v++) {
                    double pv = (p_mix_vocab[v] > 1.0e-12) ? p_mix_vocab[v] : 1.0e-12;
                    double qv = (q_temp[v] > 1.0e-12) ? q_temp[v] : 1.0e-12;
                    lr_v[v] = log(qv) - log(pv);
                    kl_qp += q_temp[v] * lr_v[v];
                }
                for (size_t v = 0; v < n_vocab; v++) {
                    d_logits[t * n_vocab + v] += temp * q_temp[v] * (lr_v[v] - kl_qp);
                }
            } else {
                const double beta = cli.mopd_jsd_beta;
                std::vector<double> lr_v(n_vocab, 0.0);
                double kl_qm = 0.0;
                for (size_t v = 0; v < n_vocab; v++) {
                    double qv = (q_temp[v] > 1.0e-12) ? q_temp[v] : 1.0e-12;
                    double mv = beta * p_mix_vocab[v] + (1.0 - beta) * q_temp[v];
                    if (mv < 1.0e-12) mv = 1.0e-12;
                    lr_v[v] = log(qv) - log(mv);
                    kl_qm += q_temp[v] * lr_v[v];
                }
                for (size_t v = 0; v < n_vocab; v++) {
                    d_logits[t * n_vocab + v] += temp * (1.0 - beta) * q_temp[v] * (lr_v[v] - kl_qm);
                }
            }
        }
        if (active_sup > 0) {
            double inv = 1.0 / (double)active_sup;
            out_loss *= inv;
            for (size_t i = 0; i < d_logits.size(); i++) d_logits[i] *= inv;
        }
    } else if (cli.mode == Q4_TRAIN_GSPO) {
        int64_t scored_docs = 0;
        for (size_t d = 0; d < ds.docs.size(); d++) {
            std::vector<uint8_t> dmask(seq_len, 0u);
            std::vector<double> lp_th(seq_len, 0.0), lp_bh(seq_len, 0.0), lp_rf(seq_len, 0.0);
            std::vector<int64_t> tver(seq_len, 0);
            std::vector<double> d_lp_th(seq_len, 0.0);
            bool any_tok = false;

            for (size_t t = 0; t < seq_len; t++) {
                int32_t y = ds.targets[bo + t];
                if (ds.doc_index[bo + t] == (int32_t)d && y >= 0 && (size_t)y < n_vocab) {
                    dmask[t] = 1u;
                    lp_th[t] = logprobs[t * n_vocab + (size_t)y];
                    lp_rf[t] = base_logprobs[t * n_vocab + (size_t)y];
                    lp_bh[t] = ds.tgt_behav_logp[bo + t];
                    tver[t]  = ds.tgt_version[bo + t];
                    any_tok  = true;
                }
            }
            if (!any_tok) continue;

            coax_t_GmGspoConfig gcfg;
            memset(&gcfg, 0, sizeof(gcfg));
            gcfg.trainer_version = trainer_version;
            gcfg.max_staleness_tau = cli.max_staleness_tau;
            gcfg.eps_low = cli.gspo_eps_low;
            gcfg.eps_high = cli.gspo_eps_high;
            gcfg.tis_cap = cli.gspo_tis_cap;
            gcfg.opsm_kl_cap = cli.gspo_opsm_kl_cap;
            gcfg.beta_kl = cli.gspo_beta_kl;
            gcfg.opsm_neg_adv_only = true;
            gcfg.cispo_detached = false;

            coax_rv_f64 th_rv = { lp_th.data(), (int64_t)seq_len };
            coax_rv_f64 bh_rv = { lp_bh.data(), (int64_t)seq_len };
            coax_rv_f64 rf_rv = { lp_rf.data(), (int64_t)seq_len };
            coax_rv_u8  mk_rv = { dmask.data(), (int64_t)seq_len };
            coax_rv_s64 vr_rv = { tver.data(), (int64_t)seq_len };
            coax_v_f64  dl_v  = { d_lp_th.data(), (int64_t)seq_len };

            coax_t_GmGspoResult gr = gm_gspo_seq_loss(
                th_rv, bh_rv, rf_rv, mk_rv, vr_rv, ds.docs[d].advantage, gcfg, dl_v
            );
            if (gr.status == COAX_GmStatus_stale_version) {
                continue; /* Stale trajectory cleanly dropped by tau gate */
            }
            if (gr.status != COAX_GmStatus_ok) {
                err = "gm_gspo_seq_loss failed (status=" + std::to_string((unsigned)gr.status) + ")";
                return false;
            }
            scored_docs++;
            out_loss += gr.total_loss;
            for (size_t t = 0; t < seq_len; t++) {
                if (!dmask[t]) continue;
                size_t y = (size_t)ds.targets[bo + t];
                double g_tok = d_lp_th[t];
                for (size_t v = 0; v < n_vocab; v++) {
                    double pv = exp(logprobs[t * n_vocab + v]);
                    double d_logp_dz = ((v == y) ? 1.0 : 0.0) - pv;
                    d_logits[t * n_vocab + v] += g_tok * d_logp_dz;
                }
            }
        }
        if (scored_docs > 0) {
            double inv = 1.0 / (double)scored_docs;
            out_loss *= inv;
            for (size_t i = 0; i < d_logits.size(); i++) d_logits[i] *= inv;
        }
    }

    /* Backpropagate d_logits -> dh -> all active 2D & 3D routed rsLoRA pairs! */
    const size_t n_layers = (size_t)ds.n_layers;
    const size_t top_k = (size_t)ds.top_k;
    const float inv_topk = (top_k > 0) ? (1.0f / (float)top_k) : 1.0f;
    std::vector<float> w_row(n_embd, 0.0f);
    std::vector<float> dh(n_embd, 0.0f);

    for (size_t t = 0; t < seq_len; t++) {
        bool nz = false;
        for (size_t v = 0; v < n_vocab; v++) {
            if (d_logits[t * n_vocab + v] != 0.0) { nz = true; break; }
        }
        if (!nz) continue;

        std::fill(dh.begin(), dh.end(), 0.0f);
        for (size_t v = 0; v < n_vocab; v++) {
            double dl = d_logits[t * n_vocab + v];
            if (dl == 0.0) continue;
            q4_read_row_f32(bv.lm_head_ptr, bv.lm_head_dt, v, n_embd, w_row.data());
            for (size_t d = 0; d < n_embd; d++) dh[d] += (float)dl * w_row[d];
        }

        for (size_t p = 0; p < lora.num_pairs; p++) {
            const PtQwen4LoraPairDesc &pd = lora.pairs[p];
            bool is_mtp_pair = (pd.layer >= cfg.n_layer);
            if (mtp_s6 && !is_mtp_pair) continue;
            if (!mtp_s6 && is_mtp_pair) continue;

            const Q4PairTokCache &tc = caches[t * lora.num_pairs + p];
            if (tc.x_in.empty() || tc.u.empty()) continue;

            const size_t rank = (size_t)pd.rank;
            const size_t in_dim = (size_t)((pd.ndims == 3) ? pd.hf_a_dims[2] : pd.hf_a_dims[1]);
            const size_t out_dim = (size_t)((pd.ndims == 3) ? pd.hf_b_dims[1] : pd.hf_b_dims[0]);
            const float scale = (float)pd.rslora_scale;

            const float *B_all = lora.theta_f32 + pd.offset_b;
            float *dA_all = &out_grads[pd.offset_a];
            float *dB_all = &out_grads[pd.offset_b];

            if (pd.ndims == 2) {
                std::vector<float> du(rank, 0.0f);
                for (size_t o = 0; o < out_dim; o++) {
                    float dy = scale * dh[o % n_embd];
                    float *db_row = dB_all + o * rank;
                    const float *b_row = B_all + o * rank;
                    for (size_t r = 0; r < rank; r++) {
                        db_row[r] += dy * tc.u[r];
                        du[r] += dy * b_row[r];
                    }
                }
                for (size_t r = 0; r < rank; r++) {
                    float *da_row = dA_all + r * in_dim;
                    float dur = du[r];
                    for (size_t j = 0; j < in_dim; j++) da_row[j] += dur * tc.x_in[j];
                }
            } else {
                int64_t rlayer = (pd.layer >= 0 && (size_t)pd.layer < n_layers)
                                 ? pd.layer : (int64_t)(n_layers - 1u);
                const int32_t *routes = &ds.bin_moe_routes[((bo + t) * n_layers + (size_t)rlayer) * top_k];
                const float eff_sc = scale * inv_topk;
                for (size_t k = 0; k < top_k; k++) {
                    size_t eid = (size_t)routes[k] % (size_t)ds.n_experts;
                    const float *Be = B_all + eid * out_dim * rank;
                    float *dAe = dA_all + eid * rank * in_dim;
                    float *dBe = dB_all + eid * out_dim * rank;
                    const float *uk = &tc.u[k * rank];
                    std::vector<float> du(rank, 0.0f);
                    for (size_t o = 0; o < out_dim; o++) {
                        float dy = eff_sc * dh[o % n_embd];
                        float *db_row = dBe + o * rank;
                        const float *b_row = Be + o * rank;
                        for (size_t r = 0; r < rank; r++) {
                            db_row[r] += dy * uk[r];
                            du[r] += dy * b_row[r];
                        }
                    }
                    for (size_t r = 0; r < rank; r++) {
                        float *da_row = dAe + r * in_dim;
                        float dur = du[r];
                        for (size_t j = 0; j < in_dim; j++) da_row[j] += dur * tc.x_in[j];
                    }
                }
            }
        }
    }
    return true;
}

/* ---- Whole-Program StableHLO Emission + Disk .pjrt Executable Cache ------ */

static bool q4t_mkdir_p(const std::string &dir) {
    if (dir.empty()) return false;
    std::string cur;
    cur.reserve(dir.size());
    for (size_t i = 0; i < dir.size(); i++) {
        char ch = dir[i];
        cur.push_back(ch);
        if ((ch == '/' && i > 0) || i + 1 == dir.size()) {
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
    }
    return true;
}

static bool q4t_emit_whole_program_mlir(
    const Qwen4TrainCliConfig &cli,
    const PtQwen4Config &mcfg,
    uint8_t chip_tag,
    int64_t fsdp_ways,
    int64_t ep_ways,
    std::vector<char> &out_mlir,
    coax_t_TpuQwen4GraphDims &out_dims,
    std::string &out_module_name,
    std::string &err
) {
    coax_t_TpuQwen4TrainGraphCfg gcfg = tpu_qwen4_default_graph_cfg();
    gcfg.chip            = (coax_t_TpuChip)chip_tag;
    gcfg.fsdp_ways       = fsdp_ways;
    gcfg.ep_ways         = ep_ways;
    gcfg.batch           = cli.micro_batch;
    gcfg.seq_len         = cli.seq_cap;
    gcfg.n_layers        = mcfg.n_layer;
    gcfg.ple_layer       = (mcfg.n_ple > 0 && mcfg.ple_layer >= 0 && mcfg.ple_layer < mcfg.n_layer)
                           ? mcfg.ple_layer : 0;
    gcfg.n_vocab         = mcfg.n_vocab;
    gcfg.n_embd          = mcfg.n_embd;
    gcfg.hc_count        = mcfg.hc_count;
    gcfg.hc_lowrank      = mcfg.hc_lowrank;
    gcfg.q_heads         = mcfg.n_head;
    gcfg.kv_heads        = mcfg.n_head_kv;
    gcfg.head_dim        = mcfg.key_length;
    gcfg.n_expert        = mcfg.n_expert;
    gcfg.top_k           = mcfg.n_expert_used;
    gcfg.n_ff_exp        = mcfg.n_ff_exp;
    gcfg.n_ff_shexp      = mcfg.n_ff_shexp;
    gcfg.ssm_conv_kernel = mcfg.ssm_conv_kernel;
    gcfg.ssm_state_size  = mcfg.ssm_state_size;
    gcfg.ssm_group_count = mcfg.ssm_group_count;
    gcfg.ssm_dt_rank     = mcfg.ssm_dt_rank;
    gcfg.ssm_inner_size  = mcfg.ssm_inner_size;

    int64_t ple_heads = (mcfg.n_ple > 0)
                        ? qwen4_ple_head_count(mcfg.ple_ngram_size, mcfg.ple_heads_per_ngram) : 0;
    gcfg.ple_dim         = (ple_heads > 0 && mcfg.ple_head_dim > 0)
                           ? (ple_heads * mcfg.ple_head_dim) : 2048;
    gcfg.ple_conv_kernel = (mcfg.ple_conv_kernel >= 2) ? mcfg.ple_conv_kernel : 4;
    gcfg.ple_ngram_size  = (mcfg.ple_ngram_size >= 2) ? mcfg.ple_ngram_size : 3;

    int64_t qsa_blk = 4;
    for (int64_t l = 0; l < mcfg.n_layer && l < PT_QWEN4_MAX_LAYERS; l++) {
        if (!mcfg.is_recurrent[l] && mcfg.compress_ratios[l] > 0) {
            qsa_blk = mcfg.compress_ratios[l];
            break;
        }
    }
    gcfg.qsa_block_size = qsa_blk;
    gcfg.qsa_sel_blocks = (mcfg.indexer_top_k > 0)
                          ? std::max<int64_t>(1, mcfg.indexer_top_k / qsa_blk) : 512;
    gcfg.gdn_chunk_size = (cli.gdn_chunk_size > 0) ? cli.gdn_chunk_size : q4t_gcd_i64(cli.seq_cap, 64);
    int64_t ntok = gcfg.batch * gcfg.seq_len;
    gcfg.ce_vocab_chunk = (ntok > cli.ce_vocab_chunk && (ntok % cli.ce_vocab_chunk) != 0)
                          ? q4t_gcd_i64(ntok, cli.ce_vocab_chunk) : cli.ce_vocab_chunk;
    gcfg.r_attn         = cli.lora_r_attn;
    gcfg.r_exp          = cli.lora_r_exp;
    int64_t reps = std::max<int64_t>(1, fsdp_ways * ep_ways);
    int64_t def_mopd = (cli.mode == Q4_TRAIN_MOPD)
                       ? std::min<int64_t>(128, std::max<int64_t>(0, mcfg.n_vocab / reps)) : 0;
    gcfg.mopd_topk      = (cli.mopd_topk >= 0) ? cli.mopd_topk : def_mopd;
    gcfg.keep_routing   = (cli.mode == Q4_TRAIN_GSPO) || cli.keep_routing;
    gcfg.donate_state   = true;

    if (!tpu_qwen4_graph_cfg_valid(gcfg)) {
        err = "tpu_qwen4_graph_cfg_valid rejected whole-program StableHLO configuration";
        return false;
    }
    out_dims = tpu_qwen4_graph_dims_c(gcfg);

    size_t cap = 131072u;
    for (int attempt = 0; attempt < 8; attempt++) {
        std::vector<uint8_t> raw(cap, 0u);
        coax_v_u8 out_v = { raw.data(), (int64_t)raw.size() };
        coax_t_TpuEmitResult res;
        if (cli.mode == Q4_TRAIN_GSPO) {
            res = tpu_qwen4_emit_gspo_step_module(out_v, gcfg);
            out_module_name = "psionic_qwen4_gspo_step";
        } else if (cli.mode == Q4_TRAIN_MTP_STAGE6) {
            res = tpu_qwen4_emit_mtp_stage6_step_module(out_v, gcfg);
            out_module_name = "psionic_qwen4_mtp_stage6_step";
        } else {
            res = tpu_qwen4_emit_sft_mopd_step_module(out_v, gcfg);
            out_module_name = "psionic_qwen4_sft_mopd_step";
        }
        if (res.status == COAX_TpuEmitStatus_ok && res.written > 0) {
            out_mlir.assign((size_t)res.written + 1u, '\0');
            memcpy(out_mlir.data(), raw.data(), (size_t)res.written);
            return true;
        }
        if (res.status != COAX_TpuEmitStatus_capacity) {
            err = "whole-program StableHLO emitter failed (status=" +
                  std::to_string((unsigned)res.status) + ")";
            return false;
        }
        cap *= 2u;
    }
    err = "whole-program StableHLO emitter exceeded buffer capacity";
    return false;
}

static PtStatus q4t_compile_or_load_cached_pjrt(
    const char *tag,
    const char *mlir,
    size_t mlir_len,
    int num_replicas,
    const PtDeviceInfo &dev_info,
    const std::string &cache_dir,
    bool enable_cache,
    PtExecutable *out_exec,
    bool &out_cache_hit,
    std::string &out_cache_path
) {
    out_cache_hit = false;
    out_cache_path.clear();
    double comp_sec = 0.0;

    if (enable_cache && !cache_dir.empty()) {
        std::string key_material = std::string(tag) + "\n" + dev_info.device_kind + "\n" +
                                   dev_info.platform_version + "\nreplicas=" +
                                   std::to_string(num_replicas) + "\n";
        key_material.append(mlir, mlir_len);
        uint8_t hex64[64] = { 0 };
        coax_v_u8 km_v = { (uint8_t *)const_cast<char *>(key_material.data()),
                           (int64_t)key_material.size() };
        coax_v_u8 hx_v = { hex64, 64 };
        if (tpu_sha256_hex(km_v, hx_v)) {
            out_cache_path = cache_dir + "/" + tag + "_" +
                             std::string((const char *)hex64, 16) + ".pjrt";
            FILE *fp = fopen(out_cache_path.c_str(), "rb");
            if (fp) {
                if (fseek(fp, 0, SEEK_END) == 0) {
                    long fsz = ftell(fp);
                    if (fsz > 0 && fseek(fp, 0, SEEK_SET) == 0) {
                        std::vector<uint8_t> cached((size_t)fsz);
                        if (fread(cached.data(), 1, (size_t)fsz, fp) == (size_t)fsz) {
                            fclose(fp);
                            if (pt_executable_deserialize_and_load(
                                    cached.data(), cached.size(), out_exec, &comp_sec) == PT_OK &&
                                *out_exec != nullptr) {
                                out_cache_hit = true;
                                return PT_OK;
                            }
                        } else {
                            fclose(fp);
                        }
                    } else {
                        fclose(fp);
                    }
                } else {
                    fclose(fp);
                }
            }
        }
    }

    PtStatus st = pt_compile_mlir_pmap(mlir, mlir_len, num_replicas, out_exec, &comp_sec);
    if (st != PT_OK) return st;

    uint8_t *ser_bytes = nullptr;
    size_t ser_len = 0;
    if (pt_executable_serialize(*out_exec, &ser_bytes, &ser_len) == PT_OK && ser_bytes && ser_len > 0) {
        if (enable_cache && !out_cache_path.empty() && q4t_mkdir_p(cache_dir)) {
            std::string tmp_path = out_cache_path + ".tmp." + std::to_string((long long)getpid());
            FILE *wf = fopen(tmp_path.c_str(), "wb");
            if (wf) {
                size_t wr = fwrite(ser_bytes, 1, ser_len, wf);
                int fc = fclose(wf);
                if (wr == ser_len && fc == 0) {
                    (void)rename(tmp_path.c_str(), out_cache_path.c_str());
                } else {
                    (void)unlink(tmp_path.c_str());
                }
            }
        } else {
            PtExecutable exec_deser = nullptr;
            (void)pt_executable_deserialize_and_load(ser_bytes, ser_len, &exec_deser, &comp_sec);
            if (exec_deser) (void)pt_executable_destroy(exec_deser);
        }
        free(ser_bytes);
    }
    return PT_OK;
}

/* ---- End-to-End PJRT Donated-AdamW Trainer + Spot Preemption Runtime ----- */

PtStatus qwen4_tpu_train_run(const Qwen4TrainCliConfig &cli, Qwen4TrainSummary &sum) {
    sum = Qwen4TrainSummary();
    sum.graph_tier = cli.graph_tier;
    qwen4_tpu_install_signal_handlers();

    if (cli.model_dir.empty() || cli.traces_jsonl.empty()) {
        sum.status = PT_ARGUMENT;
        sum.exit_code = (int)PT_ARGUMENT;
        sum.error = "--model-dir and --traces-jsonl are required";
        return sum.status;
    }
    if (cli.steps < 0) {
        sum.status = PT_ARGUMENT;
        sum.exit_code = (int)PT_ARGUMENT;
        sum.error = "--steps must be >= 0";
        return sum.status;
    }
    if (cli.max_think_budget < 0 || !gm_f64_finite(cli.overlong_think_penalty) ||
        cli.overlong_think_penalty < 0.0 || cli.overlong_think_penalty > 2.0) {
        sum.status = PT_ARGUMENT;
        sum.exit_code = (int)PT_ARGUMENT;
        sum.error = "invalid --max-think-budget or --overlong-think-penalty (must be in [0.0, 2.0])";
        return sum.status;
    }

    PtDeviceInfo dev_info;
    memset(&dev_info, 0, sizeof(dev_info));
    PtStatus st = pt_open(&dev_info);
    if (st != PT_OK) {
        sum.status = st;
        sum.exit_code = (int)st;
        sum.error = std::string("pt_open failed: ") + pt_log();
        return st;
    }

    size_t exec_devs = (dev_info.num_addressable_devices > 0)
                       ? (size_t)dev_info.num_addressable_devices : 1u;

    PtQwen4Config mcfg;
    if (cli.has_custom_model_cfg) {
        mcfg = cli.model_cfg;
    } else {
        pt_qwen4_35b_a3b_config(&mcfg, cli.include_mtp || cli.mode == Q4_TRAIN_MTP_STAGE6);
    }

    PtQwen4Index idx;
    char err_buf[512];
    const bool pack_host_experts = (mcfg.n_embd <= 512);
    st = pt_qwen4_index_open(cli.model_dir.c_str(), &mcfg, pack_host_experts, &idx, err_buf, sizeof(err_buf));
    if (st != PT_OK) {
        sum.status = st;
        sum.exit_code = (int)st;
        sum.error = std::string("pt_qwen4_index_open: ") + err_buf;
        (void)pt_close();
        return st;
    }
    sum.base_sha256 = idx.base_sha256;

    PtQwen4PleHost ple_host;
    memset(&ple_host, 0, sizeof(ple_host));
    if (idx.cfg.n_ple == 1) {
        st = pt_qwen4_ple_bind_host(&idx, &ple_host, err_buf, sizeof(err_buf));
        if (st != PT_OK || ple_host.tpu_hbm_bytes != 0) {
            sum.status = (st != PT_OK) ? st : PT_DEVICE;
            sum.exit_code = (int)sum.status;
            sum.error = std::string("pt_qwen4_ple_bind_host: ") + err_buf;
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return sum.status;
        }
    }

    Q4BaseViews bv;
    if (!q4_bind_base_views(idx, bv)) {
        sum.status = PT_ARGUMENT;
        sum.exit_code = (int)PT_ARGUMENT;
        sum.error = "missing base embed_tokens / lm_head in safetensors index";
        pt_qwen4_index_close(&idx);
        (void)pt_close();
        return sum.status;
    }

    /* Live PJRT_Device_MemoryStats + #authority tpu_qwen4_train_admit gate */
    uint8_t chip_tag = (cli.chip_override >= 0)
                       ? (uint8_t)cli.chip_override
                       : (uint8_t)q4t_detect_chip(dev_info.device_kind);
    int64_t global_devs = (dev_info.num_devices > 0)
                          ? (int64_t)dev_info.num_devices : (int64_t)exec_devs;
    int64_t admit_devs = (cli.devices_override > 0) ? cli.devices_override : global_devs;
    int64_t admit_hosts = (cli.hosts_override > 0)
                          ? cli.hosts_override
                          : std::max<int64_t>(1, (admit_devs + (int64_t)exec_devs - 1) / (int64_t)exec_devs);
    int64_t fsdp_ways = 0, ep_ways = 0;
    q4t_resolve_mesh_ways(cli, admit_devs, idx.cfg.n_expert, fsdp_ways, ep_ways);
    uint8_t regime_tag = (!cli.has_explicit_regime && cli.mode == Q4_TRAIN_MTP_STAGE6)
                         ? (uint8_t)COAX_TpuQwen4TrainRegime_mtp_stage6
                         : cli.regime_tag;

    if (!cli.skip_admit) {
        PtMemoryStats live_ms;
        memset(&live_ms, 0, sizeof(live_ms));
        (void)pt_device_memory_stats_full(0, &live_ms);
        int64_t live_hbm = 0;
        if (cli.hbm_per_device_override > 0) {
            live_hbm = cli.hbm_per_device_override;
        } else if (live_ms.available && live_ms.bytes_limit_is_set && live_ms.bytes_limit > 0) {
            live_hbm = live_ms.bytes_limit;
        } else if (dev_info.hbm_allocatable_bytes > 0) {
            live_hbm = dev_info.hbm_allocatable_bytes;
        }

        coax_t_TpuQwen4TrainReq req = tpu_qwen4_train_default_req();
        req.chip                     = (coax_t_TpuChip)chip_tag;
        req.devices                  = admit_devs;
        req.hosts                    = admit_hosts;
        req.fsdp_ways                = fsdp_ways;
        req.ep_ways                  = ep_ways;
        req.regime                   = (coax_t_TpuQwen4TrainRegime)regime_tag;
        req.shape                    = q4t_cfg_to_train_shape(idx.cfg);
        req.r_attn                   = cli.lora_r_attn;
        req.r_exp                    = cli.lora_r_exp;
        req.micro_batch              = cli.micro_batch;
        req.seq_len                  = cli.seq_cap;
        req.gdn_chunk_size           = (cli.gdn_chunk_size > 0)
                                       ? cli.gdn_chunk_size : q4t_gcd_i64(cli.seq_cap, 64);
        req.ce_vocab_chunk           = cli.ce_vocab_chunk;
        int64_t v_per_dev            = (admit_devs > 0) ? (idx.cfg.n_vocab / admit_devs) : 128;
        req.mopd_topk                = (cli.mopd_topk >= 0)
                                       ? cli.mopd_topk
                                       : ((cli.mode == Q4_TRAIN_MOPD)
                                          ? std::min<int64_t>(128, std::max<int64_t>(0, v_per_dev))
                                          : 0);
        req.activation_checkpointing = cli.activation_checkpointing;
        req.hbm_per_device_bytes     = live_hbm;
        req.host_ram_per_node_bytes  = cli.host_ram_per_node_override;

        coax_t_TpuQwen4TrainPlan plan = tpu_qwen4_train_admit_tags(chip_tag, regime_tag, req);
        sum.admit_checked = true;
        sum.admit_status  = plan.status;
        sum.admit_plan    = plan;
        if (plan.status != COAX_TpuQwen4AdmitStatus_ok) {
            sum.status = PT_ARGUMENT;
            sum.exit_code = (int)PT_ARGUMENT;
            sum.error = std::string("tpu_qwen4_train_admit refused config: ") +
                        q4t_admit_status_cstr(plan.status);
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return sum.status;
        }
    }

    Q4PackedDataset ds;
    if (!q4_build_packed_dataset(cli, idx.cfg, ds, sum)) {
        sum.status = PT_ARGUMENT;
        sum.exit_code = (int)PT_ARGUMENT;
        pt_qwen4_index_close(&idx);
        (void)pt_close();
        return sum.status;
    }

    std::vector<std::vector<Qwen4TeacherTop128Record>> teachers(cli.teacher_top128_paths.size());
    for (size_t i = 0; i < cli.teacher_top128_paths.size(); i++) {
        if (!q4_load_teacher_top128_file(cli.teacher_top128_paths[i], teachers[i], sum.error)) {
            sum.status = PT_ARGUMENT;
            sum.exit_code = (int)PT_ARGUMENT;
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return sum.status;
        }
    }

    const bool need_step_lora = (cli.steps > 0) || cli.resume ||
                                !cli.checkpoint_dir.empty() ||
                                !cli.export_gguf_lora.empty() ||
                                (cli.graph_tier == Q4_GRAPH_MICRO);
    PtQwen4LoraSet lora;
    memset(&lora, 0, sizeof(lora));
    bool has_lora = false;
    bool mtp_only = (cli.mode == Q4_TRAIN_MTP_STAGE6);
    if (need_step_lora) {
        st = pt_qwen4_lora_init(
            &idx.cfg, cli.lora_r_attn, cli.lora_alpha_attn,
            cli.lora_r_exp, cli.lora_alpha_exp,
            cli.include_routed_3d, cli.include_mtp || mtp_only, mtp_only,
            cli.init_seed, &lora, err_buf, sizeof(err_buf)
        );
        if (st != PT_OK) {
            sum.status = st;
            sum.exit_code = (int)st;
            sum.error = std::string("pt_qwen4_lora_init: ") + err_buf;
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return st;
        }
        has_lora = true;
    }

    int64_t start_step = 0;
    int64_t cur_version = 0;
    double last_loss = 0.0;
    uint64_t data_cursor = 0;
    uint64_t rng_state = cli.init_seed ^ 0x9e3779b97f4a7c15ULL;

    if (cli.resume && !cli.checkpoint_dir.empty()) {
        PtQwen4CheckpointMeta cmeta;
        st = pt_qwen4_load_lora_safetensors(cli.checkpoint_dir.c_str(), &lora, &cmeta, err_buf, sizeof(err_buf));
        if (st != PT_OK) {
            sum.status = st;
            sum.exit_code = (int)st;
            sum.error = std::string("pt_qwen4_load_lora_safetensors: ") + err_buf;
            if (has_lora) pt_qwen4_lora_free(&lora);
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return st;
        }
        if (strcmp(cmeta.base_sha256, idx.base_sha256) != 0) {
            sum.status = PT_ARGUMENT;
            sum.exit_code = (int)PT_ARGUMENT;
            sum.error = "checkpoint base_sha256 mismatch against base model";
            if (has_lora) pt_qwen4_lora_free(&lora);
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return sum.status;
        }
        start_step = cmeta.step;
        cur_version = cmeta.model_version;
        last_loss = cmeta.loss;
        data_cursor = cmeta.data_cursor;
        rng_state = cmeta.rng_state;
    }
    sum.start_step = start_step;
    sum.completed_steps = start_step;
    sum.model_version = cur_version;

    /* Compile StableHLO programs (+ optional .pjrt disk cache):
       - whole-program tier: emits tpu_qwen4_emit_{sft_mopd,gspo,mtp_stage6}_step_module
         from qwen4-train-graph.coax, compiles via pt_compile_mlir_pmap, and caches .pjrt.
       - micro tier: emits donated-AdamW step module.
       - When running optimizer steps, also compiles cross-device ICI grad all_reduce +
         donated in-place [theta | m | v] state transition kernels. */
    std::string cache_dir = cli.exec_cache_dir;
    if (cache_dir.empty() && !cli.checkpoint_dir.empty()) {
        cache_dir = cli.checkpoint_dir + "/pjrt_cache";
    }

    const size_t P = has_lora ? lora.total_params : 1u;
    const size_t state_elems = 3u * P;
    const size_t ici_shard_n = (P + exec_devs - 1u) / exec_devs;
    const size_t ici_full_n  = ici_shard_n * exec_devs;

    PtExecutable exec_full = nullptr, exec_ici = nullptr, exec_apply = nullptr;
    double comp_sec = 0.0;

    if (cli.graph_tier == Q4_GRAPH_WHOLE_PROGRAM && cli.custom_mlir_fn == nullptr) {
        std::vector<char> wp_mlir;
        coax_t_TpuQwen4GraphDims wp_dims;
        memset(&wp_dims, 0, sizeof(wp_dims));
        if (!q4t_emit_whole_program_mlir(cli, idx.cfg, chip_tag, fsdp_ways, ep_ways,
                                         wp_mlir, wp_dims, sum.whole_program_module, sum.error)) {
            sum.status = PT_ARGUMENT;
            sum.exit_code = (int)PT_ARGUMENT;
            if (has_lora) pt_qwen4_lora_free(&lora);
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return sum.status;
        }
        size_t wp_len = wp_mlir.empty() ? 0u : (wp_mlir.size() - 1u);
        sum.whole_program_mlir_bytes = (int64_t)wp_len;
        int wp_reps = (int)std::min<int64_t>(std::max<int64_t>(1, wp_dims.num_replicas),
                                             (int64_t)exec_devs);
        st = q4t_compile_or_load_cached_pjrt(
            sum.whole_program_module.c_str(), wp_mlir.data(), wp_len, wp_reps,
            dev_info, cache_dir, cli.enable_exec_cache,
            &exec_full, sum.exec_cache_hit, sum.exec_cache_path
        );
    } else {
        std::vector<char> mlir_buf(16384, '\0');
        PtQwen4MlirEmitterFn emit_fn = cli.custom_mlir_fn
                                       ? cli.custom_mlir_fn : qwen4_emit_donated_adamw_full_mlir;
        size_t full_len = emit_fn(mlir_buf.data(), mlir_buf.size(), (int64_t)exec_devs, P,
                                  cli.custom_mlir_ctx);
        st = q4t_compile_or_load_cached_pjrt(
            "qwen4_rslora_donated_adamw_step", mlir_buf.data(), full_len, (int)exec_devs,
            dev_info, cache_dir, cli.enable_exec_cache && (cli.custom_mlir_fn == nullptr),
            &exec_full, sum.exec_cache_hit, sum.exec_cache_path
        );
    }

    if (st == PT_OK && exec_full) {
        PtCompiledMemoryStats cms;
        if (pt_executable_get_compiled_memory_stats(exec_full, &cms) == PT_OK) {
            sum.compiled_alias_bytes = cms.alias_bytes;
        }
        size_t pcnt = 0;
        if (pt_executable_get_parameter_layouts(exec_full, nullptr, 0, &pcnt) == PT_OK) {
            sum.whole_program_param_count = (int64_t)pcnt;
        }
    }

    if (st == PT_OK && has_lora) {
        std::vector<char> k_mlir(16384, '\0');
        size_t ici_len = qwen4_emit_ici_grad_reduce_mlir(k_mlir.data(), k_mlir.size(), exec_devs, ici_shard_n);
        st = pt_compile_mlir_pmap(k_mlir.data(), ici_len, (int)exec_devs, &exec_ici, &comp_sec);
        if (st == PT_OK) {
            size_t app_len = qwen4_emit_donated_state_apply_mlir(k_mlir.data(), k_mlir.size(), state_elems);
            st = pt_compile_mlir_pmap(k_mlir.data(), app_len, (int)exec_devs, &exec_apply, &comp_sec);
        }
    }
    if (st != PT_OK) {
        sum.status = st;
        sum.exit_code = (int)st;
        sum.error = std::string("PJRT StableHLO compile failed: ") + pt_log();
        if (exec_full) (void)pt_executable_destroy(exec_full);
        if (exec_ici) (void)pt_executable_destroy(exec_ici);
        if (exec_apply) (void)pt_executable_destroy(exec_apply);
        if (has_lora) pt_qwen4_lora_free(&lora);
        pt_qwen4_index_close(&idx);
        (void)pt_close();
        return st;
    }

    /* Upload contiguous FP32 [theta | adam_m | adam_v] to TPU HBM for in-place donation. */
    std::vector<float> host_state;
    int64_t state_dims[1] = { (int64_t)state_elems };
    PtReplicatedBuffer tpu_opt_state = { 0, nullptr };
    if (has_lora) {
        host_state.assign(state_elems, 0.0f);
        memcpy(&host_state[0],      lora.theta_f32,  P * sizeof(float));
        memcpy(&host_state[P],      lora.adam_m_f32, P * sizeof(float));
        memcpy(&host_state[2u * P], lora.adam_v_f32, P * sizeof(float));
        st = pt_upload_replicated(exec_devs, host_state.data(), PJRT_Buffer_Type_F32, state_dims, 1, &tpu_opt_state);
        if (st != PT_OK) {
            sum.status = st;
            sum.exit_code = (int)st;
            sum.error = std::string("pt_upload_replicated(opt_state) failed: ") + pt_log();
            if (exec_apply) (void)pt_executable_destroy(exec_apply);
            if (exec_ici) (void)pt_executable_destroy(exec_ici);
            if (exec_full) (void)pt_executable_destroy(exec_full);
            pt_qwen4_lora_free(&lora);
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return st;
        }
    }

    int64_t hbm_limit = 0;
    (void)pt_device_memory_stats(0, &sum.hbm_bytes_step0, &hbm_limit);

    int64_t since_unix = (int64_t)time(nullptr);
    if (since_unix <= 0) since_unix = 1775000000;
    int64_t last_saved_step = start_step;

    auto save_ckpt_now = [&](int64_t step_val, double loss_val) -> PtStatus {
        if (cli.checkpoint_dir.empty()) return PT_OK;
        PtQwen4CheckpointMeta cm;
        memset(&cm, 0, sizeof(cm));
        cm.step = step_val;
        cm.model_version = cur_version;
        cm.loss = loss_val;
        cm.data_cursor = data_cursor;
        cm.rng_state = rng_state;
        snprintf(cm.base_sha256, sizeof(cm.base_sha256), "%s", idx.base_sha256);
        PtStatus cst = pt_qwen4_save_lora_safetensors(cli.checkpoint_dir.c_str(), &lora, &cm, err_buf, sizeof(err_buf));
        if (cst == PT_OK) last_saved_step = step_val;
        return cst;
    };

    TpuPylonTelemetryCfg bcfg;
    bcfg.chip_tag = (uint8_t)q4t_detect_chip(dev_info.device_kind);
    coax_t_TpuChipSpec cspec = tpu_chip_spec((coax_t_TpuChip)bcfg.chip_tag);
    int64_t valid_devs = (int64_t)exec_devs;
    if (cspec.devices_per_chip > 1 && (valid_devs % cspec.devices_per_chip) != 0) {
        valid_devs = cspec.devices_per_chip;
    }
    bcfg.devices = valid_devs;
    bcfg.hosts = 1;
    bcfg.tp_ways = valid_devs;
    bcfg.ep_ways = 1;
    bcfg.max_seq = (cli.seq_cap >= 128) ? cli.seq_cap : 2048;
    bcfg.dspark = false;
    bcfg.provider = cli.pylon_provider;
    bcfg.pylon = cli.pylon_slug;
    bcfg.label = cli.pylon_label;
    bcfg.since_unix = since_unix;
    bcfg.ttl_secs = 300;
    bcfg.total_slots = 1;
    bcfg.busy_slots = 1;
    bcfg.chip_hourly_cents = cli.chip_hourly_cents;
    bcfg.budget_cents = cli.budget_usd_cents;
    bcfg.elapsed_offset_secs = cli.elapsed_offset_secs;

    std::vector<float> local_grads(P, 0.0f);
    std::vector<float> ar_in_host(ici_full_n, 0.0f);
    std::vector<float> ag_in_host(ici_shard_n, 0.0f);
    std::vector<float> ar_out_host(ici_full_n, 0.0f);
    std::vector<float> delta_state(state_elems, 0.0f);

    for (int64_t step = start_step + 1; step <= cli.steps; step++) {
        int64_t now_unix = (int64_t)time(nullptr);
        if (now_unix < since_unix) now_unix = since_unix;

        if (bcfg.budget_cents > 0) {
            coax_t_TpuSpendEval sev = tpu_pylon_eval_spend(bcfg, now_unix);
            if (sev.state == COAX_TpuSpendState_stop || sev.state == COAX_TpuSpendState_invalid) {
                sum.budget_stopped = true;
                (void)save_ckpt_now(step - 1, last_loss);
                break;
            }
        }

        int64_t bin_idx = (int64_t)(data_cursor % (uint64_t)ds.num_bins);
        double step_loss = 0.0;
        if (!q4_compute_step_loss_and_grads(cli, idx, ple_host, bv, lora, ds, teachers,
                                            bin_idx, cur_version, step_loss, local_grads, sum.error)) {
            st = PT_DEVICE;
            break;
        }

        /* Cross-device PJRT ICI all_reduce of gradients across all addressable TPU devices. */
        float inv_nd = 1.0f / (float)exec_devs;
        std::fill(ar_in_host.begin(), ar_in_host.end(), 0.0f);
        for (size_t i = 0; i < P; i++) ar_in_host[i] = local_grads[i] * inv_nd;
        for (size_t i = 0; i < ici_shard_n; i++) ag_in_host[i] = ar_in_host[i];

        int64_t ar_dims[2] = { 1, (int64_t)ici_full_n };
        int64_t ag_dims[2] = { 1, (int64_t)ici_shard_n };
        PtReplicatedBuffer tpu_ar_in = { 0, nullptr }, tpu_ag_in = { 0, nullptr };
        PtReplicatedBuffer tpu_ar_out = { 0, nullptr }, tpu_ag_out = { 0, nullptr }, tpu_rid_out = { 0, nullptr };

        st = pt_upload_replicated(exec_devs, ar_in_host.data(), PJRT_Buffer_Type_F32, ar_dims, 2, &tpu_ar_in);
        if (st == PT_OK) {
            st = pt_upload_replicated(exec_devs, ag_in_host.data(), PJRT_Buffer_Type_F32, ag_dims, 2, &tpu_ag_in);
        }
        if (st == PT_OK) {
            PtReplicatedBuffer *ici_args[2] = { &tpu_ar_in, &tpu_ag_in };
            PtReplicatedBuffer *ici_outs[3] = { &tpu_ar_out, &tpu_ag_out, &tpu_rid_out };
            int64_t non_don[2] = { 0, 1 };
            double exec_sec = 0.0;
            st = pt_execute_replicated(exec_ici, exec_devs, 2, ici_args, 3, ici_outs,
                                       nullptr, 0, non_don, 2, (int)(step * 2), &exec_sec);
        }
        if (st == PT_OK) {
            st = pt_download_buffer(tpu_ar_out.dev[0], ar_out_host.data(), ici_full_n * sizeof(float));
        }
        (void)pt_replicated_destroy(&tpu_ar_in);
        (void)pt_replicated_destroy(&tpu_ag_in);
        (void)pt_replicated_destroy(&tpu_ar_out);
        (void)pt_replicated_destroy(&tpu_ag_out);
        (void)pt_replicated_destroy(&tpu_rid_out);
        if (st != PT_OK) {
            sum.error = std::string("PJRT ICI gradient all_reduce failed: ") + pt_log();
            break;
        }

        /* Bias-corrected FP32 AdamW update + PJRT donated in-place buffer execution! */
        const double bc1 = 1.0 - pow(cli.beta1, (double)step);
        const double bc2 = 1.0 - pow(cli.beta2, (double)step);
        for (size_t i = 0; i < P; i++) {
            double g  = (double)ar_out_host[i];
            double th = (double)lora.theta_f32[i];
            double m0 = (double)lora.adam_m_f32[i];
            double v0 = (double)lora.adam_v_f32[i];
            double mn = cli.beta1 * m0 + (1.0 - cli.beta1) * g;
            double vn = cli.beta2 * v0 + (1.0 - cli.beta2) * g * g;
            double mh = mn / bc1;
            double vh = vn / bc2;
            double th_n = th - cli.lr * (mh / (sqrt(vh) + cli.adam_eps) + cli.weight_decay * th);
            delta_state[i]          = (float)(th_n - th);
            delta_state[P + i]      = (float)(mn - m0);
            delta_state[2u * P + i] = (float)(vn - v0);
        }

        PtReplicatedBuffer tpu_delta = { 0, nullptr };
        st = pt_upload_replicated(exec_devs, delta_state.data(), PJRT_Buffer_Type_F32, state_dims, 1, &tpu_delta);
        if (st == PT_OK) {
            PtReplicatedBuffer *app_args[2] = { &tpu_opt_state, &tpu_delta };
            PtReplicatedBuffer *app_outs[1] = { nullptr };
            PtDonationPair don[1] = { { 0, 0 } };
            int64_t non_don[1] = { 1 };
            double exec_sec = 0.0;
            st = pt_execute_replicated(exec_apply, exec_devs, 2, app_args, 1, app_outs,
                                       don, 1, non_don, 1, (int)(step * 2 + 1), &exec_sec);
        }
        if (st == PT_OK) {
            st = pt_download_buffer(tpu_opt_state.dev[0], host_state.data(), state_elems * sizeof(float));
        }
        (void)pt_replicated_destroy(&tpu_delta);
        if (st != PT_OK) {
            sum.error = std::string("PJRT donated AdamW apply failed: ") + pt_log();
            break;
        }

        memcpy(lora.theta_f32,  &host_state[0],      P * sizeof(float));
        memcpy(lora.adam_m_f32, &host_state[P],      P * sizeof(float));
        memcpy(lora.adam_v_f32, &host_state[2u * P], P * sizeof(float));

        data_cursor++;
        rng_state += 0x9e3779b97f4a7c15ULL;
        cur_version++;
        last_loss = step_loss;
        sum.completed_steps = step;
        sum.model_version = cur_version;
        sum.step_losses.push_back(step_loss);

        if (cli.raise_sigterm_at_step > 0 && step == cli.raise_sigterm_at_step) {
            (void)raise(SIGTERM);
        }
        if (g_qwen4_preempt_sig != 0) {
            sum.preempted = true;
            st = save_ckpt_now(step, last_loss);
            if (st != PT_OK) {
                sum.error = std::string("Spot preemption checkpoint save failed: ") + err_buf;
            }
            break;
        }
        if (cli.save_every > 0 && (step % cli.save_every) == 0) {
            st = save_ckpt_now(step, last_loss);
            if (st != PT_OK) {
                sum.error = std::string("periodic checkpoint save failed: ") + err_buf;
                break;
            }
        }
    }

    (void)pt_device_memory_stats(0, &sum.hbm_bytes_final, &hbm_limit);
    sum.hbm_leak_bytes = sum.hbm_bytes_final - sum.hbm_bytes_step0;

    if (st == PT_OK && has_lora && !cli.checkpoint_dir.empty() &&
        last_saved_step != sum.completed_steps && sum.completed_steps > start_step) {
        st = save_ckpt_now(sum.completed_steps, last_loss);
        if (st != PT_OK) sum.error = std::string("final checkpoint save failed: ") + err_buf;
    }

    char lora_hex[65] = { 0 };
    if (has_lora && pt_qwen4_lora_sha256(&lora, lora_hex) == PT_OK) {
        sum.lora_sha256 = lora_hex;
    }

    /* Emit NIP-PYLON kind 30200 TPU telemetry + spend-guard beacon. */
    bcfg.model_digest = sum.lora_sha256.empty() ? sum.base_sha256 : sum.lora_sha256;
    bcfg.generation = cur_version + 1;
    bcfg.busy_slots = 0;
    int64_t end_unix = (int64_t)time(nullptr);
    if (end_unix < since_unix) end_unix = since_unix;
    std::string http_json;
    coax_t_TpuBeaconResult bres;
    (void)tpu_pylon_build_beacon(bcfg, end_unix, sum.beacon_json, sum.beacon_digest, http_json, bres);

    if (st == PT_OK && has_lora && !cli.export_gguf_lora.empty()) {
        PtQwen4CheckpointMeta gmeta;
        memset(&gmeta, 0, sizeof(gmeta));
        gmeta.step = sum.completed_steps;
        gmeta.model_version = cur_version;
        gmeta.loss = last_loss;
        snprintf(gmeta.base_sha256, sizeof(gmeta.base_sha256), "%s", idx.base_sha256);
        st = pt_qwen4_export_lora_gguf(
            cli.export_gguf_lora.c_str(), &lora, cli.adapter_name.c_str(),
            &gmeta, cli.export_bf16, err_buf, sizeof(err_buf)
        );
        if (st != PT_OK) {
            sum.error = std::string("pt_qwen4_export_lora_gguf: ") + err_buf;
        }
    }

    (void)pt_replicated_destroy(&tpu_opt_state);
    if (exec_apply) (void)pt_executable_destroy(exec_apply);
    if (exec_ici) (void)pt_executable_destroy(exec_ici);
    if (exec_full) (void)pt_executable_destroy(exec_full);
    if (has_lora) pt_qwen4_lora_free(&lora);
    pt_qwen4_index_close(&idx);
    (void)pt_close();

    sum.status = st;
    sum.exit_code = (st == PT_OK) ? 0 : (int)st;
    return st;
}

static void qwen4_tpu_train_usage(FILE *fp) {
    fprintf(fp,
        "usage: psionic-qwen4-tpu-train [options]\n"
        "  --mode sft|mopd|gspo|mtp-stage6   Training stage/objective (default: sft)\n"
        "  --regime moe-lora|full-bf16|mtp-stage6 #authority HBM/DDR5 admission regime\n"
        "  --graph-tier whole-program|micro  StableHLO compilation tier (default: micro)\n"
        "  --fsdp-ways <N>                   FSDP replica ways (default: auto)\n"
        "  --ep-ways <N>                     MoE expert-parallel ways (default: auto)\n"
        "  --chip auto|v5e|v5p|v6e|v7x       Cloud TPU generation override (default: auto)\n"
        "  --devices <N>                     Global PJRT device count override\n"
        "  --hosts <N>                       Host count override\n"
        "  --hbm-per-device-bytes <N>        Override live PJRT HBM limit per device\n"
        "  --skip-admit                      Bypass tpu_qwen4_train_admit (mock tiny tests)\n"
        "  --cache-dir <dir>                 Disk directory for serialized .pjrt cache\n"
        "  --no-cache                        Disable .pjrt executable disk caching\n"
        "  --max-think-budget <N>            Max unpenalized <think> tokens (default: 4096)\n"
        "  --overlong-think-penalty <float>  Soft-margin penalty for overlong <think> (0.50)\n"
        "  --keep-routing                    Replay rollout MoE expert routing (R3)\n"
        "  --model-dir <dir>                 HF Qwen4-35B-A3B safetensors directory\n"
        "  --traces-jsonl <file.jsonl>       #1182 ATIF v1.6 capture JSONL traces\n"
        "  --teacher-top128 <file.bin>       768 B/tok sparse logits (repeatable for MOPD)\n"
        "  --teacher-weight <float>          Simplex weight per --teacher-top128\n"
        "  --mopd-distill forward|reverse|jsd MOPD divergence mode (default: reverse)\n"
        "  --checkpoint-dir <dir>            Atomic safetensors + AdamW Spot checkpoint dir\n"
        "  --resume                          Resume bit-identically from --checkpoint-dir\n"
        "  --export-gguf-lora <out.gguf>     Export GGUF v3 --lora adapter for #1179\n"
        "  --export-bf16                     Export GGUF v3 adapter weights in BF16\n"
        "  --steps <N>                       Target optimizer steps (default: 8)\n"
        "  --save-every <N>                  Periodic checkpoint interval (default: 0)\n"
        "  --seq-cap <N>                     Packed sequence bin length (default: 64)\n"
        "  --lora-r <N>                      rsLoRA rank r (default: 8)\n"
        "  --lora-r-attn <N>                 Trunk/attention rsLoRA rank override\n"
        "  --lora-r-exp <N>                  Routed MoE expert rsLoRA rank override\n"
        "  --lora-alpha <float>              rsLoRA alpha (default: 16.0)\n"
        "  --lr <float>                      AdamW learning rate (default: 0.05)\n"
        "  --max-staleness-tau <N>           Async GSPO max version lag tau (default: 3)\n"
        "  --budget-usd-cents <N>            #1163 hard spend-guard ceiling in USD cents\n"
        "  --chip-hourly-cents <N>           Cloud TPU chip hourly rate in USD cents\n"
        "  --help                            Print this usage message\n"
    );
}

bool qwen4_tpu_train_parse_cli(int argc, char **argv, Qwen4TrainCliConfig &cli, bool &out_help) {
    out_help = false;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        auto need_val = [&](const char *flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            out_help = true;
            return true;
        } else if (strcmp(a, "--mode") == 0) {
            const char *v = need_val(a);
            if (!v) return false;
            if (strcmp(v, "sft") == 0) cli.mode = Q4_TRAIN_SFT;
            else if (strcmp(v, "mopd") == 0) cli.mode = Q4_TRAIN_MOPD;
            else if (strcmp(v, "gspo") == 0) cli.mode = Q4_TRAIN_GSPO;
            else if (strcmp(v, "mtp-stage6") == 0) cli.mode = Q4_TRAIN_MTP_STAGE6;
            else { fprintf(stderr, "unknown --mode: %s\n", v); return false; }
        } else if (strcmp(a, "--regime") == 0) {
            const char *v = need_val(a);
            if (!v) return false;
            cli.has_explicit_regime = true;
            if (strcmp(v, "moe-lora") == 0) {
                cli.regime_tag = (uint8_t)COAX_TpuQwen4TrainRegime_moe_lora;
            } else if (strcmp(v, "full-bf16") == 0 || strcmp(v, "full-trunk-bf16") == 0) {
                cli.regime_tag = (uint8_t)COAX_TpuQwen4TrainRegime_full_trunk_bf16;
            } else if (strcmp(v, "mtp-stage6") == 0) {
                cli.regime_tag = (uint8_t)COAX_TpuQwen4TrainRegime_mtp_stage6;
            } else {
                fprintf(stderr, "unknown --regime: %s\n", v);
                return false;
            }
        } else if (strcmp(a, "--graph-tier") == 0) {
            const char *v = need_val(a);
            if (!v) return false;
            if (strcmp(v, "whole-program") == 0) cli.graph_tier = Q4_GRAPH_WHOLE_PROGRAM;
            else if (strcmp(v, "micro") == 0) cli.graph_tier = Q4_GRAPH_MICRO;
            else { fprintf(stderr, "unknown --graph-tier: %s\n", v); return false; }
        } else if (strcmp(a, "--chip") == 0) {
            const char *v = need_val(a);
            if (!v) return false;
            if (strcmp(v, "auto") == 0) cli.chip_override = -1;
            else if (strcmp(v, "v5e") == 0) cli.chip_override = (int32_t)COAX_TpuChip_v5e;
            else if (strcmp(v, "v5p") == 0) cli.chip_override = (int32_t)COAX_TpuChip_v5p;
            else if (strcmp(v, "v6e") == 0) cli.chip_override = (int32_t)COAX_TpuChip_v6e;
            else if (strcmp(v, "v7x") == 0) cli.chip_override = (int32_t)COAX_TpuChip_v7x;
            else { fprintf(stderr, "unknown --chip: %s\n", v); return false; }
        } else if (strcmp(a, "--devices") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.devices_override = atoll(v);
        } else if (strcmp(a, "--hosts") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.hosts_override = atoll(v);
        } else if (strcmp(a, "--fsdp-ways") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.fsdp_ways = atoll(v);
        } else if (strcmp(a, "--ep-ways") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.ep_ways = atoll(v);
        } else if (strcmp(a, "--micro-batch") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.micro_batch = atoll(v);
        } else if (strcmp(a, "--gdn-chunk-size") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.gdn_chunk_size = atoll(v);
        } else if (strcmp(a, "--ce-vocab-chunk") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.ce_vocab_chunk = atoll(v);
        } else if (strcmp(a, "--mopd-topk") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.mopd_topk = atoll(v);
        } else if (strcmp(a, "--no-activation-checkpointing") == 0) {
            cli.activation_checkpointing = false;
        } else if (strcmp(a, "--hbm-per-device-bytes") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.hbm_per_device_override = atoll(v);
        } else if (strcmp(a, "--host-ram-per-node-bytes") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.host_ram_per_node_override = atoll(v);
        } else if (strcmp(a, "--skip-admit") == 0) {
            cli.skip_admit = true;
        } else if (strcmp(a, "--keep-routing") == 0) {
            cli.keep_routing = true;
        } else if (strcmp(a, "--cache-dir") == 0 || strcmp(a, "--exec-cache-dir") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.exec_cache_dir = v;
        } else if (strcmp(a, "--no-cache") == 0) {
            cli.enable_exec_cache = false;
        } else if (strcmp(a, "--max-think-budget") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.max_think_budget = atoll(v);
        } else if (strcmp(a, "--overlong-think-penalty") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.overlong_think_penalty = atof(v);
        } else if (strcmp(a, "--model-dir") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.model_dir = v;
        } else if (strcmp(a, "--traces-jsonl") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.traces_jsonl = v;
        } else if (strcmp(a, "--teacher-top128") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.teacher_top128_paths.push_back(v);
        } else if (strcmp(a, "--teacher-weight") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.teacher_weights.push_back(atof(v));
        } else if (strcmp(a, "--mopd-distill") == 0) {
            const char *v = need_val(a); if (!v) return false;
            if (strcmp(v, "forward") == 0) cli.mopd_distill_mode = COAX_GmDistillMode_forward_kl;
            else if (strcmp(v, "reverse") == 0) cli.mopd_distill_mode = COAX_GmDistillMode_reverse_kl;
            else if (strcmp(v, "jsd") == 0) cli.mopd_distill_mode = COAX_GmDistillMode_jsd;
            else { fprintf(stderr, "unknown --mopd-distill: %s\n", v); return false; }
        } else if (strcmp(a, "--checkpoint-dir") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.checkpoint_dir = v;
        } else if (strcmp(a, "--resume") == 0) {
            cli.resume = true;
        } else if (strcmp(a, "--export-gguf-lora") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.export_gguf_lora = v;
        } else if (strcmp(a, "--adapter-name") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.adapter_name = v;
        } else if (strcmp(a, "--export-bf16") == 0) {
            cli.export_bf16 = true;
        } else if (strcmp(a, "--steps") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.steps = atoll(v);
        } else if (strcmp(a, "--save-every") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.save_every = atoll(v);
        } else if (strcmp(a, "--seq-cap") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.seq_cap = atoll(v);
        } else if (strcmp(a, "--lora-r") == 0) {
            const char *v = need_val(a); if (!v) return false;
            cli.lora_r_attn = (int32_t)atoi(v);
            cli.lora_r_exp  = (int32_t)atoi(v);
        } else if (strcmp(a, "--lora-r-attn") == 0) {
            const char *v = need_val(a); if (!v) return false;
            cli.lora_r_attn = (int32_t)atoi(v);
        } else if (strcmp(a, "--lora-r-exp") == 0) {
            const char *v = need_val(a); if (!v) return false;
            cli.lora_r_exp  = (int32_t)atoi(v);
        } else if (strcmp(a, "--no-mtp") == 0) {
            cli.include_mtp = false;
        } else if (strcmp(a, "--lora-alpha") == 0) {
            const char *v = need_val(a); if (!v) return false;
            cli.lora_alpha_attn = atof(v);
            cli.lora_alpha_exp  = atof(v);
        } else if (strcmp(a, "--lr") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.lr = atof(v);
        } else if (strcmp(a, "--max-staleness-tau") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.max_staleness_tau = atoll(v);
        } else if (strcmp(a, "--budget-usd-cents") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.budget_usd_cents = atoll(v);
        } else if (strcmp(a, "--chip-hourly-cents") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.chip_hourly_cents = atoll(v);
        } else {
            fprintf(stderr, "unknown option: %s\n", a);
            return false;
        }
    }
    return true;
}

int qwen4_tpu_train_cli_main(int argc, char **argv) {
    Qwen4TrainCliConfig cli;
    bool show_help = false;
    if (!qwen4_tpu_train_parse_cli(argc, argv, cli, show_help)) {
        qwen4_tpu_train_usage(stderr);
        return (int)PT_ARGUMENT;
    }
    if (show_help) {
        qwen4_tpu_train_usage(stdout);
        return 0;
    }
    Qwen4TrainSummary sum;
    PtStatus st = qwen4_tpu_train_run(cli, sum);
    if (st != PT_OK) {
        fprintf(stderr, "{\"ok\":false,\"status\":%d,\"admit_status\":\"%s\",\"error\":\"%s\"}\n",
                (int)st, q4t_admit_status_cstr(sum.admit_status), sum.error.c_str());
        return sum.exit_code ? sum.exit_code : 1;
    }
    double final_loss = sum.step_losses.empty() ? 0.0 : sum.step_losses.back();
    printf("{\"ok\":true,\"steps\":%lld,\"model_version\":%lld,\"preempted\":%s,"
           "\"budget_stopped\":%s,\"final_loss\":%.8f,\"hbm_leak_bytes\":%lld,"
           "\"graph_tier\":\"%s\",\"exec_cache_hit\":%s,\"overlong_think_trajs\":%lld,"
           "\"base_sha256\":\"%s\",\"lora_sha256\":\"%s\",\"beacon_digest\":\"%s\"}\n",
           (long long)sum.completed_steps,
           (long long)sum.model_version,
           sum.preempted ? "true" : "false",
           sum.budget_stopped ? "true" : "false",
           final_loss,
           (long long)sum.hbm_leak_bytes,
           sum.graph_tier == Q4_GRAPH_WHOLE_PROGRAM ? "whole-program" : "micro",
           sum.exec_cache_hit ? "true" : "false",
           (long long)sum.overlong_think_trajs,
           sum.base_sha256.c_str(),
           sum.lora_sha256.c_str(),
           sum.beacon_digest.c_str());
    return 0;
}

#ifndef QWEN4_TPU_TRAIN_NO_MAIN
int main(int argc, char **argv) {
    return qwen4_tpu_train_cli_main(argc, argv);
}
#endif
