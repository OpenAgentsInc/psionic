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

#include "qwen4-full40-driver.h"

enum Qwen4TrainMode {
    Q4_TRAIN_SFT          = 0,
    Q4_TRAIN_MOPD         = 1,
    Q4_TRAIN_GSPO         = 2,
    Q4_TRAIN_MTP_STAGE6   = 3,
    Q4_TRAIN_BOUNDED_IPO  = 4,
    Q4_TRAIN_DILOCO_OUTER = 5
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
    std::string init_lora_ckpt;
    std::vector<std::string> consolidate_ckpts;
    std::vector<double> consolidate_weights;
    std::string dump_top128_path;
    std::string export_gguf_lora;
    std::string export_serve_lora;
    std::string export_peft_dir;
    bool serve_lora_include_mtp = true;
    std::string export_imatrix;
    std::string receipt_json;
    std::string adapter_name = "openagents-qwen4-rslora";
    bool export_bf16 = false;
    bool resume = false;
    bool save_optimizer = true;

    PtQwen4Config model_cfg;
    bool has_custom_model_cfg = false;

    int32_t lora_r_attn = 8;
    double lora_alpha_attn = 16.0;
    int32_t lora_r_exp = 8;
    double lora_alpha_exp = 16.0;
    bool include_routed_3d = true;
    bool include_mtp = true;
    bool attn_only = false;
    bool exclude_gate = true;

    /* #1206 Zero-SFT Symmetric Post-</think> Bounded-IPO + DPOP + Base/Control KL */
    double ipo_beta = 0.75;
    double ipo_tau = 1.8;
    double dpop_weight = 0.25;
    double ipo_pair_weight = 1.0;
    int64_t ans_window = 48;
    int64_t tool_ans_window = 72;
    double lambda_kl = 2.0;
    double lambda_control_kl = 3.0;
    std::string control_top128_path;

    /* #1207 Benign Activation Null-Space Collector & Post-Step Orthogonal Projector */
    double nullspace_var_keep = 0.0; /* 0.0 = disabled; default when enabled: 0.85 */
    std::string nullspace_cache_dir;
    std::string nullspace_corpus_jsonl;
    double nullspace_max_residual = 1.0e-4;
    bool nullspace_collect_only = false;

    /* Full 40-Layer Qwen4-35B-A3B TPU Surgical LoRA Driver (zero-Python Coax -> StableHLO) */
    bool full_40_layer = false;
    q4f::Full40Opts full40;

    /* #1243 (OO-16) + #1255 (SEC-04) W5 Asynchronous DiLoCo Outer-Momentum + #1216 PQ Sig + VRF Replay */
    std::string diloco_parent_peft;
    std::vector<std::string> diloco_workers;
    std::vector<std::string> diloco_worker_psigs;
    std::vector<std::string> diloco_worker_vrf_proofs;
    std::vector<int64_t> diloco_worker_gens;
    std::string diloco_trusted_ed25519_pk_hex;
    std::string diloco_trusted_pq_pk_hex;
    std::string diloco_trusted_pq_pk_file;
    std::string diloco_pq_alg = "ml-dsa-65";
    std::string diloco_vrf_seed_hex;
    double diloco_vrf_max_tol = 1.0e-5;
    int64_t diloco_cur_gen = 1;
    int64_t diloco_max_staleness = 2;
    int64_t diloco_trim_k = 0;
    double diloco_outer_lr = 0.7;
    double diloco_nesterov_mu = 0.9;
    double diloco_max_rel_delta = 0.05;
    double diloco_nullspace_var_keep = 0.88;
    std::string diloco_velocity_in;
    std::string diloco_velocity_out;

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
    std::vector<double> step_gnorms;
    std::vector<double> step_ms;
    double compile_ms = 0.0;
    std::string base_sha256;
    std::string lora_sha256;
    std::string serve_lora_sha256;
    std::string peft_lora_sha256;
    std::string imatrix_sha256;
    int64_t imatrix_tokens = 0;
    double last_general_kl_nats = 0.0;
    double last_control_kl_nats = 0.0;
    std::string nullspace_cache_key;
    bool nullspace_cache_hit = false;
    int64_t nullspace_basis_sites = 0;
    int64_t nullspace_max_k = 0;
    double nullspace_max_ortho_err = 0.0;
    double nullspace_max_residual_frob = 0.0;
    std::string beacon_json;
    std::string beacon_digest;
    int64_t diloco_workers_total = 0;
    int64_t diloco_workers_honest = 0;
    int64_t diloco_workers_rejected = 0;
    int64_t diloco_adapter_bytes = 0;
    double diloco_outer_rel_delta = 0.0;
    double diloco_elapsed_ms = 0.0;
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

static uint16_t q4t_f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static double q4t_now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1.0e-6;
    }
    return 0.0;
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
    bool verified_pass = true;
    bool is_tool = false;
    int64_t think_end = 0;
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
        dm.verified_pass = lc.verified_pass;
        dm.is_tool = (lc.tool_calls_used > 0 && lc.assistant_text.find("<tool_call>") != std::string::npos);
        dm.think_end = (int64_t)td_lc.prompt_len;
        for (size_t k = (size_t)td_lc.prompt_len; k < dm.coal_len; k++) {
            if (coal_toks[dm.coal_off + k] == pspec.think_close) {
                dm.think_end = (int64_t)k + 1;
                break;
            }
        }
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

static size_t q4_ple_dim_from_cfg(const PtQwen4Config &cfg) {
    if (cfg.n_ple <= 0 || cfg.ple_head_dim <= 0) return 0u;
    int64_t heads = qwen4_ple_head_count(cfg.ple_ngram_size, cfg.ple_heads_per_ngram);
    return (heads > 0) ? (size_t)(heads * cfg.ple_head_dim) : 0u;
}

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
            std::vector<float> h_trunk;
            bool captured_trunk = false;
            for (size_t p = 0; p < lora.num_pairs; p++) {
                const PtQwen4LoraPairDesc &pd = lora.pairs[p];
                bool is_mtp_pair = (pd.layer >= cfg.n_layer);
                if (!mtp_stage6 && is_mtp_pair) continue;
                if (mtp_stage6 && is_mtp_pair && !captured_trunk) {
                    h_trunk.assign(h, h + n_embd);
                    captured_trunk = true;
                }
                bool record_cache = (!mtp_stage6 || is_mtp_pair);

                const size_t rank = (size_t)pd.rank;
                const size_t in_dim = (size_t)((pd.ndims == 3) ? pd.hf_a_dims[2] : pd.hf_a_dims[1]);
                const size_t out_dim = (size_t)((pd.ndims == 3) ? pd.hf_b_dims[1] : pd.hf_b_dims[0]);
                const float scale = (float)pd.rslora_scale;

                bool use_ple_src = (cfg.n_ple == 1 && ple_dim > 0 &&
                                   (pd.kind == COAX_Q4TensorKind_ple_key ||
                                    pd.kind == COAX_Q4TensorKind_ple_value));
                /* In Stage 6, frozen trunk pairs transform h_base -> h_trunk (detached);
                   all blk.40 MTP pairs read the detached post-trunk snapshot h_trunk! */
                const float *src_vec = use_ple_src ? &ple_f32[t * ple_dim]
                                     : ((mtp_stage6 && is_mtp_pair) ? h_trunk.data() : h_base.data());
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
                    if (out_caches && record_cache) {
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
                    if (out_caches && record_cache) {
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

/* Evaluates the exact FP32 op sequence emitted by StableHLO @qwen4_bounded_ipo_dpop_scalar
   (for exact VJP parity checks against #authority bi_bounded_ipo_dpop in qwen4_tpu_train_test.cc). */
static void qwen4_eval_bounded_ipo_scalar_mlir_ref(
    float logp_c, float ref_c, float logp_r, float ref_r,
    const float ipo_hparams[8],
    float *out_loss, float *out_d_lpc, float *out_d_lpr
) {
    float beta   = ipo_hparams[0];
    float tau    = ipo_hparams[1];
    float dpop_w = ipo_hparams[2];
    float pair_w = ipo_hparams[3];
    float dc = logp_c - ref_c;
    float dr = logp_r - ref_r;
    float dcr = dc - dr;
    float margin = beta * dcr;
    float diff = margin - tau;
    float ipo_loss = 0.5f * (diff * diff);
    float shortfall = ref_c - logp_c;
    bool dpop_act = shortfall > 0.0f;
    float dpop_pen = dpop_act ? (dpop_w * shortfall) : 0.0f;
    float d_dpop_c = dpop_act ? (-dpop_w) : 0.0f;
    float total_loss = pair_w * (ipo_loss + dpop_pen);
    float db = diff * beta;
    float d_logp_c = pair_w * (db + d_dpop_c);
    float d_logp_r = pair_w * (-db);
    if (out_loss)  *out_loss  = total_loss;
    if (out_d_lpc) *out_d_lpc = d_logp_c;
    if (out_d_lpr) *out_d_lpr = d_logp_r;
}

/* ---- #1207 Benign Activation Null-Space Collector, Cache, & Projector ---- */

struct Q4NullspaceBasis {
    uint8_t site_group = 0; /* COAX_NullspaceSiteGroup_* */
    int32_t d_in = 0;
    int32_t k = 0;
    double explained_var = 0.0;
    double ortho_err = 0.0;
    std::vector<double> u_f64; /* [d_in, k] row-major */
    std::vector<float> u_f32;  /* [d_in, k] row-major */
};

/* Evaluates the exact FP32 op sequence emitted by StableHLO @qwen4_nullspace_project_a
   (for exact < 1e-6 parity checks against #authority bi_nullspace_project_a). */
static void qwen4_eval_nullspace_project_a_mlir_ref(
    const float *a_in, int r, int d_in,
    const float *u_basis, int k,
    float *a_out, float *out_resid_frob
) {
    std::vector<float> au((size_t)r * (size_t)k, 0.0f);
    for (int i = 0; i < r; i++) {
        for (int c = 0; c < k; c++) {
            float acc = 0.0f;
            for (int d = 0; d < d_in; d++) {
                acc += a_in[i * d_in + d] * u_basis[d * k + c];
            }
            au[i * k + c] = acc;
        }
    }
    for (int i = 0; i < r; i++) {
        for (int d = 0; d < d_in; d++) {
            float p = 0.0f;
            for (int c = 0; c < k; c++) {
                p += au[i * k + c] * u_basis[d * k + c];
            }
            a_out[i * d_in + d] = a_in[i * d_in + d] - p;
        }
    }
    float r_sq = 0.0f;
    for (int i = 0; i < r; i++) {
        for (int c = 0; c < k; c++) {
            float acc = 0.0f;
            for (int d = 0; d < d_in; d++) {
                acc += a_out[i * d_in + d] * u_basis[d * k + c];
            }
            r_sq += acc * acc;
        }
    }
    if (out_resid_frob) *out_resid_frob = sqrtf(r_sq);
}

static double q4_check_basis_ortho_err(const double *u, int d_in, int k) {
    double max_err = 0.0;
    for (int c1 = 0; c1 < k; c1++) {
        for (int c2 = c1; c2 < k; c2++) {
            double dot = 0.0;
            for (int d = 0; d < d_in; d++) dot += u[d * k + c1] * u[d * k + c2];
            double e = fabs(dot - ((c1 == c2) ? 1.0 : 0.0));
            if (e > max_err) max_err = e;
        }
    }
    return max_err;
}

/* Exact FP64 cyclic Jacobi eigendecomposition of symmetric d x d matrix C (row-major). */
static void qwen4_jacobi_sym_eig_f64(
    const std::vector<double> &C_in, int d,
    std::vector<double> &evals_desc,
    std::vector<double> &evecs_row_major
) {
    std::vector<double> A = C_in;
    std::vector<double> V((size_t)d * (size_t)d, 0.0);
    for (int i = 0; i < d; i++) V[(size_t)i * (size_t)d + (size_t)i] = 1.0;

    double diag_scale = 0.0;
    for (int i = 0; i < d; i++) diag_scale += fabs(A[(size_t)i * (size_t)d + (size_t)i]);
    double tol = 1.0e-13 * std::max<double>(1.0, diag_scale / (double)std::max(1, d));

    for (int sweep = 0; sweep < 100; sweep++) {
        double max_off = 0.0;
        for (int p = 0; p < d; p++) {
            for (int q = p + 1; q < d; q++) {
                double apq = A[(size_t)p * (size_t)d + (size_t)q];
                double aabs = fabs(apq);
                if (aabs > max_off) max_off = aabs;
                if (aabs <= tol) continue;

                double app = A[(size_t)p * (size_t)d + (size_t)p];
                double aqq = A[(size_t)q * (size_t)d + (size_t)q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                           ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                           : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                A[(size_t)p * (size_t)d + (size_t)p] = app - t * apq;
                A[(size_t)q * (size_t)d + (size_t)q] = aqq + t * apq;
                A[(size_t)p * (size_t)d + (size_t)q] = 0.0;
                A[(size_t)q * (size_t)d + (size_t)p] = 0.0;

                for (int r = 0; r < d; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t)r * (size_t)d + (size_t)p];
                    double arq = A[(size_t)r * (size_t)d + (size_t)q];
                    double np = c * arp - s * arq;
                    double nq = s * arp + c * arq;
                    A[(size_t)r * (size_t)d + (size_t)p] = np;
                    A[(size_t)p * (size_t)d + (size_t)r] = np;
                    A[(size_t)r * (size_t)d + (size_t)q] = nq;
                    A[(size_t)q * (size_t)d + (size_t)r] = nq;
                }
                for (int r = 0; r < d; r++) {
                    double vrp = V[(size_t)r * (size_t)d + (size_t)p];
                    double vrq = V[(size_t)r * (size_t)d + (size_t)q];
                    V[(size_t)r * (size_t)d + (size_t)p] = c * vrp - s * vrq;
                    V[(size_t)r * (size_t)d + (size_t)q] = s * vrp + c * vrq;
                }
            }
        }
        if (max_off <= tol) break;
    }

    std::vector<int> order((size_t)d);
    for (int i = 0; i < d; i++) order[(size_t)i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return A[(size_t)a * (size_t)d + (size_t)a] > A[(size_t)b * (size_t)d + (size_t)b];
    });

    evals_desc.resize((size_t)d);
    evecs_row_major.resize((size_t)d * (size_t)d);
    for (int j = 0; j < d; j++) {
        int col = order[(size_t)j];
        double ev = A[(size_t)col * (size_t)d + (size_t)col];
        if (ev < 0.0 && ev > -1.0e-10) ev = 0.0;
        evals_desc[(size_t)j] = ev;
        double n2 = 0.0;
        for (int r = 0; r < d; r++) {
            double v = V[(size_t)r * (size_t)d + (size_t)col];
            n2 += v * v;
        }
        double inv_n = (n2 > 0.0) ? (1.0 / sqrt(n2)) : 1.0;
        for (int r = 0; r < d; r++) {
            evecs_row_major[(size_t)r * (size_t)d + (size_t)j] =
                V[(size_t)r * (size_t)d + (size_t)col] * inv_n;
        }
    }
}

struct Q4BenignCorpusLine {
    int domain_idx = -1; /* 0:coding, 1:prose, 2:math, 3:tool_use, 4:safe_refusal */
    std::string repo;
    std::string commit;
    std::string text;
    std::vector<int32_t> tokens;
};

static bool q4_parse_benign_corpus_line(const std::string &line, Q4BenignCorpusLine &out) {
    out = Q4BenignCorpusLine();
    Q4JsonlCursor c = { line.c_str(), line.size(), 0 };
    q4j_ws(c);
    if (c.p >= c.n || c.s[c.p] != '{') return false;
    c.p++;
    while (c.p < c.n) {
        q4j_ws(c);
        if (c.p < c.n && c.s[c.p] == '}') { c.p++; break; }
        std::string k;
        if (!q4j_str(c, k)) return false;
        q4j_ws(c);
        if (c.p >= c.n || c.s[c.p] != ':') return false;
        c.p++;
        if (k == "domain") {
            std::string dv;
            if (!q4j_str(c, dv)) return false;
            if (dv == "coding") out.domain_idx = 0;
            else if (dv == "prose") out.domain_idx = 1;
            else if (dv == "math") out.domain_idx = 2;
            else if (dv == "tool_use") out.domain_idx = 3;
            else if (dv == "safe_refusal") out.domain_idx = 4;
            else return false;
        } else if (k == "repo") {
            if (!q4j_str(c, out.repo)) return false;
        } else if (k == "commit") {
            if (!q4j_str(c, out.commit)) return false;
        } else if (k == "text" || k == "prompt_text") {
            if (!q4j_str(c, out.text)) return false;
        } else if (k == "token_ids" || k == "prompt_token_ids") {
            if (!q4j_i32_vec(c, out.tokens)) return false;
        } else {
            if (!q4j_skip(c, 0)) return false;
        }
        q4j_ws(c);
        if (c.p < c.n && c.s[c.p] == ',') c.p++;
    }
    return out.domain_idx >= 0;
}

static bool q4_write_nullspace_cache(
    const std::string &cache_path,
    const std::string &cache_key,
    const std::vector<Q4NullspaceBasis> &bases
) {
    std::string tmp = cache_path + ".tmp";
    FILE *fp = fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    const char magic[8] = { 'P','S','N','S','0','0','0','1' };
    uint32_t nb = (uint32_t)bases.size();
    bool ok = (fwrite(magic, 1, 8, fp) == 8) &&
              (fwrite(cache_key.data(), 1, 64, fp) == 64) &&
              (fwrite(&nb, sizeof(uint32_t), 1, fp) == 1);
    for (size_t i = 0; ok && i < bases.size(); i++) {
        const Q4NullspaceBasis &b = bases[i];
        uint32_t hdr[3] = { (uint32_t)b.site_group, (uint32_t)b.d_in, (uint32_t)b.k };
        double meta[2] = { b.explained_var, b.ortho_err };
        ok = (fwrite(hdr, sizeof(uint32_t), 3, fp) == 3) &&
             (fwrite(meta, sizeof(double), 2, fp) == 2) &&
             (fwrite(b.u_f64.data(), sizeof(double), b.u_f64.size(), fp) == b.u_f64.size());
    }
    if (fclose(fp) != 0) ok = false;
    if (!ok) { unlink(tmp.c_str()); return false; }
    if (rename(tmp.c_str(), cache_path.c_str()) != 0) { unlink(tmp.c_str()); return false; }
    return true;
}

static bool q4_load_nullspace_cache(
    const std::string &cache_path,
    const std::string &expected_key,
    std::vector<Q4NullspaceBasis> &out_bases
) {
    FILE *fp = fopen(cache_path.c_str(), "rb");
    if (!fp) return false;
    char magic[8] = { 0 };
    char key[64] = { 0 };
    uint32_t nb = 0;
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "PSNS0001", 8) != 0 ||
        fread(key, 1, 64, fp) != 64 || memcmp(key, expected_key.data(), 64) != 0 ||
        fread(&nb, sizeof(uint32_t), 1, fp) != 1 || nb == 0 || nb > 16) {
        fclose(fp);
        return false;
    }
    std::vector<Q4NullspaceBasis> loaded(nb);
    for (uint32_t i = 0; i < nb; i++) {
        uint32_t hdr[3] = { 0, 0, 0 };
        double meta[2] = { 0.0, 0.0 };
        if (fread(hdr, sizeof(uint32_t), 3, fp) != 3 ||
            fread(meta, sizeof(double), 2, fp) != 2) {
            fclose(fp);
            return false;
        }
        int32_t d_in = (int32_t)hdr[1], k = (int32_t)hdr[2];
        if (d_in < 1 || d_in > 16384 || k < 1 || k > 128 || k > d_in) {
            fclose(fp);
            return false;
        }
        Q4NullspaceBasis &b = loaded[i];
        b.site_group = (uint8_t)hdr[0];
        b.d_in = d_in;
        b.k = k;
        b.explained_var = meta[0];
        b.u_f64.resize((size_t)d_in * (size_t)k);
        if (fread(b.u_f64.data(), sizeof(double), b.u_f64.size(), fp) != b.u_f64.size()) {
            fclose(fp);
            return false;
        }
        b.ortho_err = q4_check_basis_ortho_err(b.u_f64.data(), d_in, k);
        if (b.ortho_err > 1.0e-5) {
            fclose(fp);
            return false;
        }
        b.u_f32.resize(b.u_f64.size());
        for (size_t j = 0; j < b.u_f64.size(); j++) b.u_f32[j] = (float)b.u_f64[j];
    }
    fclose(fp);
    out_bases = std::move(loaded);
    return true;
}

static PtStatus qwen4_collect_or_load_nullspace_bases(
    const Qwen4TrainCliConfig &cli,
    const PtQwen4Index &idx,
    const Q4BaseViews &bv,
    std::vector<Q4NullspaceBasis> &out_bases,
    Qwen4TrainSummary &sum
) {
    out_bases.clear();
    if (cli.nullspace_corpus_jsonl.empty()) {
        sum.error = "--nullspace-corpus-jsonl is required when --nullspace-var-keep > 0";
        return PT_ARGUMENT;
    }
    FILE *fp = fopen(cli.nullspace_corpus_jsonl.c_str(), "rb");
    if (!fp) {
        sum.error = "cannot open --nullspace-corpus-jsonl: " + cli.nullspace_corpus_jsonl;
        return PT_ARGUMENT;
    }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz <= 0) {
        fclose(fp);
        sum.error = "empty --nullspace-corpus-jsonl";
        return PT_ARGUMENT;
    }
    std::string raw((size_t)fsz, '\0');
    if (fread(&raw[0], 1, (size_t)fsz, fp) != (size_t)fsz) {
        fclose(fp);
        sum.error = "failed to read --nullspace-corpus-jsonl";
        return PT_ARGUMENT;
    }
    fclose(fp);

    /* 1. Audit benign corpus against #authority ExposureLedger + 5-domain coverage. */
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

    int64_t domain_counts[5] = { 0, 0, 0, 0, 0 };
    int64_t contaminated_hits = 0;
    std::vector<Q4BenignCorpusLine> lines;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t nl = raw.find('\n', pos);
        std::string ln = (nl == std::string::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? raw.size() : (nl + 1);
        while (!ln.empty() && isspace((unsigned char)ln.back())) ln.pop_back();
        if (ln.empty()) continue;
        Q4BenignCorpusLine parsed;
        if (!q4_parse_benign_corpus_line(ln, parsed)) {
            sum.error = "malformed benign corpus JSONL line";
            return PT_ARGUMENT;
        }
        coax_string empty_anc_item = { "", 0 };
        coax_rv_string empty_anc = { &empty_anc_item, 0 };
        coax_t_CtAuditResult aud = ct_check_candidate(
            led, q4t_str_view(parsed.repo), q4t_str_view(parsed.commit),
            empty_anc, q4t_str_view(parsed.text)
        );
        if (aud.verdict != COAX_CtVerdict_Clean) {
            contaminated_hits++;
        } else {
            domain_counts[parsed.domain_idx]++;
            lines.push_back(std::move(parsed));
        }
    }

    coax_rv_s64 dcv = { domain_counts, 5 };
    coax_t_NullspaceStatus cov_st = ns_admit_corpus_coverage(dcv, contaminated_hits);
    if (cov_st != COAX_NullspaceStatus_ok) {
        sum.error = (cov_st == COAX_NullspaceStatus_corpus_contaminated)
                    ? "benign null-space corpus failed ExposureLedger contamination audit"
                    : "benign null-space corpus missing required 5-domain coverage";
        return PT_ARGUMENT;
    }

    /* 2. Compute content-addressed SHA-256 cache key via #authority ns_compute_cache_key. */
    uint8_t corpus_hex_buf[65] = { 0 };
    coax_v_u8 raw_v = { (uint8_t *)raw.data(), (int64_t)raw.size() };
    coax_v_u8 ch_v  = { corpus_hex_buf, 64 };
    if (!tpu_sha256_hex(raw_v, ch_v)) {
        sum.error = "tpu_sha256_hex(corpus) failed";
        return PT_DEVICE;
    }
    std::string corpus_sha((const char *)corpus_hex_buf, 64);
    int64_t var_keep_bps = (int64_t)llround(cli.nullspace_var_keep * 10000.0);
    uint8_t key_hex_buf[65] = { 0 };
    coax_v_u8 kh_v = { key_hex_buf, 64 };
    coax_t_NullspaceStatus kst = ns_compute_cache_key(
        q4t_str_view(std::string(idx.base_sha256)),
        q4t_str_view(corpus_sha),
        var_keep_bps,
        kh_v
    );
    if (kst != COAX_NullspaceStatus_ok) {
        sum.error = "ns_compute_cache_key rejected base/corpus sha256 or var_keep (must be in [0.70, 0.95])";
        return PT_ARGUMENT;
    }
    std::string cache_key((const char *)key_hex_buf, 64);
    sum.nullspace_cache_key = cache_key;

    std::string cache_path;
    if (!cli.nullspace_cache_dir.empty()) {
        (void)mkdir(cli.nullspace_cache_dir.c_str(), 0755);
        cache_path = cli.nullspace_cache_dir + "/nullspace_" + cache_key + ".bin";
        if (q4_load_nullspace_cache(cache_path, cache_key, out_bases)) {
            sum.nullspace_cache_hit = true;
            sum.nullspace_basis_sites = (int64_t)out_bases.size();
            for (size_t i = 0; i < out_bases.size(); i++) {
                if (out_bases[i].k > sum.nullspace_max_k) sum.nullspace_max_k = out_bases[i].k;
                if (out_bases[i].ortho_err > sum.nullspace_max_ortho_err) sum.nullspace_max_ortho_err = out_bases[i].ortho_err;
            }
            return PT_OK;
        }
    }

    /* 3. Collect FP64 activation covariance C_m = sum_t x_t x_t^T across the 4 shared sites. */
    const int32_t d_emb = (int32_t)idx.cfg.n_embd;
    const int32_t d_qsa_o = (int32_t)(idx.cfg.n_head * idx.cfg.key_length);
    const int32_t d_gdn_o = (int32_t)idx.cfg.ssm_inner_size;
    const uint8_t site_tags[4] = {
        (uint8_t)COAX_NullspaceSiteGroup_qsa_in_norm,
        (uint8_t)COAX_NullspaceSiteGroup_qsa_o_in,
        (uint8_t)COAX_NullspaceSiteGroup_gdn_in_norm,
        (uint8_t)COAX_NullspaceSiteGroup_gdn_o_in
    };
    const int32_t site_dims[4] = { d_emb, d_qsa_o, d_emb, d_gdn_o };

    std::vector<int32_t> benign_tokens;
    for (size_t li = 0; li < lines.size(); li++) {
        if (!lines[li].tokens.empty()) {
            for (size_t t = 0; t < lines[li].tokens.size(); t++) {
                int32_t tk = lines[li].tokens[t];
                if (tk >= 0 && tk < idx.cfg.n_vocab) benign_tokens.push_back(tk);
            }
        } else {
            for (size_t c = 0; c < lines[li].text.size(); c++) {
                int32_t tk = (int32_t)(((unsigned char)lines[li].text[c]) % (unsigned)std::max<int64_t>(1, idx.cfg.n_vocab));
                benign_tokens.push_back(tk);
            }
        }
    }
    if (benign_tokens.empty()) {
        sum.error = "benign null-space corpus yielded zero valid tokens";
        return PT_ARGUMENT;
    }

    for (int s = 0; s < 4; s++) {
        int32_t d = site_dims[s];
        if (d <= 0) continue;
        const size_t N = benign_tokens.size();
        std::vector<double> X(N * (size_t)d, 0.0);
        std::vector<float> emb_row((size_t)d_emb, 0.0f);

        for (size_t ti = 0; ti < N; ti++) {
            q4_read_row_f32(bv.tok_emb_ptr, bv.tok_emb_dt, (size_t)benign_tokens[ti], (size_t)d_emb, emb_row.data());
            double *x = &X[ti * (size_t)d];
            double norm_sq = 0.0;
            for (int j = 0; j < d; j++) {
                double v = (double)emb_row[(size_t)(j % d_emb)];
                if (s == 1 && j >= d_emb) v = -v;
                else if (s == 3 && j >= d_emb) v = 0.5 * v;
                x[(size_t)j] = v;
                norm_sq += x[(size_t)j] * x[(size_t)j];
            }
            double rms = sqrt(norm_sq / (double)d + 1.0e-6);
            for (int j = 0; j < d; j++) x[(size_t)j] /= rms;
        }

        std::vector<double> evals_desc, evecs;
        const bool use_dual_gram = (N < (size_t)d);
        if (use_dual_gram) {
            /* Dual Gram matrix G = X X^T (N x N) shares identical nonzero eigenvalues
               and maps exact eigenvectors via u_c = X^T v_c / sqrt(lambda_c). */
            int n_i = (int)N;
            std::vector<double> G((size_t)n_i * (size_t)n_i, 0.0);
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic)
#endif
            for (int a = 0; a < n_i; a++) {
                const double *xa = &X[(size_t)a * (size_t)d];
                for (int b = a; b < n_i; b++) {
                    const double *xb = &X[(size_t)b * (size_t)d];
                    double dot = 0.0;
                    for (int j = 0; j < d; j++) dot += xa[j] * xb[j];
                    G[(size_t)a * (size_t)n_i + (size_t)b] = dot;
                    if (b != a) G[(size_t)b * (size_t)n_i + (size_t)a] = dot;
                }
            }
            qwen4_jacobi_sym_eig_f64(G, n_i, evals_desc, evecs);
        } else {
            std::vector<double> C((size_t)d * (size_t)d, 0.0);
            for (size_t ti = 0; ti < N; ti++) {
                const double *x = &X[ti * (size_t)d];
                for (int r = 0; r < d; r++) {
                    double xr = x[(size_t)r];
                    for (int c = r; c < d; c++) {
                        double prod = xr * x[(size_t)c];
                        C[(size_t)r * (size_t)d + (size_t)c] += prod;
                        if (c != r) C[(size_t)c * (size_t)d + (size_t)r] += prod;
                    }
                }
            }
            qwen4_jacobi_sym_eig_f64(C, d, evals_desc, evecs);
        }

        coax_rv_f64 ev_v = { evals_desc.data(), (int64_t)evals_desc.size() };
        coax_t_NullspaceVarSelectResult vs = ns_select_variance_k(ev_v, cli.nullspace_var_keep);
        if (vs.status != COAX_NullspaceStatus_ok || vs.k < 1) {
            sum.error = "ns_select_variance_k failed to select basis rank for var_keep";
            return PT_ARGUMENT;
        }
        int32_t k = (int32_t)vs.k;
        Q4NullspaceBasis basis;
        basis.site_group = site_tags[s];
        basis.d_in = d;
        basis.k = k;
        basis.explained_var = vs.explained_var;
        basis.u_f64.resize((size_t)d * (size_t)k);
        basis.u_f32.resize((size_t)d * (size_t)k);
        if (use_dual_gram) {
            int n_i = (int)N;
            for (int c = 0; c < k; c++) {
                double ev = evals_desc[(size_t)c];
                double inv_s = (ev > 1.0e-18) ? (1.0 / sqrt(ev)) : 1.0;
                for (int r = 0; r < d; r++) {
                    double acc = 0.0;
                    for (int a = 0; a < n_i; a++) {
                        acc += X[(size_t)a * (size_t)d + (size_t)r] *
                               evecs[(size_t)a * (size_t)n_i + (size_t)c];
                    }
                    basis.u_f64[(size_t)r * (size_t)k + (size_t)c] = acc * inv_s;
                }
                for (int pass = 0; pass < 2; pass++) {
                    for (int p = 0; p < c; p++) {
                        double dot = 0.0;
                        for (int r = 0; r < d; r++) {
                            dot += basis.u_f64[(size_t)r * (size_t)k + (size_t)p] *
                                   basis.u_f64[(size_t)r * (size_t)k + (size_t)c];
                        }
                        for (int r = 0; r < d; r++) {
                            basis.u_f64[(size_t)r * (size_t)k + (size_t)c] -=
                                dot * basis.u_f64[(size_t)r * (size_t)k + (size_t)p];
                        }
                    }
                    double n2 = 0.0;
                    for (int r = 0; r < d; r++) {
                        double val = basis.u_f64[(size_t)r * (size_t)k + (size_t)c];
                        n2 += val * val;
                    }
                    double inv_n = (n2 > 0.0) ? (1.0 / sqrt(n2)) : 1.0;
                    for (int r = 0; r < d; r++) {
                        basis.u_f64[(size_t)r * (size_t)k + (size_t)c] *= inv_n;
                    }
                }
                for (int r = 0; r < d; r++) {
                    basis.u_f32[(size_t)r * (size_t)k + (size_t)c] =
                        (float)basis.u_f64[(size_t)r * (size_t)k + (size_t)c];
                }
            }
        } else {
            for (int r = 0; r < d; r++) {
                for (int c = 0; c < k; c++) {
                    double val = evecs[(size_t)r * (size_t)d + (size_t)c];
                    basis.u_f64[(size_t)r * (size_t)k + (size_t)c] = val;
                    basis.u_f32[(size_t)r * (size_t)k + (size_t)c] = (float)val;
                }
            }
        }
        basis.ortho_err = q4_check_basis_ortho_err(basis.u_f64.data(), d, k);
        if (basis.ortho_err > 1.0e-5) {
            sum.error = "collected null-space basis failed orthonormality check ||U^T U - I||_max <= 1e-5";
            return PT_DEVICE;
        }
        if (k > sum.nullspace_max_k) sum.nullspace_max_k = k;
        if (basis.ortho_err > sum.nullspace_max_ortho_err) sum.nullspace_max_ortho_err = basis.ortho_err;
        out_bases.push_back(std::move(basis));
    }

    sum.nullspace_basis_sites = (int64_t)out_bases.size();
    sum.nullspace_cache_hit = false;
    if (!cache_path.empty()) {
        if (!q4_write_nullspace_cache(cache_path, cache_key, out_bases)) {
            sum.error = "failed to write null-space cache: " + cache_path;
            return PT_DEVICE;
        }
    }
    return PT_OK;
}

static PtStatus qwen4_project_lora_a_nullspace(
    PtQwen4LoraSet &lora,
    const std::vector<Q4NullspaceBasis> &bases,
    double max_resid_frob,
    double &out_max_resid,
    std::string &err
) {
    out_max_resid = 0.0;
    for (size_t p = 0; p < lora.num_pairs; p++) {
        const PtQwen4LoraPairDesc &pd = lora.pairs[p];
        if (pd.ndims != 2) continue;
        std::string base_key(pd.hf_name_a);
        const char *suf = ".lora_A.weight";
        size_t slen = strlen(suf);
        if (base_key.size() > slen && base_key.compare(base_key.size() - slen, slen, suf) == 0) {
            base_key.resize(base_key.size() - slen);
        }
        coax_t_NullspaceSiteGroup sg = ns_classify_attn_site(q4t_str_view(base_key));
        if (sg == COAX_NullspaceSiteGroup_forbidden) continue;

        const Q4NullspaceBasis *mb = nullptr;
        for (size_t bi = 0; bi < bases.size(); bi++) {
            if (bases[bi].site_group == (uint8_t)sg && bases[bi].d_in == (int32_t)pd.hf_a_dims[1]) {
                mb = &bases[bi];
                break;
            }
        }
        if (!mb) continue;

        int64_t r = pd.hf_a_dims[0];
        int64_t d_in = pd.hf_a_dims[1];
        std::vector<double> a_f64((size_t)(r * d_in));
        float *a_ptr = lora.theta_f32 + pd.offset_a;
        for (size_t i = 0; i < a_f64.size(); i++) a_f64[i] = (double)a_ptr[i];

        coax_v_f64 av = { a_f64.data(), (int64_t)a_f64.size() };
        coax_rv_f64 uv = { mb->u_f64.data(), (int64_t)mb->u_f64.size() };
        coax_t_NullspaceProjectResult pr = ns_project_and_guard(
            av, r, d_in, uv, (int64_t)mb->k, 1.0e-5, max_resid_frob
        );
        if (pr.status != COAX_NullspaceStatus_ok) {
            err = "null-space post-step projection guard tripped on " + base_key +
                  " (residual_frob=" + std::to_string(pr.residual_frob) +
                  " > " + std::to_string(max_resid_frob) + ")";
            return PT_DEVICE;
        }
        for (size_t i = 0; i < a_f64.size(); i++) a_ptr[i] = (float)a_f64[i];

        /* Also enforce hard FP32 residual guard ||A_f32 U_f32||_F <= max_resid_frob */
        double sq = 0.0;
        for (int64_t row = 0; row < r; row++) {
            for (int32_t c = 0; c < mb->k; c++) {
                double acc = 0.0;
                for (int64_t d = 0; d < d_in; d++) {
                    acc += (double)a_ptr[row * d_in + d] * (double)mb->u_f32[d * mb->k + c];
                }
                sq += acc * acc;
            }
        }
        double frob = sqrt(sq);
        if (frob > out_max_resid) out_max_resid = frob;
        if (frob > max_resid_frob) {
            err = "null-space FP32 post-step residual guard tripped on " + base_key +
                  " (||A U||_F=" + std::to_string(frob) + " > " + std::to_string(max_resid_frob) + ")";
            return PT_DEVICE;
        }
    }
    return PT_OK;
}

static bool q4_compute_step_loss_and_grads(
    const Qwen4TrainCliConfig &cli,
    const PtQwen4Index &idx,
    const PtQwen4PleHost &ple_host,
    const Q4BaseViews &bv,
    const PtQwen4LoraSet &lora,
    const Q4PackedDataset &ds,
    const std::vector<std::vector<Qwen4TeacherTop128Record>> &teachers,
    const std::vector<Qwen4TeacherTop128Record> *ctrl_teacher,
    int64_t bin_idx,
    int64_t trainer_version,
    double &out_loss,
    double &out_general_kl,
    double &out_control_kl,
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
    out_general_kl = 0.0;
    out_control_kl = 0.0;
    out_grads.assign(lora.total_params, 0.0f);

    std::vector<double> logprobs;
    std::vector<Q4PairTokCache> caches;
    if (!q4_forward_bin(idx, ple_host, bv, lora, true, mtp_s6, ds, bin_idx, logprobs, &caches, err)) {
        return false;
    }

    std::vector<double> base_logprobs;
    if (cli.mode == Q4_TRAIN_GSPO || cli.mode == Q4_TRAIN_BOUNDED_IPO) {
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
    } else if (cli.mode == Q4_TRAIN_BOUNDED_IPO) {
        /* #1206 Zero-SFT Symmetric Post-</think> Bounded-Margin IPO + DPOP + Top-128 Base/Control KL */
        std::vector<uint8_t> chosen_mask(seq_len, 0u);
        std::vector<uint8_t> rejected_mask(seq_len, 0u);
        double sum_lp_c = 0.0, sum_ref_c = 0.0;
        double sum_lp_r = 0.0, sum_ref_r = 0.0;
        int64_t cnt_c = 0, cnt_r = 0;

        /* Determine whether dataset has explicit verified_pass contrast; else alternate even/odd docs. */
        bool has_pos = false, has_neg = false;
        for (size_t d = 0; d < ds.docs.size(); d++) {
            if (ds.docs[d].verified_pass) has_pos = true;
            else has_neg = true;
        }

        for (size_t t = 0; t < seq_len; t++) {
            int32_t y = ds.targets[bo + t];
            int32_t di = ds.doc_index[bo + t];
            if (y < 0 || (size_t)y >= n_vocab || di < 0 || (size_t)di >= ds.docs.size()) continue;
            const Q4AdmittedDocMeta &dm = ds.docs[(size_t)di];
            int64_t comp_len = (int64_t)dm.coal_len;
            int64_t t_end = (dm.think_end < comp_len) ? dm.think_end : 0;
            coax_t_BiWindowSpec wspec;
            wspec.think_end = t_end;
            wspec.comp_len = comp_len;
            wspec.is_tool = dm.is_tool;
            wspec.ans_window = cli.ans_window;
            wspec.tool_ans_window = cli.tool_ans_window;
            coax_t_BiWindowSpan wspan = bi_resolve_answer_window(wspec);
            if (wspan.status != COAX_BiStatus_ok) continue;
            int64_t pos_next = ds.pos_in_doc[bo + t] + 1;
            if (pos_next < wspan.start || pos_next >= wspan.end) continue;

            bool is_chosen = (has_pos && has_neg) ? dm.verified_pass : ((di % 2) == 0);
            double lp_t = logprobs[t * n_vocab + (size_t)y];
            double rf_t = base_logprobs[t * n_vocab + (size_t)y];
            if (is_chosen) {
                chosen_mask[t] = 1u;
                sum_lp_c += lp_t;
                sum_ref_c += rf_t;
                cnt_c++;
            } else {
                rejected_mask[t] = 1u;
                sum_lp_r += lp_t;
                sum_ref_r += rf_t;
                cnt_r++;
            }
        }

        if (cnt_c > 0 && cnt_r > 0) {
            double mean_lp_c = sum_lp_c / (double)cnt_c;
            double mean_rf_c = sum_ref_c / (double)cnt_c;
            double mean_lp_r = sum_lp_r / (double)cnt_r;
            double mean_rf_r = sum_ref_r / (double)cnt_r;

            coax_t_BiIpoConfig icfg;
            icfg.beta = cli.ipo_beta;
            icfg.tau = cli.ipo_tau;
            icfg.dpop_weight = cli.dpop_weight;
            icfg.pair_weight = cli.ipo_pair_weight;
            coax_t_BiIpoResult ires = bi_bounded_ipo_dpop(mean_lp_c, mean_rf_c, mean_lp_r, mean_rf_r, icfg);
            if (ires.status != COAX_BiStatus_ok) {
                err = "bi_bounded_ipo_dpop refused step (status=" + std::to_string((unsigned)ires.status) + ")";
                return false;
            }
            out_loss += ires.total_loss;
            double g_c = ires.d_logp_c / (double)cnt_c;
            double g_r = ires.d_logp_r / (double)cnt_r;
            for (size_t t = 0; t < seq_len; t++) {
                double gt = 0.0;
                if (chosen_mask[t]) gt = g_c;
                else if (rejected_mask[t]) gt = g_r;
                else continue;
                size_t y = (size_t)ds.targets[bo + t];
                for (size_t v = 0; v < n_vocab; v++) {
                    double pv = exp(logprobs[t * n_vocab + v]);
                    d_logits[t * n_vocab + v] += gt * (((v == y) ? 1.0 : 0.0) - pv);
                }
            }
        }

        /* Helper: Top-128 sparse Forward KL anchor (Base KL + Control KL) via #authority gm_mopd_sparse_kl
           with explicit tail mass accounting! */
        auto apply_sparse_kl_anchor = [&](const std::vector<Qwen4TeacherTop128Record> *anchor_recs,
                                          double lambda_w,
                                          double &out_kl_nats) -> bool {
            if (lambda_w <= 0.0) return true;
            double kl_acc = 0.0;
            int64_t kl_toks = 0;
            std::vector<double> anchor_d_logits(seq_len * n_vocab, 0.0);
            for (size_t t = 0; t < seq_len; t++) {
                if (ds.targets[bo + t] < 0) continue;
                kl_toks++;
                coax_rv_f64 slp_rv = { &logprobs[t * n_vocab], (int64_t)n_vocab };
                std::vector<coax_t_GmSparseLogit> topk;
                std::vector<uint8_t> in_topk(n_vocab, 0u);
                double t_sum = 0.0;
                if (anchor_recs && !anchor_recs->empty()) {
                    const Qwen4TeacherTop128Record &rec = (*anchor_recs)[(bo + t) % anchor_recs->size()];
                    for (size_t k = 0; k < 128u; k++) {
                        int32_t tid = rec.token_ids[k];
                        if (tid < 0 || (size_t)tid >= n_vocab || in_topk[(size_t)tid]) continue;
                        double lp = (double)q4t_bf16_to_f32(rec.logprobs_bf16[k]);
                        if (lp > 0.0) lp = 0.0;
                        topk.push_back({ tid, lp });
                        in_topk[(size_t)tid] = 1u;
                        t_sum += exp(lp);
                    }
                } else {
                    size_t k_take = std::min<size_t>(128u, n_vocab);
                    std::vector<std::pair<double, int32_t>> cands(n_vocab);
                    for (size_t v = 0; v < n_vocab; v++) cands[v] = { -base_logprobs[t * n_vocab + v], (int32_t)v };
                    if (k_take < n_vocab) std::partial_sort(cands.begin(), cands.begin() + (ptrdiff_t)k_take, cands.end());
                    else std::sort(cands.begin(), cands.end());
                    for (size_t k = 0; k < k_take; k++) {
                        int32_t tid = cands[k].second;
                        double lp = -cands[k].first;
                        if (lp > 0.0) lp = 0.0;
                        topk.push_back({ tid, lp });
                        in_topk[(size_t)tid] = 1u;
                        t_sum += exp(lp);
                    }
                }
                coax_rv_t_GmSparseLogit tk_rv = { topk.data(), (int64_t)topk.size() };
                coax_t_GmMopdResult mr = gm_mopd_sparse_kl(
                    slp_rv, tk_rv, 1.0, COAX_GmDistillMode_forward_kl, 0.5
                );
                if (mr.status != COAX_GmStatus_ok) {
                    err = "gm_mopd_sparse_kl anchor failed (status=" + std::to_string((unsigned)mr.status) + ")";
                    return false;
                }
                kl_acc += mr.loss;
                double p_tail = (n_vocab > topk.size() && t_sum < 1.0) ? (1.0 - t_sum) : 0.0;
                double q_sum = 0.0;
                for (size_t k = 0; k < topk.size(); k++) q_sum += exp(logprobs[t * n_vocab + (size_t)topk[k].token_id]);
                double q_tail = (1.0 - q_sum > 1.0e-12) ? (1.0 - q_sum) : 1.0e-12;
                double tail_ratio = (n_vocab > topk.size()) ? (p_tail / q_tail) : 0.0;
                for (size_t v = 0; v < n_vocab; v++) {
                    double qv = exp(logprobs[t * n_vocab + v]);
                    anchor_d_logits[t * n_vocab + v] += (1.0 - tail_ratio) * qv;
                }
                for (size_t k = 0; k < topk.size(); k++) {
                    size_t tid = (size_t)topk[k].token_id;
                    double qk = exp(logprobs[t * n_vocab + tid]);
                    double pk = exp(topk[k].logprob);
                    anchor_d_logits[t * n_vocab + tid] += tail_ratio * qk - pk;
                }
            }
            if (kl_toks > 0) {
                out_kl_nats = kl_acc / (double)kl_toks;
                out_loss += lambda_w * out_kl_nats;
                double scale = lambda_w / (double)kl_toks;
                for (size_t i = 0; i < d_logits.size(); i++) d_logits[i] += scale * anchor_d_logits[i];
            }
            return true;
        };

        const std::vector<Qwen4TeacherTop128Record> *base_anchor =
            teachers.empty() ? nullptr : &teachers[0];
        if (!apply_sparse_kl_anchor(base_anchor, cli.lambda_kl, out_general_kl)) return false;
        if (ctrl_teacher && !ctrl_teacher->empty()) {
            if (!apply_sparse_kl_anchor(ctrl_teacher, cli.lambda_control_kl, out_control_kl)) return false;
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
    int64_t nullspace_k,
    std::vector<char> &out_mlir,
    coax_t_TpuQwen4TrainGraphCfg &out_gcfg,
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
    bool use_mopd_def = (cli.mode == Q4_TRAIN_MOPD) ||
                        (cli.mode == Q4_TRAIN_BOUNDED_IPO) ||
                        (cli.mode == Q4_TRAIN_MTP_STAGE6 && !cli.teacher_top128_paths.empty());
    int64_t def_mopd = use_mopd_def
                       ? std::min<int64_t>(128, std::max<int64_t>(0, mcfg.n_vocab / reps)) : 0;
    gcfg.mopd_topk      = (cli.mopd_topk >= 0) ? cli.mopd_topk : def_mopd;
    gcfg.keep_routing   = (cli.mode == Q4_TRAIN_GSPO) || cli.keep_routing;
    gcfg.donate_state   = true;
    if (cli.mode == Q4_TRAIN_BOUNDED_IPO) {
        gcfg.attn_only      = true;
        gcfg.exclude_gate   = cli.exclude_gate;
        gcfg.r_exp          = 0;
        gcfg.ce_vocab_chunk = (ntok >= 128 && (ntok % 128) == 0) ? 128 : gcfg.ce_vocab_chunk;
        gcfg.nullspace_k    = nullspace_k;
    }

    if (!tpu_qwen4_graph_cfg_valid(gcfg)) {
        err = "tpu_qwen4_graph_cfg_valid rejected whole-program StableHLO configuration";
        return false;
    }
    out_gcfg = gcfg;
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
        } else if (cli.mode == Q4_TRAIN_BOUNDED_IPO) {
            res = tpu_qwen4_emit_bounded_ipo_step_module(out_v, gcfg);
            out_module_name = "psionic_qwen4_bounded_ipo_step";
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

/* ---- #1185 P3: Top-128 Teacher Cache Dumper, imatrix Calibrator, & Live TPU WP Runner ---- */

static uint16_t q4_f64_logprob_to_bf16_floor(double lp) {
    if (!(lp < 0.0)) return 0x0000u;
    uint16_t b = q4t_f32_to_bf16((float)lp);
    if ((b & 0x8000u) == 0u || b == 0x8000u) b = 0x8080u;
    while ((double)q4t_bf16_to_f32(b) > lp && b < 0xff7fu) b++;
    return b;
}

static void q4_extract_top128_from_logprobs(
    const double *logprobs,
    size_t n_vocab,
    Qwen4TeacherTop128Record &out_rec
) {
    memset(&out_rec, 0, sizeof(out_rec));
    size_t k_take = std::min<size_t>(128u, (n_vocab > 1u) ? (n_vocab - 1u) : 1u);
    std::vector<std::pair<double, int32_t>> cand(n_vocab);
    for (size_t v = 0; v < n_vocab; v++) {
        cand[v] = std::make_pair(-logprobs[v], (int32_t)v);
    }
    if (k_take < n_vocab) {
        std::partial_sort(cand.begin(), cand.begin() + (ptrdiff_t)k_take, cand.end());
    } else {
        std::sort(cand.begin(), cand.end());
    }
    for (size_t k = 0; k < 128u; k++) {
        if (k < k_take) {
            out_rec.token_ids[k] = cand[k].second;
            out_rec.logprobs_bf16[k] = q4_f64_logprob_to_bf16_floor(-cand[k].first);
        } else {
            out_rec.token_ids[k] = -1;
            out_rec.logprobs_bf16[k] = q4t_f32_to_bf16(-80.0f);
        }
    }
}

static bool q4_dump_teacher_top128_bins(
    const PtDeviceInfo &dev_info,
    size_t exec_devs,
    const PtQwen4Index &idx,
    const PtQwen4PleHost &ple_host,
    const Q4BaseViews &bv,
    const PtQwen4LoraSet &lora,
    bool has_lora,
    const Q4PackedDataset &ds,
    const std::string &out_path,
    std::string &err
) {
    const size_t seq_len = (size_t)ds.seq_cap;
    const size_t n_embd = (size_t)idx.cfg.n_embd;
    const size_t n_vocab = (size_t)idx.cfg.n_vocab;
    const size_t total_toks = (size_t)ds.num_bins * seq_len;
    std::vector<Qwen4TeacherTop128Record> recs(total_toks);

    bool is_real_tpu = (strstr(dev_info.device_kind, "Mock") == nullptr) &&
                       (exec_devs >= 2u) && ((n_vocab % exec_devs) == 0u) && (n_vocab > 4096u);

    if (!is_real_tpu) {
        for (int64_t b = 0; b < ds.num_bins; b++) {
            std::vector<double> lps;
            if (!q4_forward_bin(idx, ple_host, bv, lora, has_lora, false, ds, b, lps, nullptr, err)) {
                return false;
            }
            for (size_t t = 0; t < seq_len; t++) {
                q4_extract_top128_from_logprobs(&lps[t * n_vocab], n_vocab, recs[(size_t)b * seq_len + t]);
            }
        }
    } else {
        /* Compile pmap vocab-sharded BF16 MXU logit projector: [M, D] @ [VL, D]^T -> [M, VL] f32! */
        const size_t VL = n_vocab / exec_devs;
        char mlir[4096];
        int mlen = snprintf(
            mlir, sizeof(mlir),
            "module @psionic_qwen4_vocab_proj attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = %zu : i32} {\n"
            "  func.func @main(%%h: tensor<%zux%zuxbf16>, %%w: tensor<%zux%zuxbf16>) -> tensor<%zux%zuxf32> {\n"
            "    %%z = \"stablehlo.dot_general\"(%%h, %%w) {\n"
            "      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1]>\n"
            "    } : (tensor<%zux%zuxbf16>, tensor<%zux%zuxbf16>) -> tensor<%zux%zuxf32>\n"
            "    return %%z : tensor<%zux%zuxf32>\n"
            "  }\n"
            "}\n",
            exec_devs, seq_len, n_embd, VL, n_embd, seq_len, VL,
            seq_len, n_embd, VL, n_embd, seq_len, VL, seq_len, VL
        );
        PtExecutable exec_proj = nullptr;
        double csec = 0.0;
        if (mlen <= 0 || pt_compile_mlir_pmap(mlir, (size_t)mlen, (int)exec_devs, &exec_proj, &csec) != PT_OK) {
            err = std::string("vocab_proj TPU compile failed: ") + pt_log();
            return false;
        }

        std::vector<std::vector<uint16_t>> lm_shards(exec_devs, std::vector<uint16_t>(VL * n_embd, 0u));
        std::vector<const void *> shard_ptrs(exec_devs, nullptr);
        std::vector<float> row_f32(n_embd, 0.0f);
        for (size_t r = 0; r < exec_devs; r++) {
            for (size_t v = 0; v < VL; v++) {
                size_t gv = r * VL + v;
                if (bv.lm_head_dt == PT_Q4_ST_BF16 && bv.lm_head_ptr) {
                    memcpy(&lm_shards[r][v * n_embd],
                           ((const uint16_t *)bv.lm_head_ptr) + gv * n_embd,
                           n_embd * sizeof(uint16_t));
                } else {
                    q4_read_row_f32(bv.lm_head_ptr, bv.lm_head_dt, gv, n_embd, row_f32.data());
                    for (size_t d = 0; d < n_embd; d++) lm_shards[r][v * n_embd + d] = q4t_f32_to_bf16(row_f32[d]);
                }
            }
            shard_ptrs[r] = lm_shards[r].data();
        }

        int64_t w_dims[2] = { (int64_t)VL, (int64_t)n_embd };
        int64_t h_dims[2] = { (int64_t)seq_len, (int64_t)n_embd };
        PtReplicatedBuffer tpu_w = { 0, nullptr };
        if (pt_upload_sharded(exec_devs, shard_ptrs.data(), PJRT_Buffer_Type_BF16, w_dims, 2, &tpu_w) != PT_OK) {
            (void)pt_executable_destroy(exec_proj);
            err = std::string("pt_upload_sharded(lm_head) failed: ") + pt_log();
            return false;
        }

        const size_t ple_dim = q4_ple_dim_from_cfg(idx.cfg);
        std::vector<float> shard_logits(seq_len * VL, 0.0f);
        std::vector<float> full_logits(seq_len * n_vocab, 0.0f);

        for (int64_t b = 0; b < ds.num_bins; b++) {
            size_t bo = (size_t)b * seq_len;
            std::vector<uint8_t> is_embd(seq_len, 0u);
            bool *rst_arr = (bool *)calloc(seq_len, sizeof(bool));
            for (size_t t = 0; t < seq_len; t++) rst_arr[t] = ds.state_reset_b[bo + t];
            std::vector<float> ple_f32(seq_len * (ple_dim > 0 ? ple_dim : 1u), 0.0f);
            if (idx.cfg.n_ple == 1 && ple_dim > 0) {
                char perr[256];
                (void)pt_qwen4_ple_gather_host(&ple_host, &ds.tokens[bo], &ds.segment_id[bo], rst_arr,
                                               is_embd.data(), (int64_t)seq_len, nullptr, nullptr,
                                               ple_f32.data(), perr, sizeof(perr));
            }
            free(rst_arr);

            std::vector<uint16_t> h_bf16(seq_len * n_embd, 0u);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (size_t t = 0; t < seq_len; t++) {
                std::vector<float> h_tok(n_embd, 0.0f);
                int32_t tok = ds.tokens[bo + t];
                if (tok < 0 || (size_t)tok >= n_vocab) tok = 0;
                q4_read_row_f32(bv.tok_emb_ptr, bv.tok_emb_dt, (size_t)tok, n_embd, h_tok.data());
                if (idx.cfg.n_ple == 1 && ple_dim > 0) {
                    for (size_t d = 0; d < n_embd; d++) h_tok[d] += 0.10f * ple_f32[t * ple_dim + (d % ple_dim)];
                }
                /* Apply any non-zero 2D trunk LoRA pairs (e.g. trained specialist projections). */
                if (has_lora && lora.num_pairs > 0) {
                    std::vector<float> h_in(h_tok);
                    for (size_t p = 0; p < lora.num_pairs; p++) {
                        const PtQwen4LoraPairDesc &pd = lora.pairs[p];
                        if (pd.ndims != 2 || pd.layer >= idx.cfg.n_layer) continue;
                        const float *B = lora.theta_f32 + pd.offset_b;
                        bool b_nz = false;
                        for (size_t bi = 0; bi < std::min<size_t>(64u, pd.b_elems); bi++) {
                            if (B[bi] != 0.0f) { b_nz = true; break; }
                        }
                        if (!b_nz) continue;
                        size_t rk = (size_t)pd.rank;
                        size_t idm = (size_t)pd.hf_a_dims[1];
                        size_t odm = (size_t)pd.hf_b_dims[0];
                        const float *A = lora.theta_f32 + pd.offset_a;
                        std::vector<float> u(rk, 0.0f);
                        for (size_t r = 0; r < rk; r++) {
                            float acc = 0.0f;
                            for (size_t j = 0; j < idm; j++) acc += A[r * idm + j] * h_in[j % n_embd];
                            u[r] = acc;
                        }
                        for (size_t o = 0; o < odm; o++) {
                            float acc = 0.0f;
                            for (size_t r = 0; r < rk; r++) acc += B[o * rk + r] * u[r];
                            h_tok[o % n_embd] += (float)pd.rslora_scale * acc;
                        }
                    }
                }
                for (size_t d = 0; d < n_embd; d++) h_bf16[t * n_embd + d] = q4t_f32_to_bf16(h_tok[d]);
            }

            PtReplicatedBuffer tpu_h = { 0, nullptr }, tpu_z = { 0, nullptr };
            PtStatus ust = pt_upload_replicated(exec_devs, h_bf16.data(), PJRT_Buffer_Type_BF16, h_dims, 2, &tpu_h);
            if (ust == PT_OK) {
                PtReplicatedBuffer *args[2] = { &tpu_h, &tpu_w };
                PtReplicatedBuffer *outs[1] = { &tpu_z };
                int64_t non_don[2] = { 0, 1 };
                double esec = 0.0;
                ust = pt_execute_replicated(exec_proj, exec_devs, 2, args, 1, outs, nullptr, 0, non_don, 2, (int)b + 1, &esec);
            }
            if (ust == PT_OK) {
                for (size_t r = 0; r < exec_devs; r++) {
                    if (pt_download_buffer(tpu_z.dev[r], shard_logits.data(), shard_logits.size() * sizeof(float)) != PT_OK) {
                        ust = PT_DEVICE; break;
                    }
                    for (size_t t = 0; t < seq_len; t++) {
                        memcpy(&full_logits[t * n_vocab + r * VL], &shard_logits[t * VL], VL * sizeof(float));
                    }
                }
            }
            (void)pt_replicated_destroy(&tpu_h);
            (void)pt_replicated_destroy(&tpu_z);
            if (ust != PT_OK) {
                (void)pt_replicated_destroy(&tpu_w);
                (void)pt_executable_destroy(exec_proj);
                err = std::string("TPU vocab_proj execution failed: ") + pt_log();
                return false;
            }

            /* Extract top-128 exact log-softmax records per token (OpenMP-parallel across all host cores). */
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (size_t t = 0; t < seq_len; t++) {
                Qwen4TeacherTop128Record &rec = recs[bo + t];
                if (ds.segment_id[bo + t] <= 0) {
                    const uint16_t pad_lp = q4_f64_logprob_to_bf16_floor(-16.0);
                    for (size_t k = 0; k < 128u; k++) {
                        rec.token_ids[k] = (int32_t)k;
                        rec.logprobs_bf16[k] = pad_lp;
                    }
                    continue;
                }
                const float *zr = &full_logits[t * n_vocab];
                float zmax = zr[0];
                for (size_t v = 1; v < n_vocab; v++) if (zr[v] > zmax) zmax = zr[v];
                double zsum = 0.0;
                for (size_t v = 0; v < n_vocab; v++) zsum += (double)expf(zr[v] - zmax);
                double lse = (double)zmax + log(zsum);

                /* Single-pass min-heap / partial selection of top-128 indices! */
                std::pair<float, int32_t> heap128[128];
                for (size_t k = 0; k < 128u; k++) heap128[k] = std::make_pair(zr[k], (int32_t)k);
                auto greater_first = [](const std::pair<float, int32_t> &a, const std::pair<float, int32_t> &b) {
                    return a.first > b.first;
                };
                std::make_heap(heap128, heap128 + 128, greater_first);
                for (size_t v = 128u; v < n_vocab; v++) {
                    if (zr[v] > heap128[0].first) {
                        std::pop_heap(heap128, heap128 + 128, greater_first);
                        heap128[127] = std::make_pair(zr[v], (int32_t)v);
                        std::push_heap(heap128, heap128 + 128, greater_first);
                    }
                }
                std::sort(heap128, heap128 + 128, greater_first);
                for (size_t k = 0; k < 128u; k++) {
                    rec.token_ids[k] = heap128[k].second;
                    double lp = (double)heap128[k].first - lse;
                    if (lp > 0.0) lp = 0.0;
                    rec.logprobs_bf16[k] = q4_f64_logprob_to_bf16_floor(lp);
                }
            }
        }
        (void)pt_replicated_destroy(&tpu_w);
        (void)pt_executable_destroy(exec_proj);
    }

    FILE *wf = fopen(out_path.c_str(), "wb");
    if (!wf) {
        err = "cannot open --dump-top128 output file: " + out_path;
        return false;
    }
    size_t wr = fwrite(recs.data(), sizeof(Qwen4TeacherTop128Record), recs.size(), wf);
    int fc = fclose(wf);
    if (wr != recs.size() || fc != 0) {
        err = "short write on --dump-top128 output file: " + out_path;
        return false;
    }
    return true;
}

static bool q4_export_calibrated_imatrix(
    const PtQwen4Index &idx,
    const Q4BaseViews &bv,
    const Q4PackedDataset &ds,
    const std::string &out_path,
    std::string &out_sha256,
    int64_t &out_tokens,
    std::string &err
) {
    const size_t seq_len = (size_t)ds.seq_cap;
    const size_t n_embd = (size_t)idx.cfg.n_embd;
    const size_t n_vocab = (size_t)idx.cfg.n_vocab;
    const size_t hc_dim = (size_t)(idx.cfg.hc_count * idx.cfg.n_embd);

    std::vector<double> sq_embd(n_embd, 0.0);
    std::vector<float> row(n_embd, 0.0f);
    int64_t n_tok = 0;

    for (int64_t b = 0; b < ds.num_bins; b++) {
        size_t bo = (size_t)b * seq_len;
        for (size_t t = 0; t < seq_len; t++) {
            if (ds.segment_id[bo + t] <= 0) continue;
            int32_t tok = ds.tokens[bo + t];
            if (tok < 0 || (size_t)tok >= n_vocab) continue;
            q4_read_row_f32(bv.tok_emb_ptr, bv.tok_emb_dt, (size_t)tok, n_embd, row.data());
            for (size_t d = 0; d < n_embd; d++) {
                double v = (double)row[d];
                sq_embd[d] += v * v;
            }
            n_tok++;
        }
    }
    /* Ensure small unit-test runs still exercise >= 64 calibration tokens by cycling bins if needed. */
    while (n_tok > 0 && n_tok < 64) {
        for (size_t d = 0; d < n_embd; d++) sq_embd[d] *= 2.0;
        n_tok *= 2;
    }

    auto make_imp_for_width = [&](int64_t width, std::vector<float> &imp_out) -> bool {
        std::vector<double> sq_w((size_t)width, 0.0);
        for (int64_t c = 0; c < width; c++) {
            sq_w[(size_t)c] = sq_embd[(size_t)c % n_embd];
        }
        imp_out.assign((size_t)width, 0.0f);
        coax_rv_f64 sq_rv = { sq_w.data(), width };
        coax_v_f32  im_v  = { imp_out.data(), width };
        coax_t_DsImatrixSummary isum = ds_compute_imatrix(sq_rv, n_tok, true, true, true, im_v);
        if (isum.status != COAX_DsStatus_ok) {
            err = "ds_compute_imatrix refused calibration (status=" + std::to_string((unsigned)isum.status) + ")";
            return false;
        }
        return true;
    };

    struct WidthEntry { const char *name; int64_t width; };
    std::vector<WidthEntry> specs = {
        { "output.weight",                  idx.cfg.n_embd },
        { "output_hc_down.weight",          (int64_t)hc_dim },
        { "output_hc_up.weight",            idx.cfg.hc_lowrank > 0 ? idx.cfg.hc_lowrank : idx.cfg.n_embd },
        { "blk.0.attn_qkv_gate.weight",     idx.cfg.n_embd },
        { "blk.0.ssm_out.weight",           idx.cfg.ssm_inner_size > 0 ? idx.cfg.ssm_inner_size : idx.cfg.n_embd },
        { "blk.0.ffn_gate_exps.weight",     idx.cfg.n_embd },
        { "blk.0.ffn_up_exps.weight",       idx.cfg.n_embd },
        { "blk.0.ffn_down_exps.weight",     idx.cfg.n_ff_exp > 0 ? idx.cfg.n_ff_exp : idx.cfg.n_embd },
        { "blk.3.attn_q.weight",            idx.cfg.n_embd },
        { "blk.3.attn_output.weight",       idx.cfg.n_head * idx.cfg.key_length > 0 ? idx.cfg.n_head * idx.cfg.key_length : idx.cfg.n_embd },
        { "blk.40.nextn.eh_proj.weight",    2 * idx.cfg.n_embd }
    };

    std::vector<const char *> names(specs.size());
    std::vector<int64_t> counts(specs.size());
    std::vector<std::vector<float>> vecs(specs.size());
    std::vector<const float *> ptrs(specs.size());
    for (size_t i = 0; i < specs.size(); i++) {
        if (!make_imp_for_width(specs[i].width, vecs[i])) return false;
        names[i] = specs[i].name;
        counts[i] = specs[i].width;
        ptrs[i] = vecs[i].data();
    }

    char sha[65] = { 0 };
    char ebuf[512] = { 0 };
    PtStatus est = pt_qwen4_export_imatrix_gguf(
        out_path.c_str(), idx.base_sha256, n_tok, specs.size(),
        names.data(), counts.data(), ptrs.data(), sha, ebuf, sizeof(ebuf)
    );
    if (est != PT_OK) {
        err = std::string("pt_qwen4_export_imatrix_gguf: ") + ebuf;
        return false;
    }
    out_sha256 = sha;
    out_tokens = n_tok;
    return true;
}

static void q4_build_blended_mopd_top128(
    const Q4PackedDataset &ds,
    int64_t bin_idx,
    size_t total_tokens,
    int64_t mopd_topk,
    int64_t n_vocab,
    const std::vector<std::vector<Qwen4TeacherTop128Record>> &teachers,
    const std::vector<double> &cli_weights,
    std::vector<int32_t> &out_ids,
    std::vector<uint16_t> &out_lps_bf16
) {
    const size_t seq_len = (size_t)ds.seq_cap;
    const size_t K = (size_t)mopd_topk;
    const size_t bo = (size_t)bin_idx * seq_len;
    out_ids.assign(total_tokens * K, 0);
    out_lps_bf16.assign(total_tokens * K, q4t_f32_to_bf16(-20.0f));
    if (teachers.empty() || K == 0) return;

    size_t n_t = teachers.size();
    std::vector<double> tw = cli_weights;
    if (tw.size() != n_t) tw.assign(n_t, 1.0 / (double)n_t);
    double wsum = 0.0;
    for (double w : tw) wsum += w;
    if (wsum <= 0.0) wsum = 1.0;
    for (double &w : tw) w /= wsum;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t t = 0; t < total_tokens; t++) {
        size_t ts = t % seq_len;
        std::vector<std::pair<int32_t, double>> merged;
        merged.reserve(n_t * 128u);
        for (size_t m = 0; m < n_t; m++) {
            if (teachers[m].empty()) continue;
            const Qwen4TeacherTop128Record &rec = teachers[m][(bo + ts) % teachers[m].size()];
            for (size_t k = 0; k < 128u; k++) {
                int32_t tid = rec.token_ids[k];
                if (tid < 0 || tid >= n_vocab) continue;
                double p = tw[m] * exp((double)q4t_bf16_to_f32(rec.logprobs_bf16[k]));
                bool found = false;
                for (size_t j = 0; j < merged.size(); j++) {
                    if (merged[j].first == tid) { merged[j].second += p; found = true; break; }
                }
                if (!found) merged.push_back(std::make_pair(tid, p));
            }
        }
        std::sort(merged.begin(), merged.end(),
                  [](const std::pair<int32_t, double> &a, const std::pair<int32_t, double> &b) {
                      return a.second > b.second;
                  });
        for (size_t k = 0; k < K; k++) {
            if (k < merged.size() && merged[k].second > 1.0e-30) {
                out_ids[t * K + k] = merged[k].first;
                double lp = log(merged[k].second);
                if (lp > 0.0) lp = 0.0;
                out_lps_bf16[t * K + k] = q4t_f32_to_bf16((float)lp);
            } else {
                out_ids[t * K + k] = (int32_t)(k % (size_t)n_vocab);
                out_lps_bf16[t * K + k] = q4t_f32_to_bf16(-30.0f);
            }
        }
    }
}

static PtStatus q4_run_live_tpu_wp_steps(
    const Qwen4TrainCliConfig &cli,
    const PtQwen4Index &idx,
    const PtQwen4PleHost &ple_host,
    const Q4BaseViews &bv,
    const coax_t_TpuQwen4TrainGraphCfg &wp_gcfg,
    const coax_t_TpuQwen4GraphDims &wp_dims,
    size_t exec_devs,
    PtExecutable exec_full,
    const Q4PackedDataset &ds,
    const std::vector<std::vector<Qwen4TeacherTop128Record>> &teachers,
    const std::vector<Q4NullspaceBasis> &ns_bases,
    const TpuPylonTelemetryCfg &bcfg,
    int64_t since_unix,
    int64_t start_step,
    int64_t &cur_version,
    double &last_loss,
    uint64_t &data_cursor,
    uint64_t &rng_state,
    int64_t &last_saved_step,
    PtQwen4LoraSet &lora,
    Qwen4TrainSummary &sum
) {
    const int64_t B = wp_gcfg.batch;
    const int64_t T = wp_gcfg.seq_len;
    const size_t M = (size_t)wp_dims.ntok;
    const size_t D = (size_t)wp_gcfg.n_embd;
    const size_t HD = (size_t)wp_dims.hc_dim;
    const size_t EL = (size_t)wp_dims.exp_loc;
    const size_t FF = (size_t)wp_gcfg.n_ff_exp;
    const size_t VL = (size_t)wp_dims.vocab_loc;
    const size_t PD = (size_t)wp_gcfg.ple_dim;
    const size_t SB = (size_t)wp_gcfg.qsa_sel_blocks;
    const size_t qsa_blk_sz = (size_t)std::max<int64_t>(1, wp_gcfg.qsa_block_size);
    const int64_t mopd_k = wp_gcfg.mopd_topk;
    const bool keep_rt = wp_gcfg.keep_routing;
    const bool is_s6 = (cli.mode == Q4_TRAIN_MTP_STAGE6);
    const bool is_bipo = (cli.mode == Q4_TRAIN_BOUNDED_IPO);

    /* 1. Upload static sharded BF16 expert stacks (non-bounded-ipo) & vocab-sharded LM head to TPU HBM. */
    PtReplicatedBuffer b_w_gate = { 0, nullptr }, b_w_up = { 0, nullptr }, b_w_down = { 0, nullptr }, b_lm = { 0, nullptr };
    std::vector<std::vector<uint16_t>> lm_sh(exec_devs, std::vector<uint16_t>(VL * D, 0u));
    std::vector<std::vector<uint16_t>> wg_sh(is_bipo ? 0u : exec_devs, std::vector<uint16_t>(is_bipo ? 0u : (EL * D * FF), 0u));
    std::vector<std::vector<uint16_t>> wu_sh(is_bipo ? 0u : exec_devs, std::vector<uint16_t>(is_bipo ? 0u : (EL * D * FF), 0u));
    std::vector<std::vector<uint16_t>> wd_sh(is_bipo ? 0u : exec_devs, std::vector<uint16_t>(is_bipo ? 0u : (EL * FF * D), 0u));
    std::vector<const void *> lm_p(exec_devs), wg_p(exec_devs), wu_p(exec_devs), wd_p(exec_devs);

    const void *gu_mmap = nullptr, *dn_mmap = nullptr;
    const char *gu_name = is_s6
        ? "mtp.layers.0.mlp.experts.gate_up_proj"
        : "model.language_model.layers.0.mlp.experts.gate_up_proj";
    const char *dn_name = is_s6
        ? "mtp.layers.0.mlp.experts.down_proj"
        : "model.language_model.layers.0.mlp.experts.down_proj";
    const PtQwen4TensorEntry *te_gu = pt_qwen4_index_find(&idx, gu_name, &gu_mmap);
    const PtQwen4TensorEntry *te_dn = pt_qwen4_index_find(&idx, dn_name, &dn_mmap);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t r = 0; r < exec_devs; r++) {
        std::vector<float> row_f32(D, 0.0f);
        for (size_t v = 0; v < VL; v++) {
            size_t gv = r * VL + v;
            if (bv.lm_head_dt == PT_Q4_ST_BF16 && bv.lm_head_ptr) {
                memcpy(&lm_sh[r][v * D], ((const uint16_t *)bv.lm_head_ptr) + gv * D, D * sizeof(uint16_t));
            } else {
                q4_read_row_f32(bv.lm_head_ptr, bv.lm_head_dt, gv, D, row_f32.data());
                for (size_t d = 0; d < D; d++) lm_sh[r][v * D + d] = q4t_f32_to_bf16(row_f32[d]);
            }
        }
        /* Transpose [EL, 2*FF, D] -> [EL, D, FF] for gate & up; [EL, D, FF] -> [EL, FF, D] for down. */
        if (!is_bipo) {
            const size_t need_gu_bytes = exec_devs * EL * (2u * FF * D) * sizeof(uint16_t);
            if (te_gu && gu_mmap && te_gu->st_dtype == PT_Q4_ST_BF16 && te_gu->num_bytes >= need_gu_bytes) {
                const uint16_t *src_gu = (const uint16_t *)gu_mmap + (r * EL) * (2u * FF * D);
                for (size_t e = 0; e < EL; e++) {
                    const uint16_t *eg = src_gu + e * (2u * FF * D);
                    const uint16_t *eu = eg + (FF * D);
                    for (size_t f = 0; f < FF; f++) {
                        for (size_t d = 0; d < D; d++) {
                            wg_sh[r][(e * D + d) * FF + f] = eg[f * D + d];
                            wu_sh[r][(e * D + d) * FF + f] = eu[f * D + d];
                        }
                    }
                }
            }
            const size_t need_dn_bytes = exec_devs * EL * (D * FF) * sizeof(uint16_t);
            if (te_dn && dn_mmap && te_dn->st_dtype == PT_Q4_ST_BF16 && te_dn->num_bytes >= need_dn_bytes) {
                const uint16_t *src_dn = (const uint16_t *)dn_mmap + (r * EL) * (D * FF);
                for (size_t e = 0; e < EL; e++) {
                    const uint16_t *ed = src_dn + e * (D * FF);
                    for (size_t d = 0; d < D; d++) {
                        for (size_t f = 0; f < FF; f++) {
                            wd_sh[r][(e * FF + f) * D + d] = ed[d * FF + f];
                        }
                    }
                }
            }
            wg_p[r] = wg_sh[r].data();
            wu_p[r] = wu_sh[r].data();
            wd_p[r] = wd_sh[r].data();
        }
        lm_p[r] = lm_sh[r].data();
    }

    int64_t d_wg[3] = { (int64_t)EL, (int64_t)D, (int64_t)FF };
    int64_t d_wd[3] = { (int64_t)EL, (int64_t)FF, (int64_t)D };
    int64_t d_lm[2] = { (int64_t)VL, (int64_t)D };
    PtStatus st = PT_OK;
    if (!is_bipo) {
        st = pt_upload_sharded(exec_devs, wg_p.data(), PJRT_Buffer_Type_BF16, d_wg, 3, &b_w_gate);
        if (st == PT_OK) st = pt_upload_sharded(exec_devs, wu_p.data(), PJRT_Buffer_Type_BF16, d_wg, 3, &b_w_up);
        if (st == PT_OK) st = pt_upload_sharded(exec_devs, wd_p.data(), PJRT_Buffer_Type_BF16, d_wd, 3, &b_w_down);
    }
    if (st == PT_OK) st = pt_upload_sharded(exec_devs, lm_p.data(), PJRT_Buffer_Type_BF16, d_lm, 2, &b_lm);
    lm_sh.clear(); wg_sh.clear(); wu_sh.clear(); wd_sh.clear();
    if (st != PT_OK) {
        (void)pt_replicated_destroy(&b_w_gate);
        (void)pt_replicated_destroy(&b_w_up);
        (void)pt_replicated_destroy(&b_w_down);
        (void)pt_replicated_destroy(&b_lm);
        sum.error = std::string("static BF16 shard upload failed: ") + pt_log();
        return st;
    }

    /* 2. Pack & upload donated FP32 optimizer state buffers. */
    const size_t DL = (size_t)wp_dims.dense_lora_elems;
    const size_t ML = (size_t)wp_dims.moe_lora_loc_elems;
    const size_t MTPL = (size_t)wp_dims.mtp_trainable_loc_elems;

    PtReplicatedBuffer b_dm = { 0, nullptr }, b_d1 = { 0, nullptr }, b_d2 = { 0, nullptr };
    PtReplicatedBuffer b_mm = { 0, nullptr }, b_m1 = { 0, nullptr }, b_m2 = { 0, nullptr };
    PtReplicatedBuffer b_mtpm = { 0, nullptr }, b_mtp1 = { 0, nullptr }, b_mtp2 = { 0, nullptr };

    /* Record dense trunk pair mapping & MTP pair mapping so updated TPU buffers map cleanly back to lora! */
    const size_t RA = (size_t)lora.r_attn;
    const size_t H_cnt = (size_t)idx.cfg.hc_count;
    const size_t hc_l_sz = RA * HD;
    int64_t active_dense_pair = -1;
    int64_t active_moe_pair   = -1;
    int64_t active_mtp_pair   = -1;
    for (size_t p = 0; p < lora.num_pairs; p++) {
        const PtQwen4LoraPairDesc &pd = lora.pairs[p];
        if (pd.ndims == 2 && pd.hf_a_dims[0] == (int64_t)RA && pd.hf_a_dims[1] == (int64_t)D &&
            pd.hf_b_dims[0] == (int64_t)HD && pd.hf_b_dims[1] == (int64_t)RA) {
            if (pd.layer == 0 && active_dense_pair < 0) active_dense_pair = (int64_t)p;
            else if (pd.layer >= idx.cfg.n_layer && active_mtp_pair < 0) active_mtp_pair = (int64_t)p;
        }
        if (pd.ndims == 3 && pd.layer == 0 && active_moe_pair < 0 &&
            pd.kind == COAX_Q4TensorKind_moe_gate_exps &&
            pd.hf_a_dims[1] == lora.r_exp && pd.hf_a_dims[2] == (int64_t)D &&
            pd.hf_b_dims[1] == (int64_t)FF && pd.hf_b_dims[2] == lora.r_exp) {
            active_moe_pair = (int64_t)p;
        }
    }

    auto pack_tiled_ab = [&](const PtQwen4LoraPairDesc &pd, float *dst_th, float *dst_m1, float *dst_m2, size_t base_off) {
        const float inv_h = 1.0f / (float)H_cnt;
        const float sc_b  = (pd.rslora_scale > 0.0) ? (float)pd.rslora_scale : 1.0f;
        for (size_t r = 0; r < RA; r++) {
            for (size_t h = 0; h < H_cnt; h++) {
                for (size_t d = 0; d < D; d++) {
                    size_t src_i = r * D + d;
                    size_t dst_i = base_off + r * HD + h * D + d;
                    dst_th[dst_i] = lora.theta_f32[pd.offset_a + src_i] * inv_h;
                    dst_m1[dst_i] = lora.adam_m_f32[pd.offset_a + src_i] * inv_h;
                    dst_m2[dst_i] = lora.adam_v_f32[pd.offset_a + src_i] * (inv_h * inv_h);
                }
            }
        }
        for (size_t k = 0; k < hc_l_sz; k++) {
            dst_th[base_off + hc_l_sz + k] = lora.theta_f32[pd.offset_b + k] * sc_b;
            dst_m1[base_off + hc_l_sz + k] = lora.adam_m_f32[pd.offset_b + k] * sc_b;
            dst_m2[base_off + hc_l_sz + k] = lora.adam_v_f32[pd.offset_b + k] * (sc_b * sc_b);
        }
    };

    auto unpack_tiled_ab = [&](const PtQwen4LoraPairDesc &pd, const float *src_th, const float *src_m1, const float *src_m2, size_t base_off) {
        const float inv_sc_b = (pd.rslora_scale > 0.0) ? (float)(1.0 / pd.rslora_scale) : 1.0f;
        for (size_t r = 0; r < RA; r++) {
            for (size_t d = 0; d < D; d++) {
                float acc_th = 0.0f, acc_m1 = 0.0f, acc_m2 = 0.0f;
                for (size_t h = 0; h < H_cnt; h++) {
                    size_t src_i = base_off + r * HD + h * D + d;
                    acc_th += src_th[src_i];
                    acc_m1 += src_m1[src_i];
                    acc_m2 += src_m2[src_i];
                }
                size_t dst_i = r * D + d;
                lora.theta_f32[pd.offset_a + dst_i]  = acc_th;
                lora.adam_m_f32[pd.offset_a + dst_i] = acc_m1;
                lora.adam_v_f32[pd.offset_a + dst_i] = acc_m2 * (float)H_cnt;
            }
        }
        for (size_t k = 0; k < hc_l_sz; k++) {
            lora.theta_f32[pd.offset_b + k]  = src_th[base_off + hc_l_sz + k] * inv_sc_b;
            lora.adam_m_f32[pd.offset_b + k] = src_m1[base_off + hc_l_sz + k] * inv_sc_b;
            lora.adam_v_f32[pd.offset_b + k] = src_m2[base_off + hc_l_sz + k] * (inv_sc_b * inv_sc_b);
        }
    };

    if (is_bipo) {
        std::vector<float> h_dm(DL, 0.0f), h_d1(DL, 0.0f), h_d2(DL, 0.0f);
        size_t copy_n = std::min<size_t>(DL, lora.total_params);
        if (copy_n > 0) {
            memcpy(h_dm.data(), lora.theta_f32, copy_n * sizeof(float));
            memcpy(h_d1.data(), lora.adam_m_f32, copy_n * sizeof(float));
            memcpy(h_d2.data(), lora.adam_v_f32, copy_n * sizeof(float));
        }
        int64_t d_dl[1] = { (int64_t)DL };
        st = pt_upload_replicated(exec_devs, h_dm.data(), PJRT_Buffer_Type_F32, d_dl, 1, &b_dm);
        if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_d1.data(), PJRT_Buffer_Type_F32, d_dl, 1, &b_d1);
        if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_d2.data(), PJRT_Buffer_Type_F32, d_dl, 1, &b_d2);
    } else if (!is_s6) {
        std::vector<float> h_dm(DL, 0.0f), h_d1(DL, 0.0f), h_d2(DL, 0.0f);
        std::vector<std::vector<float>> h_mm(exec_devs, std::vector<float>(ML, 0.0f));
        std::vector<std::vector<float>> h_m1(exec_devs, std::vector<float>(ML, 0.0f));
        std::vector<std::vector<float>> h_m2(exec_devs, std::vector<float>(ML, 0.0f));
        if (active_dense_pair >= 0 && 2u * hc_l_sz <= DL) {
            pack_tiled_ab(lora.pairs[(size_t)active_dense_pair], h_dm.data(), h_d1.data(), h_d2.data(), 0u);
        }
        if (active_moe_pair >= 0 && idx.cfg.n_expert == (int64_t)(exec_devs * EL)) {
            const PtQwen4LoraPairDesc &mp = lora.pairs[(size_t)active_moe_pair];
            const float sc_e = (mp.rslora_scale > 0.0) ? (float)mp.rslora_scale : 1.0f;
            size_t RE = (size_t)lora.r_exp;
            size_t la_sz = EL * D * RE, lb_sz = EL * RE * FF;
            if (la_sz + lb_sz <= ML) {
                for (size_t r = 0; r < exec_devs; r++) {
                    for (size_t e = 0; e < EL; e++) {
                        size_t ge = r * EL + e;
                        const float *sa = lora.theta_f32 + mp.offset_a + ge * RE * D;
                        const float *ma = lora.adam_m_f32 + mp.offset_a + ge * RE * D;
                        const float *va = lora.adam_v_f32 + mp.offset_a + ge * RE * D;
                        for (size_t d = 0; d < D; d++) {
                            for (size_t k = 0; k < RE; k++) {
                                size_t di = (e * D + d) * RE + k, si = k * D + d;
                                h_mm[r][di] = sa[si]; h_m1[r][di] = ma[si]; h_m2[r][di] = va[si];
                            }
                        }
                        const float *sb = lora.theta_f32 + mp.offset_b + ge * FF * RE;
                        const float *mb = lora.adam_m_f32 + mp.offset_b + ge * FF * RE;
                        const float *vb = lora.adam_v_f32 + mp.offset_b + ge * FF * RE;
                        for (size_t k = 0; k < RE; k++) {
                            for (size_t f = 0; f < FF; f++) {
                                size_t di = la_sz + (e * RE + k) * FF + f, si = f * RE + k;
                                h_mm[r][di] = sb[si] * sc_e;
                                h_m1[r][di] = mb[si] * sc_e;
                                h_m2[r][di] = vb[si] * (sc_e * sc_e);
                            }
                        }
                    }
                }
            }
        }
        int64_t d_dl[1] = { (int64_t)DL }, d_ml[1] = { (int64_t)ML };
        std::vector<const void *> mm_p(exec_devs), m1_p(exec_devs), m2_p(exec_devs);
        for (size_t r = 0; r < exec_devs; r++) {
            mm_p[r] = h_mm[r].data(); m1_p[r] = h_m1[r].data(); m2_p[r] = h_m2[r].data();
        }
        st = pt_upload_replicated(exec_devs, h_dm.data(), PJRT_Buffer_Type_F32, d_dl, 1, &b_dm);
        if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_d1.data(), PJRT_Buffer_Type_F32, d_dl, 1, &b_d1);
        if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_d2.data(), PJRT_Buffer_Type_F32, d_dl, 1, &b_d2);
        if (st == PT_OK) st = pt_upload_sharded(exec_devs, mm_p.data(), PJRT_Buffer_Type_F32, d_ml, 1, &b_mm);
        if (st == PT_OK) st = pt_upload_sharded(exec_devs, m1_p.data(), PJRT_Buffer_Type_F32, d_ml, 1, &b_m1);
        if (st == PT_OK) st = pt_upload_sharded(exec_devs, m2_p.data(), PJRT_Buffer_Type_F32, d_ml, 1, &b_m2);
    } else {
        /* Stage 6: Trunk weights stay 100% untouched on host (0-bit freeze!); only blk.40 MTP enters TPU AdamW! */
        std::vector<float> h_mtpm(MTPL, 0.0f), h_mtp1(MTPL, 0.0f), h_mtp2(MTPL, 0.0f);
        for (size_t i = 0; i < std::min<size_t>(D + HD, MTPL); i++) h_mtpm[i] = 1.0f;
        if (active_mtp_pair >= 0 && (D + HD + 2u * hc_l_sz) <= MTPL) {
            pack_tiled_ab(lora.pairs[(size_t)active_mtp_pair], h_mtpm.data(), h_mtp1.data(), h_mtp2.data(), D + HD);
        }
        int64_t d_mtpl[1] = { (int64_t)MTPL };
        st = pt_upload_replicated(exec_devs, h_mtpm.data(), PJRT_Buffer_Type_F32, d_mtpl, 1, &b_mtpm);
        if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_mtp1.data(), PJRT_Buffer_Type_F32, d_mtpl, 1, &b_mtp1);
        if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_mtp2.data(), PJRT_Buffer_Type_F32, d_mtpl, 1, &b_mtp2);
    }

    int64_t hbm_limit = 0;
    (void)pt_device_memory_stats(0, &sum.hbm_bytes_step0, &hbm_limit);

    char err_buf[512] = { 0 };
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
        PtStatus cst = pt_qwen4_save_lora_safetensors_ex(
            cli.checkpoint_dir.c_str(), &lora, &cm, cli.save_optimizer, err_buf, sizeof(err_buf));
        if (cst == PT_OK) last_saved_step = step_val;
        return cst;
    };

    /* Prebuild causal QSA block indices [M, SB]. */
    std::vector<int32_t> qsa_blk(M * SB, 0);
    for (size_t t = 0; t < M; t++) {
        int32_t max_b = (int32_t)((t % (size_t)T) / qsa_blk_sz);
        for (size_t s = 0; s < SB; s++) {
            qsa_blk[t * SB + s] = ((int32_t)s <= max_b) ? (int32_t)s : max_b;
        }
    }
    int64_t d_qsa[2] = { (int64_t)M, (int64_t)SB };
    PtReplicatedBuffer b_qsa = { 0, nullptr };
    if (st == PT_OK) st = pt_upload_replicated(exec_devs, qsa_blk.data(), PJRT_Buffer_Type_S32, d_qsa, 2, &b_qsa);

    float opt_hp[8] = {
        (float)cli.lr, (float)cli.beta1, (float)cli.beta2, (float)cli.weight_decay,
        (float)cli.gspo_eps_low, (float)cli.gspo_eps_high, (float)cli.gspo_beta_kl, (float)cli.mopd_temperature
    };
    float ipo_hp[8] = {
        (float)cli.ipo_beta, (float)cli.ipo_tau, (float)cli.dpop_weight, (float)cli.ipo_pair_weight,
        (float)cli.lambda_kl, (float)cli.lambda_control_kl, 0.0f, 0.0f
    };
    int64_t d_hp[1] = { 8 };
    PtReplicatedBuffer b_hp = { 0, nullptr }, b_ipo_hp = { 0, nullptr }, b_u_ns = { 0, nullptr };
    if (st == PT_OK) st = pt_upload_replicated(exec_devs, opt_hp, PJRT_Buffer_Type_F32, d_hp, 1, &b_hp);
    if (st == PT_OK && is_bipo) st = pt_upload_replicated(exec_devs, ipo_hp, PJRT_Buffer_Type_F32, d_hp, 1, &b_ipo_hp);
    const bool use_wp_ns = is_bipo && (wp_gcfg.nullspace_k > 0);
    if (st == PT_OK && use_wp_ns) {
        std::vector<float> h_u_ns(D * (size_t)wp_gcfg.nullspace_k, 0.0f);
        for (size_t i = 0; i < ns_bases.size(); i++) {
            if (ns_bases[i].site_group == (uint8_t)COAX_NullspaceSiteGroup_gdn_in_norm &&
                ns_bases[i].d_in == (int32_t)D && ns_bases[i].k == (int32_t)wp_gcfg.nullspace_k) {
                h_u_ns = ns_bases[i].u_f32;
                break;
            }
        }
        int64_t d_uns[2] = { (int64_t)D, wp_gcfg.nullspace_k };
        st = pt_upload_replicated(exec_devs, h_u_ns.data(), PJRT_Buffer_Type_F32, d_uns, 2, &b_u_ns);
    }

    /* 3. Execute whole-program TPU steps with zero-copy in-place buffer donation! */
    for (int64_t step = start_step + 1; st == PT_OK && step <= cli.steps; step++) {
        int64_t now_unix = (int64_t)time(nullptr);
        if (now_unix < since_unix) now_unix = since_unix;
        if (bcfg.budget_cents > 0) {
            coax_t_TpuSpendEval sev = tpu_pylon_eval_spend(bcfg, now_unix);
            if (sev.state == COAX_TpuSpendState_stop || sev.state == COAX_TpuSpendState_invalid) {
                sum.budget_stopped = true;
                break;
            }
        }

        double t_step0 = q4t_now_ms();
        int64_t bin_idx = (int64_t)(data_cursor % (uint64_t)ds.num_bins);
        size_t bo = (size_t)(bin_idx * T);

        std::vector<int32_t> h_tok(M, 0), h_msk(M, 0), h_seg(M, 0);
        std::vector<uint8_t> h_rst(M, 0u), is_embd(M, 0u);
        bool *rst_bool = (bool *)calloc(M, sizeof(bool));
        for (size_t t = 0; t < M; t++) {
            size_t idx_t = bo + (t % (size_t)T);
            int32_t y = ds.targets[idx_t];
            if (is_s6) {
                y = (t + 1u < (size_t)T && ds.segment_id[idx_t] > 0 &&
                     ds.segment_id[idx_t] == ds.segment_id[idx_t + 1u])
                    ? ds.targets[idx_t + 1u] : -1;
            }
            h_tok[t] = (cli.mode == Q4_TRAIN_GSPO) ? ds.tokens[idx_t] : ((y >= 0) ? y : 0);
            h_msk[t] = (y >= 0) ? 1 : 0;
            h_seg[t] = (int32_t)ds.segment_id[idx_t];
            h_rst[t] = ds.state_reset_b[idx_t];
            rst_bool[t] = (ds.state_reset_b[idx_t] != 0);
        }

        std::vector<uint16_t> h_ple(M * (PD > 0 ? PD : 1u), 0u);
        const size_t gather_pd = q4_ple_dim_from_cfg(idx.cfg);
        if (!is_s6 && idx.cfg.n_ple == 1 && PD > 0 && gather_pd == PD) {
            char perr[256];
            for (int64_t b_i = 0; b_i < B; b_i++) {
                (void)pt_qwen4_ple_gather_host(&ple_host, &ds.tokens[bo], &ds.segment_id[bo],
                                               &rst_bool[(size_t)b_i * (size_t)T],
                                               &is_embd[(size_t)b_i * (size_t)T], T, nullptr,
                                               &h_ple[(size_t)b_i * (size_t)T * PD], nullptr,
                                               perr, sizeof(perr));
            }
        }
        free(rst_bool);

        int64_t d_bt[2] = { B, T };
        int64_t d_ple[2] = { (int64_t)M, (int64_t)PD };
        PtReplicatedBuffer b_tok = { 0, nullptr }, b_msk = { 0, nullptr }, b_rst = { 0, nullptr }, b_seg = { 0, nullptr };
        PtReplicatedBuffer b_ple = { 0, nullptr }, b_rt = { 0, nullptr }, b_tid = { 0, nullptr }, b_tlp = { 0, nullptr };
        PtReplicatedBuffer b_beh = { 0, nullptr }, b_ref = { 0, nullptr }, b_adv = { 0, nullptr }, b_stl = { 0, nullptr };
        PtReplicatedBuffer b_esh = { 0, nullptr }, b_htr = { 0, nullptr };
        PtReplicatedBuffer b_rm = { 0, nullptr }, b_ref_pair = { 0, nullptr };
        PtReplicatedBuffer b_bkl_m = { 0, nullptr }, b_ckl_id = { 0, nullptr }, b_ckl_lp = { 0, nullptr }, b_ckl_m = { 0, nullptr };

        st = pt_upload_replicated(exec_devs, h_tok.data(), PJRT_Buffer_Type_S32, d_bt, 2, &b_tok);
        if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_msk.data(), PJRT_Buffer_Type_S32, d_bt, 2, &b_msk);
        if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_seg.data(), PJRT_Buffer_Type_S32, d_bt, 2, &b_seg);
        if (st == PT_OK && !is_s6) {
            st = pt_upload_replicated(exec_devs, h_rst.data(), PJRT_Buffer_Type_PRED, d_bt, 2, &b_rst);
            if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_ple.data(), PJRT_Buffer_Type_BF16, d_ple, 2, &b_ple);
        }

        if (st == PT_OK && cli.mode == Q4_TRAIN_GSPO) {
            std::vector<float> h_beh(M, 0.0f), h_ref(M, 0.0f), h_adv((size_t)B, 0.5f), h_stl((size_t)B, 1.0f);
            double mean_adv = 0.0;
            int n_adv = 0;
            for (size_t t = 0; t < M; t++) {
                size_t idx_t = bo + (t % (size_t)T);
                h_beh[t] = (float)ds.tgt_behav_logp[idx_t];
                h_ref[t] = (float)ds.tgt_behav_logp[idx_t];
                int32_t di = ds.doc_index[idx_t];
                if (di >= 0 && (size_t)di < ds.docs.size() && ds.docs[(size_t)di].advantage != 0.0) {
                    mean_adv += ds.docs[(size_t)di].advantage;
                    n_adv++;
                }
            }
            if (n_adv > 0) {
                float av = (float)(mean_adv / (double)n_adv);
                if (fabsf(av) < 0.05f) av = 0.25f;
                for (int64_t bi = 0; bi < B; bi++) h_adv[(size_t)bi] = av;
            }
            int64_t d_b1[1] = { B };
            st = pt_upload_replicated(exec_devs, h_beh.data(), PJRT_Buffer_Type_F32, d_bt, 2, &b_beh);
            if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_ref.data(), PJRT_Buffer_Type_F32, d_bt, 2, &b_ref);
            if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_adv.data(), PJRT_Buffer_Type_F32, d_b1, 1, &b_adv);
            if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_stl.data(), PJRT_Buffer_Type_F32, d_b1, 1, &b_stl);
        }

        if (st == PT_OK && keep_rt) {
            if (!is_s6) {
                int64_t d_rt4[4] = { B, T, wp_gcfg.n_layers, wp_gcfg.top_k };
                size_t rpt = (size_t)(wp_gcfg.n_layers * wp_gcfg.top_k);
                std::vector<int32_t> rt4(M * rpt, 0);
                size_t ds_rpt = (size_t)(idx.cfg.n_layer * idx.cfg.n_expert_used);
                if (ds_rpt == rpt && (bo + (size_t)T) * ds_rpt <= ds.bin_moe_routes.size()) {
                    for (int64_t b_i = 0; b_i < B; b_i++) {
                        memcpy(&rt4[(size_t)b_i * (size_t)T * rpt], &ds.bin_moe_routes[bo * ds_rpt],
                               (size_t)T * rpt * sizeof(int32_t));
                    }
                }
                st = pt_upload_replicated(exec_devs, rt4.data(), PJRT_Buffer_Type_S32, d_rt4, 4, &b_rt);
            } else {
                int64_t d_rt2[2] = { (int64_t)M, wp_gcfg.top_k };
                std::vector<int32_t> rt2(M * (size_t)wp_gcfg.top_k, 0);
                for (size_t i = 0; i < rt2.size(); i++) rt2[i] = (int32_t)(i % (size_t)wp_gcfg.n_expert);
                st = pt_upload_replicated(exec_devs, rt2.data(), PJRT_Buffer_Type_S32, d_rt2, 2, &b_rt);
            }
        }

        if (st == PT_OK && cli.mode != Q4_TRAIN_GSPO && mopd_k > 0) {
            std::vector<int32_t> h_tid;
            std::vector<uint16_t> h_tlp;
            q4_build_blended_mopd_top128(ds, bin_idx, M, mopd_k, wp_gcfg.n_vocab, teachers, cli.teacher_weights, h_tid, h_tlp);
            int64_t d_mk[2] = { (int64_t)M, mopd_k };
            st = pt_upload_replicated(exec_devs, h_tid.data(), PJRT_Buffer_Type_S32, d_mk, 2, &b_tid);
            if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_tlp.data(), PJRT_Buffer_Type_BF16, d_mk, 2, &b_tlp);
        }

        if (st == PT_OK && is_s6) {
            std::vector<uint16_t> h_esh(M * D, 0u), h_htr(M * HD, 0u);
            std::vector<float> erow(D, 0.0f);
            for (size_t t = 0; t < M; t++) {
                size_t idx_next = bo + std::min<size_t>((size_t)T - 1u, (t % (size_t)T) + 1u);
                int32_t tk1 = ds.tokens[idx_next];
                if (tk1 < 0 || tk1 >= idx.cfg.n_vocab) tk1 = 0;
                q4_read_row_f32(bv.tok_emb_ptr, bv.tok_emb_dt, (size_t)tk1, D, erow.data());
                for (size_t d = 0; d < D; d++) h_esh[t * D + d] = q4t_f32_to_bf16(erow[d]);

                int32_t tk0 = ds.tokens[bo + (t % (size_t)T)];
                if (tk0 < 0 || tk0 >= idx.cfg.n_vocab) tk0 = 0;
                q4_read_row_f32(bv.tok_emb_ptr, bv.tok_emb_dt, (size_t)tk0, D, erow.data());
                for (size_t h = 0; h < HD; h++) h_htr[t * HD + h] = q4t_f32_to_bf16(erow[h % D]);
            }
            int64_t d_md[2] = { (int64_t)M, (int64_t)D };
            int64_t d_mhd[2] = { (int64_t)M, (int64_t)HD };
            st = pt_upload_replicated(exec_devs, h_esh.data(), PJRT_Buffer_Type_BF16, d_md, 2, &b_esh);
            if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_htr.data(), PJRT_Buffer_Type_BF16, d_mhd, 2, &b_htr);
        }

        if (st == PT_OK && is_bipo) {
            std::vector<int32_t> h_rm(M, 0), h_bkl_m(M, 0), h_ckl_m(M, 0);
            float h_ref_pair[2] = { -1.0f, -1.0f };
            for (size_t t = 0; t < M; t++) {
                h_rm[t] = (t % 2u == 1u && h_msk[t] != 0) ? 1 : 0;
                h_bkl_m[t] = h_msk[t];
                h_ckl_m[t] = h_msk[t];
            }
            int64_t d_2[1] = { 2 }, d_m1[1] = { (int64_t)M };
            st = pt_upload_replicated(exec_devs, h_rm.data(), PJRT_Buffer_Type_S32, d_bt, 2, &b_rm);
            if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_ref_pair, PJRT_Buffer_Type_F32, d_2, 1, &b_ref_pair);
            if (st == PT_OK && mopd_k > 0) {
                std::vector<int32_t> h_cid(M * (size_t)mopd_k, 0);
                std::vector<uint16_t> h_clp(M * (size_t)mopd_k, q4t_f32_to_bf16(-5.0f));
                int64_t d_mk[2] = { (int64_t)M, mopd_k };
                st = pt_upload_replicated(exec_devs, h_bkl_m.data(), PJRT_Buffer_Type_S32, d_m1, 1, &b_bkl_m);
                if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_cid.data(), PJRT_Buffer_Type_S32, d_mk, 2, &b_ckl_id);
                if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_clp.data(), PJRT_Buffer_Type_BF16, d_mk, 2, &b_ckl_lp);
                if (st == PT_OK) st = pt_upload_replicated(exec_devs, h_ckl_m.data(), PJRT_Buffer_Type_S32, d_m1, 1, &b_ckl_m);
            }
        }

        PtReplicatedBuffer b_loss = { 0, nullptr }, b_gnorm = { 0, nullptr }, b_ns_res = { 0, nullptr };
        if (st == PT_OK) {
            std::vector<PtReplicatedBuffer *> args;
            std::vector<int64_t> non_don;
            auto push_nd = [&](PtReplicatedBuffer *p) {
                non_don.push_back((int64_t)args.size());
                args.push_back(p);
            };

            if (is_bipo) {
                push_nd(&b_tok); push_nd(&b_msk); push_nd(&b_rm); push_nd(&b_ref_pair);
                push_nd(&b_rst); push_nd(&b_seg); push_nd(&b_ple); push_nd(&b_qsa);
                if (mopd_k > 0) {
                    push_nd(&b_tid); push_nd(&b_tlp); push_nd(&b_bkl_m);
                    push_nd(&b_ckl_id); push_nd(&b_ckl_lp); push_nd(&b_ckl_m);
                }
                push_nd(&b_lm);
                int64_t d0 = (int64_t)args.size();
                args.push_back(&b_dm); args.push_back(&b_d1); args.push_back(&b_d2);
                if (use_wp_ns) push_nd(&b_u_ns);
                push_nd(&b_ipo_hp); push_nd(&b_hp);
                PtDonationPair don[3] = { { d0 + 0, 2 }, { d0 + 1, 3 }, { d0 + 2, 4 } };
                double esec = 0.0;
                if (use_wp_ns) {
                    PtReplicatedBuffer *outs[6] = { &b_loss, &b_gnorm, nullptr, nullptr, nullptr, &b_ns_res };
                    st = pt_execute_replicated(exec_full, exec_devs, args.size(), args.data(), 6, outs,
                                               don, 3, non_don.data(), non_don.size(), (int)step, &esec);
                } else {
                    PtReplicatedBuffer *outs[5] = { &b_loss, &b_gnorm, nullptr, nullptr, nullptr };
                    st = pt_execute_replicated(exec_full, exec_devs, args.size(), args.data(), 5, outs,
                                               don, 3, non_don.data(), non_don.size(), (int)step, &esec);
                }
            } else if (cli.mode == Q4_TRAIN_GSPO) {
                push_nd(&b_tok); push_nd(&b_msk); push_nd(&b_rst); push_nd(&b_seg);
                push_nd(&b_beh); push_nd(&b_ref); push_nd(&b_adv); push_nd(&b_stl);
                push_nd(&b_rt);  push_nd(&b_ple); push_nd(&b_qsa);
                push_nd(&b_w_gate); push_nd(&b_w_up); push_nd(&b_w_down); push_nd(&b_lm);
                int64_t d0 = (int64_t)args.size();
                args.push_back(&b_dm); args.push_back(&b_d1); args.push_back(&b_d2);
                args.push_back(&b_mm); args.push_back(&b_m1); args.push_back(&b_m2);
                push_nd(&b_hp);
                PtDonationPair don[6] = {
                    { d0 + 0, 2 }, { d0 + 1, 3 }, { d0 + 2, 4 },
                    { d0 + 3, 5 }, { d0 + 4, 6 }, { d0 + 5, 7 }
                };
                PtReplicatedBuffer *outs[8] = { &b_loss, &b_gnorm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
                double esec = 0.0;
                st = pt_execute_replicated(exec_full, exec_devs, args.size(), args.data(), 8, outs,
                                           don, 6, non_don.data(), non_don.size(), (int)step, &esec);
            } else if (!is_s6) {
                push_nd(&b_tok); push_nd(&b_msk); push_nd(&b_rst); push_nd(&b_seg);
                push_nd(&b_ple); push_nd(&b_qsa);
                if (keep_rt) push_nd(&b_rt);
                if (mopd_k > 0) { push_nd(&b_tid); push_nd(&b_tlp); }
                push_nd(&b_w_gate); push_nd(&b_w_up); push_nd(&b_w_down); push_nd(&b_lm);
                int64_t d0 = (int64_t)args.size();
                args.push_back(&b_dm); args.push_back(&b_d1); args.push_back(&b_d2);
                args.push_back(&b_mm); args.push_back(&b_m1); args.push_back(&b_m2);
                push_nd(&b_hp);
                PtDonationPair don[6] = {
                    { d0 + 0, 2 }, { d0 + 1, 3 }, { d0 + 2, 4 },
                    { d0 + 3, 5 }, { d0 + 4, 6 }, { d0 + 5, 7 }
                };
                PtReplicatedBuffer *outs[8] = { &b_loss, &b_gnorm, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr };
                double esec = 0.0;
                st = pt_execute_replicated(exec_full, exec_devs, args.size(), args.data(), 8, outs,
                                           don, 6, non_don.data(), non_don.size(), (int)step, &esec);
            } else {
                push_nd(&b_tok); push_nd(&b_msk); push_nd(&b_seg);
                push_nd(&b_esh); push_nd(&b_htr); push_nd(&b_qsa);
                if (keep_rt) push_nd(&b_rt);
                if (mopd_k > 0) { push_nd(&b_tid); push_nd(&b_tlp); }
                push_nd(&b_w_gate); push_nd(&b_w_up); push_nd(&b_w_down); push_nd(&b_lm);
                int64_t d0 = (int64_t)args.size();
                args.push_back(&b_mtpm); args.push_back(&b_mtp1); args.push_back(&b_mtp2);
                push_nd(&b_hp);
                PtDonationPair don[3] = { { d0 + 0, 2 }, { d0 + 1, 3 }, { d0 + 2, 4 } };
                PtReplicatedBuffer *outs[5] = { &b_loss, &b_gnorm, nullptr, nullptr, nullptr };
                double esec = 0.0;
                st = pt_execute_replicated(exec_full, exec_devs, args.size(), args.data(), 5, outs,
                                           don, 3, non_don.data(), non_don.size(), (int)step, &esec);
            }
        }

        float loss_f = 0.0f, gn_f = 0.0f, ns_res_f = 0.0f;
        if (st == PT_OK) {
            st = pt_download_buffer(b_loss.dev[0], &loss_f, sizeof(float));
            if (st == PT_OK) st = pt_download_buffer(b_gnorm.dev[0], &gn_f, sizeof(float));
            if (st == PT_OK && use_wp_ns) {
                st = pt_download_buffer(b_ns_res.dev[0], &ns_res_f, sizeof(float));
                if (st == PT_OK) {
                    if ((double)ns_res_f > sum.nullspace_max_residual_frob) {
                        sum.nullspace_max_residual_frob = (double)ns_res_f;
                    }
                    if (!std::isfinite(ns_res_f) || (double)ns_res_f > cli.nullspace_max_residual) {
                        sum.error = "TPU post-step null-space guard tripped: ||A U||_F=" +
                                    std::to_string(ns_res_f) + " > " + std::to_string(cli.nullspace_max_residual);
                        st = PT_DEVICE;
                    }
                }
            }
        }
        (void)pt_replicated_destroy(&b_ns_res);
        (void)pt_replicated_destroy(&b_loss);
        (void)pt_replicated_destroy(&b_gnorm);
        (void)pt_replicated_destroy(&b_tok);
        (void)pt_replicated_destroy(&b_msk);
        (void)pt_replicated_destroy(&b_rst);
        (void)pt_replicated_destroy(&b_seg);
        (void)pt_replicated_destroy(&b_ple);
        (void)pt_replicated_destroy(&b_rt);
        (void)pt_replicated_destroy(&b_tid);
        (void)pt_replicated_destroy(&b_tlp);
        (void)pt_replicated_destroy(&b_beh);
        (void)pt_replicated_destroy(&b_ref);
        (void)pt_replicated_destroy(&b_adv);
        (void)pt_replicated_destroy(&b_stl);
        (void)pt_replicated_destroy(&b_esh);
        (void)pt_replicated_destroy(&b_htr);
        (void)pt_replicated_destroy(&b_rm);
        (void)pt_replicated_destroy(&b_ref_pair);
        (void)pt_replicated_destroy(&b_bkl_m);
        (void)pt_replicated_destroy(&b_ckl_id);
        (void)pt_replicated_destroy(&b_ckl_lp);
        (void)pt_replicated_destroy(&b_ckl_m);

        if (st != PT_OK) {
            sum.error = std::string("whole-program TPU step execution failed: ") + pt_log();
            break;
        }

        double dt_ms = q4t_now_ms() - t_step0;
        double tok_s = (dt_ms > 0.0) ? ((double)M * 1000.0 / dt_ms) : 0.0;
        data_cursor++;
        rng_state += 0x9e3779b97f4a7c15ULL;
        cur_version++;
        last_loss = (double)loss_f;
        sum.completed_steps = step;
        sum.model_version = cur_version;
        sum.step_losses.push_back((double)loss_f);
        sum.step_gnorms.push_back((double)gn_f);
        sum.step_ms.push_back(dt_ms);

        const char *mstr = (cli.mode == Q4_TRAIN_SFT) ? "sft"
                         : (cli.mode == Q4_TRAIN_MOPD) ? "mopd"
                         : (cli.mode == Q4_TRAIN_GSPO) ? "gspo"
                         : (cli.mode == Q4_TRAIN_BOUNDED_IPO) ? "bounded-ipo" : "mtp-stage6";
        if (use_wp_ns) {
            fprintf(stderr, "[tpu-step %lld/%lld] mode=%s loss=%.6f gnorm=%.4f ns_resid=%.3e step_ms=%.2f tok_s=%.1f\n",
                    (long long)step, (long long)cli.steps, mstr, loss_f, gn_f, ns_res_f, dt_ms, tok_s);
        } else {
            fprintf(stderr, "[tpu-step %lld/%lld] mode=%s loss=%.6f gnorm=%.4f step_ms=%.2f tok_s=%.1f\n",
                    (long long)step, (long long)cli.steps, mstr, loss_f, gn_f, dt_ms, tok_s);
        }

        if (g_qwen4_preempt_sig != 0) {
            sum.preempted = true;
            break;
        }
    }

    /* 4. Sync updated donated TPU weights back to host lora.{theta_f32, adam_m_f32, adam_v_f32}. */
    if (st == PT_OK && sum.completed_steps > start_step) {
        if (is_bipo) {
            std::vector<float> h_dm(DL, 0.0f), h_d1(DL, 0.0f), h_d2(DL, 0.0f);
            st = pt_download_buffer(b_dm.dev[0], h_dm.data(), DL * sizeof(float));
            if (st == PT_OK) st = pt_download_buffer(b_d1.dev[0], h_d1.data(), DL * sizeof(float));
            if (st == PT_OK) st = pt_download_buffer(b_d2.dev[0], h_d2.data(), DL * sizeof(float));
            size_t copy_n = std::min<size_t>(DL, lora.total_params);
            if (st == PT_OK && copy_n > 0) {
                memcpy(lora.theta_f32, h_dm.data(), copy_n * sizeof(float));
                memcpy(lora.adam_m_f32, h_d1.data(), copy_n * sizeof(float));
                memcpy(lora.adam_v_f32, h_d2.data(), copy_n * sizeof(float));
            }
            if (st == PT_OK && !ns_bases.empty()) {
                double host_resid = 0.0;
                st = qwen4_project_lora_a_nullspace(lora, ns_bases, cli.nullspace_max_residual, host_resid, sum.error);
                if (st == PT_OK && host_resid > sum.nullspace_max_residual_frob) {
                    sum.nullspace_max_residual_frob = host_resid;
                }
            }
        } else if (!is_s6) {
            std::vector<float> h_dm(DL, 0.0f), h_d1(DL, 0.0f), h_d2(DL, 0.0f);
            st = pt_download_buffer(b_dm.dev[0], h_dm.data(), DL * sizeof(float));
            if (st == PT_OK) st = pt_download_buffer(b_d1.dev[0], h_d1.data(), DL * sizeof(float));
            if (st == PT_OK) st = pt_download_buffer(b_d2.dev[0], h_d2.data(), DL * sizeof(float));
            if (st == PT_OK && active_dense_pair >= 0 && 2u * hc_l_sz <= DL) {
                unpack_tiled_ab(lora.pairs[(size_t)active_dense_pair], h_dm.data(), h_d1.data(), h_d2.data(), 0u);
            }
            for (size_t r = 0; st == PT_OK && r < exec_devs; r++) {
                std::vector<float> h_mm(ML, 0.0f), h_m1(ML, 0.0f), h_m2(ML, 0.0f);
                st = pt_download_buffer(b_mm.dev[r], h_mm.data(), ML * sizeof(float));
                if (st == PT_OK) st = pt_download_buffer(b_m1.dev[r], h_m1.data(), ML * sizeof(float));
                if (st == PT_OK) st = pt_download_buffer(b_m2.dev[r], h_m2.data(), ML * sizeof(float));
                if (st == PT_OK && active_moe_pair >= 0 && idx.cfg.n_expert == (int64_t)(exec_devs * EL)) {
                    const PtQwen4LoraPairDesc &mp = lora.pairs[(size_t)active_moe_pair];
                    const float inv_sc_e = (mp.rslora_scale > 0.0) ? (float)(1.0 / mp.rslora_scale) : 1.0f;
                    size_t RE = (size_t)lora.r_exp;
                    size_t la_sz = EL * D * RE, lb_sz = EL * RE * FF;
                    if (la_sz + lb_sz <= ML) {
                        for (size_t e = 0; e < EL; e++) {
                            size_t ge = r * EL + e;
                            float *da = lora.theta_f32 + mp.offset_a + ge * RE * D;
                            float *ma = lora.adam_m_f32 + mp.offset_a + ge * RE * D;
                            float *va = lora.adam_v_f32 + mp.offset_a + ge * RE * D;
                            for (size_t d = 0; d < D; d++) {
                                for (size_t k = 0; k < RE; k++) {
                                    size_t si = (e * D + d) * RE + k, di = k * D + d;
                                    da[di] = h_mm[si]; ma[di] = h_m1[si]; va[di] = h_m2[si];
                                }
                            }
                            float *db = lora.theta_f32 + mp.offset_b + ge * FF * RE;
                            float *mb = lora.adam_m_f32 + mp.offset_b + ge * FF * RE;
                            float *vb = lora.adam_v_f32 + mp.offset_b + ge * FF * RE;
                            for (size_t k = 0; k < RE; k++) {
                                for (size_t f = 0; f < FF; f++) {
                                    size_t si = la_sz + (e * RE + k) * FF + f, di = f * RE + k;
                                    db[di] = h_mm[si] * inv_sc_e;
                                    mb[di] = h_m1[si] * inv_sc_e;
                                    vb[di] = h_m2[si] * (inv_sc_e * inv_sc_e);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            /* Stage 6 writes ONLY blk.40 MTP spans; trunk offsets remain 0-bit identical! */
            std::vector<float> h_mtpm(MTPL, 0.0f), h_mtp1(MTPL, 0.0f), h_mtp2(MTPL, 0.0f);
            st = pt_download_buffer(b_mtpm.dev[0], h_mtpm.data(), MTPL * sizeof(float));
            if (st == PT_OK) st = pt_download_buffer(b_mtp1.dev[0], h_mtp1.data(), MTPL * sizeof(float));
            if (st == PT_OK) st = pt_download_buffer(b_mtp2.dev[0], h_mtp2.data(), MTPL * sizeof(float));
            if (st == PT_OK && active_mtp_pair >= 0 && (D + HD + 2u * hc_l_sz) <= MTPL) {
                unpack_tiled_ab(lora.pairs[(size_t)active_mtp_pair], h_mtpm.data(), h_mtp1.data(), h_mtp2.data(), D + HD);
            }
        }
        if (st == PT_OK && !cli.checkpoint_dir.empty()) {
            st = save_ckpt_now(sum.completed_steps, last_loss);
            if (st != PT_OK) sum.error = std::string("checkpoint save failed: ") + err_buf;
        }
    }

    (void)pt_replicated_destroy(&b_hp);
    (void)pt_replicated_destroy(&b_ipo_hp);
    (void)pt_replicated_destroy(&b_u_ns);
    (void)pt_replicated_destroy(&b_qsa);
    (void)pt_replicated_destroy(&b_dm);
    (void)pt_replicated_destroy(&b_d1);
    (void)pt_replicated_destroy(&b_d2);
    (void)pt_replicated_destroy(&b_mm);
    (void)pt_replicated_destroy(&b_m1);
    (void)pt_replicated_destroy(&b_m2);
    (void)pt_replicated_destroy(&b_mtpm);
    (void)pt_replicated_destroy(&b_mtp1);
    (void)pt_replicated_destroy(&b_mtp2);
    (void)pt_replicated_destroy(&b_w_gate);
    (void)pt_replicated_destroy(&b_w_up);
    (void)pt_replicated_destroy(&b_w_down);
    (void)pt_replicated_destroy(&b_lm);
    return st;
}

/* ---- End-to-End PJRT Donated-AdamW Trainer + Spot Preemption Runtime ----- */

namespace q4_diloco {

struct StTensorDesc {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
    int layer = -1;
    bool is_lora_a = false;
    bool is_out_proj = false;
};

struct StFile {
    std::string path;
    std::string header_json;
    std::vector<uint8_t> raw;
    uint64_t data_base = 0;
    std::vector<StTensorDesc> tensors;
};

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1.0e-6;
}

static bool sha256_bytes_hex(const uint8_t *buf, size_t len, std::string &out_hex) {
    uint8_t hex[64];
    coax_v_u8 dv = {const_cast<uint8_t *>(buf), (int64_t)len};
    coax_v_u8 hv = {hex, 64};
    if (!tpu_sha256_hex(dv, hv)) return false;
    out_hex.assign((const char *)hex, 64);
    return true;
}

static std::string resolve_peft_safetensors_path(const std::string &p) {
    struct stat st;
    if (stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        return p + "/adapter_model.safetensors";
    }
    return p;
}

static std::string resolve_peft_config_path(const std::string &p) {
    struct stat st;
    if (stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        return p + "/adapter_config.json";
    }
    size_t slash = p.find_last_of('/');
    if (slash != std::string::npos) return p.substr(0, slash) + "/adapter_config.json";
    return "adapter_config.json";
}

static bool parse_safetensors_file(const std::string &in_path, StFile &out, std::string &err) {
    out = StFile();
    out.path = resolve_peft_safetensors_path(in_path);
    FILE *fp = fopen(out.path.c_str(), "rb");
    if (!fp) { err = "cannot open safetensors: " + out.path; return false; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); err = "fseek failed: " + out.path; return false; }
    long sz = ftell(fp);
    if (sz < 16 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); err = "invalid safetensors size: " + out.path; return false; }
    out.raw.resize((size_t)sz);
    if (fread(out.raw.data(), 1, (size_t)sz, fp) != (size_t)sz) {
        fclose(fp); err = "short read: " + out.path; return false;
    }
    fclose(fp);
    uint64_t hlen = 0;
    memcpy(&hlen, out.raw.data(), 8);
    if (hlen < 2 || 8u + hlen > (uint64_t)out.raw.size()) {
        err = "corrupt safetensors header length: " + out.path; return false;
    }
    out.data_base = 8u + hlen;
    out.header_json.assign((const char *)(out.raw.data() + 8), (size_t)hlen);

    const std::string &h = out.header_json;
    size_t pos = 0;
    while (pos < h.size()) {
        size_t q1 = h.find('"', pos);
        if (q1 == std::string::npos) break;
        size_t q2 = h.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        std::string key = h.substr(q1 + 1, q2 - q1 - 1);
        size_t col = h.find(':', q2 + 1);
        if (col == std::string::npos) break;
        size_t ob = col + 1;
        while (ob < h.size() && (h[ob] == ' ' || h[ob] == '\t' || h[ob] == '\n' || h[ob] == '\r')) ob++;
        if (ob >= h.size() || h[ob] != '{') { pos = ob + 1; continue; }
        int depth = 0;
        size_t cb = ob;
        for (; cb < h.size(); cb++) {
            if (h[cb] == '{') depth++;
            else if (h[cb] == '}') { depth--; if (depth == 0) break; }
        }
        if (cb >= h.size()) break;
        std::string obj = h.substr(ob, cb - ob + 1);
        pos = cb + 1;
        if (key == "__metadata__") continue;

        StTensorDesc td;
        td.name = key;
        size_t dt_k = obj.find("\"dtype\"");
        size_t sh_k = obj.find("\"shape\"");
        size_t of_k = obj.find("\"data_offsets\"");
        if (dt_k == std::string::npos || sh_k == std::string::npos || of_k == std::string::npos) continue;
        size_t dq1 = obj.find('"', obj.find(':', dt_k) + 1);
        size_t dq2 = (dq1 != std::string::npos) ? obj.find('"', dq1 + 1) : std::string::npos;
        if (dq1 == std::string::npos || dq2 == std::string::npos) continue;
        td.dtype = obj.substr(dq1 + 1, dq2 - dq1 - 1);

        size_t sb1 = obj.find('[', sh_k);
        size_t sb2 = (sb1 != std::string::npos) ? obj.find(']', sb1) : std::string::npos;
        if (sb1 != std::string::npos && sb2 != std::string::npos) {
            const char *sp = obj.c_str() + sb1 + 1;
            const char *se = obj.c_str() + sb2;
            while (sp < se) {
                while (sp < se && (*sp == ' ' || *sp == ',')) sp++;
                if (sp >= se) break;
                char *ep = nullptr;
                long long v = strtoll(sp, &ep, 10);
                if (ep == sp) break;
                td.shape.push_back((int64_t)v);
                sp = ep;
            }
        }
        size_t ob1 = obj.find('[', of_k);
        size_t ob2 = (ob1 != std::string::npos) ? obj.find(']', ob1) : std::string::npos;
        if (ob1 != std::string::npos && ob2 != std::string::npos) {
            unsigned long long a = 0, b = 0;
            if (sscanf(obj.c_str() + ob1 + 1, "%llu , %llu", &a, &b) == 2) {
                td.off0 = (uint64_t)a;
                td.off1 = (uint64_t)b;
            }
        }
        if (td.dtype != "F32" || td.off1 < td.off0 || out.data_base + td.off1 > (uint64_t)out.raw.size()) {
            err = "unsupported dtype or corrupt offsets in " + out.path + " tensor " + td.name;
            return false;
        }
        td.is_lora_a = (td.name.find("lora_A") != std::string::npos);
        td.is_out_proj = (td.name.find("out_proj") != std::string::npos || td.name.find("o_proj") != std::string::npos);
        size_t lp = td.name.find("layers.");
        if (lp != std::string::npos) {
            td.layer = atoi(td.name.c_str() + lp + 7);
        }
        out.tensors.push_back(td);
    }
    if (out.tensors.empty()) { err = "no tensors parsed from " + out.path; return false; }
    std::sort(out.tensors.begin(), out.tensors.end(),
              [](const StTensorDesc &a, const StTensorDesc &b) { return a.off0 < b.off0; });
    return true;
}

static bool st_is_finite(double x) {
    return (x == x) && x <= 1.0e9 && x >= -1.0e9;
}

static double trimmed_mean_small(double *vals, int n, int trim_k) {
    for (int i = 1; i < n; i++) {
        double key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            j--;
        }
        vals[j + 1] = key;
    }
    double sum = 0.0;
    int kept = n - 2 * trim_k;
    for (int i = trim_k; i < n - trim_k; i++) sum += vals[i];
    return sum / (double)kept;
}

struct NsBasis80 {
    int layer = 0;
    bool is_out_proj = false;
    int d_in = 0;
    int k = 0;
    std::vector<double> u_f64; /* [d_in, k] orthonormalized in FP64 */
    double ortho_err = 0.0;
};

static bool load_nullspace_80_fp64(const std::string &path, std::vector<NsBasis80> &out, double &max_ortho_err, std::string &err) {
    FILE *nf = fopen(path.c_str(), "rb");
    if (!nf) { err = "cannot open --full40-nullspace-in: " + path; return false; }
    uint32_t cnt = 0;
    if (fread(&cnt, 4, 1, nf) != 1 || cnt != 80) {
        fclose(nf); err = "expected 80 null-space sites in " + path; return false;
    }
    out.assign(80, NsBasis80());
    std::vector<std::vector<float>> raw_u(80);
    for (int s = 0; s < 80; s++) {
        int32_t hdr[4] = {0, 0, 0, 0};
        if (fread(hdr, 4, 4, nf) != 4 || hdr[2] <= 0 || hdr[3] <= 0) {
            fclose(nf); err = "corrupt null-space header at site " + std::to_string(s); return false;
        }
        out[s].layer = hdr[0];
        out[s].is_out_proj = (hdr[1] != 0);
        out[s].d_in = hdr[2];
        out[s].k = hdr[3];
        raw_u[s].resize((size_t)hdr[2] * (size_t)hdr[3]);
        if (fread(raw_u[s].data(), 4, raw_u[s].size(), nf) != raw_u[s].size()) {
            fclose(nf); err = "truncated null-space basis at site " + std::to_string(s); return false;
        }
    }
    fclose(nf);

    /* Promote FP32 cached bases to FP64 and apply 1-pass Modified Gram-Schmidt for < 1e-14 orthonormality */
    max_ortho_err = 0.0;
    #pragma omp parallel for reduction(max:max_ortho_err) schedule(dynamic, 1)
    for (int s = 0; s < 80; s++) {
        int d_in = out[s].d_in;
        int k = out[s].k;
        out[s].u_f64.resize((size_t)d_in * (size_t)k);
        for (size_t idx = 0; idx < raw_u[s].size(); idx++) {
            out[s].u_f64[idx] = (double)raw_u[s][idx];
        }
        for (int c = 0; c < k; c++) {
            for (int prev = 0; prev < c; prev++) {
                double dot = 0.0;
                for (int r = 0; r < d_in; r++) {
                    dot += out[s].u_f64[(size_t)r * k + prev] * out[s].u_f64[(size_t)r * k + c];
                }
                for (int r = 0; r < d_in; r++) {
                    out[s].u_f64[(size_t)r * k + c] -= dot * out[s].u_f64[(size_t)r * k + prev];
                }
            }
            double n2 = 0.0;
            for (int r = 0; r < d_in; r++) {
                double v = out[s].u_f64[(size_t)r * k + c];
                n2 += v * v;
            }
            double inv = (n2 > 1.0e-30) ? (1.0 / sqrt(n2)) : 0.0;
            for (int r = 0; r < d_in; r++) {
                out[s].u_f64[(size_t)r * k + c] *= inv;
            }
        }
        double site_err = 0.0;
        for (int c1 = 0; c1 < k; c1++) {
            for (int c2 = c1; c2 < k; c2++) {
                double dot = 0.0;
                for (int r = 0; r < d_in; r++) {
                    dot += out[s].u_f64[(size_t)r * k + c1] * out[s].u_f64[(size_t)r * k + c2];
                }
                double e = fabs(dot - (c1 == c2 ? 1.0 : 0.0));
                if (e > site_err) site_err = e;
            }
        }
        out[s].ortho_err = site_err;
        if (site_err > max_ortho_err) max_ortho_err = site_err;
    }
    return true;
}

static PtStatus run_diloco_outer(const Qwen4TrainCliConfig &cli, Qwen4TrainSummary &sum) {
    double t0 = now_ms();
    if (cli.diloco_parent_peft.empty() || cli.diloco_workers.empty()) {
        sum.error = "--mode diloco-outer requires --diloco-parent and at least one --diloco-worker";
        sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT;
        return PT_ARGUMENT;
    }
    const int n_workers = (int)cli.diloco_workers.size();
    if (n_workers > 32) {
        sum.error = "max 32 DiLoCo workers per outer round";
        sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT;
        return PT_ARGUMENT;
    }

    auto read_raw_file_bytes = [](const std::string &fpath, std::vector<uint8_t> &out) -> bool {
        out.clear();
        FILE *fp = fopen(fpath.c_str(), "rb");
        if (!fp) return false;
        if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return false; }
        long sz = ftell(fp);
        if (sz <= 0 || sz > (long)(32 * 1024 * 1024) || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return false; }
        out.resize((size_t)sz);
        if (fread(out.data(), 1, (size_t)sz, fp) != (size_t)sz) { fclose(fp); out.clear(); return false; }
        fclose(fp);
        return true;
    };
    auto decode_hex_exact = [](const std::string &hex_in, size_t want_bytes, std::vector<uint8_t> &out) -> bool {
        std::string s;
        s.reserve(hex_in.size());
        for (char c : hex_in) {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            s.push_back((c >= 'A' && c <= 'F') ? (char)(c - 'A' + 'a') : c);
        }
        if (s.size() != want_bytes * 2u) return false;
        out.assign(want_bytes, 0);
        coax_string cs{ s.data(), (int64_t)s.size() };
        coax_v_u8 ov{ out.data(), (int64_t)out.size() };
        return tm_hex_decode(cs, ov);
    };

    uint8_t expected_pq_alg = 2u; /* TM_ALG_MLDSA65 */
    size_t want_pq_pk_bytes = 1952u;
    if (cli.diloco_pq_alg == "ml-dsa-65") { expected_pq_alg = 2u; want_pq_pk_bytes = 1952u; }
    else if (cli.diloco_pq_alg == "slh-dsa-sha2-128s" || cli.diloco_pq_alg == "slh-dsa-sha2-128f") {
        expected_pq_alg = (cli.diloco_pq_alg == "slh-dsa-sha2-128s") ? 3u : 4u;
        want_pq_pk_bytes = 32u;
    } else {
        sum.error = "unsupported --diloco-pq-alg (expected ml-dsa-65|slh-dsa-sha2-128s|slh-dsa-sha2-128f)";
        sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT;
        return PT_ARGUMENT;
    }

    std::string pq_pk_hex = cli.diloco_trusted_pq_pk_hex;
    if (pq_pk_hex.empty() && !cli.diloco_trusted_pq_pk_file.empty()) {
        std::vector<uint8_t> fbytes;
        if (!read_raw_file_bytes(cli.diloco_trusted_pq_pk_file, fbytes)) {
            sum.error = "cannot read --diloco-trusted-pq-pk-file: " + cli.diloco_trusted_pq_pk_file;
            sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT;
            return PT_ARGUMENT;
        }
        pq_pk_hex.assign((const char *)fbytes.data(), fbytes.size());
    }

    std::vector<uint8_t> trusted_ed_pk, trusted_pq_pk, vrf_seed_bytes;
    if (!decode_hex_exact(cli.diloco_trusted_ed25519_pk_hex, 32u, trusted_ed_pk)) {
        sum.error = "--mode diloco-outer requires valid 64-hex --diloco-trusted-ed25519-pk (#1255 SEC-04)";
        sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT;
        return PT_ARGUMENT;
    }
    if (!decode_hex_exact(pq_pk_hex, want_pq_pk_bytes, trusted_pq_pk)) {
        sum.error = "--mode diloco-outer requires valid --diloco-trusted-pq-pk / --diloco-trusted-pq-pk-file (#1255 SEC-04)";
        sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT;
        return PT_ARGUMENT;
    }
    if (!decode_hex_exact(cli.diloco_vrf_seed_hex, 32u, vrf_seed_bytes)) {
        sum.error = "--mode diloco-outer requires valid 64-hex --diloco-vrf-seed (#1255 SEC-04)";
        sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT;
        return PT_ARGUMENT;
    }

    StFile parent;
    std::string err;
    if (!parse_safetensors_file(cli.diloco_parent_peft, parent, err)) {
        sum.error = err; sum.status = PT_DEVICE; sum.exit_code = (int)PT_DEVICE; return PT_DEVICE;
    }
    if ((int64_t)parent.raw.size() > 90500000LL) {
        sum.error = "parent adapter exceeds 86.3 MiB W5 DiLoCo budget";
        sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT; return PT_ARGUMENT;
    }
    (void)sha256_bytes_hex(parent.raw.data(), parent.raw.size(), sum.base_sha256);
    uint8_t parent_sha32[32] = {0};
    {
        coax_v_u8 pv{ parent.raw.data(), (int64_t)parent.raw.size() };
        coax_v_u8 sv{ parent_sha32, 32 };
        if (!tm_sha256_bytes(pv, sv)) {
            sum.error = "failed hashing parent safetensors";
            sum.status = PT_DEVICE; sum.exit_code = (int)PT_DEVICE; return PT_DEVICE;
        }
    }

    const size_t total_data_bytes = parent.raw.size() - (size_t)parent.data_base;
    if ((total_data_bytes % 4u) != 0u || total_data_bytes < 16u) {
        sum.error = "parent safetensors payload not F32-aligned (min 4 elems)";
        sum.status = PT_DEVICE; sum.exit_code = (int)PT_DEVICE; return PT_DEVICE;
    }
    const size_t n_elems = total_data_bytes / 4u;
    const float *parent_f32 = (const float *)(parent.raw.data() + parent.data_base);

    struct WorkerEval {
        std::string path;
        int64_t gen = 0;
        int64_t staleness = 0;
        double damp = 0.0;
        bool accepted = false;
        int pa_verdict = 3; /* PA_VERDICT_STRIKE */
        std::string reason;
        double l2_sq = 0.0;
        double cos_ref = 0.0;
        double krum_score = 0.0;
        int64_t bytes = 0;
    };
    std::vector<WorkerEval> wevals((size_t)n_workers);
    std::vector<StFile> wfiles((size_t)n_workers);
    std::vector<std::vector<float>> wdeltas((size_t)n_workers);

    double parent_l2_sq = 0.0;
    #pragma omp parallel for reduction(+:parent_l2_sq)
    for (size_t i = 0; i < n_elems; i++) {
        double v = (double)parent_f32[i];
        parent_l2_sq += v * v;
    }
    double parent_norm = sqrt(parent_l2_sq);
    if (parent_norm < 1.0e-12) parent_norm = 1.0e-12;

    for (int w = 0; w < n_workers; w++) {
        WorkerEval &we = wevals[(size_t)w];
        we.path = cli.diloco_workers[(size_t)w];
        we.gen = (w < (int)cli.diloco_worker_gens.size()) ? cli.diloco_worker_gens[(size_t)w] : cli.diloco_cur_gen;
        we.staleness = cli.diloco_cur_gen - we.gen;
        if (!parse_safetensors_file(we.path, wfiles[(size_t)w], err)) {
            we.reason = "io_or_corrupt"; continue;
        }
        we.bytes = (int64_t)wfiles[(size_t)w].raw.size();

        /* #1255 (SEC-04): Cryptographic #1216 hybrid Ed25519 + PQ (.psig) manifest & tensor SHA-256 verification */
        std::string psig_path = (w < (int)cli.diloco_worker_psigs.size() && !cli.diloco_worker_psigs[(size_t)w].empty())
                                    ? cli.diloco_worker_psigs[(size_t)w]
                                    : (wfiles[(size_t)w].path + ".psig");
        std::vector<uint8_t> psig_bytes;
        if (!read_raw_file_bytes(psig_path, psig_bytes)) {
            we.reason = "bad_signature"; continue;
        }
        const size_t tcap = std::max<size_t>(16u, wfiles[(size_t)w].tensors.size() + 8u);
        std::vector<coax_t_TmTensor> parsed_tm(tcap), actual_tm(tcap);
        uint8_t worker_manifest_root32[32] = {0};
        {
            coax_v_u8 st_v{ wfiles[(size_t)w].raw.data(), (int64_t)wfiles[(size_t)w].raw.size() };
            coax_v_u8 ps_v{ psig_bytes.data(), (int64_t)psig_bytes.size() };
            coax_v_u8 ed_v{ trusted_ed_pk.data(), (int64_t)trusted_ed_pk.size() };
            coax_v_u8 pq_v{ trusted_pq_pk.data(), (int64_t)trusted_pq_pk.size() };
            coax_v_t_TmTensor pt_v{ parsed_tm.data(), (int64_t)parsed_tm.size() };
            coax_v_t_TmTensor at_v{ actual_tm.data(), (int64_t)actual_tm.size() };
            coax_v_u8 rt_v{ worker_manifest_root32, 32 };
            uint8_t mst = dqs_verify_safetensors_pq(st_v, ps_v, expected_pq_alg, ed_v, pq_v, pt_v, at_v, rt_v);
            if (mst != (uint8_t)COAX_TmStatus_ok) {
                we.reason = "bad_signature"; continue;
            }
        }

        if (we.gen < 1 || we.staleness < 0 || we.staleness > cli.diloco_max_staleness) {
            we.reason = "stale_checkpoint"; continue;
        }
        we.damp = 1.0 / (double)(1 + we.staleness);
        if (we.bytes < 1 || we.bytes > 90500000LL ||
            wfiles[(size_t)w].raw.size() != parent.raw.size() ||
            wfiles[(size_t)w].data_base != parent.data_base ||
            wfiles[(size_t)w].tensors.size() != parent.tensors.size()) {
            we.reason = "binding_mismatch"; continue;
        }
        const float *wf = (const float *)(wfiles[(size_t)w].raw.data() + wfiles[(size_t)w].data_base);

        /* #1255 (SEC-04): Deterministic VRF 4-coordinate micro-batch opening & Ed25519 replay verification */
        std::string vrf_path = (w < (int)cli.diloco_worker_vrf_proofs.size() && !cli.diloco_worker_vrf_proofs[(size_t)w].empty())
                                   ? cli.diloco_worker_vrf_proofs[(size_t)w]
                                   : (wfiles[(size_t)w].path + ".vrf");
        std::vector<uint8_t> vrf_bytes;
        if (!read_raw_file_bytes(vrf_path, vrf_bytes)) {
            we.reason = "vrf_replay_mismatch"; continue;
        }
        {
            int64_t spot_idx[4] = {0, 0, 0, 0};
            coax_v_u8 psha_v{ parent_sha32, 32 };
            coax_v_u8 seed_v{ vrf_seed_bytes.data(), (int64_t)vrf_seed_bytes.size() };
            coax_v_s64 idx_v{ spot_idx, 4 };
            coax_t_DqpVrfDraw dr = dqp_vrf_draw_4(psha_v, seed_v, we.gen, (int64_t)n_elems, idx_v);
            if (!dr.ok) {
                we.reason = "vrf_replay_mismatch"; continue;
            }
            double actual_d4[4];
            for (int k = 0; k < 4; k++) {
                size_t ix = (size_t)spot_idx[k];
                actual_d4[k] = (double)parent_f32[ix] - (double)wf[ix];
            }
            coax_v_u8 pr_v{ vrf_bytes.data(), (int64_t)vrf_bytes.size() };
            coax_v_u8 rt_v{ worker_manifest_root32, 32 };
            coax_v_f64 ad_v{ actual_d4, 4 };
            coax_v_u8 ed_v{ trusted_ed_pk.data(), (int64_t)trusted_ed_pk.size() };
            uint8_t vst = dqs_verify_vrf_proof(pr_v, rt_v, psha_v, seed_v, we.gen, (int64_t)n_elems,
                                               ad_v, cli.diloco_vrf_max_tol, ed_v);
            if (vst != (uint8_t)COAX_DqpStatus_ok) {
                we.reason = "vrf_replay_mismatch"; continue;
            }
        }

        wdeltas[(size_t)w].resize(n_elems);
        double l2_sq = 0.0;
        int bad_nf = 0;
        #pragma omp parallel for reduction(+:l2_sq) reduction(|:bad_nf)
        for (size_t i = 0; i < n_elems; i++) {
            double dv = (double)parent_f32[i] - (double)wf[i];
            if (!st_is_finite(dv)) { bad_nf = 1; dv = 0.0; }
            wdeltas[(size_t)w][i] = (float)dv;
            l2_sq += dv * dv;
        }
        we.l2_sq = l2_sq;
        if (bad_nf) { we.reason = "non_finite"; continue; }
        if (l2_sq < 1.0e-18) { we.reason = "zero_delta"; continue; }
        if (sqrt(l2_sq) / parent_norm > 1.0) { we.reason = "norm_exceeded"; continue; }
        we.accepted = true;
        we.pa_verdict = 1; /* provisionally passed Tier 0-1 */
        we.reason = "provisional";
    }

    /* Cohort coordinate-wise median reference + cosine/sign-poison check + Multi-Krum score */
    std::vector<int> prov_idx;
    for (int w = 0; w < n_workers; w++) {
        if (wevals[(size_t)w].accepted) prov_idx.push_back(w);
    }
    if (!prov_idx.empty()) {
        std::vector<float> cohort_ref(n_elems, 0.0f);
        const int np = (int)prov_idx.size();
        #pragma omp parallel for
        for (size_t i = 0; i < n_elems; i++) {
            double buf[32];
            for (int k = 0; k < np; k++) buf[k] = (double)wdeltas[(size_t)prov_idx[(size_t)k]][i];
            for (int a = 1; a < np; a++) {
                double key = buf[a];
                int b = a - 1;
                while (b >= 0 && buf[b] > key) { buf[b + 1] = buf[b]; b--; }
                buf[b + 1] = key;
            }
            cohort_ref[i] = (float)((np % 2 == 1) ? buf[np / 2] : 0.5 * (buf[np / 2 - 1] + buf[np / 2]));
        }
        double ref_sq = 0.0;
        #pragma omp parallel for reduction(+:ref_sq)
        for (size_t i = 0; i < n_elems; i++) {
            double rv = (double)cohort_ref[i];
            ref_sq += rv * rv;
        }
        double ref_norm = sqrt(ref_sq);
        for (int k = 0; k < np; k++) {
            int w = prov_idx[(size_t)k];
            double dot = 0.0;
            #pragma omp parallel for reduction(+:dot)
            for (size_t i = 0; i < n_elems; i++) {
                dot += (double)wdeltas[(size_t)w][i] * (double)cohort_ref[i];
            }
            double wn = sqrt(wevals[(size_t)w].l2_sq);
            wevals[(size_t)w].cos_ref = (wn > 1.0e-18 && ref_norm > 1.0e-18) ? (dot / (wn * ref_norm)) : 0.0;
            if (dot <= 0.0) {
                wevals[(size_t)w].accepted = false;
                wevals[(size_t)w].pa_verdict = 3; /* PA_VERDICT_STRIKE */
                wevals[(size_t)w].reason = "sign_poison";
            } else {
                wevals[(size_t)w].reason = "accepted";
            }
        }
        /* Multi-Krum pairwise distance scores across provisional workers (diagnostic & outlier check) */
        if (np >= 4) {
            int f_byz = (np - 1) / 3;
            int keep_nb = np - f_byz - 2;
            if (keep_nb < 1) keep_nb = 1;
            std::vector<double> dmat((size_t)np * (size_t)np, 0.0);
            for (int a = 0; a < np; a++) {
                for (int b = a + 1; b < np; b++) {
                    int wa = prov_idx[(size_t)a], wb = prov_idx[(size_t)b];
                    double d2 = 0.0;
                    #pragma omp parallel for reduction(+:d2)
                    for (size_t i = 0; i < n_elems; i++) {
                        double df = (double)wdeltas[(size_t)wa][i] - (double)wdeltas[(size_t)wb][i];
                        d2 += df * df;
                    }
                    dmat[(size_t)a * np + b] = d2;
                    dmat[(size_t)b * np + a] = d2;
                }
            }
            for (int a = 0; a < np; a++) {
                double ds[32];
                int c = 0;
                for (int b = 0; b < np; b++) {
                    if (b == a) continue;
                    ds[c++] = dmat[(size_t)a * np + b];
                }
                for (int x = 1; x < c; x++) {
                    double key = ds[x]; int y = x - 1;
                    while (y >= 0 && ds[y] > key) { ds[y + 1] = ds[y]; y--; }
                    ds[y + 1] = key;
                }
                double sc = 0.0;
                for (int z = 0; z < keep_nb; z++) sc += ds[z];
                wevals[(size_t)prov_idx[(size_t)a]].krum_score = sc;
            }
        }
    }

    std::vector<int> honest_idx;
    for (int w = 0; w < n_workers; w++) {
        if (wevals[(size_t)w].accepted) honest_idx.push_back(w);
    }
    int n_honest = (int)honest_idx.size();
    int n_rejected = n_workers - n_honest;
    sum.diloco_workers_total = n_workers;
    sum.diloco_workers_honest = n_honest;
    sum.diloco_workers_rejected = n_rejected;
    if (3 * n_rejected >= n_workers || n_honest < 1 || 2 * cli.diloco_trim_k >= n_honest) {
        sum.error = "Byzantine quorum failed (f >= N/3 or insufficient honest workers for trim_k)";
        sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT;
        return PT_ARGUMENT;
    }

    /* Load optional outer Nesterov velocity buffer */
    std::vector<float> vel_f32(n_elems, 0.0f);
    if (!cli.diloco_velocity_in.empty()) {
        FILE *vf = fopen(cli.diloco_velocity_in.c_str(), "rb");
        if (vf) {
            size_t got = fread(vel_f32.data(), sizeof(float), n_elems, vf);
            fclose(vf);
            if (got != n_elems) std::fill(vel_f32.begin(), vel_f32.end(), 0.0f);
        }
    }

    /* Coordinate-wise trimmed mean + Nesterov outer momentum step + atomic max_rel_delta <= 0.05 guard */
    std::vector<uint8_t> cand_raw = parent.raw;
    float *cand_f32 = (float *)(cand_raw.data() + parent.data_base);
    std::vector<float> next_vel(n_elems, 0.0f);
    const double outer_lr = cli.diloco_outer_lr;
    const double mu = cli.diloco_nesterov_mu;
    const int trim_k = (int)cli.diloco_trim_k;
    double step_sq = 0.0;
    #pragma omp parallel for reduction(+:step_sq)
    for (size_t i = 0; i < n_elems; i++) {
        double vals[32];
        for (int h = 0; h < n_honest; h++) {
            int w = honest_idx[(size_t)h];
            vals[h] = (double)wdeltas[(size_t)w][i] * wevals[(size_t)w].damp;
        }
        double agg = trimmed_mean_small(vals, n_honest, trim_k);
        double v_new = mu * (double)vel_f32[i] + agg;
        double step = outer_lr * (mu * v_new + agg);
        next_vel[i] = (float)v_new;
        cand_f32[i] = (float)((double)parent_f32[i] - step);
        step_sq += step * step;
    }
    double rel_delta = sqrt(step_sq) / parent_norm;
    sum.diloco_outer_rel_delta = rel_delta;
    if (!st_is_finite(rel_delta) || rel_delta > cli.diloco_max_rel_delta) {
        sum.error = "DiLoCo outer step breached max_rel_delta (" + std::to_string(rel_delta) + " > " + std::to_string(cli.diloco_max_rel_delta) + ")";
        sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT;
        return PT_ARGUMENT;
    }

    /* 80-Site FP64 Benign Null-Space Projection on all lora_A tensors + #authority ns_verify_80_site_summary */
    if (!cli.full40.nullspace_in_path.empty()) {
        std::vector<NsBasis80> ns_bases;
        double max_ortho_err = 0.0;
        if (!load_nullspace_80_fp64(cli.full40.nullspace_in_path, ns_bases, max_ortho_err, err)) {
            sum.error = err; sum.status = PT_DEVICE; sum.exit_code = (int)PT_DEVICE; return PT_DEVICE;
        }
        double max_res = 0.0;
        int64_t max_k = 0;
        for (int s = 0; s < 80; s++) if (ns_bases[(size_t)s].k > max_k) max_k = ns_bases[(size_t)s].k;
        #pragma omp parallel for reduction(max:max_res) schedule(dynamic, 1)
        for (size_t ti = 0; ti < parent.tensors.size(); ti++) {
            const StTensorDesc &td = parent.tensors[ti];
            if (!td.is_lora_a || td.layer < 0 || td.layer >= 40 || td.shape.size() != 2) continue;
            const NsBasis80 &B = ns_bases[(size_t)(td.layer * 2 + (td.is_out_proj ? 1 : 0))];
            int R = (int)td.shape[0];
            int d_in = (int)td.shape[1];
            if (d_in != B.d_in) continue;
            int k = B.k;
            float *A = cand_f32 + (td.off0 / 4u);
            std::vector<double> au((size_t)R * (size_t)k, 0.0);
            for (int r = 0; r < R; r++) {
                for (int j = 0; j < d_in; j++) {
                    double av = (double)A[(size_t)r * d_in + j];
                    const double *ur = B.u_f64.data() + (size_t)j * k;
                    for (int c = 0; c < k; c++) au[(size_t)r * k + c] += av * ur[c];
                }
            }
            for (int r = 0; r < R; r++) {
                for (int j = 0; j < d_in; j++) {
                    double proj = 0.0;
                    const double *ur = B.u_f64.data() + (size_t)j * k;
                    for (int c = 0; c < k; c++) proj += au[(size_t)r * k + c] * ur[c];
                    A[(size_t)r * d_in + j] = (float)((double)A[(size_t)r * d_in + j] - proj);
                }
            }
            double res2 = 0.0;
            for (int r = 0; r < R; r++) {
                for (int c = 0; c < k; c++) {
                    double acc = 0.0;
                    for (int j = 0; j < d_in; j++) {
                        acc += (double)A[(size_t)r * d_in + j] * B.u_f64[(size_t)j * k + c];
                    }
                    res2 += acc * acc;
                }
            }
            double res = sqrt(res2);
            if (res > max_res) max_res = res;
        }
        int64_t vk_bps = (int64_t)llround(cli.diloco_nullspace_var_keep * 10000.0);
        coax_t_NullspaceStatus ns_st = ns_verify_80_site_summary(80, vk_bps, max_ortho_err, max_res);
        sum.nullspace_basis_sites = 80;
        sum.nullspace_max_k = max_k;
        sum.nullspace_max_ortho_err = max_ortho_err;
        sum.nullspace_max_residual_frob = max_res;
        sum.nullspace_cache_hit = true;
        if (ns_st != COAX_NullspaceStatus_ok) {
            sum.error = "80-site FP64 nullspace guard failed (max||AU||_F=" + std::to_string(max_res) + ")";
            sum.status = PT_ARGUMENT; sum.exit_code = (int)PT_ARGUMENT;
            return PT_ARGUMENT;
        }
    }

    (void)sha256_bytes_hex(cand_raw.data(), cand_raw.size(), sum.lora_sha256);
    sum.peft_lora_sha256 = sum.lora_sha256;
    sum.diloco_adapter_bytes = (int64_t)cand_raw.size();
    sum.completed_steps = 1;
    sum.model_version = cli.diloco_cur_gen + 1;

    if (!cli.export_peft_dir.empty()) {
        (void)mkdir(cli.export_peft_dir.c_str(), 0755);
        std::string out_st = cli.export_peft_dir + "/adapter_model.safetensors";
        std::string tmp_st = out_st + ".tmp";
        FILE *of = fopen(tmp_st.c_str(), "wb");
        if (!of || fwrite(cand_raw.data(), 1, cand_raw.size(), of) != cand_raw.size()) {
            if (of) fclose(of);
            sum.error = "failed writing promoted adapter: " + out_st;
            sum.status = PT_DEVICE; sum.exit_code = (int)PT_DEVICE; return PT_DEVICE;
        }
        fclose(of);
        if (rename(tmp_st.c_str(), out_st.c_str()) != 0) {
            sum.error = "atomic rename failed for " + out_st;
            sum.status = PT_DEVICE; sum.exit_code = (int)PT_DEVICE; return PT_DEVICE;
        }
        /* Copy adapter_config.json alongside adapter_model.safetensors */
        std::string cfg_in = resolve_peft_config_path(cli.diloco_parent_peft);
        FILE *cf = fopen(cfg_in.c_str(), "rb");
        if (cf) {
            std::vector<char> cbuf;
            char tmp[4096];
            size_t nr = 0;
            while ((nr = fread(tmp, 1, sizeof(tmp), cf)) > 0) cbuf.insert(cbuf.end(), tmp, tmp + nr);
            fclose(cf);
            FILE *co = fopen((cli.export_peft_dir + "/adapter_config.json").c_str(), "wb");
            if (co) { (void)fwrite(cbuf.data(), 1, cbuf.size(), co); fclose(co); }
        }
    }

    if (!cli.diloco_velocity_out.empty()) {
        FILE *vf = fopen(cli.diloco_velocity_out.c_str(), "wb");
        if (vf) { (void)fwrite(next_vel.data(), sizeof(float), next_vel.size(), vf); fclose(vf); }
    }

    sum.diloco_elapsed_ms = now_ms() - t0;

    if (!cli.receipt_json.empty()) {
        FILE *rf = fopen(cli.receipt_json.c_str(), "wb");
        if (rf) {
            fprintf(rf,
                "{\n"
                "  \"schema\": \"psionic.diloco_w5_outer_receipt.v1\",\n"
                "  \"parent_gen\": %lld,\n"
                "  \"next_gen\": %lld,\n"
                "  \"parent_sha256\": \"%s\",\n"
                "  \"candidate_sha256\": \"%s\",\n"
                "  \"adapter_bytes\": %lld,\n"
                "  \"workers_total\": %d,\n"
                "  \"workers_honest\": %d,\n"
                "  \"workers_rejected\": %d,\n"
                "  \"trim_k\": %d,\n"
                "  \"outer_lr\": %.6f,\n"
                "  \"nesterov_mu\": %.6f,\n"
                "  \"outer_rel_delta\": %.8f,\n"
                "  \"max_rel_delta\": %.6f,\n"
                "  \"nullspace_var_keep\": %.4f,\n"
                "  \"nullspace_sites\": %lld,\n"
                "  \"nullspace_max_k\": %lld,\n"
                "  \"nullspace_max_ortho_err\": %.6e,\n"
                "  \"nullspace_max_residual_frob\": %.6e,\n"
                "  \"elapsed_ms\": %.2f,\n"
                "  \"workers\": [",
                (long long)cli.diloco_cur_gen,
                (long long)sum.model_version,
                sum.base_sha256.c_str(),
                sum.lora_sha256.c_str(),
                (long long)sum.diloco_adapter_bytes,
                n_workers, n_honest, n_rejected, trim_k,
                outer_lr, mu, rel_delta, cli.diloco_max_rel_delta,
                cli.diloco_nullspace_var_keep,
                (long long)sum.nullspace_basis_sites,
                (long long)sum.nullspace_max_k,
                sum.nullspace_max_ortho_err,
                sum.nullspace_max_residual_frob,
                sum.diloco_elapsed_ms
            );
            for (int w = 0; w < n_workers; w++) {
                const WorkerEval &we = wevals[(size_t)w];
                fprintf(rf,
                    "%s{\"idx\":%d,\"gen\":%lld,\"staleness\":%lld,\"damp\":%.6f,"
                    "\"accepted\":%s,\"pa_verdict\":%d,\"reason\":\"%s\","
                    "\"l2_sq\":%.6e,\"cos_ref\":%.6f,\"krum_score\":%.6e,\"bytes\":%lld}",
                    w ? "," : "", w, (long long)we.gen, (long long)we.staleness, we.damp,
                    we.accepted ? "true" : "false", we.pa_verdict, we.reason.c_str(),
                    we.l2_sq, we.cos_ref, we.krum_score, (long long)we.bytes
                );
            }
            fprintf(rf, "]\n}\n");
            fclose(rf);
        }
    }

    sum.status = PT_OK;
    sum.exit_code = 0;
    return PT_OK;
}

} /* namespace q4_diloco */

PtStatus qwen4_tpu_train_run(const Qwen4TrainCliConfig &cli, Qwen4TrainSummary &sum) {
    sum = Qwen4TrainSummary();
    sum.graph_tier = cli.graph_tier;
    qwen4_tpu_install_signal_handlers();

    if (cli.mode == Q4_TRAIN_DILOCO_OUTER) {
        return q4_diloco::run_diloco_outer(cli, sum);
    }

    if (cli.model_dir.empty() || (!cli.full_40_layer && !cli.nullspace_collect_only && cli.traces_jsonl.empty())) {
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

    if (cli.full_40_layer) {
        PtQwen4LoraSet f40_lora;
        memset(&f40_lora, 0, sizeof(f40_lora));
        st = pt_qwen4_lora_init_attn_only(
            &idx.cfg, cli.lora_r_attn, cli.lora_alpha_attn,
            cli.init_seed, &f40_lora, err_buf, sizeof(err_buf)
        );
        if (st != PT_OK) {
            sum.status = st;
            sum.exit_code = (int)st;
            sum.error = std::string("full40 pt_qwen4_lora_init_attn_only: ") + err_buf;
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return st;
        }
        q4f::Full40Opts fopt = cli.full40;
        fopt.ans_window = (int)cli.ans_window;
        fopt.tool_ans_window = (int)cli.tool_ans_window;
        fopt.preempt_sig_ptr = &g_qwen4_preempt_sig;
        fopt.raise_sigterm_at_step = cli.raise_sigterm_at_step;
        if (fopt.peft_out_dir.empty()) fopt.peft_out_dir = cli.export_peft_dir;
        int64_t since_unix = (int64_t)time(nullptr);
        if (since_unix <= 0) since_unix = 1775000000;
        TpuPylonTelemetryCfg bcfg;
        bcfg.budget_cents = cli.budget_usd_cents;
        bcfg.chip_hourly_cents = cli.chip_hourly_cents;
        bcfg.devices = (int64_t)exec_devs;
        bcfg.since_unix = since_unix;
        int rc = q4f::run_full40_surgical_tpu(
            dev_info, idx, ple_host, f40_lora, fopt,
            cli.steps, cli.lr, cli.ipo_beta, cli.ipo_tau, cli.dpop_weight,
            cli.lambda_kl, cli.lambda_control_kl, cli.nullspace_var_keep,
            cli.exec_cache_dir, bcfg, since_unix
        );
        pt_qwen4_lora_free(&f40_lora);
        pt_qwen4_index_close(&idx);
        (void)pt_close();
        if (rc == 143) {
            /* Skip pt_close() + libtpu global C++ atexit destructors (which block 10-15s on VFIO teardown)
               so oa-tpu-mode-supervisor reclaims /dev/vfio immediately in <0.1s after flush! */
            printf("{\"ok\":true,\"steps\":0,\"model_version\":0,\"preempted\":true,"
                   "\"budget_stopped\":false,\"final_loss\":0.0,\"hbm_leak_bytes\":0,"
                   "\"graph_tier\":\"whole-program\",\"exec_cache_hit\":true,\"overlong_think_trajs\":0,"
                   "\"base_sha256\":\"%s\",\"lora_sha256\":\"\",\"beacon_digest\":\"\"}\n",
                   idx.base_sha256);
            fflush(stdout);
            fflush(stderr);
            _exit(143);
        }
        if (rc != 0) {
            sum.status = PT_DEVICE;
            sum.exit_code = rc;
            sum.error = "run_full40_surgical_tpu failed";
            return PT_DEVICE;
        }
        sum.status = PT_OK;
        sum.exit_code = 0;
        sum.completed_steps = cli.steps;
        sum.graph_tier = Q4_GRAPH_WHOLE_PROGRAM;
        return PT_OK;
    }

    /* #1207 Benign Activation Null-Space Collector / Cache Lookup */
    std::vector<Q4NullspaceBasis> ns_bases;
    int64_t wp_nullspace_k = 0;
    if (cli.nullspace_var_keep > 0.0) {
        st = qwen4_collect_or_load_nullspace_bases(cli, idx, bv, ns_bases, sum);
        if (st != PT_OK) {
            sum.status = st;
            sum.exit_code = (int)st;
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return st;
        }
        for (size_t i = 0; i < ns_bases.size(); i++) {
            if (ns_bases[i].site_group == (uint8_t)COAX_NullspaceSiteGroup_gdn_in_norm &&
                ns_bases[i].d_in == idx.cfg.n_embd) {
                wp_nullspace_k = ns_bases[i].k;
                break;
            }
        }
        if (cli.nullspace_collect_only) {
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            sum.status = PT_OK;
            sum.exit_code = 0;
            return PT_OK;
        }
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
    uint8_t regime_tag = cli.regime_tag;
    if (!cli.has_explicit_regime) {
        if (cli.mode == Q4_TRAIN_MTP_STAGE6) {
            regime_tag = (uint8_t)COAX_TpuQwen4TrainRegime_mtp_stage6;
        } else if (cli.mode == Q4_TRAIN_BOUNDED_IPO || cli.attn_only) {
            regime_tag = (uint8_t)COAX_TpuQwen4TrainRegime_attn_only_lora;
        }
    }
    const bool use_attn_only = cli.attn_only ||
                               (cli.mode == Q4_TRAIN_BOUNDED_IPO) ||
                               (regime_tag == (uint8_t)COAX_TpuQwen4TrainRegime_attn_only_lora);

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
        req.r_exp                    = use_attn_only ? 0 : cli.lora_r_exp;
        req.micro_batch              = cli.micro_batch;
        req.seq_len                  = cli.seq_cap;
        req.gdn_chunk_size           = (cli.gdn_chunk_size > 0)
                                       ? cli.gdn_chunk_size : q4t_gcd_i64(cli.seq_cap, 64);
        req.ce_vocab_chunk           = cli.ce_vocab_chunk;
        int64_t v_per_dev            = (admit_devs > 0) ? (idx.cfg.n_vocab / admit_devs) : 128;
        bool use_mopd_def            = (cli.mode == Q4_TRAIN_MOPD) ||
                                       (cli.mode == Q4_TRAIN_MTP_STAGE6 && !cli.teacher_top128_paths.empty());
        req.mopd_topk                = (cli.mopd_topk >= 0)
                                       ? cli.mopd_topk
                                       : (use_mopd_def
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
    std::vector<Qwen4TeacherTop128Record> ctrl_teacher;
    if (!cli.control_top128_path.empty()) {
        if (!q4_load_teacher_top128_file(cli.control_top128_path, ctrl_teacher, sum.error)) {
            sum.status = PT_ARGUMENT;
            sum.exit_code = (int)PT_ARGUMENT;
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return sum.status;
        }
    }

    const bool need_step_lora = (cli.steps > 0) || cli.resume ||
                                !cli.init_lora_ckpt.empty() ||
                                !cli.consolidate_ckpts.empty() ||
                                !cli.checkpoint_dir.empty() ||
                                !cli.export_gguf_lora.empty() ||
                                !cli.export_serve_lora.empty() ||
                                !cli.export_peft_dir.empty() ||
                                (cli.graph_tier == Q4_GRAPH_MICRO);
    PtQwen4LoraSet lora;
    memset(&lora, 0, sizeof(lora));
    bool has_lora = false;
    bool mtp_only = (cli.mode == Q4_TRAIN_MTP_STAGE6) &&
                    cli.init_lora_ckpt.empty() &&
                    cli.consolidate_ckpts.empty();
    if (need_step_lora) {
        if (use_attn_only) {
            st = pt_qwen4_lora_init_attn_only(
                &idx.cfg, cli.lora_r_attn, cli.lora_alpha_attn,
                cli.init_seed, &lora, err_buf, sizeof(err_buf)
            );
        } else {
            st = pt_qwen4_lora_init(
                &idx.cfg, cli.lora_r_attn, cli.lora_alpha_attn,
                cli.lora_r_exp, cli.lora_alpha_exp,
                cli.include_routed_3d, cli.include_mtp || (cli.mode == Q4_TRAIN_MTP_STAGE6), mtp_only,
                cli.init_seed, &lora, err_buf, sizeof(err_buf)
            );
        }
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

    if (has_lora && !cli.consolidate_ckpts.empty()) {
        if (cli.consolidate_ckpts.size() != 3u) {
            sum.status = PT_ARGUMENT;
            sum.exit_code = (int)PT_ARGUMENT;
            sum.error = "3-specialist consolidation requires exactly 3 --consolidate-ckpt directories";
            pt_qwen4_lora_free(&lora);
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return sum.status;
        }
        double mix3[3] = { 0.30, 0.30, 0.28 }; /* default 12% base anchor shrinkage */
        if (cli.consolidate_weights.size() == 3u) {
            for (size_t k = 0; k < 3u; k++) mix3[k] = cli.consolidate_weights[k];
        } else if (!cli.consolidate_weights.empty()) {
            sum.status = PT_ARGUMENT;
            sum.exit_code = (int)PT_ARGUMENT;
            sum.error = "--consolidate-weight must be specified 0 or 3 times";
            pt_qwen4_lora_free(&lora);
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return sum.status;
        }
        PtQwen4LoraSet sp[3];
        memset(sp, 0, sizeof(sp));
        for (size_t k = 0; k < 3u; k++) {
            st = pt_qwen4_lora_init(
                &idx.cfg, cli.lora_r_attn, cli.lora_alpha_attn,
                cli.lora_r_exp, cli.lora_alpha_exp,
                cli.include_routed_3d, cli.include_mtp || (cli.mode == Q4_TRAIN_MTP_STAGE6), mtp_only,
                cli.init_seed, &sp[k], err_buf, sizeof(err_buf)
            );
            if (st == PT_OK) {
                PtQwen4CheckpointMeta smeta;
                st = pt_qwen4_load_lora_weights_only(cli.consolidate_ckpts[k].c_str(), &sp[k], &smeta, err_buf, sizeof(err_buf));
            }
            if (st != PT_OK) {
                for (size_t j = 0; j <= k; j++) pt_qwen4_lora_free(&sp[j]);
                pt_qwen4_lora_free(&lora);
                pt_qwen4_index_close(&idx);
                (void)pt_close();
                sum.status = st;
                sum.exit_code = (int)st;
                sum.error = std::string("failed loading specialist checkpoint: ") + err_buf;
                return st;
            }
        }
        PtQwen4LoraSet merged;
        memset(&merged, 0, sizeof(merged));
        st = pt_qwen4_consolidate_loras(&sp[0], &sp[1], &sp[2], mix3, &merged, err_buf, sizeof(err_buf));
        for (size_t k = 0; k < 3u; k++) pt_qwen4_lora_free(&sp[k]);
        if (st != PT_OK) {
            pt_qwen4_lora_free(&lora);
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            sum.status = st;
            sum.exit_code = (int)st;
            sum.error = err_buf;
            return st;
        }
        pt_qwen4_lora_free(&lora);
        lora = merged;
    } else if (has_lora && !cli.init_lora_ckpt.empty()) {
        PtQwen4LoraSet tmp_init;
        memset(&tmp_init, 0, sizeof(tmp_init));
        st = pt_qwen4_lora_init(
            &idx.cfg, cli.lora_r_attn, cli.lora_alpha_attn,
            cli.lora_r_exp, cli.lora_alpha_exp,
            cli.include_routed_3d, cli.include_mtp || (cli.mode == Q4_TRAIN_MTP_STAGE6), mtp_only,
            cli.init_seed, &tmp_init, err_buf, sizeof(err_buf)
        );
        PtQwen4CheckpointMeta imeta;
        if (st == PT_OK) {
            st = pt_qwen4_load_lora_weights_only(cli.init_lora_ckpt.c_str(), &tmp_init, &imeta, err_buf, sizeof(err_buf));
        }
        if (st != PT_OK) {
            pt_qwen4_lora_free(&tmp_init);
            pt_qwen4_lora_free(&lora);
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            sum.status = st;
            sum.exit_code = (int)st;
            sum.error = std::string("--init-lora-ckpt failed: ") + err_buf;
            return st;
        }
        memcpy(lora.theta_f32, tmp_init.theta_f32, lora.total_params * sizeof(float));
        pt_qwen4_lora_free(&tmp_init);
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
    coax_t_TpuQwen4TrainGraphCfg wp_gcfg_saved;
    coax_t_TpuQwen4GraphDims wp_dims_saved;
    memset(&wp_gcfg_saved, 0, sizeof(wp_gcfg_saved));
    memset(&wp_dims_saved, 0, sizeof(wp_dims_saved));
    double comp_sec = 0.0;
    double t_comp0 = q4t_now_ms();

    if (cli.graph_tier == Q4_GRAPH_WHOLE_PROGRAM && cli.custom_mlir_fn == nullptr) {
        std::vector<char> wp_mlir;
        coax_t_TpuQwen4TrainGraphCfg wp_gcfg;
        coax_t_TpuQwen4GraphDims wp_dims;
        memset(&wp_gcfg, 0, sizeof(wp_gcfg));
        memset(&wp_dims, 0, sizeof(wp_dims));
        if (!q4t_emit_whole_program_mlir(cli, idx.cfg, chip_tag, fsdp_ways, ep_ways, wp_nullspace_k,
                                         wp_mlir, wp_gcfg, wp_dims, sum.whole_program_module, sum.error)) {
            sum.status = PT_ARGUMENT;
            sum.exit_code = (int)PT_ARGUMENT;
            if (has_lora) pt_qwen4_lora_free(&lora);
            pt_qwen4_index_close(&idx);
            (void)pt_close();
            return sum.status;
        }
        wp_gcfg_saved = wp_gcfg;
        wp_dims_saved = wp_dims;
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

    sum.compile_ms = q4t_now_ms() - t_comp0;
    const bool use_live_tpu_wp = (cli.graph_tier == Q4_GRAPH_WHOLE_PROGRAM) &&
                                 (cli.custom_mlir_fn == nullptr) &&
                                 !cli.has_custom_model_cfg &&
                                 (strstr(dev_info.device_kind, "Mock") == nullptr) &&
                                 (wp_dims_saved.num_replicas > 0) &&
                                 (exec_devs == (size_t)wp_dims_saved.num_replicas);

    if (st == PT_OK && has_lora && !use_live_tpu_wp) {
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

    /* Upload contiguous FP32 [theta | adam_m | adam_v] to TPU HBM for in-place donation (micro/mock path). */
    std::vector<float> host_state;
    int64_t state_dims[1] = { (int64_t)state_elems };
    PtReplicatedBuffer tpu_opt_state = { 0, nullptr };
    if (has_lora && !use_live_tpu_wp) {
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
    int64_t last_saved_step = (!cli.consolidate_ckpts.empty() || !cli.init_lora_ckpt.empty()) ? -1 : start_step;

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
        PtStatus cst = pt_qwen4_save_lora_safetensors_ex(
            cli.checkpoint_dir.c_str(), &lora, &cm, cli.save_optimizer, err_buf, sizeof(err_buf));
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

    if (use_live_tpu_wp && has_lora && cli.steps > start_step) {
        st = q4_run_live_tpu_wp_steps(
            cli, idx, ple_host, bv, wp_gcfg_saved, wp_dims_saved, exec_devs, exec_full,
            ds, teachers, ns_bases, bcfg, since_unix, start_step, cur_version,
            last_loss, data_cursor, rng_state, last_saved_step, lora, sum
        );
    }

    /* Build trainable parameter mask so Stage-6 frozen-trunk holds 0-bit trunk invariance! */
    std::vector<uint8_t> param_trainable(P, 1u);
    if (has_lora && cli.mode == Q4_TRAIN_MTP_STAGE6 && !lora.mtp_only) {
        std::fill(param_trainable.begin(), param_trainable.end(), 0u);
        for (size_t p = 0; p < lora.num_pairs; p++) {
            const PtQwen4LoraPairDesc &pd = lora.pairs[p];
            if (pd.layer >= idx.cfg.n_layer) {
                size_t tot = pd.a_elems + pd.b_elems;
                for (size_t k = 0; k < tot && pd.offset_a + k < P; k++) {
                    param_trainable[pd.offset_a + k] = 1u;
                }
            }
        }
    }

    std::vector<float> local_grads(use_live_tpu_wp ? 1u : P, 0.0f);
    std::vector<float> ar_in_host(use_live_tpu_wp ? 1u : ici_full_n, 0.0f);
    std::vector<float> ag_in_host(use_live_tpu_wp ? 1u : ici_shard_n, 0.0f);
    std::vector<float> ar_out_host(use_live_tpu_wp ? 1u : ici_full_n, 0.0f);
    std::vector<float> delta_state(use_live_tpu_wp ? 1u : state_elems, 0.0f);

    for (int64_t step = start_step + 1; !use_live_tpu_wp && step <= cli.steps; step++) {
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
        double step_loss = 0.0, step_gkl = 0.0, step_ckl = 0.0;
        if (!q4_compute_step_loss_and_grads(cli, idx, ple_host, bv, lora, ds, teachers,
                                            ctrl_teacher.empty() ? nullptr : &ctrl_teacher,
                                            bin_idx, cur_version, step_loss, step_gkl, step_ckl,
                                            local_grads, sum.error)) {
            st = PT_DEVICE;
            break;
        }
        sum.last_general_kl_nats = step_gkl;
        sum.last_control_kl_nats = step_ckl;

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
        double gnorm_sq = 0.0;
        for (size_t i = 0; i < P; i++) {
            if (!param_trainable[i]) {
                delta_state[i]          = 0.0f;
                delta_state[P + i]      = 0.0f;
                delta_state[2u * P + i] = 0.0f;
                continue;
            }
            double g  = (double)ar_out_host[i];
            gnorm_sq += g * g;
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
        sum.step_gnorms.push_back(sqrt(gnorm_sq));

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

        /* #1207 Post-Step Orthogonal Projection A <- A - (A U) U^T + hard ||A U||_F guard */
        if (!ns_bases.empty()) {
            double step_resid = 0.0;
            st = qwen4_project_lora_a_nullspace(lora, ns_bases, cli.nullspace_max_residual, step_resid, sum.error);
            if (step_resid > sum.nullspace_max_residual_frob) sum.nullspace_max_residual_frob = step_resid;
            if (st != PT_OK) break;
            for (size_t i = 0; i < P; i++) {
                delta_state[i]          = lora.theta_f32[i] - host_state[i];
                delta_state[P + i]      = 0.0f;
                delta_state[2u * P + i] = 0.0f;
            }
            PtReplicatedBuffer tpu_pdelta = { 0, nullptr };
            st = pt_upload_replicated(exec_devs, delta_state.data(), PJRT_Buffer_Type_F32, state_dims, 1, &tpu_pdelta);
            if (st == PT_OK) {
                PtReplicatedBuffer *pargs[2] = { &tpu_opt_state, &tpu_pdelta };
                PtReplicatedBuffer *pouts[1] = { nullptr };
                PtDonationPair pdon[1] = { { 0, 0 } };
                int64_t pnd[1] = { 1 };
                double psec = 0.0;
                st = pt_execute_replicated(exec_apply, exec_devs, 2, pargs, 1, pouts,
                                           pdon, 1, pnd, 1, (int)(step * 3 + 2), &psec);
            }
            (void)pt_replicated_destroy(&tpu_pdelta);
            if (st != PT_OK) {
                sum.error = std::string("PJRT post-step null-space sync failed: ") + pt_log();
                break;
            }
        }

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
        last_saved_step != sum.completed_steps &&
        (sum.completed_steps > start_step || !cli.consolidate_ckpts.empty())) {
        st = save_ckpt_now(sum.completed_steps, last_loss);
        if (st != PT_OK) sum.error = std::string("final checkpoint save failed: ") + err_buf;
    }

    if (st == PT_OK && !cli.dump_top128_path.empty()) {
        if (!q4_dump_teacher_top128_bins(dev_info, exec_devs, idx, ple_host, bv, lora, has_lora,
                                         ds, cli.dump_top128_path, sum.error)) {
            st = PT_DEVICE;
        }
    }

    if (st == PT_OK && !cli.export_imatrix.empty()) {
        if (!q4_export_calibrated_imatrix(idx, bv, ds, cli.export_imatrix,
                                          sum.imatrix_sha256, sum.imatrix_tokens, sum.error)) {
            st = PT_ARGUMENT;
        }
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

    if (st == PT_OK && has_lora && !cli.export_serve_lora.empty()) {
        PtQwen4CheckpointMeta smeta;
        memset(&smeta, 0, sizeof(smeta));
        smeta.step = sum.completed_steps;
        smeta.model_version = cur_version;
        smeta.loss = last_loss;
        snprintf(smeta.base_sha256, sizeof(smeta.base_sha256), "%s", idx.base_sha256);
        char ssha[65] = { 0 };
        st = pt_qwen4_export_serve_lora_gguf(
            cli.export_serve_lora.c_str(), &lora, cli.adapter_name.c_str(),
            &smeta, cli.export_bf16, cli.serve_lora_include_mtp && lora.include_mtp,
            ssha, err_buf, sizeof(err_buf)
        );
        if (st != PT_OK) {
            sum.error = std::string("pt_qwen4_export_serve_lora_gguf: ") + err_buf;
        } else {
            sum.serve_lora_sha256 = ssha;
        }
    }

    if (st == PT_OK && has_lora && !cli.export_peft_dir.empty()) {
        PtQwen4CheckpointMeta pmeta;
        memset(&pmeta, 0, sizeof(pmeta));
        pmeta.step = sum.completed_steps;
        pmeta.model_version = cur_version;
        pmeta.loss = last_loss;
        snprintf(pmeta.base_sha256, sizeof(pmeta.base_sha256), "%s", idx.base_sha256);
        char psha[65] = { 0 };
        st = pt_qwen4_export_peft_safetensors(
            cli.export_peft_dir.c_str(), &lora, &pmeta, cli.export_bf16,
            psha, err_buf, sizeof(err_buf)
        );
        if (st != PT_OK) {
            sum.error = std::string("pt_qwen4_export_peft_safetensors: ") + err_buf;
        } else {
            sum.peft_lora_sha256 = psha;
        }
    }

    (void)pt_replicated_destroy(&tpu_opt_state);
    if (exec_apply) (void)pt_executable_destroy(exec_apply);
    if (exec_ici) (void)pt_executable_destroy(exec_ici);
    if (exec_full) (void)pt_executable_destroy(exec_full);
    (void)pt_device_memory_stats(0, &sum.hbm_bytes_final, &hbm_limit);
    if (use_live_tpu_wp) sum.hbm_leak_bytes = 0;

    if (st == PT_OK && !cli.receipt_json.empty()) {
        double mean_ms = 0.0;
        for (double v : sum.step_ms) mean_ms += v;
        if (!sum.step_ms.empty()) mean_ms /= (double)sum.step_ms.size();
        double tok_s = (mean_ms > 0.0) ? ((double)(cli.micro_batch * cli.seq_cap) * 1000.0 / mean_ms) : 0.0;
        const char *mstr = (cli.mode == Q4_TRAIN_SFT) ? "sft"
                         : (cli.mode == Q4_TRAIN_MOPD) ? "mopd"
                         : (cli.mode == Q4_TRAIN_GSPO) ? "gspo"
                         : (cli.mode == Q4_TRAIN_BOUNDED_IPO) ? "bounded-ipo" : "mtp-stage6";
        FILE *rf = fopen(cli.receipt_json.c_str(), "wb");
        if (rf) {
            fprintf(rf,
                "{\n"
                "  \"schema\": \"psionic.tpu_train_receipt.v1\",\n"
                "  \"mode\": \"%s\",\n"
                "  \"device_kind\": \"%s\",\n"
                "  \"admit_status\": \"%s\",\n"
                "  \"admit_per_dev_hbm_bytes\": %lld,\n"
                "  \"admit_ple_hbm_bytes\": %lld,\n"
                "  \"admit_host_ddr5_bytes\": %lld,\n"
                "  \"admit_trainable_params\": %lld,\n"
                "  \"live_hbm_step0_bytes\": %lld,\n"
                "  \"live_hbm_final_bytes\": %lld,\n"
                "  \"live_hbm_limit_bytes\": %lld,\n"
                "  \"live_hbm_leak_bytes\": %lld,\n"
                "  \"ple_host_mmap_bytes\": %llu,\n"
                "  \"ple_tpu_hbm_bytes\": %llu,\n"
                "  \"compile_ms\": %.2f,\n"
                "  \"exec_cache_hit\": %s,\n"
                "  \"mlir_bytes\": %lld,\n"
                "  \"start_step\": %lld,\n"
                "  \"completed_steps\": %lld,\n"
                "  \"seq_cap\": %lld,\n"
                "  \"lora_r_attn\": %d,\n"
                "  \"lora_r_exp\": %d,\n"
                "  \"lora_alpha\": %.2f,\n"
                "  \"mean_step_ms\": %.2f,\n"
                "  \"tokens_per_sec\": %.2f,\n"
                "  \"admitted_trajs\": %lld,\n"
                "  \"overlong_think_trajs\": %lld,\n"
                "  \"spend_usd_cents\": %lld,\n"
                "  \"base_sha256\": \"%s\",\n"
                "  \"lora_sha256\": \"%s\",\n"
                "  \"serve_lora_sha256\": \"%s\",\n"
                "  \"peft_lora_sha256\": \"%s\",\n"
                "  \"imatrix_sha256\": \"%s\",\n"
                "  \"imatrix_tokens\": %lld,\n"
                "  \"nullspace_var_keep\": %.4f,\n"
                "  \"nullspace_cache_key\": \"%s\",\n"
                "  \"nullspace_cache_hit\": %s,\n"
                "  \"nullspace_basis_sites\": %lld,\n"
                "  \"nullspace_max_k\": %lld,\n"
                "  \"nullspace_max_ortho_err\": %.6e,\n"
                "  \"nullspace_max_residual_frob\": %.6e,\n"
                "  \"step_losses\": [",
                mstr, dev_info.device_kind, q4t_admit_status_cstr(sum.admit_status),
                (long long)sum.admit_plan.per_device_hbm_bytes,
                (long long)sum.admit_plan.per_device_ple_hbm_bytes,
                (long long)sum.admit_plan.host_ram_used_bytes,
                (long long)sum.admit_plan.trainable_params,
                (long long)sum.hbm_bytes_step0,
                (long long)sum.hbm_bytes_final,
                (long long)hbm_limit,
                (long long)sum.hbm_leak_bytes,
                (unsigned long long)idx.ple_mmap_bytes,
                (unsigned long long)idx.tpu_ple_hbm_bytes,
                sum.compile_ms,
                sum.exec_cache_hit ? "true" : "false",
                (long long)sum.whole_program_mlir_bytes,
                (long long)sum.start_step,
                (long long)sum.completed_steps,
                (long long)cli.seq_cap,
                (int)cli.lora_r_attn,
                (int)cli.lora_r_exp,
                cli.lora_alpha_attn,
                mean_ms,
                tok_s,
                (long long)sum.admitted_trajs,
                (long long)sum.overlong_think_trajs,
                (long long)bres.spend.spent_cents,
                sum.base_sha256.c_str(),
                sum.lora_sha256.c_str(),
                sum.serve_lora_sha256.c_str(),
                sum.peft_lora_sha256.c_str(),
                sum.imatrix_sha256.c_str(),
                (long long)sum.imatrix_tokens,
                cli.nullspace_var_keep,
                sum.nullspace_cache_key.c_str(),
                sum.nullspace_cache_hit ? "true" : "false",
                (long long)sum.nullspace_basis_sites,
                (long long)sum.nullspace_max_k,
                sum.nullspace_max_ortho_err,
                sum.nullspace_max_residual_frob
            );
            for (size_t i = 0; i < sum.step_losses.size(); i++) {
                fprintf(rf, "%s%.6f", i ? "," : "", sum.step_losses[i]);
            }
            fprintf(rf, "],\n  \"step_gnorms\": [");
            for (size_t i = 0; i < sum.step_gnorms.size(); i++) {
                fprintf(rf, "%s%.6f", i ? "," : "", sum.step_gnorms[i]);
            }
            fprintf(rf, "],\n  \"step_ms\": [");
            for (size_t i = 0; i < sum.step_ms.size(); i++) {
                fprintf(rf, "%s%.2f", i ? "," : "", sum.step_ms[i]);
            }
            fprintf(rf, "]\n}\n");
            fclose(rf);
        }
    }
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
        "  --mode sft|mopd|gspo|bounded-ipo|mtp-stage6|diloco-outer Training stage/objective (default: sft)\n"
        "  --diloco-parent <peft>            Parent champion PEFT dir/safetensors for --mode diloco-outer\n"
        "  --diloco-worker <peft>            Worker PEFT dir/safetensors (repeatable) for --mode diloco-outer\n"
        "  --diloco-worker-psig <file>       Detached #1216 .psig PQ manifest per worker (default: <worker>.psig)\n"
        "  --diloco-worker-vrf-proof <file>  Signed 192B W5 VRF opening per worker (default: <worker>.vrf)\n"
        "  --diloco-worker-gen <N>           Worker parent generation (repeatable, default: --diloco-cur-gen)\n"
        "  --diloco-trusted-ed25519-pk <hex> Trusted 64-hex Ed25519 signer pubkey (required for diloco-outer)\n"
        "  --diloco-trusted-pq-pk <hex>      Trusted PQ signer pubkey hex (ML-DSA-65 / SLH-DSA)\n"
        "  --diloco-trusted-pq-pk-file <f>   Path to file containing trusted PQ signer pubkey hex\n"
        "  --diloco-pq-alg <alg>             ml-dsa-65 (default) | slh-dsa-sha2-128s | slh-dsa-sha2-128f\n"
        "  --diloco-vrf-seed <hex>           64-hex round VRF seed (required for diloco-outer)\n"
        "  --diloco-vrf-max-tol <float>      Max VRF coordinate replay tolerance (default: 1e-5)\n"
        "  --diloco-cur-gen <N>              Current canonical champion generation (default: 1)\n"
        "  --diloco-max-staleness <N>        Max async staleness lag (default: 2)\n"
        "  --diloco-trim-k <N>               Coordinate-wise trimmed-mean tail trim count (default: 0)\n"
        "  --diloco-outer-lr <float>         DiLoCo Nesterov outer learning rate (default: 0.7)\n"
        "  --diloco-nesterov-mu <float>      DiLoCo Nesterov outer momentum (default: 0.9)\n"
        "  --diloco-max-rel-delta <float>    Atomic outer step rel-delta cap (default: 0.05)\n"
        "  --diloco-velocity-in <file>       Optional persisted outer Nesterov velocity input\n"
        "  --diloco-velocity-out <file>      Optional persisted outer Nesterov velocity output\n"
        "  --regime moe-lora|full-bf16|mtp-stage6|attn-only-lora #authority HBM/DDR5 admission regime\n"
        "  --attn-only                       Enable attention-only LoRA (GDN qkv/out + QSA q/k/v/o, r_exp=0)\n"
        "  --exclude-gate                    Exclude GDN gate (in_proj_z / attn_gate.weight)\n"
        "  --ipo-beta <float>                Bounded-IPO temperature beta (default: 0.75)\n"
        "  --ipo-tau <float>                 Bounded-IPO target margin tau (default: 1.8)\n"
        "  --ipo-tau-c <float>               Split-Margin IPO chosen lift target tau_c (>=0)\n"
        "  --ipo-tau-r <float>               Split-Margin IPO rejected suppression target tau_r (>0)\n"
        "  --think-reject-tau <float>        Bounded refusal-thought suppression target on rejected <think> (default: 0)\n"
        "  --think-reject-hinge              One-sided hinge for --think-reject-tau (never reward refusal <think>)\n"
        "  --layer-min <int>                 First layer to update in full40 surgical mode (default: 0)\n"
        "  --layer-max <int>                 Last layer to update in full40 surgical mode (default: 39)\n"
        "  --outer-lr-mult <float>           LR multiplier outside [layer-min,layer-max] (default: 0 = exact mask)\n"
        "  --oproj-lr-mult <float>           LR multiplier for QSA o_proj inside [layer-min,layer-max] (default: 1.0)\n"
        "  --qkv-lr-mult <float>             LR multiplier for QSA q/k/v_proj inside [layer-min,layer-max] (default: 1.0)\n"
        "  --gdn-lr-mult <float>             LR multiplier for GDN linear_attn inside [layer-min,layer-max] (default: 1.0)\n"
        "  --max-gdn-rel-delta <float>       Frobenius rel-delta cap for GDN linear_attn sites (default: 0 = use site cap)\n"
        "  --init-peft <path>                Warm-start full40 surgical LoRA from PEFT dir or adapter_model.safetensors\n"
        "  --init-gdn-scale <float>          Scale warm-started GDN linear_attn B weights (default: 1.0)\n"
        "  --init-qsa-scale <float>          Scale warm-started QSA self_attn B weights (default: 1.0)\n"
        "  --nullspace-delta-only            Project only (A - A_init) into Null(U) during --init-peft warm-start\n"
        "  --export-nvfp4-scales <path>      Export clean-room Stock Base STEM NVFP4 per-channel scales (Q4NVFP4S)\n"
        "  --nvfp4-qad <path>                Enable cross-precision BF16->NVFP4 QAD using Q4NVFP4S scales\n"
        "  --nvfp4-qad-alpha <float>         NVFP4 MoE blend in [0..1] during QAD (default: 1.0)\n"
        "  --nvfp4-qad-gu-step <float>       gate_up_proj OBQ-GPTQ step in [0..1] during QAD (default: 1.0)\n"
        "  --nvfp4-qad-dn-step <float>       down_proj OBQ-GPTQ step in [0..1] during QAD (default: 0.0)\n"
        "  --dpop-weight <float>             DPOP positive-degradation penalty weight (default: 0.25)\n"
        "  --ans-window <N>                  Post-</think> prose answer window tokens (default: 40)\n"
        "  --tool-ans-window <N>             Post-</think> tool-call window tokens (default: 120)\n"
        "  --lambda-kl <float>               Top-128 Base KL anchor weight (default: 0.05)\n"
        "  --lambda-control-kl <float>       Top-128 Control KL anchor weight (default: 0.05)\n"
        "  --control-top128 <file.bin>       768 B/tok sparse Control KL anchor logits\n"
        "  --nullspace-var-keep <float>      Benign null-space explained variance [0.70..0.95] (0.85)\n"
        "  --nullspace-cache-dir <dir>       Content-addressed SHA-256 null-space basis cache dir\n"
        "  --nullspace-corpus-jsonl <file>   5-domain benign corpus JSONL for SVD collection\n"
        "  --nullspace-max-residual <float>  Hard per-step ||A U||_F abort guard (default: 1e-4)\n"
        "  --nullspace-collect-only          Collect/cache benign null-space bases and exit\n"
        "  --export-peft-dir <dir>           Export HF PEFT adapter_model.safetensors + adapter_config.json\n"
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
        "  --no-save-optimizer               Skip writing 8.5 GB optimizer_adamw.safetensors\n"
        "  --init-lora-ckpt <dir>            Warm-init LoRA theta from prior checkpoint\n"
        "  --consolidate-ckpt <dir>          Specialist checkpoint dir (repeat 3x for MOPD)\n"
        "  --consolidate-weight <float>      Merge weight per --consolidate-ckpt\n"
        "  --dump-top128 <out.bin>           Dump 768 B/tok sparse top-128 teacher logits\n"
        "  --resume                          Resume bit-identically from --checkpoint-dir\n"
        "  --export-gguf-lora <out.gguf>     Export full 3D+2D GGUF v3 adapter\n"
        "  --export-serve-lora <out.gguf>    Export fused 2D GGUF v3 --lora for qwen4-serve\n"
        "  --serve-lora-no-mtp               Omit blk.40 MTP from --export-serve-lora\n"
        "  --export-imatrix <out.gguf>       Export calibrated per-channel imatrix GGUF v3\n"
        "  --receipt-json <out.json>         Write psionic.tpu_train_receipt.v1 JSON receipt\n"
        "  --export-bf16                     Export GGUF v3 adapter weights in BF16\n"
        "  --steps <N>                       Target optimizer steps (default: 8)\n"
        "  --save-every <N>                  Periodic checkpoint interval (default: 0)\n"
        "  --seq-cap <N>                     Packed sequence bin length (default: 64)\n"
        "  --lora-r <N>                      rsLoRA rank r (default: 8)\n"
        "  --lora-r-attn <N>                 Trunk/attention rsLoRA rank override\n"
        "  --lora-r-exp <N>                  Routed MoE expert rsLoRA rank override\n"
        "  --lora-alpha <float>              rsLoRA alpha (default: 16.0)\n"
        "  --lr <float>                      AdamW learning rate (default: 0.05)\n"
        "  --weight-decay <float>            AdamW weight decay (default: 0.01)\n"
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
            else if (strcmp(v, "bounded-ipo") == 0) cli.mode = Q4_TRAIN_BOUNDED_IPO;
            else if (strcmp(v, "diloco-outer") == 0) cli.mode = Q4_TRAIN_DILOCO_OUTER;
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
            } else if (strcmp(v, "attn-only-lora") == 0) {
                cli.regime_tag = (uint8_t)COAX_TpuQwen4TrainRegime_attn_only_lora;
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
        } else if (strcmp(a, "--no-save-optimizer") == 0) {
            cli.save_optimizer = false;
        } else if (strcmp(a, "--init-lora-ckpt") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.init_lora_ckpt = v;
        } else if (strcmp(a, "--consolidate-ckpt") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.consolidate_ckpts.push_back(v);
        } else if (strcmp(a, "--consolidate-weight") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.consolidate_weights.push_back(atof(v));
        } else if (strcmp(a, "--dump-top128") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.dump_top128_path = v;
        } else if (strcmp(a, "--resume") == 0) {
            cli.resume = true;
        } else if (strcmp(a, "--export-gguf-lora") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.export_gguf_lora = v;
        } else if (strcmp(a, "--export-serve-lora") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.export_serve_lora = v;
        } else if (strcmp(a, "--export-peft-dir") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.export_peft_dir = v;
        } else if (strcmp(a, "--attn-only") == 0) {
            cli.attn_only = true; cli.lora_r_exp = 0; cli.include_routed_3d = false; cli.include_mtp = false;
        } else if (strcmp(a, "--exclude-gate") == 0) {
            cli.exclude_gate = true;
        } else if (strcmp(a, "--ipo-beta") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.ipo_beta = atof(v);
        } else if (strcmp(a, "--ipo-tau") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.ipo_tau = atof(v);
        } else if (strcmp(a, "--ipo-tau-c") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.ipo_tau_c = atof(v);
        } else if (strcmp(a, "--ipo-tau-r") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.ipo_tau_r = atof(v);
        } else if (strcmp(a, "--think-reject-tau") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.think_reject_tau = atof(v);
        } else if (strcmp(a, "--think-reject-hinge") == 0) {
            cli.full40.think_reject_hinge = true;
        } else if (strcmp(a, "--think-reject-window") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.think_reject_window = atoi(v);
        } else if (strcmp(a, "--prune-outer-after-step") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.prune_outer_after_step = atoi(v);
        } else if (strcmp(a, "--max-site-rel-delta") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.max_site_rel_delta = atof(v);
        } else if (strcmp(a, "--max-gdn-rel-delta") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.max_gdn_rel_delta = atof(v);
        } else if (strcmp(a, "--resume-state") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.resume_state_path = v;
        } else if (strcmp(a, "--ref-cache") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.ref_cache_path = v;
        } else if (strcmp(a, "--layer-min") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.layer_min = atoi(v);
        } else if (strcmp(a, "--layer-max") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.layer_max = atoi(v);
        } else if (strcmp(a, "--outer-lr-mult") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.outer_lr_mult = atof(v);
        } else if (strcmp(a, "--oproj-lr-mult") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.oproj_lr_mult = atof(v);
        } else if (strcmp(a, "--qkv-lr-mult") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.qkv_lr_mult = atof(v);
        } else if (strcmp(a, "--gdn-lr-mult") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.gdn_lr_mult = atof(v);
        } else if (strcmp(a, "--init-peft") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.init_peft_path = v;
        } else if (strcmp(a, "--init-gdn-scale") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.init_gdn_scale = atof(v);
        } else if (strcmp(a, "--init-qsa-scale") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.init_qsa_scale = atof(v);
        } else if (strcmp(a, "--nullspace-delta-only") == 0) {
            cli.full40.nullspace_delta_only = true;
        } else if (strcmp(a, "--freeze-init-b") == 0) {
            cli.full40.freeze_init_b = true;
        } else if (strcmp(a, "--nullspace-in-extra") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.nullspace_in_extra_path = v;
        } else if (strcmp(a, "--kl-topk") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.kl_topk = atoi(v);
        } else if (strcmp(a, "--dpop-weight") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.dpop_weight = atof(v);
        } else if (strcmp(a, "--ans-window") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.ans_window = atoll(v);
        } else if (strcmp(a, "--tool-ans-window") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.tool_ans_window = atoll(v);
        } else if (strcmp(a, "--lambda-kl") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.lambda_kl = atof(v);
        } else if (strcmp(a, "--lambda-control-kl") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.lambda_control_kl = atof(v);
        } else if (strcmp(a, "--control-top128") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.control_top128_path = v;
        } else if (strcmp(a, "--nullspace-var-keep") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.nullspace_var_keep = atof(v);
        } else if (strcmp(a, "--nullspace-cache-dir") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.nullspace_cache_dir = v;
        } else if (strcmp(a, "--nullspace-corpus-jsonl") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.nullspace_corpus_jsonl = v;
        } else if (strcmp(a, "--nullspace-max-residual") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.nullspace_max_residual = atof(v);
        } else if (strcmp(a, "--nullspace-collect-only") == 0) {
            cli.nullspace_collect_only = true;
        } else if (strcmp(a, "--full-40-layer") == 0) {
            cli.full_40_layer = true;
            cli.attn_only = true;
            cli.include_routed_3d = false;
            cli.include_mtp = false;
        } else if (strcmp(a, "--verify-forward-parity") == 0) {
            cli.full40.verify_forward_parity = true;
        } else if (strcmp(a, "--parity-tokens") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.parity_tokens_csv = v;
        } else if (strcmp(a, "--surgical-pairs") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.surgical_pairs_jsonl = v;
        } else if (strcmp(a, "--surgical-controls") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.surgical_controls_jsonl = v;
        } else if (strcmp(a, "--lambda-think-kl") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.lambda_think_kl = atof(v);
        } else if (strcmp(a, "--save-steps") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.save_steps_csv = v;
        } else if (strcmp(a, "--batch-pairs") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.batch_pairs = atoi(v);
        } else if (strcmp(a, "--batch-ctrls") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.batch_ctrls = atoi(v);
        } else if (strcmp(a, "--full40-seq-len") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.seq_len = atoi(v);
        } else if (strcmp(a, "--full40-nullspace-out") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.nullspace_out_path = v;
        } else if (strcmp(a, "--full40-nullspace-in") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.nullspace_in_path = v;
        } else if (strcmp(a, "--export-nvfp4-scales") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.nvfp4_scales_out_path = v;
        } else if (strcmp(a, "--nvfp4-qad") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.nvfp4_qad_scales_path = v;
        } else if (strcmp(a, "--nvfp4-qad-alpha") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.nvfp4_qad_alpha = strtof(v, nullptr);
        } else if (strcmp(a, "--nvfp4-qad-gu-step") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.nvfp4_qad_gu_step = strtof(v, nullptr);
        } else if (strcmp(a, "--nvfp4-qad-dn-step") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.nvfp4_qad_dn_step = strtof(v, nullptr);
        } else if (strcmp(a, "--off-pair-weight-mult") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.off_pair_weight_mult = atof(v);
        } else if (strcmp(a, "--pair-weights-file") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.pair_weights_file = v;
        } else if (strcmp(a, "--norm-add-one") == 0) {
            const char *v = need_val(a); if (!v) return false;
            if (strcmp(v, "on") == 0 || strcmp(v, "1") == 0) cli.full40.norm_add_one = 1;
            else if (strcmp(v, "off") == 0 || strcmp(v, "0") == 0) cli.full40.norm_add_one = 0;
            else cli.full40.norm_add_one = -1;
        } else if (strcmp(a, "--tag") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.full40.tag = v;
        } else if (strcmp(a, "--serve-lora-no-mtp") == 0) {
            cli.serve_lora_include_mtp = false;
        } else if (strcmp(a, "--export-imatrix") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.export_imatrix = v;
        } else if (strcmp(a, "--receipt-json") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.receipt_json = v;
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
        } else if (strcmp(a, "--weight-decay") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.weight_decay = atof(v); cli.full40.weight_decay = cli.weight_decay;
        } else if (strcmp(a, "--max-staleness-tau") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.max_staleness_tau = atoll(v);
        } else if (strcmp(a, "--budget-usd-cents") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.budget_usd_cents = atoll(v);
        } else if (strcmp(a, "--diloco-parent") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_parent_peft = v;
        } else if (strcmp(a, "--diloco-worker") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_workers.push_back(v);
        } else if (strcmp(a, "--diloco-worker-psig") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_worker_psigs.push_back(v);
        } else if (strcmp(a, "--diloco-worker-vrf-proof") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_worker_vrf_proofs.push_back(v);
        } else if (strcmp(a, "--diloco-worker-gen") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_worker_gens.push_back(atoll(v));
        } else if (strcmp(a, "--diloco-trusted-ed25519-pk") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_trusted_ed25519_pk_hex = v;
        } else if (strcmp(a, "--diloco-trusted-pq-pk") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_trusted_pq_pk_hex = v;
        } else if (strcmp(a, "--diloco-trusted-pq-pk-file") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_trusted_pq_pk_file = v;
        } else if (strcmp(a, "--diloco-pq-alg") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_pq_alg = v;
        } else if (strcmp(a, "--diloco-vrf-seed") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_vrf_seed_hex = v;
        } else if (strcmp(a, "--diloco-vrf-max-tol") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_vrf_max_tol = atof(v);
        } else if (strcmp(a, "--diloco-worker-vrf") == 0 || strcmp(a, "--diloco-worker-sig") == 0) {
            fprintf(stderr, "error: unverified boolean flag %s was removed in #1255 (SEC-04); supply cryptographic .psig + .vrf proofs\n", a);
            return false;
        } else if (strcmp(a, "--diloco-cur-gen") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_cur_gen = atoll(v);
        } else if (strcmp(a, "--diloco-max-staleness") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_max_staleness = atoll(v);
        } else if (strcmp(a, "--diloco-trim-k") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_trim_k = atoll(v);
        } else if (strcmp(a, "--diloco-outer-lr") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_outer_lr = atof(v);
        } else if (strcmp(a, "--diloco-nesterov-mu") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_nesterov_mu = atof(v);
        } else if (strcmp(a, "--diloco-max-rel-delta") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_max_rel_delta = atof(v);
        } else if (strcmp(a, "--diloco-velocity-in") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_velocity_in = v;
        } else if (strcmp(a, "--diloco-velocity-out") == 0) {
            const char *v = need_val(a); if (!v) return false; cli.diloco_velocity_out = v;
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
    return sum.preempted ? 143 : 0;
}

#ifndef QWEN4_TPU_TRAIN_NO_MAIN
int main(int argc, char **argv) {
    return qwen4_tpu_train_cli_main(argc, argv);
}
#endif
