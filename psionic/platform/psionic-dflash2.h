/* Firm reason: 5 (standalone C11/CUDA host interface for DFlash2 B=8 parallel block drafter and warp-ballot 512-bit T=1..8 MoE expert deduplication; all config admission, ring indexing, supplement tracking, selector/verifier, and 512-bit dedup invariants live in #authority psionic/lib/qwen4/dflash.coax) */
#ifndef PSIONIC_DFLASH2_H
#define PSIONIC_DFLASH2_H

#include <stddef.h>
#include <stdint.h>
#include "qwen4-engine.h"
#include "qwen4-dflash.h"
#include "cuda-host.h"
#include "qwen4-coax-bundle.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PS_DFLASH2_BLOCK_SIZE      8
#define PS_DFLASH2_MAX_DRAFT       7
#define PS_DFLASH2_MOE_MAX_EXPERTS 512
#define PS_DFLASH2_MOE_MASK_WORDS  16
#define PS_DFLASH2_MOE_MAX_TOPK    8
#define PS_DFLASH2_MOE_MAX_SLOTS   64

typedef struct {
    const char *model_gguf;
    const char *kernel_path;
    const char *dflash_dir;
    const char *mtp_path;
    int         max_ctx;
    int         draft_k;          /* 1..7 for DFlash2, 1..4 for MTP, 0 disables speculation */
    int         no_dflash;        /* 1 = force MTP or unspeculated baseline */
    int         disable_qsa;
    int         prefix_slots;
    int         prefix_vram_mb;   /* <0 disables G1 VRAM prefix pool */
    int         prefix_ram_mb;    /* <0 disables G2 RAM prefix pool */
    double      marginal_gamma;   /* >0 enables #authority q4_dflash_marginal_k pruning */
} PsionicDFlash2Opts;

typedef struct {
    int      ok;
    int      hidden_size;
    int      num_layers;
    int      intermediate_size;
    int      sliding_window;
    int      block_size;
    int      mask_token_id;
    int      conv_kernel_size;
    int      conv_group_size;
    int      selector_rank;
    int      selector_top_k;
    int      is_causal;
    float    rms_norm_eps;
    double   rope_theta;
    int32_t  target_layer_ids[QWEN4_DFLASH_NUM_TAPS];
    int32_t  tap_trunk_layers[QWEN4_DFLASH_NUM_TAPS];
    size_t   safetensors_bytes;
} PsionicDFlash2CheckpointInfo;

typedef struct {
    int     accepted_count;
    int     committed_count;
    int32_t bonus_token;
    int32_t committed_tokens[PS_DFLASH2_BLOCK_SIZE];
    double  step_ms;
} PsionicDFlash2StepResult;

typedef struct {
    Qwen4Session *session;
    int           dflash_active;
    int           mtp_active;
    int           draft_k;
    double        marginal_gamma;
    uint64_t      steps_total;
    uint64_t      drafted_total;
    uint64_t      accepted_total;
    uint64_t      committed_total;
    double        total_step_ms;
    /* Mirror of #authority 512-token identifier supplement ring for telemetry & R4-L1 hooks */
    coax_t_DfSupplement supp;
    uint8_t            *in_dvocab;
    uint32_t           *supp_stamp;
    int                 vocab_size;
} PsionicDFlash2Session;

/* Validates a DFlash2 safetensors checkpoint directory against #authority q4_dflash_admit_config. */
int psionic_dflash2_inspect_checkpoint(const char *dflash_dir,
                                       int trunk_layers,
                                       int vocab_size,
                                       PsionicDFlash2CheckpointInfo *out_info,
                                       char *err,
                                       size_t err_bytes);

/* Opens a standalone DFlash2 / MTP / baseline Qwen4 CUDA session via qwen4-engine.h. */
int  psionic_dflash2_open(const PsionicDFlash2Opts *opts,
                          PsionicDFlash2Session **out,
                          char *err,
                          size_t err_bytes);
void psionic_dflash2_close(PsionicDFlash2Session *ds);
void psionic_dflash2_reset(PsionicDFlash2Session *ds);

/* Prefills tokens and updates the #authority 512-token identifier supplement ring. */
int  psionic_dflash2_prefill(PsionicDFlash2Session *ds,
                             const int32_t *tokens,
                             int n_tokens,
                             int compute_last_logits);

/* Executes one lossless speculative step (DFlash2 B=8, MTP K=2..3, or unspeculated T=1). */
int  psionic_dflash2_step(PsionicDFlash2Session *ds,
                          int32_t current_token,
                          int draft_k_override,
                          const Qwen4SampleParams *sample_params,
                          uint64_t *rng_state,
                          PsionicDFlash2StepResult *out_res);

/* Batch-adaptive K(C, accept_rate) recommender for Wave R4 (R4-L1) integration.
   Returns recommended K: 7 (DFlash2 B=8) at C=1, 2..3 at C=2..4 when accept_rate holds,
   0 at C >= C_max or collapsed acceptance. */
int  psionic_dflash2_recommend_k(int concurrency,
                                 double mean_accept_rate,
                                 float temperature,
                                 int dflash_ready,
                                 int mtp_ready,
                                 int c_max_dflash,
                                 int c_max_mtp);

/* ---- Standalone GPU Warp-Ballot 512-Bit T=1..8 MoE Expert Deduplication Engine ---- */

typedef struct {
    int32_t  n_tokens;
    int32_t  top_k;
    int32_t  num_experts;
    int32_t  total_assignments;
    int32_t  unique_experts;
    int32_t  max_expert_fanout;
    uint32_t expert_mask[PS_DFLASH2_MOE_MASK_WORDS];
    int32_t  unique_expert_ids[PS_DFLASH2_MOE_MAX_SLOTS];
    int32_t  expert_offsets[PS_DFLASH2_MOE_MAX_SLOTS + 1];
    int32_t  expert_counts[PS_DFLASH2_MOE_MAX_SLOTS];
    uint8_t  expert_tok_mask[PS_DFLASH2_MOE_MAX_SLOTS];
    int32_t  gather_tok[PS_DFLASH2_MOE_MAX_SLOTS];
    int32_t  scatter_slot[PS_DFLASH2_MOE_MAX_SLOTS];
} PsionicMoeDedupGpuPlan;

typedef struct {
    int      n_tokens;
    int      top_k;
    int      num_experts;
    int      total_assignments;
    int      unique_experts;
    int      max_expert_fanout;
    double   dedup_ratio;          /* unique_experts / total_assignments */
    double   hbm_reduction_x;      /* total_assignments / unique_experts */
    double   plan_kernel_us;       /* warp-ballot 512-bit plan kernel latency (us) */
    double   t1_moe_us;            /* T=1 single-token MoE layer latency (us) */
    double   undedup_moe_us;       /* T=B un-deduplicated MoE layer latency (us) */
    double   dedup_moe_us;         /* T=B warp-ballot deduplicated MoE layer latency (us) */
    double   dedup_vs_undedup_x;   /* undedup_moe_us / dedup_moe_us */
    double   dedup_vs_t1_x;        /* dedup_moe_us / t1_moe_us */
    double   max_abs_err;          /* max |y_dedup - y_undedup| (0.0 = bit-exact) */
    int      exact_bit_matches;    /* count of IEEE-754 bit-exact output elements */
    int      total_out_elems;      /* n_tokens * n_embd */
    int      oracle_plan_exact;    /* 1 iff GPU plan matches #authority q4_dflash_moe_dedup_512 */
} PsionicMoeDedupBenchResult;

typedef struct {
    int       ready;
    int       max_experts;
    int       n_embd;
    int       n_ff_exp;
    PcModule  mod;
    PcKernel  k_dedup_512;
    PcKernel  k_gu_dedup;
    PcKernel  k_dn_dedup;
    PcKernel  k_gu_undedup;
    PcKernel  k_dn_undedup;
    PcKernel  k_combine;
    PcStream  stream;
    PcEvent   ev_start;
    PcEvent   ev_stop;
    /* Device buffers */
    PcBuffer  d_route_ids;
    PcBuffer  d_route_wts;
    PcBuffer  d_plan_meta;     /* [4] s32: n_unique, max_fanout, n_tokens, top_k */
    PcBuffer  d_expert_mask;   /* [16] u32 */
    PcBuffer  d_unique_ids;    /* [64] s32 */
    PcBuffer  d_offsets;       /* [65] s32 */
    PcBuffer  d_counts;        /* [64] s32 */
    PcBuffer  d_tok_mask;      /* [64] u8  */
    PcBuffer  d_gather_tok;    /* [64] s32 */
    PcBuffer  d_scatter_slot;  /* [64] s32 */
    PcBuffer  d_x_in;          /* [8, n_embd] f32 */
    PcBuffer  d_w_gate_fp8;    /* [max_experts, n_ff_exp, n_embd] u8 */
    PcBuffer  d_s_gate;        /* [max_experts, n_ff_exp, n_embd/128] f32 */
    PcBuffer  d_w_up_fp8;      /* [max_experts, n_ff_exp, n_embd] u8 */
    PcBuffer  d_s_up;          /* [max_experts, n_ff_exp, n_embd/128] f32 */
    PcBuffer  d_w_down_fp8;    /* [max_experts, n_embd, n_ff_exp] u8 */
    PcBuffer  d_s_down;        /* [max_experts, n_embd, n_ff_exp/128] f32 */
    PcBuffer  d_slot_hid;      /* [64, n_ff_exp] f32 */
    PcBuffer  d_slot_out;      /* [64, n_embd] f32 */
    PcBuffer  d_y_dedup;       /* [8, n_embd] f32 */
    PcBuffer  d_y_undedup;     /* [8, n_embd] f32 */
} PsionicMoeDedupGpu;

/* Initializes standalone warp-ballot 512-bit MoE expert dedup CUDA kernels & FP8 expert weights. */
int  psionic_moe_dedup_gpu_init(PsionicMoeDedupGpu *ctx,
                                int max_experts,
                                int n_embd,
                                int n_ff_exp,
                                char *err,
                                size_t err_bytes);

void psionic_moe_dedup_gpu_free(PsionicMoeDedupGpu *ctx);

/* Executes the GPU warp-ballot 512-bit dedup plan kernel and verifies parity against #authority dflash.coax. */
int  psionic_moe_dedup_gpu_run_plan(PsionicMoeDedupGpu *ctx,
                                    int n_tokens,
                                    int top_k,
                                    int num_experts,
                                    const int32_t *h_route_ids,
                                    PsionicMoeDedupGpuPlan *out_plan,
                                    double *out_kernel_us,
                                    int *out_oracle_exact);

/* Benchmarks T=1 vs T=B un-deduplicated vs T=B warp-ballot deduplicated FP8 MoE on GPU with CUDA Graphs. */
int  psionic_moe_dedup_gpu_bench(PsionicMoeDedupGpu *ctx,
                                 int n_tokens,
                                 int top_k,
                                 int num_experts,
                                 const int32_t *h_route_ids,
                                 const float *h_route_wts,
                                 int n_warmup,
                                 int n_iters,
                                 PsionicMoeDedupBenchResult *out_res,
                                 char *err,
                                 size_t err_bytes);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_DFLASH2_H */
