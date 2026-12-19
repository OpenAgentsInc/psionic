/* Native Psionic CUDA engine for Inkling 2 Mini (inkling2_loop GGUF) on
   NVIDIA GPUs, Linux and Windows. It implements inkling-engine.h.

   Kernels are Coax (psionic/lib/inkling/kernels-cuda.coax), emitted by
   `coax cuda`, compiled at startup by NVRTC and run through cuda-host.c. No
   arithmetic of the model lives in this file, and nothing here links cuBLAS
   or cuDNN.

   Memory. A discrete GPU holds weights in VRAM, apart from host memory:
     - Every tensor except the MoE experts and the token embedding is copied
       to VRAM once (about 1.2 GiB for Inkling 2 Mini).
     - The token embedding stays in host memory; a step uploads its one row.
     - The MoE experts (about 15 GiB of the 16.4 GiB file) go through a
       per-layer expert cache. When VRAM holds them all, each layer is
       resident and a step never waits on the host. When it does not, each
       layer keeps as many experts as its share of VRAM allows and the rest
       stay in host memory (the mapped GGUF): after a layer's router runs, the
       host reads the chosen expert ids, uploads the ones not in the cache
       over the least recently used slots, and hands the kernels slot numbers
       in place of expert ids. The arithmetic is the same either way.
   The plan is made before any large allocation, so a GPU that cannot hold
   even the smallest cache is refused with a message instead of running out
   of memory. */
#include "inkling-engine.h"
#include "inkling-workspace.h"
#include "inkling-dflash.h"
#include "inkling-gguf.h"
#include "inkling-safetensors.h"
#include "cuda-host.h"
#include "psionic-cuda-common.h"
#include "psionic-sgmv-lora.h"
#include "json-schema.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#define INK_CUDA_TYPE_MXFP8  1001u
#define INK_CUDA_TYPE_NVFP4  1002u
#define INK_NVFP4_GSCALE_W   (1.0f / 256.0f)
#define INK_NVFP4_GSCALE_X   (1.0f / 16.0f)
#define INK_L2_LO_SLOT_BYTES (1024ULL * 1024ULL)
#define INK_NGRAM_CAP        32768
#define INK_NGRAM_TOTAL      (3 * INK_NGRAM_CAP)
#define INK_CU_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE   108
#define INK_CU_DEV_ATTR_MAX_ACCESS_POLICY_WINDOW_SIZE  109
#define INK_CU_ACCESS_PROPERTY_NORMAL                  0
#define INK_CU_ACCESS_PROPERTY_STREAMING               1
#define INK_CU_ACCESS_PROPERTY_PERSISTING              2

#define INK_T   64
#define INK_OA  256
#define INK_NT  256
#define INK_MT  1024
#define INK_D   8
#define INK_MAX_BLOCKS 8
#define INK_MAX_EXPERTS 256
#define INK_MAX_SNAPS 8
#define INK_MAX_SWA_SNAPS 4
/* A layer's cache holds at least this many experts: two steps' worth, so the
   experts one step chose are never evicted while that step still needs them. */
#define INK_MIN_EXPERT_SLOTS 16
/* VRAM left unplanned: the kernel module, driver bookkeeping and whatever
   else the desktop allocates while the model runs. */
#define INK_VRAM_MARGIN_MB 384
#define INK_LIKING_RATE 0.3f   /* weight of the newest router logit in an expert's running mean */
#define INK_LAYER_TENSORS ((int)(sizeof(InkLayerTensors) / sizeof(InkTensor)))

/* Tokens a prefill batch may hold. Decode is a batch of one. */
#define INK_MAX_BATCH 256

enum {
    K_EMBED_Q8 = 0,
    K_RMSNORM,
    K_DV_IQ4,
    K_DVQ,
    K_DVR_F32,
    K_DVS_F32,
    K_MOE_GU,
    K_MOE_DOWN,
    K_ROUTER,
    K_MIX,
    K_CTRL_PREP,
    K_CTRL_APPLY,
    K_CONVOLVE,
    K_CLIP,
    K_HEAD_RMSNORM,
    K_KV_STORE,
    K_ATTN,
    K_ADD,
    K_COPY,
    K_SOFTCAP,
    K_Q8_ROUND,
    K_RELAYOUT,
    K_MOE_POST,
    K_MOE_GU_T,
    K_MOE_DOWN_T,
    K_MOE_SUM,
    K_MVQ_P,
    K_MVQ_S,
    K_RMSN,
    K_ATTN_POST,
    K_PROJ_P,
    K_PROJ_S,
    K_KV1,
    K_SUM_POST,
    K_BF16_PACK,
    K_Q8_MMA,
    K_PROJ_MMA,
    K_MOE_GU_IQ4_MMA,
    K_MOE_GU_Q8_MMA,
    K_MOE_SITU_PACK,
    K_MOE_DOWN_IQ4_MMA,
    K_MOE_DOWN_Q8_MMA,
    K_MOE_REDUCE_POST,
    K_ATTN_ONLINE,
    K_CTRL_PACK_BF16,
    K_CTRL_GATE_MMA,
    K_CTRL_OUT_MMA,
    K_Q8_TO_IQ4_RELAYOUT,
    K_ARGMAX_S1,
    K_ARGMAX_S2,
    K_TOPK_FILTER,
    K_MOE_PLAN_NB,
    K_MOE_REDUCE_POST_LOG,
    K_CONV_REWIND_ALL,
    K_Q8_MMA_NB8_SK,
    K_SK_REDUCE,
    K_PROJ_MMA_NB8_SK,
    K_PROJ_SK_REDUCE,
    K_MOE_GU_IQ4_NB8,
    K_MOE_DOWN_IQ4_NB8,
    K_BF16_TO_IQ4_RELAYOUT,
    K_BF16_TO_IQ4_ROW,
    K_F32T_TO_IQ4_ROW,
    K_IQ4_MMA_NB8_SK,
    K_DSPARK_MIX_NORM,
    K_DSPARK_KV_ABSORB,
    K_DSPARK_BLOCK_PREP,
    K_DSPARK_ADD_NORM_BF16,
    K_DSPARK_QKV_ROPE,
    K_DSPARK_ATTN_SK,
    K_DSPARK_ATTN_REDUCE,
    K_DSPARK_SILU_MUL_BF16,
    K_DSPARK_MARKOV_CTX_PREP,
    K_DSPARK_MARKOV_STEP,
    K_DSPARK_FOLD_LOGITS_S1,
    K_DSPARK_LOGITS_S2,
    K_KV_STORE_FP8,
    K_ATTN_ONLINE_SK,
    K_ATTN_SK_REDUCE,
    K_CTRL_RMS,
    K_CTRL_GATE_NB8_SK,
    K_KV_NB,
    K_ATTN_POST_LOG,
    K_DVR_F32_NB8,
    K_PROJ_IQ4_P,
    K_PROJ_IQ4_MMA_NB8_SK,
    K_ABLATE_DIR,
    K_MOE_SUM_DOWN,
    K_RMSN_BF16,
    K_RMSN_MXFP8,
    K_RMSN_NVFP4,
    K_REPACK_Q8_MXFP8,
    K_REPACK_IQ4_NVFP4,
    K_WB_MOE_DEDUP_128,
    K_TOP2_S1,
    K_TOP2_S2,
    K_SK_REDUCE_ABLATE_POST,
    K_SM120_MXFP8_PROJ_NB8_SK,
    K_SM120_MXFP8_GEMM_NB8_SK,
    K_SM120_NVFP4_MOE_GU_NB8,
    K_MOE_SITU_NVFP4_PACK,
    K_SM120_NVFP4_MOE_DN_NB8,
    K_COUNT
};

static const char *const k_names[K_COUNT] = {
    "ink_embed_q8",
    "ink_rmsnorm",
    "ink_dv_iq4",
    "ink_mvq",
    "ink_dvr_f32",
    "ink_dvs_f32",
    "ink_moe_gu",
    "ink_moe_down",
    "ink_router",
    "ink_mix",
    "ink_ctrl_gate",
    "ink_ctrl_out",
    "ink_convolve",
    "ink_clip",
    "ink_head_rmsnorm",
    "ink_kv_store",
    "ink_attn",
    "ink_add",
    "ink_copy",
    "ink_softcap",
    "ink_q8_round",
    "ink_relayout",
    "ink_moe_post",
    "ink_moe_gu_t",
    "ink_moe_down_t",
    "ink_moe_sum",
    "ink_mvq_p",
    "ink_mvq_s",
    "ink_rmsn",
    "ink_attn_post",
    "ink_proj_p",
    "ink_proj_s",
    "ink_kv1",
    "ink_sum_post",
    "ink_bf16_pack",
    "ink_q8_mma",
    "ink_proj_mma",
    "ink_moe_gu_iq4_mma",
    "ink_moe_gu_q8_mma",
    "ink_moe_situ_pack",
    "ink_moe_down_iq4_mma",
    "ink_moe_down_q8_mma",
    "ink_moe_reduce_post",
    "ink_attn_online",
    "ink_ctrl_pack_bf16",
    "ink_ctrl_gate_mma",
    "ink_ctrl_out_mma",
    "ink_q8_to_iq4_relayout",
    "ink_argmax_s1",
    "ink_argmax_s2",
    "ink_topk_filter",
    "ink_moe_plan_nb",
    "ink_moe_reduce_post_log",
    "ink_conv_rewind_all",
    "ink_q8_mma_nb8_sk",
    "ink_sk_reduce",
    "ink_proj_mma_nb8_sk",
    "ink_proj_sk_reduce",
    "ink_moe_gu_iq4_nb8",
    "ink_moe_down_iq4_nb8",
    "ink_bf16_to_iq4_relayout",
    "ink_bf16_to_iq4_row",
    "ink_f32t_to_iq4_row",
    "ink_iq4_mma_nb8_sk",
    "ink_dspark_mix_norm",
    "ink_dspark_kv_absorb",
    "ink_dspark_block_prep",
    "ink_dspark_add_norm_bf16",
    "ink_dspark_qkv_rope",
    "ink_dspark_attn_sk",
    "ink_dspark_attn_reduce",
    "ink_dspark_silu_mul_bf16",
    "ink_dspark_markov_ctx_prep",
    "ink_dspark_markov_step",
    "ink_dspark_fold_logits_s1",
    "ink_dspark_logits_s2",
    "ink_kv_store_fp8",
    "ink_attn_online_sk",
    "ink_attn_sk_reduce",
    "ink_ctrl_rms",
    "ink_ctrl_gate_nb8_sk",
    "ink_kv_nb",
    "ink_attn_post_log",
    "ink_dvr_f32_nb8",
    "ink_proj_iq4_p",
    "ink_proj_iq4_mma_nb8_sk",
    "ink_ablate_dir",
    "ink_moe_sum_down",
    "ink_rmsn_bf16",
    "ink_rmsn_mxfp8_act32",
    "ink_rmsn_nvfp4_act16",
    "ink_repack_q8_to_mxfp8",
    "ink_repack_iq4_to_nvfp4",
    "ink_wb_moe_dedup_128",
    "ink_top2_s1",
    "ink_top2_s2",
    "ink_sk_reduce_ablate_post",
    "ink_sm120_mxfp8_proj_nb8_sk",
    "ink_sm120_mxfp8_gemm_nb8_sk",
    "ink_sm120_nvfp4_moe_gu_nb8",
    "ink_moe_situ_nvfp4_pack",
    "ink_sm120_nvfp4_moe_dn_nb8",
};

/* Threads per work item: >1 for group kernels (`for thread: 0..<T`), -1 for
   warp kernels (`for lane: 0..<32`, launched with 4 warps/block = 128 threads),
   or 1 for one-thread-per-item kernels. */
static const int k_threads[K_COUNT] = {
    INK_NT, /* K_EMBED_Q8 */
    INK_NT, /* K_RMSNORM */
    INK_T,  /* K_DV_IQ4 (the quant-kernel test only) */
    INK_MT, /* K_DVQ */
    INK_NT, /* K_DVR_F32 */
    1,      /* K_DVS_F32 */
    INK_MT, /* K_MOE_GU */
    INK_MT, /* K_MOE_DOWN */
    INK_MT, /* K_ROUTER */
    INK_NT, /* K_MIX */
    INK_MT, /* K_CTRL_PREP: ink_ctrl_gate */
    INK_NT, /* K_CTRL_APPLY: ink_ctrl_out */
    1,      /* K_CONVOLVE */
    INK_T,  /* K_CLIP */
    INK_T,  /* K_HEAD_RMSNORM */
    1,      /* K_KV_STORE */
    1024,   /* K_ATTN */
    1,      /* K_ADD */
    1,      /* K_COPY */
    1,      /* K_SOFTCAP */
    1,      /* K_Q8_ROUND */
    1,      /* K_RELAYOUT */
    1,      /* K_MOE_POST */
    INK_NT, /* K_MOE_GU_T */
    INK_NT, /* K_MOE_DOWN_T */
    INK_NT, /* K_MOE_SUM */
    1,      /* K_MVQ_P */
    1,      /* K_MVQ_S */
    INK_NT, /* K_RMSN */
    1,      /* K_ATTN_POST */
    1,      /* K_PROJ_P */
    1,      /* K_PROJ_S */
    INK_NT, /* K_KV1 */
    INK_MT, /* K_SUM_POST */
    1,      /* K_BF16_PACK */
    -1,     /* K_Q8_MMA */
    -1,     /* K_PROJ_MMA */
    -1,     /* K_MOE_GU_IQ4_MMA */
    -1,     /* K_MOE_GU_Q8_MMA */
    1,      /* K_MOE_SITU_PACK */
    -1,     /* K_MOE_DOWN_IQ4_MMA */
    -1,     /* K_MOE_DOWN_Q8_MMA */
    1,      /* K_MOE_REDUCE_POST */
    INK_OA, /* K_ATTN_ONLINE */
    INK_NT, /* K_CTRL_PACK_BF16 */
    -1,     /* K_CTRL_GATE_MMA */
    -1,     /* K_CTRL_OUT_MMA */
    1,      /* K_Q8_TO_IQ4_RELAYOUT */
    INK_NT, /* K_ARGMAX_S1 */
    INK_T,  /* K_ARGMAX_S2 */
    128,    /* K_TOPK_FILTER */
    128,    /* K_MOE_PLAN_NB */
    1,      /* K_MOE_REDUCE_POST_LOG */
    1,      /* K_CONV_REWIND_ALL */
    -1,     /* K_Q8_MMA_NB8_SK */
    1,      /* K_SK_REDUCE */
    -1,     /* K_PROJ_MMA_NB8_SK */
    1,      /* K_PROJ_SK_REDUCE */
    -1,     /* K_MOE_GU_IQ4_NB8 */
    -1,     /* K_MOE_DOWN_IQ4_NB8 */
    1,      /* K_BF16_TO_IQ4_RELAYOUT */
    1,      /* K_BF16_TO_IQ4_ROW */
    1,      /* K_F32T_TO_IQ4_ROW */
    -1,     /* K_IQ4_MMA_NB8_SK */
    INK_NT, /* K_DSPARK_MIX_NORM */
    INK_T,  /* K_DSPARK_KV_ABSORB */
    INK_NT, /* K_DSPARK_BLOCK_PREP */
    INK_NT, /* K_DSPARK_ADD_NORM_BF16 */
    INK_NT, /* K_DSPARK_QKV_ROPE */
    INK_NT, /* K_DSPARK_ATTN_SK */
    128,    /* K_DSPARK_ATTN_REDUCE */
    1,      /* K_DSPARK_SILU_MUL_BF16 */
    1,      /* K_DSPARK_MARKOV_CTX_PREP */
    INK_NT, /* K_DSPARK_MARKOV_STEP */
    INK_NT, /* K_DSPARK_FOLD_LOGITS_S1 */
    INK_NT, /* K_DSPARK_LOGITS_S2 */
    1,      /* K_KV_STORE_FP8 */
    INK_OA, /* K_ATTN_ONLINE_SK */
    128,    /* K_ATTN_SK_REDUCE */
    INK_NT, /* K_CTRL_RMS */
    INK_T,  /* K_CTRL_GATE_NB8_SK */
    INK_NT, /* K_KV_NB */
    1,      /* K_ATTN_POST_LOG */
    INK_NT, /* K_DVR_F32_NB8 */
    1,      /* K_PROJ_IQ4_P */
    -1,     /* K_PROJ_IQ4_MMA_NB8_SK */
    INK_NT, /* K_ABLATE_DIR */
    1,      /* K_MOE_SUM_DOWN */
    INK_NT, /* K_RMSN_BF16 */
    128,    /* K_RMSN_MXFP8 */
    128,    /* K_RMSN_NVFP4 */
    1,      /* K_REPACK_Q8_MXFP8 */
    1,      /* K_REPACK_IQ4_NVFP4 */
    128,    /* K_WB_MOE_DEDUP_128 */
    INK_NT, /* K_TOP2_S1 */
    INK_T,  /* K_TOP2_S2 */
    INK_NT, /* K_SK_REDUCE_ABLATE_POST */
    128,    /* K_SM120_MXFP8_PROJ_NB8_SK */
    128,    /* K_SM120_MXFP8_GEMM_NB8_SK */
    128,    /* K_SM120_NVFP4_MOE_GU_NB8 */
    64,     /* K_MOE_SITU_NVFP4_PACK */
    128,    /* K_SM120_NVFP4_MOE_DN_NB8 */
};

typedef struct {
    uint32_t pos_host;
    uint32_t argmax_host;
    uint32_t top2_host[4];
    uint32_t spec_argmax_host[32];
    uint32_t dspark_anc;
    uint32_t dspark_pos;
    uint32_t dspark_abs_pos;
    uint32_t dspark_toks[16];
    float    dspark_probs[16];
    uint32_t dspark_tree_toks[48];
    float    dspark_tree_probs[48];
    uint32_t dflash_meta[24];
    uint8_t  dflash_out_pkt[1024];
    uint32_t tree_desc_u32[64];
    uint32_t tree_path_u32[32];
    uint8_t  embd_stage[32 * 2304 * 4];
} InkCudaPinnedDma;

typedef struct {
    int64_t off;
    int64_t bytes;
} MtpSpan;

typedef struct {
    int is_swa, kv_cap;
    PcBuffer kv_k, kv_v;
    PcBuffer dflare_norm, input_ln, post_attn_ln, q_norm, k_norm, k_norm_ctx;
    PcBuffer qkv_q, qkv_d, o_q, o_d, gu_q, gu_d, dn_q, dn_d;
    PcBuffer kctx_q, kctx_d, vctx_q, vctx_d;
} CudaDsparkLayer;

typedef struct {
    int ready;
    int is_dflash;
    int df_nlayers, df_inter, df_block_size, df_swa_cap, df_full_cap, df_has_ref, df_has_tap_mix, df_mxfp8;
    int32_t df_tap_slots[5];
    int kv_fp8;
    float fuse_alpha[6][4];
    PcBuffer small_buf, weights_buf, scratch_buf;
    PcBuffer mask_embed, norm_w, mh_dflare_norm, mh_rnn_bias, rnn_w_step, inv_freq;
    PcBuffer rnn_ctx_q, rnn_ctx_d, mw1_q, mw1_d, fold_q, fold_d, fold_b;
    PcBuffer fc_q, fc_d, kvctx_q, kvctx_d, hidden_norm, kn_ctx_all;
    PcBuffer kv_k_all, kv_v_all, taps_cat_f32, taps_cat_bf16, act_mx, act_sc;
    PcBuffer clamp_embs, dev_meta, prev_cb_bf16, fold_w_bf16, lm_swz_q, lm_swz_d;
    CudaDsparkLayer layers[5];
    PcBuffer taps, last_taps, ctx_bf16, ctx_k_f32, ctx_v_f32;
    PcBuffer anchor_emb, f_rnn_bf16, res, x_bf16, qkv_f32, attn_bf16, tmp_f32;
    PcBuffer q_rot, k_rot, v_blk, attn_sk_o, attn_sk_ms;
    PcBuffer gu_f32, mlp_bf16, markov_in_bf16, rnn_ctx;
    PcBuffer rnn_state, rnn_state2, rnn_latent, base_logits;
    PcBuffer s1_m, s1_i, s1_s, draft_toks, draft_probs, tree_toks, tree_probs, dev_pos;
    int32_t  last_tree_toks[48];
    float    last_tree_probs[48];
    int      has_tree_cands;
    uint32_t pos_host;
    PcGraph  draft_graph[16];
    PcGraph  absorb_graph[33][33];
    int pos, pending_pos0, pending_nb, pending_got;
    int skip_countdown, skip_mult, req_rounds, req_disabled;
    float ema_acc, util_ema;
    double b1_ema_s, last_draft_s, last_verify_s, draft_gpu_s;
    uint64_t rounds, drafted, accepted;
} CudaDspark;

/* One layer's experts on the device. cap == n_expert means every expert is
   resident in file order and ids need no translation. */
typedef struct {
    int      cap;
    uint32_t gu_type, dn_type;            /* device type (may be IQ4_NL quantized on-load from Q8_0 to fit 16 GB VRAM) */
    size_t   src_gu_bytes, src_dn_bytes;  /* one expert's raw GGUF bytes */
    size_t   gu_bytes, dn_bytes;          /* one expert's device gate_up and down blocks */
    PcBuffer gu, dn;                      /* cap experts each */
    int16_t  slot_of[INK_MAX_EXPERTS];    /* expert -> slot, or -1 */
    int16_t  expert_in[INK_MAX_EXPERTS];  /* slot -> expert, or -1 */
    uint64_t used[INK_MAX_EXPERTS];       /* slot -> tick of its last use */
    float    liking[INK_MAX_EXPERTS];     /* expert -> running mean of the router's logit for it */
    int      liking_set;
} ExpertCache;

struct InkSession {
    InkGGUF gguf;
    InkLora lora;
    int lora_loaded;
    char active_lora_id[128];
    char active_lora_path[512];
    float active_lora_scale;
    int cur_embd_preloaded;
    int has_ablate;
    int ablate_has_emb;
    uint8_t ablate_has_layer[32];
    float *ablate_emb_dir;
    PcBuffer ablate_dirs;
    int ablate_dirs_in_weights;
    int embd_is_f32;
    PsMultiSlotGraphBucket slot_graph_bucket;
    int use_sm120_pdl;
    int sm120_tc_ready;
    int mxfp8_attn_enabled;
    int nvfp4_moe_enabled;
    uint64_t l2_pinned_bytes;
    uint64_t l2_persist_limit_bytes;
    uint64_t l2_hot_bytes;
    PcKernel k_sm120_nvfp4_quant;
    PcKernel k_sm120_mxfp8_quant;
    PcKernel k_sm120_nvfp4_gemm_32;
    PcKernel k_sm120_mxfp8_gemm_32;
    PcKernel k_sm120_fa4_gqa;
    PcKernel k_tc_ctrl_sk_reduce_bf16;
    PcKernel k_tc_dvr_f32_nb16;
    PcKernel k_tc_ctrl_gate_nb16_sk;
    PcKernel k_tc_ctrl_out_mma;
    PcKernel k_tc_copy_f32;
    PcKernel k_tc_attn_post_nb16;
    PcKernel k_tc_moe_reduce_post_nb16;
    PcKernel k_tc_spec_argmax_s1;
    PcKernel k_tc_spec_argmax_s2;
    PcKernel k_tc_router_wb_dedup_128;
    PcKernel k_tc_mix_ctrl_rms;
    PcKernel k_tc120_attn_sk_reduce_mxfp8;
    PcKernel k_tc120_mix_rmsn_mxfp8;
    PcKernel k_tc120_mix_rmsn_nvfp4;
    PcKernel k_tc_pass_boundary_copy;
    PcKernel k_tc_softcap_spec_argmax_s1;
    PcKernel k_tc120_coop_attn_qkv_nb16;
    PcKernel k_tc120_coop_o_moe_nb16;
    PcKernel k_tc_coop_dspark_markov_chain;
    PcKernel k_tc120_nvfp4_moe_gu_situ_nb16;
    PcKernel k_tc120_mxfp8_moe_gu_situ_nb16;
    PcKernel k_tc120_mxfp8_moe_dn_nb16;
    PcKernel k_tc_ctrl_gate_bf16w_nb16_sk;
    PcKernel k_tc_ctrl_out_bf16w_mma;
    PcKernel k_tc_mix_msg_attn_ctrl_rms;
    PcKernel k_tc_kv_nb32;
    PcKernel k_tc_conv_rewind_all_32;
    PcKernel k_tc120_nvfp4_moe_gu_situ_32_nb16;
    PcKernel k_tc120_nvfp4_moe_dn_32_nb16;
    PcKernel k_tc120_mxfp8_proj_32_nb16;
    PcKernel k_tc120_mxfp8_swizzle_16;
    PcKernel k_tc120_mxfp8_proj_swz_16_nb16;
    PcKernel k_tc120_mxfp8_gemm_swz_16_sk;
    PcKernel k_tc120_nvfp4_swizzle_16;
    PcKernel k_tc120_nvfp4_moe_gu_situ_swz_nb16;
    PcKernel k_tc120_nvfp4_moe_dn_swz_16_nb16;
    PcKernel k_tc_sk_reduce_dot_nb32;
    PcKernel k_tc_attn_post_ablate_nb32;
    PcKernel k_tc_mix_rmsn_q8_1;
    PcKernel k_tc_rmsn_q8_1;
    PcKernel k_tc_attn_sk_reduce_q8_1;
    PcKernel k_tc_q8_proj_dp4a_nb16;
    PcKernel k_tc_q8_gemm_dp4a_nb16_sk;
    PcKernel k_tc_moe_gu_situ_dp4a_nb16;
    PcKernel k_tc_moe_dn_dp4a_nb16;
    PcKernel k_tc_bf16_to_q8_1;
    PcKernel k_tc_attn_online_q8_1;
    PcKernel k_tc_router_par_128;
    PcKernel k_tc_moe_dedup_128;
    PcKernel k_tc_attn_post_par;
    PcKernel k_tc_moe_reduce_post_par;
    PcKernel k_tc_moe_gu_situ_s8mma_nb16;
    PcKernel k_tc_moe_dn_s8mma_nb16;
    PcKernel k_tc_q8_proj_s8mma_nb16;
    PcKernel k_tc_q8_gemm_s8mma_nb16;
    PcKernel k_tc_attn_gqa3_sk;
    PcKernel k_tc120_mxfp8_moe_gu_situ_swz_nb16;
    PcKernel k_tc120_mxfp8_moe_dn_swz_16_nb16;
    PcKernel k_tc120_attn_post_ffn_prep_b1;
    PcKernel k_tc120_rmsn_mxfp8_pdl;
    PcKernel k_tc120_rmsn_nvfp4_pdl;
    PcKernel k_tc_softcap_top2_s1;
    PcKernel k_tc_top2_s2;
    PcKernel k_tc_tree_conv_commit_32;
    PcKernel k_tc_tree_kv_compact_all;
    PcKernel k_tc_tree_taps_compact;
    PcKernel k_tc_dspark_markov_step;
    PcKernel k_tc_dspark_fold_topk3_s1;
    PcKernel k_tc_dspark_logits_topk3_s2;
    PcKernel k_tc_dflash_taps_unit_norm;
    PcKernel k_tc_dflash_rmsn_act;
    PcKernel k_tc_dflash_mix4_rmsn_act;
    PcKernel k_tc_dflash_kv_absorb_nl;
    PcKernel k_tc_dflash_block_prep_nb16;
    PcKernel k_tc_dflash_qkv_rope_nb16;
    PcKernel k_tc_dflash_attn_sk_nb16;
    PcKernel k_tc_dflash_attn_reduce_nb16;
    PcKernel k_tc_dflash_silu_act_nb16;
    PcKernel k_tc_dflash_add_res;
    PcKernel k_tc_dflash_refiner_ctx_prep;
    PcKernel k_tc_dflash_topk_s1;
    PcKernel k_tc_dflash_refiner_chain;
    PcKernel k_tc_dflash_gru_step;
    PcKernel k_tc_dflash_logits_s2;
    PcKernel k_tc120_bf16_to_mxfp8_swz16;
    PcKernel k_tc_f32t_to_bf16_row;
    uint64_t dflash_rounds;
    uint64_t dflash_drafted;
    uint64_t dflash_accepted;
    int dp4a_q8_ready;
    int mxfp8_attn_swz;
    int nvfp4_moe_swz;
    int mxfp8_moe_swz;
    int rc10c_exec_mode;
    int topk_gpu_dirty;
    PcBuffer coop_bar;
    PcBuffer coop_ldesc;
    PcBuffer ctrl_bf16_dev;
    size_t   ctrl_bf16_words;
    int64_t  ctrl_bf16_down[32][4];
    int64_t  ctrl_bf16_gain[32][4];
    int64_t  ctrl_bf16_forget[32][4];
    int ctrl_bf16_ready;
    int mxfp8_moe_enabled;
    int msg_attn_prefused;
    int coop_megagraph_ready;
    int coop_ctas;
    int coop_dspark_ctas;
    PcModule module;
    PcKernel kernels[K_COUNT];
    PcStream stream;
    int device_open;

    /* Weights on the device. */
    PcBuffer weights;                                /* every resident tensor, packed */
    PcBuffer stage;                                  /* GGUF-order blocks on their way to device order */
    size_t stage_bytes;
    PcBuffer layer_dev[32][sizeof(InkLayerTensors) / sizeof(InkTensor)];
    PcBuffer out_res_query_dev, out_norm_dev, output_dev, output_mxfp8_dev, tok_norm_dev;
    PcBuffer embd_row;                               /* the batch's token_embd rows, uploaded each batch */
    int batch;                                       /* tokens a batch holds: scratch is [batch, width] */
    ExpertCache experts[32];
    int streaming;                                   /* some layer's cap < n_expert */
    uint64_t tick, expert_hits, expert_misses, expert_upload_bytes;
    double queue_seconds;                            /* time spent queueing work, before the last wait of each call */

    /* Scratch activations (f32 unless noted), each [batch, width]. The
       block and message stacks are [stack, batch, n_embd]. */
    PcBuffer cur, prelude, bank_out;
    PcBuffer blocks, prelude_blk, bank_blk;          /* [INK_MAX_BLOCKS * n_embd] */
    PcBuffer messages;                               /* [4][batch][n_embd] */
    PcBuffer inp3, inp3b;                            /* a layer's Q, K and V inputs: [3][batch][n_embd] */
    PcBuffer norm_b2;
    PcBuffer ctrl_gate;                              /* [3][batch][gate_rank] */
    size_t weights_bytes;
    PcBuffer proj;                                   /* the projections' outputs; the eight below are places in it */
    PcBuffer q_buf, k_raw, v_raw, r_buf, kdyn_buf, vdyn_buf, sinks_buf, gate_buf;
    PcBuffer k_buf, v_buf;
    size_t proj_floats;
    /* The fused projection launch (ink_proj_p, ink_proj_s): a layer's list of
       matrices, [0] when Q, K and V share one input and [1] when each has
       its own. n_mats == 0: the layer's matrices go one at a time. */
    PcBuffer proj_desc;
    struct { int n_mats, is_iq4, is_mxfp8; int64_t items, rows, rtiles; } proj_list[32][2];
    PcBuffer attn_scores, attn_out, o_raw, norm_buf;
    PcBuffer attn_sk_o, attn_sk_ms, ctrl_inv;
    int kv_fp8;
    int output_iq4;
    int output_mxfp8;
    int fast_q4;
    PcBuffer router_logits;
    PcBuffer moe_ids;                                /* [batch, n_expert_used] u32, expert ids from the router */
    PcBuffer moe_slots;                              /* [batch, n_expert_used] u32, cache slots of those experts */
    PcBuffer moe_wts, moe_hid, moe_out;
    PcBuffer x_bf16;                                 /* packed BF16 / MXFP8 / NVFP4 activations */
    PcBuffer x_act_sc;                               /* block scales for MXFP8 / NVFP4 activations */
    PcBuffer moe_gu_out, moe_hid_bf16, moe_down_out; /* grouped MoE Tensor Core prefill buffers */
    PcBuffer moe_hid_sc;                             /* NVFP4 hidden scales */
    PcBuffer moe_tasks;                              /* grouped MoE task descriptors (slot/base/cnt/tok/pair) */
    size_t x_bf16_words, moe_tasks_words;
    int ffn_act_prequant;                            /* 1 when ffn_norm already packed s->x_bf16 (+ s->x_act_sc) */
    int ctrl_rms_precomputed;                        /* 1 when ink_tc_mix_ctrl_rms already wrote s->ctrl_inv */
    int moe_tasks_preplanned;                        /* 1 when ink_tc_router_wb_dedup_128 already planned s->moe_tasks */
    int max_verify_nb;                               /* 32 when s->batch >= 32, 16 when >= 16, else 8 */
    int s8mma_min_np;                                /* min np for QKV/O INT8 Tensor Core s8mma (default 4) */
    int s8mma_moe_min_np;                            /* min np for MoE INT8 Tensor Core s8mma (default 4) */
    int spec_log_cap;                                /* 32 when k_tc_kv_nb32 & k_tc_conv_rewind_all_32 loaded, else 16 */
    PcBuffer mv_part;                                /* one token's matvec shares: [blocks, rows] */
    size_t mv_part_floats;
    PcBuffer gu_part, dn_part;                       /* one token's table-kernel shares */
    int no_tables;                                   /* INK_NO_TABLES: IQ4_NL experts through the direct kernels */
    int no_mma;                                      /* INK_NO_MMA: disable Tensor Core prefill */
    int no_graph;                                    /* INK_NO_GRAPH: disable CUDA Graph decode */
    int capturing;                                   /* inside pc_capture_begin..end: kernels read pos from dev_pos */
    int use_online_attn;                             /* single-pass online-softmax attention (zero attn_scores) */
    uint32_t *moe_tasks_host;                        /* host staging buffer for grouped MoE descriptors */
    PcBuffer dev_pos;                                /* [1] u32, device-side token position for graph replay */
    uint32_t pos_host;                               /* stable host storage for dev_pos upload */
    PcGraph  decode_graph[2];                        /* full-step resident decode graphs [compute_logits] */
    PcGraph  varloop_fast_graph;                     /* K=min_loops (2) fast decode graph for varloop */
    PcGraph  verify_graph[33];                       /* full-step resident speculative verify graphs [nb = 2..32] */
    PcGraph  tree_verify_graph[33];                  /* full-step resident tree verify graphs [nb = 2..32] */
    PcGraph  stream_seg[INK_MAX_SLOTS];              /* streaming decode graphs between expert syncs */
    PcGraph  stream_tail[2];                         /* streaming decode final MoE + optional logits [compute_logits] */
    int      seg_ip[INK_MAX_SLOTS];                  /* physical layer ip for each streaming segment */
    int      stream_segs_ready;
    int      last_il, last_ip, final_n_blocks;
    PcBuffer logits;
    PcBuffer argmax_vals, argmax_ids, argmax_out;    /* [128] f32, [128] u32, [1] u32 GPU top-2 / argmax */
    PcBuffer argmax_vals_64, top2_out;               /* [64] f32 max-per-CTA, [4] u32 (id1, id2, bits1, bits2) */
    PcBuffer topk_cnt, topk_ids, topk_vals;          /* [256] u32, [256*16] u32, [256*16] f32 sparse GPU top-k */
    uint32_t argmax_host;
    uint32_t top2_host[4];
    uint32_t topk_cnt_host[256];
    uint32_t topk_ids_host[256 * 16];
    float    topk_vals_host[256 * 16];
    int      argmax_valid;
    int      top2_valid;
    int      topk_host_valid;
    int      spec_topk_ready;
    int      spec_topk_host_valid;
    int      logits_host_valid;
    int      hidden_host_valid;
    InkCudaPinnedDma *dma;

    /* RC-10: Margin/entropy-gated varloop + lossless 3-loop target verification + 0.010 us AST N-gram + CUDA Graph stats. */
    int      varloop_enabled;
    int      varloop_lossless;
    int      varloop_min_loops;
    int      varloop_max_loops;
    float    varloop_tau_margin;
    float    varloop_max_entropy;
    float    varloop_util_ema;
    PcBuffer varloop_conv_bak;
    uint64_t varloop_fast_steps;
    uint64_t varloop_full_steps;
    uint64_t varloop_drafted;
    uint64_t varloop_accepted;
    uint64_t graph_captures;
    uint64_t graph_replays;
    uint64_t graph_recapture_stalls;
    uint64_t *ngram_keys;
    uint32_t *ngram_refs;
    int      ngram_indexed_len;
    int32_t *ws_toks;
    int      ws_len;
    int      ws_cap;
    int32_t *req_ws_toks;
    int      req_ws_len;
    int      req_ws_cap;
    int32_t *eff_ws_toks;
    int      eff_ws_len;
    int      eff_ws_cap;
    char     ws_root_dir[1024];
    int64_t  workspace_index_bytes;
    uint64_t zdr_ngram_wipes;
    uint64_t ngram_proposals;
    uint64_t ngram_drafted;

    /* Stage C3A: CUDA Graph speculative verification (nb = 2..8) + GPU shortconv rewind + PLD/Prediction/SessHist. */
    int      can_verify_nb;
    int      spec_recording;                         /* inside verify_graph capture: log raw conv inputs */
    PcBuffer spec_conv_bak;                          /* [conv_all_elems] f32 pre-batch conv snapshot */
    PcBuffer spec_raw_log;                           /* [n_slots * spec_log_cap * (2*n_kv + 2*d)] f32 raw conv inputs */
    size_t   spec_raw_log_elems;
    PcBuffer spec_logits;                            /* [32 * n_vocab] f32 */
    PcBuffer spec_hidden;                            /* [32 * d] f32 */
    PcBuffer spec_argmax_out;                        /* [32] u32 */
    PcBuffer spec_topk_cnt;                          /* [32 * 256] u32 */
    PcBuffer spec_topk_ids;                          /* [32 * 256 * 16] u32 */
    PcBuffer spec_topk_vals;                         /* [32 * 256 * 16] f32 */
    uint32_t spec_argmax_host[32];
    uint32_t spec_topk_cnt_host[32 * 256];
    uint32_t spec_topk_ids_host[32 * 256 * 16];
    float    spec_topk_vals_host[32 * 256 * 16];
    int32_t  spec_q[32];
    int      spec_slot_map[32];
    int      spec_head;
    int      spec_tail;
    int      spec_active_idx;                        /* >= 0: active logits/hidden live in spec_logits/spec_hidden[idx] */
    int      conv_pending_nb;                        /* total tokens run in last verify batch */
    int      conv_pending_n;                         /* how many of those tokens have been consumed */
    int      conv_pending_tree;
    int      conv_pending_pos0;
    int32_t  conv_pending_path[32];
    int      dspark_pending_tree;
    int32_t  dspark_pending_path[32];
    InkTreeDesc cur_tree;
    PcBuffer tree_desc_buf;
    PcBuffer tree_path_buf;
    PcBuffer tree_kv_ptrs;
    int      tree_active;
    uint64_t tree_rounds;
    uint64_t tree_nodes_verified;
    uint64_t tree_accepted;
    int32_t *tok_hist;                               /* [max_ctx] prompt + generated tokens for PLD */
    int      tok_hist_len;
    int32_t *pred_toks;                              /* optional OpenAI prediction token buffer */
    int      pred_len;
    int      pred_cap;
    int32_t *sess_hist;                              /* cross-turn output history ring buffer (SuffixDecoding-lite) */
    int      sess_hist_len;
    int      sess_hist_cap;
    float    pld_ema2, pld_ema3;
    uint64_t spec_rounds, spec_drafted, spec_accepted;
    CudaDspark dspark;

    PcBuffer dummy_f32;
    PcBuffer oracle_x;                               /* INK_ORACLE_Q8: a matvec input rounded as ggml rounds it */
    int oracle_q8;

    /* Per logical slot: recurrent shortconv state and KV cache (f16). */
    int n_slots;
    int max_ctx;
    InkMemoryBudget budget;
    int kv_cap[INK_MAX_SLOTS];
    PcBuffer kv_k[INK_MAX_SLOTS], kv_v[INK_MAX_SLOTS];
    PcBuffer conv_all;                               /* single contiguous [n_slots * (2*n_kv + 2*d) * 3] f32 */
    size_t   conv_all_elems;
    PcBuffer conv_k[INK_MAX_SLOTS], conv_v[INK_MAX_SLOTS], conv_ao[INK_MAX_SLOTS], conv_fo[INK_MAX_SLOTS];

    /* Host copies of what the engine contract returns by pointer. */
    float *logits_host;
    float *hidden_host;
    float *zeros;                                    /* the largest shortconv state, all zero */

    int pos;
    int max_pos_written;
    int swa_cap_min;
    int swa_valid_from;
    int dspark_live_len;
    int dspark_swa_valid_from;
    int32_t *live_tokens;
    int live_len;
    uint64_t snap_clock;
    struct {
        int valid;
        int pos;
        int has_logits;
        int has_dspark;
        int on_gpu;
        int pinned;
        uint64_t last_used;
        uint64_t salt_id;
        int64_t  expires_at_ms;
        int32_t *tokens;
        float   *conv_state;
        PcBuffer conv_dev;
        float   *logits;
        uint8_t *swa_kv;
        int      swa_win;
        float   *dspark_last_taps;
        PcBuffer dspark_taps_dev;
        uint8_t *dspark_swa_kv;
        int      dspark_swa_win;
    } snaps[INK_MAX_SNAPS];
    uint64_t cur_salt_id;
    uint64_t live_salt_id;
    int64_t  cur_now_ms;
    int64_t  cache_ttl_ms;
    int      zdr_mode;
    double total_gpu_seconds;
    int total_steps;
    int profile;
    double prof_seconds[K_COUNT];
    uint64_t prof_calls[K_COUNT];
    double prof_stream_seconds;
    struct { uint32_t type; int64_t rows, cols; double seconds; uint64_t calls; } prof_mv[24];
    /* Opt-in low-overhead tensor probe telemetry (0 overhead when telemetry_enabled == 0). */
    int telemetry_enabled;
    int telemetry_stride;
    int telemetry_has_sample;
    int is_slot_clone;
    int telemetry_next_moe_slot;
    int telemetry_probe_valid;
    int telemetry_probe_moe_slot;
    int telemetry_probe_moe_pass;
    int telemetry_probe_pos;
    int telem_cap_active;
    int telem_cap_exec_slot;
    int telem_cap_target_moe_slot;
    double telem_verify_gpu_s;
    PcEvent telem_ev[8];
    uint32_t *telem_moe_ids_host;
    float    *telem_moe_wts_host;
    float    *telem_res_host;
    InkTelemetrySample last_telemetry;
    char error[512];
};

const char *ink_backend_name(const InkSession *s) { (void)s; return "psionic-cuda"; }

static PcArg a_int(int64_t v) { return (PcArg){.kind = PC_ARG_INT, .i = v}; }
static PcArg a_f32(float v)   { return (PcArg){.kind = PC_ARG_F32, .f = v}; }
static PcArg a_view(PcBuffer b, int64_t byte_off, int64_t elem_count) {
    return (PcArg){.kind = PC_ARG_VIEW, .data = b + (uint64_t)byte_off, .count = elem_count};
}
static PcArg a_f32v(PcBuffer b, int64_t first_elem, int64_t count) { return a_view(b, first_elem * 4, count); }
static PcArg a_u16v(PcBuffer b, int64_t first_elem, int64_t count) { return a_view(b, first_elem * 2, count); }
static PcArg a_u32v(PcBuffer b, int64_t first_elem, int64_t count) { return a_view(b, first_elem * 4, count); }

/* Where a resident tensor lives on the device. */
static PcBuffer tensor_dev(const InkSession *s, const InkTensor *t) {
    const InkTensor *first = (const InkTensor *)&s->gguf.layers[0];
    const InkTensor *end = first + 32 * INK_LAYER_TENSORS;
    if (t >= first && t < end) {
        size_t i = (size_t)(t - first);
        return s->layer_dev[i / (size_t)INK_LAYER_TENSORS][i % (size_t)INK_LAYER_TENSORS];
    }
    if (t == &s->gguf.out_res_query) return s->out_res_query_dev;
    if (t == &s->gguf.out_norm) return s->out_norm_dev;
    if (t == &s->gguf.output) return s->output_dev;
    if (t == &s->gguf.tok_norm) return s->tok_norm_dev;
    return 0;
}
static PcArg a_tensor_f32(const InkSession *s, const InkTensor *t) {
    return a_view(tensor_dev(s, t), 0, (int64_t)(t->nbytes / 4));
}

static int call_k(InkSession *s, int k, int64_t items, int count, const PcArg *args) {
    double began = s->profile ? pc_seconds() : 0.0;
    PcStatus st;
    if (k == K_COPY && count == 3 && items > 0 && s->k_tc_copy_f32) {
        int64_t g = (items + 1023) / 1024;
        if (s->use_sm120_pdl) {
            st = ps_cuda_launch_groups_pdl(s->k_tc_copy_f32, g, 256, args, 3, s->stream, 1);
            if (st == PC_OK) s->slot_graph_bucket.pdl_launches++;
        } else {
            st = pc_launch_groups(s->k_tc_copy_f32, g, 256, args, 3, s->stream);
        }
    } else if (k == K_RMSN_MXFP8 && count == 14 && items > 0 && s->k_tc120_rmsn_mxfp8_pdl && !s->profile && args[0].i <= 2304) {
        if (s->use_sm120_pdl) {
            st = ps_cuda_launch_groups_pdl(s->k_tc120_rmsn_mxfp8_pdl, items, 256, args, 14, s->stream, 1);
            if (st == PC_OK) s->slot_graph_bucket.pdl_launches++;
        } else {
            st = pc_launch_groups(s->k_tc120_rmsn_mxfp8_pdl, items, 256, args, 14, s->stream);
        }
    } else if (k == K_RMSN_NVFP4 && count == 10 && items > 0 && s->k_tc120_rmsn_nvfp4_pdl && !s->profile && args[0].i <= 2304) {
        if (s->use_sm120_pdl) {
            st = ps_cuda_launch_groups_pdl(s->k_tc120_rmsn_nvfp4_pdl, items, 256, args, 10, s->stream, 1);
            if (st == PC_OK) s->slot_graph_bucket.pdl_launches++;
        } else {
            st = pc_launch_groups(s->k_tc120_rmsn_nvfp4_pdl, items, 256, args, 10, s->stream);
        }
    } else if (k_threads[k] > 1) {
        if (s->use_sm120_pdl) {
            st = ps_cuda_launch_groups_pdl(s->kernels[k], items, k_threads[k], args, count, s->stream, 1);
            if (st == PC_OK) s->slot_graph_bucket.pdl_launches++;
        } else {
            st = pc_launch_groups(s->kernels[k], items, k_threads[k], args, count, s->stream);
        }
    } else if (k_threads[k] < 0) {
        st = pc_launch_warps(s->kernels[k], items, 128, args, count, s->stream);
    } else {
        st = pc_launch(s->kernels[k], items, 256, args, count, s->stream);
    }
    if (st == PC_OK && s->profile) {
        st = pc_sync_stream(s->stream);
        s->prof_seconds[k] += pc_seconds() - began;
        s->prof_calls[k]++;
    }
    if (st != PC_OK) {
        snprintf(s->error, sizeof s->error, "kernel %s: %s", k_names[k], pc_log());
        return 1;
    }
    return 0;
}

#define CALL(s, k, items, ...) do { \
    PcArg _args[] = { __VA_ARGS__ }; \
    if (call_k((s), (k), (items), (int)(sizeof _args / sizeof _args[0]), _args) != 0) return 1; \
} while (0)

static int host_fail(InkSession *s, const char *what) {
    snprintf(s->error, sizeof s->error, "%s: %s", what, pc_log());
    return 1;
}

/* 32-bit words of codes in a 32-value block: Q8_0 has 32 bytes, IQ4_NL 16. */
static int64_t quant_words(uint32_t type) { return type == INK_GGML_Q8_0 ? 8 : 4; }

static uint16_t cuda_f32_to_f16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t m = u & 0x7FFFFFu;
    if (e == 128) return (uint16_t)(s | 0x7C00u | (m ? 1u : 0u));
    if (e > 15) return (uint16_t)(s | 0x7BFFu);
    if (e < -24) return (uint16_t)s;
    if (e < -14) {
        m |= 0x800000u;
        uint32_t sh = (uint32_t)(-14 - e);
        return (uint16_t)(s | ((m >> (sh + 13)) & 0x3FFu));
    }
    uint32_t m10 = (m + 0x1000u) >> 13;
    if (m10 == 0x400u) { m10 = 0; e++; if (e > 15) return (uint16_t)(s | 0x7BFFu); }
    return (uint16_t)(s | ((uint32_t)(e + 15) << 10) | m10);
}

static float cuda_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = (float)m * (1.0f / 16777216.0f);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float out; memcpy(&out, &u, 4); return out;
}

static size_t cuda_ggml_row_bytes(uint32_t type, int64_t cols) {
    int64_t be = ink_ggml_block_elems(type), bb = ink_ggml_block_bytes(type);
    return (be > 0 && bb > 0) ? (size_t)((cols / be) * bb) : 0;
}

/* ---- Rows of a tensor converted on several CPU threads. ----
   A GGUF in a type the kernels do not read (Q4_K, IQ3_S, IQ2_S, ...) is
   converted row by row at load. The rows are independent, and one thread took
   168 s for the 3072 expert matrices of an IQ2_M file, so they are split over
   the CPU's threads. INK_LOAD_THREADS sets the count (1 turns it off). */
typedef void (*RowsFn)(void *ctx, int64_t r0, int64_t r1, float *tmp);
typedef struct { RowsFn fn; void *ctx; int64_t r0, r1, cols; int failed; } RowsJob;

static void rows_job_run(RowsJob *j) {
    float *tmp = (float *)malloc((size_t)(j->cols > 0 ? j->cols : 1) * sizeof(float));
    if (!tmp) { j->failed = 1; return; }
    j->fn(j->ctx, j->r0, j->r1, tmp);
    free(tmp);
}

#ifdef _WIN32
#include <windows.h>
static DWORD WINAPI rows_job_thread(LPVOID p) { rows_job_run((RowsJob *)p); return 0; }
static int rows_cpu_count(void) { SYSTEM_INFO si; GetSystemInfo(&si); return (int)si.dwNumberOfProcessors; }
#else
#include <pthread.h>
#include <unistd.h>
static void *rows_job_thread(void *p) { rows_job_run((RowsJob *)p); return NULL; }
static int rows_cpu_count(void) { long n = sysconf(_SC_NPROCESSORS_ONLN); return n > 0 ? (int)n : 1; }
#endif

#define ROWS_MAX_THREADS 32
static int rows_thread_count(void) {
    static int cached = 0;
    if (cached > 0) return cached;
    int n = rows_cpu_count();
    const char *e = getenv("INK_LOAD_THREADS");
    if (e && e[0]) n = atoi(e);
    if (n < 1) n = 1;
    if (n > ROWS_MAX_THREADS) n = ROWS_MAX_THREADS;
    cached = n;
    return n;
}

/* fn(ctx, r0, r1, tmp) over [0, rows) in contiguous ranges; tmp holds cols
   floats and belongs to the calling thread. 0 on success, 1 when out of memory. */
static int rows_parallel(RowsFn fn, void *ctx, int64_t rows, int64_t cols) {
    int nt = rows_thread_count();
    if (rows < 64) nt = 1;
    if ((int64_t)nt > rows / 16) nt = (int)(rows / 16 > 0 ? rows / 16 : 1);
    RowsJob jobs[ROWS_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].fn = fn; jobs[t].ctx = ctx; jobs[t].cols = cols; jobs[t].failed = 0;
        jobs[t].r0 = rows * t / nt; jobs[t].r1 = rows * (t + 1) / nt;
    }
#ifdef _WIN32
    HANDLE th[ROWS_MAX_THREADS];
    for (int t = 1; t < nt; t++) th[t] = CreateThread(NULL, 0, rows_job_thread, &jobs[t], 0, NULL);
    rows_job_run(&jobs[0]);
    for (int t = 1; t < nt; t++) {
        if (th[t]) { WaitForSingleObject(th[t], INFINITE); CloseHandle(th[t]); }
        else rows_job_run(&jobs[t]);
    }
#else
    pthread_t th[ROWS_MAX_THREADS];
    int started[ROWS_MAX_THREADS];
    for (int t = 1; t < nt; t++) started[t] = pthread_create(&th[t], NULL, rows_job_thread, &jobs[t]) == 0;
    rows_job_run(&jobs[0]);
    for (int t = 1; t < nt; t++) {
        if (started[t]) pthread_join(th[t], NULL);
        else rows_job_run(&jobs[t]);
    }
#endif
    for (int t = 0; t < nt; t++) if (jobs[t].failed) return 1;
    return 0;
}

typedef struct { uint32_t src_type; const uint8_t *src; size_t src_rb; uint8_t *dst; size_t dst_rb; int64_t cols, nblk; float *out; } RepackCtx;

static void repack_q8_rows(void *raw, int64_t r0, int64_t r1, float *tmp) {
    RepackCtx *x = (RepackCtx *)raw;
    uint32_t src_type = x->src_type; const uint8_t *src = x->src; size_t src_rb = x->src_rb, dst_rb = x->dst_rb;
    uint8_t *dst = x->dst; int64_t cols = x->cols, nblk = x->nblk;
    for (int64_t r = r0; r < r1; r++) {
        ink_ggml_dequant_row(src_type, src + (size_t)r * src_rb, tmp, cols);
        uint8_t *orow = dst + (size_t)r * dst_rb;
        for (int64_t b = 0; b < nblk; b++) {
            const float *fb = tmp + b * 32;
            uint8_t *ob = orow + (size_t)b * 34;
            float max_a = 0.0f;
            for (int i = 0; i < 32; i++) { float a = fabsf(fb[i]); if (a > max_a) max_a = a; }
            float d8 = (max_a > 0.0f) ? (max_a / 127.0f) : 0.0f;
            uint16_t d8u = cuda_f32_to_f16(d8);
            memcpy(ob, &d8u, 2);
            float d8f = cuda_f16_to_f32(d8u);
            float inv = (d8f != 0.0f) ? (1.0f / d8f) : 0.0f;
            int8_t *qs = (int8_t *)(ob + 2);
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(fb[i] * inv);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                qs[i] = (int8_t)q;
            }
        }
    }
}

static uint8_t *ggml_repack_to_q8_0(uint32_t src_type, const uint8_t *src, int64_t rows, int64_t cols) {
    RepackCtx x = { .src_type = src_type, .src = src, .src_rb = cuda_ggml_row_bytes(src_type, cols), .cols = cols, .nblk = cols / 32 };
    x.dst_rb = (size_t)x.nblk * 34;
    x.dst = (uint8_t *)malloc((size_t)rows * x.dst_rb);
    if (!x.dst) return NULL;
    if (rows_parallel(repack_q8_rows, &x, rows, cols)) { free(x.dst); return NULL; }
    return x.dst;
}

static void repack_iq4_rows(void *raw, int64_t r0, int64_t r1, float *tmp) {
    static const int8_t kvals[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    RepackCtx *x = (RepackCtx *)raw;
    uint32_t src_type = x->src_type; const uint8_t *src = x->src; size_t src_rb = x->src_rb, dst_rb = x->dst_rb;
    uint8_t *dst = x->dst; int64_t cols = x->cols, nblk = x->nblk;
    for (int64_t r = r0; r < r1; r++) {
        ink_ggml_dequant_row(src_type, src + (size_t)r * src_rb, tmp, cols);
        uint8_t *orow = dst + (size_t)r * dst_rb;
        for (int64_t b = 0; b < nblk; b++) {
            const float *fb = tmp + b * 32;
            uint8_t *ob = orow + (size_t)b * 18;
            float max_a = 0.0f, max_v = 0.0f;
            for (int i = 0; i < 32; i++) { float a = fabsf(fb[i]); if (a > max_a) { max_a = a; max_v = fb[i]; } }
            float d4 = (max_a > 0.0f) ? (max_v / -127.0f) : 0.0f;
            uint16_t d4u = cuda_f32_to_f16(d4);
            memcpy(ob, &d4u, 2);
            float d4f = cuda_f16_to_f32(d4u);
            float inv = (d4f != 0.0f) ? (1.0f / d4f) : 0.0f;
            for (int j = 0; j < 16; j++) {
                float v0 = fb[j] * inv, v1 = fb[j + 16] * inv;
                int b0 = 0, b1 = 0;
                float e0 = fabsf(v0 - (float)kvals[0]), e1 = fabsf(v1 - (float)kvals[0]);
                for (int q = 1; q < 16; q++) {
                    float d0 = fabsf(v0 - (float)kvals[q]); if (d0 < e0) { e0 = d0; b0 = q; }
                    float d1 = fabsf(v1 - (float)kvals[q]); if (d1 < e1) { e1 = d1; b1 = q; }
                }
                ob[2 + j] = (uint8_t)(b0 | (b1 << 4));
            }
        }
    }
}

static uint8_t *ggml_repack_to_iq4_nl(uint32_t src_type, const uint8_t *src, int64_t rows, int64_t cols) {
    RepackCtx x = { .src_type = src_type, .src = src, .src_rb = cuda_ggml_row_bytes(src_type, cols), .cols = cols, .nblk = cols / 32 };
    x.dst_rb = (size_t)x.nblk * 18;
    x.dst = (uint8_t *)malloc((size_t)rows * x.dst_rb);
    if (!x.dst) return NULL;
    if (rows_parallel(repack_iq4_rows, &x, rows, cols)) { free(x.dst); return NULL; }
    return x.dst;
}

static void dequant_f32_rows(void *raw, int64_t r0, int64_t r1, float *tmp) {
    RepackCtx *x = (RepackCtx *)raw;
    (void)tmp;
    for (int64_t r = r0; r < r1; r++)
        ink_ggml_dequant_row(x->src_type, x->src + (size_t)r * x->src_rb, x->out + r * x->cols, x->cols);
}

static float *ggml_dequant_tensor_f32(const InkTensor *t, const uint8_t *src) {
    int64_t cols = (int64_t)t->dims[0];
    int64_t rows = (t->ndims >= 2) ? (int64_t)t->dims[1] : 1;
    for (uint32_t d = 2; d < t->ndims; d++) rows *= (int64_t)t->dims[d];
    size_t src_rb = cuda_ggml_row_bytes(t->type, cols);
    float *out = (float *)malloc((size_t)(rows * cols) * sizeof(float));
    if (!out) return NULL;
    RepackCtx x = { .src_type = t->type, .src = src, .src_rb = src_rb, .cols = cols, .out = out };
    if (rows_parallel(dequant_f32_rows, &x, rows, cols)) { free(out); return NULL; }
    return out;
}

static int upload_embd_row(InkSession *s, int slot, int32_t tok_id) {
    const InkHParams *hp = &s->gguf.hp;
    int64_t d = hp->n_embd;
    size_t src_rb = (size_t)(s->gguf.tok_embd.nbytes / (uint64_t)hp->n_vocab);
    const uint8_t *src = s->gguf.map + s->gguf.tok_embd.offset + (size_t)tok_id * src_rb;
    if (!s->embd_is_f32) {
        const void *up_ptr = src;
        if (s->dma && slot >= 0 && slot < 32 && src_rb <= 2304 * 4) {
            uint8_t *dst_p = s->dma->embd_stage + (size_t)slot * (2304 * 4);
            memcpy(dst_p, src, src_rb);
            up_ptr = dst_p;
        }
        if (pc_upload(s->embd_row + (uint64_t)slot * src_rb, up_ptr, src_rb, s->stream) != PC_OK)
            return host_fail(s, "upload embedding row");
        return 0;
    }
    float row_stack[2304];
    float *row = (s->dma && slot >= 0 && slot < 32 && d <= 2304)
        ? (float *)(void *)(s->dma->embd_stage + (size_t)slot * (2304 * 4))
        : row_stack;
    ink_ggml_dequant_row(s->gguf.tok_embd.type, src, row, d);
    if (s->ablate_has_emb && s->ablate_emb_dir) {
        float dot = 0.0f;
        for (int64_t i = 0; i < d; i++) dot += row[i] * s->ablate_emb_dir[i];
        for (int64_t i = 0; i < d; i++) row[i] -= dot * s->ablate_emb_dir[i];
    }
    if (pc_upload(s->embd_row + (uint64_t)slot * (uint64_t)d * 4, row, (size_t)d * 4, s->stream) != PC_OK)
        return host_fail(s, "upload f32 embedding row");
    return 0;
}

static int upload_embd_rows_batch(InkSession *s, const int32_t *tokens, int nb) {
    if (nb <= 0) return 0;
    if (nb == 1 || !s->dma || nb > 32) {
        for (int b = 0; b < nb; b++) {
            if (upload_embd_row(s, b, tokens[b]) != 0) return 1;
        }
        return 0;
    }
    const InkHParams *hp = &s->gguf.hp;
    int64_t d = hp->n_embd;
    size_t src_rb = (size_t)(s->gguf.tok_embd.nbytes / (uint64_t)hp->n_vocab);
    if (!s->embd_is_f32 && src_rb <= 2304 * 4) {
        for (int b = 0; b < nb; b++) {
            const uint8_t *src = s->gguf.map + s->gguf.tok_embd.offset + (size_t)tokens[b] * src_rb;
            memcpy(s->dma->embd_stage + (size_t)b * src_rb, src, src_rb);
        }
        if (pc_upload(s->embd_row, s->dma->embd_stage, (size_t)nb * src_rb, s->stream) != PC_OK)
            return host_fail(s, "upload embedding rows batch");
        return 0;
    }
    if (s->embd_is_f32 && d <= 2304) {
        for (int b = 0; b < nb; b++) {
            const uint8_t *src = s->gguf.map + s->gguf.tok_embd.offset + (size_t)tokens[b] * src_rb;
            float *row = (float *)(void *)(s->dma->embd_stage + (size_t)b * (size_t)d * 4);
            ink_ggml_dequant_row(s->gguf.tok_embd.type, src, row, d);
            if (s->ablate_has_emb && s->ablate_emb_dir) {
                float dot = 0.0f;
                for (int64_t i = 0; i < d; i++) dot += row[i] * s->ablate_emb_dir[i];
                for (int64_t i = 0; i < d; i++) row[i] -= dot * s->ablate_emb_dir[i];
            }
        }
        if (pc_upload(s->embd_row, s->dma->embd_stage, (size_t)nb * (size_t)d * 4, s->stream) != PC_OK)
            return host_fail(s, "upload f32 embedding rows batch");
        return 0;
    }
    for (int b = 0; b < nb; b++) {
        if (upload_embd_row(s, b, tokens[b]) != 0) return 1;
    }
    return 0;
}

static int enqueue_embed(InkSession *s, int64_t np, PcBuffer dst) {
    if (s->cur_embd_preloaded) return 0;
    const InkHParams *hp = &s->gguf.hp;
    int64_t d = hp->n_embd;
    if (!s->embd_is_f32) {
        size_t row_bytes = (size_t)(s->gguf.tok_embd.nbytes / (uint64_t)hp->n_vocab);
        CALL(s, K_EMBED_Q8, np, a_int(0), a_int(d),
             a_u16v(s->embd_row, 0, np * (int64_t)(row_bytes / 2)),
             a_tensor_f32(s, &s->gguf.tok_norm), a_f32(hp->rms_eps),
             a_f32v(dst, 0, np * d));
        return 0;
    }
    CALL(s, K_RMSNORM, np, a_int(d), a_int(1), a_f32(hp->rms_eps),
         a_f32v(s->embd_row, 0, np * d), a_tensor_f32(s, &s->gguf.tok_norm),
         a_f32v(dst, 0, np * d));
    return 0;
}

/* Put a quantized matrix on the device in device order (see ink_relayout in
   kernels-cuda.coax): `rows` rows of `blocks` GGUF blocks at src become the
   block-major words and scales at dst, the same number of bytes. The rows go
   through the staging buffer a piece at a time. pair > 0 stores an expert's
   gate and up rows as neighbours and needs the whole matrix in one piece. */
static int relayout(InkSession *s, const uint8_t *src, PcBuffer dst, int64_t rows, int64_t blocks, int64_t words, int64_t pair) {
    int64_t row_bytes = blocks * (4 * words + 2);
    int64_t piece = (int64_t)s->stage_bytes / row_bytes;
    if (piece > rows) piece = rows;
    if (piece <= 0 || (pair > 0 && piece < rows)) {
        snprintf(s->error, sizeof s->error, "staging buffer too small for a matrix of %lld-byte rows", (long long)row_bytes);
        return 1;
    }
    for (int64_t row0 = 0; row0 < rows; row0 += piece) {
        int64_t n = rows - row0 < piece ? rows - row0 : piece;
        if (pc_upload(s->stage, src + row0 * row_bytes, (size_t)(n * row_bytes), s->stream) != PC_OK) return host_fail(s, "upload weights");
        CALL(s, K_RELAYOUT, n * blocks * (words + 1), a_int(rows), a_int(row0), a_int(n), a_int(blocks), a_int(words), a_int(pair),
             a_view(s->stage, 0, n * row_bytes / 2),
             a_view(dst, 0, rows * blocks * words), a_view(dst, rows * blocks * words * 4, rows * blocks));
    }
    return 0;
}

/* Quantize a Q8_0 GGUF matrix on-device directly into block-major IQ4_NL device order. */
static int relayout_q8_to_iq4(InkSession *s, const uint8_t *src, PcBuffer dst, int64_t rows, int64_t blocks, int64_t pair) {
    int64_t row_bytes = blocks * 34;
    int64_t piece = (int64_t)s->stage_bytes / row_bytes;
    if (piece > rows) piece = rows;
    if (piece <= 0 || (pair > 0 && piece < rows)) {
        snprintf(s->error, sizeof s->error, "staging buffer too small for Q8->IQ4 matrix (%lld-byte rows)", (long long)row_bytes);
        return 1;
    }
    for (int64_t row0 = 0; row0 < rows; row0 += piece) {
        int64_t n = rows - row0 < piece ? rows - row0 : piece;
        if (pc_upload(s->stage, src + row0 * row_bytes, (size_t)(n * row_bytes), s->stream) != PC_OK) return host_fail(s, "upload q8 weights");
        CALL(s, K_Q8_TO_IQ4_RELAYOUT, n * blocks, a_int(rows), a_int(row0), a_int(n), a_int(blocks), a_int(pair),
             a_view(s->stage, 0, n * row_bytes / 2),
             a_view(dst, 0, rows * blocks * 4), a_view(dst, rows * blocks * 16, rows * blocks));
    }
    return 0;
}

/* Quantize a Q8_0 GGUF matrix on-device directly into Blackwell MXFP8 [rows, cols/4] u32 + [rows, cols/128] u32. */
static int repack_q8_to_mxfp8_dev(InkSession *s, const uint8_t *src, PcBuffer dst, int64_t rows, int64_t cols, int64_t pair) {
    int64_t blocks = cols / 32;
    int64_t row_bytes = blocks * 34;
    int64_t piece = (int64_t)s->stage_bytes / row_bytes;
    if (piece > rows) piece = rows;
    if (piece <= 0 || (pair > 0 && piece < rows)) {
        snprintf(s->error, sizeof s->error, "staging buffer too small for Q8->MXFP8 matrix (%lld-byte rows)", (long long)row_bytes);
        return 1;
    }
    for (int64_t row0 = 0; row0 < rows; row0 += piece) {
        int64_t n = rows - row0 < piece ? rows - row0 : piece;
        if (pc_upload(s->stage, src + row0 * row_bytes, (size_t)(n * row_bytes), s->stream) != PC_OK)
            return host_fail(s, "upload q8->mxfp8 weights");
        CALL(s, K_REPACK_Q8_MXFP8, n * (cols / 128),
             a_int(n), a_int(row0), a_int(cols), a_int(pair),
             a_view(s->stage, 0, n * row_bytes / 2),
             a_view(dst, 0, rows * (cols / 4)),
             a_view(dst, rows * cols, rows * (cols / 128)));
    }
    return 0;
}

/* Repack Q8_0 -> MXFP8 and swizzle into 16-row uint4 MMA-coalesced layout on device. */
static int repack_q8_to_mxfp8_swz_dev(InkSession *s, const uint8_t *src, PcBuffer dst, int64_t rows, int64_t cols, int64_t pair) {
    if (repack_q8_to_mxfp8_dev(s, src, dst, rows, cols, pair)) return 1;
    size_t raw_bytes = (size_t)rows * (size_t)(cols / 32) * 33;
    if (raw_bytes > s->stage_bytes) {
        snprintf(s->error, sizeof s->error, "staging buffer too small for MXFP8 swizzle (%zu > %zu)", raw_bytes, s->stage_bytes);
        return 1;
    }
    if (pc_copy_d2d(s->stage, dst, raw_bytes, s->stream) != PC_OK)
        return host_fail(s, "copy mxfp8 to stage for swizzle");
    int64_t rpad = (rows + 15) & ~(int64_t)15;
    int64_t n_k128 = cols / 128;
    int64_t items = (rpad / 16) * n_k128;
    PcArg swa[6] = {
        a_int(rows), a_int(cols),
        a_view(s->stage, 0, rows * (cols / 4)),
        a_view(s->stage, rows * cols, rows * n_k128),
        a_view(dst, 0, rpad * (cols / 4)),
        a_view(dst, rpad * cols, rpad * n_k128),
    };
    if (pc_launch_groups(s->k_tc120_mxfp8_swizzle_16, items, 128, swa, 6, s->stream) != PC_OK)
        return host_fail(s, "ink_tc120_mxfp8_swizzle_16");
    return 0;
}

/* Quantize an IQ4_NL GGUF matrix on-device directly into Blackwell NVFP4 [rows, cols/8] u32 + [rows, cols/64] u32. */
static int repack_iq4_to_nvfp4_dev(InkSession *s, const uint8_t *src, PcBuffer dst, int64_t rows, int64_t cols, int64_t pair) {
    int64_t blocks = cols / 32;
    int64_t row_bytes = blocks * 18;
    int64_t piece = (int64_t)s->stage_bytes / row_bytes;
    if (piece > rows) piece = rows;
    if (piece <= 0 || (pair > 0 && piece < rows)) {
        snprintf(s->error, sizeof s->error, "staging buffer too small for IQ4->NVFP4 matrix (%lld-byte rows)", (long long)row_bytes);
        return 1;
    }
    for (int64_t row0 = 0; row0 < rows; row0 += piece) {
        int64_t n = rows - row0 < piece ? rows - row0 : piece;
        if (pc_upload(s->stage, src + row0 * row_bytes, (size_t)(n * row_bytes), s->stream) != PC_OK)
            return host_fail(s, "upload iq4->nvfp4 weights");
        CALL(s, K_REPACK_IQ4_NVFP4, n * (cols / 64),
             a_int(n), a_int(row0), a_int(cols), a_int(pair), a_f32(INK_NVFP4_GSCALE_W),
             a_view(s->stage, 0, n * row_bytes / 2),
             a_view(dst, 0, rows * (cols / 8)),
             a_view(dst, rows * (cols / 2), rows * (cols / 64)));
    }
    if (s->nvfp4_moe_swz && s->k_tc120_nvfp4_swizzle_16 && (rows % 16) == 0 && (cols % 64) == 0) {
        size_t raw_bytes = (size_t)rows * (size_t)(cols / 16) * 9;
        if (raw_bytes > s->stage_bytes) {
            snprintf(s->error, sizeof s->error, "staging buffer too small for NVFP4 swizzle (%zu > %zu)", raw_bytes, s->stage_bytes);
            return 1;
        }
        if (pc_copy_d2d(s->stage, dst, raw_bytes, s->stream) != PC_OK)
            return host_fail(s, "copy nvfp4 to stage for swizzle");
        int64_t items = (rows / 16) * (cols / 64);
        PcArg swa[6] = {
            a_int(rows), a_int(cols),
            a_view(s->stage, 0, rows * (cols / 8)),
            a_view(s->stage, rows * (cols / 2), rows * (cols / 64)),
            a_view(dst, 0, rows * (cols / 8)),
            a_view(dst, rows * (cols / 2), rows * (cols / 64)),
        };
        if (pc_launch_groups(s->k_tc120_nvfp4_swizzle_16, items, 32, swa, 6, s->stream) != PC_OK)
            return host_fail(s, "ink_tc120_nvfp4_swizzle_16");
    }
    return 0;
}

/* One expert of layer ip from the GGUF into cache slot `slot`. */
static int load_expert(InkSession *s, int ip, int e, int slot) {
    const InkHParams *hp = &s->gguf.hp;
    const InkLayerTensors *L = &s->gguf.layers[ip];
    ExpertCache *c = &s->experts[ip];
    const uint8_t *gu = s->gguf.map + L->ffn_gate_up_exps.offset + (size_t)e * c->src_gu_bytes;
    const uint8_t *dn = s->gguf.map + L->ffn_down_exps.offset + (size_t)e * c->src_dn_bytes;
    int rc_gu;
    if (c->gu_type == INK_CUDA_TYPE_NVFP4) {
        if (L->ffn_gate_up_exps.type == INK_GGML_IQ4_NL) {
            rc_gu = repack_iq4_to_nvfp4_dev(s, gu, c->gu + (uint64_t)slot * c->gu_bytes, 2 * hp->n_ff_exp, hp->n_embd, hp->n_ff_exp);
        } else {
            uint8_t *rep = ggml_repack_to_iq4_nl(L->ffn_gate_up_exps.type, gu, 2 * hp->n_ff_exp, hp->n_embd);
            if (!rep) { snprintf(s->error, sizeof s->error, "out of memory repacking expert gate_up"); return 1; }
            rc_gu = repack_iq4_to_nvfp4_dev(s, rep, c->gu + (uint64_t)slot * c->gu_bytes, 2 * hp->n_ff_exp, hp->n_embd, hp->n_ff_exp);
            free(rep);
        }
    } else if (c->gu_type == INK_CUDA_TYPE_MXFP8 && L->ffn_gate_up_exps.type == INK_GGML_Q8_0) {
        rc_gu = s->mxfp8_moe_swz
            ? repack_q8_to_mxfp8_swz_dev(s, gu, c->gu + (uint64_t)slot * c->gu_bytes, 2 * hp->n_ff_exp, hp->n_embd, hp->n_ff_exp)
            : repack_q8_to_mxfp8_dev(s, gu, c->gu + (uint64_t)slot * c->gu_bytes, 2 * hp->n_ff_exp, hp->n_embd, hp->n_ff_exp);
    } else if (L->ffn_gate_up_exps.type == INK_GGML_Q8_0 && c->gu_type == INK_GGML_IQ4_NL) {
        rc_gu = relayout_q8_to_iq4(s, gu, c->gu + (uint64_t)slot * c->gu_bytes, 2 * hp->n_ff_exp, hp->n_embd / 32, hp->n_ff_exp);
    } else if (L->ffn_gate_up_exps.type == c->gu_type) {
        rc_gu = relayout(s, gu, c->gu + (uint64_t)slot * c->gu_bytes, 2 * hp->n_ff_exp, hp->n_embd / 32, quant_words(c->gu_type), hp->n_ff_exp);
    } else {
        uint8_t *rep = ggml_repack_to_iq4_nl(L->ffn_gate_up_exps.type, gu, 2 * hp->n_ff_exp, hp->n_embd);
        if (!rep) { snprintf(s->error, sizeof s->error, "out of memory repacking expert gate_up"); return 1; }
        rc_gu = relayout(s, rep, c->gu + (uint64_t)slot * c->gu_bytes, 2 * hp->n_ff_exp, hp->n_embd / 32, 4, hp->n_ff_exp);
        free(rep);
    }
    if (rc_gu) return rc_gu;
    if (c->dn_type == INK_CUDA_TYPE_NVFP4) {
        if (L->ffn_down_exps.type == INK_GGML_IQ4_NL) {
            return repack_iq4_to_nvfp4_dev(s, dn, c->dn + (uint64_t)slot * c->dn_bytes, hp->n_embd, hp->n_ff_exp, 0);
        }
        uint8_t *rep = ggml_repack_to_iq4_nl(L->ffn_down_exps.type, dn, hp->n_embd, hp->n_ff_exp);
        if (!rep) { snprintf(s->error, sizeof s->error, "out of memory repacking expert down"); return 1; }
        int rc_dn = repack_iq4_to_nvfp4_dev(s, rep, c->dn + (uint64_t)slot * c->dn_bytes, hp->n_embd, hp->n_ff_exp, 0);
        free(rep);
        return rc_dn;
    } else if (c->dn_type == INK_CUDA_TYPE_MXFP8 && L->ffn_down_exps.type == INK_GGML_Q8_0) {
        return s->mxfp8_moe_swz
            ? repack_q8_to_mxfp8_swz_dev(s, dn, c->dn + (uint64_t)slot * c->dn_bytes, hp->n_embd, hp->n_ff_exp, 0)
            : repack_q8_to_mxfp8_dev(s, dn, c->dn + (uint64_t)slot * c->dn_bytes, hp->n_embd, hp->n_ff_exp, 0);
    } else if (L->ffn_down_exps.type == INK_GGML_Q8_0 && c->dn_type == INK_GGML_IQ4_NL) {
        return relayout_q8_to_iq4(s, dn, c->dn + (uint64_t)slot * c->dn_bytes, hp->n_embd, hp->n_ff_exp / 32, 0);
    } else if (L->ffn_down_exps.type == c->dn_type) {
        return relayout(s, dn, c->dn + (uint64_t)slot * c->dn_bytes, hp->n_embd, hp->n_ff_exp / 32, quant_words(c->dn_type), 0);
    } else {
        uint8_t *rep = ggml_repack_to_iq4_nl(L->ffn_down_exps.type, dn, hp->n_embd, hp->n_ff_exp);
        if (!rep) { snprintf(s->error, sizeof s->error, "out of memory repacking expert down"); return 1; }
        int rc_dn = relayout(s, rep, c->dn + (uint64_t)slot * c->dn_bytes, hp->n_embd, hp->n_ff_exp / 32, 4, 0);
        free(rep);
        return rc_dn;
    }
}

static int dispatch_mv_run(InkSession *s, const InkTensor *w, int64_t n, int64_t rows, int64_t cols, int add,
                           PcBuffer x_buf, int64_t x_off, PcBuffer out_buf, int64_t out_off);

/* out = W x (or out += W x) for n tokens and one weight matrix in its GGUF
   type: x is [n, cols] and out is [n, rows]. */
static int dispatch_mv(InkSession *s, const InkTensor *w, int64_t n, int64_t rows, int64_t cols, int add,
                       PcBuffer x_buf, int64_t x_off, PcBuffer out_buf, int64_t out_off) {
    if (!s->profile) return dispatch_mv_run(s, w, n, rows, cols, add, x_buf, x_off, out_buf, out_off);
    double began = pc_seconds();
    int rc = dispatch_mv_run(s, w, n, rows, cols, add, x_buf, x_off, out_buf, out_off);
    for (size_t i = 0; i < sizeof s->prof_mv / sizeof s->prof_mv[0]; i++) {
        if (s->prof_mv[i].calls == 0) { s->prof_mv[i].type = w->type; s->prof_mv[i].rows = rows; s->prof_mv[i].cols = cols; }
        if (s->prof_mv[i].type != w->type || s->prof_mv[i].rows != rows || s->prof_mv[i].cols != cols) continue;
        s->prof_mv[i].seconds += pc_seconds() - began;
        s->prof_mv[i].calls++;
        break;
    }
    return rc;
}

static int dispatch_mv_run(InkSession *s, const InkTensor *w, int64_t n, int64_t rows, int64_t cols, int add,
                           PcBuffer x_buf, int64_t x_off, PcBuffer out_buf, int64_t out_off) {
    int quantized = w->type == INK_GGML_Q8_0 || w->type == INK_GGML_IQ4_NL;
    if (quantized && cols % 32 != 0) {
        snprintf(s->error, sizeof s->error, "a quantized matrix with %lld columns is not whole blocks", (long long)cols);
        return 1;
    }
    if (quantized && s->oracle_q8) {
        CALL(s, K_Q8_ROUND, n * cols / 32, a_int(n * cols), a_f32v(x_buf, x_off, n * cols), a_f32v(s->oracle_x, 0, n * cols));
        x_buf = s->oracle_x; x_off = 0;
    }
    if (quantized) {
        int64_t words = quant_words(w->type), blocks = cols / 32;
        int64_t lrows = (int64_t)(w->nbytes / (uint64_t)(blocks * (4 * words + 2)));
        PcBuffer dev = tensor_dev(s, w);
        if (w->type == INK_GGML_Q8_0 && !s->no_tables && rows % 4 == 0 && (size_t)(rows * blocks) <= s->mv_part_floats) {
            for (int64_t tok = 0; tok < n; tok++) {
                CALL(s, K_MVQ_P, blocks * (rows / 4), a_int(rows), a_int(lrows), a_int(cols),
                     a_view(dev, 0, lrows * blocks * words), a_view(dev, lrows * blocks * words * 4, lrows * blocks),
                     a_f32v(x_buf, x_off + tok * cols, cols), a_f32v(s->mv_part, 0, rows * blocks));
                CALL(s, K_MVQ_S, rows, a_int(rows), a_int(blocks), a_int(add),
                     a_f32v(s->mv_part, 0, rows * blocks), a_f32v(out_buf, out_off + tok * rows, rows));
            }
            return 0;
        }
        CALL(s, K_DVQ, n * ((rows + 31) / 32), a_int(rows), a_int(lrows), a_int(cols), a_int(add), a_int(w->type == INK_GGML_Q8_0),
             a_view(dev, 0, lrows * blocks * words), a_view(dev, lrows * blocks * words * 4, lrows * blocks),
             a_f32v(x_buf, x_off, n * cols), a_f32v(out_buf, out_off, n * rows));
    } else if (w->type == INK_GGML_F32) {
        /* Batched wide FP32 matvec (e.g. MoE router 128x2304): 1 row/CTA x 256t float4 across all n <= 32 tokens. */
        if (cols >= 256 && n >= 1 && n <= 32 && s->k_tc_dvr_f32_nb16 && !s->no_mma && !s->oracle_q8) {
            int64_t rg = rows * ((n + 15) / 16);
            PcArg dargs[7] = {
                a_int(rows), a_int(cols), a_int(n), a_int(add),
                a_tensor_f32(s, w), a_f32v(x_buf, x_off, n * cols), a_f32v(out_buf, out_off, n * rows),
            };
            PcStatus dst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_dvr_f32_nb16, rg, 256, dargs, 7, s->stream, 1)
                : pc_launch_groups(s->k_tc_dvr_f32_nb16, rg, 256, dargs, 7, s->stream);
            if (dst != PC_OK) return host_fail(s, "ink_tc_dvr_f32_nb16");
        } else if (cols >= 1024 && n >= 2 && n <= 8) {
            CALL(s, K_DVR_F32_NB8, rows, a_int(rows), a_int(cols), a_int(n), a_int(add),
                 a_tensor_f32(s, w), a_f32v(x_buf, x_off, n * cols), a_f32v(out_buf, out_off, n * rows));
        } else {
            /* A wide matrix gets a group per output; a narrow one, a thread. */
            CALL(s, cols >= 1024 ? K_DVR_F32 : K_DVS_F32, n * rows, a_int(rows), a_int(cols), a_int(add),
                 a_tensor_f32(s, w), a_f32v(x_buf, x_off, n * cols), a_f32v(out_buf, out_off, n * rows));
        }
    } else {
        snprintf(s->error, sizeof s->error, "unsupported weight type %u for matvec", w->type);
        return 1;
    }
    return 0;
}

/* A resident f32 tensor's place in the weights, in floats: the kernels that
   take several weights of a layer take the whole arena and these. */
static int64_t arena_at(const InkSession *s, const InkTensor *t) {
    return (int64_t)((tensor_dev(s, t) - s->weights) / 4);
}
static PcArg a_arena(const InkSession *s) { return a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)); }

/* The cross-pass recurrence gate for np tokens and n inputs (messages c0 ..
   c0 + n - 1) at once: out[c] = cur - tanh(forget) cur + tanh(gain) msg, with
   gain and forget projected from (cur, msg). cur is [n][batch][d], or with
   single one vector that every input shares; out is [n][batch][d]. */
static int dispatch_control(InkSession *s, const InkLayerTensors *L, int c0, int n, int single, int64_t np,
                            PcBuffer cur_buf, PcBuffer out_buf) {
    const InkHParams *hp = &s->gguf.hp;
    int64_t d = hp->n_embd, stack = (int64_t)s->batch * d;
    int64_t flags = (single ? 1 : 0) | ((int64_t)c0 << 8);
    int64_t down[3] = {0, 0, 0}, gf[3] = {0, 0, 0};
    for (int c = 0; c < n; c++) {
        down[c] = arena_at(s, &L->loop_ctrl_down[c0 + c]);
        gf[c] = arena_at(s, &L->loop_ctrl_gain[c0 + c]) | (arena_at(s, &L->loop_ctrl_forget[c0 + c]) << 32);
    }
    int ip_ctrl = (int)(L - s->gguf.layers);
    int use_bf16w = (s->ctrl_bf16_ready && s->ctrl_bf16_dev && ip_ctrl >= 0 && ip_ctrl < 32 &&
                     s->k_tc_ctrl_gate_bf16w_nb16_sk && s->k_tc_ctrl_out_bf16w_mma &&
                     !s->oracle_q8 && !s->profile && (d % 2) == 0);
    int64_t b_down[3] = {0, 0, 0}, b_gf[3] = {0, 0, 0};
    if (use_bf16w) {
        for (int c = 0; c < n; c++) {
            int64_t doff = s->ctrl_bf16_down[ip_ctrl][c0 + c];
            int64_t goff = s->ctrl_bf16_gain[ip_ctrl][c0 + c];
            int64_t foff = s->ctrl_bf16_forget[ip_ctrl][c0 + c];
            if (doff < 0 || goff < 0 || foff < 0) { use_bf16w = 0; break; }
            b_down[c] = doff;
            b_gf[c] = goff | (foff << 32);
        }
    }
    int precomputed_rms = s->ctrl_rms_precomputed;
    s->ctrl_rms_precomputed = 0;
    int64_t cur_n = (single ? 1 : n) * stack;
    if (np >= 1 && !s->no_mma && !s->oracle_q8 && !s->no_tables && d % 16 == 0 && hp->gate_rank == 64) {
        int64_t g_pairs = n * np * (hp->gate_rank / 2);
        int packed_bf16 = 0;
        if (np <= 256 && s->ctrl_inv && (size_t)(4 * n * np * hp->gate_rank) <= s->mv_part_floats) {
            /* Split-K control gate: reads BF16-packed D[64, 2*d] (-50% DRAM) or FP32 fallback across np <= 32 tokens. */
            int64_t sk = (n == 1 && (size_t)(8 * n * np * hp->gate_rank) <= s->mv_part_floats) ? 8 : 4;
            if (!precomputed_rms) {
                CALL(s, K_CTRL_RMS, n * np, a_int(d), a_int(np), a_int(stack), a_int(flags),
                     a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack), a_f32v(s->ctrl_inv, 0, n * np * 2));
            }
            if (use_bf16w) {
                int64_t g_items = n * (hp->gate_rank / 4) * sk * ((np + 15) / 16);
                PcArg gargs[14] = {
                    a_int(d), a_int(np), a_int(n), a_int(stack), a_int(flags), a_int(sk),
                    a_int(b_down[0]), a_int(b_down[1]), a_int(b_down[2]),
                    a_u32v(s->ctrl_bf16_dev, 0, (int64_t)s->ctrl_bf16_words),
                    a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack),
                    a_f32v(s->ctrl_inv, 0, n * np * 2), a_f32v(s->mv_part, 0, sk * n * np * hp->gate_rank),
                };
                PcStatus gst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_ctrl_gate_bf16w_nb16_sk, g_items, 128, gargs, 14, s->stream, 1)
                    : pc_launch_groups(s->k_tc_ctrl_gate_bf16w_nb16_sk, g_items, 128, gargs, 14, s->stream);
                if (gst != PC_OK) return host_fail(s, "ink_tc_ctrl_gate_bf16w_nb16_sk");
            } else if (s->k_tc_ctrl_gate_nb16_sk) {
                int64_t g_items = n * (hp->gate_rank / 4) * sk * ((np + 15) / 16);
                PcArg gargs[14] = {
                    a_int(d), a_int(np), a_int(n), a_int(stack), a_int(flags), a_int(sk),
                    a_int(down[0]), a_int(down[1]), a_int(down[2]), a_arena(s),
                    a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack),
                    a_f32v(s->ctrl_inv, 0, n * np * 2), a_f32v(s->mv_part, 0, sk * n * np * hp->gate_rank),
                };
                PcStatus gst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_ctrl_gate_nb16_sk, g_items, 128, gargs, 14, s->stream, 1)
                    : pc_launch_groups(s->k_tc_ctrl_gate_nb16_sk, g_items, 128, gargs, 14, s->stream);
                if (gst != PC_OK) return host_fail(s, "ink_tc_ctrl_gate_nb16_sk");
            } else {
                CALL(s, K_CTRL_GATE_NB8_SK, n * hp->gate_rank * sk,
                     a_int(d), a_int(np), a_int(n), a_int(stack), a_int(flags), a_int(sk),
                     a_int(down[0]), a_int(down[1]), a_int(down[2]), a_arena(s),
                     a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack),
                     a_f32v(s->ctrl_inv, 0, n * np * 2), a_f32v(s->mv_part, 0, sk * n * np * hp->gate_rank));
            }
            if (s->k_tc_ctrl_sk_reduce_bf16) {
                int64_t rg_p = (g_pairs + 255) / 256;
                PcArg rargs[4] = {
                    a_int(g_pairs), a_int(sk),
                    a_f32v(s->mv_part, 0, sk * n * np * hp->gate_rank),
                    a_u32v(s->x_bf16, 0, g_pairs),
                };
                PcStatus rst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_ctrl_sk_reduce_bf16, rg_p, 256, rargs, 4, s->stream, 1)
                    : pc_launch_groups(s->k_tc_ctrl_sk_reduce_bf16, rg_p, 256, rargs, 4, s->stream);
                if (rst != PC_OK) return host_fail(s, "ink_tc_ctrl_sk_reduce_bf16");
                packed_bf16 = 1;
            } else {
                CALL(s, K_SK_REDUCE, n * np * hp->gate_rank, a_int(n * np * hp->gate_rank), a_int(sk), a_int(0),
                     a_f32v(s->mv_part, 0, sk * n * np * hp->gate_rank), a_f32v(s->ctrl_gate, 0, n * np * hp->gate_rank));
            }
        } else if (np <= 16) {
            CALL(s, K_CTRL_PREP, n * np * hp->gate_rank, a_int(d), a_int(np), a_int(stack), a_int(flags),
                 a_int(down[0]), a_int(down[1]), a_int(down[2]), a_arena(s),
                 a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack), a_f32v(s->ctrl_gate, 0, n * np * hp->gate_rank));
        } else {
            int64_t x_words = n * np * d;
            CALL(s, K_CTRL_PACK_BF16, n * np, a_int(d), a_int(np), a_int(stack), a_int(flags),
                 a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack), a_u32v(s->x_bf16, 0, x_words));
            CALL(s, K_CTRL_GATE_MMA, n * 4 * ((np + 15) / 16), a_int(d), a_int(np),
                 a_int(down[0]), a_int(down[1]), a_int(down[2]), a_arena(s),
                 a_u32v(s->x_bf16, 0, x_words), a_f32v(s->ctrl_gate, 0, n * np * hp->gate_rank));
        }
        if (!packed_bf16) {
            CALL(s, K_BF16_PACK, g_pairs, a_int(g_pairs),
                 a_f32v(s->ctrl_gate, 0, n * np * hp->gate_rank), a_u32v(s->x_bf16, 0, g_pairs));
        }
        if (use_bf16w) {
            int64_t o_items = n * ((d + 63) / 64) * ((np + 15) / 16);
            PcArg oargs[12] = {
                a_int(d), a_int(np), a_int(stack), a_int(flags),
                a_int(b_gf[0]), a_int(b_gf[1]), a_int(b_gf[2]),
                a_u32v(s->ctrl_bf16_dev, 0, (int64_t)s->ctrl_bf16_words),
                a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack),
                a_u32v(s->x_bf16, 0, g_pairs), a_f32v(out_buf, 0, n * stack),
            };
            PcStatus ost = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_ctrl_out_bf16w_mma, o_items, 128, oargs, 12, s->stream, 1)
                : pc_launch_groups(s->k_tc_ctrl_out_bf16w_mma, o_items, 128, oargs, 12, s->stream);
            if (ost != PC_OK) return host_fail(s, "ink_tc_ctrl_out_bf16w_mma");
        } else if (s->k_tc_ctrl_out_mma) {
            int64_t o_items = n * ((d + 63) / 64) * ((np + 15) / 16);
            PcArg oargs[12] = {
                a_int(d), a_int(np), a_int(stack), a_int(flags),
                a_int(gf[0]), a_int(gf[1]), a_int(gf[2]), a_arena(s),
                a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack),
                a_u32v(s->x_bf16, 0, g_pairs), a_f32v(out_buf, 0, n * stack),
            };
            PcStatus ost = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_ctrl_out_mma, o_items, 128, oargs, 12, s->stream, 1)
                : pc_launch_groups(s->k_tc_ctrl_out_mma, o_items, 128, oargs, 12, s->stream);
            if (ost != PC_OK) return host_fail(s, "ink_tc_ctrl_out_mma");
        } else {
            CALL(s, K_CTRL_OUT_MMA, n * ((d + 15) / 16) * ((np + 15) / 16), a_int(d), a_int(np), a_int(stack), a_int(flags),
                 a_int(gf[0]), a_int(gf[1]), a_int(gf[2]), a_arena(s),
                 a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack),
                 a_u32v(s->x_bf16, 0, g_pairs), a_f32v(out_buf, 0, n * stack));
        }
        return 0;
    }
    CALL(s, K_CTRL_PREP, n * np * hp->gate_rank, a_int(d), a_int(np), a_int(stack), a_int(flags),
         a_int(down[0]), a_int(down[1]), a_int(down[2]), a_arena(s),
         a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack), a_f32v(s->ctrl_gate, 0, n * np * hp->gate_rank));
    CALL(s, K_CTRL_APPLY, n * np * ((d + 31) / 32), a_int(d), a_int(np), a_int(stack), a_int(flags),
         a_int(gf[0]), a_int(gf[1]), a_int(gf[2]), a_arena(s),
         a_f32v(cur_buf, 0, cur_n), a_f32v(s->messages, 0, 4 * stack), a_f32v(s->ctrl_gate, 0, n * np * hp->gate_rank),
         a_f32v(out_buf, 0, n * stack));
    return 0;
}

/* Make the experts the router chose for physical layer ip present on the
   device and leave their cache slots in moe_slots: n ids, n_expert_used for
   each token of the batch. A resident layer needs nothing: its slots are the
   expert ids. A batch never needs more experts than the cache holds, because
   the batch size is at most cap / n_expert_used. */
static int stream_experts(InkSession *s, int ip, int n, PcBuffer *ids_buf) {
    ExpertCache *c = &s->experts[ip];
    const InkHParams *hp = &s->gguf.hp;
    *ids_buf = s->moe_ids;
    if (c->cap >= hp->n_expert) return 0;
    uint32_t ids[INK_MAX_BATCH * 16], slots[INK_MAX_BATCH * 16];
    double began = s->profile ? pc_seconds() : 0.0;
    static float logits[INK_MAX_BATCH * INK_MAX_EXPERTS];
    int n_tok = n / (int)hp->n_expert_used;
    if (pc_download(ids, s->moe_ids, (size_t)n * 4, s->stream) != PC_OK ||
        pc_download(logits, s->router_logits, (size_t)n_tok * (size_t)hp->n_expert * 4, s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) return host_fail(s, "read expert ids");
    /* How much the router has lately liked each expert, chosen or not: among
       experts that have waited equally long, the least liked one is the one
       to replace. An expert the router keeps scoring high is likely to be
       chosen soon even if it has not been yet. */
    for (int t = 0; t < n_tok; t++) {
        const float *row = logits + (size_t)t * (size_t)hp->n_expert;
        for (int e = 0; e < hp->n_expert; e++)
            c->liking[e] = c->liking_set ? c->liking[e] + INK_LIKING_RATE * (row[e] - c->liking[e]) : row[e];
        c->liking_set = 1;
    }
    /* Mark what this batch needs before choosing what to replace. */
    s->tick++;
    for (int k = 0; k < n; k++) {
        if (ids[k] >= (uint32_t)hp->n_expert) {
            snprintf(s->error, sizeof s->error, "router chose expert %u of %lld", ids[k], (long long)hp->n_expert);
            return 1;
        }
        int slot = c->slot_of[ids[k]];
        if (slot >= 0) { c->used[slot] = s->tick; s->expert_hits++; }
    }
    for (int k = 0; k < n; k++) {
        uint32_t e = ids[k];
        int slot = c->slot_of[e];
        if (slot < 0) {
            slot = 0;
            for (int i = 1; i < c->cap; i++) {
                if (c->used[i] > c->used[slot]) continue;
                if (c->used[i] < c->used[slot] || c->expert_in[slot] < 0) { slot = i; continue; }
                if (c->expert_in[i] < 0 || c->liking[c->expert_in[i]] < c->liking[c->expert_in[slot]]) slot = i;
            }
            if (c->expert_in[slot] >= 0) c->slot_of[c->expert_in[slot]] = -1;
            if (load_expert(s, ip, (int)e, slot)) return 1;
            c->slot_of[e] = (int16_t)slot;
            c->expert_in[slot] = (int16_t)e;
            c->used[slot] = s->tick;
            s->expert_misses++;
            s->expert_upload_bytes += c->gu_bytes + c->dn_bytes;
        }
        slots[k] = (uint32_t)slot;
    }
    if (pc_upload(s->moe_slots, slots, (size_t)n * 4, s->stream) != PC_OK) return host_fail(s, "write expert slots");
    if (s->profile) s->prof_stream_seconds += pc_seconds() - began;
    *ids_buf = s->moe_slots;
    return 0;
}

static int dispatch_iq4_mma(InkSession *s, const InkTensor *w, int64_t np, int64_t rows, int64_t cols,
                            PcBuffer xb_buf, int64_t xb_off, PcBuffer out_buf, int64_t out_off) {
    int64_t blocks = cols / 32;
    int64_t lrows = (int64_t)(w->nbytes / (uint64_t)(blocks * 18));
    PcBuffer dev = tensor_dev(s, w);
    int64_t rtiles = (rows + 15) / 16;
    for (int64_t t0 = 0; t0 < np; t0 += 8) {
        int64_t tn = (np - t0 < 8) ? (np - t0) : 8;
        int64_t want_sk = (rows <= 2304) ? 8 : 4;
        int64_t sk = (rows <= 4096 && blocks >= 16 && (size_t)(want_sk * tn * rows) <= s->mv_part_floats) ? want_sk : 1;
        if (sk > 1) {
            CALL(s, K_IQ4_MMA_NB8_SK, rtiles * sk, a_int(rows), a_int(lrows), a_int(cols), a_int(tn), a_int(sk),
                 a_view(dev, 0, lrows * blocks * 4), a_view(dev, lrows * blocks * 16, lrows * blocks),
                 a_u32v(xb_buf, xb_off + t0 * (cols / 2), tn * (cols / 2)), a_f32v(s->mv_part, 0, sk * tn * rows));
            CALL(s, K_SK_REDUCE, tn * rows, a_int(tn * rows), a_int(sk), a_int(0),
                 a_f32v(s->mv_part, 0, sk * tn * rows), a_f32v(out_buf, out_off + t0 * rows, tn * rows));
        } else {
            CALL(s, K_IQ4_MMA_NB8_SK, rtiles, a_int(rows), a_int(lrows), a_int(cols), a_int(tn), a_int(1),
                 a_view(dev, 0, lrows * blocks * 4), a_view(dev, lrows * blocks * 16, lrows * blocks),
                 a_u32v(xb_buf, xb_off + t0 * (cols / 2), tn * (cols / 2)), a_f32v(out_buf, out_off + t0 * rows, tn * rows));
        }
    }
    return 0;
}

static int dispatch_mxfp8_quant_act(InkSession *s, int64_t np, int64_t cols, PcBuffer x_f32, int64_t x_off,
                                    PcBuffer out_mx, int64_t mx_off, PcBuffer out_sc, int64_t sc_off) {
    if (!s->k_sm120_mxfp8_quant) {
        snprintf(s->error, sizeof s->error, "ink_sm120_mxfp8_quant_act_32 kernel unavailable");
        return 1;
    }
    PcArg qargs[5] = {
        a_int(np), a_int(cols),
        a_f32v(x_f32, x_off, np * cols),
        a_u32v(out_mx, mx_off, np * (cols / 4)),
        a_u32v(out_sc, sc_off, np * (cols / 128)),
    };
    PcStatus st = s->use_sm120_pdl
        ? ps_cuda_launch_groups_pdl(s->k_sm120_mxfp8_quant, np * (cols / 128), 128, qargs, 5, s->stream, 1)
        : pc_launch_groups(s->k_sm120_mxfp8_quant, np * (cols / 128), 128, qargs, 5, s->stream);
    if (st != PC_OK) return host_fail(s, "ink_sm120_mxfp8_quant_act_32");
    return 0;
}

static int dispatch_mxfp8_mma(InkSession *s, const InkTensor *w, int64_t np, int64_t rows, int64_t cols, int add,
                              PcBuffer x_mx_buf, int64_t x_mx_off, PcBuffer x_sc_buf, int64_t x_sc_off,
                              PcBuffer out_buf, int64_t out_off) {
    PcBuffer dev = tensor_dev(s, w);
    if (s->mxfp8_attn_swz && s->k_tc120_mxfp8_gemm_swz_16_sk &&
        dev >= s->weights && dev < s->weights + (uint64_t)s->weights_bytes) {
        int64_t rpad = (rows + 15) & ~(int64_t)15;
        int64_t rtiles16 = rpad / 16, n_k128 = cols / 128;
        PcArg swg[10] = {
            a_int(rows), a_int(cols), a_int(np), a_int(1), a_int(add),
            a_view(dev, 0, rpad * (cols / 4)), a_view(dev, rpad * cols, rpad * n_k128),
            a_u32v(x_mx_buf, x_mx_off, np * (cols / 4)), a_u32v(x_sc_buf, x_sc_off, np * n_k128),
            a_f32v(out_buf, out_off, np * rows),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_gemm_swz_16_sk, rtiles16 * ((np + 15) / 16), 32, swg, 10, s->stream, 1)
            : pc_launch_groups(s->k_tc120_mxfp8_gemm_swz_16_sk, rtiles16 * ((np + 15) / 16), 32, swg, 10, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_tc120_mxfp8_gemm_swz_16_sk");
        return 0;
    }
    int64_t rtiles = (rows + 63) / 64;
    if (np > 16 && s->k_sm120_mxfp8_gemm_32) {
        int64_t items = rtiles * ((np + 31) / 32);
        PcArg gargs10[10] = {
            a_int(rows), a_int(cols), a_int(np), a_f32(1.0f), a_int(add),
            a_view(dev, 0, rows * (cols / 4)), a_view(dev, rows * cols, rows * (cols / 128)),
            a_u32v(x_mx_buf, x_mx_off, np * (cols / 4)), a_u32v(x_sc_buf, x_sc_off, np * (cols / 128)),
            a_f32v(out_buf, out_off, np * rows),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_sm120_mxfp8_gemm_32, items, 128, gargs10, 10, s->stream, 1)
            : pc_launch_groups(s->k_sm120_mxfp8_gemm_32, items, 128, gargs10, 10, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_sm120_mxfp8_gemm_32");
        return 0;
    }
    int64_t n_k128 = cols / 128;
    for (int64_t t0 = 0; t0 < np; t0 += 32) {
        int64_t tn = (np - t0 < 32) ? (np - t0) : 32;
        int64_t sk = (rows <= 4096 && n_k128 >= 8 && (size_t)(8 * tn * rows) <= s->mv_part_floats) ? 8 : 1;
        CALL(s, K_SM120_MXFP8_GEMM_NB8_SK, rtiles * sk * ((tn + 15) / 16),
             a_int(rows), a_int(cols), a_int(tn), a_int(sk),
             a_view(dev, 0, rows * (cols / 4)), a_view(dev, rows * cols, rows * n_k128),
             a_u32v(x_mx_buf, x_mx_off + t0 * (cols / 4), tn * (cols / 4)),
             a_u32v(x_sc_buf, x_sc_off + t0 * n_k128, tn * n_k128),
             sk > 1 ? a_f32v(s->mv_part, 0, sk * tn * rows) : a_f32v(out_buf, out_off + t0 * rows, tn * rows));
        if (sk > 1) {
            CALL(s, K_SK_REDUCE, tn * rows, a_int(tn * rows), a_int(sk), a_int(add),
                 a_f32v(s->mv_part, 0, sk * tn * rows), a_f32v(out_buf, out_off + t0 * rows, tn * rows));
        }
    }
    return 0;
}

static int dispatch_q8_mma(InkSession *s, const InkTensor *w, int64_t np, int64_t rows, int64_t cols, int add,
                           PcBuffer xb_buf, int64_t xb_off, PcBuffer out_buf, int64_t out_off) {
    int64_t blocks = cols / 32;
    int64_t lrows = (int64_t)(w->nbytes / (uint64_t)(blocks * 34));
    PcBuffer dev = tensor_dev(s, w);
    int64_t rtiles = (rows + 15) / 16;
    if (np <= 16 && add == 0) {
        for (int64_t t0 = 0; t0 < np; t0 += 8) {
            int64_t tn = (np - t0 < 8) ? (np - t0) : 8;
            if (rows <= 4096 && blocks >= 16 && (size_t)(8 * tn * rows) <= s->mv_part_floats) {
                int64_t sk = 8;
                CALL(s, K_Q8_MMA_NB8_SK, rtiles * sk, a_int(rows), a_int(lrows), a_int(cols), a_int(tn), a_int(sk),
                     a_view(dev, 0, lrows * blocks * 8), a_view(dev, lrows * blocks * 32, lrows * blocks),
                     a_u32v(xb_buf, xb_off + t0 * (cols / 2), tn * (cols / 2)), a_f32v(s->mv_part, 0, sk * tn * rows));
                CALL(s, K_SK_REDUCE, tn * rows, a_int(tn * rows), a_int(sk), a_int(0),
                     a_f32v(s->mv_part, 0, sk * tn * rows), a_f32v(out_buf, out_off + t0 * rows, tn * rows));
            } else {
                CALL(s, K_Q8_MMA_NB8_SK, rtiles, a_int(rows), a_int(lrows), a_int(cols), a_int(tn), a_int(1),
                     a_view(dev, 0, lrows * blocks * 8), a_view(dev, lrows * blocks * 32, lrows * blocks),
                     a_u32v(xb_buf, xb_off + t0 * (cols / 2), tn * (cols / 2)), a_f32v(out_buf, out_off + t0 * rows, tn * rows));
            }
        }
        return 0;
    }
    if (np <= 8 && rows <= 4096 && blocks >= 16 && (size_t)(8 * np * rows) <= s->mv_part_floats) {
        int64_t sk = 8;
        CALL(s, K_Q8_MMA_NB8_SK, rtiles * sk, a_int(rows), a_int(lrows), a_int(cols), a_int(np), a_int(sk),
             a_view(dev, 0, lrows * blocks * 8), a_view(dev, lrows * blocks * 32, lrows * blocks),
             a_u32v(xb_buf, xb_off, np * (cols / 2)), a_f32v(s->mv_part, 0, sk * np * rows));
        CALL(s, K_SK_REDUCE, np * rows, a_int(np * rows), a_int(sk), a_int(add),
             a_f32v(s->mv_part, 0, sk * np * rows), a_f32v(out_buf, out_off, np * rows));
        return 0;
    }
    int64_t warps = rtiles * ((np + 15) / 16);
    CALL(s, K_Q8_MMA, warps, a_int(rows), a_int(lrows), a_int(cols), a_int(np), a_int(add),
         a_view(dev, 0, lrows * blocks * 8), a_view(dev, lrows * blocks * 32, lrows * blocks),
         a_u32v(xb_buf, xb_off, np * (cols / 2)), a_f32v(out_buf, out_off, np * rows));
    return 0;
}

static int run_moe_mma_group(InkSession *s, int ip, int64_t gu_q8, int64_t dn_q8,
                             const int *experts, int n_exp, const int *exp_head, const int *pair_next,
                             int64_t n_used) {
    const InkHParams *hp = &s->gguf.hp;
    const ExpertCache *c = &s->experts[ip];
    int64_t d = hp->n_embd, n_ff = hp->n_ff_exp;
    uint32_t h_slot[INK_MAX_BATCH * 16 + INK_MAX_EXPERTS];
    uint32_t h_base[INK_MAX_BATCH * 16 + INK_MAX_EXPERTS];
    uint32_t h_cnt[INK_MAX_BATCH * 16 + INK_MAX_EXPERTS];
    uint32_t h_tok[INK_MAX_BATCH * 16];
    uint32_t h_pair[INK_MAX_BATCH * 16];
    int n_tasks = 0, n_entries = 0;
    int is_nvfp4 = (c->gu_type == INK_CUDA_TYPE_NVFP4);
    int is_mxfp8 = (c->gu_type == INK_CUDA_TYPE_MXFP8);
    int max_chunk_cnt = 16;
    for (int i = 0; i < n_exp; i++) {
        int e = experts[i];
        uint32_t slot = (c->cap >= hp->n_expert) ? (uint32_t)e : (uint32_t)c->slot_of[e];
        int p = exp_head[e];
        while (p >= 0) {
            int base = n_entries, cnt = 0;
            while (p >= 0 && cnt < max_chunk_cnt) {
                h_tok[n_entries] = (uint32_t)(p / (int)n_used);
                h_pair[n_entries] = (uint32_t)p;
                n_entries++;
                cnt++;
                p = pair_next[p];
            }
            h_slot[n_tasks] = slot;
            h_base[n_tasks] = (uint32_t)base;
            h_cnt[n_tasks] = (uint32_t)cnt;
            n_tasks++;
        }
    }
    if (n_tasks == 0) return 0;
    uint32_t *packed = s->moe_tasks_host;
    size_t off_slot = 0;
    size_t off_base = (size_t)n_tasks;
    size_t off_cnt  = (size_t)n_tasks * 2;
    size_t off_tok  = (size_t)n_tasks * 3;
    size_t off_pair = off_tok + (size_t)n_entries;
    size_t total_w  = off_pair + (size_t)n_entries;
    memcpy(packed + off_slot, h_slot, (size_t)n_tasks * 4);
    memcpy(packed + off_base, h_base, (size_t)n_tasks * 4);
    memcpy(packed + off_cnt,  h_cnt,  (size_t)n_tasks * 4);
    memcpy(packed + off_tok,  h_tok,  (size_t)n_entries * 4);
    memcpy(packed + off_pair, h_pair, (size_t)n_entries * 4);
    if (pc_upload(s->moe_tasks, packed, total_w * 4, s->stream) != PC_OK) return host_fail(s, "upload moe tasks");
    PcArg a_slot = a_u32v(s->moe_tasks, (int64_t)off_slot, n_tasks);
    PcArg a_base = a_u32v(s->moe_tasks, (int64_t)off_base, n_tasks);
    PcArg a_cnt  = a_u32v(s->moe_tasks, (int64_t)off_cnt,  n_tasks);
    PcArg a_tok  = a_u32v(s->moe_tasks, (int64_t)off_tok,  n_entries);
    PcArg a_pair = a_u32v(s->moe_tasks, (int64_t)off_pair, n_entries);
    if (is_nvfp4) {
        int64_t gu_tot_w = (int64_t)(c->gu_bytes / 4), gu_nv_w = 2 * n_ff * (d / 8);
        int64_t dn_tot_w = (int64_t)(c->dn_bytes / 4), dn_nv_w = d * (n_ff / 8);
        float eff_sc = INK_NVFP4_GSCALE_W * INK_NVFP4_GSCALE_X;
        if (s->nvfp4_moe_swz && s->k_tc120_nvfp4_moe_gu_situ_swz_nb16) {
            PcArg gs_args[20] = {
                a_int(n_ff), a_int(d), a_f32(eff_sc), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta), a_f32(INK_NVFP4_GSCALE_X),
                a_int(gu_tot_w), a_int(gu_tot_w),
                a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_nv_w * 4, (int64_t)c->cap * gu_tot_w),
                a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 8)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 64)),
                a_slot, a_base, a_cnt, a_tok, a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                a_u32v(s->moe_hid_bf16, 0, (int64_t)n_entries * (n_ff / 8)),
                a_u32v(s->moe_hid_sc, 0, (int64_t)n_entries * (n_ff / 64)),
            };
            PcStatus st = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc120_nvfp4_moe_gu_situ_swz_nb16, (int64_t)n_tasks * (n_ff / 32), 128, gs_args, 20, s->stream, 1)
                : pc_launch_groups(s->k_tc120_nvfp4_moe_gu_situ_swz_nb16, (int64_t)n_tasks * (n_ff / 32), 128, gs_args, 20, s->stream);
            if (st != PC_OK) return host_fail(s, "ink_tc120_nvfp4_moe_gu_situ_swz_nb16(grp)");
        } else if (s->k_tc120_nvfp4_moe_gu_situ_nb16 && !s->profile) {
            PcArg gs_args[20] = {
                a_int(n_ff), a_int(d), a_f32(eff_sc), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta), a_f32(INK_NVFP4_GSCALE_X),
                a_int(gu_tot_w), a_int(gu_tot_w),
                a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_nv_w * 4, (int64_t)c->cap * gu_tot_w),
                a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 8)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 64)),
                a_slot, a_base, a_cnt, a_tok, a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                a_u32v(s->moe_hid_bf16, 0, (int64_t)n_entries * (n_ff / 8)),
                a_u32v(s->moe_hid_sc, 0, (int64_t)n_entries * (n_ff / 64)),
            };
            PcStatus st = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc120_nvfp4_moe_gu_situ_nb16, (int64_t)n_tasks * (n_ff / 64), 128, gs_args, 20, s->stream, 1)
                : pc_launch_groups(s->k_tc120_nvfp4_moe_gu_situ_nb16, (int64_t)n_tasks * (n_ff / 64), 128, gs_args, 20, s->stream);
            if (st != PC_OK) return host_fail(s, "ink_tc120_nvfp4_moe_gu_situ_nb16");
        } else {
            CALL(s, K_SM120_NVFP4_MOE_GU_NB8, (int64_t)n_tasks * ((2 * n_ff + 63) / 64),
                 a_int(n_ff), a_int(d), a_f32(eff_sc), a_int(gu_tot_w), a_int(gu_tot_w),
                 a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_nv_w * 4, (int64_t)c->cap * gu_tot_w),
                 a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 8)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 64)),
                 a_slot, a_base, a_cnt, a_tok, a_f32v(s->moe_gu_out, 0, (int64_t)n_entries * 2 * n_ff));
            CALL(s, K_MOE_SITU_NVFP4_PACK, (int64_t)n_entries * (n_ff / 64),
                 a_int(n_entries), a_int(n_ff), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta), a_f32(INK_NVFP4_GSCALE_X),
                 a_f32v(s->moe_gu_out, 0, (int64_t)n_entries * 2 * n_ff),
                 a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                 a_u32v(s->moe_hid_bf16, 0, (int64_t)n_entries * (n_ff / 8)),
                 a_u32v(s->moe_hid_sc, 0, (int64_t)n_entries * (n_ff / 64)));
        }
        if (s->nvfp4_moe_swz && s->k_tc120_nvfp4_moe_dn_swz_16_nb16) {
            PcArg dn16_args[14] = {
                a_int(d), a_int(n_ff), a_f32(eff_sc), a_int(dn_tot_w), a_int(dn_tot_w),
                a_view(c->dn, 0, (int64_t)c->cap * dn_tot_w), a_view(c->dn, dn_nv_w * 4, (int64_t)c->cap * dn_tot_w),
                a_u32v(s->moe_hid_bf16, 0, (int64_t)n_entries * (n_ff / 8)),
                a_u32v(s->moe_hid_sc, 0, (int64_t)n_entries * (n_ff / 64)),
                a_slot, a_base, a_cnt, a_pair,
                a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d),
            };
            PcStatus dnst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc120_nvfp4_moe_dn_swz_16_nb16, (int64_t)n_tasks * (d / 16), 32, dn16_args, 14, s->stream, 1)
                : pc_launch_groups(s->k_tc120_nvfp4_moe_dn_swz_16_nb16, (int64_t)n_tasks * (d / 16), 32, dn16_args, 14, s->stream);
            if (dnst != PC_OK) return host_fail(s, "ink_tc120_nvfp4_moe_dn_swz_16_nb16(grp)");
        } else {
            CALL(s, K_SM120_NVFP4_MOE_DN_NB8, (int64_t)n_tasks * ((d + 63) / 64),
                 a_int(d), a_int(n_ff), a_f32(eff_sc), a_int(dn_tot_w), a_int(dn_tot_w),
                 a_view(c->dn, 0, (int64_t)c->cap * dn_tot_w), a_view(c->dn, dn_nv_w * 4, (int64_t)c->cap * dn_tot_w),
                 a_u32v(s->moe_hid_bf16, 0, (int64_t)n_entries * (n_ff / 8)),
                 a_u32v(s->moe_hid_sc, 0, (int64_t)n_entries * (n_ff / 64)),
                 a_slot, a_base, a_cnt, a_pair,
                 a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d));
        }
        return 0;
    }
    if (is_mxfp8) {
        int64_t gu_tot_w = (int64_t)(c->gu_bytes / 4), gu_mx_w = 2 * n_ff * (d / 4);
        int64_t dn_tot_w = (int64_t)(c->dn_bytes / 4), dn_mx_w = d * (n_ff / 4);
        PcArg gs_args[18] = {
            a_int(n_ff), a_int(d), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
            a_int(gu_tot_w), a_int(gu_tot_w),
            a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_mx_w * 4, (int64_t)c->cap * gu_tot_w),
            a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 4)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 128)),
            a_slot, a_base, a_cnt, a_tok, a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
            a_u32v(s->moe_hid_bf16, 0, (int64_t)n_entries * (n_ff / 4)),
            a_u32v(s->moe_hid_sc, 0, (int64_t)n_entries * (n_ff / 128)),
        };
        PcArg dn_args[13] = {
            a_int(d), a_int(n_ff), a_int(dn_tot_w), a_int(dn_tot_w),
            a_view(c->dn, 0, (int64_t)c->cap * dn_tot_w), a_view(c->dn, dn_mx_w * 4, (int64_t)c->cap * dn_tot_w),
            a_u32v(s->moe_hid_bf16, 0, (int64_t)n_entries * (n_ff / 4)),
            a_u32v(s->moe_hid_sc, 0, (int64_t)n_entries * (n_ff / 128)),
            a_slot, a_base, a_cnt, a_pair,
            a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d),
        };
        if (s->mxfp8_moe_swz && s->k_tc120_mxfp8_moe_gu_situ_swz_nb16 && s->k_tc120_mxfp8_moe_dn_swz_16_nb16) {
            PcStatus st1 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_moe_gu_situ_swz_nb16, (int64_t)n_tasks * (n_ff / 32), 128, gs_args, 18, s->stream, 1)
                : pc_launch_groups(s->k_tc120_mxfp8_moe_gu_situ_swz_nb16, (int64_t)n_tasks * (n_ff / 32), 128, gs_args, 18, s->stream);
            if (st1 != PC_OK) return host_fail(s, "ink_tc120_mxfp8_moe_gu_situ_swz_nb16(grp)");
            PcStatus st2 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_moe_dn_swz_16_nb16, (int64_t)n_tasks * (d / 16), 32, dn_args, 13, s->stream, 1)
                : pc_launch_groups(s->k_tc120_mxfp8_moe_dn_swz_16_nb16, (int64_t)n_tasks * (d / 16), 32, dn_args, 13, s->stream);
            if (st2 != PC_OK) return host_fail(s, "ink_tc120_mxfp8_moe_dn_swz_16_nb16(grp)");
            return 0;
        }
        PcStatus st1 = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_moe_gu_situ_nb16, (int64_t)n_tasks * (n_ff / 128), 128, gs_args, 18, s->stream, 1)
            : pc_launch_groups(s->k_tc120_mxfp8_moe_gu_situ_nb16, (int64_t)n_tasks * (n_ff / 128), 128, gs_args, 18, s->stream);
        if (st1 != PC_OK) return host_fail(s, "ink_tc120_mxfp8_moe_gu_situ_nb16");
        PcStatus st2 = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_moe_dn_nb16, (int64_t)n_tasks * ((d + 63) / 64), 128, dn_args, 13, s->stream, 1)
            : pc_launch_groups(s->k_tc120_mxfp8_moe_dn_nb16, (int64_t)n_tasks * ((d + 63) / 64), 128, dn_args, 13, s->stream);
        if (st2 != PC_OK) return host_fail(s, "ink_tc120_mxfp8_moe_dn_nb16");
        return 0;
    }
    int64_t gu_words = (int64_t)((size_t)c->cap * c->gu_bytes / 4);
    int64_t dn_words = (int64_t)((size_t)c->cap * c->dn_bytes / 4);
    CALL(s, gu_q8 ? K_MOE_GU_Q8_MMA : K_MOE_GU_IQ4_MMA, (int64_t)n_tasks * ((2 * n_ff + 15) / 16),
         a_int(n_ff), a_int(d),
         a_view(c->gu, 0, gu_words), a_view(c->gu, 0, gu_words * 2),
         a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 2)),
         a_slot, a_base, a_cnt, a_tok,
         a_f32v(s->moe_gu_out, 0, (int64_t)n_entries * 2 * n_ff));
    CALL(s, K_MOE_SITU_PACK, (int64_t)n_entries * (n_ff / 2),
         a_int(n_entries), a_int(n_ff), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
         a_f32v(s->moe_gu_out, 0, (int64_t)n_entries * 2 * n_ff),
         a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
         a_u32v(s->moe_hid_bf16, 0, (int64_t)n_entries * (n_ff / 2)));
    CALL(s, dn_q8 ? K_MOE_DOWN_Q8_MMA : K_MOE_DOWN_IQ4_MMA, (int64_t)n_tasks * ((d + 15) / 16),
         a_int(d), a_int(n_ff),
         a_view(c->dn, 0, dn_words), a_view(c->dn, 0, dn_words * 2),
         a_u32v(s->moe_hid_bf16, 0, (int64_t)n_entries * (n_ff / 2)),
         a_slot, a_base, a_cnt, a_pair,
         a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d));
    return 0;
}

/* Grouped-by-expert Tensor Core MoE for prefill (np >= 2). Handles both fully
   resident layers (zero uploads) and streaming layers (in-cache hits run first,
   then misses stream in chunks of at most c->cap experts without thrashing). */
static int dispatch_moe_mma(InkSession *s, int il, int ip, int64_t np, int64_t gu_q8, int64_t dn_q8) {
    const InkHParams *hp = &s->gguf.hp;
    const InkLayerTensors *L = &s->gguf.layers[ip];
    ExpertCache *c = &s->experts[ip];
    int64_t d = hp->n_embd, n_used = hp->n_expert_used;
    int n = (int)(np * n_used);
    int streaming = c->cap < hp->n_expert;

    int is_nvfp4 = (c->gu_type == INK_CUDA_TYPE_NVFP4);
    int is_mxfp8 = (c->gu_type == INK_CUDA_TYPE_MXFP8);
    int ffn_pq = s->ffn_act_prequant;
    /* Pack MoE input activations only if ffn_norm did not already fuse RMSNorm + ActQuant. */
    if (!ffn_pq) {
        if (is_nvfp4) {
            if (!s->k_sm120_nvfp4_quant) { snprintf(s->error, sizeof s->error, "nvfp4 quant kernel unavailable"); return 1; }
            PcArg qargs[6] = {
                a_int(np), a_int(d), a_f32(INK_NVFP4_GSCALE_X),
                a_f32v(s->norm_buf, 0, np * d),
                a_u32v(s->x_bf16, 0, np * (d / 8)),
                a_u32v(s->x_act_sc, 0, np * (d / 64)),
            };
            if (pc_launch_groups(s->k_sm120_nvfp4_quant, np * (d / 64), 64, qargs, 6, s->stream) != PC_OK)
                return host_fail(s, "ink_sm120_nvfp4_quant_act_16");
        } else if (is_mxfp8) {
            if (!s->k_sm120_mxfp8_quant) { snprintf(s->error, sizeof s->error, "mxfp8 quant kernel unavailable"); return 1; }
            PcArg qargs[5] = {
                a_int(np), a_int(d),
                a_f32v(s->norm_buf, 0, np * d),
                a_u32v(s->x_bf16, 0, np * (d / 4)),
                a_u32v(s->x_act_sc, 0, np * (d / 128)),
            };
            if (pc_launch_groups(s->k_sm120_mxfp8_quant, np * (d / 128), 128, qargs, 5, s->stream) != PC_OK)
                return host_fail(s, "ink_sm120_mxfp8_quant_act_32");
        } else {
            CALL(s, K_BF16_PACK, np * (d / 2), a_int(np * (d / 2)),
                 a_f32v(s->norm_buf, 0, np * d), a_u32v(s->x_bf16, 0, np * (d / 2)));
        }
    }
    s->ffn_act_prequant = 0;

    /* Resident zero-sync 128-expert warp-ballot deduplicated MoE (np = 1..32 graph-capturable, np = 33..128 zero-sync prefill!). */
    int preplanned = s->moe_tasks_preplanned;
    s->moe_tasks_preplanned = 0;
    if (!streaming && (np <= 32 || (np <= 256 && preplanned)) && n_used <= 8 && hp->n_expert <= 128) {
        int64_t n_ff = hp->n_ff_exp;
        int64_t n_entries = (int64_t)n;
        int64_t n_tasks = (n_entries <= 256) ? n_entries : 256;
        int64_t off_slot = 0;
        int64_t off_base = n_entries;
        int64_t off_cnt  = n_entries * 2;
        int64_t off_tok  = n_entries * 3;
        int64_t off_pair = n_entries * 4;
        PcArg a_slot = a_u32v(s->moe_tasks, off_slot, n_tasks);
        PcArg a_base = a_u32v(s->moe_tasks, off_base, n_tasks);
        PcArg a_cnt  = a_u32v(s->moe_tasks, off_cnt,  n_tasks);
        PcArg a_tok  = a_u32v(s->moe_tasks, off_tok,  n_entries);
        PcArg a_pair = a_u32v(s->moe_tasks, off_pair, n_entries);
        if (!preplanned) {
            CALL(s, K_WB_MOE_DEDUP_128, 1, a_int(hp->n_expert), a_int(n_used), a_int(np),
                 a_u32v(s->moe_ids, 0, n_entries), a_slot, a_base, a_cnt, a_tok, a_pair);
        }
        if (is_nvfp4) {
            int64_t gu_tot_w = (int64_t)(c->gu_bytes / 4), gu_nv_w = 2 * n_ff * (d / 8);
            int64_t dn_tot_w = (int64_t)(c->dn_bytes / 4), dn_nv_w = d * (n_ff / 8);
            float eff_sc = INK_NVFP4_GSCALE_W * INK_NVFP4_GSCALE_X;
            if (s->nvfp4_moe_swz && s->k_tc120_nvfp4_moe_gu_situ_swz_nb16) {
                PcArg gs_args[20] = {
                    a_int(n_ff), a_int(d), a_f32(eff_sc), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta), a_f32(INK_NVFP4_GSCALE_X),
                    a_int(gu_tot_w), a_int(gu_tot_w),
                    a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_nv_w * 4, (int64_t)c->cap * gu_tot_w),
                    a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 8)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 64)),
                    a_slot, a_base, a_cnt, a_tok, a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                    a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 8)),
                    a_u32v(s->moe_hid_sc, 0, n_entries * (n_ff / 64)),
                };
                PcStatus st = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_nvfp4_moe_gu_situ_swz_nb16, n_tasks * (n_ff / 32), 128, gs_args, 20, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_nvfp4_moe_gu_situ_swz_nb16, n_tasks * (n_ff / 32), 128, gs_args, 20, s->stream);
                if (st != PC_OK) return host_fail(s, "ink_tc120_nvfp4_moe_gu_situ_swz_nb16");
            } else if (s->k_tc120_nvfp4_moe_gu_situ_32_nb16 && !s->profile) {
                PcArg gs_args[20] = {
                    a_int(n_ff), a_int(d), a_f32(eff_sc), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta), a_f32(INK_NVFP4_GSCALE_X),
                    a_int(gu_tot_w), a_int(gu_tot_w),
                    a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_nv_w * 4, (int64_t)c->cap * gu_tot_w),
                    a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 8)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 64)),
                    a_slot, a_base, a_cnt, a_tok, a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                    a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 8)),
                    a_u32v(s->moe_hid_sc, 0, n_entries * (n_ff / 64)),
                };
                PcStatus st = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_nvfp4_moe_gu_situ_32_nb16, n_tasks * (n_ff / 32), 128, gs_args, 20, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_nvfp4_moe_gu_situ_32_nb16, n_tasks * (n_ff / 32), 128, gs_args, 20, s->stream);
                if (st != PC_OK) return host_fail(s, "ink_tc120_nvfp4_moe_gu_situ_32_nb16");
            } else if (s->k_tc120_nvfp4_moe_gu_situ_nb16 && !s->profile) {
                PcArg gs_args[20] = {
                    a_int(n_ff), a_int(d), a_f32(eff_sc), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta), a_f32(INK_NVFP4_GSCALE_X),
                    a_int(gu_tot_w), a_int(gu_tot_w),
                    a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_nv_w * 4, (int64_t)c->cap * gu_tot_w),
                    a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 8)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 64)),
                    a_slot, a_base, a_cnt, a_tok, a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                    a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 8)),
                    a_u32v(s->moe_hid_sc, 0, n_entries * (n_ff / 64)),
                };
                PcStatus st = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_nvfp4_moe_gu_situ_nb16, n_tasks * (n_ff / 64), 128, gs_args, 20, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_nvfp4_moe_gu_situ_nb16, n_tasks * (n_ff / 64), 128, gs_args, 20, s->stream);
                if (st != PC_OK) return host_fail(s, "ink_tc120_nvfp4_moe_gu_situ_nb16");
            } else {
                CALL(s, K_SM120_NVFP4_MOE_GU_NB8, n_tasks * ((2 * n_ff + 63) / 64),
                     a_int(n_ff), a_int(d), a_f32(eff_sc), a_int(gu_tot_w), a_int(gu_tot_w),
                     a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_nv_w * 4, (int64_t)c->cap * gu_tot_w),
                     a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 8)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 64)),
                     a_slot, a_base, a_cnt, a_tok, a_f32v(s->moe_gu_out, 0, n_entries * 2 * n_ff));
                CALL(s, K_MOE_SITU_NVFP4_PACK, n_entries * (n_ff / 64),
                     a_int(n_entries), a_int(n_ff), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta), a_f32(INK_NVFP4_GSCALE_X),
                     a_f32v(s->moe_gu_out, 0, n_entries * 2 * n_ff),
                     a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                     a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 8)),
                     a_u32v(s->moe_hid_sc, 0, n_entries * (n_ff / 64)));
            }
            if (s->nvfp4_moe_swz && s->k_tc120_nvfp4_moe_dn_swz_16_nb16) {
                PcArg dn16_args[14] = {
                    a_int(d), a_int(n_ff), a_f32(eff_sc), a_int(dn_tot_w), a_int(dn_tot_w),
                    a_view(c->dn, 0, (int64_t)c->cap * dn_tot_w), a_view(c->dn, dn_nv_w * 4, (int64_t)c->cap * dn_tot_w),
                    a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 8)),
                    a_u32v(s->moe_hid_sc, 0, n_entries * (n_ff / 64)),
                    a_slot, a_base, a_cnt, a_pair,
                    a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d),
                };
                PcStatus dnst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_nvfp4_moe_dn_swz_16_nb16, n_tasks * (d / 16), 32, dn16_args, 14, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_nvfp4_moe_dn_swz_16_nb16, n_tasks * (d / 16), 32, dn16_args, 14, s->stream);
                if (dnst != PC_OK) return host_fail(s, "ink_tc120_nvfp4_moe_dn_swz_16_nb16");
            } else if (s->k_tc120_nvfp4_moe_dn_32_nb16 && !s->profile) {
                PcArg dn32_args[14] = {
                    a_int(d), a_int(n_ff), a_f32(eff_sc), a_int(dn_tot_w), a_int(dn_tot_w),
                    a_view(c->dn, 0, (int64_t)c->cap * dn_tot_w), a_view(c->dn, dn_nv_w * 4, (int64_t)c->cap * dn_tot_w),
                    a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 8)),
                    a_u32v(s->moe_hid_sc, 0, n_entries * (n_ff / 64)),
                    a_slot, a_base, a_cnt, a_pair,
                    a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d),
                };
                PcStatus dnst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_nvfp4_moe_dn_32_nb16, n_tasks * ((d + 31) / 32), 64, dn32_args, 14, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_nvfp4_moe_dn_32_nb16, n_tasks * ((d + 31) / 32), 64, dn32_args, 14, s->stream);
                if (dnst != PC_OK) return host_fail(s, "ink_tc120_nvfp4_moe_dn_32_nb16");
            } else {
                CALL(s, K_SM120_NVFP4_MOE_DN_NB8, n_tasks * ((d + 63) / 64),
                     a_int(d), a_int(n_ff), a_f32(eff_sc), a_int(dn_tot_w), a_int(dn_tot_w),
                     a_view(c->dn, 0, (int64_t)c->cap * dn_tot_w), a_view(c->dn, dn_nv_w * 4, (int64_t)c->cap * dn_tot_w),
                     a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 8)),
                     a_u32v(s->moe_hid_sc, 0, n_entries * (n_ff / 64)),
                     a_slot, a_base, a_cnt, a_pair,
                     a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d));
            }
        } else if (is_mxfp8) {
            int64_t gu_tot_w = (int64_t)(c->gu_bytes / 4), gu_mx_w = 2 * n_ff * (d / 4);
            int64_t dn_tot_w = (int64_t)(c->dn_bytes / 4), dn_mx_w = d * (n_ff / 4);
            PcArg gs_args[18] = {
                a_int(n_ff), a_int(d), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
                a_int(gu_tot_w), a_int(gu_tot_w),
                a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_mx_w * 4, (int64_t)c->cap * gu_tot_w),
                a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 4)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 128)),
                a_slot, a_base, a_cnt, a_tok, a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 4)),
                a_u32v(s->moe_hid_sc, 0, n_entries * (n_ff / 128)),
            };
            PcArg dn_args[13] = {
                a_int(d), a_int(n_ff), a_int(dn_tot_w), a_int(dn_tot_w),
                a_view(c->dn, 0, (int64_t)c->cap * dn_tot_w), a_view(c->dn, dn_mx_w * 4, (int64_t)c->cap * dn_tot_w),
                a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 4)),
                a_u32v(s->moe_hid_sc, 0, n_entries * (n_ff / 128)),
                a_slot, a_base, a_cnt, a_pair,
                a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d),
            };
            if (s->mxfp8_moe_swz && s->k_tc120_mxfp8_moe_gu_situ_swz_nb16 && s->k_tc120_mxfp8_moe_dn_swz_16_nb16) {
                PcStatus st1 = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_moe_gu_situ_swz_nb16, n_tasks * (n_ff / 32), 128, gs_args, 18, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_mxfp8_moe_gu_situ_swz_nb16, n_tasks * (n_ff / 32), 128, gs_args, 18, s->stream);
                if (st1 != PC_OK) return host_fail(s, "ink_tc120_mxfp8_moe_gu_situ_swz_nb16");
                PcStatus st2 = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_moe_dn_swz_16_nb16, n_tasks * (d / 16), 32, dn_args, 13, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_mxfp8_moe_dn_swz_16_nb16, n_tasks * (d / 16), 32, dn_args, 13, s->stream);
                if (st2 != PC_OK) return host_fail(s, "ink_tc120_mxfp8_moe_dn_swz_16_nb16");
            } else {
                PcStatus st1 = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_moe_gu_situ_nb16, n_tasks * (n_ff / 128), 128, gs_args, 18, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_mxfp8_moe_gu_situ_nb16, n_tasks * (n_ff / 128), 128, gs_args, 18, s->stream);
                if (st1 != PC_OK) return host_fail(s, "ink_tc120_mxfp8_moe_gu_situ_nb16");
                PcStatus st2 = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_moe_dn_nb16, n_tasks * ((d + 63) / 64), 128, dn_args, 13, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_mxfp8_moe_dn_nb16, n_tasks * ((d + 63) / 64), 128, dn_args, 13, s->stream);
                if (st2 != PC_OK) return host_fail(s, "ink_tc120_mxfp8_moe_dn_nb16");
            }
        } else if (ffn_pq == 2 && s->dp4a_q8_ready && np >= s->s8mma_moe_min_np &&
                   s->k_tc_moe_gu_situ_s8mma_nb16 && s->k_tc_moe_dn_s8mma_nb16) {
            int64_t gu_words = (int64_t)((size_t)c->cap * c->gu_bytes / 4);
            int64_t dn_words = (int64_t)((size_t)c->cap * c->dn_bytes / 4);
            PcArg gs_args[17] = {
                a_int(n_ff), a_int(d), a_int(gu_q8 ? 1 : 0),
                a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
                a_view(c->gu, 0, gu_words), a_view(c->gu, 0, gu_words * 2),
                a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 4)),
                a_u16v(s->x_act_sc, 0, (int64_t)s->batch * (d / 32)),
                a_slot, a_base, a_cnt, a_tok, a_pair,
                a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 4)),
                a_u16v(s->moe_hid_sc, 0, n_entries * (n_ff / 32)),
            };
            PcStatus st1 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_moe_gu_situ_s8mma_nb16, n_tasks * (n_ff / 32), 128, gs_args, 17, s->stream, 1)
                : pc_launch_groups(s->k_tc_moe_gu_situ_s8mma_nb16, n_tasks * (n_ff / 32), 128, gs_args, 17, s->stream);
            if (st1 != PC_OK) return host_fail(s, "ink_tc_moe_gu_situ_s8mma_nb16");
            PcArg dn_args[12] = {
                a_int(d), a_int(n_ff), a_int(dn_q8 ? 1 : 0),
                a_view(c->dn, 0, dn_words), a_view(c->dn, 0, dn_words * 2),
                a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 4)),
                a_u16v(s->moe_hid_sc, 0, n_entries * (n_ff / 32)),
                a_slot, a_base, a_cnt, a_pair,
                a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d),
            };
            PcStatus st2 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_moe_dn_s8mma_nb16, n_tasks * ((d + 63) / 64), 128, dn_args, 12, s->stream, 1)
                : pc_launch_groups(s->k_tc_moe_dn_s8mma_nb16, n_tasks * ((d + 63) / 64), 128, dn_args, 12, s->stream);
            if (st2 != PC_OK) return host_fail(s, "ink_tc_moe_dn_s8mma_nb16");
        } else if (ffn_pq == 2 && s->dp4a_q8_ready && s->k_tc_moe_gu_situ_dp4a_nb16 && s->k_tc_moe_dn_dp4a_nb16) {
            int64_t gu_words = (int64_t)((size_t)c->cap * c->gu_bytes / 4);
            int64_t dn_words = (int64_t)((size_t)c->cap * c->dn_bytes / 4);
            PcArg gs_args[17] = {
                a_int(n_ff), a_int(d), a_int(gu_q8 ? 1 : 0),
                a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
                a_view(c->gu, 0, gu_words), a_view(c->gu, 0, gu_words * 2),
                a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 4)),
                a_u16v(s->x_act_sc, 0, (int64_t)s->batch * (d / 32)),
                a_slot, a_base, a_cnt, a_tok, a_pair,
                a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 4)),
                a_u16v(s->moe_hid_sc, 0, n_entries * (n_ff / 32)),
            };
            PcStatus st1 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_moe_gu_situ_dp4a_nb16, n_tasks * (n_ff / 32), 256, gs_args, 17, s->stream, 1)
                : pc_launch_groups(s->k_tc_moe_gu_situ_dp4a_nb16, n_tasks * (n_ff / 32), 256, gs_args, 17, s->stream);
            if (st1 != PC_OK) return host_fail(s, "ink_tc_moe_gu_situ_dp4a_nb16");
            PcArg dn_args[12] = {
                a_int(d), a_int(n_ff), a_int(dn_q8 ? 1 : 0),
                a_view(c->dn, 0, dn_words), a_view(c->dn, 0, dn_words * 2),
                a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 4)),
                a_u16v(s->moe_hid_sc, 0, n_entries * (n_ff / 32)),
                a_slot, a_base, a_cnt, a_pair,
                a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d),
            };
            PcStatus st2 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_moe_dn_dp4a_nb16, n_tasks * ((d + 31) / 32), 128, dn_args, 12, s->stream, 1)
                : pc_launch_groups(s->k_tc_moe_dn_dp4a_nb16, n_tasks * ((d + 31) / 32), 128, dn_args, 12, s->stream);
            if (st2 != PC_OK) return host_fail(s, "ink_tc_moe_dn_dp4a_nb16");
        } else {
            int64_t gu_words = (int64_t)((size_t)c->cap * c->gu_bytes / 4);
            int64_t dn_words = (int64_t)((size_t)c->cap * c->dn_bytes / 4);
            int gu_k = gu_q8 ? K_MOE_GU_Q8_MMA : ((np <= 8) ? K_MOE_GU_IQ4_NB8 : K_MOE_GU_IQ4_MMA);
            int dn_k = dn_q8 ? K_MOE_DOWN_Q8_MMA : ((np <= 8) ? K_MOE_DOWN_IQ4_NB8 : K_MOE_DOWN_IQ4_MMA);
            CALL(s, gu_k, n_tasks * ((2 * n_ff + 15) / 16),
                 a_int(n_ff), a_int(d),
                 a_view(c->gu, 0, gu_words), a_view(c->gu, 0, gu_words * 2),
                 a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 2)),
                 a_slot, a_base, a_cnt, a_tok,
                 a_f32v(s->moe_gu_out, 0, n_entries * 2 * n_ff));
            CALL(s, K_MOE_SITU_PACK, n_entries * (n_ff / 2),
                 a_int(n_entries), a_int(n_ff), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
                 a_f32v(s->moe_gu_out, 0, n_entries * 2 * n_ff),
                 a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                 a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 2)));
            CALL(s, dn_k, n_tasks * ((d + 15) / 16),
                 a_int(d), a_int(n_ff),
                 a_view(c->dn, 0, dn_words), a_view(c->dn, 0, dn_words * 2),
                 a_u32v(s->moe_hid_bf16, 0, n_entries * (n_ff / 2)),
                 a_slot, a_base, a_cnt, a_pair,
                 a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d));
        }
        int ablate_ip = (s->has_ablate && ip < 32 && (s->ablate_has_layer[ip] & INK_ABLATE_MOE));
        PcArg tree_arg = (s->tree_active && s->tree_desc_buf) ? a_u32v(s->tree_desc_buf, 0, 64) : a_u32v(s->dummy_f32, 0, 64);
        int64_t mr_log_flags = (s->spec_recording ? 1 : 0) | (s->tree_active ? 2 : 0);
        if (ablate_ip) {
            CALL(s, K_MOE_SUM_DOWN, np * d, a_int(d), a_int(np), a_int(n_used),
                 a_f32v(s->moe_down_out, 0, np * n_used * d), a_f32v(s->o_raw, 0, np * d));
            CALL(s, K_ABLATE_DIR, np, a_int(d), a_int((int64_t)(1 + ip) * d),
                 a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d), a_f32v(s->o_raw, 0, np * d));
            if (s->k_tc_attn_post_nb16) {
                int64_t n_kv = hp->n_head_kv * hp->head_dim;
                int64_t slot_ch = 2 * n_kv + 2 * d;
                int64_t lcap = s->spec_log_cap > 0 ? s->spec_log_cap : 16;
                int64_t log_off = (int64_t)il * lcap * slot_ch + 2 * lcap * n_kv + lcap * d;
                int64_t rg = (d + 63) / 64;
                PcArg apa[12] = {
                    a_int(d), a_int(np), a_int(1), a_int(0), a_int(mr_log_flags),
                    a_f32v(s->o_raw, 0, np * d),
                    a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
                    s->spec_recording ? a_f32v(s->spec_raw_log, log_off, lcap * d) : a_f32v(s->dummy_f32, 0, 64),
                    a_f32v(s->cur, 0, np * d), a_f32v(s->dummy_f32, 0, 64), tree_arg,
                };
                PcStatus apst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                    : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
                if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16(moe_ablate)");
            } else if (s->spec_recording) {
                int64_t n_kv = hp->n_head_kv * hp->head_dim;
                int64_t slot_ch = 2 * n_kv + 2 * d;
                int64_t lcap = s->spec_log_cap > 0 ? s->spec_log_cap : 16;
                int64_t log_off = (int64_t)il * lcap * slot_ch + 2 * lcap * n_kv + lcap * d;
                CALL(s, K_ATTN_POST_LOG, d, a_int(d), a_int(np), a_int(0),
                     a_f32v(s->o_raw, 0, np * d), a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
                     a_f32v(s->spec_raw_log, log_off, lcap * d), a_f32v(s->cur, 0, np * d), a_f32v(s->dummy_f32, 0, 64));
            } else {
                CALL(s, K_MOE_POST, d, a_int(d), a_int(np), a_f32v(s->o_raw, 0, np * d),
                     a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
                     a_f32v(s->cur, 0, np * d), a_f32v(s->cur, 0, np * d));
            }
        } else if (s->k_tc_moe_reduce_post_par && np >= 8 && np <= 256) {
            int64_t n_kv = hp->n_head_kv * hp->head_dim;
            int64_t slot_ch = 2 * n_kv + 2 * d;
            int64_t lcap = s->spec_log_cap > 0 ? s->spec_log_cap : 16;
            int64_t bak_off = ((int64_t)il * slot_ch + 2 * n_kv + d) * 3;
            int64_t log_off = (int64_t)il * lcap * slot_ch + 2 * lcap * n_kv + lcap * d;
            int64_t rg32 = (d + 31) / 32;
            PcArg mpa[11] = {
                a_int(d), a_int(np), a_int(n_used), a_int(mr_log_flags),
                a_f32v(s->moe_down_out, 0, np * n_used * d),
                a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
                s->spec_recording ? a_f32v(s->spec_conv_bak, bak_off, d * 3) : a_f32v(s->dummy_f32, 0, 64),
                s->spec_recording ? a_f32v(s->spec_raw_log, log_off, lcap * d) : a_f32v(s->dummy_f32, 0, 64),
                a_f32v(s->cur, 0, np * d), tree_arg,
            };
            PcStatus mpst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_moe_reduce_post_par, rg32, 128, mpa, 11, s->stream, 1)
                : pc_launch_groups(s->k_tc_moe_reduce_post_par, rg32, 128, mpa, 11, s->stream);
            if (mpst != PC_OK) return host_fail(s, "ink_tc_moe_reduce_post_par");
        } else if (s->k_tc_moe_reduce_post_nb16 && np <= 256) {
            int64_t n_kv = hp->n_head_kv * hp->head_dim;
            int64_t slot_ch = 2 * n_kv + 2 * d;
            int64_t lcap = s->spec_log_cap > 0 ? s->spec_log_cap : 16;
            int64_t bak_off = ((int64_t)il * slot_ch + 2 * n_kv + d) * 3;
            int64_t log_off = (int64_t)il * lcap * slot_ch + 2 * lcap * n_kv + lcap * d;
            int64_t rg = (d + 63) / 64;
            PcArg mra[11] = {
                a_int(d), a_int(np), a_int(n_used), a_int(mr_log_flags),
                a_f32v(s->moe_down_out, 0, np * n_used * d),
                a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
                s->spec_recording ? a_f32v(s->spec_conv_bak, bak_off, d * 3) : a_f32v(s->dummy_f32, 0, 64),
                s->spec_recording ? a_f32v(s->spec_raw_log, log_off, lcap * d) : a_f32v(s->dummy_f32, 0, 64),
                a_f32v(s->cur, 0, np * d), tree_arg,
            };
            PcStatus mrst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_moe_reduce_post_nb16, rg, 64, mra, 11, s->stream, 1)
                : pc_launch_groups(s->k_tc_moe_reduce_post_nb16, rg, 64, mra, 11, s->stream);
            if (mrst != PC_OK) return host_fail(s, "ink_tc_moe_reduce_post_nb16");
        } else if (s->spec_recording) {
            int64_t n_kv = hp->n_head_kv * hp->head_dim;
            int64_t slot_ch = 2 * n_kv + 2 * d;
            int64_t lcap = s->spec_log_cap > 0 ? s->spec_log_cap : 16;
            int64_t bak_off = ((int64_t)il * slot_ch + 2 * n_kv + d) * 3;
            int64_t log_off = (int64_t)il * lcap * slot_ch + 2 * lcap * n_kv + lcap * d;
            CALL(s, K_MOE_REDUCE_POST_LOG, d, a_int(d), a_int(np), a_int(n_used),
                 a_f32v(s->moe_down_out, 0, np * n_used * d),
                 a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
                 a_f32v(s->spec_conv_bak, bak_off, d * 3),
                 a_f32v(s->spec_raw_log, log_off, lcap * d),
                 a_f32v(s->cur, 0, np * d));
        } else {
            CALL(s, K_MOE_REDUCE_POST, d, a_int(d), a_int(np), a_int(n_used),
                 a_f32v(s->moe_down_out, 0, np * n_used * d),
                 a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
                 a_f32v(s->cur, 0, np * d));
        }
        return 0;
    }

    uint32_t ids[INK_MAX_BATCH * 16];
    static float logits[INK_MAX_BATCH * INK_MAX_EXPERTS];
    double began = s->profile ? pc_seconds() : 0.0;
    if (pc_download(ids, s->moe_ids, (size_t)n * 4, s->stream) != PC_OK) return host_fail(s, "read expert ids");
    if (streaming && pc_download(logits, s->router_logits, (size_t)np * (size_t)hp->n_expert * 4, s->stream) != PC_OK)
        return host_fail(s, "read router logits");
    if (pc_sync_stream(s->stream) != PC_OK) return host_fail(s, "sync expert ids");
    if (streaming) {
        for (int t = 0; t < (int)np; t++) {
            const float *row = logits + (size_t)t * (size_t)hp->n_expert;
            for (int e = 0; e < hp->n_expert; e++)
                c->liking[e] = c->liking_set ? c->liking[e] + INK_LIKING_RATE * (row[e] - c->liking[e]) : row[e];
            c->liking_set = 1;
        }
    }

    int exp_head[INK_MAX_EXPERTS], exp_cnt[INK_MAX_EXPERTS], pair_next[INK_MAX_BATCH * 16];
    for (int e = 0; e < hp->n_expert; e++) { exp_head[e] = -1; exp_cnt[e] = 0; }
    for (int p = n - 1; p >= 0; p--) {
        uint32_t e = ids[p];
        if (e >= (uint32_t)hp->n_expert) {
            snprintf(s->error, sizeof s->error, "router chose expert %u of %lld", e, (long long)hp->n_expert);
            return 1;
        }
        pair_next[p] = exp_head[e];
        exp_head[e] = p;
        exp_cnt[e]++;
    }

    int hits[INK_MAX_EXPERTS], misses[INK_MAX_EXPERTS];
    int n_hits = 0, n_misses = 0;
    s->tick++;
    uint64_t hit_tick = s->tick;
    for (int e = 0; e < hp->n_expert; e++) {
        if (exp_head[e] < 0) continue;
        if (!streaming || c->slot_of[e] >= 0) {
            hits[n_hits++] = e;
            if (streaming) { c->used[c->slot_of[e]] = hit_tick; s->expert_hits += (uint64_t)exp_cnt[e]; }
        } else {
            misses[n_misses++] = e;
        }
    }
    if (s->profile && streaming) s->prof_stream_seconds += pc_seconds() - began;

    /* Pass 1: every active expert already in VRAM. */
    int need_sync = 0;
    if (n_hits > 0) {
        if (run_moe_mma_group(s, ip, gu_q8, dn_q8, hits, n_hits, exp_head, pair_next, n_used) != 0) return 1;
        need_sync = 1;
    }

    /* Pass 2+: upload missed experts in chunks of at most c->cap and run them. */
    for (int at = 0; at < n_misses; ) {
        int chunk = n_misses - at;
        if (chunk > c->cap) chunk = c->cap;
        double mbegan = s->profile ? pc_seconds() : 0.0;
        uint64_t prev_tick = s->tick;
        s->tick++;
        for (int m = 0; m < chunk; m++) {
            int e = misses[at + m];
            int slot = 0;
            for (int i = 1; i < c->cap; i++) {
                if (c->used[i] > c->used[slot]) continue;
                if (c->used[i] < c->used[slot] || c->expert_in[slot] < 0) { slot = i; continue; }
                if (c->expert_in[i] < 0 || c->liking[c->expert_in[i]] < c->liking[c->expert_in[slot]]) slot = i;
            }
            if (need_sync && c->used[slot] >= prev_tick) {
                if (pc_sync_stream(s->stream) != PC_OK) return host_fail(s, "sync before evict");
                need_sync = 0;
            }
            if (c->expert_in[slot] >= 0) c->slot_of[c->expert_in[slot]] = -1;
            if (load_expert(s, ip, e, slot)) return 1;
            c->slot_of[e] = (int16_t)slot;
            c->expert_in[slot] = (int16_t)e;
            c->used[slot] = s->tick;
            s->expert_misses++;
            if (exp_cnt[e] > 1) s->expert_hits += (uint64_t)(exp_cnt[e] - 1);
            s->expert_upload_bytes += c->gu_bytes + c->dn_bytes;
        }
        if (s->profile) s->prof_stream_seconds += pc_seconds() - mbegan;
        if (run_moe_mma_group(s, ip, gu_q8, dn_q8, misses + at, chunk, exp_head, pair_next, n_used) != 0) return 1;
        need_sync = 1;
        at += chunk;
    }

    if (s->has_ablate && ip < 32 && (s->ablate_has_layer[ip] & INK_ABLATE_MOE)) {
        CALL(s, K_MOE_SUM_DOWN, np * d, a_int(d), a_int(np), a_int(n_used),
             a_f32v(s->moe_down_out, 0, np * n_used * d), a_f32v(s->o_raw, 0, np * d));
        CALL(s, K_ABLATE_DIR, np, a_int(d), a_int((int64_t)(1 + ip) * d),
             a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d), a_f32v(s->o_raw, 0, np * d));
        CALL(s, K_MOE_POST, d, a_int(d), a_int(np), a_f32v(s->o_raw, 0, np * d),
             a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
             a_f32v(s->cur, 0, np * d), a_f32v(s->cur, 0, np * d));
    } else {
        CALL(s, K_MOE_REDUCE_POST, d, a_int(d), a_int(np), a_int(n_used),
             a_f32v(s->moe_down_out, 0, np * n_used * d),
             a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
             a_f32v(s->cur, 0, np * d));
    }
    return 0;
}

/* First half of one logical layer il (physical layer ip): attention through
   the MoE router. Everything here stays on the device; during CUDA Graph
   capture (`s->capturing`), position-dependent kernels read `s->dev_pos`. */
static int dispatch_layer_pre(InkSession *s, int il, int ip, int64_t np, int *n_blocks, int has_messages) {
    const InkHParams *hp = &s->gguf.hp;
    const InkLayerTensors *L = &s->gguf.layers[ip];
    int64_t d = hp->n_embd;
    int64_t nd = np * d;
    int64_t stack = (int64_t)s->batch * d; /* one entry of a block or message stack */
    int64_t n_head = hp->n_head;
    int64_t n_head_kv = hp->n_head_kv;
    int64_t hd = hp->head_dim;
    int64_t n_q = n_head * hd;
    int64_t n_kv = n_head_kv * hd;
    int64_t n_rel = hp->rel_len;
    int64_t n_dyn = n_head_kv * hp->conv_len;
    int is_swa = hp->is_swa[ip];
    int64_t pos_arg = s->capturing ? -1 : (int64_t)s->pos;

    /* Attention inputs. SWA mixes one vector for Q, K and V; full attention
       mixes three. With messages each input then passes its own gate. Then
       the input RMSNorms, into inp3b. */
    int one = is_swa || !L->attn_res_query.present; /* Q, K and V start as the same vector */
    int use_mma = np >= 1 && !s->no_mma && !s->oracle_q8 && !s->no_tables && d % 32 == 0;
    int k_dyn = !is_swa && L->attn_k_conv_proj.present;
    int v_dyn = !is_swa && L->attn_v_conv_proj.present;
    int attn_is_mxfp8 = (L->attn_q.type == INK_CUDA_TYPE_MXFP8);
    int attn_norm_done = 0;
    int attn_act_is_q8 = 0;
    if (s->msg_attn_prefused) {
        s->msg_attn_prefused = 0;
        s->ctrl_rms_precomputed = 1;
    } else if (L->attn_res_query.present && !has_messages && use_mma && attn_is_mxfp8 &&
        (d % 128) == 0 && d <= 2304 && s->k_tc120_mix_rmsn_mxfp8 && !s->profile) {
        int same0 = one && is_swa;
        int variant0 = same0 ? 0 : 1;
        int write_f32 = (s->proj_list[ip][variant0].n_mats > 0 &&
                         (!s->proj_list[ip][variant0].is_iq4 || np <= 8) &&
                         (!s->proj_list[ip][variant0].is_mxfp8 || np <= 32 || s->mxfp8_attn_swz)) ? 0 : 1;
        int64_t nq = is_swa ? 1 : 3;
        const InkTensor *nq_w = is_swa ? &L->attn_norm : &L->attn_q_inp_norm;
        const InkTensor *nk_w = is_swa ? &L->attn_norm : &L->attn_k_inp_norm;
        const InkTensor *nv_w = is_swa ? &L->attn_norm : &L->attn_v_inp_norm;
        PcArg margs[18] = {
            a_int(d), a_int(*n_blocks), a_int(nq), a_int(np), a_int(stack),
            a_int(same0), a_int(write_f32), a_f32(hp->rms_eps),
            a_int(arena_at(s, nq_w)), a_int(arena_at(s, nk_w)), a_int(arena_at(s, nv_w)),
            a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
            a_f32v(s->cur, 0, nd),
            a_tensor_f32(s, &L->attn_res_query),
            a_arena(s),
            a_f32v(s->inp3b, 0, 3 * stack),
            a_u32v(s->x_bf16, 0, 3 * (stack / 4)),
            a_u32v(s->x_act_sc, 0, 3 * (stack / 128)),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc120_mix_rmsn_mxfp8, np * nq, 256, margs, 18, s->stream, 1)
            : pc_launch_groups(s->k_tc120_mix_rmsn_mxfp8, np * nq, 256, margs, 18, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_tc120_mix_rmsn_mxfp8");
        attn_norm_done = 1;
    } else if (L->attn_res_query.present && !has_messages && use_mma && !attn_is_mxfp8 &&
               s->dp4a_q8_ready && np <= 256 && (d % 32) == 0 && d <= 2304 &&
               s->proj_list[ip][(one && is_swa) ? 0 : 1].n_mats > 0 &&
               !s->proj_list[ip][(one && is_swa) ? 0 : 1].is_mxfp8 &&
               !s->proj_list[ip][(one && is_swa) ? 0 : 1].is_iq4) {
        int same0 = one && is_swa;
        int64_t nq = is_swa ? 1 : 3;
        const InkTensor *nq_w = is_swa ? &L->attn_norm : &L->attn_q_inp_norm;
        const InkTensor *nk_w = is_swa ? &L->attn_norm : &L->attn_k_inp_norm;
        const InkTensor *nv_w = is_swa ? &L->attn_norm : &L->attn_v_inp_norm;
        PcArg margs[18] = {
            a_int(d), a_int(*n_blocks), a_int(nq), a_int(np), a_int(stack),
            a_int(same0), a_int(0), a_f32(hp->rms_eps),
            a_int(arena_at(s, nq_w)), a_int(arena_at(s, nk_w)), a_int(arena_at(s, nv_w)),
            a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
            a_f32v(s->cur, 0, nd),
            a_tensor_f32(s, &L->attn_res_query),
            a_arena(s),
            a_f32v(s->inp3b, 0, 3 * stack),
            a_u32v(s->x_bf16, 0, 3 * (stack / 4)),
            a_u16v(s->x_act_sc, 0, 3 * (stack / 32)),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_mix_rmsn_q8_1, np * nq, 768, margs, 18, s->stream, 1)
            : pc_launch_groups(s->k_tc_mix_rmsn_q8_1, np * nq, 768, margs, 18, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_tc_mix_rmsn_q8_1(attn)");
        attn_norm_done = 1;
        attn_act_is_q8 = 1;
    } else if (L->attn_res_query.present && has_messages && s->k_tc_mix_ctrl_rms && !s->profile &&
               use_mma && d <= 2304 && hp->gate_rank == 64 && np <= 32 && s->ctrl_inv &&
               (size_t)(4 * 3 * np * hp->gate_rank) <= s->mv_part_floats) {
        int64_t nq = is_swa ? 1 : 3;
        PcArg margs[12] = {
            a_int(d), a_int(*n_blocks), a_int(nq), a_int(np), a_int(stack), a_int(0),
            a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
            a_f32v(s->cur, 0, nd),
            a_tensor_f32(s, &L->attn_res_query),
            a_f32v(s->messages, 0, 4 * stack),
            a_f32v(s->inp3, 0, 3 * stack),
            a_f32v(s->ctrl_inv, 0, 3 * np * 2),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_mix_ctrl_rms, np * nq, 256, margs, 12, s->stream, 1)
            : pc_launch_groups(s->k_tc_mix_ctrl_rms, np * nq, 256, margs, 12, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_tc_mix_ctrl_rms(attn)");
        s->ctrl_rms_precomputed = 1;
    } else if (L->attn_res_query.present) {
        int64_t nq = is_swa ? 1 : 3;
        CALL(s, K_MIX, np * nq, a_int(d), a_int(*n_blocks), a_int(nq), a_int(stack),
             a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
             a_f32v(s->cur, 0, nd),
             a_tensor_f32(s, &L->attn_res_query),
             a_f32v(s->inp3, 0, 3 * stack));
    } else {
        CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->inp3, 0, nd));
    }
    PcBuffer norm_src = s->inp3;
    if (has_messages) {
        if (dispatch_control(s, L, 0, 3, one, np, s->inp3, s->inp3b)) return 1;
        norm_src = s->inp3b;
        one = 0;
    }
    int same = one && is_swa; /* one input and one norm: Q, K and V share a vector */
    int variant = same ? 0 : 1;
    if (!attn_norm_done) {
        const InkTensor *nq_w = is_swa ? &L->attn_norm : &L->attn_q_inp_norm;
        const InkTensor *nk_w = is_swa ? &L->attn_norm : &L->attn_k_inp_norm;
        const InkTensor *nv_w = is_swa ? &L->attn_norm : &L->attn_v_inp_norm;
        int write_f32 = (use_mma && s->proj_list[ip][variant].n_mats > 0 &&
                         (!s->proj_list[ip][variant].is_iq4 || np <= 8) &&
                         (!s->proj_list[ip][variant].is_mxfp8 || np <= 32 || s->mxfp8_attn_swz)) ? 0 : 1;
        if (use_mma && attn_is_mxfp8 && (d % 128) == 0) {
            CALL(s, K_RMSN_MXFP8, (same ? 1 : 3) * np, a_int(d), a_int(np), a_int(stack), a_int(one), a_int(write_f32), a_f32(hp->rms_eps),
                 a_int(arena_at(s, nq_w)), a_int(arena_at(s, nk_w)), a_int(arena_at(s, nv_w)), a_arena(s),
                 a_f32v(norm_src, 0, 3 * stack), a_f32v(s->inp3b, 0, 3 * stack),
                 a_u32v(s->x_bf16, 0, 3 * (stack / 4)), a_u32v(s->x_act_sc, 0, 3 * (stack / 128)));
        } else if (use_mma && !attn_is_mxfp8 && s->dp4a_q8_ready && np <= 256 && (d % 32) == 0 && d <= 2304 &&
                   s->proj_list[ip][variant].n_mats > 0 && !s->proj_list[ip][variant].is_mxfp8 && !s->proj_list[ip][variant].is_iq4) {
            PcArg rargs[14] = {
                a_int(d), a_int(np), a_int(stack), a_int(one), a_int(0), a_f32(hp->rms_eps),
                a_int(arena_at(s, nq_w)), a_int(arena_at(s, nk_w)), a_int(arena_at(s, nv_w)), a_arena(s),
                a_f32v(norm_src, 0, 3 * stack), a_f32v(s->inp3b, 0, 3 * stack),
                a_u32v(s->x_bf16, 0, 3 * (stack / 4)), a_u16v(s->x_act_sc, 0, 3 * (stack / 32)),
            };
            PcStatus st = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_rmsn_q8_1, (same ? 1 : 3) * np, 768, rargs, 14, s->stream, 1)
                : pc_launch_groups(s->k_tc_rmsn_q8_1, (same ? 1 : 3) * np, 768, rargs, 14, s->stream);
            if (st != PC_OK) return host_fail(s, "ink_tc_rmsn_q8_1(attn)");
            attn_act_is_q8 = 1;
        } else if (use_mma && (d % 2) == 0) {
            CALL(s, K_RMSN_BF16, (same ? 1 : 3) * np, a_int(d), a_int(np), a_int(stack), a_int(one), a_int(write_f32), a_f32(hp->rms_eps),
                 a_int(arena_at(s, nq_w)), a_int(arena_at(s, nk_w)), a_int(arena_at(s, nv_w)), a_arena(s),
                 a_f32v(norm_src, 0, 3 * stack), a_f32v(s->inp3b, 0, 3 * stack),
                 a_u32v(s->x_bf16, 0, (int64_t)s->x_bf16_words));
        } else {
            CALL(s, K_RMSN, (same ? 1 : 3) * np, a_int(d), a_int(np), a_int(stack), a_int(one), a_f32(hp->rms_eps),
                 a_int(arena_at(s, nq_w)), a_int(arena_at(s, nk_w)), a_int(arena_at(s, nv_w)), a_arena(s),
                 a_f32v(norm_src, 0, 3 * stack), a_f32v(s->inp3b, 0, 3 * stack));
        }
    }
    PcBuffer xin = s->inp3b;
    int64_t xq = 0, xk = same ? 0 : stack, xv = same ? 0 : 2 * stack;

    /* Q, K, V, R projections + K/V causal shortconv. */
    int fused = !use_mma && s->proj_list[ip][variant].n_mats > 0 && !s->oracle_q8 && !s->no_tables;
    if (use_mma) {
        int64_t half_stack = stack / 2;
        if (s->proj_list[ip][variant].n_mats > 0 && s->proj_list[ip][variant].is_mxfp8 && (np <= 32 || s->mxfp8_attn_swz)) {
            PcArg desc = a_u32v(s->proj_desc, (int64_t)(ip * 2 + variant) * 80, 80);
            int64_t rtiles = s->proj_list[ip][variant].rtiles;
            int64_t rows_all = s->proj_list[ip][variant].rows;
            if (s->mxfp8_attn_swz && s->k_tc120_mxfp8_proj_swz_16_nb16) {
                PcArg ps16[12] = {
                    a_int(s->proj_list[ip][variant].n_mats), a_int(rtiles),
                    a_int(rows_all), a_int(d), a_int(np),
                    a_int(stack / 4), a_int(stack / 128), desc,
                    a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)),
                    a_u32v(s->x_bf16, 0, 3 * (stack / 4)), a_u32v(s->x_act_sc, 0, 3 * (stack / 128)),
                    a_f32v(s->proj, 0, (int64_t)s->proj_floats),
                };
                PcStatus pst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_proj_swz_16_nb16, rtiles * 4 * ((np + 15) / 16), 32, ps16, 12, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_mxfp8_proj_swz_16_nb16, rtiles * 4 * ((np + 15) / 16), 32, ps16, 12, s->stream);
                if (pst != PC_OK) return host_fail(s, "ink_tc120_mxfp8_proj_swz_16_nb16");
            } else if (s->k_tc120_mxfp8_proj_32_nb16 && !s->profile) {
                PcArg p32[12] = {
                    a_int(s->proj_list[ip][variant].n_mats), a_int(rtiles),
                    a_int(rows_all), a_int(d), a_int(np),
                    a_int(stack / 4), a_int(stack / 128), desc,
                    a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)),
                    a_u32v(s->x_bf16, 0, 3 * (stack / 4)), a_u32v(s->x_act_sc, 0, 3 * (stack / 128)),
                    a_f32v(s->proj, 0, (int64_t)s->proj_floats),
                };
                PcStatus pst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_proj_32_nb16, rtiles * 2 * ((np + 15) / 16), 64, p32, 12, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_mxfp8_proj_32_nb16, rtiles * 2 * ((np + 15) / 16), 64, p32, 12, s->stream);
                if (pst != PC_OK) return host_fail(s, "ink_tc120_mxfp8_proj_32_nb16");
            } else {
                CALL(s, K_SM120_MXFP8_PROJ_NB8_SK, rtiles * ((np + 15) / 16),
                     a_int(s->proj_list[ip][variant].n_mats), a_int(rtiles),
                     a_int(rows_all), a_int(d), a_int(np), a_int(1),
                     a_int(stack / 4), a_int(stack / 128), desc,
                     a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)),
                     a_u32v(s->x_bf16, 0, 3 * (stack / 4)), a_u32v(s->x_act_sc, 0, 3 * (stack / 128)),
                     a_f32v(s->proj, 0, (int64_t)s->proj_floats));
            }
        } else if (attn_act_is_q8 && s->proj_list[ip][variant].n_mats > 0 && !s->proj_list[ip][variant].is_mxfp8 &&
                   !s->proj_list[ip][variant].is_iq4) {
            PcArg desc = a_u32v(s->proj_desc, (int64_t)(ip * 2 + variant) * 80, 80);
            int64_t rtiles = s->proj_list[ip][variant].rtiles;
            PcArg pargs[10] = {
                a_int(s->proj_list[ip][variant].n_mats), a_int(rtiles), a_int(d), a_int(np), desc,
                a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)),
                a_view(s->weights, 0, (int64_t)(s->weights_bytes / 2)),
                a_u32v(s->x_bf16, 0, 3 * (stack / 4)),
                a_u16v(s->x_act_sc, 0, 3 * (stack / 32)),
                a_f32v(s->proj, 0, (int64_t)s->proj_floats),
            };
            PcStatus pst;
            if (s->k_tc_q8_proj_s8mma_nb16) {
                pst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_q8_proj_s8mma_nb16, rtiles * ((np + 15) / 16), 128, pargs, 10, s->stream, 1)
                    : pc_launch_groups(s->k_tc_q8_proj_s8mma_nb16, rtiles * ((np + 15) / 16), 128, pargs, 10, s->stream);
                if (pst != PC_OK) return host_fail(s, "ink_tc_q8_proj_s8mma_nb16");
            } else {
                pst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_q8_proj_dp4a_nb16, rtiles * ((np + 7) / 8), 64, pargs, 10, s->stream, 1)
                    : pc_launch_groups(s->k_tc_q8_proj_dp4a_nb16, rtiles * ((np + 7) / 8), 64, pargs, 10, s->stream);
                if (pst != PC_OK) return host_fail(s, "ink_tc_q8_proj_dp4a_nb16");
            }
        } else if (s->proj_list[ip][variant].n_mats > 0 && !s->proj_list[ip][variant].is_mxfp8 &&
                   (!s->proj_list[ip][variant].is_iq4 || np <= 8)) {
            PcArg desc = a_u32v(s->proj_desc, (int64_t)(ip * 2 + variant) * 80, 80);
            int64_t rtiles = s->proj_list[ip][variant].rtiles;
            int64_t rows_all = s->proj_list[ip][variant].rows;
            if (np <= 8 && (size_t)(4 * np * rows_all) <= s->mv_part_floats) {
                int64_t sk = 4;
                int kern = s->proj_list[ip][variant].is_iq4 ? K_PROJ_IQ4_MMA_NB8_SK : K_PROJ_MMA_NB8_SK;
                CALL(s, kern, rtiles * sk, a_int(s->proj_list[ip][variant].n_mats), a_int(rtiles),
                     a_int(rows_all), a_int(d), a_int(np), a_int(sk), desc,
                     a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)), a_view(s->weights, 0, (int64_t)(s->weights_bytes / 2)),
                     a_u32v(s->x_bf16, 0, (int64_t)s->x_bf16_words), a_f32v(s->mv_part, 0, sk * np * rows_all));
                CALL(s, K_PROJ_SK_REDUCE, np * rows_all, a_int(s->proj_list[ip][variant].n_mats), a_int(rows_all),
                     a_int(np), a_int(sk), desc, a_f32v(s->mv_part, 0, sk * np * rows_all),
                     a_f32v(s->proj, 0, (int64_t)s->proj_floats));
            } else {
                int64_t warps = rtiles * ((np + 31) / 32);
                CALL(s, K_PROJ_MMA, warps, a_int(s->proj_list[ip][variant].n_mats), a_int(rtiles), a_int(d), a_int(np), desc,
                     a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)), a_view(s->weights, 0, (int64_t)(s->weights_bytes / 2)),
                     a_u32v(s->x_bf16, 0, (int64_t)s->x_bf16_words), a_f32v(s->proj, 0, (int64_t)s->proj_floats));
            }
        } else {
            int64_t xbq = 0, xbk = same ? 0 : half_stack, xbv = same ? 0 : 2 * half_stack;
            int64_t xmq = 0, xmk = same ? 0 : (stack / 4), xmv = same ? 0 : 2 * (stack / 4);
            int64_t xsq = 0, xsk = same ? 0 : (stack / 128), xsv = same ? 0 : 2 * (stack / 128);
            if (L->attn_q.type == INK_CUDA_TYPE_MXFP8) { if (dispatch_mxfp8_mma(s, &L->attn_q, np, n_q, d, 0, s->x_bf16, xmq, s->x_act_sc, xsq, s->q_buf, 0)) return 1; }
            else if (L->attn_q.type == INK_GGML_Q8_0) { if (dispatch_q8_mma(s, &L->attn_q, np, n_q, d, 0, s->x_bf16, xbq, s->q_buf, 0)) return 1; }
            else if (L->attn_q.type == INK_GGML_IQ4_NL) { if (dispatch_iq4_mma(s, &L->attn_q, np, n_q, d, s->x_bf16, xbq, s->q_buf, 0)) return 1; }
            else if (dispatch_mv(s, &L->attn_q, np, n_q, d, 0, xin, xq, s->q_buf, 0)) return 1;
            if (L->attn_k.type == INK_CUDA_TYPE_MXFP8) { if (dispatch_mxfp8_mma(s, &L->attn_k, np, n_kv, d, 0, s->x_bf16, xmk, s->x_act_sc, xsk, s->k_raw, 0)) return 1; }
            else if (L->attn_k.type == INK_GGML_Q8_0) { if (dispatch_q8_mma(s, &L->attn_k, np, n_kv, d, 0, s->x_bf16, xbk, s->k_raw, 0)) return 1; }
            else if (L->attn_k.type == INK_GGML_IQ4_NL) { if (dispatch_iq4_mma(s, &L->attn_k, np, n_kv, d, s->x_bf16, xbk, s->k_raw, 0)) return 1; }
            else if (dispatch_mv(s, &L->attn_k, np, n_kv, d, 0, xin, xk, s->k_raw, 0)) return 1;
            if (k_dyn) {
                if (L->attn_k_conv_proj.type == INK_CUDA_TYPE_MXFP8) { if (dispatch_mxfp8_mma(s, &L->attn_k_conv_proj, np, n_dyn, d, 0, s->x_bf16, xmk, s->x_act_sc, xsk, s->kdyn_buf, 0)) return 1; }
                else if (L->attn_k_conv_proj.type == INK_GGML_Q8_0) { if (dispatch_q8_mma(s, &L->attn_k_conv_proj, np, n_dyn, d, 0, s->x_bf16, xbk, s->kdyn_buf, 0)) return 1; }
                else if (L->attn_k_conv_proj.type == INK_GGML_IQ4_NL) { if (dispatch_iq4_mma(s, &L->attn_k_conv_proj, np, n_dyn, d, s->x_bf16, xbk, s->kdyn_buf, 0)) return 1; }
                else if (dispatch_mv(s, &L->attn_k_conv_proj, np, n_dyn, d, 0, xin, xk, s->kdyn_buf, 0)) return 1;
            }
            if (L->attn_v.type == INK_CUDA_TYPE_MXFP8) { if (dispatch_mxfp8_mma(s, &L->attn_v, np, n_kv, d, 0, s->x_bf16, xmv, s->x_act_sc, xsv, s->v_raw, 0)) return 1; }
            else if (L->attn_v.type == INK_GGML_Q8_0) { if (dispatch_q8_mma(s, &L->attn_v, np, n_kv, d, 0, s->x_bf16, xbv, s->v_raw, 0)) return 1; }
            else if (L->attn_v.type == INK_GGML_IQ4_NL) { if (dispatch_iq4_mma(s, &L->attn_v, np, n_kv, d, s->x_bf16, xbv, s->v_raw, 0)) return 1; }
            else if (dispatch_mv(s, &L->attn_v, np, n_kv, d, 0, xin, xv, s->v_raw, 0)) return 1;
            if (v_dyn) {
                if (L->attn_v_conv_proj.type == INK_CUDA_TYPE_MXFP8) { if (dispatch_mxfp8_mma(s, &L->attn_v_conv_proj, np, n_dyn, d, 0, s->x_bf16, xmv, s->x_act_sc, xsv, s->vdyn_buf, 0)) return 1; }
                else if (L->attn_v_conv_proj.type == INK_GGML_Q8_0) { if (dispatch_q8_mma(s, &L->attn_v_conv_proj, np, n_dyn, d, 0, s->x_bf16, xbv, s->vdyn_buf, 0)) return 1; }
                else if (L->attn_v_conv_proj.type == INK_GGML_IQ4_NL) { if (dispatch_iq4_mma(s, &L->attn_v_conv_proj, np, n_dyn, d, s->x_bf16, xbv, s->vdyn_buf, 0)) return 1; }
                else if (dispatch_mv(s, &L->attn_v_conv_proj, np, n_dyn, d, 0, xin, xv, s->vdyn_buf, 0)) return 1;
            }
            if (L->attn_rel.type == INK_CUDA_TYPE_MXFP8) { if (dispatch_mxfp8_mma(s, &L->attn_rel, np, n_head * n_rel, d, 0, s->x_bf16, xmq, s->x_act_sc, xsq, s->r_buf, 0)) return 1; }
            else if (L->attn_rel.type == INK_GGML_Q8_0) { if (dispatch_q8_mma(s, &L->attn_rel, np, n_head * n_rel, d, 0, s->x_bf16, xbq, s->r_buf, 0)) return 1; }
            else if (L->attn_rel.type == INK_GGML_IQ4_NL) { if (dispatch_iq4_mma(s, &L->attn_rel, np, n_head * n_rel, d, s->x_bf16, xbq, s->r_buf, 0)) return 1; }
            else if (dispatch_mv(s, &L->attn_rel, np, n_head * n_rel, d, 0, xin, xq, s->r_buf, 0)) return 1;
            if (L->attn_sink_proj.type == INK_CUDA_TYPE_MXFP8) { if (dispatch_mxfp8_mma(s, &L->attn_sink_proj, np, n_head, d, 0, s->x_bf16, xmq, s->x_act_sc, xsq, s->sinks_buf, 0)) return 1; }
            else if (L->attn_sink_proj.type == INK_GGML_Q8_0) { if (dispatch_q8_mma(s, &L->attn_sink_proj, np, n_head, d, 0, s->x_bf16, xbq, s->sinks_buf, 0)) return 1; }
            else if (L->attn_sink_proj.type == INK_GGML_IQ4_NL) { if (dispatch_iq4_mma(s, &L->attn_sink_proj, np, n_head, d, s->x_bf16, xbq, s->sinks_buf, 0)) return 1; }
            else if (dispatch_mv(s, &L->attn_sink_proj, np, n_head, d, 0, xin, xq, s->sinks_buf, 0)) return 1;
            if (L->attn_gate.type == INK_CUDA_TYPE_MXFP8) { if (dispatch_mxfp8_mma(s, &L->attn_gate, np, n_q, d, 0, s->x_bf16, xmq, s->x_act_sc, xsq, s->gate_buf, 0)) return 1; }
            else if (L->attn_gate.type == INK_GGML_Q8_0) { if (dispatch_q8_mma(s, &L->attn_gate, np, n_q, d, 0, s->x_bf16, xbq, s->gate_buf, 0)) return 1; }
            else if (L->attn_gate.type == INK_GGML_IQ4_NL) { if (dispatch_iq4_mma(s, &L->attn_gate, np, n_q, d, s->x_bf16, xbq, s->gate_buf, 0)) return 1; }
            else if (dispatch_mv(s, &L->attn_gate, np, n_q, d, 0, xin, xq, s->gate_buf, 0)) return 1;
        }
    } else {
        for (int64_t tok = 0; fused && tok < np; tok++) {
            PcArg desc = a_u32v(s->proj_desc, (int64_t)(ip * 2 + variant) * 80, 80);
            int pkern = s->proj_list[ip][variant].is_iq4 ? K_PROJ_IQ4_P : K_PROJ_P;
            CALL(s, pkern, s->proj_list[ip][variant].items, a_int(s->proj_list[ip][variant].n_mats), a_int(tok), a_int(d), desc,
                 a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)), a_view(s->weights, 0, (int64_t)(s->weights_bytes / 2)),
                 a_f32v(xin, 0, 3 * stack), a_f32v(s->mv_part, 0, (int64_t)s->mv_part_floats));
            CALL(s, K_PROJ_S, s->proj_list[ip][variant].rows, a_int(s->proj_list[ip][variant].n_mats), a_int(tok), a_int(d / 32), desc,
                 a_f32v(s->mv_part, 0, (int64_t)s->mv_part_floats), a_f32v(s->proj, 0, (int64_t)s->proj_floats));
        }
        if (!fused && dispatch_mv(s, &L->attn_q, np, n_q, d, 0, xin, xq, s->q_buf, 0)) return 1;
        if (!fused && dispatch_mv(s, &L->attn_k, np, n_kv, d, 0, xin, xk, s->k_raw, 0)) return 1;
        if (!fused && k_dyn && dispatch_mv(s, &L->attn_k_conv_proj, np, n_dyn, d, 0, xin, xk, s->kdyn_buf, 0)) return 1;
        if (!fused && dispatch_mv(s, &L->attn_v, np, n_kv, d, 0, xin, xv, s->v_raw, 0)) return 1;
        if (!fused && v_dyn && dispatch_mv(s, &L->attn_v_conv_proj, np, n_dyn, d, 0, xin, xv, s->vdyn_buf, 0)) return 1;
        if (!fused && dispatch_mv(s, &L->attn_rel, np, n_head * n_rel, d, 0, xin, xq, s->r_buf, 0)) return 1;
    }

    /* K and V: the causal short convolutions, K's clip and V's RMSNorm, then
       into the KV cache of slot il. One token takes one launch. The
       attention kernel clips Q and R itself. */
    int64_t kv_cap = s->kv_cap[il];
    int64_t kv_u16 = kv_cap * (s->kv_fp8 ? (n_kv / 2) : n_kv);
    int64_t lcap_kv = s->spec_log_cap > 0 ? s->spec_log_cap : 16;
    PcArg tree_arg = (s->tree_active && s->tree_desc_buf) ? a_u32v(s->tree_desc_buf, 0, 64) : a_u32v(s->dummy_f32, 0, 64);
    int64_t ap_log_flags = (s->spec_recording ? 1 : 0) | (s->tree_active ? 2 : 0);
    if (np >= 1 && np <= 32 && hd == 128 && k_dyn == v_dyn && s->k_tc_kv_nb32 &&
        (!s->kv_fp8 || s->sm120_tc_ready)) {
        int64_t kv_flags = k_dyn | (s->kv_fp8 ? 2 : 0) | (s->spec_recording ? 4 : 0) | (s->tree_active ? 8 : 0);
        int64_t slot_ch = 2 * n_kv + 2 * d;
        PcArg log_arg = s->spec_recording
            ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_kv * slot_ch, 2 * lcap_kv * n_kv)
            : a_f32v(s->dummy_f32, 0, 64);
        PcArg kv_args[21] = {
            a_int(n_kv), a_int(np), a_int(kv_flags), a_int(pos_arg), a_int(kv_cap), a_int(lcap_kv),
            a_f32(hp->qk_clip), a_f32(hp->rms_eps),
            a_f32v(s->k_raw, 0, np * n_kv), a_f32v(s->v_raw, 0, np * n_kv),
            a_tensor_f32(s, &L->attn_k_conv), a_tensor_f32(s, &L->attn_v_conv),
            k_dyn ? a_f32v(s->kdyn_buf, 0, np * n_dyn) : a_f32v(s->dummy_f32, 0, 64),
            v_dyn ? a_f32v(s->vdyn_buf, 0, np * n_dyn) : a_f32v(s->dummy_f32, 0, 64),
            a_f32v(s->conv_k[il], 0, n_kv * 3), a_f32v(s->conv_v[il], 0, n_kv * 3),
            log_arg,
            a_u16v(s->kv_k[il], 0, kv_u16), a_u16v(s->kv_v[il], 0, kv_u16),
            a_u32v(s->dev_pos, 0, 1), tree_arg,
        };
        PcStatus kst = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_kv_nb32, 2 * n_head_kv, 128, kv_args, 21, s->stream, 1)
            : pc_launch_groups(s->k_tc_kv_nb32, 2 * n_head_kv, 128, kv_args, 21, s->stream);
        if (kst != PC_OK) return host_fail(s, "ink_tc_kv_nb32");
    } else if (np >= 1 && np <= 16 && hd == 128 && k_dyn == v_dyn && lcap_kv == 16) {
        int64_t kv_flags = k_dyn | (s->kv_fp8 ? 2 : 0) | (s->spec_recording ? 4 : 0);
        int64_t slot_ch = 2 * n_kv + 2 * d;
        PcArg log_arg = s->spec_recording
            ? a_f32v(s->spec_raw_log, (int64_t)il * 16 * slot_ch, 32 * n_kv)
            : a_f32v(s->dummy_f32, 0, 64);
        CALL(s, K_KV_NB, n_head_kv, a_int(n_kv), a_int(np), a_int(kv_flags), a_int(pos_arg), a_int(kv_cap),
             a_f32(hp->qk_clip), a_f32(hp->rms_eps),
             a_f32v(s->k_raw, 0, np * n_kv), a_f32v(s->v_raw, 0, np * n_kv),
             a_tensor_f32(s, &L->attn_k_conv), a_tensor_f32(s, &L->attn_v_conv),
             k_dyn ? a_f32v(s->kdyn_buf, 0, np * n_dyn) : a_f32v(s->dummy_f32, 0, 64),
             v_dyn ? a_f32v(s->vdyn_buf, 0, np * n_dyn) : a_f32v(s->dummy_f32, 0, 64),
             a_f32v(s->conv_k[il], 0, n_kv * 3), a_f32v(s->conv_v[il], 0, n_kv * 3),
             log_arg,
             a_u16v(s->kv_k[il], 0, kv_u16), a_u16v(s->kv_v[il], 0, kv_u16),
             a_u32v(s->dev_pos, 0, 1));
    } else {
        if (s->spec_recording) {
            int64_t slot_ch = 2 * n_kv + 2 * d;
            int64_t rslot = (int64_t)il * lcap_kv * slot_ch;
            CALL(s, K_COPY, np * n_kv, a_int(np * n_kv), a_f32v(s->k_raw, 0, np * n_kv),
                 a_f32v(s->spec_raw_log, rslot, np * n_kv));
            CALL(s, K_COPY, np * n_kv, a_int(np * n_kv), a_f32v(s->v_raw, 0, np * n_kv),
                 a_f32v(s->spec_raw_log, rslot + lcap_kv * n_kv, np * n_kv));
        }
        CALL(s, K_CONVOLVE, n_kv, a_int(n_kv), a_int(n_head_kv), a_int(k_dyn), a_int(np),
             a_f32v(s->k_raw, 0, np * n_kv), a_tensor_f32(s, &L->attn_k_conv),
             k_dyn ? a_f32v(s->kdyn_buf, 0, np * n_dyn) : a_f32v(s->dummy_f32, 0, 64),
             a_f32v(s->conv_k[il], 0, n_kv * 3), a_f32v(s->k_buf, 0, np * n_kv));
        CALL(s, K_CONVOLVE, n_kv, a_int(n_kv), a_int(n_head_kv), a_int(v_dyn), a_int(np),
             a_f32v(s->v_raw, 0, np * n_kv), a_tensor_f32(s, &L->attn_v_conv),
             v_dyn ? a_f32v(s->vdyn_buf, 0, np * n_dyn) : a_f32v(s->dummy_f32, 0, 64),
             a_f32v(s->conv_v[il], 0, n_kv * 3), a_f32v(s->v_buf, 0, np * n_kv));
        CALL(s, K_CLIP, np * n_head_kv, a_int(hd), a_int(n_head_kv), a_int(0),
             a_f32(hp->qk_clip), a_f32(0.0f), a_f32(1.0f), a_int(pos_arg),
             a_f32v(s->k_buf, 0, np * n_kv), a_f32v(s->dummy_f32, 0, 64),
             a_u32v(s->dev_pos, 0, 1));
        CALL(s, K_HEAD_RMSNORM, np * n_head_kv, a_int(hd), a_f32(hp->rms_eps),
             a_f32v(s->v_buf, 0, np * n_kv));
        if (s->kv_fp8) {
            CALL(s, K_KV_STORE_FP8, np * (n_kv / 2), a_int(n_kv), a_int(pos_arg), a_int(kv_cap),
                 a_f32v(s->k_buf, 0, np * n_kv), a_f32v(s->v_buf, 0, np * n_kv),
                 a_u16v(s->kv_k[il], 0, kv_u16), a_u16v(s->kv_v[il], 0, kv_u16),
                 a_u32v(s->dev_pos, 0, 1));
        } else {
            CALL(s, K_KV_STORE, np * n_kv, a_int(n_kv), a_int(pos_arg), a_int(kv_cap),
                 a_f32v(s->k_buf, 0, np * n_kv), a_f32v(s->v_buf, 0, np * n_kv),
                 a_u16v(s->kv_k[il], 0, kv_u16), a_u16v(s->kv_v[il], 0, kv_u16),
                 a_u32v(s->dev_pos, 0, 1));
        }
    }
    /* Full-attention Q and R are scaled by tau = 1 + alpha * log(max(1,
       (position + 1) / floor)), which the attention kernel computes for
       each token's own position. */
    float tau_alpha = is_swa ? 0.0f : hp->log_scale_alpha;
    float tau_floor = (float)hp->log_scale_floor;

    /* Sink logits and the attention output gate (already computed above when use_mma). */
    if (!fused && !use_mma && dispatch_mv(s, &L->attn_sink_proj, np, n_head, d, 0, xin, xq, s->sinks_buf, 0)) return 1;
    if (!fused && !use_mma && dispatch_mv(s, &L->attn_gate, np, n_q, d, 0, xin, xq, s->gate_buf, 0)) return 1;

    /* Attention:
       - For np == 1 with FP16 KV: K_ATTN (single launch, ~10.85 ms B=1).
       - For np == 2..8 (and np == 1 with FP8 KV): K_ATTN_ONLINE_SK (zero attn_scores DRAM,
         saturates all SMs across context length, 2.4 ms faster than K_ATTN at nb=8, FP8 KV ready!).
       - For prefill (np > 8): K_ATTN_ONLINE (zero attn_scores DRAM, full SM saturation). */
    int attn_out_prequant = 0;
    int64_t dims0 = n_head | (n_head_kv << 16) | (hd << 32) | (n_rel << 48);
    int64_t dims1 = hp->rel_extent | ((int64_t)is_swa << 24) | (hp->swa << 32) | ((int64_t)s->kv_fp8 << 56);
    if (s->use_online_attn && np >= 1 && np <= 32 && s->attn_sk_o) {
        int64_t gqa = n_head / n_head_kv;
        int64_t sk = 16;
        if (s->k_tc_attn_gqa3_sk && hd == 128 && n_rel <= 16 && n_head_kv > 0 &&
            (n_head % n_head_kv) == 0 && gqa >= 1 && gqa <= 4 && !s->profile) {
            int64_t gflags = (L->attn_q_clip.present ? 1 : 0) | (L->attn_rel_clip.present ? 2 : 0) | (s->tree_active ? 4 : 0);
            PcArg gargs[22] = {
                a_int(dims0), a_int(dims1), a_int(kv_cap), a_int(pos_arg), a_int(np | (sk << 16)),
                a_f32v(s->q_buf, 0, np * n_q),
                a_f32v(s->r_buf, 0, np * n_head * n_rel),
                a_tensor_f32(s, &L->attn_rel_bias),
                a_f32v(s->sinks_buf, 0, np * n_head),
                a_u16v(s->kv_k[il], 0, kv_u16),
                a_u16v(s->kv_v[il], 0, kv_u16),
                a_f32v(s->attn_sk_o, 0, np * n_head * sk * hd),
                a_f32v(s->attn_sk_ms, 0, np * n_head * sk * 2),
                a_int(gflags),
                a_f32(hp->qk_clip), a_f32(hp->rel_clip), a_f32(tau_alpha), a_f32(tau_floor),
                L->attn_q_clip.present ? a_tensor_f32(s, &L->attn_q_clip) : a_f32v(s->dummy_f32, 0, 64),
                L->attn_rel_clip.present ? a_tensor_f32(s, &L->attn_rel_clip) : a_f32v(s->dummy_f32, 0, 64),
                a_u32v(s->dev_pos, 0, 1), tree_arg,
            };
            PcStatus gst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_attn_gqa3_sk, np * n_head_kv * sk, 128, gargs, 22, s->stream, 1)
                : pc_launch_groups(s->k_tc_attn_gqa3_sk, np * n_head_kv * sk, 128, gargs, 22, s->stream);
            if (gst != PC_OK) return host_fail(s, "ink_tc_attn_gqa3_sk");
        } else {
            int64_t q_in_g = gqa < 8 ? gqa : 8;
            int64_t t_step = 8 / q_in_g;
            int64_t g_chunks = (gqa + q_in_g - 1) / q_in_g;
            int64_t oa_items = ((np + t_step - 1) / t_step) * n_head_kv * g_chunks;
            CALL(s, K_ATTN_ONLINE_SK, oa_items * sk,
                 a_int(dims0), a_int(dims1), a_int(kv_cap), a_int(pos_arg), a_int(np | (sk << 16)),
                 a_f32v(s->q_buf, 0, np * n_q),
                 a_f32v(s->r_buf, 0, np * n_head * n_rel),
                 a_tensor_f32(s, &L->attn_rel_bias),
                 a_f32v(s->sinks_buf, 0, np * n_head),
                 a_u16v(s->kv_k[il], 0, kv_u16),
                 a_u16v(s->kv_v[il], 0, kv_u16),
                 a_f32v(s->attn_sk_o, 0, np * n_head * sk * hd),
                 a_f32v(s->attn_sk_ms, 0, np * n_head * sk * 2),
                 a_int((L->attn_q_clip.present ? 1 : 0) | (L->attn_rel_clip.present ? 2 : 0)),
                 a_f32(hp->qk_clip), a_f32(hp->rel_clip), a_f32(tau_alpha), a_f32(tau_floor),
                 L->attn_q_clip.present ? a_tensor_f32(s, &L->attn_q_clip) : a_f32v(s->dummy_f32, 0, 64),
                 L->attn_rel_clip.present ? a_tensor_f32(s, &L->attn_rel_clip) : a_f32v(s->dummy_f32, 0, 64),
                 a_u32v(s->dev_pos, 0, 1));
        }
        if (use_mma && L->attn_output.type == INK_CUDA_TYPE_MXFP8 && (n_q % 128) == 0 && hd == 128 &&
            s->k_tc120_attn_sk_reduce_mxfp8 && !s->profile) {
            PcArg aargs[8] = {
                a_int(sk), a_int(0),
                a_f32v(s->attn_sk_o, 0, np * n_head * sk * hd),
                a_f32v(s->attn_sk_ms, 0, np * n_head * sk * 2),
                a_f32v(s->gate_buf, 0, np * n_q),
                a_f32v(s->attn_out, 0, np * n_q),
                a_u32v(s->x_bf16, 0, np * (n_q / 4)),
                a_u32v(s->x_act_sc, 0, np * (n_q / 128)),
            };
            PcStatus st = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc120_attn_sk_reduce_mxfp8, np * n_head, 128, aargs, 8, s->stream, 1)
                : pc_launch_groups(s->k_tc120_attn_sk_reduce_mxfp8, np * n_head, 128, aargs, 8, s->stream);
            if (st != PC_OK) return host_fail(s, "ink_tc120_attn_sk_reduce_mxfp8");
            attn_out_prequant = 1;
        } else if (use_mma && L->attn_output.type == INK_GGML_Q8_0 && s->dp4a_q8_ready &&
                   np <= 32 && (n_q % 128) == 0 && hd == 128 && d <= 4096 && (n_q / 32) >= 16 &&
                   (size_t)(8 * np * d) <= s->mv_part_floats) {
            PcArg aargs[8] = {
                a_int(sk), a_int(0),
                a_f32v(s->attn_sk_o, 0, np * n_head * sk * hd),
                a_f32v(s->attn_sk_ms, 0, np * n_head * sk * 2),
                a_f32v(s->gate_buf, 0, np * n_q),
                a_f32v(s->attn_out, 0, np * n_q),
                a_u32v(s->x_bf16, 0, np * (n_q / 4)),
                a_u16v(s->x_act_sc, 0, np * (n_q / 32)),
            };
            PcStatus st = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_attn_sk_reduce_q8_1, np * n_head, 128, aargs, 8, s->stream, 1)
                : pc_launch_groups(s->k_tc_attn_sk_reduce_q8_1, np * n_head, 128, aargs, 8, s->stream);
            if (st != PC_OK) return host_fail(s, "ink_tc_attn_sk_reduce_q8_1");
            attn_out_prequant = 2;
        } else {
            CALL(s, K_ATTN_SK_REDUCE, np * n_head,
                 a_int(sk),
                 a_f32v(s->attn_sk_o, 0, np * n_head * sk * hd),
                 a_f32v(s->attn_sk_ms, 0, np * n_head * sk * 2),
                 a_f32v(s->gate_buf, 0, np * n_q),
                 a_f32v(s->attn_out, 0, np * n_q));
        }
    } else if (np >= 33 && s->use_online_attn) {
        int64_t gqa = n_head / n_head_kv;
        int64_t q_in_g = gqa < 8 ? gqa : 8;
        int64_t t_step = 8 / q_in_g;
        int64_t g_chunks = (gqa + q_in_g - 1) / q_in_g;
        int64_t oa_items = ((np + t_step - 1) / t_step) * n_head_kv * g_chunks;
        if (s->k_tc_attn_online_q8_1 && !s->oracle_q8 && hd == 128 && n_rel <= 16 && !s->profile) {
            int want_q8 = (use_mma && L->attn_output.type == INK_GGML_Q8_0 && s->dp4a_q8_ready &&
                           np <= 256 && (n_q % 128) == 0 && d <= 4096) ? 1 : 0;
            int64_t aflags = (L->attn_q_clip.present ? 1 : 0) | (L->attn_rel_clip.present ? 2 : 0) |
                             (want_q8 ? 8 : 4);
            PcArg oaa[23] = {
                a_int(dims0), a_int(dims1), a_int(kv_cap), a_int(pos_arg), a_int(np),
                a_f32v(s->q_buf, 0, np * n_q),
                a_f32v(s->r_buf, 0, np * n_head * n_rel),
                a_tensor_f32(s, &L->attn_rel_bias),
                a_f32v(s->sinks_buf, 0, np * n_head),
                a_f32v(s->gate_buf, 0, np * n_q),
                a_u16v(s->kv_k[il], 0, kv_u16),
                a_u16v(s->kv_v[il], 0, kv_u16),
                a_f32v(s->attn_out, 0, np * n_q),
                want_q8 ? a_u32v(s->x_bf16, 0, np * (n_q / 4)) : a_u32v(s->dummy_f32, 0, 64),
                want_q8 ? a_u16v(s->x_act_sc, 0, np * (n_q / 32)) : a_u16v(s->dummy_f32, 0, 64),
                a_int(aflags),
                a_f32(hp->qk_clip), a_f32(hp->rel_clip), a_f32(tau_alpha), a_f32(tau_floor),
                L->attn_q_clip.present ? a_tensor_f32(s, &L->attn_q_clip) : a_f32v(s->dummy_f32, 0, 64),
                L->attn_rel_clip.present ? a_tensor_f32(s, &L->attn_rel_clip) : a_f32v(s->dummy_f32, 0, 64),
                a_u32v(s->dev_pos, 0, 1),
            };
            int64_t oa_par_items = n_head * ((np + 7) / 8);
            PcStatus oast = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_attn_online_q8_1, oa_par_items, 256, oaa, 23, s->stream, 1)
                : pc_launch_groups(s->k_tc_attn_online_q8_1, oa_par_items, 256, oaa, 23, s->stream);
            if (oast != PC_OK) return host_fail(s, "ink_tc_attn_online_q8_1");
            if (want_q8) attn_out_prequant = 2;
        } else {
            CALL(s, K_ATTN_ONLINE, oa_items,
                 a_int(dims0), a_int(dims1), a_int(kv_cap), a_int(pos_arg), a_int(np),
                 a_f32v(s->q_buf, 0, np * n_q),
                 a_f32v(s->r_buf, 0, np * n_head * n_rel),
                 a_tensor_f32(s, &L->attn_rel_bias),
                 a_f32v(s->sinks_buf, 0, np * n_head),
                 a_f32v(s->gate_buf, 0, np * n_q),
                 a_u16v(s->kv_k[il], 0, kv_u16),
                 a_u16v(s->kv_v[il], 0, kv_u16),
                 a_f32v(s->attn_out, 0, np * n_q),
                 a_int((L->attn_q_clip.present ? 1 : 0) | (L->attn_rel_clip.present ? 2 : 0)),
                 a_f32(hp->qk_clip), a_f32(hp->rel_clip), a_f32(tau_alpha), a_f32(tau_floor),
                 L->attn_q_clip.present ? a_tensor_f32(s, &L->attn_q_clip) : a_f32v(s->dummy_f32, 0, 64),
                 L->attn_rel_clip.present ? a_tensor_f32(s, &L->attn_rel_clip) : a_f32v(s->dummy_f32, 0, 64),
                 a_u32v(s->dev_pos, 0, 1));
        }
    } else {
        int64_t kv_info = kv_cap | ((int64_t)s->max_ctx << 32);
        CALL(s, K_ATTN, np * n_head,
             a_int(dims0), a_int(dims1), a_int(kv_info), a_int(pos_arg),
             a_f32v(s->q_buf, 0, np * n_q),
             a_f32v(s->r_buf, 0, np * n_head * n_rel),
             a_tensor_f32(s, &L->attn_rel_bias),
             a_f32v(s->sinks_buf, 0, np * n_head),
             a_f32v(s->gate_buf, 0, np * n_q),
             a_u16v(s->kv_k[il], 0, kv_cap * n_kv),
             a_u16v(s->kv_v[il], 0, kv_cap * n_kv),
             a_f32v(s->attn_scores, 0, np * n_head * s->max_ctx),
             a_f32v(s->attn_out, 0, np * n_q),
             a_int((L->attn_q_clip.present ? 1 : 0) | (L->attn_rel_clip.present ? 2 : 0)),
             a_f32(hp->qk_clip), a_f32(hp->rel_clip), a_f32(tau_alpha), a_f32(tau_floor),
             L->attn_q_clip.present ? a_tensor_f32(s, &L->attn_q_clip) : a_f32v(s->dummy_f32, 0, 64),
             L->attn_rel_clip.present ? a_tensor_f32(s, &L->attn_rel_clip) : a_f32v(s->dummy_f32, 0, 64),
             a_u32v(s->dev_pos, 0, 1));
    }

    /* The output projection, the post shortconv and the residual add; a
       block's first layer starts a new residual stream and keeps the old one
       as the block's entry. One token's Q8_0 projection leaves its shares
       for the kernel that also does the rest. */
    int block_start = ip % hp->block_size == 0;
    if (block_start && *n_blocks >= INK_MAX_BLOCKS) {
        snprintf(s->error, sizeof s->error, "block count overflow");
        return 1;
    }
    PcArg blk_arg = block_start ? a_f32v(s->blocks, (int64_t)(*n_blocks) * stack, nd) : a_f32v(s->dummy_f32, 0, 64);
    const InkTensor *wo = &L->attn_output;
    int ablate_ip = (s->has_ablate && ip < 32 && (s->ablate_has_layer[ip] & INK_ABLATE_ATTN));
    int64_t lcap_ao = s->spec_log_cap > 0 ? s->spec_log_cap : 16;
    int moe_use_mma = (use_mma && (hp->n_ff_exp % 32) == 0);
    int attn_ffn_fused_b1 = 0;
    int ffn_norm_done = 0;
    if (use_mma && wo->type == INK_CUDA_TYPE_MXFP8 && (n_q % 128) == 0) {
        if (!attn_out_prequant && dispatch_mxfp8_quant_act(s, np, n_q, s->attn_out, 0, s->x_bf16, 0, s->x_act_sc, 0)) return 1;
        int64_t swz_sk = 8;
        const char *oskz = getenv("INK_O_SWZ_SK");
        if (oskz && *oskz) { int v = atoi(oskz); if (v >= 1 && v <= 8) swz_sk = v; }
        if (swz_sk > (n_q / 128) && (n_q / 128) >= 1) swz_sk = n_q / 128;
        if (s->mxfp8_attn_swz && s->k_tc120_mxfp8_gemm_swz_16_sk &&
            np <= 32 && d <= 4096 && (n_q / 128) >= swz_sk && (size_t)(swz_sk * np * d) <= s->mv_part_floats) {
            int64_t rpad = (d + 15) & ~(int64_t)15, rtiles16 = rpad / 16, n_k128 = n_q / 128;
            PcBuffer dev = tensor_dev(s, wo);
            PcArg swg[10] = {
                a_int(d), a_int(n_q), a_int(np), a_int(swz_sk), a_int(0),
                a_view(dev, 0, rpad * (n_q / 4)), a_view(dev, rpad * n_q, rpad * n_k128),
                a_u32v(s->x_bf16, 0, np * (n_q / 4)), a_u32v(s->x_act_sc, 0, np * n_k128),
                a_f32v(s->mv_part, 0, swz_sk * np * d),
            };
            PcStatus ost = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_gemm_swz_16_sk, rtiles16 * swz_sk * ((np + 15) / 16), 32, swg, 10, s->stream, 1)
                : pc_launch_groups(s->k_tc120_mxfp8_gemm_swz_16_sk, rtiles16 * swz_sk * ((np + 15) / 16), 32, swg, 10, s->stream);
            if (ost != PC_OK) return host_fail(s, "ink_tc120_mxfp8_gemm_swz_16_sk");
            int ffn_mode = 0;
            if (np == 1 && !s->spec_recording && !s->tree_active && !s->profile && !s->telem_cap_active &&
                s->k_tc120_attn_post_ffn_prep_b1 && (!ablate_ip || s->ablate_dirs) && d <= 2304 && (d % 64) == 0) {
                if (!has_messages && moe_use_mma && s->experts[ip].gu_type == INK_CUDA_TYPE_NVFP4 && s->k_tc120_mix_rmsn_nvfp4)
                    ffn_mode = 1;
                else if (!has_messages && moe_use_mma && s->experts[ip].gu_type == INK_CUDA_TYPE_MXFP8 && (d % 128) == 0 && s->k_tc120_mix_rmsn_mxfp8)
                    ffn_mode = 2;
                else if (has_messages && s->k_tc_mix_ctrl_rms && use_mma && hp->gate_rank == 64 && s->ctrl_inv &&
                         (size_t)(4 * hp->gate_rank) <= s->mv_part_floats)
                    ffn_mode = 3;
            }
            int64_t slot_ch = 2 * n_kv + 2 * d;
            int64_t rg = (d + 63) / 64;
            if (ffn_mode > 0) {
                int64_t pflags = (block_start ? 1 : 0) | (ablate_ip ? 2 : 0) | ((int64_t)ffn_mode << 2);
                int64_t nb_after = block_start ? (*n_blocks + 1) : *n_blocks;
                PcArg fpa[23] = {
                    a_int(d), a_int(swz_sk), a_int(pflags),
                    a_int((int64_t)(1 + ip) * d), a_int(nb_after), a_int(stack), a_int(arena_at(s, &L->ffn_norm)),
                    a_f32(hp->rms_eps), a_f32(INK_NVFP4_GSCALE_X),
                    a_f32v(s->mv_part, 0, swz_sk * d),
                    ablate_ip ? a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d) : a_f32v(s->dummy_f32, 0, 64),
                    a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                    a_f32v(s->cur, 0, d), blk_arg,
                    a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack), a_tensor_f32(s, &L->ffn_res_query),
                    a_arena(s), has_messages ? a_f32v(s->messages, 0, 4 * stack) : a_f32v(s->dummy_f32, 0, 64),
                    (ffn_mode == 3) ? a_f32v(s->norm_b2, 0, d) : a_f32v(s->norm_buf, 0, d),
                    (ffn_mode == 1) ? a_u32v(s->x_bf16, 0, d / 8) : ((ffn_mode == 2) ? a_u32v(s->x_bf16, 0, d / 4) : a_u32v(s->dummy_f32, 0, 64)),
                    (ffn_mode == 1) ? a_u32v(s->x_act_sc, 0, d / 64) : ((ffn_mode == 2) ? a_u32v(s->x_act_sc, 0, d / 128) : a_u32v(s->dummy_f32, 0, 64)),
                    (ffn_mode == 3) ? a_f32v(s->ctrl_inv, 0, 2) : a_f32v(s->dummy_f32, 0, 64),
                };
                PcStatus fpst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc120_attn_post_ffn_prep_b1, 1, 256, fpa, 23, s->stream, 1)
                    : pc_launch_groups(s->k_tc120_attn_post_ffn_prep_b1, 1, 256, fpa, 23, s->stream);
                if (fpst != PC_OK) return host_fail(s, "ink_tc120_attn_post_ffn_prep_b1");
                attn_ffn_fused_b1 = 1;
                if (ffn_mode == 1 || ffn_mode == 2) { s->ffn_act_prequant = 1; ffn_norm_done = 1; }
                else if (ffn_mode == 3) { s->ctrl_rms_precomputed = 1; }
            } else if (!ablate_ip && s->k_tc_attn_post_nb16) {
                PcArg apa[12] = {
                    a_int(d), a_int(np), a_int(swz_sk), a_int(block_start), a_int(ap_log_flags),
                    a_f32v(s->mv_part, 0, swz_sk * np * d),
                    a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                    s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                    a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
                };
                PcStatus apst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                    : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
                if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16(swz)");
            } else if (ablate_ip && s->k_tc_sk_reduce_dot_nb32 && s->k_tc_attn_post_ablate_nb32 && s->attn_sk_ms) {
                PcArg rda[8] = {
                    a_int(d), a_int(np), a_int(swz_sk), a_int((int64_t)(1 + ip) * d),
                    a_f32v(s->mv_part, 0, swz_sk * np * d),
                    a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d),
                    a_f32v(s->o_raw, 0, nd),
                    a_f32v(s->attn_sk_ms, 0, np * rg),
                };
                PcStatus rdst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_sk_reduce_dot_nb32, rg, 64, rda, 8, s->stream, 1)
                    : pc_launch_groups(s->k_tc_sk_reduce_dot_nb32, rg, 64, rda, 8, s->stream);
                if (rdst != PC_OK) return host_fail(s, "ink_tc_sk_reduce_dot_nb32(swz)");
                PcArg apa[15] = {
                    a_int(d), a_int(np), a_int(rg), a_int(block_start),
                    a_int(ap_log_flags), a_int((int64_t)(1 + ip) * d),
                    a_f32v(s->o_raw, 0, nd), a_f32v(s->attn_sk_ms, 0, np * rg),
                    a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d),
                    a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                    s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                    a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
                };
                PcStatus apst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_ablate_nb32, rg, 64, apa, 15, s->stream, 1)
                    : pc_launch_groups(s->k_tc_attn_post_ablate_nb32, rg, 64, apa, 15, s->stream);
                if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_ablate_nb32(swz)");
            } else {
                int fuse_post = (np == 1 && !s->spec_recording);
                CALL(s, K_SK_REDUCE_ABLATE_POST, np,
                     a_int(d), a_int(np), a_int(swz_sk), a_int(ablate_ip), a_int(fuse_post),
                     a_int(block_start), a_int((int64_t)(1 + ip) * d),
                     a_f32v(s->mv_part, 0, swz_sk * np * d),
                     a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d),
                     a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                     a_f32v(s->o_raw, 0, nd), a_f32v(s->cur, 0, nd), blk_arg);
                if (!fuse_post) {
                    if (s->spec_recording) {
                        CALL(s, K_ATTN_POST_LOG, d, a_int(d), a_int(np), a_int(block_start),
                             a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                             a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd),
                             a_f32v(s->cur, 0, nd), blk_arg);
                    } else {
                        CALL(s, K_ATTN_POST, d, a_int(d), a_int(np), a_int(block_start),
                             a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                             a_f32v(s->cur, 0, nd), blk_arg);
                    }
                }
            }
        } else if (!s->mxfp8_attn_swz && np <= 32 && d <= 4096 && (n_q / 128) >= 8 && (size_t)(8 * np * d) <= s->mv_part_floats) {
            int64_t sk = 8, rtiles = (d + 63) / 64, n_k128 = n_q / 128;
            PcBuffer dev = tensor_dev(s, wo);
            CALL(s, K_SM120_MXFP8_GEMM_NB8_SK, rtiles * sk * ((np + 15) / 16),
                 a_int(d), a_int(n_q), a_int(np), a_int(sk),
                 a_view(dev, 0, d * (n_q / 4)), a_view(dev, d * n_q, d * n_k128),
                 a_u32v(s->x_bf16, 0, np * (n_q / 4)), a_u32v(s->x_act_sc, 0, np * n_k128),
                 a_f32v(s->mv_part, 0, sk * np * d));
            int fuse_post = (np == 1 && !s->spec_recording);
            if (!ablate_ip && s->k_tc_attn_post_nb16) {
                int64_t slot_ch = 2 * n_kv + 2 * d;
                int64_t rg = (d + 63) / 64;
                PcArg apa[12] = {
                    a_int(d), a_int(np), a_int(sk), a_int(block_start), a_int(ap_log_flags),
                    a_f32v(s->mv_part, 0, sk * np * d),
                    a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                    s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                    a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
                };
                PcStatus apst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                    : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
                if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16(sk)");
            } else if (ablate_ip && s->k_tc_sk_reduce_dot_nb32 && s->k_tc_attn_post_ablate_nb32 && s->attn_sk_ms) {
                int64_t slot_ch = 2 * n_kv + 2 * d;
                int64_t rg = (d + 63) / 64;
                PcArg rda[8] = {
                    a_int(d), a_int(np), a_int(sk), a_int((int64_t)(1 + ip) * d),
                    a_f32v(s->mv_part, 0, sk * np * d),
                    a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d),
                    a_f32v(s->o_raw, 0, nd),
                    a_f32v(s->attn_sk_ms, 0, np * rg),
                };
                PcStatus rdst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_sk_reduce_dot_nb32, rg, 64, rda, 8, s->stream, 1)
                    : pc_launch_groups(s->k_tc_sk_reduce_dot_nb32, rg, 64, rda, 8, s->stream);
                if (rdst != PC_OK) return host_fail(s, "ink_tc_sk_reduce_dot_nb32");
                PcArg apa[15] = {
                    a_int(d), a_int(np), a_int(rg), a_int(block_start),
                    a_int(ap_log_flags), a_int((int64_t)(1 + ip) * d),
                    a_f32v(s->o_raw, 0, nd), a_f32v(s->attn_sk_ms, 0, np * rg),
                    a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d),
                    a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                    s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                    a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
                };
                PcStatus apst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_ablate_nb32, rg, 64, apa, 15, s->stream, 1)
                    : pc_launch_groups(s->k_tc_attn_post_ablate_nb32, rg, 64, apa, 15, s->stream);
                if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_ablate_nb32(sk)");
            } else {
                CALL(s, K_SK_REDUCE_ABLATE_POST, np,
                     a_int(d), a_int(np), a_int(sk), a_int(ablate_ip), a_int(fuse_post),
                     a_int(block_start), a_int((int64_t)(1 + ip) * d),
                     a_f32v(s->mv_part, 0, sk * np * d),
                     a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d),
                     a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                     a_f32v(s->o_raw, 0, nd), a_f32v(s->cur, 0, nd), blk_arg);
                if (!fuse_post) {
                    if (s->k_tc_attn_post_nb16) {
                        int64_t slot_ch = 2 * n_kv + 2 * d;
                        int64_t rg = (d + 63) / 64;
                        PcArg apa[12] = {
                            a_int(d), a_int(np), a_int(1), a_int(block_start), a_int(ap_log_flags),
                            a_f32v(s->o_raw, 0, nd),
                            a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                            s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                            a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
                        };
                        PcStatus apst = s->use_sm120_pdl
                            ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                            : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
                        if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16");
                    } else if (s->spec_recording) {
                        int64_t slot_ch = 2 * n_kv + 2 * d;
                        CALL(s, K_ATTN_POST_LOG, d, a_int(d), a_int(np), a_int(block_start),
                             a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                             a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd),
                             a_f32v(s->cur, 0, nd), blk_arg);
                    } else {
                        CALL(s, K_ATTN_POST, d, a_int(d), a_int(np), a_int(block_start),
                             a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                             a_f32v(s->cur, 0, nd), blk_arg);
                    }
                }
            }
        } else {
            if (dispatch_mxfp8_mma(s, wo, np, d, n_q, 0, s->x_bf16, 0, s->x_act_sc, 0, s->o_raw, 0)) return 1;
            if (ablate_ip) {
                CALL(s, K_ABLATE_DIR, np, a_int(d), a_int((int64_t)(1 + ip) * d),
                     a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d), a_f32v(s->o_raw, 0, nd));
            }
            if (s->k_tc_attn_post_nb16 && np <= 32) {
                int64_t slot_ch = 2 * n_kv + 2 * d;
                int64_t rg = (d + 63) / 64;
                PcArg apa[12] = {
                    a_int(d), a_int(np), a_int(1), a_int(block_start), a_int(ap_log_flags),
                    a_f32v(s->o_raw, 0, nd),
                    a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                    s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                    a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
                };
                PcStatus apst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                    : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
                if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16(mx)");
            } else if (s->spec_recording) {
                int64_t slot_ch = 2 * n_kv + 2 * d;
                CALL(s, K_ATTN_POST_LOG, d, a_int(d), a_int(np), a_int(block_start),
                     a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                     a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd),
                     a_f32v(s->cur, 0, nd), blk_arg);
            } else {
                CALL(s, K_ATTN_POST, d, a_int(d), a_int(np), a_int(block_start),
                     a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                     a_f32v(s->cur, 0, nd), blk_arg);
            }
        }
    } else if (use_mma && wo->type == INK_GGML_Q8_0 && attn_out_prequant == 2 && s->dp4a_q8_ready &&
               np <= 256 && (n_q % 32) == 0 && d <= 4096) {
        int64_t blocks = n_q / 32, lrows = (int64_t)(wo->nbytes / (uint64_t)(blocks * 34));
        int64_t rtiles = (d + 31) / 32;
        int use_o_s8mma = (s->k_tc_q8_gemm_s8mma_nb16 != NULL);
        int64_t sk = (np <= 32 && blocks >= 16)
            ? (use_o_s8mma
                ? (((size_t)(6 * np * d) <= s->mv_part_floats) ? 6 : 1)
                : (((size_t)(8 * np * d) <= s->mv_part_floats) ? 8 : 1))
            : 1;
        PcBuffer dev = tensor_dev(s, wo);
        PcArg o_out_arg = (sk > 1) ? a_f32v(s->mv_part, 0, sk * np * d) : a_f32v(s->o_raw, 0, nd);
        PcArg oargs[10] = {
            a_int(d), a_int(lrows), a_int(n_q), a_int(np), a_int(sk),
            a_view(dev, 0, lrows * blocks * 8), a_view(dev, lrows * blocks * 32, lrows * blocks),
            a_u32v(s->x_bf16, 0, np * (n_q / 4)), a_u16v(s->x_act_sc, 0, np * blocks),
            o_out_arg,
        };
        PcStatus ost;
        if (use_o_s8mma) {
            int64_t rtiles64 = (d + 63) / 64;
            ost = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_q8_gemm_s8mma_nb16, rtiles64 * sk * ((np + 15) / 16), 128, oargs, 10, s->stream, 1)
                : pc_launch_groups(s->k_tc_q8_gemm_s8mma_nb16, rtiles64 * sk * ((np + 15) / 16), 128, oargs, 10, s->stream);
            if (ost != PC_OK) return host_fail(s, "ink_tc_q8_gemm_s8mma_nb16(O)");
        } else {
            ost = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_q8_gemm_dp4a_nb16_sk, rtiles * sk * ((np + 7) / 8), 64, oargs, 10, s->stream, 1)
                : pc_launch_groups(s->k_tc_q8_gemm_dp4a_nb16_sk, rtiles * sk * ((np + 7) / 8), 64, oargs, 10, s->stream);
            if (ost != PC_OK) return host_fail(s, "ink_tc_q8_gemm_dp4a_nb16_sk(O)");
        }
        int64_t slot_ch = 2 * n_kv + 2 * d;
        int64_t rg = (d + 63) / 64;
        if (!ablate_ip && sk == 1 && np >= 8 && np <= 256 && s->k_tc_attn_post_par) {
            int64_t rg32 = (d + 31) / 32;
            PcArg apa[11] = {
                a_int(d), a_int(np), a_int(block_start), a_int(ap_log_flags),
                a_f32v(s->o_raw, 0, nd),
                a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
            };
            PcStatus apst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_par, rg32, 128, apa, 11, s->stream, 1)
                : pc_launch_groups(s->k_tc_attn_post_par, rg32, 128, apa, 11, s->stream);
            if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_par(dp4a)");
        } else if (!ablate_ip && s->k_tc_attn_post_nb16) {
            PcArg apa[12] = {
                a_int(d), a_int(np), a_int(sk), a_int(block_start), a_int(ap_log_flags),
                o_out_arg,
                a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
            };
            PcStatus apst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
            if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16(dp4a)");
        } else if (ablate_ip && sk == 1) {
            CALL(s, K_ABLATE_DIR, np, a_int(d), a_int((int64_t)(1 + ip) * d),
                 a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d), a_f32v(s->o_raw, 0, nd));
            if (s->k_tc_attn_post_nb16) {
                PcArg apa[12] = {
                    a_int(d), a_int(np), a_int(1), a_int(block_start), a_int(ap_log_flags),
                    a_f32v(s->o_raw, 0, nd),
                    a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                    s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                    a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
                };
                PcStatus apst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                    : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
                if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16(dp4a_abl)");
            } else {
                CALL(s, K_ATTN_POST, d, a_int(d), a_int(np), a_int(block_start),
                     a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                     a_f32v(s->cur, 0, nd), blk_arg);
            }
        } else if (ablate_ip && s->k_tc_sk_reduce_dot_nb32 && s->k_tc_attn_post_ablate_nb32 && s->attn_sk_ms) {
            PcArg rda[8] = {
                a_int(d), a_int(np), a_int(sk), a_int((int64_t)(1 + ip) * d),
                a_f32v(s->mv_part, 0, sk * np * d),
                a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d),
                a_f32v(s->o_raw, 0, nd),
                a_f32v(s->attn_sk_ms, 0, np * rg),
            };
            PcStatus rdst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_sk_reduce_dot_nb32, rg, 64, rda, 8, s->stream, 1)
                : pc_launch_groups(s->k_tc_sk_reduce_dot_nb32, rg, 64, rda, 8, s->stream);
            if (rdst != PC_OK) return host_fail(s, "ink_tc_sk_reduce_dot_nb32(dp4a)");
            PcArg apa[15] = {
                a_int(d), a_int(np), a_int(rg), a_int(block_start),
                a_int(ap_log_flags), a_int((int64_t)(1 + ip) * d),
                a_f32v(s->o_raw, 0, nd), a_f32v(s->attn_sk_ms, 0, np * rg),
                a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d),
                a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
            };
            PcStatus apst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_ablate_nb32, rg, 64, apa, 15, s->stream, 1)
                : pc_launch_groups(s->k_tc_attn_post_ablate_nb32, rg, 64, apa, 15, s->stream);
            if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_ablate_nb32(dp4a)");
        } else {
            int fuse_post = (np == 1 && !s->spec_recording);
            CALL(s, K_SK_REDUCE_ABLATE_POST, np,
                 a_int(d), a_int(np), a_int(sk), a_int(ablate_ip), a_int(fuse_post),
                 a_int(block_start), a_int((int64_t)(1 + ip) * d),
                 a_f32v(s->mv_part, 0, sk * np * d),
                 a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d),
                 a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                 a_f32v(s->o_raw, 0, nd), a_f32v(s->cur, 0, nd), blk_arg);
            if (!fuse_post) {
                if (s->spec_recording) {
                    CALL(s, K_ATTN_POST_LOG, d, a_int(d), a_int(np), a_int(block_start),
                         a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                         a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd),
                         a_f32v(s->cur, 0, nd), blk_arg);
                } else {
                    CALL(s, K_ATTN_POST, d, a_int(d), a_int(np), a_int(block_start),
                         a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                         a_f32v(s->cur, 0, nd), blk_arg);
                }
            }
        }
    } else if (use_mma && (wo->type == INK_GGML_Q8_0 || wo->type == INK_GGML_IQ4_NL) && n_q % 32 == 0) {
        CALL(s, K_BF16_PACK, np * (n_q / 2), a_int(np * (n_q / 2)),
             a_f32v(s->attn_out, 0, np * n_q), a_u32v(s->x_bf16, 0, np * (n_q / 2)));
        if (wo->type == INK_GGML_Q8_0 && np <= 8 && d <= 4096 && (n_q / 32) >= 16 && (size_t)(8 * np * d) <= s->mv_part_floats) {
            int64_t blocks = n_q / 32, lrows = (int64_t)(wo->nbytes / (uint64_t)(blocks * 34));
            int64_t rtiles = (d + 15) / 16, sk = 8;
            PcBuffer dev = tensor_dev(s, wo);
            CALL(s, K_Q8_MMA_NB8_SK, rtiles * sk, a_int(d), a_int(lrows), a_int(n_q), a_int(np), a_int(sk),
                 a_view(dev, 0, lrows * blocks * 8), a_view(dev, lrows * blocks * 32, lrows * blocks),
                 a_u32v(s->x_bf16, 0, np * (n_q / 2)), a_f32v(s->mv_part, 0, sk * np * d));
            int fuse_post = (np == 1 && !s->spec_recording);
            if (!ablate_ip && s->k_tc_attn_post_nb16) {
                int64_t slot_ch = 2 * n_kv + 2 * d;
                int64_t rg = (d + 63) / 64;
                PcArg apa[12] = {
                    a_int(d), a_int(np), a_int(sk), a_int(block_start), a_int(ap_log_flags),
                    a_f32v(s->mv_part, 0, sk * np * d),
                    a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                    s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                    a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
                };
                PcStatus apst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                    : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
                if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16(sk)");
            } else {
                CALL(s, K_SK_REDUCE_ABLATE_POST, np,
                     a_int(d), a_int(np), a_int(sk), a_int(ablate_ip), a_int(fuse_post),
                     a_int(block_start), a_int((int64_t)(1 + ip) * d),
                     a_f32v(s->mv_part, 0, sk * np * d),
                     a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d),
                     a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                     a_f32v(s->o_raw, 0, nd), a_f32v(s->cur, 0, nd), blk_arg);
                if (!fuse_post) {
                    if (s->k_tc_attn_post_nb16) {
                        int64_t slot_ch = 2 * n_kv + 2 * d;
                        int64_t rg = (d + 63) / 64;
                        PcArg apa[12] = {
                            a_int(d), a_int(np), a_int(1), a_int(block_start), a_int(ap_log_flags),
                            a_f32v(s->o_raw, 0, nd),
                            a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                            s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                            a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
                        };
                        PcStatus apst = s->use_sm120_pdl
                            ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                            : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
                        if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16");
                    } else if (s->spec_recording) {
                        int64_t slot_ch = 2 * n_kv + 2 * d;
                        CALL(s, K_ATTN_POST_LOG, d, a_int(d), a_int(np), a_int(block_start),
                             a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                             a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd),
                             a_f32v(s->cur, 0, nd), blk_arg);
                    } else {
                        CALL(s, K_ATTN_POST, d, a_int(d), a_int(np), a_int(block_start),
                             a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                             a_f32v(s->cur, 0, nd), blk_arg);
                    }
                }
            }
        } else {
            if (wo->type == INK_GGML_Q8_0) {
                if (dispatch_q8_mma(s, wo, np, d, n_q, 0, s->x_bf16, 0, s->o_raw, 0)) return 1;
            } else {
                if (dispatch_iq4_mma(s, wo, np, d, n_q, s->x_bf16, 0, s->o_raw, 0)) return 1;
            }
            if (ablate_ip) {
                CALL(s, K_ABLATE_DIR, np, a_int(d), a_int((int64_t)(1 + ip) * d),
                     a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d), a_f32v(s->o_raw, 0, nd));
            }
            if (s->k_tc_attn_post_nb16 && np <= 32) {
                int64_t slot_ch = 2 * n_kv + 2 * d;
                int64_t rg = (d + 63) / 64;
                PcArg apa[12] = {
                    a_int(d), a_int(np), a_int(1), a_int(block_start), a_int(ap_log_flags),
                    a_f32v(s->o_raw, 0, nd),
                    a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                    s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                    a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
                };
                PcStatus apst = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                    : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
                if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16(mma)");
            } else if (s->spec_recording) {
                int64_t slot_ch = 2 * n_kv + 2 * d;
                CALL(s, K_ATTN_POST_LOG, d, a_int(d), a_int(np), a_int(block_start),
                     a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                     a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd),
                     a_f32v(s->cur, 0, nd), blk_arg);
            } else {
                CALL(s, K_ATTN_POST, d, a_int(d), a_int(np), a_int(block_start),
                     a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                     a_f32v(s->cur, 0, nd), blk_arg);
            }
        }
    } else {
        if (dispatch_mv(s, wo, np, d, n_q, 0, s->attn_out, 0, s->o_raw, 0)) return 1;
        if (ablate_ip) {
            CALL(s, K_ABLATE_DIR, np, a_int(d), a_int((int64_t)(1 + ip) * d),
                 a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d), a_f32v(s->o_raw, 0, nd));
        }
        if (s->k_tc_attn_post_nb16 && np <= 32) {
            int64_t slot_ch = 2 * n_kv + 2 * d;
            int64_t rg = (d + 63) / 64;
            PcArg apa[12] = {
                a_int(d), a_int(np), a_int(1), a_int(block_start), a_int(ap_log_flags),
                a_f32v(s->o_raw, 0, nd),
                a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                s->spec_recording ? a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd) : a_f32v(s->dummy_f32, 0, 64),
                a_f32v(s->cur, 0, nd), blk_arg, tree_arg,
            };
            PcStatus apst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream, 1)
                : pc_launch_groups(s->k_tc_attn_post_nb16, rg, 64, apa, 12, s->stream);
            if (apst != PC_OK) return host_fail(s, "ink_tc_attn_post_nb16(mv)");
        } else if (s->spec_recording) {
            int64_t slot_ch = 2 * n_kv + 2 * d;
            CALL(s, K_ATTN_POST_LOG, d, a_int(d), a_int(np), a_int(block_start),
                 a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                 a_f32v(s->spec_raw_log, (int64_t)il * lcap_ao * slot_ch + 2 * lcap_ao * n_kv, nd),
                 a_f32v(s->cur, 0, nd), blk_arg);
        } else {
            CALL(s, K_ATTN_POST, d, a_int(d), a_int(np), a_int(block_start),
                 a_f32v(s->o_raw, 0, nd), a_tensor_f32(s, &L->attn_post_conv), a_f32v(s->conv_ao[il], 0, d * 3),
                 a_f32v(s->cur, 0, nd), blk_arg);
        }
    }
    if (block_start) (*n_blocks)++;
    if (s->telem_cap_active && s->telem_cap_exec_slot == s->telem_cap_target_moe_slot && s->telem_ev[3]) {
        pc_record(s->telem_ev[3], s->stream);
    }

    /* MoE input: mix -> optional control -> RMSNorm. */
    int moe_use_dp4a = (moe_use_mma && s->dp4a_q8_ready &&
                        (np <= 32 || (np <= 256 && s->k_tc_moe_gu_situ_s8mma_nb16 && s->k_tc_moe_dn_s8mma_nb16 &&
                                      s->k_tc_router_par_128 && s->k_tc_moe_dedup_128 && !s->profile)) &&
                        s->experts[ip].cap >= hp->n_expert && hp->n_expert_used <= 8 && hp->n_expert <= 128 &&
                        (s->experts[ip].gu_type == INK_GGML_IQ4_NL || s->experts[ip].gu_type == INK_GGML_Q8_0) &&
                        (s->experts[ip].dn_type == INK_GGML_IQ4_NL || s->experts[ip].dn_type == INK_GGML_Q8_0) &&
                        (d % 32) == 0 && d <= 2304);
    if (attn_ffn_fused_b1) {
        /* FFN mix + norm/quant/ctrl_rms already fused into ink_tc120_attn_post_ffn_prep_b1. */
    } else if (!has_messages && moe_use_mma && s->experts[ip].gu_type == INK_CUDA_TYPE_NVFP4 &&
        (d % 64) == 0 && d <= 2304 && s->k_tc120_mix_rmsn_nvfp4 && !s->profile) {
        PcArg margs[14] = {
            a_int(d), a_int(*n_blocks), a_int(stack), a_int(1),
            a_f32(hp->rms_eps), a_f32(INK_NVFP4_GSCALE_X), a_int(arena_at(s, &L->ffn_norm)),
            a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
            a_f32v(s->cur, 0, nd),
            a_tensor_f32(s, &L->ffn_res_query),
            a_arena(s),
            a_f32v(s->norm_buf, 0, nd),
            a_u32v(s->x_bf16, 0, np * (d / 8)),
            a_u32v(s->x_act_sc, 0, np * (d / 64)),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc120_mix_rmsn_nvfp4, np, 256, margs, 14, s->stream, 1)
            : pc_launch_groups(s->k_tc120_mix_rmsn_nvfp4, np, 256, margs, 14, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_tc120_mix_rmsn_nvfp4");
        s->ffn_act_prequant = 1;
        ffn_norm_done = 1;
    } else if (!has_messages && moe_use_mma && s->experts[ip].gu_type == INK_CUDA_TYPE_MXFP8 &&
               (d % 128) == 0 && d <= 2304 && s->k_tc120_mix_rmsn_mxfp8 && !s->profile) {
        PcArg margs[18] = {
            a_int(d), a_int(*n_blocks), a_int(1), a_int(np), a_int(stack),
            a_int(1), a_int(1), a_f32(hp->rms_eps),
            a_int(arena_at(s, &L->ffn_norm)), a_int(0), a_int(0),
            a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
            a_f32v(s->cur, 0, nd),
            a_tensor_f32(s, &L->ffn_res_query),
            a_arena(s),
            a_f32v(s->norm_buf, 0, nd),
            a_u32v(s->x_bf16, 0, np * (d / 4)),
            a_u32v(s->x_act_sc, 0, np * (d / 128)),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc120_mix_rmsn_mxfp8, np, 256, margs, 18, s->stream, 1)
            : pc_launch_groups(s->k_tc120_mix_rmsn_mxfp8, np, 256, margs, 18, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_tc120_mix_rmsn_mxfp8(ffn)");
        s->ffn_act_prequant = 1;
        ffn_norm_done = 1;
    } else if (!has_messages && moe_use_dp4a) {
        PcArg margs[18] = {
            a_int(d), a_int(*n_blocks), a_int(1), a_int(np), a_int(stack),
            a_int(1), a_int(1), a_f32(hp->rms_eps),
            a_int(arena_at(s, &L->ffn_norm)), a_int(0), a_int(0),
            a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
            a_f32v(s->cur, 0, nd),
            a_tensor_f32(s, &L->ffn_res_query),
            a_arena(s),
            a_f32v(s->norm_buf, 0, nd),
            a_u32v(s->x_bf16, 0, np * (d / 4)),
            a_u16v(s->x_act_sc, 0, np * (d / 32)),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_mix_rmsn_q8_1, np, 768, margs, 18, s->stream, 1)
            : pc_launch_groups(s->k_tc_mix_rmsn_q8_1, np, 768, margs, 18, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_tc_mix_rmsn_q8_1(ffn)");
        s->ffn_act_prequant = 2;
        ffn_norm_done = 1;
    } else if (has_messages && s->k_tc_mix_ctrl_rms && !s->profile &&
               use_mma && d <= 2304 && hp->gate_rank == 64 && np <= 32 && s->ctrl_inv &&
               (size_t)(4 * np * hp->gate_rank) <= s->mv_part_floats) {
        PcArg margs[12] = {
            a_int(d), a_int(*n_blocks), a_int(1), a_int(np), a_int(stack), a_int(3),
            a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
            a_f32v(s->cur, 0, nd),
            a_tensor_f32(s, &L->ffn_res_query),
            a_f32v(s->messages, 0, 4 * stack),
            a_f32v(s->norm_b2, 0, nd),
            a_f32v(s->ctrl_inv, 0, np * 2),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_mix_ctrl_rms, np, 256, margs, 12, s->stream, 1)
            : pc_launch_groups(s->k_tc_mix_ctrl_rms, np, 256, margs, 12, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_tc_mix_ctrl_rms(ffn)");
        s->ctrl_rms_precomputed = 1;
    } else {
        CALL(s, K_MIX, np, a_int(d), a_int(*n_blocks), a_int(1), a_int(stack),
             a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
             a_f32v(s->cur, 0, nd),
             a_tensor_f32(s, &L->ffn_res_query),
             a_f32v(s->norm_b2, 0, nd));
    }
    PcBuffer ffn_src = s->norm_b2;
    if (has_messages) {
        if (dispatch_control(s, L, 3, 1, 0, np, s->norm_b2, s->norm_buf)) return 1;
        ffn_src = s->norm_buf;
    }
    if (!ffn_norm_done) {
        if (moe_use_mma && s->experts[ip].gu_type == INK_CUDA_TYPE_NVFP4 && (d % 64) == 0) {
            CALL(s, K_RMSN_NVFP4, np, a_int(d), a_int(1), a_f32(hp->rms_eps), a_f32(INK_NVFP4_GSCALE_X),
                 a_int(arena_at(s, &L->ffn_norm)), a_arena(s),
                 a_f32v(ffn_src, 0, nd), a_f32v(s->norm_buf, 0, nd),
                 a_u32v(s->x_bf16, 0, np * (d / 8)), a_u32v(s->x_act_sc, 0, np * (d / 64)));
            s->ffn_act_prequant = 1;
        } else if (moe_use_mma && s->experts[ip].gu_type == INK_CUDA_TYPE_MXFP8 && (d % 128) == 0) {
            CALL(s, K_RMSN_MXFP8, np, a_int(d), a_int(np), a_int(stack), a_int(0), a_int(1), a_f32(hp->rms_eps),
                 a_int(arena_at(s, &L->ffn_norm)), a_int(0), a_int(0), a_arena(s),
                 a_f32v(ffn_src, 0, nd), a_f32v(s->norm_buf, 0, nd),
                 a_u32v(s->x_bf16, 0, np * (d / 4)), a_u32v(s->x_act_sc, 0, np * (d / 128)));
            s->ffn_act_prequant = 1;
        } else if (moe_use_dp4a) {
            PcArg rargs[14] = {
                a_int(d), a_int(np), a_int(stack), a_int(0), a_int(1), a_f32(hp->rms_eps),
                a_int(arena_at(s, &L->ffn_norm)), a_int(0), a_int(0), a_arena(s),
                a_f32v(ffn_src, 0, nd), a_f32v(s->norm_buf, 0, nd),
                a_u32v(s->x_bf16, 0, np * (d / 4)), a_u16v(s->x_act_sc, 0, np * (d / 32)),
            };
            PcStatus st = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_rmsn_q8_1, np, 768, rargs, 14, s->stream, 1)
                : pc_launch_groups(s->k_tc_rmsn_q8_1, np, 768, rargs, 14, s->stream);
            if (st != PC_OK) return host_fail(s, "ink_tc_rmsn_q8_1(ffn)");
            s->ffn_act_prequant = 2;
        } else if (moe_use_mma && (d % 2) == 0) {
            CALL(s, K_RMSN_BF16, np, a_int(d), a_int(np), a_int(stack), a_int(0), a_int(1), a_f32(hp->rms_eps),
                 a_int(arena_at(s, &L->ffn_norm)), a_int(0), a_int(0), a_arena(s),
                 a_f32v(ffn_src, 0, nd), a_f32v(s->norm_buf, 0, nd),
                 a_u32v(s->x_bf16, 0, np * (d / 2)));
            s->ffn_act_prequant = 1;
        } else {
            CALL(s, K_RMSN, np, a_int(d), a_int(np), a_int(stack), a_int(0), a_f32(hp->rms_eps),
                 a_int(arena_at(s, &L->ffn_norm)), a_int(0), a_int(0), a_arena(s),
                 a_f32v(ffn_src, 0, nd), a_f32v(s->norm_buf, 0, nd));
            s->ffn_act_prequant = 0;
        }
    }

    /* MoE router (1 row/CTA x 256t float4 ink_tc_dvr_f32_nb16 for np = 1..128). */
    int64_t n_used = hp->n_expert_used;
    if (L->ffn_gate_inp.type == INK_GGML_F32 && d >= 256 && np >= 1 && np <= 256 &&
        s->k_tc_dvr_f32_nb16 && !s->no_mma && !s->oracle_q8) {
        int64_t rg = hp->n_expert * ((np + 15) / 16);
        PcArg dargs[7] = {
            a_int(hp->n_expert), a_int(d), a_int(np), a_int(0),
            a_tensor_f32(s, &L->ffn_gate_inp), a_f32v(s->norm_buf, 0, nd),
            a_f32v(s->router_logits, 0, np * hp->n_expert),
        };
        PcStatus dst = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_dvr_f32_nb16, rg, 256, dargs, 7, s->stream, 1)
            : pc_launch_groups(s->k_tc_dvr_f32_nb16, rg, 256, dargs, 7, s->stream);
        if (dst != PC_OK) return host_fail(s, "ink_tc_dvr_f32_nb16");
    } else if (L->ffn_gate_inp.type == INK_GGML_F32 && d >= 1024 && np >= 1 && np <= 16) {
        CALL(s, K_DVR_F32_NB8, hp->n_expert, a_int(hp->n_expert), a_int(d), a_int(np), a_int(0),
             a_tensor_f32(s, &L->ffn_gate_inp), a_f32v(s->norm_buf, 0, nd), a_f32v(s->router_logits, 0, np * hp->n_expert));
    } else {
        if (dispatch_mv(s, &L->ffn_gate_inp, np, hp->n_expert, d, 0, s->norm_buf, 0, s->router_logits, 0)) return 1;
    }
    if (moe_use_mma && s->experts[ip].cap >= hp->n_expert && np >= 1 && np <= 32 &&
        n_used <= 8 && hp->n_expert <= 128 && s->k_tc_router_wb_dedup_128 && !s->profile) {
        int64_t n_ent = np * n_used;
        int64_t n_tasks = (n_ent <= 256) ? n_ent : 256;
        PcArg rargs[14] = {
            a_int(hp->n_expert), a_int(n_used), a_int(np),
            a_int(L->ffn_exp_probs_b.present ? 1 : 0), a_f32(hp->expert_weights_scale),
            a_f32v(s->router_logits, 0, np * hp->n_expert),
            L->ffn_exp_probs_b.present ? a_tensor_f32(s, &L->ffn_exp_probs_b) : a_f32v(s->dummy_f32, 0, 64),
            a_u32v(s->moe_ids, 0, n_ent),
            a_f32v(s->moe_wts, 0, n_ent),
            a_u32v(s->moe_tasks, 0, n_tasks),
            a_u32v(s->moe_tasks, n_ent, n_tasks),
            a_u32v(s->moe_tasks, n_ent * 2, n_tasks),
            a_u32v(s->moe_tasks, n_ent * 3, n_ent),
            a_u32v(s->moe_tasks, n_ent * 4, n_ent),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_router_wb_dedup_128, 1, 512, rargs, 14, s->stream, 1)
            : pc_launch_groups(s->k_tc_router_wb_dedup_128, 1, 512, rargs, 14, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_tc_router_wb_dedup_128");
        s->moe_tasks_preplanned = 1;
    } else if (moe_use_mma && s->experts[ip].cap >= hp->n_expert && np >= 33 && np <= 256 &&
               n_used <= 8 && hp->n_expert <= 128 && s->k_tc_router_par_128 && s->k_tc_moe_dedup_128 && !s->profile) {
        int64_t n_ent = np * n_used;
        int64_t n_tasks = (n_ent <= 256) ? n_ent : 256;
        PcArg pargs[9] = {
            a_int(hp->n_expert), a_int(n_used), a_int(np),
            a_int(L->ffn_exp_probs_b.present ? 1 : 0), a_f32(hp->expert_weights_scale),
            a_f32v(s->router_logits, 0, np * hp->n_expert),
            L->ffn_exp_probs_b.present ? a_tensor_f32(s, &L->ffn_exp_probs_b) : a_f32v(s->dummy_f32, 0, 64),
            a_u32v(s->moe_ids, 0, n_ent),
            a_f32v(s->moe_wts, 0, n_ent),
        };
        PcStatus pst = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_router_par_128, np, 128, pargs, 9, s->stream, 1)
            : pc_launch_groups(s->k_tc_router_par_128, np, 128, pargs, 9, s->stream);
        if (pst != PC_OK) return host_fail(s, "ink_tc_router_par_128");
        PcArg dargs[9] = {
            a_int(hp->n_expert), a_int(n_used), a_int(np),
            a_u32v(s->moe_ids, 0, n_ent),
            a_u32v(s->moe_tasks, 0, n_tasks),
            a_u32v(s->moe_tasks, n_ent, n_tasks),
            a_u32v(s->moe_tasks, n_ent * 2, n_tasks),
            a_u32v(s->moe_tasks, n_ent * 3, n_ent),
            a_u32v(s->moe_tasks, n_ent * 4, n_ent),
        };
        PcStatus dst = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_moe_dedup_128, 1, 128, dargs, 9, s->stream, 1)
            : pc_launch_groups(s->k_tc_moe_dedup_128, 1, 128, dargs, 9, s->stream);
        if (dst != PC_OK) return host_fail(s, "ink_tc_moe_dedup_128");
        s->moe_tasks_preplanned = 1;
    } else {
        CALL(s, K_ROUTER, np, a_int(hp->n_expert), a_int(n_used),
             a_int(L->ffn_exp_probs_b.present ? 1 : 0), a_f32(hp->expert_weights_scale),
             a_f32v(s->router_logits, 0, np * hp->n_expert),
             L->ffn_exp_probs_b.present ? a_tensor_f32(s, &L->ffn_exp_probs_b) : a_f32v(s->dummy_f32, 0, 64),
             a_u32v(s->moe_ids, 0, np * n_used),
             a_f32v(s->moe_wts, 0, np * n_used));
    }
    if (s->telem_cap_active && s->telem_cap_exec_slot == s->telem_cap_target_moe_slot) {
        if (s->telem_ev[4]) pc_record(s->telem_ev[4], s->stream);
        int64_t copy_k = n_used > 16 ? 16 : n_used;
        if (s->telem_moe_ids_host && s->telem_moe_wts_host && copy_k > 0) {
            if (pc_download(s->telem_moe_ids_host, s->moe_ids, (size_t)copy_k * 4, s->stream) != PC_OK ||
                pc_download(s->telem_moe_wts_host, s->moe_wts, (size_t)copy_k * 4, s->stream) != PC_OK) {
                return host_fail(s, "download telemetry moe");
            }
        }
    }
    return 0;
}

/* Second half of one logical layer il (physical layer ip): MoE gate_up, down,
   weighted sum, post shortconv and residual add, given expert slot ids on device. */
static int dispatch_layer_moe(InkSession *s, int il, int ip, int64_t np, PcBuffer ids) {
    const InkHParams *hp = &s->gguf.hp;
    const InkLayerTensors *L = &s->gguf.layers[ip];
    const ExpertCache *c = &s->experts[ip];
    int64_t d = hp->n_embd;
    int64_t nd = np * d;
    int64_t n_used = hp->n_expert_used;
    int64_t n_ff = hp->n_ff_exp;
    uint32_t gu_type = c->gu_type, dn_type = c->dn_type;
    if ((gu_type != INK_GGML_IQ4_NL && gu_type != INK_GGML_Q8_0) || (dn_type != INK_GGML_IQ4_NL && dn_type != INK_GGML_Q8_0)) {
        snprintf(s->error, sizeof s->error, "unsupported expert types %u and %u", gu_type, dn_type);
        return 1;
    }
    int64_t gu_q8 = gu_type == INK_GGML_Q8_0, dn_q8 = dn_type == INK_GGML_Q8_0;
    int64_t gu_words = (int64_t)((size_t)c->cap * c->gu_bytes / 4), dn_words = (int64_t)((size_t)c->cap * c->dn_bytes / 4);
    if (!gu_q8 && !dn_q8 && !s->oracle_q8 && !s->no_tables && d % 32 == 0 && n_ff % 32 == 0) {
        /* IQ4_NL experts: the table kernels, a token at a time. */
        int64_t gu_n = n_used * (d / 32) * 2 * n_ff, n_parts = n_used * (n_ff / 32);
        for (int64_t tok = 0; tok < np; tok++) {
            CALL(s, K_MOE_GU_T, n_used * (d / 32), a_int(n_ff), a_int(d),
                 a_view(c->gu, 0, gu_words), a_view(c->gu, 0, gu_words * 2),
                 a_f32v(s->norm_buf, tok * d, d), a_u32v(ids, tok * n_used, n_used), a_f32v(s->gu_part, 0, gu_n));
            CALL(s, K_MOE_DOWN_T, n_parts, a_int(d), a_int(n_ff), a_int(d),
                 a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
                 a_view(c->dn, 0, dn_words), a_view(c->dn, 0, dn_words * 2),
                 a_f32v(s->gu_part, 0, gu_n), a_u32v(ids, tok * n_used, n_used), a_f32v(s->moe_wts, tok * n_used, n_used),
                 a_f32v(s->dn_part, 0, n_parts * d));
            if (np == 1 && !(s->has_ablate && ip < 32 && (s->ablate_has_layer[ip] & INK_ABLATE_MOE))) {
                /* One token: the sum, the post shortconv and the residual add together. */
                CALL(s, K_SUM_POST, (d + 31) / 32, a_int(d), a_int(n_parts), a_int(0),
                     a_f32v(s->dn_part, 0, n_parts * d), a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
                     a_f32v(s->cur, 0, nd), a_f32v(s->dummy_f32, 0, 64));
                return 0;
            }
            CALL(s, K_MOE_SUM, (d + 31) / 32, a_int(d), a_int(n_parts),
                 a_f32v(s->dn_part, 0, n_parts * d), a_f32v(s->moe_out, tok * d, d));
        }
    } else {
        PcBuffer moe_x = s->norm_buf;
        if (s->oracle_q8) {
            CALL(s, K_Q8_ROUND, nd / 32, a_int(nd), a_f32v(s->norm_buf, 0, nd), a_f32v(s->oracle_x, 0, nd));
            moe_x = s->oracle_x;
        }
        CALL(s, K_MOE_GU, np * n_used * ((n_ff + 15) / 16),
             a_int(n_ff), a_int(d), a_int(n_used), a_int(gu_q8),
             a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
             a_view(c->gu, 0, (int64_t)((size_t)c->cap * c->gu_bytes / 4)),
             a_view(c->gu, 0, (int64_t)((size_t)c->cap * c->gu_bytes / 2)),
             a_f32v(moe_x, 0, nd),
             a_u32v(ids, 0, np * n_used),
             a_f32v(s->moe_hid, 0, np * n_used * n_ff));
        if (s->oracle_q8) {
            int64_t n = np * n_used * n_ff;
            CALL(s, K_Q8_ROUND, n / 32, a_int(n), a_f32v(s->moe_hid, 0, n), a_f32v(s->moe_hid, 0, n));
        }
        CALL(s, K_MOE_DOWN, np * ((d + 31) / 32),
             a_int(d), a_int(n_ff), a_int(n_used), a_int(dn_q8),
             a_view(c->dn, 0, (int64_t)((size_t)c->cap * c->dn_bytes / 4)),
             a_view(c->dn, 0, (int64_t)((size_t)c->cap * c->dn_bytes / 2)),
             a_f32v(s->moe_hid, 0, np * n_used * n_ff),
             a_u32v(ids, 0, np * n_used),
             a_f32v(s->moe_wts, 0, np * n_used),
             a_f32v(s->moe_out, 0, nd));
    }
    if (s->has_ablate && ip < 32 && (s->ablate_has_layer[ip] & INK_ABLATE_MOE)) {
        CALL(s, K_ABLATE_DIR, np, a_int(d), a_int((int64_t)(1 + ip) * d),
             a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d), a_f32v(s->moe_out, 0, nd));
    }
    CALL(s, K_MOE_POST, d, a_int(d), a_int(np), a_f32v(s->moe_out, 0, nd),
         a_tensor_f32(s, &L->ffn_post_conv), a_f32v(s->conv_fo[il], 0, d * 3),
         a_f32v(s->cur, 0, nd), a_f32v(s->cur, 0, nd));
    return 0;
}

/* RC-10 Box-2 (psionic#1253): Upload compact 32x u32 per-physical-layer descriptors
   used by the Blackwell sm_120a 3-kernel/layer cooperative persistent loop megagraph. */
static int ink_cuda_upload_coop_ldesc(InkSession *s) {
    if (!s || !s->coop_ldesc) return 0;
    const InkHParams *hp = &s->gguf.hp;
    uint32_t table[32 * 32];
    memset(table, 0, sizeof table);
    for (int ip = 0; ip < hp->n_phys && ip < 32; ip++) {
        const InkLayerTensors *L = &s->gguf.layers[ip];
        int is_swa = hp->is_swa[ip];
        int k_dyn = !is_swa && L->attn_k_conv_proj.present;
        uint32_t *e = table + ip * 32;
        e[0]  = L->attn_res_query.present ? (uint32_t)arena_at(s, &L->attn_res_query) : 0u;
        e[1]  = (uint32_t)arena_at(s, is_swa ? &L->attn_norm : &L->attn_q_inp_norm);
        e[2]  = (uint32_t)arena_at(s, is_swa ? &L->attn_norm : &L->attn_k_inp_norm);
        e[3]  = (uint32_t)arena_at(s, is_swa ? &L->attn_norm : &L->attn_v_inp_norm);
        e[4]  = L->loop_msg_query.present ? (uint32_t)arena_at(s, &L->loop_msg_query) : 0u;
        for (int c = 0; c < 4; c++) {
            e[5 + c]  = L->loop_ctrl_down[c].present   ? (uint32_t)arena_at(s, &L->loop_ctrl_down[c])   : 0u;
            e[9 + c]  = L->loop_ctrl_gain[c].present   ? (uint32_t)arena_at(s, &L->loop_ctrl_gain[c])   : 0u;
            e[13 + c] = L->loop_ctrl_forget[c].present ? (uint32_t)arena_at(s, &L->loop_ctrl_forget[c]) : 0u;
        }
        e[17] = (uint32_t)arena_at(s, &L->attn_k_conv);
        e[18] = (uint32_t)arena_at(s, &L->attn_v_conv);
        e[19] = (uint32_t)arena_at(s, &L->attn_post_conv);
        e[20] = L->ffn_res_query.present ? (uint32_t)arena_at(s, &L->ffn_res_query) : 0u;
        e[21] = (uint32_t)arena_at(s, &L->ffn_norm);
        e[22] = L->ffn_gate_inp.present ? (uint32_t)arena_at(s, &L->ffn_gate_inp) : 0u;
        e[23] = L->ffn_exp_probs_b.present ? (uint32_t)arena_at(s, &L->ffn_exp_probs_b) : 0u;
        e[24] = (uint32_t)arena_at(s, &L->ffn_post_conv);
        uint32_t flg = 0u;
        if (is_swa) flg |= 1u;
        if (k_dyn) flg |= 2u;
        if (s->has_ablate && (s->ablate_has_layer[ip] & INK_ABLATE_ATTN)) flg |= 4u;
        if (s->has_ablate && (s->ablate_has_layer[ip] & INK_ABLATE_MOE)) flg |= 8u;
        if (hp->block_size > 0 && (ip % hp->block_size) == 0) flg |= 16u;
        if (L->attn_res_query.present) flg |= 32u;
        if (L->ffn_exp_probs_b.present) flg |= 64u;
        e[25] = flg;
        e[26] = (uint32_t)s->proj_list[ip][0].n_mats;
        e[27] = (uint32_t)s->proj_list[ip][0].rtiles;
        e[28] = (uint32_t)s->proj_list[ip][1].n_mats;
        e[29] = (uint32_t)s->proj_list[ip][1].rtiles;
        e[30] = (uint32_t)ip;
        e[31] = 0u;
    }
    if (pc_upload(s->coop_ldesc, table, sizeof table, s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) {
        return host_fail(s, "upload coop_ldesc");
    }
    return 0;
}

static int can_coop_layer(const InkSession *s, int ip, int64_t np, int has_messages) {
    if (!s || !s->coop_megagraph_ready || s->profile || s->telem_cap_active || s->tree_active) return 0;
    if (np < 1 || np > 16 || ip < 0 || ip >= 32) return 0;
    const InkHParams *hp = &s->gguf.hp;
    const InkLayerTensors *L = &s->gguf.layers[ip];
    const ExpertCache *c = &s->experts[ip];
    int is_swa = hp->is_swa[ip];
    int k_dyn = !is_swa && L->attn_k_conv_proj.present;
    int v_dyn = !is_swa && L->attn_v_conv_proj.present;
    if (k_dyn != v_dyn) return 0;
    if (hp->head_dim != 128 || hp->n_embd <= 0 || hp->n_embd > 2304 || (hp->n_embd % 128) != 0) return 0;
    int64_t n_q = hp->n_head * hp->head_dim;
    int64_t n_kv = hp->n_head_kv * hp->head_dim;
    if ((n_q % 128) != 0 || (n_kv % 128) != 0) return 0;
    if (hp->n_ff_exp <= 0 || (hp->n_ff_exp % 64) != 0) return 0;
    if (hp->n_expert <= 0 || hp->n_expert > 128 || hp->n_expert_used <= 0 || hp->n_expert_used > 8) return 0;
    if (has_messages && (hp->gate_rank != 64 || !L->loop_msg_query.present)) return 0;
    if (!L->ffn_res_query.present || L->ffn_gate_inp.type != INK_GGML_F32) return 0;
    if (L->attn_q.type != INK_CUDA_TYPE_MXFP8 || L->attn_output.type != INK_CUDA_TYPE_MXFP8) return 0;
    if (c->gu_type != INK_CUDA_TYPE_NVFP4 || c->dn_type != INK_CUDA_TYPE_NVFP4 || c->cap < hp->n_expert) return 0;
    int variant = (!has_messages && is_swa) ? 0 : 1;
    if (s->proj_list[ip][variant].n_mats <= 0 || !s->proj_list[ip][variant].is_mxfp8) return 0;
    if ((size_t)(8 * np * hp->n_embd) > s->mv_part_floats) return 0;
    if (s->moe_tasks_words <= (size_t)(5 * np * hp->n_expert_used)) return 0;
    return 1;
}

/* 3-kernel/layer Blackwell sm_120a cooperative persistent dispatch:
   Launch 1: ink_tc120_coop_attn_qkv_nb16 (messages/attn mix + ctrl + rmsn_mxfp8 + multi-proj + KV)
   Launch 2: K_ATTN_ONLINE_SK             (split-K GQA FlashAttention)
   Launch 3: ink_tc120_coop_o_moe_nb16    (attn_sk_reduce + O_mxfp8 + ablate/post + ffn mix/ctrl/rmsn_nvfp4
                                           + router + wb_dedup + NVFP4 MoE GU/SiTU/DN + ablate/post) */
static int dispatch_layer_coop(InkSession *s, int il, int ip, int64_t np,
                               int *n_blocks, int bank_n_blocks, int has_messages) {
    const InkHParams *hp = &s->gguf.hp;
    const InkLayerTensors *L = &s->gguf.layers[ip];
    const ExpertCache *c = &s->experts[ip];
    int64_t d = hp->n_embd;
    int64_t nd = np * d;
    int64_t stack = (int64_t)s->batch * d;
    int64_t n_head = hp->n_head;
    int64_t n_head_kv = hp->n_head_kv;
    int64_t hd = hp->head_dim;
    int64_t n_q = n_head * hd;
    int64_t n_kv = n_head_kv * hd;
    int64_t n_rel = hp->rel_len;
    int64_t n_dyn = n_head_kv * hp->conv_len;
    int is_swa = hp->is_swa[ip];
    int k_dyn = !is_swa && L->attn_k_conv_proj.present;
    int block_start = (hp->block_size > 0 && (ip % hp->block_size) == 0) ? 1 : 0;
    if (block_start && *n_blocks >= INK_MAX_BLOCKS) {
        snprintf(s->error, sizeof s->error, "more than %d residual blocks", INK_MAX_BLOCKS);
        return 1;
    }
    int64_t pos_arg = s->capturing ? -1 : (int64_t)s->pos;
    int64_t kv_cap = s->kv_cap[il];
    int64_t kv_u16 = kv_cap * (s->kv_fp8 ? (n_kv / 2) : n_kv);
    int variant = (!has_messages && is_swa) ? 0 : 1;
    int64_t slot_ch = 2 * n_kv + 2 * d;
    int64_t rslot = (int64_t)il * 16 * slot_ch;
    int64_t kv_flags = (k_dyn ? 1 : 0) | (s->kv_fp8 ? 2 : 0) | (s->spec_recording ? 4 : 0);
    int64_t n_ctas = (int64_t)s->coop_ctas;
    PcArg ldesc_arg = a_u32v(s->coop_ldesc, (int64_t)ip * 32, 32);
    PcArg pdesc_arg = a_u32v(s->proj_desc, (int64_t)(ip * 2 + variant) * 80, 80);
    PcArg bar_arg = a_u32v(s->coop_bar, 0, 4);

    /* Launch 1 of 3: Cooperative Attn QKV + KV Cache */
    PcArg qkv_full[39] = {
        a_int(d), a_int(np), a_int(stack),
        a_int(*n_blocks), a_int(bank_n_blocks), a_int(has_messages ? 1 : 0),
        a_int(n_kv), a_int(pos_arg), a_int(kv_cap), a_int(kv_flags),
        a_f32(hp->rms_eps), a_f32(hp->qk_clip),
        ldesc_arg, pdesc_arg,
        a_arena(s), a_arena(s),
        a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack), a_f32v(s->cur, 0, nd),
        a_f32v(s->bank_blk, 0, INK_MAX_BLOCKS * stack), a_f32v(s->bank_out, 0, nd),
        a_f32v(s->messages, 0, 4 * stack), a_f32v(s->inp3, 0, 3 * stack), a_f32v(s->inp3b, 0, 3 * stack),
        a_f32v(s->ctrl_inv, 0, 3 * np * 2), a_u32v(s->ctrl_gate, 0, 3 * np * 32),
        a_u32v(s->x_bf16, 0, 3 * (stack / 4)), a_u32v(s->x_act_sc, 0, 3 * (stack / 128)),
        a_f32v(s->proj, 0, (int64_t)s->proj_floats),
        a_f32v(s->k_raw, 0, np * n_kv), a_f32v(s->v_raw, 0, np * n_kv),
        k_dyn ? a_f32v(s->kdyn_buf, 0, np * n_dyn) : a_f32v(s->dummy_f32, 0, 64),
        k_dyn ? a_f32v(s->vdyn_buf, 0, np * n_dyn) : a_f32v(s->dummy_f32, 0, 64),
        a_f32v(s->conv_k[il], 0, n_kv * 3), a_f32v(s->conv_v[il], 0, n_kv * 3),
        s->spec_recording ? a_f32v(s->spec_raw_log, rslot, 32 * n_kv) : a_f32v(s->dummy_f32, 0, 64),
        a_u16v(s->kv_k[il], 0, kv_u16), a_u16v(s->kv_v[il], 0, kv_u16),
        a_u32v(s->dev_pos, 0, 1), bar_arg,
    };
    if (pc_launch_coop_groups(s->k_tc120_coop_attn_qkv_nb16, n_ctas, 128, qkv_full, 39, s->stream) != PC_OK) {
        return host_fail(s, "ink_tc120_coop_attn_qkv_nb16");
    }

    /* Launch 2 of 3: Split-K Online FlashAttention */
    float tau_alpha = is_swa ? 0.0f : hp->log_scale_alpha;
    float tau_floor = (float)hp->log_scale_floor;
    int64_t dims0 = n_head | (n_head_kv << 16) | (hd << 32) | (n_rel << 48);
    int64_t dims1 = hp->rel_extent | ((int64_t)is_swa << 24) | (hp->swa << 32) | ((int64_t)s->kv_fp8 << 56);
    int64_t gqa = n_head / n_head_kv;
    int64_t q_in_g = gqa < 8 ? gqa : 8;
    int64_t t_step = 8 / q_in_g;
    int64_t g_chunks = (gqa + q_in_g - 1) / q_in_g;
    int64_t oa_items = ((np + t_step - 1) / t_step) * n_head_kv * g_chunks;
    int64_t sk = 16;
    CALL(s, K_ATTN_ONLINE_SK, oa_items * sk,
         a_int(dims0), a_int(dims1), a_int(kv_cap), a_int(pos_arg), a_int(np | (sk << 16)),
         a_f32v(s->q_buf, 0, np * n_q),
         a_f32v(s->r_buf, 0, np * n_head * n_rel),
         a_tensor_f32(s, &L->attn_rel_bias),
         a_f32v(s->sinks_buf, 0, np * n_head),
         a_u16v(s->kv_k[il], 0, kv_u16),
         a_u16v(s->kv_v[il], 0, kv_u16),
         a_f32v(s->attn_sk_o, 0, np * n_head * sk * hd),
         a_f32v(s->attn_sk_ms, 0, np * n_head * sk * 2),
         a_int((L->attn_q_clip.present ? 1 : 0) | (L->attn_rel_clip.present ? 2 : 0)),
         a_f32(hp->qk_clip), a_f32(hp->rel_clip), a_f32(tau_alpha), a_f32(tau_floor),
         L->attn_q_clip.present ? a_tensor_f32(s, &L->attn_q_clip) : a_f32v(s->dummy_f32, 0, 64),
         L->attn_rel_clip.present ? a_tensor_f32(s, &L->attn_rel_clip) : a_f32v(s->dummy_f32, 0, 64),
         a_u32v(s->dev_pos, 0, 1));

    /* Launch 3 of 3: Cooperative O-Proj + Attn Post + FFN Mix/Ctrl/Norm + Router + Dedup + NVFP4 MoE + Post */
    int64_t n_used = hp->n_expert_used;
    int64_t n_ff = hp->n_ff_exp;
    int64_t n_ent = np * n_used;
    int64_t gu_tot_w = (int64_t)(c->gu_bytes / 4);
    int64_t gu_nv_w = 2 * n_ff * (d / 8);
    int64_t dn_tot_w = (int64_t)(c->dn_bytes / 4);
    int64_t dn_nv_w = d * (n_ff / 8);
    float eff_sc = INK_NVFP4_GSCALE_W * INK_NVFP4_GSCALE_X;
    PcBuffer wo_dev = tensor_dev(s, &L->attn_output);
    int64_t wo_n_k128 = n_q / 128;
    PcArg ab_arg = s->ablate_dirs
        ? a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d)
        : a_f32v(s->dummy_f32, 0, 64);
    PcArg ao_log_arg = s->spec_recording
        ? a_f32v(s->spec_raw_log, rslot + 32 * n_kv, np * d)
        : a_f32v(s->dummy_f32, 0, 64);
    PcArg fo_log_arg = s->spec_recording
        ? a_f32v(s->spec_raw_log, rslot + 32 * n_kv + 16 * d, np * d)
        : a_f32v(s->dummy_f32, 0, 64);
    PcArg fo_bak_arg = (s->spec_recording && s->spec_conv_bak)
        ? a_f32v(s->spec_conv_bak + (s->conv_fo[il] - s->conv_all), 0, d * 3)
        : a_f32v(s->dummy_f32, 0, 64);

    PcArg omoe_args[56] = {
        a_int(d), a_int(np), a_int(stack), a_int(n_head), a_int(n_q),
        a_int(*n_blocks), a_int(has_messages ? 1 : 0), a_int(s->spec_recording ? 1 : 0),
        a_int(hp->n_expert), a_int(n_used), a_int(n_ff),
        a_int(gu_tot_w), a_int(dn_tot_w),
        a_f32(hp->rms_eps), a_f32(hp->expert_weights_scale), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
        a_f32(INK_NVFP4_GSCALE_X), a_f32(eff_sc),
        ldesc_arg, a_arena(s),
        a_f32v(s->attn_sk_o, 0, np * n_head * 16 * hd), a_f32v(s->attn_sk_ms, 0, np * n_head * 16 * 2),
        a_f32v(s->gate_buf, 0, np * n_q),
        a_view(wo_dev, 0, d * (n_q / 4)), a_view(wo_dev, d * n_q, d * wo_n_k128),
        a_f32v(s->mv_part, 0, 8 * nd), ab_arg, a_f32v(s->o_raw, 0, nd),
        a_f32v(s->conv_ao[il], 0, d * 3), ao_log_arg,
        a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack), a_f32v(s->cur, 0, nd), a_f32v(s->messages, 0, 4 * stack),
        a_f32v(s->norm_b2, 0, nd), a_f32v(s->norm_buf, 0, nd),
        a_f32v(s->ctrl_inv, 0, 3 * np * 2), a_u32v(s->ctrl_gate, 0, 3 * np * 32),
        a_u32v(s->x_bf16, 0, (int64_t)s->x_bf16_words), a_u32v(s->x_act_sc, 0, np * ((n_q / 64) + 16)),
        a_f32v(s->router_logits, 0, np * hp->n_expert),
        a_u32v(s->moe_ids, 0, n_ent), a_f32v(s->moe_wts, 0, n_ent),
        a_u32v(s->moe_tasks, 0, (int64_t)s->moe_tasks_words),
        a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_nv_w * 4, (int64_t)c->cap * gu_tot_w),
        a_f32v(s->moe_gu_out, 0, n_ent * 2 * n_ff),
        a_u32v(s->moe_hid_bf16, 0, n_ent * (n_ff / 8)), a_u32v(s->moe_hid_sc, 0, n_ent * (n_ff / 64)),
        a_view(c->dn, 0, (int64_t)c->cap * dn_tot_w), a_view(c->dn, dn_nv_w * 4, (int64_t)c->cap * dn_tot_w),
        a_f32v(s->moe_down_out, 0, n_ent * d),
        a_f32v(s->conv_fo[il], 0, d * 3), fo_bak_arg, fo_log_arg,
        bar_arg,
    };
    if (pc_launch_coop_groups(s->k_tc120_coop_o_moe_nb16, n_ctas, 128, omoe_args, 56, s->stream) != PC_OK) {
        return host_fail(s, "ink_tc120_coop_o_moe_nb16");
    }
    if (block_start) (*n_blocks)++;
    return 0;
}

/* One logical layer il (physical layer ip) for the np tokens of the batch,
   which sit at positions pos .. pos + np - 1. */
static int dispatch_layer(InkSession *s, int il, int ip, int64_t np, int *n_blocks, int has_messages) {
    if (dispatch_layer_pre(s, il, ip, np, n_blocks, has_messages) != 0) return 1;
    const InkHParams *hp = &s->gguf.hp;
    const ExpertCache *c = &s->experts[ip];
    uint32_t gu_type = c->gu_type, dn_type = c->dn_type;
    int valid_gu = (gu_type == INK_GGML_IQ4_NL || gu_type == INK_GGML_Q8_0 || gu_type == INK_CUDA_TYPE_NVFP4 || gu_type == INK_CUDA_TYPE_MXFP8);
    int valid_dn = (dn_type == INK_GGML_IQ4_NL || dn_type == INK_GGML_Q8_0 || dn_type == INK_CUDA_TYPE_NVFP4 || dn_type == INK_CUDA_TYPE_MXFP8);
    if (!valid_gu || !valid_dn) {
        snprintf(s->error, sizeof s->error, "unsupported expert types %u and %u", gu_type, dn_type);
        return 1;
    }
    int use_mma = np >= 1 && !s->no_mma && !s->oracle_q8 && !s->no_tables && hp->n_embd % 32 == 0;
    if ((use_mma && hp->n_ff_exp % 32 == 0) || gu_type == INK_CUDA_TYPE_NVFP4 || gu_type == INK_CUDA_TYPE_MXFP8) {
        return dispatch_moe_mma(s, il, ip, np, gu_type == INK_GGML_Q8_0, dn_type == INK_GGML_Q8_0);
    }
    PcBuffer ids = s->moe_ids;
    if (!s->capturing && stream_experts(s, ip, (int)(np * hp->n_expert_used), &ids) != 0) return 1;
    return dispatch_layer_moe(s, il, ip, np, ids);
}

static char *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = '\0';
    fclose(f);
    *out_len = (size_t)n;
    return buf;
}

/* Device memory that reads as zero until a kernel writes it. */
static int alloc_zero(InkSession *s, PcBuffer *b, size_t bytes) {
    bytes = (bytes + 3) & ~(size_t)3;
    if (bytes < 256) bytes = 256;
    if (pc_alloc(bytes, b) != PC_OK) {
        snprintf(s->error, sizeof s->error, "out of VRAM allocating %zu bytes: %s", bytes, pc_log());
        return 1;
    }
    if (pc_fill(*b, 0, bytes / 4, s->stream) != PC_OK) return host_fail(s, "clear");
    return 0;
}

static void free_buf(PcBuffer *b) { if (*b) { pc_free(*b); *b = 0; } }

/* Copy host bytes to the device in pieces, so the driver's staging stays small. */
static int upload_big(InkSession *s, PcBuffer dst, const uint8_t *src, size_t bytes) {
    const size_t piece = (size_t)64 << 20;
    for (size_t at = 0; at < bytes; at += piece) {
        size_t n = bytes - at < piece ? bytes - at : piece;
        if (pc_upload(dst + at, src + at, n, s->stream) != PC_OK) return host_fail(s, "upload weights");
    }
    return 0;
}

static int is_expert_tensor(const InkLayerTensors *L, const InkTensor *t) {
    return t == &L->ffn_gate_up_exps || t == &L->ffn_down_exps;
}

static int is_fast_q4_attn_tensor(const InkLayerTensors *L, const InkTensor *t) {
    return t == &L->attn_q || t == &L->attn_k || t == &L->attn_k_conv_proj ||
           t == &L->attn_v || t == &L->attn_v_conv_proj || t == &L->attn_rel ||
           t == &L->attn_sink_proj || t == &L->attn_gate || t == &L->attn_output;
}

static int is_l2_hot_qkv_o_tensor(const InkLayerTensors *L, const InkTensor *t) {
    return t == &L->attn_q || t == &L->attn_k || t == &L->attn_v || t == &L->attn_output;
}

typedef int (*InkCuCtxGetDeviceFn)(int *device);
typedef int (*InkCuDeviceGetAttrFn)(int *pi, int attrib, int dev);

static int ink_detect_cuda_cc_enabled(void) {
    const char *env_cc = getenv("INK_CC_MODE");
    if (env_cc && *env_cc) return atoi(env_cc) != 0;
#if !defined(_WIN32)
    void *nvml = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (nvml) {
        typedef int (*NvmlInitFn)(void);
        typedef struct { unsigned int cc_feature; unsigned int dev_tools; unsigned int env; } NvmlCcState;
        typedef int (*NvmlGetCcFn)(NvmlCcState *);
        void *s_init = dlsym(nvml, "nvmlInit_v2");
        void *s_cc   = dlsym(nvml, "nvmlSystemGetConfComputeState");
        if (s_init && s_cc) {
            NvmlInitFn fn_init = NULL;
            NvmlGetCcFn fn_cc = NULL;
            memcpy(&fn_init, &s_init, sizeof fn_init);
            memcpy(&fn_cc, &s_cc, sizeof fn_cc);
            NvmlCcState st = {0, 0, 0};
            if (fn_init() == 0 && fn_cc(&st) == 0 && st.cc_feature != 0) return 1;
        }
    }
#endif
    return 0;
}

static void ink_cuda_pin_l2_persisting_window(InkSession *s, const PcDeviceInfo *info, size_t hot_bytes) {
    if (!s || !s->stream || !s->weights || hot_bytes == 0 || info->major < 8) return;
    if (getenv("INK_NO_L2_PIN") != NULL) return;
    void *get_dev_sym   = ps_cuda_resolve_driver_sym("cuCtxGetDevice");
    void *get_attr_sym  = ps_cuda_resolve_driver_sym("cuDeviceGetAttribute");
    void *set_limit_sym = ps_cuda_resolve_driver_sym("cuCtxSetLimit");
    void *set_attr_sym  = ps_cuda_resolve_driver_sym("cuStreamSetAttribute");
    if (!set_attr_sym) set_attr_sym = ps_cuda_resolve_driver_sym("cuStreamSetAttribute_v2");
    if (!set_attr_sym) return;

    int dev = 0;
    if (get_dev_sym) {
        InkCuCtxGetDeviceFn fn_dev = NULL;
        memcpy(&fn_dev, &get_dev_sym, sizeof fn_dev);
        (void)fn_dev(&dev);
    }
    int max_persist_i = 0, max_win_i = 0;
    if (get_attr_sym) {
        InkCuDeviceGetAttrFn fn_ga = NULL;
        memcpy(&fn_ga, &get_attr_sym, sizeof fn_ga);
        (void)fn_ga(&max_persist_i, INK_CU_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE, dev);
        (void)fn_ga(&max_win_i, INK_CU_DEV_ATTR_MAX_ACCESS_POLICY_WINDOW_SIZE, dev);
    }
    size_t max_persist = (max_persist_i > 0) ? (size_t)max_persist_i
                       : (info->major >= 12 ? (96ULL << 20) : (info->major >= 9 ? (50ULL << 20) : (32ULL << 20)));
    size_t max_win     = (max_win_i > 0) ? (size_t)max_win_i : (128ULL << 20);

    size_t persist_limit = hot_bytes < max_persist ? hot_bytes : max_persist;
    size_t win_bytes     = hot_bytes < max_win     ? hot_bytes : max_win;
    if (win_bytes > max_persist) win_bytes = max_persist;
    if (win_bytes == 0) return;

    if (set_limit_sym && persist_limit > 0) {
        PsCuCtxSetLimitFn fn_limit = NULL;
        memcpy(&fn_limit, &set_limit_sym, sizeof fn_limit);
        if (fn_limit(PS_CUDA_CU_LIMIT_PERSISTING_L2_CACHE_SIZE, persist_limit) == 0) {
            s->l2_persist_limit_bytes = (uint64_t)persist_limit;
        }
    }
    PsCuStreamSetAttributeFn fn_attr = NULL;
    memcpy(&fn_attr, &set_attr_sym, sizeof fn_attr);
    PsCudaStreamAttrValue val;
    memset(&val, 0, sizeof val);
    val.access_policy_window.base_ptr  = (void *)(uintptr_t)s->weights;
    val.access_policy_window.num_bytes = win_bytes;
    val.access_policy_window.hit_ratio = 1.0f;
    val.access_policy_window.hit_prop  = INK_CU_ACCESS_PROPERTY_PERSISTING;
    val.access_policy_window.miss_prop = INK_CU_ACCESS_PROPERTY_STREAMING;
    if (fn_attr(s->stream, PS_CUDA_CU_STREAM_ATTR_ACCESS_POLICY_WINDOW, &val) == 0) {
        s->l2_pinned_bytes = (uint64_t)win_bytes;
        const InkHParams *hp = &s->gguf.hp;
        fprintf(stderr,
                "psionic-cuda: pinned %.2f MB of L%lld..L%lld %lldx-looped QKV+O + Null(U) LoRA in L2 "
                "(persist_limit=%.2f MB, max_window=%.2f MB, hitRatio=1.0)\n",
                (double)win_bytes / (1024.0 * 1024.0),
                (long long)hp->loop_start, (long long)(hp->loop_end - 1), (long long)hp->loop_count,
                (double)s->l2_persist_limit_bytes / (1024.0 * 1024.0),
                (double)max_win / (1024.0 * 1024.0));
    }
}

static void ink_cuda_set_stream_l2_window(InkSession *s, PcBuffer base, size_t win_bytes, int miss_prop) {
    if (!s || !s->stream || !base || win_bytes == 0 || s->l2_persist_limit_bytes == 0) return;
    void *set_attr_sym = ps_cuda_resolve_driver_sym("cuStreamSetAttribute");
    if (!set_attr_sym) set_attr_sym = ps_cuda_resolve_driver_sym("cuStreamSetAttribute_v2");
    if (!set_attr_sym) return;
    PsCuStreamSetAttributeFn fn_attr = NULL;
    memcpy(&fn_attr, &set_attr_sym, sizeof fn_attr);
    PsCudaStreamAttrValue val;
    memset(&val, 0, sizeof val);
    val.access_policy_window.base_ptr  = (void *)(uintptr_t)base;
    val.access_policy_window.num_bytes = win_bytes;
    val.access_policy_window.hit_ratio = 1.0f;
    val.access_policy_window.hit_prop  = INK_CU_ACCESS_PROPERTY_PERSISTING;
    val.access_policy_window.miss_prop = miss_prop;
    (void)fn_attr(s->stream, PS_CUDA_CU_STREAM_ATTR_ACCESS_POLICY_WINDOW, &val);
}

static int is_loop_ctrl_tensor(const InkLayerTensors *L, const InkTensor *t) {
    for (int c = 0; c < 4; c++) {
        if (t == &L->loop_ctrl_down[c] || t == &L->loop_ctrl_gain[c] || t == &L->loop_ctrl_forget[c]) return 1;
    }
    return 0;
}

static uint64_t cuda_dev_tensor_bytes(const InkTensor *t, int force_f32) {
    if (force_f32 || t->ndims == 1) {
        uint64_t ne = 1;
        for (uint32_t d = 0; d < t->ndims; d++) ne *= t->dims[d];
        return ne * 4;
    }
    if (t->type == INK_GGML_F32 || t->type == INK_GGML_Q8_0 || t->type == INK_GGML_IQ4_NL) return t->nbytes;
    if (t->ndims == 2 && (t->dims[0] % 32) == 0) return t->dims[1] * (t->dims[0] / 32) * 34;
    uint64_t ne = 1;
    for (uint32_t d = 0; d < t->ndims; d++) ne *= t->dims[d];
    return ne * 4;
}

static int env_on(const char *name) {
    const char *v = getenv(name);
    return v != NULL && v[0] != '\0' && v[0] != '0';
}

static int64_t env_mb(const char *name) {
    const char *v = getenv(name);
    if (!v || !*v) return -1;
    long long n = atoll(v);
    return n > 0 ? (int64_t)n : -1;
}

static int64_t to_mb(size_t bytes) { return (int64_t)((bytes + 1048575u) / 1048576u); }

/* ---- Stage C3B: Native Coax CUDA DSpark (mtp.safetensors) ---- */
static float bf16_to_f32_cuda_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int mtp_seek(FILE *f, int64_t off) {
#ifdef _WIN32
    return _fseeki64(f, off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

static int mtp_find_span_cuda(const char *hdr, int64_t data_start, size_t file_size,
                              const char *name, int64_t expected_bytes, MtpSpan *out) {
    out->off = -1;
    out->bytes = 0;
    char needle[128];
    snprintf(needle, sizeof needle, "\"%s\"", name);
    const char *p = strstr(hdr, needle);
    if (!p) return 1;
    const char *obj = strchr(p + strlen(needle), '{');
    if (!obj) return 1;
    const char *end = strchr(obj, '}');
    if (!end) return 1;
    const char *doff = strstr(obj, "\"data_offsets\"");
    if (!doff || doff > end) return 1;
    const char *lb = strchr(doff, '[');
    if (!lb || lb > end) return 1;
    char *ep = NULL;
    int64_t s0 = strtoll(lb + 1, &ep, 10);
    if (!ep || ep > end) return 1;
    const char *comma = strchr(ep, ',');
    if (!comma || comma > end) return 1;
    int64_t s1 = strtoll(comma + 1, &ep, 10);
    if (!ep || ep > end) return 1;
    if (s0 < 0 || s1 <= s0 || (s1 - s0) != expected_bytes) return 1;
    int64_t off = data_start + s0;
    if ((off & 3) != 0 || (size_t)(data_start + s1) > file_size) return 1;
    out->off = off;
    out->bytes = s1 - s0;
    return 0;
}

static int dspark_iq4_mm(InkSession *s, PcBuffer wq, PcBuffer wd, int64_t rows, int64_t cols, int64_t np,
                         PcBuffer xb_buf, int64_t xb_word_off, PcBuffer out_buf, int64_t out_elem_off) {
    int64_t blocks = cols / 32;
    int64_t rtiles = (rows + 15) / 16;
    for (int64_t t0 = 0; t0 < np; t0 += 8) {
        int64_t tn = (np - t0 < 8) ? (np - t0) : 8;
        int64_t sk = (rows <= 2560 && blocks >= 32 && (size_t)(4 * tn * rows) <= s->mv_part_floats) ? 4 : 1;
        if (sk > 1) {
            CALL(s, K_IQ4_MMA_NB8_SK, rtiles * sk, a_int(rows), a_int(rows), a_int(cols), a_int(tn), a_int(sk),
                 a_view(wq, 0, rows * blocks * 4), a_view(wd, 0, rows * blocks),
                 a_u32v(xb_buf, xb_word_off + t0 * (cols / 2), tn * (cols / 2)),
                 a_f32v(s->mv_part, 0, sk * tn * rows));
            CALL(s, K_SK_REDUCE, tn * rows, a_int(tn * rows), a_int(sk), a_int(0),
                 a_f32v(s->mv_part, 0, sk * tn * rows), a_f32v(out_buf, out_elem_off + t0 * rows, tn * rows));
        } else {
            CALL(s, K_IQ4_MMA_NB8_SK, rtiles, a_int(rows), a_int(rows), a_int(cols), a_int(tn), a_int(1),
                 a_view(wq, 0, rows * blocks * 4), a_view(wd, 0, rows * blocks),
                 a_u32v(xb_buf, xb_word_off + t0 * (cols / 2), tn * (cols / 2)),
                 a_f32v(out_buf, out_elem_off + t0 * rows, tn * rows));
        }
    }
    return 0;
}

static int dspark_upload_iq4_relayout(InkSession *s, FILE *f, MtpSpan sp, uint8_t *hbuf, size_t hbuf_bytes,
                                      PcBuffer dst_q, PcBuffer dst_d, int64_t total_rows, int64_t row0_base,
                                      int64_t n_rows, int64_t cols) {
    int64_t blocks = cols / 32;
    size_t row_bytes = (size_t)cols * 2;
    size_t cap_bytes = hbuf_bytes < s->stage_bytes ? hbuf_bytes : s->stage_bytes;
    int64_t piece = (int64_t)(cap_bytes / row_bytes);
    if (piece > n_rows) piece = n_rows;
    if (piece <= 0) return 1;
    if (mtp_seek(f, sp.off) != 0) return 1;
    for (int64_t r = 0; r < n_rows; r += piece) {
        int64_t n = (n_rows - r < piece) ? (n_rows - r) : piece;
        size_t nb = (size_t)n * row_bytes;
        if (fread(hbuf, 1, nb, f) != nb) return 1;
        if (pc_upload(s->stage, hbuf, nb, s->stream) != PC_OK) return 1;
        CALL(s, K_BF16_TO_IQ4_RELAYOUT, n * blocks,
             a_int(total_rows), a_int(row0_base + r), a_int(n), a_int(blocks),
             a_u16v(s->stage, 0, n * cols),
             a_view(dst_q, 0, total_rows * blocks * 4), a_view(dst_d, 0, total_rows * blocks));
        if (pc_sync_stream(s->stream) != PC_OK) return 1;
    }
    return 0;
}

static int dspark_upload_iq4_row(InkSession *s, FILE *f, MtpSpan sp, uint8_t *hbuf, size_t hbuf_bytes,
                                 PcBuffer dst_q, PcBuffer dst_d, int64_t n_rows, int64_t cols) {
    int64_t blocks = cols / 32;
    size_t row_bytes = (size_t)cols * 2;
    size_t cap_bytes = hbuf_bytes < s->stage_bytes ? hbuf_bytes : s->stage_bytes;
    int64_t piece = (int64_t)(cap_bytes / row_bytes);
    if (piece > n_rows) piece = n_rows;
    if (piece <= 0) return 1;
    if (mtp_seek(f, sp.off) != 0) return 1;
    for (int64_t r = 0; r < n_rows; r += piece) {
        int64_t n = (n_rows - r < piece) ? (n_rows - r) : piece;
        size_t nb = (size_t)n * row_bytes;
        if (fread(hbuf, 1, nb, f) != nb) return 1;
        if (pc_upload(s->stage, hbuf, nb, s->stream) != PC_OK) return 1;
        CALL(s, K_BF16_TO_IQ4_ROW, n * blocks,
             a_int(r), a_int(n), a_int(blocks),
             a_u16v(s->stage, 0, n * cols),
             a_view(dst_q, 0, n_rows * blocks * 4), a_view(dst_d, 0, n_rows * blocks));
        if (pc_sync_stream(s->stream) != PC_OK) return 1;
    }
    return 0;
}

static char g_ink_default_dflash_path[1024] = "";

void ink_set_default_dflash_path(const char *dflash_path) {
    if (!dflash_path) { g_ink_default_dflash_path[0] = '\0'; return; }
    snprintf(g_ink_default_dflash_path, sizeof g_ink_default_dflash_path, "%s", dflash_path);
}

static int dflash_upload_weight(InkSession *s, FILE *f, InkDFlashSpan sp, uint8_t *hbuf, size_t hbuf_bytes,
                                PcBuffer dst_q, PcBuffer dst_d, int64_t total_rows, int64_t row0_base,
                                int64_t n_rows, int64_t cols) {
    if (!s->dspark.df_mxfp8) {
        MtpSpan msp = { .off = sp.off, .bytes = sp.bytes };
        return dspark_upload_iq4_relayout(s, f, msp, hbuf, hbuf_bytes, dst_q, dst_d, total_rows, row0_base, n_rows, cols);
    }
    size_t row_bytes = (size_t)cols * 2;
    size_t cap_bytes = hbuf_bytes < s->stage_bytes ? hbuf_bytes : s->stage_bytes;
    int64_t piece = (int64_t)(cap_bytes / row_bytes);
    piece = (piece >= n_rows) ? n_rows : ((piece / 16) * 16);
    if (piece <= 0 || ink_df_seek(f, sp.off) != 0) return 1;
    int64_t n_k128 = cols >> 7;
    int64_t tot_r16 = (total_rows + 15) >> 4;
    for (int64_t r = 0; r < n_rows; r += piece) {
        int64_t n = (n_rows - r < piece) ? (n_rows - r) : piece;
        size_t nb = (size_t)n * row_bytes;
        if (fread(hbuf, 1, nb, f) != nb || pc_upload(s->stage, hbuf, nb, s->stream) != PC_OK) return 1;
        int64_t items = ((n + 15) >> 4) * n_k128;
        PcArg ma[6] = {
            a_int(n), a_int(row0_base + r), a_int(cols),
            a_u16v(s->stage, 0, n * cols),
            a_u32v(dst_q, 0, tot_r16 * n_k128 * 512),
            a_u32v(dst_d, 0, tot_r16 * n_k128 * 16),
        };
        if (pc_launch_groups(s->k_tc120_bf16_to_mxfp8_swz16, items, 128, ma, 6, s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) return 1;
    }
    return 0;
}

static int dflash_mm(InkSession *s, PcBuffer wq, PcBuffer wd, int64_t rows, int64_t cols, int64_t np,
                     PcBuffer xb_buf, PcBuffer x_mx, PcBuffer x_sc, PcBuffer out_buf, int add_res) {
    if (s->dspark.df_mxfp8) {
        int64_t rtiles16 = (rows + 15) >> 4, n_k128 = cols >> 7, t_tiles = (np + 15) >> 4;
        PcArg ga[10] = {
            a_int(rows), a_int(cols), a_int(np), a_int(1), a_int(add_res ? 1 : 0),
            a_u32v(wq, 0, rtiles16 * n_k128 * 512),
            a_u32v(wd, 0, rtiles16 * n_k128 * 16),
            a_u32v(x_mx, 0, np * (cols >> 2)),
            a_u32v(x_sc, 0, np * n_k128),
            a_f32v(out_buf, 0, np * rows),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_gemm_swz_16_sk, t_tiles * rtiles16, 32, ga, 10, s->stream, 1)
            : pc_launch_groups(s->k_tc120_mxfp8_gemm_swz_16_sk, t_tiles * rtiles16, 32, ga, 10, s->stream);
        return (st == PC_OK) ? 0 : 1;
    }
    PcBuffer dst = add_res ? s->dspark.tmp_f32 : out_buf;
    if (dspark_iq4_mm(s, wq, wd, rows, cols, np, xb_buf, 0, dst, 0) != 0) return 1;
    if (add_res) {
        int64_t tot = np * rows, grp = (tot + 255) / 256;
        PcArg aa[2] = { a_f32v(dst, 0, tot), a_f32v(out_buf, 0, tot) };
        if (pc_launch_groups(s->k_tc_dflash_add_res, grp, 256, aa, 2, s->stream) != PC_OK) return 1;
    }
    return 0;
}

static void ink_dspark_close(InkSession *s) {
    if (!s) return;
    CudaDspark *d = &s->dspark;
    for (int i = 0; i < 16; i++) {
        if (d->draft_graph[i]) { pc_graph_free(d->draft_graph[i]); d->draft_graph[i] = NULL; }
    }
    for (int i = 0; i < 33; i++) {
        for (int j = 0; j < 33; j++) {
            if (d->absorb_graph[i][j]) { pc_graph_free(d->absorb_graph[i][j]); d->absorb_graph[i][j] = NULL; }
        }
    }
    if (!d->is_dflash) {
        for (int i = 0; i < 5; i++) {
            free_buf(&d->layers[i].kv_k);
            free_buf(&d->layers[i].kv_v);
        }
    } else {
        for (int i = 0; i < 5; i++) { d->layers[i].kv_k = 0; d->layers[i].kv_v = 0; }
    }
    free_buf(&d->kv_k_all);
    free_buf(&d->kv_v_all);
    free_buf(&d->prev_cb_bf16);
    free_buf(&d->fold_w_bf16);
    free_buf(&d->lm_swz_q);
    free_buf(&d->lm_swz_d);
    free_buf(&d->small_buf);
    free_buf(&d->weights_buf);
    free_buf(&d->scratch_buf);
    d->ready = 0;
    d->is_dflash = 0;
}

static void df_wt_plan(int64_t rows, int64_t cols, int is_mx, size_t *w_sz, size_t *off_q, size_t *off_d) {
    size_t qb = is_mx ? ((size_t)((rows + 15) >> 4) * (size_t)(cols >> 7) * 2048u)
                      : ((size_t)rows * (size_t)(cols / 32) * 16u);
    size_t db = is_mx ? ((size_t)((rows + 15) >> 4) * (size_t)(cols >> 7) * 64u)
                      : ((size_t)rows * (size_t)(cols / 32) * 2u);
    *off_q = *w_sz; *w_sz += (qb + 255u) & ~(size_t)255u;
    *off_d = *w_sz; *w_sz += (db + 255u) & ~(size_t)255u;
}

static int ink_dflash_open_into(InkSession *s, const char *df_path) {
    CudaDspark *d = &s->dspark;
    const InkHParams *hp = &s->gguf.hp;
    if (!s->can_verify_nb || !s->k_tc_dflash_taps_unit_norm || !s->k_tc_dflash_rmsn_act ||
        !s->k_tc_dflash_kv_absorb_nl || !s->k_tc_dflash_block_prep_nb16 ||
        !s->k_tc_dflash_qkv_rope_nb16 || !s->k_tc_dflash_attn_sk_nb16 ||
        !s->k_tc_dflash_attn_reduce_nb16 || !s->k_tc_dflash_silu_act_nb16 ||
        !s->k_tc_dflash_topk_s1 || !s->k_tc_dflash_refiner_chain) return 1;

    FILE *f = fopen(df_path, "rb");
    if (!f) return 1;
    InkDFlashParsed P;
    if (ink_dflash_parse_safetensors(f, &P) != 0) { fclose(f); return 1; }
    int total_exec_slots = (int)(hp->loop_start + hp->loop_count * (hp->loop_end - hp->loop_start) + (hp->n_phys - hp->loop_end));
    coax_t_InklingDFlashConfig acfg = {
        .hidden_size = P.hidden_size, .num_layers = P.num_layers, .intermediate_size = P.intermediate_size,
        .num_q_heads = P.num_q_heads, .num_kv_heads = P.num_kv_heads, .head_dim = P.head_dim,
        .block_size = P.block_size, .sliding_window = P.sliding_window,
        .rms_norm_eps = P.rms_norm_eps, .rope_theta = P.rope_theta,
    };
    for (int i = 0; i < 5; i++) acfg.target_tap_slots.e[i] = P.target_tap_slots[i];
    if (inkling_dflash_admit_config(acfg, hp->n_embd, total_exec_slots) != COAX_InklingLoopStatus_ok) {
        fclose(f); return 1;
    }

    int64_t d_dim = P.hidden_size, nl = P.num_layers, inter = P.intermediate_size;
    int64_t nv = hp->n_vocab_unpadded > 0 ? hp->n_vocab_unpadded : hp->n_vocab;
    int64_t pb = s->batch;
    int is_mx = (s->sm120_tc_ready && s->k_tc120_bf16_to_mxfp8_swz16 && s->k_tc120_mxfp8_gemm_swz_16_sk &&
                 s->k_sm120_mxfp8_quant && getenv("INK_DFLASH_IQ4") == NULL) ? 1 : 0;
    d->df_mxfp8 = is_mx;
    d->df_nlayers = (int)nl;
    d->df_inter = (int)inter;
    d->df_block_size = P.block_size;
    d->df_swa_cap = (P.sliding_window + (int)pb < s->max_ctx) ? (P.sliding_window + (int)pb) : s->max_ctx;
    d->df_full_cap = s->max_ctx;
    d->df_has_ref = P.has_refiner;
    d->df_has_tap_mix = P.has_tap_mix;
    d->kv_fp8 = 0;
    for (int i = 0; i < 5; i++) d->df_tap_slots[i] = P.target_tap_slots[i];

#define ALIGN256(x) (((x) + 255u) & ~(size_t)255u)
    size_t small_sz = 0;
    size_t off_mask = small_sz; small_sz += ALIGN256(16 * (size_t)d_dim * 2);
    size_t off_hnorm = small_sz; small_sz += ALIGN256((size_t)d_dim * 2);
    size_t off_norm = small_sz; small_sz += ALIGN256((size_t)d_dim * 2);
    size_t off_knctx = small_sz; small_sz += ALIGN256((size_t)nl * 128 * 2);
    size_t off_ifrq = small_sz; small_sz += ALIGN256(64 * 4);
    size_t off_mhdn = small_sz; small_sz += ALIGN256((size_t)d_dim * 2);
    size_t off_mhrb = small_sz; small_sz += ALIGN256(768 * 2);
    size_t off_rwst = small_sz; small_sz += ALIGN256(768 * 512 * 2);
    size_t off_foldb = small_sz; small_sz += ALIGN256((size_t)nv * 4);
    size_t off_dln[5], off_iln[5], off_pln[5], off_qn[5], off_kn[5];
    for (int i = 0; i < nl; i++) {
        off_dln[i] = small_sz; small_sz += ALIGN256((size_t)d_dim * 2);
        off_iln[i] = small_sz; small_sz += ALIGN256((size_t)d_dim * 2);
        off_pln[i] = small_sz; small_sz += ALIGN256((size_t)d_dim * 2);
        off_qn[i]  = small_sz; small_sz += ALIGN256(128 * 2);
        off_kn[i]  = small_sz; small_sz += ALIGN256(128 * 2);
    }

    size_t w_sz = 0, off_fcq, off_fcd, off_kvq = 0, off_kvd = 0, off_rcq = 0, off_rcd = 0;
    size_t off_fwq = 0, off_fwd = 0;
    size_t off_kcq[5] = {0}, off_kcd[5] = {0}, off_lq[5][4], off_ld[5][4];
    df_wt_plan(d_dim, 5 * d_dim, is_mx, &w_sz, &off_fcq, &off_fcd);
    if (P.has_tap_mix) {
        for (int i = 0; i < nl; i++) df_wt_plan(2048, d_dim, is_mx, &w_sz, &off_kcq[i], &off_kcd[i]);
    } else {
        df_wt_plan(nl * 2048, d_dim, is_mx, &w_sz, &off_kvq, &off_kvd);
    }
    for (int i = 0; i < nl; i++) {
        df_wt_plan(5120, d_dim, is_mx, &w_sz, &off_lq[i][0], &off_ld[i][0]);
        df_wt_plan(d_dim, 3072, is_mx, &w_sz, &off_lq[i][1], &off_ld[i][1]);
        df_wt_plan(2 * inter, d_dim, is_mx, &w_sz, &off_lq[i][2], &off_ld[i][2]);
        df_wt_plan(d_dim, inter, is_mx, &w_sz, &off_lq[i][3], &off_ld[i][3]);
    }
    if (P.has_refiner) {
        df_wt_plan(768, 2 * d_dim, is_mx, &w_sz, &off_rcq, &off_rcd);
        off_fwq = w_sz; w_sz += ALIGN256((size_t)nv * 8 * 16);
        off_fwd = w_sz; w_sz += ALIGN256((size_t)nv * 8 * 2);
    }

    int64_t max_act_cols = (5 * d_dim > 2 * inter) ? (5 * d_dim) : (2 * inter);
    if (max_act_cols < 5120) max_act_cols = 5120;
    int64_t max_np = (pb > 16) ? pb : 16;
    size_t sc_sz = 0;
    size_t off_taps  = sc_sz; sc_sz += ALIGN256(5 * (size_t)pb * (size_t)d_dim * 4);
    size_t off_ltap  = sc_sz; sc_sz += ALIGN256(5 * (size_t)d_dim * 4);
    size_t off_tcatf = sc_sz; sc_sz += ALIGN256((size_t)pb * 5 * (size_t)d_dim * 4);
    size_t off_tcatb = sc_sz; sc_sz += ALIGN256((size_t)pb * 5 * (size_t)d_dim * 2);
    size_t off_actmx = sc_sz; sc_sz += ALIGN256((size_t)max_np * (size_t)(max_act_cols / 4) * 4);
    size_t off_actsc = sc_sz; sc_sz += ALIGN256((size_t)max_np * (size_t)(max_act_cols / 128) * 4);
    size_t off_hraw  = sc_sz; sc_sz += ALIGN256((size_t)pb * (size_t)d_dim * 4);
    size_t off_ctxb  = sc_sz; sc_sz += ALIGN256((size_t)pb * (size_t)d_dim * 2);
    size_t off_kvraw = sc_sz; sc_sz += ALIGN256((size_t)pb * (size_t)nl * 2048 * 4);
    size_t off_cemb  = sc_sz; sc_sz += ALIGN256(16 * (size_t)d_dim * 4);
    size_t off_frnn  = sc_sz; sc_sz += ALIGN256((size_t)d_dim * 2);
    size_t off_res   = sc_sz; sc_sz += ALIGN256(16 * (size_t)d_dim * 4);
    size_t off_xb    = sc_sz; sc_sz += ALIGN256(16 * (size_t)d_dim * 2);
    size_t off_qkv   = sc_sz; sc_sz += ALIGN256(16 * 5120 * 4);
    size_t off_attb  = sc_sz; sc_sz += ALIGN256(16 * 3072 * 2);
    size_t off_tmp   = sc_sz; sc_sz += ALIGN256(16 * (size_t)d_dim * 4);
    size_t off_gu    = sc_sz; sc_sz += ALIGN256(16 * 2 * (size_t)inter * 4);
    size_t off_mlpb  = sc_sz; sc_sz += ALIGN256(16 * (size_t)inter * 2);
    size_t off_mkin  = sc_sz; sc_sz += ALIGN256(15 * 2 * (size_t)d_dim * 2);
    size_t off_rctx  = sc_sz; sc_sz += ALIGN256(15 * 768 * 4);
    size_t off_qrot  = sc_sz; sc_sz += ALIGN256(16 * 3072 * 4);
    size_t off_krot  = sc_sz; sc_sz += ALIGN256(16 * 1024 * 4);
    size_t off_vblk  = sc_sz; sc_sz += ALIGN256(16 * 1024 * 4);
    size_t off_asko  = sc_sz; sc_sz += ALIGN256(16 * 24 * 8 * 128 * 4);
    size_t off_askm  = sc_sz; sc_sz += ALIGN256(16 * 24 * 8 * 2 * 4);
    size_t off_s1m   = sc_sz; sc_sz += ALIGN256(16 * 64 * 16 * 4);
    size_t off_s1i   = sc_sz; sc_sz += ALIGN256(16 * 64 * 16 * 4);
    size_t off_s1s   = sc_sz; sc_sz += ALIGN256(16 * 64 * 2 * 4);
    size_t off_rst1  = sc_sz; sc_sz += ALIGN256(256 * 4);
    size_t off_rst2  = sc_sz; sc_sz += ALIGN256(256 * 4);
    size_t off_rlat  = sc_sz; sc_sz += ALIGN256(256 * 4);
    size_t off_dtok  = sc_sz; sc_sz += ALIGN256(16 * 4);
    size_t off_dprb  = sc_sz; sc_sz += ALIGN256(16 * 4);
    size_t off_ttok  = sc_sz; sc_sz += ALIGN256(48 * 4);
    size_t off_tprb  = sc_sz; sc_sz += ALIGN256(48 * 4);
    size_t off_meta  = sc_sz; sc_sz += ALIGN256(256);
#undef ALIGN256

    size_t tot_kv_slots = (size_t)(nl - 1) * (size_t)d->df_swa_cap + (size_t)d->df_full_cap;
    size_t kv_each_b = tot_kv_slots * 1024 * 2;
    size_t ref_extra_b = P.has_refiner ? ((size_t)nv * 256 * 4) : 0;
    size_t total_need = small_sz + w_sz + sc_sz + 2 * kv_each_b + ref_extra_b;
    size_t free_now = 0, total_now = 0;
    if (pc_memory(&free_now, &total_now) != PC_OK) { fclose(f); return 1; }
    size_t stage_reclaim = (!s->streaming && s->stage) ? s->stage_bytes : 0;
    if (free_now + stage_reclaim < total_need + ((size_t)16 << 20)) {
        fclose(f); return 1;
    }

    d->is_dflash = 1;
    if (s->stage_bytes < ((size_t)24 << 20)) {
        free_buf(&s->stage);
        s->stage_bytes = 0;
        if (alloc_zero(s, &s->stage, (size_t)24 << 20) != 0) {
            s->error[0] = '\0'; ink_dspark_close(s); fclose(f); return 1;
        }
        s->stage_bytes = (size_t)24 << 20;
    }
    if (alloc_zero(s, &d->small_buf, small_sz) ||
        alloc_zero(s, &d->weights_buf, w_sz) ||
        alloc_zero(s, &d->scratch_buf, sc_sz) ||
        (P.has_refiner && (alloc_zero(s, &d->prev_cb_bf16, (size_t)nv * 256 * 2) ||
                           alloc_zero(s, &d->fold_w_bf16, (size_t)nv * 256 * 2)))) {
        s->error[0] = '\0'; ink_dspark_close(s); fclose(f); return 1;
    }

    d->mask_embed   = d->small_buf + off_mask;
    d->hidden_norm  = d->small_buf + off_hnorm;
    d->norm_w       = d->small_buf + off_norm;
    d->kn_ctx_all   = d->small_buf + off_knctx;
    d->inv_freq     = d->small_buf + off_ifrq;
    d->mh_dflare_norm = d->small_buf + off_mhdn;
    d->mh_rnn_bias  = d->small_buf + off_mhrb;
    d->rnn_w_step   = d->small_buf + off_rwst;
    d->fold_b       = d->small_buf + off_foldb;
    d->fc_q = d->weights_buf + off_fcq; d->fc_d = d->weights_buf + off_fcd;
    d->kvctx_q = d->weights_buf + off_kvq; d->kvctx_d = d->weights_buf + off_kvd;
    d->rnn_ctx_q = d->weights_buf + off_rcq; d->rnn_ctx_d = d->weights_buf + off_rcd;
    d->fold_q = d->weights_buf + off_fwq; d->fold_d = d->weights_buf + off_fwd;
    for (int i = 0; i < nl; i++) {
        d->layers[i].dflare_norm  = d->small_buf + off_dln[i];
        d->layers[i].input_ln     = d->small_buf + off_iln[i];
        d->layers[i].post_attn_ln = d->small_buf + off_pln[i];
        d->layers[i].q_norm       = d->small_buf + off_qn[i];
        d->layers[i].k_norm       = d->small_buf + off_kn[i];
        d->layers[i].kctx_q = d->weights_buf + off_kcq[i]; d->layers[i].kctx_d = d->weights_buf + off_kcd[i];
        d->layers[i].qkv_q = d->weights_buf + off_lq[i][0]; d->layers[i].qkv_d = d->weights_buf + off_ld[i][0];
        d->layers[i].o_q   = d->weights_buf + off_lq[i][1]; d->layers[i].o_d   = d->weights_buf + off_ld[i][1];
        d->layers[i].gu_q  = d->weights_buf + off_lq[i][2]; d->layers[i].gu_d  = d->weights_buf + off_ld[i][2];
        d->layers[i].dn_q  = d->weights_buf + off_lq[i][3]; d->layers[i].dn_d  = d->weights_buf + off_ld[i][3];
    }
    d->taps = d->scratch_buf + off_taps; d->last_taps = d->scratch_buf + off_ltap;
    d->taps_cat_f32 = d->scratch_buf + off_tcatf; d->taps_cat_bf16 = d->scratch_buf + off_tcatb;
    d->act_mx = d->scratch_buf + off_actmx; d->act_sc = d->scratch_buf + off_actsc;
    d->ctx_k_f32 = d->scratch_buf + off_hraw; d->ctx_bf16 = d->scratch_buf + off_ctxb;
    d->ctx_v_f32 = d->scratch_buf + off_kvraw; d->clamp_embs = d->scratch_buf + off_cemb;
    d->f_rnn_bf16 = d->scratch_buf + off_frnn; d->res = d->scratch_buf + off_res;
    d->x_bf16 = d->scratch_buf + off_xb; d->qkv_f32 = d->scratch_buf + off_qkv;
    d->attn_bf16 = d->scratch_buf + off_attb; d->tmp_f32 = d->scratch_buf + off_tmp;
    d->gu_f32 = d->scratch_buf + off_gu; d->mlp_bf16 = d->scratch_buf + off_mlpb;
    d->markov_in_bf16 = d->scratch_buf + off_mkin; d->rnn_ctx = d->scratch_buf + off_rctx;
    d->base_logits = s->spec_logits;
    d->q_rot = d->scratch_buf + off_qrot; d->k_rot = d->scratch_buf + off_krot; d->v_blk = d->scratch_buf + off_vblk;
    d->attn_sk_o = d->scratch_buf + off_asko; d->attn_sk_ms = d->scratch_buf + off_askm;
    d->s1_m = d->scratch_buf + off_s1m; d->s1_i = d->scratch_buf + off_s1i; d->s1_s = d->scratch_buf + off_s1s;
    d->rnn_state = d->scratch_buf + off_rst1; d->rnn_state2 = d->scratch_buf + off_rst2; d->rnn_latent = d->scratch_buf + off_rlat;
    d->draft_toks = d->scratch_buf + off_dtok; d->draft_probs = d->scratch_buf + off_dprb;
    d->tree_toks = d->scratch_buf + off_ttok; d->tree_probs = d->scratch_buf + off_tprb;
    d->dev_meta = d->scratch_buf + off_meta; d->dev_pos = d->dev_meta;

    size_t hbuf_bytes = (size_t)24 << 20;
    uint8_t *hbuf = (uint8_t *)malloc(hbuf_bytes);
    if (!hbuf) { ink_dspark_close(s); fclose(f); return 1; }

    {
        float ifreq[64];
        for (int i = 0; i < 64; i++) ifreq[i] = powf(P.rope_theta, -(float)(2 * i) / 128.0f);
        if (pc_upload(d->inv_freq, ifreq, sizeof ifreq, s->stream) != PC_OK) goto fail_df;
    }

#define DF_UP(SP, DST) do { \
    if (ink_df_seek(f, (SP).off) != 0 || fread(hbuf, 1, (size_t)(SP).bytes, f) != (size_t)(SP).bytes || \
        pc_upload((DST), hbuf, (size_t)(SP).bytes, s->stream) != PC_OK) goto fail_df; \
} while (0)
    DF_UP(P.slot_mask_embed, d->mask_embed);
    DF_UP(P.hidden_norm, d->hidden_norm);
    DF_UP(P.norm_weight, d->norm_w);
    for (int i = 0; i < nl; i++) {
        DF_UP(P.layers[i].input_ln, d->layers[i].input_ln);
        DF_UP(P.layers[i].post_attn_ln, d->layers[i].post_attn_ln);
        DF_UP(P.layers[i].q_norm, d->layers[i].q_norm);
        DF_UP(P.layers[i].k_norm, d->layers[i].k_norm);
        DF_UP(P.layers[i].k_norm_ctx, d->kn_ctx_all + (size_t)i * 128 * 2);
    }

    if (P.has_tap_mix) {
        uint16_t tm_raw[24] = {0};
        if (ink_df_seek(f, P.tap_mix.off) != 0 ||
            fread(tm_raw, 2, (size_t)(nl + 1) * 4, f) != (size_t)(nl + 1) * 4) goto fail_df;
        for (int r = 0; r <= nl; r++) {
            for (int c = 0; c < 4; c++) d->fuse_alpha[r][c] = bf16_to_f32_cuda_host(tm_raw[r * 4 + c]);
        }
        for (int i = 0; i < nl; i++) DF_UP(P.layers[i].dflare_norm, d->layers[i].dflare_norm);
    }

    if (dflash_upload_weight(s, f, P.fc_weight, hbuf, hbuf_bytes, d->fc_q, d->fc_d, d_dim, 0, d_dim, 5 * d_dim) != 0) goto fail_df;
    for (int i = 0; i < nl; i++) {
        InkDFlashLayerSpans *LS = &P.layers[i];
        CudaDsparkLayer *LD = &d->layers[i];
        int kv_err = P.has_tap_mix
            ? (dflash_upload_weight(s, f, LS->k_proj_ctx, hbuf, hbuf_bytes, LD->kctx_q, LD->kctx_d, 2048, 0, 1024, d_dim) ||
               dflash_upload_weight(s, f, LS->v_proj_ctx, hbuf, hbuf_bytes, LD->kctx_q, LD->kctx_d, 2048, 1024, 1024, d_dim))
            : (dflash_upload_weight(s, f, LS->k_proj_ctx, hbuf, hbuf_bytes, d->kvctx_q, d->kvctx_d, nl * 2048, i * 2048, 1024, d_dim) ||
               dflash_upload_weight(s, f, LS->v_proj_ctx, hbuf, hbuf_bytes, d->kvctx_q, d->kvctx_d, nl * 2048, i * 2048 + 1024, 1024, d_dim));
        if (kv_err ||
            dflash_upload_weight(s, f, LS->q_proj, hbuf, hbuf_bytes, LD->qkv_q, LD->qkv_d, 5120, 0, 3072, d_dim) ||
            dflash_upload_weight(s, f, LS->k_proj, hbuf, hbuf_bytes, LD->qkv_q, LD->qkv_d, 5120, 3072, 1024, d_dim) ||
            dflash_upload_weight(s, f, LS->v_proj, hbuf, hbuf_bytes, LD->qkv_q, LD->qkv_d, 5120, 4096, 1024, d_dim) ||
            dflash_upload_weight(s, f, LS->o_proj, hbuf, hbuf_bytes, LD->o_q, LD->o_d, d_dim, 0, d_dim, 3072) ||
            dflash_upload_weight(s, f, LS->gate_proj, hbuf, hbuf_bytes, LD->gu_q, LD->gu_d, 2 * inter, 0, inter, d_dim) ||
            dflash_upload_weight(s, f, LS->up_proj, hbuf, hbuf_bytes, LD->gu_q, LD->gu_d, 2 * inter, inter, inter, d_dim) ||
            dflash_upload_weight(s, f, LS->down_proj, hbuf, hbuf_bytes, LD->dn_q, LD->dn_d, d_dim, 0, d_dim, inter))
            goto fail_df;
    }

    if (P.has_refiner) {
        DF_UP(P.ref_ctx_norm, d->mh_dflare_norm);
        DF_UP(P.ref_rnn_b, d->mh_rnn_bias);
        int64_t rcols = 512 + 2 * d_dim;
        if (ink_df_seek(f, P.ref_rnn_w.off) != 0 || fread(hbuf, 1, (size_t)P.ref_rnn_w.bytes, f) != (size_t)P.ref_rnn_w.bytes) goto fail_df;
        uint32_t *rw_step = (uint32_t *)malloc(768 * 512 * 2);
        uint16_t *rw_ctx  = (uint16_t *)malloc((size_t)768 * (size_t)(2 * d_dim) * 2);
        if (!rw_step || !rw_ctx) { free(rw_step); free(rw_ctx); goto fail_df; }
        const uint16_t *rw = (const uint16_t *)hbuf;
        for (int r = 0; r < 768; r++) {
            int g_idx = r >> 8, lane_idx = r & 255;
            const uint16_t *src_r = rw + (size_t)r * (size_t)rcols;
            for (int m = 0; m < 256; m++) {
                rw_step[((size_t)g_idx * 256 + (size_t)m) * 256 + (size_t)lane_idx] =
                    (uint32_t)src_r[2 * m] | ((uint32_t)src_r[2 * m + 1] << 16);
            }
            memcpy(rw_ctx + (size_t)r * (size_t)(2 * d_dim), src_r + 512, (size_t)(2 * d_dim) * 2);
        }
        int ok_rw = (pc_upload(d->rnn_w_step, rw_step, 768 * 512 * 2, s->stream) == PC_OK &&
                     pc_upload(s->stage, rw_ctx, (size_t)768 * (size_t)(2 * d_dim) * 2, s->stream) == PC_OK);
        free(rw_step); free(rw_ctx);
        if (!ok_rw) goto fail_df;
        if (is_mx) {
            int64_t nk = (2 * d_dim) >> 7;
            PcArg ma[6] = { a_int(768), a_int(0), a_int(2 * d_dim), a_u16v(s->stage, 0, 768 * 2 * d_dim),
                            a_u32v(d->rnn_ctx_q, 0, 48 * nk * 512), a_u32v(d->rnn_ctx_d, 0, 48 * nk * 16) };
            if (pc_launch_groups(s->k_tc120_bf16_to_mxfp8_swz16, 48 * nk, 128, ma, 6, s->stream) != PC_OK) goto fail_df;
        } else {
            int64_t rblk = (2 * d_dim) / 32;
            PcArg ra[7] = { a_int(768), a_int(0), a_int(768), a_int(rblk), a_u16v(s->stage, 0, 768 * 2 * d_dim),
                            a_view(d->rnn_ctx_q, 0, 768 * rblk * 4), a_view(d->rnn_ctx_d, 0, 768 * rblk) };
            if (call_k(s, K_BF16_TO_IQ4_RELAYOUT, 768 * rblk, 7, ra) != 0) goto fail_df;
        }
        if (pc_sync_stream(s->stream) != PC_OK) goto fail_df;
    }
#undef DF_UP

    if (P.has_refiner) {
        if (P.ref_tok_cb.bytes > 0 && P.tok_cb_rows > 0) {
            int64_t copy_r = P.tok_cb_rows < nv ? P.tok_cb_rows : nv;
            if (ink_df_seek(f, P.ref_tok_cb.off) != 0) goto fail_df;
            uint16_t f8_lut[256];
            for (int b = 0; b < 256; b++) {
                int sg = (b >> 7) & 1, ex = (b >> 3) & 15, mn = b & 7;
                float fv = (ex == 0 && mn == 0) || (ex == 15 && mn == 7) ? 0.0f
                         : (ex == 0 ? ldexpf((float)mn, -9) : ldexpf(1.0f + (float)mn * 0.125f, ex - 7));
                if (sg) fv = -fv;
                uint32_t ub; memcpy(&ub, &fv, 4);
                f8_lut[b] = (uint16_t)((ub + 0x7FFFu + ((ub >> 16) & 1u)) >> 16);
            }
            for (int64_t r0 = 0; r0 < copy_r; r0 += 8192) {
                int64_t nr = (copy_r - r0 < 8192) ? (copy_r - r0) : 8192;
                if (P.ref_tok_cb.dtype == 1) {
                    size_t rb = (size_t)nr * 256;
                    if (fread(hbuf, 1, rb, f) != rb) goto fail_df;
                    uint16_t *dst16 = (uint16_t *)(hbuf + (8192 * 256));
                    for (size_t k = 0; k < rb; k++) dst16[k] = f8_lut[hbuf[k]];
                    if (pc_upload(d->prev_cb_bf16 + (size_t)r0 * 256 * 2, dst16, rb * 2, s->stream) != PC_OK) goto fail_df;
                } else {
                    size_t rb = (size_t)nr * 256 * 2;
                    if (fread(hbuf, 1, rb, f) != rb ||
                        pc_upload(d->prev_cb_bf16 + (size_t)r0 * 256 * 2, hbuf, rb, s->stream) != PC_OK) goto fail_df;
                }
            }
        }
        uint16_t *hb_raw = (uint16_t *)hbuf;
        float *hb_f32 = (float *)(hbuf + (size_t)d_dim * 2);
        if (ink_df_seek(f, P.ref_hid_b.off) != 0 || fread(hb_raw, 2, (size_t)d_dim, f) != (size_t)d_dim) goto fail_df;
        for (int i = 0; i < d_dim; i++) hb_f32[i] = bf16_to_f32_cuda_host(hb_raw[i]);
        if (pc_upload(d->tmp_f32, hb_f32, (size_t)d_dim * 4, s->stream) != PC_OK) goto fail_df;
        if (dispatch_mv(s, &s->gguf.output, 1, nv, d_dim, 0, d->tmp_f32, 0, d->fold_b, 0) != 0) goto fail_df;

        if (ink_df_seek(f, P.ref_hid_w.off) != 0 || fread(hbuf, 1, (size_t)P.ref_hid_w.bytes, f) != (size_t)P.ref_hid_w.bytes) goto fail_df;
        if (s->gguf.output.type == INK_GGML_Q8_0 && s->k_tc_f32t_to_bf16_row) {
            uint16_t *hw_t = (uint16_t *)malloc((size_t)256 * (size_t)d_dim * 2);
            if (!hw_t) goto fail_df;
            const uint16_t *hw = (const uint16_t *)hbuf;
            for (int r = 0; r < d_dim; r++) for (int c = 0; c < 256; c++) hw_t[(size_t)c * (size_t)d_dim + r] = hw[(size_t)r * 256 + c];
            int ok_hw = (pc_upload(s->stage, hw_t, (size_t)256 * (size_t)d_dim * 2, s->stream) == PC_OK);
            free(hw_t);
            if (!ok_hw) goto fail_df;
            int64_t out_blocks = d_dim / 32;
            int64_t lrows = (int64_t)(s->gguf.output.nbytes / (uint64_t)(out_blocks * 34));
            PcBuffer out_tmp = s->stage + ((size_t)2 << 20);
            for (int64_t row0 = 0; row0 < nv; row0 += 4096) {
                int64_t vc = (nv - row0 < 4096) ? (nv - row0) : 4096;
                int64_t warps = ((vc + 15) / 16) * (256 / 16);
                PcArg ma[9] = {
                    a_int(vc), a_int(lrows), a_int(d_dim), a_int(256), a_int(0),
                    a_view(s->output_dev, row0 * 4, lrows * out_blocks * 8 - row0),
                    a_view(s->output_dev, lrows * out_blocks * 32 + row0 * 2, lrows * out_blocks - row0),
                    a_u32v(s->stage, 0, 256 * (d_dim / 2)),
                    a_f32v(out_tmp, 0, 256 * vc)
                };
                if (call_k(s, K_Q8_MMA, warps, 9, ma) != 0) goto fail_df;
                PcArg qa[6] = {
                    a_int(vc), a_int(row0), a_int(8), a_f32v(out_tmp, 0, 256 * vc),
                    a_view(d->fold_q, 0, nv * 8 * 4), a_view(d->fold_d, 0, nv * 8)
                };
                if (call_k(s, K_F32T_TO_IQ4_ROW, vc * 8, 6, qa) != 0) goto fail_df;
                PcArg ba[4] = { a_int(vc), a_int(row0), a_f32v(out_tmp, 0, 256 * vc), a_u16v(d->fold_w_bf16, 0, nv * 256) };
                if (pc_launch_groups(s->k_tc_f32t_to_bf16_row, ((vc * 256) + 255) / 256, 256, ba, 4, s->stream) != PC_OK) goto fail_df;
            }
        }
        if (pc_sync_stream(s->stream) != PC_OK) goto fail_df;
    }

    if (is_mx && s->k_tc120_mxfp8_swizzle_16 && s->gguf.output.type == INK_GGML_Q8_0 &&
        (d_dim % 128) == 0 && (s->gguf.output.nbytes % 34) == 0 && getenv("INK_DFLASH_Q8_LM") == NULL) {
        size_t r16 = (size_t)((nv + 15) >> 4), nk128 = (size_t)(d_dim >> 7);
        size_t swq_b = r16 * nk128 * 2048u, swd_b = r16 * nk128 * 64u;
        size_t free_m = 0, tot_m = 0;
        if (pc_memory(&free_m, &tot_m) == PC_OK && free_m > swq_b + swd_b + ((size_t)512 << 20) &&
            pc_alloc((swq_b + 255u) & ~(size_t)255u, &d->lm_swz_q) == PC_OK &&
            pc_alloc((swd_b + 255u) & ~(size_t)255u, &d->lm_swz_d) == PC_OK) {
            int ok_swz = 1;
            int64_t row_b = (d_dim / 32) * 34;
            const uint8_t *osrc = s->gguf.map + s->gguf.output.offset;
            PcBuffer raw_mx = s->stage + ((size_t)12 << 20);
            for (int64_t r0 = 0; r0 < nv && ok_swz; r0 += 4096) {
                int64_t nr = (nv - r0 < 4096) ? (nv - r0) : 4096;
                int64_t rp = (nr + 15) & ~(int64_t)15;
                if (repack_q8_to_mxfp8_dev(s, osrc + r0 * row_b, raw_mx, nr, d_dim, 0) != 0) { ok_swz = 0; break; }
                PcArg swa[6] = {
                    a_int(nr), a_int(d_dim),
                    a_view(raw_mx, 0, nr * (d_dim / 4)),
                    a_view(raw_mx, nr * d_dim, nr * (int64_t)nk128),
                    a_view(d->lm_swz_q + (size_t)(r0 >> 4) * nk128 * 2048u, 0, rp * (d_dim / 4)),
                    a_view(d->lm_swz_d + (size_t)(r0 >> 4) * nk128 * 64u,   0, rp * (int64_t)nk128),
                };
                if (pc_launch_groups(s->k_tc120_mxfp8_swizzle_16, (rp >> 4) * (int64_t)nk128, 128, swa, 6, s->stream) != PC_OK) ok_swz = 0;
            }
            if (!ok_swz || pc_sync_stream(s->stream) != PC_OK) {
                free_buf(&d->lm_swz_q); free_buf(&d->lm_swz_d); s->error[0] = '\0';
            } else {
                total_need += swq_b + swd_b;
            }
        } else {
            free_buf(&d->lm_swz_q); free_buf(&d->lm_swz_d);
        }
    }

    free(hbuf);
    fclose(f);
    if (!s->streaming && s->stage) { free_buf(&s->stage); s->stage_bytes = 0; }
    if (alloc_zero(s, &d->kv_k_all, kv_each_b) || alloc_zero(s, &d->kv_v_all, kv_each_b)) {
        s->error[0] = '\0'; ink_dspark_close(s); return 1;
    }
    for (int i = 0; i < nl; i++) {
        d->layers[i].is_swa = (i == 1) ? 0 : 1;
        d->layers[i].kv_cap = (i == 1) ? d->df_full_cap : d->df_swa_cap;
        size_t sl_off = (size_t)((i == 0) ? 0 : ((i == 1) ? d->df_swa_cap : (d->df_swa_cap + d->df_full_cap + (i - 2) * d->df_swa_cap))) * 1024 * 2;
        d->layers[i].kv_k = d->kv_k_all + sl_off;
        d->layers[i].kv_v = d->kv_v_all + sl_off;
    }
    d->pos = 0; d->pending_pos0 = 0; d->pending_nb = 0; d->pending_got = 0;
    d->skip_countdown = 0; d->skip_mult = 1; d->req_rounds = 0; d->req_disabled = 0;
    d->ema_acc = 4.0f; d->util_ema = 1.15f; d->ready = 1;
    if (d->df_has_ref && s->l2_persist_limit_bytes >= (72ULL << 20) && s->l2_pinned_bytes > (42ULL << 20)) {
        s->l2_pinned_bytes = (42ULL << 20);
        ink_cuda_set_stream_l2_window(s, s->weights, (size_t)s->l2_pinned_bytes, INK_CU_ACCESS_PROPERTY_NORMAL);
    }
    fprintf(stderr, "psionic-cuda: DFlash-B%d ready (%d layers, I=%d, %s, %lld MB VRAM)\n",
            d->df_block_size, d->df_nlayers, d->df_inter, is_mx ? "MXFP8-swz16" : "IQ4_NL", (long long)to_mb(total_need));
    return 0;

fail_df:
    free(hbuf);
    fclose(f);
    s->error[0] = '\0';
    ink_dspark_close(s);
    return 1;
}

static void ink_dspark_open(InkSession *s, const char *gguf_path) {
    CudaDspark *d = &s->dspark;
    d->ready = 0;
    d->is_dflash = 0;
    {
        char df_path[1024] = "";
        if (ink_dflash_resolve_path(gguf_path, g_ink_default_dflash_path, df_path, sizeof df_path)) {
            if (ink_dflash_open_into(s, df_path) == 0) return;
        }
        if (g_ink_default_dflash_path[0] == '0' && g_ink_default_dflash_path[1] == '\0') {
            /* --no-dflash only disables DFlash; DSpark may still open unless INK_DSPARK=0 */
        }
    }
    const char *ds_env = getenv("INK_DSPARK");
    if (ds_env && ds_env[0] == '0') return;
    const InkHParams *hp = &s->gguf.hp;
    if (!s->can_verify_nb || s->gguf.output.type != INK_GGML_Q8_0) return;
    if (hp->n_embd != 2304 || hp->loop_count != 3 || hp->loop_start != 6 ||
        hp->loop_end != 18 || hp->n_phys != 24 || hp->n_vocab > 201024) return;

    char path_buf[1024];
    const char *mtp_path = getenv("INK_MTP_PATH");
    if (!mtp_path || !*mtp_path) {
        const char *sl1 = gguf_path ? strrchr(gguf_path, '/') : NULL;
        const char *sl2 = gguf_path ? strrchr(gguf_path, '\\') : NULL;
        const char *slash = (sl1 && sl2) ? (sl1 > sl2 ? sl1 : sl2) : (sl1 ? sl1 : sl2);
        if (slash) {
            size_t dir_len = (size_t)(slash - gguf_path);
            if (dir_len + 17 >= sizeof path_buf) return;
            memcpy(path_buf, gguf_path, dir_len);
            memcpy(path_buf + dir_len, "/mtp.safetensors", 17);
        } else {
            snprintf(path_buf, sizeof path_buf, "mtp.safetensors");
        }
        mtp_path = path_buf;
    }

    FILE *f = fopen(mtp_path, "rb");
    if (!f) return;
    if (mtp_seek(f, 0) != 0) { fclose(f); return; }
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    int64_t fsize64 = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    int64_t fsize64 = (int64_t)ftello(f);
#endif
    if (fsize64 < 64) { fclose(f); return; }
    size_t fsize = (size_t)fsize64;
    mtp_seek(f, 0);
    uint64_t hdr_len = 0;
    if (fread(&hdr_len, 1, 8, f) != 8 || hdr_len == 0 || hdr_len > (1ULL << 20) || 8 + hdr_len >= fsize) {
        fclose(f); return;
    }
    int64_t data_start = (int64_t)(8 + hdr_len);
    char *hdr = (char *)malloc((size_t)hdr_len + 1);
    if (!hdr) { fclose(f); return; }
    if (fread(hdr, 1, (size_t)hdr_len, f) != (size_t)hdr_len) { free(hdr); fclose(f); return; }
    hdr[hdr_len] = '\0';

    MtpSpan sp_fuse, sp_mask, sp_norm, sp_mh_dn, sp_mh_hw, sp_mh_hb, sp_mh_mw1, sp_mh_rw, sp_mh_rb;
    MtpSpan sp_l[3][15];
    int err = 0;
    err |= mtp_find_span_cuda(hdr, data_start, fsize, "fuse_weight", 4 * 4 * 2, &sp_fuse);
    err |= mtp_find_span_cuda(hdr, data_start, fsize, "mask_embed", 2304 * 2, &sp_mask);
    err |= mtp_find_span_cuda(hdr, data_start, fsize, "norm.weight", 2304 * 2, &sp_norm);
    err |= mtp_find_span_cuda(hdr, data_start, fsize, "markov_head.dflare_norm.weight", 2304 * 2, &sp_mh_dn);
    err |= mtp_find_span_cuda(hdr, data_start, fsize, "markov_head.hidden_out.weight", 2304LL * 256 * 2, &sp_mh_hw);
    err |= mtp_find_span_cuda(hdr, data_start, fsize, "markov_head.hidden_out.bias", 2304 * 2, &sp_mh_hb);
    err |= mtp_find_span_cuda(hdr, data_start, fsize, "markov_head.markov_w1.weight", 201024LL * 256 * 2, &sp_mh_mw1);
    err |= mtp_find_span_cuda(hdr, data_start, fsize, "markov_head.rnn_proj.weight", 768LL * 5120 * 2, &sp_mh_rw);
    err |= mtp_find_span_cuda(hdr, data_start, fsize, "markov_head.rnn_proj.bias", 768 * 2, &sp_mh_rb);
    static const char *const lsuf[15] = {
        "dflare_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight",
        "self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.k_norm_ctx.weight",
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.k_proj_ctx.weight", "self_attn.v_proj_ctx.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"
    };
    static const int64_t lbytes[15] = {
        2304*2, 2304*2, 2304*2, 128*2, 128*2, 128*2,
        3072LL*2304*2, 1024LL*2304*2, 1024LL*2304*2,
        1024LL*2304*2, 1024LL*2304*2, 2304LL*3072*2,
        9216LL*2304*2, 9216LL*2304*2, 2304LL*9216*2
    };
    for (int i = 0; i < 3; i++) {
        char nbuf[96];
        for (int k = 0; k < 15; k++) {
            snprintf(nbuf, sizeof nbuf, "layers.%d.%s", i, lsuf[k]);
            err |= mtp_find_span_cuda(hdr, data_start, fsize, nbuf, lbytes[k], &sp_l[i][k]);
        }
    }
    free(hdr);
    if (err != 0) { fclose(f); return; }

    int64_t nv = hp->n_vocab_unpadded > 0 ? hp->n_vocab_unpadded : hp->n_vocab;
    int64_t pb = s->batch;
    d->kv_fp8 = s->kv_fp8;
    size_t kv_need_bf16 = 0, kv_need_fp8 = 0;
    for (int i = 0; i < 3; i++) {
        d->layers[i].is_swa = (i == 0 || i == 2) ? 1 : 0;
        int ring = 1024 + (int)pb;
        int cap = d->layers[i].is_swa ? (ring < s->max_ctx ? ring : s->max_ctx) : s->max_ctx;
        d->layers[i].kv_cap = cap;
        kv_need_bf16 += (size_t)cap * 1024 * 4;
        kv_need_fp8  += (size_t)cap * 1024 * 2;
    }

    /* Plan contiguous arenas: small_buf (~1 MB), weights_buf (~215 MB IQ4_NL), scratch_buf (~13 MB). */
#define ALIGN256(x) (((x) + 255u) & ~(size_t)255u)
    size_t small_sz = 0;
    size_t off_mask = small_sz; small_sz += ALIGN256(2304 * 2);
    size_t off_norm = small_sz; small_sz += ALIGN256(2304 * 2);
    size_t off_mhdn = small_sz; small_sz += ALIGN256(2304 * 2);
    size_t off_mhrb = small_sz; small_sz += ALIGN256(768 * 2);
    size_t off_rwst = small_sz; small_sz += ALIGN256(768 * 512 * 2);
    size_t off_ifrq = small_sz; small_sz += ALIGN256(64 * 4);
    size_t off_foldb = small_sz; small_sz += ALIGN256((size_t)nv * 4);
    size_t off_l1d[3][6];
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 6; k++) {
            off_l1d[i][k] = small_sz;
            small_sz += ALIGN256((size_t)lbytes[k]);
        }
    }

    size_t w_sz = 0;
    size_t off_lq[3][6], off_ld[3][6]; /* 0=qkv, 1=o, 2=gu, 3=dn, 4=kctx, 5=vctx */
    static const int64_t lshape[6][2] = {{5120,2304},{2304,3072},{18432,2304},{2304,9216},{1024,2304},{1024,2304}};
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 6; k++) {
            size_t nblk = (size_t)lshape[k][0] * (size_t)(lshape[k][1] / 32);
            off_lq[i][k] = w_sz; w_sz += ALIGN256(nblk * 16);
            off_ld[i][k] = w_sz; w_sz += ALIGN256(nblk * 2);
        }
    }
    size_t off_rc_q = w_sz; w_sz += ALIGN256((size_t)768 * (4608 / 32) * 16);
    size_t off_rc_d = w_sz; w_sz += ALIGN256((size_t)768 * (4608 / 32) * 2);
    size_t off_mw_q = w_sz; w_sz += ALIGN256((size_t)201024 * 8 * 16);
    size_t off_mw_d = w_sz; w_sz += ALIGN256((size_t)201024 * 8 * 2);
    size_t off_fw_q = w_sz; w_sz += ALIGN256((size_t)nv * 8 * 16);
    size_t off_fw_d = w_sz; w_sz += ALIGN256((size_t)nv * 8 * 2);

    size_t sc_sz = 0;
    size_t off_taps = sc_sz; sc_sz += ALIGN256((size_t)4 * (size_t)pb * 2304 * 4);
    size_t off_ltap = sc_sz; sc_sz += ALIGN256((size_t)4 * 2304 * 4);
    size_t off_ctxb = sc_sz; sc_sz += ALIGN256((size_t)pb * 2304 * 2);
    size_t off_ctxk = sc_sz; sc_sz += ALIGN256((size_t)pb * 1024 * 4);
    size_t off_ctxv = sc_sz; sc_sz += ALIGN256((size_t)pb * 1024 * 4);
    size_t off_anc  = sc_sz; sc_sz += ALIGN256(2304 * 4);
    size_t off_frnn = sc_sz; sc_sz += ALIGN256(2304 * 2);
    size_t off_res  = sc_sz; sc_sz += ALIGN256(8 * 2304 * 4);
    size_t off_xb   = sc_sz; sc_sz += ALIGN256(8 * 2304 * 2);
    size_t off_qkv  = sc_sz; sc_sz += ALIGN256(8 * 5120 * 4);
    size_t off_attb = sc_sz; sc_sz += ALIGN256(8 * 3072 * 2);
    size_t off_tmp  = sc_sz; sc_sz += ALIGN256(8 * 2304 * 4);
    size_t off_gu   = sc_sz; sc_sz += ALIGN256(8 * 18432 * 4);
    size_t off_mlpb = sc_sz; sc_sz += ALIGN256(8 * 9216 * 2);
    size_t off_mkin = sc_sz; sc_sz += ALIGN256(7 * 4608 * 2);
    size_t off_rctx = sc_sz; sc_sz += ALIGN256(7 * 768 * 4);
    size_t off_rst1 = sc_sz; sc_sz += ALIGN256(256 * 4);
    size_t off_rst2 = sc_sz; sc_sz += ALIGN256(256 * 4);
    size_t off_rlat = sc_sz; sc_sz += ALIGN256(256 * 4);
    size_t off_qrot = sc_sz; sc_sz += ALIGN256(8 * 3072 * 4);
    size_t off_krot = sc_sz; sc_sz += ALIGN256(8 * 1024 * 4);
    size_t off_vblk = sc_sz; sc_sz += ALIGN256(8 * 1024 * 4);
    size_t off_asko = sc_sz; sc_sz += ALIGN256(24 * 8 * 8 * 128 * 4);
    size_t off_askm = sc_sz; sc_sz += ALIGN256(24 * 8 * 8 * 2 * 4);
    size_t off_s1m  = sc_sz; sc_sz += ALIGN256(256 * 3 * 4);
    size_t off_s1i  = sc_sz; sc_sz += ALIGN256(256 * 3 * 4);
    size_t off_s1s  = sc_sz; sc_sz += ALIGN256(256 * 4);
    size_t off_dtok = sc_sz; sc_sz += ALIGN256(8 * 4);
    size_t off_dprb = sc_sz; sc_sz += ALIGN256(8 * 4);
    size_t off_ttok = sc_sz; sc_sz += ALIGN256(24 * 4);
    size_t off_tprb = sc_sz; sc_sz += ALIGN256(24 * 4);
    size_t off_dpos = sc_sz; sc_sz += ALIGN256(256);
#undef ALIGN256

    size_t kv_need = d->kv_fp8 ? kv_need_fp8 : kv_need_bf16;
    size_t stage_reclaim = (!s->streaming && s->stage) ? s->stage_bytes : 0;
    size_t total_need = small_sz + w_sz + sc_sz + kv_need;
    size_t free_now = 0, total_now = 0;
    if (pc_memory(&free_now, &total_now) != PC_OK) { fclose(f); return; }
    if (!d->kv_fp8 && free_now + stage_reclaim < total_need + ((size_t)48 << 20) &&
        free_now + stage_reclaim >= small_sz + w_sz + sc_sz + kv_need_fp8 + ((size_t)8 << 20)) {
        d->kv_fp8 = 1;
        kv_need = kv_need_fp8;
        total_need = small_sz + w_sz + sc_sz + kv_need;
    }
    if (free_now + stage_reclaim < total_need + ((size_t)8 << 20)) {
        fprintf(stderr, "psionic-cuda: DSpark skipped (need %lld MB, %lld MB VRAM free)\n",
                (long long)to_mb(total_need), (long long)to_mb(free_now));
        fclose(f);
        return;
    }

    if (alloc_zero(s, &d->small_buf, small_sz) ||
        alloc_zero(s, &d->weights_buf, w_sz) ||
        alloc_zero(s, &d->scratch_buf, sc_sz)) {
        s->error[0] = '\0';
        ink_dspark_close(s); fclose(f); return;
    }

    d->mask_embed = d->small_buf + off_mask;
    d->norm_w = d->small_buf + off_norm;
    d->mh_dflare_norm = d->small_buf + off_mhdn;
    d->mh_rnn_bias = d->small_buf + off_mhrb;
    d->rnn_w_step = d->small_buf + off_rwst;
    d->inv_freq = d->small_buf + off_ifrq;
    d->fold_b = d->small_buf + off_foldb;
    for (int i = 0; i < 3; i++) {
        d->layers[i].dflare_norm  = d->small_buf + off_l1d[i][0];
        d->layers[i].input_ln     = d->small_buf + off_l1d[i][1];
        d->layers[i].post_attn_ln = d->small_buf + off_l1d[i][2];
        d->layers[i].q_norm       = d->small_buf + off_l1d[i][3];
        d->layers[i].k_norm       = d->small_buf + off_l1d[i][4];
        d->layers[i].k_norm_ctx   = d->small_buf + off_l1d[i][5];
        d->layers[i].qkv_q  = d->weights_buf + off_lq[i][0]; d->layers[i].qkv_d  = d->weights_buf + off_ld[i][0];
        d->layers[i].o_q    = d->weights_buf + off_lq[i][1]; d->layers[i].o_d    = d->weights_buf + off_ld[i][1];
        d->layers[i].gu_q   = d->weights_buf + off_lq[i][2]; d->layers[i].gu_d   = d->weights_buf + off_ld[i][2];
        d->layers[i].dn_q   = d->weights_buf + off_lq[i][3]; d->layers[i].dn_d   = d->weights_buf + off_ld[i][3];
        d->layers[i].kctx_q = d->weights_buf + off_lq[i][4]; d->layers[i].kctx_d = d->weights_buf + off_ld[i][4];
        d->layers[i].vctx_q = d->weights_buf + off_lq[i][5]; d->layers[i].vctx_d = d->weights_buf + off_ld[i][5];
    }
    d->rnn_ctx_q = d->weights_buf + off_rc_q; d->rnn_ctx_d = d->weights_buf + off_rc_d;
    d->mw1_q = d->weights_buf + off_mw_q; d->mw1_d = d->weights_buf + off_mw_d;
    d->fold_q = d->weights_buf + off_fw_q; d->fold_d = d->weights_buf + off_fw_d;

    d->taps = d->scratch_buf + off_taps;
    d->last_taps = d->scratch_buf + off_ltap;
    d->ctx_bf16 = d->scratch_buf + off_ctxb;
    d->ctx_k_f32 = d->scratch_buf + off_ctxk;
    d->ctx_v_f32 = d->scratch_buf + off_ctxv;
    d->anchor_emb = d->scratch_buf + off_anc;
    d->f_rnn_bf16 = d->scratch_buf + off_frnn;
    d->res = d->scratch_buf + off_res;
    d->x_bf16 = d->scratch_buf + off_xb;
    d->qkv_f32 = d->scratch_buf + off_qkv;
    d->attn_bf16 = d->scratch_buf + off_attb;
    d->tmp_f32 = d->scratch_buf + off_tmp;
    d->gu_f32 = d->scratch_buf + off_gu;
    d->mlp_bf16 = d->scratch_buf + off_mlpb;
    d->markov_in_bf16 = d->scratch_buf + off_mkin;
    d->rnn_ctx = d->scratch_buf + off_rctx;
    d->rnn_state = d->scratch_buf + off_rst1;
    d->rnn_state2 = d->scratch_buf + off_rst2;
    d->rnn_latent = d->scratch_buf + off_rlat;
    d->base_logits = s->spec_logits; /* Aliased safely: draft_graph & verify_graph never overlap! Saves 5.6 MB VRAM! */
    d->q_rot = d->scratch_buf + off_qrot;
    d->k_rot = d->scratch_buf + off_krot;
    d->v_blk = d->scratch_buf + off_vblk;
    d->attn_sk_o = d->scratch_buf + off_asko;
    d->attn_sk_ms = d->scratch_buf + off_askm;
    d->s1_m = d->scratch_buf + off_s1m;
    d->s1_i = d->scratch_buf + off_s1i;
    d->s1_s = d->scratch_buf + off_s1s;
    d->draft_toks = d->scratch_buf + off_dtok;
    d->draft_probs = d->scratch_buf + off_dprb;
    d->tree_toks = d->scratch_buf + off_ttok;
    d->tree_probs = d->scratch_buf + off_tprb;
    d->dev_pos = d->scratch_buf + off_dpos;

    size_t hbuf_bytes = (size_t)20 << 20;
    uint8_t *hbuf = (uint8_t *)malloc(hbuf_bytes);
    if (!hbuf) { ink_dspark_close(s); fclose(f); return; }

    /* 1. fuse_weight softmax -> fuse_alpha[4][4] + NeoX inv_freq */
    uint16_t fw_raw[16];
    if (mtp_seek(f, sp_fuse.off) != 0 || fread(fw_raw, 2, 16, f) != 16) goto fail_open;
    for (int r = 0; r < 4; r++) {
        float v[4], mx = -1e30f, sum = 0.0f;
        for (int c = 0; c < 4; c++) { v[c] = bf16_to_f32_cuda_host(fw_raw[r * 4 + c]); if (v[c] > mx) mx = v[c]; }
        for (int c = 0; c < 4; c++) { v[c] = expf(v[c] - mx); sum += v[c]; }
        for (int c = 0; c < 4; c++) d->fuse_alpha[r][c] = v[c] / sum;
    }
    {
        float ifreq[64];
        for (int i = 0; i < 64; i++) ifreq[i] = powf(1000000.0f, -(float)(2 * i) / 128.0f);
        if (pc_upload(d->inv_freq, ifreq, sizeof ifreq, s->stream) != PC_OK) goto fail_open;
    }

    /* 2. Upload 1D BF16 norms/biases */
#define UP_SMALL(SPAN, DST) do { \
    if (mtp_seek(f, (SPAN).off) != 0 || fread(hbuf, 1, (size_t)(SPAN).bytes, f) != (size_t)(SPAN).bytes) goto fail_open; \
    if (pc_upload((DST), hbuf, (size_t)(SPAN).bytes, s->stream) != PC_OK) goto fail_open; \
} while (0)
    UP_SMALL(sp_mask, d->mask_embed);
    UP_SMALL(sp_norm, d->norm_w);
    UP_SMALL(sp_mh_dn, d->mh_dflare_norm);
    UP_SMALL(sp_mh_rb, d->mh_rnn_bias);
    for (int i = 0; i < 3; i++) {
        UP_SMALL(sp_l[i][0], d->layers[i].dflare_norm);
        UP_SMALL(sp_l[i][1], d->layers[i].input_ln);
        UP_SMALL(sp_l[i][2], d->layers[i].post_attn_ln);
        UP_SMALL(sp_l[i][3], d->layers[i].q_norm);
        UP_SMALL(sp_l[i][4], d->layers[i].k_norm);
        UP_SMALL(sp_l[i][5], d->layers[i].k_norm_ctx);
    }
#undef UP_SMALL

    /* 3. Split rnn_proj.weight [768, 5120] -> BF16 rnn_w_step [768, 512] + IQ4_NL rnn_ctx [768, 4608] */
    {
        if (mtp_seek(f, sp_mh_rw.off) != 0 || fread(hbuf, 1, (size_t)sp_mh_rw.bytes, f) != (size_t)sp_mh_rw.bytes) goto fail_open;
        uint16_t *rw_step = (uint16_t *)malloc(768 * 512 * 2);
        uint16_t *rw_ctx  = (uint16_t *)malloc(768 * 4608 * 2);
        if (!rw_step || !rw_ctx) { free(rw_step); free(rw_ctx); goto fail_open; }
        const uint16_t *rw = (const uint16_t *)hbuf;
        for (int r = 0; r < 768; r++) {
            memcpy(rw_step + (size_t)r * 512, rw + (size_t)r * 5120, 512 * 2);
            memcpy(rw_ctx  + (size_t)r * 4608, rw + (size_t)r * 5120 + 512, 4608 * 2);
        }
        int ok = (pc_upload(d->rnn_w_step, rw_step, 768 * 512 * 2, s->stream) == PC_OK &&
                  pc_upload(s->stage, rw_ctx, 768 * 4608 * 2, s->stream) == PC_OK);
        free(rw_step); free(rw_ctx);
        if (!ok) goto fail_open;
        int64_t rblk = 4608 / 32;
        PcArg ra[] = { a_int(768), a_int(0), a_int(768), a_int(rblk),
                       a_u16v(s->stage, 0, 768 * 4608),
                       a_view(d->rnn_ctx_q, 0, 768 * rblk * 4), a_view(d->rnn_ctx_d, 0, 768 * rblk) };
        if (call_k(s, K_BF16_TO_IQ4_RELAYOUT, 768 * rblk, 7, ra) != 0 || pc_sync_stream(s->stream) != PC_OK) goto fail_open;
    }

    /* 4. Quantize 3 DraftLayers + ctx projections -> block-major IQ4_NL on GPU */
    for (int i = 0; i < 3; i++) {
        CudaDsparkLayer *L = &d->layers[i];
        if (dspark_upload_iq4_relayout(s, f, sp_l[i][6], hbuf, hbuf_bytes, L->qkv_q, L->qkv_d, 5120, 0, 3072, 2304) ||
            dspark_upload_iq4_relayout(s, f, sp_l[i][7], hbuf, hbuf_bytes, L->qkv_q, L->qkv_d, 5120, 3072, 1024, 2304) ||
            dspark_upload_iq4_relayout(s, f, sp_l[i][8], hbuf, hbuf_bytes, L->qkv_q, L->qkv_d, 5120, 4096, 1024, 2304) ||
            dspark_upload_iq4_relayout(s, f, sp_l[i][11], hbuf, hbuf_bytes, L->o_q, L->o_d, 2304, 0, 2304, 3072) ||
            dspark_upload_iq4_relayout(s, f, sp_l[i][12], hbuf, hbuf_bytes, L->gu_q, L->gu_d, 18432, 0, 9216, 2304) ||
            dspark_upload_iq4_relayout(s, f, sp_l[i][13], hbuf, hbuf_bytes, L->gu_q, L->gu_d, 18432, 9216, 9216, 2304) ||
            dspark_upload_iq4_relayout(s, f, sp_l[i][14], hbuf, hbuf_bytes, L->dn_q, L->dn_d, 2304, 0, 2304, 9216) ||
            dspark_upload_iq4_relayout(s, f, sp_l[i][9],  hbuf, hbuf_bytes, L->kctx_q, L->kctx_d, 1024, 0, 1024, 2304) ||
            dspark_upload_iq4_relayout(s, f, sp_l[i][10], hbuf, hbuf_bytes, L->vctx_q, L->vctx_d, 1024, 0, 1024, 2304))
            goto fail_open;
    }

    /* 5. Quantize markov_w1 [201024, 256] -> row-major IQ4_NL on GPU */
    if (dspark_upload_iq4_row(s, f, sp_mh_mw1, hbuf, hbuf_bytes, d->mw1_q, d->mw1_d, 201024, 256) != 0) goto fail_open;

    /* 6. Fold fold_b = lm_head(hidden_out.bias) and fold_w = IQ4_NL(lm_head @ hidden_out.weight) on GPU Tensor Cores! */
    {
        uint16_t hb_raw[2304];
        float hb_f32[2304];
        if (mtp_seek(f, sp_mh_hb.off) != 0 || fread(hb_raw, 2, 2304, f) != 2304) goto fail_open;
        for (int i = 0; i < 2304; i++) hb_f32[i] = bf16_to_f32_cuda_host(hb_raw[i]);
        if (pc_upload(d->anchor_emb, hb_f32, sizeof hb_f32, s->stream) != PC_OK) goto fail_open;
        int64_t out_blocks = 2304 / 32;
        int64_t lrows = (int64_t)(s->gguf.output.nbytes / (uint64_t)(out_blocks * 34));
        if (s->output_iq4) {
            PcArg fa[] = {
                a_int(nv), a_int(lrows), a_int(2304), a_int(0), a_int(0),
                a_view(s->output_dev, 0, lrows * out_blocks * 4),
                a_view(s->output_dev, lrows * out_blocks * 16, lrows * out_blocks),
                a_f32v(d->anchor_emb, 0, 2304), a_f32v(d->fold_b, 0, nv)
            };
            if (call_k(s, K_DVQ, (nv + 31) / 32, 9, fa) != 0) goto fail_open;
        } else {
            if (dispatch_mv(s, &s->gguf.output, 1, nv, 2304, 0, d->anchor_emb, 0, d->fold_b, 0) != 0) goto fail_open;
        }

        if (mtp_seek(f, sp_mh_hw.off) != 0 || fread(hbuf, 1, (size_t)sp_mh_hw.bytes, f) != (size_t)sp_mh_hw.bytes) goto fail_open;
        uint16_t *hw_t = (uint16_t *)malloc(256 * 2304 * 2);
        if (!hw_t) goto fail_open;
        const uint16_t *hw = (const uint16_t *)hbuf;
        for (int r = 0; r < 2304; r++) {
            for (int c = 0; c < 256; c++) hw_t[(size_t)c * 2304 + r] = hw[(size_t)r * 256 + c];
        }
        int ok = (pc_upload(s->stage, hw_t, 256 * 2304 * 2, s->stream) == PC_OK);
        free(hw_t);
        if (!ok) goto fail_open;

        PcBuffer out_tmp = s->stage + ((size_t)2 << 20); /* 4 MB chunk buffer inside s->stage */
        for (int64_t row0 = 0; row0 < nv; row0 += 4096) {
            int64_t vc = (nv - row0 < 4096) ? (nv - row0) : 4096;
            if (s->output_iq4) {
                int64_t rtiles = (vc + 15) / 16;
                for (int64_t c0 = 0; c0 < 256; c0 += 8) {
                    PcArg ma[] = {
                        a_int(vc), a_int(lrows), a_int(2304), a_int(8), a_int(1),
                        a_view(s->output_dev, row0 * 4, lrows * out_blocks * 4 - row0),
                        a_view(s->output_dev, lrows * out_blocks * 16 + row0 * 2, lrows * out_blocks - row0),
                        a_u32v(s->stage, c0 * 1152, 8 * 1152),
                        a_f32v(out_tmp, c0 * vc, 8 * vc)
                    };
                    if (call_k(s, K_IQ4_MMA_NB8_SK, rtiles, 9, ma) != 0) goto fail_open;
                }
            } else {
                int64_t warps = ((vc + 15) / 16) * (256 / 16);
                PcArg ma[] = {
                    a_int(vc), a_int(lrows), a_int(2304), a_int(256), a_int(0),
                    a_view(s->output_dev, row0 * 4, lrows * out_blocks * 8 - row0),
                    a_view(s->output_dev, lrows * out_blocks * 32 + row0 * 2, lrows * out_blocks - row0),
                    a_u32v(s->stage, 0, 256 * 1152),
                    a_f32v(out_tmp, 0, 256 * vc)
                };
                if (call_k(s, K_Q8_MMA, warps, 9, ma) != 0) goto fail_open;
            }
            PcArg qa[] = {
                a_int(vc), a_int(row0), a_int(8),
                a_f32v(out_tmp, 0, 256 * vc),
                a_view(d->fold_q, 0, nv * 8 * 4), a_view(d->fold_d, 0, nv * 8)
            };
            if (call_k(s, K_F32T_TO_IQ4_ROW, vc * 8, 6, qa) != 0) goto fail_open;
        }
        if (pc_sync_stream(s->stream) != PC_OK) goto fail_open;
    }

    free(hbuf);
    fclose(f);
    /* Reclaim staging buffer on resident GPUs BEFORE allocating DSpark KV caches so 32K FP8 KV + DSpark fit in 16 GB! */
    if (!s->streaming && s->stage) { free_buf(&s->stage); s->stage_bytes = 0; }
    {
        size_t dkv_b = d->kv_fp8 ? 1024 : 2048;
        for (int i = 0; i < 3; i++) {
            size_t cap = (size_t)d->layers[i].kv_cap;
            if (alloc_zero(s, &d->layers[i].kv_k, cap * dkv_b) ||
                alloc_zero(s, &d->layers[i].kv_v, cap * dkv_b)) {
                s->error[0] = '\0';
                ink_dspark_close(s);
                return;
            }
        }
    }
    d->pos = 0;
    d->pending_pos0 = 0;
    d->pending_nb = 0;
    d->pending_got = 0;
    d->skip_countdown = 0;
    d->skip_mult = 1;
    d->req_rounds = 0;
    d->req_disabled = 0;
    d->ema_acc = 3.0f;
    d->util_ema = 1.10f;
    d->ready = 1;
    fprintf(stderr, "psionic-cuda: DSpark ready (%lld MB VRAM, default ON; INK_DSPARK=0 to disable)\n",
            (long long)to_mb(total_need));
    return;

fail_open:
    free(hbuf);
    fclose(f);
    s->error[0] = '\0';
    ink_dspark_close(s);
}

static int enqueue_dflash_absorb_body(InkSession *s, int stride_nb, int n_tok, int64_t pos_arg) {
    CudaDspark *d = &s->dspark;
    int64_t d_dim = s->gguf.hp.n_embd;
    int64_t nl = d->df_nlayers;
    int is_mx = d->df_mxfp8;
    PcArg ta[6] = {
        a_int(stride_nb), a_int(d_dim), a_f32(1e-6f),
        a_f32v(d->taps, 0, (int64_t)5 * stride_nb * d_dim),
        a_f32v(d->taps_cat_f32, 0, (int64_t)n_tok * 5 * d_dim),
        a_u16v(d->taps_cat_bf16, 0, (int64_t)n_tok * 5 * d_dim),
    };
    PcStatus st = s->use_sm120_pdl
        ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_taps_unit_norm, (int64_t)n_tok * 5, 256, ta, 6, s->stream, 1)
        : pc_launch_groups(s->k_tc_dflash_taps_unit_norm, (int64_t)n_tok * 5, 256, ta, 6, s->stream);
    if (st != PC_OK) return 1;
    if (is_mx) {
        int64_t qitems = (int64_t)n_tok * ((5 * d_dim) >> 7);
        PcArg qa[5] = {
            a_int(n_tok), a_int(5 * d_dim),
            a_f32v(d->taps_cat_f32, 0, (int64_t)n_tok * 5 * d_dim),
            a_u32v(d->act_mx, 0, (int64_t)n_tok * ((5 * d_dim) >> 2)),
            a_u32v(d->act_sc, 0, qitems),
        };
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_sm120_mxfp8_quant, qitems, 128, qa, 5, s->stream, 1)
            : pc_launch_groups(s->k_sm120_mxfp8_quant, qitems, 128, qa, 5, s->stream);
        if (st != PC_OK) return 1;
    }
    if (dflash_mm(s, d->fc_q, d->fc_d, d_dim, 5 * d_dim, n_tok, d->taps_cat_bf16, d->act_mx, d->act_sc, d->ctx_k_f32, 0) != 0) return 1;
    int64_t nl_arg = nl;
    if (d->df_has_tap_mix && s->k_tc_dflash_mix4_rmsn_act) {
        int64_t lt = (int64_t)(n_tok - 1);
        CALL(s, K_COPY, d_dim, a_int(d_dim), a_f32v(d->taps, lt * d_dim, d_dim), a_f32v(d->last_taps, 0, d_dim));
        CALL(s, K_COPY, d_dim, a_int(d_dim), a_f32v(d->ctx_k_f32, lt * d_dim, d_dim), a_f32v(d->last_taps, d_dim, d_dim));
        CALL(s, K_COPY, d_dim, a_int(d_dim), a_f32v(d->taps, (3LL * stride_nb + lt) * d_dim, d_dim), a_f32v(d->last_taps, 2 * d_dim, d_dim));
        CALL(s, K_COPY, d_dim, a_int(d_dim), a_f32v(d->taps, (4LL * stride_nb + lt) * d_dim, d_dim), a_f32v(d->last_taps, 3 * d_dim, d_dim));
        for (int li = 0; li < nl; li++) {
            CudaDsparkLayer *L = &d->layers[li];
            PcArg mxa[14] = {
                a_int(stride_nb), a_int(d_dim), a_int(is_mx),
                a_f32(d->fuse_alpha[li][0]), a_f32(d->fuse_alpha[li][1]),
                a_f32(d->fuse_alpha[li][2]), a_f32(d->fuse_alpha[li][3]), a_f32(1e-6f),
                a_f32v(d->taps, 0, (int64_t)5 * stride_nb * d_dim),
                a_f32v(d->ctx_k_f32, 0, (int64_t)n_tok * d_dim),
                a_u16v(L->dflare_norm, 0, d_dim),
                a_u16v(d->ctx_bf16, 0, (int64_t)n_tok * d_dim),
                a_u32v(d->act_mx, 0, (int64_t)n_tok * (d_dim >> 2)),
                a_u32v(d->act_sc, 0, (int64_t)n_tok * (d_dim >> 7)),
            };
            st = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_mix4_rmsn_act, n_tok, 128, mxa, 14, s->stream, 1)
                : pc_launch_groups(s->k_tc_dflash_mix4_rmsn_act, n_tok, 128, mxa, 14, s->stream);
            if (st != PC_OK) return 1;
            PcBuffer kv_dst = d->ctx_v_f32 + (size_t)li * (size_t)n_tok * 2048 * 4;
            if (dflash_mm(s, L->kctx_q, L->kctx_d, 2048, d_dim, n_tok, d->ctx_bf16, d->act_mx, d->act_sc, kv_dst, 0) != 0) return 1;
        }
        nl_arg = -nl;
    } else {
        /* Save raw h_ctx[n_tok - 1] into d->last_taps[0..d_dim-1] for refiner ctx_norm! */
        CALL(s, K_COPY, d_dim, a_int(d_dim),
             a_f32v(d->ctx_k_f32, (int64_t)(n_tok - 1) * d_dim, d_dim),
             a_f32v(d->last_taps, 0, d_dim));
        PcArg ha[9] = {
            a_int(d_dim), a_int(0), a_int(is_mx), a_f32(1e-6f),
            a_f32v(d->ctx_k_f32, 0, (int64_t)n_tok * d_dim),
            a_u16v(d->hidden_norm, 0, d_dim),
            a_u16v(d->ctx_bf16, 0, (int64_t)n_tok * d_dim),
            a_u32v(d->act_mx, 0, (int64_t)n_tok * (d_dim >> 2)),
            a_u32v(d->act_sc, 0, (int64_t)n_tok * (d_dim >> 7)),
        };
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_rmsn_act, n_tok, 128, ha, 9, s->stream, 1)
            : pc_launch_groups(s->k_tc_dflash_rmsn_act, n_tok, 128, ha, 9, s->stream);
        if (st != PC_OK) return 1;
        if (dflash_mm(s, d->kvctx_q, d->kvctx_d, nl * 2048, d_dim, n_tok, d->ctx_bf16, d->act_mx, d->act_sc, d->ctx_v_f32, 0) != 0) return 1;
    }
    int64_t tot_kv_slots = (nl - 1) * d->df_swa_cap + d->df_full_cap;
    PcArg ka[11] = {
        a_int(pos_arg), a_int(nl_arg), a_int(d->df_swa_cap), a_int(d->df_full_cap), a_f32(1e-6f),
        a_f32v(d->ctx_v_f32, 0, (int64_t)n_tok * nl * 2048),
        a_u16v(d->kn_ctx_all, 0, nl * 128),
        a_f32v(d->inv_freq, 0, 64),
        a_u16v(d->kv_k_all, 0, tot_kv_slots * 1024),
        a_u16v(d->kv_v_all, 0, tot_kv_slots * 1024),
        a_u32v(d->dev_meta, 0, 24),
    };
    st = s->use_sm120_pdl
        ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_kv_absorb_nl, (int64_t)n_tok * nl * 8, 64, ka, 11, s->stream, 1)
        : pc_launch_groups(s->k_tc_dflash_kv_absorb_nl, (int64_t)n_tok * nl * 8, 64, ka, 11, s->stream);
    return (st == PC_OK) ? 0 : 1;
}

static int enqueue_dspark_absorb_body(InkSession *s, int stride_nb, int n_tok, int64_t pos_arg) {
    CudaDspark *d = &s->dspark;
    if (d->is_dflash) return enqueue_dflash_absorb_body(s, stride_nb, n_tok, pos_arg);
    int64_t d_dim = 2304;
    int64_t kv_u16_stride = d->kv_fp8 ? 512 : 1024;
    for (int k = 0; k < 4; k++) {
        int64_t src_off = ((int64_t)k * stride_nb + (n_tok - 1)) * d_dim;
        CALL(s, K_COPY, d_dim, a_int(d_dim),
             a_f32v(d->taps, src_off, d_dim), a_f32v(d->last_taps, (int64_t)k * d_dim, d_dim));
    }
    for (int li = 0; li < 3; li++) {
        CudaDsparkLayer *L = &d->layers[li];
        CALL(s, K_DSPARK_MIX_NORM, n_tok,
             a_int(stride_nb), a_int(d_dim),
             a_f32(d->fuse_alpha[li][0]), a_f32(d->fuse_alpha[li][1]),
             a_f32(d->fuse_alpha[li][2]), a_f32(d->fuse_alpha[li][3]),
             a_f32(1e-6f),
             a_f32v(d->taps, 0, (int64_t)4 * stride_nb * d_dim),
             a_u16v(L->dflare_norm, 0, d_dim),
             a_u16v(d->ctx_bf16, 0, (int64_t)n_tok * d_dim));
        if (dspark_iq4_mm(s, L->kctx_q, L->kctx_d, 1024, d_dim, n_tok, d->ctx_bf16, 0, d->ctx_k_f32, 0) != 0) return 1;
        if (dspark_iq4_mm(s, L->vctx_q, L->vctx_d, 1024, d_dim, n_tok, d->ctx_bf16, 0, d->ctx_v_f32, 0) != 0) return 1;
        CALL(s, K_DSPARK_KV_ABSORB, (int64_t)n_tok * 8,
             a_int(pos_arg), a_int(L->kv_cap), a_int(L->is_swa | (d->kv_fp8 ? 2 : 0)), a_f32(1e-6f),
             a_f32v(d->ctx_k_f32, 0, (int64_t)n_tok * 1024),
             a_f32v(d->ctx_v_f32, 0, (int64_t)n_tok * 1024),
             a_u16v(L->k_norm_ctx, 0, 128),
             a_f32v(d->inv_freq, 0, 64),
             a_u16v(L->kv_k, 0, (int64_t)L->kv_cap * kv_u16_stride),
             a_u16v(L->kv_v, 0, (int64_t)L->kv_cap * kv_u16_stride),
             a_u32v(d->dev_pos, 0, 1));
    }
    return 0;
}

static int ink_dspark_enqueue_absorb(InkSession *s, int stride_nb, int n_tok, int pos0) {
    CudaDspark *d = &s->dspark;
    if (!d->ready || n_tok <= 0 || n_tok > stride_nb) return 0;
    if (stride_nb <= 32 && n_tok <= 32 && !s->no_graph && !s->profile) {
        uint32_t *p_abs = s->dma ? &s->dma->dspark_abs_pos : &d->pos_host;
        *p_abs = (uint32_t)pos0;
        d->pos_host = (uint32_t)pos0;
        if (pc_upload(d->dev_pos, p_abs, 4, s->stream) != PC_OK) return 1;
        if (!d->absorb_graph[stride_nb][n_tok]) {
            if (pc_capture_begin(s->stream) != PC_OK) return 1;
            s->capturing = 1;
            if (enqueue_dspark_absorb_body(s, stride_nb, n_tok, -1) != 0) {
                PcGraph tmp = NULL;
                pc_capture_end(s->stream, &tmp);
                if (tmp) pc_graph_free(tmp);
                s->capturing = 0;
                return 1;
            }
            s->capturing = 0;
            if (pc_capture_end(s->stream, &d->absorb_graph[stride_nb][n_tok]) != PC_OK) return 1;
        }
        if (pc_replay(d->absorb_graph[stride_nb][n_tok], s->stream) != PC_OK) return 1;
    } else {
        if (enqueue_dspark_absorb_body(s, stride_nb, n_tok, (int64_t)pos0) != 0) return 1;
    }
    d->pos = pos0 + n_tok;
    s->dspark_live_len = d->pos;
    int ds_cap = d->layers[0].kv_cap;
    if (ds_cap > 0 && d->pos - ds_cap > s->dspark_swa_valid_from) {
        s->dspark_swa_valid_from = d->pos - ds_cap;
    }
    return 0;
}

static int ink_dspark_flush_pending(InkSession *s) {
    CudaDspark *d = &s->dspark;
    int was_tree = s->dspark_pending_tree;
    s->dspark_pending_tree = 0;
    if (!d->ready || d->pending_got <= 0) return 0;
    int n_tok = d->pending_got;
    int stride_nb = d->pending_nb;
    int pos0 = d->pending_pos0;
    d->pending_got = 0;
    d->pending_nb = 0;
    if (pos0 != d->pos) return 0;
    if (was_tree && n_tok > 1 && s->k_tc_tree_taps_compact && s->tree_path_buf) {
        int need_compact = 0;
        for (int t = 1; t < n_tok; t++) {
            if (s->dspark_pending_path[t] != t) { need_compact = 1; break; }
        }
        if (need_compact) {
            uint32_t path_stk[32] = {0};
            uint32_t *p_path = s->dma ? s->dma->tree_path_u32 : path_stk;
            for (int t = 0; t < n_tok && t < 32; t++) p_path[t] = (uint32_t)s->dspark_pending_path[t];
            if (pc_upload(s->tree_path_buf, p_path, (size_t)n_tok * 4, s->stream) != PC_OK) return 1;
            int64_t ntaps_c = d->is_dflash ? 5 : 4;
            int64_t d_dim_c = s->gguf.hp.n_embd;
            PcArg targs[5] = {
                a_int(stride_nb), a_int(n_tok), a_int(d_dim_c),
                a_u32v(s->tree_path_buf, 0, n_tok),
                a_f32v(d->taps, 0, ntaps_c * stride_nb * d_dim_c),
            };
            PcStatus tst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_tree_taps_compact, ntaps_c, 256, targs, 5, s->stream, 1)
                : pc_launch_groups(s->k_tc_tree_taps_compact, ntaps_c, 256, targs, 5, s->stream);
            if (tst != PC_OK) return 1;
        }
    }
    return ink_dspark_enqueue_absorb(s, stride_nb, n_tok, pos0);
}

static int enqueue_dspark_draft_body(InkSession *s, int count) {
    CudaDspark *d = &s->dspark;
    const InkHParams *hp = &s->gguf.hp;
    int64_t d_dim = 2304;
    int64_t nv = hp->n_vocab_unpadded > 0 ? hp->n_vocab_unpadded : hp->n_vocab;
    int64_t pos_arg = s->capturing ? -1 : (int64_t)d->pos;

    /* 1. Anchor embedding + MarkovHead f_rnn mix/norm */
    if (enqueue_embed(s, 1, d->anchor_emb) != 0) return 1;
    CALL(s, K_DSPARK_MIX_NORM, 1,
         a_int(1), a_int(d_dim),
         a_f32(d->fuse_alpha[3][0]), a_f32(d->fuse_alpha[3][1]),
         a_f32(d->fuse_alpha[3][2]), a_f32(d->fuse_alpha[3][3]),
         a_f32(1e-6f),
         a_f32v(d->last_taps, 0, 4 * d_dim),
         a_u16v(d->mh_dflare_norm, 0, d_dim),
         a_u16v(d->f_rnn_bf16, 0, d_dim));

    /* 2. Prepare 8-token block [anchor_emb, mask_embed x 7] + layer-0 input_layernorm */
    CALL(s, K_DSPARK_BLOCK_PREP, 8, a_int(d_dim), a_f32(1e-6f),
         a_f32v(d->anchor_emb, 0, d_dim),
         a_u16v(d->mask_embed, 0, d_dim),
         a_u16v(d->layers[0].input_ln, 0, d_dim),
         a_f32v(d->res, 0, 8 * d_dim),
         a_u16v(d->x_bf16, 0, 8 * d_dim));

    /* 3. Three IQ4_NL DraftLayers (139 MB total, 0 spills, split-K attention!) */
    int64_t dkv_u16_stride = d->kv_fp8 ? 512 : 1024;
    for (int li = 0; li < 3; li++) {
        CudaDsparkLayer *L = &d->layers[li];
        PcBuffer next_ln = (li < 2) ? d->layers[li + 1].input_ln : d->norm_w;
        if (dspark_iq4_mm(s, L->qkv_q, L->qkv_d, 5120, d_dim, 8, d->x_bf16, 0, d->qkv_f32, 0) != 0) return 1;
        CALL(s, K_DSPARK_QKV_ROPE, 24,
             a_int(pos_arg), a_f32(1e-6f),
             a_f32v(d->qkv_f32, 0, 8 * 5120),
             a_u16v(L->q_norm, 0, 128), a_u16v(L->k_norm, 0, 128),
             a_f32v(d->inv_freq, 0, 64),
             a_f32v(d->q_rot, 0, 8 * 3072), a_f32v(d->k_rot, 0, 8 * 1024), a_f32v(d->v_blk, 0, 8 * 1024),
             a_u32v(d->dev_pos, 0, 1));
        CALL(s, K_DSPARK_ATTN_SK, 24 * 8,
             a_int(pos_arg), a_int(L->kv_cap), a_int(L->is_swa | (d->kv_fp8 ? 2 : 0)), a_int(1024), a_int(8),
             a_f32v(d->q_rot, 0, 8 * 3072), a_f32v(d->k_rot, 0, 8 * 1024), a_f32v(d->v_blk, 0, 8 * 1024),
             a_u16v(L->kv_k, 0, (int64_t)L->kv_cap * dkv_u16_stride),
             a_u16v(L->kv_v, 0, (int64_t)L->kv_cap * dkv_u16_stride),
             a_f32v(d->attn_sk_o, 0, 24 * 8 * 8 * 128),
             a_f32v(d->attn_sk_ms, 0, 24 * 8 * 8 * 2),
             a_u32v(d->dev_pos, 0, 1));
        CALL(s, K_DSPARK_ATTN_REDUCE, 24 * 8,
             a_int(8),
             a_f32v(d->attn_sk_o, 0, 24 * 8 * 8 * 128),
             a_f32v(d->attn_sk_ms, 0, 24 * 8 * 8 * 2),
             a_u16v(d->attn_bf16, 0, 8 * 3072));
        if (dspark_iq4_mm(s, L->o_q, L->o_d, d_dim, 3072, 8, d->attn_bf16, 0, d->tmp_f32, 0) != 0) return 1;
        CALL(s, K_DSPARK_ADD_NORM_BF16, 8, a_int(d_dim), a_f32(1e-6f),
             a_f32v(d->tmp_f32, 0, 8 * d_dim), a_f32v(d->res, 0, 8 * d_dim),
             a_u16v(L->post_attn_ln, 0, d_dim), a_u16v(d->x_bf16, 0, 8 * d_dim));
        if (dspark_iq4_mm(s, L->gu_q, L->gu_d, 18432, d_dim, 8, d->x_bf16, 0, d->gu_f32, 0) != 0) return 1;
        CALL(s, K_DSPARK_SILU_MUL_BF16, 8 * 9216,
             a_f32v(d->gu_f32, 0, 8 * 18432), a_u16v(d->mlp_bf16, 0, 8 * 9216));
        if (dspark_iq4_mm(s, L->dn_q, L->dn_d, d_dim, 9216, 8, d->mlp_bf16, 0, d->tmp_f32, 0) != 0) return 1;
        CALL(s, K_DSPARK_ADD_NORM_BF16, 8, a_int(d_dim), a_f32(1e-6f),
             a_f32v(d->tmp_f32, 0, 8 * d_dim), a_f32v(d->res, 0, 8 * d_dim),
             a_u16v(next_ln, 0, d_dim), a_u16v(d->x_bf16, 0, 8 * d_dim));
    }

    /* 4. Base lm_head logits for block positions 1..count + MarkovHead context prep */
    CALL(s, K_DSPARK_MARKOV_CTX_PREP, (int64_t)count * d_dim, a_int(count), a_int(d_dim),
         a_u16v(d->x_bf16, 0, 8 * d_dim), a_u16v(d->f_rnn_bf16, 0, d_dim),
         a_u16v(d->markov_in_bf16, 0, (int64_t)count * 4608));
    if (s->output_iq4) {
        int64_t blocks = d_dim / 32;
        int64_t lrows = (int64_t)(s->gguf.output.nbytes / (uint64_t)(blocks * 34));
        CALL(s, K_IQ4_MMA_NB8_SK, (nv + 15) / 16, a_int(nv), a_int(lrows), a_int(d_dim), a_int(count), a_int(1),
             a_view(s->output_dev, 0, lrows * blocks * 4),
             a_view(s->output_dev, lrows * blocks * 16, lrows * blocks),
             a_u32v(d->x_bf16, d_dim / 2, count * (d_dim / 2)),
             a_f32v(d->base_logits, 0, (int64_t)count * nv));
    } else if (s->dp4a_q8_ready && s->k_tc_bf16_to_q8_1 && s->k_tc_q8_gemm_dp4a_nb16_sk &&
               s->gguf.output.type == INK_GGML_Q8_0 && count >= 1 && count <= 8) {
        int64_t blocks = d_dim / 32;
        int64_t lrows = (int64_t)(s->gguf.output.nbytes / (uint64_t)(blocks * 34));
        int64_t rtiles = (nv + 31) / 32;
        PcArg qargs[5] = {
            a_int(d_dim), a_int(d_dim / 2),
            a_u32v(d->x_bf16, 0, 8 * (d_dim / 2)),
            a_u32v(s->x_bf16, 0, (int64_t)count * (d_dim / 4)),
            a_u16v(s->x_act_sc, 0, (int64_t)count * blocks),
        };
        PcStatus qst = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_bf16_to_q8_1, count, 256, qargs, 5, s->stream, 1)
            : pc_launch_groups(s->k_tc_bf16_to_q8_1, count, 256, qargs, 5, s->stream);
        if (qst != PC_OK) return host_fail(s, "ink_tc_bf16_to_q8_1(dspark)");
        if (count >= 1 && s->k_tc_q8_gemm_s8mma_nb16) {
            int64_t rtiles64 = (nv + 63) / 64;
            PcArg gargs[10] = {
                a_int(nv), a_int(lrows), a_int(d_dim), a_int(count), a_int(1),
                a_view(s->output_dev, 0, lrows * blocks * 8),
                a_view(s->output_dev, lrows * blocks * 32, lrows * blocks),
                a_u32v(s->x_bf16, 0, (int64_t)count * (d_dim / 4)),
                a_u16v(s->x_act_sc, 0, (int64_t)count * blocks),
                a_f32v(d->base_logits, 0, (int64_t)count * nv),
            };
            PcStatus gst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_q8_gemm_s8mma_nb16, rtiles64, 128, gargs, 10, s->stream, 1)
                : pc_launch_groups(s->k_tc_q8_gemm_s8mma_nb16, rtiles64, 128, gargs, 10, s->stream);
            if (gst != PC_OK) return host_fail(s, "ink_tc_q8_gemm_s8mma_nb16(dspark)");
        } else {
            PcArg gargs[10] = {
                a_int(nv), a_int(lrows), a_int(d_dim), a_int(count), a_int(1),
                a_view(s->output_dev, 0, lrows * blocks * 8),
                a_view(s->output_dev, lrows * blocks * 32, lrows * blocks),
                a_u32v(s->x_bf16, 0, (int64_t)count * (d_dim / 4)),
                a_u16v(s->x_act_sc, 0, (int64_t)count * blocks),
                a_f32v(d->base_logits, 0, (int64_t)count * nv),
            };
            PcStatus gst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_q8_gemm_dp4a_nb16_sk, rtiles, 64, gargs, 10, s->stream, 1)
                : pc_launch_groups(s->k_tc_q8_gemm_dp4a_nb16_sk, rtiles, 64, gargs, 10, s->stream);
            if (gst != PC_OK) return host_fail(s, "ink_tc_q8_gemm_dp4a_nb16_sk(dspark)");
        }
    } else {
        if (dispatch_q8_mma(s, &s->gguf.output, count, nv, d_dim, 0, d->x_bf16, d_dim / 2, d->base_logits, 0) != 0) return 1;
    }
    if (dspark_iq4_mm(s, d->rnn_ctx_q, d->rnn_ctx_d, 768, 4608, count, d->markov_in_bf16, 0, d->rnn_ctx, 0) != 0) return 1;

    /* 5. GPU-chained autoregressive MarkovHead: 0 CPU syncs across all count steps! */
    if (s->k_tc_dspark_markov_step && s->k_tc_dspark_fold_topk3_s1 &&
        s->k_tc_dspark_logits_topk3_s2 && d->tree_toks && d->tree_probs && !s->profile) {
        for (int step = 0; step < count; step++) {
            PcBuffer st_in = (step & 1) ? d->rnn_state2 : d->rnn_state;
            PcBuffer st_out = (step & 1) ? d->rnn_state : d->rnn_state2;
            PcArg ms_args[12] = {
                a_int(step), a_int(step), a_int(step == 0 ? 1 : 0),
                a_u32v(d->draft_toks, 0, 8),
                a_view(d->mw1_q, 0, 201024LL * 8 * 4), a_view(d->mw1_d, 0, 201024LL * 8),
                a_u16v(d->rnn_w_step, 0, 768 * 512), a_f32v(d->rnn_ctx, 0, (int64_t)count * 768),
                a_u16v(d->mh_rnn_bias, 0, 768),
                a_f32v(st_in, 0, 256), a_f32v(st_out, 0, 256), a_f32v(d->rnn_latent, 0, 256),
            };
            PcArg s1_args[11] = {
                a_int(nv), a_int(step), a_f32(hp->logit_softcap),
                a_view(d->fold_q, 0, nv * 8 * 4), a_view(d->fold_d, 0, nv * 8),
                a_f32v(d->rnn_latent, 0, 256),
                a_f32v(d->base_logits, 0, (int64_t)count * nv), a_f32v(d->fold_b, 0, nv),
                a_f32v(d->s1_m, 0, 256 * 3), a_u32v(d->s1_i, 0, 256 * 3), a_f32v(d->s1_s, 0, 256),
            };
            PcArg s2_args[9] = {
                a_int(step), a_int(step),
                a_f32v(d->s1_m, 0, 256 * 3), a_u32v(d->s1_i, 0, 256 * 3), a_f32v(d->s1_s, 0, 256),
                a_u32v(d->draft_toks, 0, 8), a_f32v(d->draft_probs, 0, 8),
                a_u32v(d->tree_toks, 0, 24), a_f32v(d->tree_probs, 0, 24),
            };
            PcStatus st0 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_dspark_markov_step, 32, 256, ms_args, 12, s->stream, 1)
                : pc_launch_groups(s->k_tc_dspark_markov_step, 32, 256, ms_args, 12, s->stream);
            PcStatus st1 = (st0 == PC_OK)
                ? (s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_dspark_fold_topk3_s1, 256, 256, s1_args, 11, s->stream, 1)
                    : pc_launch_groups(s->k_tc_dspark_fold_topk3_s1, 256, 256, s1_args, 11, s->stream))
                : st0;
            PcStatus st2 = (st1 == PC_OK)
                ? (s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_dspark_logits_topk3_s2, 1, 256, s2_args, 9, s->stream, 1)
                    : pc_launch_groups(s->k_tc_dspark_logits_topk3_s2, 1, 256, s2_args, 9, s->stream))
                : st1;
            if (st2 != PC_OK) return host_fail(s, "ink_tc_dspark_topk3");
            if (step == 0 && count >= 2) {
                /* Alt depth-2 branch conditioned on step-0's 2nd-best token (tree_toks[1]) -> slot 7. */
                PcArg alt_ms[12] = {
                    a_int(1), a_int(1), a_int(0),
                    a_u32v(d->tree_toks, 0, 24),
                    a_view(d->mw1_q, 0, 201024LL * 8 * 4), a_view(d->mw1_d, 0, 201024LL * 8),
                    a_u16v(d->rnn_w_step, 0, 768 * 512), a_f32v(d->rnn_ctx, 0, (int64_t)count * 768),
                    a_u16v(d->mh_rnn_bias, 0, 768),
                    a_f32v(d->rnn_state2, 0, 256), a_f32v(d->rnn_state, 0, 256), a_f32v(d->rnn_latent, 0, 256),
                };
                PcArg alt_s1[11] = {
                    a_int(nv), a_int(1), a_f32(hp->logit_softcap),
                    a_view(d->fold_q, 0, nv * 8 * 4), a_view(d->fold_d, 0, nv * 8),
                    a_f32v(d->rnn_latent, 0, 256),
                    a_f32v(d->base_logits, 0, (int64_t)count * nv), a_f32v(d->fold_b, 0, nv),
                    a_f32v(d->s1_m, 0, 256 * 3), a_u32v(d->s1_i, 0, 256 * 3), a_f32v(d->s1_s, 0, 256),
                };
                PcArg alt_s2[9] = {
                    a_int(-1), a_int(7),
                    a_f32v(d->s1_m, 0, 256 * 3), a_u32v(d->s1_i, 0, 256 * 3), a_f32v(d->s1_s, 0, 256),
                    a_u32v(d->draft_toks, 0, 8), a_f32v(d->draft_probs, 0, 8),
                    a_u32v(d->tree_toks, 0, 24), a_f32v(d->tree_probs, 0, 24),
                };
                PcStatus ast0 = s->use_sm120_pdl
                    ? ps_cuda_launch_groups_pdl(s->k_tc_dspark_markov_step, 32, 256, alt_ms, 12, s->stream, 1)
                    : pc_launch_groups(s->k_tc_dspark_markov_step, 32, 256, alt_ms, 12, s->stream);
                PcStatus ast1 = (ast0 == PC_OK)
                    ? (s->use_sm120_pdl
                        ? ps_cuda_launch_groups_pdl(s->k_tc_dspark_fold_topk3_s1, 256, 256, alt_s1, 11, s->stream, 1)
                        : pc_launch_groups(s->k_tc_dspark_fold_topk3_s1, 256, 256, alt_s1, 11, s->stream))
                    : ast0;
                PcStatus ast2 = (ast1 == PC_OK)
                    ? (s->use_sm120_pdl
                        ? ps_cuda_launch_groups_pdl(s->k_tc_dspark_logits_topk3_s2, 1, 256, alt_s2, 9, s->stream, 1)
                        : pc_launch_groups(s->k_tc_dspark_logits_topk3_s2, 1, 256, alt_s2, 9, s->stream))
                    : ast1;
                if (ast2 != PC_OK) return host_fail(s, "ink_tc_dspark_topk3_alt");
            }
        }
        return 0;
    }
    if (s->k_tc_coop_dspark_markov_chain && s->coop_bar &&
        s->coop_dspark_ctas >= 32 && s->coop_dspark_ctas <= 256 &&
        !s->profile && getenv("INK_NO_COOP") == NULL) {
        PcArg margs[21] = {
            a_int(nv), a_int(count), a_f32(hp->logit_softcap),
            a_u32v(d->draft_toks, 0, 8), a_f32v(d->draft_probs, 0, 8),
            a_view(d->mw1_q, 0, 201024LL * 8 * 4), a_view(d->mw1_d, 0, 201024LL * 8),
            a_u16v(d->rnn_w_step, 0, 768 * 512), a_f32v(d->rnn_ctx, 0, (int64_t)count * 768),
            a_u16v(d->mh_rnn_bias, 0, 768),
            a_f32v(d->rnn_state, 0, 256), a_f32v(d->rnn_state2, 0, 256), a_f32v(d->rnn_latent, 0, 256),
            a_view(d->fold_q, 0, nv * 8 * 4), a_view(d->fold_d, 0, nv * 8),
            a_f32v(d->base_logits, 0, (int64_t)count * nv), a_f32v(d->fold_b, 0, nv),
            a_f32v(d->s1_m, 0, 256), a_u32v(d->s1_i, 0, 256), a_f32v(d->s1_s, 0, 256),
            a_u32v(s->coop_bar, 0, 4),
        };
        if (pc_launch_coop_groups(s->k_tc_coop_dspark_markov_chain, (int64_t)s->coop_dspark_ctas, 128, margs, 21, s->stream) != PC_OK) {
            return host_fail(s, "ink_tc_coop_dspark_markov_chain");
        }
        return 0;
    }
    for (int step = 0; step < count; step++) {
        PcBuffer st_in = (step & 1) ? d->rnn_state2 : d->rnn_state;
        PcBuffer st_out = (step & 1) ? d->rnn_state : d->rnn_state2;
        CALL(s, K_DSPARK_MARKOV_STEP, 32, a_int(step),
             a_u32v(d->draft_toks, 0, 8),
             a_view(d->mw1_q, 0, 201024LL * 8 * 4), a_view(d->mw1_d, 0, 201024LL * 8),
             a_u16v(d->rnn_w_step, 0, 768 * 512),
             a_f32v(d->rnn_ctx, 0, (int64_t)count * 768),
             a_u16v(d->mh_rnn_bias, 0, 768),
             a_f32v(st_in, 0, 256), a_f32v(st_out, 0, 256), a_f32v(d->rnn_latent, 0, 256));
        CALL(s, K_DSPARK_FOLD_LOGITS_S1, 256, a_int(nv), a_int(step), a_f32(hp->logit_softcap),
             a_view(d->fold_q, 0, nv * 8 * 4), a_view(d->fold_d, 0, nv * 8),
             a_f32v(d->rnn_latent, 0, 256),
             a_f32v(d->base_logits, 0, (int64_t)count * nv),
             a_f32v(d->fold_b, 0, nv),
             a_f32v(d->s1_m, 0, 256), a_u32v(d->s1_i, 0, 256), a_f32v(d->s1_s, 0, 256));
        CALL(s, K_DSPARK_LOGITS_S2, 1, a_int(step),
             a_f32v(d->s1_m, 0, 256), a_u32v(d->s1_i, 0, 256), a_f32v(d->s1_s, 0, 256),
             a_u32v(d->draft_toks, 0, 8), a_f32v(d->draft_probs, 0, 8));
    }
    return 0;
}

static int ink_dspark_draft(InkSession *s, int32_t anchor, int count, int32_t *out_toks, float *out_probs) {
    CudaDspark *d = &s->dspark;
    if (!d->ready || count < 1 || count > 7) return 1;
    if (d->pos + d->pending_got != s->pos || s->pos < 1) return 1;
    double began = pc_seconds();
    if (d->pending_got > 0) {
        if (ink_dspark_flush_pending(s) != 0) return 1;
    }
    if (d->pos != s->pos) return 1;

    uint32_t anc_u32 = (uint32_t)anchor;
    d->pos_host = (uint32_t)d->pos;
    uint32_t *p_anc = s->dma ? &s->dma->dspark_anc : &anc_u32;
    uint32_t *p_dpos = s->dma ? &s->dma->dspark_pos : &d->pos_host;
    *p_anc = anc_u32;
    *p_dpos = d->pos_host;
    if (upload_embd_row(s, 0, anchor) != 0 ||
        pc_upload(d->draft_toks, p_anc, 4, s->stream) != PC_OK ||
        pc_upload(d->dev_pos, p_dpos, 4, s->stream) != PC_OK)
        return 1;

    if (!s->no_graph && !s->profile) {
        if (!d->draft_graph[count]) {
            if (pc_capture_begin(s->stream) != PC_OK) return 1;
            s->capturing = 1;
            if (enqueue_dspark_draft_body(s, count) != 0) {
                PcGraph tmp = NULL;
                pc_capture_end(s->stream, &tmp);
                if (tmp) pc_graph_free(tmp);
                s->capturing = 0;
                return 1;
            }
            s->capturing = 0;
            if (pc_capture_end(s->stream, &d->draft_graph[count]) != PC_OK) return 1;
        }
        if (pc_replay(d->draft_graph[count], s->stream) != PC_OK) return 1;
    } else {
        if (enqueue_dspark_draft_body(s, count) != 0) return 1;
    }

    uint32_t h_toks_stk[8] = {0};
    float h_probs_stk[8] = {0};
    uint32_t h_ttoks_stk[24] = {0};
    float h_tprobs_stk[24] = {0};
    uint32_t *h_toks = s->dma ? s->dma->dspark_toks : h_toks_stk;
    float *h_probs = s->dma ? s->dma->dspark_probs : h_probs_stk;
    uint32_t *h_ttoks = s->dma ? s->dma->dspark_tree_toks : h_ttoks_stk;
    float *h_tprobs = s->dma ? s->dma->dspark_tree_probs : h_tprobs_stk;
    int has_top3 = (s->k_tc_dspark_markov_step && s->k_tc_dspark_fold_topk3_s1 &&
                    s->k_tc_dspark_logits_topk3_s2 && d->tree_toks && d->tree_probs && !s->profile);
    d->has_tree_cands = 0;
    if (pc_download(h_toks, d->draft_toks, 8 * 4, s->stream) != PC_OK ||
        pc_download(h_probs, d->draft_probs, 8 * 4, s->stream) != PC_OK)
        return 1;
    if (has_top3) {
        if (pc_download(h_ttoks, d->tree_toks, 24 * 4, s->stream) != PC_OK ||
            pc_download(h_tprobs, d->tree_probs, 24 * 4, s->stream) != PC_OK)
            return 1;
    }
    if (pc_sync_stream(s->stream) != PC_OK) return 1;
    double dt = pc_seconds() - began;
    s->total_gpu_seconds += dt;
    d->draft_gpu_s += dt;
    d->last_draft_s = dt;
    for (int i = 0; i < count; i++) {
        out_toks[i] = (int32_t)h_toks[i + 1];
        out_probs[i] = h_probs[i];
    }
    if (has_top3) {
        for (int i = 0; i < 24; i++) {
            d->last_tree_toks[i] = (int32_t)h_ttoks[i];
            d->last_tree_probs[i] = h_tprobs[i];
        }
        d->has_tree_cands = 1;
    }
    return 0;
}

static int enqueue_dflash_draft_body(InkSession *s, int count) {
    CudaDspark *d = &s->dspark;
    const InkHParams *hp = &s->gguf.hp;
    int64_t d_dim = hp->n_embd, nl = d->df_nlayers, inter = d->df_inter;
    int64_t nv = hp->n_vocab_unpadded > 0 ? hp->n_vocab_unpadded : hp->n_vocab;
    int64_t B = count + 1, pos_arg = s->capturing ? -1 : (int64_t)d->pos;
    int is_mx = d->df_mxfp8;

    if (enqueue_embed(s, B, d->clamp_embs) != 0) return 1;
    if (d->df_has_ref) {
        if (d->df_has_tap_mix) {
            CALL(s, K_DSPARK_MIX_NORM, 1,
                 a_int(1), a_int(d_dim),
                 a_f32(d->fuse_alpha[nl][0]), a_f32(d->fuse_alpha[nl][1]),
                 a_f32(d->fuse_alpha[nl][2]), a_f32(d->fuse_alpha[nl][3]),
                 a_f32(1e-6f),
                 a_f32v(d->last_taps, 0, 4 * d_dim),
                 a_u16v(d->mh_dflare_norm, 0, d_dim),
                 a_u16v(d->f_rnn_bf16, 0, d_dim));
        } else {
            PcArg fa[9] = {
                a_int(d_dim), a_int(0), a_int(0), a_f32(1e-6f),
                a_f32v(d->last_taps, 0, d_dim), a_u16v(d->mh_dflare_norm, 0, d_dim),
                a_u16v(d->f_rnn_bf16, 0, d_dim), a_u32v(d->act_mx, 0, 1), a_u32v(d->act_sc, 0, 1),
            };
            PcStatus fst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_rmsn_act, 1, 128, fa, 9, s->stream, 1)
                : pc_launch_groups(s->k_tc_dflash_rmsn_act, 1, 128, fa, 9, s->stream);
            if (fst != PC_OK) return 1;
        }
    }

    PcArg ba[11] = {
        a_int(d_dim), a_int(is_mx), a_f32(1e-6f),
        a_f32v(d->clamp_embs, 0, B * d_dim), a_u16v(d->mask_embed, 0, 16 * d_dim),
        a_u16v(d->layers[0].input_ln, 0, d_dim), a_u32v(d->dev_meta, 0, 24),
        a_f32v(d->res, 0, B * d_dim), a_u16v(d->x_bf16, 0, B * d_dim),
        a_u32v(d->act_mx, 0, B * (d_dim >> 2)), a_u32v(d->act_sc, 0, B * (d_dim >> 7)),
    };
    PcStatus st = s->use_sm120_pdl
        ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_block_prep_nb16, B, 128, ba, 11, s->stream, 1)
        : pc_launch_groups(s->k_tc_dflash_block_prep_nb16, B, 128, ba, 11, s->stream);
    if (st != PC_OK) return 1;

    int64_t tot_kv_slots = (nl - 1) * d->df_swa_cap + d->df_full_cap;
    for (int li = 0; li < nl; li++) {
        CudaDsparkLayer *L = &d->layers[li];
        PcBuffer next_ln = (li + 1 < nl) ? d->layers[li + 1].input_ln : d->norm_w;
        if (dflash_mm(s, L->qkv_q, L->qkv_d, 5120, d_dim, B, d->x_bf16, d->act_mx, d->act_sc, d->qkv_f32, 0) != 0) return 1;
        PcArg qa[10] = {
            a_int(pos_arg), a_f32(1e-6f), a_f32v(d->qkv_f32, 0, B * 5120),
            a_u16v(L->q_norm, 0, 128), a_u16v(L->k_norm, 0, 128), a_f32v(d->inv_freq, 0, 64),
            a_f32v(d->q_rot, 0, B * 3072), a_f32v(d->k_rot, 0, B * 1024), a_f32v(d->v_blk, 0, B * 1024),
            a_u32v(d->dev_meta, 0, 24),
        };
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_qkv_rope_nb16, B * 24, 64, qa, 10, s->stream, 1)
            : pc_launch_groups(s->k_tc_dflash_qkv_rope_nb16, B * 24, 64, qa, 10, s->stream);
        if (st != PC_OK) return 1;
        PcArg sa[14] = {
            a_int(pos_arg), a_int(li), a_int(d->df_swa_cap), a_int(d->df_full_cap), a_int(B), a_int(4),
            a_f32v(d->q_rot, 0, B * 3072), a_f32v(d->k_rot, 0, B * 1024), a_f32v(d->v_blk, 0, B * 1024),
            a_u16v(d->kv_k_all, 0, tot_kv_slots * 1024), a_u16v(d->kv_v_all, 0, tot_kv_slots * 1024),
            a_f32v(d->attn_sk_o, 0, B * 24 * 4 * 128), a_f32v(d->attn_sk_ms, 0, B * 24 * 4 * 2),
            a_u32v(d->dev_meta, 0, 24),
        };
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_attn_sk_nb16, B * 24 * 4, 32, sa, 14, s->stream, 1)
            : pc_launch_groups(s->k_tc_dflash_attn_sk_nb16, B * 24 * 4, 32, sa, 14, s->stream);
        if (st != PC_OK) return 1;
        PcArg ra[7] = {
            a_int(4), a_int(is_mx), a_f32v(d->attn_sk_o, 0, B * 24 * 4 * 128),
            a_f32v(d->attn_sk_ms, 0, B * 24 * 4 * 2), a_u16v(d->attn_bf16, 0, B * 3072),
            a_u32v(d->act_mx, 0, B * 768), a_u32v(d->act_sc, 0, B * 24),
        };
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_attn_reduce_nb16, B, 128, ra, 7, s->stream, 1)
            : pc_launch_groups(s->k_tc_dflash_attn_reduce_nb16, B, 128, ra, 7, s->stream);
        if (st != PC_OK) return 1;
        if (dflash_mm(s, L->o_q, L->o_d, d_dim, 3072, B, d->attn_bf16, d->act_mx, d->act_sc, d->res, 1) != 0) return 1;
        PcArg pa[9] = {
            a_int(d_dim), a_int(0), a_int(is_mx), a_f32(1e-6f),
            a_f32v(d->res, 0, B * d_dim), a_u16v(L->post_attn_ln, 0, d_dim), a_u16v(d->x_bf16, 0, B * d_dim),
            a_u32v(d->act_mx, 0, B * (d_dim >> 2)), a_u32v(d->act_sc, 0, B * (d_dim >> 7)),
        };
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_rmsn_act, B, 128, pa, 9, s->stream, 1)
            : pc_launch_groups(s->k_tc_dflash_rmsn_act, B, 128, pa, 9, s->stream);
        if (st != PC_OK) return 1;
        if (dflash_mm(s, L->gu_q, L->gu_d, 2 * inter, d_dim, B, d->x_bf16, d->act_mx, d->act_sc, d->gu_f32, 0) != 0) return 1;
        PcArg ma[6] = {
            a_int(inter), a_int(is_mx), a_f32v(d->gu_f32, 0, B * 2 * inter), a_u16v(d->mlp_bf16, 0, B * inter),
            a_u32v(d->act_mx, 0, B * (inter >> 2)), a_u32v(d->act_sc, 0, B * (inter >> 7)),
        };
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_silu_act_nb16, B, 128, ma, 6, s->stream, 1)
            : pc_launch_groups(s->k_tc_dflash_silu_act_nb16, B, 128, ma, 6, s->stream);
        if (st != PC_OK) return 1;
        if (dflash_mm(s, L->dn_q, L->dn_d, d_dim, inter, B, d->mlp_bf16, d->act_mx, d->act_sc, d->res, 1) != 0) return 1;
        PcArg na[9] = {
            a_int(d_dim), a_int(0), a_int(is_mx), a_f32(1e-6f),
            a_f32v(d->res, 0, B * d_dim), a_u16v(next_ln, 0, d_dim), a_u16v(d->x_bf16, 0, B * d_dim),
            a_u32v(d->act_mx, 0, B * (d_dim >> 2)), a_u32v(d->act_sc, 0, B * (d_dim >> 7)),
        };
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_rmsn_act, B, 128, na, 9, s->stream, 1)
            : pc_launch_groups(s->k_tc_dflash_rmsn_act, B, 128, na, 9, s->stream);
        if (st != PC_OK) return 1;
    }

    if (!s->no_mma && !s->oracle_q8 && d->lm_swz_q && d->lm_swz_d &&
        is_mx && (d_dim % 128) == 0 && count >= 1 && count <= 15 && !s->profile) {
        if (dflash_mm(s, d->lm_swz_q, d->lm_swz_d, nv, d_dim, count,
                      d->x_bf16 + (size_t)d_dim * 2,
                      d->act_mx + (size_t)d_dim,
                      d->act_sc + (size_t)(d_dim >> 5),
                      d->base_logits, 0) != 0) return 1;
    } else if (!s->no_mma && !s->oracle_q8 && s->output_mxfp8 && s->output_mxfp8_dev &&
               is_mx && (d_dim % 128) == 0 && count >= 1 && count <= 15 && !s->profile) {
        int64_t n_k128 = d_dim / 128, rtiles = (nv + 63) / 64;
        CALL(s, K_SM120_MXFP8_GEMM_NB8_SK, rtiles * ((count + 15) / 16),
             a_int(nv), a_int(d_dim), a_int(count), a_int(1),
             a_view(s->output_mxfp8_dev, 0, nv * (d_dim / 4)),
             a_view(s->output_mxfp8_dev, nv * d_dim, nv * n_k128),
             a_u32v(d->act_mx, d_dim / 4, (int64_t)count * (d_dim / 4)),
             a_u32v(d->act_sc, n_k128, (int64_t)count * n_k128),
             a_f32v(d->base_logits, 0, (int64_t)count * nv));
    } else if (s->dp4a_q8_ready && s->k_tc_bf16_to_q8_1 && s->k_tc_q8_gemm_dp4a_nb16_sk &&
               s->gguf.output.type == INK_GGML_Q8_0 && count >= 1 && count <= 15) {
        int64_t blocks = d_dim / 32;
        int64_t lrows = (int64_t)(s->gguf.output.nbytes / (uint64_t)(blocks * 34));
        int64_t rtiles = (nv + 31) / 32;
        PcArg qargs[5] = {
            a_int(d_dim), a_int(d_dim / 2),
            a_u32v(d->x_bf16, 0, B * (d_dim / 2)),
            a_u32v(s->x_bf16, 0, (int64_t)count * (d_dim / 4)),
            a_u16v(s->x_act_sc, 0, (int64_t)count * blocks),
        };
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_bf16_to_q8_1, count, 256, qargs, 5, s->stream, 1)
            : pc_launch_groups(s->k_tc_bf16_to_q8_1, count, 256, qargs, 5, s->stream);
        if (st != PC_OK) return 1;
        PcArg gargs[10] = {
            a_int(nv), a_int(lrows), a_int(d_dim), a_int(count), a_int(1),
            a_view(s->output_dev, 0, lrows * blocks * 8),
            a_view(s->output_dev, lrows * blocks * 32, lrows * blocks),
            a_u32v(s->x_bf16, 0, (int64_t)count * (d_dim / 4)),
            a_u16v(s->x_act_sc, 0, (int64_t)count * blocks),
            a_f32v(d->base_logits, 0, (int64_t)count * nv),
        };
        int64_t grid_dp4a = ((count + 7) / 8) * rtiles;
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_q8_gemm_dp4a_nb16_sk, grid_dp4a, 64, gargs, 10, s->stream, 1)
            : pc_launch_groups(s->k_tc_q8_gemm_dp4a_nb16_sk, grid_dp4a, 64, gargs, 10, s->stream);
        if (st != PC_OK) return 1;
    } else if (s->gguf.output.type == INK_GGML_Q8_0) {
        if (dispatch_q8_mma(s, &s->gguf.output, count, nv, d_dim, 0, d->x_bf16, d_dim / 2, d->base_logits, 0) != 0) return 1;
    } else {
        CALL(s, K_RMSNORM, count, a_int(d_dim), a_int(1), a_f32(1e-6f),
             a_f32v(d->res, d_dim, (int64_t)count * d_dim), a_tensor_f32(s, &s->gguf.out_norm),
             a_f32v(d->tmp_f32, 0, (int64_t)count * d_dim));
        if (dispatch_mv(s, &s->gguf.output, count, nv, d_dim, 0, d->tmp_f32, 0, d->base_logits, 0) != 0) return 1;
    }

    int ref_cnt = (count <= 7) ? count : ((count <= 11) ? 5 : 0);
    if (ref_cnt > 0 && d->df_has_ref && s->k_tc_dflash_refiner_ctx_prep) {
        PcArg ca[8] = {
            a_int(ref_cnt), a_int(d_dim), a_int(is_mx),
            a_u16v(d->x_bf16, 0, B * d_dim), a_u16v(d->f_rnn_bf16, 0, d_dim),
            a_u16v(d->markov_in_bf16, 0, (int64_t)ref_cnt * 2 * d_dim),
            a_u32v(d->act_mx, 0, (int64_t)ref_cnt * ((2 * d_dim) >> 2)),
            a_u32v(d->act_sc, 0, (int64_t)ref_cnt * ((2 * d_dim) >> 7)),
        };
        st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_refiner_ctx_prep, ref_cnt, 128, ca, 8, s->stream, 1)
            : pc_launch_groups(s->k_tc_dflash_refiner_ctx_prep, ref_cnt, 128, ca, 8, s->stream);
        if (st != PC_OK) return 1;
        if (dflash_mm(s, d->rnn_ctx_q, d->rnn_ctx_d, 768, 2 * d_dim, ref_cnt, d->markov_in_bf16, d->act_mx, d->act_sc, d->rnn_ctx, 0) != 0) return 1;
    }

    if (d->df_has_ref && s->gguf.output.type == INK_GGML_Q8_0 &&
        s->k_tc_dflash_gru_step && s->k_tc_dspark_fold_topk3_s1 && s->k_tc_dflash_logits_s2) {
        const int64_t n_ch = 188;
        for (int step = 0; step < ref_cnt; step++) {
            PcBuffer st_in  = (step & 1) ? d->rnn_state  : d->rnn_state2;
            PcBuffer st_out = (step & 1) ? d->rnn_state2 : d->rnn_state;
            PcArg ga[13] = {
                a_int(step), a_int(0), a_int(nv),
                a_u32v(d->dev_meta, 0, 24), a_u32v(d->draft_toks, 0, 16), a_u32v(d->tree_toks, 0, 48),
                a_u16v(d->prev_cb_bf16, 0, nv * 256), a_u16v(d->rnn_w_step, 0, 768 * 512),
                a_f32v(d->rnn_ctx, 0, (int64_t)ref_cnt * 768), a_u16v(d->mh_rnn_bias, 0, 768),
                a_f32v(st_in, 0, 256), a_f32v(st_out, 0, 256), a_f32v(d->rnn_latent, 0, 256),
            };
            PcArg s1a[11] = {
                a_int(nv), a_int(step), a_f32(hp->logit_softcap),
                a_view(d->fold_q, 0, nv * 8 * 4), a_view(d->fold_d, 0, nv * 8),
                a_f32v(d->rnn_latent, 0, 256),
                a_f32v(d->base_logits, 0, (int64_t)count * nv), a_f32v(d->fold_b, 0, nv),
                a_f32v(d->s1_m, 0, n_ch * 3), a_u32v(d->s1_i, 0, n_ch * 3), a_f32v(d->s1_s, 0, n_ch),
            };
            PcArg s2a[11] = {
                a_int(n_ch), a_int(step), a_int(step), a_u32v(d->dev_meta, 0, 24),
                a_f32v(d->s1_m, 0, n_ch * 3), a_u32v(d->s1_i, 0, n_ch * 3), a_f32v(d->s1_s, 0, n_ch),
                a_u32v(d->draft_toks, 0, 16), a_f32v(d->draft_probs, 0, 16),
                a_u32v(d->tree_toks, 0, 48), a_f32v(d->tree_probs, 0, 48),
            };
            PcStatus st0 = s->use_sm120_pdl ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_gru_step, 1, 256, ga, 13, s->stream, 1)
                                            : pc_launch_groups(s->k_tc_dflash_gru_step, 1, 256, ga, 13, s->stream);
            PcStatus st1 = (st0 == PC_OK) ? (s->use_sm120_pdl ? ps_cuda_launch_groups_pdl(s->k_tc_dspark_fold_topk3_s1, n_ch, 256, s1a, 11, s->stream, 1)
                                                              : pc_launch_groups(s->k_tc_dspark_fold_topk3_s1, n_ch, 256, s1a, 11, s->stream)) : st0;
            PcStatus st2 = (st1 == PC_OK) ? (s->use_sm120_pdl ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_logits_s2, 1, 256, s2a, 11, s->stream, 1)
                                                              : pc_launch_groups(s->k_tc_dflash_logits_s2, 1, 256, s2a, 11, s->stream)) : st1;
            if (st2 != PC_OK) return 1;
        }
        if (count > ref_cnt) {
            int tail_cnt = count - ref_cnt;
            PcArg tt1[8] = {
                a_int(nv), a_int(d->df_has_ref), a_f32(hp->logit_softcap),
                a_f32v(d->base_logits, (int64_t)ref_cnt * nv, (int64_t)tail_cnt * nv), a_f32v(d->fold_b, 0, nv),
                a_f32v(d->s1_m, 0, (int64_t)tail_cnt * 1024), a_u32v(d->s1_i, 0, (int64_t)tail_cnt * 1024),
                a_f32v(d->s1_s, 0, (int64_t)tail_cnt * 128),
            };
            st = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_topk_s1, (int64_t)tail_cnt * 64, 256, tt1, 8, s->stream, 1)
                : pc_launch_groups(s->k_tc_dflash_topk_s1, (int64_t)tail_cnt * 64, 256, tt1, 8, s->stream);
            if (st != PC_OK) return 1;
            PcArg trc[16] = {
                a_int(((int64_t)ref_cnt << 8) | tail_cnt), a_int(nv | (1LL << 30)), a_f32(hp->logit_softcap),
                a_u32v(d->dev_meta, 0, 24),
                a_f32v(d->s1_m, 0, (int64_t)tail_cnt * 1024), a_u32v(d->s1_i, 0, (int64_t)tail_cnt * 1024), a_f32v(d->s1_s, 0, (int64_t)tail_cnt * 128),
                a_u16v(d->small_buf, 0, 256), a_u16v(d->rnn_w_step, 0, 768 * 512),
                a_f32v(d->rnn_ctx, 0, (int64_t)count * 768), a_u16v(d->mh_rnn_bias, 0, 768),
                a_u16v(d->small_buf, 0, 256),
                a_u32v(d->draft_toks, 0, 16), a_f32v(d->draft_probs, 0, 16),
                a_u32v(d->tree_toks, 0, 48), a_f32v(d->tree_probs, 0, 48),
            };
            st = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_refiner_chain, 1, 256, trc, 16, s->stream, 1)
                : pc_launch_groups(s->k_tc_dflash_refiner_chain, 1, 256, trc, 16, s->stream);
            if (st != PC_OK) return 1;
        }
        return 0;
    }

    PcArg t1a[8] = {
        a_int(nv), a_int(d->df_has_ref), a_f32(hp->logit_softcap),
        a_f32v(d->base_logits, 0, (int64_t)count * nv), a_f32v(d->fold_b, 0, nv),
        a_f32v(d->s1_m, 0, (int64_t)count * 1024), a_u32v(d->s1_i, 0, (int64_t)count * 1024),
        a_f32v(d->s1_s, 0, (int64_t)count * 128),
    };
    st = s->use_sm120_pdl
        ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_topk_s1, (int64_t)count * 64, 256, t1a, 8, s->stream, 1)
        : pc_launch_groups(s->k_tc_dflash_topk_s1, (int64_t)count * 64, 256, t1a, 8, s->stream);
    if (st != PC_OK) return 1;

    PcBuffer pcb = d->df_has_ref ? d->prev_cb_bf16 : d->small_buf;
    PcBuffer fwb = d->df_has_ref ? d->fold_w_bf16  : d->small_buf;
    int64_t pcb_len = d->df_has_ref ? (nv * 256) : 256;
    PcArg rca[16] = {
        a_int(count), a_int(nv), a_f32(hp->logit_softcap),
        a_u32v(d->dev_meta, 0, 24),
        a_f32v(d->s1_m, 0, (int64_t)count * 1024), a_u32v(d->s1_i, 0, (int64_t)count * 1024), a_f32v(d->s1_s, 0, (int64_t)count * 128),
        a_u16v(pcb, 0, pcb_len), a_u16v(d->rnn_w_step, 0, 768 * 512),
        a_f32v(d->rnn_ctx, 0, (int64_t)count * 768), a_u16v(d->mh_rnn_bias, 0, 768),
        a_u16v(fwb, 0, pcb_len),
        a_u32v(d->draft_toks, 0, 16), a_f32v(d->draft_probs, 0, 16),
        a_u32v(d->tree_toks, 0, 48), a_f32v(d->tree_probs, 0, 48),
    };
    st = s->use_sm120_pdl
        ? ps_cuda_launch_groups_pdl(s->k_tc_dflash_refiner_chain, 1, 256, rca, 16, s->stream, 1)
        : pc_launch_groups(s->k_tc_dflash_refiner_chain, 1, 256, rca, 16, s->stream);
    return (st == PC_OK) ? 0 : 1;
}

static int ink_dflash_draft(InkSession *s, const coax_t_InklingDFlashHybridPlan *plan, int count,
                            int32_t *out_toks, float *out_probs) {
    CudaDspark *d = &s->dspark;
    if (!d->ready || !d->is_dflash || count < 1 || count > 15) return 1;
    if (d->pos + d->pending_got != s->pos || s->pos < 1) return 1;
    double began = pc_seconds();
    if (d->pending_got > 0 && ink_dspark_flush_pending(s) != 0) return 1;
    if (d->pos != s->pos) return 1;

    int clamped = (int)plan->clamped_ngram_count;
    if (upload_embd_rows_batch(s, plan->input_tokens.e, clamped + 1) != 0) return 1;
    uint32_t meta_stk[24] = {0};
    uint32_t *pm = s->dma ? s->dma->dflash_meta : meta_stk;
    pm[0] = (uint32_t)d->pos;
    pm[1] = plan->clamped_slot_mask;
    pm[2] = (uint32_t)clamped;
    pm[3] = (uint32_t)d->df_has_ref;
    for (int j = 0; j < 16; j++) pm[4 + j] = (j <= clamped) ? (uint32_t)plan->input_tokens.e[j] : 0u;
    if (pc_upload(d->dev_meta, pm, 20 * 4, s->stream) != PC_OK) return 1;

    if (!s->no_graph && !s->profile) {
        if (!d->draft_graph[count]) {
            int64_t nv_w = s->gguf.hp.n_vocab_unpadded > 0 ? s->gguf.hp.n_vocab_unpadded : s->gguf.hp.n_vocab;
            size_t fold_win = ((size_t)nv_w * 8u * 18u + 511u) & ~(size_t)511u;
            if (d->df_has_ref && d->fold_q && fold_win <= (40ULL << 20)) {
                ink_cuda_set_stream_l2_window(s, d->fold_q, fold_win, INK_CU_ACCESS_PROPERTY_STREAMING);
            }
            if (pc_capture_begin(s->stream) != PC_OK) return 1;
            s->capturing = 1;
            if (enqueue_dflash_draft_body(s, count) != 0) {
                PcGraph tmp = NULL; pc_capture_end(s->stream, &tmp); if (tmp) pc_graph_free(tmp);
                s->capturing = 0;
                if (s->l2_pinned_bytes > 0) ink_cuda_set_stream_l2_window(s, s->weights, (size_t)s->l2_pinned_bytes, INK_CU_ACCESS_PROPERTY_NORMAL);
                return 1;
            }
            s->capturing = 0;
            int cap_rc = (pc_capture_end(s->stream, &d->draft_graph[count]) != PC_OK) ? 1 : 0;
            if (s->l2_pinned_bytes > 0) ink_cuda_set_stream_l2_window(s, s->weights, (size_t)s->l2_pinned_bytes, INK_CU_ACCESS_PROPERTY_NORMAL);
            if (cap_rc != 0) return 1;
            began = pc_seconds();
        }
        if (pc_replay(d->draft_graph[count], s->stream) != PC_OK) return 1;
    } else {
        if (enqueue_dflash_draft_body(s, count) != 0) return 1;
    }

    uint8_t pkt_stk[1024];
    uint8_t *pkt = s->dma ? s->dma->dflash_out_pkt : pkt_stk;
    if (pc_download(pkt, d->draft_toks, 1024, s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) return 1;
    const uint32_t *h_toks = (const uint32_t *)(const void *)(pkt + 0);
    const float    *h_probs = (const float *)(const void *)(pkt + 256);
    const uint32_t *h_ttoks = (const uint32_t *)(const void *)(pkt + 512);
    const float    *h_tprobs = (const float *)(const void *)(pkt + 768);
    double dt = pc_seconds() - began;
    s->total_gpu_seconds += dt; d->draft_gpu_s += dt; d->last_draft_s = dt;
    for (int i = 0; i < count; i++) { out_toks[i] = (int32_t)h_toks[i + 1]; out_probs[i] = h_probs[i]; }
    for (int i = 0; i < 48; i++) { d->last_tree_toks[i] = (int32_t)h_ttoks[i]; d->last_tree_probs[i] = h_tprobs[i]; }
    d->has_tree_cands = 1;
    return 0;
}

int ink_open(const char *gguf_path, const char *kernel_path, int max_ctx, InkSession **out, char *err, size_t err_bytes) {
    return ink_open_lora(gguf_path, kernel_path, NULL, max_ctx, 0, out, err, err_bytes);
}

int ink_open_ex(const char *gguf_path, const char *kernel_path, int max_ctx,
                int loop_count_override, InkSession **out, char *err, size_t err_bytes) {
    return ink_open_lora(gguf_path, kernel_path, NULL, max_ctx, loop_count_override, out, err, err_bytes);
}

static void abort_capture(InkSession *s);
static int enqueue_body_ex(InkSession *s, int64_t np, int compute_logits, int active_loops);

int ink_open_lora(const char *gguf_path, const char *kernel_path, const char *lora_path, int max_ctx,
                  int loop_count_override, InkSession **out, char *err, size_t err_bytes) {
    *out = NULL;
    InkSession *s = (InkSession *)calloc(1, sizeof *s);
    if (!s) { snprintf(err, err_bytes, "out of memory"); return 1; }

    int is_sf_overlay = (lora_path && lora_path[0] && ink_file_is_safetensors(lora_path));
    if (ink_gguf_open_ex(gguf_path, is_sf_overlay, &s->gguf, err, err_bytes) != 0) { free(s); return 1; }
    InkHParams *hp = &s->gguf.hp;
    float *ablate_host = NULL;
    if (is_sf_overlay) {
        if (ink_gguf_apply_safetensors_attn_overlay(&s->gguf, lora_path, &s->lora.fp, err, err_bytes) != 0) {
            ink_close(s); return 1;
        }
    } else if (lora_path && lora_path[0]) {
        if (ink_lora_open(lora_path, &s->lora, err, err_bytes) != 0) {
            ink_close(s); return 1;
        }
        size_t ab_elems = (size_t)(1 + hp->n_phys) * (size_t)hp->n_embd;
        ablate_host = (float *)calloc(ab_elems, sizeof(float));
        if (!ablate_host) {
            snprintf(err, err_bytes, "out of memory allocating ablation directions");
            ink_close(s); return 1;
        }
        if (ink_lora_extract_ablate(&s->lora, (int)hp->n_phys, (int)hp->n_embd, (int)hp->n_expert, ablate_host,
                                    &s->ablate_has_emb, s->ablate_has_layer, err, err_bytes) != 0) {
            free(ablate_host);
            ink_close(s); return 1;
        }
        s->has_ablate = s->ablate_has_emb ? 1 : 0;
        for (int ip = 0; ip < hp->n_phys && ip < 32; ip++) {
            if (s->ablate_has_layer[ip]) s->has_ablate = 1;
        }
        if (s->ablate_has_emb) {
            s->ablate_emb_dir = (float *)malloc((size_t)hp->n_embd * sizeof(float));
            if (!s->ablate_emb_dir) {
                snprintf(err, err_bytes, "out of memory allocating embedding ablation vector");
                free(ablate_host);
                ink_close(s); return 1;
            }
            memcpy(s->ablate_emb_dir, ablate_host, (size_t)hp->n_embd * sizeof(float));
        }
        s->lora_loaded = 1;
        s->active_lora_scale = 1.0f;
        const char *sl = strrchr(lora_path, '/');
        snprintf(s->active_lora_id, sizeof s->active_lora_id, "%s", sl ? (sl + 1) : lora_path);
        snprintf(s->active_lora_path, sizeof s->active_lora_path, "%s", lora_path);
    }
    ps_cuda_graph_bucket_init(&s->slot_graph_bucket);
    s->embd_is_f32 = (s->gguf.tok_embd.type != INK_GGML_Q8_0 || s->ablate_has_emb) ? 1 : 0;
    if (loop_count_override < 0 || loop_count_override > 16) {
        snprintf(err, err_bytes, "invalid loop_count_override %d (expected 0 or 1..16)", loop_count_override);
        ink_close(s); return 1;
    }
    if (loop_count_override > 0) {
        hp->loop_count = loop_count_override;
        hp->n_slot = hp->n_phys + (hp->loop_count > 1 ? (hp->loop_count - 1) * (hp->loop_end - hp->loop_start) : 0);
    }
    if (max_ctx <= 0) max_ctx = 4096;
    if (max_ctx > 32768) max_ctx = 32768;
    s->max_ctx = max_ctx;
    s->n_slots = (int)(hp->n_phys + (hp->loop_count - 1) * (hp->loop_end - hp->loop_start));
    if (s->n_slots > INK_MAX_SLOTS || hp->n_phys > 32) {
        snprintf(err, err_bytes, "%d logical layers over %lld physical ones is more than this engine holds", s->n_slots, (long long)hp->n_phys);
        ink_close(s); return 1;
    }
    if (hp->n_expert > INK_MAX_EXPERTS || hp->n_expert_used > 16 || hp->n_expert_used > INK_MIN_EXPERT_SLOTS / 2) {
        snprintf(err, err_bytes, "%lld experts with %lld used is more than this engine holds", (long long)hp->n_expert, (long long)hp->n_expert_used);
        ink_close(s); return 1;
    }
    s->profile = getenv("INK_PROFILE") != NULL;
    if (hp->n_embd > 2304) {
        snprintf(err, err_bytes, "this engine handles a width of at most 2304, not %lld", (long long)hp->n_embd);
        ink_close(s); return 1;
    }
    if (hp->n_expert > 128 || hp->n_expert_used > 16) {
        snprintf(err, err_bytes, "this engine routes among at most 128 experts and 16 chosen, not %lld and %lld",
                 (long long)hp->n_expert, (long long)hp->n_expert_used);
        ink_close(s); return 1;
    }
    if (hp->gate_rank != 64) {
        snprintf(err, err_bytes, "this engine handles a recurrence gate of rank 64, not %lld", (long long)hp->gate_rank);
        ink_close(s); return 1;
    }
    s->oracle_q8 = getenv("INK_ORACLE_Q8") != NULL;
    s->no_tables = getenv("INK_NO_TABLES") != NULL;
    s->no_mma    = getenv("INK_NO_MMA") != NULL;
    s->no_graph  = getenv("INK_NO_GRAPH") != NULL;

    PcDeviceInfo info;
    PcStatus opened = pc_open(&info);
    if (opened != PC_OK) {
        snprintf(err, err_bytes, opened == PC_ABSENT ? "no NVIDIA GPU: %s" : "CUDA: %s", pc_log());
        ink_close(s); return 1;
    }
    s->device_open = 1;
    if (pc_stream(&s->stream) != PC_OK) { snprintf(err, err_bytes, "CUDA stream: %s", pc_log()); free(ablate_host); ink_close(s); return 1; }

    /* ---- Compile kernels upfront so sm_120a MXFP8/NVFP4 availability guides the memory plan. ---- */
    {
        size_t src_len = 0;
        char *src = read_entire_file(kernel_path, &src_len);
        if (!src) {
            snprintf(err, err_bytes, "cannot read kernel source %s", kernel_path);
            free(ablate_host);
            ink_close(s); return 1;
        }
        double compile_s = 0.0;
        PcStatus cs = pc_compile_bytes(src, src_len, "inkling", &s->module, &compile_s);
        free(src);
        if (cs != PC_OK) {
            snprintf(err, err_bytes, "compile %s: %s", kernel_path, pc_log());
            free(ablate_host);
            ink_close(s); return 1;
        }
        for (int k = 0; k < K_COUNT; k++) {
            if (pc_kernel(s->module, k_names[k], &s->kernels[k]) != PC_OK) {
                snprintf(err, err_bytes, "kernel %s: %s", k_names[k], pc_log());
                free(ablate_host);
                ink_close(s); return 1;
            }
        }
        const char *ink_pdl_env = getenv("INK_SM120_PDL");
        s->use_sm120_pdl = (info.major >= 9 && !(ink_pdl_env && atoi(ink_pdl_env) == 0) && ps_cuda_pdl_available()) ? 1 : 0;
        s->slot_graph_bucket.pdl_enabled = s->use_sm120_pdl;
        (void)pc_kernel(s->module, "ink_sm120_nvfp4_quant_act_16", &s->k_sm120_nvfp4_quant);
        (void)pc_kernel(s->module, "ink_sm120_mxfp8_quant_act_32", &s->k_sm120_mxfp8_quant);
        (void)pc_kernel(s->module, "ink_sm120_nvfp4_gemm_32", &s->k_sm120_nvfp4_gemm_32);
        (void)pc_kernel(s->module, "ink_sm120_mxfp8_gemm_32", &s->k_sm120_mxfp8_gemm_32);
        (void)pc_kernel(s->module, "ink_sm120_fa4_gqa", &s->k_sm120_fa4_gqa);
        if (info.major >= 8) {
            PcKernel kw = NULL;
            if (pc_kernel(s->module, "ink_tc_wb_moe_dedup_128", &kw) == PC_OK && kw) {
                s->kernels[K_WB_MOE_DEDUP_128] = kw;
            }
            (void)pc_kernel(s->module, "ink_tc_ctrl_sk_reduce_bf16", &s->k_tc_ctrl_sk_reduce_bf16);
            (void)pc_kernel(s->module, "ink_tc_dvr_f32_nb16", &s->k_tc_dvr_f32_nb16);
            (void)pc_kernel(s->module, "ink_tc_ctrl_gate_nb16_sk", &s->k_tc_ctrl_gate_nb16_sk);
            (void)pc_kernel(s->module, "ink_tc_ctrl_out_mma", &s->k_tc_ctrl_out_mma);
            (void)pc_kernel(s->module, "ink_tc_copy_f32", &s->k_tc_copy_f32);
            (void)pc_kernel(s->module, "ink_tc_attn_post_nb16", &s->k_tc_attn_post_nb16);
            if (getenv("INK_NO_RC10C") == NULL) {
                (void)pc_kernel(s->module, "ink_tc_sk_reduce_dot_nb32", &s->k_tc_sk_reduce_dot_nb32);
                (void)pc_kernel(s->module, "ink_tc_attn_post_ablate_nb32", &s->k_tc_attn_post_ablate_nb32);
            }
            (void)pc_kernel(s->module, "ink_tc_moe_reduce_post_nb16", &s->k_tc_moe_reduce_post_nb16);
            (void)pc_kernel(s->module, "ink_tc_spec_argmax_s1", &s->k_tc_spec_argmax_s1);
            (void)pc_kernel(s->module, "ink_tc_spec_argmax_s2", &s->k_tc_spec_argmax_s2);
            (void)pc_kernel(s->module, "ink_tc_router_wb_dedup_128", &s->k_tc_router_wb_dedup_128);
            (void)pc_kernel(s->module, "ink_tc_mix_ctrl_rms", &s->k_tc_mix_ctrl_rms);
            (void)pc_kernel(s->module, "ink_tc_pass_boundary_copy", &s->k_tc_pass_boundary_copy);
            (void)pc_kernel(s->module, "ink_tc_softcap_spec_argmax_s1", &s->k_tc_softcap_spec_argmax_s1);
            (void)pc_kernel(s->module, "ink_tc_ctrl_gate_bf16w_nb16_sk", &s->k_tc_ctrl_gate_bf16w_nb16_sk);
            (void)pc_kernel(s->module, "ink_tc_ctrl_out_bf16w_mma", &s->k_tc_ctrl_out_bf16w_mma);
            (void)pc_kernel(s->module, "ink_tc_mix_msg_attn_ctrl_rms", &s->k_tc_mix_msg_attn_ctrl_rms);
            (void)pc_kernel(s->module, "ink_tc_kv_nb32", &s->k_tc_kv_nb32);
            (void)pc_kernel(s->module, "ink_tc_conv_rewind_all_32", &s->k_tc_conv_rewind_all_32);
            (void)pc_kernel(s->module, "ink_tc_mix_rmsn_q8_1", &s->k_tc_mix_rmsn_q8_1);
            (void)pc_kernel(s->module, "ink_tc_rmsn_q8_1", &s->k_tc_rmsn_q8_1);
            (void)pc_kernel(s->module, "ink_tc_attn_sk_reduce_q8_1", &s->k_tc_attn_sk_reduce_q8_1);
            (void)pc_kernel(s->module, "ink_tc_q8_proj_dp4a_nb16", &s->k_tc_q8_proj_dp4a_nb16);
            (void)pc_kernel(s->module, "ink_tc_q8_gemm_dp4a_nb16_sk", &s->k_tc_q8_gemm_dp4a_nb16_sk);
            (void)pc_kernel(s->module, "ink_tc_moe_gu_situ_dp4a_nb16", &s->k_tc_moe_gu_situ_dp4a_nb16);
            (void)pc_kernel(s->module, "ink_tc_moe_dn_dp4a_nb16", &s->k_tc_moe_dn_dp4a_nb16);
            (void)pc_kernel(s->module, "ink_tc_bf16_to_q8_1", &s->k_tc_bf16_to_q8_1);
            if (getenv("INK_NO_RC10C") == NULL) {
                (void)pc_kernel(s->module, "ink_tc_attn_gqa3_sk", &s->k_tc_attn_gqa3_sk);
                (void)pc_kernel(s->module, "ink_tc_softcap_top2_s1", &s->k_tc_softcap_top2_s1);
                (void)pc_kernel(s->module, "ink_tc_top2_s2", &s->k_tc_top2_s2);
            }
            (void)pc_kernel(s->module, "ink_tc_tree_conv_commit_32", &s->k_tc_tree_conv_commit_32);
            (void)pc_kernel(s->module, "ink_tc_tree_kv_compact_all", &s->k_tc_tree_kv_compact_all);
            (void)pc_kernel(s->module, "ink_tc_tree_taps_compact", &s->k_tc_tree_taps_compact);
            (void)pc_kernel(s->module, "ink_tc_dspark_markov_step", &s->k_tc_dspark_markov_step);
            (void)pc_kernel(s->module, "ink_tc_dspark_fold_topk3_s1", &s->k_tc_dspark_fold_topk3_s1);
            (void)pc_kernel(s->module, "ink_tc_dspark_logits_topk3_s2", &s->k_tc_dspark_logits_topk3_s2);
            (void)pc_kernel(s->module, "ink_tc_dflash_taps_unit_norm", &s->k_tc_dflash_taps_unit_norm);
            (void)pc_kernel(s->module, "ink_tc_dflash_rmsn_act", &s->k_tc_dflash_rmsn_act);
            (void)pc_kernel(s->module, "ink_tc_dflash_mix4_rmsn_act", &s->k_tc_dflash_mix4_rmsn_act);
            (void)pc_kernel(s->module, "ink_tc_dflash_kv_absorb_nl", &s->k_tc_dflash_kv_absorb_nl);
            (void)pc_kernel(s->module, "ink_tc_dflash_block_prep_nb16", &s->k_tc_dflash_block_prep_nb16);
            (void)pc_kernel(s->module, "ink_tc_dflash_qkv_rope_nb16", &s->k_tc_dflash_qkv_rope_nb16);
            (void)pc_kernel(s->module, "ink_tc_dflash_attn_sk_nb16", &s->k_tc_dflash_attn_sk_nb16);
            (void)pc_kernel(s->module, "ink_tc_dflash_attn_reduce_nb16", &s->k_tc_dflash_attn_reduce_nb16);
            (void)pc_kernel(s->module, "ink_tc_dflash_silu_act_nb16", &s->k_tc_dflash_silu_act_nb16);
            (void)pc_kernel(s->module, "ink_tc_dflash_add_res", &s->k_tc_dflash_add_res);
            (void)pc_kernel(s->module, "ink_tc_dflash_refiner_ctx_prep", &s->k_tc_dflash_refiner_ctx_prep);
            (void)pc_kernel(s->module, "ink_tc_dflash_topk_s1", &s->k_tc_dflash_topk_s1);
            (void)pc_kernel(s->module, "ink_tc_dflash_refiner_chain", &s->k_tc_dflash_refiner_chain);
            (void)pc_kernel(s->module, "ink_tc_dflash_gru_step", &s->k_tc_dflash_gru_step);
            (void)pc_kernel(s->module, "ink_tc_dflash_logits_s2", &s->k_tc_dflash_logits_s2);
            (void)pc_kernel(s->module, "ink_tc120_bf16_to_mxfp8_swz16", &s->k_tc120_bf16_to_mxfp8_swz16);
            (void)pc_kernel(s->module, "ink_tc_f32t_to_bf16_row", &s->k_tc_f32t_to_bf16_row);
            if (getenv("INK_NO_DP4A") == NULL && !s->oracle_q8 && !s->no_mma && !s->no_tables &&
                s->k_tc_mix_rmsn_q8_1 && s->k_tc_rmsn_q8_1 && s->k_tc_attn_sk_reduce_q8_1 &&
                s->k_tc_q8_proj_dp4a_nb16 && s->k_tc_q8_gemm_dp4a_nb16_sk &&
                s->k_tc_moe_gu_situ_dp4a_nb16 && s->k_tc_moe_dn_dp4a_nb16) {
                s->dp4a_q8_ready = 1;
            }
            if (getenv("INK_NO_DP4A") == NULL && !s->oracle_q8) {
                PcKernel ka = NULL;
                if (pc_kernel(s->module, "ink_tc_attn_online_sk", &ka) == PC_OK && ka) {
                    s->kernels[K_ATTN_ONLINE_SK] = ka;
                }
                (void)pc_kernel(s->module, "ink_tc_attn_online_q8_1", &s->k_tc_attn_online_q8_1);
                (void)pc_kernel(s->module, "ink_tc_router_par_128", &s->k_tc_router_par_128);
                (void)pc_kernel(s->module, "ink_tc_moe_dedup_128", &s->k_tc_moe_dedup_128);
                (void)pc_kernel(s->module, "ink_tc_attn_post_par", &s->k_tc_attn_post_par);
                (void)pc_kernel(s->module, "ink_tc_moe_reduce_post_par", &s->k_tc_moe_reduce_post_par);
                (void)pc_kernel(s->module, "ink_tc_moe_gu_situ_s8mma_nb16", &s->k_tc_moe_gu_situ_s8mma_nb16);
                (void)pc_kernel(s->module, "ink_tc_moe_dn_s8mma_nb16", &s->k_tc_moe_dn_s8mma_nb16);
                (void)pc_kernel(s->module, "ink_tc_q8_proj_s8mma_nb16", &s->k_tc_q8_proj_s8mma_nb16);
                (void)pc_kernel(s->module, "ink_tc_q8_gemm_s8mma_nb16", &s->k_tc_q8_gemm_s8mma_nb16);
                s->s8mma_min_np = 33;
                s->s8mma_moe_min_np = 33;
                {
                    const char *e1 = getenv("INK_S8MMA_MIN_NP");
                    if (e1 && *e1) { int v = atoi(e1); if (v >= 1 && v <= 257) s->s8mma_min_np = v; }
                    const char *e2 = getenv("INK_S8MMA_MOE_MIN_NP");
                    if (e2 && *e2) { int v = atoi(e2); if (v >= 1 && v <= 257) s->s8mma_moe_min_np = v; }
                }
            }
            (void)pc_kernel(s->module, "ink_tc_coop_dspark_markov_chain", &s->k_tc_coop_dspark_markov_chain);
            if (s->k_tc_coop_dspark_markov_chain && env_on("INK_COOP")) {
                int mc = pc_max_coop_groups(s->k_tc_coop_dspark_markov_chain, 128);
                if (mc > 256) mc = 256;
                if (mc >= 32) s->coop_dspark_ctas = mc;
            }
        }
        if (info.major >= 12) {
            PcKernel k1 = NULL, k2 = NULL, k3 = NULL, k4 = NULL, k5 = NULL, k6 = NULL, k7 = NULL;
            if (pc_kernel(s->module, "ink_tc120_rmsn_mxfp8_act32", &k1) == PC_OK && k1 &&
                pc_kernel(s->module, "ink_tc120_rmsn_nvfp4_act16", &k2) == PC_OK && k2 &&
                pc_kernel(s->module, "ink_tc120_mxfp8_proj_nb8_sk", &k3) == PC_OK && k3 &&
                pc_kernel(s->module, "ink_tc120_mxfp8_gemm_nb8_sk", &k4) == PC_OK && k4 &&
                pc_kernel(s->module, "ink_tc120_nvfp4_moe_gu_nb8", &k5) == PC_OK && k5 &&
                pc_kernel(s->module, "ink_tc120_situ_nvfp4_pack", &k6) == PC_OK && k6 &&
                pc_kernel(s->module, "ink_tc120_nvfp4_moe_dn_nb8", &k7) == PC_OK && k7 &&
                s->k_sm120_mxfp8_quant != NULL) {
                s->kernels[K_RMSN_MXFP8]            = k1;
                s->kernels[K_RMSN_NVFP4]            = k2;
                s->kernels[K_SM120_MXFP8_PROJ_NB8_SK] = k3;
                s->kernels[K_SM120_MXFP8_GEMM_NB8_SK] = k4;
                s->kernels[K_SM120_NVFP4_MOE_GU_NB8]  = k5;
                s->kernels[K_MOE_SITU_NVFP4_PACK]     = k6;
                s->kernels[K_SM120_NVFP4_MOE_DN_NB8]  = k7;
                s->sm120_tc_ready = 1;
                (void)pc_kernel(s->module, "ink_tc120_attn_sk_reduce_mxfp8", &s->k_tc120_attn_sk_reduce_mxfp8);
                (void)pc_kernel(s->module, "ink_tc120_mix_rmsn_mxfp8", &s->k_tc120_mix_rmsn_mxfp8);
                (void)pc_kernel(s->module, "ink_tc120_mix_rmsn_nvfp4", &s->k_tc120_mix_rmsn_nvfp4);
                if (getenv("INK_NO_RC10C") == NULL) {
                    (void)pc_kernel(s->module, "ink_tc120_nvfp4_moe_gu_situ_32_nb16", &s->k_tc120_nvfp4_moe_gu_situ_32_nb16);
                    (void)pc_kernel(s->module, "ink_tc120_nvfp4_moe_dn_32_nb16", &s->k_tc120_nvfp4_moe_dn_32_nb16);
                    (void)pc_kernel(s->module, "ink_tc120_mxfp8_proj_32_nb16", &s->k_tc120_mxfp8_proj_32_nb16);
                    (void)pc_kernel(s->module, "ink_tc120_mxfp8_swizzle_16", &s->k_tc120_mxfp8_swizzle_16);
                    (void)pc_kernel(s->module, "ink_tc120_mxfp8_proj_swz_16_nb16", &s->k_tc120_mxfp8_proj_swz_16_nb16);
                    (void)pc_kernel(s->module, "ink_tc120_mxfp8_gemm_swz_16_sk", &s->k_tc120_mxfp8_gemm_swz_16_sk);
                    (void)pc_kernel(s->module, "ink_tc120_nvfp4_swizzle_16", &s->k_tc120_nvfp4_swizzle_16);
                    (void)pc_kernel(s->module, "ink_tc120_nvfp4_moe_gu_situ_swz_nb16", &s->k_tc120_nvfp4_moe_gu_situ_swz_nb16);
                    (void)pc_kernel(s->module, "ink_tc120_nvfp4_moe_dn_swz_16_nb16", &s->k_tc120_nvfp4_moe_dn_swz_16_nb16);
                    (void)pc_kernel(s->module, "ink_tc120_mxfp8_moe_gu_situ_swz_nb16", &s->k_tc120_mxfp8_moe_gu_situ_swz_nb16);
                    (void)pc_kernel(s->module, "ink_tc120_mxfp8_moe_dn_swz_16_nb16", &s->k_tc120_mxfp8_moe_dn_swz_16_nb16);
                    (void)pc_kernel(s->module, "ink_tc120_attn_post_ffn_prep_b1", &s->k_tc120_attn_post_ffn_prep_b1);
                    (void)pc_kernel(s->module, "ink_tc120_rmsn_mxfp8_pdl", &s->k_tc120_rmsn_mxfp8_pdl);
                    (void)pc_kernel(s->module, "ink_tc120_rmsn_nvfp4_pdl", &s->k_tc120_rmsn_nvfp4_pdl);
                }
                if (env_on("INK_FUSE_GU_SITU"))
                    (void)pc_kernel(s->module, "ink_tc120_nvfp4_moe_gu_situ_nb16", &s->k_tc120_nvfp4_moe_gu_situ_nb16);
                (void)pc_kernel(s->module, "ink_tc120_mxfp8_moe_gu_situ_nb16", &s->k_tc120_mxfp8_moe_gu_situ_nb16);
                (void)pc_kernel(s->module, "ink_tc120_mxfp8_moe_dn_nb16", &s->k_tc120_mxfp8_moe_dn_nb16);
                (void)pc_kernel(s->module, "ink_tc120_coop_attn_qkv_nb16", &s->k_tc120_coop_attn_qkv_nb16);
                (void)pc_kernel(s->module, "ink_tc120_coop_o_moe_nb16", &s->k_tc120_coop_o_moe_nb16);
                if (s->k_tc120_coop_attn_qkv_nb16 && s->k_tc120_coop_o_moe_nb16 && env_on("INK_COOP")) {
                    int m1 = pc_max_coop_groups(s->k_tc120_coop_attn_qkv_nb16, 128);
                    int m2 = pc_max_coop_groups(s->k_tc120_coop_o_moe_nb16, 128);
                    int mc = (m1 < m2) ? m1 : m2;
                    int cap_ctas = info.sms > 0 ? info.sms * 2 : mc;
                    if (mc > cap_ctas) mc = cap_ctas;
                    const char *ce = getenv("INK_COOP_CTAS");
                    if (ce && atoi(ce) > 0 && atoi(ce) <= mc) mc = atoi(ce);
                    if (mc > 0) s->coop_ctas = mc;
                }
            }
        }
    }

    /* ---- The memory plan, before any large allocation. ---- */
    size_t d = (size_t)hp->n_embd;
    size_t n_q = (size_t)hp->n_head * (size_t)hp->head_dim;
    size_t n_kv = (size_t)hp->n_head_kv * (size_t)hp->head_dim;
    size_t resident_bytes = INK_L2_LO_SLOT_BYTES, expert_bytes = 0, smallest_cache = 0;
    s->fast_q4 = (env_on("INK_FAST_Q4") && !s->oracle_q8);
    s->mxfp8_attn_enabled = (s->sm120_tc_ready && !s->fast_q4 && !s->oracle_q8 && !s->no_mma && !s->no_tables &&
                             (d % 128) == 0 && (n_q % 128) == 0 && getenv("INK_NO_SM120_MXFP8") == NULL) ? 1 : 0;
    s->mxfp8_attn_swz     = (s->mxfp8_attn_enabled && s->k_tc120_mxfp8_swizzle_16 &&
                             s->k_tc120_mxfp8_proj_swz_16_nb16 && s->k_tc120_mxfp8_gemm_swz_16_sk &&
                             !s->profile && !env_on("INK_COOP") && getenv("INK_NO_RC10C") == NULL) ? 1 : 0;
    s->nvfp4_moe_enabled  = (s->sm120_tc_ready && !s->oracle_q8 && !s->no_mma && !s->no_tables &&
                             (d % 64) == 0 && (hp->n_ff_exp % 64) == 0 && getenv("INK_NO_SM120_NVFP4") == NULL) ? 1 : 0;
    s->nvfp4_moe_swz      = (s->nvfp4_moe_enabled && s->k_tc120_nvfp4_swizzle_16 &&
                             s->k_tc120_nvfp4_moe_gu_situ_swz_nb16 && s->k_tc120_nvfp4_moe_dn_swz_16_nb16 &&
                             !s->profile && !env_on("INK_COOP") && getenv("INK_NO_RC10C") == NULL) ? 1 : 0;
    int cc_on = ink_detect_cuda_cc_enabled();
    {
        int sm_arch = info.major * 10 + info.minor;
        if (sm_arch < 80) sm_arch = 80;
        if (sm_arch > 200) sm_arch = 200;
        int max_coop = (s->coop_ctas >= 0 && s->coop_ctas <= 2048) ? s->coop_ctas : 0;
        coax_t_InklingRc10cDispatchPlan dplan = inkling_rc10c_dispatch_policy(
            sm_arch, cc_on ? 1 : 0, 1, max_coop, env_on("INK_COOP") ? 1 : 0);
        s->rc10c_exec_mode = (dplan.status == COAX_InklingLoopStatus_ok) ? (int)dplan.exec_mode : 1;
        if (cc_on || s->rc10c_exec_mode != 2) {
            s->coop_ctas = 0;
            s->coop_dspark_ctas = 0;
        }
    }
    s->mxfp8_moe_enabled  = (s->mxfp8_attn_enabled && s->k_tc120_mxfp8_moe_gu_situ_nb16 && s->k_tc120_mxfp8_moe_dn_nb16 &&
                             (d % 128) == 0 && (hp->n_ff_exp % 128) == 0 && getenv("INK_NO_SM120_MXFP8_MOE") == NULL) ? 1 : 0;
    s->mxfp8_moe_swz      = (s->mxfp8_moe_enabled && s->k_tc120_mxfp8_swizzle_16 &&
                             s->k_tc120_mxfp8_moe_gu_situ_swz_nb16 && s->k_tc120_mxfp8_moe_dn_swz_16_nb16 &&
                             !s->profile && s->rc10c_exec_mode != 2 && getenv("INK_NO_RC10C") == NULL) ? 1 : 0;
    fprintf(stderr, "psionic-cuda: rc10c dispatch policy sm_%d%d cc=%d exec_mode=%d pdl=%d mxfp8_swz=%d/%d nvfp4_swz=%d\n",
            info.major, info.minor, cc_on, s->rc10c_exec_mode, s->use_sm120_pdl,
            s->mxfp8_attn_swz, s->mxfp8_moe_swz, s->nvfp4_moe_swz);
    size_t fast_q4_orig_attn = 0, fast_q4_new_attn = 0;
    size_t mxfp8_orig_attn = 0, mxfp8_new_attn = 0;
    for (int ip = 0; ip < hp->n_phys; ip++) {
        const InkLayerTensors *L = &s->gguf.layers[ip];
        const InkTensor *t = (const InkTensor *)L;
        for (int i = 0; i < INK_LAYER_TENSORS; i++) {
            if (!t[i].present || is_expert_tensor(L, &t[i])) continue;
            int force_f32 = is_loop_ctrl_tensor(L, &t[i]);
            uint64_t nb_dev = cuda_dev_tensor_bytes(&t[i], force_f32);
            if (!force_f32 && s->mxfp8_attn_enabled && is_fast_q4_attn_tensor(L, &t[i]) &&
                t[i].type == INK_GGML_Q8_0 && t[i].ndims == 2 &&
                (t[i].dims[0] % 128) == 0 && (t[i].nbytes % 34) == 0) {
                mxfp8_orig_attn += (size_t)t[i].nbytes;
                uint64_t rpad = s->mxfp8_attn_swz ? ((t[i].dims[1] + 15) & ~(uint64_t)15) : t[i].dims[1];
                nb_dev = rpad * (t[i].dims[0] / 32) * 33;
                mxfp8_new_attn += (size_t)nb_dev;
            } else if (!force_f32 && s->fast_q4 && is_fast_q4_attn_tensor(L, &t[i]) &&
                t[i].type == INK_GGML_Q8_0 && t[i].ndims == 2 &&
                (t[i].dims[0] % 32) == 0 && (t[i].nbytes % 34) == 0) {
                fast_q4_orig_attn += (size_t)t[i].nbytes;
                nb_dev = (t[i].nbytes / 34) * 18;
                fast_q4_new_attn += (size_t)nb_dev;
            }
            resident_bytes += (nb_dev + 255) & ~(uint64_t)255;
        }
        ExpertCache *c = &s->experts[ip];
        if (!L->ffn_gate_up_exps.present || !L->ffn_down_exps.present) {
            snprintf(err, err_bytes, "layer %d has no expert tensors", ip);
            free(ablate_host);
            ink_close(s); return 1;
        }
        c->src_gu_bytes = (size_t)(L->ffn_gate_up_exps.nbytes / (uint64_t)hp->n_expert);
        c->src_dn_bytes = (size_t)(L->ffn_down_exps.nbytes / (uint64_t)hp->n_expert);
        if (s->nvfp4_moe_enabled && L->ffn_gate_up_exps.type == INK_GGML_IQ4_NL) {
            c->gu_type = INK_CUDA_TYPE_NVFP4;
            c->gu_bytes = (size_t)(2 * hp->n_ff_exp * (hp->n_embd / 16) * 9);
        } else if (s->mxfp8_moe_enabled && L->ffn_gate_up_exps.type == INK_GGML_Q8_0 && (c->src_gu_bytes % 34) == 0) {
            c->gu_type = INK_CUDA_TYPE_MXFP8;
            c->gu_bytes = (size_t)(2 * hp->n_ff_exp * (hp->n_embd / 32) * 33);
        } else if (L->ffn_gate_up_exps.type == INK_GGML_Q8_0 || L->ffn_gate_up_exps.type == INK_GGML_IQ4_NL) {
            c->gu_type = L->ffn_gate_up_exps.type;
            c->gu_bytes = c->src_gu_bytes;
        } else {
            c->gu_type = INK_GGML_IQ4_NL;
            c->gu_bytes = (size_t)(2 * hp->n_ff_exp * (hp->n_embd / 32) * 18);
        }
        if (s->nvfp4_moe_enabled && L->ffn_down_exps.type == INK_GGML_IQ4_NL) {
            c->dn_type = INK_CUDA_TYPE_NVFP4;
            c->dn_bytes = (size_t)(hp->n_embd * (hp->n_ff_exp / 16) * 9);
        } else if (s->mxfp8_moe_enabled && L->ffn_down_exps.type == INK_GGML_Q8_0 && (c->src_dn_bytes % 34) == 0) {
            c->dn_type = INK_CUDA_TYPE_MXFP8;
            c->dn_bytes = (size_t)(hp->n_embd * (hp->n_ff_exp / 32) * 33);
        } else if (L->ffn_down_exps.type == INK_GGML_Q8_0 || L->ffn_down_exps.type == INK_GGML_IQ4_NL) {
            c->dn_type = L->ffn_down_exps.type;
            c->dn_bytes = c->src_dn_bytes;
        } else {
            c->dn_type = INK_GGML_IQ4_NL;
            c->dn_bytes = (size_t)(hp->n_embd * (hp->n_ff_exp / 32) * 18);
        }
        expert_bytes += (c->gu_bytes + c->dn_bytes) * (size_t)hp->n_expert;
        smallest_cache += (c->gu_bytes + c->dn_bytes) * INK_MIN_EXPERT_SLOTS;
    }
    size_t out_nbytes_dev = (size_t)cuda_dev_tensor_bytes(&s->gguf.output, 0);
    s->output_iq4 = (!s->oracle_q8 && s->gguf.output.type == INK_GGML_Q8_0 && (s->gguf.output.nbytes % 34) == 0 &&
                     (s->fast_q4 || env_on("INK_Q4_LM_HEAD") ||
                      (info.free_bytes < ((size_t)18432 << 20) && s->max_ctx > 8192 && !env_on("INK_EXACT_LM_HEAD"))));
    if (s->output_iq4) out_nbytes_dev = (size_t)(s->gguf.output.nbytes / 34) * 18;
    resident_bytes += ((cuda_dev_tensor_bytes(&s->gguf.out_res_query, 1) + 255) & ~(uint64_t)255) +
                      ((cuda_dev_tensor_bytes(&s->gguf.out_norm, 1) + 255) & ~(uint64_t)255) +
                      ((out_nbytes_dev + 255) & ~(uint64_t)255) +
                      ((cuda_dev_tensor_bytes(&s->gguf.tok_norm, 1) + 255) & ~(uint64_t)255);

    size_t free_b = info.free_bytes, total_b = info.total_bytes;
    int64_t test_mb = env_mb("INK_VRAM_MB"); /* plan as if this much VRAM were free */
    if (test_mb > 0) { free_b = (size_t)test_mb << 20; if (total_b < free_b) total_b = free_b; }
    s->use_online_attn = !s->no_tables && hp->head_dim == 128 && hp->rel_len == 16;
    /* Choose prefill batch size based on VRAM headroom: online-softmax attention
       eliminates attn_scores, so batch=128 fits comfortably at both 4K and 32K
       on >=12 GiB GPUs (64 on 8..12 GiB, 16 on <8 GiB). */
    int plan_batch = INK_MAX_BATCH;
    if (free_b < ((size_t)8192 << 20)) plan_batch = 16;
    else if (free_b < ((size_t)18432 << 20)) plan_batch = 64;
    else if (free_b < ((size_t)24576 << 20)) plan_batch = 128;
    if (!s->use_online_attn && s->max_ctx > 8192 && plan_batch > 32) plan_batch = 32;
    if (s->no_mma || s->oracle_q8 || s->no_tables) { if (plan_batch > 32) plan_batch = 32; }

    int full_slots = 0, swa_slots = 0;
    size_t kv_bytes = 0, kv_full_per_token = 0, kv_fixed = 0;
    size_t kv_bytes_fp16 = 0;
    s->kv_fp8 = (getenv("INK_FP8_KV") != NULL && s->use_online_attn && !s->oracle_q8 && (n_kv % 2) == 0);
    /* First compute FP16 KV footprint; if 128/128 IQ4 experts don't fit at long context (e.g. 16K..32K on 16 GB RTX 4080),
       auto-enable FP8 E4M3 KV (opt-out via INK_FP16_KV=1) to keep 128/128 experts + verify_graph + DSpark resident! */
    for (int il = 0; il < s->n_slots; il++) {
        int ip = (il < hp->n_phys) ? il : (int)(hp->loop_start + (il - hp->n_phys) % (hp->loop_end - hp->loop_start));
        int ring = (int)hp->swa + plan_batch;
        int cap = hp->is_swa[ip] ? (ring < s->max_ctx ? ring : s->max_ctx) : s->max_ctx;
        size_t conv = (2 * n_kv + 2 * d) * 3 * 4;
        kv_bytes_fp16 += (size_t)cap * n_kv * 4 + conv;
    }
    if (!s->kv_fp8 && s->use_online_attn && !s->oracle_q8 && (n_kv % 2) == 0 && getenv("INK_FP16_KV") == NULL) {
        size_t q4_exp_est = 0;
        for (int ip = 0; ip < hp->n_phys; ip++) {
            ExpertCache *c = &s->experts[ip];
            size_t gb = (c->gu_type == INK_GGML_Q8_0 && (c->src_gu_bytes % 34) == 0 && getenv("INK_EXACT_Q8_EXPS") == NULL)
                        ? (c->src_gu_bytes / 34) * 18 : c->gu_bytes;
            size_t db = (c->dn_type == INK_GGML_Q8_0 && (c->src_dn_bytes % 34) == 0 && getenv("INK_EXACT_Q8_EXPS") == NULL)
                        ? (c->src_dn_bytes / 34) * 18 : c->dn_bytes;
            q4_exp_est += (gb + db) * (size_t)hp->n_expert;
        }
        size_t est_fixed_fp16 = resident_bytes + kv_bytes_fp16 + ((size_t)70 << 20) + ((size_t)INK_VRAM_MARGIN_MB << 20);
        if (free_b < est_fixed_fp16 + q4_exp_est) {
            s->kv_fp8 = 1;
            if (free_b < ((size_t)18432 << 20) && s->max_ctx > 8192 && plan_batch > 32) plan_batch = 32;
        }
    }
    size_t kv_elem_pair = s->kv_fp8 ? 2 : 4; /* K+V bytes per element (2B FP8 or 4B FP16) */
    for (int il = 0; il < s->n_slots; il++) {
        int ip = (il < hp->n_phys) ? il : (int)(hp->loop_start + (il - hp->n_phys) % (hp->loop_end - hp->loop_start));
        /* A window slot is a ring. It holds the window and a whole batch, so
           storing a batch never overwrites a position the batch still reads. */
        int ring = (int)hp->swa + plan_batch;
        int cap = hp->is_swa[ip] ? (ring < s->max_ctx ? ring : s->max_ctx) : s->max_ctx;
        s->kv_cap[il] = cap;
        size_t conv = (2 * n_kv + 2 * d) * 3 * 4;
        kv_bytes += (size_t)cap * n_kv * kv_elem_pair + conv;
        if (hp->is_swa[ip]) { swa_slots++; kv_fixed += (size_t)ring * n_kv * kv_elem_pair + conv; }
        else { full_slots++; kv_full_per_token += n_kv * kv_elem_pair; kv_fixed += conv; }
    }
    size_t attn_score_floats = s->use_online_attn
        ? (s->kv_fp8 ? 64 : (size_t)hp->n_head * (size_t)s->max_ctx)
        : (size_t)plan_batch * (size_t)hp->n_head * (size_t)s->max_ctx;
    size_t spec_scratch_bytes = (!s->no_mma && !s->oracle_q8 && !s->no_tables && !s->no_graph &&
                                 free_b >= ((size_t)12288 << 20))
        ? ((size_t)s->n_slots * 19 * (2 * n_kv + 2 * d) * 4 + 16 * (size_t)hp->n_vocab * 4 + ((size_t)6 << 20))
        : ((size_t)2 << 20);
    size_t scratch_bytes = ((size_t)hp->n_vocab + attn_score_floats) * 4 + ((size_t)8 << 20) + spec_scratch_bytes +
                           (size_t)plan_batch * 4 *
                           (44 * d + 3 * n_q + 4 * n_kv +
                            (size_t)hp->n_expert_used * (5 * (size_t)hp->n_ff_exp / 2 + d) + 1024);

    size_t margin = (size_t)INK_VRAM_MARGIN_MB << 20;
    if (s->kv_fp8 && free_b < resident_bytes + kv_bytes + scratch_bytes + margin + ((size_t)13122 << 20)) {
        margin = (size_t)96 << 20;
    }
    size_t fixed = resident_bytes + kv_bytes + scratch_bytes + margin;
    int64_t forced_slots = env_mb("INK_EXPERT_SLOTS"); /* cap every layer's cache, to exercise streaming */

    /* The plan of psionic/lib/inkling-budget.coax (inkling_vram_plan), in the
       same integer arithmetic: one slot is one expert in every layer.
       On 16 GB GPUs (e.g. RTX 4080), quantizing the 4 Q8_0 coda MoE expert layers
       to IQ4_NL on-load saves ~1.90 GB so all 128/128 experts fit 100% resident in
       VRAM (zero PCIe streaming + single decode CUDA Graph; opt-out via INK_EXACT_Q8_EXPS=1). */
    size_t expert_budget = free_b > fixed ? free_b - fixed : 0;
    int q8_exps_quantized = 0;
    size_t orig_expert_bytes = expert_bytes;
    if (expert_budget < expert_bytes && forced_slots <= 0 && !s->oracle_q8 &&
        getenv("INK_EXACT_Q8_EXPS") == NULL) {
        size_t q4_expert_bytes = 0;
        int n_q8_layers = 0;
        for (int ip = 0; ip < hp->n_phys; ip++) {
            ExpertCache *c = &s->experts[ip];
            size_t gb = (c->gu_type == INK_GGML_Q8_0 && (c->src_gu_bytes % 34) == 0) ? (c->src_gu_bytes / 34) * 18 : c->gu_bytes;
            size_t db = (c->dn_type == INK_GGML_Q8_0 && (c->src_dn_bytes % 34) == 0) ? (c->src_dn_bytes / 34) * 18 : c->dn_bytes;
            if (gb != c->gu_bytes || db != c->dn_bytes) n_q8_layers++;
            q4_expert_bytes += (gb + db) * (size_t)hp->n_expert;
        }
        if (n_q8_layers > 0 && q4_expert_bytes <= expert_budget) {
            expert_bytes = 0;
            smallest_cache = 0;
            for (int ip = 0; ip < hp->n_phys; ip++) {
                ExpertCache *c = &s->experts[ip];
                if (c->gu_type == INK_GGML_Q8_0 && (c->src_gu_bytes % 34) == 0) {
                    c->gu_type = INK_GGML_IQ4_NL;
                    c->gu_bytes = (c->src_gu_bytes / 34) * 18;
                }
                if (c->dn_type == INK_GGML_Q8_0 && (c->src_dn_bytes % 34) == 0) {
                    c->dn_type = INK_GGML_IQ4_NL;
                    c->dn_bytes = (c->src_dn_bytes / 34) * 18;
                }
                expert_bytes += (c->gu_bytes + c->dn_bytes) * (size_t)hp->n_expert;
                smallest_cache += (c->gu_bytes + c->dn_bytes) * INK_MIN_EXPERT_SLOTS;
            }
            q8_exps_quantized = n_q8_layers;
        }
    }
    size_t slot_bytes = expert_bytes / (size_t)hp->n_expert;
    int slots = (int)hp->n_expert;
    if (expert_budget / slot_bytes < (size_t)hp->n_expert) {
        slots = (int)(expert_budget / slot_bytes);
        s->streaming = 1;
    }
    if (forced_slots > 0 && forced_slots < slots) { slots = (int)forced_slots; s->streaming = 1; }
    if (slots > hp->n_expert) slots = (int)hp->n_expert;
    size_t cache_bytes = 0;
    for (int ip = 0; ip < hp->n_phys; ip++) {
        ExpertCache *c = &s->experts[ip];
        c->cap = slots;
        cache_bytes += (c->gu_bytes + c->dn_bytes) * (size_t)(slots > 0 ? slots : 0);
    }
    size_t planned = fixed + cache_bytes;
    int64_t ctx_fit = 0;
    {
        size_t least = resident_bytes + scratch_bytes + margin + kv_fixed + smallest_cache;
        if (free_b > least && kv_full_per_token > 0) ctx_fit = (int64_t)((free_b - least) / kv_full_per_token);
        if (ctx_fit > 32768) ctx_fit = 32768;
    }
    s->budget = (InkMemoryBudget){
        .device_ram_mb = to_mb(total_b),
        .os_reserve_mb = to_mb(total_b - free_b) + INK_VRAM_MARGIN_MB,
        .weights_mb = to_mb(resident_bytes + cache_bytes),
        .kv_cache_mb = to_mb(kv_bytes),
        .scratchpad_mb = to_mb(scratch_bytes),
        .total_mb = to_mb(planned) + to_mb(total_b - free_b),
        .headroom_mb = free_b > planned ? to_mb(free_b - planned) : 0,
        .max_context_len = ctx_fit,
        .full_slots = full_slots,
        .swa_slots = swa_slots,
    };
    if (slots < INK_MIN_EXPERT_SLOTS) {
        snprintf(err, err_bytes,
                 "insufficient VRAM: %lld MB free of %lld MB on %s; Inkling 2 Mini at context %d needs %lld MB "
                 "with the smallest expert cache (%lld MB with every expert in VRAM); largest context that fits: %lld",
                 (long long)to_mb(free_b), (long long)to_mb(total_b), info.name, s->max_ctx,
                 (long long)to_mb(fixed + smallest_cache), (long long)to_mb(fixed + expert_bytes), (long long)ctx_fit);
        ink_close(s); return 1;
    }
    fprintf(stderr, "psionic-cuda: %s, %lld MB VRAM free of %lld MB; plan %lld MB (weights %lld, KV %lld, scratch %lld)\n",
            info.name, (long long)to_mb(free_b), (long long)to_mb(total_b), (long long)to_mb(planned),
            (long long)to_mb(resident_bytes + cache_bytes), (long long)to_mb(kv_bytes), (long long)to_mb(scratch_bytes));
    /* With Tensor Core grouped-expert streaming, a batch can exceed slots / n_expert_used
       because misses run in chunks of at most slots experts. Legacy single-pass streaming
       still requires every token's experts in the cache at once. */
    if (!s->no_mma && !s->oracle_q8 && !s->no_tables && info.major >= 8) {
        s->batch = plan_batch;
    } else {
        s->no_mma = 1;
        s->batch = slots / (int)hp->n_expert_used;
        if (s->batch > plan_batch) s->batch = plan_batch;
    }
    int64_t forced_batch = env_mb("INK_BATCH"); /* a smaller prefill batch, for tests */
    if (forced_batch > 0 && forced_batch < s->batch) s->batch = (int)forced_batch;
    if (s->mxfp8_attn_enabled && mxfp8_orig_attn > 0)
        fprintf(stderr, "psionic-cuda: repacking dense Q8_0 attn projections -> sm_120a MXFP8 (%lld -> %lld MB, pdl=%d)\n",
                (long long)to_mb(mxfp8_orig_attn), (long long)to_mb(mxfp8_new_attn), s->use_sm120_pdl);
    if (s->nvfp4_moe_enabled)
        fprintf(stderr, "psionic-cuda: repacking IQ4_NL MoE experts -> sm_120a NVFP4 block-16 Tensor Core layout\n");
    if (s->fast_q4 && fast_q4_orig_attn > 0)
        fprintf(stderr, "psionic-cuda: INK_FAST_Q4=1 quantized Q8_0 attn projections -> IQ4_NL (%lld -> %lld MB)\n",
                (long long)to_mb(fast_q4_orig_attn), (long long)to_mb(fast_q4_new_attn));
    if (s->output_iq4)
        fprintf(stderr, "psionic-cuda: quantized lm_head Q8_0 -> IQ4_NL on-load (%lld -> %lld MB; INK_EXACT_LM_HEAD=1 for Q8_0)\n",
                (long long)to_mb((size_t)s->gguf.output.nbytes), (long long)to_mb(out_nbytes_dev));
    if (s->kv_fp8)
        fprintf(stderr, "psionic-cuda: enabled FP8 E4M3 KV cache (%lld -> %lld MB, ctx=%d; INK_FP16_KV=1 for FP16 KV)\n",
                (long long)to_mb(kv_bytes_fp16), (long long)to_mb(kv_bytes), s->max_ctx);
    if (q8_exps_quantized > 0)
        fprintf(stderr, "psionic-cuda: quantized %d Q8_0 MoE expert layers -> IQ4_NL on-load (%lld -> %lld MB, %d/%lld resident in VRAM; INK_EXACT_Q8_EXPS=1 for streaming Q8_0)\n",
                q8_exps_quantized, (long long)to_mb(orig_expert_bytes), (long long)to_mb(expert_bytes),
                slots, (long long)hp->n_expert);
    if (s->streaming)
        fprintf(stderr, "psionic-cuda: experts do not all fit in VRAM: %d of %lld per layer cached (%lld of %lld MB), the rest stream from host memory\n",
                slots, (long long)hp->n_expert, (long long)to_mb(cache_bytes), (long long)to_mb(expert_bytes));

    /* ---- Resident weights (contiguous L2 persisting hot region at s->weights + 0). ---- */
    s->weights_bytes = resident_bytes;
    if (pc_alloc(resident_bytes, &s->weights) != PC_OK) {
        snprintf(err, err_bytes, "out of VRAM for %lld MB of weights: %s", (long long)to_mb(resident_bytes), pc_log());
        free(ablate_host);
        ink_close(s); return 1;
    }
    if (pc_fill(s->weights, 0, INK_L2_LO_SLOT_BYTES / 4, s->stream) != PC_OK) {
        snprintf(err, err_bytes, "clear L2 LoRA slot: %s", pc_log());
        free(ablate_host);
        ink_close(s); return 1;
    }
    s->ablate_dirs = s->weights;
    s->ablate_dirs_in_weights = 1;
    if (s->has_ablate && ablate_host) {
        size_t ab_bytes = (size_t)(1 + hp->n_phys) * d * sizeof(float);
        if (ab_bytes > INK_L2_LO_SLOT_BYTES ||
            pc_upload(s->ablate_dirs, ablate_host, ab_bytes, s->stream) != PC_OK) {
            snprintf(err, err_bytes, "upload ablation directions into L2 slot: %s", pc_log());
            free(ablate_host);
            ink_close(s); return 1;
        }
    }
    free(ablate_host);
    ablate_host = NULL;

    s->stage_bytes = (s->kv_fp8 && !s->streaming) ? ((size_t)8 << 20) : ((size_t)32 << 20);
    for (int ip = 0; ip < hp->n_phys; ip++) {
        if (s->experts[ip].src_gu_bytes > s->stage_bytes) s->stage_bytes = s->experts[ip].src_gu_bytes;
        if (s->experts[ip].gu_bytes > s->stage_bytes) s->stage_bytes = s->experts[ip].gu_bytes;
    }
    if (pc_alloc(s->stage_bytes, &s->stage) != PC_OK) {
        snprintf(err, err_bytes, "out of VRAM for the staging buffer: %s", pc_log());
        ink_close(s); return 1;
    }
    size_t at = INK_L2_LO_SLOT_BYTES;
#define PLACE_EX(tensor, dev, force_f32) do { \
        (dev) = s->weights + at; \
        if (((force_f32) || (tensor)->ndims == 1) && (tensor)->type != INK_GGML_F32) { \
            float *_f32 = ggml_dequant_tensor_f32((tensor), s->gguf.map + (tensor)->offset); \
            if (!_f32) { snprintf(err, err_bytes, "out of memory dequantizing tensor to f32"); ink_close(s); return 1; } \
            uint64_t _nb = cuda_dev_tensor_bytes((tensor), 1); \
            int _rc = upload_big(s, (dev), (const uint8_t *)_f32, (size_t)_nb); \
            free(_f32); \
            if (_rc) { snprintf(err, err_bytes, "%s", s->error); ink_close(s); return 1; } \
            (tensor)->type = INK_GGML_F32; \
            (tensor)->nbytes = _nb; \
            at += ((size_t)_nb + 255) & ~(size_t)255; \
        } else if ((tensor)->type != INK_GGML_F32 && (tensor)->type != INK_GGML_Q8_0 && (tensor)->type != INK_GGML_IQ4_NL) { \
            if ((tensor)->ndims == 2 && ((tensor)->dims[0] % 32) == 0) { \
                uint8_t *_q8 = ggml_repack_to_q8_0((tensor)->type, s->gguf.map + (tensor)->offset, (int64_t)(tensor)->dims[1], (int64_t)(tensor)->dims[0]); \
                if (!_q8) { snprintf(err, err_bytes, "out of memory repacking tensor to q8_0"); ink_close(s); return 1; } \
                int64_t _blks = (int64_t)(tensor)->dims[0] / 32; \
                int _rc = relayout(s, _q8, (dev), (int64_t)(tensor)->dims[1], _blks, 8, 0); \
                free(_q8); \
                if (_rc) { snprintf(err, err_bytes, "%s", s->error); ink_close(s); return 1; } \
                (tensor)->type = INK_GGML_Q8_0; \
                (tensor)->nbytes = (tensor)->dims[1] * (uint64_t)_blks * 34; \
                at += ((size_t)(tensor)->nbytes + 255) & ~(size_t)255; \
            } else { \
                float *_f32 = ggml_dequant_tensor_f32((tensor), s->gguf.map + (tensor)->offset); \
                if (!_f32) { snprintf(err, err_bytes, "out of memory dequantizing tensor"); ink_close(s); return 1; } \
                uint64_t _nb = cuda_dev_tensor_bytes((tensor), 1); \
                int _rc = upload_big(s, (dev), (const uint8_t *)_f32, (size_t)_nb); \
                free(_f32); \
                if (_rc) { snprintf(err, err_bytes, "%s", s->error); ink_close(s); return 1; } \
                (tensor)->type = INK_GGML_F32; \
                (tensor)->nbytes = _nb; \
                at += ((size_t)_nb + 255) & ~(size_t)255; \
            } \
        } else { \
            int quant_ = (tensor)->type == INK_GGML_Q8_0 || (tensor)->type == INK_GGML_IQ4_NL; \
            int64_t blocks_ = (int64_t)(tensor)->dims[0] / 32, words_ = quant_words((tensor)->type); \
            if (quant_ && ((tensor)->ndims != 2 || (tensor)->dims[0] % 32 != 0 || \
                           (tensor)->nbytes != (tensor)->dims[1] * (uint64_t)(blocks_ * (4 * words_ + 2)))) { \
                snprintf(err, err_bytes, "a quantized tensor is not a matrix of whole blocks"); ink_close(s); return 1; \
            } \
            if (quant_ ? relayout(s, s->gguf.map + (tensor)->offset, (dev), (int64_t)(tensor)->dims[1], blocks_, words_, 0) \
                       : upload_big(s, (dev), s->gguf.map + (tensor)->offset, (size_t)(tensor)->nbytes)) { snprintf(err, err_bytes, "%s", s->error); ink_close(s); return 1; } \
            at += ((size_t)(tensor)->nbytes + 255) & ~(size_t)255; \
        } \
    } while (0)
#define PLACE(tensor, dev) PLACE_EX((tensor), (dev), 0)
#define PLACE_LAYER_TENSOR(ip_, L_, i_) do { \
        int _force_f32 = is_loop_ctrl_tensor((L_), &(L_)->attn_norm + 0) ? 0 : 0; \
        _force_f32 = is_loop_ctrl_tensor((L_), &((InkTensor *)(L_))[(i_)]); \
        InkTensor *_ti = &((InkTensor *)(L_))[(i_)]; \
        if (!_force_f32 && s->mxfp8_attn_enabled && is_fast_q4_attn_tensor((L_), _ti) && \
            _ti->type == INK_GGML_Q8_0 && _ti->ndims == 2 && \
            (_ti->dims[0] % 128) == 0 && (_ti->nbytes % 34) == 0) { \
            s->layer_dev[(ip_)][(i_)] = s->weights + at; \
            if (s->mxfp8_attn_swz ? repack_q8_to_mxfp8_swz_dev(s, s->gguf.map + _ti->offset, s->layer_dev[(ip_)][(i_)], \
                                                               (int64_t)_ti->dims[1], (int64_t)_ti->dims[0], 0) \
                                  : repack_q8_to_mxfp8_dev(s, s->gguf.map + _ti->offset, s->layer_dev[(ip_)][(i_)], \
                                                           (int64_t)_ti->dims[1], (int64_t)_ti->dims[0], 0)) { \
                snprintf(err, err_bytes, "%s", s->error); ink_close(s); return 1; \
            } \
            uint64_t _rpad = s->mxfp8_attn_swz ? ((_ti->dims[1] + 15) & ~(uint64_t)15) : _ti->dims[1]; \
            _ti->type = INK_CUDA_TYPE_MXFP8; \
            _ti->nbytes = _rpad * (_ti->dims[0] / 32) * 33; \
            at += ((size_t)_ti->nbytes + 255) & ~(size_t)255; \
        } else if (!_force_f32 && s->fast_q4 && is_fast_q4_attn_tensor((L_), _ti) && \
                   _ti->type == INK_GGML_Q8_0 && _ti->ndims == 2 && \
                   (_ti->dims[0] % 32) == 0 && (_ti->nbytes % 34) == 0) { \
            s->layer_dev[(ip_)][(i_)] = s->weights + at; \
            if (relayout_q8_to_iq4(s, s->gguf.map + _ti->offset, s->layer_dev[(ip_)][(i_)], \
                                   (int64_t)_ti->dims[1], (int64_t)_ti->dims[0] / 32, 0)) { \
                snprintf(err, err_bytes, "%s", s->error); ink_close(s); return 1; \
            } \
            _ti->type = INK_GGML_IQ4_NL; \
            _ti->nbytes = (_ti->nbytes / 34) * 18; \
            at += ((size_t)_ti->nbytes + 255) & ~(size_t)255; \
        } else { \
            PLACE_EX(_ti, s->layer_dev[(ip_)][(i_)], _force_f32); \
        } \
    } while (0)

    /* Pass 1: 3x-looped L6..L17 QKV+O dense matrices right after Null(U) LoRA slot for maximum L2 hit rate! */
    for (int ip = (int)hp->loop_start; ip < (int)hp->loop_end && ip < hp->n_phys; ip++) {
        InkLayerTensors *L = &s->gguf.layers[ip];
        InkTensor *t = (InkTensor *)L;
        for (int i = 0; i < INK_LAYER_TENSORS; i++) {
            if (!t[i].present || is_expert_tensor(L, &t[i]) || !is_l2_hot_qkv_o_tensor(L, &t[i])) continue;
            PLACE_LAYER_TENSOR(ip, L, i);
        }
    }
    /* Pass 2: Remaining 3x-looped L6..L17 dense projections, norms, and loop control gates. */
    for (int ip = (int)hp->loop_start; ip < (int)hp->loop_end && ip < hp->n_phys; ip++) {
        InkLayerTensors *L = &s->gguf.layers[ip];
        InkTensor *t = (InkTensor *)L;
        for (int i = 0; i < INK_LAYER_TENSORS; i++) {
            if (!t[i].present || is_expert_tensor(L, &t[i]) || is_l2_hot_qkv_o_tensor(L, &t[i])) continue;
            PLACE_LAYER_TENSOR(ip, L, i);
        }
    }
    s->l2_hot_bytes = (uint64_t)at;
    /* Pass 3: Non-looped prelude (L0..L5) and coda (L18..L23) tensors. */
    for (int ip = 0; ip < hp->n_phys; ip++) {
        if (ip >= (int)hp->loop_start && ip < (int)hp->loop_end) continue;
        InkLayerTensors *L = &s->gguf.layers[ip];
        InkTensor *t = (InkTensor *)L;
        for (int i = 0; i < INK_LAYER_TENSORS; i++) {
            if (!t[i].present || is_expert_tensor(L, &t[i])) continue;
            PLACE_LAYER_TENSOR(ip, L, i);
        }
    }
    PLACE_EX(&s->gguf.out_res_query, s->out_res_query_dev, 1);
    PLACE_EX(&s->gguf.out_norm, s->out_norm_dev, 1);
    if (s->output_iq4) {
        s->output_dev = s->weights + at;
        if (relayout_q8_to_iq4(s, s->gguf.map + s->gguf.output.offset, s->output_dev,
                               (int64_t)s->gguf.output.dims[1], (int64_t)s->gguf.output.dims[0] / 32, 0)) {
            snprintf(err, err_bytes, "%s", s->error); ink_close(s); return 1;
        }
        at += (out_nbytes_dev + 255) & ~(size_t)255;
    } else {
        PLACE(&s->gguf.output, s->output_dev);
        if (s->mxfp8_attn_enabled && env_on("INK_MXFP8_LM_HEAD") && s->gguf.output.type == INK_GGML_Q8_0 &&
            (d % 128) == 0 && (s->gguf.output.nbytes % 34) == 0 &&
            free_b > fixed + expert_bytes + ((size_t)1024 << 20)) {
            int64_t out_nv = hp->n_vocab_unpadded > 0 ? hp->n_vocab_unpadded : hp->n_vocab;
            size_t mx_bytes = (size_t)out_nv * (d / 32) * 33;
            if (pc_alloc((mx_bytes + 255) & ~(size_t)255, &s->output_mxfp8_dev) == PC_OK) {
                if (repack_q8_to_mxfp8_dev(s, s->gguf.map + s->gguf.output.offset, s->output_mxfp8_dev,
                                           out_nv, (int64_t)d, 0) == 0) {
                    s->output_mxfp8 = 1;
                } else {
                    free_buf(&s->output_mxfp8_dev);
                    s->error[0] = '\0';
                }
            }
        }
    }
    PLACE_EX(&s->gguf.tok_norm, s->tok_norm_dev, 1);
#undef PLACE_LAYER_TENSOR
#undef PLACE
#undef PLACE_EX

    /* Pin [s->weights, s->weights + min(l2_hot_bytes, l2_cap)) in L2 persisting window ONCE before any CUDA Graph capture! */
    ink_cuda_pin_l2_persisting_window(s, &info, (size_t)s->l2_hot_bytes);

    /* ---- Expert caches. ---- */
    for (int ip = 0; ip < hp->n_phys; ip++) {
        ExpertCache *c = &s->experts[ip];
        if (pc_alloc((size_t)c->cap * c->gu_bytes, &c->gu) != PC_OK || pc_alloc((size_t)c->cap * c->dn_bytes, &c->dn) != PC_OK) {
            snprintf(err, err_bytes, "out of VRAM for layer %d's expert cache: %s", ip, pc_log());
            ink_close(s); return 1;
        }
        for (int e = 0; e < INK_MAX_EXPERTS; e++) { c->slot_of[e] = -1; c->expert_in[e] = -1; c->used[e] = 0; }
        /* Fill the cache with the first cap experts: all of them when the
           layer is resident, and otherwise a start that spares the first
           tokens a miss on nearly every expert they choose. */
        for (int e = 0; e < c->cap; e++) {
            if (load_expert(s, ip, e, e)) {
                snprintf(err, err_bytes, "%s", s->error);
                ink_close(s); return 1;
            }
            c->slot_of[e] = (int16_t)e; c->expert_in[e] = (int16_t)e;
        }
    }

    /* ---- Scratch. ---- */
    size_t row_bytes = s->embd_is_f32 ? (d * 4) : (size_t)(s->gguf.tok_embd.nbytes / (uint64_t)hp->n_vocab);
    size_t nb = (size_t)s->batch;
    size_t n_used = (size_t)hp->n_expert_used;
    size_t widest = 2 * d > n_q ? 2 * d : n_q;
    size_t n_rel_all = (size_t)hp->n_head * (size_t)hp->rel_len, n_dyn_all = (size_t)hp->n_head_kv * (size_t)hp->conv_len;
    size_t proj_rows = 2 * n_q + 2 * n_kv + 2 * n_dyn_all + n_rel_all + (size_t)hp->n_head;
    if (alloc_zero(s, &s->embd_row, nb * row_bytes) ||
        alloc_zero(s, &s->cur, nb * d * 4) ||
        alloc_zero(s, &s->prelude, nb * d * 4) ||
        alloc_zero(s, &s->bank_out, nb * d * 4) ||
        alloc_zero(s, &s->blocks, INK_MAX_BLOCKS * nb * d * 4) ||
        alloc_zero(s, &s->prelude_blk, INK_MAX_BLOCKS * nb * d * 4) ||
        alloc_zero(s, &s->bank_blk, INK_MAX_BLOCKS * nb * d * 4) ||
        alloc_zero(s, &s->inp3, 3 * nb * d * 4) ||
        alloc_zero(s, &s->inp3b, 3 * nb * d * 4) ||
        alloc_zero(s, &s->norm_b2, nb * d * 4) ||
        alloc_zero(s, &s->messages, 4 * nb * d * 4) ||
        alloc_zero(s, &s->ctrl_gate, 3 * nb * (size_t)hp->gate_rank * 4) ||
        alloc_zero(s, &s->k_buf, nb * n_kv * 4) ||
        alloc_zero(s, &s->v_buf, nb * n_kv * 4) ||
        alloc_zero(s, &s->attn_scores, (s->use_online_attn ? (s->kv_fp8 ? 64 : ((size_t)hp->n_head * (size_t)s->max_ctx)) : (nb * (size_t)hp->n_head * (size_t)s->max_ctx)) * 4) ||
        alloc_zero(s, &s->attn_sk_o, (size_t)32 * (size_t)hp->n_head * 16 * (size_t)hp->head_dim * 4) ||
        alloc_zero(s, &s->attn_sk_ms, (size_t)32 * (size_t)hp->n_head * 16 * 2 * 4) ||
        alloc_zero(s, &s->ctrl_inv, 8192) ||
        alloc_zero(s, &s->attn_out, nb * n_q * 4) ||
        alloc_zero(s, &s->o_raw, nb * d * 4) ||
        alloc_zero(s, &s->norm_buf, nb * d * 4) ||
        alloc_zero(s, &s->router_logits, nb * (size_t)hp->n_expert * 4) ||
        alloc_zero(s, &s->moe_ids, nb * n_used * 4) ||
        alloc_zero(s, &s->moe_slots, nb * n_used * 4) ||
        alloc_zero(s, &s->moe_wts, nb * n_used * 4) ||
        alloc_zero(s, &s->moe_hid, ((!s->no_mma && !s->oracle_q8 && !s->no_tables) ? 1 : nb) * n_used * (size_t)hp->n_ff_exp * 4) ||
        alloc_zero(s, &s->moe_out, ((!s->no_mma && !s->oracle_q8 && !s->no_tables) ? 1 : nb) * d * 4) ||
        alloc_zero(s, &s->x_bf16, (s->x_bf16_words = nb * (3 * d > n_q ? 3 * d : n_q)) * 4) ||
        alloc_zero(s, &s->x_act_sc, nb * (((3 * d > n_q ? 3 * d : n_q) / 64) + 16) * 4) ||
        alloc_zero(s, &s->moe_gu_out, nb * n_used * 2 * (size_t)hp->n_ff_exp * 4) ||
        alloc_zero(s, &s->moe_hid_bf16, nb * n_used * ((size_t)hp->n_ff_exp / 2) * 4) ||
        alloc_zero(s, &s->moe_hid_sc, nb * n_used * (((size_t)hp->n_ff_exp / 64) + 4) * 4) ||
        alloc_zero(s, &s->moe_down_out, nb * n_used * d * 4) ||
        alloc_zero(s, &s->moe_tasks, (s->moe_tasks_words = 5 * (INK_MAX_BATCH * 16 + INK_MAX_EXPERTS)) * 4) ||
        alloc_zero(s, &s->mv_part, (s->mv_part_floats = 8 * 32 * (n_q > d ? n_q : d) + 4 * 32 * proj_rows + proj_rows * (d / 32)) * 4) ||
        alloc_zero(s, &s->proj, (s->proj_floats = nb * proj_rows) * 4) ||
        alloc_zero(s, &s->proj_desc, 32 * 2 * 80 * 4) ||
        alloc_zero(s, &s->gu_part, n_used * (d / 32) * 2 * (size_t)hp->n_ff_exp * 4) ||
        alloc_zero(s, &s->dn_part, n_used * ((size_t)hp->n_ff_exp / 32) * d * 4) ||
        alloc_zero(s, &s->logits, (size_t)hp->n_vocab * 4) ||
        alloc_zero(s, &s->argmax_vals, 128 * 4) ||
        alloc_zero(s, &s->argmax_ids, 128 * 4) ||
        alloc_zero(s, &s->argmax_vals_64, 64 * 4) ||
        alloc_zero(s, &s->argmax_out, 4) ||
        alloc_zero(s, &s->top2_out, 4 * 4) ||
        alloc_zero(s, &s->topk_cnt, 256 * 4) ||
        alloc_zero(s, &s->topk_ids, 256 * 16 * 4) ||
        alloc_zero(s, &s->topk_vals, 256 * 16 * 4) ||
        alloc_zero(s, &s->dev_pos, 4) ||
        alloc_zero(s, &s->oracle_x, s->oracle_q8 ? nb * widest * 4 : 256) ||
        alloc_zero(s, &s->dummy_f32, 64 * 4)) {
        snprintf(err, err_bytes, "%s", s->error);
        ink_close(s); return 1;
    }
    size_t conv_slot_elems = (2 * n_kv + 2 * d) * 3;
    s->conv_all_elems = (size_t)s->n_slots * conv_slot_elems;
    if (alloc_zero(s, &s->conv_all, s->conv_all_elems * 4) ||
        alloc_zero(s, &s->varloop_conv_bak, s->conv_all_elems * 4)) {
        snprintf(err, err_bytes, "%s", s->error);
        ink_close(s); return 1;
    }
    size_t kv_b_per_tok = s->kv_fp8 ? n_kv : (n_kv * 2);
    for (int il = 0; il < s->n_slots; il++) {
        size_t cap = (size_t)s->kv_cap[il];
        if (alloc_zero(s, &s->kv_k[il], cap * kv_b_per_tok) ||
            alloc_zero(s, &s->kv_v[il], cap * kv_b_per_tok)) {
            snprintf(err, err_bytes, "%s", s->error);
            ink_close(s); return 1;
        }
        PcBuffer cb = s->conv_all + (uint64_t)((size_t)il * conv_slot_elems * 4);
        s->conv_k[il]  = cb;
        s->conv_v[il]  = cb + (uint64_t)(n_kv * 3 * 4);
        s->conv_ao[il] = cb + (uint64_t)(2 * n_kv * 3 * 4);
        s->conv_fo[il] = cb + (uint64_t)((2 * n_kv + d) * 3 * 4);
    }
    s->can_verify_nb = (!s->streaming && !s->no_mma && !s->oracle_q8 && !s->no_tables && !s->no_graph &&
                        s->batch >= 8 && hp->n_embd % 32 == 0 && hp->n_ff_exp % 32 == 0 &&
                        hp->n_expert <= 128 && hp->n_expert_used <= 8);
    s->spec_log_cap = (s->k_tc_kv_nb32 && s->k_tc_conv_rewind_all_32 && (!s->kv_fp8 || s->sm120_tc_ready)) ? 32 : 16;
    s->max_verify_nb = (s->batch >= 32 && s->spec_log_cap >= 32) ? 32 : (s->batch >= 16) ? 16 : 8;
    if (s->can_verify_nb) {
        size_t sv_cap = (size_t)s->max_verify_nb;
        s->spec_raw_log_elems = (size_t)s->n_slots * (size_t)s->spec_log_cap * (2 * n_kv + 2 * d);
        if (alloc_zero(s, &s->spec_conv_bak, s->conv_all_elems * 4) ||
            alloc_zero(s, &s->spec_raw_log, s->spec_raw_log_elems * 4) ||
            alloc_zero(s, &s->spec_logits, sv_cap * (size_t)hp->n_vocab * 4) ||
            alloc_zero(s, &s->spec_hidden, sv_cap * d * 4) ||
            alloc_zero(s, &s->spec_argmax_out, sv_cap * 4) ||
            alloc_zero(s, &s->spec_topk_cnt, sv_cap * 256 * 4) ||
            alloc_zero(s, &s->spec_topk_ids, sv_cap * 256 * 16 * 4) ||
            alloc_zero(s, &s->spec_topk_vals, sv_cap * 256 * 16 * 4)) {
            s->can_verify_nb = 0;
            s->error[0] = '\0';
        } else if (alloc_zero(s, &s->tree_desc_buf, 256) == 0 &&
                   alloc_zero(s, &s->tree_path_buf, 32 * 4) == 0 &&
                   alloc_zero(s, &s->tree_kv_ptrs, INK_MAX_SLOTS * 3 * 8) == 0) {
            uint64_t kv_ptrs_host[INK_MAX_SLOTS * 3] = {0};
            for (int il = 0; il < s->n_slots; il++) {
                kv_ptrs_host[il * 3 + 0] = (uint64_t)s->kv_k[il];
                kv_ptrs_host[il * 3 + 1] = (uint64_t)s->kv_v[il];
                kv_ptrs_host[il * 3 + 2] = (uint64_t)s->kv_cap[il];
            }
            (void)pc_upload(s->tree_kv_ptrs, kv_ptrs_host, sizeof kv_ptrs_host, s->stream);
        } else {
            s->error[0] = '\0';
        }
    }
    /* The projections' outputs, side by side in s->proj. */
    {
        size_t at_f = 0;
        s->q_buf = s->proj + at_f * 4;     at_f += nb * n_q;
        s->k_raw = s->proj + at_f * 4;     at_f += nb * n_kv;
        s->kdyn_buf = s->proj + at_f * 4;  at_f += nb * n_dyn_all;
        s->v_raw = s->proj + at_f * 4;     at_f += nb * n_kv;
        s->vdyn_buf = s->proj + at_f * 4;  at_f += nb * n_dyn_all;
        s->r_buf = s->proj + at_f * 4;     at_f += nb * n_rel_all;
        s->sinks_buf = s->proj + at_f * 4; at_f += nb * (size_t)hp->n_head;
        s->gate_buf = s->proj + at_f * 4;
    }
    /* Each layer's list for the fused projection launch. */
    for (int ip = 0; ip < hp->n_phys; ip++) {
        const InkLayerTensors *L = &s->gguf.layers[ip];
        int dyn = !hp->is_swa[ip];
        struct { const InkTensor *t; int sel; PcBuffer out; int use; } mats[8] = {
            {&L->attn_q, 0, s->q_buf, 1},
            {&L->attn_k, 1, s->k_raw, 1},
            {&L->attn_k_conv_proj, 1, s->kdyn_buf, dyn && L->attn_k_conv_proj.present},
            {&L->attn_v, 2, s->v_raw, 1},
            {&L->attn_v_conv_proj, 2, s->vdyn_buf, dyn && L->attn_v_conv_proj.present},
            {&L->attn_rel, 0, s->r_buf, 1},
            {&L->attn_sink_proj, 0, s->sinks_buf, 1},
            {&L->attn_gate, 0, s->gate_buf, 1},
        };
        for (int variant = 0; variant < 2; variant++) {
            uint32_t desc[80] = {0};
            uint32_t want_type = L->attn_q.type;
            int is_iq4 = (want_type == INK_GGML_IQ4_NL);
            int is_mxfp8 = (want_type == INK_CUDA_TYPE_MXFP8);
            int n = 0, ok = (want_type == INK_GGML_Q8_0 || is_iq4 || is_mxfp8);
            uint64_t q_bytes_per_block = is_iq4 ? 16 : 32;
            int64_t items = 0, rows_all = 0, rtiles_all = 0, blocks = (int64_t)d / 32;
            for (int m = 0; m < 8 && ok; m++) {
                const InkTensor *t = mats[m].t;
                if (!mats[m].use) continue;
                if (!t->present || t->type != want_type || t->ndims != 2 || t->dims[0] != d || t->dims[1] % 4 != 0) { ok = 0; break; }
                int64_t rows = (int64_t)t->dims[1];
                int64_t rpad = (is_mxfp8 && s->mxfp8_attn_swz) ? ((rows + 15) & ~(int64_t)15) : rows;
                PcBuffer dev = tensor_dev(s, t);
                uint32_t *e = desc + n * 10;
                e[0] = (uint32_t)((dev - s->weights) / 4);
                e[1] = is_mxfp8
                    ? (uint32_t)((dev - s->weights + (uint64_t)(rpad * (int64_t)d)) / 4)
                    : (uint32_t)((dev - s->weights + (uint64_t)(rows * blocks * q_bytes_per_block)) / 2);
                e[2] = (uint32_t)rows;
                e[3] = (uint32_t)rows;
                e[4] = is_mxfp8 ? (uint32_t)(variant ? mats[m].sel : 0)
                                : (uint32_t)(variant ? (size_t)mats[m].sel * nb * d : 0);
                e[5] = (uint32_t)((mats[m].out - s->proj) / 4);
                e[6] = (uint32_t)(rows_all * blocks);
                items += blocks * (rows / 4);
                rows_all += rows;
                rtiles_all += is_mxfp8 ? ((rows + 63) / 64) : ((rows + 15) / 16);
                e[7] = (uint32_t)items;
                e[8] = (uint32_t)rows_all;
                e[9] = (uint32_t)rtiles_all;
                n++;
            }
            if (!ok || (!is_mxfp8 && (size_t)(rows_all * blocks) > s->mv_part_floats)) n = 0;
            s->proj_list[ip][variant].n_mats = n;
            s->proj_list[ip][variant].is_iq4 = is_iq4;
            s->proj_list[ip][variant].is_mxfp8 = is_mxfp8;
            s->proj_list[ip][variant].items = items;
            s->proj_list[ip][variant].rows = rows_all;
            s->proj_list[ip][variant].rtiles = rtiles_all;
            if (pc_upload(s->proj_desc + (uint64_t)(ip * 2 + variant) * 80 * 4, desc, sizeof desc, s->stream) != PC_OK ||
                pc_sync_stream(s->stream) != PC_OK) {
                snprintf(err, err_bytes, "upload the projection lists: %s", pc_log());
                ink_close(s); return 1;
            }
        }
    }
    if (s->k_tc_ctrl_gate_bf16w_nb16_sk && s->k_tc_ctrl_out_bf16w_mma && !s->oracle_q8 && (d % 2) == 0 &&
        hp->gate_rank == 64 && getenv("INK_NO_BF16_CTRL") == NULL) {
        for (int ip = 0; ip < 32; ip++) {
            for (int c = 0; c < 4; c++) {
                s->ctrl_bf16_down[ip][c] = -1;
                s->ctrl_bf16_gain[ip][c] = -1;
                s->ctrl_bf16_forget[ip][c] = -1;
            }
        }
        size_t tot_w = 0;
        for (int ip = 0; ip < hp->n_phys && ip < 32; ip++) {
            const InkLayerTensors *L = &s->gguf.layers[ip];
            for (int c = 0; c < 4; c++) {
                if (L->loop_ctrl_down[c].present && L->loop_ctrl_gain[c].present && L->loop_ctrl_forget[c].present) {
                    s->ctrl_bf16_down[ip][c] = (int64_t)tot_w;
                    tot_w += (size_t)hp->gate_rank * d; /* 2*d bf16 = d u32 words per row */
                    s->ctrl_bf16_gain[ip][c] = (int64_t)tot_w;
                    tot_w += d * ((size_t)hp->gate_rank / 2);
                    s->ctrl_bf16_forget[ip][c] = (int64_t)tot_w;
                    tot_w += d * ((size_t)hp->gate_rank / 2);
                }
            }
        }
        if (tot_w > 0 && free_b > planned + tot_w * 4 + ((size_t)256 << 20)) {
            uint32_t *h_bf16 = (uint32_t *)malloc(tot_w * 4);
            if (h_bf16 && pc_alloc((tot_w * 4 + 255) & ~(size_t)255, &s->ctrl_bf16_dev) == PC_OK) {
                for (int ip = 0; ip < hp->n_phys && ip < 32; ip++) {
                    const InkLayerTensors *L = &s->gguf.layers[ip];
                    for (int c = 0; c < 4; c++) {
                        if (s->ctrl_bf16_down[ip][c] < 0) continue;
                        const InkTensor *ts[3] = { &L->loop_ctrl_down[c], &L->loop_ctrl_gain[c], &L->loop_ctrl_forget[c] };
                        int64_t offs[3] = { s->ctrl_bf16_down[ip][c], s->ctrl_bf16_gain[ip][c], s->ctrl_bf16_forget[ip][c] };
                        size_t nw[3] = { (size_t)hp->gate_rank * d, d * ((size_t)hp->gate_rank / 2), d * ((size_t)hp->gate_rank / 2) };
                        for (int k = 0; k < 3; k++) {
                            size_t n_f = nw[k] * 2;
                            float *tmp_f = NULL;
                            const float *src_f = NULL;
                            if (ts[k]->type == INK_GGML_F32) {
                                src_f = (const float *)(const void *)(s->gguf.map + ts[k]->offset);
                            } else {
                                tmp_f = (float *)malloc(n_f * 4);
                                if (tmp_f) {
                                    ink_ggml_dequant_row(ts[k]->type, s->gguf.map + ts[k]->offset, tmp_f, (int64_t)n_f);
                                    src_f = tmp_f;
                                }
                            }
                            uint32_t *dst_u = h_bf16 + offs[k];
                            if (src_f) {
                                for (size_t j = 0; j < nw[k]; j++) {
                                    uint32_t u0, u1;
                                    memcpy(&u0, &src_f[j * 2 + 0], 4);
                                    memcpy(&u1, &src_f[j * 2 + 1], 4);
                                    uint32_t r0 = ((u0 & 0x7F800000u) == 0x7F800000u) ? (u0 >> 16) : ((u0 + (0x7FFFu + ((u0 >> 16) & 1u))) >> 16);
                                    uint32_t r1 = ((u1 & 0x7F800000u) == 0x7F800000u) ? (u1 >> 16) : ((u1 + (0x7FFFu + ((u1 >> 16) & 1u))) >> 16);
                                    dst_u[j] = (r0 & 0xFFFFu) | ((r1 & 0xFFFFu) << 16);
                                }
                            } else {
                                memset(dst_u, 0, nw[k] * 4);
                            }
                            free(tmp_f);
                        }
                    }
                }
                if (pc_upload(s->ctrl_bf16_dev, h_bf16, tot_w * 4, s->stream) == PC_OK &&
                    pc_sync_stream(s->stream) == PC_OK) {
                    s->ctrl_bf16_words = tot_w;
                    s->ctrl_bf16_ready = 1;
                    fprintf(stderr, "psionic-cuda: repacked loop_ctrl F32 -> BF16 (%lld -> %lld MB, -50%% DRAM)\n",
                            (long long)to_mb(tot_w * 8), (long long)to_mb(tot_w * 4));
                } else {
                    free_buf(&s->ctrl_bf16_dev);
                    s->error[0] = '\0';
                }
            }
            free(h_bf16);
        }
    }
    if ((s->coop_ctas > 0 || s->coop_dspark_ctas >= 32) && env_on("INK_COOP")) {
        if (alloc_zero(s, &s->coop_bar, 16) != 0) {
            s->coop_ctas = 0;
            s->coop_dspark_ctas = 0;
            s->error[0] = '\0';
        }
    }
    if (s->coop_ctas > 0 && s->coop_bar && !s->streaming && s->mxfp8_attn_enabled && s->nvfp4_moe_enabled &&
        s->use_online_attn && s->attn_sk_o && s->ctrl_inv &&
        s->weights_bytes <= (uint64_t)0x3FFFFFFFFULL) {
        if (alloc_zero(s, &s->coop_ldesc, 32 * 32 * 4) == 0 && ink_cuda_upload_coop_ldesc(s) == 0) {
            s->coop_megagraph_ready = 1;
            fprintf(stderr, "psionic-cuda: sm_120a node-collapsed 3-kernel/layer cooperative megagraph enabled (ctas=%d, dspark_ctas=%d)\n",
                    s->coop_ctas, s->coop_dspark_ctas);
        } else {
            s->error[0] = '\0';
            free_buf(&s->coop_ldesc);
        }
    }
    s->swa_cap_min = s->max_ctx;
    for (int il = 0; il < s->n_slots; il++) {
        int ip = (il < hp->n_phys) ? il : (int)(hp->loop_start + (il - hp->n_phys) % (hp->loop_end - hp->loop_start));
        if (hp->is_swa[ip] && s->kv_cap[il] < s->swa_cap_min) s->swa_cap_min = s->kv_cap[il];
    }
    size_t zeros = (n_kv > d ? n_kv : d) * 3;
    s->logits_host = (float *)calloc((size_t)hp->n_vocab, sizeof(float));
    s->hidden_host = (float *)calloc(d, sizeof(float));
    s->zeros = (float *)calloc(zeros, sizeof(float));
    s->moe_tasks_host = (uint32_t *)calloc(s->moe_tasks_words, sizeof(uint32_t));
    s->tok_hist = (int32_t *)calloc((size_t)s->max_ctx + 8u, sizeof(int32_t));
    s->live_tokens = (int32_t *)calloc((size_t)s->max_ctx + 8u, sizeof(int32_t));
    s->ngram_keys = (uint64_t *)calloc(INK_NGRAM_TOTAL, sizeof(uint64_t));
    s->ngram_refs = (uint32_t *)calloc(INK_NGRAM_TOTAL, sizeof(uint32_t));
    (void)pc_host_alloc(sizeof(InkCudaPinnedDma), (void **)&s->dma);
    if (s->dma) memset(s->dma, 0, sizeof(InkCudaPinnedDma));
    if (!s->logits_host || !s->hidden_host || !s->zeros || !s->moe_tasks_host ||
        !s->tok_hist || !s->live_tokens || !s->ngram_keys || !s->ngram_refs) {
        snprintf(err, err_bytes, "out of memory");
        ink_close(s); return 1;
    }
    if (pc_sync_stream(s->stream) != PC_OK) {
        snprintf(err, err_bytes, "loading weights: %s", pc_log());
        ink_close(s); return 1;
    }
    memset(s->prof_seconds, 0, sizeof s->prof_seconds);
    memset(s->prof_calls, 0, sizeof s->prof_calls);
    s->pos = 0;
    s->live_len = 0;
    s->swa_valid_from = 0;
    s->dspark_live_len = 0;
    s->dspark_swa_valid_from = 0;
    s->spec_active_idx = -1;
    s->pld_ema2 = 0.25f;
    s->pld_ema3 = 0.50f;
    ink_dspark_open(s, gguf_path);
    if (!s->streaming) { free_buf(&s->stage); s->stage_bytes = 0; }
    if (s->dspark.ready && s->dspark.is_dflash && hp->n_embd == 2304 && !s->no_graph && !s->profile &&
        getenv("INK_NO_EAGER_GRAPHS") == NULL) {
        const int df_cnts[3] = {7, 11, 15};
        for (int ci = 0; ci < 3; ci++) {
            int cnt = df_cnts[ci];
            if (!s->dspark.draft_graph[cnt] && pc_capture_begin(s->stream) == PC_OK) {
                s->capturing = 1;
                int bad = enqueue_dflash_draft_body(s, cnt);
                s->capturing = 0;
                if (bad || pc_capture_end(s->stream, &s->dspark.draft_graph[cnt]) != PC_OK) {
                    if (bad) abort_capture(s);
                    s->dspark.draft_graph[cnt] = NULL;
                }
            }
        }
        int max_warm = s->max_verify_nb < 16 ? s->max_verify_nb : 16;
        for (int nb = 2; nb <= max_warm; nb++) {
            for (int tm = 0; tm < 2; tm++) {
                if (tm == 1 && (nb < 3 || !s->tree_desc_buf)) continue;
                PcGraph *vg = tm ? &s->tree_verify_graph[nb] : &s->verify_graph[nb];
                if (*vg || pc_capture_begin(s->stream) != PC_OK) continue;
                s->capturing = 1; s->spec_recording = 1; s->tree_active = tm;
                int bad = enqueue_body_ex(s, nb, 2, (int)hp->loop_count);
                s->tree_active = 0; s->spec_recording = 0; s->capturing = 0;
                if (bad || pc_capture_end(s->stream, vg) != PC_OK) {
                    if (bad) abort_capture(s);
                    *vg = NULL;
                } else {
                    s->graph_captures++;
                }
            }
        }
    }
    *out = s;
    return 0;
}

static void ink_cuda_secure_zero(void *ptr, size_t len);

void ink_close(InkSession *s) {
    if (!s) return;
    if (s->is_slot_clone) {
        if (s->device_open && s->stream) pc_sync_stream(s->stream);
        for (int il = 0; il < INK_MAX_SLOTS; il++) {
            free_buf(&s->kv_k[il]);
            free_buf(&s->kv_v[il]);
        }
        free_buf(&s->conv_all);
        free_buf(&s->logits);
        free_buf(&s->dev_pos);
        if (s->device_open) {
            for (int i = 0; i < INK_MAX_SNAPS; i++) {
                free_buf(&s->snaps[i].conv_dev);
                free_buf(&s->snaps[i].dspark_taps_dev);
            }
        }
        for (int i = 0; i < INK_MAX_SNAPS; i++) {
            free(s->snaps[i].tokens); free(s->snaps[i].conv_state);
            free(s->snaps[i].logits); free(s->snaps[i].swa_kv);
            free(s->snaps[i].dspark_last_taps); free(s->snaps[i].dspark_swa_kv);
        }
        free(s->logits_host);
        free(s->hidden_host);
        free(s->tok_hist);
        free(s->live_tokens);
        free(s->pred_toks);
        free(s->sess_hist);
        if (s->req_ws_toks && s->req_ws_cap > 0) ink_cuda_secure_zero(s->req_ws_toks, (size_t)s->req_ws_cap * sizeof(int32_t));
        if (s->eff_ws_toks && s->eff_ws_cap > 0) ink_cuda_secure_zero(s->eff_ws_toks, (size_t)s->eff_ws_cap * sizeof(int32_t));
        free(s->req_ws_toks);
        free(s->eff_ws_toks);
        free(s);
        return;
    }
    if (s->device_open) {
        if (s->stream) pc_sync_stream(s->stream);
        if (s->profile && s->total_steps > 0) {
            double sum = 0.0;
            for (int k = 0; k < K_COUNT; k++) sum += s->prof_seconds[k];
            sum += s->prof_stream_seconds;
            fprintf(stderr, "\n[INK_PROFILE %d steps, %.2f ms a step with a wait after every launch]\n", s->total_steps, 1000.0 * sum / s->total_steps);
            for (int k = 0; k < K_COUNT; k++) {
                if (!s->prof_calls[k]) continue;
                fprintf(stderr, "  %-18s %8.3f ms a step (%4.1f%%) %6.1f calls a step\n", k_names[k],
                        1000.0 * s->prof_seconds[k] / s->total_steps, 100.0 * s->prof_seconds[k] / sum,
                        (double)s->prof_calls[k] / s->total_steps);
            }
            for (size_t i = 0; i < sizeof s->prof_mv / sizeof s->prof_mv[0] && s->prof_mv[i].calls; i++)
                fprintf(stderr, "  matvec type %2u %6lld x %-6lld %8.3f ms a step, %6.1f us a call, %5.1f calls a step\n",
                        s->prof_mv[i].type, (long long)s->prof_mv[i].rows, (long long)s->prof_mv[i].cols,
                        1000.0 * s->prof_mv[i].seconds / s->total_steps, 1e6 * s->prof_mv[i].seconds / (double)s->prof_mv[i].calls,
                        (double)s->prof_mv[i].calls / s->total_steps);
            fprintf(stderr, "  %-18s %8.3f ms a step (%4.1f%%)\n", "expert streaming",
                    1000.0 * s->prof_stream_seconds / s->total_steps, 100.0 * s->prof_stream_seconds / sum);
        }
        if (getenv("INK_PROFILE") || getenv("INK_TIMES"))
        fprintf(stderr, "psionic-cuda: %.3f s queueing work, %.3f s in all on the device path\n", s->queue_seconds, s->total_gpu_seconds);
    if (s->streaming && s->expert_hits + s->expert_misses > 0)
            fprintf(stderr, "psionic-cuda: expert cache %llu hits, %llu misses (%.1f%% hit), %.1f MB uploaded\n",
                    (unsigned long long)s->expert_hits, (unsigned long long)s->expert_misses,
                    100.0 * (double)s->expert_hits / (double)(s->expert_hits + s->expert_misses),
                    (double)s->expert_upload_bytes / 1048576.0);
        for (int i = 0; i < 2; i++) {
            if (s->decode_graph[i]) { pc_graph_free(s->decode_graph[i]); s->decode_graph[i] = NULL; }
            if (s->stream_tail[i]) { pc_graph_free(s->stream_tail[i]); s->stream_tail[i] = NULL; }
        }
        if (s->varloop_fast_graph) { pc_graph_free(s->varloop_fast_graph); s->varloop_fast_graph = NULL; }
        for (int i = 0; i < 33; i++) {
            if (s->verify_graph[i]) { pc_graph_free(s->verify_graph[i]); s->verify_graph[i] = NULL; }
            if (s->tree_verify_graph[i]) { pc_graph_free(s->tree_verify_graph[i]); s->tree_verify_graph[i] = NULL; }
        }
        ps_cuda_graph_bucket_invalidate(&s->slot_graph_bucket, pc_graph_free);
        if (s->l2_pinned_bytes > 0 && s->stream) (void)ps_cuda_unpin_l2_window(s->stream);
        for (int il = 0; il < INK_MAX_SLOTS; il++) {
            if (s->stream_seg[il]) { pc_graph_free(s->stream_seg[il]); s->stream_seg[il] = NULL; }
            free_buf(&s->kv_k[il]); free_buf(&s->kv_v[il]);
        }
        for (int ip = 0; ip < 32; ip++) { free_buf(&s->experts[ip].gu); free_buf(&s->experts[ip].dn); }
        if (s->ablate_dirs_in_weights) s->ablate_dirs = 0;
        PcBuffer *scratch[] = {
            &s->weights, &s->stage, &s->output_mxfp8_dev, &s->embd_row, &s->cur, &s->prelude, &s->bank_out,
            &s->blocks, &s->prelude_blk, &s->bank_blk, &s->messages,
            &s->inp3, &s->inp3b, &s->norm_b2, &s->ctrl_gate,
            &s->proj, &s->proj_desc, &s->k_buf, &s->v_buf,
            &s->attn_scores, &s->attn_sk_o, &s->attn_sk_ms, &s->ctrl_inv, &s->attn_out, &s->o_raw, &s->norm_buf, &s->router_logits,
            &s->moe_ids, &s->moe_slots, &s->moe_wts, &s->moe_hid, &s->moe_out,
            &s->x_bf16, &s->x_act_sc, &s->moe_gu_out, &s->moe_hid_bf16, &s->moe_hid_sc, &s->moe_down_out, &s->moe_tasks,
            &s->gu_part, &s->dn_part, &s->mv_part, &s->logits,
            &s->argmax_vals, &s->argmax_ids, &s->argmax_vals_64, &s->argmax_out, &s->top2_out,
            &s->topk_cnt, &s->topk_ids, &s->topk_vals,
            &s->conv_all, &s->varloop_conv_bak, &s->spec_conv_bak, &s->spec_raw_log,
            &s->spec_logits, &s->spec_hidden, &s->spec_argmax_out,
            &s->spec_topk_cnt, &s->spec_topk_ids, &s->spec_topk_vals,
            &s->dev_pos, &s->dummy_f32, &s->oracle_x, &s->ablate_dirs,
            &s->coop_bar, &s->coop_ldesc, &s->ctrl_bf16_dev,
            &s->tree_desc_buf, &s->tree_path_buf, &s->tree_kv_ptrs,
        };
        ink_dspark_close(s);
        for (int i = 0; i < 8; i++) {
            if (s->telem_ev[i]) { pc_destroy_event(s->telem_ev[i]); s->telem_ev[i] = NULL; }
        }
        if (s->telem_moe_ids_host) { pc_host_free(s->telem_moe_ids_host); s->telem_moe_ids_host = NULL; }
        if (s->telem_moe_wts_host) { pc_host_free(s->telem_moe_wts_host); s->telem_moe_wts_host = NULL; }
        if (s->telem_res_host) { pc_host_free(s->telem_res_host); s->telem_res_host = NULL; }
        if (s->dma) { pc_host_free(s->dma); s->dma = NULL; }
        for (int i = 0; i < INK_MAX_SNAPS; i++) {
            free_buf(&s->snaps[i].conv_dev);
            free_buf(&s->snaps[i].dspark_taps_dev);
        }
        for (size_t i = 0; i < sizeof scratch / sizeof *scratch; i++) free_buf(scratch[i]);
        if (s->module) pc_unload(s->module);
        if (s->stream) pc_destroy_stream(s->stream);
    }
    for (int i = 0; i < INK_MAX_SNAPS; i++) {
        free(s->snaps[i].tokens); free(s->snaps[i].conv_state);
        free(s->snaps[i].logits); free(s->snaps[i].swa_kv);
        free(s->snaps[i].dspark_last_taps); free(s->snaps[i].dspark_swa_kv);
    }
    free(s->ablate_emb_dir);
    free(s->logits_host); free(s->hidden_host); free(s->zeros); free(s->moe_tasks_host);
    free(s->tok_hist); free(s->live_tokens); free(s->pred_toks); free(s->sess_hist);
    if (s->ws_toks && s->ws_len > 0) ink_cuda_secure_zero(s->ws_toks, (size_t)s->ws_len * sizeof(int32_t));
    if (s->req_ws_toks && s->req_ws_cap > 0) ink_cuda_secure_zero(s->req_ws_toks, (size_t)s->req_ws_cap * sizeof(int32_t));
    if (s->eff_ws_toks && s->eff_ws_cap > 0) ink_cuda_secure_zero(s->eff_ws_toks, (size_t)s->eff_ws_cap * sizeof(int32_t));
    free(s->ngram_keys); free(s->ngram_refs); free(s->ws_toks); free(s->req_ws_toks); free(s->eff_ws_toks);
    ink_lora_close(&s->lora);
    ink_gguf_close(&s->gguf);
    free(s);
}

static int ink_flush_spec(InkSession *s);

static inline void ink_mark_written_cuda(InkSession *s, int p_end) {
    if (p_end > s->max_pos_written) s->max_pos_written = p_end;
    if (s->swa_cap_min > 0 && p_end - s->swa_cap_min > s->swa_valid_from) {
        s->swa_valid_from = p_end - s->swa_cap_min;
    }
}

static void ink_cuda_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    volatile uint8_t *vp = (volatile uint8_t *)ptr;
    for (size_t i = 0; i < len; i++) vp[i] = 0u;
}

static void ink_cuda_zeroize_snap_slot(InkSession *s, int i) {
    if (!s || i < 0 || i >= INK_MAX_SNAPS) return;
    const InkHParams *hp = &s->gguf.hp;
    if (s->snaps[i].tokens && s->max_ctx > 0) {
        ink_cuda_secure_zero(s->snaps[i].tokens, (size_t)s->max_ctx * sizeof(int32_t));
    }
    if (s->zdr_mode) {
        if (s->snaps[i].conv_state && s->conv_all_elems > 0) {
            ink_cuda_secure_zero(s->snaps[i].conv_state, (size_t)s->conv_all_elems * sizeof(float));
        }
        if (s->snaps[i].conv_dev && s->conv_all_elems > 0 && s->stream) {
            (void)pc_fill(s->snaps[i].conv_dev, 0, s->conv_all_elems, s->stream);
        }
        if (s->snaps[i].logits && hp->n_vocab > 0) {
            ink_cuda_secure_zero(s->snaps[i].logits, (size_t)hp->n_vocab * sizeof(float));
        }
        if (s->snaps[i].dspark_last_taps) {
            ink_cuda_secure_zero(s->snaps[i].dspark_last_taps, 4u * 2304u * sizeof(float));
        }
        if (s->snaps[i].dspark_taps_dev && s->stream) {
            (void)pc_fill(s->snaps[i].dspark_taps_dev, 0, 4u * 2304u, s->stream);
        }
    }
    s->snaps[i].valid = 0;
    s->snaps[i].on_gpu = 0;
    s->snaps[i].pinned = 0;
    s->snaps[i].pos = 0;
    s->snaps[i].has_logits = 0;
    s->snaps[i].swa_win = 0;
    s->snaps[i].dspark_swa_win = 0;
    s->snaps[i].salt_id = 0;
    s->snaps[i].expires_at_ms = 0;
}

static void ink_ngram_rebuild(InkSession *s);

void ink_reset(InkSession *s) {
    if (!s) return;
    if (s->conv_all && s->conv_all_elems > 0) {
        pc_fill(s->conv_all, 0, s->conv_all_elems, s->stream);
    }
    if (s->zdr_mode && s->live_tokens && s->live_len > 0) {
        ink_cuda_secure_zero(s->live_tokens, (size_t)s->live_len * sizeof(int32_t));
    }
    s->pos = 0;
    s->live_len = 0;
    s->live_salt_id = s->cur_salt_id;
    s->max_pos_written = 0;
    s->swa_valid_from = 0;
    s->dspark_live_len = 0;
    s->dspark_swa_valid_from = 0;
    s->tok_hist_len = 0;
    s->ngram_indexed_len = 0;
    s->spec_head = 0;
    s->spec_tail = 0;
    s->spec_active_idx = -1;
    s->conv_pending_nb = 0;
    s->conv_pending_n = 0;
    s->conv_pending_tree = 0;
    s->conv_pending_pos0 = 0;
    s->dspark_pending_tree = 0;
    s->tree_active = 0;
    s->topk_gpu_dirty = 0;
    s->argmax_valid = 0;
    s->top2_valid = 0;
    s->topk_host_valid = 0;
    s->spec_topk_host_valid = 0;
    s->logits_host_valid = 0;
    s->hidden_host_valid = 0;
    s->telemetry_has_sample = 0;
    s->telemetry_probe_valid = 0;
    s->telem_cap_active = 0;
    ink_ngram_rebuild(s);
    for (int i = 0; i < INK_MAX_SNAPS; i++) {
        s->snaps[i].valid = 0;
        s->snaps[i].pinned = 0;
        s->snaps[i].swa_win = 0;
        s->snaps[i].dspark_swa_win = 0;
    }
    if (s->dspark.ready) {
        s->dspark.pos = 0;
        s->dspark.pending_pos0 = 0;
        s->dspark.pending_nb = 0;
        s->dspark.pending_got = 0;
        s->dspark.skip_countdown = 0;
        s->dspark.skip_mult = 1;
        s->dspark.req_rounds = 0;
        s->dspark.req_disabled = 0;
        s->dspark.ema_acc = s->dspark.is_dflash ? 3.5f : 3.0f;
        s->dspark.util_ema = 1.15f;
    }
}

/* The exact shortconv state after n_tokens, so a later request that starts
   with the same tokens resumes there. The KV cache stays on the device:
   positions before the snapshot are not rewritten until the ring wraps. */
void ink_set_prediction(InkSession *s, const int32_t *tokens, int n_tokens) {
    if (!s) return;
    if (!tokens || n_tokens <= 0) { s->pred_len = 0; return; }
    if (n_tokens > 16384) n_tokens = 16384;
    if (n_tokens > s->pred_cap) {
        int32_t *p = (int32_t *)realloc(s->pred_toks, (size_t)n_tokens * sizeof(int32_t));
        if (!p) { s->pred_len = 0; return; }
        s->pred_toks = p;
        s->pred_cap = n_tokens;
    }
    memcpy(s->pred_toks, tokens, (size_t)n_tokens * sizeof(int32_t));
    s->pred_len = n_tokens;
}

void ink_session_set_cache_policy(InkSession *s, uint64_t req_salt_id, int64_t now_ms, int64_t ttl_ms, int zdr_mode) {
    if (!s) return;
    s->cur_salt_id  = req_salt_id;
    s->cur_now_ms   = now_ms;
    s->cache_ttl_ms = (ttl_ms > 0) ? ttl_ms : 0;
    s->zdr_mode     = zdr_mode ? 1 : 0;
    if (s->pos == 0) s->live_salt_id = req_salt_id;
}

int ink_prefix_sweep_expired(InkSession *s, int64_t now_ms) {
    if (!s) return 0;
    int64_t eff_now = (now_ms > 0) ? now_ms : s->cur_now_ms;
    if (eff_now <= 0) return 0;
    int swept = 0;
    for (int i = 0; i < INK_MAX_SNAPS; i++) {
        if (s->snaps[i].valid && s->snaps[i].expires_at_ms > 0 && eff_now >= s->snaps[i].expires_at_ms) {
            ink_cuda_zeroize_snap_slot(s, i);
            swept++;
        }
    }
    return swept;
}

void ink_prefix_save(InkSession *s, const int32_t *tokens, int n_tokens, int save_logits) {
    if (!s || !tokens || n_tokens <= 0 || n_tokens != s->pos || n_tokens > s->max_ctx) return;
    (void)ink_prefix_sweep_expired(s, s->cur_now_ms);
    if (ink_flush_spec(s) != 0) return;
    if (s->dspark.ready && s->dspark.pending_got > 0) ink_dspark_flush_pending(s);
    const InkHParams *hp = &s->gguf.hp;
    int is_pinned = (save_logits == 2);
    int has_lg = (save_logits == 1);

    /* Choose slot: reuse matching (salt_id, pos, pinned), else free slot, else LRU non-pinned (or LRU pinned if is_pinned). */
    int slot = -1;
    for (int i = 0; i < INK_MAX_SNAPS; i++) {
        if (s->snaps[i].valid && s->snaps[i].salt_id == s->cur_salt_id &&
            s->snaps[i].pos == n_tokens && s->snaps[i].pinned == is_pinned) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        for (int i = 0; i < INK_MAX_SNAPS; i++) {
            if (!s->snaps[i].valid) { slot = i; break; }
        }
    }
    if (slot < 0) {
        for (int i = 0; i < INK_MAX_SNAPS; i++) {
            if (!is_pinned && s->snaps[i].pinned) continue;
            if (slot < 0 || s->snaps[i].last_used < s->snaps[slot].last_used) slot = i;
        }
        if (slot < 0) slot = 0;
    }
    if (s->snaps[slot].valid && (s->zdr_mode || s->snaps[slot].salt_id != s->cur_salt_id)) {
        ink_cuda_zeroize_snap_slot(s, slot);
    }

    if (!s->snaps[slot].tokens) {
        s->snaps[slot].tokens = (int32_t *)malloc((size_t)s->max_ctx * sizeof(int32_t));
        s->snaps[slot].conv_state = (float *)malloc(s->conv_all_elems * sizeof(float));
        s->snaps[slot].logits = (float *)malloc((size_t)hp->n_vocab * sizeof(float));
        s->snaps[slot].dspark_last_taps = (float *)malloc((size_t)4 * 2304 * sizeof(float));
        if (!s->snaps[slot].tokens || !s->snaps[slot].conv_state || !s->snaps[slot].logits || !s->snaps[slot].dspark_last_taps) {
            s->snaps[slot].valid = 0;
            return;
        }
    }
    if (has_lg) {
        const float *lg = ink_logits(s);
        if (!lg) { s->snaps[slot].valid = 0; return; }
        memcpy(s->snaps[slot].logits, lg, (size_t)hp->n_vocab * sizeof(float));
    }
    memcpy(s->snaps[slot].tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    int save_ds = (s->dspark.ready && s->dspark.pos == n_tokens);
    if (!is_pinned && save_logits == 3 && !s->is_slot_clone) {
        if (!s->snaps[slot].conv_dev) {
            if (pc_alloc(s->conv_all_elems * 4, &s->snaps[slot].conv_dev) != PC_OK) s->snaps[slot].conv_dev = 0;
        }
        if (save_ds && !s->snaps[slot].dspark_taps_dev) {
            if (pc_alloc(4 * 2304 * 4, &s->snaps[slot].dspark_taps_dev) != PC_OK) s->snaps[slot].dspark_taps_dev = 0;
        }
        if (s->snaps[slot].conv_dev && (!save_ds || s->snaps[slot].dspark_taps_dev)) {
            PcStatus dst = pc_copy_d2d(s->snaps[slot].conv_dev, s->conv_all, s->conv_all_elems * 4, s->stream);
            if (dst == PC_OK && save_ds) {
                dst = pc_copy_d2d(s->snaps[slot].dspark_taps_dev, s->dspark.last_taps, 4 * 2304 * 4, s->stream);
            }
            if (dst == PC_OK) {
                s->snaps[slot].swa_win = 0;
                s->snaps[slot].dspark_swa_win = 0;
                s->snaps[slot].pos = n_tokens;
                s->snaps[slot].has_logits = 0;
                s->snaps[slot].has_dspark = save_ds;
                s->snaps[slot].on_gpu = 1;
                s->snaps[slot].pinned = 0;
                s->snaps[slot].last_used = ++s->snap_clock;
                s->snaps[slot].salt_id = s->cur_salt_id;
                s->snaps[slot].expires_at_ms = (s->cache_ttl_ms > 0 && s->cur_now_ms > 0) ? (s->cur_now_ms + s->cache_ttl_ms) : 0;
                s->snaps[slot].valid = 1;
                s->live_salt_id = s->cur_salt_id;
                return;
            }
        }
    }
    s->snaps[slot].on_gpu = 0;
    PcStatus st = pc_download(s->snaps[slot].conv_state, s->conv_all, s->conv_all_elems * 4, s->stream);
    if (st == PC_OK && save_ds) {
        st = pc_download(s->snaps[slot].dspark_last_taps, s->dspark.last_taps, 4 * 2304 * 4, s->stream);
    }

    /* Optional host-RAM SWA KV window backup so pinned system/early checkpoints survive SWA ring wraps. */
    s->snaps[slot].swa_win = 0;
    s->snaps[slot].dspark_swa_win = 0;
    int swa_slots = 0;
    for (int il = 0; il < s->n_slots; il++) {
        int ip = (il < hp->n_phys) ? il : (int)(hp->loop_start + (il - hp->n_phys) % (hp->loop_end - hp->loop_start));
        if (hp->is_swa[ip]) swa_slots++;
    }
    int n_swa_alloc = 0;
    for (int i = 0; i < INK_MAX_SNAPS; i++) {
        if (s->snaps[i].swa_kv) n_swa_alloc++;
    }
    int want_swa = (st == PC_OK && swa_slots > 0 && hp->swa > 0 &&
                    (is_pinned || s->snaps[slot].swa_kv != NULL || n_swa_alloc < INK_MAX_SWA_SNAPS));
    if (want_swa) {
        size_t n_kv = (size_t)hp->n_head_kv * (size_t)hp->head_dim;
        size_t kv_b_per_tok = s->kv_fp8 ? n_kv : (n_kv * 2);
        size_t swa_bytes = (size_t)swa_slots * (size_t)hp->swa * kv_b_per_tok * 2;
        if (!s->snaps[slot].swa_kv && (is_pinned || n_swa_alloc < INK_MAX_SWA_SNAPS)) {
            s->snaps[slot].swa_kv = (uint8_t *)malloc(swa_bytes);
        }
        if (s->snaps[slot].swa_kv) {
            int win = (n_tokens < (int)hp->swa) ? n_tokens : (int)hp->swa;
            int p0 = n_tokens - win;
            uint8_t *sd = s->snaps[slot].swa_kv;
            for (int il = 0; st == PC_OK && il < s->n_slots; il++) {
                int ip = (il < hp->n_phys) ? il : (int)(hp->loop_start + (il - hp->n_phys) % (hp->loop_end - hp->loop_start));
                if (!hp->is_swa[ip]) continue;
                int cap = s->kv_cap[il];
                int r0 = p0 % cap;
                int first = (r0 + win <= cap) ? win : (cap - r0);
                int second = win - first;
                size_t b1 = (size_t)first * kv_b_per_tok;
                size_t b2 = (size_t)second * kv_b_per_tok;
                st = pc_download(sd, s->kv_k[il] + (uint64_t)((size_t)r0 * kv_b_per_tok), b1, s->stream);
                if (st == PC_OK && b2 > 0) st = pc_download(sd + b1, s->kv_k[il], b2, s->stream);
                sd += (size_t)win * kv_b_per_tok;
                if (st == PC_OK) st = pc_download(sd, s->kv_v[il] + (uint64_t)((size_t)r0 * kv_b_per_tok), b1, s->stream);
                if (st == PC_OK && b2 > 0) st = pc_download(sd + b1, s->kv_v[il], b2, s->stream);
                sd += (size_t)win * kv_b_per_tok;
            }
            if (st == PC_OK) s->snaps[slot].swa_win = win;
        }
        if (st == PC_OK && save_ds && s->snaps[slot].swa_kv) {
            int n_dl = s->dspark.is_dflash ? s->dspark.df_nlayers : 3;
            int n_swa_dl = (n_dl > 1) ? (n_dl - 1) : 1;
            size_t dkv_b = s->dspark.kv_fp8 ? 1024 : 2048;
            if (!s->snaps[slot].dspark_swa_kv) {
                s->snaps[slot].dspark_swa_kv = (uint8_t *)malloc((size_t)n_swa_dl * 2 * 1024 * dkv_b);
            }
            if (s->snaps[slot].dspark_swa_kv) {
                int ds_win = (n_tokens < 1024) ? n_tokens : 1024;
                int ds_p0 = n_tokens - ds_win;
                uint8_t *sd = s->snaps[slot].dspark_swa_kv;
                for (int li = 0; st == PC_OK && li < n_dl; li++) {
                    const CudaDsparkLayer *L = &s->dspark.layers[li];
                    if (!L->is_swa) continue;
                    int cap = L->kv_cap;
                    int r0 = ds_p0 % cap;
                    int first = (r0 + ds_win <= cap) ? ds_win : (cap - r0);
                    int second = ds_win - first;
                    size_t b1 = (size_t)first * dkv_b;
                    size_t b2 = (size_t)second * dkv_b;
                    st = pc_download(sd, L->kv_k + (uint64_t)((size_t)r0 * dkv_b), b1, s->stream);
                    if (st == PC_OK && b2 > 0) st = pc_download(sd + b1, L->kv_k, b2, s->stream);
                    sd += (size_t)ds_win * dkv_b;
                    if (st == PC_OK) st = pc_download(sd, L->kv_v + (uint64_t)((size_t)r0 * dkv_b), b1, s->stream);
                    if (st == PC_OK && b2 > 0) st = pc_download(sd + b1, L->kv_v, b2, s->stream);
                    sd += (size_t)ds_win * dkv_b;
                }
                if (st == PC_OK) s->snaps[slot].dspark_swa_win = ds_win;
            }
        }
    }

    if (st == PC_OK) st = pc_sync_stream(s->stream);
    if (st != PC_OK) { s->snaps[slot].valid = 0; return; }
    s->snaps[slot].pos = n_tokens;
    s->snaps[slot].has_logits = has_lg ? 1 : 0;
    s->snaps[slot].has_dspark = save_ds;
    s->snaps[slot].pinned = is_pinned ? 1 : 0;
    s->snaps[slot].last_used = ++s->snap_clock;
    s->snaps[slot].salt_id = s->cur_salt_id;
    s->snaps[slot].expires_at_ms = (s->cache_ttl_ms > 0 && s->cur_now_ms > 0) ? (s->cur_now_ms + s->cache_ttl_ms) : 0;
    s->snaps[slot].valid = 1;
    s->live_salt_id = s->cur_salt_id;
}

int ink_prefix_restore(InkSession *s, const int32_t *tokens, int n_tokens) {
    if (!s) return 0;
    (void)ink_prefix_sweep_expired(s, s->cur_now_ms);
    if (!tokens || n_tokens <= 0) { ink_reset(s); return 0; }
    const InkHParams *hp = &s->gguf.hp;
    int best = -1;
    int best_need_swa = 0;
    for (int i = 0; i < INK_MAX_SNAPS; i++) {
        if (!s->snaps[i].valid) continue;
        if (s->snaps[i].salt_id != s->cur_salt_id || s->live_salt_id != s->cur_salt_id) continue;
        if (s->snaps[i].expires_at_ms > 0 && s->cur_now_ms >= s->snaps[i].expires_at_ms) continue;
        int sp = s->snaps[i].pos;
        if (sp <= 0 || sp > n_tokens) continue;
        if (sp == n_tokens && !s->snaps[i].has_logits) continue;
        if (sp > s->live_len || !s->live_tokens) continue;
        if (memcmp(s->live_tokens, s->snaps[i].tokens, (size_t)sp * sizeof(int32_t)) != 0) continue;
        if (memcmp(s->snaps[i].tokens, tokens, (size_t)sp * sizeof(int32_t)) != 0) continue;
        int oldest_needed = (sp >= (int)hp->swa) ? (sp - (int)hp->swa + 1) : 0;
        int swa_still_live = (oldest_needed >= s->swa_valid_from);
        int need_win = (sp < (int)hp->swa) ? sp : (int)hp->swa;
        int has_swa_backup = (s->snaps[i].swa_kv != NULL && s->snaps[i].swa_win >= need_win);
        if (!swa_still_live && !has_swa_backup) continue;
        if (best < 0 || sp > s->snaps[best].pos) {
            best = i;
            best_need_swa = !swa_still_live;
        }
    }
    if (best < 0) { ink_reset(s); return 0; }
    s->spec_head = 0;
    s->spec_tail = 0;
    s->telemetry_has_sample = 0;
    s->spec_active_idx = -1;
    s->conv_pending_nb = 0;
    s->conv_pending_n = 0;
    int sp = s->snaps[best].pos;
    PcStatus st = (s->snaps[best].on_gpu && s->snaps[best].conv_dev)
        ? pc_copy_d2d(s->conv_all, s->snaps[best].conv_dev, s->conv_all_elems * 4, s->stream)
        : pc_upload(s->conv_all, s->snaps[best].conv_state, s->conv_all_elems * 4, s->stream);
    if (st == PC_OK && best_need_swa && s->snaps[best].swa_kv) {
        size_t n_kv = (size_t)hp->n_head_kv * (size_t)hp->head_dim;
        size_t kv_b_per_tok = s->kv_fp8 ? n_kv : (n_kv * 2);
        int win = s->snaps[best].swa_win;
        int p0 = sp - win;
        const uint8_t *ss = s->snaps[best].swa_kv;
        for (int il = 0; st == PC_OK && il < s->n_slots; il++) {
            int ip = (il < hp->n_phys) ? il : (int)(hp->loop_start + (il - hp->n_phys) % (hp->loop_end - hp->loop_start));
            if (!hp->is_swa[ip]) continue;
            int cap = s->kv_cap[il];
            int r0 = p0 % cap;
            int first = (r0 + win <= cap) ? win : (cap - r0);
            int second = win - first;
            size_t b1 = (size_t)first * kv_b_per_tok;
            size_t b2 = (size_t)second * kv_b_per_tok;
            st = pc_upload(s->kv_k[il] + (uint64_t)((size_t)r0 * kv_b_per_tok), ss, b1, s->stream);
            if (st == PC_OK && b2 > 0) st = pc_upload(s->kv_k[il], ss + b1, b2, s->stream);
            ss += (size_t)win * kv_b_per_tok;
            if (st == PC_OK) st = pc_upload(s->kv_v[il] + (uint64_t)((size_t)r0 * kv_b_per_tok), ss, b1, s->stream);
            if (st == PC_OK && b2 > 0) st = pc_upload(s->kv_v[il], ss + b1, b2, s->stream);
            ss += (size_t)win * kv_b_per_tok;
        }
        if (st == PC_OK) {
            s->swa_valid_from = p0;
            s->max_pos_written = sp;
        }
    }
    int ds_restored = 0;
    int ds_new_swa_valid_from = s->dspark_swa_valid_from;
    if (st == PC_OK && s->dspark.ready && s->snaps[best].has_dspark &&
        s->snaps[best].dspark_last_taps && sp <= s->dspark_live_len) {
        int ds_oldest = (sp > 1024) ? (sp - 1024) : 0;
        int ds_need_win = (sp < 1024) ? sp : 1024;
        int ds_swa_live = (ds_oldest >= s->dspark_swa_valid_from);
        int ds_has_backup = (s->snaps[best].dspark_swa_kv != NULL && s->snaps[best].dspark_swa_win >= ds_need_win);
        if (ds_swa_live || ds_has_backup) {
            if (!ds_swa_live) {
                int n_dl = s->dspark.is_dflash ? s->dspark.df_nlayers : 3;
                size_t dkv_b = s->dspark.kv_fp8 ? 1024 : 2048;
                int ds_win = s->snaps[best].dspark_swa_win;
                int ds_p0 = sp - ds_win;
                const uint8_t *ss = s->snaps[best].dspark_swa_kv;
                for (int li = 0; st == PC_OK && li < n_dl; li++) {
                    const CudaDsparkLayer *L = &s->dspark.layers[li];
                    if (!L->is_swa) continue;
                    int cap = L->kv_cap;
                    int r0 = ds_p0 % cap;
                    int first = (r0 + ds_win <= cap) ? ds_win : (cap - r0);
                    int second = ds_win - first;
                    size_t b1 = (size_t)first * dkv_b;
                    size_t b2 = (size_t)second * dkv_b;
                    st = pc_upload(L->kv_k + (uint64_t)((size_t)r0 * dkv_b), ss, b1, s->stream);
                    if (st == PC_OK && b2 > 0) st = pc_upload(L->kv_k, ss + b1, b2, s->stream);
                    ss += (size_t)ds_win * dkv_b;
                    if (st == PC_OK) st = pc_upload(L->kv_v + (uint64_t)((size_t)r0 * dkv_b), ss, b1, s->stream);
                    if (st == PC_OK && b2 > 0) st = pc_upload(L->kv_v, ss + b1, b2, s->stream);
                    ss += (size_t)ds_win * dkv_b;
                }
                ds_new_swa_valid_from = ds_p0;
            }
            if (st == PC_OK) {
                st = (s->snaps[best].on_gpu && s->snaps[best].dspark_taps_dev)
                    ? pc_copy_d2d(s->dspark.last_taps, s->snaps[best].dspark_taps_dev, 4 * 2304 * 4, s->stream)
                    : pc_upload(s->dspark.last_taps, s->snaps[best].dspark_last_taps, 4 * 2304 * 4, s->stream);
                if (st == PC_OK) ds_restored = 1;
            }
        }
    }
    if (st == PC_OK) st = pc_sync_stream(s->stream);
    if (st != PC_OK) { ink_reset(s); return 0; }
    if (s->dspark.ready) {
        s->dspark.pos = ds_restored ? sp : -1;
        s->dspark_live_len = ds_restored ? sp : 0;
        s->dspark_swa_valid_from = ds_restored ? ds_new_swa_valid_from : 0;
        s->dspark.pending_pos0 = 0;
        s->dspark.pending_nb = 0;
        s->dspark.pending_got = 0;
        s->dspark.skip_countdown = 0;
        s->dspark.skip_mult = 1;
        s->dspark.req_rounds = 0;
        s->dspark.req_disabled = 0;
        s->dspark.ema_acc = s->dspark.is_dflash ? 3.5f : 3.0f;
        s->dspark.util_ema = 1.15f;
    }
    if (sp == n_tokens && s->snaps[best].has_logits) {
        memcpy(s->logits_host, s->snaps[best].logits, (size_t)hp->n_vocab * sizeof(float));
        s->logits_host_valid = 1;
    } else {
        s->logits_host_valid = 0;
    }
    s->argmax_valid = 0;
    s->top2_valid = 0;
    s->topk_host_valid = 0;
    s->spec_topk_host_valid = 0;
    s->hidden_host_valid = 0;
    if (s->tok_hist && sp <= s->max_ctx) {
        memcpy(s->tok_hist, tokens, (size_t)sp * sizeof(int32_t));
        s->tok_hist_len = sp;
        s->ngram_indexed_len = 0;
        ink_ngram_rebuild(s);
    }
    s->pos = sp;
    s->live_len = sp;
    s->snaps[best].last_used = ++s->snap_clock;
    for (int i = 0; i < INK_MAX_SNAPS; i++) {
        if (i != best && s->snaps[i].valid && s->snaps[i].pos > sp) s->snaps[i].valid = 0;
    }
    return sp;
}

static void abort_capture(InkSession *s) {
    if (!s->capturing) return;
    PcGraph tmp = NULL;
    pc_capture_end(s->stream, &tmp);
    if (tmp) pc_graph_free(tmp);
    s->capturing = 0;
    s->spec_recording = 0;
}

static int dispatch_output_logits(InkSession *s, int64_t np, int n_blocks) {
    const InkHParams *hp = &s->gguf.hp;
    int64_t d = hp->n_embd;
    int64_t stack = (int64_t)s->batch * d;
    int64_t nv = hp->n_vocab_unpadded > 0 ? hp->n_vocab_unpadded : hp->n_vocab;
    int64_t last = (np - 1) * d;
    int mma_lm = (!s->no_mma && !s->oracle_q8 && !s->no_tables && (d % 32) == 0 &&
                  (s->output_mxfp8 || s->output_iq4 || s->gguf.output.type == INK_GGML_Q8_0));
    if (mma_lm && !s->output_mxfp8 && !s->output_iq4 && s->gguf.output.type == INK_GGML_Q8_0 &&
        s->dp4a_q8_ready && d <= 2304) {
        int64_t blocks = d / 32;
        int64_t lrows = (int64_t)(s->gguf.output.nbytes / (uint64_t)(blocks * 34));
        int64_t rtiles = (nv + 31) / 32;
        PcArg margs[18] = {
            a_int(d), a_int(n_blocks), a_int(1), a_int(1), a_int(stack),
            a_int(1), a_int(1), a_f32(hp->rms_eps),
            a_int(arena_at(s, &s->gguf.out_norm)), a_int(0), a_int(0),
            a_f32v(s->blocks, last, INK_MAX_BLOCKS * stack - last),
            a_f32v(s->cur, last, d),
            a_tensor_f32(s, &s->gguf.out_res_query),
            a_arena(s),
            a_f32v(s->norm_buf, 0, d),
            a_u32v(s->x_bf16, 0, d / 4),
            a_u16v(s->x_act_sc, 0, blocks),
        };
        PcStatus st1 = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_mix_rmsn_q8_1, 1, 768, margs, 18, s->stream, 1)
            : pc_launch_groups(s->k_tc_mix_rmsn_q8_1, 1, 768, margs, 18, s->stream);
        if (st1 != PC_OK) return host_fail(s, "ink_tc_mix_rmsn_q8_1(out1)");
        if (s->k_tc_q8_gemm_s8mma_nb16) {
            int64_t rtiles64 = (nv + 63) / 64;
            PcArg gargs[10] = {
                a_int(nv), a_int(lrows), a_int(d), a_int(1), a_int(1),
                a_view(s->output_dev, 0, lrows * blocks * 8),
                a_view(s->output_dev, lrows * blocks * 32, lrows * blocks),
                a_u32v(s->x_bf16, 0, d / 4),
                a_u16v(s->x_act_sc, 0, blocks),
                a_f32v(s->logits, 0, nv),
            };
            PcStatus st2 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_q8_gemm_s8mma_nb16, rtiles64, 128, gargs, 10, s->stream, 1)
                : pc_launch_groups(s->k_tc_q8_gemm_s8mma_nb16, rtiles64, 128, gargs, 10, s->stream);
            if (st2 != PC_OK) return host_fail(s, "ink_tc_q8_gemm_s8mma_nb16(out1)");
        } else {
            PcArg gargs[10] = {
                a_int(nv), a_int(lrows), a_int(d), a_int(1), a_int(1),
                a_view(s->output_dev, 0, lrows * blocks * 8),
                a_view(s->output_dev, lrows * blocks * 32, lrows * blocks),
                a_u32v(s->x_bf16, 0, d / 4),
                a_u16v(s->x_act_sc, 0, blocks),
                a_f32v(s->logits, 0, nv),
            };
            PcStatus st2 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_q8_gemm_dp4a_nb16_sk, rtiles, 64, gargs, 10, s->stream, 1)
                : pc_launch_groups(s->k_tc_q8_gemm_dp4a_nb16_sk, rtiles, 64, gargs, 10, s->stream);
            if (st2 != PC_OK) return host_fail(s, "ink_tc_q8_gemm_dp4a_nb16_sk(out1)");
        }
    } else {
        CALL(s, K_MIX, 1, a_int(d), a_int(n_blocks), a_int(1), a_int(stack),
             a_f32v(s->blocks, last, INK_MAX_BLOCKS * stack - last),
             a_f32v(s->cur, last, d),
             a_tensor_f32(s, &s->gguf.out_res_query),
             a_f32v(s->norm_buf, 0, d));
        if (mma_lm && s->output_mxfp8 && s->output_mxfp8_dev && (d % 128) == 0) {
            int64_t n_k128 = d / 128, rtiles = (nv + 63) / 64;
            CALL(s, K_RMSN_MXFP8, 1, a_int(d), a_int(1), a_int(d), a_int(0), a_int(1), a_f32(hp->rms_eps),
                 a_int(arena_at(s, &s->gguf.out_norm)), a_int(0), a_int(0), a_arena(s),
                 a_f32v(s->norm_buf, 0, d), a_f32v(s->norm_buf, 0, d),
                 a_u32v(s->x_bf16, 0, d / 4), a_u32v(s->x_act_sc, 0, n_k128));
            CALL(s, K_SM120_MXFP8_GEMM_NB8_SK, rtiles,
                 a_int(nv), a_int(d), a_int(1), a_int(1),
                 a_view(s->output_mxfp8_dev, 0, nv * (d / 4)), a_view(s->output_mxfp8_dev, nv * d, nv * n_k128),
                 a_u32v(s->x_bf16, 0, d / 4), a_u32v(s->x_act_sc, 0, n_k128),
                 a_f32v(s->logits, 0, nv));
        } else if (mma_lm) {
            CALL(s, K_RMSN_BF16, 1, a_int(d), a_int(1), a_int(d), a_int(0), a_int(1), a_f32(hp->rms_eps),
                 a_int(arena_at(s, &s->gguf.out_norm)), a_int(0), a_int(0), a_arena(s),
                 a_f32v(s->norm_buf, 0, d), a_f32v(s->norm_buf, 0, d), a_u32v(s->x_bf16, 0, d / 2));
            if (s->output_iq4) {
                int64_t blocks = d / 32;
                int64_t lrows = (int64_t)(s->gguf.output.nbytes / (uint64_t)(blocks * 34));
                CALL(s, K_IQ4_MMA_NB8_SK, (nv + 15) / 16, a_int(nv), a_int(lrows), a_int(d), a_int(1), a_int(1),
                     a_view(s->output_dev, 0, lrows * blocks * 4),
                     a_view(s->output_dev, lrows * blocks * 16, lrows * blocks),
                     a_u32v(s->x_bf16, 0, d / 2), a_f32v(s->logits, 0, nv));
            } else {
                if (dispatch_q8_mma(s, &s->gguf.output, 1, nv, d, 0, s->x_bf16, 0, s->logits, 0) != 0) return 1;
            }
        } else {
            CALL(s, K_RMSNORM, 1, a_int(d), a_int(1), a_f32(hp->rms_eps),
                 a_f32v(s->norm_buf, 0, d), a_tensor_f32(s, &s->gguf.out_norm), a_f32v(s->norm_buf, 0, d));
            if (s->output_iq4) {
                int64_t blocks = d / 32;
                int64_t lrows = (int64_t)(s->gguf.output.nbytes / (uint64_t)(blocks * 34));
                CALL(s, K_DVQ, (nv + 31) / 32, a_int(nv), a_int(lrows), a_int(d), a_int(0), a_int(0),
                     a_view(s->output_dev, 0, lrows * blocks * 4),
                     a_view(s->output_dev, lrows * blocks * 16, lrows * blocks),
                     a_f32v(s->norm_buf, 0, d), a_f32v(s->logits, 0, nv));
            } else {
                if (dispatch_mv(s, &s->gguf.output, 1, nv, d, 0, s->norm_buf, 0, s->logits, 0) != 0) return 1;
            }
        }
    }
    if (s->k_tc_softcap_top2_s1 && s->k_tc_top2_s2 && !s->profile) {
        PcArg s1a[5] = {
            a_int(nv), a_f32(hp->logit_softcap),
            a_f32v(s->logits, 0, nv),
            a_f32v(s->argmax_vals, 0, 128),
            a_u32v(s->argmax_ids, 0, 128),
        };
        PcArg s2a[6] = {
            a_int(64),
            a_f32v(s->argmax_vals, 0, 128),
            a_u32v(s->argmax_ids, 0, 128),
            a_f32v(s->argmax_vals_64, 0, 64),
            a_u32v(s->argmax_out, 0, 1),
            a_u32v(s->top2_out, 0, 4),
        };
        PcStatus st1 = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_softcap_top2_s1, 64, 256, s1a, 5, s->stream, 1)
            : pc_launch_groups(s->k_tc_softcap_top2_s1, 64, 256, s1a, 5, s->stream);
        PcStatus st2 = (st1 == PC_OK)
            ? (s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_top2_s2, 1, 64, s2a, 6, s->stream, 1)
                : pc_launch_groups(s->k_tc_top2_s2, 1, 64, s2a, 6, s->stream))
            : st1;
        if (st2 != PC_OK) return host_fail(s, "ink_tc_softcap_top2");
        s->topk_gpu_dirty = 1;
        return 0;
    }
    s->topk_gpu_dirty = 0;
    if (hp->logit_softcap > 0.0f) {
        CALL(s, K_SOFTCAP, nv, a_int(nv), a_f32(hp->logit_softcap), a_f32v(s->logits, 0, nv));
    }
    CALL(s, K_TOP2_S1, 64, a_int(nv), a_f32v(s->logits, 0, nv),
         a_f32v(s->argmax_vals, 0, 128), a_u32v(s->argmax_ids, 0, 128));
    CALL(s, K_TOP2_S2, 1, a_int(64), a_f32v(s->argmax_vals, 0, 128),
         a_u32v(s->argmax_ids, 0, 128), a_f32v(s->argmax_vals_64, 0, 64),
         a_u32v(s->argmax_out, 0, 1), a_u32v(s->top2_out, 0, 4));
    CALL(s, K_TOPK_FILTER, 256, a_int(nv), a_f32(16.0f), a_f32v(s->argmax_vals_64, 0, 64),
         a_f32v(s->logits, 0, nv), a_u32v(s->topk_cnt, 0, 256),
         a_u32v(s->topk_ids, 0, 256 * 16), a_f32v(s->topk_vals, 0, 256 * 16));
    return 0;
}

/* Multi-token output mix -> out_norm -> BF16 Tensor Core lm_head -> softcap -> per-token GPU argmax + sparse top-k. */
static int dispatch_spec_logits(InkSession *s, int64_t np, int n_blocks) {
    const InkHParams *hp = &s->gguf.hp;
    int64_t d = hp->n_embd;
    int64_t stack = (int64_t)s->batch * d;
    int64_t nv = hp->n_vocab_unpadded > 0 ? hp->n_vocab_unpadded : hp->n_vocab;
    int mxfp8_out_fused = (!s->no_mma && !s->oracle_q8 && s->output_mxfp8 && s->output_mxfp8_dev &&
                           (d % 128) == 0 && d <= 2304 && np <= 16 && s->k_tc120_mix_rmsn_mxfp8 && !s->profile);
    int dp4a_out_fused = (!mxfp8_out_fused && !s->output_mxfp8 && !s->output_iq4 &&
                          s->gguf.output.type == INK_GGML_Q8_0 && s->dp4a_q8_ready &&
                          (d % 32) == 0 && d <= 2304 && np <= 32);
    if (mxfp8_out_fused) {
        int64_t n_k128 = d / 128, rtiles = (nv + 63) / 64;
        PcArg margs[18] = {
            a_int(d), a_int(n_blocks), a_int(1), a_int(np), a_int(stack),
            a_int(1), a_int(1), a_f32(hp->rms_eps),
            a_int(arena_at(s, &s->gguf.out_norm)), a_int(0), a_int(0),
            a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
            a_f32v(s->cur, 0, np * d),
            a_tensor_f32(s, &s->gguf.out_res_query),
            a_arena(s),
            a_f32v(s->spec_hidden, 0, np * d),
            a_u32v(s->x_bf16, 0, np * (d / 4)),
            a_u32v(s->x_act_sc, 0, np * n_k128),
        };
        PcStatus st = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc120_mix_rmsn_mxfp8, np, 256, margs, 18, s->stream, 1)
            : pc_launch_groups(s->k_tc120_mix_rmsn_mxfp8, np, 256, margs, 18, s->stream);
        if (st != PC_OK) return host_fail(s, "ink_tc120_mix_rmsn_mxfp8(out)");
        CALL(s, K_SM120_MXFP8_GEMM_NB8_SK, rtiles * ((np + 15) / 16),
             a_int(nv), a_int(d), a_int(np), a_int(1),
             a_view(s->output_mxfp8_dev, 0, nv * (d / 4)), a_view(s->output_mxfp8_dev, nv * d, nv * n_k128),
             a_u32v(s->x_bf16, 0, np * (d / 4)), a_u32v(s->x_act_sc, 0, np * n_k128),
             a_f32v(s->spec_logits, 0, np * nv));
    } else if (dp4a_out_fused) {
        int64_t blocks = d / 32;
        int64_t lrows = (int64_t)(s->gguf.output.nbytes / (uint64_t)(blocks * 34));
        int64_t rtiles = (nv + 31) / 32;
        PcArg margs[18] = {
            a_int(d), a_int(n_blocks), a_int(1), a_int(np), a_int(stack),
            a_int(1), a_int(1), a_f32(hp->rms_eps),
            a_int(arena_at(s, &s->gguf.out_norm)), a_int(0), a_int(0),
            a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
            a_f32v(s->cur, 0, np * d),
            a_tensor_f32(s, &s->gguf.out_res_query),
            a_arena(s),
            a_f32v(s->spec_hidden, 0, np * d),
            a_u32v(s->x_bf16, 0, np * (d / 4)),
            a_u16v(s->x_act_sc, 0, np * blocks),
        };
        PcStatus st1 = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_mix_rmsn_q8_1, np, 768, margs, 18, s->stream, 1)
            : pc_launch_groups(s->k_tc_mix_rmsn_q8_1, np, 768, margs, 18, s->stream);
        if (st1 != PC_OK) return host_fail(s, "ink_tc_mix_rmsn_q8_1(out_spec)");
        if (np >= 1 && s->k_tc_q8_gemm_s8mma_nb16) {
            int64_t rtiles64 = (nv + 63) / 64;
            PcArg gargs[10] = {
                a_int(nv), a_int(lrows), a_int(d), a_int(np), a_int(1),
                a_view(s->output_dev, 0, lrows * blocks * 8),
                a_view(s->output_dev, lrows * blocks * 32, lrows * blocks),
                a_u32v(s->x_bf16, 0, np * (d / 4)),
                a_u16v(s->x_act_sc, 0, np * blocks),
                a_f32v(s->spec_logits, 0, np * nv),
            };
            PcStatus st2 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_q8_gemm_s8mma_nb16, rtiles64 * ((np + 15) / 16), 128, gargs, 10, s->stream, 1)
                : pc_launch_groups(s->k_tc_q8_gemm_s8mma_nb16, rtiles64 * ((np + 15) / 16), 128, gargs, 10, s->stream);
            if (st2 != PC_OK) return host_fail(s, "ink_tc_q8_gemm_s8mma_nb16(out_spec)");
        } else {
            PcArg gargs[10] = {
                a_int(nv), a_int(lrows), a_int(d), a_int(np), a_int(1),
                a_view(s->output_dev, 0, lrows * blocks * 8),
                a_view(s->output_dev, lrows * blocks * 32, lrows * blocks),
                a_u32v(s->x_bf16, 0, np * (d / 4)),
                a_u16v(s->x_act_sc, 0, np * blocks),
                a_f32v(s->spec_logits, 0, np * nv),
            };
            PcStatus st2 = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_q8_gemm_dp4a_nb16_sk, rtiles * ((np + 7) / 8), 64, gargs, 10, s->stream, 1)
                : pc_launch_groups(s->k_tc_q8_gemm_dp4a_nb16_sk, rtiles * ((np + 7) / 8), 64, gargs, 10, s->stream);
            if (st2 != PC_OK) return host_fail(s, "ink_tc_q8_gemm_dp4a_nb16_sk(out_spec)");
        }
    } else {
        CALL(s, K_MIX, np, a_int(d), a_int(n_blocks), a_int(1), a_int(stack),
             a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
             a_f32v(s->cur, 0, np * d),
             a_tensor_f32(s, &s->gguf.out_res_query),
             a_f32v(s->spec_hidden, 0, np * d));
        if (!s->no_mma && !s->oracle_q8 && s->output_mxfp8 && s->output_mxfp8_dev && (d % 128) == 0 && np <= 16) {
            int64_t n_k128 = d / 128, rtiles = (nv + 63) / 64;
            CALL(s, K_RMSN_MXFP8, np, a_int(d), a_int(np), a_int(np * d), a_int(0), a_int(1), a_f32(hp->rms_eps),
                 a_int(arena_at(s, &s->gguf.out_norm)), a_int(0), a_int(0), a_arena(s),
                 a_f32v(s->spec_hidden, 0, np * d), a_f32v(s->spec_hidden, 0, np * d),
                 a_u32v(s->x_bf16, 0, np * (d / 4)), a_u32v(s->x_act_sc, 0, np * n_k128));
            CALL(s, K_SM120_MXFP8_GEMM_NB8_SK, rtiles * ((np + 15) / 16),
                 a_int(nv), a_int(d), a_int(np), a_int(1),
                 a_view(s->output_mxfp8_dev, 0, nv * (d / 4)), a_view(s->output_mxfp8_dev, nv * d, nv * n_k128),
                 a_u32v(s->x_bf16, 0, np * (d / 4)), a_u32v(s->x_act_sc, 0, np * n_k128),
                 a_f32v(s->spec_logits, 0, np * nv));
        } else if (!s->no_mma && !s->oracle_q8 && d % 32 == 0 && (s->output_iq4 || s->gguf.output.type == INK_GGML_Q8_0)) {
            CALL(s, K_RMSN_BF16, np, a_int(d), a_int(np), a_int(np * d), a_int(0), a_int(1), a_f32(hp->rms_eps),
                 a_int(arena_at(s, &s->gguf.out_norm)), a_int(0), a_int(0), a_arena(s),
                 a_f32v(s->spec_hidden, 0, np * d), a_f32v(s->spec_hidden, 0, np * d),
                 a_u32v(s->x_bf16, 0, np * (d / 2)));
            if (s->output_iq4) {
                int64_t blocks = d / 32;
                int64_t lrows = (int64_t)(s->gguf.output.nbytes / (uint64_t)(blocks * 34));
                for (int64_t t0 = 0; t0 < np; t0 += 8) {
                    int64_t tn = (np - t0 < 8) ? (np - t0) : 8;
                    CALL(s, K_IQ4_MMA_NB8_SK, (nv + 15) / 16, a_int(nv), a_int(lrows), a_int(d), a_int(tn), a_int(1),
                         a_view(s->output_dev, 0, lrows * blocks * 4),
                         a_view(s->output_dev, lrows * blocks * 16, lrows * blocks),
                         a_u32v(s->x_bf16, t0 * (d / 2), tn * (d / 2)), a_f32v(s->spec_logits, t0 * nv, tn * nv));
                }
            } else {
                if (dispatch_q8_mma(s, &s->gguf.output, np, nv, d, 0, s->x_bf16, 0, s->spec_logits, 0) != 0) return 1;
            }
        } else {
            CALL(s, K_RMSNORM, np, a_int(d), a_int(1), a_f32(hp->rms_eps),
                 a_f32v(s->spec_hidden, 0, np * d), a_tensor_f32(s, &s->gguf.out_norm), a_f32v(s->spec_hidden, 0, np * d));
            if (dispatch_mv(s, &s->gguf.output, np, nv, d, 0, s->spec_hidden, 0, s->spec_logits, 0) != 0) return 1;
        }
    }
    if (!s->no_mma && np <= 32 && s->k_tc_softcap_spec_argmax_s1 && s->k_tc_spec_argmax_s2 &&
        s->spec_topk_vals && s->spec_topk_ids && !s->profile) {
        PcArg s1a[5] = {
            a_int(nv),
            a_f32(hp->logit_softcap),
            a_f32v(s->spec_logits, 0, np * nv),
            a_f32v(s->spec_topk_vals, 0, np * 64),
            a_u32v(s->spec_topk_ids, 0, np * 64),
        };
        PcArg s2a[3] = {
            a_f32v(s->spec_topk_vals, 0, np * 64),
            a_u32v(s->spec_topk_ids, 0, np * 64),
            a_u32v(s->spec_argmax_out, 0, np),
        };
        PcStatus st1 = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_softcap_spec_argmax_s1, np * 64, 256, s1a, 5, s->stream, 1)
            : pc_launch_groups(s->k_tc_softcap_spec_argmax_s1, np * 64, 256, s1a, 5, s->stream);
        if (st1 != PC_OK) return host_fail(s, "ink_tc_softcap_spec_argmax_s1");
        PcStatus st2 = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_spec_argmax_s2, np, 64, s2a, 3, s->stream, 1)
            : pc_launch_groups(s->k_tc_spec_argmax_s2, np, 64, s2a, 3, s->stream);
        if (st2 != PC_OK) return host_fail(s, "ink_tc_spec_argmax_s2");
        s->spec_topk_ready = 0;
        return 0;
    }
    if (hp->logit_softcap > 0.0f) {
        CALL(s, K_SOFTCAP, np * nv, a_int(np * nv), a_f32(hp->logit_softcap), a_f32v(s->spec_logits, 0, np * nv));
    }
    if (!s->no_mma && np <= 32 && s->k_tc_spec_argmax_s1 && s->k_tc_spec_argmax_s2 &&
        s->spec_topk_vals && s->spec_topk_ids) {
        PcArg s1a[4] = {
            a_int(nv),
            a_f32v(s->spec_logits, 0, np * nv),
            a_f32v(s->spec_topk_vals, 0, np * 64),
            a_u32v(s->spec_topk_ids, 0, np * 64),
        };
        PcArg s2a[3] = {
            a_f32v(s->spec_topk_vals, 0, np * 64),
            a_u32v(s->spec_topk_ids, 0, np * 64),
            a_u32v(s->spec_argmax_out, 0, np),
        };
        PcStatus st1 = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_spec_argmax_s1, np * 64, 256, s1a, 4, s->stream, 1)
            : pc_launch_groups(s->k_tc_spec_argmax_s1, np * 64, 256, s1a, 4, s->stream);
        if (st1 != PC_OK) return host_fail(s, "ink_tc_spec_argmax_s1");
        PcStatus st2 = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_spec_argmax_s2, np, 64, s2a, 3, s->stream, 1)
            : pc_launch_groups(s->k_tc_spec_argmax_s2, np, 64, s2a, 3, s->stream);
        if (st2 != PC_OK) return host_fail(s, "ink_tc_spec_argmax_s2");
        s->spec_topk_ready = 0;
        return 0;
    }
    for (int64_t t = 0; t < np; t++) {
        CALL(s, K_TOP2_S1, 64, a_int(nv), a_f32v(s->spec_logits, t * nv, nv),
             a_f32v(s->argmax_vals, 0, 128), a_u32v(s->argmax_ids, 0, 128));
        CALL(s, K_TOP2_S2, 1, a_int(64), a_f32v(s->argmax_vals, 0, 128),
             a_u32v(s->argmax_ids, 0, 128), a_f32v(s->argmax_vals_64, 0, 64),
             a_u32v(s->spec_argmax_out, t, 1), a_u32v(s->top2_out, 0, 4));
        CALL(s, K_TOPK_FILTER, 256, a_int(nv), a_f32(16.0f), a_f32v(s->argmax_vals_64, 0, 64),
             a_f32v(s->spec_logits, t * nv, nv), a_u32v(s->spec_topk_cnt, t * 256, 256),
             a_u32v(s->spec_topk_ids, t * 256 * 16, 256 * 16), a_f32v(s->spec_topk_vals, t * 256 * 16, 256 * 16));
    }
    s->spec_topk_ready = 1;
    return 0;
}

static int telem_gcd_cuda(int a, int b) {
    while (b != 0) { int t = a % b; a = b; b = t; }
    return a > 0 ? a : 1;
}

static int telem_pick_next_moe_slot_cuda(InkSession *s) {
    int n = s->n_slots > 0 ? s->n_slots : 1;
    int slot = s->telemetry_next_moe_slot % n;
    int step = 7;
    while (n > 1 && telem_gcd_cuda(step, n) != 1) step++;
    s->telemetry_next_moe_slot = (slot + step) % n;
    return slot;
}

static int telem_exec_slot_pass_cuda(const InkHParams *hp, int exec_slot) {
    int start = (int)hp->loop_start;
    int end = (int)hp->loop_end;
    int loop_len = end - start;
    int loop_count = (int)hp->loop_count;
    if (loop_len <= 0 || loop_count <= 0) return 0;
    if (exec_slot < start) return 0;
    int off = exec_slot - start;
    if (off < loop_count * loop_len) return (off / loop_len) + 1;
    return 0;
}

static void ink_finalize_telemetry_sample_cuda(InkSession *s, int step_pos, int32_t token_id,
                                               double total_s, int dspark_ran, int dspark_m,
                                               const int32_t *dspark_ids, int dspark_acc,
                                               double dspark_draft_ms, double dspark_verify_ms) {
    if (!s || !s->telemetry_enabled) return;
    const InkHParams *hp = &s->gguf.hp;
    InkTelemetrySample out;
    memset(&out, 0, sizeof out);
    out.step_pos = step_pos;
    out.token_id = token_id;
    out.active_channel = 0;
    int n_slots = s->n_slots;
    if (n_slots > 64) n_slots = 64;
    if (n_slots < 0) n_slots = 0;
    out.slot_count = n_slots;
    out.loop_count = (int)hp->loop_count;

    if (s->telem_res_host && hp->n_embd > 0) {
        const float *res = s->telem_res_host;
        int64_t d = hp->n_embd;
        int start = (int)hp->loop_start;
        int end = (int)hp->loop_end;
        int loop_len = end - start;
        int loop_count = (int)hp->loop_count;
        for (int i = 0; i < n_slots; i++) {
            int in_idx = i;
            if (loop_len > 0 && i >= start && i < start + loop_count * loop_len) {
                int off = i - start;
                if (off > 0 && (off % loop_len) == 0) in_idx = start;
            }
            const float *hin = res + (int64_t)in_idx * d;
            const float *hout = res + (int64_t)(i + 1) * d;
            double sum2 = 0.0;
            for (int64_t j = 0; j < d; j++) {
                double diff = (double)hout[j] - (double)hin[j];
                sum2 += diff * diff;
            }
            out.slot_delta_norms[i] = (float)sqrt(sum2);
        }
    }

    int moe_k = (int)hp->n_expert_used;
    if (moe_k > 16) moe_k = 16;
    if (moe_k > 0 && s->telem_moe_ids_host && s->telem_moe_wts_host) {
        out.moe_has_sample = 1;
        out.moe_slot = s->telemetry_probe_moe_slot;
        out.moe_pass = s->telemetry_probe_moe_pass;
        out.moe_k = moe_k;
        for (int k = 0; k < moe_k; k++) {
            out.moe_expert_ids[k] = (int32_t)s->telem_moe_ids_host[k];
            out.moe_expert_weights[k] = s->telem_moe_wts_host[k];
        }
    }

    if (dspark_ran) {
        out.dspark_has_sample = 1;
        int dc = dspark_m;
        if (dc < 0) dc = 0;
        if (dc > 8) dc = 8;
        out.dspark_drafted_count = dc;
        if (dspark_ids) {
            for (int k = 0; k < dc; k++) out.dspark_drafted_ids[k] = dspark_ids[k];
        }
        out.dspark_accepted_count = dspark_acc;
        out.dspark_draft_ms = dspark_draft_ms;
        out.dspark_verify_ms = dspark_verify_ms;
    }

    double ev_embed = 0.0, ev_attn = 0.0, ev_router = 0.0, ev_ffn = 0.0, ev_lm = 0.0, ev_total = 0.0;
    if (s->telem_ev[0] && s->telem_ev[7] && pc_event_seconds(s->telem_ev[0], s->telem_ev[7], &ev_total) == PC_OK && ev_total > 0.0) {
        total_s = ev_total;
    }
    if (s->telem_ev[0] && s->telem_ev[1]) (void)pc_event_seconds(s->telem_ev[0], s->telem_ev[1], &ev_embed);
    if (s->telem_ev[2] && s->telem_ev[3]) (void)pc_event_seconds(s->telem_ev[2], s->telem_ev[3], &ev_attn);
    if (s->telem_ev[3] && s->telem_ev[4]) (void)pc_event_seconds(s->telem_ev[3], s->telem_ev[4], &ev_router);
    if (s->telem_ev[4] && s->telem_ev[5]) (void)pc_event_seconds(s->telem_ev[4], s->telem_ev[5], &ev_ffn);
    if (s->telem_ev[6] && s->telem_ev[7]) (void)pc_event_seconds(s->telem_ev[6], s->telem_ev[7], &ev_lm);

    double total_us = total_s * 1e6;
    out.kernel_total_us = total_us;
    out.kernel_dspark_us = out.dspark_has_sample ? (out.dspark_draft_ms * 1000.0) : 0.0;
    double ns = (double)(n_slots > 0 ? n_slots : 1);
    double raw[5] = {
        ev_embed > 0.0 ? ev_embed : 0.0,
        (ev_attn > 0.0 ? ev_attn : 0.0) * ns,
        (ev_router > 0.0 ? ev_router : 0.0) * ns,
        (ev_ffn > 0.0 ? ev_ffn : 0.0) * ns,
        ev_lm > 0.0 ? ev_lm : 0.0
    };
    double rsum = raw[0] + raw[1] + raw[2] + raw[3] + raw[4];
    if (rsum > 1e-9 && total_us > 0.0) {
        out.kernel_embed_us      = total_us * (raw[0] / rsum);
        out.kernel_attn_us       = total_us * (raw[1] / rsum);
        out.kernel_moe_router_us = total_us * (raw[2] / rsum);
        out.kernel_moe_ffn_us    = total_us * (raw[3] / rsum);
        out.kernel_lm_head_us    = total_us * (raw[4] / rsum);
    }

    s->last_telemetry = out;
    s->telemetry_has_sample = 1;
}

/* Device-side body of a batch (embedding norm through optional logit softcap).
   Safe to capture into one CUDA Graph when !s->streaming and (np == 1 || np <= 8). */
static int enqueue_body_ex(InkSession *s, int64_t np, int compute_logits, int active_loops) {
    const InkHParams *hp = &s->gguf.hp;
    if (active_loops <= 0 || active_loops > (int)hp->loop_count) active_loops = (int)hp->loop_count;
    int64_t d = hp->n_embd;
    int64_t nd = np * d;
    int64_t stack = (int64_t)s->batch * d;
    int do_probe = s->telem_cap_active;

    if (s->spec_recording) {
        CALL(s, K_COPY, (int64_t)s->conv_all_elems, a_int((int64_t)s->conv_all_elems),
             a_f32v(s->conv_all, 0, (int64_t)s->conv_all_elems),
             a_f32v(s->spec_conv_bak, 0, (int64_t)s->conv_all_elems));
    }

    if (do_probe && s->telem_ev[0]) pc_record(s->telem_ev[0], s->stream);
    if (enqueue_embed(s, np, s->cur) != 0) return 1;
    if (do_probe) {
        if (s->telem_ev[1]) pc_record(s->telem_ev[1], s->stream);
        if (s->telem_res_host && pc_download(s->telem_res_host, s->cur, (size_t)d * 4, s->stream) != PC_OK) {
            return host_fail(s, "download telemetry embed");
        }
    }

    int n_blocks = 0;
    int start = (int)hp->loop_start;
    int end = (int)hp->loop_end;
    int loop_len = end - start;
    int cap_taps = s->dspark.ready ? 1 : 0;
    int cap_df = (cap_taps && s->dspark.is_dflash) ? 1 : 0;
    int64_t fin_tap_off = (cap_df ? 4 : 3) * nd;

    /* 2. Prelude layers [0 .. start). */
    for (int il = 0; il < start; il++) {
        if (cap_df) {
            for (int tm = 0; tm < 4; tm++) {
                if (il == s->dspark.df_tap_slots[tm]) {
                    CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->dspark.taps, (int64_t)tm * nd, nd));
                }
            }
        } else if (cap_taps && il == 5) {
            CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->dspark.taps, 0, nd));
        }
        if (do_probe) {
            s->telem_cap_exec_slot = il;
            if (il == s->telem_cap_target_moe_slot && s->telem_ev[2]) pc_record(s->telem_ev[2], s->stream);
        }
        if (can_coop_layer(s, il, np, 0)) {
            if (dispatch_layer_coop(s, il, il, np, &n_blocks, 0, 0) != 0) return 1;
        } else {
            if (dispatch_layer(s, il, il, np, &n_blocks, 0) != 0) return 1;
        }
        if (do_probe) {
            if (il == s->telem_cap_target_moe_slot && s->telem_ev[5]) pc_record(s->telem_ev[5], s->stream);
            if (s->telem_res_host && pc_download(s->telem_res_host + (size_t)(il + 1) * (size_t)d, s->cur, (size_t)d * 4, s->stream) != PC_OK) {
                return host_fail(s, "download telemetry slot");
            }
        }
    }

    /* Save the prelude's output and blocks. */
    CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->prelude, 0, nd));
    int prelude_n_blocks = n_blocks;
    if (prelude_n_blocks > 0) {
        int64_t n = (int64_t)prelude_n_blocks * stack;
        CALL(s, K_COPY, n, a_int(n), a_f32v(s->blocks, 0, n), a_f32v(s->prelude_blk, 0, n));
    }

    /* 3. Looped core: active_loops passes over physical layers [start .. end). */
    for (int pass = 0; pass < active_loops; pass++) {
        int bank_n_blocks = 0;
        if (pass > 0) {
            int src_off = prelude_n_blocks + 1;
            bank_n_blocks = n_blocks - src_off;
            if (bank_n_blocks < 0) bank_n_blocks = 0;
            int64_t bank_n = (int64_t)bank_n_blocks * stack;
            int64_t pre_n  = (int64_t)prelude_n_blocks * stack;
            if (s->k_tc_pass_boundary_copy && !s->profile) {
                int64_t mx = nd;
                if (bank_n > mx) mx = bank_n;
                if (pre_n > mx) mx = pre_n;
                int64_t cgroups = (mx + 255) / 256;
                if (cgroups > 0) {
                    PcArg pargs[10] = {
                        a_int(nd), a_int(bank_n), a_int(pre_n), a_int((int64_t)src_off * stack),
                        a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
                        a_f32v(s->bank_blk, 0, INK_MAX_BLOCKS * stack),
                        a_f32v(s->cur, 0, nd),
                        a_f32v(s->bank_out, 0, nd),
                        a_f32v(s->prelude, 0, nd),
                        a_f32v(s->prelude_blk, 0, INK_MAX_BLOCKS * stack),
                    };
                    PcStatus pbst = s->use_sm120_pdl
                        ? ps_cuda_launch_groups_pdl(s->k_tc_pass_boundary_copy, cgroups, 256, pargs, 10, s->stream, 1)
                        : pc_launch_groups(s->k_tc_pass_boundary_copy, cgroups, 256, pargs, 10, s->stream);
                    if (pbst != PC_OK) {
                        return host_fail(s, "ink_tc_pass_boundary_copy");
                    }
                }
                n_blocks = prelude_n_blocks;
            } else {
                if (bank_n_blocks > 0) {
                    CALL(s, K_COPY, bank_n, a_int(bank_n), a_f32v(s->blocks, (int64_t)src_off * stack, bank_n), a_f32v(s->bank_blk, 0, bank_n));
                }
                CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->bank_out, 0, nd));
                CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->prelude, 0, nd), a_f32v(s->cur, 0, nd));
                n_blocks = prelude_n_blocks;
                if (prelude_n_blocks > 0) {
                    CALL(s, K_COPY, pre_n, a_int(pre_n), a_f32v(s->prelude_blk, 0, pre_n), a_f32v(s->blocks, 0, pre_n));
                }
            }
        }
        for (int ip = start; ip < end; ip++) {
            int il = (pass == 0) ? ip : (int)hp->n_phys + (pass - 1) * loop_len + (ip - start);
            int exec_slot = start + pass * loop_len + (ip - start);
            if (cap_df) {
                for (int tm = 0; tm < 4; tm++) {
                    if (exec_slot == s->dspark.df_tap_slots[tm] ||
                        (active_loops == 2 && pass == 1 && ip == end - 1 && tm == 3)) {
                        CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->dspark.taps, (int64_t)tm * nd, nd));
                    }
                }
            } else if (cap_taps && pass == 1 && ip == 11) {
                CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->dspark.taps, nd, nd));
            } else if (cap_taps && ((pass == 2 && ip == 17) || (active_loops == 2 && pass == 1 && ip == 17))) {
                CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->dspark.taps, 2 * nd, nd));
            }
            int use_coop_l = can_coop_layer(s, ip, np, pass > 0);
            if (pass > 0 && !use_coop_l) {
                /* The four messages of this layer, from the previous pass. */
                const InkLayerTensors *L = &s->gguf.layers[ip];
                int is_swa_l = hp->is_swa[ip];
                int64_t nq_l = is_swa_l ? 1 : 3;
                if (s->k_tc_mix_msg_attn_ctrl_rms && !s->profile && !s->no_mma && !s->oracle_q8 &&
                    L->attn_res_query.present && L->loop_msg_query.present && d <= 2304 &&
                    hp->gate_rank == 64 && np <= 32 && s->ctrl_inv &&
                    (size_t)(4 * 3 * np * hp->gate_rank) <= s->mv_part_floats) {
                    PcArg mm_args[15] = {
                        a_int(d), a_int(n_blocks), a_int(bank_n_blocks), a_int(nq_l), a_int(np), a_int(stack),
                        a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack),
                        a_f32v(s->cur, 0, nd),
                        a_tensor_f32(s, &L->attn_res_query),
                        a_f32v(s->bank_blk, 0, INK_MAX_BLOCKS * stack),
                        a_f32v(s->bank_out, 0, nd),
                        a_tensor_f32(s, &L->loop_msg_query),
                        a_f32v(s->messages, 0, 4 * stack),
                        a_f32v(s->inp3, 0, 3 * stack),
                        a_f32v(s->ctrl_inv, 0, 3 * np * 2),
                    };
                    PcStatus mst = s->use_sm120_pdl
                        ? ps_cuda_launch_groups_pdl(s->k_tc_mix_msg_attn_ctrl_rms, (4 + nq_l) * np, 256, mm_args, 15, s->stream, 1)
                        : pc_launch_groups(s->k_tc_mix_msg_attn_ctrl_rms, (4 + nq_l) * np, 256, mm_args, 15, s->stream);
                    if (mst != PC_OK) return host_fail(s, "ink_tc_mix_msg_attn_ctrl_rms");
                    s->msg_attn_prefused = 1;
                } else {
                    CALL(s, K_MIX, np * 4, a_int(d), a_int(bank_n_blocks), a_int(4), a_int(stack),
                         a_f32v(s->bank_blk, 0, INK_MAX_BLOCKS * stack),
                         a_f32v(s->bank_out, 0, nd),
                         a_tensor_f32(s, &L->loop_msg_query),
                         a_f32v(s->messages, 0, 4 * stack));
                }
            }
            if (do_probe) {
                s->telem_cap_exec_slot = exec_slot;
                if (exec_slot == s->telem_cap_target_moe_slot && s->telem_ev[2]) pc_record(s->telem_ev[2], s->stream);
            }
            if (use_coop_l) {
                if (dispatch_layer_coop(s, il, ip, np, &n_blocks, bank_n_blocks, pass > 0) != 0) return 1;
            } else {
                if (dispatch_layer(s, il, ip, np, &n_blocks, pass > 0) != 0) return 1;
            }
            if (do_probe) {
                if (exec_slot == s->telem_cap_target_moe_slot && s->telem_ev[5]) pc_record(s->telem_ev[5], s->stream);
                if (s->telem_res_host && pc_download(s->telem_res_host + (size_t)(exec_slot + 1) * (size_t)d, s->cur, (size_t)d * 4, s->stream) != PC_OK) {
                    return host_fail(s, "download telemetry slot");
                }
            }
        }
    }

    /* 4. Coda layers [end .. n_phys). */
    for (int il = end; il < hp->n_phys; il++) {
        int exec_slot = start + (int)hp->loop_count * loop_len + (il - end);
        if (cap_df) {
            for (int tm = 0; tm < 4; tm++) {
                if (exec_slot == s->dspark.df_tap_slots[tm]) {
                    CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->dspark.taps, (int64_t)tm * nd, nd));
                }
            }
        }
        if (do_probe) {
            s->telem_cap_exec_slot = exec_slot;
            if (exec_slot == s->telem_cap_target_moe_slot && s->telem_ev[2]) pc_record(s->telem_ev[2], s->stream);
        }
        if (can_coop_layer(s, il, np, 0)) {
            if (dispatch_layer_coop(s, il, il, np, &n_blocks, 0, 0) != 0) return 1;
        } else {
            if (dispatch_layer(s, il, il, np, &n_blocks, 0) != 0) return 1;
        }
        if (do_probe) {
            if (exec_slot == s->telem_cap_target_moe_slot && s->telem_ev[5]) pc_record(s->telem_ev[5], s->stream);
            if (s->telem_res_host && pc_download(s->telem_res_host + (size_t)(exec_slot + 1) * (size_t)d, s->cur, (size_t)d * 4, s->stream) != PC_OK) {
                return host_fail(s, "download telemetry slot");
            }
        }
    }

    /* 5. Output mix -> output_norm -> lm_head -> logit softcap (+ DSpark tap 3). */
    if (do_probe && s->telem_ev[6]) pc_record(s->telem_ev[6], s->stream);
    if (compute_logits == 2) {
        if (dispatch_spec_logits(s, np, n_blocks) != 0) return 1;
        if (cap_taps) {
            CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->spec_hidden, 0, nd), a_f32v(s->dspark.taps, fin_tap_off, nd));
        }
    } else if (compute_logits) {
        if (cap_taps && np > 1) {
            CALL(s, K_MIX, np, a_int(d), a_int(n_blocks), a_int(1), a_int(stack),
                 a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack), a_f32v(s->cur, 0, nd),
                 a_tensor_f32(s, &s->gguf.out_res_query), a_f32v(s->dspark.taps, fin_tap_off, nd));
            CALL(s, K_RMSNORM, np, a_int(d), a_int(1), a_f32(hp->rms_eps),
                 a_f32v(s->dspark.taps, fin_tap_off, nd), a_tensor_f32(s, &s->gguf.out_norm),
                 a_f32v(s->dspark.taps, fin_tap_off, nd));
        }
        if (dispatch_output_logits(s, np, n_blocks) != 0) return 1;
        if (cap_taps && np == 1) {
            CALL(s, K_COPY, d, a_int(d), a_f32v(s->norm_buf, 0, d), a_f32v(s->dspark.taps, fin_tap_off, d));
        }
    } else if (cap_taps) {
        CALL(s, K_MIX, np, a_int(d), a_int(n_blocks), a_int(1), a_int(stack),
             a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack), a_f32v(s->cur, 0, nd),
             a_tensor_f32(s, &s->gguf.out_res_query), a_f32v(s->dspark.taps, fin_tap_off, nd));
        CALL(s, K_RMSNORM, np, a_int(d), a_int(1), a_f32(hp->rms_eps),
             a_f32v(s->dspark.taps, fin_tap_off, nd), a_tensor_f32(s, &s->gguf.out_norm),
             a_f32v(s->dspark.taps, fin_tap_off, nd));
    }
    if (do_probe && s->telem_ev[7]) pc_record(s->telem_ev[7], s->stream);
    return 0;
}

static int enqueue_body(InkSession *s, int64_t np, int compute_logits) {
    return enqueue_body_ex(s, np, compute_logits, (int)s->gguf.hp.loop_count);
}

/* Segmented CUDA Graph decode for streaming GPUs (experts do not all fit in
   VRAM): each segment captures all device launches between consecutive
   stream_experts host syncs (~18 launches -> 1 cuGraphLaunch per layer). */
static int enqueue_streaming_graph(InkSession *s, int compute_logits) {
    const InkHParams *hp = &s->gguf.hp;
    int ci = compute_logits ? 1 : 0;

    if (s->stream_segs_ready) {
        for (int k = 0; k < s->n_slots; k++) {
            if (pc_replay(s->stream_seg[k], s->stream) != PC_OK) return host_fail(s, "replay segment");
            PcBuffer ids = 0;
            if (stream_experts(s, s->seg_ip[k], (int)hp->n_expert_used, &ids) != 0) return 1;
        }
        if (!s->stream_tail[ci]) {
            if (pc_capture_begin(s->stream) != PC_OK) return host_fail(s, "capture tail begin");
            s->capturing = 1;
            PcBuffer moe_ids_b = (s->experts[s->last_ip].cap < hp->n_expert) ? s->moe_slots : s->moe_ids;
            if (dispatch_layer_moe(s, s->last_il, s->last_ip, 1, moe_ids_b) != 0 ||
                (compute_logits && dispatch_output_logits(s, 1, s->final_n_blocks) != 0)) {
                abort_capture(s);
                return 1;
            }
            s->capturing = 0;
            if (pc_capture_end(s->stream, &s->stream_tail[ci]) != PC_OK) return host_fail(s, "capture tail end");
        }
        if (pc_replay(s->stream_tail[ci], s->stream) != PC_OK) return host_fail(s, "replay tail");
        return 0;
    }

    int64_t d = hp->n_embd;
    int64_t stack = (int64_t)s->batch * d;
    int n_blocks = 0;
    int start = (int)hp->loop_start;
    int end = (int)hp->loop_end;
    int seg = 0, prev_il = -1, prev_ip = -1, rc = 1;

    if (pc_capture_begin(s->stream) != PC_OK) return host_fail(s, "capture seg 0 begin");
    s->capturing = 1;
    if (enqueue_embed(s, 1, s->cur) != 0) goto fail;

#define BEGIN_SEG_IF_PREV() do { \
        if (prev_il >= 0) { \
            if (pc_capture_begin(s->stream) != PC_OK) { host_fail(s, "capture seg begin"); goto fail; } \
            s->capturing = 1; \
            PcBuffer moe_ids_b_ = (s->experts[prev_ip].cap < hp->n_expert) ? s->moe_slots : s->moe_ids; \
            if (dispatch_layer_moe(s, prev_il, prev_ip, 1, moe_ids_b_) != 0) goto fail; \
            prev_il = -1; \
        } \
    } while (0)

#define END_SEG_AND_STREAM(ip_cur) do { \
        s->capturing = 0; \
        if (pc_capture_end(s->stream, &s->stream_seg[seg]) != PC_OK) { host_fail(s, "capture seg end"); goto fail; } \
        s->seg_ip[seg] = (ip_cur); \
        if (pc_replay(s->stream_seg[seg], s->stream) != PC_OK) { host_fail(s, "replay seg"); goto fail; } \
        seg++; \
        PcBuffer ids_dummy_ = 0; \
        if (stream_experts(s, (ip_cur), (int)hp->n_expert_used, &ids_dummy_) != 0) goto fail; \
    } while (0)

    for (int il = 0; il < start; il++) {
        BEGIN_SEG_IF_PREV();
        if (dispatch_layer_pre(s, il, il, 1, &n_blocks, 0) != 0) goto fail;
        END_SEG_AND_STREAM(il);
        prev_il = il; prev_ip = il;
    }

    BEGIN_SEG_IF_PREV();
    {
        PcArg _a1[] = { a_int(d), a_f32v(s->cur, 0, d), a_f32v(s->prelude, 0, d) };
        if (call_k(s, K_COPY, d, 3, _a1) != 0) goto fail;
    }
    int prelude_n_blocks = n_blocks;
    if (prelude_n_blocks > 0) {
        int64_t n = (int64_t)prelude_n_blocks * stack;
        PcArg _a2[] = { a_int(n), a_f32v(s->blocks, 0, n), a_f32v(s->prelude_blk, 0, n) };
        if (call_k(s, K_COPY, n, 3, _a2) != 0) goto fail;
    }

    for (int pass = 0; pass < hp->loop_count; pass++) {
        int bank_n_blocks = 0;
        if (pass > 0) {
            BEGIN_SEG_IF_PREV();
            int src_off = prelude_n_blocks + 1;
            bank_n_blocks = n_blocks - src_off;
            if (bank_n_blocks < 0) bank_n_blocks = 0;
            if (bank_n_blocks > 0) {
                int64_t n = (int64_t)bank_n_blocks * stack;
                PcArg _ab[] = { a_int(n), a_f32v(s->blocks, (int64_t)src_off * stack, n), a_f32v(s->bank_blk, 0, n) };
                if (call_k(s, K_COPY, n, 3, _ab) != 0) goto fail;
            }
            {
                PcArg _ao[] = { a_int(d), a_f32v(s->cur, 0, d), a_f32v(s->bank_out, 0, d) };
                if (call_k(s, K_COPY, d, 3, _ao) != 0) goto fail;
                PcArg _ap[] = { a_int(d), a_f32v(s->prelude, 0, d), a_f32v(s->cur, 0, d) };
                if (call_k(s, K_COPY, d, 3, _ap) != 0) goto fail;
            }
            n_blocks = prelude_n_blocks;
            if (prelude_n_blocks > 0) {
                int64_t n = (int64_t)prelude_n_blocks * stack;
                PcArg _ar[] = { a_int(n), a_f32v(s->prelude_blk, 0, n), a_f32v(s->blocks, 0, n) };
                if (call_k(s, K_COPY, n, 3, _ar) != 0) goto fail;
            }
        }
        for (int ip = start; ip < end; ip++) {
            int il = (pass == 0) ? ip : (int)hp->n_phys + (pass - 1) * (end - start) + (ip - start);
            BEGIN_SEG_IF_PREV();
            if (pass > 0) {
                const InkLayerTensors *L = &s->gguf.layers[ip];
                PcArg _am[] = { a_int(d), a_int(bank_n_blocks), a_int(4), a_int(stack),
                                a_f32v(s->bank_blk, 0, INK_MAX_BLOCKS * stack),
                                a_f32v(s->bank_out, 0, d),
                                a_tensor_f32(s, &L->loop_msg_query),
                                a_f32v(s->messages, 0, 4 * stack) };
                if (call_k(s, K_MIX, 4, 8, _am) != 0) goto fail;
            }
            if (dispatch_layer_pre(s, il, ip, 1, &n_blocks, pass > 0) != 0) goto fail;
            END_SEG_AND_STREAM(ip);
            prev_il = il; prev_ip = ip;
        }
    }

    for (int il = end; il < hp->n_phys; il++) {
        BEGIN_SEG_IF_PREV();
        if (dispatch_layer_pre(s, il, il, 1, &n_blocks, 0) != 0) goto fail;
        END_SEG_AND_STREAM(il);
        prev_il = il; prev_ip = il;
    }

#undef BEGIN_SEG_IF_PREV
#undef END_SEG_AND_STREAM

    if (seg != s->n_slots || prev_il < 0) {
        snprintf(s->error, sizeof s->error, "streaming graph segment count mismatch (%d vs %d)", seg, s->n_slots);
        goto fail;
    }
    s->last_il = prev_il;
    s->last_ip = prev_ip;
    s->final_n_blocks = n_blocks;
    s->stream_segs_ready = 1;

    if (pc_capture_begin(s->stream) != PC_OK) return host_fail(s, "capture tail begin");
    s->capturing = 1;
    {
        PcBuffer moe_ids_b = (s->experts[s->last_ip].cap < hp->n_expert) ? s->moe_slots : s->moe_ids;
        if (dispatch_layer_moe(s, s->last_il, s->last_ip, 1, moe_ids_b) != 0 ||
            (compute_logits && dispatch_output_logits(s, 1, s->final_n_blocks) != 0)) {
            abort_capture(s);
            return 1;
        }
    }
    s->capturing = 0;
    if (pc_capture_end(s->stream, &s->stream_tail[ci]) != PC_OK) return host_fail(s, "capture tail end");
    if (pc_replay(s->stream_tail[ci], s->stream) != PC_OK) return host_fail(s, "replay tail");
    return 0;

fail:
    abort_capture(s);
    for (int k = 0; k < seg; k++) {
        if (s->stream_seg[k]) { pc_graph_free(s->stream_seg[k]); s->stream_seg[k] = NULL; }
    }
    return rc;
}

/* Run np tokens (1 .. batch) through the model at positions pos .. pos +
   np - 1, and compute the logits after the last of them when asked. */
static int enqueue_batch(InkSession *s, const int32_t *tokens, int np_tokens, int compute_logits) {
    const InkHParams *hp = &s->gguf.hp;
    int64_t np = np_tokens;
    if (s->pos + np_tokens > s->max_ctx) {
        snprintf(s->error, sizeof s->error, "context full (%d + %d of %d)", s->pos, np_tokens, s->max_ctx);
        return 1;
    }

    /* 1. Upload the batch's embedding rows from host memory. */
    for (int b = 0; b < np_tokens; b++) {
        if (tokens[b] < 0 || tokens[b] >= hp->n_vocab) {
            snprintf(s->error, sizeof s->error, "token id %d out of range [0,%lld)", tokens[b], (long long)hp->n_vocab);
            return 1;
        }
    }
    if (upload_embd_rows_batch(s, tokens, np_tokens) != 0) return 1;

    int t_stride = s->telemetry_stride > 0 ? s->telemetry_stride : 4;
    int do_probe = (np_tokens == 1 && compute_logits && s->telemetry_enabled &&
                    s->telem_res_host && s->telem_moe_ids_host && s->telem_moe_wts_host &&
                    (((s->pos % t_stride) == 0) || !s->telemetry_has_sample));
    s->telemetry_probe_valid = do_probe;
    if (do_probe) {
        int mslot = telem_pick_next_moe_slot_cuda(s);
        s->telem_cap_active = 1;
        s->telem_cap_exec_slot = -1;
        s->telem_cap_target_moe_slot = mslot;
        s->telemetry_probe_moe_slot = mslot;
        s->telemetry_probe_moe_pass = telem_exec_slot_pass_cuda(hp, mslot);
        s->telemetry_probe_pos = s->pos;
        int rc = enqueue_body(s, np, compute_logits);
        s->telem_cap_active = 0;
        if (rc != 0) return 1;
    } else if (np_tokens == 1 && !s->no_graph && !s->profile) {
        uint32_t *p_pos = s->dma ? &s->dma->pos_host : &s->pos_host;
        *p_pos = (uint32_t)s->pos;
        if (pc_upload(s->dev_pos, p_pos, 4, s->stream) != PC_OK)
            return host_fail(s, "upload position");
        if (!s->streaming) {
            int ci = compute_logits ? 1 : 0;
            if (!s->decode_graph[ci]) {
                if (pc_capture_begin(s->stream) != PC_OK) return host_fail(s, "capture decode begin");
                s->capturing = 1;
                if (enqueue_body_ex(s, 1, compute_logits, (int)hp->loop_count) != 0) {
                    abort_capture(s);
                    return 1;
                }
                s->capturing = 0;
                if (pc_capture_end(s->stream, &s->decode_graph[ci]) != PC_OK) return host_fail(s, "capture decode end");
                s->graph_captures++;
            }
            if (pc_replay(s->decode_graph[ci], s->stream) != PC_OK) return host_fail(s, "replay decode");
            s->graph_replays++;
        } else {
            if (enqueue_streaming_graph(s, compute_logits) != 0) return 1;
        }
    } else {
        if (enqueue_body(s, np, compute_logits) != 0) return 1;
    }

    if (compute_logits) {
        /* Download ONLY 4B GPU argmax (+ 16B top-2 when varloop enabled) into pinned DMA memory!
           Sparse 33 KB topk_cnt/ids/vals and 804 KB logits_host are downloaded lazily ONLY when needed. */
        uint32_t *dst_am = s->dma ? &s->dma->argmax_host : &s->argmax_host;
        uint32_t *dst_t2 = s->dma ? s->dma->top2_host : s->top2_host;
        if (pc_download(dst_am, s->argmax_out, 4, s->stream) != PC_OK)
            return host_fail(s, "read argmax");
        if (s->varloop_enabled) {
            if (pc_download(dst_t2, s->top2_out, 16, s->stream) != PC_OK)
                return host_fail(s, "read top2");
            s->top2_valid = 1;
        } else {
            s->top2_valid = 0;
        }
        s->argmax_valid = 1;
        s->topk_host_valid = 0;
        s->logits_host_valid = 0;
        s->hidden_host_valid = 0;
    } else {
        s->argmax_valid = 0;
        s->top2_valid = 0;
        s->topk_host_valid = 0;
        s->logits_host_valid = 0;
        s->hidden_host_valid = 0;
    }

    s->pos += np_tokens;
    ink_mark_written_cuda(s, s->pos);
    s->total_steps += np_tokens;
    return 0;
}

static int ink_flush_spec(InkSession *s) {
    if (!s) return 0;
    s->spec_head = 0;
    s->spec_tail = 0;
    if (s->conv_pending_n <= 0) return 0;
    int got = s->conv_pending_n;
    int nb = s->conv_pending_nb;
    int was_tree = s->conv_pending_tree;
    int pos0 = s->conv_pending_pos0;
    s->conv_pending_n = 0;
    s->conv_pending_nb = 0;
    s->conv_pending_tree = 0;
    if (!was_tree && got >= nb) return 0;
    const InkHParams *hp = &s->gguf.hp;
    int64_t d = hp->n_embd;
    int64_t n_kv = hp->n_head_kv * hp->head_dim;
    int64_t items = (int64_t)s->n_slots * (2 * n_kv + 2 * d);
    int64_t lcap = s->spec_log_cap > 0 ? s->spec_log_cap : 16;
    if (was_tree) {
        if (!s->k_tc_tree_conv_commit_32 || !s->tree_path_buf) return host_fail(s, "missing tree conv commit");
        uint32_t path_stk[32] = {0};
        uint32_t *p_path = s->dma ? s->dma->tree_path_u32 : path_stk;
        int need_kv_compact = 0;
        for (int t = 0; t < got && t < 32; t++) {
            p_path[t] = (uint32_t)s->conv_pending_path[t];
            if (t >= 1 && s->conv_pending_path[t] != t) need_kv_compact = 1;
        }
        if (pc_upload(s->tree_path_buf, p_path, (size_t)got * 4, s->stream) != PC_OK)
            return host_fail(s, "upload tree path");
        PcArg cargs[9] = {
            a_int(s->n_slots), a_int(n_kv), a_int(d), a_int(got), a_int(lcap),
            a_u32v(s->tree_path_buf, 0, got),
            a_f32v(s->spec_conv_bak, 0, (int64_t)s->conv_all_elems),
            a_f32v(s->spec_raw_log, 0, (int64_t)s->spec_raw_log_elems),
            a_f32v(s->conv_all, 0, (int64_t)s->conv_all_elems),
        };
        PcStatus cst = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_tree_conv_commit_32, (items + 255) / 256, 256, cargs, 9, s->stream, 1)
            : pc_launch_groups(s->k_tc_tree_conv_commit_32, (items + 255) / 256, 256, cargs, 9, s->stream);
        if (cst != PC_OK) return host_fail(s, "ink_tc_tree_conv_commit_32");
        if (need_kv_compact && s->k_tc_tree_kv_compact_all && s->tree_kv_ptrs) {
            int64_t row_u16 = s->kv_fp8 ? (n_kv / 2) : n_kv;
            PcArg kargs[5] = {
                a_int(pos0), a_int(got), a_int(row_u16),
                a_view(s->tree_kv_ptrs, 0, (int64_t)s->n_slots * 3),
                a_u32v(s->tree_path_buf, 0, got),
            };
            PcStatus kst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc_tree_kv_compact_all, s->n_slots, 256, kargs, 5, s->stream, 1)
                : pc_launch_groups(s->k_tc_tree_kv_compact_all, s->n_slots, 256, kargs, 5, s->stream);
            if (kst != PC_OK) return host_fail(s, "ink_tc_tree_kv_compact_all");
        }
        return 0;
    }
    if (s->k_tc_conv_rewind_all_32) {
        PcArg rargs[8] = {
            a_int(s->n_slots), a_int(n_kv), a_int(d), a_int(got), a_int(lcap),
            a_f32v(s->spec_conv_bak, 0, (int64_t)s->conv_all_elems),
            a_f32v(s->spec_raw_log, 0, (int64_t)s->spec_raw_log_elems),
            a_f32v(s->conv_all, 0, (int64_t)s->conv_all_elems),
        };
        PcStatus rst = s->use_sm120_pdl
            ? ps_cuda_launch_groups_pdl(s->k_tc_conv_rewind_all_32, (items + 255) / 256, 256, rargs, 8, s->stream, 1)
            : pc_launch_groups(s->k_tc_conv_rewind_all_32, (items + 255) / 256, 256, rargs, 8, s->stream);
        if (rst != PC_OK) return host_fail(s, "ink_tc_conv_rewind_all_32");
    } else {
        CALL(s, K_CONV_REWIND_ALL, items,
             a_int(s->n_slots), a_int(n_kv), a_int(d), a_int(got),
             a_f32v(s->spec_conv_bak, 0, (int64_t)s->conv_all_elems),
             a_f32v(s->spec_raw_log, 0, (int64_t)s->spec_raw_log_elems),
             a_f32v(s->conv_all, 0, (int64_t)s->conv_all_elems));
    }
    return 0;
}

static void ink_sess_hist_push(InkSession *s, int32_t tok) {
    if (!s || tok < 0 || s->zdr_mode) return;
    if (!s->sess_hist) {
        s->sess_hist_cap = 16384;
        s->sess_hist = (int32_t *)malloc((size_t)s->sess_hist_cap * sizeof(int32_t));
        if (!s->sess_hist) { s->sess_hist_cap = 0; return; }
        s->sess_hist_len = 0;
    }
    if (s->sess_hist_len >= s->sess_hist_cap) {
        int keep = s->sess_hist_cap / 2;
        memmove(s->sess_hist, s->sess_hist + (s->sess_hist_cap - keep), (size_t)keep * sizeof(int32_t));
        s->sess_hist_len = keep;
    }
    s->sess_hist[s->sess_hist_len++] = tok;
}

static int pld_search_buf_cuda(const int32_t *ctx, int ctx_len, int32_t cur_tok,
                               const int32_t *src, int src_len, int min_n, int max_n,
                               int *out_found) {
    if (!src || src_len < min_n + 1 || ctx_len < min_n) return 0;
    int lo = src_len - 8192;
    if (lo < 0) lo = 0;
    for (int n = max_n; n >= min_n; n--) {
        if (ctx_len < n || src_len < n + 1) continue;
        for (int j = src_len - n - 1; j >= lo; j--) {
            if (src[j + n - 1] != cur_tok) continue;
            int ok = 1;
            for (int k = 0; k < n - 1; k++) {
                if (src[j + k] != ctx[ctx_len - n + k]) { ok = 0; break; }
            }
            if (ok) { *out_found = j + n; return n; }
        }
    }
    return 0;
}

static void ink_rebuild_eff_ws_cuda(InkSession *s) {
    if (!s) return;
    int g_len = (!s->zdr_mode && s->ws_toks && s->ws_len > 0) ? s->ws_len : 0;
    int r_len = (s->req_ws_toks && s->req_ws_len > 0) ? s->req_ws_len : 0;
    int need = g_len + (g_len > 0 && r_len > 0 ? 1 : 0) + r_len;
    if (need <= 0) {
        s->eff_ws_len = 0;
        return;
    }
    if (need > s->eff_ws_cap) {
        int32_t *nb = (int32_t *)realloc(s->eff_ws_toks, (size_t)need * sizeof(int32_t));
        if (!nb) { s->eff_ws_len = 0; return; }
        s->eff_ws_toks = nb;
        s->eff_ws_cap = need;
    }
    int off = 0;
    if (g_len > 0) {
        memcpy(s->eff_ws_toks, s->ws_toks, (size_t)g_len * sizeof(int32_t));
        off += g_len;
    }
    if (g_len > 0 && r_len > 0) s->eff_ws_toks[off++] = -1;
    if (r_len > 0) {
        memcpy(s->eff_ws_toks + off, s->req_ws_toks, (size_t)r_len * sizeof(int32_t));
        off += r_len;
    }
    s->eff_ws_len = off;
}

static void ink_ngram_rebuild(InkSession *s) {
    if (!s || !s->ngram_keys || !s->ngram_refs) return;
    ink_rebuild_eff_ws_cuda(s);
    memset(s->ngram_keys, 0, INK_NGRAM_TOTAL * sizeof(uint64_t));
    memset(s->ngram_refs, 0, INK_NGRAM_TOTAL * sizeof(uint32_t));
    s->ngram_indexed_len = 0;
    coax_v_u64 kv = { .data = s->ngram_keys, .count = INK_NGRAM_TOTAL };
    coax_v_u32 rv = { .data = s->ngram_refs, .count = INK_NGRAM_TOTAL };
    coax_rv_s32 ctx_rv = { .data = s->tok_hist, .count = s->tok_hist ? s->tok_hist_len : 0 };
    if (s->eff_ws_toks && s->eff_ws_len >= 4) {
        coax_rv_s32 ws_rv = { .data = s->eff_ws_toks, .count = s->eff_ws_len };
        (void)q4_ngram_index_span(ws_rv, ctx_rv, 0, s->eff_ws_len, 1, kv, rv, INK_NGRAM_CAP);
    }
    if (s->tok_hist && s->tok_hist_len >= 4) {
        coax_rv_s32 ws_rv = { .data = s->eff_ws_toks, .count = s->eff_ws_len };
        (void)q4_ngram_index_span(ctx_rv, ws_rv, 0, s->tok_hist_len, 0, kv, rv, INK_NGRAM_CAP);
        s->ngram_indexed_len = s->tok_hist_len;
    }
}

static void ink_ngram_sync_to(InkSession *s, int len) {
    if (!s || !s->ngram_keys || !s->ngram_refs || !s->tok_hist) return;
    if (len < s->ngram_indexed_len) {
        s->tok_hist_len = len;
        ink_ngram_rebuild(s);
        return;
    }
    if (len < 4 || len <= s->ngram_indexed_len) return;
    int start = (s->ngram_indexed_len >= 2) ? (s->ngram_indexed_len - 1) : 0;
    coax_v_u64 kv = { .data = s->ngram_keys, .count = INK_NGRAM_TOTAL };
    coax_v_u32 rv = { .data = s->ngram_refs, .count = INK_NGRAM_TOTAL };
    coax_rv_s32 ctx_rv = { .data = s->tok_hist, .count = len };
    coax_rv_s32 ws_rv  = { .data = s->eff_ws_toks, .count = s->eff_ws_len };
    (void)q4_ngram_index_span(ctx_rv, ws_rv, start, len, 0, kv, rv, INK_NGRAM_CAP);
    s->ngram_indexed_len = len;
}

void ink_session_feed_workspace_tokens(InkSession *s, const int32_t *tokens, int n_tokens) {
    if (!s || s->is_slot_clone || s->zdr_mode) return;
    if (!tokens || n_tokens <= 0) {
        s->ws_len = 0;
        ink_ngram_rebuild(s);
        return;
    }
    if (n_tokens > INK_WS_MAX_TOKENS) n_tokens = INK_WS_MAX_TOKENS;
    if (n_tokens > s->ws_cap) {
        int32_t *nw = (int32_t *)realloc(s->ws_toks, (size_t)n_tokens * sizeof(int32_t));
        if (!nw) return;
        s->ws_toks = nw;
        s->ws_cap = n_tokens;
    }
    memcpy(s->ws_toks, tokens, (size_t)n_tokens * sizeof(int32_t));
    s->ws_len = n_tokens;
    ink_ngram_rebuild(s);
}

static int ink_pld_draft_cuda(InkSession *s, int32_t cur_tok, int32_t *out_draft, int *out_match_n) {
    *out_match_n = 0;
    if (!s->tok_hist || s->pos < 2 || s->pos + 2 >= s->max_ctx) return 0;
    int len = s->pos + 1;
    int max_m = s->max_ctx - s->pos - 1;
    int cap_m = (s->max_verify_nb > 1 ? s->max_verify_nb - 1 : 7);
    if (max_m > cap_m) max_m = cap_m;
    if (max_m < 1) return 0;

    /* 1. Predicted Outputs (Cursor Instant Apply / OpenAI prediction, #authority RC-10F) exact rewrite fast path. */
    if (s->pred_toks && s->pred_len >= 4) {
        int found = -1;
        int pn = pld_search_buf_cuda(s->tok_hist, len, cur_tok, s->pred_toks, s->pred_len, 3, 10, &found);
        if (pn >= 3 && found >= 0 && found < s->pred_len) {
            int rem_pred = s->pred_len - found;
            coax_t_InklingRc10fDraftPlan plan = inkling_rc10f_plan_draft(
                s->zdr_mode ? 1 : 0, (int64_t)(max_m + 1), rem_pred, pn,
                len, 0, s->req_ws_len, 0, s->ws_len, 0, s->sess_hist_len, 0, s->dspark.ready ? 1 : 0);
            if (plan.status != COAX_InklingLoopStatus_ok || plan.draft_count <= 0) return 0;
            int m = (pn >= 6) ? 31 : (pn == 5) ? 20 : (pn == 4) ? 12 : 6;
            if (m > (int)plan.draft_count) m = (int)plan.draft_count;
            if (m > max_m) m = max_m;
            if (m > rem_pred) m = rem_pred;
            for (int k = 0; k < m; k++) {
                int32_t tk = s->pred_toks[found + k];
                if (tk < 0 || tk >= s->gguf.hp.n_vocab) { m = k; break; }
                out_draft[k] = tk;
            }
            if (m > 0) { *out_match_n = pn; return m; }
        }
    }

    /* 2. #authority 0.010 us 3-tier rolling-hash Prompt + Workspace AST N-gram proposal (k = 8, 5, 3), chained up to m <= 31. */
    if (s->ngram_keys && s->ngram_refs && s->pos < s->max_ctx) {
        ink_ngram_sync_to(s, s->pos);
        s->tok_hist[s->pos] = cur_tok;
        coax_rv_s32 ctx_rv = { .data = s->tok_hist, .count = len };
        coax_rv_s32 ws_rv  = { .data = s->eff_ws_toks, .count = s->eff_ws_len };
        coax_rv_u64 k_rv   = { .data = s->ngram_keys, .count = INK_NGRAM_TOTAL };
        coax_rv_u32 r_rv   = { .data = s->ngram_refs, .count = INK_NGRAM_TOTAL };
        int32_t cand[16] = {0};
        coax_v_s32 out_v   = { .data = cand, .count = 16 };
        int step1_cap = max_m < 8 ? max_m : 8;
        coax_t_Q4NgramProposal prop = q4_ngram_propose(ctx_rv, ws_rv, k_rv, r_rv, INK_NGRAM_CAP, step1_cap, 0, out_v);
        if (prop.status == COAX_Q4NgramStatus_ok && prop.count > 0) {
            int m = (int)prop.count;
            int mt = (int)prop.matched_n;
            if (mt == 3 && (prop.unique || prop.from_workspace)) mt = 4;
            else if (mt == 3) {
                int cap3 = (s->pld_ema3 >= 0.55f) ? 6 : (s->pld_ema3 >= 0.35f) ? 4 : 2;
                if (m > cap3) m = cap3;
                if (s->pld_ema3 >= 0.45f) mt = 4;
            }
            if (m > max_m) m = max_m;
            for (int k = 0; k < m; k++) {
                if (cand[k] < 0 || cand[k] >= s->gguf.hp.n_vocab || ink_is_eog(s, cand[k])) { m = k; break; }
                out_draft[k] = cand[k];
            }
            /* Chain up to 4 zero-cost 0.010 us rolling-hash lookups on >=5-gram verbatim AST spans up to m <= 31! */
            int prev_matched = (int)prop.matched_n;
            int hops = 0;
            while (prev_matched >= 5 && m >= 5 && m < max_m && hops < 4 && s->pos + 1 + m <= s->max_ctx) {
                hops++;
                for (int k = 0; k < m; k++) s->tok_hist[s->pos + 1 + k] = out_draft[k];
                int rem_m = max_m - m;
                if (rem_m > 8) rem_m = 8;
                int32_t cand2[8] = {0};
                coax_rv_s32 ctx2_rv = { .data = s->tok_hist, .count = len + m };
                coax_v_s32 out2_v   = { .data = cand2, .count = 8 };
                coax_t_Q4NgramProposal p2 = q4_ngram_propose(ctx2_rv, ws_rv, k_rv, r_rv, INK_NGRAM_CAP, rem_m, 0, out2_v);
                if (p2.status != COAX_Q4NgramStatus_ok || p2.count <= 0 || p2.matched_n < 5) break;
                int added = 0;
                for (int k = 0; k < (int)p2.count && m < max_m; k++) {
                    if (cand2[k] < 0 || cand2[k] >= s->gguf.hp.n_vocab || ink_is_eog(s, cand2[k])) { added = 0; break; }
                    out_draft[m++] = cand2[k];
                    added++;
                }
                if (added < 4) break;
                prev_matched = (int)p2.matched_n;
            }
            if (m > 0) {
                *out_match_n = mt;
                s->ngram_proposals++;
                s->ngram_drafted += (uint64_t)m;
                return m;
            }
        }
    }

    /* 3. Cross-turn output history fallback (disabled in ZDR mode). */
    if (!s->zdr_mode && s->sess_hist && s->sess_hist_len >= 5) {
        int found = -1;
        int sn = pld_search_buf_cuda(s->tok_hist, len, cur_tok, s->sess_hist, s->sess_hist_len, 4, 10, &found);
        if (sn >= 4 && found >= 0 && found < s->sess_hist_len) {
            int m = (sn >= 6) ? 24 : (sn == 5) ? 14 : 8;
            if (m > max_m) m = max_m;
            if (m > s->sess_hist_len - found) m = s->sess_hist_len - found;
            for (int k = 0; k < m; k++) {
                int32_t tk = s->sess_hist[found + k];
                if (tk < 0 || tk >= s->gguf.hp.n_vocab) { m = k; break; }
                out_draft[k] = tk;
            }
            if (m > 0) { *out_match_n = sn; return m; }
        }
    }
    return 0;
}

static int ink_verify_batch_cuda(InkSession *s, const int32_t *tokens, int nb) {
    const InkHParams *hp = &s->gguf.hp;
    int max_nb = s->max_verify_nb > 0 ? s->max_verify_nb : 8;
    if (nb < 2 || nb > max_nb || !s->can_verify_nb) return 1;
    if (s->pos + nb > s->max_ctx) {
        snprintf(s->error, sizeof s->error, "context full (%d + %d of %d)", s->pos, nb, s->max_ctx);
        return 1;
    }
    double began = pc_seconds();
    if (ink_flush_spec(s) != 0) return 1;
    for (int b = 0; b < nb; b++) {
        if (tokens[b] < 0 || tokens[b] >= hp->n_vocab) {
            snprintf(s->error, sizeof s->error, "token id %d out of range [0,%lld)", tokens[b], (long long)hp->n_vocab);
            return 1;
        }
    }
    if (upload_embd_rows_batch(s, tokens, nb) != 0) return 1;
    uint32_t *p_vpos = s->dma ? &s->dma->pos_host : &s->pos_host;
    *p_vpos = (uint32_t)s->pos;
    if (pc_upload(s->dev_pos, p_vpos, 4, s->stream) != PC_OK)
        return host_fail(s, "upload verify position");
    if (s->tree_active && s->tree_desc_buf) {
        uint32_t *p_td = s->dma ? s->dma->tree_desc_u32 : (uint32_t *)(void *)&s->cur_tree;
        if (s->dma) memcpy(s->dma->tree_desc_u32, &s->cur_tree, sizeof(InkTreeDesc));
        if (pc_upload(s->tree_desc_buf, p_td, sizeof(InkTreeDesc), s->stream) != PC_OK)
            return host_fail(s, "upload tree desc");
    }

    int t_stride = s->telemetry_stride > 0 ? s->telemetry_stride : 4;
    int do_probe = (s->telemetry_enabled &&
                    s->telem_res_host && s->telem_moe_ids_host && s->telem_moe_wts_host &&
                    (((s->pos % t_stride) == 0) || ((s->pos / t_stride) != ((s->pos + nb - 1) / t_stride)) || !s->telemetry_has_sample));
    s->telemetry_probe_valid = do_probe;
    if (do_probe) {
        int mslot = telem_pick_next_moe_slot_cuda(s);
        s->telem_cap_active = 1;
        s->telem_cap_exec_slot = -1;
        s->telem_cap_target_moe_slot = mslot;
        s->telemetry_probe_moe_slot = mslot;
        s->telemetry_probe_moe_pass = telem_exec_slot_pass_cuda(hp, mslot);
        s->telemetry_probe_pos = s->pos;
        s->spec_recording = 1;
        int rc = enqueue_body(s, nb, 2);
        s->spec_recording = 0;
        s->telem_cap_active = 0;
        if (rc != 0) return 1;
    } else if (!s->no_graph && !s->profile) {
        PcGraph *vg_slot = s->tree_active ? &s->tree_verify_graph[nb] : &s->verify_graph[nb];
        if (!*vg_slot) {
            if (pc_capture_begin(s->stream) != PC_OK) return host_fail(s, "capture verify begin");
            s->capturing = 1;
            s->spec_recording = 1;
            if (enqueue_body_ex(s, nb, 2, (int)hp->loop_count) != 0) {
                abort_capture(s);
                return 1;
            }
            s->spec_recording = 0;
            s->capturing = 0;
            if (pc_capture_end(s->stream, vg_slot) != PC_OK) return host_fail(s, "capture verify end");
            s->graph_captures++;
        }
        if (pc_replay(*vg_slot, s->stream) != PC_OK) return host_fail(s, "replay verify");
        s->graph_replays++;
    } else {
        s->spec_recording = 1;
        int rc = enqueue_body(s, nb, 2);
        s->spec_recording = 0;
        if (rc != 0) return 1;
    }

    uint32_t *dst_sa = s->dma ? s->dma->spec_argmax_host : s->spec_argmax_host;
    if (pc_download(dst_sa, s->spec_argmax_out, (size_t)nb * 4, s->stream) != PC_OK)
        return host_fail(s, "read verify argmax");
    double queued = pc_seconds();
    if (pc_sync_stream(s->stream) != PC_OK) return host_fail(s, "verify sync");
    if (s->dma) memcpy(s->spec_argmax_host, s->dma->spec_argmax_host, (size_t)nb * 4);
    s->spec_topk_host_valid = 0;
    double dt = pc_seconds() - began;
    s->total_gpu_seconds += dt;
    s->queue_seconds += queued - began;
    s->telem_verify_gpu_s = dt;
    s->dspark.last_verify_s = dt;
    ink_mark_written_cuda(s, s->pos + nb);
    return 0;
}

int ink_open_slot(InkSession *primary, int slot_max_ctx,
                  InkSession **out_slot, char *err, size_t err_bytes) {
    if (out_slot) *out_slot = NULL;
    if (!primary || !out_slot) {
        if (err && err_bytes) snprintf(err, err_bytes, "invalid primary InkSession for CUDA slot open");
        return 1;
    }
    InkSession *sl = (InkSession *)calloc(1, sizeof(InkSession));
    if (!sl) {
        if (err && err_bytes) snprintf(err, err_bytes, "InkSession CUDA slot calloc failed");
        return 1;
    }
    *sl = *primary;
    sl->is_slot_clone = 1;
    sl->no_graph = 1;
    sl->can_verify_nb = 0;
    sl->coop_megagraph_ready = 0;
    sl->coop_bar = 0;
    sl->coop_ldesc = 0;
    sl->spec_recording = 0;
    sl->msg_attn_prefused = 0;
    sl->capturing = 0;
    sl->telemetry_enabled = 0;
    sl->stream_segs_ready = 0;
    memset(sl->decode_graph, 0, sizeof(sl->decode_graph));
    sl->varloop_fast_graph = NULL;
    memset(sl->verify_graph, 0, sizeof(sl->verify_graph));
    memset(sl->tree_verify_graph, 0, sizeof(sl->tree_verify_graph));
    memset(sl->stream_seg, 0, sizeof(sl->stream_seg));
    memset(sl->stream_tail, 0, sizeof(sl->stream_tail));
    ps_cuda_graph_bucket_init(&sl->slot_graph_bucket);
    memset(&sl->dspark, 0, sizeof(sl->dspark));
    memset(sl->snaps, 0, sizeof(sl->snaps));
    memset(sl->kv_k, 0, sizeof(sl->kv_k));
    memset(sl->kv_v, 0, sizeof(sl->kv_v));
    sl->conv_all = 0;
    sl->varloop_conv_bak = 0;
    sl->logits = 0;
    sl->dev_pos = 0;
    sl->dma = NULL;
    sl->varloop_enabled = 0;
    sl->varloop_lossless = 0;
    sl->logits_host = NULL;
    sl->hidden_host = NULL;
    sl->tok_hist = NULL;
    sl->live_tokens = NULL;
    sl->pred_toks = NULL;
    sl->pred_len = sl->pred_cap = 0;
    sl->sess_hist = NULL;
    sl->sess_hist_len = sl->sess_hist_cap = 0;
    sl->ngram_keys = NULL;
    sl->ngram_refs = NULL;
    sl->ngram_indexed_len = 0;
    sl->ws_toks = NULL;
    sl->ws_len = sl->ws_cap = 0;
    sl->req_ws_toks = NULL;
    sl->req_ws_len = sl->req_ws_cap = 0;
    sl->eff_ws_toks = NULL;
    sl->eff_ws_len = sl->eff_ws_cap = 0;
    sl->tree_desc_buf = 0;
    sl->tree_path_buf = 0;
    sl->tree_kv_ptrs = 0;
    sl->tree_active = 0;

    const InkHParams *hp = &sl->gguf.hp;
    int mctx = (slot_max_ctx > 0 && slot_max_ctx <= primary->max_ctx) ? slot_max_ctx : primary->max_ctx;
    sl->max_ctx = mctx;
    sl->swa_cap_min = mctx;
    for (int il = 0; il < sl->n_slots; il++) {
        int ip = (il < hp->n_phys) ? il : (int)(hp->loop_start + (il - hp->n_phys) % (hp->loop_end - hp->loop_start));
        int cap = hp->is_swa[ip] ? (primary->kv_cap[il] < mctx ? primary->kv_cap[il] : mctx) : mctx;
        sl->kv_cap[il] = cap;
        if (hp->is_swa[ip] && cap < sl->swa_cap_min) sl->swa_cap_min = cap;
    }

    size_t n_kv = (size_t)(hp->n_head_kv * hp->head_dim);
    size_t d = (size_t)hp->n_embd;
    size_t conv_slot_elems = (2 * n_kv + 2 * d) * 3;
    size_t kv_b_per_tok = sl->kv_fp8 ? n_kv : (n_kv * 2);

    sl->logits_host = (float *)calloc((size_t)hp->n_vocab, sizeof(float));
    sl->hidden_host = (float *)calloc(d, sizeof(float));
    sl->tok_hist = (int32_t *)calloc((size_t)mctx + 16u, sizeof(int32_t));
    sl->live_tokens = (int32_t *)calloc((size_t)mctx + 16u, sizeof(int32_t));
    if (!sl->logits_host || !sl->hidden_host || !sl->tok_hist || !sl->live_tokens ||
        alloc_zero(sl, &sl->conv_all, sl->conv_all_elems * 4) ||
        alloc_zero(sl, &sl->logits, (size_t)hp->n_vocab * 4) ||
        alloc_zero(sl, &sl->dev_pos, 256)) {
        if (err && err_bytes) snprintf(err, err_bytes, "CUDA InkSession slot alloc failed: %s", sl->error[0] ? sl->error : pc_log());
        ink_close(sl);
        return 1;
    }
    for (int il = 0; il < sl->n_slots; il++) {
        size_t cap = (size_t)sl->kv_cap[il];
        if (alloc_zero(sl, &sl->kv_k[il], cap * kv_b_per_tok) ||
            alloc_zero(sl, &sl->kv_v[il], cap * kv_b_per_tok)) {
            if (err && err_bytes) snprintf(err, err_bytes, "CUDA InkSession slot KV alloc failed at il=%d: %s", il, sl->error);
            ink_close(sl);
            return 1;
        }
        PcBuffer cb = sl->conv_all + (uint64_t)((size_t)il * conv_slot_elems * 4);
        sl->conv_k[il]  = cb;
        sl->conv_v[il]  = cb + (uint64_t)(n_kv * 3 * 4);
        sl->conv_ao[il] = cb + (uint64_t)(2 * n_kv * 3 * 4);
        sl->conv_fo[il] = cb + (uint64_t)((2 * n_kv + d) * 3 * 4);
    }
    ink_reset(sl);
    *out_slot = sl;
    return 0;
}

int ink_fork_state(InkSession *dst, const InkSession *src) {
    if (!dst || !src || src->pos < 0 || src->pos > dst->max_ctx) return 1;
    if (ink_flush_spec((InkSession *)src) != 0) return 1;
    ink_reset(dst);
    if (src->pos == 0) return 0;

    const InkHParams *hp = &dst->gguf.hp;
    CALL(dst, K_COPY, (int64_t)dst->conv_all_elems, a_int((int64_t)dst->conv_all_elems),
         a_f32v(src->conv_all, 0, (int64_t)dst->conv_all_elems),
         a_f32v(dst->conv_all, 0, (int64_t)dst->conv_all_elems));
    int64_t n_kv = hp->n_head_kv * hp->head_dim;
    int64_t w_per_tok = dst->kv_fp8 ? (n_kv / 4) : (n_kv / 2);
    for (int il = 0; il < dst->n_slots; il++) {
        int ip = (il < hp->n_phys) ? il : (int)(hp->loop_start + (il - hp->n_phys) % (hp->loop_end - hp->loop_start));
        if (!hp->is_swa[ip]) {
            int64_t nw = (int64_t)src->pos * w_per_tok;
            CALL(dst, K_COPY, nw, a_int(nw), a_f32v(src->kv_k[il], 0, nw), a_f32v(dst->kv_k[il], 0, nw));
            CALL(dst, K_COPY, nw, a_int(nw), a_f32v(src->kv_v[il], 0, nw), a_f32v(dst->kv_v[il], 0, nw));
        } else {
            int win = (src->pos < (int)hp->swa) ? src->pos : (int)hp->swa;
            int p0 = src->pos - win;
            for (int p = p0; p < src->pos; p++) {
                int64_t soff = (int64_t)(p % src->kv_cap[il]) * w_per_tok;
                int64_t doff = (int64_t)(p % dst->kv_cap[il]) * w_per_tok;
                CALL(dst, K_COPY, w_per_tok, a_int(w_per_tok), a_f32v(src->kv_k[il], soff, w_per_tok), a_f32v(dst->kv_k[il], doff, w_per_tok));
                CALL(dst, K_COPY, w_per_tok, a_int(w_per_tok), a_f32v(src->kv_v[il], soff, w_per_tok), a_f32v(dst->kv_v[il], doff, w_per_tok));
            }
        }
    }
    if (pc_sync_stream(dst->stream) != PC_OK) return 1;
    if (src->live_tokens && dst->live_tokens && src->live_len >= src->pos) {
        memcpy(dst->live_tokens, src->live_tokens, (size_t)src->pos * sizeof(int32_t));
        dst->live_len = src->pos;
    }
    if (src->tok_hist && dst->tok_hist) {
        int hl = src->tok_hist_len < src->pos ? src->tok_hist_len : src->pos;
        if (hl > 0) memcpy(dst->tok_hist, src->tok_hist, (size_t)hl * sizeof(int32_t));
        dst->tok_hist_len = hl;
    }
    dst->pos = src->pos;
    dst->max_pos_written = src->pos;
    dst->swa_valid_from = (dst->swa_cap_min > 0 && src->pos > dst->swa_cap_min) ? (src->pos - dst->swa_cap_min) : 0;
    dst->live_salt_id = src->live_salt_id;
    dst->cur_salt_id = src->cur_salt_id;
    return 0;
}

static int dispatch_layer_slots_cuda(InkSession *s, int il, int ip, InkSession **slots, int64_t np, int *n_blocks, int has_messages) {
    const InkHParams *hp = &s->gguf.hp;
    const InkLayerTensors *L = &s->gguf.layers[ip];
    int64_t d = hp->n_embd, nd = np * d, stack = (int64_t)s->batch * d;
    int64_t n_head = hp->n_head, n_head_kv = hp->n_head_kv, hd = hp->head_dim;
    int64_t n_q = n_head * hd, n_kv = n_head_kv * hd, n_rel = hp->rel_len, n_dyn = n_head_kv * hp->conv_len;
    int is_swa = hp->is_swa[ip];
    int one = is_swa || !L->attn_res_query.present;

    if (L->attn_res_query.present) {
        int64_t nq = is_swa ? 1 : 3;
        CALL(s, K_MIX, np * nq, a_int(d), a_int(*n_blocks), a_int(nq), a_int(stack),
             a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack), a_f32v(s->cur, 0, nd),
             a_tensor_f32(s, &L->attn_res_query), a_f32v(s->inp3, 0, 3 * stack));
    } else {
        CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->inp3, 0, nd));
    }
    PcBuffer norm_src = s->inp3;
    if (has_messages) {
        if (dispatch_control(s, L, 0, 3, one, np, s->inp3, s->inp3b)) return 1;
        norm_src = s->inp3b;
        one = 0;
    }
    int same = one && is_swa;
    int use_mma = np >= 2 && !s->no_mma && !s->oracle_q8 && !s->no_tables && d % 32 == 0;
    int k_dyn = !is_swa && L->attn_k_conv_proj.present, v_dyn = !is_swa && L->attn_v_conv_proj.present;
    int variant = same ? 0 : 1;
    int attn_is_mxfp8 = (L->attn_q.type == INK_CUDA_TYPE_MXFP8);
    {
        const InkTensor *nq_w = is_swa ? &L->attn_norm : &L->attn_q_inp_norm;
        const InkTensor *nk_w = is_swa ? &L->attn_norm : &L->attn_k_inp_norm;
        const InkTensor *nv_w = is_swa ? &L->attn_norm : &L->attn_v_inp_norm;
        if (use_mma && attn_is_mxfp8 && (d % 128) == 0) {
            CALL(s, K_RMSN_MXFP8, (same ? 1 : 3) * np, a_int(d), a_int(np), a_int(stack), a_int(one), a_int(1), a_f32(hp->rms_eps),
                 a_int(arena_at(s, nq_w)), a_int(arena_at(s, nk_w)), a_int(arena_at(s, nv_w)), a_arena(s),
                 a_f32v(norm_src, 0, 3 * stack), a_f32v(s->inp3b, 0, 3 * stack),
                 a_u32v(s->x_bf16, 0, 3 * (stack / 4)), a_u32v(s->x_act_sc, 0, 3 * (stack / 128)));
        } else {
            CALL(s, K_RMSN, (same ? 1 : 3) * np, a_int(d), a_int(np), a_int(stack), a_int(one), a_f32(hp->rms_eps),
                 a_int(arena_at(s, nq_w)), a_int(arena_at(s, nk_w)), a_int(arena_at(s, nv_w)), a_arena(s),
                 a_f32v(norm_src, 0, 3 * stack), a_f32v(s->inp3b, 0, 3 * stack));
        }
    }
    PcBuffer xin = s->inp3b;
    int64_t xq = 0, xk = same ? 0 : stack, xv = same ? 0 : 2 * stack;

    if (use_mma) {
        int64_t half_stack = stack / 2;
        if (!attn_is_mxfp8) {
            CALL(s, K_BF16_PACK, np * (d / 2), a_int(np * (d / 2)), a_f32v(xin, xq, np * d), a_u32v(s->x_bf16, 0, np * (d / 2)));
            if (!same) {
                CALL(s, K_BF16_PACK, np * (d / 2), a_int(np * (d / 2)), a_f32v(xin, xk, np * d), a_u32v(s->x_bf16, half_stack, np * (d / 2)));
                CALL(s, K_BF16_PACK, np * (d / 2), a_int(np * (d / 2)), a_f32v(xin, xv, np * d), a_u32v(s->x_bf16, 2 * half_stack, np * (d / 2)));
            }
        }
        if (s->proj_list[ip][variant].n_mats > 0 && s->proj_list[ip][variant].is_mxfp8 && s->mxfp8_attn_swz && s->k_tc120_mxfp8_proj_swz_16_nb16) {
            PcArg desc = a_u32v(s->proj_desc, (int64_t)(ip * 2 + variant) * 80, 80);
            int64_t rtiles = s->proj_list[ip][variant].rtiles, rows_all = s->proj_list[ip][variant].rows;
            PcArg ps16[12] = {
                a_int(s->proj_list[ip][variant].n_mats), a_int(rtiles),
                a_int(rows_all), a_int(d), a_int(np),
                a_int(stack / 4), a_int(stack / 128), desc,
                a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)),
                a_u32v(s->x_bf16, 0, 3 * (stack / 4)), a_u32v(s->x_act_sc, 0, 3 * (stack / 128)),
                a_f32v(s->proj, 0, (int64_t)s->proj_floats),
            };
            PcStatus pst = s->use_sm120_pdl
                ? ps_cuda_launch_groups_pdl(s->k_tc120_mxfp8_proj_swz_16_nb16, rtiles * 4 * ((np + 15) / 16), 32, ps16, 12, s->stream, 1)
                : pc_launch_groups(s->k_tc120_mxfp8_proj_swz_16_nb16, rtiles * 4 * ((np + 15) / 16), 32, ps16, 12, s->stream);
            if (pst != PC_OK) return host_fail(s, "ink_tc120_mxfp8_proj_swz_16_nb16(multi)");
        } else if (s->proj_list[ip][variant].n_mats > 0 && s->proj_list[ip][variant].is_mxfp8 && np <= 8) {
            PcArg desc = a_u32v(s->proj_desc, (int64_t)(ip * 2 + variant) * 80, 80);
            int64_t rtiles = s->proj_list[ip][variant].rtiles, rows_all = s->proj_list[ip][variant].rows;
            int64_t sk = ((size_t)(4 * np * rows_all) <= s->mv_part_floats) ? 4 : 1;
            CALL(s, K_SM120_MXFP8_PROJ_NB8_SK, rtiles * sk * ((np + 15) / 16), a_int(s->proj_list[ip][variant].n_mats), a_int(rtiles), a_int(rows_all), a_int(d), a_int(np), a_int(sk),
                 a_int(stack / 4), a_int(stack / 128), desc, a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)),
                 a_u32v(s->x_bf16, 0, 3 * (stack / 4)), a_u32v(s->x_act_sc, 0, 3 * (stack / 128)), a_f32v(s->mv_part, 0, sk * np * rows_all));
            CALL(s, K_PROJ_SK_REDUCE, np * rows_all, a_int(s->proj_list[ip][variant].n_mats), a_int(rows_all),
                 a_int(np), a_int(sk), desc, a_f32v(s->mv_part, 0, sk * np * rows_all), a_f32v(s->proj, 0, (int64_t)s->proj_floats));
        } else if (s->proj_list[ip][variant].n_mats > 0 && !s->proj_list[ip][variant].is_mxfp8 && (!s->proj_list[ip][variant].is_iq4 || np <= 8)) {
            PcArg desc = a_u32v(s->proj_desc, (int64_t)(ip * 2 + variant) * 80, 80);
            int64_t rtiles = s->proj_list[ip][variant].rtiles, rows_all = s->proj_list[ip][variant].rows;
            if (np <= 8 && (size_t)(4 * np * rows_all) <= s->mv_part_floats) {
                int kern = s->proj_list[ip][variant].is_iq4 ? K_PROJ_IQ4_MMA_NB8_SK : K_PROJ_MMA_NB8_SK;
                CALL(s, kern, rtiles * 4, a_int(s->proj_list[ip][variant].n_mats), a_int(rtiles), a_int(rows_all), a_int(d), a_int(np), a_int(4), desc,
                     a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)), a_view(s->weights, 0, (int64_t)(s->weights_bytes / 2)),
                     a_u32v(s->x_bf16, 0, (int64_t)s->x_bf16_words), a_f32v(s->mv_part, 0, 4 * np * rows_all));
                CALL(s, K_PROJ_SK_REDUCE, np * rows_all, a_int(s->proj_list[ip][variant].n_mats), a_int(rows_all),
                     a_int(np), a_int(4), desc, a_f32v(s->mv_part, 0, 4 * np * rows_all), a_f32v(s->proj, 0, (int64_t)s->proj_floats));
            } else {
                CALL(s, K_PROJ_MMA, rtiles * ((np + 31) / 32), a_int(s->proj_list[ip][variant].n_mats), a_int(rtiles), a_int(d), a_int(np), desc,
                     a_view(s->weights, 0, (int64_t)(s->weights_bytes / 4)), a_view(s->weights, 0, (int64_t)(s->weights_bytes / 2)),
                     a_u32v(s->x_bf16, 0, (int64_t)s->x_bf16_words), a_f32v(s->proj, 0, (int64_t)s->proj_floats));
            }
        } else if (attn_is_mxfp8) {
            int64_t xmq = 0, xmk = same ? 0 : (stack / 4), xmv = same ? 0 : 2 * (stack / 4);
            int64_t xsq = 0, xsk = same ? 0 : (stack / 128), xsv = same ? 0 : 2 * (stack / 128);
            if (dispatch_mxfp8_mma(s, &L->attn_q, np, n_q, d, 0, s->x_bf16, xmq, s->x_act_sc, xsq, s->q_buf, 0)) return 1;
            if (dispatch_mxfp8_mma(s, &L->attn_k, np, n_kv, d, 0, s->x_bf16, xmk, s->x_act_sc, xsk, s->k_raw, 0)) return 1;
            if (k_dyn && dispatch_mxfp8_mma(s, &L->attn_k_conv_proj, np, n_dyn, d, 0, s->x_bf16, xmk, s->x_act_sc, xsk, s->kdyn_buf, 0)) return 1;
            if (dispatch_mxfp8_mma(s, &L->attn_v, np, n_kv, d, 0, s->x_bf16, xmv, s->x_act_sc, xsv, s->v_raw, 0)) return 1;
            if (v_dyn && dispatch_mxfp8_mma(s, &L->attn_v_conv_proj, np, n_dyn, d, 0, s->x_bf16, xmv, s->x_act_sc, xsv, s->vdyn_buf, 0)) return 1;
            if (dispatch_mxfp8_mma(s, &L->attn_rel, np, n_head * n_rel, d, 0, s->x_bf16, xmq, s->x_act_sc, xsq, s->r_buf, 0)) return 1;
            if (dispatch_mxfp8_mma(s, &L->attn_sink_proj, np, n_head, d, 0, s->x_bf16, xmq, s->x_act_sc, xsq, s->sinks_buf, 0)) return 1;
            if (dispatch_mxfp8_mma(s, &L->attn_gate, np, n_q, d, 0, s->x_bf16, xmq, s->x_act_sc, xsq, s->gate_buf, 0)) return 1;
        } else {
            if (dispatch_mv(s, &L->attn_q, np, n_q, d, 0, xin, xq, s->q_buf, 0)) return 1;
            if (dispatch_mv(s, &L->attn_k, np, n_kv, d, 0, xin, xk, s->k_raw, 0)) return 1;
            if (k_dyn && dispatch_mv(s, &L->attn_k_conv_proj, np, n_dyn, d, 0, xin, xk, s->kdyn_buf, 0)) return 1;
            if (dispatch_mv(s, &L->attn_v, np, n_kv, d, 0, xin, xv, s->v_raw, 0)) return 1;
            if (v_dyn && dispatch_mv(s, &L->attn_v_conv_proj, np, n_dyn, d, 0, xin, xv, s->vdyn_buf, 0)) return 1;
            if (dispatch_mv(s, &L->attn_rel, np, n_head * n_rel, d, 0, xin, xq, s->r_buf, 0)) return 1;
            if (dispatch_mv(s, &L->attn_sink_proj, np, n_head, d, 0, xin, xq, s->sinks_buf, 0)) return 1;
            if (dispatch_mv(s, &L->attn_gate, np, n_q, d, 0, xin, xq, s->gate_buf, 0)) return 1;
        }
    } else {
        if (dispatch_mv(s, &L->attn_q, np, n_q, d, 0, xin, xq, s->q_buf, 0)) return 1;
        if (dispatch_mv(s, &L->attn_k, np, n_kv, d, 0, xin, xk, s->k_raw, 0)) return 1;
        if (k_dyn && dispatch_mv(s, &L->attn_k_conv_proj, np, n_dyn, d, 0, xin, xk, s->kdyn_buf, 0)) return 1;
        if (dispatch_mv(s, &L->attn_v, np, n_kv, d, 0, xin, xv, s->v_raw, 0)) return 1;
        if (v_dyn && dispatch_mv(s, &L->attn_v_conv_proj, np, n_dyn, d, 0, xin, xv, s->vdyn_buf, 0)) return 1;
        if (dispatch_mv(s, &L->attn_rel, np, n_head * n_rel, d, 0, xin, xq, s->r_buf, 0)) return 1;
        if (dispatch_mv(s, &L->attn_sink_proj, np, n_head, d, 0, xin, xq, s->sinks_buf, 0)) return 1;
        if (dispatch_mv(s, &L->attn_gate, np, n_q, d, 0, xin, xq, s->gate_buf, 0)) return 1;
    }

    float tau_alpha = is_swa ? 0.0f : hp->log_scale_alpha, tau_floor = (float)hp->log_scale_floor;
    int64_t dims0 = n_head | (n_head_kv << 16) | (hd << 32) | (n_rel << 48);
    int64_t dims1 = hp->rel_extent | ((int64_t)is_swa << 24) | (hp->swa << 32) | ((int64_t)s->kv_fp8 << 56);
    for (int64_t j = 0; j < np; j++) {
        InkSession *sj = slots[j];
        int64_t kv_cap = sj->kv_cap[il], kv_u16 = kv_cap * (sj->kv_fp8 ? (n_kv / 2) : n_kv), pos_j = sj->pos;
        if (hd == 128 && k_dyn == v_dyn) {
            CALL(s, K_KV1, n_head_kv, a_int(n_kv), a_int(k_dyn | (sj->kv_fp8 ? 2 : 0)), a_int(pos_j), a_int(kv_cap), a_f32(hp->qk_clip), a_f32(hp->rms_eps),
                 a_f32v(s->k_raw, j * n_kv, n_kv), a_f32v(s->v_raw, j * n_kv, n_kv),
                 a_tensor_f32(s, &L->attn_k_conv), a_tensor_f32(s, &L->attn_v_conv),
                 k_dyn ? a_f32v(s->kdyn_buf, j * n_dyn, n_dyn) : a_f32v(s->dummy_f32, 0, 64),
                 v_dyn ? a_f32v(s->vdyn_buf, j * n_dyn, n_dyn) : a_f32v(s->dummy_f32, 0, 64),
                 a_f32v(sj->conv_k[il], 0, n_kv * 3), a_f32v(sj->conv_v[il], 0, n_kv * 3),
                 a_u16v(sj->kv_k[il], 0, kv_u16), a_u16v(sj->kv_v[il], 0, kv_u16), a_u32v(sj->dev_pos, 0, 1));
        } else {
            CALL(s, K_CONVOLVE, n_kv, a_int(n_kv), a_int(n_head_kv), a_int(k_dyn), a_int(1),
                 a_f32v(s->k_raw, j * n_kv, n_kv), a_tensor_f32(s, &L->attn_k_conv),
                 k_dyn ? a_f32v(s->kdyn_buf, j * n_dyn, n_dyn) : a_f32v(s->dummy_f32, 0, 64), a_f32v(sj->conv_k[il], 0, n_kv * 3), a_f32v(s->k_buf, 0, n_kv));
            CALL(s, K_CONVOLVE, n_kv, a_int(n_kv), a_int(n_head_kv), a_int(v_dyn), a_int(1),
                 a_f32v(s->v_raw, j * n_kv, n_kv), a_tensor_f32(s, &L->attn_v_conv),
                 v_dyn ? a_f32v(s->vdyn_buf, j * n_dyn, n_dyn) : a_f32v(s->dummy_f32, 0, 64), a_f32v(sj->conv_v[il], 0, n_kv * 3), a_f32v(s->v_buf, 0, n_kv));
            CALL(s, K_CLIP, n_head_kv, a_int(hd), a_int(n_head_kv), a_int(0), a_f32(hp->qk_clip), a_f32(0.0f), a_f32(1.0f), a_int(pos_j),
                 a_f32v(s->k_buf, 0, n_kv), a_f32v(s->dummy_f32, 0, 64), a_u32v(sj->dev_pos, 0, 1));
            CALL(s, K_HEAD_RMSNORM, n_head_kv, a_int(hd), a_f32(hp->rms_eps), a_f32v(s->v_buf, 0, n_kv));
            CALL(s, sj->kv_fp8 ? K_KV_STORE_FP8 : K_KV_STORE, sj->kv_fp8 ? (n_kv / 2) : n_kv, a_int(n_kv), a_int(pos_j), a_int(kv_cap),
                 a_f32v(s->k_buf, 0, n_kv), a_f32v(s->v_buf, 0, n_kv), a_u16v(sj->kv_k[il], 0, kv_u16), a_u16v(sj->kv_v[il], 0, kv_u16), a_u32v(sj->dev_pos, 0, 1));
        }
        if (s->use_online_attn && s->attn_sk_o) {
            int64_t gqa = n_head / n_head_kv, q_in_g = gqa < 8 ? gqa : 8, g_chunks = (gqa + q_in_g - 1) / q_in_g, sk = 16;
            CALL(s, K_ATTN_ONLINE_SK, n_head_kv * g_chunks * sk, a_int(dims0), a_int(dims1), a_int(kv_cap), a_int(pos_j), a_int(1 | (sk << 16)),
                 a_f32v(s->q_buf, j * n_q, n_q), a_f32v(s->r_buf, j * n_head * n_rel, n_head * n_rel), a_tensor_f32(s, &L->attn_rel_bias),
                 a_f32v(s->sinks_buf, j * n_head, n_head), a_u16v(sj->kv_k[il], 0, kv_u16), a_u16v(sj->kv_v[il], 0, kv_u16),
                 a_f32v(s->attn_sk_o, 0, n_head * sk * hd), a_f32v(s->attn_sk_ms, 0, n_head * sk * 2),
                 a_int((L->attn_q_clip.present ? 1 : 0) | (L->attn_rel_clip.present ? 2 : 0)), a_f32(hp->qk_clip), a_f32(hp->rel_clip), a_f32(tau_alpha), a_f32(tau_floor),
                 L->attn_q_clip.present ? a_tensor_f32(s, &L->attn_q_clip) : a_f32v(s->dummy_f32, 0, 64),
                 L->attn_rel_clip.present ? a_tensor_f32(s, &L->attn_rel_clip) : a_f32v(s->dummy_f32, 0, 64), a_u32v(sj->dev_pos, 0, 1));
            CALL(s, K_ATTN_SK_REDUCE, n_head, a_int(sk), a_f32v(s->attn_sk_o, 0, n_head * sk * hd), a_f32v(s->attn_sk_ms, 0, n_head * sk * 2),
                 a_f32v(s->gate_buf, j * n_q, n_q), a_f32v(s->attn_out, j * n_q, n_q));
        } else {
            int64_t kv_info = kv_cap | ((int64_t)sj->max_ctx << 32);
            CALL(s, K_ATTN, n_head, a_int(dims0), a_int(dims1), a_int(kv_info), a_int(pos_j),
                 a_f32v(s->q_buf, j * n_q, n_q), a_f32v(s->r_buf, j * n_head * n_rel, n_head * n_rel), a_tensor_f32(s, &L->attn_rel_bias),
                 a_f32v(s->sinks_buf, j * n_head, n_head), a_f32v(s->gate_buf, j * n_q, n_q),
                 a_u16v(sj->kv_k[il], 0, kv_cap * n_kv), a_u16v(sj->kv_v[il], 0, kv_cap * n_kv),
                 a_f32v(s->attn_scores, 0, n_head * sj->max_ctx), a_f32v(s->attn_out, j * n_q, n_q),
                 a_int((L->attn_q_clip.present ? 1 : 0) | (L->attn_rel_clip.present ? 2 : 0)), a_f32(hp->qk_clip), a_f32(hp->rel_clip), a_f32(tau_alpha), a_f32(tau_floor),
                 L->attn_q_clip.present ? a_tensor_f32(s, &L->attn_q_clip) : a_f32v(s->dummy_f32, 0, 64),
                 L->attn_rel_clip.present ? a_tensor_f32(s, &L->attn_rel_clip) : a_f32v(s->dummy_f32, 0, 64), a_u32v(sj->dev_pos, 0, 1));
        }
    }

    int block_start = ip % hp->block_size == 0;
    if (block_start && *n_blocks >= INK_MAX_BLOCKS) return 1;
    const InkTensor *wo = &L->attn_output;
    if (use_mma && wo->type == INK_CUDA_TYPE_MXFP8 && (n_q % 128) == 0) {
        if (dispatch_mxfp8_quant_act(s, np, n_q, s->attn_out, 0, s->x_bf16, 0, s->x_act_sc, 0)) return 1;
        if (dispatch_mxfp8_mma(s, wo, np, d, n_q, 0, s->x_bf16, 0, s->x_act_sc, 0, s->o_raw, 0)) return 1;
    } else if (use_mma && (wo->type == INK_GGML_Q8_0 || wo->type == INK_GGML_IQ4_NL) && n_q % 32 == 0) {
        CALL(s, K_BF16_PACK, np * (n_q / 2), a_int(np * (n_q / 2)), a_f32v(s->attn_out, 0, np * n_q), a_u32v(s->x_bf16, 0, np * (n_q / 2)));
        if (wo->type == INK_GGML_Q8_0) { if (dispatch_q8_mma(s, wo, np, d, n_q, 0, s->x_bf16, 0, s->o_raw, 0)) return 1; }
        else { if (dispatch_iq4_mma(s, wo, np, d, n_q, s->x_bf16, 0, s->o_raw, 0)) return 1; }
    } else {
        if (dispatch_mv(s, wo, np, d, n_q, 0, s->attn_out, 0, s->o_raw, 0)) return 1;
    }
    if (s->has_ablate && ip < 32 && (s->ablate_has_layer[ip] & INK_ABLATE_ATTN)) {
        CALL(s, K_ABLATE_DIR, np, a_int(d), a_int((int64_t)(1 + ip) * d), a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d), a_f32v(s->o_raw, 0, nd));
    }
    for (int64_t j = 0; j < np; j++) {
        PcArg blk_j = block_start ? a_f32v(s->blocks, (int64_t)(*n_blocks) * stack + j * d, d) : a_f32v(s->dummy_f32, 0, 64);
        CALL(s, K_ATTN_POST, d, a_int(d), a_int(1), a_int(block_start),
             a_f32v(s->o_raw, j * d, d), a_tensor_f32(s, &L->attn_post_conv), a_f32v(slots[j]->conv_ao[il], 0, d * 3),
             a_f32v(s->cur, j * d, d), blk_j);
    }
    if (block_start) (*n_blocks)++;

    CALL(s, K_MIX, np, a_int(d), a_int(*n_blocks), a_int(1), a_int(stack),
         a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack), a_f32v(s->cur, 0, nd), a_tensor_f32(s, &L->ffn_res_query), a_f32v(s->norm_b2, 0, nd));
    PcBuffer ffn_src = s->norm_b2;
    if (has_messages) {
        if (dispatch_control(s, L, 3, 1, 0, np, s->norm_b2, s->norm_buf)) return 1;
        ffn_src = s->norm_buf;
    }
    CALL(s, K_RMSN, np, a_int(d), a_int(np), a_int(stack), a_int(0), a_f32(hp->rms_eps),
         a_int(arena_at(s, &L->ffn_norm)), a_int(0), a_int(0), a_arena(s), a_f32v(ffn_src, 0, nd), a_f32v(s->norm_buf, 0, nd));

    int64_t n_used = hp->n_expert_used, n_ff = hp->n_ff_exp;
    if (dispatch_mv(s, &L->ffn_gate_inp, np, hp->n_expert, d, 0, s->norm_buf, 0, s->router_logits, 0)) return 1;
    CALL(s, K_ROUTER, np, a_int(hp->n_expert), a_int(n_used), a_int(L->ffn_exp_probs_b.present ? 1 : 0), a_f32(hp->expert_weights_scale),
         a_f32v(s->router_logits, 0, np * hp->n_expert),
         L->ffn_exp_probs_b.present ? a_tensor_f32(s, &L->ffn_exp_probs_b) : a_f32v(s->dummy_f32, 0, 64),
         a_u32v(s->moe_ids, 0, np * n_used), a_f32v(s->moe_wts, 0, np * n_used));

    ExpertCache *c = &s->experts[ip];
    int64_t gu_q8 = (c->gu_type == INK_GGML_Q8_0), dn_q8 = (c->dn_type == INK_GGML_Q8_0);
    int is_nvfp4 = (c->gu_type == INK_CUDA_TYPE_NVFP4);
    if (use_mma && n_ff % 32 == 0 && c->cap >= hp->n_expert && np <= 8 && n_used <= 8 && hp->n_expert <= 128) {
        int64_t n_ent = np * n_used;
        PcArg a_slot = a_u32v(s->moe_tasks, 0, n_ent), a_base = a_u32v(s->moe_tasks, n_ent, n_ent);
        PcArg a_cnt = a_u32v(s->moe_tasks, n_ent * 2, n_ent), a_tok = a_u32v(s->moe_tasks, n_ent * 3, n_ent), a_pair = a_u32v(s->moe_tasks, n_ent * 4, n_ent);
        if (is_nvfp4) {
            PcArg qargs[6] = {
                a_int(np), a_int(d), a_f32(INK_NVFP4_GSCALE_X),
                a_f32v(s->norm_buf, 0, nd), a_u32v(s->x_bf16, 0, np * (d / 8)), a_u32v(s->x_act_sc, 0, np * (d / 64)),
            };
            if (pc_launch_groups(s->k_sm120_nvfp4_quant, np * (d / 64), 64, qargs, 6, s->stream) != PC_OK) return 1;
        } else {
            CALL(s, K_BF16_PACK, np * (d / 2), a_int(np * (d / 2)), a_f32v(s->norm_buf, 0, nd), a_u32v(s->x_bf16, 0, np * (d / 2)));
        }
        CALL(s, K_WB_MOE_DEDUP_128, 1, a_int(hp->n_expert), a_int(n_used), a_int(np), a_u32v(s->moe_ids, 0, n_ent), a_slot, a_base, a_cnt, a_tok, a_pair);
        if (is_nvfp4) {
            int64_t gu_tot_w = (int64_t)(c->gu_bytes / 4), gu_nv_w = 2 * n_ff * (d / 8);
            int64_t dn_tot_w = (int64_t)(c->dn_bytes / 4), dn_nv_w = d * (n_ff / 8);
            float eff_sc = INK_NVFP4_GSCALE_W * INK_NVFP4_GSCALE_X;
            if (s->nvfp4_moe_swz && s->k_tc120_nvfp4_moe_gu_situ_swz_nb16 && s->k_tc120_nvfp4_moe_dn_swz_16_nb16) {
                PcArg gs_args[20] = {
                    a_int(n_ff), a_int(d), a_f32(eff_sc), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta), a_f32(INK_NVFP4_GSCALE_X),
                    a_int(gu_tot_w), a_int(gu_tot_w), a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_nv_w * 4, (int64_t)c->cap * gu_tot_w),
                    a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 8)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 64)),
                    a_slot, a_base, a_cnt, a_tok, a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                    a_u32v(s->moe_hid_bf16, 0, n_ent * (n_ff / 8)), a_u32v(s->moe_hid_sc, 0, n_ent * (n_ff / 64)),
                };
                if ((s->use_sm120_pdl
                        ? ps_cuda_launch_groups_pdl(s->k_tc120_nvfp4_moe_gu_situ_swz_nb16, n_ent * (n_ff / 32), 128, gs_args, 20, s->stream, 1)
                        : pc_launch_groups(s->k_tc120_nvfp4_moe_gu_situ_swz_nb16, n_ent * (n_ff / 32), 128, gs_args, 20, s->stream)) != PC_OK) return 1;
                PcArg dn16_args[14] = {
                    a_int(d), a_int(n_ff), a_f32(eff_sc), a_int(dn_tot_w), a_int(dn_tot_w),
                    a_view(c->dn, 0, (int64_t)c->cap * dn_tot_w), a_view(c->dn, dn_nv_w * 4, (int64_t)c->cap * dn_tot_w),
                    a_u32v(s->moe_hid_bf16, 0, n_ent * (n_ff / 8)), a_u32v(s->moe_hid_sc, 0, n_ent * (n_ff / 64)),
                    a_slot, a_base, a_cnt, a_pair, a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d),
                };
                if ((s->use_sm120_pdl
                        ? ps_cuda_launch_groups_pdl(s->k_tc120_nvfp4_moe_dn_swz_16_nb16, n_ent * (d / 16), 32, dn16_args, 14, s->stream, 1)
                        : pc_launch_groups(s->k_tc120_nvfp4_moe_dn_swz_16_nb16, n_ent * (d / 16), 32, dn16_args, 14, s->stream)) != PC_OK) return 1;
            } else {
                CALL(s, K_SM120_NVFP4_MOE_GU_NB8, n_ent * ((2 * n_ff + 63) / 64), a_int(n_ff), a_int(d), a_f32(eff_sc),
                     a_int(gu_tot_w), a_int(gu_tot_w), a_view(c->gu, 0, (int64_t)c->cap * gu_tot_w), a_view(c->gu, gu_nv_w * 4, (int64_t)c->cap * gu_tot_w),
                     a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 8)), a_u32v(s->x_act_sc, 0, (int64_t)s->batch * (d / 64)),
                     a_slot, a_base, a_cnt, a_tok, a_f32v(s->moe_gu_out, 0, n_ent * 2 * n_ff));
                CALL(s, K_MOE_SITU_NVFP4_PACK, n_ent * (n_ff / 64), a_int(n_ent), a_int(n_ff), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta), a_f32(INK_NVFP4_GSCALE_X),
                     a_f32v(s->moe_gu_out, 0, n_ent * 2 * n_ff), a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                     a_u32v(s->moe_hid_bf16, 0, n_ent * (n_ff / 8)), a_u32v(s->moe_hid_sc, 0, n_ent * (n_ff / 64)));
                CALL(s, K_SM120_NVFP4_MOE_DN_NB8, n_ent * ((d + 63) / 64), a_int(d), a_int(n_ff), a_f32(eff_sc),
                     a_int(dn_tot_w), a_int(dn_tot_w), a_view(c->dn, 0, (int64_t)c->cap * dn_tot_w), a_view(c->dn, dn_nv_w * 4, (int64_t)c->cap * dn_tot_w),
                     a_u32v(s->moe_hid_bf16, 0, n_ent * (n_ff / 8)), a_u32v(s->moe_hid_sc, 0, n_ent * (n_ff / 64)),
                     a_slot, a_base, a_cnt, a_pair, a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d));
            }
        } else {
            int64_t gu_w = (int64_t)((size_t)c->cap * c->gu_bytes / 4), dn_w = (int64_t)((size_t)c->cap * c->dn_bytes / 4);
            CALL(s, gu_q8 ? K_MOE_GU_Q8_MMA : K_MOE_GU_IQ4_NB8, n_ent * ((2 * n_ff + 15) / 16), a_int(n_ff), a_int(d),
                 a_view(c->gu, 0, gu_w), a_view(c->gu, 0, gu_w * 2), a_u32v(s->x_bf16, 0, (int64_t)s->batch * (d / 2)),
                 a_slot, a_base, a_cnt, a_tok, a_f32v(s->moe_gu_out, 0, n_ent * 2 * n_ff));
            CALL(s, K_MOE_SITU_PACK, n_ent * (n_ff / 2), a_int(n_ent), a_int(n_ff), a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
                 a_f32v(s->moe_gu_out, 0, n_ent * 2 * n_ff), a_pair, a_f32v(s->moe_wts, 0, (int64_t)s->batch * n_used),
                 a_u32v(s->moe_hid_bf16, 0, n_ent * (n_ff / 2)));
            CALL(s, dn_q8 ? K_MOE_DOWN_Q8_MMA : K_MOE_DOWN_IQ4_NB8, n_ent * ((d + 15) / 16), a_int(d), a_int(n_ff),
                 a_view(c->dn, 0, dn_w), a_view(c->dn, 0, dn_w * 2), a_u32v(s->moe_hid_bf16, 0, n_ent * (n_ff / 2)),
                 a_slot, a_base, a_cnt, a_pair, a_f32v(s->moe_down_out, 0, (int64_t)s->batch * n_used * d));
        }
        CALL(s, K_MOE_SUM_DOWN, nd, a_int(d), a_int(np), a_int(n_used), a_f32v(s->moe_down_out, 0, n_ent * d), a_f32v(s->moe_out, 0, nd));
    } else {
        PcBuffer ids = s->moe_ids;
        if (stream_experts(s, ip, (int)(np * n_used), &ids) != 0) return 1;
        CALL(s, K_MOE_GU, np * n_used * ((n_ff + 15) / 16), a_int(n_ff), a_int(d), a_int(n_used), a_int(gu_q8),
             a_f32(hp->situ_beta), a_f32(hp->situ_linear_beta),
             a_view(c->gu, 0, (int64_t)((size_t)c->cap * c->gu_bytes / 4)), a_view(c->gu, 0, (int64_t)((size_t)c->cap * c->gu_bytes / 2)),
             a_f32v(s->norm_buf, 0, nd), a_u32v(ids, 0, np * n_used), a_f32v(s->moe_hid, 0, np * n_used * n_ff));
        CALL(s, K_MOE_DOWN, np * ((d + 31) / 32), a_int(d), a_int(n_ff), a_int(n_used), a_int(dn_q8),
             a_view(c->dn, 0, (int64_t)((size_t)c->cap * c->dn_bytes / 4)), a_view(c->dn, 0, (int64_t)((size_t)c->cap * c->dn_bytes / 2)),
             a_f32v(s->moe_hid, 0, np * n_used * n_ff), a_u32v(ids, 0, np * n_used), a_f32v(s->moe_wts, 0, np * n_used), a_f32v(s->moe_out, 0, nd));
    }
    if (s->has_ablate && ip < 32 && (s->ablate_has_layer[ip] & INK_ABLATE_MOE)) {
        CALL(s, K_ABLATE_DIR, np, a_int(d), a_int((int64_t)(1 + ip) * d), a_f32v(s->ablate_dirs, 0, (1 + hp->n_phys) * d), a_f32v(s->moe_out, 0, nd));
    }
    for (int64_t j = 0; j < np; j++) {
        CALL(s, K_MOE_POST, d, a_int(d), a_int(1), a_f32v(s->moe_out, j * d, d),
             a_tensor_f32(s, &L->ffn_post_conv), a_f32v(slots[j]->conv_fo[il], 0, d * 3),
             a_f32v(s->cur, j * d, d), a_f32v(s->cur, j * d, d));
    }
    return 0;
}

static int ink_step_slots_chunk_cuda(InkSession **slots, const int32_t *tokens, int n_slots) {
    if (!slots || !tokens || n_slots < 1 || n_slots > INK_BATCH_MAX_SLOTS) return 1;
    if (n_slots == 1) return ink_step(slots[0], tokens[0], 1);

    InkSession *s = slots[0];
    if (!s || s->batch < n_slots) return 1;
    const InkHParams *hp = &s->gguf.hp;
    int64_t np = n_slots, d = hp->n_embd, nd = np * d, stack = (int64_t)s->batch * d;
    int64_t nv = hp->n_vocab_unpadded > 0 ? hp->n_vocab_unpadded : hp->n_vocab;
    double began = pc_seconds();

    for (int j = 0; j < n_slots; j++) {
        InkSession *sj = slots[j];
        if (!sj || sj->pos >= sj->max_ctx || tokens[j] < 0 || tokens[j] >= hp->n_vocab) return 1;
        if (ink_flush_spec(sj) != 0) return 1;
        sj->spec_head = sj->spec_tail = 0;
        sj->spec_active_idx = -1;
        if (upload_embd_row(s, j, tokens[j]) != 0) return 1;
    }
    if (enqueue_embed(s, np, s->cur) != 0) return 1;

    int n_blocks = 0, start = (int)hp->loop_start, end = (int)hp->loop_end, loop_len = end - start;
    for (int il = 0; il < start; il++) {
        if (dispatch_layer_slots_cuda(s, il, il, slots, np, &n_blocks, 0) != 0) return 1;
    }
    CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->prelude, 0, nd));
    int prelude_n_blocks = n_blocks;
    if (prelude_n_blocks > 0) {
        int64_t n = (int64_t)prelude_n_blocks * stack;
        CALL(s, K_COPY, n, a_int(n), a_f32v(s->blocks, 0, n), a_f32v(s->prelude_blk, 0, n));
    }
    for (int pass = 0; pass < hp->loop_count; pass++) {
        int bank_n_blocks = 0;
        if (pass > 0) {
            int src_off = prelude_n_blocks + 1;
            bank_n_blocks = n_blocks - src_off < 0 ? 0 : (n_blocks - src_off);
            if (bank_n_blocks > 0) {
                int64_t n = (int64_t)bank_n_blocks * stack;
                CALL(s, K_COPY, n, a_int(n), a_f32v(s->blocks, (int64_t)src_off * stack, n), a_f32v(s->bank_blk, 0, n));
            }
            CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->cur, 0, nd), a_f32v(s->bank_out, 0, nd));
            CALL(s, K_COPY, nd, a_int(nd), a_f32v(s->prelude, 0, nd), a_f32v(s->cur, 0, nd));
            n_blocks = prelude_n_blocks;
            if (prelude_n_blocks > 0) {
                int64_t n = (int64_t)prelude_n_blocks * stack;
                CALL(s, K_COPY, n, a_int(n), a_f32v(s->prelude_blk, 0, n), a_f32v(s->blocks, 0, n));
            }
        }
        for (int ip = start; ip < end; ip++) {
            int il = (pass == 0) ? ip : (int)hp->n_phys + (pass - 1) * loop_len + (ip - start);
            if (pass > 0) {
                const InkLayerTensors *ML = &s->gguf.layers[ip];
                CALL(s, K_MIX, np * 4, a_int(d), a_int(bank_n_blocks), a_int(4), a_int(stack),
                     a_f32v(s->bank_blk, 0, INK_MAX_BLOCKS * stack), a_f32v(s->bank_out, 0, nd),
                     a_tensor_f32(s, &ML->loop_msg_query), a_f32v(s->messages, 0, 4 * stack));
            }
            if (dispatch_layer_slots_cuda(s, il, ip, slots, np, &n_blocks, pass > 0) != 0) return 1;
        }
    }
    for (int il = end; il < hp->n_phys; il++) {
        if (dispatch_layer_slots_cuda(s, il, il, slots, np, &n_blocks, 0) != 0) return 1;
    }

    if (s->spec_logits && s->spec_hidden && np <= 8) {
        if (dispatch_spec_logits(s, np, n_blocks) != 0) return 1;
        for (int j = 0; j < n_slots; j++) {
            CALL(s, K_COPY, nv, a_int(nv), a_f32v(s->spec_logits, (int64_t)j * nv, nv), a_f32v(slots[j]->logits, 0, nv));
        }
    } else {
        CALL(s, K_MIX, np, a_int(d), a_int(n_blocks), a_int(1), a_int(stack),
             a_f32v(s->blocks, 0, INK_MAX_BLOCKS * stack), a_f32v(s->cur, 0, nd), a_tensor_f32(s, &s->gguf.out_res_query), a_f32v(s->norm_buf, 0, nd));
        CALL(s, K_RMSNORM, np, a_int(d), a_int(1), a_f32(hp->rms_eps), a_f32v(s->norm_buf, 0, nd), a_tensor_f32(s, &s->gguf.out_norm), a_f32v(s->norm_buf, 0, nd));
        for (int j = 0; j < n_slots; j++) {
            if (dispatch_mv(s, &s->gguf.output, 1, nv, d, 0, s->norm_buf, (int64_t)j * d, slots[j]->logits, 0) != 0) return 1;
            if (hp->logit_softcap > 0.0f) {
                CALL(s, K_SOFTCAP, nv, a_int(nv), a_f32(hp->logit_softcap), a_f32v(slots[j]->logits, 0, nv));
            }
        }
    }
    for (int j = 0; j < n_slots; j++) {
        if (pc_download(slots[j]->logits_host, slots[j]->logits, (size_t)nv * 4, s->stream) != PC_OK) return 1;
    }
    if (pc_sync_stream(s->stream) != PC_OK) return 1;
    s->total_gpu_seconds += pc_seconds() - began;
    for (int j = 0; j < n_slots; j++) {
        InkSession *sj = slots[j];
        if (sj->live_tokens && sj->pos < sj->max_ctx) { sj->live_tokens[sj->pos] = tokens[j]; sj->live_len = sj->pos + 1; }
        if (sj->tok_hist && sj->pos < sj->max_ctx) { sj->tok_hist[sj->pos] = tokens[j]; if (sj->pos + 1 > sj->tok_hist_len) sj->tok_hist_len = sj->pos + 1; }
        sj->pos += 1;
        ink_mark_written_cuda(sj, sj->pos);
        sj->total_steps += 1;
        sj->logits_host_valid = 1;
        sj->hidden_host_valid = 0;
        sj->argmax_valid = 0;
    }
    return 0;
}

int ink_step_slots(InkSession **slots, const int32_t *tokens, int n_slots) {
    if (!slots || !tokens || n_slots < 1 || n_slots > INK_BATCH_MAX_SLOTS) return 1;
    if (n_slots == 1) return ink_step(slots[0], tokens[0], 1);
    InkSession *s = slots[0];
    if (!s || s->batch < 1) return 1;
    int max_chunk = s->batch < INK_BATCH_MAX_SLOTS ? s->batch : INK_BATCH_MAX_SLOTS;
    for (int off = 0; off < n_slots; off += max_chunk) {
        int chunk = (n_slots - off < max_chunk) ? (n_slots - off) : max_chunk;
        if (ink_step_slots_chunk_cuda(slots + off, tokens + off, chunk) != 0) return 1;
    }
    return 0;
}

static float next_u01_cuda(uint64_t *rng_state) {
    uint64_t x = rng_state ? *rng_state : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    if (rng_state) *rng_state = x;
    return (float)((x * 2685821657736338717ULL) >> 40) / (float)(1ULL << 24);
}

static inline int ink_has_penalties_cuda(const InkSampleParams *p) {
    return p && p->recent_tokens && p->n_recent_tokens > 0 &&
           (fabsf(p->presence_penalty) > 1e-6f || fabsf(p->frequency_penalty) > 1e-6f);
}

static inline float ink_token_penalty_cuda(int32_t tok, const InkSampleParams *p) {
    if (!ink_has_penalties_cuda(p)) return 0.0f;
    int count = 0;
    const int32_t *rt = p->recent_tokens;
    int nr = p->n_recent_tokens;
    for (int i = 0; i < nr; i++) {
        if (rt[i] == tok) count++;
    }
    if (count == 0) return 0.0f;
    return p->presence_penalty + p->frequency_penalty * (float)count;
}

static int32_t sample_logits_ex_cuda(const float *logits, int n, const InkSampleParams *p, uint64_t *rng_state,
                                     int32_t verify_draft, int *out_accepted) {
    if (!logits || n <= 0) return -1;
    int has_pen = ink_has_penalties_cuda(p);
    float temp = p ? p->temperature : 0.0f;
    if (temp <= 1e-6f) {
        int best = 0;
        float bv = has_pen ? (logits[0] - ink_token_penalty_cuda(0, p)) : logits[0];
        for (int i = 1; i < n; i++) {
            float v = has_pen ? (logits[i] - ink_token_penalty_cuda(i, p)) : logits[i];
            if (v > bv) { bv = v; best = i; }
        }
        if (out_accepted) *out_accepted = (verify_draft >= 0 && best == verify_draft) ? 1 : 0;
        return (int32_t)best;
    }
    int top_k = (p && p->top_k > 0 && p->top_k < n) ? p->top_k : 40;
    float top_p = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 0.95f;
    int idx_stack[64];
    float val_stack[64];
    int *idx = (top_k <= 64) ? idx_stack : (int *)malloc((size_t)top_k * sizeof(int));
    float *val = (top_k <= 64) ? val_stack : (float *)malloc((size_t)top_k * sizeof(float));
    if (!idx || !val) { if (top_k > 64) { free(idx); free(val); } return 0; }
    int k = 0;
    float inv_t = 1.0f / temp;
    for (int i = 0; i < n; i++) {
        float lv = has_pen ? (logits[i] - ink_token_penalty_cuda(i, p)) : logits[i];
        float v = lv * inv_t;
        if (k < top_k) {
            int j = k++;
            while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; }
            val[j] = v; idx[j] = i;
        } else if (v > val[top_k - 1]) {
            int j = top_k - 1;
            while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; }
            val[j] = v; idx[j] = i;
        }
    }
    float mx = val[0], sum = 0.0f;
    for (int i = 0; i < k; i++) { val[i] = expf(val[i] - mx); sum += val[i]; }
    float cum = 0.0f;
    int cut = k;
    for (int i = 0; i < k; i++) {
        val[i] /= sum;
        cum += val[i];
        if (cum >= top_p) { cut = i + 1; break; }
    }
    float norm = 0.0f;
    for (int i = 0; i < cut; i++) norm += val[i];
    for (int i = 0; i < cut; i++) val[i] /= norm;

    int chosen = idx[0];
    if (verify_draft >= 0) {
        float p_draft = 0.0f;
        int draft_pos = -1;
        for (int i = 0; i < cut; i++) {
            if (idx[i] == verify_draft) { p_draft = val[i]; draft_pos = i; break; }
        }
        float u = next_u01_cuda(rng_state);
        if (u < p_draft) {
            if (out_accepted) *out_accepted = 1;
            chosen = verify_draft;
        } else {
            if (out_accepted) *out_accepted = 0;
            float rem = 1.0f - p_draft;
            if (rem <= 1e-7f) {
                chosen = idx[0];
            } else {
                float r = next_u01_cuda(rng_state);
                float acc = 0.0f;
                chosen = (draft_pos == 0 && cut > 1) ? idx[1] : idx[0];
                for (int i = 0; i < cut; i++) {
                    if (i == draft_pos) continue;
                    acc += val[i] / rem;
                    if (r <= acc) { chosen = idx[i]; break; }
                }
            }
        }
    } else {
        float r = next_u01_cuda(rng_state);
        float acc = 0.0f;
        for (int i = 0; i < cut; i++) {
            acc += val[i];
            if (r <= acc) { chosen = idx[i]; break; }
        }
    }
    if (top_k > 64) { free(idx); free(val); }
    return (int32_t)chosen;
}

int ink_prefill(InkSession *s, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    if (n_tokens <= 0) return 0;
    if (n_tokens == 1) return ink_step(s, tokens[0], compute_last_logits);
    s->spec_head = 0;
    s->spec_tail = 0;
    s->spec_active_idx = -1;
    if (ink_flush_spec(s) != 0) return 1;
    if (s->dspark.ready && s->dspark.pending_got > 0) {
        if (ink_dspark_flush_pending(s) != 0) return 1;
    }
    if (s->tok_hist && s->pos + n_tokens <= s->max_ctx) {
        memcpy(s->tok_hist + s->pos, tokens, (size_t)n_tokens * sizeof(int32_t));
        if (s->pos + n_tokens > s->tok_hist_len) s->tok_hist_len = s->pos + n_tokens;
    }
    if (s->live_tokens && s->pos + n_tokens <= s->max_ctx) {
        memcpy(s->live_tokens + s->pos, tokens, (size_t)n_tokens * sizeof(int32_t));
        s->live_len = s->pos + n_tokens;
    }
    double began = pc_seconds();
    for (int at = 0; at < n_tokens; at += s->batch) {
        int np = n_tokens - at < s->batch ? n_tokens - at : s->batch;
        int need_logits = compute_last_logits && at + np == n_tokens;
        int chunk_pos0 = s->pos;
        if (enqueue_batch(s, tokens + at, np, need_logits) != 0) {
            pc_sync_stream(s->stream);
            return 1;
        }
        if (s->dspark.ready && s->dspark.pos == chunk_pos0) {
            if (ink_dspark_enqueue_absorb(s, np, np, chunk_pos0) != 0) {
                pc_sync_stream(s->stream);
                return 1;
            }
        }
    }
    double queued = pc_seconds();
    if (pc_sync_stream(s->stream) != PC_OK) return host_fail(s, "device");
    if (compute_last_logits && s->dma) {
        s->argmax_host = s->dma->argmax_host;
        if (s->varloop_enabled) memcpy(s->top2_host, s->dma->top2_host, 16);
    }
    ink_ngram_sync_to(s, s->tok_hist_len);
    s->total_gpu_seconds += pc_seconds() - began;
    s->queue_seconds += queued - began;
    return 0;
}

/* ---- Runtime LoRA Management, ZDR Slot Zeroing, and Multimodal Embedding Overrides ---- */

static void ink_cuda_invalidate_graphs(InkSession *s) {
    if (!s || s->is_slot_clone) return;
    int had_any = 0;
    for (int i = 0; i < 2; i++) {
        if (s->decode_graph[i]) { pc_graph_free(s->decode_graph[i]); s->decode_graph[i] = NULL; had_any = 1; }
        if (s->stream_tail[i]) { pc_graph_free(s->stream_tail[i]); s->stream_tail[i] = NULL; had_any = 1; }
    }
    if (s->varloop_fast_graph) { pc_graph_free(s->varloop_fast_graph); s->varloop_fast_graph = NULL; had_any = 1; }
    for (int i = 0; i < 33; i++) {
        if (s->verify_graph[i]) { pc_graph_free(s->verify_graph[i]); s->verify_graph[i] = NULL; had_any = 1; }
        if (s->tree_verify_graph[i]) { pc_graph_free(s->tree_verify_graph[i]); s->tree_verify_graph[i] = NULL; had_any = 1; }
    }
    for (int il = 0; il < INK_MAX_SLOTS; il++) {
        if (s->stream_seg[il]) { pc_graph_free(s->stream_seg[il]); s->stream_seg[il] = NULL; had_any = 1; }
    }
    if (had_any) s->graph_recapture_stalls++;
    s->stream_segs_ready = 0;
    ps_cuda_graph_bucket_invalidate(&s->slot_graph_bucket, pc_graph_free);
}

void ink_session_unload_lora(InkSession *s) {
    if (!s) return;
    if (s->device_open && s->stream) (void)pc_sync_stream(s->stream);
    s->lora_loaded = 0;
    s->active_lora_id[0] = '\0';
    s->active_lora_path[0] = '\0';
    s->active_lora_scale = 0.0f;
    s->has_ablate = 0;
    s->ablate_has_emb = 0;
    memset(s->ablate_has_layer, 0, sizeof s->ablate_has_layer);
    if (!s->is_slot_clone) {
        free(s->ablate_emb_dir);
        s->ablate_emb_dir = NULL;
        if (s->ablate_dirs_in_weights && s->weights && s->stream) {
            (void)pc_fill(s->weights, 0, INK_L2_LO_SLOT_BYTES / 4, s->stream);
        } else {
            free_buf(&s->ablate_dirs);
        }
        ink_lora_close(&s->lora);
        s->embd_is_f32 = (s->gguf.tok_embd.type != INK_GGML_Q8_0) ? 1 : 0;
        if (s->coop_ldesc) (void)ink_cuda_upload_coop_ldesc(s);
        ink_cuda_invalidate_graphs(s);
    }
}

int ink_session_load_lora(InkSession *s, const char *lora_path, const char *lora_id,
                          float scale, char *err, size_t err_bytes) {
    if (!s || !lora_path || !lora_path[0]) {
        if (err && err_bytes) snprintf(err, err_bytes, "invalid arguments to ink_session_load_lora");
        return 1;
    }
    if (s->is_slot_clone) {
        if (err && err_bytes) snprintf(err, err_bytes, "ink_session_load_lora must be called on primary InkSession");
        return 1;
    }
    const InkHParams *hp = &s->gguf.hp;
    InkLora nl;
    memset(&nl, 0, sizeof nl);
    if (ink_lora_open(lora_path, &nl, err, err_bytes) != 0) return 1;

    size_t ab_elems = (size_t)(1 + hp->n_phys) * (size_t)hp->n_embd;
    float *ab_host = (float *)calloc(ab_elems, sizeof(float));
    int ab_has_emb = 0;
    uint8_t ab_layers[32];
    memset(ab_layers, 0, sizeof ab_layers);
    char ab_err[256] = "";
    int got_ablate = 0;
    if (ab_host &&
        ink_lora_extract_ablate(&nl, (int)hp->n_phys, (int)hp->n_embd, (int)hp->n_expert,
                                ab_host, &ab_has_emb, ab_layers, ab_err, sizeof ab_err) == 0) {
        got_ablate = 1;
    } else if (nl.n_bound_tensors <= 0) {
        free(ab_host);
        ink_lora_close(&nl);
        if (err && err_bytes) {
            snprintf(err, err_bytes, "%s", ab_err[0] ? ab_err : "LoRA contains no supported Inkling tensors");
        }
        return 1;
    }

    PcBuffer new_ab_dev = 0;
    int reuse_l2_slot = 0;
    float *new_ab_emb = NULL;
    if (got_ablate) {
        size_t ab_bytes = ab_elems * sizeof(float);
        if (s->ablate_dirs_in_weights && s->weights && ab_bytes <= INK_L2_LO_SLOT_BYTES) {
            reuse_l2_slot = 1;
        } else {
            if (alloc_zero(s, &new_ab_dev, ab_bytes) != 0 ||
                pc_upload(new_ab_dev, ab_host, ab_bytes, s->stream) != PC_OK ||
                pc_sync_stream(s->stream) != PC_OK) {
                free_buf(&new_ab_dev);
                free(ab_host);
                ink_lora_close(&nl);
                if (err && err_bytes) snprintf(err, err_bytes, "failed uploading LoRA buffers to CUDA device");
                return 1;
            }
        }
        if (ab_has_emb) {
            new_ab_emb = (float *)malloc((size_t)hp->n_embd * sizeof(float));
            if (!new_ab_emb) {
                free_buf(&new_ab_dev);
                free(ab_host);
                ink_lora_close(&nl);
                if (err && err_bytes) snprintf(err, err_bytes, "oom allocating embedding LoRA vector");
                return 1;
            }
            memcpy(new_ab_emb, ab_host, (size_t)hp->n_embd * sizeof(float));
        }
    }

    ink_session_unload_lora(s);
    if (got_ablate && reuse_l2_slot) {
        size_t ab_bytes = ab_elems * sizeof(float);
        if (pc_upload(s->weights, ab_host, ab_bytes, s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) {
            free(ab_host);
            free(new_ab_emb);
            ink_lora_close(&nl);
            if (err && err_bytes) snprintf(err, err_bytes, "failed uploading LoRA into L2 slot");
            return 1;
        }
        s->ablate_dirs = s->weights;
        s->ablate_dirs_in_weights = 1;
    }
    free(ab_host);

    s->lora = nl;
    s->lora_loaded = 1;
    s->active_lora_scale = (scale > 0.0f) ? scale : 1.0f;
    if (lora_id && lora_id[0]) {
        snprintf(s->active_lora_id, sizeof s->active_lora_id, "%s", lora_id);
    } else {
        const char *sl = strrchr(lora_path, '/');
        snprintf(s->active_lora_id, sizeof s->active_lora_id, "%s", sl ? (sl + 1) : lora_path);
    }
    snprintf(s->active_lora_path, sizeof s->active_lora_path, "%s", lora_path);
    if (got_ablate) {
        if (!reuse_l2_slot) {
            s->ablate_dirs = new_ab_dev;
            s->ablate_dirs_in_weights = 0;
        }
        s->ablate_emb_dir = new_ab_emb;
        s->ablate_has_emb = ab_has_emb;
        memcpy(s->ablate_has_layer, ab_layers, sizeof ab_layers);
        s->has_ablate = ab_has_emb ? 1 : 0;
        for (int ip = 0; ip < hp->n_phys && ip < 32; ip++) {
            if (s->ablate_has_layer[ip]) s->has_ablate = 1;
        }
        s->embd_is_f32 = (s->gguf.tok_embd.type != INK_GGML_Q8_0 || s->ablate_has_emb) ? 1 : 0;
    }
    if (s->coop_ldesc) (void)ink_cuda_upload_coop_ldesc(s);
    ink_cuda_invalidate_graphs(s);
    return 0;
}

const char *ink_session_active_lora_id(const InkSession *s) {
    return (s && s->lora_loaded && s->active_lora_id[0]) ? s->active_lora_id : NULL;
}

uint64_t ink_clear_request_spec_context(InkSession *s);

void ink_zero_slot_kv_and_act(InkSession *s) {
    if (!s) return;
    (void)ink_clear_request_spec_context(s);
    const InkHParams *hp = &s->gguf.hp;
    size_t n_kv = (size_t)(hp->n_head_kv * hp->head_dim);
    size_t kv_b_per_tok = s->kv_fp8 ? n_kv : (n_kv * 2u);
    size_t d = (size_t)hp->n_embd;

    /* 1. Zero every logical slot's KV cache on GPU */
    for (int il = 0; il < s->n_slots && il < INK_MAX_SLOTS; il++) {
        size_t kv_bytes = (size_t)s->kv_cap[il] * kv_b_per_tok;
        if (s->kv_k[il] && kv_bytes > 0) (void)ps_cuda_zero_device_range(s->kv_k[il], 0, kv_bytes, s->stream);
        if (s->kv_v[il] && kv_bytes > 0) (void)ps_cuda_zero_device_range(s->kv_v[il], 0, kv_bytes, s->stream);
    }
    /* 2. Zero shortconv history and logits on GPU */
    if (s->conv_all && s->conv_all_elems > 0) {
        (void)ps_cuda_zero_device_range(s->conv_all, 0, s->conv_all_elems * sizeof(float), s->stream);
    }
    if (s->logits && hp->n_vocab > 0) {
        (void)ps_cuda_zero_device_range(s->logits, 0, (size_t)hp->n_vocab * sizeof(float), s->stream);
    }
    /* 3. Zero shared scratch activations only when retiring primary session (never clobber sibling clones) */
    if (!s->is_slot_clone && s->batch > 0 && d > 0) {
        size_t bd_bytes = (size_t)s->batch * d * sizeof(float);
        if (s->cur)          (void)ps_cuda_zero_device_range(s->cur, 0, bd_bytes, s->stream);
        if (s->norm_buf)     (void)ps_cuda_zero_device_range(s->norm_buf, 0, bd_bytes, s->stream);
        if (s->o_raw)        (void)ps_cuda_zero_device_range(s->o_raw, 0, bd_bytes, s->stream);
        if (s->moe_out)      (void)ps_cuda_zero_device_range(s->moe_out, 0, bd_bytes, s->stream);
        if (s->spec_hidden)  (void)ps_cuda_zero_device_range(s->spec_hidden, 0, 8u * d * sizeof(float), s->stream);
        if (s->spec_logits && hp->n_vocab > 0) {
            (void)ps_cuda_zero_device_range(s->spec_logits, 0, 8u * (size_t)hp->n_vocab * sizeof(float), s->stream);
        }
    }
    if (s->device_open && s->stream) (void)pc_sync_stream(s->stream);

    /* 4. Volatile wipe host buffers and snapshots */
    if (s->logits_host && hp->n_vocab > 0) ps_cuda_secure_zero_host(s->logits_host, (size_t)hp->n_vocab * sizeof(float));
    if (s->hidden_host && d > 0)           ps_cuda_secure_zero_host(s->hidden_host, d * sizeof(float));
    if (s->live_tokens && s->max_ctx > 0)  ps_cuda_secure_zero_host(s->live_tokens, (size_t)s->max_ctx * sizeof(int32_t));
    if (s->tok_hist && s->max_ctx > 0)     ps_cuda_secure_zero_host(s->tok_hist, (size_t)s->max_ctx * sizeof(int32_t));
    if (s->pred_toks && s->pred_cap > 0)   ps_cuda_secure_zero_host(s->pred_toks, (size_t)s->pred_cap * sizeof(int32_t));
    if (s->sess_hist && s->sess_hist_cap > 0) ps_cuda_secure_zero_host(s->sess_hist, (size_t)s->sess_hist_cap * sizeof(int32_t));
    if (s->ws_toks && s->ws_cap > 0)       ps_cuda_secure_zero_host(s->ws_toks, (size_t)s->ws_cap * sizeof(int32_t));
    if (s->ngram_keys)                     ps_cuda_secure_zero_host(s->ngram_keys, INK_NGRAM_TOTAL * sizeof(uint64_t));
    if (s->ngram_refs)                     ps_cuda_secure_zero_host(s->ngram_refs, INK_NGRAM_TOTAL * sizeof(uint32_t));
    s->ws_len = 0;
    s->ngram_indexed_len = 0;
    for (int i = 0; i < INK_MAX_SNAPS; i++) ink_cuda_zeroize_snap_slot(s, i);
    ink_reset(s);
}

int ink_prefill_embd_override(InkSession *s,
                              const int32_t *tokens,
                              const uint8_t *has_embd_mask,
                              const float   *embd_overrides,
                              int            n_tokens,
                              int            compute_last_logits) {
    if (!s || n_tokens < 0) return 1;
    if (n_tokens == 0) return 0;
    if (!embd_overrides) return ink_prefill(s, tokens, n_tokens, compute_last_logits);

    const InkHParams *hp = &s->gguf.hp;
    int64_t d = hp->n_embd;
    if (s->pos + n_tokens > s->max_ctx) {
        snprintf(s->error, sizeof s->error, "context full (%d + %d of %d)", s->pos, n_tokens, s->max_ctx);
        return 1;
    }
    s->spec_head = 0;
    s->spec_tail = 0;
    s->spec_active_idx = -1;
    if (ink_flush_spec(s) != 0) return 1;
    if (s->dspark.ready && s->dspark.pending_got > 0) {
        if (ink_dspark_flush_pending(s) != 0) return 1;
    }

    int chunk_cap = s->batch > 0 ? s->batch : 1;
    float *stage_cur = (float *)malloc((size_t)chunk_cap * (size_t)d * sizeof(float));
    if (!stage_cur) {
        snprintf(s->error, sizeof s->error, "oom staging multimodal embeddings");
        return 1;
    }
    size_t src_rb = (size_t)(s->gguf.tok_embd.nbytes / (uint64_t)hp->n_vocab);
    const float *tok_norm_w = (const float *)(s->gguf.map + s->gguf.tok_norm.offset);

    if (s->tok_hist && s->pos + n_tokens <= s->max_ctx) {
        for (int i = 0; i < n_tokens; i++) s->tok_hist[s->pos + i] = tokens ? tokens[i] : 0;
        if (s->pos + n_tokens > s->tok_hist_len) s->tok_hist_len = s->pos + n_tokens;
    }
    if (s->live_tokens && s->pos + n_tokens <= s->max_ctx) {
        for (int i = 0; i < n_tokens; i++) s->live_tokens[s->pos + i] = tokens ? tokens[i] : 0;
        s->live_len = s->pos + n_tokens;
    }

    double began = pc_seconds();
    for (int at = 0; at < n_tokens; at += chunk_cap) {
        int np = (n_tokens - at < chunk_cap) ? (n_tokens - at) : chunk_cap;
        int need_logits = compute_last_logits && (at + np == n_tokens);
        for (int b = 0; b < np; b++) {
            int gi = at + b;
            float *dst_row = stage_cur + (size_t)b * (size_t)d;
            if (!has_embd_mask || has_embd_mask[gi] != 0) {
                memcpy(dst_row, embd_overrides + (size_t)gi * (size_t)d, (size_t)d * sizeof(float));
            } else {
                int32_t tid = tokens ? tokens[gi] : 0;
                if (tid < 0 || tid >= hp->n_vocab) {
                    free(stage_cur);
                    snprintf(s->error, sizeof s->error, "token id %d out of range", tid);
                    return 1;
                }
                const uint8_t *src = s->gguf.map + s->gguf.tok_embd.offset + (size_t)tid * src_rb;
                ink_ggml_dequant_row(s->gguf.tok_embd.type, src, dst_row, d);
                if (s->ablate_has_emb && s->ablate_emb_dir) {
                    float dot = 0.0f;
                    for (int64_t j = 0; j < d; j++) dot += dst_row[j] * s->ablate_emb_dir[j];
                    for (int64_t j = 0; j < d; j++) dst_row[j] -= dot * s->ablate_emb_dir[j];
                }
                double ss = 0.0;
                for (int64_t j = 0; j < d; j++) ss += (double)dst_row[j] * (double)dst_row[j];
                float inv = (float)(1.0 / sqrt(ss / (double)d + (double)hp->rms_eps));
                for (int64_t j = 0; j < d; j++) dst_row[j] = dst_row[j] * inv * tok_norm_w[j];
            }
        }
        if (pc_upload(s->cur, stage_cur, (size_t)np * (size_t)d * sizeof(float), s->stream) != PC_OK) {
            free(stage_cur);
            return host_fail(s, "upload multimodal embeddings");
        }
        s->cur_embd_preloaded = 1;
        int rc = enqueue_body(s, np, need_logits);
        s->cur_embd_preloaded = 0;
        if (rc != 0) {
            free(stage_cur);
            pc_sync_stream(s->stream);
            return 1;
        }
        if (need_logits) {
            uint32_t *dst_am = s->dma ? &s->dma->argmax_host : &s->argmax_host;
            if (pc_download(dst_am, s->argmax_out, 4, s->stream) != PC_OK) {
                free(stage_cur);
                return host_fail(s, "read argmax");
            }
            s->argmax_valid = 1;
            s->top2_valid = 0;
            s->topk_host_valid = 0;
            s->logits_host_valid = 0;
            s->hidden_host_valid = 0;
        } else {
            s->argmax_valid = 0;
            s->top2_valid = 0;
            s->topk_host_valid = 0;
            s->logits_host_valid = 0;
            s->hidden_host_valid = 0;
        }
        s->pos += np;
        ink_mark_written_cuda(s, s->pos);
        s->total_steps += np;
    }
    free(stage_cur);
    double queued = pc_seconds();
    if (pc_sync_stream(s->stream) != PC_OK) return host_fail(s, "device");
    if (compute_last_logits && s->dma) s->argmax_host = s->dma->argmax_host;
    ink_ngram_sync_to(s, s->tok_hist_len);
    if (compute_last_logits && s->dma) {
        s->argmax_host = s->dma->argmax_host;
        if (s->varloop_enabled) memcpy(s->top2_host, s->dma->top2_host, 16);
    }
    ink_ngram_sync_to(s, s->tok_hist_len);
    s->total_gpu_seconds += pc_seconds() - began;
    s->queue_seconds += queued - began;
    return 0;
}

int ink_session_set_varloop(InkSession *s, int enabled, int lossless,
                            float tau_margin, float max_entropy) {
    if (!s) return 1;
    const InkHParams *hp = &s->gguf.hp;
    if (!enabled) {
        s->varloop_enabled = 0;
        s->varloop_lossless = 0;
        return 0;
    }
    int64_t min_l = (hp->loop_count >= 3) ? (hp->loop_count - 1) : hp->loop_count;
    float eff_tau = (tau_margin >= 0.0f) ? tau_margin : 1.5f;
    float eff_ent = (max_entropy > 0.0f) ? max_entropy : 0.65f;
    coax_t_InklingLoopConfig cfg = {
        .prelude_layers  = hp->loop_start,
        .loop_layers     = hp->loop_end - hp->loop_start,
        .postlude_layers = hp->n_phys - hp->loop_end,
        .loop_count      = hp->loop_count,
        .dim             = hp->n_embd,
        .experts         = hp->n_expert,
        .top_k           = hp->n_expert_used,
        .max_seq         = s->max_ctx,
    };
    coax_t_InklingVarloopPolicy pol = {
        .min_loops        = min_l,
        .max_loops        = hp->loop_count,
        .tau_margin       = eff_tau,
        .max_entropy      = eff_ent,
        .lossless_verify  = lossless ? 1 : 0,
        .max_draft_tokens = 3,
    };
    if (inkling_varloop_admit_policy(cfg, pol) != COAX_InklingLoopStatus_ok) return 1;
    s->varloop_enabled     = 1;
    s->varloop_lossless    = lossless ? 1 : 0;
    s->varloop_min_loops   = (int)min_l;
    s->varloop_max_loops   = (int)hp->loop_count;
    s->varloop_tau_margin  = eff_tau;
    s->varloop_max_entropy = eff_ent;
    s->varloop_util_ema    = 1.10f;
    return 0;
}

void ink_session_get_rc10_stats(const InkSession *s, InkRc10Stats *out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!s) return;
    out->varloop_enabled        = s->varloop_enabled;
    out->varloop_lossless       = s->varloop_lossless;
    out->min_loops              = s->varloop_min_loops;
    out->max_loops              = s->varloop_max_loops;
    out->tau_margin             = s->varloop_tau_margin;
    out->max_entropy            = s->varloop_max_entropy;
    out->varloop_fast_steps     = s->varloop_fast_steps;
    out->varloop_full_steps     = s->varloop_full_steps;
    out->varloop_drafted        = s->varloop_drafted;
    out->varloop_accepted       = s->varloop_accepted;
    out->spec_rounds            = s->spec_rounds;
    out->spec_drafted           = s->spec_drafted;
    out->spec_accepted          = s->spec_accepted;
    out->ngram_proposals        = s->ngram_proposals;
    out->ngram_drafted          = s->ngram_drafted;
    out->l2_pinned_bytes        = s->l2_pinned_bytes;
    out->l2_persist_limit_bytes = s->l2_persist_limit_bytes;
    out->graph_captures         = s->graph_captures;
    out->graph_replays          = s->graph_replays;
    out->graph_recapture_stalls = s->graph_recapture_stalls;
    out->sm120_fp4_fp8_active   = (s->mxfp8_attn_enabled || s->nvfp4_moe_enabled) ? 1 : 0;
    out->tree_rounds            = s->tree_rounds;
    out->tree_nodes_verified    = s->tree_nodes_verified;
    out->tree_accepted           = s->tree_accepted;
    out->zdr_ngram_wipes        = s->zdr_ngram_wipes;
    out->workspace_index_bytes  = s->workspace_index_bytes;
    out->rc10c_exec_mode        = s->rc10c_exec_mode;
    out->dflash_rounds          = s->dflash_rounds;
    out->dflash_drafted         = s->dflash_drafted;
    out->dflash_accepted        = s->dflash_accepted;
    out->dflash_active          = (s->dspark.ready && s->dspark.is_dflash) ? 1 : 0;
}

static int run_varloop_fast_one_cuda(InkSession *s, int32_t tok_id, int pos_at, uint32_t out_top2[4]) {
    if (upload_embd_row(s, 0, tok_id) != 0) return 1;
    uint32_t *p_pos = s->dma ? &s->dma->pos_host : &s->pos_host;
    *p_pos = (uint32_t)pos_at;
    if (pc_upload(s->dev_pos, p_pos, 4, s->stream) != PC_OK) return host_fail(s, "upload varloop pos");
    if (!s->no_graph && !s->profile && !s->streaming) {
        if (!s->varloop_fast_graph) {
            if (pc_capture_begin(s->stream) != PC_OK) return host_fail(s, "capture varloop begin");
            s->capturing = 1;
            if (enqueue_body_ex(s, 1, 1, s->varloop_min_loops) != 0) {
                abort_capture(s);
                return 1;
            }
            s->capturing = 0;
            if (pc_capture_end(s->stream, &s->varloop_fast_graph) != PC_OK) return host_fail(s, "capture varloop end");
            s->graph_captures++;
        }
        if (pc_replay(s->varloop_fast_graph, s->stream) != PC_OK) return host_fail(s, "replay varloop");
        s->graph_replays++;
    } else {
        int save_pos = s->pos;
        s->pos = pos_at;
        int rc = enqueue_body_ex(s, 1, 1, s->varloop_min_loops);
        s->pos = save_pos;
        if (rc != 0) return 1;
    }
    uint32_t *dst_t2 = s->dma ? s->dma->top2_host : s->top2_host;
    if (pc_download(dst_t2, s->top2_out, 16, s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) {
        return host_fail(s, "read varloop top2");
    }
    memcpy(out_top2, dst_t2, 16);
    return 0;
}

int ink_step(InkSession *s, int32_t token_id, int compute_logits) {
    if (!s) return 1;
    const InkHParams *hp = &s->gguf.hp;
    if (s->pos >= s->max_ctx) {
        snprintf(s->error, sizeof s->error, "context full (%d/%d)", s->pos, s->max_ctx);
        return 1;
    }
    if (token_id < 0 || token_id >= hp->n_vocab) {
        snprintf(s->error, sizeof s->error, "token id %d out of range [0,%lld)", token_id, (long long)hp->n_vocab);
        return 1;
    }
    /* Stage C3A/C3B: 0.000 ms speculative queue hit (exact for BOTH greedy temp=0 and sampled temp>0!) */
    if (s->spec_head < s->spec_tail && compute_logits && token_id == s->spec_q[s->spec_head]) {
        int idx = s->spec_head++;
        ink_sess_hist_push(s, token_id);
        if (s->tok_hist && s->pos < s->max_ctx) {
            s->tok_hist[s->pos] = token_id;
            if (s->pos + 1 > s->tok_hist_len) s->tok_hist_len = s->pos + 1;
            ink_ngram_sync_to(s, s->tok_hist_len);
        }
        if (s->live_tokens && s->pos < s->max_ctx) {
            s->live_tokens[s->pos] = token_id;
            s->live_len = s->pos + 1;
        }
        s->pos++;
        s->total_steps++;
        s->conv_pending_n++;
        if (s->dspark.ready && s->dspark.pending_got > 0) s->dspark.pending_got++;
        s->spec_active_idx = s->spec_slot_map[idx];
        s->argmax_valid = 1;
        s->top2_valid = 0;
        s->logits_host_valid = 0;
        s->hidden_host_valid = 0;
        return 0;
    }
    s->spec_head = 0;
    s->spec_tail = 0;
    s->spec_active_idx = -1;

    int allow_spec = (!s->is_slot_clone && s->can_verify_nb && compute_logits && !s->profile && getenv("INK_NO_SPEC") == NULL);
    if (allow_spec) {
        int32_t ng_draft[31] = {0};
        int32_t ds_toks[15] = {0};
        float ds_probs[15] = {0};
        int32_t suf_toks[24] = {0};
        int32_t draft[31] = {0};
        int match_n = 0;
        int ng_len = ink_pld_draft_cuda(s, token_id, ng_draft, &match_n);
        int ng_coalesce_len = ng_len;
        int ds_len = 0, suf_len = 0, df_deep_ok = 0;
        int max_v_draft = (s->max_verify_nb > 1 ? s->max_verify_nb - 1 : 7);
        if (s->pos + 1 + max_v_draft > s->max_ctx) max_v_draft = s->max_ctx - s->pos - 1;
        if (max_v_draft > 31) max_v_draft = 31;
        const char *mp_env = getenv("INK_DSPARK_MIN_P");
        float min_cum = mp_env ? strtof(mp_env, NULL) : (s->sm120_tc_ready ? 0.12f : 0.35f);
        const char *ea_env = getenv("INK_DSPARK_MIN_EACC");
        float min_eacc = ea_env ? strtof(ea_env, NULL) : 1.35f;
        int used_dspark = 0;
        int tried_dspark = 0;

        /* RC-10D: #authority scheduler + Hybrid AST N-gram -> DFlash clamping (B = 12..16), or DSpark fallback! */
        int ds_skip_now = (s->dspark.ready && s->dspark.skip_countdown > 0) ? 1 : 0;
        if (ds_skip_now) {
            s->dspark.skip_countdown--;
            if (s->dspark.skip_countdown == 0) {
                if (s->dspark.ema_acc < 1.5f) s->dspark.ema_acc = 1.5f;
                if (s->dspark.util_ema < 1.02f) s->dspark.util_ema = 1.02f;
            }
        } else if (s->dspark.ready && s->dspark.ema_acc < 1.5f) {
            s->dspark.ema_acc = 1.5f;
        }
        coax_t_InklingDFlashSchedDecision sdec = inkling_dflash_select_drafter(
            1, max_v_draft + 1,
            (s->dspark.ready && s->dspark.is_dflash) ? 1 : 0,
            (s->dspark.ready && !s->dspark.is_dflash) ? 1 : 0,
            s->dspark.ema_acc, s->dspark.ema_acc);
        int df_mode = (sdec.status == COAX_InklingLoopStatus_ok) ? (int)sdec.drafter_mode : 0;
        int pure_ng_bypass = s->dspark.is_dflash ? (ng_len >= 5 && match_n >= 4) : (ng_len >= 1 && match_n >= 4);
        if (!pure_ng_bypass && !ds_skip_now && df_mode > 0 &&
            s->dspark.ready && !s->dspark.req_disabled &&
            s->dspark.pos + s->dspark.pending_got == s->pos &&
            s->pos >= 1 && s->pos + 1 < s->max_ctx) {
            int max_c = s->max_ctx - s->pos - 1;
            int draft_ok = 0, ng_clamp = 0;
            tried_dspark = 1;
            if (s->dspark.is_dflash) {
                int b_cap = (s->dspark.ema_acc >= 6.2f) ? 15 : ((s->dspark.ema_acc >= 5.2f) ? 11 : 7);
                if (b_cap > s->dspark.df_block_size - 1) b_cap = s->dspark.df_block_size - 1;
                if (sdec.draft_budget > 0 && sdec.draft_budget < b_cap) b_cap = (int)sdec.draft_budget;
                const char *dfk_env = getenv("INK_DFLASH_K");
                if (dfk_env && atoi(dfk_env) >= 7 && atoi(dfk_env) <= 15) b_cap = atoi(dfk_env);
                if (max_c > b_cap) max_c = b_cap;
                if (max_c >= 7) {
                    ng_clamp = (match_n >= 3 && ng_len >= 1 && ng_len <= 4) ? ng_len : 0;
                    coax_rv_s32 ngrv = { .data = ng_draft, .count = ng_len };
                    coax_t_InklingDFlashHybridPlan hplan = inkling_dflash_plan_ngram_hybrid(
                        max_c + 1, hp->n_vocab, token_id, ng_clamp, ngrv);
                    if (hplan.status == COAX_InklingLoopStatus_ok && !hplan.bypass_dflash &&
                        ink_dflash_draft(s, &hplan, max_c, ds_toks, ds_probs) == 0) {
                        draft_ok = 1;
                        if (hplan.clamped_ngram_count > 0) ng_coalesce_len = 0;
                    }
                }
            } else {
                const char *k_env = getenv("INK_DSPARK_K");
                int def_k = s->sm120_tc_ready ? 7 : 5;
                int k_cap = (k_env && atoi(k_env) >= 1 && atoi(k_env) <= 7) ? atoi(k_env) : def_k;
                if (max_c > k_cap) max_c = k_cap;
                if (ink_dspark_draft(s, token_id, max_c, ds_toks, ds_probs) == 0) draft_ok = 1;
            }
            if (draft_ok) {
                ds_len = max_c;
                if (s->dspark.is_dflash && ds_len > 7) {
                    float cum7 = 1.0f;
                    for (int k7 = 0; k7 < 7; k7++) cum7 *= ds_probs[k7];
                    if (cum7 >= 0.45f) df_deep_ok = 1;
                    else ds_len = 7;
                }
                if (s->dspark.is_dflash && ng_clamp == 0 && min_cum > 0.0f && ds_len > 3 && ds_probs[0] < 0.42f) {
                    ds_len = (ds_probs[0] < 0.24f) ? 0 : 3;
                }
                /* Zero-cost 0.010 us AST N-gram suffix continuation after DSpark chain! */
                int dm_pre = 0;
                float cum_p = 1.0f, e_pre = 0.0f;
                while (dm_pre < ds_len) {
                    cum_p *= ds_probs[dm_pre];
                    if (cum_p < min_cum) break;
                    e_pre += cum_p;
                    dm_pre++;
                }
                if (dm_pre >= 2 && e_pre >= min_eacc && dm_pre < max_v_draft &&
                    s->ngram_keys && s->ngram_refs && s->tok_hist &&
                    s->pos + 1 + dm_pre <= s->max_ctx) {
                    ink_ngram_sync_to(s, s->pos);
                    s->tok_hist[s->pos] = token_id;
                    for (int k = 0; k < dm_pre; k++) s->tok_hist[s->pos + 1 + k] = ds_toks[k];
                    coax_rv_s32 ws_rv  = { .data = s->eff_ws_toks, .count = s->eff_ws_len };
                    coax_rv_u64 k_rv   = { .data = s->ngram_keys, .count = INK_NGRAM_TOTAL };
                    coax_rv_u32 r_rv   = { .data = s->ngram_refs, .count = INK_NGRAM_TOTAL };
                    int max_suf = s->sm120_tc_ready ? 24 : 8;
                    if (s->dspark.is_dflash) {
                        int df_suf_cap = (15 - dm_pre > 0) ? (15 - dm_pre) : 0;
                        if (max_suf > df_suf_cap) max_suf = df_suf_cap;
                    }
                    for (int shop = 0; shop < 3 && dm_pre + suf_len < max_v_draft && suf_len < max_suf &&
                         s->pos + 1 + dm_pre + suf_len <= s->max_ctx; shop++) {
                        int rem_m = max_v_draft - dm_pre - suf_len;
                        if (rem_m > max_suf - suf_len) rem_m = max_suf - suf_len;
                        if (rem_m > 8) rem_m = 8;
                        int32_t cand_s[8] = {0};
                        coax_rv_s32 ctx_rv = { .data = s->tok_hist, .count = s->pos + 1 + dm_pre + suf_len };
                        coax_v_s32 out_sv  = { .data = cand_s, .count = 8 };
                        coax_t_Q4NgramProposal ps = q4_ngram_propose(ctx_rv, ws_rv, k_rv, r_rv, INK_NGRAM_CAP, rem_m, 0, out_sv);
                        int min_mn = (shop == 0) ? 4 : 5;
                        if (ps.status != COAX_Q4NgramStatus_ok || ps.count <= 0 || ps.matched_n < min_mn) break;
                        int added = 0;
                        for (int k = 0; k < (int)ps.count && added < rem_m && suf_len < max_suf; k++) {
                            if (cand_s[k] < 0 || cand_s[k] >= hp->n_vocab || ink_is_eog(s, cand_s[k])) { added = 0; break; }
                            s->tok_hist[s->pos + 1 + dm_pre + suf_len] = cand_s[k];
                            suf_toks[suf_len++] = cand_s[k];
                            added++;
                        }
                        if (added < 4) break;
                    }
                }
            }
        }

        int m = 0;
        float chain_eacc = 0.0f;
        if (max_v_draft >= 1) {
            coax_rv_s32 ng_rv  = { .data = ng_draft, .count = ng_coalesce_len };
            coax_rv_s32 ds_rv  = { .data = ds_toks,  .count = ds_len };
            coax_rv_f32 dsp_rv = { .data = ds_probs, .count = ds_len };
            coax_rv_s32 suf_rv = { .data = suf_toks, .count = suf_len };
            coax_v_s32  out_v  = { .data = draft,    .count = max_v_draft };
            coax_t_InklingDraftCoalesceResult cr = inkling_draft_tree_coalesce(
                ng_rv, ng_coalesce_len, match_n, ds_rv, dsp_rv, ds_len, suf_rv, suf_len,
                max_v_draft, min_cum, min_eacc, out_v);
            if (cr.status == COAX_InklingLoopStatus_ok && cr.count > 0) {
                m = (int)cr.count;
                chain_eacc = cr.expected_acc;
                used_dspark = (cr.source == 2 || cr.source == 3) ? 1 : 0;
            }
        }
        if (tried_dspark && ds_len > 0 && !used_dspark) {
            /* Low-confidence token: skip verify and run fast B=1 instead of losing on m=1! */
            s->dspark.rounds++;
            s->dspark.req_rounds++;
            if (s->dspark.is_dflash) s->dflash_rounds++;
            s->dspark.ema_acc = 0.80f * s->dspark.ema_acc;
            double b1 = s->dspark.b1_ema_s > 1e-4 ? s->dspark.b1_ema_s : 0.0109;
            double denom = s->dspark.last_draft_s + b1;
            float util = (denom > 1e-6) ? (float)(b1 / denom) : 0.8f;
            s->dspark.util_ema = 0.70f * s->dspark.util_ema + 0.30f * util;
            float util_thr = s->dspark.is_dflash ? 0.85f : 0.94f;
            if (s->dspark.req_rounds >= 3 && s->dspark.util_ema < util_thr) {
                s->dspark.skip_countdown = s->dspark.is_dflash ? 2 : (6 * s->dspark.skip_mult);
                if (!s->dspark.is_dflash && s->dspark.skip_mult < 4) s->dspark.skip_mult *= 2;
            }
        }

        /* RC-10E (psionic#1261): Confidence-guided branching tree verification when DSpark Top-3 emits alternative branches! */
        if (used_dspark && suf_len == 0 && s->dspark.has_tree_cands && s->tree_desc_buf && s->tree_path_buf &&
            m >= 1 && max_v_draft >= 2 && getenv("INK_NO_TREE_SPEC") == NULL) {
            int32_t c_par[32], c_tok[32], spine_idx[16];
            float c_prb[32];
            int nc = 0;
            spine_idx[0] = -1;
            for (int step = 0; step < ds_len && step < 16 && nc + 3 <= 32; step++) {
                int par_cand = (step == 0) ? -1 : spine_idx[step - 1];
                if (step > 0 && par_cand < 0) break;
                spine_idx[step] = -1;
                for (int r = 0; r < 3; r++) {
                    int32_t tk = s->dspark.last_tree_toks[step * 3 + r];
                    float pr = s->dspark.last_tree_probs[step * 3 + r];
                    if (tk < 0 || tk >= hp->n_vocab || pr < 0.04f) continue;
                    if (r == 0) spine_idx[step] = nc;
                    c_par[nc] = par_cand; c_tok[nc] = tk; c_prb[nc] = pr; nc++;
                }
            }
            int alt0_cand = -1;
            for (int ci = 0; ci < nc; ci++) {
                if (c_par[ci] == -1 && ci != spine_idx[0]) { alt0_cand = ci; break; }
            }
            if (alt0_cand >= 0 && ds_len >= 2) {
                int alt_sl = s->dspark.is_dflash ? 15 : 7;
                for (int r = 0; r < 3 && nc < 32; r++) {
                    int32_t tk = s->dspark.last_tree_toks[alt_sl * 3 + r];
                    float pr = s->dspark.last_tree_probs[alt_sl * 3 + r];
                    if (tk < 0 || tk >= hp->n_vocab || pr < 0.08f) continue;
                    c_par[nc] = alt0_cand; c_tok[nc] = tk; c_prb[nc] = pr; nc++;
                }
            }
            int32_t t_toks[32] = {0};
            int8_t t_par[32] = {0}, t_anc[96] = {0};
            uint8_t t_dep[32] = {0};
            uint32_t t_msk[32] = {0};
            int max_tnodes = 1 + max_v_draft;
            if (s->dspark.is_dflash) {
                int tcap = df_deep_ok ? 16 : 8;
                if (max_tnodes > tcap) max_tnodes = tcap;
            }
            int max_tdepth = s->max_ctx - s->pos - 1;
            int dep_cap = s->dspark.is_dflash ? 15 : 7;
            if (max_tdepth > dep_cap) max_tdepth = dep_cap;
            coax_t_InklingTreeBuildResult tb = inkling_tree_build_confidence(
                token_id, (coax_rv_s32){c_par, nc}, (coax_rv_s32){c_tok, nc}, (coax_rv_f32){c_prb, nc},
                nc, max_tnodes, max_tdepth, min_cum,
                (coax_v_s32){t_toks, 32}, (coax_v_s8){t_par, 32}, (coax_v_u8){t_dep, 32},
                (coax_v_u32){t_msk, 32}, (coax_v_s8){t_anc, 96});
            int has_branch = 0;
            if (tb.status == COAX_InklingLoopStatus_ok && tb.nb >= 3) {
                for (int ti = 1; ti < (int)tb.nb; ti++) if (t_par[ti] != ti - 1) { has_branch = 1; break; }
            }
            float tree_min_eacc = min_eacc;
            if (s->sm120_tc_ready && s->dspark.is_dflash && chain_eacc + 0.65f > tree_min_eacc) {
                tree_min_eacc = chain_eacc + 0.65f;
            }
            if (has_branch && tb.expected_acc >= tree_min_eacc) {
                if (s->dspark.ready && s->dspark.pending_got > 0) {
                    if (ink_dspark_flush_pending(s) != 0) return 1;
                }
                int tnb = (int)tb.nb;
                int pos0 = s->pos;
                ink_tree_desc_pack_coax(&s->cur_tree, tnb, t_par, t_dep, t_msk, t_anc);
                s->tree_active = 1;
                int vrc = ink_verify_batch_cuda(s, t_toks, tnb);
                s->tree_active = 0;
                if (vrc != 0) return 1;
                int32_t am_i32[32], win_path[32] = {0}, com_toks[32] = {0};
                for (int ti = 0; ti < tnb; ti++) am_i32[ti] = (int32_t)s->spec_argmax_host[ti];
                coax_t_InklingTreeVerifyResult tvr = inkling_tree_verify_lossless(
                    tnb, (coax_rv_s32){t_toks, tnb}, (coax_rv_s8){t_par, tnb}, (coax_rv_s32){am_i32, tnb},
                    (coax_v_s32){win_path, 32}, (coax_v_s32){com_toks, 32});
                if (tvr.status != COAX_InklingLoopStatus_ok) return 1;
                int acc_len = (int)tvr.committed_count, n_acc = (int)tvr.accepted_draft;
                s->tree_rounds++; s->tree_nodes_verified += (uint64_t)tnb; s->tree_accepted += (uint64_t)n_acc;
                s->dspark.rounds++; s->dspark.req_rounds++;
                s->dspark.drafted += (uint64_t)(tnb - 1); s->dspark.accepted += (uint64_t)n_acc;
                if (s->dspark.is_dflash) {
                    s->dflash_rounds++;
                    s->dflash_drafted += (uint64_t)(tnb - 1);
                    s->dflash_accepted += (uint64_t)n_acc;
                }
                s->dspark.ema_acc = 0.75f * s->dspark.ema_acc + 0.25f * (float)n_acc;
                double b1 = s->dspark.b1_ema_s > 1e-4 ? s->dspark.b1_ema_s : 0.0095;
                double round_s = s->dspark.last_draft_s + s->dspark.last_verify_s;
                float util = (round_s > 1e-6) ? (float)((double)(1 + n_acc) * b1 / round_s) : 1.0f;
                s->dspark.util_ema = 0.70f * s->dspark.util_ema + 0.30f * util;
                if (util >= 1.05f) s->dspark.skip_mult = 1;
                else if (s->dspark.req_rounds >= 3 && s->dspark.util_ema < (s->dspark.is_dflash ? 0.85f : 0.94f)) {
                    s->dspark.skip_countdown = s->dspark.is_dflash ? 2 : (6 * s->dspark.skip_mult);
                    if (!s->dspark.is_dflash && s->dspark.skip_mult < 4) s->dspark.skip_mult *= 2;
                }
                s->spec_rounds++; s->spec_drafted += (uint64_t)(tnb - 1); s->spec_accepted += (uint64_t)n_acc;
                ink_sess_hist_push(s, token_id);
                if (s->tok_hist && pos0 < s->max_ctx) {
                    s->tok_hist[pos0] = token_id;
                    if (pos0 + 1 > s->tok_hist_len) s->tok_hist_len = pos0 + 1;
                    ink_ngram_sync_to(s, s->tok_hist_len);
                }
                if (s->live_tokens && pos0 < s->max_ctx) { s->live_tokens[pos0] = token_id; s->live_len = pos0 + 1; }
                for (int k = 0; k < acc_len; k++) {
                    int sl = win_path[k];
                    s->spec_q[k] = t_toks[sl]; s->spec_slot_map[k] = sl;
                    s->conv_pending_path[k] = sl; s->dspark_pending_path[k] = sl;
                }
                s->spec_head = 1; s->spec_tail = acc_len; s->spec_active_idx = 0;
                s->conv_pending_pos0 = pos0; s->conv_pending_nb = tnb; s->conv_pending_n = 1; s->conv_pending_tree = 1;
                if (s->dspark.ready && s->dspark.pos == pos0) {
                    s->dspark.pending_pos0 = pos0; s->dspark.pending_nb = tnb;
                    s->dspark.pending_got = 1; s->dspark_pending_tree = 1;
                }
                s->pos = pos0 + 1; s->total_steps++;
                s->argmax_valid = 1; s->top2_valid = 0; s->logits_host_valid = 0; s->hidden_host_valid = 0;
                return 0;
            }
        }

        if (m >= 1 && (used_dspark || m >= 2)) {
            if (s->dspark.ready && s->dspark.pending_got > 0) {
                if (ink_dspark_flush_pending(s) != 0) return 1;
            }
            int32_t batch_toks[32];
            batch_toks[0] = token_id;
            for (int k = 0; k < m; k++) batch_toks[k + 1] = draft[k];
            int nb = m + 1;
            int pos0 = s->pos;
            if (ink_verify_batch_cuda(s, batch_toks, nb) != 0) return 1;
            int n_acc = 0;
            for (int k = 0; k < m; k++) {
                if ((int32_t)s->spec_argmax_host[k] == draft[k]) n_acc++;
                else break;
            }
            if (used_dspark) {
                s->dspark.rounds++;
                s->dspark.req_rounds++;
                s->dspark.drafted += (uint64_t)m;
                s->dspark.accepted += (uint64_t)n_acc;
                if (s->dspark.is_dflash) {
                    s->dflash_rounds++;
                    s->dflash_drafted += (uint64_t)m;
                    s->dflash_accepted += (uint64_t)n_acc;
                }
                s->dspark.ema_acc = 0.75f * s->dspark.ema_acc + 0.25f * (float)n_acc;
                double b1 = s->dspark.b1_ema_s > 1e-4 ? s->dspark.b1_ema_s : 0.0109;
                double round_s = s->dspark.last_draft_s + s->dspark.last_verify_s;
                float util = (round_s > 1e-6) ? (float)((double)(1 + n_acc) * b1 / round_s) : 1.0f;
                s->dspark.util_ema = 0.70f * s->dspark.util_ema + 0.30f * util;
                if (util >= 1.05f) {
                    s->dspark.skip_mult = 1;
                } else if (s->dspark.req_rounds >= 3 && s->dspark.util_ema < (s->dspark.is_dflash ? 0.85f : 0.94f)) {
                    s->dspark.skip_countdown = s->dspark.is_dflash ? 2 : (6 * s->dspark.skip_mult);
                    if (!s->dspark.is_dflash && s->dspark.skip_mult < 4) s->dspark.skip_mult *= 2;
                }
                if (getenv("INK_DSPARK_TRACE") != NULL) {
                    fprintf(stderr, "[CUDA-DSPARK pos=%d m=%d acc=%d avg=%.2f ema=%.2f util=%.2f(ema=%.2f) sk=%d dr=%.2fms vf=%.2fms b1=%.2fms]\n",
                            pos0, m, n_acc, (double)s->dspark.accepted / (double)s->dspark.rounds,
                            (double)s->dspark.ema_acc, util, s->dspark.util_ema, s->dspark.skip_countdown,
                            s->dspark.last_draft_s * 1000.0, s->dspark.last_verify_s * 1000.0, b1 * 1000.0);
                }
            } else {
                float rate = (float)n_acc / (float)m;
                if (match_n == 2) s->pld_ema2 = 0.80f * s->pld_ema2 + 0.20f * rate;
                else if (match_n == 3) s->pld_ema3 = 0.80f * s->pld_ema3 + 0.20f * rate;
            }
            s->spec_rounds++;
            s->spec_drafted += (uint64_t)m;
            s->spec_accepted += (uint64_t)n_acc;
            if (s->telemetry_enabled && s->telemetry_probe_valid) {
                ink_finalize_telemetry_sample_cuda(s, pos0, token_id, s->telem_verify_gpu_s,
                                                   used_dspark, m, draft, n_acc,
                                                   used_dspark ? (s->dspark.last_draft_s * 1000.0) : 0.0,
                                                   s->dspark.last_verify_s * 1000.0);
                s->telemetry_probe_valid = 0;
            }

            ink_sess_hist_push(s, token_id);
            if (s->tok_hist && pos0 < s->max_ctx) {
                s->tok_hist[pos0] = token_id;
                if (pos0 + 1 > s->tok_hist_len) s->tok_hist_len = pos0 + 1;
                ink_ngram_sync_to(s, s->tok_hist_len);
            }
            if (s->live_tokens && pos0 < s->max_ctx) {
                s->live_tokens[pos0] = token_id;
                s->live_len = pos0 + 1;
            }
            for (int t = 0; t < nb; t++) { s->spec_q[t] = batch_toks[t]; s->spec_slot_map[t] = t; }
            s->spec_head = 1;
            s->spec_tail = nb; /* Queue ALL verified drafts so temp>0 hits match seamlessly too! */
            s->spec_active_idx = 0;
            s->conv_pending_pos0 = pos0;
            s->conv_pending_nb = nb;
            s->conv_pending_n = 1;
            s->conv_pending_tree = 0;
            s->dspark_pending_tree = 0;
            if (s->dspark.ready && s->dspark.pos == pos0) {
                s->dspark.pending_pos0 = pos0;
                s->dspark.pending_nb = nb;
                s->dspark.pending_got = 1;
            }
            s->pos = pos0 + 1;
            s->total_steps++;
            s->argmax_valid = 1;
            s->top2_valid = 0;
            s->logits_host_valid = 0;
            s->hidden_host_valid = 0;
            return 0;
        }

        /* RC-10: Margin/entropy-gated lossless varloop (K=min_loops draft + 0.010 us AST N-gram chain + K=loop_count target verify). */
        int vl_want = !tried_dspark && (!s->dspark.ready || (s->varloop_fast_steps + s->varloop_full_steps) < 4 || s->varloop_util_ema >= 1.02f);
        if (s->varloop_enabled && s->varloop_lossless && vl_want && s->varloop_min_loops < (int)hp->loop_count &&
            !s->streaming && s->varloop_conv_bak && s->pos + 2 <= s->max_ctx) {
            if (ink_flush_spec(s) != 0) return 1;
            if (s->dspark.ready && s->dspark.pending_got > 0) {
                if (ink_dspark_flush_pending(s) != 0) return 1;
            }
            double vl_began = pc_seconds();
            int pos0 = s->pos;
            if (pc_copy_d2d(s->varloop_conv_bak, s->conv_all, s->conv_all_elems * 4, s->stream) != PC_OK)
                return host_fail(s, "backup varloop conv");
            int32_t vl_draft[7] = {0};
            int vl_m = 0;
            uint32_t t2[4] = {0};
            if (run_varloop_fast_one_cuda(s, token_id, pos0, t2) != 0) return 1;
            float top1_v = 0.0f, top2_v = 0.0f;
            memcpy(&top1_v, &t2[2], 4);
            memcpy(&top2_v, &t2[3], 4);
            coax_t_InklingVarloopDecision dec = inkling_varloop_decide_top2(
                (int64_t)s->varloop_min_loops, hp->loop_count,
                s->varloop_tau_margin, s->varloop_max_entropy, 1,
                top1_v, (int64_t)t2[0], top2_v, (int64_t)t2[1]);
            if (dec.status == COAX_InklingLoopStatus_ok &&
                dec.selected_loops == (int64_t)s->varloop_min_loops &&
                (int32_t)t2[0] >= 0 && (int64_t)t2[0] < hp->n_vocab) {
                s->varloop_fast_steps++;
                vl_draft[vl_m++] = (int32_t)t2[0];
                if (!ink_is_eog(s, (int32_t)t2[0]) && s->ngram_keys && s->ngram_refs && pos0 + 2 < s->max_ctx) {
                    ink_ngram_sync_to(s, pos0);
                    s->tok_hist[pos0] = token_id;
                    s->tok_hist[pos0 + 1] = vl_draft[0];
                    int max_ng = s->max_ctx - (pos0 + 1) - 1;
                    if (max_ng > 6) max_ng = 6;
                    if (max_ng >= 1) {
                        coax_rv_s32 ctx_rv = { .data = s->tok_hist, .count = pos0 + 2 };
                        coax_rv_s32 ws_rv  = { .data = s->eff_ws_toks, .count = s->eff_ws_len };
                        coax_rv_u64 k_rv   = { .data = s->ngram_keys, .count = INK_NGRAM_TOTAL };
                        coax_rv_u32 r_rv   = { .data = s->ngram_refs, .count = INK_NGRAM_TOTAL };
                        int32_t cand[8] = {0};
                        coax_v_s32 out_v   = { .data = cand, .count = 8 };
                        coax_t_Q4NgramProposal prop = q4_ngram_propose(ctx_rv, ws_rv, k_rv, r_rv, INK_NGRAM_CAP, max_ng, 0, out_v);
                        if (prop.status == COAX_Q4NgramStatus_ok && prop.count > 0 &&
                            (prop.matched_n >= 4 || (prop.matched_n >= 3 && prop.unique))) {
                            for (int k = 0; k < (int)prop.count && vl_m < 7; k++) {
                                if (cand[k] < 0 || cand[k] >= hp->n_vocab) break;
                                vl_draft[vl_m++] = cand[k];
                            }
                            s->ngram_proposals++;
                            s->ngram_drafted += (uint64_t)(vl_m - 1);
                        }
                    }
                }
            } else {
                s->varloop_full_steps++;
            }
            if (pc_copy_d2d(s->conv_all, s->varloop_conv_bak, s->conv_all_elems * 4, s->stream) != PC_OK)
                return host_fail(s, "restore varloop conv");
            double vl_draft_s = pc_seconds() - vl_began;
            s->total_gpu_seconds += vl_draft_s;
            if (vl_m == 0) {
                double b1_s = s->dspark.b1_ema_s > 1e-4 ? s->dspark.b1_ema_s : 0.0050;
                float v_util = (float)(b1_s / (vl_draft_s + b1_s + 1e-6));
                s->varloop_util_ema = 0.70f * s->varloop_util_ema + 0.30f * v_util;
            }
            if (vl_m >= 1) {
                int32_t batch_toks[8];
                batch_toks[0] = token_id;
                for (int k = 0; k < vl_m; k++) batch_toks[k + 1] = vl_draft[k];
                int nb = vl_m + 1;
                s->pos = pos0;
                if (ink_verify_batch_cuda(s, batch_toks, nb) != 0) return 1;
                int32_t target_am[8];
                for (int t = 0; t < nb; t++) target_am[t] = (int32_t)s->spec_argmax_host[t];
                int32_t committed[8] = {0};
                coax_rv_s32 d_rv = { .data = vl_draft, .count = vl_m };
                coax_rv_s32 t_rv = { .data = target_am, .count = nb };
                coax_v_s32  c_v  = { .data = committed, .count = 8 };
                coax_t_InklingVarloopVerifyResult vr = inkling_varloop_verify_greedy(
                    pos0, s->max_ctx, d_rv, vl_m, t_rv, c_v);
                int n_acc = (vr.status == COAX_InklingLoopStatus_ok) ? (int)vr.accepted_count : 0;
                double b1_s = s->dspark.b1_ema_s > 1e-4 ? s->dspark.b1_ema_s : 0.0045;
                double tot_s = vl_draft_s + s->dspark.last_verify_s;
                if (tot_s > 1e-6) {
                    float v_util = (float)((double)(1 + n_acc) * b1_s / tot_s);
                    s->varloop_util_ema = 0.70f * s->varloop_util_ema + 0.30f * v_util;
                }
                s->varloop_drafted  += (uint64_t)vl_m;
                s->varloop_accepted += (uint64_t)n_acc;
                s->spec_rounds++;
                s->spec_drafted     += (uint64_t)vl_m;
                s->spec_accepted    += (uint64_t)n_acc;
                ink_sess_hist_push(s, token_id);
                if (s->tok_hist && pos0 < s->max_ctx) {
                    s->tok_hist[pos0] = token_id;
                    if (pos0 + 1 > s->tok_hist_len) s->tok_hist_len = pos0 + 1;
                    ink_ngram_sync_to(s, s->tok_hist_len);
                }
                if (s->live_tokens && pos0 < s->max_ctx) {
                    s->live_tokens[pos0] = token_id;
                    s->live_len = pos0 + 1;
                }
                for (int t = 0; t <= n_acc; t++) { s->spec_q[t] = batch_toks[t]; s->spec_slot_map[t] = t; }
                s->spec_head = 1;
                s->spec_tail = 1 + n_acc;
                s->spec_active_idx = 0;
                s->conv_pending_pos0 = pos0;
                s->conv_pending_nb = nb;
                s->conv_pending_n = 1;
                s->conv_pending_tree = 0;
                s->dspark_pending_tree = 0;
                if (s->dspark.ready && s->dspark.pos == pos0) {
                    s->dspark.pending_pos0 = pos0;
                    s->dspark.pending_nb = nb;
                    s->dspark.pending_got = 1;
                }
                s->pos = pos0 + 1;
                s->total_steps++;
                s->argmax_valid = 1;
                s->top2_valid = 0;
                s->logits_host_valid = 0;
                s->hidden_host_valid = 0;
                return 0;
            } else {
                double b1_s = s->dspark.b1_ema_s > 1e-4 ? s->dspark.b1_ema_s : 0.0045;
                float v_util = (float)(b1_s / (vl_draft_s + b1_s));
                s->varloop_util_ema = 0.70f * s->varloop_util_ema + 0.30f * v_util;
            }
        }
    }

    if (ink_flush_spec(s) != 0) return 1;
    int spec_allowed_env = (getenv("INK_NO_SPEC") == NULL);
    if (spec_allowed_env && s->dspark.ready && s->dspark.pending_got > 0) {
        if (ink_dspark_flush_pending(s) != 0) return 1;
    }
    if (s->dspark.ready && s->dspark.skip_countdown > 0) s->dspark.skip_countdown--;

    /* Non-lossless --varloop (when --varloop-lossless is not set): try K=min_loops first, fallback to K=loop_count. */
    if (compute_logits && s->varloop_enabled && !s->varloop_lossless &&
        s->varloop_min_loops < (int)hp->loop_count && !s->streaming && s->varloop_conv_bak && !s->telemetry_enabled) {
        double vl_began = pc_seconds();
        int step_pos0 = s->pos;
        if (pc_copy_d2d(s->varloop_conv_bak, s->conv_all, s->conv_all_elems * 4, s->stream) != PC_OK)
            return host_fail(s, "backup varloop conv");
        uint32_t t2[4] = {0};
        if (run_varloop_fast_one_cuda(s, token_id, step_pos0, t2) != 0) return 1;
        float top1_v = 0.0f, top2_v = 0.0f;
        memcpy(&top1_v, &t2[2], 4);
        memcpy(&top2_v, &t2[3], 4);
        coax_t_InklingVarloopDecision dec = inkling_varloop_decide_top2(
            (int64_t)s->varloop_min_loops, hp->loop_count,
            s->varloop_tau_margin, s->varloop_max_entropy, 0,
            top1_v, (int64_t)t2[0], top2_v, (int64_t)t2[1]);
        if (dec.status == COAX_InklingLoopStatus_ok && dec.selected_loops == (int64_t)s->varloop_min_loops) {
            /* Mirror Pass-(min_loops-1) KV into skipped passes so any subsequent K=loop_count step sees valid KV. */
            int start = (int)hp->loop_start, end = (int)hp->loop_end, loop_len = end - start;
            size_t n_kv = (size_t)(hp->n_head_kv * hp->head_dim);
            size_t kv_b = s->kv_fp8 ? n_kv : (n_kv * 2);
            for (int pass = s->varloop_min_loops; pass < (int)hp->loop_count; pass++) {
                for (int ip = start; ip < end; ip++) {
                    int il_src = (s->varloop_min_loops == 1) ? ip : ((int)hp->n_phys + (s->varloop_min_loops - 2) * loop_len + (ip - start));
                    int il_dst = (int)hp->n_phys + (pass - 1) * loop_len + (ip - start);
                    size_t r_src = (size_t)(step_pos0 % s->kv_cap[il_src]) * kv_b;
                    size_t r_dst = (size_t)(step_pos0 % s->kv_cap[il_dst]) * kv_b;
                    (void)pc_copy_d2d(s->kv_k[il_dst] + r_dst, s->kv_k[il_src] + r_src, kv_b, s->stream);
                    (void)pc_copy_d2d(s->kv_v[il_dst] + r_dst, s->kv_v[il_src] + r_src, kv_b, s->stream);
                }
            }
            s->varloop_fast_steps++;
            s->argmax_host = t2[0];
            memcpy(s->top2_host, t2, 16);
            s->argmax_valid = 1;
            s->top2_valid = 1;
            s->topk_host_valid = 0;
            s->logits_host_valid = 0;
            s->hidden_host_valid = 0;
            ink_sess_hist_push(s, token_id);
            if (s->tok_hist && step_pos0 < s->max_ctx) {
                s->tok_hist[step_pos0] = token_id;
                if (step_pos0 + 1 > s->tok_hist_len) s->tok_hist_len = step_pos0 + 1;
                ink_ngram_sync_to(s, s->tok_hist_len);
            }
            if (s->live_tokens && step_pos0 < s->max_ctx) {
                s->live_tokens[step_pos0] = token_id;
                s->live_len = step_pos0 + 1;
            }
            s->pos = step_pos0 + 1;
            ink_mark_written_cuda(s, s->pos);
            s->total_steps++;
            s->total_gpu_seconds += pc_seconds() - vl_began;
            return 0;
        }
        s->varloop_full_steps++;
        if (pc_copy_d2d(s->conv_all, s->varloop_conv_bak, s->conv_all_elems * 4, s->stream) != PC_OK)
            return host_fail(s, "restore varloop conv");
    }

    ink_sess_hist_push(s, token_id);
    int step_pos0 = s->pos;
    if (s->tok_hist && step_pos0 < s->max_ctx) {
        s->tok_hist[step_pos0] = token_id;
        if (step_pos0 + 1 > s->tok_hist_len) s->tok_hist_len = step_pos0 + 1;
        ink_ngram_sync_to(s, s->tok_hist_len);
    }
    if (s->live_tokens && step_pos0 < s->max_ctx) {
        s->live_tokens[step_pos0] = token_id;
        s->live_len = step_pos0 + 1;
    }
    double began = pc_seconds();
    if (enqueue_batch(s, &token_id, 1, compute_logits) != 0) {
        pc_sync_stream(s->stream);
        return 1;
    }
    double queued = pc_seconds();
    if (pc_sync_stream(s->stream) != PC_OK) return host_fail(s, "device");
    if (compute_logits && s->dma) {
        s->argmax_host = s->dma->argmax_host;
        if (s->varloop_enabled) memcpy(s->top2_host, s->dma->top2_host, 16);
    }
    double dt = pc_seconds() - began;
    s->total_gpu_seconds += dt;
    s->queue_seconds += queued - began;
    if (s->telemetry_enabled && s->telemetry_probe_valid) {
        ink_finalize_telemetry_sample_cuda(s, step_pos0, token_id, dt, 0, 0, NULL, 0, 0.0, 0.0);
        s->telemetry_probe_valid = 0;
    }
    if (compute_logits && dt > 0.002 && dt < 0.25) {
        s->dspark.b1_ema_s = (s->dspark.b1_ema_s > 1e-4) ? (0.8 * s->dspark.b1_ema_s + 0.2 * dt) : dt;
    }
    if (spec_allowed_env && s->dspark.ready && s->dspark.pos == step_pos0) {
        s->dspark.pending_pos0 = step_pos0;
        s->dspark.pending_nb = 1;
        s->dspark.pending_got = 1;
    }
    return 0;
}

int ink_verify_draft(InkSession *s, const int32_t *tokens, int n_tokens,
                     const InkSampleParams *p, uint64_t *rng_state,
                     int32_t *out_next_token) {
    if (!s || !tokens || n_tokens < 1 || !out_next_token) return -1;
    int max_nb = s->max_verify_nb > 0 ? s->max_verify_nb : 8;
    if (n_tokens == 1 || !s->can_verify_nb || n_tokens > max_nb) {
        if (ink_step(s, tokens[0], 1) != 0) return -1;
        *out_next_token = ink_sample(s, p, rng_state);
        return 0;
    }
    const InkHParams *hp = &s->gguf.hp;
    int64_t nv = hp->n_vocab_unpadded > 0 ? hp->n_vocab_unpadded : hp->n_vocab;
    s->spec_head = 0;
    s->spec_tail = 0;
    s->spec_active_idx = -1;
    if (s->dspark.ready && s->dspark.pending_got > 0) {
        if (ink_dspark_flush_pending(s) != 0) return -1;
    }
    int pos0 = s->pos;
    if (ink_verify_batch_cuda(s, tokens, n_tokens) != 0) return -1;
    float temp = p ? p->temperature : 0.0f;
    int accepted = 0;
    int32_t next_tok = -1;
    if (temp <= 1e-6f) {
        for (int j = 0; j < n_tokens - 1; j++) {
            int32_t best = (int32_t)s->spec_argmax_host[j];
            if (best == tokens[j + 1]) accepted++;
            else { next_tok = best; break; }
        }
        if (accepted == n_tokens - 1) next_tok = (int32_t)s->spec_argmax_host[n_tokens - 1];
    } else {
        float *vlog = (float *)malloc((size_t)n_tokens * (size_t)nv * sizeof(float));
        if (!vlog) return -1;
        if (pc_download(vlog, s->spec_logits, (size_t)n_tokens * (size_t)nv * 4, s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) {
            free(vlog);
            return -1;
        }
        for (int j = 0; j < n_tokens - 1; j++) {
            int ok = 0;
            int32_t sampled = sample_logits_ex_cuda(vlog + (size_t)j * (size_t)nv, (int)nv, p, rng_state, tokens[j + 1], &ok);
            if (ok) accepted++;
            else { next_tok = sampled; break; }
        }
        if (accepted == n_tokens - 1) {
            next_tok = sample_logits_ex_cuda(vlog + (size_t)(n_tokens - 1) * (size_t)nv, (int)nv, p, rng_state, -1, NULL);
        }
        free(vlog);
    }
    int a = accepted + 1;
    for (int k = 0; k < a; k++) ink_sess_hist_push(s, tokens[k]);
    if (s->tok_hist && pos0 + a <= s->max_ctx) {
        memcpy(s->tok_hist + pos0, tokens, (size_t)a * sizeof(int32_t));
        if (pos0 + a > s->tok_hist_len) s->tok_hist_len = pos0 + a;
        ink_ngram_sync_to(s, s->tok_hist_len);
    }
    if (s->live_tokens && pos0 + a <= s->max_ctx) {
        memcpy(s->live_tokens + pos0, tokens, (size_t)a * sizeof(int32_t));
        s->live_len = pos0 + a;
    }
    s->conv_pending_pos0 = pos0;
    s->conv_pending_nb = n_tokens;
    s->conv_pending_n = a;
    s->conv_pending_tree = 0;
    s->dspark_pending_tree = 0;
    if (s->dspark.ready && s->dspark.pos == pos0) {
        s->dspark.pending_pos0 = pos0;
        s->dspark.pending_nb = n_tokens;
        s->dspark.pending_got = a;
    }
    s->spec_active_idx = accepted;
    s->argmax_valid = 1;
    s->logits_host_valid = 0;
    s->hidden_host_valid = 0;
    s->pos = pos0 + a;
    s->total_steps += a;
    if (s->telemetry_enabled && s->telemetry_probe_valid) {
        ink_finalize_telemetry_sample_cuda(s, pos0, tokens[0], s->telem_verify_gpu_s,
                                           1, n_tokens - 1, tokens + 1, accepted, 0.0,
                                           s->dspark.last_verify_s * 1000.0);
        s->telemetry_probe_valid = 0;
    }
    *out_next_token = next_tok;
    return accepted;
}

int ink_verify_tree(InkSession *s, const int32_t *tree_tokens, int nb,
                    const InkTreeDesc *tree,
                    const InkSampleParams *p, uint64_t *rng_state,
                    int32_t *out_accepted_nodes, int32_t *out_committed_tokens,
                    int32_t *out_next_token) {
    if (!s || !tree_tokens || !tree || !out_next_token || nb < 1 || nb > 32) return -1;
    const InkHParams *hp = &s->gguf.hp;
    if (tree->parent[0] != -1 || tree->depth[0] != 0) return -1;
    int max_dep = 0;
    for (int i = 0; i < nb; i++) {
        if (tree_tokens[i] < 0 || tree_tokens[i] >= hp->n_vocab) return -1;
        if (i > 0) {
            int par = (int)tree->parent[i];
            if (par < 0 || par >= i || (int)tree->depth[i] != (int)tree->depth[par] + 1) return -1;
        }
        if ((int)tree->depth[i] > max_dep) max_dep = (int)tree->depth[i];
    }
    if (s->pos + max_dep >= s->max_ctx) {
        snprintf(s->error, sizeof s->error, "context full (%d+%d/%d)", s->pos, max_dep + 1, s->max_ctx);
        return -1;
    }
    if (nb == 1) {
        if (ink_step(s, tree_tokens[0], 1) != 0) return -1;
        *out_next_token = ink_sample(s, p, rng_state);
        if (out_accepted_nodes) out_accepted_nodes[0] = 0;
        if (out_committed_tokens) out_committed_tokens[0] = tree_tokens[0];
        s->tree_rounds++;
        s->tree_nodes_verified += 1;
        return 0;
    }
    s->spec_head = 0; s->spec_tail = 0; s->spec_active_idx = -1;
    if (ink_flush_spec(s) != 0) return -1;
    if (s->dspark.ready && s->dspark.pending_got > 0 && ink_dspark_flush_pending(s) != 0) return -1;

    int max_nb = s->max_verify_nb > 0 ? s->max_verify_nb : 8;
    int64_t d = hp->n_embd;
    int64_t nv = hp->n_vocab_unpadded > 0 ? hp->n_vocab_unpadded : hp->n_vocab;
    float temp = p ? p->temperature : 0.0f;
    int has_pen = ink_has_penalties_cuda(p);

    if (s->can_verify_nb && s->tree_desc_buf && s->tree_path_buf && nb <= max_nb && s->pos + nb <= s->max_ctx) {
        int pos0 = s->pos;
        s->cur_tree = *tree;
        s->tree_active = 1;
        int vrc = ink_verify_batch_cuda(s, tree_tokens, nb);
        s->tree_active = 0;
        if (vrc != 0) return -1;

        int32_t win_path[32] = {0};
        int acc_len = 1;
        int32_t next_tok = -1;
        if (temp <= 1e-6f && !has_pen) {
            int32_t am_i32[32], com_toks[32] = {0};
            for (int i = 0; i < nb; i++) am_i32[i] = (int32_t)s->spec_argmax_host[i];
            coax_t_InklingTreeVerifyResult tvr = inkling_tree_verify_lossless(
                nb, (coax_rv_s32){tree_tokens, nb}, (coax_rv_s8){tree->parent, nb}, (coax_rv_s32){am_i32, nb},
                (coax_v_s32){win_path, 32}, (coax_v_s32){com_toks, 32});
            if (tvr.status != COAX_InklingLoopStatus_ok) return -1;
            acc_len = (int)tvr.committed_count;
            next_tok = tvr.next_token;
        } else {
            float *vlog = (float *)malloc((size_t)nb * (size_t)nv * sizeof(float));
            if (!vlog) return -1;
            if (pc_download(vlog, s->spec_logits, (size_t)nb * (size_t)nv * 4, s->stream) != PC_OK ||
                pc_sync_stream(s->stream) != PC_OK) { free(vlog); return -1; }
            int cur = 0;
            win_path[0] = 0;
            for (;;) {
                int fc = -1;
                for (int j = cur + 1; j < nb; j++) if ((int)tree->parent[j] == cur) { fc = j; break; }
                if (fc < 0) {
                    next_tok = sample_logits_ex_cuda(vlog + (size_t)cur * (size_t)nv, (int)nv, p, rng_state, -1, NULL);
                    break;
                }
                int ok = 0;
                int32_t sm = sample_logits_ex_cuda(vlog + (size_t)cur * (size_t)nv, (int)nv, p, rng_state, tree_tokens[fc], &ok);
                if (ok) { cur = fc; win_path[acc_len++] = cur; }
                else {
                    int sib = -1;
                    for (int j = fc + 1; j < nb; j++) if ((int)tree->parent[j] == cur && tree_tokens[j] == sm) { sib = j; break; }
                    if (sib >= 0) { cur = sib; win_path[acc_len++] = cur; }
                    else { next_tok = sm; break; }
                }
            }
            free(vlog);
        }

        int term = win_path[acc_len - 1];
        if (pc_copy_d2d(s->logits, s->spec_logits + (uint64_t)((size_t)term * (size_t)nv * 4), (size_t)nv * 4, s->stream) != PC_OK ||
            pc_copy_d2d(s->norm_buf, s->spec_hidden + (uint64_t)((size_t)term * (size_t)d * 4), (size_t)d * 4, s->stream) != PC_OK)
            return -1;
        CALL(s, K_TOP2_S1, 64, a_int(nv), a_f32v(s->logits, 0, nv),
             a_f32v(s->argmax_vals, 0, 128), a_u32v(s->argmax_ids, 0, 128));
        CALL(s, K_TOP2_S2, 1, a_int(64), a_f32v(s->argmax_vals, 0, 128),
             a_u32v(s->argmax_ids, 0, 128), a_f32v(s->argmax_vals_64, 0, 64),
             a_u32v(s->argmax_out, 0, 1), a_u32v(s->top2_out, 0, 4));
        s->argmax_host = s->spec_argmax_host[term];
        s->argmax_valid = 1;
        s->top2_valid = 0; s->topk_host_valid = 0; s->topk_gpu_dirty = 1;
        s->logits_host_valid = 0; s->hidden_host_valid = 0;
        s->conv_pending_pos0 = pos0; s->conv_pending_nb = nb; s->conv_pending_n = acc_len; s->conv_pending_tree = 1;
        for (int k = 0; k < acc_len; k++) {
            s->conv_pending_path[k] = win_path[k]; s->dspark_pending_path[k] = win_path[k];
            if (out_accepted_nodes) out_accepted_nodes[k] = win_path[k];
            if (out_committed_tokens) out_committed_tokens[k] = tree_tokens[win_path[k]];
            ink_sess_hist_push(s, tree_tokens[win_path[k]]);
        }
        if (s->dspark.ready && s->dspark.pos == pos0) {
            s->dspark.pending_pos0 = pos0; s->dspark.pending_nb = nb;
            s->dspark.pending_got = acc_len; s->dspark_pending_tree = 1;
        }
        if (ink_flush_spec(s) != 0 || pc_sync_stream(s->stream) != PC_OK) return -1;
        if (s->tok_hist && pos0 + acc_len <= s->max_ctx) {
            for (int k = 0; k < acc_len; k++) s->tok_hist[pos0 + k] = tree_tokens[win_path[k]];
            if (pos0 + acc_len > s->tok_hist_len) s->tok_hist_len = pos0 + acc_len;
            ink_ngram_sync_to(s, s->tok_hist_len);
        }
        if (s->live_tokens && pos0 + acc_len <= s->max_ctx) {
            for (int k = 0; k < acc_len; k++) s->live_tokens[pos0 + k] = tree_tokens[win_path[k]];
            s->live_len = pos0 + acc_len;
        }
        s->pos = pos0 + acc_len; s->total_steps += acc_len;
        s->tree_rounds++; s->tree_nodes_verified += (uint64_t)nb; s->tree_accepted += (uint64_t)(acc_len - 1);
        *out_next_token = next_tok;
        return acc_len - 1;
    }

    int cur = 0, acc_len = 1, win_path[32] = {0};
    int32_t next_tok = -1;
    if (ink_step(s, tree_tokens[0], 1) != 0 || ink_flush_spec(s) != 0) return -1;
    for (;;) {
        int32_t sm = ink_sample(s, p, rng_state);
        int hit = -1;
        for (int j = cur + 1; j < nb; j++) if ((int)tree->parent[j] == cur && tree_tokens[j] == sm) { hit = j; break; }
        if (hit < 0) { next_tok = sm; break; }
        cur = hit; win_path[acc_len++] = cur;
        if (ink_step(s, tree_tokens[cur], 1) != 0 || ink_flush_spec(s) != 0) return -1;
    }
    for (int k = 0; k < acc_len; k++) {
        if (out_accepted_nodes) out_accepted_nodes[k] = win_path[k];
        if (out_committed_tokens) out_committed_tokens[k] = tree_tokens[win_path[k]];
    }
    s->tree_rounds++; s->tree_nodes_verified += (uint64_t)nb; s->tree_accepted += (uint64_t)(acc_len - 1);
    *out_next_token = next_tok;
    return acc_len - 1;
}

const float *ink_logits(const InkSession *s) {
    if (!s) return NULL;
    InkSession *ms = (InkSession *)s;
    if (!ms->logits_host_valid && ms->logits_host) {
        int64_t nv = ms->gguf.hp.n_vocab_unpadded > 0 ? ms->gguf.hp.n_vocab_unpadded : ms->gguf.hp.n_vocab;
        PcBuffer src = (ms->spec_active_idx >= 0 && ms->spec_logits)
            ? (ms->spec_logits + (uint64_t)((size_t)ms->spec_active_idx * (size_t)nv * 4))
            : ms->logits;
        if (src && pc_download(ms->logits_host, src, (size_t)nv * 4, ms->stream) == PC_OK &&
            pc_sync_stream(ms->stream) == PC_OK) {
            ms->logits_host_valid = 1;
        }
    }
    return s->logits_host;
}
const float *ink_hidden(const InkSession *s) {
    if (!s) return NULL;
    InkSession *ms = (InkSession *)s;
    if (!ms->hidden_host_valid && ms->hidden_host) {
        int64_t d = ms->gguf.hp.n_embd;
        PcBuffer src = (ms->spec_active_idx >= 0 && ms->spec_hidden)
            ? (ms->spec_hidden + (uint64_t)((size_t)ms->spec_active_idx * (size_t)d * 4))
            : ms->norm_buf;
        if (src && pc_download(ms->hidden_host, src, (size_t)d * 4, ms->stream) == PC_OK &&
            pc_sync_stream(ms->stream) == PC_OK) {
            ms->hidden_host_valid = 1;
        }
    }
    return s->hidden_host;
}
const InkHParams *ink_hparams(const InkSession *s) { return s ? &s->gguf.hp : NULL; }
const InkMemoryBudget *ink_memory_budget(const InkSession *s) { return s ? &s->budget : NULL; }
int ink_vocab_size(const InkSession *s) { return s ? (int)s->gguf.hp.n_vocab : 0; }
int ink_vocab_unpadded(const InkSession *s) { return s ? (int)s->gguf.hp.n_vocab_unpadded : 0; }
int ink_pos(const InkSession *s) { return s ? s->pos : 0; }
int ink_max_ctx(const InkSession *s) { return s ? s->max_ctx : 0; }
int32_t ink_bos_token(const InkSession *s) { return s ? ink_gguf_find_token(&s->gguf, "<|startoftext|>") : -1; }
int32_t ink_eos_token(const InkSession *s) { return s ? (int32_t)s->gguf.hp.eos_token : -1; }
int32_t ink_find_token(const InkSession *s, const char *name) { return s ? ink_gguf_find_token(&s->gguf, name) : -1; }
int ink_is_eog(const InkSession *s, int32_t id) {
    if (!s || id < 0) return 0;
    if (id == (int32_t)s->gguf.hp.eos_token) return 1;
    const char *str = ink_token_str(s, id);
    return !strcmp(str, "<|return|>") || !strcmp(str, "<|endoftext|>") || !strcmp(str, "<|call|>");
}

int ink_encode(const InkSession *s, const char *text, size_t len, int32_t *out, int max_out, int parse_special) {
    (void)parse_special;
    return s ? (int)ink_gguf_tokenize(&s->gguf, text, len, out, (int64_t)max_out) : -1;
}
int ink_decode_piece(const InkSession *s, int32_t id, char *out, int cap) {
    return s ? (int)ink_gguf_decode_token(&s->gguf, id, out, (size_t)cap) : -1;
}
const char *ink_token_str(const InkSession *s, int32_t id) {
    if (!s || id < 0 || id >= s->gguf.tok.n_tokens) return "";
    return s->gguf.tok.tokens[id].text;
}

static int32_t sample_topk_sparse_cuda(const uint32_t *cnts, const uint32_t *ids, const float *vals,
                                       int n, const InkSampleParams *p, uint64_t *rng_state, int *used_fast) {
    *used_fast = 0;
    float temp = p ? p->temperature : 0.0f;
    if (temp <= 1e-6f) return -1;
    int top_k = (p && p->top_k > 0 && p->top_k < n) ? p->top_k : 40;
    float top_p = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 0.95f;
    int total = 0;
    for (int g = 0; g < 256; g++) {
        uint32_t c = cnts[g];
        if (c > 16u) return -1;
        total += (int)c;
    }
    if (total <= 0 || (total < top_k && temp > 0.8f)) return -1;
    int idx_stack[64];
    float val_stack[64];
    int *idx = (top_k <= 64) ? idx_stack : (int *)malloc((size_t)top_k * sizeof(int));
    float *val = (top_k <= 64) ? val_stack : (float *)malloc((size_t)top_k * sizeof(float));
    if (!idx || !val) { if (top_k > 64) { free(idx); free(val); } return -1; }
    int k = 0;
    float inv_t = 1.0f / temp;
    for (int g = 0; g < 256; g++) {
        uint32_t c = cnts[g];
        if (c == 0u) continue;
        int base = g * 16;
        for (uint32_t j0 = 0; j0 < c; j0++) {
            int id = (int)ids[base + (int)j0];
            float v = vals[base + (int)j0] * inv_t;
            if (k < top_k) {
                int j = k++;
                while (j > 0 && (val[j - 1] < v || (val[j - 1] == v && idx[j - 1] > id))) {
                    val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--;
                }
                val[j] = v; idx[j] = id;
            } else if (v > val[top_k - 1] || (v == val[top_k - 1] && id < idx[top_k - 1])) {
                int j = top_k - 1;
                while (j > 0 && (val[j - 1] < v || (val[j - 1] == v && idx[j - 1] > id))) {
                    val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--;
                }
                val[j] = v; idx[j] = id;
            }
        }
    }
    float mx = val[0], sum = 0.0f;
    for (int i = 0; i < k; i++) { val[i] = expf(val[i] - mx); sum += val[i]; }
    float cum = 0.0f;
    int cut = k;
    for (int i = 0; i < k; i++) {
        val[i] /= sum;
        cum += val[i];
        if (cum >= top_p) { cut = i + 1; break; }
    }
    float norm = 0.0f;
    for (int i = 0; i < cut; i++) norm += val[i];
    uint64_t x = rng_state ? *rng_state : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    if (rng_state) *rng_state = x;
    float r = (float)((x * 2685821657736338717ULL) >> 40) / (float)(1ULL << 24);
    float acc = 0.0f;
    int chosen = idx[0];
    for (int i = 0; i < cut; i++) {
        acc += val[i] / norm;
        if (r <= acc) { chosen = idx[i]; break; }
    }
    if (top_k > 64) { free(idx); free(val); }
    *used_fast = 1;
    return (int32_t)chosen;
}

int32_t ink_sample(const InkSession *s, const InkSampleParams *p, uint64_t *rng_state) {
    if (!s) return -1;
    int n = ink_vocab_unpadded(s);
    if (n <= 0) return -1;
    float temp = p ? p->temperature : 0.0f;
    int has_pen = ink_has_penalties_cuda(p);
    if (temp <= 1e-6f && !has_pen && s->argmax_valid) {
        if (s->spec_active_idx >= 0) return (int32_t)s->spec_argmax_host[s->spec_active_idx];
        return (int32_t)s->argmax_host;
    }
    if (temp > 1e-6f && !has_pen && s->argmax_valid) {
        InkSession *ms = (InkSession *)s;
        if (s->spec_active_idx >= 0) {
            if (s->spec_topk_ready && !s->spec_topk_host_valid) {
                int idx = s->spec_active_idx;
                if (pc_download(&ms->spec_topk_cnt_host[idx * 256], s->spec_topk_cnt + (uint64_t)(idx * 256 * 4), 256 * 4, ms->stream) == PC_OK &&
                    pc_download(&ms->spec_topk_ids_host[idx * 256 * 16], s->spec_topk_ids + (uint64_t)(idx * 256 * 16 * 4), 256 * 16 * 4, ms->stream) == PC_OK &&
                    pc_download(&ms->spec_topk_vals_host[idx * 256 * 16], s->spec_topk_vals + (uint64_t)(idx * 256 * 16 * 4), 256 * 16 * 4, ms->stream) == PC_OK &&
                    pc_sync_stream(ms->stream) == PC_OK) {
                    ms->spec_topk_host_valid = 1;
                }
            }
        } else if (!s->topk_host_valid) {
            if (ms->topk_gpu_dirty) {
                PcArg tka[7] = {
                    a_int(n), a_f32(16.0f), a_f32v(s->argmax_vals_64, 0, 64),
                    a_f32v(s->logits, 0, n), a_u32v(s->topk_cnt, 0, 256),
                    a_u32v(s->topk_ids, 0, 256 * 16), a_f32v(s->topk_vals, 0, 256 * 16),
                };
                if (call_k(ms, K_TOPK_FILTER, 256, 7, tka) == 0) ms->topk_gpu_dirty = 0;
            }
            if (!ms->topk_gpu_dirty &&
                pc_download(ms->topk_cnt_host, s->topk_cnt, 256 * 4, ms->stream) == PC_OK &&
                pc_download(ms->topk_ids_host, s->topk_ids, 256 * 16 * 4, ms->stream) == PC_OK &&
                pc_download(ms->topk_vals_host, s->topk_vals, 256 * 16 * 4, ms->stream) == PC_OK &&
                pc_sync_stream(ms->stream) == PC_OK) {
                ms->topk_host_valid = 1;
            }
        }
        if ((s->spec_active_idx >= 0 && ms->spec_topk_host_valid) || (s->spec_active_idx < 0 && ms->topk_host_valid)) {
            int used_fast = 0;
            const uint32_t *cnts = s->spec_active_idx >= 0 ? &s->spec_topk_cnt_host[s->spec_active_idx * 256] : s->topk_cnt_host;
            const uint32_t *ids  = s->spec_active_idx >= 0 ? &s->spec_topk_ids_host[s->spec_active_idx * 256 * 16] : s->topk_ids_host;
            const float    *vals = s->spec_active_idx >= 0 ? &s->spec_topk_vals_host[s->spec_active_idx * 256 * 16] : s->topk_vals_host;
            int32_t tok = sample_topk_sparse_cuda(cnts, ids, vals, n, p, rng_state, &used_fast);
            if (used_fast) return tok;
        }
    }
    const float *logits = ink_logits(s);
    if (!logits) return -1;
    return sample_logits_ex_cuda(logits, n, p, rng_state, -1, NULL);
}

const char *ink_error(const InkSession *s) { return s ? s->error : "null session"; }
double ink_last_gpu_seconds(const InkSession *s) { return s ? s->total_gpu_seconds : 0.0; }

void ink_set_request_workspace_tokens(InkSession *s, const int32_t *tokens, int n_tokens) {
    if (!s) return;
    if (!tokens || n_tokens <= 0) {
        if (s->req_ws_toks && s->req_ws_cap > 0) ink_cuda_secure_zero(s->req_ws_toks, (size_t)s->req_ws_cap * sizeof(int32_t));
        s->req_ws_len = 0;
        ink_ngram_rebuild(s);
        return;
    }
    if (n_tokens > INK_REQ_WS_MAX_TOKS) {
        tokens += (n_tokens - INK_REQ_WS_MAX_TOKS);
        n_tokens = INK_REQ_WS_MAX_TOKS;
    }
    if (n_tokens > s->req_ws_cap) {
        int32_t *nb = (int32_t *)realloc(s->req_ws_toks, (size_t)n_tokens * sizeof(int32_t));
        if (!nb) return;
        s->req_ws_toks = nb;
        s->req_ws_cap = n_tokens;
    }
    memcpy(s->req_ws_toks, tokens, (size_t)n_tokens * sizeof(int32_t));
    s->req_ws_len = n_tokens;
    ink_ngram_rebuild(s);
}

uint64_t ink_clear_request_spec_context(InkSession *s) {
    if (!s) return 0;
    int had_req_spec = (s->pred_len > 0 || s->req_ws_len > 0);
    if (s->pred_toks && s->pred_cap > 0) ink_cuda_secure_zero(s->pred_toks, (size_t)s->pred_cap * sizeof(int32_t));
    s->pred_len = 0;
    if (s->req_ws_toks && s->req_ws_cap > 0) ink_cuda_secure_zero(s->req_ws_toks, (size_t)s->req_ws_cap * sizeof(int32_t));
    s->req_ws_len = 0;
    if (s->zdr_mode) {
        int had_ngram = (had_req_spec || s->eff_ws_len > 0 || s->ngram_indexed_len > 0 || s->sess_hist_len > 0);
        if (s->sess_hist && s->sess_hist_cap > 0) ink_cuda_secure_zero(s->sess_hist, (size_t)s->sess_hist_cap * sizeof(int32_t));
        s->sess_hist_len = 0;
        if (s->eff_ws_toks && s->eff_ws_cap > 0) ink_cuda_secure_zero(s->eff_ws_toks, (size_t)s->eff_ws_cap * sizeof(int32_t));
        s->eff_ws_len = 0;
        if (s->ngram_keys) ink_cuda_secure_zero(s->ngram_keys, INK_NGRAM_TOTAL * sizeof(uint64_t));
        if (s->ngram_refs) ink_cuda_secure_zero(s->ngram_refs, INK_NGRAM_TOTAL * sizeof(uint32_t));
        s->ngram_indexed_len = 0;
        if (had_ngram) s->zdr_ngram_wipes++;
    } else if (had_req_spec) {
        ink_ngram_rebuild(s);
    }
    return s->zdr_ngram_wipes;
}

int ink_load_workspace_index_dir(InkSession *s, const char *dir_path, int64_t max_bytes,
                                 char *err, size_t err_bytes) {
    if (!s) { if (err && err_bytes) snprintf(err, err_bytes, "null InkSession"); return -1; }
    if (s->zdr_mode) {
        if (err && err_bytes) snprintf(err, err_bytes, "--workspace-index cannot be active when --zdr is enabled");
        return -1;
    }
    int64_t cap_bytes = (max_bytes > 0 && max_bytes < 16LL * 1024LL * 1024LL) ? max_bytes : (16LL * 1024LL * 1024LL);
    int64_t hash_bytes = (int64_t)INK_NGRAM_TOTAL * (int64_t)(sizeof(uint64_t) + sizeof(uint32_t));
    if (cap_bytes <= hash_bytes + 4096) {
        if (err && err_bytes) snprintf(err, err_bytes, "workspace-index max_bytes too small (%lld)", (long long)cap_bytes);
        return -1;
    }
    int max_toks = (int)((cap_bytes - hash_bytes) / (2LL * (int64_t)sizeof(int32_t)));
    if (max_toks > INK_WS_MAX_TOKENS) max_toks = INK_WS_MAX_TOKENS;
    int32_t *toks = NULL;
    int n_toks = 0;
    char canon[1024] = "";
    if (ink_ws_collect_git_dir_tokens(s, dir_path, canon, sizeof canon, &toks, &n_toks, err, err_bytes) < 0) return -1;
    if (n_toks > max_toks) n_toks = max_toks;
    snprintf(s->ws_root_dir, sizeof s->ws_root_dir, "%s", canon);
    if (n_toks > 0 && toks) {
        free(s->ws_toks); s->ws_toks = toks; s->ws_len = n_toks; s->ws_cap = n_toks;
    } else {
        free(toks); s->ws_len = 0;
    }
    ink_ngram_rebuild(s);
    s->workspace_index_bytes = (int64_t)s->ws_cap * (int64_t)sizeof(int32_t)
                             + (int64_t)s->eff_ws_cap * (int64_t)sizeof(int32_t)
                             + hash_bytes;
    return n_toks;
}

static int ink_cuda_buf_is_zero(const void *ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) return 1;
    const volatile uint8_t *p = (const volatile uint8_t *)ptr;
    for (size_t i = 0; i < nbytes; i++) if (p[i] != 0u) return 0;
    return 1;
}

int ink_verify_zdr_spec_zeroed(const InkSession *s) {
    if (!s) return 0;
    if (s->pred_len != 0 || s->req_ws_len != 0 || s->eff_ws_len != 0 || s->ngram_indexed_len != 0) return 0;
    if (s->pred_toks && s->pred_cap > 0 && !ink_cuda_buf_is_zero(s->pred_toks, (size_t)s->pred_cap * sizeof(int32_t))) return 0;
    if (s->req_ws_toks && s->req_ws_cap > 0 && !ink_cuda_buf_is_zero(s->req_ws_toks, (size_t)s->req_ws_cap * sizeof(int32_t))) return 0;
    if (s->eff_ws_toks && s->eff_ws_cap > 0 && !ink_cuda_buf_is_zero(s->eff_ws_toks, (size_t)s->eff_ws_cap * sizeof(int32_t))) return 0;
    if (s->ngram_keys && !ink_cuda_buf_is_zero(s->ngram_keys, INK_NGRAM_TOTAL * sizeof(uint64_t))) return 0;
    if (s->ngram_refs && !ink_cuda_buf_is_zero(s->ngram_refs, INK_NGRAM_TOTAL * sizeof(uint32_t))) return 0;
    return 1;
}

int ink_propose_workspace_ngram(InkSession *s, const int32_t *ctx, int ctx_len, int32_t *out_draft, int max_k) {
    if (!s || !ctx || ctx_len < 3 || !out_draft || max_k < 1 || !s->ngram_keys || !s->ngram_refs) return 0;
    coax_rv_s32 ctx_rv = { .data = ctx, .count = ctx_len };
    coax_rv_s32 ws_rv  = { .data = s->eff_ws_toks, .count = s->eff_ws_len };
    coax_rv_u64 k_rv   = { .data = s->ngram_keys, .count = INK_NGRAM_TOTAL };
    coax_rv_u32 r_rv   = { .data = s->ngram_refs, .count = INK_NGRAM_TOTAL };
    coax_v_s32  out_v  = { .data = out_draft, .count = max_k };
    coax_t_Q4NgramProposal pr = q4_ngram_propose(ctx_rv, ws_rv, k_rv, r_rv, INK_NGRAM_CAP, max_k, 0, out_v);
    return (pr.status == COAX_Q4NgramStatus_ok) ? (int)pr.count : 0;
}

void ink_set_telemetry_enabled(InkSession *s, int enabled, int stride) {
    if (!s) return;
    int en = enabled ? 1 : 0;
    if (stride < 1) stride = 1;
    if (stride > 64) stride = 64;
    if (en == s->telemetry_enabled && (!en || stride == s->telemetry_stride)) return;
    if (en) {
        int ok = 1;
        size_t res_bytes = (size_t)(s->n_slots + 1) * (size_t)s->gguf.hp.n_embd * sizeof(float);
        if (!s->telem_moe_ids_host && pc_host_alloc(16 * sizeof(uint32_t), (void **)&s->telem_moe_ids_host) != PC_OK) ok = 0;
        if (!s->telem_moe_wts_host && pc_host_alloc(16 * sizeof(float), (void **)&s->telem_moe_wts_host) != PC_OK) ok = 0;
        if (!s->telem_res_host && pc_host_alloc(res_bytes, (void **)&s->telem_res_host) != PC_OK) ok = 0;
        for (int i = 0; i < 8 && ok; i++) {
            if (!s->telem_ev[i] && pc_event(&s->telem_ev[i]) != PC_OK) ok = 0;
        }
        if (!ok) {
            s->telemetry_enabled = 0;
            return;
        }
        s->telemetry_probe_valid = 0;
        s->telemetry_has_sample = 0;
    } else {
        s->telemetry_probe_valid = 0;
        s->telem_cap_active = 0;
    }
    s->telemetry_enabled = en;
    s->telemetry_stride = stride;
}

int ink_get_last_telemetry(const InkSession *s, InkTelemetrySample *out) {
    if (!s || !out || !s->telemetry_has_sample) return 0;
    *out = s->last_telemetry;
    return 1;
}

/* ---- --test-quant-kernels: the device's register-dequantizing matvecs
   against the same arithmetic on the host, in the same order. ---- */
static float cpu_nvfp4_val(uint32_t nib) {
    static const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = t[nib & 7u];
    return (nib & 8u) ? -v : v;
}
static float cpu_fp8_e4m3(uint32_t b) {
    uint32_t e = (b >> 3) & 15u, m = b & 7u;
    float v;
    if (e == 0) {
        v = (float)m * (1.0f / 512.0f);
    } else {
        uint32_t bits = ((e + 120u) << 23) | (m << 20);
        memcpy(&v, &bits, 4);
    }
    return (b & 128u) ? -v : v;
}
static float cpu_ue8m0(uint32_t e) {
    uint32_t bits = (e == 0) ? 0x00400000u : ((e & 255u) << 23);
    float v; memcpy(&v, &bits, 4); return v;
}
static float cpu_iq4_val(uint32_t q) {
    static const int8_t t[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    return (float)t[q & 15u];
}

static int64_t ink_cuda_host_ram_mb(void) {
    const char *ov = getenv("INK_TEST_RAM_MB");
    if (ov && *ov) {
        long long v = atoll(ov);
        if (v > 0) return (int64_t)v;
    }
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof ms);
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys > 0) {
        return (int64_t)(ms.ullTotalPhys / (1024ULL * 1024ULL));
    }
#else
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            if (strncmp(line, "MemTotal:", 9) == 0) {
                unsigned long long kb = 0;
                if (sscanf(line + 9, "%llu", &kb) == 1 && kb > 0) {
                    fclose(f);
                    return (int64_t)(kb / 1024ULL);
                }
            }
        }
        fclose(f);
    }
#endif
    return 0;
}

static int ink_cuda_has_sibling_ptx(void) {
    char exe[4096] = "";
#ifdef _WIN32
    DWORD n = GetModuleFileNameA(NULL, exe, (DWORD)sizeof exe - 1);
    exe[n < sizeof exe ? n : sizeof exe - 1] = '\0';
#else
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) exe[n] = '\0';
#endif
    if (!exe[0]) return 0;
    char *slash = strrchr(exe, '/');
#ifdef _WIN32
    char *back = strrchr(exe, '\\');
    if (back && (!slash || back > slash)) slash = back;
#endif
    if (!slash) return 0;
    slash[1] = '\0';
    char ptx_path[4200];
    snprintf(ptx_path, sizeof ptx_path, "%sinkling-kernels-cuda.ptxb", exe);
    FILE *f = fopen(ptx_path, "rb");
    if (!f) return 0;
    uint8_t hdr[PC_PTXB_HEADER_LEN];
    size_t got = fread(hdr, 1, sizeof hdr, f);
    fclose(f);
    if (got != sizeof hdr) return 0;
    if (memcmp(hdr, PC_PTXB_MAGIC, PC_PTXB_MAGIC_LEN) != 0) return 0;
    uint16_t ver = (uint16_t)hdr[6] | ((uint16_t)hdr[7] << 8);
    uint32_t cnt = (uint32_t)hdr[8] | ((uint32_t)hdr[9] << 8) |
                   ((uint32_t)hdr[10] << 16) | ((uint32_t)hdr[11] << 24);
    uint32_t res = (uint32_t)hdr[12] | ((uint32_t)hdr[13] << 8) |
                   ((uint32_t)hdr[14] << 16) | ((uint32_t)hdr[15] << 24);
    return (ver == PC_PTXB_VERSION && res == 0u && cnt > 0u && cnt <= PC_PTXB_MAX_COUNT) ? 1 : 0;
}

int ink_probe_roofline(InkRooflineProbe *out) {
    if (!out) return 1;
    memset(out, 0, sizeof(*out));
    snprintf(out->backend, sizeof(out->backend), "psionic-cuda");
    PcRooflineProbe cp;
    PcStatus st = pc_probe_roofline(&cp);
    out->ok                  = cp.ok;
    out->copy_bytes          = cp.copy_bytes;
    out->usable_gpu_bytes    = cp.usable_gpu_bytes;
    out->bandwidth_gbs       = cp.bandwidth_gbs;
    out->peak_tflops_4k      = cp.peak_tflops_4k;
    out->sustained_tflops_8k = cp.sustained_tflops_8k;
    out->probe_ms            = cp.probe_ms;
    snprintf(out->device_name, sizeof(out->device_name), "%s", cp.device_name);
    snprintf(out->gemm_source, sizeof(out->gemm_source), "%s", cp.gemm_source);
    snprintf(out->error, sizeof(out->error), "%s", cp.error);
    return (st == PC_OK && out->ok) ? 0 : 1;
}

void ink_weight_breakdown(const InkSession *s, int64_t *out_dense_bytes,
                          int64_t *out_lm_head_bytes, int64_t *out_routed_exp_bytes) {
    if (out_dense_bytes) *out_dense_bytes = 0;
    if (out_lm_head_bytes) *out_lm_head_bytes = 0;
    if (out_routed_exp_bytes) *out_routed_exp_bytes = 0;
    if (!s) return;
    const InkGGUF *g = &s->gguf;
    int64_t dense = (int64_t)g->tok_norm.nbytes + (int64_t)g->out_res_query.nbytes + (int64_t)g->out_norm.nbytes;
    int64_t routed = 0;
    int64_t n_phys = g->hp.n_phys > 32 ? 32 : g->hp.n_phys;
    int64_t lc = g->hp.loop_count > 1 ? g->hp.loop_count : 1;
    for (int64_t il = 0; il < n_phys; il++) {
        const InkLayerTensors *lt = &g->layers[il];
        int64_t mult = (il >= g->hp.loop_start && il < g->hp.loop_end) ? lc : 1;
        int64_t l_routed = (int64_t)lt->ffn_gate_up_exps.nbytes + (int64_t)lt->ffn_down_exps.nbytes;
        int64_t l_dense = (int64_t)lt->attn_norm.nbytes + (int64_t)lt->attn_q_inp_norm.nbytes +
                          (int64_t)lt->attn_k_inp_norm.nbytes + (int64_t)lt->attn_v_inp_norm.nbytes +
                          (int64_t)lt->attn_q.nbytes + (int64_t)lt->attn_k.nbytes + (int64_t)lt->attn_v.nbytes +
                          (int64_t)lt->attn_output.nbytes + (int64_t)lt->attn_gate.nbytes +
                          (int64_t)lt->attn_rel.nbytes + (int64_t)lt->attn_rel_bias.nbytes +
                          (int64_t)lt->attn_k_conv.nbytes + (int64_t)lt->attn_k_conv_proj.nbytes +
                          (int64_t)lt->attn_v_conv.nbytes + (int64_t)lt->attn_v_conv_proj.nbytes +
                          (int64_t)lt->attn_post_conv.nbytes + (int64_t)lt->attn_res_query.nbytes +
                          (int64_t)lt->ffn_res_query.nbytes + (int64_t)lt->ffn_norm.nbytes +
                          (int64_t)lt->ffn_gate_inp.nbytes + (int64_t)lt->ffn_exp_probs_b.nbytes +
                          (int64_t)lt->ffn_post_conv.nbytes + (int64_t)lt->loop_msg_query.nbytes;
        for (int ci = 0; ci < 4; ci++) {
            l_dense += (int64_t)lt->loop_ctrl_down[ci].nbytes +
                       (int64_t)lt->loop_ctrl_gain[ci].nbytes +
                       (int64_t)lt->loop_ctrl_forget[ci].nbytes;
        }
        dense  += mult * l_dense;
        routed += mult * l_routed;
    }
    int64_t lm_b = g->output.present ? (int64_t)g->output.nbytes : (int64_t)g->tok_embd.nbytes;
    if (out_dense_bytes) *out_dense_bytes = dense;
    if (out_lm_head_bytes) *out_lm_head_bytes = lm_b;
    if (out_routed_exp_bytes) *out_routed_exp_bytes = routed;
}

int ink_probe_hw(InkHwProbe *out) {
    if (!out) return 1;
    memset(out, 0, sizeof *out);
    out->system_ram_mb = ink_cuda_host_ram_mb();
    out->has_ptx = ink_cuda_has_sibling_ptx();

    PcDeviceInfo info;
    PcStatus st = pc_open(&info);
    if (st != PC_OK) {
        out->ok = 0;
        snprintf(out->backend, sizeof out->backend, "none");
        out->recommended_ctx = 0;
        const char *log = pc_log();
        snprintf(out->error, sizeof out->error, "%s", (log && log[0]) ? log : "no NVIDIA CUDA device available");
        return 1;
    }

    out->has_nvrtc = pc_has_nvrtc() ? 1 : 0;
    out->ok = 1;
    snprintf(out->backend, sizeof out->backend, "psionic-cuda");
    snprintf(out->device_name, sizeof out->device_name, "%s", info.name);
    out->unified_memory = 0;
    out->gpu_vram_total_mb = (int64_t)(info.total_bytes / (1024ULL * 1024ULL));
    out->gpu_vram_free_mb = (int64_t)(info.free_bytes / (1024ULL * 1024ULL));
    out->sm_major = info.major;
    out->sm_minor = info.minor;

    /* Thresholds allow ~512 MiB driver/BIOS reservation on 12 GB (12288 MiB) and
       8 GB (8192 MiB) NVIDIA GPUs while staying above 11 GB (11264) and 6 GB (6144). */
    if (out->gpu_vram_total_mb >= 11776) out->recommended_ctx = 32768;
    else if (out->gpu_vram_total_mb >= 7680) out->recommended_ctx = 16384;
    else out->recommended_ctx = 0;
    return 0;
}

int ink_test_quant_kernels(const char *kernel_path, char *err, size_t err_bytes) {
    enum { ROWS = 8, COLS = 64 }; /* 4 NVFP4 blocks a row, 2 MXFP8 blocks, 2 IQ4_NL blocks */
    PcDeviceInfo info;
    PcStatus opened = pc_open(&info);
    if (opened != PC_OK) { snprintf(err, err_bytes, opened == PC_ABSENT ? "no NVIDIA GPU: %s" : "CUDA: %s", pc_log()); return 1; }
    size_t src_len = 0;
    char *src = read_entire_file(kernel_path, &src_len);
    if (!src) { snprintf(err, err_bytes, "cannot read %s", kernel_path); return 1; }
    PcModule mod = NULL; double compile_s = 0.0;
    PcStatus st = pc_compile_bytes(src, src_len, "inkling_quant_test", &mod, &compile_s);
    free(src);
    if (st != PC_OK) { snprintf(err, err_bytes, "compile %s: %s", kernel_path, pc_log()); return 1; }

    int rc = 1;
    PcStream stream = NULL;
    PcKernel k_nv = NULL, k_mx = NULL, k_iq = NULL;
    PcBuffer b_x = 0, b_out = 0, b_nv_p = 0, b_nv_s = 0, b_mx_w = 0, b_mx_s = 0, b_iq_w = 0;
    float x[COLS], got[ROWS];
    uint32_t nv_p[ROWS * (COLS / 16) * 2];
    uint8_t nv_sb[ROWS * (COLS / 16)], mx_wb[ROWS * COLS], mx_sb[ROWS * (COLS / 32) + 3];
    uint16_t iq_w[ROWS * (COLS / 32) * 9];
    float max_nv = 0.0f, max_mx = 0.0f, max_iq = 0.0f;
    memset(mx_sb, 0, sizeof mx_sb);

    if (pc_kernel(mod, "ink_dv_nvfp4", &k_nv) != PC_OK ||
        pc_kernel(mod, "ink_dv_mxfp8", &k_mx) != PC_OK ||
        pc_kernel(mod, "ink_dv_iq4", &k_iq) != PC_OK ||
        pc_stream(&stream) != PC_OK ||
        pc_alloc(sizeof x, &b_x) != PC_OK ||
        pc_alloc(sizeof got, &b_out) != PC_OK ||
        pc_alloc(sizeof nv_p, &b_nv_p) != PC_OK ||
        pc_alloc(sizeof nv_sb, &b_nv_s) != PC_OK ||
        pc_alloc(sizeof mx_wb, &b_mx_w) != PC_OK ||
        pc_alloc(sizeof mx_sb, &b_mx_s) != PC_OK ||
        pc_alloc(sizeof iq_w, &b_iq_w) != PC_OK) {
        snprintf(err, err_bytes, "quant test setup: %s", pc_log());
        goto cleanup;
    }
    for (int c = 0; c < COLS; c++) x[c] = (float)((c % 11) - 5) * 0.25f;

    /* 1. NVFP4: FP4 E2M1 elements, an E4M3 scale per block, one global scale. */
    const float gscale = 0.5f;
    const uint8_t e4m3_scales[4] = {0x38, 0x40, 0x30, 0x04}; /* 1.0, 2.0, 0.5, subnormal 4/512 */
    for (int r = 0; r < ROWS; r++) {
        for (int b = 0; b < COLS / 16; b++) {
            int bi = r * (COLS / 16) + b;
            uint32_t w0 = 0, w1 = 0;
            for (int j = 0; j < 8; j++) {
                w0 |= (uint32_t)((r * 3 + b * 5 + j) & 15) << (j * 4);
                w1 |= (uint32_t)((r * 7 + b * 2 + j + 8) & 15) << (j * 4);
            }
            nv_p[bi * 2] = w0; nv_p[bi * 2 + 1] = w1;
            nv_sb[bi] = e4m3_scales[(r + b) & 3];
        }
    }
    PcArg nv_args[7] = {
        a_int(ROWS), a_int(COLS), a_f32(gscale),
        a_u32v(b_nv_p, 0, ROWS * (COLS / 16) * 2),
        a_u32v(b_nv_s, 0, (ROWS * (COLS / 16)) / 4),
        a_f32v(b_x, 0, COLS), a_f32v(b_out, 0, ROWS)
    };
    if (pc_upload(b_x, x, sizeof x, stream) != PC_OK || pc_upload(b_nv_p, nv_p, sizeof nv_p, stream) != PC_OK ||
        pc_upload(b_nv_s, nv_sb, sizeof nv_sb, stream) != PC_OK ||
        pc_launch_groups(k_nv, ROWS, 32, nv_args, 7, stream) != PC_OK ||
        pc_download(got, b_out, sizeof got, stream) != PC_OK || pc_sync_stream(stream) != PC_OK) {
        snprintf(err, err_bytes, "ink_dv_nvfp4: %s", pc_log()); goto cleanup;
    }
    for (int r = 0; r < ROWS; r++) {
        float ref = 0.0f;
        for (int b = 0; b < COLS / 16; b++) {
            int bi = r * (COLS / 16) + b;
            float sc = cpu_fp8_e4m3(nv_sb[bi]) * gscale;
            float sum = 0.0f;
            for (int j = 0; j < 8; j++) {
                sum += cpu_nvfp4_val((nv_p[bi * 2] >> (j * 4)) & 15u) * x[b * 16 + j];
                sum += cpu_nvfp4_val((nv_p[bi * 2 + 1] >> (j * 4)) & 15u) * x[b * 16 + 8 + j];
            }
            ref += sc * sum;
        }
        float diff = fabsf(got[r] - ref);
        if (diff > max_nv) max_nv = diff;
    }
    if (max_nv > 1e-5f) { snprintf(err, err_bytes, "ink_dv_nvfp4 mismatch: max_abs=%g", max_nv); goto cleanup; }

    /* 2. MXFP8: E4M3 elements and a UE8M0 shared exponent per block. */
    const uint8_t e4m3_vals[8] = {0x38, 0xb8, 0x40, 0xc0, 0x34, 0x06, 0x44, 0xbc};
    for (int r = 0; r < ROWS; r++) {
        for (int b = 0; b < COLS / 32; b++) {
            int bi = r * (COLS / 32) + b;
            mx_sb[bi] = (uint8_t)(125 + ((r + b) % 5));
            for (int j = 0; j < 32; j++) mx_wb[bi * 32 + j] = e4m3_vals[(r + b * 3 + j) & 7];
        }
    }
    PcArg mx_args[6] = {
        a_int(ROWS), a_int(COLS),
        a_u32v(b_mx_w, 0, (ROWS * COLS) / 4),
        a_u32v(b_mx_s, 0, (ROWS * (COLS / 32)) / 4),
        a_f32v(b_x, 0, COLS), a_f32v(b_out, 0, ROWS)
    };
    if (pc_upload(b_mx_w, mx_wb, sizeof mx_wb, stream) != PC_OK || pc_upload(b_mx_s, mx_sb, sizeof mx_sb, stream) != PC_OK ||
        pc_launch_groups(k_mx, ROWS, 32, mx_args, 6, stream) != PC_OK ||
        pc_download(got, b_out, sizeof got, stream) != PC_OK || pc_sync_stream(stream) != PC_OK) {
        snprintf(err, err_bytes, "ink_dv_mxfp8: %s", pc_log()); goto cleanup;
    }
    for (int r = 0; r < ROWS; r++) {
        float ref = 0.0f;
        for (int b = 0; b < COLS / 32; b++) {
            int bi = r * (COLS / 32) + b;
            float sc = cpu_ue8m0(mx_sb[bi]);
            float sum = 0.0f;
            for (int j = 0; j < 8; j++)
                sum += cpu_fp8_e4m3(mx_wb[bi * 32 + j * 4]) * x[b * 32 + j * 4]
                     + cpu_fp8_e4m3(mx_wb[bi * 32 + j * 4 + 1]) * x[b * 32 + j * 4 + 1]
                     + cpu_fp8_e4m3(mx_wb[bi * 32 + j * 4 + 2]) * x[b * 32 + j * 4 + 2]
                     + cpu_fp8_e4m3(mx_wb[bi * 32 + j * 4 + 3]) * x[b * 32 + j * 4 + 3];
            ref += sc * sum;
        }
        float diff = fabsf(got[r] - ref);
        if (diff > max_mx) max_mx = diff;
    }
    if (max_mx > 1e-5f) { snprintf(err, err_bytes, "ink_dv_mxfp8 mismatch: max_abs=%g", max_mx); goto cleanup; }

    /* 3. IQ4_NL: an f16 scale and 32 4-bit codes per block. */
    const uint16_t f16_scales[4] = {0x3800, 0x3c00, 0x3400, 0xbc00}; /* 0.5, 1.0, 0.25, -1.0 */
    const float f16_vals[4] = {0.5f, 1.0f, 0.25f, -1.0f};
    for (int r = 0; r < ROWS; r++) {
        for (int b = 0; b < COLS / 32; b++) {
            uint16_t *blk = iq_w + (r * (COLS / 32) + b) * 9;
            blk[0] = f16_scales[(r + b) & 3];
            for (int k = 0; k < 8; k++) {
                uint32_t q0 = (uint32_t)((r + b + 2 * k) & 15);
                uint32_t q1 = (uint32_t)((r + b + 2 * k + 5) & 15);
                uint32_t q2 = (uint32_t)((r + b + 2 * k + 1) & 15);
                uint32_t q3 = (uint32_t)((r + b + 2 * k + 9) & 15);
                blk[1 + k] = (uint16_t)(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
            }
        }
    }
    PcArg iq_args[6] = {
        a_int(ROWS), a_int(COLS), a_int(0),
        a_u16v(b_iq_w, 0, ROWS * (COLS / 32) * 9),
        a_f32v(b_x, 0, COLS), a_f32v(b_out, 0, ROWS)
    };
    if (pc_upload(b_iq_w, iq_w, sizeof iq_w, stream) != PC_OK ||
        pc_launch_groups(k_iq, (ROWS + INK_D - 1) / INK_D, INK_T, iq_args, 6, stream) != PC_OK ||
        pc_download(got, b_out, sizeof got, stream) != PC_OK || pc_sync_stream(stream) != PC_OK) {
        snprintf(err, err_bytes, "ink_dv_iq4: %s", pc_log()); goto cleanup;
    }
    for (int r = 0; r < ROWS; r++) {
        float ref = 0.0f;
        for (int b = 0; b < COLS / 32; b++) {
            const uint16_t *blk = iq_w + (r * (COLS / 32) + b) * 9;
            float sc = f16_vals[(r + b) & 3];
            float sum = 0.0f;
            for (int k = 0; k < 8; k++) {
                uint16_t v = blk[1 + k];
                sum += cpu_iq4_val(v & 15u) * x[b * 32 + 2 * k]
                     + cpu_iq4_val((v >> 4) & 15u) * x[b * 32 + 16 + 2 * k]
                     + cpu_iq4_val((v >> 8) & 15u) * x[b * 32 + 2 * k + 1]
                     + cpu_iq4_val((v >> 12) & 15u) * x[b * 32 + 16 + 2 * k + 1];
            }
            ref += sc * sum;
        }
        float diff = fabsf(got[r] - ref);
        if (diff > max_iq) max_iq = diff;
    }
    if (max_iq > 1e-4f) { snprintf(err, err_bytes, "ink_dv_iq4 mismatch: max_abs=%g", max_iq); goto cleanup; }

    /* 4. On Blackwell sm_120+, also verify Tensor Core ink_tc120_mxfp8_gemm_nb8_sk against exact MXFP8 dot product! */
    float max_tc120_mx = 0.0f;
    PcKernel k_tc_mx_q = NULL, k_tc_mx_g = NULL;
    if (info.major >= 12 &&
        pc_kernel(mod, "ink_sm120_mxfp8_quant_act_32", &k_tc_mx_q) == PC_OK && k_tc_mx_q &&
        pc_kernel(mod, "ink_tc120_mxfp8_gemm_nb8_sk", &k_tc_mx_g) == PC_OK && k_tc_mx_g) {
        enum { TC_R = 64, TC_C = 128 };
        float x128[TC_C], got64[TC_R];
        uint8_t w128_b[TC_R * TC_C], ws128_b[TC_R * (TC_C / 32)];
        uint32_t x_mx_h[TC_C / 4], x_sc_h[TC_C / 128];
        PcBuffer bx128 = 0, bxmx = 0, bxsc = 0, bwmx = 0, bwsc = 0, bout64 = 0;
        for (int c = 0; c < TC_C; c++) x128[c] = (float)((c % 13) - 6) * 0.25f;
        for (int r = 0; r < TC_R; r++) {
            for (int b = 0; b < TC_C / 32; b++) {
                ws128_b[r * 4 + b] = (uint8_t)(125 + ((r + b) % 4));
                for (int j = 0; j < 32; j++) w128_b[(r * 4 + b) * 32 + j] = e4m3_vals[(r + b * 3 + j) & 7];
            }
        }
        if (pc_alloc(sizeof x128, &bx128) == PC_OK &&
            pc_alloc(sizeof x_mx_h, &bxmx) == PC_OK &&
            pc_alloc(sizeof x_sc_h, &bxsc) == PC_OK &&
            pc_alloc(sizeof w128_b, &bwmx) == PC_OK &&
            pc_alloc(sizeof ws128_b, &bwsc) == PC_OK &&
            pc_alloc(sizeof got64, &bout64) == PC_OK) {
            PcArg qa[5] = { a_int(1), a_int(TC_C), a_f32v(bx128, 0, TC_C), a_u32v(bxmx, 0, TC_C / 4), a_u32v(bxsc, 0, 1) };
            PcArg ga[9] = {
                a_int(TC_R), a_int(TC_C), a_int(1), a_int(1),
                a_u32v(bwmx, 0, (TC_R * TC_C) / 4), a_u32v(bwsc, 0, TC_R),
                a_u32v(bxmx, 0, TC_C / 4), a_u32v(bxsc, 0, 1), a_f32v(bout64, 0, TC_R)
            };
            if (pc_upload(bx128, x128, sizeof x128, stream) != PC_OK ||
                pc_upload(bwmx, w128_b, sizeof w128_b, stream) != PC_OK ||
                pc_upload(bwsc, ws128_b, sizeof ws128_b, stream) != PC_OK ||
                pc_launch_groups(k_tc_mx_q, 1, 128, qa, 5, stream) != PC_OK ||
                pc_launch_groups(k_tc_mx_g, 1, 128, ga, 9, stream) != PC_OK ||
                pc_download(x_mx_h, bxmx, sizeof x_mx_h, stream) != PC_OK ||
                pc_download(x_sc_h, bxsc, sizeof x_sc_h, stream) != PC_OK ||
                pc_download(got64, bout64, sizeof got64, stream) != PC_OK ||
                pc_sync_stream(stream) != PC_OK) {
                free_buf(&bx128); free_buf(&bxmx); free_buf(&bxsc); free_buf(&bwmx); free_buf(&bwsc); free_buf(&bout64);
                snprintf(err, err_bytes, "ink_tc120_mxfp8_gemm_nb8_sk: %s", pc_log());
                goto cleanup;
            }
            const uint8_t *x_mx_b = (const uint8_t *)x_mx_h;
            for (int r = 0; r < TC_R; r++) {
                float ref = 0.0f;
                for (int b = 0; b < 4; b++) {
                    float wsc = cpu_ue8m0(ws128_b[r * 4 + b]);
                    float xsc = cpu_ue8m0((x_sc_h[0] >> (b * 8)) & 255u);
                    float bsum = 0.0f;
                    for (int j = 0; j < 32; j++) {
                        bsum += cpu_fp8_e4m3(w128_b[(r * 4 + b) * 32 + j]) * cpu_fp8_e4m3(x_mx_b[b * 32 + j]);
                    }
                    ref += bsum * wsc * xsc;
                }
                float df = fabsf(got64[r] - ref);
                if (df > max_tc120_mx) max_tc120_mx = df;
            }
        }
        free_buf(&bx128); free_buf(&bxmx); free_buf(&bxsc); free_buf(&bwmx); free_buf(&bwsc); free_buf(&bout64);
        if (max_tc120_mx > 1e-3f) {
            snprintf(err, err_bytes, "ink_tc120_mxfp8_gemm_nb8_sk mismatch: max_abs=%g", max_tc120_mx);
            goto cleanup;
        }
    }

    fprintf(stderr,
            "cuda-quant-kernels device='%s' sm=%d.%d compile=%.2fs nvfp4_max_abs=%.2e mxfp8_max_abs=%.2e iq4_max_abs=%.2e tc120_mxfp8_max_abs=%.2e ok=true\n",
            info.name, info.major, info.minor, compile_s, max_nv, max_mx, max_iq, max_tc120_mx);
    rc = 0;

cleanup:
    if (stream) pc_sync_stream(stream);
    free_buf(&b_x); free_buf(&b_out); free_buf(&b_nv_p); free_buf(&b_nv_s);
    free_buf(&b_mx_w); free_buf(&b_mx_s); free_buf(&b_iq_w);
    if (stream) pc_destroy_stream(stream);
    pc_unload(mod);
    return rc;
}
