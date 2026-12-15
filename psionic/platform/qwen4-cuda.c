/* Native NVIDIA CUDA inference engine for Qwen4-35B-A3B (`qwen4exp` GGUF).
   Implements `psionic/platform/qwen4-engine.h` over `cuda-host.c` + Coax-emitted
   `qwen4-kernels-cuda.ptxb` / `qwen4-kernels-cuda.cu` (`psionic/lib/qwen4/kernels-cuda.coax`):
     - Zero-NVRTC `.ptxb` multi-arch PTX bundle loading with automatic NVRTC `.cu` fallback
     - Zero-VRAM Layer-1 (`blk.1`) PLE pipeline: 20B table stays OS-mmap'd on host (0 MB VRAM),
       gathered into pinned host RAM (`cuMemAllocHost`) and uploaded asynchronously on `ple_stream`
       overlapped with `blk.0` GPU compute via `CUevent`
     - Automatic hybrid MoE expert streaming when free VRAM < full trunk + state (e.g. Q4_K_M on
       24 GB L4 or UD-IQ2_XS on 16 GB GPUs) with zero OOM
     - 30-layer Gated DeltaNet (`hk = hv % 16`, negative `ssm_a`, `sigmoid(z)` gate)
     - 10-layer QSA 4-token k-pool sparse FlashDecoding (`<= 2,051` cells)
     - 256-expert + sigmoid-gated shared SwiGLU MoE
     - `blk.40.nextn` Multi-Token Prediction (MTP) lossless speculative decoding & 5-subsystem rollback
     - Optional CUDA Graph capture (`blk.1..39 + head`) for single-token decode */

#include "qwen4-engine.h"
#include "qwen4-dflash.h"
#include "cuda-host.h"
#include "qwen4-coax-bundle.h"
#include "psionic-serve-security.h"
#include "psionic-sgmv-lora.h"
#include "psionic-cuda-common.h"

#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <dirent.h>
#endif
#endif

#define Q4_MAX_BATCH        8192
#define Q4_KV_SLACK         256
#define Q4_SK_BATCH         96
#define Q4_QSA_SCR_BATCH    256
#define Q4_MAX_DRAFT        11
#define Q4_MTP_CHAIN_MAX    6
#define Q4_RING_SLOTS       13
#define Q4_VERIFY_SLOTS     12
#define Q4_MAX_BATCH_SLOTS  96
#define Q4_SLOT_GRAPH_CACHE 16
#define Q4_SLOT_STREAMS     8
#define Q4_LOOKUP_CAP       65536
#define Q4_ATTN_SPLITS      16
#define Q4_ARGMAX_CHUNKS    256
#define Q4_TOPK_BLOCKS      64
#define Q4_DVOCAB_SIZE      40960
#define Q4_MTP_PEND_CAP     12
#define Q4_MAX_PEN_TOKENS   8192
#define Q4_MAX_SNAPS        64
#define Q4_SNAP_KV_MAX_TOK  262144
#define Q4_SNAP_TIER_NONE      0
#define Q4_SNAP_TIER_G1        1
#define Q4_SNAP_TIER_G2_PINNED 2
#define Q4_SNAP_TIER_G2_HEAP   3
#define Q4_KV_PAGE_TOKENS   32768
#define Q4_UNION_STRIDE     2064
#define Q4_GDN_RANK1_STRIDE 8224
#define Q4_CUPS_FLAG_DFLASH (1u << 16)

/* Packed DFlash2 Q8S linear block offsets (1 block = 32 cols: 32 B qs + 2 B ds) */
#define DF_Q8S_FC_BLKS       655360LL
#define DF_Q8S_LAYER_STRIDE  1540096LL
#define DF_Q8S_AC_OFF        0LL
#define DF_Q8S_QKV_OFF       32768LL
#define DF_Q8S_KV_OFF        163840LL
#define DF_Q8S_O_OFF         196608LL
#define DF_Q8S_MC_OFF        327680LL
#define DF_Q8S_GU_OFF        360448LL
#define DF_Q8S_DN_OFF        1146880LL
#define DF_Q8S_TOTAL_BLKS    (DF_Q8S_FC_BLKS + 5LL * DF_Q8S_LAYER_STRIDE)

/* Packed DFlash2 BF16 small-weight u16 offsets */
#define DF_BF16_HNORM_OFF    0
#define DF_BF16_NORM_OFF     2048
#define DF_BF16_LN_BASE      4096
#define DF_BF16_LN_STRIDE    4608
#define DF_BF16_BASEK_OFF    27136
#define DF_BF16_MASK_OFF     109056
#define DF_BF16_SELPROJ_OFF  111104
#define DF_BF16_TOTAL_U16    635392

typedef enum {
    Q4K_DEQUANT_ROW = 0,
    Q4K_EMBED_HC_INIT,
    Q4K_MMVQ,
    Q4K_MMVQ_1R,
    Q4K_MMVQ_NB8,
    Q4K_HC_NORM,
    Q4K_HC_SILU_SPLIT,
    Q4K_HC_MIX_GATE,
    Q4K_HC_COMBINE,
    Q4K_PLE_GATE,
    Q4K_PLE_CONV_RESIDUAL,
    Q4K_GDN_CONV_SILU,
    Q4K_GDN_L2NORM,
    Q4K_GDN_RECURRENCE,
    Q4K_ATTN_PREP_QKV,
    Q4K_QSA_STORE_K,
    Q4K_QSA_POOL_BLOCKS,
    Q4K_QSA_PREP_Q,
    Q4K_QSA_SCORE_BLOCKS,
    Q4K_QSA_SELECT_TOPK,
    Q4K_ATTN_GQA_SK,
    Q4K_ATTN_SK_REDUCE,
    Q4K_MOE_ROUTER,
    Q4K_MOE_UP_GATE,
    Q4K_MOE_DOWN_ACCUM,
    Q4K_SWIGLU_MUL,
    Q4K_MTP_CONCAT_EH,
    Q4K_COPY_F32,
    Q4K_ARGMAX_S1,
    Q4K_ARGMAX_S2,
    Q4K_QUANT_ANY_Q8S,
    Q4K_QUANT_ROWS_Q8S,
    Q4K_PACK_ROUTER_BF16,
    Q4K_PROJ_Q8S,
    Q4K_PROJ_BF16_U32,
    Q4K_HC_COMBINE_NORM,
    Q4K_HC_UP_MIX_Q8S,
    Q4K_GDN_CONV_L2,
    Q4K_SHEXP_GU,
    Q4K_MOE_ROUTE_1,
    Q4K_MOE_ROUTE_NB,
    Q4K_MOE_GU_DEDUP,
    Q4K_MOE_DN_DEDUP,
    Q4K_MOE_HC_COMBINE,
    Q4K_MTP_EH_PREP,
    Q4K_MTP_COMMIT_STATE,
    Q4K_ARGMAX_CONF_S1,
    Q4K_ARGMAX_CONF_S2,
    Q4K_APPLY_PENALTIES,
    Q4K_RESTORE_PENALTIES,
    Q4K_TOPK64_S1,
    Q4K_TOPK64_S2,
    Q4K_QUANT_Q8_1,
    Q4K_DP4A_Q8S,
    Q4K_HC_UP_MIX_DP4A,
    Q4K_DP4A_Q8_0,
    Q4K_DP4A_Q6_K,
    Q4K_DP4A_Q5_K,
    Q4K_DP4A_Q4_K,
    Q4K_DP4A_Q4_0,
    Q4K_DP4A_IQ4_XS,
    Q4K_DP4A_IQ4_NL,
    Q4K_SHEXP_GU_Q8_0_DP4A,
    Q4K_SHEXP_GU_Q4_DP4A,
    Q4K_MOE_GU_IQ2_XS_DP4A,
    Q4K_MOE_GU_IQ2_S_DP4A,
    Q4K_MOE_GU_IQ3_XXS_DP4A,
    Q4K_MOE_GU_Q4_DP4A,
    Q4K_MOE_DN_IQ2_S_DP4A,
    Q4K_MOE_DN_IQ3_XXS_DP4A,
    Q4K_MOE_DN_IQ2_XS_DP4A,
    Q4K_MOE_DN_Q4_DP4A,
    Q4K_HC_COMBINE_NORM_Q8,
    Q4K_MOE_HC_COMBINE_NORM,
    Q4K_F32_TO_BF16_VEC,
    Q4K_BF16_TO_F32_VEC,
    Q4K_GDN_STEP_T,
    Q4K_GDN_RMSNORM_GATE_Q8,
    Q4K_GDN_APPLY_RANK1,
    Q4K_DRAFT_STEP_PREP,
    Q4K_ARGMAX_CONF_S2_STOP,
    Q4K_PACK_BF16_U32,
    Q4K_MMA_BF16_Q4K,
    Q4K_MMA_BF16_Q6K,
    Q4K_MMA_BF16_Q8_0,
    Q4K_MMA_BF16_Q8S,
    Q4K_MMA_BF16_U32,
    Q4K_MMA_BF16_ANY,
    Q4K_MOE_ROUTE_BATCH,
    Q4K_MOE_HIST,
    Q4K_MOE_SCAN,
    Q4K_MOE_PLACE,
    Q4K_MOE_GU_MMA,
    Q4K_MOE_DN_MMA,
    Q4K_QSA_SCORE_BLOCKS_NB16,
    Q4K_QSA_UNION4,
    Q4K_QSA_FLASH_TILE4,
    Q4K_COPY_U16,
    Q4K_COPY_S32,
    Q4K_DP4A_Q4S4,
    Q4K_DP4A_Q4S4_1,
    Q4K_SHEXP_GU_Q4S4_DP4A,
    Q4K_MMA_BF16_Q4S4,
    Q4K_HC_COMBINE_NORM_DOWN_Q8S,
    Q4K_MOE_HC_COMBINE_NORM_DOWN_Q8S,
    Q4K_HC_UP_MIX_256,
    Q4K_QUANT_HC_UP_T_Q8S,
    Q4K_HC_UP_MIX_T_DP4A,
    Q4K_HC_MIX_GATE_T,
    Q4K_DP4A_Q4S4_GR_WRITE,
    Q4K_MOE_ROUTER_Q8S,
    Q4K_MOE_DN_COMBINE_IQ2_S,
    Q4K_MOE_DN_COMBINE_IQ3_XXS,
    Q4K_GDN_FUSED_1,
    Q4K_QSA_QKV_Q4S4,
    Q4K_HC_NORM_Q8_512,
    Q4K_MOE_ROUTE_FAST,
    Q4K_HC_UP_MIX_T_1,
    Q4K_MOE_DN_COMBINE_1_IQ2_S,
    Q4K_MOE_DN_COMBINE_1_IQ3_XXS,
    Q4K_MOE_GU_1_IQ2_S_DP4A,
    Q4K_REPACK_ROWS_Q4S4,
    Q4K_DP4A_Q4S4_DVOCAB_1,
    Q4K_HC_UP_MIX_T_128,
    Q4K_QUANT_Q8_2048,
    Q4K_MOE_HC_COMBINE_RING,
    Q4K_DP4A_Q4S4_MR8,
    Q4K_GDN_WY_PREP64,
    Q4K_GDN_WY_APPLY64,
    Q4K_GDN_WY_APPLY64_MMA,
    Q4K_GDN_SCAN_WARP4,
    Q4K_MOE_LORA_A,
    Q4K_MOE_LORA_B,
    Q4K_MOE_LORA_B_DOWN,
    Q4K_MOE_UP_GATE_LORA,
    Q4K_DF_MMA_Q8S_B8,
    Q4K_DF_MMA_Q4S4_B8,
    Q4K_DF_CAPTURE_TAP,
    Q4K_DF_RMSNORM_BF16,
    Q4K_DF_CTX_KV_WRITE,
    Q4K_DF_EMBED_BLOCK,
    Q4K_DF_CONV_PREPARE,
    Q4K_DF_CONV_FINISH_NORM,
    Q4K_DF_SWIGLU_BF16,
    Q4K_DF_QK_NORM_ROPE,
    Q4K_DF_SWA_SPLIT,
    Q4K_DF_SWA_MERGE,
    Q4K_DF_TOPK16_S1,
    Q4K_DF_TOPK16_S2,
    Q4K_DF_SELECT_CANDS,
    Q4K_QUANT_ROWS_Q4S4,
    Q4K_PLE_GATHER_DEQUANT,
    Q4K_DP4A_Q8S_GR_WRITE,
    Q4K_SHEXP_GU_Q8S_DP4A,
    Q4K_MOE_GU_ANY_DP4A,
    Q4K_MOE_DN_ANY_DP4A,
    Q4K_MOE_DN_COMBINE_1_ANY,
    Q4K_HC_SUBLAYER_COOP_1,
    Q4K_HC_GDN_COOP_1,
    Q4K_HC_QSA_PREP_COOP_1,
    Q4K_HC_MOE_COOP_1,
    Q4K_SGMV_LORA_RANK32_A,
    Q4K_SGMV_LORA_RANK32_B,
    Q4K_FP8_QUANT_WEIGHTS_ROWS,
    Q4K_FP8_QUANT_ACT_128,
    Q4K_SM90_FP8_GEMM_128,
    Q4K_SM90_FP8_GEMM_32,
    Q4K_SM90_FP8_GEMV_SMALL,
    Q4K_SM90_FP8_MOE_GU,
    Q4K_SM90_FP8_MOE_DN,
    Q4K_SM90_FP8_MOE_GU_SMALL,
    Q4K_SM90_FP8_MOE_DN_SMALL,
    Q4K_SM90_FA3_QSA,
    Q4K_NVFP4_QUANT_WEIGHTS_ROWS,
    Q4K_NVFP4_QUANT_ACT_16,
    Q4K_MXFP8_QUANT_WEIGHTS_ROWS,
    Q4K_MXFP8_QUANT_ACT_32,
    Q4K_SM120_NVFP4_GEMM_64,
    Q4K_SM120_NVFP4_GEMM_16,
    Q4K_SM120_NVFP4_GEMV_SMALL,
    Q4K_SM120_MXFP8_GEMM_32,
    Q4K_SM120_MXFP8_GEMV_SMALL,
    Q4K_SM120_NVFP4_MOE_GU,
    Q4K_SM120_NVFP4_MOE_DN,
    Q4K_SM120_NVFP4_MOE_GU_SMALL,
    Q4K_SM120_NVFP4_MOE_DN_SMALL,
    Q4K_SM120_FA4_QSA,
    Q4K_WB_MOE_DEDUP_512,
    Q4K_WB_MOE_GU_FP8,
    Q4K_WB_MOE_DN_FP8,
    Q4K_SCALE_COLS_F32,
    Q4K_PLE_CONV_BATCHED,
    Q4K_GDN_CONV_L2_BATCHED,
    Q4K_GDN_STEP_BATCHED_BF16,
    Q4K_ATTN_PREP_QKV_BATCHED,
    Q4K_QSA_STORE_POOL_BATCHED,
    Q4K_QSA_PAGED_DECODE_BATCHED,
    Q4K_SPEC_REJECT_S1,
    Q4K_SPEC_REJECT_S2,
    Q4K_COUNT
} Q4KId;

static const char *const g_q4_knames[Q4K_COUNT] = {
    "q4_dequant_row",
    "q4_embed_hc_init",
    "q4_mmvq",
    "q4_mmvq_1r",
    "q4_mmvq_nb8",
    "q4_hc_norm",
    "q4_hc_silu_split",
    "q4_hc_mix_gate",
    "q4_hc_combine",
    "q4_ple_gate",
    "q4_ple_conv_residual",
    "q4_gdn_conv_silu",
    "q4_gdn_l2norm",
    "q4_gdn_recurrence",
    "q4_attn_prep_qkv",
    "q4_qsa_store_k",
    "q4_qsa_pool_blocks",
    "q4_qsa_prep_q",
    "q4_qsa_score_blocks",
    "q4_qsa_select_topk",
    "q4_attn_gqa_sk",
    "q4_attn_sk_reduce",
    "q4_moe_router",
    "q4_moe_up_gate",
    "q4_moe_down_accum",
    "q4_swiglu_mul",
    "q4_mtp_concat_eh",
    "q4_copy_f32",
    "q4_argmax_s1",
    "q4_argmax_s2",
    "q4_quantize_any_to_q8s",
    "q4_quantize_rows_to_q8s",
    "q4_pack_merged_router_bf16",
    "q4_proj_q8s",
    "q4_proj_bf16_u32",
    "q4_hc_combine_norm",
    "q4_hc_up_mix_q8s",
    "q4_gdn_conv_l2",
    "q4_shexp_gu",
    "q4_moe_route_1",
    "q4_moe_route_nb",
    "q4_moe_gu_dedup",
    "q4_moe_dn_dedup",
    "q4_moe_hc_combine",
    "q4_mtp_eh_prep",
    "q4_mtp_commit_state",
    "q4_argmax_conf_s1",
    "q4_argmax_conf_s2",
    "q4_apply_penalties",
    "q4_restore_penalties",
    "q4_topk64_s1",
    "q4_topk64_s2",
    "q4_quantize_q8_1",
    "q4_dp4a_q8s",
    "q4_hc_up_mix_dp4a",
    "q4_dp4a_q8_0",
    "q4_dp4a_q6_k",
    "q4_dp4a_q5_k",
    "q4_dp4a_q4_k",
    "q4_dp4a_q4_0",
    "q4_dp4a_iq4_xs",
    "q4_dp4a_iq4_nl",
    "q4_shexp_gu_q8_0_dp4a",
    "q4_shexp_gu_q4_dp4a",
    "q4_moe_gu_iq2_xs_dp4a",
    "q4_moe_gu_iq2_s_dp4a",
    "q4_moe_gu_iq3_xxs_dp4a",
    "q4_moe_gu_q4_dp4a",
    "q4_moe_dn_iq2_s_dp4a",
    "q4_moe_dn_iq3_xxs_dp4a",
    "q4_moe_dn_iq2_xs_dp4a",
    "q4_moe_dn_q4_dp4a",
    "q4_hc_combine_norm_q8",
    "q4_moe_hc_combine_norm",
    "q4_f32_to_bf16_vec",
    "q4_bf16_to_f32_vec",
    "q4_gdn_step_t",
    "q4_gdn_rmsnorm_gate_q8",
    "q4_gdn_apply_rank1",
    "q4_draft_step_prep",
    "q4_argmax_conf_s2_stop",
    "q4_pack_bf16_u32",
    "q4_mma_bf16_q4k",
    "q4_mma_bf16_q6k",
    "q4_mma_bf16_q8_0",
    "q4_mma_bf16_q8s",
    "q4_mma_bf16_u32",
    "q4_mma_bf16_any",
    "q4_moe_route_batch",
    "q4_moe_hist",
    "q4_moe_scan",
    "q4_moe_place",
    "q4_moe_gu_mma",
    "q4_moe_dn_mma",
    "q4_qsa_score_blocks_nb16",
    "q4_qsa_union4",
    "q4_qsa_flash_tile4",
    "q4_copy_u16",
    "q4_copy_s32",
    "q4_dp4a_q4s4",
    "q4_dp4a_q4s4_1",
    "q4_shexp_gu_q4s4_dp4a",
    "q4_mma_bf16_q4s4",
    "q4_hc_combine_norm_down_q8s",
    "q4_moe_hc_combine_norm_down_q8s",
    "q4_hc_up_mix_256",
    "q4_quantize_hc_up_t_q8s",
    "q4_hc_up_mix_t_dp4a",
    "q4_hc_mix_gate_t",
    "q4_dp4a_q4s4_gr_write",
    "q4_moe_router_q8s",
    "q4_moe_dn_combine_iq2_s",
    "q4_moe_dn_combine_iq3_xxs",
    "q4_gdn_fused_1",
    "q4_qsa_qkv_q4s4",
    "q4_hc_norm_q8_512",
    "q4_moe_route_fast",
    "q4_hc_up_mix_t_1",
    "q4_moe_dn_combine_1_iq2_s",
    "q4_moe_dn_combine_1_iq3_xxs",
    "q4_moe_gu_1_iq2_s_dp4a",
    "q4_repack_rows_q4s4",
    "q4_dp4a_q4s4_dvocab_1",
    "q4_hc_up_mix_t_128",
    "q4_quantize_q8_2048",
    "q4_moe_hc_combine_ring",
    "q4_dp4a_q4s4_mr8",
    "q4_gdn_wy_prep64",
    "q4_gdn_wy_apply64",
    "q4_gdn_wy_apply64_mma",
    "q4_gdn_scan_warp4",
    "q4_moe_lora_a",
    "q4_moe_lora_b",
    "q4_moe_lora_b_down",
    "q4_moe_up_gate_lora",
    "q4_df_mma_q8s_b8",
    "q4_df_mma_q4s4_b8",
    "q4_df_capture_tap",
    "q4_df_rmsnorm_f32_bf16",
    "q4_df_ctx_kv_write",
    "q4_df_embed_block",
    "q4_df_conv_prepare",
    "q4_df_conv_finish_rmsnorm",
    "q4_df_swiglu_bf16",
    "q4_df_qk_norm_rope",
    "q4_df_swa_split",
    "q4_df_swa_merge",
    "q4_df_topk16_s1",
    "q4_df_topk16_s2",
    "q4_df_select_candidates",
    "q4_quant_rows_q4s4",
    "q4_ple_gather_dequant",
    "q4_dp4a_q8s_gr_write",
    "q4_shexp_gu_q8s_dp4a",
    "q4_moe_gu_any_dp4a",
    "q4_moe_dn_any_dp4a",
    "q4_moe_dn_combine_1_any",
    "q4_hc_sublayer_coop_1",
    "q4_hc_gdn_coop_1",
    "q4_hc_qsa_prep_coop_1",
    "q4_hc_moe_coop_1",
    "q4_sgmv_lora_rank32_a",
    "q4_sgmv_lora_rank32_b",
    "q4_fp8_quantize_weights_rows",
    "q4_fp8_quantize_act_128",
    "q4_sm90_fp8_gemm_dense_128",
    "q4_sm90_fp8_gemm_dense_32",
    "q4_sm90_fp8_gemv_small",
    "q4_sm90_fp8_moe_gu",
    "q4_sm90_fp8_moe_dn",
    "q4_sm90_fp8_moe_gu_small",
    "q4_sm90_fp8_moe_dn_small",
    "q4_sm90_fa3_qsa",
    "q4_nvfp4_quantize_weights_rows",
    "q4_nvfp4_quantize_act_16",
    "q4_mxfp8_quantize_weights_rows",
    "q4_mxfp8_quantize_act_32",
    "q4_sm120_nvfp4_gemm_64",
    "q4_sm120_nvfp4_gemm_16",
    "q4_sm120_nvfp4_gemv_small",
    "q4_sm120_mxfp8_gemm_32",
    "q4_sm120_mxfp8_gemv_small",
    "q4_sm120_nvfp4_moe_gu",
    "q4_sm120_nvfp4_moe_dn",
    "q4_sm120_nvfp4_moe_gu_small",
    "q4_sm120_nvfp4_moe_dn_small",
    "q4_sm120_fa4_qsa",
    "ps_wb_moe_dedup_512",
    "ps_wb_moe_gu_fp8",
    "ps_wb_moe_dn_fp8",
    "q4_scale_cols_f32",
    "q4_ple_conv_batched",
    "q4_gdn_conv_l2_batched",
    "q4_gdn_step_batched_bf16",
    "q4_attn_prep_qkv_batched",
    "q4_qsa_store_pool_batched",
    "q4_qsa_paged_decode_batched",
    "q4_spec_reject_s1",
    "q4_spec_reject_s2"
};

/* Group thread count (>1 => pc_launch_groups; 0 => pc_launch with 256-thread blocks). */
static const int g_q4_kthreads[Q4K_COUNT] = {
    0,   /* q4_dequant_row */
    0,   /* q4_embed_hc_init */
    128, /* q4_mmvq */
    128, /* q4_mmvq_1r */
    128, /* q4_mmvq_nb8 */
    256, /* q4_hc_norm */
    0,   /* q4_hc_silu_split */
    0,   /* q4_hc_mix_gate */
    0,   /* q4_hc_combine */
    256, /* q4_ple_gate */
    0,   /* q4_ple_conv_residual */
    0,   /* q4_gdn_conv_silu */
    128, /* q4_gdn_l2norm */
    128, /* q4_gdn_recurrence */
    256, /* q4_attn_prep_qkv */
    0,   /* q4_qsa_store_k */
    128, /* q4_qsa_pool_blocks */
    128, /* q4_qsa_prep_q */
    128, /* q4_qsa_score_blocks */
    256, /* q4_qsa_select_topk */
    32,  /* q4_attn_gqa_sk */
    256, /* q4_attn_sk_reduce */
    256, /* q4_moe_router */
    128, /* q4_moe_up_gate */
    128, /* q4_moe_down_accum */
    0,   /* q4_swiglu_mul */
    0,   /* q4_mtp_concat_eh */
    0,   /* q4_copy_f32 */
    256, /* q4_argmax_s1 */
    256, /* q4_argmax_s2 */
    0,   /* q4_quantize_any_to_q8s */
    0,   /* q4_quantize_rows_to_q8s */
    0,   /* q4_pack_merged_router_bf16 */
    128, /* q4_proj_q8s */
    128, /* q4_proj_bf16_u32 */
    256, /* q4_hc_combine_norm */
    128, /* q4_hc_up_mix_q8s */
    32,  /* q4_gdn_conv_l2 */
    128, /* q4_shexp_gu */
    32,  /* q4_moe_route_1 */
    256, /* q4_moe_route_nb */
    128, /* q4_moe_gu_dedup */
    128, /* q4_moe_dn_dedup */
    256, /* q4_moe_hc_combine */
    256, /* q4_mtp_eh_prep */
    256, /* q4_mtp_commit_state */
    256, /* q4_argmax_conf_s1 */
    256, /* q4_argmax_conf_s2 */
    0,   /* q4_apply_penalties */
    0,   /* q4_restore_penalties */
    256, /* q4_topk64_s1 */
    256, /* q4_topk64_s2 */
    128, /* q4_quantize_q8_1 */
    128, /* q4_dp4a_q8s */
    1024, /* q4_hc_up_mix_dp4a */
    128, /* q4_dp4a_q8_0 */
    128, /* q4_dp4a_q6_k */
    128, /* q4_dp4a_q5_k */
    128, /* q4_dp4a_q4_k */
    128, /* q4_dp4a_q4_0 */
    128, /* q4_dp4a_iq4_xs */
    128, /* q4_dp4a_iq4_nl */
    256, /* q4_shexp_gu_q8_0_dp4a */
    256, /* q4_shexp_gu_q4_dp4a */
    512, /* q4_moe_gu_iq2_xs_dp4a */
    512, /* q4_moe_gu_iq2_s_dp4a */
    512, /* q4_moe_gu_iq3_xxs_dp4a */
    256, /* q4_moe_gu_q4_dp4a */
    256, /* q4_moe_dn_iq2_s_dp4a */
    256, /* q4_moe_dn_iq3_xxs_dp4a */
    256, /* q4_moe_dn_iq2_xs_dp4a */
    256, /* q4_moe_dn_q4_dp4a */
    256, /* q4_hc_combine_norm_q8 */
    256, /* q4_moe_hc_combine_norm */
    0,   /* q4_f32_to_bf16_vec */
    0,   /* q4_bf16_to_f32_vec */
    256, /* q4_gdn_step_t */
    128, /* q4_gdn_rmsnorm_gate_q8 */
    256, /* q4_gdn_apply_rank1 */
    256, /* q4_draft_step_prep */
    256, /* q4_argmax_conf_s2_stop */
    0,   /* q4_pack_bf16_u32 */
    128, /* q4_mma_bf16_q4k */
    128, /* q4_mma_bf16_q6k */
    128, /* q4_mma_bf16_q8_0 */
    128, /* q4_mma_bf16_q8s */
    128, /* q4_mma_bf16_u32 */
    128, /* q4_mma_bf16_any */
    256, /* q4_moe_route_batch */
    256, /* q4_moe_hist */
    256, /* q4_moe_scan */
    256, /* q4_moe_place */
    128, /* q4_moe_gu_mma */
    128, /* q4_moe_dn_mma */
    128, /* q4_qsa_score_blocks_nb16 */
    256, /* q4_qsa_union4 */
    256, /* q4_qsa_flash_tile4 */
    0,   /* q4_copy_u16 */
    0,   /* q4_copy_s32 */
    128, /* q4_dp4a_q4s4 */
    64,  /* q4_dp4a_q4s4_1 */
    512, /* q4_shexp_gu_q4s4_dp4a */
    128, /* q4_mma_bf16_q4s4 */
    256, /* q4_hc_combine_norm_down_q8s */
    256, /* q4_moe_hc_combine_norm_down_q8s */
    256, /* q4_hc_up_mix_256 */
    0,   /* q4_quantize_hc_up_t_q8s */
    512, /* q4_hc_up_mix_t_dp4a */
    0,   /* q4_hc_mix_gate_t */
    64,  /* q4_dp4a_q4s4_gr_write */
    256, /* q4_moe_router_q8s */
    256, /* q4_moe_dn_combine_iq2_s */
    256, /* q4_moe_dn_combine_iq3_xxs */
    256, /* q4_gdn_fused_1 */
    64,  /* q4_qsa_qkv_q4s4 */
    512, /* q4_hc_norm_q8_512 */
    256, /* q4_moe_route_fast */
    1024, /* q4_hc_up_mix_t_1 */
    256, /* q4_moe_dn_combine_1_iq2_s */
    256, /* q4_moe_dn_combine_1_iq3_xxs */
    512, /* q4_moe_gu_1_iq2_s_dp4a */
    32,  /* q4_repack_rows_q4s4 */
    64,  /* q4_dp4a_q4s4_dvocab_1 */
    128, /* q4_hc_up_mix_t_128 */
    512, /* q4_quantize_q8_2048 */
    256, /* q4_moe_hc_combine_ring */
    128, /* q4_dp4a_q4s4_mr8 */
    128, /* q4_gdn_wy_prep64 */
    128, /* q4_gdn_wy_apply64 */
    256, /* q4_gdn_wy_apply64_mma */
    128, /* q4_gdn_scan_warp4 */
    32,  /* q4_moe_lora_a */
    0,   /* q4_moe_lora_b */
    0,   /* q4_moe_lora_b_down */
    128, /* q4_moe_up_gate_lora */
    128, /* q4_df_mma_q8s_b8 */
    128, /* q4_df_mma_q4s4_b8 */
    256, /* q4_df_capture_tap */
    256, /* q4_df_rmsnorm_f32_bf16 */
    64,  /* q4_df_ctx_kv_write */
    256, /* q4_df_embed_block */
    256, /* q4_df_conv_prepare */
    256, /* q4_df_conv_finish_rmsnorm */
    256, /* q4_df_swiglu_bf16 */
    64,  /* q4_df_qk_norm_rope */
    256, /* q4_df_swa_split */
    32,  /* q4_df_swa_merge */
    256, /* q4_df_topk16_s1 */
    256, /* q4_df_topk16_s2 */
    256, /* q4_df_select_candidates */
    32,  /* q4_quant_rows_q4s4 */
    32,  /* q4_ple_gather_dequant */
    128, /* q4_dp4a_q8s_gr_write */
    256, /* q4_shexp_gu_q8s_dp4a */
    256, /* q4_moe_gu_any_dp4a */
    256, /* q4_moe_dn_any_dp4a */
    256, /* q4_moe_dn_combine_1_any */
    256, /* q4_hc_sublayer_coop_1 */
    256, /* q4_hc_gdn_coop_1 */
    256, /* q4_hc_qsa_prep_coop_1 */
    256, /* q4_hc_moe_coop_1 */
    128, /* q4_sgmv_lora_rank32_a */
    128, /* q4_sgmv_lora_rank32_b */
    128, /* q4_fp8_quantize_weights_rows */
    128, /* q4_fp8_quantize_act_128 */
    128, /* q4_sm90_fp8_gemm_dense_128 */
    128, /* q4_sm90_fp8_gemm_dense_32 */
    128, /* q4_sm90_fp8_gemv_small */
    128, /* q4_sm90_fp8_moe_gu */
    128, /* q4_sm90_fp8_moe_dn */
    256, /* q4_sm90_fp8_moe_gu_small */
    256, /* q4_sm90_fp8_moe_dn_small */
    256, /* q4_sm90_fa3_qsa */
    64,  /* q4_nvfp4_quantize_weights_rows */
    128, /* q4_nvfp4_quantize_act_16 */
    128, /* q4_mxfp8_quantize_weights_rows */
    128, /* q4_mxfp8_quantize_act_32 */
    128, /* q4_sm120_nvfp4_gemm_64 */
    128, /* q4_sm120_nvfp4_gemm_16 */
    128, /* q4_sm120_nvfp4_gemv_small */
    256, /* q4_sm120_mxfp8_gemm_32 */
    128, /* q4_sm120_mxfp8_gemv_small */
    128, /* q4_sm120_nvfp4_moe_gu */
    128, /* q4_sm120_nvfp4_moe_dn */
    256, /* q4_sm120_nvfp4_moe_gu_small */
    256, /* q4_sm120_nvfp4_moe_dn_small */
    256, /* q4_sm120_fa4_qsa */
    256, /* ps_wb_moe_dedup_512 */
    128, /* ps_wb_moe_gu_fp8 */
    128, /* ps_wb_moe_dn_fp8 */
    128, /* q4_scale_cols_f32 */
    128, /* q4_ple_conv_batched */
    32,  /* q4_gdn_conv_l2_batched */
    128, /* q4_gdn_step_batched_bf16 */
    256, /* q4_attn_prep_qkv_batched */
    128, /* q4_qsa_store_pool_batched */
    256, /* q4_qsa_paged_decode_batched */
    256, /* q4_spec_reject_s1 */
    256  /* q4_spec_reject_s2 */
};

typedef struct {
    PcBuffer       dev;          /* 0 when host_offloaded == 1 or repacked to Q8S */
    const uint8_t *host_ptr;     /* Direct pointer into GGUF mmap */
    uint64_t       nbytes;
    int64_t        u16_count;
    uint32_t       qtype;
    int64_t        cols;
    int64_t        rows;
    int64_t        depth;        /* n_expert for 3D MoE tensors, else 1 */
    int64_t        row_bytes;
    int            present;
    int            aliased;      /* 1 if dev aliases another Q4GpuTensor (do not double-free) */
    int            host_offload; /* 1 if kept zero-copy mmap'd on host for hybrid VRAM offload */
    int            is_q8s;       /* 1 if repacked into s->d_hc_q8s_qs / s->d_hc_q8s_ds */
    int64_t        q8s_blk_off;  /* 32-element block offset inside s->d_hc_q8s_qs / ds */
    int            is_fp8;       /* 1 if repacked into Hopper sm_90a FP8 E4M3FN + 1x128 scales */
    int            fp8_has_tma;  /* 1 if fp8_tmap holds a valid CUtensorMap */
    PcBuffer       fp8_dev;      /* u32 [rows * depth * (cols / 4)] FP8 E4M3FN weights */
    PcBuffer       fp8_scales;   /* f32 [rows * depth * (cols / 128)] 1x128 F32 scales */
    PcBuffer       fp8_tmap;     /* 128-byte aligned device CUtensorMap (2D dense or 3D MoE) */
    int            is_nvfp4;     /* 1 if repacked into Blackwell sm_120a NVFP4 (block-16 E2M1 + UE4M3) */
    PcBuffer       nvfp4_dev;    /* u32 [rows * depth * (cols / 8)] packed E2M1 weights */
    PcBuffer       nvfp4_scales; /* u32 [rows * depth * (cols / 64)] packed UE4M3 block-16 scales */
    float          nvfp4_gscale; /* FP32 global tensor scale */
    int            is_mxfp8;     /* 1 if repacked into Blackwell sm_120a MXFP8 (block-32 E4M3 + UE8M0) */
    PcBuffer       mxfp8_dev;    /* u32 [rows * depth * (cols / 4)] packed E4M3 weights */
    PcBuffer       mxfp8_scales; /* u32 [rows * depth * (cols / 128)] packed UE8M0 block-32 scales */
    int            is_swizzle64b;/* 1 if weights are in RC-06 CU_TENSOR_MAP_SWIZZLE_64B 64x64B tiles */
    int            pre_scaled_inv_hc;/* 1 if BF16 HC down/inject weights are pre-scaled by 1/hc */
    PcBuffer       nvfp4_inv_pqs;/* f32 [cols] 1.0f / pre_quant_scale for STEM-calibrated NVFP4 */
} Q4GpuTensor;

typedef struct {
    int is_recurrent;
    int is_ple;
    int attn_slot; /* 0..9 for trunk QSA layers, 10 for MTP blk.40, -1 otherwise */
    int recr_slot; /* 0..29 for trunk GDN layers, -1 otherwise */

    /* F32 dequantized 1D norms, conv kernels, & SSM vectors (slices in d_f32_arena) */
    PcBuffer hc_attn_norm;
    PcBuffer hc_ffn_norm;
    PcBuffer attn_q_norm;
    PcBuffer attn_k_norm;
    PcBuffer indexer_q_norm;
    PcBuffer indexer_k_norm;
    PcBuffer ssm_conv1d;
    PcBuffer ssm_a;
    PcBuffer ssm_dt_bias;
    PcBuffer ssm_norm;
    PcBuffer ple_norm_key;
    PcBuffer ple_norm_query;
    PcBuffer ple_norm_conv;
    PcBuffer ple_conv1d;
    PcBuffer nextn_enorm;
    PcBuffer nextn_hnorm;
    PcBuffer nextn_hc_head_norm;

    /* Quantized / raw GGUF matrices */
    Q4GpuTensor hc_attn_up;
    Q4GpuTensor hc_attn_down_inject;
    Q4GpuTensor hc_attn_down;
    Q4GpuTensor hc_attn_inject;
    Q4GpuTensor hc_ffn_up;
    Q4GpuTensor hc_ffn_down_inject;
    Q4GpuTensor hc_ffn_down;
    Q4GpuTensor hc_ffn_inject;

    Q4GpuTensor attn_qkv_gate;
    Q4GpuTensor attn_qkv;
    Q4GpuTensor attn_gate;
    Q4GpuTensor ssm_beta_alpha;
    Q4GpuTensor ssm_beta;
    Q4GpuTensor ssm_alpha;
    Q4GpuTensor ssm_out;

    Q4GpuTensor attn_q;
    Q4GpuTensor attn_k;
    Q4GpuTensor attn_v;
    Q4GpuTensor attn_output;
    Q4GpuTensor indexer_q_proj;
    Q4GpuTensor indexer_k_proj;

    Q4GpuTensor ple_key;
    Q4GpuTensor ple_value;

    Q4GpuTensor ffn_gate_inp;
    Q4GpuTensor ffn_gate_exps;
    Q4GpuTensor ffn_up_exps;
    Q4GpuTensor ffn_gate_up_exps;
    Q4GpuTensor ffn_down_exps;
    Q4GpuTensor ffn_gate_inp_shexp;
    Q4GpuTensor ffn_gate_up_shexp;
    Q4GpuTensor ffn_gate_shexp;
    Q4GpuTensor ffn_up_shexp;
    Q4GpuTensor ffn_down_shexp;
    Q4GpuTensor ffn_gate;
    Q4GpuTensor ffn_up;
    Q4GpuTensor ffn_down;

    Q4GpuTensor nextn_eh_proj;
    Q4GpuTensor nextn_hc_head_down;
    Q4GpuTensor nextn_hc_head_up;

    /* Merged [257, 2048] router slice (Q8S in d_hc_q8s or BF16 in d_router_bf16) */
    int         has_merged_router;
    int         has_q8s_router;
    int64_t     router_u32_off;
    int64_t     router_q8s_blk_off;
    int64_t     router_rows;
} Q4CudaLayer;

typedef struct {
    int       valid;
    int       tier;          /* Q4_SNAP_TIER_{NONE,G1,G2_PINNED,G2_HEAP} */
    uint64_t  last_used;
    uint64_t  hit_count;
    int       pos;
    int       mrope_pos;
    int       mtp_pos;
    int       mtp_mrope_pos;
    int       gdn_is_bf16;
    int       kv_mode;
    int32_t  *tokens;
    int32_t   ple_prev[QWEN4_MAX_PLE_NGRAM];
    int       has_kv_backup;
    PcBuffer  d_blob;        /* G1 VRAM packed state + KV blob (when tier == G1) */
    void     *h_blob;        /* G2 host RAM packed state + KV blob (pinned or heap) */
    size_t    blob_bytes;    /* 256-byte aligned total blob size */
    int       has_logits;
    float    *logits;
    uint64_t  salt_id;
    int64_t   expires_at_ms;
    int       request_tier;
    size_t    logits_bytes_alloc;
    int       has_dflash_ring;
    int       dflash_pos;
    int       dflash_min_pos;
} Q4PrefixSnap;

typedef struct {
    struct {
        int32_t ctrl[16];
        float   u_draws[8];
    } in;
    int32_t ctx_ctrl_ring[256][8];
    struct {
        int32_t drafts[8];
        int32_t verify_batch[8];
        int32_t dist_ids[112];
        float   dist_probs[112];
    } out;
} Q4DFlashPinned;

typedef struct {
    int      active;
    int      n_tokens;
    int      has_shexp;
    int      scale_is_prob;
    int      save_ring_hc;
    PcBuffer d_sh_out;
    uint64_t sh_boff;
    PcBuffer d_inj_ffn;
    PcBuffer d_res_cur;
} Q4PendMoeComb;

struct Qwen4Session {
    Qwen4GGUF          gguf;
    Qwen4Tokenizer     tok;
    int                tok_ready;
    Qwen4VisionEncoder vision;
    int                vision_ready;
    Qwen4EngineBudget  budget;
    uint64_t           allocated_gpu_bytes;
    PcDeviceInfo       dev_info;
    PcModule          module;
    PcKernel          kernels[Q4K_COUNT];
    PcStream          stream;
    PcStream          active_stream;
    PcStream          aux_stream;
    PcEvent           aux_fork_ev;
    PcEvent           aux_join_ev;
    PcStream          ple_stream;
    PcEvent           ple_event;
    PcStream          slot_streams[Q4_SLOT_STREAMS];
    PcEvent           slot_join_ev[Q4_SLOT_STREAMS];

    int               max_ctx;
    int               kv_cap;
    int               layer_start;
    int               layer_end;
    int               kv_mode; /* 0 = FP16 (QWEN4_KV_BF16=1), 1 = kv_q8 (default), 2 = Hadamard q4_0 */
    int               trunk_has_tree;
    int32_t           trunk_parent_slots[Q4_VERIFY_SLOTS];
    PcBuffer          d_tree_masks;    /* u32 [16] QSA/GDN tree ancestor bitmasks */
    PcBuffer          d_parent_slots;  /* s32 [16] GDN/PLE tree parent slot indices */
    PcBuffer          d_union_blocks;  /* u32 [(Q4_MAX_BATCH / 4 + 2) * Q4_UNION_STRIDE] */
    PcBuffer          d_union_counts;  /* s32 [Q4_MAX_BATCH / 4 + 4] */
    int               draft_k_default;
    int               disable_qsa;
    int               mtp_loaded;
    int               mmproj_loaded;
    int               n_attn_trunk;
    int               n_recr_trunk;
    int               n_attn_all; /* n_attn_trunk + (mtp_loaded ? 1 : 0) */
    int               offloaded_moe_layers;

    int               pos;
    int               mrope_pos;
    int               mtp_pos;
    int               mtp_mrope_pos;
    int32_t           ple_prev[QWEN4_MAX_PLE_NGRAM];
    int32_t          *live_tokens;
    int               live_len;
    int               capture_debug_qsa; /* 1 ONLY on final chunk of multi-token prefill for --qsa-parity-test */
    PcBuffer          d_debug_qsa_cur;   /* [n_attn_trunk * n_embd] last token input per QSA slot */
    float            *debug_kpool_f32;   /* Host FP32 conversion scratch for qwen4_debug_qsa_kpool */
    uint16_t         *debug_kpool_u16;   /* Host FP16 download scratch for qwen4_debug_qsa_kpool */
    float             debug_iqn_f32[128]; /* Host FP32 norm scratch for --safetensors-bundle --qsa-parity-test */

    /* Lookup tables & F32 1D weight arena on GPU */
    PcBuffer          d_grids;
    PcBuffer          d_f32_arena;
    size_t            f32_arena_bytes;
    PcBuffer          output_hc_norm;

    /* Root trunk GPU weights (vision runs on CPU; zero dead mmproj GPU allocation!) */
    struct Q4SharedGpuWeights *shared_weights;
    Q4GpuTensor       tok_embd;
    Q4GpuTensor       output;
    Q4GpuTensor       output_hc_down;
    Q4GpuTensor       output_hc_up;
    Q4CudaLayer       layers[QWEN4_MAX_LAYERS];

    /* Pre-packed Turbo GPU weights: Merged BF16 Routers + Q8S HC + 40,960-row Q8S dvocab */
    PcBuffer          d_router_bf16;      /* u32 [(257 * 2048 / 2) * n_rt] */
    int64_t           router_u32_count;
    PcBuffer          d_hc_q8s_qs;        /* u32 [tot_hc_blks * 8] */
    PcBuffer          d_hc_q8s_ds;        /* u16 [tot_hc_blks] */
    int64_t           hc_q8s_blocks;
    int               mtp_dvocab_ready;
    PcBuffer          d_mtp_dvocab_qs;    /* u32 [Q4_DVOCAB_SIZE * (n_embd / 32) * 8] */
    PcBuffer          d_mtp_dvocab_ds;    /* u16 [Q4_DVOCAB_SIZE * (n_embd / 32)] */
    PcBuffer          d_dvocab_ids;       /* u32 [Q4_DVOCAB_SIZE] */
    uint32_t         *h_dvocab_ids;       /* Host [Q4_DVOCAB_SIZE] */
    int32_t          *dvocab_rev;         /* Host [n_vocab] -> 0..Q4_DVOCAB_SIZE-1 or -1 */

    /* Hybrid MoE host-to-GPU staging buffers (allocated ONLY when offloaded_moe_layers > 0) */
    PcBuffer          d_exp_stage_gu;     /* Active-expert gate / gate_up stage for T <= 4 */
    PcBuffer          d_exp_stage_up;     /* Active-expert up stage for T <= 4 */
    PcBuffer          d_exp_stage_down;   /* Active-expert down stage for T <= 4 */
    PcBuffer          d_exp_remap_ids;    /* [4 * 8] int32 remapped slot indices 0..8T-1 */
    uint8_t          *h_exp_stage_pinned; /* Pinned bounce buffer for active-expert gather */
    size_t            exp_stage_cap_bytes;
    int32_t          *h_exp_ids_pinned;   /* [Q4_MAX_BATCH * 32] pinned router IDs */
    PcBuffer          d_moe_full_stage;   /* Single-matrix full MoE stage for T > 4 prefill */
    size_t            moe_full_stage_bytes;

    /* Zero-VRAM Layer-1 PLE host-pinned buffer + optional GPU-resident PLE table (`>= 48 GB` VRAM) */
    float            *ple_host_pinned;    /* [Q4_MAX_BATCH * n_embd] pinned host floats */
    PcBuffer          d_ple_emb;          /* [Q4_MAX_BATCH * n_embd] device floats */
    Q4GpuTensor       ple_table_gpu;      /* Optional GPU-resident `per_layer_tok_embd` (eliminating SEV+CC H2D bounces) */
    PcBuffer          d_ple_row_ids;      /* int32 [B * QWEN4_MAX_PLE_HEADS] n-gram row indices */
    PcBuffer          d_coop_sync;        /* uint32 [64] GPU-scope epoch barrier words for coop `T=1` mega-kernels */
    int               coop_n_ctas;        /* >0 when single-stream `T=1` cooperative dispatch is active */
    int               coop_ctas_sub;      /* per-kernel max active cooperative CTAs (`<= 512`) */
    int               coop_ctas_gdn;
    int               coop_ctas_qsa;
    int               coop_ctas_moe;

    /* Persistent stateful GPU caches */
    PcBuffer          d_kv_k[QWEN4_MAX_LAYERS];       /* FP16 [max_ctx * n_head_kv * head_dim] per QSA/MTP slot */
    PcBuffer          d_kv_v[QWEN4_MAX_LAYERS];       /* FP16 [max_ctx * n_head_kv * head_dim] */
    PcBuffer          d_idx_k_raw[QWEN4_MAX_LAYERS];  /* FP16 [max_ctx * idx_dim] */
    PcBuffer          d_idx_k_pool[QWEN4_MAX_LAYERS]; /* FP16 [(max_ctx/4 + 1) * idx_dim] */
    PcBuffer          d_cell_pos3d;                   /* int32 [(max_ctx + Q4_MAX_BATCH) * 3] trunk M-RoPE coords */
    PcBuffer          d_mtp_cell_pos3d;               /* int32 [(max_ctx + Q4_MAX_BATCH) * 3] MTP M-RoPE coords */
    PcBuffer          d_gdn_state;                    /* BF16 (default, 30 MiB) or FP32 (QWEN4_GDN_F32=1) [n_recr_trunk * 32 * 128 * 128] */
    int               gdn_use_bf16;                   /* 1 = BF16 persistent state (default), 0 = FP32 */
    int               gdn_rank1_pending_a;            /* 0..Q4_MAX_DRAFT lazy rank-1 outer products pending fold */
    PcBuffer          d_gdn_raw_ho;                   /* FP32 [Q4_MAX_BATCH * 4096] pre-RMSNorm GDN head outputs */
    PcBuffer          d_gdn_rank1_log;                /* FP32 [n_recr_trunk * Q4_MAX_DRAFT * Q4_GDN_RANK1_STRIDE] */
    PcBuffer          d_gdn_conv_hist;                /* FP32 [n_recr_trunk * 8192 * 3] */
    PcBuffer          d_ple_conv_hist;                /* FP32 [8192 * 9] */
    PcBuffer          d_mtp_h_nextn;                  /* FP32 [8192] */

    /* MTP speculative verification ring (`Q4_RING_SLOTS = 6`, `d_ring_gdn_state` eliminated by rank-1 log!) */
    PcBuffer          d_ring_gdn_conv_hist; /* [n_recr_trunk * Q4_RING_SLOTS * 8192 * 3] */
    PcBuffer          d_ring_ple_conv_hist; /* [Q4_RING_SLOTS * 8192 * 9] */
    PcBuffer          d_ring_trunk_hc;      /* [Q4_VERIFY_SLOTS * 8192] */

    /* Scratchpad GPU activations (`Q4_MAX_BATCH = 16` tokens) */
    PcBuffer          d_tok_ids;       /* int32 [Q4_MAX_BATCH] */
    PcBuffer          d_pos3d;         /* int32 [Q4_MAX_BATCH * 3 + 4] (pos3d[3] = dynamic past_len for Graph!) */
    PcBuffer          d_has_mask;      /* uint8 [Q4_MAX_BATCH] */
    PcBuffer          d_overrides;     /* float [Q4_MAX_BATCH * n_embd] */
    PcBuffer          d_inp_embd;      /* float [Q4_MAX_BATCH * n_embd] */
    PcBuffer          d_res_a;         /* float [Q4_MAX_BATCH * hc_dim] */
    PcBuffer          d_res_b;         /* float [Q4_MAX_BATCH * hc_dim] */
    PcBuffer          d_hc_xn;         /* float [Q4_MAX_BATCH * hc_dim] */
    PcBuffer          d_hc_down_buf;   /* float [Q4_MAX_BATCH * (hc_lowrank + hc)] */
    PcBuffer          d_hc_lo;         /* float [Q4_MAX_BATCH * hc_lowrank] */
    PcBuffer          d_hc_inject;     /* float [Q4_MAX_BATCH * hc] */
    PcBuffer          d_hc_inject_b;   /* float [Q4_MAX_BATCH * hc] */
    PcBuffer          d_hc_gate;       /* float [Q4_MAX_BATCH * hc_dim] */
    PcBuffer          d_cur;           /* float [Q4_MAX_BATCH * n_embd] */
    PcBuffer          d_sub_out;       /* float [Q4_MAX_BATCH * n_embd] */

    PcBuffer          d_ple_key_raw;   /* float [Q4_MAX_BATCH * hc_dim] */
    PcBuffer          d_ple_key_norm;  /* float [Q4_MAX_BATCH * hc_dim] */
    PcBuffer          d_ple_q_norm;    /* float [Q4_MAX_BATCH * hc_dim] */
    PcBuffer          d_ple_val;       /* float [Q4_MAX_BATCH * n_embd] */
    PcBuffer          d_ple_gated;     /* float [Q4_MAX_BATCH * hc_dim] */
    PcBuffer          d_ple_conv_in;   /* float [Q4_MAX_BATCH * hc_dim] */

    PcBuffer          d_qkv_buf;       /* float [Q4_MAX_BATCH * 12288] */
    PcBuffer          d_z_buf;         /* float [Q4_MAX_BATCH * 4096] */
    PcBuffer          d_conv_out;      /* float [Q4_MAX_BATCH * 8192] */
    PcBuffer          d_ba_buf;        /* float [Q4_MAX_BATCH * 64] */
    PcBuffer          d_alpha_buf;     /* float [Q4_MAX_BATCH * 32] */
    PcBuffer          d_gdn_out;       /* float [Q4_MAX_BATCH * 4096] */

    PcBuffer          d_attn_k_in;     /* float [Q4_MAX_BATCH * 512] */
    PcBuffer          d_attn_v_in;     /* float [Q4_MAX_BATCH * 512] */
    PcBuffer          d_attn_q;        /* float [Q4_MAX_BATCH * 4096] */
    PcBuffer          d_attn_gate;     /* float [Q4_MAX_BATCH * 4096] */
    PcBuffer          d_idx_k_raw_in;  /* float [Q4_MAX_BATCH * 128] */
    PcBuffer          d_idx_q_raw;     /* float [Q4_MAX_BATCH * 512] */
    PcBuffer          d_idx_q_rot;     /* float [Q4_MAX_BATCH * 512] */
    PcBuffer          d_qsa_scores;    /* float [Q4_MAX_BATCH * score_stride] */
    int               score_stride;
    PcBuffer          d_sel_indices;   /* int32 [Q4_MAX_BATCH * sel_stride] */
    int               sel_stride;
    PcBuffer          d_sel_counts;    /* int32 [Q4_MAX_BATCH] */
    PcBuffer          d_sk_max;        /* float [Q4_MAX_BATCH * 16 * Q4_ATTN_SPLITS] */
    PcBuffer          d_sk_sum;        /* float [Q4_MAX_BATCH * 16 * Q4_ATTN_SPLITS] */
    PcBuffer          d_sk_out;        /* float [Q4_MAX_BATCH * 16 * Q4_ATTN_SPLITS * 256] */
    PcBuffer          d_attn_cur;      /* float [Q4_MAX_BATCH * 4096] */

    PcBuffer          d_moe_logits;    /* float [Q4_MAX_BATCH * 264] */
    PcBuffer          d_moe_ids;       /* int32 [Q4_MAX_BATCH * 32] */
    PcBuffer          d_moe_wts;       /* float [Q4_MAX_BATCH * 32] */
    PcBuffer          d_moe_gather_tok;/* uint32 [Q4_MAX_BATCH * 32] */
    PcBuffer          d_moe_scatter_slot;/* uint32 [Q4_MAX_BATCH * 32] */
    PcBuffer          d_moe_active_exp;/* uint32 [Q4_MAX_BATCH * 32] */
    PcBuffer          d_moe_n_active;  /* int32 [8] */
    PcBuffer          d_moe_hidden;    /* float [Q4_MAX_BATCH * 8 * n_ff_exp] */
    PcBuffer          d_moe_slot_out;  /* float [Q4_MAX_BATCH * 8 * n_embd] */
    PcBuffer          d_shexp_gate;    /* float [Q4_MAX_BATCH * n_ff_shexp] */
    PcBuffer          d_shexp_up;      /* float [Q4_MAX_BATCH * n_ff_shexp] */
    PcBuffer          d_shexp_mid;     /* float [Q4_MAX_BATCH * n_ff_shexp] */
    PcBuffer          d_shexp_out;     /* float [Q4_MAX_BATCH * n_embd] */
    PcBuffer          d_shexp_inpg;    /* float [Q4_MAX_BATCH] */

    PcBuffer          d_mtp_enorm;     /* float [Q4_MAX_BATCH * n_embd] */
    PcBuffer          d_mtp_hnorm;     /* float [Q4_MAX_BATCH * hc_dim] */
    PcBuffer          d_mtp_eh_cat;    /* float [Q4_MAX_BATCH * hc * 2 * n_embd] */
    PcBuffer          d_mtp_draft_h;   /* float [hc_dim] draft post-MTP hidden state */
    PcBuffer          d_mtp_pend_h;    /* float [Q4_MTP_PEND_CAP * hc_dim] deferred MTP KV catch-up */
    int32_t           mtp_pend_toks[Q4_MTP_PEND_CAP];
    int               mtp_pend_a;
    int               mtp_pend_pos;
    int               mtp_pend_mrope;
    int               suffix_enabled;
    int               suffix_cooldown;
    float             spec_min_p;

    PcBuffer          d_logits;        /* float [Q4_VERIFY_SLOTS * vocab_size] */
    PcBuffer          d_argmax_vals;   /* float [Q4_VERIFY_SLOTS * Q4_ARGMAX_CHUNKS] */
    PcBuffer          d_argmax_ids;    /* int32 [Q4_VERIFY_SLOTS * Q4_ARGMAX_CHUNKS] */
    PcBuffer          d_argmax_sums;   /* float [Q4_VERIFY_SLOTS * Q4_ARGMAX_CHUNKS] */
    PcBuffer          d_argmax_out;    /* int32 [Q4_VERIFY_SLOTS] */
    PcBuffer          d_argmax_probs;  /* float [Q4_VERIFY_SLOTS] */

    /* Sparse GPU penalty mask + 2-Stage Top-64 sampler buffers */
    PcBuffer          d_pen_idx;       /* int32 [Q4_VERIFY_SLOTS * Q4_MAX_PEN_TOKENS] */
    PcBuffer          d_pen_delta;     /* float [Q4_VERIFY_SLOTS * Q4_MAX_PEN_TOKENS] */
    PcBuffer          d_pen_orig;      /* float [Q4_VERIFY_SLOTS * Q4_MAX_PEN_TOKENS] */
    PcBuffer          d_topk_s1_vals;  /* float [Q4_VERIFY_SLOTS * Q4_TOPK_BLOCKS * 16] */
    PcBuffer          d_topk_s1_ids;   /* int32 [Q4_VERIFY_SLOTS * Q4_TOPK_BLOCKS * 16] */
    PcBuffer          d_topk_vals;     /* float [Q4_VERIFY_SLOTS * 64] */
    PcBuffer          d_topk_ids;      /* int32 [Q4_VERIFY_SLOTS * 64] */

    float            *h_logits;        /* Pinned [Q4_VERIFY_SLOTS * vocab_size] */
    int32_t          *h_step_meta;     /* Pinned [16] int32 */
    uint8_t          *h_samp_pinned;   /* Pinned staging for sparse penalties + top-64 / argmax_conf */
    int32_t          *h_pen_counts;    /* Zero-maintained [vocab_size] sparse penalty counter */
    int32_t          *h_pen_uniq;      /* [Q4_MAX_PEN_TOKENS] touched token IDs for O(n) cleanup */
    float            *mtp_p_draft;     /* Optional full-V fallback buffer when top_k == 0 || top_k > 64 */
    float            *mtp_p_target;    /* Optional full-V fallback buffer when top_k == 0 || top_k > 64 */
    int32_t          *sample_work_idx; /* [vocab_size] scratch for full-V CPU fallback */
    int               logits_valid;
    int               logits_synced;
    int               logits_slot;     /* Active slot in d_logits / h_logits (0 normally, 0..K after verify) */
    int               cached_greedy_pos;
    int32_t           cached_greedy_tok;

    /* QFUSE Q8_1 activation scratchpads + GPU-chained draft control */
    PcBuffer          d_xn_q8_qs;        /* u32 [B * (hc_dim / 32) * 8] */
    PcBuffer          d_xn_q8_dm;        /* u32 [B * (hc_dim / 32)] */
    PcBuffer          d_x_q8_qs;         /* u32 [B * 4 * (12288 / 32) * 8] */
    PcBuffer          d_x_q8_dm;         /* u32 [B * 4 * (12288 / 32)] */
    PcBuffer          d_sh_q8_qs;        /* u32 [B * (n_ff_sh / 32) * 8] */
    PcBuffer          d_sh_q8_dm;        /* u32 [B * (n_ff_sh / 32)] */
    PcBuffer          d_moe_h_q8_qs;     /* u32 [B * 8 * (n_ff_exp / 32) * 8] */
    PcBuffer          d_moe_h_q8_dm;     /* u32 [B * 8 * (n_ff_exp / 32)] */
    PcBuffer          d_always_one;      /* int32 [8] = {1, 1, ...} */
    PcBuffer          d_draft_ctrl;      /* int32 [16] GPU-chained draft state */
    PcBuffer          d_draft_fstate;    /* float [8] GPU marginal stopping floats */
    PcBuffer          cur_gate_ctrl;     /* Active gate_ctrl buffer (`d_always_one` or `d_draft_ctrl`) */
    PcBuffer          x_q8_ready_buf;    /* Tracks pre-quantized `(d_x_q8_qs, d_x_q8_dm)` source */
    uint64_t          x_q8_ready_off;
    int               x_q8_ready_ntok;
    int64_t           x_q8_ready_cols;
    int               use_mma_bf16;      /* 1 on sm_80+ unless QWEN4_CUDA_NO_MMA=1 */
    int               use_sm90_fp8;      /* 1 on Hopper sm_90 unless QWEN4_SM90_FP8=0 */
    int               use_sm90_fa3;      /* 1 on Hopper sm_90 unless QWEN4_SM90_FA3=0 */
    int               sm90_fp8_moe_ready;/* 1 when MoE experts are repacked to FP8 E4M3FN */
    PcBuffer          d_x_fp8;           /* u32 [B * (16384 / 4)] dynamic FP8 activations */
    PcBuffer          d_x_fp8_scales;    /* f32 [B * (16384 / 128)] 1x128 activation scales */
    PcBuffer          d_moe_h_fp8;       /* u32 [B * 8 * (n_ff_exp / 4)] MoE hidden FP8 */
    PcBuffer          d_moe_h_fp8_scales;/* f32 [B * 8 * (n_ff_exp / 128)] MoE hidden scales */
    PcBuffer          d_moe_h_fp8_tmap;  /* 2D CUtensorMap for d_moe_h_fp8 (box 64x32) */
    PcBuffer          d_x_fp8_tmap128[4];/* 2D CUtensorMaps for cols={512,2048,4096,8192}, box 64x128 */
    PcBuffer          d_x_fp8_tmap32[4]; /* 2D CUtensorMaps for cols={512,2048,4096,8192}, box 64x32 */
    PcBuffer          x_fp8_ready_buf;   /* Tracks pre-quantized `(d_x_fp8, d_x_fp8_scales)` source */
    uint64_t          x_fp8_ready_off;
    int               x_fp8_ready_ntok;
    int64_t           x_fp8_ready_cols;
    int               use_sm120_nvfp4;      /* 1 on Blackwell sm_120 unless QWEN4_SM120_NVFP4=0 */
    int               use_sm120_fa4;        /* 1 on Blackwell sm_120 unless QWEN4_SM120_FA4=0 */
    int               use_sm120_pdl;        /* 1 on Blackwell sm_120 unless QWEN4_SM120_PDL=0 */
    uint64_t          sm120_pdl_launches;
    int               sm120_nvfp4_moe_ready;/* 1 when MoE experts are repacked to NVFP4 */
    PcBuffer          d_x_nvfp4;            /* u32 [B * (16384 / 8)] dynamic NVFP4 activations */
    PcBuffer          d_x_nvfp4_scales;     /* u32 [B * (16384 / 64)] dynamic UE4M3 scales */
    PcBuffer          d_moe_h_nvfp4;        /* u32 [B * 8 * (n_ff_exp / 8)] MoE hidden NVFP4 */
    PcBuffer          d_moe_h_nvfp4_scales; /* u32 [B * 8 * (n_ff_exp / 64)] MoE hidden UE4M3 scales */
    PcBuffer          d_x_mxfp8;            /* u32 [B * (16384 / 4)] dynamic MXFP8 activations */
    PcBuffer          d_x_mxfp8_scales;     /* u32 [B * (16384 / 128)] dynamic UE8M0 scales */
    PcBuffer          x_nvfp4_ready_buf;
    uint64_t          x_nvfp4_ready_off;
    int               x_nvfp4_ready_ntok;
    int64_t           x_nvfp4_ready_cols;
    PcBuffer          x_mxfp8_ready_buf;
    uint64_t          x_mxfp8_ready_off;
    int               x_mxfp8_ready_ntok;
    int64_t           x_mxfp8_ready_cols;
    int               max_batch;         /* VRAM-adaptive prefill chunk cap (256..2048) */
    PcBuffer          d_x_bf16;          /* u32 [B * (16384 / 2)] packed BF16 activations */
    PcBuffer          d_moe_h_bf16;      /* u32 [B * 8 * (n_ff_exp / 2)] packed BF16 MoE hidden */
    PcBuffer          d_moe_tile_hist;   /* u32 [((B * 8 + 255) / 256) * 256] radix histogram */
    PcBuffer          d_moe_mma_tiles;   /* u32 [512] adaptive 16-token MoE MMA tile descriptors */
    PcBuffer          x_bf16_ready_buf;  /* Tracks pre-packed `d_x_bf16` source */
    uint64_t          x_bf16_ready_off;
    int               x_bf16_ready_ntok;
    int64_t           x_bf16_ready_cols;
    Q4PendMoeComb     pend_moe_comb;
    int               ring_hc_written;

    /* Per-width full-model CUDA Graphs (`embed + blk.0..39 + head`) & 6-step `blk.40` draft graphs */
    int               use_cuda_graph;
    PcGraph           verify_graphs[4][Q4_VERIFY_SLOTS + 1];
    PcBuffer          verify_graph_res_hc[4][Q4_VERIFY_SLOTS + 1];
    int               graph_dense_mode;
    int               graph_btiles;
    PcGraph           mtp_init_graphs[2][Q4_MAX_DRAFT + 1];
    PcGraph           draft_graphs[2];
    int               mtp_graph_dense;
    int               mtp_graph_btiles;
    int               mtp_graph_chain_max;
    float             mtp_b_step_1;
    float             mtp_b_moe_1;
    float             mtp_b_draft_dv;
    float             mtp_b_draft_full;
    const Qwen4WorkspaceDrafter *ws_drafter;
    coax_t_Q4PromptLookupState lookup_state;
    uint64_t         *lookup_keys;
    uint32_t         *lookup_ends;
    int               lookup_ready;
    coax_t_Q4SpecController spec_ctrl;
    int               spec_ctrl_ready;
    int               graph_captured_this_step;

    /* Prefix cache snapshots (Two-tier G1 VRAM + G2 Pinned Host RAM pool) */
    int               active_snaps;
    int               prefix_max_tokens;
    size_t            prefix_g1_budget_bytes;
    size_t            prefix_g2_budget_bytes;
    size_t            prefix_g1_used_bytes;
    size_t            prefix_g2_used_bytes;
    uint64_t          prefix_g1_hits;
    uint64_t          prefix_g2_hits;
    uint64_t          prefix_g1_demotions;
    uint64_t          prefix_g2_promotions;
    uint64_t          prefix_evictions;
    uint64_t          prefix_ttl_sweeps;
    uint64_t          prefix_zdr_zeroings;
    double            prefix_last_g1_ms;
    double            prefix_last_g2_ms;
    PcStream          prefix_copy_stream;
    PcEvent           prefix_copy_ev;
    uint64_t          snap_clock;
    uint64_t          cur_salt_id;
    uint64_t          live_salt_id;
    int64_t           cur_now_ms;
    int64_t           cache_ttl_ms;
    int               zdr_mode;
    int               cur_request_tier;
    int               local_kv_reserve_percent;
    Q4PrefixSnap      snaps[Q4_MAX_SNAPS];

    /* Optional chunk-by-chunk prefill progress callback */
    Qwen4PrefillProgressFn prefill_progress_cb;
    void                  *prefill_progress_ctx;

    /* Optional runtime low-rank LoRA overlay */
    PcBuffer               d_lora_w;
    PcBuffer               d_lora_r;
    uint64_t               lora_gpu_bytes;
    void                  *lora_binds;
    int                    n_lora_binds;
    int                    has_legacy_lora_binds;
    int                    lora_in_dispatch;
    char                   active_lora_id[128];
    char                   active_lora_path[1024];
    float                  active_lora_scale;
    int                    slot_lora_mode; /* 0 = inherit sw default, 1 = explicit base, 2 = explicit adapter */
    char                   slot_lora_id[PS_LORA_ID_MAX];
    float                  slot_lora_scale;
    int                    is_slot_clone;
    int                    owns_verify_ring;
    int                    dflash_slot_claimed;

    /* Phase 9A: Native 5-Layer DFlash2 Block-Diffusion Drafter (`B = 8`) */
    int                    dflash_ready;
    Qwen4DFlashCheckpoint  dflash_ck;
    float                  dflash_eps;
    int                    dflash_is_causal;
    int                    dflash_full_vocab;
    int                    dflash_pos;
    int                    dflash_min_pos;
    int                    dflash_feat_cap;
    int                    dflash_tap_slot[QWEN4_MAX_LAYERS];
    coax_t_DfSupplement    dflash_supp;
    uint8_t               *dflash_in_dv;
    uint32_t              *dflash_supp_stamp;
    int32_t                dflash_supp_gpu_ids[QWEN4_DFLASH_MAX_SUPP];
    PcGraph                dflash_draft_graph;
    PcGraph                dflash_ctx_graphs[Q4_VERIFY_SLOTS + 1];
    uint32_t               dflash_ctx_ring_cursor;
    Q4DFlashPinned        *h_df_pinned;
    PcBuffer               d_df_q8s_qs;
    PcBuffer               d_df_q8s_ds;
    PcBuffer               d_df_bf16;
    PcBuffer               d_df_pred_cb;
    PcBuffer               d_df_succ_cb;
    PcBuffer               d_df_inv_freq;
    PcBuffer               d_df_k_ring;
    PcBuffer               d_df_v_ring;
    PcBuffer               d_df_supp_qs;
    PcBuffer               d_df_supp_ds;
    PcBuffer               d_df_supp_ids;
    PcBuffer               d_df_in;
    PcBuffer               d_df_ctx_ctrl;
    PcBuffer               d_df_out;
    PcBuffer               d_df_feat;
    PcBuffer               d_df_ctx;
    PcBuffer               d_df_x;
    PcBuffer               d_df_n;
    PcBuffer               d_df_y;
    PcBuffer               d_df_cproj;
    PcBuffer               d_df_f32_scr;
    PcBuffer               d_df_mlp_h;
    PcBuffer               d_df_q;
    PcBuffer               d_df_k;
    PcBuffer               d_df_v;
    PcBuffer               d_df_swa_ws;
    PcBuffer               d_df_logits;
    PcBuffer               d_df_supp_lg;
    PcBuffer               d_df_s1_vals;
    PcBuffer               d_df_s1_ids;
    PcBuffer               d_df_topk_vals;
    PcBuffer               d_df_topk_ids;
    PcBuffer               d_df_gproj;

    /* RC-02 / RC-03 / RC-04 / RC-05 / RC-06 Phase 2 / RC-11 state */
    int                    is_safetensors_bundle;
    int                    gdn_kv_grouped;
    int                    use_sm90_pdl;
    int                    use_persist_moe;
    int                    use_dvocab_lm_head;
    Q4GpuTensor            dvocab_head;
    uint8_t               *in_dvocab;
    void                  *bundle_mmaps[40];
    size_t                 bundle_mmap_sizes[40];
    int                    n_bundle_mmaps;
    PcBuffer               d_bundle_slab;
    uint64_t               bundle_slab_bytes;
    PcBuffer               d_prescale_scr;   /* f32 [max_batch * 8 * 2048] for NVFP4 inv_pqs */
    PcBuffer               d_slot_ptrs;      /* u64 + s32 device table for RC-03 batched multi-slot */
    uint8_t               *h_slot_ptrs_pinned;
    size_t                 slot_ptrs_bytes;
    PcStream               tbo_stream_b;     /* RC-11 Two-Batch Overlap secondary stream */
    PcEvent                tbo_ev_a;
    PcEvent                tbo_ev_b;
    PcBuffer               d_rej_bmax;       /* RC-05 GPU Philox Gumbel-Max rejection sampler */
    PcBuffer               d_rej_bsum;
    PcBuffer               d_rej_bgval;
    PcBuffer               d_rej_bgid;
    PcBuffer               d_rej_cand;
    PcBuffer               d_rej_out;
    PcBuffer               d_rej_draft;
    PcBuffer               d_rej_dist_ids;
    PcBuffer               d_rej_dist_probs;
    uint64_t               philox_step_counter;
    const uint16_t        *bundle_ple_shards[128];
    int64_t                bundle_ple_rows_per_shard;
    int                    logits_is_dvocab;
    int32_t               *h_batch_pos;
    int32_t               *h_batch_ple_prev;
    int32_t               *h_batch_ple_rows;

    char              error[512];
};

/* ---- Small utilities & PcArg builders ---- */

static double q4_now_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static void q4_emit_startup_status(const char *phase, const char *detail_fmt, ...) {
    const char *env = getenv("PSIONIC_QWEN4_STATUS");
    if (!env || !env[0] || env[0] == '0') return;
    char detail[256] = {0};
    if (detail_fmt && detail_fmt[0]) {
        va_list ap;
        va_start(ap, detail_fmt);
        vsnprintf(detail, sizeof(detail), detail_fmt, ap);
        va_end(ap);
    }
    fprintf(stderr, "[psionic-qwen4-status] {\"phase\":\"");
    for (const char *p = phase ? phase : ""; *p; p++) {
        if (*p == '"' || *p == '\\') fputc('\\', stderr);
        if ((unsigned char)*p >= 0x20) fputc(*p, stderr);
    }
    fprintf(stderr, "\",\"detail\":\"");
    for (const char *p = detail; *p; p++) {
        if (*p == '"' || *p == '\\') fputc('\\', stderr);
        if ((unsigned char)*p >= 0x20) fputc(*p, stderr);
    }
    fprintf(stderr, "\"}\n");
    fflush(stderr);
}

static void q4_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static void q4_sess_err(Qwen4Session *s, const char *fmt, ...) {
    if (!s) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s->error, sizeof s->error, fmt, ap);
    va_end(ap);
}

static PcArg a_int(int64_t v) { PcArg a = {PC_ARG_INT, v, 0.0, 0, 0}; return a; }
static PcArg a_f32(float v)   { PcArg a = {PC_ARG_F32, 0, (double)v, 0, 0}; return a; }
static PcArg a_view(PcBuffer buf, uint64_t byte_off, int64_t elem_count) {
    PcArg a = {PC_ARG_VIEW, 0, 0.0, buf ? (buf + byte_off) : 0, elem_count};
    return a;
}

static int q4_kid_wants_pdl(Q4KId kid) {
    switch (kid) {
        case Q4K_FP8_QUANT_ACT_128:
        case Q4K_SM90_FP8_GEMM_128:
        case Q4K_SM90_FP8_GEMM_32:
        case Q4K_SM90_FP8_GEMV_SMALL:
        case Q4K_SM90_FP8_MOE_GU:
        case Q4K_SM90_FP8_MOE_DN:
        case Q4K_SM90_FP8_MOE_GU_SMALL:
        case Q4K_SM90_FP8_MOE_DN_SMALL:
        case Q4K_SM90_FA3_QSA:
        case Q4K_NVFP4_QUANT_ACT_16:
        case Q4K_MXFP8_QUANT_ACT_32:
        case Q4K_SM120_NVFP4_GEMM_64:
        case Q4K_SM120_NVFP4_GEMM_16:
        case Q4K_SM120_NVFP4_GEMV_SMALL:
        case Q4K_SM120_MXFP8_GEMM_32:
        case Q4K_SM120_MXFP8_GEMV_SMALL:
        case Q4K_SM120_NVFP4_MOE_GU:
        case Q4K_SM120_NVFP4_MOE_DN:
        case Q4K_SM120_NVFP4_MOE_GU_SMALL:
        case Q4K_SM120_NVFP4_MOE_DN_SMALL:
        case Q4K_SM120_FA4_QSA:
        case Q4K_WB_MOE_DEDUP_512:
        case Q4K_WB_MOE_GU_FP8:
        case Q4K_WB_MOE_DN_FP8:
            return 1;
        default:
            return 0;
    }
}

static int q4_call_s(Qwen4Session *s, Q4KId kid, int64_t items, int nargs, const PcArg *args, PcStream st_override) {
    int th = g_q4_kthreads[kid];
    if (items == 0 || (items < 0 && th <= 1)) return 0;
    PcStream st = st_override ? st_override : s->stream;
    PcStatus rc;
    int want_pdl = (s->use_sm120_pdl || s->use_sm90_pdl) && q4_kid_wants_pdl(kid);
    if (th > 1) {
        if (items < 0) {
            rc = pc_launch_groups(s->kernels[kid], items, th, args, nargs, st);
            if (rc == PC_OK && want_pdl) s->sm120_pdl_launches++;
        } else if (want_pdl) {
            rc = ps_cuda_launch_groups_pdl(s->kernels[kid], items, th, args, nargs, st, 1);
            if (rc == PC_OK) s->sm120_pdl_launches++;
        } else {
            rc = pc_launch_groups(s->kernels[kid], items, th, args, nargs, st);
        }
    } else {
        rc = pc_launch(s->kernels[kid], items, 256, args, nargs, st);
    }
    if (rc != PC_OK) {
        q4_sess_err(s, "CUDA kernel %s failed: %s", g_q4_knames[kid], pc_log());
        return 1;
    }
    return 0;
}

static int q4_call(Qwen4Session *s, Q4KId kid, int64_t items, int nargs, const PcArg *args) {
    return q4_call_s(s, kid, items, nargs, args, s->active_stream ? s->active_stream : s->stream);
}

static int q4_coop_ctas_for(const Qwen4Session *s, Q4KId kid) {
    if (!s || s->coop_n_ctas <= 0) return 0;
    switch (kid) {
        case Q4K_HC_SUBLAYER_COOP_1: return s->coop_ctas_sub;
        case Q4K_HC_GDN_COOP_1:      return s->coop_ctas_gdn;
        case Q4K_HC_QSA_PREP_COOP_1: return s->coop_ctas_qsa;
        case Q4K_HC_MOE_COOP_1:      return s->coop_ctas_moe;
        default:                     return s->coop_n_ctas;
    }
}

static int q4_call_coop(Qwen4Session *s, Q4KId kid, int nargs, const PcArg *args) {
    int n_ctas = q4_coop_ctas_for(s, kid);
    if (!s || n_ctas < 32) return 1;
    PcStream st = s->active_stream ? s->active_stream : s->stream;
    PcStatus rc = pc_launch_coop_groups(s->kernels[kid], n_ctas, g_q4_kthreads[kid], args, nargs, st);
    if (rc != PC_OK) {
        q4_sess_err(s, "CUDA coop kernel %s failed: %s", g_q4_knames[kid], pc_log());
        return 1;
    }
    return 0;
}

static int q4_qtype_any_dp4a_supported(uint32_t qt) {
    switch (qt) {
        case QWEN4_GGML_Q4_K:
        case QWEN4_GGML_Q4_0:
        case QWEN4_GGML_Q5_K:
        case QWEN4_GGML_Q6_K:
        case QWEN4_GGML_Q8_0:
        case QWEN4_GGML_IQ4_XS:
        case QWEN4_GGML_IQ4_NL:
        case QWEN4_GGML_IQ2_XS:
        case QWEN4_GGML_IQ2_S:
        case QWEN4_GGML_IQ3_XXS:
            return 1;
        default:
            return 0;
    }
}

static PcArg q4_view_u32_or_dummy(const Q4GpuTensor *w, PcBuffer dummy) {
    if (w && w->present && w->dev && w->nbytes >= 4) {
        return a_view(w->dev, 0, (int64_t)(w->nbytes / 4));
    }
    return a_view(dummy, 0, 1);
}

static PcArg q4_view_u16_or_dummy(const Q4GpuTensor *w, PcBuffer dummy) {
    if (w && w->present && w->dev && w->u16_count > 0) {
        return a_view(w->dev, 0, w->u16_count);
    }
    return a_view(dummy, 0, 1);
}

static int q4_fork_aux(Qwen4Session *s) {
    if (!s->aux_stream || !s->aux_fork_ev || !s->aux_join_ev ||
        s->cur_gate_ctrl != s->d_always_one || pc_prof_active()) return 0;
    if (pc_record(s->aux_fork_ev, s->stream) != PC_OK ||
        pc_wait(s->aux_stream, s->aux_fork_ev) != PC_OK) return 0;
    s->active_stream = s->aux_stream;
    return 1;
}

static int q4_switch_main_from_aux(Qwen4Session *s) {
    s->active_stream = s->stream;
    if (pc_record(s->aux_join_ev, s->aux_stream) != PC_OK) {
        q4_sess_err(s, "aux_stream event record failed: %s", pc_log());
        return 1;
    }
    return 0;
}

static int q4_join_aux(Qwen4Session *s) {
    s->active_stream = s->stream;
    if (pc_wait(s->stream, s->aux_join_ev) != PC_OK) {
        q4_sess_err(s, "aux_stream event wait failed: %s", pc_log());
        return 1;
    }
    return 0;
}

static int q4_fork_slots(Qwen4Session *s, int n_slots) {
    if (!s || n_slots < 2 || !s->aux_fork_ev || !s->slot_streams[0] || !s->slot_join_ev[0] || pc_prof_active()) return 0;
    int k = (n_slots < Q4_SLOT_STREAMS) ? n_slots : Q4_SLOT_STREAMS;
    if (pc_record(s->aux_fork_ev, s->stream) != PC_OK) return 0;
    for (int i = 0; i < k; i++) {
        if (!s->slot_streams[i] || !s->slot_join_ev[i]) return 0;
        if (pc_wait(s->slot_streams[i], s->aux_fork_ev) != PC_OK) return 0;
    }
    return k;
}

static int q4_join_slots(Qwen4Session *s, int k) {
    s->active_stream = s->stream;
    if (k <= 0) return 0;
    for (int i = 0; i < k; i++) {
        if (pc_record(s->slot_join_ev[i], s->slot_streams[i]) != PC_OK ||
            pc_wait(s->stream, s->slot_join_ev[i]) != PC_OK) {
            q4_sess_err(s, "slot_streams join failed at %d: %s", i, pc_log());
            return 1;
        }
    }
    return 0;
}

static int64_t q4_host_ram_mb(void) {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof ms);
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) return (int64_t)(ms.ullTotalPhys / (1024ULL * 1024ULL));
    return 0;
#elif defined(_SC_PHYS_PAGES)
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) {
        return (int64_t)(((uint64_t)pages * (uint64_t)psize) / (1024ULL * 1024ULL));
    }
    return 0;
#else
    return 0;
#endif
}

static uint8_t *q4_read_file_bytes(const char *path, size_t *out_len) {
    if (!path || !*path) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return NULL; }
    buf[got] = 0;
    if (out_len) *out_len = got;
    return buf;
}

static int q4_exe_dir(char *out_dir, size_t cap) {
    if (!out_dir || cap < 4) return 0;
    out_dir[0] = '\0';
#ifdef _WIN32
    DWORD n = GetModuleFileNameA(NULL, out_dir, (DWORD)(cap - 1));
    if (n > 0 && n < cap - 1) out_dir[n] = '\0';
#else
    ssize_t n = readlink("/proc/self/exe", out_dir, cap - 1);
    if (n > 0) out_dir[n] = '\0';
#endif
    if (!out_dir[0]) return 0;
    char *slash = strrchr(out_dir, '/');
#ifdef _WIN32
    char *back = strrchr(out_dir, '\\');
    if (back && (!slash || back > slash)) slash = back;
#endif
    if (!slash) return 0;
    slash[1] = '\0';
    return 1;
}

static int q4_is_valid_ptxb_file(const char *path) {
    FILE *f = fopen(path, "rb");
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
    return (ver == PC_PTXB_VERSION && res == 0 && cnt >= 1 && cnt <= PC_PTXB_MAX_COUNT) ? 1 : 0;
}

static int q4_load_cuda_module(const char *kernel_path, PcModule *out_mod,
                               char *loaded_path, size_t loaded_cap, double *out_sec,
                               char *err, size_t err_bytes) {
    char cand[8][1200];
    int n_cand = 0;

    if (kernel_path && kernel_path[0]) {
        size_t klen = strlen(kernel_path);
        /* Prefer sibling .ptxb over .cu when present so zero-NVRTC drivers succeed automatically. */
        if (klen > 3 && strcmp(kernel_path + klen - 3, ".cu") == 0 && klen + 6 < sizeof cand[0]) {
            memcpy(cand[n_cand], kernel_path, klen - 3);
            memcpy(cand[n_cand] + klen - 3, ".ptxb", 6);
            n_cand++;
        }
        snprintf(cand[n_cand++], sizeof cand[0], "%s", kernel_path);
    } else {
        char edir[1024];
        if (q4_exe_dir(edir, sizeof edir)) {
            snprintf(cand[n_cand++], sizeof cand[0], "%sqwen4-kernels-cuda.ptxb", edir);
            snprintf(cand[n_cand++], sizeof cand[0], "%sqwen4-kernels-cuda.cu", edir);
        }
        snprintf(cand[n_cand++], sizeof cand[0], "psionic/build/qwen4-kernels-cuda.ptxb");
        snprintf(cand[n_cand++], sizeof cand[0], "psionic/build/qwen4-kernels-cuda.cu");
        snprintf(cand[n_cand++], sizeof cand[0], "qwen4-kernels-cuda.ptxb");
        snprintf(cand[n_cand++], sizeof cand[0], "qwen4-kernels-cuda.cu");
    }

    char last_reason[384] = "no kernel file found";
    for (int i = 0; i < n_cand; i++) {
        size_t len = 0;
        uint8_t *bytes = q4_read_file_bytes(cand[i], &len);
        if (!bytes) continue;
        double sec = 0.0;
        PcStatus rc = pc_compile_bytes(bytes, len, cand[i], out_mod, &sec);
        int is_ptxb = (len >= PC_PTXB_HEADER_LEN && memcmp(bytes, PC_PTXB_MAGIC, PC_PTXB_MAGIC_LEN) == 0);
        free(bytes);
        if (rc == PC_OK) {
            if (loaded_path && loaded_cap) snprintf(loaded_path, loaded_cap, "%.*s", (int)(loaded_cap - 1), cand[i]);
            if (out_sec) *out_sec = sec;
            fprintf(stderr, "[psionic-qwen4-cuda] loaded %s (%s, %.1f ms)\n",
                    cand[i], is_ptxb ? "precompiled .ptxb, zero-NVRTC" : "NVRTC .cu", sec * 1000.0);
            fflush(stderr);
            return 0;
        }
        snprintf(last_reason, sizeof last_reason, "%.120s: %.240s", cand[i], pc_log());
    }
    q4_set_err(err, err_bytes, "failed to load Qwen4 CUDA module (%s)", last_reason);
    return 1;
}

const char *qwen4_backend_name(const Qwen4Session *s) {
    (void)s;
    return "psionic-cuda";
}

static const char *q4_cuda_diag_str(coax_t_Qwen4HwDiag d) {
    switch (d) {
        case COAX_Qwen4HwDiag_driver_too_old:                      return "driver_too_old";
        case COAX_Qwen4HwDiag_wsl_windows_driver_required:         return "wsl_windows_driver_required";
        case COAX_Qwen4HwDiag_unsupported_gpu_vendor_amd_apu:      return "unsupported_gpu_vendor_amd_apu";
        case COAX_Qwen4HwDiag_unsupported_gpu_vendor_amd_discrete: return "unsupported_gpu_vendor_amd_discrete";
        case COAX_Qwen4HwDiag_unsupported_gpu_vendor_intel_arc:    return "unsupported_gpu_vendor_intel_arc";
        case COAX_Qwen4HwDiag_sm_unsupported:                      return "sm_unsupported";
        case COAX_Qwen4HwDiag_missing_kernels:                     return "missing_kernels";
        default:                                                   return "none";
    }
}

static const char *q4_cuda_vendor_str(int64_t v) {
    switch (v) {
        case 1:  return "apple";
        case 2:  return "nvidia";
        case 3:  return "amd";
        case 4:  return "intel";
        default: return "unknown";
    }
}

static const char *q4_cuda_link_str(int64_t lk) {
    switch (lk) {
        case 4:  return "uma";
        case 3:  return "nvlink";
        case 2:  return "pcie_p2p";
        case 1:  return "pcie";
        default: return "none";
    }
}

static int q4_detect_wsl(void) {
#ifdef __linux__
    FILE *f = fopen("/proc/sys/kernel/osrelease", "r");
    if (!f) return 0;
    char buf[256] = {0};
    size_t n = fread(buf, 1, sizeof(buf) - 1u, f);
    fclose(f);
    buf[n] = '\0';
    return (strstr(buf, "microsoft") != NULL || strstr(buf, "WSL") != NULL) ? 1 : 0;
#else
    return 0;
#endif
}

static int q4_probe_nvidia_driver_str(char *out_ver, size_t cap, int *out_major) {
    if (out_ver && cap > 0) out_ver[0] = '\0';
    if (out_major) *out_major = 0;

    void *nvml = NULL;
#ifdef _WIN32
    nvml = (void *)LoadLibraryA("nvml.dll");
#else
    const char *nvml_paths[] = {
        "libnvidia-ml.so.1",
        "/usr/lib/wsl/lib/libnvidia-ml.so.1",
        "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
        "/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
        "/run/opengl-driver/lib/libnvidia-ml.so.1"
    };
    for (size_t i = 0; i < sizeof(nvml_paths) / sizeof(nvml_paths[0]) && !nvml; i++) {
        nvml = dlopen(nvml_paths[i], RTLD_NOW | RTLD_LOCAL);
    }
#endif
    if (nvml) {
#ifdef _WIN32
        int (*fn_init)(void) = (int (*)(void))(uintptr_t)GetProcAddress((HMODULE)nvml, "nvmlInit_v2");
        int (*fn_ver)(char *, unsigned) = (int (*)(char *, unsigned))(uintptr_t)GetProcAddress((HMODULE)nvml, "nvmlSystemGetDriverVersion");
#else
        int (*fn_init)(void) = (int (*)(void))dlsym(nvml, "nvmlInit_v2");
        int (*fn_ver)(char *, unsigned) = (int (*)(char *, unsigned))dlsym(nvml, "nvmlSystemGetDriverVersion");
#endif
        char vbuf[80] = {0};
        if (fn_init && fn_ver && fn_init() == 0 && fn_ver(vbuf, (unsigned)(sizeof(vbuf) - 1u)) == 0 && vbuf[0]) {
            if (out_ver && cap > 0) snprintf(out_ver, cap, "%s", vbuf);
            if (out_major) *out_major = atoi(vbuf);
#ifdef _WIN32
            FreeLibrary((HMODULE)nvml);
#else
            dlclose(nvml);
#endif
            return 1;
        }
#ifdef _WIN32
        FreeLibrary((HMODULE)nvml);
#else
        dlclose(nvml);
#endif
    }

#ifdef __linux__
    FILE *f = fopen("/proc/driver/nvidia/version", "r");
    if (f) {
        char line[256] = {0};
        if (fgets(line, sizeof(line), f)) {
            const char *p = line;
            while (*p) {
                if ((*p >= '3' && *p <= '9') && (p[1] >= '0' && p[1] <= '9') &&
                    (p[2] >= '0' && p[2] <= '9') && p[3] == '.') {
                    char vbuf[64] = {0};
                    size_t w = 0;
                    while (p[w] && ((p[w] >= '0' && p[w] <= '9') || p[w] == '.') && w + 1u < sizeof(vbuf)) {
                        vbuf[w] = p[w];
                        w++;
                    }
                    vbuf[w] = '\0';
                    if (out_ver && cap > 0) snprintf(out_ver, cap, "%s", vbuf);
                    if (out_major) *out_major = atoi(vbuf);
                    fclose(f);
                    return 1;
                }
                p++;
            }
        }
        fclose(f);
    }
#endif
    return 0;
}

typedef struct {
    char name[128];
    char pci_id[16];
} Q4RawDevLabels;

#ifdef __linux__
static int64_t q4_sysfs_read_u64(const char *path, int hex_mode) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char buf[64] = {0};
    size_t n = fread(buf, 1, sizeof(buf) - 1u, f);
    fclose(f);
    if (n == 0) return -1;
    buf[n] = '\0';
    unsigned long long v = strtoull(buf, NULL, hex_mode ? 0 : 10);
    return (int64_t)v;
}

static void q4_probe_linux_drm_non_nvidia(coax_t_Qwen4HwRawDevice *raw, Q4RawDevLabels *lbl,
                                          int *io_cnt, int max_cnt) {
    DIR *d = opendir("/sys/class/drm");
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && *io_cnt < max_cnt) {
        if (strncmp(de->d_name, "card", 4) != 0 || strchr(de->d_name, '-') != NULL) continue;
        char p_ven[320], p_dev[320], p_vt[320], p_vu[320], p_gt[320], p_gm[320];
        snprintf(p_ven, sizeof(p_ven), "/sys/class/drm/%s/device/vendor", de->d_name);
        snprintf(p_dev, sizeof(p_dev), "/sys/class/drm/%s/device/device", de->d_name);
        int64_t ven = q4_sysfs_read_u64(p_ven, 1);
        int64_t dev = q4_sysfs_read_u64(p_dev, 1);
        if (ven != 0x1002 && ven != 0x8086) continue; /* Only AMD (0x1002) & Intel (0x8086); NVIDIA handled via CUDA */

        int idx = (*io_cnt)++;
        memset(&raw[idx], 0, sizeof(raw[idx]));
        memset(&lbl[idx], 0, sizeof(lbl[idx]));
        raw[idx].vendor = (ven == 0x1002) ? 3 : 4;
        raw[idx].interconnect = 1; /* PCIe */
        snprintf(lbl[idx].pci_id, sizeof(lbl[idx].pci_id), "0x%04x", (unsigned)(dev > 0 ? (dev & 0xffff) : 0));
        snprintf(lbl[idx].name, sizeof(lbl[idx].name), "%s GPU (%s)",
                 (ven == 0x1002) ? "AMD Radeon" : "Intel", lbl[idx].pci_id);

        snprintf(p_vt, sizeof(p_vt), "/sys/class/drm/%s/device/mem_info_vram_total", de->d_name);
        snprintf(p_vu, sizeof(p_vu), "/sys/class/drm/%s/device/mem_info_vram_used", de->d_name);
        snprintf(p_gt, sizeof(p_gt), "/sys/class/drm/%s/device/mem_info_gtt_total", de->d_name);
        snprintf(p_gm, sizeof(p_gm), "/sys/class/drm/%s/device/gpu_metrics", de->d_name);

        int64_t vt_b = q4_sysfs_read_u64(p_vt, 0);
        int64_t vu_b = q4_sysfs_read_u64(p_vu, 0);
        int64_t gt_b = q4_sysfs_read_u64(p_gt, 0);
        if (vt_b > 0) {
            raw[idx].raw_vram_total_mb = vt_b / (1024LL * 1024LL);
            int64_t used_mb = (vu_b > 0) ? (vu_b / (1024LL * 1024LL)) : 0;
            raw[idx].raw_vram_free_mb = (raw[idx].raw_vram_total_mb > used_mb) ? (raw[idx].raw_vram_total_mb - used_mb) : 0;
        }
        if (gt_b > 0) raw[idx].gtt_mb = gt_b / (1024LL * 1024LL);

        FILE *f_gm = fopen(p_gm, "rb");
        if (f_gm) {
            uint8_t hdr[4] = {0};
            if (fread(hdr, 1, 4, f_gm) == 4) {
                raw[idx].amdgpu_metrics_format = (int64_t)hdr[2];
                if (hdr[2] == 2 || hdr[2] == 3) raw[idx].integrated_igpu = 1;
            }
            fclose(f_gm);
        }
    }
    closedir(d);
}
#endif

int qwen4_probe_hw(Qwen4HwProbe *out) {
    if (!out) return 1;
    memset(out, 0, sizeof *out);
    out->schema_version = 2;
    int is_wsl = q4_detect_wsl();
#ifdef _WIN32
    snprintf(out->platform, sizeof out->platform, "windows");
#elif defined(__linux__)
    snprintf(out->platform, sizeof out->platform, "%s", is_wsl ? "wsl2" : "linux");
#elif defined(__APPLE__)
    snprintf(out->platform, sizeof out->platform, "macos");
#else
    snprintf(out->platform, sizeof out->platform, "unknown");
#endif
#if defined(__aarch64__) || defined(__arm64__) || defined(_M_ARM64)
    snprintf(out->arch, sizeof out->arch, "arm64");
    int is_arm_soc = 1;
#elif defined(__x86_64__) || defined(_M_X64)
    snprintf(out->arch, sizeof out->arch, "x86_64");
    int is_arm_soc = 0;
#else
    snprintf(out->arch, sizeof out->arch, "unknown");
    int is_arm_soc = 0;
#endif

    snprintf(out->backend, sizeof out->backend, "psionic-cuda");
    out->system_ram_mb = q4_host_ram_mb();
    out->has_nvrtc     = pc_has_nvrtc();

    char edir[1024];
    if (q4_exe_dir(edir, sizeof edir)) {
        char pbuf[1200];
        snprintf(pbuf, sizeof pbuf, "%sqwen4-kernels-cuda.ptxb", edir);
        if (q4_is_valid_ptxb_file(pbuf)) out->has_ptx = 1;
    }
    if (!out->has_ptx && q4_is_valid_ptxb_file("psionic/build/qwen4-kernels-cuda.ptxb")) out->has_ptx = 1;
    if (!out->has_ptx && q4_is_valid_ptxb_file("qwen4-kernels-cuda.ptxb")) out->has_ptx = 1;

    int drv_major = 0;
    (void)q4_probe_nvidia_driver_str(out->driver_version, sizeof out->driver_version, &drv_major);

    coax_t_Qwen4HwRawDevice raw_devs[QWEN4_HW_MAX_DEVICES];
    Q4RawDevLabels labels[QWEN4_HW_MAX_DEVICES];
    memset(raw_devs, 0, sizeof raw_devs);
    memset(labels, 0, sizeof labels);
    int raw_cnt = 0;

    /* Enumerate all CUDA GPUs via libcuda/nvcuda driver entry points (falling back to single-device pc_open). */
    void *cuda_lib = NULL;
#ifdef _WIN32
    cuda_lib = (void *)LoadLibraryA("nvcuda.dll");
#else
    const char *cpaths[] = {
        "libcuda.so.1",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/run/opengl-driver/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1"
    };
    for (size_t i = 0; i < sizeof(cpaths) / sizeof(cpaths[0]) && !cuda_lib; i++) {
        cuda_lib = dlopen(cpaths[i], RTLD_NOW | RTLD_LOCAL);
    }
#endif
    if (cuda_lib) {
#ifdef _WIN32
        #define Q4_CSYM(fn) (void *)(uintptr_t)GetProcAddress((HMODULE)cuda_lib, (fn))
#else
        #define Q4_CSYM(fn) dlsym(cuda_lib, (fn))
#endif
        int (*fn_init)(unsigned) = (int (*)(unsigned))Q4_CSYM("cuInit");
        int (*fn_drv_ver)(int *) = (int (*)(int *))Q4_CSYM("cuDriverGetVersion");
        int (*fn_cnt)(int *) = (int (*)(int *))Q4_CSYM("cuDeviceGetCount");
        int (*fn_get)(int *, int) = (int (*)(int *, int))Q4_CSYM("cuDeviceGet");
        int (*fn_name)(char *, int, int) = (int (*)(char *, int, int))Q4_CSYM("cuDeviceGetName");
        int (*fn_attr)(int *, int, int) = (int (*)(int *, int, int))Q4_CSYM("cuDeviceGetAttribute");
        int (*fn_tot)(size_t *, int) = (int (*)(size_t *, int))Q4_CSYM("cuDeviceTotalMem_v2");
        int (*fn_ctx_ret)(void **, int) = (int (*)(void **, int))Q4_CSYM("cuDevicePrimaryCtxRetain");
        int (*fn_ctx_rel)(int) = (int (*)(int))Q4_CSYM("cuDevicePrimaryCtxRelease_v2");
        int (*fn_ctx_set)(void *) = (int (*)(void *))Q4_CSYM("cuCtxSetCurrent");
        int (*fn_mem_info)(size_t *, size_t *) = (int (*)(size_t *, size_t *))Q4_CSYM("cuMemGetInfo_v2");
        int (*fn_p2p)(int *, int, int) = (int (*)(int *, int, int))Q4_CSYM("cuDeviceCanAccessPeer");
        #undef Q4_CSYM

        if (fn_init && fn_init(0) == 0) {
            int cuda_rt_ver = 0;
            if (fn_drv_ver && fn_drv_ver(&cuda_rt_ver) == 0 && drv_major == 0) {
                /* Fallback mapping from CUDA toolkit driver API version (e.g. 12080 -> >= 570, 12020 -> >= 535) */
                if (cuda_rt_ver >= 12080) drv_major = 570;
                else if (cuda_rt_ver >= 12000) drv_major = 535;
                if (!out->driver_version[0]) {
                    snprintf(out->driver_version, sizeof out->driver_version, "CUDA %d.%d",
                             cuda_rt_ver / 1000, (cuda_rt_ver % 1000) / 10);
                }
            }
            int ndev = 0;
            if (fn_cnt && fn_cnt(&ndev) == 0 && ndev > 0) {
                if (ndev > QWEN4_HW_MAX_DEVICES) ndev = QWEN4_HW_MAX_DEVICES;
                int dev_handles[QWEN4_HW_MAX_DEVICES] = {0};
                for (int di = 0; di < ndev; di++) {
                    if (!fn_get || fn_get(&dev_handles[di], di) != 0) dev_handles[di] = di;
                }
                for (int di = 0; di < ndev && raw_cnt < QWEN4_HW_MAX_DEVICES; di++) {
                    int dh = dev_handles[di];
                    int idx = raw_cnt++;
                    raw_devs[idx].vendor = 2; /* QWEN4_HW_VENDOR_NVIDIA */
                    if (fn_name) fn_name(labels[idx].name, (int)sizeof(labels[idx].name), dh);
                    int maj = 0, min = 0, integ = 0, pci_dev = 0, managed = 0;
                    if (fn_attr) {
                        (void)fn_attr(&maj, 75, dh);     /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR */
                        (void)fn_attr(&min, 76, dh);     /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR */
                        (void)fn_attr(&integ, 18, dh);   /* CU_DEVICE_ATTRIBUTE_INTEGRATED */
                        (void)fn_attr(&pci_dev, 34, dh); /* CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID */
                        (void)fn_attr(&managed, 83, dh); /* CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY */
                    }
                    snprintf(labels[idx].pci_id, sizeof(labels[idx].pci_id), "0x%04x", (unsigned)(pci_dev & 0xffff));
                    raw_devs[idx].sm_major = maj;
                    raw_devs[idx].sm_minor = min;
                    raw_devs[idx].integrated_igpu = (integ != 0 && !is_arm_soc);
                    raw_devs[idx].unified_hint = (is_arm_soc || integ != 0 ||
                                                  strstr(labels[idx].name, "GB10") != NULL ||
                                                  strstr(labels[idx].name, "GB200") != NULL ||
                                                  strstr(labels[idx].name, "GH200") != NULL ||
                                                  strstr(labels[idx].name, "Orin") != NULL ||
                                                  strstr(labels[idx].name, "Thor") != NULL);
                    (void)managed;

                    size_t tot_b = 0, free_b = 0;
                    int got_mem = 0;
                    if (fn_ctx_ret && fn_ctx_set && fn_mem_info) {
                        void *ctx = NULL;
                        if (fn_ctx_ret(&ctx, dh) == 0 && ctx && fn_ctx_set(ctx) == 0) {
                            if (fn_mem_info(&free_b, &tot_b) == 0) got_mem = 1;
                            if (fn_ctx_rel) (void)fn_ctx_rel(dh);
                        }
                    }
                    if (!got_mem && fn_tot && fn_tot(&tot_b, dh) == 0) {
                        free_b = tot_b;
                    }
                    raw_devs[idx].raw_vram_total_mb = (int64_t)(tot_b / (1024ULL * 1024ULL));
                    raw_devs[idx].raw_vram_free_mb  = (int64_t)(free_b / (1024ULL * 1024ULL));

                    int link = raw_devs[idx].unified_hint ? 4 : 1; /* UMA vs PCIe */
                    if (ndev > 1 && fn_p2p) {
                        for (int pj = 0; pj < ndev; pj++) {
                            if (pj == di) continue;
                            int can = 0;
                            if (fn_p2p(&can, dh, dev_handles[pj]) == 0 && can != 0) {
                                link = 2; /* pcie_p2p */
                                break;
                            }
                        }
                    }
                    raw_devs[idx].interconnect = link;
                }
            }
        }
#ifdef _WIN32
        FreeLibrary((HMODULE)cuda_lib);
#else
        dlclose(cuda_lib);
#endif
    }

    if (raw_cnt == 0) {
        PcDeviceInfo info;
        memset(&info, 0, sizeof info);
        if (pc_open(&info) == PC_OK) {
            raw_devs[0].vendor = 2;
            raw_devs[0].raw_vram_total_mb = (int64_t)(info.total_bytes / (1024ULL * 1024ULL));
            raw_devs[0].raw_vram_free_mb  = (int64_t)(info.free_bytes / (1024ULL * 1024ULL));
            raw_devs[0].sm_major = info.major;
            raw_devs[0].sm_minor = info.minor;
            raw_devs[0].unified_hint = is_arm_soc ? 1 : 0;
            raw_devs[0].interconnect = is_arm_soc ? 4 : 1;
            snprintf(labels[0].name, sizeof labels[0].name, "%s", info.name);
            snprintf(labels[0].pci_id, sizeof labels[0].pci_id, "0x0000");
            if (drv_major == 0 && info.driver_version >= 12080) drv_major = 570;
            else if (drv_major == 0 && info.driver_version >= 12000) drv_major = 535;
            raw_cnt = 1;
        }
    }

#ifdef __linux__
    q4_probe_linux_drm_non_nvidia(raw_devs, labels, &raw_cnt, QWEN4_HW_MAX_DEVICES);
#endif

    if (raw_cnt == 0) {
        snprintf(out->backend, sizeof out->backend, "none");
        snprintf(out->error, sizeof out->error, "%s", pc_log()[0] ? pc_log() : "no GPU devices detected");
        return 1;
    }

    coax_rv_t_Qwen4HwRawDevice rview = { raw_devs, raw_cnt };
    coax_t_Qwen4HwTopologyEval topo = q4_hw_evaluate_topology(
        rview, out->system_ram_mb, drv_major, is_wsl != 0, out->has_ptx != 0, out->has_nvrtc != 0);

    out->cuda_driver_floor_ok = topo.cuda_driver_floor_ok ? 1 : 0;

    /* Map back non-excluded raw devices to their labels in order! */
    int raw_non_excl = 0;
    out->n_devices = (int)topo.device_count;
    for (int r = 0; r < raw_cnt && raw_non_excl < (int)topo.device_count; r++) {
        /* Reconstruct inclusion match: phantom NPU/0-VRAM alongside discrete is skipped by q4_hw_evaluate_topology */
        const coax_t_Qwen4HwDeviceEval *ev = &topo.devices.e[raw_non_excl];
        if (raw_devs[r].vendor != ev->vendor) continue;
        Qwen4HwDevice *dv = &out->devices[raw_non_excl];
        dv->index = raw_non_excl;
        snprintf(dv->vendor, sizeof dv->vendor, "%s", q4_cuda_vendor_str(ev->vendor));
        snprintf(dv->name, sizeof dv->name, "%.*s", (int)(sizeof dv->name - 1), labels[r].name[0] ? labels[r].name : "GPU");
        snprintf(dv->pci_device_id, sizeof dv->pci_device_id, "%s", labels[r].pci_id[0] ? labels[r].pci_id : "0x0000");
        snprintf(dv->memory_type, sizeof dv->memory_type, "%s", ev->memory_type == 1 ? "unified" : "discrete");
        dv->vram_total_mb = ev->vram_total_mb;
        dv->vram_free_mb = ev->vram_free_mb;
        dv->vram_used_by_others_mb = ev->vram_used_by_others_mb;
        dv->contention_warning = ev->contention_warning ? 1 : 0;
        dv->sm_major = (int)ev->sm_major;
        dv->sm_minor = (int)ev->sm_minor;
        dv->apple_family = (int)ev->apple_family;
        dv->integrated_igpu = ev->integrated_igpu ? 1 : 0;
        snprintf(dv->interconnect, sizeof dv->interconnect, "%s", q4_cuda_link_str(ev->interconnect));
        dv->interconnect_rank = (int)ev->interconnect_rank;
        dv->supported_by_engine = ev->supported_by_engine ? 1 : 0;
        snprintf(dv->diagnostic_code, sizeof dv->diagnostic_code, "%s", q4_cuda_diag_str(ev->diagnostic));
        raw_non_excl++;
    }

    int pidx = (topo.primary_index >= 0 && topo.primary_index < topo.device_count) ? (int)topo.primary_index : 0;
    if (out->n_devices > 0) {
        const Qwen4HwDevice *pd = &out->devices[pidx];
        const coax_t_Qwen4HwDeviceEval *pe = &topo.devices.e[pidx];
        snprintf(out->device_name, sizeof out->device_name, "%s", pd->name);
        out->unified_memory    = (pe->memory_type == 1) ? 1 : 0;
        out->gpu_vram_total_mb = pd->vram_total_mb;
        out->gpu_vram_free_mb  = pd->vram_free_mb;
        out->working_set_mb    = pd->vram_free_mb;
        out->sm_major          = pd->sm_major;
        out->sm_minor          = pd->sm_minor;
    }

    if (!topo.ok) {
        snprintf(out->backend, sizeof out->backend, "none");
        if (out->n_devices > 0) {
            snprintf(out->error, sizeof out->error, "GPU unavailable for Psionic CUDA (%s)",
                     out->devices[pidx].diagnostic_code);
        } else {
            snprintf(out->error, sizeof out->error, "no supported NVIDIA GPU found");
        }
        return 1;
    }
    if (out->gpu_vram_total_mb < 10000) {
        snprintf(out->error, sizeof out->error, "insufficient GPU VRAM (%lld MB)", (long long)out->gpu_vram_total_mb);
        return 1;
    }

    out->recommended_ctx = (int)topo.recommended_ctx;
    out->ok = 1;
    return 0;
}

/* ---- Self-test: verify all 20 GGML GPU quant dequantizers + matvec vs CPU qwen4_dequant_row_f32 ---- */

static float q4_host_fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            uint32_t sh = 0;
            while ((m & 0x400u) == 0) { m <<= 1; sh++; }
            m &= 0x3ffu;
            bits = s | ((127u - 15u + 1u - sh) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof out);
    return out;
}

int qwen4_cuda_selftest_quants(const char *kernel_path, char *err, size_t err_bytes) {
    static const uint32_t k_types[20] = {
        QWEN4_GGML_F32,     QWEN4_GGML_F16,     QWEN4_GGML_BF16,    QWEN4_GGML_Q4_0,
        QWEN4_GGML_Q4_1,    QWEN4_GGML_Q5_0,    QWEN4_GGML_Q5_1,    QWEN4_GGML_Q8_0,
        QWEN4_GGML_Q2_K,    QWEN4_GGML_Q3_K,    QWEN4_GGML_Q4_K,    QWEN4_GGML_Q5_K,
        QWEN4_GGML_Q6_K,    QWEN4_GGML_IQ2_XXS, QWEN4_GGML_IQ2_XS,  QWEN4_GGML_IQ3_XXS,
        QWEN4_GGML_IQ4_NL,  QWEN4_GGML_IQ3_S,   QWEN4_GGML_IQ2_S,   QWEN4_GGML_IQ4_XS
    };

    PcDeviceInfo dev;
    if (pc_open(&dev) != PC_OK) {
        q4_set_err(err, err_bytes, "pc_open: %s", pc_log());
        return 1;
    }
    PcModule mod = NULL;
    if (q4_load_cuda_module(kernel_path, &mod, NULL, 0, NULL, err, err_bytes) != 0) return 1;

    PcKernel k_deq = NULL, k_mmvq = NULL, k_mmvq_1r = NULL, k_mmvq_nb8 = NULL;
    PcKernel k_q81 = NULL, k_dp80 = NULL, k_dp6k = NULL, k_dp5k = NULL;
    PcKernel k_dp4k = NULL, k_dp40 = NULL, k_dp4xs = NULL, k_dp4nl = NULL, k_dp4s4 = NULL, k_dp4s4_1 = NULL;
    PcKernel k_mgu_2xs = NULL, k_mgu_2s = NULL, k_mgu_3xxs = NULL, k_mgu_q4 = NULL;
    PcKernel k_mdn_2s = NULL, k_mdn_3xxs = NULL, k_mdn_2xs = NULL, k_mdn_q4 = NULL;
    if (pc_kernel(mod, "q4_dequant_row", &k_deq) != PC_OK ||
        pc_kernel(mod, "q4_mmvq", &k_mmvq) != PC_OK ||
        pc_kernel(mod, "q4_mmvq_1r", &k_mmvq_1r) != PC_OK ||
        pc_kernel(mod, "q4_mmvq_nb8", &k_mmvq_nb8) != PC_OK ||
        pc_kernel(mod, "q4_quantize_q8_1", &k_q81) != PC_OK ||
        pc_kernel(mod, "q4_dp4a_q8_0", &k_dp80) != PC_OK ||
        pc_kernel(mod, "q4_dp4a_q6_k", &k_dp6k) != PC_OK ||
        pc_kernel(mod, "q4_dp4a_q5_k", &k_dp5k) != PC_OK ||
        pc_kernel(mod, "q4_dp4a_q4_k", &k_dp4k) != PC_OK ||
        pc_kernel(mod, "q4_dp4a_q4_0", &k_dp40) != PC_OK ||
        pc_kernel(mod, "q4_dp4a_iq4_xs", &k_dp4xs) != PC_OK ||
        pc_kernel(mod, "q4_dp4a_iq4_nl", &k_dp4nl) != PC_OK ||
        pc_kernel(mod, "q4_dp4a_q4s4", &k_dp4s4) != PC_OK ||
        pc_kernel(mod, "q4_dp4a_q4s4_1", &k_dp4s4_1) != PC_OK ||
        pc_kernel(mod, "q4_moe_gu_iq2_xs_dp4a", &k_mgu_2xs) != PC_OK ||
        pc_kernel(mod, "q4_moe_gu_iq2_s_dp4a", &k_mgu_2s) != PC_OK ||
        pc_kernel(mod, "q4_moe_gu_iq3_xxs_dp4a", &k_mgu_3xxs) != PC_OK ||
        pc_kernel(mod, "q4_moe_gu_q4_dp4a", &k_mgu_q4) != PC_OK ||
        pc_kernel(mod, "q4_moe_dn_iq2_s_dp4a", &k_mdn_2s) != PC_OK ||
        pc_kernel(mod, "q4_moe_dn_iq3_xxs_dp4a", &k_mdn_3xxs) != PC_OK ||
        pc_kernel(mod, "q4_moe_dn_iq2_xs_dp4a", &k_mdn_2xs) != PC_OK ||
        pc_kernel(mod, "q4_moe_dn_q4_dp4a", &k_mdn_q4) != PC_OK) {
        q4_set_err(err, err_bytes, "pc_kernel: %s", pc_log());
        pc_unload(mod);
        return 1;
    }

    PcStream st = NULL;
    if (pc_stream(&st) != PC_OK) {
        q4_set_err(err, err_bytes, "pc_stream: %s", pc_log());
        pc_unload(mod);
        return 1;
    }

    const int ROWS = 35, COLS = 512, NB = 5;
    size_t grid_u32 = 0;
    const uint32_t *grids = qwen4_type_grid_table(&grid_u32);
    PcBuffer d_grids = 0, d_w = 0, d_deq = 0, d_x = 0, d_y1 = 0, d_y1r = 0, d_ynb = 0;
    PcBuffer d_xqs = 0, d_xdm = 0, d_ydp = 0, d_one = 0, d_act = 0, d_nact = 0, d_gtok = 0, d_mgu = 0, d_mdn = 0;
    PcBuffer d_hq8_qs = 0, d_hq8_dm = 0;
    uint8_t *raw = (uint8_t *)malloc((size_t)ROWS * (size_t)COLS * 4);
    float *cpu_deq = (float *)malloc((size_t)ROWS * (size_t)COLS * sizeof(float));
    float *gpu_deq = (float *)malloc((size_t)ROWS * (size_t)COLS * sizeof(float));
    float *h_x     = (float *)malloc((size_t)NB * (size_t)COLS * sizeof(float));
    float *h_xq8   = (float *)malloc((size_t)NB * (size_t)COLS * sizeof(float));
    uint32_t *h_xqs = (uint32_t *)malloc((size_t)NB * (size_t)(COLS / 32) * 8 * sizeof(uint32_t));
    uint32_t *h_xdm = (uint32_t *)malloc((size_t)NB * (size_t)(COLS / 32) * sizeof(uint32_t));
    float *h_y1    = (float *)malloc((size_t)ROWS * sizeof(float));
    float *h_y1r   = (float *)malloc((size_t)ROWS * sizeof(float));
    float *h_ynb   = (float *)malloc((size_t)NB * (size_t)ROWS * sizeof(float));
    float *h_ydp   = (float *)malloc((size_t)NB * (size_t)COLS * sizeof(float));
    int rc = 1;

    if (!raw || !cpu_deq || !gpu_deq || !h_x || !h_xq8 || !h_xqs || !h_xdm || !h_y1 || !h_y1r || !h_ynb || !h_ydp) {
        q4_set_err(err, err_bytes, "out of host memory in selftest");
        goto done;
    }
    int32_t one_init[4] = {1, 1, 1, 1};
    uint32_t act_init[2] = {(0u << 20) | (0u << 6) | 2u, 0u};
    int32_t nact_init[2] = {1, 0};
    uint32_t gtok_init[4] = {0u, 1u, 0u, 0u};
    int64_t x_blks = (int64_t)NB * (COLS / 32);
    if (pc_alloc(grid_u32 * sizeof(uint32_t), &d_grids) != PC_OK ||
        pc_alloc((size_t)ROWS * (size_t)COLS * 4, &d_w) != PC_OK ||
        pc_alloc((size_t)ROWS * (size_t)COLS * sizeof(float), &d_deq) != PC_OK ||
        pc_alloc((size_t)NB * (size_t)COLS * sizeof(float), &d_x) != PC_OK ||
        pc_alloc((size_t)ROWS * sizeof(float), &d_y1) != PC_OK ||
        pc_alloc((size_t)ROWS * sizeof(float), &d_y1r) != PC_OK ||
        pc_alloc((size_t)NB * (size_t)ROWS * sizeof(float), &d_ynb) != PC_OK ||
        pc_alloc((size_t)x_blks * 8 * sizeof(uint32_t), &d_xqs) != PC_OK ||
        pc_alloc((size_t)x_blks * sizeof(uint32_t), &d_xdm) != PC_OK ||
        pc_alloc((size_t)NB * (size_t)COLS * sizeof(float), &d_ydp) != PC_OK ||
        pc_alloc(sizeof one_init, &d_one) != PC_OK ||
        pc_alloc(sizeof act_init, &d_act) != PC_OK ||
        pc_alloc(sizeof nact_init, &d_nact) != PC_OK ||
        pc_alloc(sizeof gtok_init, &d_gtok) != PC_OK ||
        pc_alloc(2ULL * 32ULL * sizeof(float), &d_mgu) != PC_OK ||
        pc_alloc(2ULL * 8ULL * sizeof(uint32_t), &d_hq8_qs) != PC_OK ||
        pc_alloc(2ULL * sizeof(uint32_t), &d_hq8_dm) != PC_OK ||
        pc_alloc(2ULL * (size_t)COLS * sizeof(float), &d_mdn) != PC_OK ||
        pc_upload(d_grids, grids, grid_u32 * sizeof(uint32_t), st) != PC_OK ||
        pc_upload(d_one, one_init, sizeof one_init, st) != PC_OK ||
        pc_upload(d_act, act_init, sizeof act_init, st) != PC_OK ||
        pc_upload(d_nact, nact_init, sizeof nact_init, st) != PC_OK ||
        pc_upload(d_gtok, gtok_init, sizeof gtok_init, st) != PC_OK) {
        q4_set_err(err, err_bytes, "CUDA alloc/upload failed in selftest: %s", pc_log());
        goto done;
    }

    for (int i = 0; i < NB * COLS; i++) {
        h_x[i] = sinf((float)(i + 1) * 0.137f) * 0.5f;
    }
    if (pc_upload(d_x, h_x, (size_t)NB * (size_t)COLS * sizeof(float), st) != PC_OK) {
        q4_set_err(err, err_bytes, "upload h_x failed: %s", pc_log());
        goto done;
    }
    {
        PcArg aq8[5] = {
            a_int(x_blks), a_view(d_x, 0, (int64_t)NB * COLS),
            a_view(d_one, 0, 1), a_view(d_xqs, 0, x_blks * 8), a_view(d_xdm, 0, x_blks)
        };
        if (pc_launch_groups(k_q81, (x_blks + 15) / 16, 128, aq8, 5, st) != PC_OK ||
            pc_download(h_xqs, d_xqs, (size_t)x_blks * 8 * sizeof(uint32_t), st) != PC_OK ||
            pc_download(h_xdm, d_xdm, (size_t)x_blks * sizeof(uint32_t), st) != PC_OK ||
            pc_sync_stream(st) != PC_OK) {
            q4_set_err(err, err_bytes, "q8_1 launch/download failed: %s", pc_log());
            goto done;
        }
        const int8_t *qs_i8 = (const int8_t *)h_xqs;
        for (int64_t blk = 0; blk < x_blks; blk++) {
            float dx = q4_host_fp16_to_f32((uint16_t)(h_xdm[blk] & 0xffffu));
            int16_t sum_got = (int16_t)(h_xdm[blk] >> 16);
            int sum_ref = 0;
            for (int j = 0; j < 32; j++) {
                int8_t qv = qs_i8[blk * 32 + j];
                sum_ref += (int)qv;
                float x_rec = (float)qv * dx;
                h_xq8[blk * 32 + j] = x_rec;
                if (fabsf(x_rec - h_x[blk * 32 + j]) > 0.004f) {
                    q4_set_err(err, err_bytes, "q8_1 quantize mismatch at blk=%lld j=%d: x=%g rec=%g",
                               (long long)blk, j, h_x[blk * 32 + j], x_rec);
                    goto done;
                }
            }
            if ((int)sum_got != sum_ref) {
                q4_set_err(err, err_bytes, "q8_1 sum_q mismatch at blk=%lld: got=%d ref=%d",
                           (long long)blk, (int)sum_got, sum_ref);
                goto done;
            }
        }
    }

    for (size_t ti = 0; ti < 20; ti++) {
        uint32_t qt = k_types[ti];
        int64_t rb = (int64_t)qwen4_type_row_bytes(qt, (uint64_t)COLS);
        size_t total_b = (size_t)ROWS * (size_t)rb;
        uint64_t rng = 0x123456789abcdef0ULL ^ ((uint64_t)qt * 0x9e3779b97f4a7c15ULL);

        for (size_t b = 0; b < total_b; b++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            raw[b] = (uint8_t)((rng * 2685821657736338717ULL) >> 56);
        }
        /* Scrub FP16/BF16/F32 scale slots so random exponent 31/255 never injects NaN/Inf! */
        if (qt == QWEN4_GGML_F32) {
            for (int i = 0; i < ROWS * COLS; i++) {
                float fv = cosf((float)(i + (int)qt) * 0.071f) * 0.75f;
                memcpy(raw + (size_t)i * 4, &fv, 4);
            }
        } else {
            for (size_t b = 0; b + 1 < total_b; b += 2) {
                uint16_t w16 = (uint16_t)raw[b] | ((uint16_t)raw[b + 1] << 8);
                /* Clamp exponent away from NaN/Inf and extreme overflow in BOTH F16 and BF16 */
                if (qt == QWEN4_GGML_BF16) {
                    uint16_t exp8 = (w16 >> 7) & 0xffu;
                    if (exp8 == 0xffu || exp8 > 130u || exp8 < 118u) {
                        w16 = (w16 & 0x807fu) | (125u << 7);
                    }
                } else {
                    uint16_t exp5 = (w16 >> 10) & 0x1fu;
                    if (exp5 >= 18u || exp5 == 0u) {
                        w16 = (w16 & 0x83ffu) | (12u << 10);
                    }
                }
                raw[b]     = (uint8_t)(w16 & 0xffu);
                raw[b + 1] = (uint8_t)(w16 >> 8);
            }
        }

        for (int r = 0; r < ROWS; r++) {
            if (qwen4_dequant_row_f32(qt, raw + (size_t)r * (size_t)rb, cpu_deq + (size_t)r * (size_t)COLS, COLS) != 0) {
                q4_set_err(err, err_bytes, "CPU dequant failed for type %s", qwen4_type_name(qt));
                goto done;
            }
        }

        if (pc_upload(d_w, raw, total_b, st) != PC_OK) {
            q4_set_err(err, err_bytes, "upload raw failed: %s", pc_log());
            goto done;
        }

        int64_t total_c8 = (int64_t)ROWS * (COLS / 8);
        PcArg a_deq[7] = {
            a_int(total_c8), a_int((int64_t)qt), a_int(COLS), a_int(rb),
            a_view(d_w, 0, (int64_t)(total_b / 2)),
            a_view(d_grids, 0, (int64_t)grid_u32),
            a_view(d_deq, 0, (int64_t)ROWS * COLS)
        };
        PcArg a_m1[10] = {
            a_int(ROWS), a_int(COLS), a_int((int64_t)qt), a_int(rb), a_f32(1.0f), a_int(0),
            a_view(d_w, 0, (int64_t)(total_b / 2)), a_view(d_grids, 0, (int64_t)grid_u32),
            a_view(d_x, 0, COLS), a_view(d_y1, 0, ROWS)
        };
        PcArg a_m1r[10] = {
            a_int(ROWS), a_int(COLS), a_int((int64_t)qt), a_int(rb), a_f32(1.0f), a_int(0),
            a_view(d_w, 0, (int64_t)(total_b / 2)), a_view(d_grids, 0, (int64_t)grid_u32),
            a_view(d_x, 0, COLS), a_view(d_y1r, 0, ROWS)
        };
        PcArg a_mnb[11] = {
            a_int(ROWS), a_int(COLS), a_int(NB), a_int((int64_t)qt), a_int(rb), a_f32(1.0f), a_int(0),
            a_view(d_w, 0, (int64_t)(total_b / 2)), a_view(d_grids, 0, (int64_t)grid_u32),
            a_view(d_x, 0, (int64_t)NB * COLS), a_view(d_ynb, 0, (int64_t)NB * ROWS)
        };

        if (pc_launch(k_deq, total_c8, 256, a_deq, 7, st) != PC_OK ||
            pc_launch_groups(k_mmvq, (ROWS + 3) / 4, 128, a_m1, 10, st) != PC_OK ||
            pc_launch_groups(k_mmvq_1r, ROWS, 128, a_m1r, 10, st) != PC_OK ||
            pc_launch_groups(k_mmvq_nb8, ((ROWS + 3) / 4) * ((NB + 7) / 8), 128, a_mnb, 11, st) != PC_OK ||
            pc_download(gpu_deq, d_deq, (size_t)ROWS * (size_t)COLS * sizeof(float), st) != PC_OK ||
            pc_download(h_y1, d_y1, (size_t)ROWS * sizeof(float), st) != PC_OK ||
            pc_download(h_y1r, d_y1r, (size_t)ROWS * sizeof(float), st) != PC_OK ||
            pc_download(h_ynb, d_ynb, (size_t)NB * (size_t)ROWS * sizeof(float), st) != PC_OK ||
            pc_sync_stream(st) != PC_OK) {
            q4_set_err(err, err_bytes, "CUDA selftest kernel failed on %s: %s", qwen4_type_name(qt), pc_log());
            goto done;
        }

        float max_deq_err = 0.0f;
        for (int i = 0; i < ROWS * COLS; i++) {
            float diff = fabsf(gpu_deq[i] - cpu_deq[i]);
            if (diff > max_deq_err) max_deq_err = diff;
        }
        if (max_deq_err > 1e-5f) {
            q4_set_err(err, err_bytes, "GPU dequant mismatch on %s: max_err=%g", qwen4_type_name(qt), max_deq_err);
            goto done;
        }

        for (int b = 0; b < NB; b++) {
            for (int r = 0; r < ROWS; r++) {
                double ref = 0.0;
                for (int c = 0; c < COLS; c++) {
                    ref += (double)cpu_deq[r * COLS + c] * (double)h_x[b * COLS + c];
                }
                float fref = (float)ref;
                float tol = 1e-3f + 2e-4f * fabsf(fref);
                if (b == 0) {
                    if (fabsf(h_y1[r] - fref) > tol || fabsf(h_y1r[r] - fref) > tol) {
                        q4_set_err(err, err_bytes, "mmvq mismatch on %s row %d: ref=%g y1=%g y1r=%g",
                                   qwen4_type_name(qt), r, fref, h_y1[r], h_y1r[r]);
                        goto done;
                    }
                }
                if (fabsf(h_ynb[b * ROWS + r] - fref) > tol) {
                    q4_set_err(err, err_bytes, "mmvq_nb8 mismatch on %s b=%d r=%d: ref=%g got=%g",
                               qwen4_type_name(qt), b, r, fref, h_ynb[b * ROWS + r]);
                    goto done;
                }
            }
        }

        /* Also verify zero-branch `cu_dp4a` dense & `__shared__`-LUT MoE kernels against `h_ynb`! */
        PcKernel k_dp = NULL;
        int64_t dp_groups = (ROWS + 3) / 4;
        if (qt == QWEN4_GGML_Q8_0)    { k_dp = k_dp80; dp_groups = ROWS; }
        if (qt == QWEN4_GGML_Q6_K)    k_dp = k_dp6k;
        if (qt == QWEN4_GGML_Q5_K)    k_dp = k_dp5k;
        if (qt == QWEN4_GGML_Q4_K)    k_dp = k_dp4k;
        if (qt == QWEN4_GGML_Q4_0)    k_dp = k_dp40;
        if (qt == QWEN4_GGML_IQ4_XS)  k_dp = k_dp4xs;
        if (qt == QWEN4_GGML_IQ4_NL)  k_dp = k_dp4nl;
        if (k_dp) {
            PcArg adp[10] = {
                a_int(ROWS), a_int(COLS), a_int(NB), a_int(rb), a_f32(1.0f), a_int(0),
                a_view(d_w, 0, (int64_t)(total_b / 2)),
                a_view(d_xqs, 0, x_blks * 8), a_view(d_xdm, 0, x_blks),
                a_view(d_ydp, 0, (int64_t)NB * ROWS)
            };
            if (pc_launch_groups(k_dp, dp_groups, 128, adp, 10, st) != PC_OK ||
                pc_download(h_ydp, d_ydp, (size_t)NB * (size_t)ROWS * sizeof(float), st) != PC_OK ||
                pc_sync_stream(st) != PC_OK) {
                q4_set_err(err, err_bytes, "dp4a kernel failed on %s: %s", qwen4_type_name(qt), pc_log());
                goto done;
            }
            for (int b = 0; b < NB; b++) {
                for (int r = 0; r < ROWS; r++) {
                    double q8_acc = 0.0;
                    for (int c = 0; c < COLS; c++) {
                        q8_acc += (double)cpu_deq[r * COLS + c] * (double)h_xq8[b * COLS + c];
                    }
                    float q8_ref = (float)q8_acc;
                    float tol_q8 = 1e-3f + 5e-4f * fabsf(q8_ref);
                    int idx = b * ROWS + r;
                    if (fabsf(h_ydp[idx] - q8_ref) > tol_q8) {
                        q4_set_err(err, err_bytes, "dp4a mismatch on %s b=%d r=%d: q8_ref=%g got=%g",
                                   qwen4_type_name(qt), b, r, q8_ref, h_ydp[idx]);
                        goto done;
                    }
                }
            }
        }

        if (qt == QWEN4_GGML_IQ2_XS || qt == QWEN4_GGML_IQ2_S || qt == QWEN4_GGML_IQ3_XXS ||
            qt == QWEN4_GGML_Q4_K   || qt == QWEN4_GGML_Q4_0) {
            const int MFF = 32; /* 32 rows < ROWS=35, 2 tokens (ce=2), 1 CTA of 256 threads + QFUSE */
            int is_q4 = (qt == QWEN4_GGML_Q4_K || qt == QWEN4_GGML_Q4_0);
            PcKernel k_gu = (qt == QWEN4_GGML_IQ2_XS) ? k_mgu_2xs :
                            ((qt == QWEN4_GGML_IQ2_S) ? k_mgu_2s :
                            ((qt == QWEN4_GGML_IQ3_XXS) ? k_mgu_3xxs : k_mgu_q4));
            PcKernel k_dn = (qt == QWEN4_GGML_IQ2_S) ? k_mdn_2s :
                            ((qt == QWEN4_GGML_IQ3_XXS) ? k_mdn_3xxs :
                            ((qt == QWEN4_GGML_IQ2_XS) ? k_mdn_2xs : k_mdn_q4));
            if (is_q4) {
                PcArg agu[16] = {
                    a_int(COLS), a_int(MFF), a_int(0), a_int(1), a_int((int64_t)qt), a_int(rb),
                    a_view(d_w, 0, (int64_t)(total_b / 2)), a_view(d_w, 0, (int64_t)(total_b / 2)),
                    a_view(d_act, 0, 2), a_view(d_nact, 0, 1), a_view(d_gtok, 0, 4),
                    a_view(d_xqs, 0, x_blks * 8), a_view(d_xdm, 0, x_blks), a_view(d_mgu, 0, 2 * MFF),
                    a_view(d_hq8_qs, 0, 16), a_view(d_hq8_dm, 0, 2)
                };
                PcArg adn[11] = {
                    a_int(MFF), a_int(COLS), a_int((int64_t)qt), a_int(rb),
                    a_view(d_w, 0, (int64_t)(total_b / 2)),
                    a_view(d_act, 0, 2), a_view(d_nact, 0, 1), a_view(d_gtok, 0, 4),
                    a_view(d_xqs, 0, x_blks * 8), a_view(d_xdm, 0, x_blks), a_view(d_mdn, 0, 2 * MFF)
                };
                int gu_thr = 256;
                if (pc_launch_groups(k_gu, (MFF + 31) / 32, gu_thr, agu, 16, st) != PC_OK ||
                    pc_launch_groups(k_dn, (MFF + 31) / 32, 256, adn, 11, st) != PC_OK) {
                    q4_set_err(err, err_bytes, "moe_q4_dp4a failed on %s: %s", qwen4_type_name(qt), pc_log());
                    goto done;
                }
            } else {
                PcArg agu[16] = {
                    a_int(COLS), a_int(MFF), a_int(0), a_int(1), a_int(rb),
                    a_view(d_w, 0, (int64_t)(total_b / 2)), a_view(d_w, 0, (int64_t)(total_b / 2)),
                    a_view(d_grids, 0, (int64_t)grid_u32),
                    a_view(d_act, 0, 2), a_view(d_nact, 0, 1), a_view(d_gtok, 0, 4),
                    a_view(d_xqs, 0, x_blks * 8), a_view(d_xdm, 0, x_blks), a_view(d_mgu, 0, 2 * MFF),
                    a_view(d_hq8_qs, 0, 16), a_view(d_hq8_dm, 0, 2)
                };
                PcArg adn[11] = {
                    a_int(MFF), a_int(COLS), a_int(rb),
                    a_view(d_w, 0, (int64_t)(total_b / 2)), a_view(d_grids, 0, (int64_t)grid_u32),
                    a_view(d_act, 0, 2), a_view(d_nact, 0, 1), a_view(d_gtok, 0, 4),
                    a_view(d_xqs, 0, x_blks * 8), a_view(d_xdm, 0, x_blks), a_view(d_mdn, 0, 2 * MFF)
                };
                int gu_thr = 512;
                if (pc_launch_groups(k_gu, (MFF + 31) / 32, gu_thr, agu, 16, st) != PC_OK ||
                    pc_launch_groups(k_dn, (MFF + 31) / 32, 256, adn, 11, st) != PC_OK) {
                    q4_set_err(err, err_bytes, "moe_iq_dp4a failed on %s: %s", qwen4_type_name(qt), pc_log());
                    goto done;
                }
            }
            float h_mgu_chk[64], h_mdn_chk[64];
            uint32_t h_mhq_qs[16], h_mhq_dm[2];
            if (pc_download(h_mgu_chk, d_mgu, sizeof h_mgu_chk, st) != PC_OK ||
                pc_download(h_mdn_chk, d_mdn, sizeof h_mdn_chk, st) != PC_OK ||
                pc_download(h_mhq_qs, d_hq8_qs, sizeof h_mhq_qs, st) != PC_OK ||
                pc_download(h_mhq_dm, d_hq8_dm, sizeof h_mhq_dm, st) != PC_OK ||
                pc_sync_stream(st) != PC_OK) {
                q4_set_err(err, err_bytes, "moe download/sync failed on %s: %s", qwen4_type_name(qt), pc_log());
                goto done;
            }
            const int8_t *mhq_i8 = (const int8_t *)h_mhq_qs;
            for (int b = 0; b < 2; b++) {
                float d_hq = q4_host_fp16_to_f32((uint16_t)(h_mhq_dm[b] & 0xffffu));
                float max_g = 0.0f;
                for (int r = 0; r < MFF; r++) {
                    float av = fabsf(h_mgu_chk[b * MFF + r]);
                    if (av > max_g) max_g = av;
                }
                for (int r = 0; r < MFF; r++) {
                    double q8_acc = 0.0;
                    for (int c = 0; c < COLS; c++) {
                        q8_acc += (double)cpu_deq[r * COLS + c] * (double)h_xq8[b * COLS + c];
                    }
                    float ref = (float)q8_acc;
                    float want_gu = (ref / (1.0f + expf(-ref))) * ref;
                    float rec_hq  = (float)mhq_i8[b * MFF + r] * d_hq;
                    int   hq_bad  = (max_g < 8000000.0f) && (fabsf(rec_hq - h_mgu_chk[b * MFF + r]) > (2e-3f + 0.012f * max_g));
                    if (fabsf(h_mgu_chk[b * MFF + r] - want_gu) > (2e-3f + 1e-3f * fabsf(want_gu)) ||
                        fabsf(h_mdn_chk[b * MFF + r] - ref) > (1e-3f + 5e-4f * fabsf(ref)) ||
                        hq_bad) {
                        q4_set_err(err, err_bytes, "moe_dp4a mismatch on %s b=%d r=%d: dn=%g want=%g gu=%g want_gu=%g rec_hq=%g",
                                   qwen4_type_name(qt), b, r, h_mdn_chk[b * MFF + r], ref, h_mgu_chk[b * MFF + r], want_gu, rec_hq);
                        goto done;
                    }
                }
            }
        }
    }

    /* Verify planar `Q4_S4` (`"Q4R2"` `148 x u32` = `37 x uint4` per 4-row x 256-col tile) CPU dequant + `q4_dp4a_q4s4`! */
    {
        const int S4_ROWS = 32;
        int64_t rb_s4 = (int64_t)qwen4_type_row_bytes(QWEN4_GGML_Q4_S4, (uint64_t)COLS);
        size_t tot_s4 = (size_t)S4_ROWS * (size_t)rb_s4;
        memset(raw, 0, tot_s4);
        int n_sb = COLS / 256;
        for (int rt = 0; rt < S4_ROWS / 4; rt++) {
            for (int sb = 0; sb < n_sb; sb++) {
                uint32_t *tile = (uint32_t *)(raw + ((size_t)rt * (size_t)n_sb + (size_t)sb) * 592ULL);
                for (int i = 0; i < 128; i++) tile[i] = 0x13579bdfu ^ (uint32_t)(i * 2654435761u + rt * 17 + sb * 31);
                for (int is = 0; is < 8; is++) {
                    tile[128 + is] = 0x05040302u + (uint32_t)(is * 0x01010101u);
                    tile[136 + is] = 0x02010301u;
                }
                for (int dr = 0; dr < 4; dr++) {
                    /* FP16 0x3000 = 0.125, 0x2c00 = 0.0625 */
                    tile[144 + dr] = 0x3000u | (0x2c00u << 16);
                }
            }
        }
        for (int r = 0; r < S4_ROWS; r++) {
            const uint8_t *tile_row = raw + (size_t)(r >> 2) * 4ULL * (size_t)rb_s4 + (size_t)(r & 3) * (size_t)rb_s4;
            /* Note: qwen4_dequant_row_f32 for Q4_S4 expects row pointer encoded or 4-row tile; test `q4_dp4a_q4s4` directly vs analytic tile formula! */
            (void)tile_row;
            for (int sb = 0; sb < n_sb; sb++) {
                const uint32_t *tile = (const uint32_t *)(raw + ((size_t)(r >> 2) * (size_t)n_sb + (size_t)sb) * 592ULL);
                int dr = r & 3;
                uint32_t dmw = tile[144 + dr];
                float d    = q4_host_fp16_to_f32((uint16_t)(dmw & 0xffffu));
                float dmin = q4_host_fp16_to_f32((uint16_t)(dmw >> 16));
                for (int is = 0; is < 8; is++) {
                    float dl = d * (float)((tile[128 + is] >> (dr * 8)) & 0xffu);
                    float ml = dmin * (float)((tile[136 + is] >> (dr * 8)) & 0xffu);
                    for (int sub4 = 0; sub4 < 4; sub4++) {
                        uint32_t qw = tile[(is * 4 + sub4) * 4 + dr];
                        for (int b = 0; b < 4; b++) {
                            cpu_deq[r * COLS + sb * 256 + is * 32 + sub4 * 8 + b]     = dl * (float)((qw >> (b * 8)) & 0xfu) - ml;
                            cpu_deq[r * COLS + sb * 256 + is * 32 + sub4 * 8 + 4 + b] = dl * (float)((qw >> (b * 8 + 4)) & 0xfu) - ml;
                        }
                    }
                }
            }
        }
        if (pc_upload(d_w, raw, tot_s4, st) != PC_OK) {
            q4_set_err(err, err_bytes, "upload raw s4 failed: %s", pc_log());
            goto done;
        }
        PcArg adp_s4[9] = {
            a_int(S4_ROWS), a_int(COLS), a_int(NB), a_f32(1.0f), a_int(0),
            a_view(d_w, 0, (int64_t)(tot_s4 / 4)),
            a_view(d_xqs, 0, x_blks * 8), a_view(d_xdm, 0, x_blks),
            a_view(d_ydp, 0, (int64_t)NB * S4_ROWS)
        };
        if (pc_launch_groups(k_dp4s4, (S4_ROWS + 15) / 16, 128, adp_s4, 9, st) != PC_OK ||
            pc_download(h_ydp, d_ydp, (size_t)NB * (size_t)S4_ROWS * sizeof(float), st) != PC_OK ||
            pc_sync_stream(st) != PC_OK) {
            q4_set_err(err, err_bytes, "q4_dp4a_q4s4 failed in selftest: %s", pc_log());
            goto done;
        }
        for (int b = 0; b < NB; b++) {
            for (int r = 0; r < S4_ROWS; r++) {
                double q8_acc = 0.0;
                for (int c = 0; c < COLS; c++) {
                    q8_acc += (double)cpu_deq[r * COLS + c] * (double)h_xq8[b * COLS + c];
                }
                float q8_ref = (float)q8_acc;
                float tol_q8 = 1e-3f + 5e-4f * fabsf(q8_ref);
                if (fabsf(h_ydp[b * S4_ROWS + r] - q8_ref) > tol_q8) {
                    q4_set_err(err, err_bytes, "q4_dp4a_q4s4 mismatch b=%d r=%d: ref=%g got=%g",
                               b, r, q8_ref, h_ydp[b * S4_ROWS + r]);
                    goto done;
                }
            }
        }
        /* Also test single-token `q4_dp4a_q4s4_1` (`64` threads, `8` rows/CTA)! */
        PcArg adp_s4_1[8] = {
            a_int(S4_ROWS), a_int(COLS), a_f32(1.0f), a_int(0),
            a_view(d_w, 0, (int64_t)(tot_s4 / 4)),
            a_view(d_xqs, 0, (COLS / 32) * 8), a_view(d_xdm, 0, COLS / 32),
            a_view(d_ydp, 0, S4_ROWS)
        };
        if (pc_launch_groups(k_dp4s4_1, (S4_ROWS + 7) / 8, 64, adp_s4_1, 8, st) != PC_OK ||
            pc_download(h_ydp, d_ydp, (size_t)S4_ROWS * sizeof(float), st) != PC_OK ||
            pc_sync_stream(st) != PC_OK) {
            q4_set_err(err, err_bytes, "q4_dp4a_q4s4_1 failed in selftest: %s", pc_log());
            goto done;
        }
        for (int r = 0; r < S4_ROWS; r++) {
            double q8_acc = 0.0;
            for (int c = 0; c < COLS; c++) q8_acc += (double)cpu_deq[r * COLS + c] * (double)h_xq8[c];
            float q8_ref = (float)q8_acc;
            if (fabsf(h_ydp[r] - q8_ref) > (1e-3f + 5e-4f * fabsf(q8_ref))) {
                q4_set_err(err, err_bytes, "q4_dp4a_q4s4_1 mismatch r=%d: ref=%g got=%g", r, q8_ref, h_ydp[r]);
                goto done;
            }
        }
    }
    rc = 0;

done:
    if (d_hq8_dm) pc_free(d_hq8_dm);
    if (d_hq8_qs) pc_free(d_hq8_qs);
    if (d_mdn)   pc_free(d_mdn);
    if (d_mgu)   pc_free(d_mgu);
    if (d_gtok)  pc_free(d_gtok);
    if (d_nact)  pc_free(d_nact);
    if (d_act)   pc_free(d_act);
    if (d_one)   pc_free(d_one);
    if (d_ydp)   pc_free(d_ydp);
    if (d_xdm)   pc_free(d_xdm);
    if (d_xqs)   pc_free(d_xqs);
    if (d_ynb)   pc_free(d_ynb);
    if (d_y1r)   pc_free(d_y1r);
    if (d_y1)    pc_free(d_y1);
    if (d_x)     pc_free(d_x);
    if (d_deq)   pc_free(d_deq);
    if (d_w)     pc_free(d_w);
    if (d_grids) pc_free(d_grids);
    free(h_ydp); free(h_ynb); free(h_y1r); free(h_y1); free(h_xdm); free(h_xqs); free(h_xq8); free(h_x);
    free(gpu_deq); free(cpu_deq); free(raw);
    if (st)  pc_destroy_stream(st);
    if (mod) pc_unload(mod);
    return rc;
}

int qwen4_test_quant_kernels(const char *kernel_path, char *err, size_t err_bytes) {
    return qwen4_cuda_selftest_quants(kernel_path, err, err_bytes);
}

/* ---- Session weight upload & memory budget setup ---- */

static int q4_prep_gpu_tensor(Qwen4Session *s, const Qwen4Tensor *src, int offload_host, Q4GpuTensor *dst) {
    memset(dst, 0, sizeof *dst);
    if (!src || !src->present) return 0;
    dst->present      = 1;
    dst->host_ptr     = src->data;
    dst->nbytes       = src->nbytes;
    dst->u16_count    = (int64_t)(src->nbytes / 2);
    dst->qtype        = src->type;
    dst->cols         = (int64_t)src->dims[0];
    dst->rows         = (src->ndims >= 2) ? (int64_t)src->dims[1] : 1;
    dst->depth        = (src->ndims >= 3) ? (int64_t)src->dims[2] : 1;
    dst->row_bytes    = (int64_t)qwen4_type_row_bytes(src->type, src->dims[0]);
    dst->host_offload = offload_host ? 1 : 0;

    if (!offload_host) {
        size_t alloc_b = (size_t)((src->nbytes + 15ULL) & ~15ULL);
        if (pc_alloc(alloc_b, &dst->dev) != PC_OK ||
            pc_upload(dst->dev, src->data, (size_t)src->nbytes, s->stream) != PC_OK) {
            q4_sess_err(s, "GPU weight upload failed (%llu bytes): %s",
                        (unsigned long long)src->nbytes, pc_log());
            return 1;
        }
    }
    return 0;
}

static void q4_free_gpu_tensor(Q4GpuTensor *t) {
    if (t && !t->aliased) {
        if (t->dev)           pc_free(t->dev);
        if (t->fp8_dev)       pc_free(t->fp8_dev);
        if (t->fp8_scales)    pc_free(t->fp8_scales);
        if (t->fp8_tmap)      pc_free(t->fp8_tmap);
        if (t->nvfp4_dev)     pc_free(t->nvfp4_dev);
        if (t->nvfp4_scales)  pc_free(t->nvfp4_scales);
        if (t->nvfp4_inv_pqs) pc_free(t->nvfp4_inv_pqs);
        if (t->mxfp8_dev)     pc_free(t->mxfp8_dev);
        if (t->mxfp8_scales)  pc_free(t->mxfp8_scales);
    }
    if (t) memset(t, 0, sizeof *t);
}

static size_t q4_count_1d_elems(const Qwen4Tensor *t) {
    if (!t || !t->present) return 0;
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->ndims; d++) n *= t->dims[d];
    return (size_t)((n + 3ULL) & ~3ULL);
}

static int q4_stage_1d_f32(const Qwen4Tensor *t, float *host_arena, size_t *cursor, PcBuffer base_dev, PcBuffer *out_dev) {
    *out_dev = 0;
    if (!t || !t->present) return 0;
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->ndims; d++) n *= t->dims[d];
    size_t aligned = (size_t)((n + 3ULL) & ~3ULL);
    float *dst = host_arena + *cursor;
    memset(dst, 0, aligned * sizeof(float));
    int be = qwen4_type_block_elems(t->type);
    if (be <= 0) return 1;
    if ((n % (uint64_t)be) == 0) {
        if (qwen4_dequant_row_f32(t->type, t->data, dst, (int64_t)n) != 0) return 1;
    } else {
        /* 2D small conv1d [kern=4, channels=8192] stored as F16/BF16/F32 */
        uint64_t rb = qwen4_type_row_bytes(t->type, t->dims[0]);
        uint64_t rows = n / t->dims[0];
        for (uint64_t r = 0; r < rows; r++) {
            if (qwen4_dequant_row_f32(t->type, t->data + r * rb, dst + r * t->dims[0], (int64_t)t->dims[0]) != 0) {
                return 1;
            }
        }
    }
    *out_dev = base_dev + (uint64_t)(*cursor * sizeof(float));
    *cursor += aligned;
    return 0;
}

typedef struct {
    int32_t pen_idx[Q4_VERIFY_SLOTS * Q4_MAX_PEN_TOKENS];
    float   pen_delta[Q4_VERIFY_SLOTS * Q4_MAX_PEN_TOKENS];
    int32_t argmax_out[Q4_MAX_BATCH_SLOTS + 4];
    float   argmax_probs[Q4_MAX_BATCH_SLOTS + 4];
    float   topk_vals[Q4_VERIFY_SLOTS * 64];
    int32_t topk_ids[Q4_VERIFY_SLOTS * 64];
} Q4SampPinned;

static void q4_release_raw_dev(Q4GpuTensor *t, int64_t *io_freed_bytes) {
    if (t && t->dev && !t->aliased) {
        size_t alloc_b = (size_t)((t->nbytes + 15ULL) & ~15ULL);
        pc_free(t->dev);
        t->dev = 0;
        if (io_freed_bytes) *io_freed_bytes += (int64_t)alloc_b;
    } else if (t) {
        t->dev = 0;
    }
}

static void q4_destroy_mtp_graphs(Qwen4Session *s) {
    if (!s) return;
    for (int dv = 0; dv < 2; dv++) {
        if (s->draft_graphs[dv]) {
            pc_graph_free(s->draft_graphs[dv]);
            s->draft_graphs[dv] = NULL;
        }
        for (int pa = 0; pa <= Q4_MAX_DRAFT; pa++) {
            if (s->mtp_init_graphs[dv][pa]) {
                pc_graph_free(s->mtp_init_graphs[dv][pa]);
                s->mtp_init_graphs[dv][pa] = NULL;
            }
        }
    }
    s->mtp_graph_dense     = -1;
    s->mtp_graph_btiles    = -1;
    s->mtp_graph_chain_max = -1;
}

static void q4_destroy_decode_graph(Qwen4Session *s) {
    if (!s) return;
    for (int m = 0; m < 4; m++) {
        for (int t = 0; t <= Q4_VERIFY_SLOTS; t++) {
            if (s->verify_graphs[m][t]) {
                pc_graph_free(s->verify_graphs[m][t]);
                s->verify_graphs[m][t] = NULL;
            }
            s->verify_graph_res_hc[m][t] = 0;
        }
    }
    s->graph_dense_mode = -1;
    s->graph_btiles     = -1;
    q4_destroy_mtp_graphs(s);
    if (s->dflash_draft_graph) {
        pc_graph_free(s->dflash_draft_graph);
        s->dflash_draft_graph = NULL;
    }
    for (int t = 0; t <= Q4_VERIFY_SLOTS; t++) {
        if (s->dflash_ctx_graphs[t]) {
            pc_graph_free(s->dflash_ctx_graphs[t]);
            s->dflash_ctx_graphs[t] = NULL;
        }
    }
}

static void q4_free_snap_s(Qwen4Session *s, Q4PrefixSnap *sn, int zeroize) {
    if (!sn) return;
    if (sn->tokens && sn->pos > 0) {
        psionic_secure_zero(sn->tokens, (size_t)sn->pos * sizeof(int32_t));
    }
    if (sn->tier == Q4_SNAP_TIER_G1 && sn->d_blob) {
        if (s && s->prefix_g1_used_bytes >= sn->blob_bytes) s->prefix_g1_used_bytes -= sn->blob_bytes;
        if (zeroize && sn->blob_bytes >= 4ULL) {
            PcStream zst = (s && s->prefix_copy_stream) ? s->prefix_copy_stream : (s ? s->stream : NULL);
            (void)pc_fill(sn->d_blob, 0, sn->blob_bytes / 4ULL, zst);
            if (zst) (void)pc_sync_stream(zst);
            if (s) s->prefix_zdr_zeroings++;
        }
        (void)pc_free(sn->d_blob);
        sn->d_blob = 0;
    } else if ((sn->tier == Q4_SNAP_TIER_G2_PINNED || sn->tier == Q4_SNAP_TIER_G2_HEAP) && sn->h_blob) {
        if (s && s->prefix_g2_used_bytes >= sn->blob_bytes) s->prefix_g2_used_bytes -= sn->blob_bytes;
        if (zeroize && sn->blob_bytes > 0) {
            psionic_secure_zero(sn->h_blob, sn->blob_bytes);
            if (s) s->prefix_zdr_zeroings++;
        }
        if (sn->tier == Q4_SNAP_TIER_G2_PINNED) (void)pc_host_free(sn->h_blob);
        else free(sn->h_blob);
        sn->h_blob = NULL;
    }
    if (zeroize && sn->logits && sn->logits_bytes_alloc) {
        psionic_secure_zero(sn->logits, sn->logits_bytes_alloc);
    }
    free(sn->tokens);
    free(sn->logits);
    psionic_secure_zero(sn, sizeof *sn);
}

static void q4_free_snap(Q4PrefixSnap *sn) {
    q4_free_snap_s(NULL, sn, 1);
}

typedef struct {
    int           valid;
    uint64_t      last_used;
    int           n_slots;
    int           k_ver; /* 1 = dense qwen4_step_slots, 2..4 = multi-slot MTP verify */
    uint64_t      sparse_lo;
    uint64_t      sparse_hi;
    int           enable_tbo;
    int           g_btiles;
    Qwen4Session *slots[Q4_MAX_BATCH_SLOTS];
    PcBuffer      kv_k0[Q4_MAX_BATCH_SLOTS];
    int           kv_mode[Q4_MAX_BATCH_SLOTS];
    PcGraph       graph;
} Q4SlotGraphEntry;

#define Q4_SGMV_N_SITES      7
#define Q4_SGMV_MAX_TOKENS   2048
#define Q4_SGMV_R_STRIDE     64
#define Q4_SGMV_SLAB_MAX_BLK 256
#define Q4_SLOT_LORA_DEFAULT  0
#define Q4_SLOT_LORA_BASE     1
#define Q4_SLOT_LORA_EXPLICIT 2

typedef struct Q4SharedGpuWeights {
    int         refcount;
    char        gguf_path[1024];
    char        mtp_path[1024];
    int         mtp_loaded;
    int         spec_ready;
    int         n_layers_load;
    int         offloaded_moe_layers;
    uint64_t    resident_moe_bytes;
    int64_t     turbo_net_delta;
    PcBuffer    d_grids;
    PcBuffer    d_f32_arena;
    size_t      f32_arena_bytes;
    PcBuffer    output_hc_norm;
    Q4GpuTensor tok_embd;
    Q4GpuTensor output;
    Q4GpuTensor output_hc_down;
    Q4GpuTensor output_hc_up;
    Q4GpuTensor ple_table_gpu;
    Q4CudaLayer layers[QWEN4_MAX_LAYERS];
    PcBuffer    d_router_bf16;
    int64_t     router_u32_count;
    PcBuffer    d_hc_q8s_qs;
    PcBuffer    d_hc_q8s_ds;
    int64_t     hc_q8s_blocks;
    int         mtp_dvocab_ready;
    PcBuffer    d_mtp_dvocab_qs;
    PcBuffer    d_mtp_dvocab_ds;
    PcBuffer    d_dvocab_ids;
    uint32_t   *h_dvocab_ids;
    int32_t    *dvocab_rev;
    Q4SlotGraphEntry slot_graphs[Q4_SLOT_GRAPH_CACHE];
    uint64_t    slot_graph_clock;

    /* IE-03 (psionic#1228): Shared CUDA-Graph-safe dynamic Multi-LoRA SGMV pool */
    int               sgmv_ready;
    int               sgmv_disabled_env;
    PsLoraAdapterPool sgmv_pool;
    PcBuffer          d_sgmv_slab;
    size_t            sgmv_slab_bytes;
    PcBuffer          d_sgmv_tables;
    size_t            sgmv_tables_bytes;
    PcBuffer          d_sgmv_r;
    int               sgmv_max_rank;
    int               sgmv_n_loaded;
    int               sgmv_ever_loaded;
    int               sgmv_has_gate;
    uint64_t          sgmv_slab_free_off[Q4_SGMV_SLAB_MAX_BLK];
    size_t            sgmv_slab_free_len[Q4_SGMV_SLAB_MAX_BLK];
    int               sgmv_slab_n_free;
    uint64_t          sgmv_adapter_off[PS_LORA_POOL_MAX];
    size_t            sgmv_adapter_len[PS_LORA_POOL_MAX];
    uint64_t          sgmv_table_epoch;
    uint64_t          sgmv_last_sig_hash;
    int               sgmv_last_n_slots;
    int               sgmv_tables_zeroed;
    char              sgmv_default_id[PS_LORA_ID_MAX];
    float             sgmv_default_scale;
    PsSlotLoraDesc   *h_sgmv_tables;
    uint64_t          cuda_graph_launches_total;
    uint64_t          cuda_graph_captures_total;
    int               is_safetensors_bundle;
    int               gdn_kv_grouped;
    int               use_dvocab_lm_head;
    Q4GpuTensor       dvocab_head;
    uint8_t          *in_dvocab;
    void             *bundle_mmaps[40];
    size_t            bundle_mmap_sizes[40];
    int               n_bundle_mmaps;
    PcBuffer          d_bundle_slab;
    uint64_t          bundle_slab_bytes;
    const uint16_t   *bundle_ple_shards[128];
    int64_t           bundle_ple_rows_per_shard;
    int               sm90_fp8_moe_ready;
    int               sm120_nvfp4_moe_ready;
    Qwen4Tensor       gguf_output;
} Q4SharedGpuWeights;

static void q4_destroy_slot_graphs(Qwen4Session *s) {
    if (!s || !s->shared_weights) return;
    Q4SharedGpuWeights *sw = s->shared_weights;
    for (int i = 0; i < Q4_SLOT_GRAPH_CACHE; i++) {
        if (sw->slot_graphs[i].graph) {
            pc_graph_free(sw->slot_graphs[i].graph);
            sw->slot_graphs[i].graph = NULL;
        }
        sw->slot_graphs[i].valid = 0;
    }
}

/* ---- IE-03 (psionic#1228): CUDA-Graph-Safe Dynamic SGMV Multi-LoRA Pool ---- */

static int q4_sgmv_site_index(PsLoraSite site) {
    switch (site) {
        case PS_LORA_SITE_ATTN_Q:      return 0;
        case PS_LORA_SITE_ATTN_K:      return 1;
        case PS_LORA_SITE_ATTN_V:      return 2;
        case PS_LORA_SITE_ATTN_OUTPUT: return 3;
        case PS_LORA_SITE_GDN_QKV:     return 4;
        case PS_LORA_SITE_ATTN_GATE:   return 5;
        case PS_LORA_SITE_GDN_OUT:     return 6;
        default:                       return -1;
    }
}

static PsLoraSite q4_sgmv_index_site(int idx) {
    static const PsLoraSite k_sites[Q4_SGMV_N_SITES] = {
        PS_LORA_SITE_ATTN_Q,
        PS_LORA_SITE_ATTN_K,
        PS_LORA_SITE_ATTN_V,
        PS_LORA_SITE_ATTN_OUTPUT,
        PS_LORA_SITE_GDN_QKV,
        PS_LORA_SITE_ATTN_GATE,
        PS_LORA_SITE_GDN_OUT
    };
    return (idx >= 0 && idx < Q4_SGMV_N_SITES) ? k_sites[idx] : PS_LORA_SITE_UNKNOWN;
}

static void q4_sgmv_slab_free_range(Q4SharedGpuWeights *sw, uint64_t off, size_t len) {
    if (!sw || len == 0) return;
    int pos = 0;
    while (pos < sw->sgmv_slab_n_free && sw->sgmv_slab_free_off[pos] < off) pos++;
    if (sw->sgmv_slab_n_free < Q4_SGMV_SLAB_MAX_BLK) {
        for (int i = sw->sgmv_slab_n_free; i > pos; i--) {
            sw->sgmv_slab_free_off[i] = sw->sgmv_slab_free_off[i - 1];
            sw->sgmv_slab_free_len[i] = sw->sgmv_slab_free_len[i - 1];
        }
        sw->sgmv_slab_free_off[pos] = off;
        sw->sgmv_slab_free_len[pos] = len;
        sw->sgmv_slab_n_free++;
    }
    /* Coalesce adjacent free ranges */
    int w = 0;
    for (int i = 0; i < sw->sgmv_slab_n_free; i++) {
        if (w > 0 && sw->sgmv_slab_free_off[w - 1] + sw->sgmv_slab_free_len[w - 1] == sw->sgmv_slab_free_off[i]) {
            sw->sgmv_slab_free_len[w - 1] += sw->sgmv_slab_free_len[i];
        } else {
            sw->sgmv_slab_free_off[w] = sw->sgmv_slab_free_off[i];
            sw->sgmv_slab_free_len[w] = sw->sgmv_slab_free_len[i];
            w++;
        }
    }
    sw->sgmv_slab_n_free = w;
}

static int q4_sgmv_slab_alloc_range(Q4SharedGpuWeights *sw, size_t len, uint64_t *out_off) {
    if (!sw || len == 0 || !out_off) return -1;
    size_t aligned = (len + 255u) & ~(size_t)255u;
    for (int i = 0; i < sw->sgmv_slab_n_free; i++) {
        if (sw->sgmv_slab_free_len[i] >= aligned) {
            uint64_t off = sw->sgmv_slab_free_off[i];
            sw->sgmv_slab_free_off[i] += aligned;
            sw->sgmv_slab_free_len[i] -= aligned;
            if (sw->sgmv_slab_free_len[i] == 0) {
                for (int j = i; j + 1 < sw->sgmv_slab_n_free; j++) {
                    sw->sgmv_slab_free_off[j] = sw->sgmv_slab_free_off[j + 1];
                    sw->sgmv_slab_free_len[j] = sw->sgmv_slab_free_len[j + 1];
                }
                sw->sgmv_slab_n_free--;
            }
            *out_off = off;
            return 0;
        }
    }
    return -1;
}

static void q4_sgmv_on_adapter_free(PsLoraAdapter *adapter, void *ctx) {
    Q4SharedGpuWeights *sw = (Q4SharedGpuWeights *)ctx;
    if (!sw || !adapter) return;
    ptrdiff_t idx = adapter - sw->sgmv_pool.entries;
    if (idx >= 0 && idx < PS_LORA_POOL_MAX && sw->sgmv_adapter_len[idx] > 0) {
        q4_sgmv_slab_free_range(sw, sw->sgmv_adapter_off[idx], sw->sgmv_adapter_len[idx]);
        sw->sgmv_adapter_off[idx] = 0;
        sw->sgmv_adapter_len[idx] = 0;
    }
    if (sw->sgmv_n_loaded > 0) sw->sgmv_n_loaded--;
    sw->sgmv_table_epoch++;
}

static void q4_sgmv_destroy(Q4SharedGpuWeights *sw) {
    if (!sw) return;
    if (sw->sgmv_pool.initialized) {
        ps_lora_pool_destroy(&sw->sgmv_pool);
    }
    if (sw->d_sgmv_slab)   { pc_free(sw->d_sgmv_slab);   sw->d_sgmv_slab = 0; }
    if (sw->d_sgmv_tables) { pc_free(sw->d_sgmv_tables); sw->d_sgmv_tables = 0; }
    if (sw->d_sgmv_r)      { pc_free(sw->d_sgmv_r);      sw->d_sgmv_r = 0; }
    free(sw->h_sgmv_tables);
    sw->h_sgmv_tables = NULL;
    sw->sgmv_ready = 0;
}

static void q4_sgmv_init(Qwen4Session *s) {
    if (!s || !s->shared_weights || s->shared_weights->sgmv_ready) return;
    Q4SharedGpuWeights *sw = s->shared_weights;
    const char *dis = getenv("QWEN4_SGMV_DISABLE");
    if (dis && atoi(dis) != 0) {
        sw->sgmv_disabled_env = 1;
        return;
    }
    if (!s->kernels[Q4K_SGMV_LORA_RANK32_A] || !s->kernels[Q4K_SGMV_LORA_RANK32_B]) return;

    size_t vfree = 0, vtot = 0;
    pc_memory(&vfree, &vtot);
    size_t slab_mb = 256u;
    if (vfree >= 16ULL * 1024ULL * 1024ULL * 1024ULL) slab_mb = 1024u;
    else if (vfree >= 4ULL * 1024ULL * 1024ULL * 1024ULL) slab_mb = 256u;
    else slab_mb = 64u;
    const char *env_mb = getenv("QWEN4_LORA_VRAM_MB");
    if (env_mb && atoi(env_mb) >= 16) slab_mb = (size_t)atoi(env_mb);
    size_t slab_bytes = slab_mb * 1024ULL * 1024ULL;
    if (vfree > 512ULL * 1024ULL * 1024ULL && slab_bytes > vfree / 4u) {
        slab_bytes = (vfree / 4u) & ~(size_t)((16ULL * 1024ULL * 1024ULL) - 1u);
        if (slab_bytes < 32ULL * 1024ULL * 1024ULL) slab_bytes = 32ULL * 1024ULL * 1024ULL;
    }

    size_t tbl_count = (size_t)QWEN4_MAX_LAYERS * (size_t)Q4_SGMV_N_SITES * (size_t)PS_BATCH_MAX_SLOTS;
    size_t tbl_bytes = tbl_count * sizeof(PsSlotLoraDesc);
    size_t r_bytes   = (size_t)Q4_SGMV_MAX_TOKENS * (size_t)Q4_SGMV_R_STRIDE * sizeof(float);

    sw->h_sgmv_tables = (PsSlotLoraDesc *)calloc(tbl_count, sizeof(PsSlotLoraDesc));
    if (!sw->h_sgmv_tables) return;
    if (pc_alloc(slab_bytes, &sw->d_sgmv_slab) != PC_OK ||
        pc_alloc(tbl_bytes,  &sw->d_sgmv_tables) != PC_OK ||
        pc_alloc(r_bytes,    &sw->d_sgmv_r) != PC_OK) {
        q4_sgmv_destroy(sw);
        return;
    }
    if (pc_upload(sw->d_sgmv_tables, sw->h_sgmv_tables, tbl_bytes, s->stream) != PC_OK) {
        q4_sgmv_destroy(sw);
        return;
    }
    if (ps_lora_pool_init(&sw->sgmv_pool, slab_bytes) != 0) {
        q4_sgmv_destroy(sw);
        return;
    }
    sw->sgmv_pool.on_adapter_free     = q4_sgmv_on_adapter_free;
    sw->sgmv_pool.on_adapter_free_ctx = sw;
    sw->sgmv_slab_bytes       = slab_bytes;
    sw->sgmv_tables_bytes     = tbl_bytes;
    sw->sgmv_max_rank         = 32;
    sw->sgmv_slab_free_off[0] = 0;
    sw->sgmv_slab_free_len[0] = slab_bytes;
    sw->sgmv_slab_n_free      = 1;
    sw->sgmv_table_epoch      = 1;
    sw->sgmv_last_sig_hash    = 0;
    sw->sgmv_last_n_slots     = 0;
    sw->sgmv_tables_zeroed    = 1;
    sw->sgmv_default_scale    = 1.0f;
    sw->sgmv_ready            = 1;
    s->allocated_gpu_bytes   += (uint64_t)(slab_bytes + tbl_bytes + r_bytes);
}

static inline int q4_sgmv_hooks_active(const Qwen4Session *s) {
    return (s && s->shared_weights && s->shared_weights->sgmv_ready &&
            s->shared_weights->sgmv_ever_loaded &&
            !s->has_legacy_lora_binds) ? 1 : 0;
}

static uint64_t q4_sgmv_fnv1a_str(uint64_t h, const char *str) {
    if (!str) return h ^ 0xffULL;
    for (const unsigned char *p = (const unsigned char *)str; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    h ^= 0xffULL;
    h *= 1099511628211ULL;
    return h;
}

static const char *q4_sgmv_effective_slot_id(const Q4SharedGpuWeights *sw, const Qwen4Session *slot, float *out_scale) {
    if (out_scale) *out_scale = 1.0f;
    if (!sw || !slot) return NULL;
    if (slot->slot_lora_mode == Q4_SLOT_LORA_BASE) {
        return NULL;
    }
    if (slot->slot_lora_mode == Q4_SLOT_LORA_EXPLICIT) {
        if (out_scale) *out_scale = (slot->slot_lora_scale > 0.0f) ? slot->slot_lora_scale : 1.0f;
        return slot->slot_lora_id[0] ? slot->slot_lora_id : NULL;
    }
    if (sw->sgmv_default_id[0]) {
        if (out_scale) *out_scale = (sw->sgmv_default_scale > 0.0f) ? sw->sgmv_default_scale : 1.0f;
        return sw->sgmv_default_id;
    }
    return NULL;
}

/* Uploads per-slot PsSlotLoraDesc tables asynchronously into fixed-address d_sgmv_tables
   ONLY when slot adapter bindings or pool epoch changed (0 bytes H2D in steady state;
   zero CUDA Graph invalidation or recapture!). */
static int q4_sgmv_sync_tables(Qwen4Session *s, Qwen4Session **slots, int n_slots) {
    if (!q4_sgmv_hooks_active(s) || !slots || n_slots < 1) return 0;
    Q4SharedGpuWeights *sw = s->shared_weights;
    if (n_slots > PS_BATCH_MAX_SLOTS) n_slots = PS_BATCH_MAX_SLOTS;

    const char *ids[PS_BATCH_MAX_SLOTS];
    float       scales[PS_BATCH_MAX_SLOTS];
    int         any_active = 0;
    uint64_t    h = 14695981039346656037ULL ^ sw->sgmv_table_epoch ^ ((uint64_t)n_slots << 32);
    h *= 1099511628211ULL;

    for (int j = 0; j < n_slots; j++) {
        scales[j] = 1.0f;
        ids[j] = q4_sgmv_effective_slot_id(sw, slots[j], &scales[j]);
        if (ids[j] && ids[j][0]) any_active = 1;
        h = q4_sgmv_fnv1a_str(h, ids[j]);
        uint32_t sb = 0;
        memcpy(&sb, &scales[j], sizeof sb);
        h ^= (uint64_t)sb;
        h *= 1099511628211ULL;
    }
    if (h == 0) h = 1ULL;

    if (!any_active && sw->sgmv_tables_zeroed) {
        sw->sgmv_last_sig_hash = h;
        sw->sgmv_last_n_slots  = n_slots;
        return 0;
    }
    if (h == sw->sgmv_last_sig_hash && n_slots == sw->sgmv_last_n_slots) {
        return 0;
    }

    int n_layers = (int)s->gguf.hp.n_layer;
    if (n_layers > QWEN4_MAX_LAYERS) n_layers = QWEN4_MAX_LAYERS;
    size_t active_descs = (size_t)n_layers * (size_t)Q4_SGMV_N_SITES * (size_t)PS_BATCH_MAX_SLOTS;
    size_t active_bytes = active_descs * sizeof(PsSlotLoraDesc);

    memset(sw->h_sgmv_tables, 0, active_bytes);
    if (any_active) {
        for (int il = 0; il < n_layers; il++) {
            for (int si = 0; si < Q4_SGMV_N_SITES; si++) {
                PsSlotLoraTable tbl;
                if (ps_lora_pool_build_table_for_ids(&sw->sgmv_pool, il, q4_sgmv_index_site(si),
                                                     ids, scales, n_slots, 1, &tbl) == 0) {
                    size_t off = ((size_t)il * (size_t)Q4_SGMV_N_SITES + (size_t)si) * (size_t)PS_BATCH_MAX_SLOTS;
                    memcpy(sw->h_sgmv_tables + off, tbl.slots, (size_t)n_slots * sizeof(PsSlotLoraDesc));
                }
            }
        }
    }
    if (pc_upload(sw->d_sgmv_tables, sw->h_sgmv_tables, active_bytes, s->stream) != PC_OK) {
        return 1;
    }
    sw->sgmv_last_sig_hash = h;
    sw->sgmv_last_n_slots  = n_slots;
    sw->sgmv_tables_zeroed = any_active ? 0 : 1;
    return 0;
}

static int q4_sgmv_lora_rank32(Qwen4Session *s, int layer_idx, PsLoraSite site,
                               PcBuffer d_x, uint64_t x_byte_off,
                               PcBuffer d_out, uint64_t out_byte_off,
                               int n_tokens, int in_dim, int out_dim,
                               int out_stride, int out_col_off,
                               int broadcast_slot, float scale_out) {
    if (!q4_sgmv_hooks_active(s) || n_tokens <= 0) return 0;
    int si = q4_sgmv_site_index(site);
    if (si < 0 || layer_idx < 0 || layer_idx >= QWEN4_MAX_LAYERS) return 0;
    Q4SharedGpuWeights *sw = s->shared_weights;
    if (!sw->d_sgmv_slab || !sw->d_sgmv_tables || !sw->d_sgmv_r) return 0;

    int max_rank = sw->sgmv_max_rank > 0 ? sw->sgmv_max_rank : 32;
    uint64_t desc_boff = ((uint64_t)layer_idx * (uint64_t)Q4_SGMV_N_SITES + (uint64_t)si) *
                         (uint64_t)PS_BATCH_MAX_SLOTS * sizeof(PsSlotLoraDesc);
    int64_t desc_u32_cnt = (int64_t)PS_BATCH_MAX_SLOTS * 8;
    int64_t slab_f32_cnt = (int64_t)(sw->sgmv_slab_bytes / sizeof(float));
    int64_t base_lo = (int64_t)((uint64_t)sw->d_sgmv_slab & 0xFFFFFFFFULL);
    int64_t base_hi = (int64_t)(((uint64_t)sw->d_sgmv_slab >> 32) & 0xFFFFFFFFULL);

    int done = 0;
    while (done < n_tokens) {
        int chunk = n_tokens - done;
        if (chunk > Q4_SGMV_MAX_TOKENS) chunk = Q4_SGMV_MAX_TOKENS;
        uint64_t cx_off = x_byte_off + (uint64_t)done * (uint64_t)in_dim * sizeof(float);
        uint64_t cy_off = out_byte_off + (uint64_t)done * (uint64_t)out_stride * sizeof(float);
        int bcast = broadcast_slot ? 1 : 0;

        PcArg aa[11] = {
            a_int(chunk), a_int(max_rank), a_int(Q4_SGMV_R_STRIDE), a_int(in_dim),
            a_int(bcast), a_int(base_lo), a_int(base_hi),
            a_view(sw->d_sgmv_tables, desc_boff, desc_u32_cnt),
            a_view(sw->d_sgmv_slab,   0,         slab_f32_cnt),
            a_view(d_x,               cx_off,    (int64_t)chunk * in_dim),
            a_view(sw->d_sgmv_r,      0,         (int64_t)chunk * Q4_SGMV_R_STRIDE)
        };
        if (q4_call(s, Q4K_SGMV_LORA_RANK32_A, (int64_t)chunk * max_rank, 11, aa)) return 1;

        int64_t out_tiles = ((int64_t)(out_dim / 2) + 127) / 128;
        PcArg ab[13] = {
            a_int(chunk), a_int(out_dim), a_int(Q4_SGMV_R_STRIDE),
            a_int(out_stride), a_int(out_col_off), a_int(bcast), a_f32(scale_out),
            a_int(base_lo), a_int(base_hi),
            a_view(sw->d_sgmv_tables, desc_boff, desc_u32_cnt),
            a_view(sw->d_sgmv_slab,   0,         slab_f32_cnt),
            a_view(sw->d_sgmv_r,      0,         (int64_t)chunk * Q4_SGMV_R_STRIDE),
            a_view(d_out,             cy_off,    (int64_t)chunk * out_stride)
        };
        if (q4_call(s, Q4K_SGMV_LORA_RANK32_B, (int64_t)chunk * out_tiles, 13, ab)) return 1;
        done += chunk;
    }
    return 0;
}

#define Q4_MAX_SHARED_WEIGHTS 8
static Q4SharedGpuWeights *g_shared_weights[Q4_MAX_SHARED_WEIGHTS];
#ifndef _WIN32
static pthread_mutex_t g_shared_weights_mu = PTHREAD_MUTEX_INITIALIZER;
static void q4_sw_lock(void)   { pthread_mutex_lock(&g_shared_weights_mu); }
static void q4_sw_unlock(void) { pthread_mutex_unlock(&g_shared_weights_mu); }
#else
static void q4_sw_lock(void)   {}
static void q4_sw_unlock(void) {}
#endif

static void q4_rebind_host_ptrs(Qwen4Session *s, int n_layers_load) {
    s->tok_embd.host_ptr       = s->gguf.tok_embd.data;
    s->output_hc_down.host_ptr = s->gguf.output_hc_down.data;
    s->output_hc_up.host_ptr   = s->gguf.output_hc_up.data;
    s->output.host_ptr         = s->gguf.output_tied ? s->gguf.tok_embd.data : s->gguf.output.data;
    for (int il = 0; il < n_layers_load; il++) {
        const Qwen4LayerTensors *lt = &s->gguf.layers[il];
        Q4CudaLayer *L = &s->layers[il];
        L->ffn_gate_exps.host_ptr    = lt->ffn_gate_exps.data;
        L->ffn_up_exps.host_ptr      = lt->ffn_up_exps.data;
        L->ffn_gate_up_exps.host_ptr = lt->ffn_gate_up_exps.data;
        L->ffn_down_exps.host_ptr    = lt->ffn_down_exps.data;
    }
}

void qwen4_session_close(Qwen4Session *s) {
    if (!s) return;
    if (s->is_slot_clone) {
        q4_destroy_slot_graphs(s);
        q4_destroy_decode_graph(s);
        if (s->stream) pc_sync_stream(s->stream);
        for (int i = 0; i < Q4_MAX_SNAPS; i++) q4_free_snap(&s->snaps[i]);
        free(s->live_tokens);
        free(s->h_batch_pos);
        free(s->h_batch_ple_prev);
        free(s->h_batch_ple_rows);
        if (s->h_logits) pc_host_free(s->h_logits);
        if (s->d_logits) pc_free(s->d_logits);
        if (s->d_gdn_state) pc_free(s->d_gdn_state);
        if (s->d_gdn_conv_hist) pc_free(s->d_gdn_conv_hist);
        if (s->d_ple_conv_hist) pc_free(s->d_ple_conv_hist);
        if (s->d_mtp_h_nextn) pc_free(s->d_mtp_h_nextn);
        if (s->d_mtp_pend_h) pc_free(s->d_mtp_pend_h);
        if (s->owns_verify_ring) {
            if (s->d_gdn_rank1_log)      pc_free(s->d_gdn_rank1_log);
            if (s->d_ring_gdn_conv_hist) pc_free(s->d_ring_gdn_conv_hist);
            if (s->d_ring_ple_conv_hist) pc_free(s->d_ring_ple_conv_hist);
            if (s->d_ring_trunk_hc)      pc_free(s->d_ring_trunk_hc);
            if (s->d_mtp_draft_h)        pc_free(s->d_mtp_draft_h);
        }
        if (s->d_cell_pos3d) pc_free(s->d_cell_pos3d);
        if (s->d_mtp_cell_pos3d) pc_free(s->d_mtp_cell_pos3d);
        for (int a = 0; a < s->n_attn_all; a++) {
            if (s->d_kv_k[a])       pc_free(s->d_kv_k[a]);
            if (s->d_kv_v[a])       pc_free(s->d_kv_v[a]);
            if (s->d_idx_k_raw[a])  pc_free(s->d_idx_k_raw[a]);
            if (s->d_idx_k_pool[a]) pc_free(s->d_idx_k_pool[a]);
        }
        free(s);
        return;
    }
    qwen4_session_unload_lora(s);
    q4_destroy_slot_graphs(s);
    q4_destroy_decode_graph(s);
    if (s->stream) pc_sync_stream(s->stream);
    if (s->aux_stream) pc_sync_stream(s->aux_stream);
    if (s->ple_stream) pc_sync_stream(s->ple_stream);
    if (s->prefix_copy_stream) pc_sync_stream(s->prefix_copy_stream);

    for (int i = 0; i < Q4_MAX_SNAPS; i++) q4_free_snap_s(s, &s->snaps[i], 1);
    free(s->live_tokens);
    free(s->debug_kpool_f32);
    free(s->debug_kpool_u16);
    free(s->h_dvocab_ids);
    free(s->dvocab_rev);
    free(s->h_pen_counts);
    free(s->h_pen_uniq);
    free(s->mtp_p_draft);
    free(s->mtp_p_target);
    free(s->sample_work_idx);
    free(s->h_batch_pos);
    free(s->h_batch_ple_prev);
    free(s->h_batch_ple_rows);

    if (s->shared_weights) {
        q4_sw_lock();
        Q4SharedGpuWeights *sw = s->shared_weights;
        s->shared_weights = NULL;
        sw->refcount--;
        if (sw->refcount > 0) {
            q4_sw_unlock();
            memset(&s->tok_embd, 0, sizeof s->tok_embd);
            memset(&s->output, 0, sizeof s->output);
            memset(&s->output_hc_down, 0, sizeof s->output_hc_down);
            memset(&s->output_hc_up, 0, sizeof s->output_hc_up);
            memset(&s->ple_table_gpu, 0, sizeof s->ple_table_gpu);
            memset(&s->dvocab_head, 0, sizeof s->dvocab_head);
            memset(s->layers, 0, sizeof s->layers);
            memset(s->bundle_mmaps, 0, sizeof s->bundle_mmaps);
            s->n_bundle_mmaps = 0;
            s->d_grids = 0;
            s->d_f32_arena = 0;
            s->d_router_bf16 = 0;
            s->d_hc_q8s_qs = 0;
            s->d_hc_q8s_ds = 0;
            s->d_mtp_dvocab_qs = 0;
            s->d_mtp_dvocab_ds = 0;
            s->d_dvocab_ids = 0;
            s->d_bundle_slab = 0;
            s->bundle_slab_bytes = 0;
        } else {
            for (int i = 0; i < Q4_MAX_SHARED_WEIGHTS; i++) {
                if (g_shared_weights[i] == sw) g_shared_weights[i] = NULL;
            }
            q4_sw_unlock();
            q4_sgmv_destroy(sw);
            memcpy(s->bundle_mmaps, sw->bundle_mmaps, sizeof s->bundle_mmaps);
            memcpy(s->bundle_mmap_sizes, sw->bundle_mmap_sizes, sizeof s->bundle_mmap_sizes);
            s->n_bundle_mmaps = sw->n_bundle_mmaps;
            free(sw->h_dvocab_ids);
            free(sw->dvocab_rev);
            free(sw->in_dvocab);
            free(sw);
        }
    }

    free(s->in_dvocab);
    q4_free_gpu_tensor(&s->tok_embd);
    q4_free_gpu_tensor(&s->output);
    q4_free_gpu_tensor(&s->output_hc_down);
    q4_free_gpu_tensor(&s->output_hc_up);
    q4_free_gpu_tensor(&s->ple_table_gpu);
    q4_free_gpu_tensor(&s->dvocab_head);

    for (int il = 0; il < QWEN4_MAX_LAYERS; il++) {
        Q4CudaLayer *L = &s->layers[il];
        q4_free_gpu_tensor(&L->hc_attn_up);
        q4_free_gpu_tensor(&L->hc_attn_down_inject);
        q4_free_gpu_tensor(&L->hc_attn_down);
        q4_free_gpu_tensor(&L->hc_attn_inject);
        q4_free_gpu_tensor(&L->hc_ffn_up);
        q4_free_gpu_tensor(&L->hc_ffn_down_inject);
        q4_free_gpu_tensor(&L->hc_ffn_down);
        q4_free_gpu_tensor(&L->hc_ffn_inject);
        q4_free_gpu_tensor(&L->attn_qkv_gate);
        q4_free_gpu_tensor(&L->attn_qkv);
        q4_free_gpu_tensor(&L->attn_gate);
        q4_free_gpu_tensor(&L->ssm_beta_alpha);
        q4_free_gpu_tensor(&L->ssm_beta);
        q4_free_gpu_tensor(&L->ssm_alpha);
        q4_free_gpu_tensor(&L->ssm_out);
        q4_free_gpu_tensor(&L->attn_q);
        q4_free_gpu_tensor(&L->attn_k);
        q4_free_gpu_tensor(&L->attn_v);
        q4_free_gpu_tensor(&L->attn_output);
        q4_free_gpu_tensor(&L->indexer_q_proj);
        q4_free_gpu_tensor(&L->indexer_k_proj);
        q4_free_gpu_tensor(&L->ple_key);
        q4_free_gpu_tensor(&L->ple_value);
        q4_free_gpu_tensor(&L->ffn_gate_inp);
        q4_free_gpu_tensor(&L->ffn_gate_exps);
        q4_free_gpu_tensor(&L->ffn_up_exps);
        q4_free_gpu_tensor(&L->ffn_gate_up_exps);
        q4_free_gpu_tensor(&L->ffn_down_exps);
        q4_free_gpu_tensor(&L->ffn_gate_inp_shexp);
        q4_free_gpu_tensor(&L->ffn_gate_up_shexp);
        q4_free_gpu_tensor(&L->ffn_gate_shexp);
        q4_free_gpu_tensor(&L->ffn_up_shexp);
        q4_free_gpu_tensor(&L->ffn_down_shexp);
        q4_free_gpu_tensor(&L->ffn_gate);
        q4_free_gpu_tensor(&L->ffn_up);
        q4_free_gpu_tensor(&L->ffn_down);
        q4_free_gpu_tensor(&L->nextn_eh_proj);
        q4_free_gpu_tensor(&L->nextn_hc_head_down);
        q4_free_gpu_tensor(&L->nextn_hc_head_up);
    }

#define Q4_FREE_DEV(b) do { if (s->b) { pc_free(s->b); s->b = 0; } } while (0)
    Q4_FREE_DEV(d_grids);
    Q4_FREE_DEV(d_f32_arena);
    Q4_FREE_DEV(d_router_bf16);
    Q4_FREE_DEV(d_bundle_slab);
    Q4_FREE_DEV(d_hc_q8s_qs);
    Q4_FREE_DEV(d_hc_q8s_ds);
    Q4_FREE_DEV(d_mtp_dvocab_qs);
    Q4_FREE_DEV(d_mtp_dvocab_ds);
    Q4_FREE_DEV(d_dvocab_ids);
    Q4_FREE_DEV(d_exp_stage_gu);
    Q4_FREE_DEV(d_exp_stage_up);
    Q4_FREE_DEV(d_exp_stage_down);
    Q4_FREE_DEV(d_exp_remap_ids);
    Q4_FREE_DEV(d_moe_full_stage);
    Q4_FREE_DEV(d_ple_emb);
    Q4_FREE_DEV(d_ple_row_ids);
    Q4_FREE_DEV(d_coop_sync);
    for (int i = 0; i < QWEN4_MAX_LAYERS; i++) {
        Q4_FREE_DEV(d_kv_k[i]);
        Q4_FREE_DEV(d_kv_v[i]);
        Q4_FREE_DEV(d_idx_k_raw[i]);
        Q4_FREE_DEV(d_idx_k_pool[i]);
    }
    Q4_FREE_DEV(d_cell_pos3d);
    Q4_FREE_DEV(d_mtp_cell_pos3d);
    Q4_FREE_DEV(d_gdn_state);
    Q4_FREE_DEV(d_gdn_raw_ho);
    Q4_FREE_DEV(d_gdn_rank1_log);
    Q4_FREE_DEV(d_gdn_conv_hist);
    Q4_FREE_DEV(d_ple_conv_hist);
    Q4_FREE_DEV(d_mtp_h_nextn);
    Q4_FREE_DEV(d_ring_gdn_conv_hist);
    Q4_FREE_DEV(d_ring_ple_conv_hist);
    Q4_FREE_DEV(d_ring_trunk_hc);
    Q4_FREE_DEV(d_xn_q8_qs);
    Q4_FREE_DEV(d_xn_q8_dm);
    Q4_FREE_DEV(d_x_q8_qs);
    Q4_FREE_DEV(d_x_q8_dm);
    Q4_FREE_DEV(d_sh_q8_qs);
    Q4_FREE_DEV(d_sh_q8_dm);
    Q4_FREE_DEV(d_moe_h_q8_qs);
    Q4_FREE_DEV(d_moe_h_q8_dm);
    Q4_FREE_DEV(d_x_bf16);
    Q4_FREE_DEV(d_moe_h_bf16);
    Q4_FREE_DEV(d_x_fp8);
    Q4_FREE_DEV(d_x_fp8_scales);
    Q4_FREE_DEV(d_moe_h_fp8);
    Q4_FREE_DEV(d_moe_h_fp8_scales);
    Q4_FREE_DEV(d_moe_h_fp8_tmap);
    for (int i = 0; i < 4; i++) {
        Q4_FREE_DEV(d_x_fp8_tmap128[i]);
        Q4_FREE_DEV(d_x_fp8_tmap32[i]);
    }
    Q4_FREE_DEV(d_x_nvfp4);
    Q4_FREE_DEV(d_x_nvfp4_scales);
    Q4_FREE_DEV(d_moe_h_nvfp4);
    Q4_FREE_DEV(d_moe_h_nvfp4_scales);
    Q4_FREE_DEV(d_x_mxfp8);
    Q4_FREE_DEV(d_x_mxfp8_scales);
    Q4_FREE_DEV(d_moe_tile_hist);
    Q4_FREE_DEV(d_moe_mma_tiles);
    Q4_FREE_DEV(d_always_one);
    Q4_FREE_DEV(d_draft_ctrl);
    Q4_FREE_DEV(d_draft_fstate);

    Q4_FREE_DEV(d_tok_ids);
    Q4_FREE_DEV(d_pos3d);
    Q4_FREE_DEV(d_has_mask);
    Q4_FREE_DEV(d_overrides);
    Q4_FREE_DEV(d_inp_embd);
    Q4_FREE_DEV(d_res_a);
    Q4_FREE_DEV(d_res_b);
    Q4_FREE_DEV(d_hc_xn);
    Q4_FREE_DEV(d_hc_down_buf);
    Q4_FREE_DEV(d_hc_lo);
    Q4_FREE_DEV(d_hc_inject);
    Q4_FREE_DEV(d_hc_inject_b);
    Q4_FREE_DEV(d_hc_gate);
    Q4_FREE_DEV(d_cur);
    Q4_FREE_DEV(d_sub_out);
    Q4_FREE_DEV(d_ple_key_raw);
    Q4_FREE_DEV(d_ple_key_norm);
    Q4_FREE_DEV(d_ple_q_norm);
    Q4_FREE_DEV(d_ple_val);
    Q4_FREE_DEV(d_ple_gated);
    Q4_FREE_DEV(d_ple_conv_in);
    Q4_FREE_DEV(d_qkv_buf);
    Q4_FREE_DEV(d_z_buf);
    Q4_FREE_DEV(d_conv_out);
    Q4_FREE_DEV(d_ba_buf);
    Q4_FREE_DEV(d_alpha_buf);
    Q4_FREE_DEV(d_gdn_out);
    Q4_FREE_DEV(d_attn_k_in);
    Q4_FREE_DEV(d_attn_v_in);
    Q4_FREE_DEV(d_attn_q);
    Q4_FREE_DEV(d_attn_gate);
    Q4_FREE_DEV(d_idx_k_raw_in);
    Q4_FREE_DEV(d_idx_q_raw);
    Q4_FREE_DEV(d_idx_q_rot);
    Q4_FREE_DEV(d_qsa_scores);
    Q4_FREE_DEV(d_sel_indices);
    Q4_FREE_DEV(d_sel_counts);
    Q4_FREE_DEV(d_sk_max);
    Q4_FREE_DEV(d_sk_sum);
    Q4_FREE_DEV(d_sk_out);
    Q4_FREE_DEV(d_attn_cur);
    Q4_FREE_DEV(d_moe_logits);
    Q4_FREE_DEV(d_moe_ids);
    Q4_FREE_DEV(d_moe_wts);
    Q4_FREE_DEV(d_moe_gather_tok);
    Q4_FREE_DEV(d_moe_scatter_slot);
    Q4_FREE_DEV(d_moe_active_exp);
    Q4_FREE_DEV(d_moe_n_active);
    Q4_FREE_DEV(d_moe_hidden);
    Q4_FREE_DEV(d_moe_slot_out);
    Q4_FREE_DEV(d_shexp_gate);
    Q4_FREE_DEV(d_shexp_up);
    Q4_FREE_DEV(d_shexp_mid);
    Q4_FREE_DEV(d_shexp_out);
    Q4_FREE_DEV(d_shexp_inpg);
    Q4_FREE_DEV(d_mtp_enorm);
    Q4_FREE_DEV(d_mtp_hnorm);
    Q4_FREE_DEV(d_mtp_eh_cat);
    Q4_FREE_DEV(d_mtp_draft_h);
    Q4_FREE_DEV(d_mtp_pend_h);
    Q4_FREE_DEV(d_logits);
    Q4_FREE_DEV(d_argmax_vals);
    Q4_FREE_DEV(d_argmax_ids);
    Q4_FREE_DEV(d_argmax_sums);
    Q4_FREE_DEV(d_argmax_out);
    Q4_FREE_DEV(d_argmax_probs);
    Q4_FREE_DEV(d_pen_idx);
    Q4_FREE_DEV(d_pen_delta);
    Q4_FREE_DEV(d_pen_orig);
    Q4_FREE_DEV(d_topk_s1_vals);
    Q4_FREE_DEV(d_topk_s1_ids);
    Q4_FREE_DEV(d_topk_vals);
    Q4_FREE_DEV(d_topk_ids);
    Q4_FREE_DEV(d_debug_qsa_cur);
    Q4_FREE_DEV(d_tree_masks);
    Q4_FREE_DEV(d_parent_slots);
    Q4_FREE_DEV(d_union_blocks);
    Q4_FREE_DEV(d_union_counts);
    Q4_FREE_DEV(d_df_q8s_qs);
    Q4_FREE_DEV(d_df_q8s_ds);
    Q4_FREE_DEV(d_df_bf16);
    Q4_FREE_DEV(d_df_pred_cb);
    Q4_FREE_DEV(d_df_succ_cb);
    Q4_FREE_DEV(d_df_inv_freq);
    Q4_FREE_DEV(d_df_k_ring);
    Q4_FREE_DEV(d_df_v_ring);
    Q4_FREE_DEV(d_df_supp_qs);
    Q4_FREE_DEV(d_df_supp_ds);
    Q4_FREE_DEV(d_df_supp_ids);
    Q4_FREE_DEV(d_df_in);
    Q4_FREE_DEV(d_df_ctx_ctrl);
    Q4_FREE_DEV(d_df_out);
    Q4_FREE_DEV(d_df_feat);
    Q4_FREE_DEV(d_df_ctx);
    Q4_FREE_DEV(d_df_x);
    Q4_FREE_DEV(d_df_n);
    Q4_FREE_DEV(d_df_y);
    Q4_FREE_DEV(d_df_cproj);
    Q4_FREE_DEV(d_df_f32_scr);
    Q4_FREE_DEV(d_df_mlp_h);
    Q4_FREE_DEV(d_df_q);
    Q4_FREE_DEV(d_df_k);
    Q4_FREE_DEV(d_df_v);
    Q4_FREE_DEV(d_df_swa_ws);
    Q4_FREE_DEV(d_df_logits);
    Q4_FREE_DEV(d_df_supp_lg);
    Q4_FREE_DEV(d_df_s1_vals);
    Q4_FREE_DEV(d_df_s1_ids);
    Q4_FREE_DEV(d_df_topk_vals);
    Q4_FREE_DEV(d_df_topk_ids);
    Q4_FREE_DEV(d_df_gproj);
    Q4_FREE_DEV(d_prescale_scr);
    Q4_FREE_DEV(d_slot_ptrs);
    Q4_FREE_DEV(d_rej_bmax);
    Q4_FREE_DEV(d_rej_bsum);
    Q4_FREE_DEV(d_rej_bgval);
    Q4_FREE_DEV(d_rej_bgid);
    Q4_FREE_DEV(d_rej_cand);
    Q4_FREE_DEV(d_rej_out);
    Q4_FREE_DEV(d_rej_draft);
    Q4_FREE_DEV(d_rej_dist_ids);
    Q4_FREE_DEV(d_rej_dist_probs);
#undef Q4_FREE_DEV

    if (s->ple_host_pinned)    pc_host_free(s->ple_host_pinned);
    if (s->h_logits)           pc_host_free(s->h_logits);
    if (s->h_step_meta)        pc_host_free(s->h_step_meta);
    if (s->h_samp_pinned)      pc_host_free(s->h_samp_pinned);
    if (s->h_df_pinned)        pc_host_free(s->h_df_pinned);
    if (s->h_exp_stage_pinned) pc_host_free(s->h_exp_stage_pinned);
    if (s->h_exp_ids_pinned)   pc_host_free(s->h_exp_ids_pinned);
    if (s->h_slot_ptrs_pinned) pc_host_free(s->h_slot_ptrs_pinned);
    free(s->lookup_keys);
    free(s->lookup_ends);
    free(s->dflash_in_dv);
    free(s->dflash_supp_stamp);

    if (s->tbo_stream_b) pc_sync_stream(s->tbo_stream_b);
    if (s->tbo_ev_a)     pc_destroy_event(s->tbo_ev_a);
    if (s->tbo_ev_b)     pc_destroy_event(s->tbo_ev_b);
    if (s->tbo_stream_b) pc_destroy_stream(s->tbo_stream_b);
    if (s->aux_fork_ev) pc_destroy_event(s->aux_fork_ev);
    if (s->aux_join_ev) pc_destroy_event(s->aux_join_ev);
    if (s->aux_stream)  pc_destroy_stream(s->aux_stream);
    for (int i = 0; i < Q4_SLOT_STREAMS; i++) {
        if (s->slot_streams[i]) pc_sync_stream(s->slot_streams[i]);
        if (s->slot_join_ev[i]) pc_destroy_event(s->slot_join_ev[i]);
        if (s->slot_streams[i]) pc_destroy_stream(s->slot_streams[i]);
    }
    if (s->ple_event)   pc_destroy_event(s->ple_event);
    if (s->prefix_copy_ev)     pc_destroy_event(s->prefix_copy_ev);
    if (s->prefix_copy_stream) pc_destroy_stream(s->prefix_copy_stream);
    if (s->ple_stream)  pc_destroy_stream(s->ple_stream);
    if (s->stream)      pc_destroy_stream(s->stream);
    if (s->module)     pc_unload(s->module);

    qwen4_dflash_close(&s->dflash_ck);

    if (s->vision_ready) qwen4_vision_free(&s->vision);
    if (s->tok_ready) qwen4_tokenizer_free(&s->tok);
#ifndef _WIN32
    for (int i = 0; i < s->n_bundle_mmaps; i++) {
        if (s->bundle_mmaps[i] && s->bundle_mmap_sizes[i] > 0) {
            munmap(s->bundle_mmaps[i], s->bundle_mmap_sizes[i]);
        }
    }
#endif
    qwen4_gguf_close(&s->gguf);
    free(s);
}

static void q4_warm_spec_graphs(Qwen4Session *s);

static double q4_device_peak_bw_gbps(const PcDeviceInfo *di) {
    if (di && di->mem_clock_khz > 0 && di->mem_bus_bits > 0) {
        double gbps = 2.0 * (double)di->mem_clock_khz * 1e3 * ((double)di->mem_bus_bits / 8.0) / 1e9;
        if (gbps >= 150.0 && gbps <= 16000.0) return gbps;
    }
    return 716.8;
}

static void q4_init_cuda_spec_ctrl(Qwen4Session *s) {
    if (!s) return;
    coax_v_t_Q4SpecController vsc = { &s->spec_ctrl, 1 };
    int m_mtp = s->dflash_ready ? Q4_MAX_DRAFT : ((s->draft_k_default > 0 && s->draft_k_default < 3) ? s->draft_k_default : 3);
    int mode  = s->dflash_ready ? COAX_Q4SpecMode_dflash : COAX_Q4SpecMode_auto_mode;
    if (q4_spec_ctrl_init(vsc, mode, m_mtp, Q4_MAX_DRAFT) == 0) {
        double bw_gbps = q4_device_peak_bw_gbps(&s->dev_info);
        double eff_bw  = bw_gbps * ((s->coop_n_ctas > 0) ? 0.78 : 0.68);
        double step_gb = (s->mtp_b_step_1 > 50.0f ? (double)s->mtp_b_step_1 : 1850.0) / 1024.0;
        double launch_s = (s->coop_n_ctas > 0) ? 0.00035 : 0.00110;
        double base_s   = (step_gb / (eff_bw > 100.0 ? eff_bw : 500.0)) + launch_s;
        if (base_s < 0.0012) base_s = 0.0012;
        if (base_s > 0.0250) base_s = 0.0250;
        double moe_frac = (s->mtp_b_step_1 > 50.0f && s->mtp_b_moe_1 > 1.0f)
                        ? ((double)s->mtp_b_moe_1 / (double)s->mtp_b_step_1) : 0.13;
        double tok_sh   = (moe_frac * 0.45 > 0.035) ? (moe_frac * 0.45) : 0.045;
        if (tok_sh > 0.12) tok_sh = 0.12;

        s->spec_ctrl.mtp_accept.e[0]    = 0.82;
        s->spec_ctrl.mtp_accept.e[1]    = 0.68;
        s->spec_ctrl.mtp_accept.e[2]    = 0.56;
        s->spec_ctrl.mtp_accept.e[3]    = 0.45;
        s->spec_ctrl.mtp_accept.e[4]    = 0.36;
        s->spec_ctrl.mtp_accept.e[5]    = 0.30;
        s->spec_ctrl.mtp_accept.e[6]    = 0.25;
        s->spec_ctrl.lookup_accept.e[0] = 0.88;
        s->spec_ctrl.lookup_accept.e[1] = 0.78;
        s->spec_ctrl.lookup_accept.e[2] = 0.52;
        s->spec_ctrl.base_seconds       = base_s;
        s->spec_ctrl.token_share        = tok_sh;
        s->spec_ctrl_ready              = 1;
    }
}

static void q4_df_reset_supplement(Qwen4Session *s) {
    if (!s || !s->dflash_ready || !s->dflash_supp_stamp) return;
    const int V = (int)s->gguf.hp.n_vocab;
    coax_v_t_DfSupplement vs = { &s->dflash_supp, 1 };
    coax_v_u32 vst = { s->dflash_supp_stamp, V };
    (void)q4_dflash_supp_reset(vs, V, vst);
    for (int i = 0; i < QWEN4_DFLASH_MAX_SUPP; i++) s->dflash_supp_gpu_ids[i] = -1;
}

void ps_zero_slot_kv_and_act(Qwen4Session *s) {
    if (!s) return;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const size_t kv_head_u16 = (s->kv_mode == 1) ? 136ULL : ((s->kv_mode == 2) ? 72ULL : (size_t)hp->key_length);
    const size_t kv_bytes = (size_t)(s->kv_cap + Q4_KV_SLACK) * (size_t)hp->n_head_kv * kv_head_u16 * sizeof(uint16_t);
    const size_t idx_raw_bytes = (size_t)(s->kv_cap + Q4_KV_SLACK) * (size_t)hp->indexer_key_length * 2ULL;
    const size_t idx_pool_bytes = (size_t)((s->kv_cap + Q4_KV_SLACK) / 4 + 4) * (size_t)hp->indexer_key_length * 2ULL;
    /* 1. Overwrite retired QSA KV & indexer slabs via cuMemsetD32Async (pc_fill) on decode stream */
    for (int a = 0; a < s->n_attn_all; a++) {
        if (s->d_kv_k[a] && kv_bytes >= 4ULL)             pc_fill(s->d_kv_k[a], 0, kv_bytes / 4ULL, s->stream);
        if (s->d_kv_v[a] && kv_bytes >= 4ULL)             pc_fill(s->d_kv_v[a], 0, kv_bytes / 4ULL, s->stream);
        if (s->d_idx_k_raw[a] && idx_raw_bytes >= 4ULL)   pc_fill(s->d_idx_k_raw[a], 0, idx_raw_bytes / 4ULL, s->stream);
        if (s->d_idx_k_pool[a] && idx_pool_bytes >= 4ULL) pc_fill(s->d_idx_k_pool[a], 0, idx_pool_bytes / 4ULL, s->stream);
    }
    size_t pos3d_words = (size_t)(s->kv_cap + Q4_KV_SLACK) * 3ULL;
    if (s->d_cell_pos3d && pos3d_words)     pc_fill(s->d_cell_pos3d, 0, pos3d_words, s->stream);
    if (s->d_mtp_cell_pos3d && pos3d_words) pc_fill(s->d_mtp_cell_pos3d, 0, pos3d_words, s->stream);
    /* 2. Overwrite recurrent states (gdn_state, gdn_conv_hist, ple_conv_hist, mtp_h_nextn, rings) */
    size_t gdn_st_elems = (size_t)s->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                          (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size;
    size_t gdn_st_words = s->gdn_use_bf16 ? ((gdn_st_elems + 1ULL) / 2ULL) : gdn_st_elems;
    size_t gdn_ch_words = (size_t)s->n_recr_trunk * 8192ULL * 3ULL;
    size_t ple_ch_words = (size_t)hp->hc_dim * 9ULL;
    if (s->d_gdn_state && gdn_st_words)          pc_fill(s->d_gdn_state, 0, gdn_st_words, s->stream);
    if (s->d_gdn_conv_hist && gdn_ch_words)      pc_fill(s->d_gdn_conv_hist, 0, gdn_ch_words, s->stream);
    if (s->d_ple_conv_hist && ple_ch_words)      pc_fill(s->d_ple_conv_hist, 0, ple_ch_words, s->stream);
    if (s->d_mtp_h_nextn && hp->hc_dim > 0)      pc_fill(s->d_mtp_h_nextn, 0, (size_t)hp->hc_dim, s->stream);
    if (s->d_ring_gdn_conv_hist && gdn_ch_words) pc_fill(s->d_ring_gdn_conv_hist, 0, (size_t)Q4_RING_SLOTS * gdn_ch_words, s->stream);
    if (s->d_ring_ple_conv_hist && ple_ch_words) pc_fill(s->d_ring_ple_conv_hist, 0, (size_t)Q4_RING_SLOTS * ple_ch_words, s->stream);
    if (s->d_ring_trunk_hc && hp->hc_dim > 0)    pc_fill(s->d_ring_trunk_hc, 0, (size_t)Q4_VERIFY_SLOTS * (size_t)hp->hc_dim, s->stream);
    /* 3. Overwrite scratch activations & output logits */
    size_t B = (size_t)((s->max_batch > 0) ? s->max_batch : Q4_MAX_BATCH);
    if (s->d_tok_ids)     pc_fill(s->d_tok_ids, 0, B, s->stream);
    if (s->d_inp_embd)    pc_fill(s->d_inp_embd, 0, B * (size_t)hp->n_embd, s->stream);
    if (s->d_res_a)       pc_fill(s->d_res_a, 0, B * (size_t)hp->hc_dim, s->stream);
    if (s->d_res_b)       pc_fill(s->d_res_b, 0, B * (size_t)hp->hc_dim, s->stream);
    if (s->d_cur)         pc_fill(s->d_cur, 0, B * (size_t)hp->n_embd, s->stream);
    if (s->d_sub_out)     pc_fill(s->d_sub_out, 0, B * (size_t)hp->n_embd, s->stream);
    if (s->d_qkv_buf)     pc_fill(s->d_qkv_buf, 0, B * 12288ULL, s->stream);
    if (s->d_conv_out)    pc_fill(s->d_conv_out, 0, B * 8192ULL, s->stream);
    if (s->d_gdn_out)     pc_fill(s->d_gdn_out, 0, B * 4096ULL, s->stream);
    if (s->d_attn_cur)    pc_fill(s->d_attn_cur, 0, B * 4096ULL, s->stream);
    if (s->d_moe_logits)  pc_fill(s->d_moe_logits, 0, B * 264ULL, s->stream);
    if (s->d_logits && hp->n_vocab > 0) {
        pc_fill(s->d_logits, 0, (size_t)Q4_VERIFY_SLOTS * (size_t)hp->n_vocab, s->stream);
    }
    pc_sync_stream(s->stream);
    /* 4. Volatile wipe host pinned logits and live tokens */
    if (s->h_logits && hp->n_vocab > 0) {
        psionic_secure_zero(s->h_logits, (size_t)Q4_VERIFY_SLOTS * (size_t)hp->n_vocab * sizeof(float));
    }
    if (s->live_tokens && s->max_ctx > 0) {
        psionic_secure_zero(s->live_tokens, (size_t)s->max_ctx * sizeof(int32_t));
    }
    s->logits_valid = 0;
    s->logits_synced = 0;
}

void qwen4_session_reset(Qwen4Session *s) {
    if (!s) return;
    if (s->zdr_mode) {
        ps_zero_slot_kv_and_act(s);
    }
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    s->pos = 0;
    s->mrope_pos = 0;
    s->mtp_pos = 0;
    s->mtp_mrope_pos = 0;
    s->mtp_pend_a = 0;
    s->gdn_rank1_pending_a = 0;
    s->pend_moe_comb.active = 0;
    s->x_q8_ready_buf    = 0;
    s->x_bf16_ready_buf  = 0;
    s->x_fp8_ready_buf   = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    s->active_stream = s->stream;
    s->cur_gate_ctrl = s->d_always_one;
    s->suffix_cooldown = 0;
    s->capture_debug_qsa = 0;
    s->trunk_has_tree = 0;
    if (s->zdr_mode && s->live_tokens && s->live_len > 0) {
        psionic_secure_zero(s->live_tokens, (size_t)s->live_len * sizeof(int32_t));
    }
    s->live_len = 0;
    s->live_salt_id = s->cur_salt_id;
    s->logits_valid = 0;
    s->logits_synced = 0;
    s->logits_slot = 0;
    s->cached_greedy_pos = -1;
    s->dflash_pos = 0;
    s->dflash_min_pos = 0;
    q4_df_reset_supplement(s);
    if (s->lookup_ready && s->lookup_keys && s->lookup_ends) {
        coax_v_t_Q4PromptLookupState vst = { &s->lookup_state, 1 };
        coax_v_u64 vk = { s->lookup_keys, 3LL * Q4_LOOKUP_CAP };
        coax_v_u32 ve = { s->lookup_ends, 3LL * Q4_LOOKUP_CAP };
        q4_prompt_lookup_init(vst, Q4_LOOKUP_CAP, vk, ve);
    }
    if (s->spec_ctrl_ready) {
        q4_init_cuda_spec_ctrl(s);
    }
    for (int i = 0; i < QWEN4_MAX_PLE_NGRAM; i++) s->ple_prev[i] = -1;

    size_t gdn_st_elems = (size_t)s->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                          (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size;
    size_t gdn_st_words = s->gdn_use_bf16 ? ((gdn_st_elems + 1ULL) / 2ULL) : gdn_st_elems;
    size_t gdn_ch_words = (size_t)s->n_recr_trunk * 8192ULL * 3ULL;
    size_t ple_ch_words = (size_t)hp->hc_dim * 9ULL;
    if (s->d_gdn_state && gdn_st_words)     pc_fill(s->d_gdn_state, 0, gdn_st_words, s->stream);
    if (s->d_gdn_conv_hist && gdn_ch_words) pc_fill(s->d_gdn_conv_hist, 0, gdn_ch_words, s->stream);
    if (s->d_ple_conv_hist && ple_ch_words) pc_fill(s->d_ple_conv_hist, 0, ple_ch_words, s->stream);
    if (s->d_mtp_h_nextn)                   pc_fill(s->d_mtp_h_nextn, 0, (size_t)hp->hc_dim, s->stream);
    pc_sync_stream(s->stream);
}

/* ---- Session-Open Turbo Weight Pre-Packer (Merged BF16 Router + Q8S HC + 40.9K Q8S dvocab) ---- */

static int q4_is_dvocab_priority_token(const uint8_t *raw, size_t len) {
    if (len == 0) return 0;
    for (size_t i = 0; i < len; ) {
        uint8_t b0 = raw[i];
        if (b0 == 9 || b0 == 10 || b0 == 13 || (b0 >= 32 && b0 <= 126)) {
            i++;
            continue;
        }
        /* Common UTF-8 Latin-1/Extended-A (0xC2..0xC5) */
        if (b0 >= 0xC2 && b0 <= 0xC5 && i + 1 < len && (raw[i + 1] & 0xC0) == 0x80) {
            i += 2;
            continue;
        }
        /* Common UTF-8 typographic punctuation, arrows, math, box/bullets (0xE2 0x80..0x9F) */
        if (b0 == 0xE2 && i + 2 < len && raw[i + 1] >= 0x80 && raw[i + 1] <= 0x9F && (raw[i + 2] & 0xC0) == 0x80) {
            i += 3;
            continue;
        }
        return 0;
    }
    return 1;
}

static void q4_push_hc_q8s_down(Q4GpuTensor *w, Q4GpuTensor **list, int *n_list, int cap) {
    if (!w || !w->present || !w->dev || *n_list >= cap) return;
    /* q4_proj_q8s steps by 128 cols (4 x 32-elem blocks per warp iteration) */
    if ((w->cols & 127) == 0 && w->cols > 0 && w->rows > 0) {
        list[(*n_list)++] = w;
    }
}

static void q4_push_hc_q8s_up(const Qwen4GGUFHParams *hp, Q4GpuTensor *w, Q4GpuTensor **list, int *n_list, int cap) {
    if (!w || !w->present || !w->dev || *n_list >= cap) return;
    /* q4_hc_up_mix_q8s expects hc == 4, lr == 256, rows == 4 * n_embd, cols == 256 */
    if (hp->hc_count == 4 && hp->hc_lowrank == 256 && w->cols == 256 && w->rows == 4 * hp->n_embd) {
        list[(*n_list)++] = w;
    }
}

static void q4_push_dense_q8s(Q4GpuTensor *w, Q4GpuTensor **list, int *n_list, int cap, int allow_k_quants) {
    if (!w || !w->present || !w->dev || w->aliased || w->is_q8s || *n_list >= cap) return;
    if ((w->cols & 255) != 0 || w->cols <= 0 || w->rows <= 0) return;
    if (w->qtype == QWEN4_GGML_Q8_0 ||
        (allow_k_quants && (w->qtype == QWEN4_GGML_Q5_K || w->qtype == QWEN4_GGML_Q6_K))) {
        list[(*n_list)++] = w;
    }
}

static int q4_init_turbo_weights(Qwen4Session *s, int n_layers_load, int64_t *out_net_delta_bytes,
                                 char *err, size_t err_bytes) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int64_t dim = hp->n_embd;
    const int64_t grid_cnt = (int64_t)QWEN4_GRID_TOTAL_U32;
    int64_t added_bytes = 0;
    int64_t freed_bytes = 0;

    /* 0. Universal 40,960-row `46.25 MiB` `Q4_S4` Draft LM Head (`mtp_dvocab_ready = 2`, L2-resident on `>= 64 MB` L2 GPUs).
          Built BEFORE `dense_q8s` releases `s->output.dev` on untied `Q8_0` checkpoints. */
    const char *df_fv_env = getenv("QWEN4_DFLASH_FULL_VOCAB");
    int df_fv_on = (!df_fv_env || atoi(df_fv_env) != 0) ? 1 : 0;
    const char *dv_env = getenv("QWEN4_DVOCAB");
    int dv_on = ((s->dflash_ready && !df_fv_on) ||
                 (s->mtp_loaded && (!dv_env || atoi(dv_env) != 0))) ? 1 : 0;
    const int V = (int)hp->n_vocab;
    if ((s->mtp_loaded || s->dflash_ready) && dv_on && s->output.present && s->output.dev &&
        (dim & 127) == 0 && V > Q4_DVOCAB_SIZE) {
        s->h_dvocab_ids = (uint32_t *)malloc((size_t)Q4_DVOCAB_SIZE * sizeof(uint32_t));
        s->dvocab_rev   = (int32_t *)malloc((size_t)V * sizeof(int32_t));
        uint8_t *picked = (uint8_t *)calloc((size_t)V, 1u);
        if (!s->h_dvocab_ids || !s->dvocab_rev || !picked) {
            free(picked);
            q4_set_err(err, err_bytes, "out of host memory for dvocab tables");
            return 1;
        }
        for (int v = 0; v < V; v++) s->dvocab_rev[v] = -1;

        int sel = 0;
        int base_lim = (int)s->tok.num_base_tokens;
        if (base_lim > V) base_lim = V;
        for (int v = base_lim; v < V && sel < Q4_DVOCAB_SIZE; v++) {
            picked[v] = 1;
            sel++;
        }
        for (int v = 0; v < 256 && v < base_lim && sel < Q4_DVOCAB_SIZE; v++) {
            if (!picked[v]) { picked[v] = 1; sel++; }
        }
        for (int v = 256; v < base_lim && sel < Q4_DVOCAB_SIZE; v++) {
            const uint8_t *raw = s->tok.arena + s->tok.tok_off[v];
            size_t len = s->tok.tok_len[v];
            if (q4_is_dvocab_priority_token(raw, len)) {
                picked[v] = 1;
                sel++;
            }
        }
        for (int v = 256; v < base_lim && sel < Q4_DVOCAB_SIZE; v++) {
            if (!picked[v]) { picked[v] = 1; sel++; }
        }

        int out_idx = 0;
        for (int v = 0; v < V && out_idx < Q4_DVOCAB_SIZE; v++) {
            if (picked[v]) {
                s->h_dvocab_ids[out_idx] = (uint32_t)v;
                s->dvocab_rev[v] = out_idx;
                out_idx++;
            }
        }
        free(picked);

        size_t dv_ids_b = (size_t)Q4_DVOCAB_SIZE * sizeof(uint32_t);
        if (pc_alloc(dv_ids_b, &s->d_dvocab_ids) != PC_OK ||
            pc_upload(s->d_dvocab_ids, s->h_dvocab_ids, dv_ids_b, s->stream) != PC_OK) {
            q4_set_err(err, err_bytes, "failed to allocate/upload dvocab IDs: %s", pc_log());
            return 1;
        }
        if ((dim & 255) == 0 && (Q4_DVOCAB_SIZE & 7) == 0 &&
            (s->output.qtype == QWEN4_GGML_Q4_S4 || (s->output.row_bytes & 1) == 0)) {
            int64_t dv_tiles = ((int64_t)Q4_DVOCAB_SIZE / 4) * (dim / 256);
            int64_t dv_u32   = dv_tiles * 148LL;
            size_t  dv_b     = (size_t)dv_u32 * sizeof(uint32_t);
            if (pc_alloc(dv_b, &s->d_mtp_dvocab_qs) != PC_OK) {
                q4_set_err(err, err_bytes, "failed to allocate dvocab Q4S4 buffer: %s", pc_log());
                return 1;
            }
            int dv_rc = 0;
            if (s->output.qtype == QWEN4_GGML_Q4_S4) {
                PcArg adv4[5] = {
                    a_int(Q4_DVOCAB_SIZE), a_int(dim),
                    a_view(s->d_dvocab_ids,    0, Q4_DVOCAB_SIZE),
                    a_view(s->output.dev,      0, (int64_t)(s->output.nbytes / 4)),
                    a_view(s->d_mtp_dvocab_qs, 0, dv_u32)
                };
                dv_rc = q4_call(s, Q4K_REPACK_ROWS_Q4S4, dv_tiles, 5, adv4);
            } else {
                PcArg aqv4[8] = {
                    a_int(Q4_DVOCAB_SIZE), a_int(dim),
                    a_int((int64_t)s->output.qtype), a_int(s->output.row_bytes),
                    a_view(s->d_dvocab_ids,    0, Q4_DVOCAB_SIZE),
                    a_view(s->output.dev,      0, s->output.u16_count),
                    a_view(s->d_grids,         0, grid_cnt),
                    a_view(s->d_mtp_dvocab_qs, 0, dv_u32)
                };
                dv_rc = q4_call(s, Q4K_QUANT_ROWS_Q4S4, dv_tiles, 8, aqv4);
            }
            if (dv_rc != 0 || pc_sync_stream(s->stream) != PC_OK) {
                q4_set_err(err, err_bytes, "dvocab Q4S4 build failed: %s", s->error[0] ? s->error : pc_log());
                return 1;
            }
            added_bytes += (int64_t)(dv_ids_b + dv_b);
            s->mtp_dvocab_ready = 2;
        } else {
            int64_t dv_blks = (int64_t)Q4_DVOCAB_SIZE * (dim / 32);
            size_t dv_qs_b  = (size_t)dv_blks * 32ULL;
            size_t dv_ds_b  = (size_t)dv_blks * 2ULL;
            if (pc_alloc(dv_qs_b, &s->d_mtp_dvocab_qs) != PC_OK ||
                pc_alloc(dv_ds_b, &s->d_mtp_dvocab_ds) != PC_OK) {
                q4_set_err(err, err_bytes, "failed to allocate dvocab Q8S buffers: %s", pc_log());
                return 1;
            }
            PcArg adv[9] = {
                a_int(Q4_DVOCAB_SIZE), a_int((int64_t)s->output.qtype), a_int(dim), a_int(s->output.row_bytes),
                a_view(s->d_dvocab_ids, 0, Q4_DVOCAB_SIZE),
                a_view(s->output.dev, 0, s->output.u16_count),
                a_view(s->d_grids, 0, grid_cnt),
                a_view(s->d_mtp_dvocab_qs, 0, dv_blks * 8),
                a_view(s->d_mtp_dvocab_ds, 0, dv_blks)
            };
            if (q4_call(s, Q4K_QUANT_ROWS_Q8S, dv_blks, 9, adv) != 0 ||
                pc_sync_stream(s->stream) != PC_OK) {
                q4_set_err(err, err_bytes, "dvocab Q8S quantization failed: %s", s->error[0] ? s->error : pc_log());
                return 1;
            }
            added_bytes += (int64_t)(dv_ids_b + dv_qs_b + dv_ds_b);
            s->mtp_dvocab_ready = 1;
        }
    }

    /* 1 & 2. Session-Open Q8S (`34 B / 32 elems`) Hyper-Connection (with OutGrMix transposed `hc_up`)
              + Q8S Merged [257, 2048] Router (`42.1 MiB BF16 -> 22.4 MiB Q8S`, fits in 64 MB L2!) */
    const char *hc_env = getenv("QWEN4_HC_Q8");
    int hc_q8_on = (!hc_env || atoi(hc_env) != 0) ? 1 : 0;
    const char *dq_env = getenv("QWEN4_DENSE_Q8S");
    int dense_q8s_on = (!dq_env || atoi(dq_env) != 0) ? 1 : 0;
    int allow_k_q8s  = (s->dev_info.total_bytes >= (22ULL << 30)) ? 1 : 0;
    enum { Q4_TURBO_Q8S_MAX = 2048 };
    Q4GpuTensor *hc_list[Q4_TURBO_Q8S_MAX];
    uint8_t hc_is_up[Q4_TURBO_Q8S_MAX];
    int n_hc = 0;
    if (hc_q8_on) {
        int prev = n_hc;
        q4_push_hc_q8s_down(&s->output_hc_down, hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
        while (prev < n_hc) hc_is_up[prev++] = 0;
        q4_push_hc_q8s_up(hp, &s->output_hc_up, hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
        while (prev < n_hc) hc_is_up[prev++] = 1;
        for (int il = 0; il < n_layers_load; il++) {
            Q4CudaLayer *L = &s->layers[il];
            q4_push_hc_q8s_down(&L->hc_attn_down_inject, hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
            q4_push_hc_q8s_down(&L->hc_attn_down,        hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
            q4_push_hc_q8s_down(&L->hc_attn_inject,      hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
            while (prev < n_hc) hc_is_up[prev++] = 0;
            q4_push_hc_q8s_up(hp, &L->hc_attn_up,        hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
            while (prev < n_hc) hc_is_up[prev++] = 1;

            q4_push_hc_q8s_down(&L->hc_ffn_down_inject,  hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
            q4_push_hc_q8s_down(&L->hc_ffn_down,         hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
            q4_push_hc_q8s_down(&L->hc_ffn_inject,       hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
            while (prev < n_hc) hc_is_up[prev++] = 0;
            q4_push_hc_q8s_up(hp, &L->hc_ffn_up,         hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
            while (prev < n_hc) hc_is_up[prev++] = 1;

            q4_push_hc_q8s_down(&L->nextn_hc_head_down,  hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
            while (prev < n_hc) hc_is_up[prev++] = 0;
            q4_push_hc_q8s_up(hp, &L->nextn_hc_head_up,  hc_list, &n_hc, Q4_TURBO_Q8S_MAX);
            while (prev < n_hc) hc_is_up[prev++] = 1;
        }
    }
    if (dense_q8s_on) {
        const char *env_sm120_nv = getenv("QWEN4_SM120_NVFP4");
        int defer_dense_sm120 = (s->dev_info.major == 12 &&
                                 !(env_sm120_nv && atoi(env_sm120_nv) == 0) &&
                                 s->kernels[Q4K_NVFP4_QUANT_WEIGHTS_ROWS] != NULL &&
                                 s->kernels[Q4K_SM120_NVFP4_GEMM_64] != NULL) ? 1 : 0;
        int prev = n_hc;
        q4_push_dense_q8s(&s->output, hc_list, &n_hc, Q4_TURBO_Q8S_MAX, 0);
        for (int il = 0; il < n_layers_load; il++) {
            Q4CudaLayer *L = &s->layers[il];
            if (!defer_dense_sm120) {
                q4_push_dense_q8s(&L->attn_qkv_gate,  hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
                q4_push_dense_q8s(&L->attn_qkv,       hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
                q4_push_dense_q8s(&L->attn_gate,      hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
                q4_push_dense_q8s(&L->ssm_out,        hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
                q4_push_dense_q8s(&L->attn_q,         hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
                q4_push_dense_q8s(&L->attn_k,         hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
                q4_push_dense_q8s(&L->attn_v,         hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
                q4_push_dense_q8s(&L->attn_output,    hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
                q4_push_dense_q8s(&L->ffn_gate_shexp, hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
                q4_push_dense_q8s(&L->ffn_up_shexp,   hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
                q4_push_dense_q8s(&L->ffn_down_shexp, hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
            }
            q4_push_dense_q8s(&L->indexer_k_proj, hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
            q4_push_dense_q8s(&L->indexer_q_proj, hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
            q4_push_dense_q8s(&L->ple_key,        hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
            q4_push_dense_q8s(&L->ple_value,      hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
            q4_push_dense_q8s(&L->nextn_eh_proj,  hc_list, &n_hc, Q4_TURBO_Q8S_MAX, allow_k_q8s);
        }
        while (prev < n_hc) hc_is_up[prev++] = 0;
    }

    int64_t tot_hc_blks = 0;
    for (int i = 0; i < n_hc; i++) {
        tot_hc_blks += hc_list[i]->rows * (hc_list[i]->cols / 32);
    }
    int64_t tot_rt_blks = 0;
    for (int il = 0; il < n_layers_load; il++) {
        const Q4CudaLayer *L = &s->layers[il];
        if (!L->ffn_down_exps.host_offload && L->ffn_gate_inp.present && L->ffn_gate_inp.dev &&
            L->ffn_gate_inp.rows == 256 && L->ffn_gate_inp.cols == 2048 && (L->ffn_gate_inp.cols & 255) == 0) {
            int has_sh = (L->ffn_gate_inp_shexp.present && L->ffn_gate_inp_shexp.dev &&
                          L->ffn_gate_inp_shexp.cols == 2048) ? 1 : 0;
            tot_rt_blks += (256LL + has_sh) * (2048LL / 32LL);
        }
    }

    int64_t tot_q8s_blks = tot_hc_blks + tot_rt_blks;
    if (tot_q8s_blks > 0) {
        size_t qs_b = (size_t)tot_q8s_blks * 32ULL;
        size_t ds_b = (size_t)tot_q8s_blks * 2ULL;
        if (pc_alloc(qs_b, &s->d_hc_q8s_qs) != PC_OK ||
            pc_alloc(ds_b, &s->d_hc_q8s_ds) != PC_OK) {
            q4_set_err(err, err_bytes, "failed to allocate Q8S HC+Router buffers (%zu B): %s", qs_b + ds_b, pc_log());
            return 1;
        }
        s->hc_q8s_blocks = tot_q8s_blks;
        added_bytes += (int64_t)(qs_b + ds_b);

        int64_t blk_cur = 0;
        for (int i = 0; i < n_hc; i++) {
            Q4GpuTensor *w = hc_list[i];
            int64_t nb = w->rows * (w->cols / 32);
            if (hc_is_up[i]) {
                PcArg aqt[10] = {
                    a_int(nb), a_int(dim), a_int((int64_t)w->qtype), a_int(w->cols), a_int(w->row_bytes), a_int(blk_cur),
                    a_view(w->dev, 0, w->u16_count),
                    a_view(s->d_grids, 0, grid_cnt),
                    a_view(s->d_hc_q8s_qs, 0, tot_q8s_blks * 8),
                    a_view(s->d_hc_q8s_ds, 0, tot_q8s_blks)
                };
                if (q4_call(s, Q4K_QUANT_HC_UP_T_Q8S, nb, 10, aqt) != 0) {
                    q4_set_err(err, err_bytes, "%s", s->error);
                    return 1;
                }
            } else {
                PcArg aq[9] = {
                    a_int(nb), a_int((int64_t)w->qtype), a_int(w->cols), a_int(w->row_bytes), a_int(blk_cur),
                    a_view(w->dev, 0, w->u16_count),
                    a_view(s->d_grids, 0, grid_cnt),
                    a_view(s->d_hc_q8s_qs, 0, tot_q8s_blks * 8),
                    a_view(s->d_hc_q8s_ds, 0, tot_q8s_blks)
                };
                if (q4_call(s, Q4K_QUANT_ANY_Q8S, nb, 9, aq) != 0) {
                    q4_set_err(err, err_bytes, "%s", s->error);
                    return 1;
                }
            }
            w->q8s_blk_off = blk_cur;
            blk_cur += nb;
        }
        for (int il = 0; il < n_layers_load; il++) {
            Q4CudaLayer *L = &s->layers[il];
            if (!(!L->ffn_down_exps.host_offload && L->ffn_gate_inp.present && L->ffn_gate_inp.dev &&
                  L->ffn_gate_inp.rows == 256 && L->ffn_gate_inp.cols == 2048 && (L->ffn_gate_inp.cols & 255) == 0)) {
                continue;
            }
            int has_sh = (L->ffn_gate_inp_shexp.present && L->ffn_gate_inp_shexp.dev &&
                          L->ffn_gate_inp_shexp.cols == 2048) ? 1 : 0;
            int64_t nb_main = 256LL * 64LL;
            PcArg aqm[9] = {
                a_int(nb_main), a_int((int64_t)L->ffn_gate_inp.qtype), a_int(2048), a_int(L->ffn_gate_inp.row_bytes), a_int(blk_cur),
                a_view(L->ffn_gate_inp.dev, 0, L->ffn_gate_inp.u16_count),
                a_view(s->d_grids, 0, grid_cnt),
                a_view(s->d_hc_q8s_qs, 0, tot_q8s_blks * 8),
                a_view(s->d_hc_q8s_ds, 0, tot_q8s_blks)
            };
            if (q4_call(s, Q4K_QUANT_ANY_Q8S, nb_main, 9, aqm) != 0) {
                q4_set_err(err, err_bytes, "%s", s->error);
                return 1;
            }
            int64_t rt_off = blk_cur;
            blk_cur += nb_main;
            if (has_sh) {
                int64_t nb_sh = 64LL;
                PcArg aqs[9] = {
                    a_int(nb_sh), a_int((int64_t)L->ffn_gate_inp_shexp.qtype), a_int(2048), a_int(L->ffn_gate_inp_shexp.row_bytes), a_int(blk_cur),
                    a_view(L->ffn_gate_inp_shexp.dev, 0, L->ffn_gate_inp_shexp.u16_count),
                    a_view(s->d_grids, 0, grid_cnt),
                    a_view(s->d_hc_q8s_qs, 0, tot_q8s_blks * 8),
                    a_view(s->d_hc_q8s_ds, 0, tot_q8s_blks)
                };
                if (q4_call(s, Q4K_QUANT_ANY_Q8S, nb_sh, 9, aqs) != 0) {
                    q4_set_err(err, err_bytes, "%s", s->error);
                    return 1;
                }
                blk_cur += nb_sh;
            }
            L->has_merged_router  = 1;
            L->has_q8s_router     = 1;
            L->router_q8s_blk_off = rt_off;
            L->router_rows        = 256 + has_sh;
        }
        if (pc_sync_stream(s->stream) != PC_OK) {
            q4_set_err(err, err_bytes, "Q8S HC+Router quantize sync failed: %s", pc_log());
            return 1;
        }
        for (int i = 0; i < n_hc; i++) {
            hc_list[i]->is_q8s = hc_is_up[i] ? 2 : 1;
            q4_release_raw_dev(hc_list[i], &freed_bytes);
        }
        for (int il = 0; il < n_layers_load; il++) {
            Q4CudaLayer *L = &s->layers[il];
            if (L->has_q8s_router) {
                q4_release_raw_dev(&L->ffn_gate_inp, &freed_bytes);
                if (L->router_rows == 257) {
                    q4_release_raw_dev(&L->ffn_gate_inp_shexp, &freed_bytes);
                }
            }
        }
        /* Fuse adjacent (hc_*_down + hc_*_inject) into a single [260, 8192] Q8S view (e.g. blk.40 mtp-Q4_0!) */
        for (int il = 0; il < n_layers_load; il++) {
            Q4CudaLayer *L = &s->layers[il];
            if (!L->hc_attn_down_inject.present && L->hc_attn_down.is_q8s && L->hc_attn_inject.is_q8s &&
                L->hc_attn_down.cols == L->hc_attn_inject.cols) {
                int64_t d_blks = L->hc_attn_down.rows * (L->hc_attn_down.cols / 32);
                if (L->hc_attn_inject.q8s_blk_off == L->hc_attn_down.q8s_blk_off + d_blks) {
                    L->hc_attn_down_inject.present     = 1;
                    L->hc_attn_down_inject.is_q8s      = 1;
                    L->hc_attn_down_inject.q8s_blk_off = L->hc_attn_down.q8s_blk_off;
                    L->hc_attn_down_inject.rows        = L->hc_attn_down.rows + L->hc_attn_inject.rows;
                    L->hc_attn_down_inject.cols        = L->hc_attn_down.cols;
                }
            }
            if (!L->hc_ffn_down_inject.present && L->hc_ffn_down.is_q8s && L->hc_ffn_inject.is_q8s &&
                L->hc_ffn_down.cols == L->hc_ffn_inject.cols) {
                int64_t d_blks = L->hc_ffn_down.rows * (L->hc_ffn_down.cols / 32);
                if (L->hc_ffn_inject.q8s_blk_off == L->hc_ffn_down.q8s_blk_off + d_blks) {
                    L->hc_ffn_down_inject.present     = 1;
                    L->hc_ffn_down_inject.is_q8s      = 1;
                    L->hc_ffn_down_inject.q8s_blk_off = L->hc_ffn_down.q8s_blk_off;
                    L->hc_ffn_down_inject.rows        = L->hc_ffn_down.rows + L->hc_ffn_inject.rows;
                    L->hc_ffn_down_inject.cols        = L->hc_ffn_down.cols;
                }
            }
        }
    }

    const char *sf_env = getenv("QWEN4_SUFFIX_DRAFT");
    s->suffix_enabled = (!sf_env || atoi(sf_env) != 0) ? 1 : 0;
    const char *mp_env = getenv("QWEN4_SPEC_MIN_P");
    s->spec_min_p = (mp_env && mp_env[0]) ? (float)atof(mp_env) : 0.35f;
    if (s->spec_min_p < 0.0f) s->spec_min_p = 0.0f;
    if (s->spec_min_p > 0.99f) s->spec_min_p = 0.99f;

    if (out_net_delta_bytes) *out_net_delta_bytes = added_bytes - freed_bytes;
    return 0;
}

/* ---- Hopper sm_90a TMA CUtensorMap dynamic loader & FP8 E4M3FN weight repacking (IE-07 / #1231) ---- */
typedef struct {
    uint64_t opaque[16];
} Q4CuTensorMap;

typedef int (*Q4CuTensorMapEncodeTiledFn)(
    Q4CuTensorMap *tensorMap,
    int tensorDataType,
    uint32_t tensorRank,
    void *globalAddress,
    const uint64_t *globalDim,
    const uint64_t *globalStrides,
    const uint32_t *boxDim,
    const uint32_t *elementStrides,
    int interleave,
    int swizzle,
    int l2Promotion,
    int oobFill);

static Q4CuTensorMapEncodeTiledFn q4_get_tma_encode_fn(void) {
    static int probed = 0;
    static Q4CuTensorMapEncodeTiledFn fn = NULL;
    if (probed) return fn;
    probed = 1;
#ifndef _WIN32
#ifndef RTLD_NOLOAD
#define RTLD_NOLOAD 0
#endif
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
    if (h) {
        void *sym = dlsym(h, "cuTensorMapEncodeTiled");
        memcpy(&fn, &sym, sizeof fn);
    }
#endif
    return fn;
}

static int q4_encode_tmap_2d_u8_64b(PcBuffer dev_ptr, uint64_t cols, uint64_t rows,
                                    uint32_t box_rows, PcStream stream, PcBuffer *out_tmap) {
    *out_tmap = 0;
    Q4CuTensorMapEncodeTiledFn enc = q4_get_tma_encode_fn();
    if (!enc || !dev_ptr || cols < 64 || (cols & 15ULL) != 0 || rows == 0) return 0;
    Q4CuTensorMap h_tmap;
    memset(&h_tmap, 0, sizeof h_tmap);
    uint64_t gdim[2] = { cols, rows };
    uint64_t gstr[1] = { cols };
    uint32_t bdim[2] = { 64u, box_rows };
    uint32_t estr[2] = { 1u, 1u };
    /* UINT8=0, INTERLEAVE_NONE=0, SWIZZLE_64B=2, L2_128B=2, OOB_NONE=0 */
    if (enc(&h_tmap, 0, 2u, (void *)(uintptr_t)dev_ptr, gdim, gstr, bdim, estr, 0, 2, 2, 0) != 0) {
        return 0;
    }
    PcBuffer d_tmap = 0;
    if (pc_alloc(sizeof h_tmap, &d_tmap) != PC_OK) return 0;
    if (pc_upload(d_tmap, &h_tmap, sizeof h_tmap, stream) != PC_OK) {
        pc_free(d_tmap);
        return 0;
    }
    *out_tmap = d_tmap;
    return 1;
}

static int q4_encode_tmap_3d_u8_64b(PcBuffer dev_ptr, uint64_t cols, uint64_t rows_per_exp,
                                    uint64_t n_exp, PcStream stream, PcBuffer *out_tmap) {
    *out_tmap = 0;
    Q4CuTensorMapEncodeTiledFn enc = q4_get_tma_encode_fn();
    if (!enc || !dev_ptr || cols < 64 || (cols & 15ULL) != 0 || rows_per_exp == 0 || n_exp == 0) return 0;
    Q4CuTensorMap h_tmap;
    memset(&h_tmap, 0, sizeof h_tmap);
    uint64_t gdim[3] = { cols, rows_per_exp, n_exp };
    uint64_t gstr[2] = { cols, cols * rows_per_exp };
    uint32_t bdim[3] = { 64u, 64u, 1u };
    uint32_t estr[3] = { 1u, 1u, 1u };
    if (enc(&h_tmap, 0, 3u, (void *)(uintptr_t)dev_ptr, gdim, gstr, bdim, estr, 0, 2, 2, 0) != 0) {
        return 0;
    }
    PcBuffer d_tmap = 0;
    if (pc_alloc(sizeof h_tmap, &d_tmap) != PC_OK) return 0;
    if (pc_upload(d_tmap, &h_tmap, sizeof h_tmap, stream) != PC_OK) {
        pc_free(d_tmap);
        return 0;
    }
    *out_tmap = d_tmap;
    return 1;
}

static int q4_copy_dev_u32_span(Qwen4Session *s, PcBuffer src, uint64_t src_boff, PcBuffer dst, uint64_t dst_boff, int64_t n_u32) {
    if (n_u32 <= 0) return 0;
    PcArg ac[5] = { a_int(n_u32), a_int(0), a_int(0), a_view(src, src_boff, n_u32), a_view(dst, dst_boff, n_u32) };
    return q4_call(s, Q4K_COPY_F32, n_u32, 5, ac);
}

static int q4_repack_one_tensor_fp8(Qwen4Session *s, Q4GpuTensor *w, int is_moe_3d, int release_raw,
                                    int64_t *io_added, int64_t *io_freed) {
    if (!w || !w->present || w->aliased || w->host_offload || w->is_fp8) return 0;
    if (w->rows <= 0 || w->cols <= 0 || (w->cols & 127) != 0) return 0;
    int64_t depth = (is_moe_3d && w->depth > 1) ? w->depth : 1;
    int64_t alloc_depth = (is_moe_3d == 2 && depth == 256) ? 257 : depth;
    int64_t tot_rows = w->rows * depth;
    int64_t alloc_rows = w->rows * alloc_depth;
    int64_t n_kb = w->cols >> 7;
    int64_t n_groups = tot_rows * n_kb;
    int64_t alloc_groups = alloc_rows * n_kb;
    size_t fp8_bytes = (size_t)alloc_rows * (size_t)w->cols;
    size_t sc_bytes  = (size_t)alloc_groups * sizeof(float);

    int use_q8s_src = (w->is_q8s == 1 && s->d_hc_q8s_qs && s->d_hc_q8s_ds && !is_moe_3d) ? 1 : 0;
    if (!use_q8s_src && (!w->dev || w->u16_count <= 0)) return 0;

    PcBuffer d_fp8 = 0, d_sc = 0;
    if (pc_alloc(fp8_bytes, &d_fp8) != PC_OK || pc_alloc(sc_bytes, &d_sc) != PC_OK) {
        if (d_fp8) pc_free(d_fp8);
        if (d_sc)  pc_free(d_sc);
        return 1;
    }

    PcBuffer w_src = use_q8s_src ? s->d_hc_q8s_ds : w->dev;
    int64_t  w_cnt = use_q8s_src ? 1 : w->u16_count;
    PcBuffer q_qs  = use_q8s_src ? s->d_hc_q8s_qs : s->d_grids;
    int64_t  q_qsc = use_q8s_src ? (s->hc_q8s_blocks * 8) : 1;
    PcBuffer q_ds  = use_q8s_src ? s->d_hc_q8s_ds : w_src;
    int64_t  q_dsc = use_q8s_src ? s->hc_q8s_blocks : 1;
    int64_t  qtype_arg = use_q8s_src ? -1 : (int64_t)w->qtype;

    PcArg args[11] = {
        a_int(tot_rows), a_int(w->cols), a_int(qtype_arg), a_int(w->row_bytes),
        a_int(use_q8s_src ? w->q8s_blk_off : 0),
        a_view(w_src, 0, w_cnt),
        a_view(s->d_grids, 0, (int64_t)QWEN4_GRID_TOTAL_U32),
        a_view(q_qs, 0, q_qsc),
        a_view(q_ds, 0, q_dsc),
        a_view(d_fp8, 0, (int64_t)(tot_rows * (w->cols >> 2))),
        a_view(d_sc,  0, n_groups)
    };
    if (q4_call(s, Q4K_FP8_QUANT_WEIGHTS_ROWS, n_groups, 11, args) != 0) {
        pc_free(d_fp8);
        pc_free(d_sc);
        return 1;
    }

    w->fp8_dev    = d_fp8;
    w->fp8_scales = d_sc;
    w->is_fp8     = 1;
    if (is_moe_3d && depth > 1) {
        w->fp8_has_tma = q4_encode_tmap_3d_u8_64b(d_fp8, (uint64_t)w->cols, (uint64_t)w->rows,
                                                 (uint64_t)alloc_depth, s->stream, &w->fp8_tmap);
    } else {
        w->fp8_has_tma = q4_encode_tmap_2d_u8_64b(d_fp8, (uint64_t)w->cols, (uint64_t)tot_rows,
                                                 64u, s->stream, &w->fp8_tmap);
    }
    if (io_added) *io_added += (int64_t)(fp8_bytes + sc_bytes + (w->fp8_tmap ? sizeof(Q4CuTensorMap) : 0));

    if (release_raw && w->dev && !w->aliased) {
        if (pc_sync_stream(s->stream) == PC_OK) {
            q4_release_raw_dev(w, io_freed);
        }
    }
    return 0;
}

static int q4_init_sm90_fp8_weights(Qwen4Session *s, int n_layers_load, int64_t *io_net_delta,
                                    char *err, size_t err_bytes) {
    (void)err; (void)err_bytes;
    if (!s || s->dev_info.major != 9 || s->dev_info.minor != 0) return 0;
    const char *env_fp8 = getenv("QWEN4_SM90_FP8");
    if (env_fp8 && atoi(env_fp8) == 0) return 0;
    if (!s->kernels[Q4K_FP8_QUANT_WEIGHTS_ROWS] || !s->kernels[Q4K_SM90_FP8_GEMM_128] ||
        !s->kernels[Q4K_SM90_FP8_GEMM_32] || !s->kernels[Q4K_SM90_FP8_MOE_GU] ||
        !s->kernels[Q4K_SM90_FP8_MOE_DN]) {
        return 0;
    }

    int64_t added = 0, freed = 0;
    int n_dense = 0, n_moe_layers = 0;

    /* 1. Dense trunk linear projections (QKV, O, GDN, shared experts) -> FP8 E4M3FN + 2D TMA.
          Keep embeddings, LM head, router gate, and norms in high precision (Sensitivity Ladder). */
    for (int il = 0; il < n_layers_load; il++) {
        Q4CudaLayer *L = &s->layers[il];
        Q4GpuTensor *dense_list[11] = {
            &L->attn_qkv_gate, &L->attn_qkv, &L->attn_gate, &L->ssm_out,
            &L->attn_q, &L->attn_k, &L->attn_v, &L->attn_output,
            &L->ffn_gate_shexp, &L->ffn_up_shexp, &L->ffn_down_shexp
        };
        for (int j = 0; j < 11; j++) {
            if (q4_repack_one_tensor_fp8(s, dense_list[j], 0, 0, &added, &freed) == 0 && dense_list[j]->is_fp8) {
                n_dense++;
            }
        }
    }
    if (pc_sync_stream(s->stream) != PC_OK) return 0;

    /* 2. MoE routed experts -> native FP8 E4M3FN + 3D TMA when free VRAM permits (default ON on 80 GB H100). */
    const char *env_moe = getenv("QWEN4_SM90_FP8_MOE");
    int want_moe_fp8 = (!env_moe || atoi(env_moe) != 0) ? 1 : 0;
    const char *env_keep_q4 = getenv("QWEN4_SM90_FP8_KEEP_Q4");
    int keep_q4 = (env_keep_q4 && atoi(env_keep_q4) != 0) ? 1 : 0;
    size_t cur_free = 0, cur_total = 0;
    if (want_moe_fp8 && pc_memory(&cur_free, &cur_total) == PC_OK) {
        /* Estimate net extra bytes needed if releasing raw MoE dev buffers layer-by-layer. */
        size_t need_net = 0;
        for (int il = 0; il < n_layers_load; il++) {
            Q4CudaLayer *L = &s->layers[il];
            Q4GpuTensor *ms[4] = { &L->ffn_gate_up_exps, &L->ffn_gate_exps, &L->ffn_up_exps, &L->ffn_down_exps };
            for (int j = 0; j < 4; j++) {
                Q4GpuTensor *w = ms[j];
                if (!w->present || w->host_offload || !w->dev || w->cols <= 0 || (w->cols & 127) != 0) continue;
                int64_t depth = (w->depth > 1) ? w->depth : 1;
                size_t fp8_b = (size_t)(w->rows * depth) * (size_t)w->cols +
                               (size_t)(w->rows * depth) * (size_t)(w->cols >> 7) * sizeof(float);
                size_t raw_b = keep_q4 ? 0 : (size_t)w->nbytes;
                if (fp8_b > raw_b) need_net += (fp8_b - raw_b);
            }
        }
        /* Keep >= 6 GiB free headroom after MoE FP8 repack (prefix G1 pool allocates on demand). */
        const char *env_res = getenv("QWEN4_SM90_FP8_RESERVE_MB");
        size_t reserve = (env_res && env_res[0]) ? ((size_t)atoi(env_res) << 20) : (6ULL << 30);
        if (need_net + reserve < cur_free) {
            for (int il = 0; il < n_layers_load; il++) {
                Q4CudaLayer *L = &s->layers[il];
                int ok_layer = 1;
                int can_fold_sh = (L->ffn_gate_shexp.is_fp8 && L->ffn_up_shexp.is_fp8 && L->ffn_down_shexp.is_fp8 &&
                                   L->ffn_down_exps.depth == 256 &&
                                   L->ffn_gate_shexp.rows == L->ffn_down_exps.cols &&
                                   L->ffn_up_shexp.rows == L->ffn_down_exps.cols &&
                                   L->ffn_down_shexp.rows == L->ffn_down_exps.rows &&
                                   L->ffn_down_shexp.cols == L->ffn_down_exps.cols) ? 1 : 0;
                int m3d = can_fold_sh ? 2 : 1;
                if (L->ffn_gate_up_exps.present && !L->ffn_gate_up_exps.host_offload) {
                    if (q4_repack_one_tensor_fp8(s, &L->ffn_gate_up_exps, m3d, !keep_q4, &added, &freed) != 0) ok_layer = 0;
                } else {
                    if (L->ffn_gate_exps.present && !L->ffn_gate_exps.host_offload) {
                        if (q4_repack_one_tensor_fp8(s, &L->ffn_gate_exps, m3d, !keep_q4, &added, &freed) != 0) ok_layer = 0;
                    }
                    if (L->ffn_up_exps.present && !L->ffn_up_exps.host_offload) {
                        if (q4_repack_one_tensor_fp8(s, &L->ffn_up_exps, m3d, !keep_q4, &added, &freed) != 0) ok_layer = 0;
                    }
                }
                if (L->ffn_down_exps.present && !L->ffn_down_exps.host_offload) {
                    if (q4_repack_one_tensor_fp8(s, &L->ffn_down_exps, m3d, !keep_q4, &added, &freed) != 0) ok_layer = 0;
                }
                if (ok_layer && can_fold_sh && L->ffn_down_exps.is_fp8) {
                    int64_t n_ff = L->ffn_down_exps.cols;
                    int64_t n_em = L->ffn_down_exps.rows;
                    int64_t sh_gu_u32 = n_ff * (n_em >> 2);
                    int64_t sh_gu_sc  = n_ff * (n_em >> 7);
                    int64_t sh_dn_u32 = n_em * (n_ff >> 2);
                    int64_t sh_dn_sc  = n_em * (n_ff >> 7);
                    int cp_err = 0;
                    if (L->ffn_gate_up_exps.is_fp8) {
                        uint64_t b0 = (uint64_t)(256LL * 2LL * sh_gu_u32) * 4ULL;
                        uint64_t s0 = (uint64_t)(256LL * 2LL * sh_gu_sc) * 4ULL;
                        cp_err |= q4_copy_dev_u32_span(s, L->ffn_gate_shexp.fp8_dev, 0, L->ffn_gate_up_exps.fp8_dev, b0, sh_gu_u32);
                        cp_err |= q4_copy_dev_u32_span(s, L->ffn_up_shexp.fp8_dev,   0, L->ffn_gate_up_exps.fp8_dev, b0 + (uint64_t)sh_gu_u32 * 4ULL, sh_gu_u32);
                        cp_err |= q4_copy_dev_u32_span(s, L->ffn_gate_shexp.fp8_scales, 0, L->ffn_gate_up_exps.fp8_scales, s0, sh_gu_sc);
                        cp_err |= q4_copy_dev_u32_span(s, L->ffn_up_shexp.fp8_scales,   0, L->ffn_gate_up_exps.fp8_scales, s0 + (uint64_t)sh_gu_sc * 4ULL, sh_gu_sc);
                        if (!cp_err) L->ffn_gate_up_exps.depth = 257;
                    } else if (L->ffn_gate_exps.is_fp8 && L->ffn_up_exps.is_fp8) {
                        uint64_t b0 = (uint64_t)(256LL * sh_gu_u32) * 4ULL;
                        uint64_t s0 = (uint64_t)(256LL * sh_gu_sc) * 4ULL;
                        cp_err |= q4_copy_dev_u32_span(s, L->ffn_gate_shexp.fp8_dev, 0, L->ffn_gate_exps.fp8_dev, b0, sh_gu_u32);
                        cp_err |= q4_copy_dev_u32_span(s, L->ffn_up_shexp.fp8_dev,   0, L->ffn_up_exps.fp8_dev,   b0, sh_gu_u32);
                        cp_err |= q4_copy_dev_u32_span(s, L->ffn_gate_shexp.fp8_scales, 0, L->ffn_gate_exps.fp8_scales, s0, sh_gu_sc);
                        cp_err |= q4_copy_dev_u32_span(s, L->ffn_up_shexp.fp8_scales,   0, L->ffn_up_exps.fp8_scales,   s0, sh_gu_sc);
                        if (!cp_err) { L->ffn_gate_exps.depth = 257; L->ffn_up_exps.depth = 257; }
                    }
                    cp_err |= q4_copy_dev_u32_span(s, L->ffn_down_shexp.fp8_dev,    0, L->ffn_down_exps.fp8_dev,    (uint64_t)(256LL * sh_dn_u32) * 4ULL, sh_dn_u32);
                    cp_err |= q4_copy_dev_u32_span(s, L->ffn_down_shexp.fp8_scales, 0, L->ffn_down_exps.fp8_scales, (uint64_t)(256LL * sh_dn_sc) * 4ULL,  sh_dn_sc);
                    if (!cp_err) L->ffn_down_exps.depth = 257;
                }
                if (ok_layer && L->ffn_down_exps.is_fp8) n_moe_layers++;
            }
            (void)pc_sync_stream(s->stream);
            if (n_moe_layers > 0) s->sm90_fp8_moe_ready = 1;
        }
    }

    if (io_net_delta) *io_net_delta += (added - freed);
    fprintf(stderr,
            "[psionic-qwen4-cuda] Hopper sm_90a FP8 E4M3FN ready: %d dense tensors, %d MoE layers "
            "(+%.1f MiB FP8 / -%.1f MiB raw Q4, net %+.1f MiB)\n",
            n_dense, n_moe_layers,
            (double)added / (1024.0 * 1024.0),
            (double)freed / (1024.0 * 1024.0),
            (double)(added - freed) / (1024.0 * 1024.0));
    return 0;
}

/* ---- Blackwell sm_120a Native NVFP4 (block-16 E2M1 + UE4M3) & MXFP8 (block-32 E4M3 + UE8M0) Weight Repacking ---- */
#define Q4_SM120_NVFP4_W_GSCALE (0.015625f) /* 1/64: maps typical weight amax [0.001..42] into normal UE4M3 range */
#define Q4_SM120_NVFP4_X_GSCALE (0.0625f)   /* 1/16: maps activation amax [0.004..168] into normal UE4M3 range */

static int q4_repack_one_tensor_nvfp4(Qwen4Session *s, Q4GpuTensor *w, int is_moe_3d, int release_raw,
                                      int64_t *io_added, int64_t *io_freed) {
    if (!w || !w->present || w->aliased || w->host_offload || w->is_nvfp4 || w->is_mxfp8) return 0;
    if (w->rows <= 0 || w->cols <= 0 || (w->cols & 63) != 0) return 0;
    int64_t depth    = (is_moe_3d && w->depth > 1) ? w->depth : 1;
    int64_t tot_rows = w->rows * depth;
    int64_t n_k64    = w->cols >> 6;
    int64_t n_groups = tot_rows * n_k64;
    size_t  nv_bytes = (size_t)tot_rows * (size_t)(w->cols >> 1);
    size_t  sc_bytes = (size_t)n_groups * sizeof(uint32_t);

    int use_q8s_src = (w->is_q8s == 1 && s->d_hc_q8s_qs && s->d_hc_q8s_ds && !is_moe_3d) ? 1 : 0;
    if (!use_q8s_src && (!w->dev || w->u16_count <= 0)) return 0;

    PcBuffer d_nv = 0, d_sc = 0;
    if (pc_alloc(nv_bytes, &d_nv) != PC_OK || pc_alloc(sc_bytes, &d_sc) != PC_OK) {
        if (d_nv) pc_free(d_nv);
        if (d_sc) pc_free(d_sc);
        return 1;
    }

    PcBuffer w_src     = use_q8s_src ? s->d_hc_q8s_ds : w->dev;
    int64_t  w_cnt     = use_q8s_src ? 1 : w->u16_count;
    PcBuffer q_qs      = use_q8s_src ? s->d_hc_q8s_qs : s->d_grids;
    int64_t  q_qsc     = use_q8s_src ? (s->hc_q8s_blocks * 8) : 1;
    PcBuffer q_ds      = use_q8s_src ? s->d_hc_q8s_ds : w_src;
    int64_t  q_dsc     = use_q8s_src ? s->hc_q8s_blocks : 1;
    int64_t  qtype_arg = use_q8s_src ? -1 : (int64_t)w->qtype;

    PcArg args[12] = {
        a_int(tot_rows), a_int(w->cols), a_int(qtype_arg), a_int(w->row_bytes),
        a_int(use_q8s_src ? w->q8s_blk_off : 0),
        a_f32(Q4_SM120_NVFP4_W_GSCALE),
        a_view(w_src, 0, w_cnt),
        a_view(s->d_grids, 0, (int64_t)QWEN4_GRID_TOTAL_U32),
        a_view(q_qs, 0, q_qsc),
        a_view(q_ds, 0, q_dsc),
        a_view(d_nv, 0, (int64_t)(nv_bytes / 4)),
        a_view(d_sc, 0, n_groups)
    };
    if (q4_call(s, Q4K_NVFP4_QUANT_WEIGHTS_ROWS, n_groups, 12, args) != 0) {
        pc_free(d_nv);
        pc_free(d_sc);
        return 1;
    }

    w->nvfp4_dev    = d_nv;
    w->nvfp4_scales = d_sc;
    w->nvfp4_gscale = Q4_SM120_NVFP4_W_GSCALE;
    w->is_nvfp4     = 1;
    if (io_added) *io_added += (int64_t)(nv_bytes + sc_bytes);

    if (release_raw && w->dev && !w->aliased) {
        if (pc_sync_stream(s->stream) == PC_OK) {
            q4_release_raw_dev(w, io_freed);
        }
    }
    return 0;
}

static int q4_repack_one_tensor_mxfp8(Qwen4Session *s, Q4GpuTensor *w, int release_raw,
                                      int64_t *io_added, int64_t *io_freed) {
    if (!w || !w->present || w->aliased || w->host_offload || w->is_mxfp8 || w->is_nvfp4) return 0;
    if (w->rows <= 0 || w->cols <= 0 || (w->cols & 127) != 0) return 0;
    int64_t tot_rows = w->rows;
    int64_t n_k128   = w->cols >> 7;
    int64_t n_groups = tot_rows * n_k128;
    size_t  mx_bytes = (size_t)tot_rows * (size_t)w->cols;
    size_t  sc_bytes = (size_t)n_groups * sizeof(uint32_t);

    int use_q8s_src = (w->is_q8s == 1 && s->d_hc_q8s_qs && s->d_hc_q8s_ds) ? 1 : 0;
    if (!use_q8s_src && (!w->dev || w->u16_count <= 0)) return 0;

    PcBuffer d_mx = 0, d_sc = 0;
    if (pc_alloc(mx_bytes, &d_mx) != PC_OK || pc_alloc(sc_bytes, &d_sc) != PC_OK) {
        if (d_mx) pc_free(d_mx);
        if (d_sc) pc_free(d_sc);
        return 1;
    }

    PcBuffer w_src     = use_q8s_src ? s->d_hc_q8s_ds : w->dev;
    int64_t  w_cnt     = use_q8s_src ? 1 : w->u16_count;
    PcBuffer q_qs      = use_q8s_src ? s->d_hc_q8s_qs : s->d_grids;
    int64_t  q_qsc     = use_q8s_src ? (s->hc_q8s_blocks * 8) : 1;
    PcBuffer q_ds      = use_q8s_src ? s->d_hc_q8s_ds : w_src;
    int64_t  q_dsc     = use_q8s_src ? s->hc_q8s_blocks : 1;
    int64_t  qtype_arg = use_q8s_src ? -1 : (int64_t)w->qtype;

    PcArg args[11] = {
        a_int(tot_rows), a_int(w->cols), a_int(qtype_arg), a_int(w->row_bytes),
        a_int(use_q8s_src ? w->q8s_blk_off : 0),
        a_view(w_src, 0, w_cnt),
        a_view(s->d_grids, 0, (int64_t)QWEN4_GRID_TOTAL_U32),
        a_view(q_qs, 0, q_qsc),
        a_view(q_ds, 0, q_dsc),
        a_view(d_mx, 0, (int64_t)(mx_bytes / 4)),
        a_view(d_sc, 0, n_groups)
    };
    if (q4_call(s, Q4K_MXFP8_QUANT_WEIGHTS_ROWS, n_groups, 11, args) != 0) {
        pc_free(d_mx);
        pc_free(d_sc);
        return 1;
    }

    w->mxfp8_dev    = d_mx;
    w->mxfp8_scales = d_sc;
    w->is_mxfp8     = 1;
    if (io_added) *io_added += (int64_t)(mx_bytes + sc_bytes);

    if (release_raw && w->dev && !w->aliased) {
        if (pc_sync_stream(s->stream) == PC_OK) {
            q4_release_raw_dev(w, io_freed);
        }
    }
    return 0;
}

static int q4_init_sm120_nvfp4_weights(Qwen4Session *s, int n_layers_load, int64_t *io_net_delta,
                                       char *err, size_t err_bytes) {
    (void)err; (void)err_bytes;
    if (!s || s->dev_info.major != 12) return 0;
    const char *env_nv = getenv("QWEN4_SM120_NVFP4");
    if (env_nv && atoi(env_nv) == 0) return 0;
    if (!s->kernels[Q4K_NVFP4_QUANT_WEIGHTS_ROWS] || !s->kernels[Q4K_SM120_NVFP4_GEMM_64] ||
        !s->kernels[Q4K_SM120_NVFP4_GEMM_16] || !s->kernels[Q4K_SM120_NVFP4_MOE_GU] ||
        !s->kernels[Q4K_SM120_NVFP4_MOE_DN]) {
        return 0;
    }

    const char *env_dense_mx = getenv("QWEN4_SM120_DENSE_MXFP8");
    int dense_mxfp8 = ((!env_dense_mx || atoi(env_dense_mx) != 0) &&
                       s->kernels[Q4K_MXFP8_QUANT_WEIGHTS_ROWS] != NULL) ? 1 : 0;
    const char *env_keep_q4 = getenv("QWEN4_SM120_KEEP_Q4");
    int keep_q4 = (env_keep_q4 && atoi(env_keep_q4) != 0) ? 1 : 0;
    const char *env_moe = getenv("QWEN4_SM120_NVFP4_MOE");
    int want_moe_nv = (!env_moe || atoi(env_moe) != 0) ? 1 : 0;

    int64_t added = 0, freed = 0;
    int n_dense_nv = 0, n_dense_mx = 0, n_moe_layers = 0;

    /* 1. Dense trunk linear projections -> MXFP8 (8.25 bpw, default: KL < 0.001 nats on 3.5% of weights)
          or NVFP4 (4.5 bpw via QWEN4_SM120_DENSE_MXFP8=0); 96.5% MoE experts -> native NVFP4 (4.5 bpw).
          Release raw GGUF buffers layer-by-layer so total weights stay <= 20 GiB!
          Keep embeddings, LM head, router gate, and norms in high precision (Sensitivity Ladder). */
    for (int il = 0; il < n_layers_load; il++) {
        Q4CudaLayer *L = &s->layers[il];
        Q4GpuTensor *dense_list[11] = {
            &L->attn_qkv_gate, &L->attn_qkv, &L->attn_gate, &L->ssm_out,
            &L->attn_q, &L->attn_k, &L->attn_v, &L->attn_output,
            &L->ffn_gate_shexp, &L->ffn_up_shexp, &L->ffn_down_shexp
        };
        for (int j = 0; j < 11; j++) {
            if (dense_mxfp8) {
                if (q4_repack_one_tensor_mxfp8(s, dense_list[j], !keep_q4, &added, &freed) == 0 && dense_list[j]->is_mxfp8) {
                    n_dense_mx++;
                }
            } else {
                if (q4_repack_one_tensor_nvfp4(s, dense_list[j], 0, !keep_q4, &added, &freed) == 0 && dense_list[j]->is_nvfp4) {
                    n_dense_nv++;
                }
            }
        }
    }
    if (pc_sync_stream(s->stream) != PC_OK) return 0;

    /* 2. Routed MoE experts -> native NVFP4 (4.5 bpw < Q4_K_M 4.8 bpw, net VRAM shrinks!). */
    if (want_moe_nv) {
        for (int il = 0; il < n_layers_load; il++) {
            Q4CudaLayer *L = &s->layers[il];
            int ok_layer = 1;
            if (L->ffn_gate_up_exps.present && !L->ffn_gate_up_exps.host_offload) {
                if (q4_repack_one_tensor_nvfp4(s, &L->ffn_gate_up_exps, 1, !keep_q4, &added, &freed) != 0) ok_layer = 0;
            } else {
                if (L->ffn_gate_exps.present && !L->ffn_gate_exps.host_offload) {
                    if (q4_repack_one_tensor_nvfp4(s, &L->ffn_gate_exps, 1, !keep_q4, &added, &freed) != 0) ok_layer = 0;
                }
                if (L->ffn_up_exps.present && !L->ffn_up_exps.host_offload) {
                    if (q4_repack_one_tensor_nvfp4(s, &L->ffn_up_exps, 1, !keep_q4, &added, &freed) != 0) ok_layer = 0;
                }
            }
            if (L->ffn_down_exps.present && !L->ffn_down_exps.host_offload) {
                if (q4_repack_one_tensor_nvfp4(s, &L->ffn_down_exps, 1, !keep_q4, &added, &freed) != 0) ok_layer = 0;
            }
            if (ok_layer && L->ffn_down_exps.is_nvfp4) n_moe_layers++;
        }
        (void)pc_sync_stream(s->stream);
        if (n_moe_layers > 0) s->sm120_nvfp4_moe_ready = 1;
    }

    if (io_net_delta) *io_net_delta += (added - freed);
    fprintf(stderr,
            "[psionic-qwen4-cuda] Blackwell sm_120a NVFP4/MXFP8 ready: %d NVFP4 dense, %d MXFP8 dense, %d NVFP4 MoE layers "
            "(+%.1f MiB / -%.1f MiB raw, net %+.1f MiB)\n",
            n_dense_nv, n_dense_mx, n_moe_layers,
            (double)added / (1024.0 * 1024.0),
            (double)freed / (1024.0 * 1024.0),
            (double)(added - freed) / (1024.0 * 1024.0));
    return 0;
}

static int q4_quant_df_bf16_span(Qwen4Session *s, PcBuffer d_stage, const uint16_t *src_bf16,
                                 int64_t n_blks, int64_t dst_blk_off) {
    size_t nbytes = (size_t)n_blks * 32ULL * sizeof(uint16_t);
    if (pc_upload(d_stage, src_bf16, nbytes, s->stream) != PC_OK) return 1;
    PcArg aq[9] = {
        a_int(n_blks), a_int((int64_t)QWEN4_GGML_BF16), a_int(32), a_int(64), a_int(dst_blk_off),
        a_view(d_stage, 0, n_blks * 32),
        a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_df_q8s_qs, 0, DF_Q8S_TOTAL_BLKS * 8),
        a_view(s->d_df_q8s_ds, 0, DF_Q8S_TOTAL_BLKS)
    };
    return q4_call(s, Q4K_QUANT_ANY_Q8S, n_blks, 9, aq);
}

static int q4_init_dflash_gpu_weights(Qwen4Session *s, uint64_t *out_w_bytes, uint64_t *out_rec_bytes,
                                      uint64_t *out_scr_bytes, char *err, size_t err_bytes) {
    if (!s->dflash_ready) return 0;
    const Qwen4DFlashCheckpoint *ck = &s->dflash_ck;
    const size_t V = (size_t)s->gguf.hp.n_vocab;
    const size_t qs_b = (size_t)DF_Q8S_TOTAL_BLKS * 32ULL;
    const size_t ds_b = (size_t)DF_Q8S_TOTAL_BLKS * 2ULL;
    const size_t bf_b = (size_t)DF_BF16_TOTAL_U16 * 2ULL;
    const size_t cb_b = V * 256ULL * sizeof(uint16_t);
    const size_t ring_b = 5ULL * 2048ULL * 256ULL * sizeof(uint16_t);
    const char *df_fv_env = getenv("QWEN4_DFLASH_FULL_VOCAB");
    int can_dv_supp = (s->mtp_dvocab_ready >= 1 && s->d_dvocab_ids && s->dvocab_rev &&
                       (s->gguf.output.data != NULL || s->gguf.tok_embd.data != NULL)) ? 1 : 0;
    int want_fv = df_fv_env ? (atoi(df_fv_env) != 0 ? 1 : 0) : (can_dv_supp ? 0 : 1);
    s->dflash_full_vocab = (want_fv && s->output.present) ? 1 : 0;

    if (pc_alloc(qs_b, &s->d_df_q8s_qs) != PC_OK ||
        pc_alloc(ds_b, &s->d_df_q8s_ds) != PC_OK ||
        pc_alloc(bf_b, &s->d_df_bf16) != PC_OK ||
        pc_alloc(cb_b, &s->d_df_pred_cb) != PC_OK ||
        pc_alloc(cb_b, &s->d_df_succ_cb) != PC_OK ||
        pc_alloc(128ULL * sizeof(float), &s->d_df_inv_freq) != PC_OK ||
        pc_alloc(ring_b, &s->d_df_k_ring) != PC_OK ||
        pc_alloc(ring_b, &s->d_df_v_ring) != PC_OK ||
        pc_alloc(512ULL * 64ULL * 32ULL, &s->d_df_supp_qs) != PC_OK ||
        pc_alloc(512ULL * 64ULL * 2ULL, &s->d_df_supp_ds) != PC_OK ||
        pc_alloc(512ULL * sizeof(int32_t), &s->d_df_supp_ids) != PC_OK ||
        pc_alloc(sizeof(((Q4DFlashPinned *)0)->in), &s->d_df_in) != PC_OK ||
        pc_alloc(32ULL, &s->d_df_ctx_ctrl) != PC_OK ||
        pc_alloc(960ULL, &s->d_df_out) != PC_OK ||
        pc_host_alloc(sizeof(Q4DFlashPinned), (void **)&s->h_df_pinned) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to allocate DFlash2 weight/ring buffers: %s", pc_log());
        return 1;
    }
    s->dflash_in_dv      = (uint8_t *)calloc(V, 1u);
    s->dflash_supp_stamp = (uint32_t *)calloc(V, sizeof(uint32_t));
    if (!s->dflash_in_dv || !s->dflash_supp_stamp) {
        q4_set_err(err, err_bytes, "out of host memory for DFlash2 supplement tables");
        return 1;
    }
    if (s->dflash_full_vocab) {
        memset(s->dflash_in_dv, 1, V);
    } else if (s->dvocab_rev) {
        for (size_t v = 0; v < V; v++) s->dflash_in_dv[v] = (s->dvocab_rev[v] >= 0) ? 1u : 0u;
    }
    memset(s->h_df_pinned, 0, sizeof(Q4DFlashPinned));

    uint16_t *h_bf = (uint16_t *)calloc(DF_BF16_TOTAL_U16, sizeof(uint16_t));
    float h_inv[128];
    if (!h_bf) {
        q4_set_err(err, err_bytes, "out of host memory staging DFlash2 BF16 weights");
        return 1;
    }
    memcpy(h_bf + DF_BF16_HNORM_OFF, ck->hidden_norm_weight, 2048ULL * 2ULL);
    memcpy(h_bf + DF_BF16_NORM_OFF,  ck->norm_weight, 2048ULL * 2ULL);
    for (int l = 0; l < QWEN4_DFLASH_LAYERS; l++) {
        const Qwen4DFlashLayerTensors *L = &ck->layers[l];
        uint16_t *ln = h_bf + DF_BF16_LN_BASE + l * DF_BF16_LN_STRIDE;
        memcpy(ln + 0,    L->input_layernorm,          2048ULL * 2ULL);
        memcpy(ln + 2048, L->post_attention_layernorm, 2048ULL * 2ULL);
        memcpy(ln + 4096, L->q_norm,                   128ULL * 2ULL);
        memcpy(ln + 4224, L->k_norm,                   128ULL * 2ULL);
        memcpy(h_bf + DF_BF16_BASEK_OFF + (2 * l + 0) * 8192, L->attn_conv_base_kernel, 8192ULL * 2ULL);
        memcpy(h_bf + DF_BF16_BASEK_OFF + (2 * l + 1) * 8192, L->mlp_conv_base_kernel,  8192ULL * 2ULL);
    }
    if (s->gguf.tok_embd.present && s->gguf.tok_embd.data) {
        qwen4_dflash_dequant_embd_row_bf16(&s->gguf.tok_embd, ck->mask_token_id, h_bf + DF_BF16_MASK_OFF);
    } else if (s->tok_embd.present && s->tok_embd.dev && s->tok_embd.row_bytes > 0 &&
               s->tok_embd.row_bytes <= 16384 && ck->mask_token_id >= 0 && ck->mask_token_id < s->tok_embd.rows) {
        uint8_t row_raw[16384];
        PcBuffer msrc = s->tok_embd.dev + (uint64_t)ck->mask_token_id * (uint64_t)s->tok_embd.row_bytes;
        if (pc_download(row_raw, msrc, (size_t)s->tok_embd.row_bytes, s->stream) == PC_OK && pc_sync_stream(s->stream) == PC_OK) {
            Qwen4Tensor tmp_e;
            memset(&tmp_e, 0, sizeof tmp_e);
            tmp_e.present = 1; tmp_e.type = s->tok_embd.qtype;
            tmp_e.dims[0] = (uint64_t)s->tok_embd.cols; tmp_e.dims[1] = 1ULL;
            tmp_e.nbytes = (uint64_t)s->tok_embd.row_bytes; tmp_e.data = row_raw;
            qwen4_dflash_dequant_embd_row_bf16(&tmp_e, 0, h_bf + DF_BF16_MASK_OFF);
        }
    }
    memcpy(h_bf + DF_BF16_SELPROJ_OFF, ck->sel_hidden_proj, 256ULL * 2048ULL * 2ULL);
    qwen4_dflash_build_inv_freq(ck->rope_theta, h_inv);

    int up_err = (pc_upload(s->d_df_bf16, h_bf, bf_b, s->stream) != PC_OK ||
                  pc_upload(s->d_df_pred_cb, ck->sel_pred_codebook, cb_b, s->stream) != PC_OK ||
                  pc_upload(s->d_df_succ_cb, ck->sel_succ_codebook, cb_b, s->stream) != PC_OK ||
                  pc_upload(s->d_df_inv_freq, h_inv, sizeof h_inv, s->stream) != PC_OK);
    pc_sync_stream(s->stream);
    free(h_bf);
    if (up_err) {
        q4_set_err(err, err_bytes, "failed to upload DFlash2 BF16/codebook buffers: %s", pc_log());
        return 1;
    }

    PcBuffer d_stage = 0;
    if (pc_alloc(42ULL << 20, &d_stage) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to allocate DFlash2 Q8S staging buffer: %s", pc_log());
        return 1;
    }
    int qrc = q4_quant_df_bf16_span(s, d_stage, ck->fc_weight, DF_Q8S_FC_BLKS, 0);
    for (int l = 0; l < QWEN4_DFLASH_LAYERS && qrc == 0; l++) {
        const Qwen4DFlashLayerTensors *L = &ck->layers[l];
        int64_t lb = DF_Q8S_FC_BLKS + (int64_t)l * DF_Q8S_LAYER_STRIDE;
        qrc |= q4_quant_df_bf16_span(s, d_stage, L->attn_conv_proj, 32768,  lb + DF_Q8S_AC_OFF);
        qrc |= q4_quant_df_bf16_span(s, d_stage, L->q_proj,         131072, lb + DF_Q8S_QKV_OFF);
        qrc |= q4_quant_df_bf16_span(s, d_stage, L->k_proj,         16384,  lb + DF_Q8S_QKV_OFF + 131072);
        qrc |= q4_quant_df_bf16_span(s, d_stage, L->v_proj,         16384,  lb + DF_Q8S_QKV_OFF + 147456);
        qrc |= q4_quant_df_bf16_span(s, d_stage, L->o_proj,         131072, lb + DF_Q8S_O_OFF);
        qrc |= q4_quant_df_bf16_span(s, d_stage, L->mlp_conv_proj,  32768,  lb + DF_Q8S_MC_OFF);
        qrc |= q4_quant_df_bf16_span(s, d_stage, L->gate_proj,      393216, lb + DF_Q8S_GU_OFF);
        qrc |= q4_quant_df_bf16_span(s, d_stage, L->up_proj,        393216, lb + DF_Q8S_GU_OFF + 393216);
        qrc |= q4_quant_df_bf16_span(s, d_stage, L->down_proj,      393216, lb + DF_Q8S_DN_OFF);
    }
    pc_sync_stream(s->stream);
    pc_free(d_stage);
    qwen4_dflash_close(&s->dflash_ck);
    if (qrc != 0) {
        q4_set_err(err, err_bytes, "DFlash2 BF16->Q8S GPU quantization failed: %s", s->error[0] ? s->error : pc_log());
        return 1;
    }

    size_t fcap = (size_t)(s->dflash_feat_cap > 0 ? s->dflash_feat_cap : 512);
    size_t f32_elems = fcap * 2048ULL;
    if (f32_elems < 8ULL * 12288ULL) f32_elems = 8ULL * 12288ULL;
    uint64_t df_scr = 0;
#define Q4_DF_SCR(field, sz) do { \
    size_t _z = (sz); \
    if (pc_alloc(_z, &s->field) != PC_OK) { \
        q4_set_err(err, err_bytes, "DFlash2 scratch alloc failed (" #field "): %s", pc_log()); \
        return 1; \
    } \
    df_scr += _z; \
} while (0)
    Q4_DF_SCR(d_df_feat,      fcap * 10240ULL * 2ULL);
    Q4_DF_SCR(d_df_ctx,       fcap * 2048ULL * 2ULL);
    Q4_DF_SCR(d_df_x,         8ULL * 2048ULL * 2ULL);
    Q4_DF_SCR(d_df_n,         8ULL * 2048ULL * 2ULL);
    Q4_DF_SCR(d_df_y,         8ULL * 2048ULL * 2ULL);
    Q4_DF_SCR(d_df_cproj,     8ULL * 512ULL * 4ULL);
    Q4_DF_SCR(d_df_f32_scr,   f32_elems * 4ULL);
    Q4_DF_SCR(d_df_mlp_h,     8ULL * 6144ULL * 2ULL);
    Q4_DF_SCR(d_df_q,         8ULL * 2048ULL * 2ULL);
    Q4_DF_SCR(d_df_k,         8ULL * 256ULL * 2ULL);
    Q4_DF_SCR(d_df_v,         8ULL * 256ULL * 2ULL);
    Q4_DF_SCR(d_df_swa_ws,    32ULL * 128ULL * 132ULL * 4ULL);
    size_t df_lg_vocab = s->dflash_full_vocab ? V : (size_t)Q4_DVOCAB_SIZE;
    Q4_DF_SCR(d_df_logits,    7ULL * df_lg_vocab * 4ULL);
    Q4_DF_SCR(d_df_supp_lg,   7ULL * 512ULL * 4ULL);
    Q4_DF_SCR(d_df_s1_vals,   7ULL * 512ULL * 4ULL);
    Q4_DF_SCR(d_df_s1_ids,    7ULL * 512ULL * 4ULL);
    Q4_DF_SCR(d_df_topk_vals, 7ULL * 16ULL * 4ULL);
    Q4_DF_SCR(d_df_topk_ids,  7ULL * 16ULL * 4ULL);
    Q4_DF_SCR(d_df_gproj,     7ULL * 256ULL * 4ULL);
#undef Q4_DF_SCR

    pc_fill(s->d_df_supp_qs, 0, (512ULL * 64ULL * 32ULL) / 4ULL, s->stream);
    pc_fill(s->d_df_supp_ds, 0, (512ULL * 64ULL * 2ULL) / 4ULL, s->stream);
    pc_fill(s->d_df_supp_ids, 0, 512ULL, s->stream);
    if ((size_t)s->dev_info.l2_bytes >= (48ULL << 20)) {
        size_t pin_df = ((size_t)s->dev_info.l2_bytes >= (96ULL << 20)) ? (96ULL << 20) : (36ULL << 20);
        if (pin_df > qs_b) pin_df = qs_b;
        (void)pc_stream_pin_l2(s->stream, s->d_df_q8s_qs, pin_df, 1.0f);
    }
    pc_sync_stream(s->stream);

    if (out_w_bytes)   *out_w_bytes   = (uint64_t)(qs_b + ds_b + bf_b + 2ULL * cb_b + 128ULL * 4ULL + 512ULL * 64ULL * 34ULL + 512ULL * 4ULL);
    if (out_rec_bytes) *out_rec_bytes = (uint64_t)(2ULL * ring_b);
    if (out_scr_bytes) *out_scr_bytes = df_scr + 1024ULL;
    return 0;
}

static double q4_rng_u01(uint64_t *rng_state);

static int q4_ensure_host_batch_scr(Qwen4Session *s) {
    if (!s->h_batch_pos) {
        s->h_batch_pos = (int32_t *)calloc((size_t)(Q4_MAX_BATCH * 3 + 8), sizeof(int32_t));
    }
    if (!s->h_batch_ple_prev) {
        s->h_batch_ple_prev = (int32_t *)calloc((size_t)Q4_MAX_BATCH * QWEN4_MAX_PLE_NGRAM, sizeof(int32_t));
    }
    if (!s->h_batch_ple_rows) {
        s->h_batch_ple_rows = (int32_t *)calloc((size_t)Q4_MAX_BATCH * QWEN4_MAX_PLE_HEADS, sizeof(int32_t));
    }
    return (s->h_batch_pos && s->h_batch_ple_prev && s->h_batch_ple_rows) ? 0 : -1;
}

#include "qwen4-cuda-rc06.h"

static int q4_gather_ple_rows_f32(const Qwen4Session *s, const int32_t *row_idxs, size_t n_rows,
                                  int parallel, float *dst, char *err, size_t err_bytes) {
    if (s->is_safetensors_bundle) {
        return q4_ple_gather_bundle_f32(s, row_idxs, n_rows, parallel, dst, err, err_bytes);
    }
    return qwen4_ple_gather_f32(&s->gguf, row_idxs, n_rows, parallel, dst, err, err_bytes);
}

int qwen4_session_open(const Qwen4SessionOpts *opts, Qwen4Session **out, char *err, size_t err_bytes) {
    if (out) *out = NULL;
    const char *bundle_dir = (opts && opts->safetensors_bundle_dir && opts->safetensors_bundle_dir[0])
                           ? opts->safetensors_bundle_dir
                           : ((opts && q4_rc06_is_bundle_dir(opts->gguf_path)) ? opts->gguf_path : NULL);
    const char *primary_model_path = bundle_dir ? bundle_dir : (opts ? opts->gguf_path : NULL);
    if (!opts || !primary_model_path || !primary_model_path[0] || !out) {
        q4_set_err(err, err_bytes, "invalid Qwen4SessionOpts");
        return 1;
    }

    Qwen4Session *s = (Qwen4Session *)calloc(1, sizeof *s);
    if (!s) {
        q4_set_err(err, err_bytes, "out of host memory");
        return 1;
    }
    s->graph_dense_mode = -1;
    s->graph_btiles = -1;
    s->mtp_graph_dense = -1;
    s->mtp_graph_btiles = -1;
    s->mtp_graph_chain_max = -1;
    s->active_snaps = (int)q4_clamp_prefix_slots((int64_t)opts->prefix_slots);

    q4_emit_startup_status("Opening CUDA GPU…", "Initializing NVIDIA CUDA driver");
    if (pc_open(&s->dev_info) != PC_OK) {
        q4_set_err(err, err_bytes, "CUDA device unavailable: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }

    q4_emit_startup_status("Loading Qwen4 weights…", "%s · mapping GGUF shards & PLE table",
                           s->dev_info.name[0] ? s->dev_info.name : "NVIDIA CUDA");
    size_t init_free_vram = s->dev_info.free_bytes;
    size_t init_total_vram = s->dev_info.total_bytes;
    pc_memory(&init_free_vram, &init_total_vram);
    Q4Rc06Index *rc06_idx = NULL;
    if (bundle_dir) {
        rc06_idx = (Q4Rc06Index *)calloc(1, sizeof(Q4Rc06Index));
        if (!rc06_idx) {
            q4_set_err(err, err_bytes, "out of host memory for Q4Rc06Index");
            qwen4_session_close(s);
            return 1;
        }
        if (q4_rc06_verify_and_mmap(s, bundle_dir, rc06_idx, err, err_bytes) != 0 ||
            q4_rc06_populate_hparams_and_ple(s, bundle_dir, rc06_idx, err, err_bytes) != 0) {
            free(rc06_idx);
            qwen4_session_close(s);
            return 1;
        }
        if (opts->mmproj_path && opts->mmproj_path[0]) {
            if (qwen4_gguf_attach_mmproj(&s->gguf, opts->mmproj_path, 0, err, err_bytes) != QWEN4_ADMIT_OK ||
                qwen4_vision_init(&s->gguf.mmproj, &s->vision, err, err_bytes) != QWEN4_VISION_OK) {
                free(rc06_idx);
                qwen4_session_close(s);
                return 1;
            }
            s->vision_ready = 1;
            s->mmproj_loaded = 1;
        }
    } else {
        Qwen4OpenOpts gg_opts;
        memset(&gg_opts, 0, sizeof gg_opts);
        gg_opts.path = opts->gguf_path;
        gg_opts.repack_lm_head = (init_total_vram > 0 && init_total_vram <= 17ULL * 1024ULL * 1024ULL * 1024ULL) ? 1 : -1;
        int admit = qwen4_gguf_open_ex(&gg_opts, &s->gguf, err, err_bytes);
        if (admit != QWEN4_ADMIT_OK) {
            qwen4_session_close(s);
            return 1;
        }
        if ((opts->mtp_path && opts->mtp_path[0]) || (opts->mmproj_path && opts->mmproj_path[0])) {
            q4_emit_startup_status("Loading MTP & vision…", "Attaching speculative head and vision encoder");
        }
        if (opts->mtp_path && opts->mtp_path[0]) {
            if (qwen4_gguf_attach_mtp(&s->gguf, opts->mtp_path, 0, err, err_bytes) != QWEN4_ADMIT_OK) {
                qwen4_session_close(s);
                return 1;
            }
        }
        if (opts->mmproj_path && opts->mmproj_path[0]) {
            if (qwen4_gguf_attach_mmproj(&s->gguf, opts->mmproj_path, 0, err, err_bytes) != QWEN4_ADMIT_OK) {
                qwen4_session_close(s);
                return 1;
            }
            if (qwen4_vision_init(&s->gguf.mmproj, &s->vision, err, err_bytes) != QWEN4_VISION_OK) {
                qwen4_session_close(s);
                return 1;
            }
            s->vision_ready = 1;
            s->mmproj_loaded = 1;
        }

        /* Load BPE tokenizer zero-copy from primary shard[0] mmap */
        if (qwen4_tokenizer_load_gguf_mem(&s->tok, s->gguf.shards[0].map, s->gguf.shards[0].map_size,
                                          err, err_bytes) == QWEN4_OK ||
            qwen4_tokenizer_load_gguf(&s->tok, opts->gguf_path, err, err_bytes) == QWEN4_OK) {
            s->tok_ready = 1;
        } else {
            qwen4_session_close(s);
            return 1;
        }
    }

    q4_emit_startup_status("Loading CUDA kernels…", "Loading qwen4-kernels-cuda (.ptxb / sm_%d%d)",
                           s->dev_info.major, s->dev_info.minor);
    char loaded_kpath[1200] = {0};
    double k_sec = 0.0;
    if (q4_load_cuda_module(opts->kernel_path, &s->module, loaded_kpath, sizeof loaded_kpath, &k_sec, err, err_bytes) != 0) {
        qwen4_session_close(s);
        return 1;
    }
    for (int k = 0; k < Q4K_COUNT; k++) {
        if (pc_kernel(s->module, g_q4_knames[k], &s->kernels[k]) != PC_OK) {
            q4_set_err(err, err_bytes, "missing CUDA kernel %s: %s", g_q4_knames[k], pc_log());
            qwen4_session_close(s);
            return 1;
        }
    }
    if (pc_stream(&s->stream) != PC_OK ||
        pc_stream(&s->aux_stream) != PC_OK ||
        pc_event(&s->aux_fork_ev) != PC_OK ||
        pc_event(&s->aux_join_ev) != PC_OK ||
        pc_stream(&s->ple_stream) != PC_OK ||
        pc_event(&s->ple_event) != PC_OK ||
        pc_stream(&s->prefix_copy_stream) != PC_OK ||
        pc_event(&s->prefix_copy_ev) != PC_OK ||
        pc_stream(&s->tbo_stream_b) != PC_OK ||
        pc_event(&s->tbo_ev_a) != PC_OK ||
        pc_event(&s->tbo_ev_b) != PC_OK) {
        free(rc06_idx);
        q4_set_err(err, err_bytes, "failed to create CUDA streams/events: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }
    for (int i = 0; i < Q4_SLOT_STREAMS; i++) {
        if (pc_stream(&s->slot_streams[i]) != PC_OK ||
            pc_event(&s->slot_join_ev[i]) != PC_OK) {
            q4_set_err(err, err_bytes, "failed to create CUDA slot streams: %s", pc_log());
            qwen4_session_close(s);
            return 1;
        }
    }
    s->active_stream = s->stream;
    {
        const char *coop_env = getenv("QWEN4_COOP_DECODE");
        int coop_on = (!coop_env || atoi(coop_env) != 0) ? 1 : 0;
        if (coop_on && s->dev_info.coop_launch) {
            int g_sub = pc_max_coop_groups(s->kernels[Q4K_HC_SUBLAYER_COOP_1], 256);
            int g_gdn = pc_max_coop_groups(s->kernels[Q4K_HC_GDN_COOP_1],      256);
            int g_qsa = pc_max_coop_groups(s->kernels[Q4K_HC_QSA_PREP_COOP_1], 256);
            int g_moe = pc_max_coop_groups(s->kernels[Q4K_HC_MOE_COOP_1],      256);
            if (g_sub > 1024) g_sub = 1024;
            if (g_gdn > 1024) g_gdn = 1024;
            if (g_qsa > 1024) g_qsa = 1024;
            if (g_moe > 1024) g_moe = 1024;
            int min_g = g_sub;
            if (g_gdn < min_g) min_g = g_gdn;
            if (g_qsa < min_g) min_g = g_qsa;
            if (g_moe < min_g) min_g = g_moe;
            if (min_g >= 32) {
                if (pc_alloc(16 * sizeof(uint32_t), &s->d_coop_sync) == PC_OK &&
                    pc_fill(s->d_coop_sync, 0, 16, s->stream) == PC_OK &&
                    pc_sync_stream(s->stream) == PC_OK) {
                    s->coop_n_ctas   = min_g;
                    s->coop_ctas_sub = g_sub;
                    s->coop_ctas_gdn = g_gdn;
                    s->coop_ctas_qsa = g_qsa;
                    s->coop_ctas_moe = g_moe;
                }
            }
        }
    }

    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    s->disable_qsa = opts->disable_qsa ? 1 : 0;
    s->layer_start = (opts->layer_start > 0) ? opts->layer_start : 0;
    s->layer_end   = (opts->layer_end > 0) ? opts->layer_end : (int)hp->n_layer;
    if (s->layer_start < 0 || s->layer_start >= s->layer_end || s->layer_end > (int)hp->n_layer) {
        q4_set_err(err, err_bytes, "invalid Mode S2 layer slice [%d, %d) for n_layer=%d",
                   s->layer_start, s->layer_end, (int)hp->n_layer);
        qwen4_session_close(s);
        return 1;
    }
    const int is_partial_stage = (s->layer_start > 0 || s->layer_end < (int)hp->n_layer) ? 1 : 0;
    if (is_partial_stage) {
        s->gguf.hp.n_layer_nextn = 0;
        s->gguf.hp.n_layer_all   = s->gguf.hp.n_layer;
    }
    s->draft_k_default = (!is_partial_stage && opts->draft_k > 0) ? (opts->draft_k > Q4_MAX_DRAFT ? Q4_MAX_DRAFT : opts->draft_k) : 0;
    for (int il = 0; il < QWEN4_MAX_LAYERS; il++) s->dflash_tap_slot[il] = -1;
    const char *no_mtp_env = getenv("QWEN4_CUDA_NO_MTP");
    const char *no_df_env  = getenv("QWEN4_CUDA_NO_DFLASH");
    int no_mtp = (is_partial_stage || (no_mtp_env && atoi(no_mtp_env) != 0)) ? 1 : 0;
    int has_explicit_mtp = (opts->mtp_path && opts->mtp_path[0]) ? 1 : 0;
    int has_explicit_df  = (opts->dflash_dir && opts->dflash_dir[0]) ? 1 : 0;
    if (!has_explicit_mtp && opts->draft_k <= 0 && opts->no_dflash) {
        no_mtp = 1;
        s->gguf.hp.n_layer_nextn = 0;
        s->gguf.hp.n_layer_all   = s->gguf.hp.n_layer;
    }
    int no_df  = (is_partial_stage || opts->no_dflash || no_mtp || (!has_explicit_df && has_explicit_mtp) ||
                  (no_df_env && atoi(no_df_env) != 0)) ? 1 : 0;

    char dflash_dir[1024] = {0};
    if (!no_df && hp->n_embd == 2048 &&
        qwen4_dflash_resolve_dir(primary_model_path, opts->dflash_dir,
                                 no_df, dflash_dir, sizeof dflash_dir)) {
        if (qwen4_dflash_open(dflash_dir, (int)hp->n_layer, (int)hp->n_vocab,
                              &s->dflash_ck, err, err_bytes) != 0) {
            qwen4_session_close(s);
            return 1;
        }
        s->dflash_ready     = 1;
        s->dflash_eps       = s->dflash_ck.rms_norm_eps;
        s->dflash_is_causal = s->dflash_ck.is_causal;
        for (int t = 0; t < QWEN4_DFLASH_LAYERS; t++) {
            int tl = s->dflash_ck.tap_trunk_layers[t];
            if (tl >= 0 && tl < QWEN4_MAX_LAYERS) s->dflash_tap_slot[tl] = t;
        }
        /* Skip loading embedded `blk.40` MTP only on <32 GB GPUs when --mtp was not explicitly passed;
           on >=32 GB GPUs (H100 / RTX PRO 6000) or explicit --mtp, keep BOTH DFlash2 (C=1) AND blk.40 MTP (C=2..4)! */
        if ((!opts->mtp_path || !opts->mtp_path[0]) && s->dev_info.total_bytes < 32ULL * 1024ULL * 1024ULL * 1024ULL) {
            s->gguf.hp.n_layer_nextn = 0;
            s->gguf.hp.n_layer_all   = s->gguf.hp.n_layer;
            s->mtp_loaded            = 0;
        } else {
            s->mtp_loaded = (hp->n_layer_nextn > 0 && !no_mtp) ? 1 : 0;
        }
    } else {
        s->mtp_loaded = (hp->n_layer_nextn > 0 && !no_mtp) ? 1 : 0;
    }
    const int spec_ready = (s->mtp_loaded || s->dflash_ready) ? 1 : 0;

    size_t free_vram = s->dev_info.free_bytes;
    size_t total_vram = s->dev_info.total_bytes;
    pc_memory(&free_vram, &total_vram);
    const char *vram_cap_env = getenv("QWEN4_CUDA_MAX_VRAM_MB");
    if (vram_cap_env && atoi(vram_cap_env) > 0) {
        size_t cap_b = (size_t)atoi(vram_cap_env) * 1024ULL * 1024ULL;
        if (cap_b < free_vram) free_vram = cap_b;
    }

    int req_ctx = opts->max_ctx;
    if (req_ctx <= 0) {
        req_ctx = (free_vram >= 28ULL * 1024ULL * 1024ULL * 1024ULL) ? 65536 : 32768;
    }
    if (req_ctx > (int)hp->context_length) req_ctx = (int)hp->context_length;
    if (req_ctx < 256) req_ctx = 256;
    s->max_ctx = req_ctx;

    s->n_attn_trunk = 0;
    s->n_recr_trunk = 0;
    for (int il = 0; il < (int)hp->n_layer; il++) {
        if (hp->is_recurrent[il]) {
            s->layers[il].is_recurrent = 1;
            s->layers[il].recr_slot = s->n_recr_trunk++;
            s->layers[il].attn_slot = -1;
        } else {
            s->layers[il].is_recurrent = 0;
            s->layers[il].attn_slot = s->n_attn_trunk++;
            s->layers[il].recr_slot = -1;
        }
        s->layers[il].is_ple = (il == (int)hp->ple_layer && hp->n_ple > 0) ? 1 : 0;
    }
    s->n_attn_all = s->n_attn_trunk + (s->mtp_loaded ? 1 : 0);
    if (s->mtp_loaded) {
        int ml = (int)hp->n_layer;
        s->layers[ml].is_recurrent = 0;
        s->layers[ml].is_ple = 0;
        s->layers[ml].attn_slot = s->n_attn_trunk;
        s->layers[ml].recr_slot = -1;
    }

    int n_layers_load = (int)hp->n_layer + (s->mtp_loaded ? 1 : 0);

    /* KV cache quantization mode:
       - `QWEN4_KV_BF16=1`: `kv_mode = 0` (`FP16`, `64 B/32`)
       - `QWEN4_KV_Q4=1` or auto on `<= 17 GiB` GPUs when `max_ctx > 68,608` (> 64K): `kv_mode = 2` (Hadamard `q4_0`, `18 B/32`)
       - Default: `kv_mode = 1` (`kv_q8`, `34 B/32`) */
    const char *kv_bf16_env = getenv("QWEN4_KV_BF16");
    const char *kv_q8_env   = getenv("QWEN4_KV_Q8");
    const char *kv_q4_env   = getenv("QWEN4_KV_Q4");
    if (kv_bf16_env && atoi(kv_bf16_env) != 0) {
        s->kv_mode = 0;
    } else if ((kv_q4_env && atoi(kv_q4_env) != 0) ||
               (total_vram <= 17ULL * 1024ULL * 1024ULL * 1024ULL && s->max_ctx > 68608 &&
                !(kv_q8_env && atoi(kv_q8_env) != 0))) {
        s->kv_mode = 2;
    } else {
        s->kv_mode = 1;
    }

    const char *no_kv_grow_env = getenv("QWEN4_NO_KV_GROW");
    int no_kv_grow = (no_kv_grow_env && atoi(no_kv_grow_env) != 0) ? 1 : 0;
    s->kv_cap = (!no_kv_grow && s->max_ctx > Q4_KV_PAGE_TOKENS) ? Q4_KV_PAGE_TOKENS : s->max_ctx;

    size_t kv_head_u16 = (s->kv_mode == 1) ? (((size_t)(hp->key_length + 31) / 32ULL) * 17ULL)
                       : ((s->kv_mode == 2) ? (((size_t)(hp->key_length + 31) / 32ULL) * 9ULL)
                                            : (size_t)hp->key_length);

    /* Compute KV, recurrent, ring, and scratchpad VRAM bytes (elastic `s->kv_cap` pages!) */
    size_t kv_per_layer = (size_t)(s->kv_cap + Q4_KV_SLACK) * (size_t)hp->n_head_kv * kv_head_u16 * sizeof(uint16_t);
    size_t idx_raw_per_layer = (size_t)(s->kv_cap + Q4_KV_SLACK) * (size_t)hp->indexer_key_length * 2ULL;
    size_t idx_pool_per_layer = (size_t)((s->kv_cap + Q4_KV_SLACK) / 4 + 4) * (size_t)hp->indexer_key_length * 2ULL;
    size_t total_kv_qsa_bytes = (size_t)s->n_attn_all * (2ULL * kv_per_layer + idx_raw_per_layer + idx_pool_per_layer) +
                                2ULL * (size_t)(s->kv_cap + Q4_KV_SLACK) * 3ULL * sizeof(int32_t);

    const char *gdn_f32_env = getenv("QWEN4_GDN_F32");
    s->gdn_use_bf16 = (hp->ssm_state_size == 128 && !(gdn_f32_env && atoi(gdn_f32_env) != 0)) ? 1 : 0;
    size_t gdn_elem_bytes = s->gdn_use_bf16 ? sizeof(uint16_t) : sizeof(float);
    size_t gdn_state_bytes = (size_t)s->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                             (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size * gdn_elem_bytes;
    size_t gdn_conv_bytes  = (size_t)s->n_recr_trunk * 8192ULL * 3ULL * sizeof(float);
    size_t ple_conv_bytes  = (size_t)hp->hc_dim * 9ULL * sizeof(float);
    size_t rank1_log_bytes = (spec_ready && s->n_recr_trunk > 0)
                           ? ((size_t)s->n_recr_trunk * (size_t)Q4_RING_SLOTS * (size_t)Q4_GDN_RANK1_STRIDE * sizeof(float))
                           : 0;
    size_t ring_bytes = 0;
    if (spec_ready) {
        ring_bytes = rank1_log_bytes + (size_t)Q4_RING_SLOTS * (gdn_conv_bytes + ple_conv_bytes) +
                     (size_t)Q4_VERIFY_SLOTS * (size_t)hp->hc_dim * sizeof(float);
    }
    size_t total_recr_bytes = gdn_state_bytes + gdn_conv_bytes + ple_conv_bytes + (size_t)hp->hc_dim * sizeof(float) + ring_bytes;
    size_t est_scratch_bytes = 240ULL * 1024ULL * 1024ULL;
    size_t safety_margin = 384ULL * 1024ULL * 1024ULL;

    /* Determine non-expert vs MoE expert weight bytes across layers for automatic hybrid VRAM offload */
    uint64_t fixed_gpu_weights = s->gguf.tok_embd.nbytes +
                                 (s->gguf.output_tied ? 0ULL : s->gguf.output.nbytes) +
                                 s->gguf.output_hc_down.nbytes + s->gguf.output_hc_up.nbytes;
    uint64_t layer_moe_bytes[QWEN4_MAX_LAYERS];
    memset(layer_moe_bytes, 0, sizeof layer_moe_bytes);
    size_t max_single_moe_mat = 0;

    for (int il = 0; il < n_layers_load; il++) {
        const Qwen4LayerTensors *lt = &s->gguf.layers[il];
        uint64_t moe_b = lt->ffn_gate_exps.nbytes + lt->ffn_up_exps.nbytes +
                         lt->ffn_gate_up_exps.nbytes + lt->ffn_down_exps.nbytes;
        layer_moe_bytes[il] = moe_b;
        if (lt->ffn_gate_exps.nbytes > max_single_moe_mat)    max_single_moe_mat = (size_t)lt->ffn_gate_exps.nbytes;
        if (lt->ffn_up_exps.nbytes > max_single_moe_mat)      max_single_moe_mat = (size_t)lt->ffn_up_exps.nbytes;
        if (lt->ffn_gate_up_exps.nbytes > max_single_moe_mat) max_single_moe_mat = (size_t)lt->ffn_gate_up_exps.nbytes;
        if (lt->ffn_down_exps.nbytes > max_single_moe_mat)    max_single_moe_mat = (size_t)lt->ffn_down_exps.nbytes;

        fixed_gpu_weights += lt->hc_attn_up.nbytes + lt->hc_attn_down_inject.nbytes +
                             lt->hc_attn_down.nbytes + lt->hc_attn_inject.nbytes +
                             lt->hc_ffn_up.nbytes + lt->hc_ffn_down_inject.nbytes +
                             lt->hc_ffn_down.nbytes + lt->hc_ffn_inject.nbytes +
                             lt->attn_qkv_gate.nbytes + lt->attn_qkv.nbytes + lt->attn_gate.nbytes +
                             lt->ssm_beta_alpha.nbytes + lt->ssm_beta.nbytes + lt->ssm_alpha.nbytes + lt->ssm_out.nbytes +
                             lt->attn_q.nbytes + lt->attn_k.nbytes + lt->attn_v.nbytes + lt->attn_output.nbytes +
                             lt->indexer_q_proj.nbytes + lt->indexer_k_proj.nbytes +
                             lt->ple_key.nbytes + lt->ple_value.nbytes +
                             lt->ffn_gate_inp.nbytes + lt->ffn_gate_inp_shexp.nbytes +
                             lt->ffn_gate_shexp.nbytes + lt->ffn_up_shexp.nbytes + lt->ffn_down_shexp.nbytes +
                             lt->ffn_gate.nbytes + lt->ffn_up.nbytes + lt->ffn_down.nbytes +
                             lt->nextn.eh_proj.nbytes + lt->nextn.hc_head_down.nbytes + lt->nextn.hc_head_up.nbytes;
    }

    size_t dflash_vram_est = s->dflash_ready ? (580ULL * 1024ULL * 1024ULL) : 0ULL;
    size_t turbo_reserve = (spec_ready ? 96ULL : 8ULL) * 1024ULL * 1024ULL + dflash_vram_est;
    size_t non_moe_need = (size_t)fixed_gpu_weights + turbo_reserve + total_kv_qsa_bytes + total_recr_bytes + est_scratch_bytes + safety_margin;
    uint8_t offload_layer[QWEN4_MAX_LAYERS];
    memset(offload_layer, 0, sizeof offload_layer);
    uint64_t total_moe_all = 0;
    for (int il = 0; il < n_layers_load; il++) total_moe_all += layer_moe_bytes[il];

    uint64_t resident_moe_bytes = 0;
    int64_t turbo_net_delta = 0;
    const char *mtp_key = (opts->mtp_path && opts->mtp_path[0]) ? opts->mtp_path : "";

    Q4SharedGpuWeights *found_sw = NULL;
    q4_sw_lock();
    for (int i = 0; i < Q4_MAX_SHARED_WEIGHTS; i++) {
        Q4SharedGpuWeights *cand = g_shared_weights[i];
        if (cand && cand->refcount > 0 &&
            cand->mtp_loaded == s->mtp_loaded &&
            cand->spec_ready == spec_ready &&
            cand->n_layers_load == n_layers_load &&
            strcmp(cand->gguf_path, primary_model_path) == 0 &&
            strcmp(cand->mtp_path, mtp_key) == 0) {
            cand->refcount++;
            found_sw = cand;
            break;
        }
    }
    q4_sw_unlock();

    s->max_batch = 256;
    size_t bundle_est_w = 0ULL;
    if (s->is_safetensors_bundle && rc06_idx) {
        bundle_est_w = rc06_idx->is_blackwell_nvfp4 ? (21ULL << 30) : (38ULL << 30);
    }
    if (s->max_ctx <= 65536 || free_vram >= 40ULL * 1024ULL * 1024ULL * 1024ULL) {
        static const int cand_batches[5] = { 8192, 4096, 2048, 1024, 512 };
        static const size_t cand_scr_mb[5] = { 6200ULL, 3400ULL, 1680ULL, 860ULL, 440ULL };
        size_t weight_need = (s->is_safetensors_bundle && rc06_idx)
            ? (bundle_est_w + dflash_vram_est)
            : (bundle_est_w + (size_t)fixed_gpu_weights + (size_t)total_moe_all + turbo_reserve);
        size_t base_need = found_sw
            ? (total_kv_qsa_bytes + total_recr_bytes + dflash_vram_est + (128ULL << 20))
            : (weight_need + total_kv_qsa_bytes + total_recr_bytes + safety_margin);
        int start_ci = (found_sw && free_vram < (28ULL << 30)) ? 2 : 0;
        for (int ci = start_ci; ci < 5; ci++) {
            size_t qsa_extra = (s->max_ctx > 65536)
                ? ((size_t)Q4_QSA_SCR_BATCH * (size_t)(((s->max_ctx + Q4_MAX_BATCH) / 4) + 16) * 4ULL)
                : 0ULL;
            size_t scr_b = (cand_scr_mb[ci] << 20) + qsa_extra;
            if (base_need + scr_b <= free_vram) {
                s->max_batch      = cand_batches[ci];
                est_scratch_bytes = scr_b;
                break;
            }
        }
        non_moe_need = (size_t)fixed_gpu_weights + turbo_reserve + total_kv_qsa_bytes +
                       total_recr_bytes + est_scratch_bytes + safety_margin;
    }

    if (found_sw) {
        s->shared_weights       = found_sw;
        s->offloaded_moe_layers = found_sw->offloaded_moe_layers;
        resident_moe_bytes      = found_sw->resident_moe_bytes;
        turbo_net_delta         = found_sw->turbo_net_delta;
        size_t stage_extra = (s->offloaded_moe_layers > 0) ? (max_single_moe_mat + 32ULL * 1024ULL * 1024ULL) : 0;
        size_t sess_only_need = total_kv_qsa_bytes + total_recr_bytes + est_scratch_bytes + stage_extra + (64ULL * 1024ULL * 1024ULL);
        if (sess_only_need > free_vram) {
            q4_set_err(err, err_bytes, "insufficient GPU VRAM for shared-weight session KV + scratch: need >= %llu MB, free %llu MB",
                       (unsigned long long)(sess_only_need >> 20), (unsigned long long)(free_vram >> 20));
            qwen4_session_close(s);
            return 1;
        }
        s->d_grids          = found_sw->d_grids;
        s->d_f32_arena      = found_sw->d_f32_arena;
        s->f32_arena_bytes  = found_sw->f32_arena_bytes;
        s->output_hc_norm   = found_sw->output_hc_norm;
        s->tok_embd         = found_sw->tok_embd;
        s->output           = found_sw->output;
        s->output_hc_down   = found_sw->output_hc_down;
        s->output_hc_up     = found_sw->output_hc_up;
        memcpy(s->layers, found_sw->layers, sizeof s->layers);
        if (!found_sw->is_safetensors_bundle) q4_rebind_host_ptrs(s, n_layers_load);
        s->d_router_bf16    = found_sw->d_router_bf16;
        s->router_u32_count = found_sw->router_u32_count;
        s->d_hc_q8s_qs      = found_sw->d_hc_q8s_qs;
        s->d_hc_q8s_ds      = found_sw->d_hc_q8s_ds;
        s->hc_q8s_blocks    = found_sw->hc_q8s_blocks;
        s->mtp_dvocab_ready = found_sw->mtp_dvocab_ready;
        s->d_mtp_dvocab_qs  = found_sw->d_mtp_dvocab_qs;
        s->d_mtp_dvocab_ds  = found_sw->d_mtp_dvocab_ds;
        s->d_dvocab_ids     = found_sw->d_dvocab_ids;
        s->ple_table_gpu    = found_sw->ple_table_gpu;
        if (s->ple_table_gpu.present) {
            s->ple_table_gpu.host_ptr = s->gguf.per_layer_tok_embd.data;
        }
        if (found_sw->mtp_dvocab_ready && found_sw->h_dvocab_ids && found_sw->dvocab_rev) {
            size_t ids_b = (size_t)Q4_DVOCAB_SIZE * sizeof(uint32_t);
            size_t rev_b = (size_t)hp->n_vocab * sizeof(int32_t);
            s->h_dvocab_ids = (uint32_t *)malloc(ids_b);
            s->dvocab_rev   = (int32_t *)malloc(rev_b);
            if (!s->h_dvocab_ids || !s->dvocab_rev) {
                q4_set_err(err, err_bytes, "out of host memory duplicating shared dvocab tables");
                qwen4_session_close(s);
                return 1;
            }
            memcpy(s->h_dvocab_ids, found_sw->h_dvocab_ids, ids_b);
            memcpy(s->dvocab_rev, found_sw->dvocab_rev, rev_b);
        }
        s->is_safetensors_bundle = found_sw->is_safetensors_bundle;
        s->d_bundle_slab        = found_sw->d_bundle_slab;
        s->bundle_slab_bytes    = found_sw->bundle_slab_bytes;
        s->gdn_kv_grouped        = found_sw->gdn_kv_grouped;
        s->use_dvocab_lm_head    = found_sw->use_dvocab_lm_head;
        s->dvocab_head           = found_sw->dvocab_head;
        s->sm90_fp8_moe_ready    = found_sw->sm90_fp8_moe_ready;
        s->sm120_nvfp4_moe_ready = found_sw->sm120_nvfp4_moe_ready;
        if (found_sw->in_dvocab) {
            s->in_dvocab = (uint8_t *)malloc((size_t)hp->n_vocab);
            if (s->in_dvocab) memcpy(s->in_dvocab, found_sw->in_dvocab, (size_t)hp->n_vocab);
        }
        if (found_sw->is_safetensors_bundle) {
#ifndef _WIN32
            for (int mi = 0; mi < s->n_bundle_mmaps; mi++) {
                if (s->bundle_mmaps[mi] && s->bundle_mmap_sizes[mi] > 0) {
                    munmap(s->bundle_mmaps[mi], s->bundle_mmap_sizes[mi]);
                }
            }
#endif
            memset(s->bundle_mmaps, 0, sizeof s->bundle_mmaps);
            s->n_bundle_mmaps = 0;
            s->gguf.tok_embd.data = NULL;
            s->gguf.output        = found_sw->gguf_output;
            memcpy(s->bundle_ple_shards, found_sw->bundle_ple_shards, sizeof s->bundle_ple_shards);
            s->bundle_ple_rows_per_shard = found_sw->bundle_ple_rows_per_shard;
        }
        free(rc06_idx);
        rc06_idx = NULL;
    } else if (s->is_safetensors_bundle && rc06_idx) {
        uint64_t bundle_gpu_b = 0;
        q4_emit_startup_status("Streaming pre-swizzled Safetensors bundle…",
                               "%s · direct DMA (0 repack kernels) · %llu MB host PLE mmap",
                               rc06_idx->is_blackwell_nvfp4 ? "Blackwell-NVFP4" : "Hopper-FP8",
                               (unsigned long long)(s->gguf.ple_mmap_bytes >> 20));
        if (q4_rc06_upload_bundle_weights(s, rc06_idx, n_layers_load, &bundle_gpu_b, err, err_bytes) != 0) {
            free(rc06_idx);
            qwen4_session_close(s);
            return 1;
        }
        free(rc06_idx);
        rc06_idx = NULL;
        fixed_gpu_weights  = bundle_gpu_b;
        resident_moe_bytes = 0;
        turbo_net_delta    = 0;
        Q4SharedGpuWeights *new_sw = (Q4SharedGpuWeights *)calloc(1, sizeof(Q4SharedGpuWeights));
        if (new_sw) {
            new_sw->refcount = 1;
            snprintf(new_sw->gguf_path, sizeof new_sw->gguf_path, "%s", primary_model_path);
            snprintf(new_sw->mtp_path, sizeof new_sw->mtp_path, "%s", mtp_key);
            new_sw->mtp_loaded            = s->mtp_loaded;
            new_sw->spec_ready            = spec_ready;
            new_sw->n_layers_load         = n_layers_load;
            new_sw->offloaded_moe_layers  = 0;
            new_sw->resident_moe_bytes    = 0;
            new_sw->turbo_net_delta       = 0;
            new_sw->d_grids               = s->d_grids;
            new_sw->d_f32_arena           = s->d_f32_arena;
            new_sw->f32_arena_bytes       = s->f32_arena_bytes;
            new_sw->output_hc_norm        = s->output_hc_norm;
            new_sw->tok_embd              = s->tok_embd;
            new_sw->output                = s->output;
            new_sw->output_hc_down        = s->output_hc_down;
            new_sw->output_hc_up          = s->output_hc_up;
            memcpy(new_sw->layers, s->layers, sizeof new_sw->layers);
            new_sw->d_router_bf16         = s->d_router_bf16;
            new_sw->router_u32_count      = s->router_u32_count;
            new_sw->d_hc_q8s_qs           = s->d_hc_q8s_qs;
            new_sw->d_hc_q8s_ds           = s->d_hc_q8s_ds;
            new_sw->hc_q8s_blocks         = s->hc_q8s_blocks;
            new_sw->mtp_dvocab_ready      = s->mtp_dvocab_ready;
            new_sw->d_dvocab_ids          = s->d_dvocab_ids;
            new_sw->is_safetensors_bundle = 1;
            new_sw->d_bundle_slab         = s->d_bundle_slab;
            new_sw->bundle_slab_bytes     = s->bundle_slab_bytes;
            new_sw->gdn_kv_grouped        = s->gdn_kv_grouped;
            new_sw->use_dvocab_lm_head    = s->use_dvocab_lm_head;
            new_sw->dvocab_head           = s->dvocab_head;
            new_sw->sm90_fp8_moe_ready    = s->sm90_fp8_moe_ready;
            new_sw->sm120_nvfp4_moe_ready = s->sm120_nvfp4_moe_ready;
            new_sw->gguf_output           = s->gguf.output;
            memcpy(new_sw->bundle_mmaps, s->bundle_mmaps, sizeof new_sw->bundle_mmaps);
            memcpy(new_sw->bundle_mmap_sizes, s->bundle_mmap_sizes, sizeof new_sw->bundle_mmap_sizes);
            new_sw->n_bundle_mmaps        = s->n_bundle_mmaps;
            memcpy(new_sw->bundle_ple_shards, s->bundle_ple_shards, sizeof new_sw->bundle_ple_shards);
            new_sw->bundle_ple_rows_per_shard = s->bundle_ple_rows_per_shard;
            if (s->h_dvocab_ids && s->dvocab_rev) {
                size_t ids_b = (size_t)Q4_DVOCAB_SIZE * sizeof(uint32_t);
                size_t rev_b = (size_t)hp->n_vocab * sizeof(int32_t);
                new_sw->h_dvocab_ids = (uint32_t *)malloc(ids_b);
                new_sw->dvocab_rev   = (int32_t *)malloc(rev_b);
                if (new_sw->h_dvocab_ids && new_sw->dvocab_rev) {
                    memcpy(new_sw->h_dvocab_ids, s->h_dvocab_ids, ids_b);
                    memcpy(new_sw->dvocab_rev, s->dvocab_rev, rev_b);
                }
            }
            if (s->in_dvocab) {
                new_sw->in_dvocab = (uint8_t *)malloc((size_t)hp->n_vocab);
                if (new_sw->in_dvocab) memcpy(new_sw->in_dvocab, s->in_dvocab, (size_t)hp->n_vocab);
            }
            q4_sw_lock();
            int placed = 0;
            for (int i = 0; i < Q4_MAX_SHARED_WEIGHTS; i++) {
                if (!g_shared_weights[i]) {
                    g_shared_weights[i] = new_sw;
                    s->shared_weights   = new_sw;
                    placed = 1;
                    break;
                }
            }
            q4_sw_unlock();
            if (!placed) {
                free(new_sw->h_dvocab_ids);
                free(new_sw->dvocab_rev);
                free(new_sw->in_dvocab);
                free(new_sw);
            }
        }
    } else {
    if (non_moe_need + (size_t)total_moe_all <= free_vram) {
        resident_moe_bytes = total_moe_all;
    } else {
        /* Reserve staging overhead (~200 MB) and pack as many layers' MoE experts into VRAM as fit! */
        size_t stage_reserve = max_single_moe_mat + 32ULL * 1024ULL * 1024ULL;
        if (non_moe_need + stage_reserve > free_vram) {
            q4_set_err(err, err_bytes, "insufficient GPU VRAM: need >= %llu MB for non-expert trunk + KV, free %llu MB",
                       (unsigned long long)((non_moe_need + stage_reserve) >> 20),
                       (unsigned long long)(free_vram >> 20));
            qwen4_session_close(s);
            return 1;
        }
        size_t moe_budget = free_vram - non_moe_need - stage_reserve;
        for (int il = 0; il < n_layers_load; il++) {
            if (resident_moe_bytes + layer_moe_bytes[il] <= (uint64_t)moe_budget) {
                resident_moe_bytes += layer_moe_bytes[il];
            } else {
                offload_layer[il] = 1;
                s->offloaded_moe_layers++;
            }
        }
    }

    q4_emit_startup_status("Uploading GPU weights…", "%llu MB VRAM trunk · %llu MB host PLE mmap%s",
                           (unsigned long long)((fixed_gpu_weights + resident_moe_bytes) >> 20),
                           (unsigned long long)(s->gguf.ple_mmap_bytes >> 20),
                           s->offloaded_moe_layers > 0 ? " (hybrid MoE)" : "");

    /* Upload IQ grid table */
    size_t grid_u32 = 0;
    const uint32_t *grids = qwen4_type_grid_table(&grid_u32);
    if (pc_alloc(grid_u32 * sizeof(uint32_t), &s->d_grids) != PC_OK ||
        pc_upload(s->d_grids, grids, grid_u32 * sizeof(uint32_t), s->stream) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to upload IQ grids: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }

    /* Dequantize all 1D norm / conv1d / SSM vectors to FP32 arena */
    size_t f32_elems = q4_count_1d_elems(&s->gguf.output_hc_norm);
    for (int il = 0; il < n_layers_load; il++) {
        const Qwen4LayerTensors *lt = &s->gguf.layers[il];
        f32_elems += q4_count_1d_elems(&lt->hc_attn_norm) + q4_count_1d_elems(&lt->hc_ffn_norm) +
                     q4_count_1d_elems(&lt->attn_q_norm) + q4_count_1d_elems(&lt->attn_k_norm) +
                     q4_count_1d_elems(&lt->indexer_q_norm) + q4_count_1d_elems(&lt->indexer_k_norm) +
                     q4_count_1d_elems(&lt->ssm_conv1d) + q4_count_1d_elems(&lt->ssm_a) +
                     q4_count_1d_elems(&lt->ssm_dt_bias) + q4_count_1d_elems(&lt->ssm_norm) +
                     q4_count_1d_elems(&lt->ple_norm_key) + q4_count_1d_elems(&lt->ple_norm_query) +
                     q4_count_1d_elems(&lt->ple_norm_conv) + q4_count_1d_elems(&lt->ple_conv1d) +
                     q4_count_1d_elems(&lt->nextn.enorm) + q4_count_1d_elems(&lt->nextn.hnorm) +
                     q4_count_1d_elems(&lt->nextn.hc_head_norm);
    }
    s->f32_arena_bytes = (f32_elems ? f32_elems : 4) * sizeof(float);
    float *h_arena = (float *)calloc(f32_elems ? f32_elems : 4, sizeof(float));
    if (!h_arena || pc_alloc(s->f32_arena_bytes, &s->d_f32_arena) != PC_OK) {
        free(h_arena);
        q4_set_err(err, err_bytes, "failed to allocate F32 norm arena");
        qwen4_session_close(s);
        return 1;
    }
    size_t cur_f32 = 0;
    int stage_err = q4_stage_1d_f32(&s->gguf.output_hc_norm, h_arena, &cur_f32, s->d_f32_arena, &s->output_hc_norm);
    for (int il = 0; il < n_layers_load && !stage_err; il++) {
        const Qwen4LayerTensors *lt = &s->gguf.layers[il];
        Q4CudaLayer *L = &s->layers[il];
        stage_err |= q4_stage_1d_f32(&lt->hc_attn_norm,       h_arena, &cur_f32, s->d_f32_arena, &L->hc_attn_norm);
        stage_err |= q4_stage_1d_f32(&lt->hc_ffn_norm,        h_arena, &cur_f32, s->d_f32_arena, &L->hc_ffn_norm);
        stage_err |= q4_stage_1d_f32(&lt->attn_q_norm,        h_arena, &cur_f32, s->d_f32_arena, &L->attn_q_norm);
        stage_err |= q4_stage_1d_f32(&lt->attn_k_norm,        h_arena, &cur_f32, s->d_f32_arena, &L->attn_k_norm);
        stage_err |= q4_stage_1d_f32(&lt->indexer_q_norm,     h_arena, &cur_f32, s->d_f32_arena, &L->indexer_q_norm);
        stage_err |= q4_stage_1d_f32(&lt->indexer_k_norm,     h_arena, &cur_f32, s->d_f32_arena, &L->indexer_k_norm);
        stage_err |= q4_stage_1d_f32(&lt->ssm_conv1d,         h_arena, &cur_f32, s->d_f32_arena, &L->ssm_conv1d);
        stage_err |= q4_stage_1d_f32(&lt->ssm_a,              h_arena, &cur_f32, s->d_f32_arena, &L->ssm_a);
        stage_err |= q4_stage_1d_f32(&lt->ssm_dt_bias,        h_arena, &cur_f32, s->d_f32_arena, &L->ssm_dt_bias);
        stage_err |= q4_stage_1d_f32(&lt->ssm_norm,           h_arena, &cur_f32, s->d_f32_arena, &L->ssm_norm);
        stage_err |= q4_stage_1d_f32(&lt->ple_norm_key,       h_arena, &cur_f32, s->d_f32_arena, &L->ple_norm_key);
        stage_err |= q4_stage_1d_f32(&lt->ple_norm_query,     h_arena, &cur_f32, s->d_f32_arena, &L->ple_norm_query);
        stage_err |= q4_stage_1d_f32(&lt->ple_norm_conv,      h_arena, &cur_f32, s->d_f32_arena, &L->ple_norm_conv);
        stage_err |= q4_stage_1d_f32(&lt->ple_conv1d,         h_arena, &cur_f32, s->d_f32_arena, &L->ple_conv1d);
        stage_err |= q4_stage_1d_f32(&lt->nextn.enorm,        h_arena, &cur_f32, s->d_f32_arena, &L->nextn_enorm);
        stage_err |= q4_stage_1d_f32(&lt->nextn.hnorm,        h_arena, &cur_f32, s->d_f32_arena, &L->nextn_hnorm);
        stage_err |= q4_stage_1d_f32(&lt->nextn.hc_head_norm, h_arena, &cur_f32, s->d_f32_arena, &L->nextn_hc_head_norm);
    }
    if (stage_err || pc_upload(s->d_f32_arena, h_arena, s->f32_arena_bytes, s->stream) != PC_OK) {
        free(h_arena);
        q4_set_err(err, err_bytes, "failed to stage/upload F32 1D weights");
        qwen4_session_close(s);
        return 1;
    }
    free(h_arena);

    /* Upload root & layer matrices (`per_layer_tok_embd` is NEVER uploaded: 0 MB PLE VRAM!) */
    if (q4_prep_gpu_tensor(s, &s->gguf.tok_embd, 0, &s->tok_embd) ||
        q4_prep_gpu_tensor(s, &s->gguf.output_hc_down, 0, &s->output_hc_down) ||
        q4_prep_gpu_tensor(s, &s->gguf.output_hc_up, 0, &s->output_hc_up)) {
        q4_set_err(err, err_bytes, "%s", s->error);
        qwen4_session_close(s);
        return 1;
    }
    if (s->gguf.output_tied) {
        s->output = s->tok_embd;
        s->output.aliased = 1;
    } else if (q4_prep_gpu_tensor(s, &s->gguf.output, 0, &s->output)) {
        q4_set_err(err, err_bytes, "%s", s->error);
        qwen4_session_close(s);
        return 1;
    }

    {
        size_t req_prefix_b = (opts->prefix_vram_mb > 0) ? ((size_t)opts->prefix_vram_mb << 20) : 0ULL;
        const char *ple_gpu_env = getenv("QWEN4_PLE_GPU");
        int want_ple_gpu = (ple_gpu_env && ple_gpu_env[0]) ? ((atoi(ple_gpu_env) != 0) ? 1 : 0)
                                                           : ((total_vram >= (44ULL << 30)) ? 1 : 0);
        uint64_t ple_rb = (hp->n_ple > 0 && s->gguf.per_layer_tok_embd.present)
                        ? qwen4_type_row_bytes(s->gguf.per_layer_tok_embd.type, (uint64_t)hp->ple_head_dim) : 0ULL;
        if (want_ple_gpu && s->offloaded_moe_layers == 0 &&
            hp->n_ple > 0 && s->gguf.per_layer_tok_embd.present && s->gguf.per_layer_tok_embd.data &&
            (hp->ple_head_dim & 7) == 0 && ple_rb > 0 && (ple_rb & 1ULL) == 0 &&
            non_moe_need + (size_t)total_moe_all + (size_t)s->gguf.per_layer_tok_embd.nbytes + req_prefix_b <= free_vram) {
            if (q4_prep_gpu_tensor(s, &s->gguf.per_layer_tok_embd, 0, &s->ple_table_gpu)) {
                q4_set_err(err, err_bytes, "%s", s->error);
                qwen4_session_close(s);
                return 1;
            }
        }
    }

    for (int il = 0; il < n_layers_load; il++) {
        const Qwen4LayerTensors *lt = &s->gguf.layers[il];
        Q4CudaLayer *L = &s->layers[il];
        int off = offload_layer[il];
        if (q4_prep_gpu_tensor(s, &lt->hc_attn_up,          0,   &L->hc_attn_up) ||
            q4_prep_gpu_tensor(s, &lt->hc_attn_down_inject, 0,   &L->hc_attn_down_inject) ||
            q4_prep_gpu_tensor(s, &lt->hc_attn_down,        0,   &L->hc_attn_down) ||
            q4_prep_gpu_tensor(s, &lt->hc_attn_inject,      0,   &L->hc_attn_inject) ||
            q4_prep_gpu_tensor(s, &lt->hc_ffn_up,           0,   &L->hc_ffn_up) ||
            q4_prep_gpu_tensor(s, &lt->hc_ffn_down_inject,  0,   &L->hc_ffn_down_inject) ||
            q4_prep_gpu_tensor(s, &lt->hc_ffn_down,         0,   &L->hc_ffn_down) ||
            q4_prep_gpu_tensor(s, &lt->hc_ffn_inject,       0,   &L->hc_ffn_inject) ||
            q4_prep_gpu_tensor(s, &lt->attn_qkv_gate,       0,   &L->attn_qkv_gate) ||
            q4_prep_gpu_tensor(s, &lt->attn_qkv,            0,   &L->attn_qkv) ||
            q4_prep_gpu_tensor(s, &lt->attn_gate,           0,   &L->attn_gate) ||
            q4_prep_gpu_tensor(s, &lt->ssm_beta_alpha,      0,   &L->ssm_beta_alpha) ||
            q4_prep_gpu_tensor(s, &lt->ssm_beta,            0,   &L->ssm_beta) ||
            q4_prep_gpu_tensor(s, &lt->ssm_alpha,           0,   &L->ssm_alpha) ||
            q4_prep_gpu_tensor(s, &lt->ssm_out,             0,   &L->ssm_out) ||
            q4_prep_gpu_tensor(s, &lt->attn_q,              0,   &L->attn_q) ||
            q4_prep_gpu_tensor(s, &lt->attn_k,              0,   &L->attn_k) ||
            q4_prep_gpu_tensor(s, &lt->attn_v,              0,   &L->attn_v) ||
            q4_prep_gpu_tensor(s, &lt->attn_output,         0,   &L->attn_output) ||
            q4_prep_gpu_tensor(s, &lt->indexer_q_proj,      0,   &L->indexer_q_proj) ||
            q4_prep_gpu_tensor(s, &lt->indexer_k_proj,      0,   &L->indexer_k_proj) ||
            q4_prep_gpu_tensor(s, &lt->ple_key,             0,   &L->ple_key) ||
            q4_prep_gpu_tensor(s, &lt->ple_value,           0,   &L->ple_value) ||
            q4_prep_gpu_tensor(s, &lt->ffn_gate_inp,        0,   &L->ffn_gate_inp) ||
            q4_prep_gpu_tensor(s, &lt->ffn_gate_exps,       off, &L->ffn_gate_exps) ||
            q4_prep_gpu_tensor(s, &lt->ffn_up_exps,         off, &L->ffn_up_exps) ||
            q4_prep_gpu_tensor(s, &lt->ffn_gate_up_exps,    off, &L->ffn_gate_up_exps) ||
            q4_prep_gpu_tensor(s, &lt->ffn_down_exps,       off, &L->ffn_down_exps) ||
            q4_prep_gpu_tensor(s, &lt->ffn_gate_inp_shexp,  0,   &L->ffn_gate_inp_shexp) ||
            q4_prep_gpu_tensor(s, &lt->ffn_gate_shexp,      0,   &L->ffn_gate_shexp) ||
            q4_prep_gpu_tensor(s, &lt->ffn_up_shexp,        0,   &L->ffn_up_shexp) ||
            q4_prep_gpu_tensor(s, &lt->ffn_down_shexp,      0,   &L->ffn_down_shexp) ||
            q4_prep_gpu_tensor(s, &lt->ffn_gate,            0,   &L->ffn_gate) ||
            q4_prep_gpu_tensor(s, &lt->ffn_up,              0,   &L->ffn_up) ||
            q4_prep_gpu_tensor(s, &lt->ffn_down,            0,   &L->ffn_down) ||
            q4_prep_gpu_tensor(s, &lt->nextn.eh_proj,       0,   &L->nextn_eh_proj) ||
            q4_prep_gpu_tensor(s, &lt->nextn.hc_head_down,  0,   &L->nextn_hc_head_down) ||
            q4_prep_gpu_tensor(s, &lt->nextn.hc_head_up,    0,   &L->nextn_hc_head_up)) {
            q4_set_err(err, err_bytes, "%s", s->error);
            qwen4_session_close(s);
            return 1;
        }
    }

    if (q4_init_turbo_weights(s, n_layers_load, &turbo_net_delta, err, err_bytes) != 0) {
        qwen4_session_close(s);
        return 1;
    }
    if (q4_init_sm90_fp8_weights(s, n_layers_load, &turbo_net_delta, err, err_bytes) != 0) {
        qwen4_session_close(s);
        return 1;
    }
    if (q4_init_sm120_nvfp4_weights(s, n_layers_load, &turbo_net_delta, err, err_bytes) != 0) {
        qwen4_session_close(s);
        return 1;
    }

    Q4SharedGpuWeights *new_sw = (Q4SharedGpuWeights *)calloc(1, sizeof(Q4SharedGpuWeights));
    if (new_sw) {
        new_sw->refcount = 1;
        snprintf(new_sw->gguf_path, sizeof new_sw->gguf_path, "%s", primary_model_path);
        new_sw->sm90_fp8_moe_ready    = s->sm90_fp8_moe_ready;
        new_sw->sm120_nvfp4_moe_ready = s->sm120_nvfp4_moe_ready;
        snprintf(new_sw->mtp_path, sizeof new_sw->mtp_path, "%s", mtp_key);
        new_sw->mtp_loaded           = s->mtp_loaded;
        new_sw->spec_ready           = spec_ready;
        new_sw->n_layers_load        = n_layers_load;
        new_sw->offloaded_moe_layers = s->offloaded_moe_layers;
        new_sw->resident_moe_bytes   = resident_moe_bytes;
        new_sw->turbo_net_delta      = turbo_net_delta;
        new_sw->d_grids              = s->d_grids;
        new_sw->d_f32_arena          = s->d_f32_arena;
        new_sw->f32_arena_bytes      = s->f32_arena_bytes;
        new_sw->output_hc_norm       = s->output_hc_norm;
        new_sw->tok_embd             = s->tok_embd;
        new_sw->output               = s->output;
        new_sw->output_hc_down       = s->output_hc_down;
        new_sw->output_hc_up         = s->output_hc_up;
        memcpy(new_sw->layers, s->layers, sizeof new_sw->layers);
        new_sw->d_router_bf16        = s->d_router_bf16;
        new_sw->router_u32_count     = s->router_u32_count;
        new_sw->d_hc_q8s_qs          = s->d_hc_q8s_qs;
        new_sw->d_hc_q8s_ds          = s->d_hc_q8s_ds;
        new_sw->hc_q8s_blocks        = s->hc_q8s_blocks;
        new_sw->mtp_dvocab_ready     = s->mtp_dvocab_ready;
        new_sw->d_mtp_dvocab_qs      = s->d_mtp_dvocab_qs;
        new_sw->d_mtp_dvocab_ds      = s->d_mtp_dvocab_ds;
        new_sw->d_dvocab_ids         = s->d_dvocab_ids;
        new_sw->ple_table_gpu        = s->ple_table_gpu;
        if (s->mtp_dvocab_ready && s->h_dvocab_ids && s->dvocab_rev) {
            size_t ids_b = (size_t)Q4_DVOCAB_SIZE * sizeof(uint32_t);
            size_t rev_b = (size_t)hp->n_vocab * sizeof(int32_t);
            new_sw->h_dvocab_ids = (uint32_t *)malloc(ids_b);
            new_sw->dvocab_rev   = (int32_t *)malloc(rev_b);
            if (new_sw->h_dvocab_ids && new_sw->dvocab_rev) {
                memcpy(new_sw->h_dvocab_ids, s->h_dvocab_ids, ids_b);
                memcpy(new_sw->dvocab_rev, s->dvocab_rev, rev_b);
            }
        }
        q4_sw_lock();
        int placed = 0;
        for (int i = 0; i < Q4_MAX_SHARED_WEIGHTS; i++) {
            if (!g_shared_weights[i]) {
                g_shared_weights[i] = new_sw;
                s->shared_weights   = new_sw;
                placed = 1;
                break;
            }
        }
        q4_sw_unlock();
        if (!placed) {
            free(new_sw->h_dvocab_ids);
            free(new_sw->dvocab_rev);
            free(new_sw);
        }
    }
    }

    /* Allocate hybrid MoE staging buffers when any layer is host-offloaded */
    if (s->offloaded_moe_layers > 0) {
        int max_slots = 4 * (int)hp->n_expert_used; /* up to T=4 active-expert gather (32 experts max) */
        size_t single_exp_max = (max_single_moe_mat / (size_t)hp->n_expert) + 64ULL;
        s->exp_stage_cap_bytes = (size_t)max_slots * single_exp_max;
        s->moe_full_stage_bytes = max_single_moe_mat + 64ULL;
        int32_t remap_init[128];
        for (int i = 0; i < 128; i++) remap_init[i] = i;

        if (pc_alloc(s->exp_stage_cap_bytes, &s->d_exp_stage_gu) != PC_OK ||
            pc_alloc(s->exp_stage_cap_bytes, &s->d_exp_stage_up) != PC_OK ||
            pc_alloc(s->exp_stage_cap_bytes, &s->d_exp_stage_down) != PC_OK ||
            pc_alloc(128 * sizeof(int32_t), &s->d_exp_remap_ids) != PC_OK ||
            pc_upload(s->d_exp_remap_ids, remap_init, sizeof remap_init, s->stream) != PC_OK ||
            pc_alloc(s->moe_full_stage_bytes, &s->d_moe_full_stage) != PC_OK ||
            pc_host_alloc(3ULL * s->exp_stage_cap_bytes, (void **)&s->h_exp_stage_pinned) != PC_OK ||
            pc_host_alloc((size_t)s->max_batch * 32 * sizeof(int32_t), (void **)&s->h_exp_ids_pinned) != PC_OK) {
            q4_set_err(err, err_bytes, "failed to allocate hybrid MoE staging buffers: %s", pc_log());
            qwen4_session_close(s);
            return 1;
        }
    }

    /* Allocate PLE pinned host gather buffer + GPU receive slice + GPU PLE row-index slice */
    size_t ple_emb_dim = (size_t)((hp->ple_n_heads * hp->ple_head_dim > hp->n_embd)
                                  ? (hp->ple_n_heads * hp->ple_head_dim) : hp->n_embd);
    size_t ple_batch_bytes = (size_t)s->max_batch * ple_emb_dim * sizeof(float);
    size_t ple_ids_bytes   = (size_t)s->max_batch * (size_t)(hp->ple_n_heads > 0 ? hp->ple_n_heads : 16) * sizeof(int32_t);
    if (pc_host_alloc(ple_batch_bytes, (void **)&s->ple_host_pinned) != PC_OK ||
        pc_alloc(ple_batch_bytes, &s->d_ple_emb) != PC_OK ||
        pc_alloc(ple_ids_bytes, &s->d_ple_row_ids) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to allocate PLE gather buffers: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }

    q4_emit_startup_status("Allocating KV & DeltaNet cache…", "%d ctx · QSA sparse KV + %d GDN layers",
                           s->max_ctx, s->n_recr_trunk);

    /* Allocate KV + QSA indexer + GDN recurrent + conv + MTP caches */
    for (int a = 0; a < s->n_attn_all; a++) {
        if (pc_alloc(kv_per_layer, &s->d_kv_k[a]) != PC_OK ||
            pc_alloc(kv_per_layer, &s->d_kv_v[a]) != PC_OK ||
            pc_alloc(idx_raw_per_layer, &s->d_idx_k_raw[a]) != PC_OK ||
            pc_alloc(idx_pool_per_layer, &s->d_idx_k_pool[a]) != PC_OK) {
            q4_set_err(err, err_bytes, "failed to allocate QSA KV cache (slot %d, ctx=%d): %s", a, s->max_ctx, pc_log());
            qwen4_session_close(s);
            return 1;
        }
    }
    if (pc_alloc((size_t)(s->kv_cap + Q4_KV_SLACK) * 3ULL * sizeof(int32_t), &s->d_cell_pos3d) != PC_OK ||
        pc_alloc((size_t)(s->kv_cap + Q4_KV_SLACK) * 3ULL * sizeof(int32_t), &s->d_mtp_cell_pos3d) != PC_OK ||
        (gdn_state_bytes && pc_alloc(gdn_state_bytes, &s->d_gdn_state) != PC_OK) ||
        (gdn_conv_bytes && pc_alloc(gdn_conv_bytes, &s->d_gdn_conv_hist) != PC_OK) ||
        (ple_conv_bytes && pc_alloc(ple_conv_bytes, &s->d_ple_conv_hist) != PC_OK) ||
        pc_alloc((size_t)hp->hc_dim * sizeof(float), &s->d_mtp_h_nextn) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to allocate recurrent/PLE state buffers: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }
    if (spec_ready) {
        if ((rank1_log_bytes && pc_alloc(rank1_log_bytes, &s->d_gdn_rank1_log) != PC_OK) ||
            (gdn_conv_bytes && pc_alloc((size_t)Q4_RING_SLOTS * gdn_conv_bytes, &s->d_ring_gdn_conv_hist) != PC_OK) ||
            (ple_conv_bytes && pc_alloc((size_t)Q4_RING_SLOTS * ple_conv_bytes, &s->d_ring_ple_conv_hist) != PC_OK) ||
            pc_alloc((size_t)Q4_VERIFY_SLOTS * (size_t)hp->hc_dim * sizeof(float), &s->d_ring_trunk_hc) != PC_OK) {
            q4_set_err(err, err_bytes, "failed to allocate speculative verify ring: %s", pc_log());
            qwen4_session_close(s);
            return 1;
        }
    }

    /* Allocate scratchpad buffers (`s->max_batch` = 256..2048) */
    size_t B = (size_t)(s->max_batch > 0 ? s->max_batch : 256);
    size_t n_embd = (size_t)hp->n_embd;
    size_t hc = (size_t)hp->hc_count;
    size_t hc_dim = (size_t)hp->hc_dim;
    size_t hc_lr = (size_t)hp->hc_lowrank;
    size_t n_ff_exp = (size_t)(hp->n_ff_exp > 0 ? hp->n_ff_exp : 512);
    size_t n_ff_sh  = (hp->n_ff_shexp > 0) ? (size_t)hp->n_ff_shexp : n_ff_exp;
    s->score_stride = ((s->max_ctx + Q4_MAX_BATCH) / 4) + 16;
    s->sel_stride   = (int)hp->indexer_top_k + 16;
    if (s->sel_stride < 2064) s->sel_stride = 2064;

    size_t scratch_actual = 0;
#define Q4_ALLOC_SCR(field, nbytes) do { \
    size_t _nb = (nbytes); if (_nb < 16) _nb = 16; \
    if (pc_alloc(_nb, &s->field) != PC_OK) { \
        q4_set_err(err, err_bytes, "scratch alloc failed (" #field ", %zu B): %s", _nb, pc_log()); \
        qwen4_session_close(s); return 1; \
    } \
    scratch_actual += _nb; \
} while (0)

    Q4_ALLOC_SCR(d_tok_ids,       B * sizeof(int32_t));
    Q4_ALLOC_SCR(d_pos3d,         (B * 3 + 8) * sizeof(int32_t));
    Q4_ALLOC_SCR(d_has_mask,      B * sizeof(uint8_t));
    Q4_ALLOC_SCR(d_overrides,     B * n_embd * sizeof(float));
    Q4_ALLOC_SCR(d_inp_embd,      B * n_embd * sizeof(float));
    Q4_ALLOC_SCR(d_res_a,         B * hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_res_b,         B * hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_hc_xn,         B * hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_hc_down_buf,   B * (hc_lr + hc) * sizeof(float));
    Q4_ALLOC_SCR(d_hc_lo,         B * hc_lr * sizeof(float));
    Q4_ALLOC_SCR(d_hc_inject,     B * hc * sizeof(float));
    Q4_ALLOC_SCR(d_hc_inject_b,   B * hc * sizeof(float));
    Q4_ALLOC_SCR(d_hc_gate,       B * hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_cur,           B * n_embd * sizeof(float));
    Q4_ALLOC_SCR(d_sub_out,       B * n_embd * sizeof(float));

    Q4_ALLOC_SCR(d_ple_key_raw,   B * hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_ple_key_norm,  B * hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_ple_q_norm,    B * hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_ple_val,       B * n_embd * sizeof(float));
    Q4_ALLOC_SCR(d_ple_gated,     B * hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_ple_conv_in,   B * hc_dim * sizeof(float));

    Q4_ALLOC_SCR(d_qkv_buf,       B * 12288ULL * sizeof(float));
    Q4_ALLOC_SCR(d_z_buf,         B * 4096ULL * sizeof(float));
    Q4_ALLOC_SCR(d_conv_out,      B * 8192ULL * sizeof(float));
    Q4_ALLOC_SCR(d_ba_buf,        B * 64ULL * sizeof(float));
    Q4_ALLOC_SCR(d_alpha_buf,     B * 32ULL * sizeof(float));
    Q4_ALLOC_SCR(d_gdn_out,       B * 4096ULL * sizeof(float));
    Q4_ALLOC_SCR(d_gdn_raw_ho,    B * 4096ULL * sizeof(float));

    const char *no_mma_env = getenv("QWEN4_CUDA_NO_MMA");
    s->use_mma_bf16 = (s->dev_info.major >= 8 && !(no_mma_env && atoi(no_mma_env) != 0)) ? 1 : 0;
    const char *sm90_fp8_env = getenv("QWEN4_SM90_FP8");
    s->use_sm90_fp8 = (s->dev_info.major == 9 && s->dev_info.minor == 0 &&
                       !(sm90_fp8_env && atoi(sm90_fp8_env) == 0) &&
                       s->kernels[Q4K_SM90_FP8_GEMM_128] && s->kernels[Q4K_SM90_FP8_GEMM_32] &&
                       s->kernels[Q4K_FP8_QUANT_ACT_128]) ? 1 : 0;
    const char *sm90_fa3_env = getenv("QWEN4_SM90_FA3");
    s->use_sm90_fa3 = (s->dev_info.major == 9 && s->dev_info.minor == 0 &&
                       !(sm90_fa3_env && atoi(sm90_fa3_env) == 0) &&
                       s->kernels[Q4K_SM90_FA3_QSA]) ? 1 : 0;
    const char *sm120_nv_env = getenv("QWEN4_SM120_NVFP4");
    s->use_sm120_nvfp4 = (s->dev_info.major == 12 &&
                          !(sm120_nv_env && atoi(sm120_nv_env) == 0) &&
                          s->kernels[Q4K_SM120_NVFP4_GEMM_64] && s->kernels[Q4K_SM120_NVFP4_GEMM_16] &&
                          s->kernels[Q4K_NVFP4_QUANT_ACT_16]) ? 1 : 0;
    const char *sm120_fa4_env = getenv("QWEN4_SM120_FA4");
    s->use_sm120_fa4 = (s->dev_info.major == 12 &&
                        !(sm120_fa4_env && atoi(sm120_fa4_env) == 0) &&
                        s->kernels[Q4K_SM120_FA4_QSA]) ? 1 : 0;
    const char *sm120_pdl_env = getenv("QWEN4_SM120_PDL");
    s->use_sm120_pdl = (s->dev_info.major >= 12 &&
                        !(sm120_pdl_env && atoi(sm120_pdl_env) == 0) &&
                        ps_cuda_pdl_available()) ? 1 : 0;
    const char *sm90_pdl_env = getenv("QWEN4_SM90_PDL");
    s->use_sm90_pdl = (s->dev_info.major == 9 && s->dev_info.minor == 0 &&
                       !(sm90_pdl_env && atoi(sm90_pdl_env) == 0) &&
                       ps_cuda_pdl_available()) ? 1 : 0;
    /* Keep global cuda-host PDL OFF so only kernels in q4_kid_wants_pdl (which execute griddepcontrol.wait)
       receive CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION via ps_cuda_launch_groups_pdl! */
    pc_set_pdl(0);
    const char *persist_moe_env = getenv("QWEN4_PERSIST_MOE");
    s->use_persist_moe = ((s->use_sm90_fp8 || s->use_sm120_nvfp4) &&
                          persist_moe_env && atoi(persist_moe_env) != 0) ? 1 : 0;

    size_t moe_k_slots = (size_t)((hp->n_expert_used > 0 ? hp->n_expert_used : 8) + 1); /* 9 slots/tok for folded Expert #256 */
    size_t xn_blks   = B * ((hc_dim + 31ULL) / 32ULL);
    size_t x_max_blk = B * ((16384ULL + 31ULL) / 32ULL);
    size_t sh_blks   = B * ((n_ff_sh + 31ULL) / 32ULL);
    size_t mh_blks   = B * moe_k_slots * ((n_ff_exp + 31ULL) / 32ULL);
    Q4_ALLOC_SCR(d_xn_q8_qs,      xn_blks * 8ULL * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_xn_q8_dm,      xn_blks * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_x_q8_qs,       x_max_blk * 8ULL * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_x_q8_dm,       x_max_blk * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_sh_q8_qs,      sh_blks * 8ULL * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_sh_q8_dm,      sh_blks * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_moe_h_q8_qs,   mh_blks * 8ULL * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_moe_h_q8_dm,   mh_blks * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_x_bf16,        B * (16384ULL / 2ULL) * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_moe_h_bf16,    B * moe_k_slots * ((n_ff_exp + 1ULL) / 2ULL) * sizeof(uint32_t));
    if (s->use_sm90_fp8) {
        size_t x_fp8_w  = B * (16384ULL / 4ULL);
        size_t mh_fp8_w = B * moe_k_slots * ((n_ff_exp + 3ULL) / 4ULL);
        Q4_ALLOC_SCR(d_x_fp8,            x_fp8_w * sizeof(uint32_t));
        Q4_ALLOC_SCR(d_x_fp8_scales,     B * (16384ULL / 128ULL) * sizeof(float));
        Q4_ALLOC_SCR(d_moe_h_fp8,        mh_fp8_w * sizeof(uint32_t));
        Q4_ALLOC_SCR(d_moe_h_fp8_scales, B * moe_k_slots * ((n_ff_exp + 127ULL) / 128ULL) * sizeof(float));
        (void)pc_fill(s->d_x_fp8,     0u, x_fp8_w,  s->stream);
        (void)pc_fill(s->d_moe_h_fp8, 0u, mh_fp8_w, s->stream);
        static const uint64_t sm90_x_cols[4] = { 512ULL, 2048ULL, 4096ULL, 8192ULL };
        for (int ci = 0; ci < 4; ci++) {
            (void)q4_encode_tmap_2d_u8_64b(s->d_x_fp8, sm90_x_cols[ci], (uint64_t)B, 128u, s->stream, &s->d_x_fp8_tmap128[ci]);
            (void)q4_encode_tmap_2d_u8_64b(s->d_x_fp8, sm90_x_cols[ci], (uint64_t)B, 32u,  s->stream, &s->d_x_fp8_tmap32[ci]);
        }
        if ((n_ff_exp & 127) == 0 && n_ff_exp >= 128) {
            (void)q4_encode_tmap_2d_u8_64b(s->d_moe_h_fp8, (uint64_t)n_ff_exp, (uint64_t)(B * moe_k_slots), 32u, s->stream, &s->d_moe_h_fp8_tmap);
        }
    }
    if (s->use_sm120_nvfp4) {
        Q4_ALLOC_SCR(d_x_nvfp4,            B * (16384ULL / 8ULL) * sizeof(uint32_t));
        Q4_ALLOC_SCR(d_x_nvfp4_scales,     B * (16384ULL / 64ULL) * sizeof(uint32_t));
        Q4_ALLOC_SCR(d_moe_h_nvfp4,        B * moe_k_slots * ((n_ff_exp + 7ULL) / 8ULL) * sizeof(uint32_t));
        Q4_ALLOC_SCR(d_moe_h_nvfp4_scales, B * moe_k_slots * ((n_ff_exp + 63ULL) / 64ULL) * sizeof(uint32_t));
        Q4_ALLOC_SCR(d_x_mxfp8,            B * (16384ULL / 4ULL) * sizeof(uint32_t));
        Q4_ALLOC_SCR(d_x_mxfp8_scales,     B * (16384ULL / 128ULL) * sizeof(uint32_t));
        Q4_ALLOC_SCR(d_prescale_scr,       B * 16384ULL * sizeof(float));
    }
    Q4_ALLOC_SCR(d_moe_tile_hist, (((B * moe_k_slots + 255ULL) / 256ULL) * 256ULL + 256ULL) * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_moe_mma_tiles, (512ULL + (B * moe_k_slots) / 6ULL + 32ULL) * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_always_one,    8ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_draft_ctrl,    24ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_draft_fstate,  8ULL * sizeof(float));
    Q4_ALLOC_SCR(d_tree_masks,    16ULL * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_parent_slots,  16ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_union_blocks,  ((B / 4ULL) + 2ULL) * (size_t)Q4_UNION_STRIDE * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_union_counts,  ((B / 4ULL) + 4ULL) * sizeof(int32_t));

    Q4_ALLOC_SCR(d_attn_k_in,     B * (size_t)(hp->n_head_kv * hp->key_length) * sizeof(float));
    Q4_ALLOC_SCR(d_attn_v_in,     B * (size_t)(hp->n_head_kv * hp->value_length) * sizeof(float));
    Q4_ALLOC_SCR(d_attn_q,        B * (size_t)(hp->n_head * hp->key_length) * sizeof(float));
    Q4_ALLOC_SCR(d_attn_gate,     B * (size_t)(hp->n_head * hp->key_length) * sizeof(float));
    Q4_ALLOC_SCR(d_idx_k_raw_in,  B * (size_t)hp->indexer_key_length * sizeof(float));
    Q4_ALLOC_SCR(d_idx_q_raw,     B * (size_t)(hp->indexer_head_count * hp->indexer_key_length) * sizeof(float));
    Q4_ALLOC_SCR(d_idx_q_rot,     B * (size_t)(hp->indexer_head_count * hp->indexer_key_length) * sizeof(float));
    Q4_ALLOC_SCR(d_qsa_scores,    (size_t)Q4_QSA_SCR_BATCH * (size_t)s->score_stride * sizeof(float));
    Q4_ALLOC_SCR(d_sel_indices,   B * (size_t)s->sel_stride * sizeof(int32_t));
    Q4_ALLOC_SCR(d_sel_counts,    B * sizeof(int32_t));
    Q4_ALLOC_SCR(d_sk_max,        (size_t)Q4_SK_BATCH * (size_t)hp->n_head * Q4_ATTN_SPLITS * sizeof(float));
    Q4_ALLOC_SCR(d_sk_sum,        (size_t)Q4_SK_BATCH * (size_t)hp->n_head * Q4_ATTN_SPLITS * sizeof(float));
    Q4_ALLOC_SCR(d_sk_out,        (size_t)Q4_SK_BATCH * (size_t)(hp->n_head * Q4_ATTN_SPLITS * hp->value_length) * sizeof(float));
    Q4_ALLOC_SCR(d_attn_cur,      B * (size_t)(hp->n_head * hp->value_length) * sizeof(float));

    Q4_ALLOC_SCR(d_moe_logits,    B * (size_t)((hp->n_expert > 0 ? hp->n_expert : 16) + 8) * sizeof(float));
    Q4_ALLOC_SCR(d_moe_ids,       B * 32ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_moe_wts,       B * 32ULL * sizeof(float));
    Q4_ALLOC_SCR(d_moe_gather_tok,   B * 32ULL * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_moe_scatter_slot, B * 32ULL * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_moe_active_exp,   B * 32ULL * sizeof(uint32_t));
    Q4_ALLOC_SCR(d_moe_n_active,     8ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_moe_hidden,    B * moe_k_slots * n_ff_exp * sizeof(float));
    Q4_ALLOC_SCR(d_moe_slot_out,  B * moe_k_slots * n_embd * sizeof(float));
    Q4_ALLOC_SCR(d_shexp_gate,    B * n_ff_sh * sizeof(float));
    Q4_ALLOC_SCR(d_shexp_up,      B * n_ff_sh * sizeof(float));
    Q4_ALLOC_SCR(d_shexp_mid,     B * n_ff_sh * sizeof(float));
    Q4_ALLOC_SCR(d_shexp_out,     B * n_embd * sizeof(float));
    Q4_ALLOC_SCR(d_shexp_inpg,    B * sizeof(float));

    Q4_ALLOC_SCR(d_mtp_enorm,     B * n_embd * sizeof(float));
    Q4_ALLOC_SCR(d_mtp_hnorm,     B * hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_mtp_eh_cat,    B * hc * 2ULL * n_embd * sizeof(float));
    Q4_ALLOC_SCR(d_mtp_draft_h,   hc_dim * sizeof(float));
    Q4_ALLOC_SCR(d_mtp_pend_h,    (size_t)Q4_MTP_PEND_CAP * hc_dim * sizeof(float));

    Q4_ALLOC_SCR(d_logits,        (size_t)Q4_MAX_BATCH_SLOTS * (size_t)hp->n_vocab * sizeof(float));
    Q4_ALLOC_SCR(d_slot_ptrs,     Q4_RC03_TOTAL_B);
    Q4_ALLOC_SCR(d_rej_bmax,      (size_t)Q4_VERIFY_SLOTS * 32ULL * sizeof(float));
    Q4_ALLOC_SCR(d_rej_bsum,      (size_t)Q4_VERIFY_SLOTS * 32ULL * sizeof(float));
    Q4_ALLOC_SCR(d_rej_bgval,     (size_t)Q4_VERIFY_SLOTS * 32ULL * sizeof(float));
    Q4_ALLOC_SCR(d_rej_bgid,      (size_t)Q4_VERIFY_SLOTS * 32ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_rej_cand,      256ULL * sizeof(float));
    Q4_ALLOC_SCR(d_rej_out,       8ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_rej_draft,     (size_t)Q4_VERIFY_SLOTS * sizeof(int32_t));
    Q4_ALLOC_SCR(d_rej_dist_ids,  (size_t)Q4_VERIFY_SLOTS * 16ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_rej_dist_probs,(size_t)Q4_VERIFY_SLOTS * 16ULL * sizeof(float));
    Q4_ALLOC_SCR(d_argmax_vals,   (size_t)Q4_MAX_BATCH_SLOTS * Q4_ARGMAX_CHUNKS * sizeof(float));
    Q4_ALLOC_SCR(d_argmax_ids,    (size_t)Q4_MAX_BATCH_SLOTS * Q4_ARGMAX_CHUNKS * sizeof(int32_t));
    Q4_ALLOC_SCR(d_argmax_sums,   (size_t)Q4_MAX_BATCH_SLOTS * Q4_ARGMAX_CHUNKS * sizeof(float));
    Q4_ALLOC_SCR(d_argmax_out,    (size_t)(Q4_MAX_BATCH_SLOTS + 4) * sizeof(int32_t));
    Q4_ALLOC_SCR(d_argmax_probs,  (size_t)(Q4_MAX_BATCH_SLOTS + 4) * sizeof(float));

    Q4_ALLOC_SCR(d_pen_idx,       (size_t)Q4_VERIFY_SLOTS * Q4_MAX_PEN_TOKENS * sizeof(int32_t));
    Q4_ALLOC_SCR(d_pen_delta,     (size_t)Q4_VERIFY_SLOTS * Q4_MAX_PEN_TOKENS * sizeof(float));
    Q4_ALLOC_SCR(d_pen_orig,      (size_t)Q4_VERIFY_SLOTS * Q4_MAX_PEN_TOKENS * sizeof(float));
    Q4_ALLOC_SCR(d_topk_s1_vals,  (size_t)Q4_VERIFY_SLOTS * Q4_TOPK_BLOCKS * 16ULL * sizeof(float));
    Q4_ALLOC_SCR(d_topk_s1_ids,   (size_t)Q4_VERIFY_SLOTS * Q4_TOPK_BLOCKS * 16ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_topk_vals,     (size_t)Q4_VERIFY_SLOTS * 64ULL * sizeof(float));
    Q4_ALLOC_SCR(d_topk_ids,      (size_t)Q4_VERIFY_SLOTS * 64ULL * sizeof(int32_t));
    Q4_ALLOC_SCR(d_debug_qsa_cur, (size_t)(s->n_attn_trunk > 0 ? s->n_attn_trunk : 1) * n_embd * sizeof(float));
#undef Q4_ALLOC_SCR

    s->slot_ptrs_bytes = Q4_RC03_TOTAL_B;
    if (pc_host_alloc((size_t)Q4_VERIFY_SLOTS * (size_t)hp->n_vocab * sizeof(float), (void **)&s->h_logits) != PC_OK ||
        pc_host_alloc(24 * sizeof(int32_t), (void **)&s->h_step_meta) != PC_OK ||
        pc_host_alloc(sizeof(Q4SampPinned), (void **)&s->h_samp_pinned) != PC_OK ||
        pc_host_alloc(Q4_RC03_TOTAL_B, (void **)&s->h_slot_ptrs_pinned) != PC_OK ||
        q4_ensure_host_batch_scr(s) != 0) {
        q4_set_err(err, err_bytes, "failed to allocate pinned logits/meta buffers: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }

    uint64_t df_w_actual = 0, df_rec_actual = 0, df_scr_actual = 0;
    if (s->dflash_ready) {
        s->dflash_feat_cap = (s->max_batch > 512) ? s->max_batch : 512;
        if (q4_init_dflash_gpu_weights(s, &df_w_actual, &df_rec_actual, &df_scr_actual, err, err_bytes) != 0) {
            qwen4_session_close(s);
            return 1;
        }
        total_recr_bytes += (size_t)df_rec_actual;
        scratch_actual   += (size_t)df_scr_actual;
    }

    s->live_tokens     = (int32_t *)calloc((size_t)(s->max_ctx + Q4_MAX_BATCH), sizeof(int32_t));
    s->h_pen_counts    = (int32_t *)calloc((size_t)hp->n_vocab, sizeof(int32_t));
    s->h_pen_uniq      = (int32_t *)malloc((size_t)Q4_MAX_PEN_TOKENS * sizeof(int32_t));
    s->sample_work_idx = (int32_t *)malloc((size_t)hp->n_vocab * sizeof(int32_t));
    if (!s->live_tokens || !s->h_pen_counts || !s->h_pen_uniq || !s->sample_work_idx) {
        q4_set_err(err, err_bytes, "out of host memory for token/sampler trackers");
        qwen4_session_close(s);
        return 1;
    }

    s->lookup_keys = (uint64_t *)calloc(3ULL * Q4_LOOKUP_CAP, sizeof(uint64_t));
    s->lookup_ends = (uint32_t *)calloc(3ULL * Q4_LOOKUP_CAP, sizeof(uint32_t));
    if (s->lookup_keys && s->lookup_ends) {
        coax_v_t_Q4PromptLookupState vst = { &s->lookup_state, 1 };
        coax_v_u64 vk = { s->lookup_keys, 3LL * Q4_LOOKUP_CAP };
        coax_v_u32 ve = { s->lookup_ends, 3LL * Q4_LOOKUP_CAP };
        if (q4_prompt_lookup_init(vst, Q4_LOOKUP_CAP, vk, ve) == 0) {
            s->lookup_ready = 1;
        }
    }
    q4_init_cuda_spec_ctrl(s);

    int32_t ones8[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    if (pc_upload(s->d_always_one, ones8, sizeof ones8, s->stream) != PC_OK) {
        q4_set_err(err, err_bytes, "failed to init gate control buffer: %s", pc_log());
        qwen4_session_close(s);
        return 1;
    }
    s->cur_gate_ctrl = s->d_always_one;

    /* Compute exact DRAM byte-cost model (`MB`) for Optimal Marginal Speculative Stopping */
    {
        uint64_t trunk_moe_b = 0;
        uint64_t trunk_fix_b = s->gguf.output.present ? s->gguf.output.nbytes : s->gguf.tok_embd.nbytes;
        trunk_fix_b += s->gguf.output_hc_down.nbytes + s->gguf.output_hc_up.nbytes;
        for (int il = 0; il < (int)hp->n_layer; il++) {
            const Qwen4LayerTensors *lt = &s->gguf.layers[il];
            trunk_moe_b += layer_moe_bytes[il];
            trunk_fix_b += lt->hc_attn_up.nbytes + lt->hc_attn_down_inject.nbytes +
                           lt->hc_attn_down.nbytes + lt->hc_attn_inject.nbytes +
                           lt->hc_ffn_up.nbytes + lt->hc_ffn_down_inject.nbytes +
                           lt->hc_ffn_down.nbytes + lt->hc_ffn_inject.nbytes +
                           lt->attn_qkv_gate.nbytes + lt->attn_qkv.nbytes + lt->attn_gate.nbytes +
                           lt->ssm_beta_alpha.nbytes + lt->ssm_beta.nbytes + lt->ssm_alpha.nbytes + lt->ssm_out.nbytes +
                           lt->attn_q.nbytes + lt->attn_k.nbytes + lt->attn_v.nbytes + lt->attn_output.nbytes +
                           lt->indexer_q_proj.nbytes + lt->indexer_k_proj.nbytes +
                           lt->ple_key.nbytes + lt->ple_value.nbytes +
                           lt->ffn_gate_inp.nbytes + lt->ffn_gate_inp_shexp.nbytes +
                           lt->ffn_gate_shexp.nbytes + lt->ffn_up_shexp.nbytes + lt->ffn_down_shexp.nbytes;
        }
        double fan_1 = (hp->n_expert > 0 && hp->n_expert_used > 0)
                     ? ((double)hp->n_expert_used / (double)hp->n_expert) : (8.0 / 256.0);
        double b_moe1_mb = ((double)trunk_moe_b * fan_1) / (1024.0 * 1024.0);
        double b_fix_mb  = ((double)trunk_fix_b + 2.0 * (double)gdn_state_bytes) / (1024.0 * 1024.0);
        if (s->is_safetensors_bundle) {
            b_moe1_mb = s->sm120_nvfp4_moe_ready ? 480.0 : 920.0;
            b_fix_mb  = (s->sm120_nvfp4_moe_ready ? 2100.0 : 3400.0) + (2.0 * (double)gdn_state_bytes) / (1024.0 * 1024.0);
        }
        s->mtp_b_moe_1   = (float)(b_moe1_mb > 1.0 ? b_moe1_mb : 1.0);
        s->mtp_b_step_1  = (float)((b_fix_mb + b_moe1_mb) > 10.0 ? (b_fix_mb + b_moe1_mb) : 10.0);

        double b_blk40_mb = 25.0;
        if (s->mtp_loaded) {
            int ml = (int)hp->n_layer;
            const Qwen4LayerTensors *mt = &s->gguf.layers[ml];
            uint64_t m_fix = mt->nextn.eh_proj.nbytes + mt->nextn.hc_head_down.nbytes + mt->nextn.hc_head_up.nbytes +
                             mt->hc_attn_up.nbytes + mt->hc_attn_down_inject.nbytes + mt->hc_attn_down.nbytes + mt->hc_attn_inject.nbytes +
                             mt->hc_ffn_up.nbytes + mt->hc_ffn_down_inject.nbytes + mt->hc_ffn_down.nbytes + mt->hc_ffn_inject.nbytes +
                             mt->attn_q.nbytes + mt->attn_k.nbytes + mt->attn_v.nbytes + mt->attn_output.nbytes +
                             mt->indexer_q_proj.nbytes + mt->indexer_k_proj.nbytes + mt->ffn_gate_inp.nbytes +
                             mt->ffn_gate_inp_shexp.nbytes + mt->ffn_gate_shexp.nbytes + mt->ffn_up_shexp.nbytes + mt->ffn_down_shexp.nbytes;
            b_blk40_mb = ((double)m_fix + (double)layer_moe_bytes[ml] * fan_1) / (1024.0 * 1024.0);
        }
        double l2_mb = (double)s->dev_info.l2_bytes / (1024.0 * 1024.0);
        int has_big_l2 = (l2_mb >= 60.0) ? 1 : 0;
        double repacked_delta_mb = (double)turbo_net_delta / (1024.0 * 1024.0);
        if (s->mtp_dvocab_ready == 2) repacked_delta_mb -= 46.25;
        else if (s->mtp_dvocab_ready == 1) repacked_delta_mb -= 85.0;
        double b_fix_eff_mb = b_fix_mb + repacked_delta_mb - (has_big_l2 ? 22.0 : 0.0);
        if (b_fix_eff_mb < 100.0) b_fix_eff_mb = b_fix_mb;
        s->mtp_b_moe_1   = (float)(b_moe1_mb > 1.0 ? b_moe1_mb : 1.0);
        s->mtp_b_step_1  = (float)((b_fix_eff_mb + b_moe1_mb) > 50.0 ? (b_fix_eff_mb + b_moe1_mb) : 50.0);

        double dv_mb   = (s->mtp_dvocab_ready == 2) ? (has_big_l2 ? 2.0 : 8.0)
                       : (((double)Q4_DVOCAB_SIZE * (double)(hp->n_embd / 32) * 34.0) / (1024.0 * 1024.0));
        double full_mb = (s->output.is_q8s ? ((double)(s->output.rows * (s->output.cols / 32)) * 34.0)
                                           : (double)(s->gguf.output.present ? s->gguf.output.nbytes : s->gguf.tok_embd.nbytes))
                       / (1024.0 * 1024.0);
        s->mtp_b_draft_dv   = (float)(b_blk40_mb + dv_mb);
        s->mtp_b_draft_full = (float)(b_blk40_mb + full_mb);
        q4_init_cuda_spec_ctrl(s);
    }

    const char *graph_env = getenv("QWEN4_CUDA_GRAPH");
    s->use_cuda_graph = (s->offloaded_moe_layers == 0 && (!graph_env || atoi(graph_env) != 0)) ? 1 : 0;
    s->slot_lora_mode = Q4_SLOT_LORA_DEFAULT;
    s->slot_lora_id[0] = '\0';
    s->slot_lora_scale = 1.0f;
    q4_sgmv_init(s);

    /* Populate truthful Qwen4EngineBudget (including optional GPU-resident PLE table) */
    uint64_t ple_gpu_bytes = (s->ple_table_gpu.present && s->ple_table_gpu.dev) ? s->ple_table_gpu.nbytes : 0ULL;
    int64_t base_weights = (int64_t)fixed_gpu_weights + (int64_t)resident_moe_bytes + (int64_t)s->f32_arena_bytes +
                           turbo_net_delta + (int64_t)df_w_actual + (int64_t)ple_gpu_bytes;
    if (base_weights < 0) base_weights = 0;
    uint64_t gpu_weights_actual = (uint64_t)base_weights;
    size_t stage_gpu = s->offloaded_moe_layers > 0 ? (3ULL * s->exp_stage_cap_bytes + s->moe_full_stage_bytes) : 0;
    size_t after_free = 0, after_total = 0;
    pc_memory(&after_free, &after_total);

    /* Configure two-tier G1 (VRAM) + G2 (pinned host RAM) prefix pool budgets */
    {
        int max_snap_tok = (opts->prefix_max_tokens > 0) ? opts->prefix_max_tokens : Q4_SNAP_KV_MAX_TOK;
        if (max_snap_tok > Q4_SNAP_KV_MAX_TOK) max_snap_tok = Q4_SNAP_KV_MAX_TOK;
        if (max_snap_tok > s->max_ctx) max_snap_tok = s->max_ctx;
        if (max_snap_tok < 64 && s->max_ctx >= 64) max_snap_tok = 64;
        s->prefix_max_tokens = max_snap_tok;

        if (opts->prefix_vram_mb < 0) {
            s->prefix_g1_budget_bytes = 0;
        } else if (opts->prefix_vram_mb > 0) {
            s->prefix_g1_budget_bytes = (size_t)opts->prefix_vram_mb << 20;
        } else {
            if (after_free >= (32ULL << 30)) {
                size_t cap = after_free / 2ULL;
                if (cap > (24ULL << 30)) cap = (24ULL << 30);
                s->prefix_g1_budget_bytes = cap;
            } else if (after_free >= (8ULL << 30)) {
                s->prefix_g1_budget_bytes = after_free / 4ULL;
            } else {
                s->prefix_g1_budget_bytes = 0;
            }
        }

        if (opts->prefix_ram_mb < 0) {
            s->prefix_g2_budget_bytes = 0;
        } else if (opts->prefix_ram_mb > 0) {
            s->prefix_g2_budget_bytes = (size_t)opts->prefix_ram_mb << 20;
        } else {
            int64_t ram_mb = q4_host_ram_mb();
            uint64_t host_ram = (ram_mb > 0) ? ((uint64_t)ram_mb << 20) : 0ULL;
            if (host_ram >= (128ULL << 30)) {
                size_t cap = (size_t)(host_ram / 2ULL);
                if (cap > (128ULL << 30)) cap = (128ULL << 30);
                s->prefix_g2_budget_bytes = cap;
            } else if (host_ram >= (32ULL << 30)) {
                size_t cap = (size_t)(host_ram / 4ULL);
                if (cap > (32ULL << 30)) cap = (32ULL << 30);
                s->prefix_g2_budget_bytes = cap;
            } else {
                s->prefix_g2_budget_bytes = (4ULL << 30);
            }
        }
    }

    s->budget.device_ram_mb      = (int64_t)(total_vram >> 20);
    s->budget.os_reserve_mb      = (int64_t)((total_vram > free_vram ? (total_vram - free_vram) : 0) >> 20);
    s->budget.gpu_weights_mb     = (int64_t)((gpu_weights_actual + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.ple_mmap_mb        = ple_gpu_bytes ? 0 : (int64_t)((s->gguf.ple_mmap_bytes + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.kv_qsa_cache_mb    = (int64_t)((total_kv_qsa_bytes + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.recurrent_state_mb = (int64_t)((total_recr_bytes + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.scratchpad_mb      = (int64_t)(((scratch_actual + stage_gpu + ple_batch_bytes + ple_ids_bytes) + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.total_gpu_mb       = s->budget.gpu_weights_mb + s->budget.kv_qsa_cache_mb +
                                   s->budget.recurrent_state_mb + s->budget.scratchpad_mb;
    s->budget.headroom_mb        = (int64_t)(after_free >> 20);
    s->budget.max_context_len    = s->max_ctx;
    s->budget.mtp_loaded         = spec_ready;
    s->budget.dflash_loaded      = s->dflash_ready;
    s->budget.mmproj_loaded      = s->mmproj_loaded;
    s->allocated_gpu_bytes       = gpu_weights_actual + (uint64_t)total_kv_qsa_bytes +
                                   (uint64_t)total_recr_bytes + (uint64_t)(scratch_actual + stage_gpu + ple_batch_bytes + ple_ids_bytes);

    qwen4_session_reset(s);
    if (s->use_cuda_graph && spec_ready && s->draft_k_default > 0 && s->max_ctx <= 65536 && !pc_prof_active()) {
        q4_warm_spec_graphs(s);
    }
    q4_emit_startup_status("Qwen4 35B-A3B ready", "%lld MB GPU · %s · %d ctx · %s K=%d",
                           (long long)s->budget.total_gpu_mb,
                           ple_gpu_bytes ? "GPU PLE" : "host PLE",
                           s->max_ctx, s->dflash_ready ? "DFlash2" : "MTP", spec_ready ? s->draft_k_default : 0);
    *out = s;
    return 0;
}

const Qwen4EngineBudget  *qwen4_session_budget(const Qwen4Session *s)      { return s ? &s->budget : NULL; }
const Qwen4GGUF          *qwen4_session_gguf(const Qwen4Session *s)        { return s ? &s->gguf : NULL; }
const Qwen4Tokenizer     *qwen4_session_tokenizer(const Qwen4Session *s)   { return (s && s->tok_ready) ? &s->tok : NULL; }
const Qwen4VisionEncoder *qwen4_session_vision(const Qwen4Session *s)      { return (s && s->vision_ready) ? &s->vision : NULL; }
const char               *qwen4_session_error(const Qwen4Session *s)       { return s ? s->error : "null session"; }
int                       qwen4_session_pos(const Qwen4Session *s)         { return s ? s->pos : 0; }
int                       qwen4_session_mrope_pos(const Qwen4Session *s)   { return s ? s->mrope_pos : 0; }
int                       qwen4_session_max_ctx(const Qwen4Session *s)     { return s ? s->max_ctx : 0; }
int                       qwen4_session_vocab_size(const Qwen4Session *s)  { return s ? (int)s->gguf.hp.n_vocab : 0; }
int                       qwen4_session_hc_dim(const Qwen4Session *s)      { return s ? (int)s->gguf.hp.hc_dim : 0; }
int                       qwen4_session_n_layers(const Qwen4Session *s)    { return s ? (int)s->gguf.hp.n_layer : 0; }
int                       qwen4_session_mtp_ready(const Qwen4Session *s)   { return (s && (s->mtp_loaded || s->dflash_ready)) ? 1 : 0; }
int                       qwen4_session_dflash_ready(const Qwen4Session *s){ return s ? s->dflash_ready : 0; }
int                       qwen4_session_vision_ready(const Qwen4Session *s){ return s ? s->vision_ready : 0; }
int64_t                   qwen4_allocated_bytes(const Qwen4Session *s)     { return s ? (int64_t)s->allocated_gpu_bytes : 0; }

static int q4_quantize_q8_into(Qwen4Session *s, PcBuffer d_x, uint64_t x_byte_off,
                               int64_t cols, int n_tokens, PcBuffer d_qs_out, PcBuffer d_dm_out) {
    if (cols <= 0 || (cols & 31) != 0 || n_tokens <= 0) return 1;
    int64_t total_blocks = (int64_t)n_tokens * (cols >> 5);
    PcBuffer gate_buf = s->cur_gate_ctrl ? s->cur_gate_ctrl : s->d_always_one;
    PcArg aq[5] = {
        a_int(total_blocks),
        a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
        a_view(gate_buf, 0, 1),
        a_view(d_qs_out, 0, total_blocks * 8),
        a_view(d_dm_out, 0, total_blocks)
    };
    return q4_call(s, Q4K_QUANT_Q8_1, (total_blocks + 15) / 16, 5, aq);
}

static int q4_ensure_x_q8(Qwen4Session *s, PcBuffer d_x, uint64_t x_byte_off,
                          int64_t cols, int n_tokens, int64_t *out_blk_base) {
    int64_t bpr = cols >> 5;
    if (s->x_q8_ready_buf == d_x && s->x_q8_ready_cols == cols && x_byte_off >= s->x_q8_ready_off) {
        uint64_t diff_b = x_byte_off - s->x_q8_ready_off;
        uint64_t row_b  = (uint64_t)cols * sizeof(float);
        if (row_b > 0 && (diff_b % row_b) == 0) {
            int64_t tok_off = (int64_t)(diff_b / row_b);
            if (tok_off + n_tokens <= s->x_q8_ready_ntok) {
                if (out_blk_base) *out_blk_base = tok_off * bpr;
                return 0;
            }
        }
    }
    if (q4_quantize_q8_into(s, d_x, x_byte_off, cols, n_tokens, s->d_x_q8_qs, s->d_x_q8_dm)) return 1;
    s->x_q8_ready_buf  = d_x;
    s->x_q8_ready_off  = x_byte_off;
    s->x_q8_ready_ntok = n_tokens;
    s->x_q8_ready_cols = cols;
    if (out_blk_base) *out_blk_base = 0;
    return 0;
}

static int q4_pack_bf16_into(Qwen4Session *s, PcBuffer d_x, uint64_t x_byte_off,
                             int64_t cols, int n_tokens, PcBuffer d_out_u32) {
    if ((cols & 1) != 0 || n_tokens <= 0) return 1;
    int64_t n_pairs = ((int64_t)n_tokens * cols) >> 1;
    PcArg ap[3] = {
        a_int(n_pairs),
        a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
        a_view(d_out_u32, 0, n_pairs)
    };
    return q4_call(s, Q4K_PACK_BF16_U32, n_pairs, 3, ap);
}

static int q4_ensure_x_bf16(Qwen4Session *s, PcBuffer d_x, uint64_t x_byte_off,
                            int64_t cols, int n_tokens, int64_t *out_u32_base) {
    int64_t half_c = cols >> 1;
    if (s->x_bf16_ready_buf == d_x && s->x_bf16_ready_cols == cols && x_byte_off >= s->x_bf16_ready_off) {
        uint64_t diff_b = x_byte_off - s->x_bf16_ready_off;
        uint64_t row_b  = (uint64_t)cols * sizeof(float);
        if (row_b > 0 && (diff_b % row_b) == 0) {
            int64_t tok_off = (int64_t)(diff_b / row_b);
            if (tok_off + n_tokens <= s->x_bf16_ready_ntok) {
                if (out_u32_base) *out_u32_base = tok_off * half_c;
                return 0;
            }
        }
    }
    if ((int64_t)n_tokens * half_c > (int64_t)s->max_batch * 8192LL) return 1;
    if (q4_pack_bf16_into(s, d_x, x_byte_off, cols, n_tokens, s->d_x_bf16)) return 1;
    s->x_bf16_ready_buf  = d_x;
    s->x_bf16_ready_off  = x_byte_off;
    s->x_bf16_ready_ntok = n_tokens;
    s->x_bf16_ready_cols = cols;
    if (out_u32_base) *out_u32_base = 0;
    return 0;
}

static int q4_sm90_x_tmap_idx(int64_t cols) {
    if (cols == 512)  return 0;
    if (cols == 2048) return 1;
    if (cols == 4096) return 2;
    if (cols == 8192) return 3;
    return -1;
}

static int q4_quant_fp8_act_into(Qwen4Session *s, PcBuffer d_x, uint64_t x_byte_off,
                                 int64_t cols, int n_tokens,
                                 PcBuffer d_out_fp8, PcBuffer d_out_scales) {
    if (!s || !d_x || !d_out_fp8 || !d_out_scales || cols <= 0 || (cols & 127) != 0 || n_tokens <= 0) return 1;
    int64_t n_groups = (int64_t)n_tokens * (cols >> 7);
    PcArg args[5] = {
        a_int(n_tokens), a_int(cols),
        a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
        a_view(d_out_fp8, 0, (int64_t)n_tokens * (cols >> 2)),
        a_view(d_out_scales, 0, n_groups)
    };
    return q4_call(s, Q4K_FP8_QUANT_ACT_128, (n_groups + 3) >> 2, 5, args);
}

static int q4_ensure_x_fp8(Qwen4Session *s, PcBuffer d_x, uint64_t x_byte_off,
                           int64_t cols, int n_tokens, int64_t *out_tok_off) {
    if (!s->d_x_fp8 || !s->d_x_fp8_scales || (cols & 127) != 0 || n_tokens <= 0) return 1;
    if (s->x_fp8_ready_buf == d_x && s->x_fp8_ready_cols == cols && x_byte_off >= s->x_fp8_ready_off) {
        uint64_t diff_b = x_byte_off - s->x_fp8_ready_off;
        uint64_t row_b  = (uint64_t)cols * sizeof(float);
        if (row_b > 0 && (diff_b % row_b) == 0) {
            int64_t tok_off = (int64_t)(diff_b / row_b);
            if (tok_off + n_tokens <= s->x_fp8_ready_ntok) {
                if (out_tok_off) *out_tok_off = tok_off;
                return 0;
            }
        }
    }
    if ((int64_t)n_tokens * cols > (int64_t)s->max_batch * 16384LL) return 1;
    if (q4_quant_fp8_act_into(s, d_x, x_byte_off, cols, n_tokens, s->d_x_fp8, s->d_x_fp8_scales)) return 1;
    s->x_fp8_ready_buf  = d_x;
    s->x_fp8_ready_off  = x_byte_off;
    s->x_fp8_ready_ntok = n_tokens;
    s->x_fp8_ready_cols = cols;
    if (out_tok_off) *out_tok_off = 0;
    return 0;
}

static int q4_quant_nvfp4_act_into(Qwen4Session *s, PcBuffer d_x, uint64_t x_byte_off,
                                   int64_t cols, int n_tokens, float gscale,
                                   PcBuffer d_out_nv, PcBuffer d_out_scales) {
    if (!s || !d_x || !d_out_nv || !d_out_scales || cols <= 0 || (cols & 63) != 0 || n_tokens <= 0) return 1;
    int64_t n_groups = (int64_t)n_tokens * (cols >> 6);
    PcArg args[6] = {
        a_int(n_tokens), a_int(cols), a_f32(gscale),
        a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
        a_view(d_out_nv, 0, (int64_t)n_tokens * (cols >> 3)),
        a_view(d_out_scales, 0, n_groups)
    };
    return q4_call(s, Q4K_NVFP4_QUANT_ACT_16, (n_groups + 3) >> 2, 6, args);
}

static int q4_ensure_x_nvfp4(Qwen4Session *s, PcBuffer d_x, uint64_t x_byte_off,
                             int64_t cols, int n_tokens, int64_t *out_tok_off) {
    if (!s->d_x_nvfp4 || !s->d_x_nvfp4_scales || (cols & 63) != 0 || n_tokens <= 0) return 1;
    if (s->x_nvfp4_ready_buf == d_x && s->x_nvfp4_ready_cols == cols && x_byte_off >= s->x_nvfp4_ready_off) {
        uint64_t diff_b = x_byte_off - s->x_nvfp4_ready_off;
        uint64_t row_b  = (uint64_t)cols * sizeof(float);
        if (row_b > 0 && (diff_b % row_b) == 0) {
            int64_t tok_off = (int64_t)(diff_b / row_b);
            if (tok_off + n_tokens <= s->x_nvfp4_ready_ntok) {
                if (out_tok_off) *out_tok_off = tok_off;
                return 0;
            }
        }
    }
    if ((int64_t)n_tokens * cols > (int64_t)s->max_batch * 16384LL) return 1;
    if (q4_quant_nvfp4_act_into(s, d_x, x_byte_off, cols, n_tokens, Q4_SM120_NVFP4_X_GSCALE,
                                s->d_x_nvfp4, s->d_x_nvfp4_scales)) return 1;
    s->x_nvfp4_ready_buf  = d_x;
    s->x_nvfp4_ready_off  = x_byte_off;
    s->x_nvfp4_ready_ntok = n_tokens;
    s->x_nvfp4_ready_cols = cols;
    if (out_tok_off) *out_tok_off = 0;
    return 0;
}

static int q4_quant_mxfp8_act_into(Qwen4Session *s, PcBuffer d_x, uint64_t x_byte_off,
                                   int64_t cols, int n_tokens,
                                   PcBuffer d_out_mx, PcBuffer d_out_scales) {
    if (!s || !d_x || !d_out_mx || !d_out_scales || cols <= 0 || (cols & 127) != 0 || n_tokens <= 0) return 1;
    int64_t n_groups = (int64_t)n_tokens * (cols >> 7);
    PcArg args[5] = {
        a_int(n_tokens), a_int(cols),
        a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
        a_view(d_out_mx, 0, (int64_t)n_tokens * (cols >> 2)),
        a_view(d_out_scales, 0, n_groups)
    };
    return q4_call(s, Q4K_MXFP8_QUANT_ACT_32, (n_groups + 3) >> 2, 5, args);
}

static int q4_ensure_x_mxfp8(Qwen4Session *s, PcBuffer d_x, uint64_t x_byte_off,
                             int64_t cols, int n_tokens, int64_t *out_tok_off) {
    if (!s->d_x_mxfp8 || !s->d_x_mxfp8_scales || (cols & 127) != 0 || n_tokens <= 0) return 1;
    if (s->x_mxfp8_ready_buf == d_x && s->x_mxfp8_ready_cols == cols && x_byte_off >= s->x_mxfp8_ready_off) {
        uint64_t diff_b = x_byte_off - s->x_mxfp8_ready_off;
        uint64_t row_b  = (uint64_t)cols * sizeof(float);
        if (row_b > 0 && (diff_b % row_b) == 0) {
            int64_t tok_off = (int64_t)(diff_b / row_b);
            if (tok_off + n_tokens <= s->x_mxfp8_ready_ntok) {
                if (out_tok_off) *out_tok_off = tok_off;
                return 0;
            }
        }
    }
    if ((int64_t)n_tokens * cols > (int64_t)s->max_batch * 16384LL) return 1;
    if (q4_quant_mxfp8_act_into(s, d_x, x_byte_off, cols, n_tokens, s->d_x_mxfp8, s->d_x_mxfp8_scales)) return 1;
    s->x_mxfp8_ready_buf  = d_x;
    s->x_mxfp8_ready_off  = x_byte_off;
    s->x_mxfp8_ready_ntok = n_tokens;
    s->x_mxfp8_ready_cols = cols;
    if (out_tok_off) *out_tok_off = 0;
    return 0;
}

static int q4_qtype_mma_supported(uint32_t qt) {
    switch (qt) {
        case QWEN4_GGML_F32:
        case QWEN4_GGML_F16:
        case QWEN4_GGML_BF16:
        case QWEN4_GGML_Q4_0:
        case QWEN4_GGML_Q4_S4:
        case QWEN4_GGML_Q8_0:
        case QWEN4_GGML_Q4_K:
        case QWEN4_GGML_Q5_K:
        case QWEN4_GGML_Q6_K:
        case QWEN4_GGML_IQ2_XS:
        case QWEN4_GGML_IQ2_S:
        case QWEN4_GGML_IQ3_XXS:
        case QWEN4_GGML_IQ3_S:
        case QWEN4_GGML_IQ4_NL:
        case QWEN4_GGML_IQ4_XS:
            return 1;
        default:
            return 0;
    }
}

static inline size_t q4_kv_head_u16s(int kv_mode, int head_dim) {
    size_t nblk = (size_t)((head_dim + 31) / 32);
    if (kv_mode == 1) return nblk * 17ULL;
    if (kv_mode == 2) return nblk * 9ULL;
    return (size_t)head_dim;
}

/* Elastically grows QSA KV + indexer + M-RoPE device buffers in `32,768`-token pages up to `s->max_ctx`,
   copying live prefix cells device-to-device on `s->stream` and invalidating cached CUDA Graphs! */
static int q4_ensure_kv_capacity(Qwen4Session *s, int needed_tokens) {
    if (!s || needed_tokens <= s->kv_cap) return 0;
    if (needed_tokens > s->max_ctx) {
        q4_sess_err(s, "context limit exceeded (%d > %d)", needed_tokens, s->max_ctx);
        return 1;
    }
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int new_cap = s->kv_cap;
    while (new_cap < needed_tokens) {
        if (new_cap > s->max_ctx - Q4_KV_PAGE_TOKENS) { new_cap = s->max_ctx; break; }
        new_cap += Q4_KV_PAGE_TOKENS;
    }
    if (new_cap > s->max_ctx) new_cap = s->max_ctx;

    size_t kv_u16     = (size_t)hp->n_head_kv * q4_kv_head_u16s(s->kv_mode, (int)hp->key_length);
    size_t idx_dim    = (size_t)hp->indexer_key_length;
    size_t old_kv_cnt = (size_t)(s->kv_cap + Q4_KV_SLACK) * kv_u16;
    size_t new_kv_cnt = (size_t)(new_cap   + Q4_KV_SLACK) * kv_u16;
    size_t old_ir_cnt = (size_t)(s->kv_cap + Q4_KV_SLACK) * idx_dim;
    size_t new_ir_cnt = (size_t)(new_cap   + Q4_KV_SLACK) * idx_dim;
    size_t old_ip_cnt = (size_t)((s->kv_cap + Q4_KV_SLACK) / 4 + 4) * idx_dim;
    size_t new_ip_cnt = (size_t)((new_cap   + Q4_KV_SLACK) / 4 + 4) * idx_dim;
    size_t old_cp_cnt = (size_t)(s->kv_cap + Q4_KV_SLACK) * 3ULL;
    size_t new_cp_cnt = (size_t)(new_cap   + Q4_KV_SLACK) * 3ULL;

    int live_tok = s->pos;
    if (s->mtp_loaded && s->mtp_pos + s->mtp_pend_a > live_tok) live_tok = s->mtp_pos + s->mtp_pend_a;
    if (live_tok > s->kv_cap) live_tok = s->kv_cap;
    if (live_tok < 0) live_tok = 0;

    for (int a = 0; a < s->n_attn_all; a++) {
        PcBuffer nk = 0, nv = 0, nr = 0, np = 0;
        if (pc_alloc(new_kv_cnt * sizeof(uint16_t), &nk) != PC_OK ||
            pc_alloc(new_kv_cnt * sizeof(uint16_t), &nv) != PC_OK ||
            pc_alloc(new_ir_cnt * sizeof(uint16_t), &nr) != PC_OK ||
            pc_alloc(new_ip_cnt * sizeof(uint16_t), &np) != PC_OK) {
            if (nk) pc_free(nk);
            if (nv) pc_free(nv);
            if (nr) pc_free(nr);
            if (np) pc_free(np);
            q4_sess_err(s, "elastic --kv-grow failed at slot %d (cap %d -> %d): %s", a, s->kv_cap, new_cap, pc_log());
            return 1;
        }
        int64_t cp_kv = (int64_t)live_tok * (int64_t)kv_u16;
        int64_t cp_ir = (int64_t)live_tok * (int64_t)idx_dim;
        int64_t cp_ip = (int64_t)((live_tok + 3) / 4) * (int64_t)idx_dim;
        if (cp_kv > 0) {
            PcArg ak[5] = { a_int(cp_kv), a_int(0), a_int(0), a_view(s->d_kv_k[a], 0, (int64_t)old_kv_cnt), a_view(nk, 0, (int64_t)new_kv_cnt) };
            PcArg av[5] = { a_int(cp_kv), a_int(0), a_int(0), a_view(s->d_kv_v[a], 0, (int64_t)old_kv_cnt), a_view(nv, 0, (int64_t)new_kv_cnt) };
            if (q4_call(s, Q4K_COPY_U16, cp_kv, 5, ak) || q4_call(s, Q4K_COPY_U16, cp_kv, 5, av)) {
                pc_free(nk); pc_free(nv); pc_free(nr); pc_free(np); return 1;
            }
        }
        if (cp_ir > 0) {
            PcArg ar[5] = { a_int(cp_ir), a_int(0), a_int(0), a_view(s->d_idx_k_raw[a], 0, (int64_t)old_ir_cnt), a_view(nr, 0, (int64_t)new_ir_cnt) };
            if (q4_call(s, Q4K_COPY_U16, cp_ir, 5, ar)) {
                pc_free(nk); pc_free(nv); pc_free(nr); pc_free(np); return 1;
            }
        }
        if (cp_ip > 0) {
            PcArg ap[5] = { a_int(cp_ip), a_int(0), a_int(0), a_view(s->d_idx_k_pool[a], 0, (int64_t)old_ip_cnt), a_view(np, 0, (int64_t)new_ip_cnt) };
            if (q4_call(s, Q4K_COPY_U16, cp_ip, 5, ap)) {
                pc_free(nk); pc_free(nv); pc_free(nr); pc_free(np); return 1;
            }
        }
        if (pc_sync_stream(s->stream) != PC_OK) {
            pc_free(nk); pc_free(nv); pc_free(nr); pc_free(np); return 1;
        }
        pc_free(s->d_kv_k[a]);       s->d_kv_k[a]       = nk;
        pc_free(s->d_kv_v[a]);       s->d_kv_v[a]       = nv;
        pc_free(s->d_idx_k_raw[a]);  s->d_idx_k_raw[a]  = nr;
        pc_free(s->d_idx_k_pool[a]); s->d_idx_k_pool[a] = np;
    }

    PcBuffer ncp = 0, nmcp = 0;
    if (pc_alloc(new_cp_cnt * sizeof(int32_t), &ncp) != PC_OK ||
        pc_alloc(new_cp_cnt * sizeof(int32_t), &nmcp) != PC_OK) {
        if (ncp) pc_free(ncp);
        if (nmcp) pc_free(nmcp);
        q4_sess_err(s, "elastic --kv-grow pos3d alloc failed (cap %d -> %d): %s", s->kv_cap, new_cap, pc_log());
        return 1;
    }
    int64_t cp_pos = (int64_t)live_tok * 3LL;
    if (cp_pos > 0) {
        PcArg ac1[5] = { a_int(cp_pos), a_int(0), a_int(0), a_view(s->d_cell_pos3d, 0, (int64_t)old_cp_cnt), a_view(ncp, 0, (int64_t)new_cp_cnt) };
        PcArg ac2[5] = { a_int(cp_pos), a_int(0), a_int(0), a_view(s->d_mtp_cell_pos3d, 0, (int64_t)old_cp_cnt), a_view(nmcp, 0, (int64_t)new_cp_cnt) };
        if (q4_call(s, Q4K_COPY_S32, cp_pos, 5, ac1) || q4_call(s, Q4K_COPY_S32, cp_pos, 5, ac2)) {
            pc_free(ncp); pc_free(nmcp); return 1;
        }
    }
    if (pc_sync_stream(s->stream) != PC_OK) {
        pc_free(ncp); pc_free(nmcp); return 1;
    }
    pc_free(s->d_cell_pos3d);     s->d_cell_pos3d     = ncp;
    pc_free(s->d_mtp_cell_pos3d); s->d_mtp_cell_pos3d = nmcp;

    size_t old_bytes = (size_t)s->n_attn_all * ((2ULL * old_kv_cnt + old_ir_cnt + old_ip_cnt) * sizeof(uint16_t)) +
                       2ULL * old_cp_cnt * sizeof(int32_t);
    size_t new_bytes = (size_t)s->n_attn_all * ((2ULL * new_kv_cnt + new_ir_cnt + new_ip_cnt) * sizeof(uint16_t)) +
                       2ULL * new_cp_cnt * sizeof(int32_t);
    if (new_bytes >= old_bytes) s->allocated_gpu_bytes += (uint64_t)(new_bytes - old_bytes);
    s->budget.kv_qsa_cache_mb = (int64_t)((new_bytes + (1024ULL * 1024ULL - 1)) >> 20);
    s->budget.total_gpu_mb    = s->budget.gpu_weights_mb + s->budget.kv_qsa_cache_mb +
                                s->budget.recurrent_state_mb + s->budget.scratchpad_mb;
    size_t af = 0, at = 0;
    if (pc_memory(&af, &at) == PC_OK) s->budget.headroom_mb = (int64_t)(af >> 20);

    s->kv_cap = new_cap;
    q4_destroy_slot_graphs(s);
    q4_destroy_decode_graph(s);
    return 0;
}

static int q4_flush_gdn_rank1(Qwen4Session *s) {
    if (!s || s->gdn_rank1_pending_a <= 0 || s->n_recr_trunk <= 0 || !s->d_gdn_rank1_log) {
        if (s) s->gdn_rank1_pending_a = 0;
        return 0;
    }
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int a = s->gdn_rank1_pending_a;
    s->gdn_rank1_pending_a = 0;
    int64_t st_elems  = (int64_t)s->n_recr_trunk * hp->ssm_dt_rank * hp->ssm_state_size * hp->ssm_state_size;
    int64_t log_elems = (int64_t)s->n_recr_trunk * (int64_t)Q4_RING_SLOTS * (int64_t)Q4_GDN_RANK1_STRIDE;
    PcArg afold[6] = {
        a_int(a), a_int(Q4_RING_SLOTS), a_int(s->gdn_use_bf16),
        a_view(s->d_gdn_rank1_log, 0, log_elems),
        a_view(s->d_gdn_state,     0, s->gdn_use_bf16 ? st_elems : 1),
        a_view(s->d_gdn_state,     0, s->gdn_use_bf16 ? 1 : st_elems)
    };
    return q4_call(s, Q4K_GDN_APPLY_RANK1, (int64_t)s->n_recr_trunk * 128LL, 6, afold);
}

static int q4_launch_proj_q8s_q8(Qwen4Session *s, int64_t rows, int64_t cols, int64_t q_blk_off,
                                 PcBuffer d_qs, PcBuffer d_ds, int64_t tot_blks,
                                 PcBuffer d_x_qs, PcBuffer d_x_dm, int64_t x_blk_base,
                                 PcBuffer d_out, uint64_t out_byte_off, int n_tokens) {
    if (rows <= 0 || cols <= 0 || n_tokens <= 0) return 0;
    int64_t bpr    = cols >> 5;
    int64_t groups = (rows <= 260) ? rows : ((rows >= 4096) ? ((rows + 7) / 8) : ((rows + 3) / 4));
    for (int t0 = 0; t0 < n_tokens; t0 += 8) {
        int sub = (n_tokens - t0 > 8) ? 8 : (n_tokens - t0);
        int64_t xb = x_blk_base + (int64_t)t0 * bpr;
        int64_t sb = (int64_t)sub * bpr;
        PcArg args[9] = {
            a_int(rows), a_int(cols), a_int(sub), a_int(q_blk_off),
            a_view(d_qs, 0, tot_blks * 8),
            a_view(d_ds, 0, tot_blks),
            a_view(d_x_qs, (uint64_t)xb * 8ULL * sizeof(uint32_t), sb * 8),
            a_view(d_x_dm, (uint64_t)xb * sizeof(uint32_t),        sb),
            a_view(d_out, out_byte_off + (uint64_t)t0 * (uint64_t)rows * sizeof(float), (int64_t)sub * rows)
        };
        if (q4_call(s, Q4K_DP4A_Q8S, groups, 9, args)) return 1;
    }
    return 0;
}

static int q4_launch_proj_q8s(Qwen4Session *s, int64_t rows, int64_t cols, int64_t q_blk_off,
                              PcBuffer d_qs, PcBuffer d_ds, int64_t tot_blks,
                              PcBuffer d_x, uint64_t x_byte_off,
                              PcBuffer d_out, uint64_t out_byte_off, int n_tokens, float scale_out) {
    if (rows <= 0 || cols <= 0 || n_tokens <= 0) return 0;
    if (d_out == s->x_bf16_ready_buf || (PcBuffer)((uintptr_t)d_out ^ 1ULL) == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
    if (d_out == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
    if (d_out == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
    if (d_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (d_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->use_mma_bf16 && n_tokens >= 16 && (cols & 31) == 0 && s->cur_gate_ctrl == s->d_always_one) {
        if (n_tokens > 128 && x_byte_off == 0 && (int64_t)n_tokens * (cols >> 1) <= (int64_t)s->max_batch * 8192LL) {
            PcBuffer qtag = (PcBuffer)((uintptr_t)d_x ^ 1ULL);
            int64_t n_sub8 = (int64_t)n_tokens * (cols >> 5) * 8LL;
            if (!(s->x_bf16_ready_buf == qtag && s->x_bf16_ready_cols == cols && s->x_bf16_ready_ntok == n_tokens)) {
                PcArg apq[3] = { a_int(-n_sub8), a_view(d_x, 0, (int64_t)n_tokens * cols), a_view(s->d_x_bf16, 0, (int64_t)n_tokens * (cols >> 1)) };
                if (q4_call(s, Q4K_PACK_BF16_U32, n_sub8, 3, apq) == 0) {
                    s->x_bf16_ready_buf = qtag; s->x_bf16_ready_off = 0; s->x_bf16_ready_ntok = n_tokens; s->x_bf16_ready_cols = cols;
                }
            }
            if (s->x_bf16_ready_buf == qtag) {
                int64_t rtiles = (rows + 63) >> 6, ttiles = (n_tokens + 31) >> 5;
                PcArg args[9] = {
                    a_int(rows), a_int(cols), a_int(n_tokens), a_int(~q_blk_off), a_f32(scale_out),
                    a_view(d_qs, 0, tot_blks * 8), a_view(d_ds, 0, tot_blks),
                    a_view(s->d_x_bf16, 0, (int64_t)n_tokens * (cols >> 1)),
                    a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
                };
                return q4_call(s, Q4K_MMA_BF16_Q8S, rtiles * ttiles, 9, args);
            }
        }
        int64_t x_u32_base = 0;
        if (q4_ensure_x_bf16(s, d_x, x_byte_off, cols, n_tokens, &x_u32_base) == 0) {
            int fine16 = (n_tokens <= 128 && (cols & 63) == 0) ? 1 : 0;
            int64_t rtiles = fine16 ? ((rows + 15) >> 4) : ((rows + 31) >> 5);
            int64_t ttiles = fine16 ? ((n_tokens + 15) >> 4) : ((n_tokens + 31) >> 5);
            PcArg args[9] = {
                a_int(fine16 ? -rows : rows), a_int(cols), a_int(n_tokens), a_int(q_blk_off), a_f32(scale_out),
                a_view(d_qs, 0, tot_blks * 8),
                a_view(d_ds, 0, tot_blks),
                a_view(s->d_x_bf16, (uint64_t)x_u32_base * sizeof(uint32_t), (int64_t)n_tokens * (cols >> 1)),
                a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
            };
            return q4_call(s, Q4K_MMA_BF16_Q8S, rtiles * ttiles, 9, args);
        }
    }
    if ((cols & 31) == 0 && scale_out == 1.0f) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, d_x, x_byte_off, cols, n_tokens, &x_blk_base) == 0) {
            return q4_launch_proj_q8s_q8(s, rows, cols, q_blk_off, d_qs, d_ds, tot_blks,
                                         s->d_x_q8_qs, s->d_x_q8_dm, x_blk_base,
                                         d_out, out_byte_off, n_tokens);
        }
    }
    int64_t groups = (rows <= 512) ? rows : ((rows + 3) / 4);
    for (int t0 = 0; t0 < n_tokens; t0 += 5) {
        int sub = (n_tokens - t0 > 5) ? 5 : (n_tokens - t0);
        PcArg args[8] = {
            a_int(rows), a_int(cols), a_int(sub), a_int(q_blk_off),
            a_view(d_qs, 0, tot_blks * 8),
            a_view(d_ds, 0, tot_blks),
            a_view(d_x, x_byte_off + (uint64_t)t0 * (uint64_t)cols * sizeof(float), (int64_t)sub * cols),
            a_view(d_out, out_byte_off + (uint64_t)t0 * (uint64_t)rows * sizeof(float), (int64_t)sub * rows)
        };
        if (q4_call(s, Q4K_PROJ_Q8S, groups, 8, args)) return 1;
    }
    return 0;
}

static int q4_launch_proj_bf16_buf(Qwen4Session *s, int64_t rows, int64_t cols, int64_t w_u32_off,
                                   PcBuffer d_w_u32, int64_t w_u32_cnt,
                                   PcBuffer d_x, uint64_t x_byte_off,
                                   PcBuffer d_out, uint64_t out_byte_off, int n_tokens) {
    if (rows <= 0 || cols <= 0 || n_tokens <= 0) return 0;
    if (d_out == s->x_bf16_ready_buf || (PcBuffer)((uintptr_t)d_out ^ 1ULL) == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
    if (d_out == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
    if (d_out == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
    if (d_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (d_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->use_mma_bf16 && n_tokens >= 48 && (cols & 31) == 0 && s->cur_gate_ctrl == s->d_always_one) {
        int64_t x_u32_base = 0;
        if (q4_ensure_x_bf16(s, d_x, x_byte_off, cols, n_tokens, &x_u32_base) == 0) {
            int64_t rtiles = (rows + 31) >> 5;
            int64_t ttiles = (n_tokens + 15) >> 4;
            PcArg args[7] = {
                a_int(rows), a_int(cols), a_int(n_tokens), a_int(w_u32_off),
                a_view(d_w_u32, 0, w_u32_cnt),
                a_view(s->d_x_bf16, (uint64_t)x_u32_base * sizeof(uint32_t), (int64_t)n_tokens * (cols >> 1)),
                a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
            };
            return q4_call(s, Q4K_MMA_BF16_U32, rtiles * ttiles, 7, args);
        }
    }
    int64_t groups = (rows + 3) / 4;
    for (int t0 = 0; t0 < n_tokens; t0 += 8) {
        int sub = (n_tokens - t0 > 8) ? 8 : (n_tokens - t0);
        PcArg args[7] = {
            a_int(rows), a_int(cols), a_int(sub), a_int(w_u32_off),
            a_view(d_w_u32, 0, w_u32_cnt),
            a_view(d_x, x_byte_off + (uint64_t)t0 * (uint64_t)cols * sizeof(float), (int64_t)sub * cols),
            a_view(d_out, out_byte_off + (uint64_t)t0 * (uint64_t)rows * sizeof(float), (int64_t)sub * rows)
        };
        if (q4_call(s, Q4K_PROJ_BF16_U32, groups, 7, args)) return 1;
    }
    return 0;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static int q4_launch_proj_bf16_u32(Qwen4Session *s, int64_t rows, int64_t cols, int64_t w_u32_off,
                                   PcBuffer d_x, uint64_t x_byte_off,
                                   PcBuffer d_out, uint64_t out_byte_off, int n_tokens) {
    return q4_launch_proj_bf16_buf(s, rows, cols, w_u32_off, s->d_router_bf16, s->router_u32_count,
                                   d_x, x_byte_off, d_out, out_byte_off, n_tokens);
}

static int q4_launch_mm(Qwen4Session *s, const Q4GpuTensor *W, PcBuffer d_x, uint64_t x_byte_off,
                        PcBuffer d_out, uint64_t out_byte_off, int n_tokens, float scale_out, int add_out);

static int q4_launch_shexp_gu(Qwen4Session *s, const Q4GpuTensor *w_gate, const Q4GpuTensor *w_up,
                              PcBuffer d_x, uint64_t x_byte_off, PcBuffer d_swiglu_out,
                              int quant_q8, PcBuffer d_sh_qs_out, PcBuffer d_sh_dm_out,
                              int *out_q8_emitted, int n_tokens) {
    if (out_q8_emitted) *out_q8_emitted = 0;
    if ((s->use_sm120_nvfp4 && (w_gate->is_nvfp4 || w_gate->is_mxfp8 || w_up->is_nvfp4 || w_up->is_mxfp8)) ||
        (s->use_sm90_fp8 && w_gate->is_fp8 && w_up->is_fp8)) {
        int64_t tot_sh = (int64_t)n_tokens * w_up->rows;
        if (q4_launch_mm(s, w_gate, d_x, x_byte_off, s->d_shexp_gate, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_launch_mm(s, w_up,   d_x, x_byte_off, s->d_shexp_up,   0, n_tokens, 1.0f, 0)) return 1;
        PcArg asw[4] = { a_int(tot_sh), a_view(s->d_shexp_gate, 0, tot_sh), a_view(s->d_shexp_up, 0, tot_sh), a_view(d_swiglu_out, 0, tot_sh) };
        return q4_call(s, Q4K_SWIGLU_MUL, tot_sh, 4, asw);
    }
    int64_t rows = w_up->rows;
    int64_t cols = w_up->cols;

    if (w_gate->is_q8s == 1 && w_up->is_q8s == 1 && w_gate->rows == rows && w_gate->cols == cols &&
        (cols & 511) == 0 && rows > 0) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, d_x, x_byte_off, cols, n_tokens, &x_blk_base) == 0) {
            int64_t dp_groups = (rows + 31) / 32;
            int64_t bpr = cols >> 5;
            int do_q8 = (quant_q8 && (rows & 31) == 0 && n_tokens <= 8 && d_sh_qs_out && d_sh_dm_out) ? 1 : 0;
            int64_t rbpr = rows >> 5;
            PcBuffer qs_v = do_q8 ? d_sh_qs_out : s->d_x_q8_qs;
            PcBuffer dm_v = do_q8 ? d_sh_dm_out : s->d_x_q8_dm;
            for (int t0 = 0; t0 < n_tokens; t0 += 8) {
                int sub = (n_tokens - t0 > 8) ? 8 : (n_tokens - t0);
                int64_t xb = x_blk_base + (int64_t)t0 * bpr;
                int64_t sb = (int64_t)sub * bpr;
                int64_t ob = do_q8 ? ((int64_t)sub * rbpr) : 1;
                PcArg args[13] = {
                    a_int(rows), a_int(cols), a_int(sub), a_int(do_q8),
                    a_int(w_gate->q8s_blk_off), a_int(w_up->q8s_blk_off),
                    a_view(s->d_hc_q8s_qs, 0, s->hc_q8s_blocks * 8),
                    a_view(s->d_hc_q8s_ds, 0, s->hc_q8s_blocks),
                    a_view(s->d_x_q8_qs, (uint64_t)xb * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)xb * sizeof(uint32_t),        sb),
                    a_view(d_swiglu_out, (uint64_t)t0 * (uint64_t)rows * sizeof(float), (int64_t)sub * rows),
                    a_view(qs_v, 0, ob * 8),
                    a_view(dm_v, 0, ob)
                };
                if (q4_call(s, Q4K_SHEXP_GU_Q8S_DP4A, dp_groups, 13, args)) return 1;
            }
            if (do_q8 && out_q8_emitted) *out_q8_emitted = 1;
            return 0;
        }
    }

    if (w_gate->qtype == w_up->qtype && w_gate->row_bytes == w_up->row_bytes &&
        (cols & 255) == 0 && (w_gate->row_bytes & 1) == 0 &&
        (w_gate->qtype == QWEN4_GGML_Q4_S4 || w_gate->qtype == QWEN4_GGML_Q8_0 ||
         w_gate->qtype == QWEN4_GGML_Q4_K  || w_gate->qtype == QWEN4_GGML_Q4_0)) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, d_x, x_byte_off, cols, n_tokens, &x_blk_base) == 0) {
            int64_t dp_groups = (rows + 31) / 32;
            int64_t bpr = cols >> 5;
            int do_q8 = (quant_q8 && (rows & 31) == 0 && n_tokens <= 8 && d_sh_qs_out && d_sh_dm_out) ? 1 : 0;
            int64_t rbpr = rows >> 5;
            PcBuffer qs_v = do_q8 ? d_sh_qs_out : s->d_x_q8_qs;
            PcBuffer dm_v = do_q8 ? d_sh_dm_out : s->d_x_q8_dm;
            for (int t0 = 0; t0 < n_tokens; t0 += 8) {
                int sub = (n_tokens - t0 > 8) ? 8 : (n_tokens - t0);
                int64_t xb = x_blk_base + (int64_t)t0 * bpr;
                int64_t sb = (int64_t)sub * bpr;
                int64_t ob = do_q8 ? ((int64_t)sub * rbpr) : 1;
                if (w_gate->qtype == QWEN4_GGML_Q4_S4) {
                    int64_t u32_cnt = (int64_t)(w_gate->nbytes / 4);
                    PcArg args[11] = {
                        a_int(rows), a_int(cols), a_int(sub), a_int(do_q8),
                        a_view(w_gate->dev, 0, u32_cnt),
                        a_view(w_up->dev,   0, u32_cnt),
                        a_view(s->d_x_q8_qs, (uint64_t)xb * 8ULL * sizeof(uint32_t), sb * 8),
                        a_view(s->d_x_q8_dm, (uint64_t)xb * sizeof(uint32_t),        sb),
                        a_view(d_swiglu_out, (uint64_t)t0 * (uint64_t)rows * sizeof(float), (int64_t)sub * rows),
                        a_view(qs_v, 0, ob * 8),
                        a_view(dm_v, 0, ob)
                    };
                    if (q4_call(s, Q4K_SHEXP_GU_Q4S4_DP4A, dp_groups, 11, args)) return 1;
                } else if (w_gate->qtype == QWEN4_GGML_Q8_0) {
                    PcArg args[12] = {
                        a_int(rows), a_int(cols), a_int(sub), a_int(do_q8), a_int(w_gate->row_bytes),
                        a_view(w_gate->dev, 0, w_gate->u16_count),
                        a_view(w_up->dev,   0, w_up->u16_count),
                        a_view(s->d_x_q8_qs, (uint64_t)xb * 8ULL * sizeof(uint32_t), sb * 8),
                        a_view(s->d_x_q8_dm, (uint64_t)xb * sizeof(uint32_t),        sb),
                        a_view(d_swiglu_out, (uint64_t)t0 * (uint64_t)rows * sizeof(float), (int64_t)sub * rows),
                        a_view(qs_v, 0, ob * 8),
                        a_view(dm_v, 0, ob)
                    };
                    if (q4_call(s, Q4K_SHEXP_GU_Q8_0_DP4A, dp_groups, 12, args)) return 1;
                } else {
                    PcArg args[13] = {
                        a_int(rows), a_int(cols), a_int(sub), a_int(do_q8), a_int((int64_t)w_gate->qtype), a_int(w_gate->row_bytes),
                        a_view(w_gate->dev, 0, w_gate->u16_count),
                        a_view(w_up->dev,   0, w_up->u16_count),
                        a_view(s->d_x_q8_qs, (uint64_t)xb * 8ULL * sizeof(uint32_t), sb * 8),
                        a_view(s->d_x_q8_dm, (uint64_t)xb * sizeof(uint32_t),        sb),
                        a_view(d_swiglu_out, (uint64_t)t0 * (uint64_t)rows * sizeof(float), (int64_t)sub * rows),
                        a_view(qs_v, 0, ob * 8),
                        a_view(dm_v, 0, ob)
                    };
                    if (q4_call(s, Q4K_SHEXP_GU_Q4_DP4A, dp_groups, 13, args)) return 1;
                }
            }
            if (do_q8 && out_q8_emitted) *out_q8_emitted = 1;
            return 0;
        }
    }

    int64_t groups = (rows + 3) / 4;

    int64_t grid_cnt = (int64_t)QWEN4_GRID_TOTAL_U32;
    for (int t0 = 0; t0 < n_tokens; t0 += 5) {
        int sub = (n_tokens - t0 > 5) ? 5 : (n_tokens - t0);
        PcArg args[12] = {
            a_int(rows), a_int(cols), a_int(sub),
            a_int((int64_t)w_gate->qtype), a_int(w_gate->row_bytes),
            a_int((int64_t)w_up->qtype), a_int(w_up->row_bytes),
            a_view(w_gate->dev, 0, w_gate->u16_count),
            a_view(w_up->dev, 0, w_up->u16_count),
            a_view(s->d_grids, 0, grid_cnt),
            a_view(d_x, x_byte_off + (uint64_t)t0 * (uint64_t)cols * sizeof(float), (int64_t)sub * cols),
            a_view(d_swiglu_out, (uint64_t)t0 * (uint64_t)rows * sizeof(float), (int64_t)sub * rows)
        };
        if (q4_call(s, Q4K_SHEXP_GU, groups, 12, args)) return 1;
    }
    return 0;
}

typedef struct {
    const Q4GpuTensor *target;
    size_t             target_off;
    Q4GpuTensor        w_a;
    Q4GpuTensor        w_b;
    int                ndims;
    int                n_experts;
    int                in_dim;
    int                out_dim;
    int                rank_pad;
} Q4CudaLoraBind;

static Q4KId q4_dp4a_kid_for_qtype(uint32_t qt) {
    switch (qt) {
        case QWEN4_GGML_Q4_S4:  return Q4K_DP4A_Q4S4;
        case QWEN4_GGML_Q8_0:   return Q4K_DP4A_Q8_0;
        case QWEN4_GGML_Q6_K:   return Q4K_DP4A_Q6_K;
        case QWEN4_GGML_Q5_K:   return Q4K_DP4A_Q5_K;
        case QWEN4_GGML_Q4_K:   return Q4K_DP4A_Q4_K;
        case QWEN4_GGML_Q4_0:   return Q4K_DP4A_Q4_0;
        case QWEN4_GGML_IQ4_XS: return Q4K_DP4A_IQ4_XS;
        case QWEN4_GGML_IQ4_NL: return Q4K_DP4A_IQ4_NL;
        default:                return Q4K_COUNT;
    }
}

static int q4_launch_dp4a_with_q8(Qwen4Session *s, Q4KId dp_kid, const Q4GpuTensor *W,
                                  PcBuffer d_x_qs, PcBuffer d_x_dm, int64_t x_blk_base,
                                  PcBuffer d_out, uint64_t out_byte_off, int n_tokens,
                                  float scale_out, int add_out) {
    int64_t rows = W->rows;
    int64_t cols = W->cols;
    int64_t bpr  = cols >> 5;
    if (dp_kid == Q4K_DP4A_Q4S4) {
        int64_t u32_cnt = (int64_t)(W->nbytes / 4);
        if (n_tokens == 1) {
            int64_t groups1 = (rows + 7) / 8;
            PcArg args1[8] = {
                a_int(rows), a_int(cols), a_f32(scale_out), a_int(add_out),
                a_view(W->dev, 0, u32_cnt),
                a_view(d_x_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), bpr * 8),
                a_view(d_x_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        bpr),
                a_view(d_out,  out_byte_off, rows)
            };
            return q4_call(s, Q4K_DP4A_Q4S4_1, groups1, 8, args1);
        }
        int64_t groups = (rows + 15) / 16;
        for (int t0 = 0; t0 < n_tokens; t0 += 8) {
            int sub = (n_tokens - t0 > 8) ? 8 : (n_tokens - t0);
            int64_t xb = x_blk_base + (int64_t)t0 * bpr;
            int64_t sb = (int64_t)sub * bpr;
            PcArg args[9] = {
                a_int(rows), a_int(cols), a_int(sub),
                a_f32(scale_out), a_int(add_out),
                a_view(W->dev,   0, u32_cnt),
                a_view(d_x_qs,   (uint64_t)xb * 8ULL * sizeof(uint32_t), sb * 8),
                a_view(d_x_dm,   (uint64_t)xb * sizeof(uint32_t),        sb),
                a_view(d_out,    out_byte_off + (uint64_t)t0 * (uint64_t)rows * sizeof(float), (int64_t)sub * rows)
            };
            Q4KId q4s4_kid = (sub >= 5) ? Q4K_DP4A_Q4S4_MR8 : Q4K_DP4A_Q4S4;
            if (q4_call(s, q4s4_kid, groups, 9, args)) return 1;
        }
        return 0;
    }
    int64_t groups = (dp_kid == Q4K_DP4A_Q8_0 && rows <= 256) ? rows : ((rows + 3) / 4);
    for (int t0 = 0; t0 < n_tokens; t0 += 8) {
        int sub = (n_tokens - t0 > 8) ? 8 : (n_tokens - t0);
        int64_t xb = x_blk_base + (int64_t)t0 * bpr;
        int64_t sb = (int64_t)sub * bpr;
        PcArg args[10] = {
            a_int(rows), a_int(cols), a_int(sub), a_int(W->row_bytes),
            a_f32(scale_out), a_int(add_out),
            a_view(W->dev,   0, W->u16_count),
            a_view(d_x_qs,   (uint64_t)xb * 8ULL * sizeof(uint32_t), sb * 8),
            a_view(d_x_dm,   (uint64_t)xb * sizeof(uint32_t),        sb),
            a_view(d_out,    out_byte_off + (uint64_t)t0 * (uint64_t)rows * sizeof(float), (int64_t)sub * rows)
        };
        if (q4_call(s, dp_kid, groups, 10, args)) return 1;
    }
    return 0;
}

static int q4_apply_nvfp4_prescale(Qwen4Session *s, PcBuffer d_inv_pqs, PcBuffer d_x, uint64_t x_byte_off,
                                   int64_t cols, int n_tokens, PcBuffer *out_dx, uint64_t *out_xoff) {
    *out_dx   = d_x;
    *out_xoff = x_byte_off;
    if (!d_inv_pqs || !s->d_prescale_scr || cols <= 0 || n_tokens <= 0) return 0;
    if (s->d_prescale_scr == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    int64_t ctiles = (cols + 511) >> 9;
    PcArg ap[5] = {
        a_int(n_tokens), a_int(cols),
        a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
        a_view(d_inv_pqs, 0, cols),
        a_view(s->d_prescale_scr, 0, (int64_t)n_tokens * cols)
    };
    if (q4_call(s, Q4K_SCALE_COLS_F32, (int64_t)n_tokens * ctiles, 5, ap)) return 1;
    *out_dx   = s->d_prescale_scr;
    *out_xoff = 0;
    return 0;
}

static int q4_launch_mm_raw(Qwen4Session *s, const Q4GpuTensor *W, PcBuffer d_x, uint64_t x_byte_off,
                            PcBuffer d_out, uint64_t out_byte_off, int n_tokens, float scale_out, int add_out) {
    if (!W || !W->present || n_tokens <= 0) return 0;
    if (d_out == s->d_logits)          s->cached_greedy_pos = -1;
    if (d_out == s->x_q8_ready_buf)    s->x_q8_ready_buf    = 0;
    if (d_out == s->x_bf16_ready_buf)  s->x_bf16_ready_buf  = 0;
    if (d_out == s->x_fp8_ready_buf)   s->x_fp8_ready_buf   = 0;
    if (d_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (d_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    int64_t rows = W->rows;
    int64_t cols = W->cols;
    int64_t cols_arg = W->is_swizzle64b ? -cols : cols;
    int64_t rows_pad = W->is_swizzle64b ? ((rows + 63) & ~63LL) : rows;

    /* Blackwell sm_120a native block-scaled NVFP4 (m16n8k64) & MXFP8 (m16n8k32) + PDL dispatch!
       Default threshold > Q4_VERIFY_SLOTS keeps T=1..12 (single decode, MTP, N-gram, and DFlash2)
       on hoisted coalesced GEMV for 100% greedy parity! */
    static int sm120_gemm_min = -1;
    if (sm120_gemm_min < 0) {
        const char *ev120 = getenv("QWEN4_SM120_GEMM_MIN");
        sm120_gemm_min = (ev120 && atoi(ev120) > 0) ? atoi(ev120) : (Q4_VERIFY_SLOTS + 1);
    }
    if (s->use_sm120_nvfp4 && W->is_nvfp4 && (cols & 63) == 0) {
        PcBuffer dx_eff = d_x;
        uint64_t xoff_eff = x_byte_off;
        if (W->nvfp4_inv_pqs && q4_apply_nvfp4_prescale(s, W->nvfp4_inv_pqs, d_x, x_byte_off, cols, n_tokens, &dx_eff, &xoff_eff) != 0) {
            return 1;
        }
        int64_t qwords = cols >> 3;
        int64_t n_k64  = cols >> 6;
        if (n_tokens >= sm120_gemm_min) {
            int64_t tok_off = 0;
            if (q4_ensure_x_nvfp4(s, dx_eff, xoff_eff, cols, n_tokens, &tok_off) == 0) {
                int use_64     = (n_tokens >= 32) ? 1 : 0;
                int64_t rtiles = (rows + 63) >> 6;
                int64_t ttiles = use_64 ? ((n_tokens + 63) >> 6) : ((n_tokens + 15) >> 4);
                float eff_sc   = W->nvfp4_gscale * Q4_SM120_NVFP4_X_GSCALE * scale_out;
                PcArg args[10] = {
                    a_int(rows), a_int(cols_arg), a_int(n_tokens),
                    a_f32(eff_sc), a_int(add_out),
                    a_view(W->nvfp4_dev, 0, rows_pad * qwords),
                    a_view(W->nvfp4_scales, 0, rows * n_k64),
                    a_view(s->d_x_nvfp4, (uint64_t)(tok_off * qwords) * sizeof(uint32_t), (int64_t)n_tokens * qwords),
                    a_view(s->d_x_nvfp4_scales, (uint64_t)(tok_off * n_k64) * sizeof(uint32_t), (int64_t)n_tokens * n_k64),
                    a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
                };
                return q4_call(s, use_64 ? Q4K_SM120_NVFP4_GEMM_64 : Q4K_SM120_NVFP4_GEMM_16, rtiles * ttiles, 10, args);
            }
        } else {
            float eff_sc = W->nvfp4_gscale * scale_out;
            PcArg args[9] = {
                a_int(rows), a_int(cols_arg), a_int(n_tokens),
                a_f32(eff_sc), a_int(add_out),
                a_view(W->nvfp4_dev, 0, rows_pad * qwords),
                a_view(W->nvfp4_scales, 0, rows * n_k64),
                a_view(dx_eff, xoff_eff, (int64_t)n_tokens * cols),
                a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
            };
            int64_t nv_grp = (rows > 16384 || cols < 512) ? ((rows + 63) >> 6) : ((rows + 15) >> 4);
            return q4_call(s, Q4K_SM120_NVFP4_GEMV_SMALL, nv_grp, 9, args);
        }
    }
    if (s->use_sm120_nvfp4 && W->is_mxfp8 && (cols & 127) == 0) {
        int64_t qwords = cols >> 2;
        int64_t n_k128 = cols >> 7;
        if (n_tokens >= sm120_gemm_min) {
            int64_t tok_off = 0;
            if (q4_ensure_x_mxfp8(s, d_x, x_byte_off, cols, n_tokens, &tok_off) == 0) {
                int use_m128   = (n_tokens >= 64) ? 1 : 0;
                int64_t rtiles = (rows + 127) >> 7;
                int64_t ttiles = use_m128 ? ((n_tokens + 63) >> 6) : ((n_tokens + 31) >> 5);
                PcArg args[10] = {
                    a_int(rows), a_int(cols_arg), a_int(use_m128 ? -n_tokens : n_tokens),
                    a_f32(scale_out), a_int(add_out),
                    a_view(W->mxfp8_dev, 0, rows_pad * qwords),
                    a_view(W->mxfp8_scales, 0, rows * n_k128),
                    a_view(s->d_x_mxfp8, (uint64_t)(tok_off * qwords) * sizeof(uint32_t), (int64_t)n_tokens * qwords),
                    a_view(s->d_x_mxfp8_scales, (uint64_t)(tok_off * n_k128) * sizeof(uint32_t), (int64_t)n_tokens * n_k128),
                    a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
                };
                return q4_call(s, Q4K_SM120_MXFP8_GEMM_32, rtiles * ttiles, 10, args);
            }
        } else {
            PcArg args[9] = {
                a_int(rows), a_int(cols_arg), a_int(n_tokens),
                a_f32(scale_out), a_int(add_out),
                a_view(W->mxfp8_dev, 0, rows_pad * qwords),
                a_view(W->mxfp8_scales, 0, rows * n_k128),
                a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
                a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
            };
            int64_t mma_grp = (rows <= 4096) ? ((rows + 7) >> 3) : ((rows <= 16384) ? ((rows + 15) >> 4) : ((rows + 63) >> 6));
            return q4_call(s, Q4K_SM120_MXFP8_GEMV_SMALL, mma_grp, 9, args);
        }
    }

    /* Hopper sm_90a native FP8 E4M3FN wgmma.mma_async + TMA dense dispatch. */
    if (s->use_sm90_fp8 && W->is_fp8 && (cols & 127) == 0 && (s->cur_gate_ctrl == s->d_always_one || !W->dev)) {
        static int sm90_gemm_min = -1;
        if (sm90_gemm_min < 0) {
            const char *ev = getenv("QWEN4_SM90_FP8_GEMM_MIN");
            sm90_gemm_min = (ev && atoi(ev) > 0) ? atoi(ev) : (Q4_VERIFY_SLOTS + 1);
        }
        if (n_tokens >= sm90_gemm_min) {
            int64_t tok_off = 0;
            if (q4_ensure_x_fp8(s, d_x, x_byte_off, cols, n_tokens, &tok_off) == 0) {
                int64_t qwords = cols >> 2;
                int64_t n_kb   = cols >> 7;
                int use_128    = (n_tokens >= 64) ? 1 : 0;
                int tmi        = (tok_off == 0) ? q4_sm90_x_tmap_idx(cols) : -1;
                PcBuffer xtmap = (tmi >= 0) ? (use_128 ? s->d_x_fp8_tmap128[tmi] : s->d_x_fp8_tmap32[tmi]) : 0;
                int has_w_tma  = (!W->is_swizzle64b && W->fp8_has_tma && W->fp8_tmap && xtmap) ? 1 : 0;
                int has_tma    = W->is_swizzle64b ? (xtmap != 0 ? 1 : 0) : has_w_tma;
                PcBuffer tmw   = has_w_tma ? W->fp8_tmap : s->d_grids;
                PcBuffer tmx   = has_tma   ? xtmap       : s->d_grids;
                int64_t rtiles = (rows + 63) >> 6;
                int64_t ttiles = use_128 ? ((n_tokens + 127) >> 7) : ((n_tokens + 31) >> 5);
                PcArg args[13] = {
                    a_int(rows), a_int(cols_arg), a_int(n_tokens), a_int(has_tma),
                    a_f32(scale_out), a_int(add_out),
                    a_view(tmw, 0, has_w_tma ? 32 : 1),
                    a_view(tmx, 0, has_tma   ? 32 : 1),
                    a_view(W->fp8_dev, 0, rows_pad * qwords),
                    a_view(W->fp8_scales, 0, rows * n_kb),
                    a_view(s->d_x_fp8, (uint64_t)(tok_off * qwords) * sizeof(uint32_t), (int64_t)n_tokens * qwords),
                    a_view(s->d_x_fp8_scales, (uint64_t)(tok_off * n_kb) * sizeof(float), (int64_t)n_tokens * n_kb),
                    a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
                };
                return q4_call(s, use_128 ? Q4K_SM90_FP8_GEMM_128 : Q4K_SM90_FP8_GEMM_32, rtiles * ttiles, 13, args);
            }
        } else {
            int64_t qwords = cols >> 2;
            int64_t n_kb   = cols >> 7;
            PcArg args[10] = {
                a_int(rows), a_int(cols_arg), a_int(n_tokens),
                a_f32(scale_out), a_int(add_out),
                a_view(W->fp8_dev, 0, rows_pad * qwords),
                a_view(W->fp8_scales, 0, rows * n_kb),
                a_view(s->d_always_one, 0, 1),
                a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
                a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
            };
            int64_t mma_grp = (rows <= 4096) ? ((rows + 7) >> 3) : ((rows <= 16384) ? ((rows + 15) >> 4) : ((rows + 63) >> 6));
            return q4_call(s, Q4K_SM90_FP8_GEMV_SMALL, mma_grp, 10, args);
        }
    }

    if (W->is_q8s == 1 && add_out == 0) {
        return q4_launch_proj_q8s(s, rows, cols, W->q8s_blk_off,
                                  s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                  d_x, x_byte_off, d_out, out_byte_off, n_tokens, scale_out);
    }

    if (W->qtype == QWEN4_GGML_BF16 && (cols & 255) == 0 && W->row_bytes == cols * 2 &&
        scale_out == 1.0f && add_out == 0 && s->cur_gate_ctrl == s->d_always_one) {
        return q4_launch_proj_bf16_buf(s, rows, cols, 0, W->dev, W->u16_count / 2,
                                       d_x, x_byte_off, d_out, out_byte_off, n_tokens);
    }

    if (s->use_mma_bf16 && n_tokens >= 48 && (cols & 31) == 0 && s->cur_gate_ctrl == s->d_always_one &&
        q4_qtype_mma_supported(W->qtype)) {
        int64_t x_u32_base = 0;
        if (q4_ensure_x_bf16(s, d_x, x_byte_off, cols, n_tokens, &x_u32_base) == 0) {
            int64_t rtiles = (rows + 31) >> 5;
            int64_t ttiles = (n_tokens + 63) >> 6;
            int64_t groups = rtiles * ttiles;
            uint64_t xb_off = (uint64_t)x_u32_base * sizeof(uint32_t);
            int64_t  xb_cnt = (int64_t)n_tokens * (cols >> 1);
            if (W->qtype == QWEN4_GGML_Q4_S4 && (cols & 255) == 0) {
                PcArg args[8] = {
                    a_int(rows), a_int(cols), a_int(n_tokens),
                    a_f32(scale_out), a_int(add_out),
                    a_view(W->dev, 0, (int64_t)(W->nbytes / 4)),
                    a_view(s->d_x_bf16, xb_off, xb_cnt),
                    a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
                };
                return q4_call(s, Q4K_MMA_BF16_Q4S4, groups, 8, args);
            }
            if ((W->row_bytes & 1) == 0 && (cols & 255) == 0 &&
                (W->qtype == QWEN4_GGML_Q4_K || W->qtype == QWEN4_GGML_Q6_K)) {
                Q4KId mk = (W->qtype == QWEN4_GGML_Q4_K) ? Q4K_MMA_BF16_Q4K : Q4K_MMA_BF16_Q6K;
                PcArg args[9] = {
                    a_int(rows), a_int(cols), a_int(n_tokens), a_int(W->row_bytes),
                    a_f32(scale_out), a_int(add_out),
                    a_view(W->dev, 0, W->u16_count),
                    a_view(s->d_x_bf16, xb_off, xb_cnt),
                    a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
                };
                return q4_call(s, mk, groups, 9, args);
            }
            if ((W->row_bytes & 1) == 0 && W->qtype == QWEN4_GGML_Q8_0) {
                PcArg args[9] = {
                    a_int(rows), a_int(cols), a_int(n_tokens), a_int(W->row_bytes),
                    a_f32(scale_out), a_int(add_out),
                    a_view(W->dev, 0, W->u16_count),
                    a_view(s->d_x_bf16, xb_off, xb_cnt),
                    a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
                };
                return q4_call(s, Q4K_MMA_BF16_Q8_0, groups, 9, args);
            }
            PcArg args[11] = {
                a_int(rows), a_int(cols), a_int(n_tokens), a_int((int64_t)W->qtype), a_int(W->row_bytes),
                a_f32(scale_out), a_int(add_out),
                a_view(W->dev, 0, W->u16_count),
                a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
                a_view(s->d_x_bf16, xb_off, xb_cnt),
                a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
            };
            return q4_call(s, Q4K_MMA_BF16_ANY, groups, 11, args);
        }
    }

    Q4KId dp_kid = q4_dp4a_kid_for_qtype(W->qtype);
    if (dp_kid != Q4K_COUNT && (cols & 255) == 0 && (W->row_bytes & 1) == 0) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, d_x, x_byte_off, cols, n_tokens, &x_blk_base) == 0) {
            return q4_launch_dp4a_with_q8(s, dp_kid, W, s->d_x_q8_qs, s->d_x_q8_dm, x_blk_base,
                                          d_out, out_byte_off, n_tokens, scale_out, add_out);
        }
    }

    int64_t grid_cnt = (int64_t)QWEN4_GRID_TOTAL_U32;

    if (n_tokens == 1) {
        if (rows <= 512) {
            PcArg args[10] = {
                a_int(rows), a_int(cols), a_int((int64_t)W->qtype), a_int(W->row_bytes),
                a_f32(scale_out), a_int(add_out),
                a_view(W->dev, 0, W->u16_count), a_view(s->d_grids, 0, grid_cnt),
                a_view(d_x, x_byte_off, cols), a_view(d_out, out_byte_off, rows)
            };
            return q4_call(s, Q4K_MMVQ_1R, rows, 10, args);
        } else {
            PcArg args[10] = {
                a_int(rows), a_int(cols), a_int((int64_t)W->qtype), a_int(W->row_bytes),
                a_f32(scale_out), a_int(add_out),
                a_view(W->dev, 0, W->u16_count), a_view(s->d_grids, 0, grid_cnt),
                a_view(d_x, x_byte_off, cols), a_view(d_out, out_byte_off, rows)
            };
            return q4_call(s, Q4K_MMVQ, (rows + 3) / 4, 10, args);
        }
    }

    if (rows <= 64 || (int64_t)n_tokens * rows <= 1024) {
        PcArg args[10] = {
            a_int(rows), a_int(cols), a_int((int64_t)W->qtype), a_int(W->row_bytes),
            a_f32(scale_out), a_int(add_out),
            a_view(W->dev, 0, W->u16_count), a_view(s->d_grids, 0, grid_cnt),
            a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
            a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
        };
        return q4_call(s, Q4K_MMVQ_1R, (int64_t)n_tokens * rows, 10, args);
    }

    int64_t rtiles = (rows + 3) / 4;
    int64_t ttiles = (n_tokens + 7) / 8;
    PcArg args[11] = {
        a_int(rows), a_int(cols), a_int(n_tokens), a_int((int64_t)W->qtype), a_int(W->row_bytes),
        a_f32(scale_out), a_int(add_out),
        a_view(W->dev, 0, W->u16_count), a_view(s->d_grids, 0, grid_cnt),
        a_view(d_x, x_byte_off, (int64_t)n_tokens * cols),
        a_view(d_out, out_byte_off, (int64_t)n_tokens * rows)
    };
    return q4_call(s, Q4K_MMVQ_NB8, rtiles * ttiles, 11, args);
}

static const Q4CudaLoraBind *find_cuda_2d_lora_bind(const Qwen4Session *s, const Q4GpuTensor *w) {
    if (!s || s->n_lora_binds <= 0 || !s->lora_binds || !s->d_lora_r || !w || !w->present) return NULL;
    const Q4CudaLoraBind *binds = (const Q4CudaLoraBind *)s->lora_binds;
    for (int i = 0; i < s->n_lora_binds; i++) {
        if ((binds[i].target == w || (size_t)((const char *)w - (const char *)s) == binds[i].target_off) && binds[i].ndims == 2) return &binds[i];
    }
    return NULL;
}

static int q4_launch_mm(Qwen4Session *s, const Q4GpuTensor *W, PcBuffer d_x, uint64_t x_byte_off,
                        PcBuffer d_out, uint64_t out_byte_off, int n_tokens, float scale_out, int add_out) {
    int rc = q4_launch_mm_raw(s, W, d_x, x_byte_off, d_out, out_byte_off, n_tokens, scale_out, add_out);
    if (rc != 0 || s->n_lora_binds <= 0 || s->lora_in_dispatch || !s->d_lora_r) return rc;

    const Q4CudaLoraBind *binds = (const Q4CudaLoraBind *)s->lora_binds;
    for (int i = 0; i < s->n_lora_binds; i++) {
        if ((binds[i].target == W || (size_t)((const char *)W - (const char *)s) == binds[i].target_off) && binds[i].ndims == 2) {
            s->lora_in_dispatch = 1;
            rc = q4_launch_mm_raw(s, &binds[i].w_a, d_x, x_byte_off, s->d_lora_r, 0, n_tokens, 1.0f, 0);
            if (rc == 0) {
                rc = q4_launch_mm_raw(s, &binds[i].w_b, s->d_lora_r, 0, d_out, out_byte_off, n_tokens, scale_out, 1);
            }
            s->lora_in_dispatch = 0;
            break;
        }
    }
    return rc;
}

static int q4_run_hc_mix(Qwen4Session *s, int n_tokens, PcBuffer d_res_in,
                         PcBuffer d_w_norm, const Q4GpuTensor *w_down_inj,
                         const Q4GpuTensor *w_down, const Q4GpuTensor *w_inj,
                         const Q4GpuTensor *w_up, int has_inject,
                         PcBuffer d_mixed_out, PcBuffer d_inj_out) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;
    int64_t lr     = hp->hc_lowrank;
    float   inv_hc = 1.0f / (float)hc;
    if (d_mixed_out == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
    if (d_mixed_out == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
    if (d_mixed_out == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
    if (d_mixed_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (d_mixed_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->d_hc_xn  == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
    if (s->d_hc_xn  == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
    if (s->d_hc_xn  == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
    if (s->d_hc_xn  == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_hc_xn  == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->d_hc_lo  == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
    if (s->d_hc_lo  == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
    if (s->d_hc_lo  == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
    if (s->d_hc_lo  == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_hc_lo  == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;

    PcArg anorm[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(d_res_in, 0, (int64_t)n_tokens * hc_dim),
        a_view(d_w_norm, 0, hc_dim),
        a_view(s->d_hc_xn, 0, (int64_t)n_tokens * hc_dim)
    };
    if (q4_call(s, Q4K_HC_NORM, (int64_t)n_tokens * hc, 6, anorm)) return 1;

    if (has_inject && w_down_inj && w_down_inj->present) {
        int64_t stride = lr + hc;
        float sc_dn = w_down_inj->pre_scaled_inv_hc ? 1.0f : inv_hc;
        if (q4_launch_mm(s, w_down_inj, s->d_hc_xn, 0, s->d_hc_down_buf, 0, n_tokens, sc_dn, 0)) return 1;
        int64_t tot = (int64_t)n_tokens * stride;
        PcArg asplit[8] = {
            a_int(tot), a_int(stride), a_int(lr), a_int(hc), a_int(1),
            a_view(s->d_hc_down_buf, 0, tot),
            a_view(s->d_hc_lo, 0, (int64_t)n_tokens * lr),
            a_view(d_inj_out, 0, (int64_t)n_tokens * hc)
        };
        if (q4_call(s, Q4K_HC_SILU_SPLIT, tot, 8, asplit)) return 1;
    } else {
        float sc_dn = (w_down && w_down->pre_scaled_inv_hc) ? 1.0f : inv_hc;
        if (q4_launch_mm(s, w_down, s->d_hc_xn, 0, s->d_hc_down_buf, 0, n_tokens, sc_dn, 0)) return 1;
        int64_t tot = (int64_t)n_tokens * lr;
        PcArg asplit[8] = {
            a_int(tot), a_int(lr), a_int(lr), a_int(hc), a_int(0),
            a_view(s->d_hc_down_buf, 0, tot),
            a_view(s->d_hc_lo, 0, tot),
            a_view(s->d_hc_inject, 0, (int64_t)n_tokens * hc)
        };
        if (q4_call(s, Q4K_HC_SILU_SPLIT, tot, 8, asplit)) return 1;
        if (has_inject && w_inj && w_inj->present) {
            float sc_inj = w_inj->pre_scaled_inv_hc ? 1.0f : inv_hc;
            if (q4_launch_mm(s, w_inj, s->d_hc_xn, 0, d_inj_out, 0, n_tokens, sc_inj, 0)) return 1;
        }
    }

    if (q4_launch_mm(s, w_up, s->d_hc_lo, 0, s->d_hc_gate, 0, n_tokens, 1.0f, 0)) return 1;

    int64_t mix_tot = (int64_t)n_tokens * n_embd;
    PcArg amix[6] = {
        a_int(mix_tot), a_int(n_embd), a_int(hc),
        a_view(s->d_hc_xn, 0, (int64_t)n_tokens * hc_dim),
        a_view(s->d_hc_gate, 0, (int64_t)n_tokens * hc_dim),
        a_view(d_mixed_out, 0, mix_tot)
    };
    Q4KId mix_kid = (w_up && w_up->is_q8s == 2) ? Q4K_HC_MIX_GATE_T : Q4K_HC_MIX_GATE;
    return q4_call(s, mix_kid, mix_tot, 6, amix);
}

static int q4_run_hc_combine(Qwen4Session *s, int n_tokens, PcBuffer d_res_in,
                             PcBuffer d_inj, PcBuffer d_block_out, PcBuffer d_res_out) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t tot    = (int64_t)n_tokens * hc * n_embd;
    PcArg acomb[7] = {
        a_int(tot), a_int(n_embd), a_int(hc),
        a_view(d_res_in, 0, tot),
        a_view(d_inj, 0, (int64_t)n_tokens * hc),
        a_view(d_block_out, 0, (int64_t)n_tokens * n_embd),
        a_view(d_res_out, 0, tot)
    };
    return q4_call(s, Q4K_HC_COMBINE, tot, 7, acomb);
}

static int q4_flush_pending_moe_combine(Qwen4Session *s) {
    if (!s || !s->pend_moe_comb.active) return 0;
    Q4PendMoeComb pm = s->pend_moe_comb;
    s->pend_moe_comb.active = 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd   = hp->n_embd;
    int64_t hc       = hp->hc_count;
    int64_t hc_dim   = hp->hc_dim;
    int64_t n_used   = hp->n_expert_used;
    int64_t max_act  = (int64_t)pm.n_tokens * n_used;
    int64_t comb_grp = (int64_t)pm.n_tokens * ((n_embd + 255) / 256);
    PcArg acomb[12] = {
        a_int(pm.n_tokens), a_int(n_embd), a_int(n_used), a_int(hc),
        a_int(pm.has_shexp), a_int(pm.scale_is_prob),
        a_view(s->d_moe_wts,      0, max_act),
        a_view(s->d_moe_slot_out, 0, max_act * n_embd),
        a_view(s->d_shexp_inpg,   0, pm.n_tokens),
        a_view(pm.d_sh_out ? pm.d_sh_out : s->d_shexp_out, pm.sh_boff, (int64_t)pm.n_tokens * n_embd),
        a_view(pm.d_inj_ffn,      0, (int64_t)pm.n_tokens * hc),
        a_view(pm.d_res_cur,      0, (int64_t)pm.n_tokens * hc_dim)
    };
    return q4_call(s, Q4K_MOE_HC_COMBINE, comb_grp, 12, acomb);
}

static int q4_run_hc_sublayer(Qwen4Session *s, int n_tokens,
                              int apply_prev_combine, PcBuffer d_prev_inj, PcBuffer d_prev_block_out,
                              PcBuffer *io_res_cur, PcBuffer *io_res_alt,
                              PcBuffer d_w_norm, const Q4GpuTensor *w_down_inj,
                              const Q4GpuTensor *w_down, const Q4GpuTensor *w_inj,
                              const Q4GpuTensor *w_up, int has_inject,
                              PcBuffer d_mixed_out, PcBuffer d_inj_out) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;
    int64_t lr     = hp->hc_lowrank;
    if (d_mixed_out == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
    if (d_mixed_out == s->x_bf16_ready_buf || (PcBuffer)((uintptr_t)d_mixed_out ^ 1ULL) == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
    if (d_mixed_out == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
    if (d_mixed_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (d_mixed_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->d_hc_xn  == s->x_bf16_ready_buf || (PcBuffer)((uintptr_t)s->d_hc_xn ^ 1ULL) == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
    if (s->d_hc_xn  == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
    if (s->d_hc_xn  == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_hc_xn  == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;

    int merged_q8s = (has_inject && w_down_inj && w_down_inj->present && w_down_inj->is_q8s) ? 1 : 0;
    int split_q8s  = (!merged_q8s && w_down && w_down->present && w_down->is_q8s &&
                      (!has_inject || !w_inj || !w_inj->present || w_inj->is_q8s)) ? 1 : 0;

    const int has_hc_lora = (s->n_lora_binds > 0 &&
                             ((w_down_inj && find_cuda_2d_lora_bind(s, w_down_inj) != NULL) ||
                              (w_down     && find_cuda_2d_lora_bind(s, w_down) != NULL) ||
                              (w_inj      && find_cuda_2d_lora_bind(s, w_inj) != NULL) ||
                              (w_up       && find_cuda_2d_lora_bind(s, w_up) != NULL)));

    if (!has_hc_lora && w_up && w_up->present && w_up->is_q8s && (merged_q8s || split_q8s) && hc == 4 && lr == 256 && (hc_dim & 31) == 0) {
        PcBuffer res_cur = *io_res_cur;
        int64_t xn_blks = (int64_t)n_tokens * (hc_dim >> 5);
        int use_mma_hc = (s->use_mma_bf16 && n_tokens > 128 && s->cur_gate_ctrl == s->d_always_one) ? 1 : 0;
        int mma_preq8  = (use_mma_hc && n_embd == 2048 && (int64_t)n_tokens * (hc_dim >> 1) <= (int64_t)s->max_batch * 8192LL) ? 1 : 0;
        int fused_quant = mma_preq8 ? 2 : ((!use_mma_hc && n_embd == 2048) ? 1 : 0);
        PcBuffer xn_q_buf = mma_preq8 ? s->d_x_bf16 : s->d_xn_q8_qs;
        PcBuffer xn_d_buf = mma_preq8 ? s->d_x_bf16 : s->d_xn_q8_dm;
        uint64_t xn_d_off = mma_preq8 ? ((uint64_t)(xn_blks * 8LL) * sizeof(uint32_t)) : 0ULL;
        PcBuffer gctrl = s->cur_gate_ctrl ? s->cur_gate_ctrl : s->d_always_one;

        if (n_tokens == 1 && !use_mma_hc && n_embd == 2048 && w_up->is_q8s == 2 &&
            s->coop_ctas_sub >= 32 && s->d_coop_sync && s->cur_gate_ctrl == s->d_always_one &&
            !s->pend_moe_comb.active && !s->dflash_ready && !s->mtp_loaded) {
            int sp_inj = (!merged_q8s && has_inject && w_inj && w_inj->present && w_inj->is_q8s) ? 1 : 0;
            int64_t d_boff = merged_q8s ? w_down_inj->q8s_blk_off : w_down->q8s_blk_off;
            int64_t i_boff = sp_inj ? w_inj->q8s_blk_off : 0;
            int64_t d_rows = merged_q8s ? (lr + hc) : lr;
            int64_t out_blks_c = n_embd >> 5;
            PcBuffer inj_in_c  = apply_prev_combine ? d_prev_inj       : s->d_hc_inject;
            PcBuffer blk_in_c  = apply_prev_combine ? d_prev_block_out : s->d_sub_out;
            PcBuffer inj_out_c = d_inj_out ? d_inj_out : s->d_hc_inject;
            PcArg acoop[26] = {
                a_int(s->coop_ctas_sub), a_int(apply_prev_combine ? 1 : 0), a_int(has_inject ? 1 : 0),
                a_int(merged_q8s), a_int(sp_inj), a_int(1),
                a_int(d_boff), a_int(i_boff), a_int(w_up->q8s_blk_off), a_f32(hp->rms_eps),
                a_view(s->d_coop_sync,   0, 16),
                a_view(inj_in_c,         0, hc),
                a_view(blk_in_c,         0, n_embd),
                a_view(res_cur,          0, hc_dim),
                a_view(d_w_norm,         0, hc_dim),
                a_view(s->d_hc_xn,       0, hc_dim),
                a_view(s->d_xn_q8_qs,    0, xn_blks * 8),
                a_view(s->d_xn_q8_dm,    0, xn_blks),
                a_view(s->d_hc_q8s_qs,   0, s->hc_q8s_blocks * 8),
                a_view(s->d_hc_q8s_ds,   0, s->hc_q8s_blocks),
                a_view(s->d_hc_down_buf, 0, d_rows),
                a_view(s->d_hc_lo,       0, hc),
                a_view(inj_out_c,        0, hc),
                a_view(d_mixed_out,      0, n_embd),
                a_view(s->d_x_q8_qs,     0, out_blks_c * 8),
                a_view(s->d_x_q8_dm,     0, out_blks_c)
            };
            if (q4_call_coop(s, Q4K_HC_SUBLAYER_COOP_1, 26, acoop) == 0) {
                if (d_mixed_out == s->x_bf16_ready_buf)  s->x_bf16_ready_buf  = 0;
                if (d_mixed_out == s->x_fp8_ready_buf)   s->x_fp8_ready_buf   = 0;
                if (d_mixed_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
                if (d_mixed_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
                s->x_q8_ready_buf  = d_mixed_out;
                s->x_q8_ready_off  = 0;
                s->x_q8_ready_ntok = 1;
                s->x_q8_ready_cols = n_embd;
                return 0;
            }
            s->error[0] = '\0';
        }

        if (n_tokens >= 32 && !use_mma_hc && n_embd == 2048 && w_up->is_q8s == 2 &&
            s->cur_gate_ctrl == s->d_always_one && !s->pend_moe_comb.active) {
            int sp_inj = (!merged_q8s && has_inject && w_inj && w_inj->present && w_inj->is_q8s) ? 1 : 0;
            int64_t d_boff = merged_q8s ? w_down_inj->q8s_blk_off : w_down->q8s_blk_off;
            int64_t i_boff = sp_inj ? w_inj->q8s_blk_off : 0;
            int q_mode = 1;
            PcBuffer xq_buf = s->d_x_q8_qs, xd_buf = s->d_x_q8_dm;
            int64_t xq_cnt = (int64_t)n_tokens * 512, xd_cnt = (int64_t)n_tokens * 64;
            if (n_tokens >= Q4_VERIFY_SLOTS + 1 && s->use_sm90_fp8 && s->d_x_fp8 && s->d_x_fp8_scales) {
                q_mode = 10; xq_buf = s->d_x_fp8; xd_buf = s->d_x_fp8_scales;
                xq_cnt = (int64_t)n_tokens * 512; xd_cnt = (int64_t)n_tokens * 16;
            } else if (n_tokens >= Q4_VERIFY_SLOTS + 1 && s->use_sm120_nvfp4 && s->d_x_mxfp8 && s->d_x_mxfp8_scales) {
                q_mode = 11; xq_buf = s->d_x_mxfp8; xd_buf = s->d_x_mxfp8_scales;
                xq_cnt = (int64_t)n_tokens * 512; xd_cnt = (int64_t)n_tokens * 16;
            }
            PcBuffer inj_in_b  = apply_prev_combine ? d_prev_inj       : s->d_hc_inject;
            PcBuffer blk_in_b  = apply_prev_combine ? d_prev_block_out : s->d_sub_out;
            PcBuffer inj_out_b = d_inj_out ? d_inj_out : s->d_hc_inject;
            PcArg abatch[26] = {
                a_int(-n_tokens), a_int(apply_prev_combine ? 1 : 0), a_int(has_inject ? 1 : 0),
                a_int(merged_q8s), a_int(sp_inj), a_int(q_mode),
                a_int(d_boff), a_int(i_boff), a_int(w_up->q8s_blk_off), a_f32(hp->rms_eps),
                a_view(s->d_always_one,  0, 1),
                a_view(inj_in_b,         0, (int64_t)n_tokens * hc),
                a_view(blk_in_b,         0, (int64_t)n_tokens * n_embd),
                a_view(res_cur,          0, (int64_t)n_tokens * hc_dim),
                a_view(d_w_norm,         0, hc_dim),
                a_view(s->d_hc_xn,       0, (int64_t)n_tokens * hc_dim),
                a_view(s->d_xn_q8_qs,    0, 8),
                a_view(s->d_xn_q8_dm,    0, 1),
                a_view(s->d_hc_q8s_qs,   0, s->hc_q8s_blocks * 8),
                a_view(s->d_hc_q8s_ds,   0, s->hc_q8s_blocks),
                a_view(s->d_hc_down_buf, 0, 1),
                a_view(s->d_hc_lo,       0, 1),
                a_view(inj_out_b,        0, (int64_t)n_tokens * hc),
                a_view(d_mixed_out,      0, (int64_t)n_tokens * n_embd),
                a_view(xq_buf,           0, xq_cnt),
                a_view(xd_buf,           0, xd_cnt)
            };
            if (q4_call(s, Q4K_HC_SUBLAYER_COOP_1, n_tokens, 26, abatch)) return 1;
            if (d_mixed_out == s->x_q8_ready_buf)    s->x_q8_ready_buf    = 0;
            if (d_mixed_out == s->x_bf16_ready_buf)  s->x_bf16_ready_buf  = 0;
            if (d_mixed_out == s->x_fp8_ready_buf)   s->x_fp8_ready_buf   = 0;
            if (d_mixed_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
            if (d_mixed_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
            if (q_mode == 1) {
                s->x_q8_ready_buf = d_mixed_out; s->x_q8_ready_off = 0;
                s->x_q8_ready_ntok = n_tokens;   s->x_q8_ready_cols = n_embd;
            } else if (q_mode == 10) {
                s->x_fp8_ready_buf = d_mixed_out; s->x_fp8_ready_off = 0;
                s->x_fp8_ready_ntok = n_tokens;   s->x_fp8_ready_cols = n_embd;
            } else if (q_mode == 11) {
                s->x_mxfp8_ready_buf = d_mixed_out; s->x_mxfp8_ready_off = 0;
                s->x_mxfp8_ready_ntok = n_tokens;   s->x_mxfp8_ready_cols = n_embd;
            }
            return 0;
        }

        int can_fused_moe_norm_down = (!use_mma_hc && n_embd == 2048 && n_tokens <= 8 &&
                                       !(s->is_safetensors_bundle && (s->use_sm90_fp8 || s->use_sm120_nvfp4)) &&
                                       s->pend_moe_comb.active && !apply_prev_combine &&
                                       s->pend_moe_comb.n_tokens == n_tokens &&
                                       (merged_q8s || (!has_inject && w_down && w_down->present && w_down->is_q8s && w_down->rows == lr))) ? 1 : 0;
        int64_t in_stride = merged_q8s ? (lr + hc) : lr;
        int split_inject_flag = 0;

        if (can_fused_moe_norm_down) {
            const Q4GpuTensor *wd = merged_q8s ? w_down_inj : w_down;
            int64_t rg = (in_stride + 3) / 4;
            Q4PendMoeComb pm = s->pend_moe_comb;
            s->pend_moe_comb.active = 0;
            int64_t n_used  = hp->n_expert_used;
            int64_t max_act = (int64_t)n_tokens * n_used;
            PcBuffer res_out = *io_res_alt;
            PcBuffer ring_v  = (pm.save_ring_hc && s->d_ring_trunk_hc) ? s->d_ring_trunk_hc : res_out;
            int64_t  ring_c  = (pm.save_ring_hc && s->d_ring_trunk_hc) ? ((int64_t)Q4_VERIFY_SLOTS * hc_dim) : ((int64_t)n_tokens * hc_dim);
            PcArg amnd[22] = {
                a_int(n_tokens), a_int(n_used), a_int(in_stride),
                a_int(pm.has_shexp), a_int(pm.scale_is_prob), a_int(pm.save_ring_hc),
                a_int(wd->q8s_blk_off), a_f32(hp->rms_eps),
                a_view(gctrl,            0, 1),
                a_view(s->d_moe_wts,      0, max_act),
                a_view(s->d_moe_slot_out, 0, max_act * n_embd),
                a_view(s->d_shexp_inpg,   0, n_tokens),
                a_view(pm.d_sh_out ? pm.d_sh_out : s->d_shexp_out, pm.sh_boff, (int64_t)n_tokens * n_embd),
                a_view(pm.d_inj_ffn,      0, (int64_t)n_tokens * hc),
                a_view(res_cur,           0, (int64_t)n_tokens * hc_dim),
                a_view(res_out,           0, (int64_t)n_tokens * hc_dim),
                a_view(ring_v,            0, ring_c),
                a_view(d_w_norm,          0, hc_dim),
                a_view(s->d_hc_xn,        0, (int64_t)n_tokens * hc_dim),
                a_view(s->d_hc_q8s_qs,    0, s->hc_q8s_blocks * 8),
                a_view(s->d_hc_q8s_ds,    0, s->hc_q8s_blocks),
                a_view(s->d_hc_down_buf,  0, (int64_t)n_tokens * in_stride)
            };
            if (q4_call(s, Q4K_MOE_HC_COMBINE_NORM_DOWN_Q8S, (int64_t)n_tokens * rg, 22, amnd)) return 1;
            *io_res_cur = res_out;
            *io_res_alt = res_cur;
        } else {
            if (s->pend_moe_comb.active && !apply_prev_combine && s->pend_moe_comb.n_tokens == n_tokens) {
                Q4PendMoeComb pm = s->pend_moe_comb;
                s->pend_moe_comb.active = 0;
                int64_t n_used  = hp->n_expert_used;
                int64_t max_act = (int64_t)n_tokens * n_used;
                PcBuffer ring_v = (pm.save_ring_hc && s->d_ring_trunk_hc) ? s->d_ring_trunk_hc : res_cur;
                int64_t  ring_c = (pm.save_ring_hc && s->d_ring_trunk_hc) ? ((int64_t)Q4_VERIFY_SLOTS * hc_dim) : ((int64_t)n_tokens * hc_dim);
                int fast_tok_comb = (n_embd == 2048 && hc == 4 && n_used == 8 && n_tokens >= 1 && s->cur_gate_ctrl == s->d_always_one) ? 1 : 0;
                PcArg amn[20] = {
                    a_int(fast_tok_comb ? -n_tokens : n_tokens), a_int(n_embd), a_int(n_used), a_int(hc),
                    a_int(pm.has_shexp), a_int(pm.scale_is_prob), a_int(pm.save_ring_hc), a_int(fused_quant), a_f32(hp->rms_eps),
                    a_view(s->d_moe_wts,      0, max_act),
                    a_view(s->d_moe_slot_out, 0, max_act * n_embd),
                    a_view(s->d_shexp_inpg,   0, n_tokens),
                    a_view(pm.d_sh_out ? pm.d_sh_out : s->d_shexp_out, pm.sh_boff, (int64_t)n_tokens * n_embd),
                    a_view(pm.d_inj_ffn,      0, (int64_t)n_tokens * hc),
                    a_view(res_cur,           0, (int64_t)n_tokens * hc_dim),
                    a_view(ring_v,            0, ring_c),
                    a_view(d_w_norm,          0, hc_dim),
                    a_view(s->d_hc_xn,        0, (int64_t)n_tokens * hc_dim),
                    a_view(xn_q_buf,          0, xn_blks * 8),
                    a_view(xn_d_buf,          xn_d_off, xn_blks)
                };
                if (q4_call(s, Q4K_MOE_HC_COMBINE_NORM, fast_tok_comb ? (int64_t)n_tokens : ((int64_t)n_tokens * hc), 20, amn)) return 1;
            } else {
                if (s->pend_moe_comb.active && q4_flush_pending_moe_combine(s)) return 1;
                PcBuffer inj_in = apply_prev_combine ? d_prev_inj       : s->d_hc_inject;
                PcBuffer blk_in = apply_prev_combine ? d_prev_block_out : s->d_sub_out;
                if (n_embd == 2048) {
                    PcArg an512[14] = {
                        a_int(n_tokens), a_int(n_embd), a_int(hc), a_int(apply_prev_combine ? 1 : 0),
                        a_int(fused_quant), a_f32(hp->rms_eps),
                        a_view(gctrl,         0, 1),
                        a_view(inj_in,        0, (int64_t)n_tokens * hc),
                        a_view(blk_in,        0, (int64_t)n_tokens * n_embd),
                        a_view(res_cur,       0, (int64_t)n_tokens * hc_dim),
                        a_view(d_w_norm,      0, hc_dim),
                        a_view(s->d_hc_xn,    0, (int64_t)n_tokens * hc_dim),
                        a_view(xn_q_buf,      0, xn_blks * 8),
                        a_view(xn_d_buf,      xn_d_off, xn_blks)
                    };
                    if (q4_call(s, Q4K_HC_NORM_Q8_512, (int64_t)n_tokens * hc, 14, an512)) return 1;
                } else {
                    PcArg anorm[13] = {
                        a_int(n_tokens), a_int(n_embd), a_int(hc), a_int(apply_prev_combine ? 1 : 0),
                        a_int(fused_quant), a_f32(hp->rms_eps),
                        a_view(inj_in,        0, (int64_t)n_tokens * hc),
                        a_view(blk_in,        0, (int64_t)n_tokens * n_embd),
                        a_view(res_cur,       0, (int64_t)n_tokens * hc_dim),
                        a_view(d_w_norm,      0, hc_dim),
                        a_view(s->d_hc_xn,    0, (int64_t)n_tokens * hc_dim),
                        a_view(s->d_xn_q8_qs, 0, xn_blks * 8),
                        a_view(s->d_xn_q8_dm, 0, xn_blks)
                    };
                    if (q4_call(s, Q4K_HC_COMBINE_NORM_Q8, (int64_t)n_tokens * hc, 13, anorm)) return 1;
                }
            }
            if (mma_preq8) {
                s->x_bf16_ready_buf  = (PcBuffer)((uintptr_t)s->d_hc_xn ^ 1ULL);
                s->x_bf16_ready_off  = 0;
                s->x_bf16_ready_ntok = n_tokens;
                s->x_bf16_ready_cols = hc_dim;
            } else if (!use_mma_hc && !fused_quant) {
                if (q4_quantize_q8_into(s, s->d_hc_xn, 0, hc_dim, n_tokens, s->d_xn_q8_qs, s->d_xn_q8_dm)) return 1;
            }

            if (use_mma_hc && w_up->is_q8s == 2 && n_embd == 2048) {
                int sp_inj = 0;
                if (merged_q8s) {
                    in_stride = lr + hc;
                    if (q4_launch_proj_q8s(s, in_stride, hc_dim, w_down_inj->q8s_blk_off,
                                           s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                           s->d_hc_xn, 0, s->d_hc_down_buf, 0, n_tokens, 1.0f)) return 1;
                } else {
                    in_stride = lr;
                    if (q4_launch_proj_q8s(s, lr, hc_dim, w_down->q8s_blk_off,
                                           s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                           s->d_hc_xn, 0, s->d_hc_down_buf, 0, n_tokens, 1.0f)) return 1;
                    if (has_inject && w_inj && w_inj->present) {
                        sp_inj = 1;
                        if (q4_launch_proj_q8s(s, hc, hc_dim, w_inj->q8s_blk_off,
                                               s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                               s->d_hc_xn, 0, s->d_hc_lo, 0, n_tokens, 1.0f)) return 1;
                    }
                }
                int q_mode = 0;
                PcBuffer xq_b = s->d_x_q8_qs, xd_b = s->d_x_q8_dm;
                int64_t xq_c = 1, xd_c = 1;
                if (s->use_sm90_fp8 && s->d_x_fp8 && s->d_x_fp8_scales) {
                    q_mode = 10; xq_b = s->d_x_fp8; xd_b = s->d_x_fp8_scales;
                    xq_c = (int64_t)n_tokens * 512; xd_c = (int64_t)n_tokens * 16;
                } else if (s->use_sm120_nvfp4 && s->d_x_mxfp8 && s->d_x_mxfp8_scales) {
                    q_mode = 11; xq_b = s->d_x_mxfp8; xd_b = s->d_x_mxfp8_scales;
                    xq_c = (int64_t)n_tokens * 512; xd_c = (int64_t)n_tokens * 16;
                }
                PcBuffer inj_o = d_inj_out ? d_inj_out : s->d_hc_inject;
                int64_t up_ctas = 16LL * ((n_tokens + 31) >> 5);
                PcArg aupm[15] = {
                    a_int(-n_tokens), a_int(has_inject ? 1 : 0), a_int(sp_inj),
                    a_int(q_mode | (mma_preq8 ? 64 : 0)), a_int(w_up->q8s_blk_off),
                    a_view(gctrl,            0, 1),
                    a_view(s->d_hc_down_buf, 0, (int64_t)n_tokens * in_stride),
                    a_view(s->d_hc_lo,       0, sp_inj ? ((int64_t)n_tokens * hc) : 1),
                    a_view(s->d_hc_q8s_qs,   0, s->hc_q8s_blocks * 8),
                    a_view(s->d_hc_q8s_ds,   0, s->hc_q8s_blocks),
                    a_view(s->d_hc_xn,       0, (int64_t)n_tokens * hc_dim),
                    a_view(inj_o,            0, (int64_t)n_tokens * hc),
                    a_view(d_mixed_out,      0, (int64_t)n_tokens * n_embd),
                    a_view(xq_b,             0, xq_c),
                    a_view(xd_b,             0, xd_c)
                };
                if (q4_call(s, Q4K_HC_UP_MIX_T_128, up_ctas, 15, aupm)) return 1;
                if (q_mode == 10) {
                    s->x_fp8_ready_buf = d_mixed_out; s->x_fp8_ready_off = 0;
                    s->x_fp8_ready_ntok = n_tokens;   s->x_fp8_ready_cols = n_embd;
                } else if (q_mode == 11) {
                    s->x_mxfp8_ready_buf = d_mixed_out; s->x_mxfp8_ready_off = 0;
                    s->x_mxfp8_ready_ntok = n_tokens;   s->x_mxfp8_ready_cols = n_embd;
                } else if ((n_embd & 31) == 0 && !s->is_safetensors_bundle) {
                    if (q4_ensure_x_bf16(s, d_mixed_out, 0, n_embd, n_tokens, NULL)) return 1;
                }
                return 0;
            } else if (use_mma_hc) {
                float inv_hc = 1.0f / (float)hc;
                if (s->d_hc_lo == s->x_bf16_ready_buf || (PcBuffer)((uintptr_t)s->d_hc_lo ^ 1ULL) == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
                if (s->d_hc_lo == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
                if (s->d_hc_lo == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
                if (s->d_hc_lo == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
                if (s->d_hc_lo == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
                if (merged_q8s) {
                    in_stride = lr + hc;
                    if (q4_launch_proj_q8s(s, in_stride, hc_dim, w_down_inj->q8s_blk_off,
                                           s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                           s->d_hc_xn, 0, s->d_hc_down_buf, 0, n_tokens, inv_hc)) return 1;
                    int64_t tot = (int64_t)n_tokens * in_stride;
                    PcArg asplit[8] = {
                        a_int(tot), a_int(in_stride), a_int(lr), a_int(hc), a_int(has_inject ? 1 : 0),
                        a_view(s->d_hc_down_buf, 0, tot),
                        a_view(s->d_hc_lo, 0, (int64_t)n_tokens * lr),
                        a_view(d_inj_out, 0, (int64_t)n_tokens * hc)
                    };
                    if (q4_call(s, Q4K_HC_SILU_SPLIT, tot, 8, asplit)) return 1;
                } else {
                    in_stride = lr;
                    if (q4_launch_proj_q8s(s, lr, hc_dim, w_down->q8s_blk_off,
                                           s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                           s->d_hc_xn, 0, s->d_hc_down_buf, 0, n_tokens, inv_hc)) return 1;
                    int64_t tot = (int64_t)n_tokens * lr;
                    PcArg asplit[8] = {
                        a_int(tot), a_int(lr), a_int(lr), a_int(hc), a_int(0),
                        a_view(s->d_hc_down_buf, 0, tot),
                        a_view(s->d_hc_lo, 0, tot),
                        a_view(s->d_hc_inject, 0, (int64_t)n_tokens * hc)
                    };
                    if (q4_call(s, Q4K_HC_SILU_SPLIT, tot, 8, asplit)) return 1;
                    if (has_inject && w_inj && w_inj->present) {
                        if (q4_launch_proj_q8s(s, hc, hc_dim, w_inj->q8s_blk_off,
                                               s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                               s->d_hc_xn, 0, d_inj_out, 0, n_tokens, inv_hc)) return 1;
                    }
                }
                if (q4_launch_proj_q8s(s, hc_dim, lr, w_up->q8s_blk_off,
                                       s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                       s->d_hc_lo, 0, s->d_hc_gate, 0, n_tokens, 1.0f)) return 1;
                int64_t mix_tot = (int64_t)n_tokens * n_embd;
                PcArg amix[6] = {
                    a_int(mix_tot), a_int(n_embd), a_int(hc),
                    a_view(s->d_hc_xn, 0, (int64_t)n_tokens * hc_dim),
                    a_view(s->d_hc_gate, 0, (int64_t)n_tokens * hc_dim),
                    a_view(d_mixed_out, 0, mix_tot)
                };
                Q4KId mix_kid = (w_up->is_q8s == 2) ? Q4K_HC_MIX_GATE_T : Q4K_HC_MIX_GATE;
                if (q4_call(s, mix_kid, mix_tot, 6, amix)) return 1;
                if ((n_embd & 31) == 0 && !(s->is_safetensors_bundle && (s->use_sm90_fp8 || s->use_sm120_nvfp4))) {
                    if (q4_ensure_x_bf16(s, d_mixed_out, 0, n_embd, n_tokens, NULL)) return 1;
                }
                return 0;
            } else if (merged_q8s) {
                in_stride = lr + hc;
                if (q4_launch_proj_q8s_q8(s, in_stride, hc_dim, w_down_inj->q8s_blk_off,
                                          s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                          s->d_xn_q8_qs, s->d_xn_q8_dm, 0,
                                          s->d_hc_down_buf, 0, n_tokens)) return 1;
            } else {
                in_stride = lr;
                if (q4_launch_proj_q8s_q8(s, lr, hc_dim, w_down->q8s_blk_off,
                                          s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                          s->d_xn_q8_qs, s->d_xn_q8_dm, 0,
                                          s->d_hc_down_buf, 0, n_tokens)) return 1;
                if (has_inject && w_inj && w_inj->present) {
                    split_inject_flag = 1;
                    if (q4_launch_proj_q8s_q8(s, hc, hc_dim, w_inj->q8s_blk_off,
                                              s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                              s->d_xn_q8_qs, s->d_xn_q8_dm, 0,
                                              s->d_hc_lo, 0, n_tokens)) return 1;
                }
            }
        }

        int64_t up_groups = (n_embd + 31) / 32;
        int64_t t8_groups = (n_tokens + 7) / 8;
        int do_up_q8 = (!use_mma_hc && (n_embd & 31) == 0) ? 1 : 0;
        int64_t out_blks = do_up_q8 ? ((int64_t)n_tokens * (n_embd >> 5)) : 1;
        if (n_tokens == 1 && !s->dflash_ready && !s->mtp_loaded && w_up->is_q8s == 2 && n_embd == 2048) {
            PcArg aup128[15] = {
                a_int(n_embd), a_int(has_inject ? 1 : 0), a_int(split_inject_flag),
                a_int(do_up_q8), a_int(w_up->q8s_blk_off),
                a_view(gctrl,            0, 1),
                a_view(s->d_hc_down_buf, 0, in_stride),
                a_view(s->d_hc_lo,       0, hc),
                a_view(s->d_hc_q8s_qs,   0, s->hc_q8s_blocks * 8),
                a_view(s->d_hc_q8s_ds,   0, s->hc_q8s_blocks),
                a_view(s->d_hc_xn,       0, hc_dim),
                a_view(d_inj_out,        0, hc),
                a_view(d_mixed_out,      0, n_embd),
                a_view(s->d_x_q8_qs,     0, out_blks * 8),
                a_view(s->d_x_q8_dm,     0, out_blks)
            };
            if (q4_call(s, Q4K_HC_UP_MIX_T_128, up_groups, 15, aup128)) return 1;
        } else if (n_tokens >= 1 && n_tokens <= 32 && w_up->is_q8s == 2 && n_embd == 2048 && s->cur_gate_ctrl == s->d_always_one) {
            PcBuffer inj_o = d_inj_out ? d_inj_out : s->d_hc_inject;
            PcArg aupb[15] = {
                a_int(-n_tokens), a_int(has_inject ? 1 : 0), a_int(split_inject_flag),
                a_int(do_up_q8), a_int(w_up->q8s_blk_off),
                a_view(gctrl,            0, 1),
                a_view(s->d_hc_down_buf, 0, (int64_t)n_tokens * in_stride),
                a_view(s->d_hc_lo,       0, split_inject_flag ? ((int64_t)n_tokens * hc) : 1),
                a_view(s->d_hc_q8s_qs,   0, s->hc_q8s_blocks * 8),
                a_view(s->d_hc_q8s_ds,   0, s->hc_q8s_blocks),
                a_view(s->d_hc_xn,       0, (int64_t)n_tokens * hc_dim),
                a_view(inj_o,            0, (int64_t)n_tokens * hc),
                a_view(d_mixed_out,      0, (int64_t)n_tokens * n_embd),
                a_view(s->d_x_q8_qs,     0, out_blks * 8),
                a_view(s->d_x_q8_dm,     0, out_blks)
            };
            if (q4_call(s, Q4K_HC_UP_MIX_T_128, 64LL * ((n_tokens + 1) >> 1), 15, aupb)) return 1;
        } else if (n_tokens == 1 && !s->dflash_ready && !s->mtp_loaded && w_up->is_q8s == 2) {
            PcArg aup1[16] = {
                a_int(n_embd), a_int(in_stride),
                a_int(has_inject ? 1 : 0), a_int(split_inject_flag), a_int(do_up_q8), a_int(w_up->q8s_blk_off),
                a_view(gctrl,            0, 1),
                a_view(s->d_hc_down_buf, 0, in_stride),
                a_view(s->d_hc_lo,       0, hc),
                a_view(s->d_hc_q8s_qs,   0, s->hc_q8s_blocks * 8),
                a_view(s->d_hc_q8s_ds,   0, s->hc_q8s_blocks),
                a_view(s->d_hc_xn,       0, hc_dim),
                a_view(d_inj_out,        0, hc),
                a_view(d_mixed_out,      0, n_embd),
                a_view(s->d_x_q8_qs,     0, out_blks * 8),
                a_view(s->d_x_q8_dm,     0, out_blks)
            };
            if (q4_call(s, Q4K_HC_UP_MIX_T_1, up_groups, 16, aup1)) return 1;
        } else {
            Q4KId up_kid = (w_up->is_q8s == 2) ? Q4K_HC_UP_MIX_T_DP4A : Q4K_HC_UP_MIX_DP4A;
            int64_t t_up_groups = (up_kid == Q4K_HC_UP_MIX_T_DP4A) ? ((n_tokens + 1) / 2) : t8_groups;
            PcArg aup[17] = {
                a_int(n_tokens), a_int(n_embd), a_int(in_stride),
                a_int(has_inject ? 1 : 0), a_int(split_inject_flag), a_int(do_up_q8), a_int(w_up->q8s_blk_off),
                a_view(gctrl,            0, 1),
                a_view(s->d_hc_down_buf, 0, (int64_t)n_tokens * in_stride),
                a_view(s->d_hc_lo,       0, (int64_t)n_tokens * hc),
                a_view(s->d_hc_q8s_qs,   0, s->hc_q8s_blocks * 8),
                a_view(s->d_hc_q8s_ds,   0, s->hc_q8s_blocks),
                a_view(s->d_hc_xn,       0, (int64_t)n_tokens * hc_dim),
                a_view(d_inj_out,        0, (int64_t)n_tokens * hc),
                a_view(d_mixed_out,      0, (int64_t)n_tokens * n_embd),
                a_view(s->d_x_q8_qs,     0, out_blks * 8),
                a_view(s->d_x_q8_dm,     0, out_blks)
            };
            if (q4_call(s, up_kid, up_groups * t_up_groups, 17, aup)) return 1;
        }
        if (do_up_q8) {
            s->x_q8_ready_buf  = d_mixed_out;
            s->x_q8_ready_off  = 0;
            s->x_q8_ready_ntok = n_tokens;
            s->x_q8_ready_cols = n_embd;
        } else if ((n_embd & 31) == 0 && use_mma_hc) {
            if (q4_ensure_x_bf16(s, d_mixed_out, 0, n_embd, n_tokens, NULL)) return 1;
        }
        return 0;
    }

    if (s->pend_moe_comb.active && q4_flush_pending_moe_combine(s)) return 1;
    if (apply_prev_combine) {
        if (q4_run_hc_combine(s, n_tokens, *io_res_cur, d_prev_inj, d_prev_block_out, *io_res_alt)) return 1;
        PcBuffer sw = *io_res_cur;
        *io_res_cur = *io_res_alt;
        *io_res_alt = sw;
    }
    int rc = q4_run_hc_mix(s, n_tokens, *io_res_cur, d_w_norm, w_down_inj, w_down, w_inj,
                           w_up, has_inject, d_mixed_out, d_inj_out);
    if (!rc && !s->is_safetensors_bundle && (n_embd & 31) == 0) {
        rc = q4_ensure_x_q8(s, d_mixed_out, 0, n_embd, n_tokens, NULL);
    }
    return rc;
}

static int q4_run_ple_block(Qwen4Session *s, const Q4CudaLayer *L, int n_tokens,
                            int save_ring, PcBuffer d_res_in, PcBuffer d_res_out) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;

    if (q4_launch_mm(s, &L->ple_key, s->d_ple_emb, 0, s->d_ple_key_raw, 0, n_tokens, 1.0f, 0)) return 1;
    if (q4_launch_mm(s, &L->ple_value, s->d_ple_emb, 0, s->d_ple_val, 0, n_tokens, 1.0f, 0)) return 1;

    PcArg akn[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(s->d_ple_key_raw, 0, (int64_t)n_tokens * hc_dim),
        a_view(L->ple_norm_key, 0, hc_dim),
        a_view(s->d_ple_key_norm, 0, (int64_t)n_tokens * hc_dim)
    };
    PcArg aqn[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(d_res_in, 0, (int64_t)n_tokens * hc_dim),
        a_view(L->ple_norm_query, 0, hc_dim),
        a_view(s->d_ple_q_norm, 0, (int64_t)n_tokens * hc_dim)
    };
    if (q4_call(s, Q4K_HC_NORM, (int64_t)n_tokens * hc, 6, akn)) return 1;
    if (q4_call(s, Q4K_HC_NORM, (int64_t)n_tokens * hc, 6, aqn)) return 1;

    PcArg agate[6] = {
        a_int(n_embd), a_int(hc),
        a_view(s->d_ple_key_norm, 0, (int64_t)n_tokens * hc_dim),
        a_view(s->d_ple_q_norm, 0, (int64_t)n_tokens * hc_dim),
        a_view(s->d_ple_val, 0, (int64_t)n_tokens * n_embd),
        a_view(s->d_ple_gated, 0, (int64_t)n_tokens * hc_dim)
    };
    if (q4_call(s, Q4K_PLE_GATE, (int64_t)n_tokens * hc, 6, agate)) return 1;

    PcArg acn[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(s->d_ple_gated, 0, (int64_t)n_tokens * hc_dim),
        a_view(L->ple_norm_conv, 0, hc_dim),
        a_view(s->d_ple_conv_in, 0, (int64_t)n_tokens * hc_dim)
    };
    if (q4_call(s, Q4K_HC_NORM, (int64_t)n_tokens * hc, 6, acn)) return 1;

    int use_tree = (s->trunk_has_tree && s->d_parent_slots) ? 1 : 0;
    PcBuffer ring_buf = save_ring ? s->d_ring_ple_conv_hist : s->d_ple_conv_hist;
    int64_t ring_cnt  = save_ring ? ((int64_t)Q4_RING_SLOTS * hc_dim * 9) : (hc_dim * 9);
    PcArg aconv[12] = {
        a_int(hc_dim), a_int(n_tokens), a_int(save_ring), a_int(use_tree),
        a_view(s->d_parent_slots, 0, 16),
        a_view(s->d_ple_conv_in, 0, (int64_t)n_tokens * hc_dim),
        a_view(L->ple_conv1d, 0, hc_dim * 4),
        a_view(s->d_ple_conv_hist, 0, hc_dim * 9),
        a_view(ring_buf, 0, ring_cnt),
        a_view(d_res_in, 0, (int64_t)n_tokens * hc_dim),
        a_view(s->d_ple_gated, 0, (int64_t)n_tokens * hc_dim),
        a_view(d_res_out, 0, (int64_t)n_tokens * hc_dim)
    };
    return q4_call(s, Q4K_PLE_CONV_RESIDUAL, hc_dim, 12, aconv);
}

static int q4_run_gdn_layer(Qwen4Session *s, const Q4CudaLayer *L, int n_tokens, int save_ring,
                            PcBuffer d_cur_in, PcBuffer d_out, PcBuffer d_inj, PcBuffer d_res_hc,
                            int *out_did_gr_write) {
    if (out_did_gr_write) *out_did_gr_write = 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;
    int64_t n_kh = hp->ssm_group_count; /* 16 */
    int64_t n_vh = hp->ssm_dt_rank;     /* 32 */
    int64_t hd   = hp->ssm_state_size;  /* 128 */
    int64_t key_dim  = n_kh * hd;       /* 2048 */
    int64_t val_dim  = n_vh * hd;       /* 4096 */
    int64_t conv_dim = 2 * key_dim + val_dim; /* 8192 */

    int qkv_merged = L->attn_qkv_gate.present;
    int64_t qkv_stride = qkv_merged ? (conv_dim + val_dim) : conv_dim;
    PcBuffer z_buf = qkv_merged ? s->d_qkv_buf : s->d_z_buf;
    int64_t z_stride = qkv_merged ? (conv_dim + val_dim) : val_dim;
    int64_t z_off    = qkv_merged ? conv_dim : 0;

    int ba_merged = L->ssm_beta_alpha.present;
    int64_t ba_stride = ba_merged ? (2 * n_vh) : n_vh;
    int64_t alpha_off = ba_merged ? n_vh : 0;

    int can_aux_ba = (n_tokens <= 8 && s->x_q8_ready_buf == d_cur_in &&
                      s->x_q8_ready_off == 0 && s->x_q8_ready_ntok == n_tokens &&
                      s->x_q8_ready_cols == n_embd) ? q4_fork_aux(s) : 0;
    if (can_aux_ba) {
        int brc = ba_merged
            ? q4_launch_mm(s, &L->ssm_beta_alpha, d_cur_in, 0, s->d_ba_buf, 0, n_tokens, 1.0f, 0)
            : (q4_launch_mm(s, &L->ssm_beta,  d_cur_in, 0, s->d_ba_buf,    0, n_tokens, 1.0f, 0) ||
               q4_launch_mm(s, &L->ssm_alpha, d_cur_in, 0, s->d_alpha_buf, 0, n_tokens, 1.0f, 0));
        if (q4_switch_main_from_aux(s) || brc) return 1;
    }

    int il_gdn = (int)(L - s->layers);
    if (qkv_merged) {
        if (q4_launch_mm(s, &L->attn_qkv_gate, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s)) {
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_GDN_QKV, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_tokens, (int)n_embd, (int)conv_dim, (int)qkv_stride, 0, 1, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_ATTN_GATE, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_tokens, (int)n_embd, (int)val_dim, (int)qkv_stride, (int)conv_dim, 1, 1.0f)) return 1;
        }
    } else {
        if (q4_launch_mm(s, &L->attn_qkv, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s)) {
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_GDN_QKV, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_tokens, (int)n_embd, (int)conv_dim, (int)conv_dim, 0, 1, 1.0f)) return 1;
        }
        if (q4_launch_mm(s, &L->attn_gate, d_cur_in, 0, s->d_z_buf, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s)) {
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_ATTN_GATE, d_cur_in, 0, s->d_z_buf, 0,
                                    n_tokens, (int)n_embd, (int)val_dim, (int)val_dim, 0, 1, 1.0f)) return 1;
        }
    }

    if (!can_aux_ba) {
        if (ba_merged) {
            if (q4_launch_mm(s, &L->ssm_beta_alpha, d_cur_in, 0, s->d_ba_buf, 0, n_tokens, 1.0f, 0)) return 1;
        } else {
            if (q4_launch_mm(s, &L->ssm_beta, d_cur_in, 0, s->d_ba_buf, 0, n_tokens, 1.0f, 0)) return 1;
            if (q4_launch_mm(s, &L->ssm_alpha, d_cur_in, 0, s->d_alpha_buf, 0, n_tokens, 1.0f, 0)) return 1;
        }
    }

    int rs = L->recr_slot;
    uint64_t ch_elems = (uint64_t)conv_dim * 3ULL;
    uint64_t st_elems = (uint64_t)n_vh * (uint64_t)hd * (uint64_t)hd;
    PcBuffer d_hist = s->d_gdn_conv_hist + (uint64_t)rs * ch_elems * sizeof(float);
    PcBuffer d_rhist = save_ring
        ? (s->d_ring_gdn_conv_hist + (uint64_t)rs * (uint64_t)Q4_RING_SLOTS * ch_elems * sizeof(float))
        : d_hist;
    int64_t rhist_cnt = save_ring ? ((int64_t)Q4_RING_SLOTS * (int64_t)ch_elems) : (int64_t)ch_elems;
    size_t st_elem_b = s->gdn_use_bf16 ? sizeof(uint16_t) : sizeof(float);
    PcBuffer d_state = s->d_gdn_state + (uint64_t)rs * st_elems * (uint64_t)st_elem_b;
    int use_tree = (s->trunk_has_tree && s->d_parent_slots && s->d_tree_masks) ? 1 : 0;

    if (0 && n_tokens == 1 && !use_tree && conv_dim == 8192 && n_kh == 16 && n_vh == 32 && hd == 128 &&
        s->cur_gate_ctrl == s->d_always_one) {
        int64_t out_blks = val_dim >> 5;
        int do_gdn_q8 = 1;
        if (s->d_gdn_out == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
        if (s->d_gdn_out == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
        if (s->d_gdn_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
        if (s->d_gdn_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
        if (s->d_gdn_out == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
        PcArg af1[25] = {
            a_int(qkv_stride), a_int(ba_stride), a_int(alpha_off), a_int(ba_merged ? 0 : 1),
            a_int(z_stride), a_int(z_off), a_int(s->gdn_use_bf16), a_int(save_ring),
            a_int(do_gdn_q8), a_f32(hp->rms_eps),
            a_view(s->d_qkv_buf,    0, qkv_stride),
            a_view(s->d_ba_buf,     0, ba_stride),
            a_view(s->d_alpha_buf,  0, n_vh),
            a_view(z_buf,           0, z_stride),
            a_view(L->ssm_conv1d,   0, conv_dim * 4),
            a_view(L->ssm_a,        0, n_vh),
            a_view(L->ssm_dt_bias,  0, n_vh),
            a_view(L->ssm_norm,     0, hd),
            a_view(d_hist,          0, (int64_t)ch_elems),
            a_view(d_rhist,         0, rhist_cnt),
            a_view(d_state,         0, s->gdn_use_bf16 ? (int64_t)st_elems : 1),
            a_view(d_state,         0, s->gdn_use_bf16 ? 1 : (int64_t)st_elems),
            a_view(s->d_gdn_out,    0, val_dim),
            a_view(s->d_x_q8_qs,    0, out_blks * 8),
            a_view(s->d_x_q8_dm,    0, out_blks)
        };
        if (q4_call(s, Q4K_GDN_FUSED_1, n_kh, 25, af1)) return 1;
        s->x_q8_ready_buf  = s->d_gdn_out;
        s->x_q8_ready_off  = 0;
        s->x_q8_ready_ntok = 1;
        s->x_q8_ready_cols = val_dim;
    } else {
        if (conv_dim == 8192 && n_kh == 16 && hd == 128) {
            int par_conv = (!save_ring && !use_tree && n_tokens >= 16) ? 1 : 0;
            int64_t conv_nt = par_conv ? -(int64_t)n_tokens : (int64_t)n_tokens;
            int64_t conv_grp = par_conv ? ((int64_t)n_tokens * 64LL) : 64LL;
            PcArg acl2[11] = {
                a_int(conv_nt), a_int(qkv_stride), a_int(save_ring), a_int(use_tree), a_f32(hp->rms_eps),
                a_view(s->d_parent_slots, 0, 16),
                a_view(s->d_qkv_buf, 0, (int64_t)n_tokens * qkv_stride),
                a_view(L->ssm_conv1d, 0, conv_dim * 4),
                a_view(d_hist, 0, (int64_t)ch_elems),
                a_view(d_rhist, 0, rhist_cnt),
                a_view(s->d_conv_out, 0, (int64_t)n_tokens * conv_dim)
            };
            if (q4_call(s, Q4K_GDN_CONV_L2, conv_grp, 11, acl2)) return 1;
        } else {
            PcArg aconv[9] = {
                a_int(conv_dim), a_int(qkv_stride), a_int(n_tokens), a_int(save_ring),
                a_view(s->d_qkv_buf, 0, (int64_t)n_tokens * qkv_stride),
                a_view(L->ssm_conv1d, 0, conv_dim * 4),
                a_view(d_hist, 0, (int64_t)ch_elems),
                a_view(d_rhist, 0, rhist_cnt),
                a_view(s->d_conv_out, 0, (int64_t)n_tokens * conv_dim)
            };
            if (q4_call(s, Q4K_GDN_CONV_SILU, conv_dim, 9, aconv)) return 1;

            PcArg al2[5] = {
                a_int(2 * n_kh), a_int(hd), a_int(conv_dim), a_f32(hp->rms_eps),
                a_view(s->d_conv_out, 0, (int64_t)n_tokens * conv_dim)
            };
            if (q4_call(s, Q4K_GDN_L2NORM, (int64_t)n_tokens * 2 * n_kh, 5, al2)) return 1;
        }
        if (can_aux_ba && q4_join_aux(s)) return 1;

        if (hd == 128 && n_vh == 32) {
            int save_rank1 = (save_ring && n_tokens > 1 && s->d_gdn_rank1_log) ? 1 : 0;
            int64_t r1_off = (int64_t)rs * (int64_t)Q4_RING_SLOTS * (int64_t)Q4_GDN_RANK1_STRIDE;
            int64_t r1_cnt = save_rank1 ? ((int64_t)s->n_recr_trunk * (int64_t)Q4_RING_SLOTS * (int64_t)Q4_GDN_RANK1_STRIDE) : 1;
            PcBuffer r1_buf = save_rank1 ? s->d_gdn_rank1_log : s->d_gdn_raw_ho;
            int64_t n_kh_arg = s->gdn_kv_grouped ? -n_kh : n_kh;
            static int wy_enabled = -1;
            if (wy_enabled < 0) {
                const char *ev_wy = getenv("QWEN4_GDN_WY");
                wy_enabled = (!ev_wy || atoi(ev_wy) != 0) ? 1 : 0;
            }
            int want_wy = (wy_enabled && !use_tree && !save_rank1 && n_tokens >= 128) ? 1 : 0;
            if (!use_tree && !want_wy && n_tokens >= 1) {
                PcArg asw4[19] = {
                    a_int(n_kh_arg), a_int(n_vh), a_int(n_tokens),
                    a_int(conv_dim), a_int(ba_stride), a_int(alpha_off),
                    a_int(ba_merged ? 0 : 1), a_int(s->gdn_use_bf16),
                    a_int(save_rank1), a_int(r1_off),
                    a_view(s->d_conv_out,    0, (int64_t)n_tokens * conv_dim),
                    a_view(s->d_ba_buf,      0, (int64_t)n_tokens * ba_stride),
                    a_view(s->d_alpha_buf,   0, (int64_t)n_tokens * n_vh),
                    a_view(L->ssm_a,         0, n_vh),
                    a_view(L->ssm_dt_bias,   0, n_vh),
                    a_view(d_state,          0, s->gdn_use_bf16 ? (int64_t)st_elems : 1),
                    a_view(d_state,          0, s->gdn_use_bf16 ? 1 : (int64_t)st_elems),
                    a_view(r1_buf,           0, r1_cnt),
                    a_view(s->d_gdn_raw_ho,  0, (int64_t)n_tokens * val_dim)
                };
                if (q4_call(s, Q4K_GDN_SCAN_WARP4, n_vh * 8, 19, asw4)) return 1;
            } else {
                int wy_chunks = want_wy ? (n_tokens >> 6) : 0;
                int max_wy_c  = (int)(((int64_t)s->max_batch * 8LL * n_embd) / (n_vh * 16512LL));
                if (max_wy_c < 1) wy_chunks = 0;
                int wy_toks   = wy_chunks << 6;
                int rem_toks  = n_tokens - wy_toks;
                for (int c0 = 0; c0 < wy_chunks; c0 += max_wy_c) {
                    int sub_c    = (wy_chunks - c0 > max_wy_c) ? max_wy_c : (wy_chunks - c0);
                    int sub_toks = sub_c << 6;
                    int tok0     = c0 << 6;
                    int64_t wy_cnt = (int64_t)sub_c * n_vh * 16512LL;
                    uint64_t c_boff = (uint64_t)tok0 * (uint64_t)conv_dim * sizeof(float);
                    uint64_t b_boff = (uint64_t)tok0 * (uint64_t)ba_stride * sizeof(float);
                    uint64_t a_boff = (uint64_t)tok0 * (uint64_t)n_vh * sizeof(float);
                    uint64_t o_boff = (uint64_t)tok0 * (uint64_t)val_dim * sizeof(float);
                    PcArg awp[12] = {
                        a_int(n_kh_arg), a_int(n_vh), a_int(conv_dim), a_int(ba_stride), a_int(alpha_off),
                        a_int(ba_merged ? 0 : 1),
                        a_view(s->d_conv_out,     c_boff, (int64_t)sub_toks * conv_dim),
                        a_view(s->d_ba_buf,       b_boff, (int64_t)sub_toks * ba_stride),
                        a_view(s->d_alpha_buf,    a_boff, (int64_t)sub_toks * n_vh),
                        a_view(L->ssm_a,          0, n_vh),
                        a_view(L->ssm_dt_bias,    0, n_vh),
                        a_view(s->d_moe_slot_out, 0, wy_cnt)
                    };
                    if (q4_call(s, Q4K_GDN_WY_PREP64, (int64_t)sub_c * n_vh, 12, awp)) return 1;
                    if (s->use_mma_bf16 && s->gdn_use_bf16) {
                        PcArg awm[8] = {
                            a_int(n_kh_arg), a_int(n_vh), a_int(sub_c), a_int(conv_dim),
                            a_view(s->d_conv_out,     c_boff, (int64_t)sub_toks * conv_dim),
                            a_view(s->d_moe_slot_out, 0, wy_cnt),
                            a_view(d_state,           0, (int64_t)st_elems),
                            a_view(s->d_gdn_raw_ho,   o_boff, (int64_t)sub_toks * val_dim)
                        };
                        if (q4_call(s, Q4K_GDN_WY_APPLY64_MMA, n_vh * 8, 8, awm)) return 1;
                    } else {
                        PcArg awa[10] = {
                            a_int(n_kh_arg), a_int(n_vh), a_int(sub_c), a_int(conv_dim), a_int(s->gdn_use_bf16),
                            a_view(s->d_conv_out,     c_boff, (int64_t)sub_toks * conv_dim),
                            a_view(s->d_moe_slot_out, 0, wy_cnt),
                            a_view(d_state,           0, s->gdn_use_bf16 ? (int64_t)st_elems : 1),
                            a_view(d_state,           0, s->gdn_use_bf16 ? 1 : (int64_t)st_elems),
                            a_view(s->d_gdn_raw_ho,   o_boff, (int64_t)sub_toks * val_dim)
                        };
                        if (q4_call(s, Q4K_GDN_WY_APPLY64, n_vh * 8, 10, awa)) return 1;
                    }
                }
                if (rem_toks > 0) {
                    uint64_t c_boff = (uint64_t)wy_toks * (uint64_t)conv_dim * sizeof(float);
                    uint64_t b_boff = (uint64_t)wy_toks * (uint64_t)ba_stride * sizeof(float);
                    uint64_t a_boff = (uint64_t)wy_toks * (uint64_t)n_vh * sizeof(float);
                    uint64_t o_boff = (uint64_t)wy_toks * (uint64_t)val_dim * sizeof(float);
                    if (!use_tree) {
                        PcArg asw_rem[19] = {
                            a_int(n_kh_arg), a_int(n_vh), a_int(rem_toks),
                            a_int(conv_dim), a_int(ba_stride), a_int(alpha_off),
                            a_int(ba_merged ? 0 : 1), a_int(s->gdn_use_bf16),
                            a_int(save_rank1), a_int(r1_off),
                            a_view(s->d_conv_out,    c_boff, (int64_t)rem_toks * conv_dim),
                            a_view(s->d_ba_buf,      b_boff, (int64_t)rem_toks * ba_stride),
                            a_view(s->d_alpha_buf,   a_boff, (int64_t)rem_toks * n_vh),
                            a_view(L->ssm_a,         0, n_vh),
                            a_view(L->ssm_dt_bias,   0, n_vh),
                            a_view(d_state,          0, s->gdn_use_bf16 ? (int64_t)st_elems : 1),
                            a_view(d_state,          0, s->gdn_use_bf16 ? 1 : (int64_t)st_elems),
                            a_view(r1_buf,           0, r1_cnt),
                            a_view(s->d_gdn_raw_ho,  o_boff, (int64_t)rem_toks * val_dim)
                        };
                        if (q4_call(s, Q4K_GDN_SCAN_WARP4, n_vh * 8, 19, asw_rem)) return 1;
                    } else {
                        PcArg astep[22] = {
                            a_int(n_kh_arg), a_int(n_vh), a_int(rem_toks),
                            a_int(conv_dim), a_int(ba_stride), a_int(alpha_off),
                            a_int(s->gdn_use_bf16), a_int(save_rank1), a_int(r1_off),
                            a_int(use_tree),
                            a_view(s->d_parent_slots, 0, 16),
                            a_view(s->d_tree_masks,   0, 16),
                            a_view(s->d_conv_out,  c_boff, (int64_t)rem_toks * conv_dim),
                            a_view(s->d_ba_buf,    b_boff, (int64_t)rem_toks * ba_stride),
                            a_view(s->d_alpha_buf, a_boff, (int64_t)rem_toks * n_vh),
                            a_int(ba_merged ? 0 : 1),
                            a_view(L->ssm_a,       0, n_vh),
                            a_view(L->ssm_dt_bias, 0, n_vh),
                            a_view(d_state,        0, s->gdn_use_bf16 ? (int64_t)st_elems : 1),
                            a_view(d_state,        0, s->gdn_use_bf16 ? 1 : (int64_t)st_elems),
                            a_view(r1_buf,         0, r1_cnt),
                            a_view(s->d_gdn_raw_ho,o_boff, (int64_t)rem_toks * val_dim)
                        };
                        if (q4_call(s, Q4K_GDN_STEP_T, n_vh * 8, 22, astep)) return 1;
                    }
                }
            }

            int64_t total_heads = (int64_t)n_tokens * n_vh;
            int64_t out_blks    = (int64_t)n_tokens * (val_dim >> 5);
            int ssm_uses_fp8_nv = ((s->use_sm90_fp8 && L->ssm_out.is_fp8) ||
                                   (s->use_sm120_nvfp4 && (L->ssm_out.is_mxfp8 || L->ssm_out.is_nvfp4))) ? 1 : 0;
            int do_gdn_q8       = (ssm_uses_fp8_nv || (s->use_mma_bf16 && n_tokens >= 48)) ? 0 : 1;
            if (s->d_gdn_out == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
            if (s->d_gdn_out == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
            if (s->d_gdn_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
            if (s->d_gdn_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
            if (s->d_gdn_out == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
            PcArg anorm[12] = {
                a_int(total_heads), a_int(z_stride), a_int(z_off), a_int(val_dim),
                a_int(do_gdn_q8), a_f32(hp->rms_eps),
                a_view(s->d_gdn_raw_ho, 0, (int64_t)n_tokens * val_dim),
                a_view(z_buf,           0, (int64_t)n_tokens * z_stride),
                a_view(L->ssm_norm,     0, hd),
                a_view(s->d_gdn_out,    0, (int64_t)n_tokens * val_dim),
                a_view(s->d_x_q8_qs,    0, out_blks * 8),
                a_view(s->d_x_q8_dm,    0, out_blks)
            };
            if (q4_call(s, Q4K_GDN_RMSNORM_GATE_Q8, (total_heads + 3) / 4, 12, anorm)) return 1;
            if (do_gdn_q8) {
                s->x_q8_ready_buf  = s->d_gdn_out;
                s->x_q8_ready_off  = 0;
                s->x_q8_ready_ntok = n_tokens;
                s->x_q8_ready_cols = val_dim;
            }
        } else {
            s->x_q8_ready_buf = 0;
            PcArg arec[22] = {
                a_int(n_kh), a_int(n_vh), a_int(hd), a_int(n_tokens),
                a_int(conv_dim), a_int(ba_stride), a_int(alpha_off),
                a_int(z_stride), a_int(z_off), a_f32(hp->rms_eps), a_int(0),
                a_view(s->d_conv_out, 0, (int64_t)n_tokens * conv_dim),
                a_view(s->d_ba_buf, 0, (int64_t)n_tokens * ba_stride),
                a_view(s->d_alpha_buf, 0, (int64_t)n_tokens * n_vh),
                a_int(ba_merged ? 0 : 1),
                a_view(z_buf, 0, (int64_t)n_tokens * z_stride),
                a_view(L->ssm_a, 0, n_vh),
                a_view(L->ssm_dt_bias, 0, n_vh),
                a_view(L->ssm_norm, 0, hd),
                a_view(d_state, 0, (int64_t)st_elems),
                a_view(d_state, 0, (int64_t)st_elems),
                a_view(s->d_gdn_out, 0, (int64_t)n_tokens * val_dim)
            };
            if (q4_call(s, Q4K_GDN_RECURRENCE, n_vh, 22, arec)) return 1;
        }
    }

    if (d_res_hc && d_inj && out_did_gr_write && n_tokens <= 8 && hc == 4 &&
        L->ssm_out.rows == n_embd && !q4_sgmv_hooks_active(s) && !find_cuda_2d_lora_bind(s, &L->ssm_out) &&
        s->cur_gate_ctrl == s->d_always_one) {
        int tc_m = (s->use_sm90_fp8 && L->ssm_out.is_fp8 && L->ssm_out.is_swizzle64b) ? 10 :
                   ((s->use_sm120_nvfp4 && L->ssm_out.is_mxfp8 && L->ssm_out.is_swizzle64b) ? 11 :
                    ((s->use_sm120_nvfp4 && L->ssm_out.is_nvfp4 && L->ssm_out.is_swizzle64b) ? 12 : 0));
        if (tc_m >= 10 && (L->ssm_out.cols & 127) == 0) {
            uint32_t gsb = 0; memcpy(&gsb, &L->ssm_out.nvfp4_gscale, 4);
            int64_t neg_off = -(int64_t)(((uint64_t)gsb << 8) | (uint32_t)tc_m);
            PcBuffer wd = (tc_m == 10) ? L->ssm_out.fp8_dev : ((tc_m == 11) ? L->ssm_out.mxfp8_dev : L->ssm_out.nvfp4_dev);
            PcBuffer ws = (tc_m == 10) ? L->ssm_out.fp8_scales : ((tc_m == 11) ? L->ssm_out.mxfp8_scales : L->ssm_out.nvfp4_scales);
            int64_t w_cnt = L->ssm_out.rows * ((tc_m == 12) ? (L->ssm_out.cols >> 3) : (L->ssm_out.cols >> 2));
            int64_t s_cnt = L->ssm_out.rows * ((tc_m == 10) ? (L->ssm_out.cols >> 6) : ((tc_m == 11) ? (L->ssm_out.cols >> 6) : (L->ssm_out.cols >> 5)));
            PcArg agrt[10] = {
                a_int(L->ssm_out.rows), a_int(L->ssm_out.cols), a_int(n_tokens), a_int(neg_off),
                a_view(wd, 0, w_cnt), a_view(ws, 0, s_cnt),
                a_view(s->d_gdn_out, 0, (int64_t)n_tokens * L->ssm_out.cols),
                a_view(L->ssm_out.nvfp4_inv_pqs ? L->ssm_out.nvfp4_inv_pqs : s->d_always_one, 0, L->ssm_out.nvfp4_inv_pqs ? L->ssm_out.cols : 1),
                a_view(d_inj, 0, (int64_t)n_tokens * hc), a_view(d_res_hc, 0, (int64_t)n_tokens * hc_dim)
            };
            if (q4_call(s, Q4K_DP4A_Q8S_GR_WRITE, (L->ssm_out.rows + 7) >> 3, 10, agrt)) return 1;
            *out_did_gr_write = 1;
            return 0;
        }
    }
    if (d_res_hc && d_inj && out_did_gr_write && n_tokens <= 8 && hc == 4 &&
        L->ssm_out.rows == n_embd && !q4_sgmv_hooks_active(s) && !find_cuda_2d_lora_bind(s, &L->ssm_out) &&
        s->cur_gate_ctrl == s->d_always_one &&
        ((L->ssm_out.qtype == QWEN4_GGML_Q4_S4 && L->ssm_out.dev && (L->ssm_out.cols & 255) == 0) ||
         (L->ssm_out.is_q8s == 1 && (L->ssm_out.cols & 511) == 0 && !(s->use_sm90_fp8 && L->ssm_out.is_fp8)))) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, s->d_gdn_out, 0, L->ssm_out.cols, n_tokens, &x_blk_base) == 0) {
            int64_t sb = (int64_t)n_tokens * (L->ssm_out.cols >> 5);
            if (L->ssm_out.is_q8s == 1) {
                PcArg agr8[10] = {
                    a_int(L->ssm_out.rows), a_int(L->ssm_out.cols), a_int(n_tokens), a_int(L->ssm_out.q8s_blk_off),
                    a_view(s->d_hc_q8s_qs, 0, s->hc_q8s_blocks * 8),
                    a_view(s->d_hc_q8s_ds, 0, s->hc_q8s_blocks),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)n_tokens * hc),
                    a_view(d_res_hc, 0, (int64_t)n_tokens * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q8S_GR_WRITE, (L->ssm_out.rows + 3) / 4, 10, agr8)) return 1;
            } else {
                PcArg agr[8] = {
                    a_int(L->ssm_out.rows), a_int(L->ssm_out.cols), a_int(n_tokens),
                    a_view(L->ssm_out.dev, 0, (int64_t)(L->ssm_out.nbytes / 4)),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)n_tokens * hc),
                    a_view(d_res_hc, 0, (int64_t)n_tokens * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q4S4_GR_WRITE, (L->ssm_out.rows + 7) / 8, 8, agr)) return 1;
            }
            *out_did_gr_write = 1;
            return 0;
        }
    }

    if (q4_launch_mm(s, &L->ssm_out, s->d_gdn_out, 0, d_out, 0, n_tokens, 1.0f, 0)) return 1;
    if (q4_sgmv_hooks_active(s)) {
        if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_GDN_OUT, s->d_gdn_out, 0, d_out, 0,
                                n_tokens, (int)val_dim, (int)n_embd, (int)n_embd, 0, 1, 1.0f)) return 1;
    }
    return 0;
}

static int q4_run_qsa_layer_ex(Qwen4Session *s, const Q4CudaLayer *L, int il, int n_tokens,
                               int past_len, int dyn_graph_mode, int graph_btiles, int kv_only,
                               PcBuffer d_cell_pos, PcBuffer d_cur_in, PcBuffer d_out,
                               PcBuffer d_inj, PcBuffer d_res_hc, int *out_did_gr_write) {
    if (out_did_gr_write) *out_did_gr_write = 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd    = hp->n_embd;
    int64_t hc        = hp->hc_count;
    int64_t hc_dim    = hp->hc_dim;
    int64_t n_head    = hp->n_head;        /* 16 */
    int64_t n_head_kv = hp->n_head_kv;     /* 2 */
    int64_t hd        = hp->key_length;    /* 256 */
    int64_t rope_dim  = hp->rope_dim;      /* 64 */
    int64_t s1        = hp->rope_sections[1];
    int64_t s2        = hp->rope_sections[2];
    int64_t idx_heads = hp->indexer_head_count; /* 4 */
    int64_t idx_dim   = hp->indexer_key_length; /* 128 */
    int64_t q_gate_dim = n_head * 2 * hd;  /* 8192 */
    int64_t kv_dim     = n_head_kv * hd;   /* 512 */

    int qkv_merged = L->attn_qkv.present;
    int64_t q_stride = qkv_merged ? (q_gate_dim + 2 * kv_dim) : q_gate_dim;
    int64_t k_stride = qkv_merged ? q_stride : kv_dim;
    int64_t k_off    = qkv_merged ? q_gate_dim : 0;
    int64_t v_stride = qkv_merged ? q_stride : kv_dim;
    int64_t v_off    = qkv_merged ? (q_gate_dim + kv_dim) : 0;
    PcBuffer k_src   = qkv_merged ? s->d_qkv_buf : s->d_attn_k_in;
    PcBuffer v_src   = qkv_merged ? s->d_qkv_buf : s->d_attn_v_in;

    int as = L->attn_slot;
    int64_t kv_head_u16     = (int64_t)q4_kv_head_u16s(s->kv_mode, (int)hd);
    int64_t kv_cap_elems    = (int64_t)(s->kv_cap + Q4_KV_SLACK) * n_head_kv * kv_head_u16;
    int64_t iraw_cap_elems  = (int64_t)(s->kv_cap + Q4_KV_SLACK) * idx_dim;
    int64_t ipool_cap_elems = (int64_t)((s->kv_cap + Q4_KV_SLACK) / 4 + 4) * idx_dim;
    int64_t cpos_cap_elems  = (int64_t)(s->kv_cap + Q4_KV_SLACK) * 3;
    int64_t past_arg = dyn_graph_mode ? -(int64_t)n_tokens : past_len;
    int64_t prep_n_head = kv_only ? 0 : n_head;

    int compress_ratio = (int)hp->compress_ratios[il];
    int force_dense = (s->disable_qsa || compress_ratio <= 1) ? 1 : 0;
    int max_keep_blocks = (int)(hp->indexer_top_k / 4); /* 512 */
    int max_seq_in_batch = past_len + n_tokens;
    int need_sparse = (!kv_only && !force_dense && L->indexer_q_proj.present &&
                       (dyn_graph_mode ? (graph_btiles > 0) : ((max_seq_in_batch / 4) > max_keep_blocks)));

    int can_aux_idx = (!kv_only && n_tokens <= 8 && L->indexer_k_proj.present &&
                       s->x_q8_ready_buf == d_cur_in && s->x_q8_ready_off == 0 &&
                       s->x_q8_ready_ntok == n_tokens && s->x_q8_ready_cols == n_embd)
                      ? q4_fork_aux(s) : 0;

    if (can_aux_idx) {
        int irc = q4_launch_mm(s, &L->indexer_k_proj, d_cur_in, 0, s->d_idx_k_raw_in, 0, n_tokens, 1.0f, 0);
        if (!irc) {
            int write_pos = (as == 0 || as == s->n_attn_trunk) ? 1 : 0;
            int64_t st_tot = (int64_t)n_tokens * idx_dim;
            PcArg astore[8] = {
                a_int(st_tot), a_int(idx_dim), a_int(past_arg), a_int(write_pos),
                a_view(s->d_idx_k_raw_in, 0, st_tot),
                a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
                a_view(s->d_idx_k_raw[as], 0, iraw_cap_elems),
                a_view(d_cell_pos, 0, cpos_cap_elems)
            };
            irc = q4_call(s, Q4K_QSA_STORE_K, st_tot, 8, astore);
        }
        if (!irc) {
            if (dyn_graph_mode) {
                int max_new = (n_tokens + 3) / 4;
                if (max_new < 1) max_new = 1;
                PcArg apool[12] = {
                    a_int(-(int64_t)n_tokens), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                    a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                    a_view(s->d_idx_k_raw[as], 0, iraw_cap_elems),
                    a_view(L->indexer_k_norm, 0, idx_dim),
                    a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
                    a_view(d_cell_pos, 0, cpos_cap_elems),
                    a_view(s->d_idx_k_pool[as], 0, ipool_cap_elems)
                };
                irc = q4_call(s, Q4K_QSA_POOL_BLOCKS, max_new, 12, apool);
            } else {
                int b0 = past_len / 4;
                int b1 = (past_len + n_tokens) / 4;
                int n_new = b1 - b0;
                if (n_new > 0) {
                    PcArg apool[12] = {
                        a_int(b0), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                        a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                        a_view(s->d_idx_k_raw[as], 0, iraw_cap_elems),
                        a_view(L->indexer_k_norm, 0, idx_dim),
                        a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
                        a_view(d_cell_pos, 0, cpos_cap_elems),
                        a_view(s->d_idx_k_pool[as], 0, ipool_cap_elems)
                    };
                    irc = q4_call(s, Q4K_QSA_POOL_BLOCKS, n_new, 12, apool);
                }
            }
        }
        if (!irc && need_sparse) {
            irc = q4_launch_mm(s, &L->indexer_q_proj, d_cur_in, 0, s->d_idx_q_raw, 0, n_tokens, 1.0f, 0);
            if (!irc) {
                PcArg aqp[11] = {
                    a_int(idx_heads), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                    a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                    a_view(s->d_idx_q_raw, 0, (int64_t)n_tokens * idx_heads * idx_dim),
                    a_view(L->indexer_q_norm, 0, idx_dim),
                    a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
                    a_view(s->d_idx_q_rot, 0, (int64_t)n_tokens * idx_heads * idx_dim)
                };
                irc = q4_call(s, Q4K_QSA_PREP_Q, (int64_t)n_tokens * idx_heads, 11, aqp);
            }
            for (int t0 = 0; t0 < n_tokens && !irc; t0 += Q4_QSA_SCR_BATCH) {
                int sub_q = (n_tokens - t0 > Q4_QSA_SCR_BATCH) ? Q4_QSA_SCR_BATCH : (n_tokens - t0);
                int64_t sub_past = dyn_graph_mode ? past_arg : (int64_t)(past_len + t0);
                int sub_max_blocks = (past_len + t0 + sub_q) / 4;
                int btiles = dyn_graph_mode ? graph_btiles : ((sub_max_blocks + 3) / 4);
                if (btiles < 1) btiles = 1;
                if (!dyn_graph_mode) {
                    int qtiles16 = (sub_q + 15) / 16;
                    PcArg ascore16[9] = {
                        a_int(sub_q), a_int(btiles), a_int(s->score_stride), a_int(past_len + t0),
                        a_int(idx_heads), a_int(idx_dim),
                        a_view(s->d_idx_q_rot, (uint64_t)t0 * (uint64_t)(idx_heads * idx_dim) * sizeof(float), (int64_t)sub_q * idx_heads * idx_dim),
                        a_view(s->d_idx_k_pool[as], 0, ipool_cap_elems),
                        a_view(s->d_qsa_scores, 0, (int64_t)sub_q * s->score_stride)
                    };
                    irc = q4_call(s, Q4K_QSA_SCORE_BLOCKS_NB16, (int64_t)qtiles16 * btiles, 9, ascore16);
                } else {
                    PcArg ascore[9] = {
                        a_int(btiles), a_int(s->score_stride), a_int(sub_past), a_int(idx_heads), a_int(idx_dim),
                        a_view(s->d_idx_q_rot, (uint64_t)t0 * (uint64_t)(idx_heads * idx_dim) * sizeof(float), (int64_t)sub_q * idx_heads * idx_dim),
                        a_view(s->d_pos3d, (uint64_t)t0 * 3ULL * sizeof(int32_t), (int64_t)(n_tokens - t0) * 3 + 4),
                        a_view(s->d_idx_k_pool[as], 0, ipool_cap_elems),
                        a_view(s->d_qsa_scores, 0, (int64_t)sub_q * s->score_stride)
                    };
                    irc = q4_call(s, Q4K_QSA_SCORE_BLOCKS, (int64_t)sub_q * btiles, 9, ascore);
                }
                if (!irc) {
                    PcArg asel[9] = {
                        a_int(sub_past), a_int(0), a_int(max_keep_blocks),
                        a_int(s->score_stride), a_int(s->sel_stride),
                        a_view(s->d_pos3d, (uint64_t)t0 * 3ULL * sizeof(int32_t), (int64_t)(n_tokens - t0) * 3 + 4),
                        a_view(s->d_qsa_scores, 0, (int64_t)sub_q * s->score_stride),
                        a_view(s->d_sel_indices, (uint64_t)t0 * (uint64_t)s->sel_stride * sizeof(int32_t), (int64_t)sub_q * s->sel_stride),
                        a_view(s->d_sel_counts,  (uint64_t)t0 * sizeof(int32_t), sub_q)
                    };
                    irc = q4_call(s, Q4K_QSA_SELECT_TOPK, sub_q, 9, asel);
                }
            }
        }
        if (q4_switch_main_from_aux(s) || irc) return 1;
    }

    if (kv_only && qkv_merged && !s->has_legacy_lora_binds && !q4_sgmv_hooks_active(s) &&
        (L->attn_qkv.is_q8s || L->attn_qkv.is_fp8 || L->attn_qkv.is_mxfp8 || (L->attn_qkv.row_bytes & 1) == 0)) {
        Q4GpuTensor kv_sub = L->attn_qkv;
        if (L->attn_qkv.is_q8s) {
            kv_sub.q8s_blk_off = L->attn_qkv.q8s_blk_off + (int64_t)q_gate_dim * (L->attn_qkv.cols >> 5);
            kv_sub.rows        = 2 * kv_dim;
        } else if (L->attn_qkv.is_fp8) {
            kv_sub.fp8_dev    = L->attn_qkv.fp8_dev + (uint64_t)q_gate_dim * (uint64_t)kv_sub.cols;
            kv_sub.fp8_scales = L->attn_qkv.fp8_scales + (uint64_t)q_gate_dim * (uint64_t)(kv_sub.cols >> 7) * sizeof(float);
            kv_sub.rows       = 2 * kv_dim;
        } else if (L->attn_qkv.is_mxfp8) {
            kv_sub.mxfp8_dev    = L->attn_qkv.mxfp8_dev + (uint64_t)q_gate_dim * (uint64_t)kv_sub.cols;
            kv_sub.mxfp8_scales = L->attn_qkv.mxfp8_scales + (uint64_t)q_gate_dim * (uint64_t)(kv_sub.cols >> 5);
            kv_sub.rows         = 2 * kv_dim;
        } else {
            uint64_t skip_b  = (uint64_t)q_gate_dim * (uint64_t)kv_sub.row_bytes;
            kv_sub.dev       = L->attn_qkv.dev + skip_b;
            kv_sub.rows      = 2 * kv_dim;
            kv_sub.nbytes    = (uint64_t)(2 * kv_dim) * (uint64_t)kv_sub.row_bytes;
            kv_sub.u16_count = (int64_t)(kv_sub.nbytes / 2);
        }
        if (q4_launch_mm_raw(s, &kv_sub, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
        q_stride = 2 * kv_dim;
        k_stride = 2 * kv_dim;
        k_off    = 0;
        v_stride = 2 * kv_dim;
        v_off    = kv_dim;
    } else if (qkv_merged) {
        if (q4_launch_mm(s, &L->attn_qkv, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (!kv_only && q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_Q, d_cur_in, 0, s->d_qkv_buf, 0,
                                                n_tokens, (int)n_embd, (int)q_gate_dim, (int)q_stride, 0, 1, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_K, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_tokens, (int)n_embd, (int)kv_dim, (int)q_stride, (int)k_off, 1, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_V, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_tokens, (int)n_embd, (int)kv_dim, (int)q_stride, (int)v_off, 1, 1.0f)) return 1;
        }
    } else if (!kv_only && n_tokens <= 8 && !s->has_legacy_lora_binds &&
               L->attn_q.qtype == QWEN4_GGML_Q4_S4 && L->attn_k.qtype == QWEN4_GGML_Q4_S4 &&
               L->attn_v.qtype == QWEN4_GGML_Q4_S4 &&
               L->attn_q.rows == q_gate_dim && L->attn_k.rows == kv_dim && L->attn_v.rows == kv_dim &&
               L->attn_q.cols == n_embd && (n_embd & 255) == 0) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, d_cur_in, 0, n_embd, n_tokens, &x_blk_base) != 0) return 1;
        int64_t sb = (int64_t)n_tokens * (n_embd >> 5);
        int64_t qkv_groups = ((q_gate_dim + 7) >> 3) + 2 * ((kv_dim + 7) >> 3);
        PcArg aqkv[12] = {
            a_int(q_gate_dim), a_int(kv_dim), a_int(n_embd), a_int(n_tokens),
            a_view(L->attn_q.dev,   0, (int64_t)(L->attn_q.nbytes / 4)),
            a_view(L->attn_k.dev,   0, (int64_t)(L->attn_k.nbytes / 4)),
            a_view(L->attn_v.dev,   0, (int64_t)(L->attn_v.nbytes / 4)),
            a_view(s->d_x_q8_qs,    (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
            a_view(s->d_x_q8_dm,    (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
            a_view(s->d_qkv_buf,    0, (int64_t)n_tokens * q_gate_dim),
            a_view(s->d_attn_k_in,  0, (int64_t)n_tokens * kv_dim),
            a_view(s->d_attn_v_in,  0, (int64_t)n_tokens * kv_dim)
        };
        if (q4_call(s, Q4K_QSA_QKV_Q4S4, qkv_groups, 12, aqkv)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_Q, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_tokens, (int)n_embd, (int)q_gate_dim, (int)q_gate_dim, 0, 1, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_K, d_cur_in, 0, s->d_attn_k_in, 0,
                                    n_tokens, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 1, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_V, d_cur_in, 0, s->d_attn_v_in, 0,
                                    n_tokens, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 1, 1.0f)) return 1;
        }
    } else {
        if (!kv_only) {
            if (q4_launch_mm(s, &L->attn_q, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
            if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
                if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_Q, d_cur_in, 0, s->d_qkv_buf, 0,
                                        n_tokens, (int)n_embd, (int)q_gate_dim, (int)q_gate_dim, 0, 1, 1.0f)) return 1;
            }
        }
        if (q4_launch_mm(s, &L->attn_k, d_cur_in, 0, s->d_attn_k_in, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_K, d_cur_in, 0, s->d_attn_k_in, 0,
                                    n_tokens, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 1, 1.0f)) return 1;
        }
        if (q4_launch_mm(s, &L->attn_v, d_cur_in, 0, s->d_attn_v_in, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_V, d_cur_in, 0, s->d_attn_v_in, 0,
                                    n_tokens, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 1, 1.0f)) return 1;
        }
    }

    if (!kv_only && s->capture_debug_qsa && !dyn_graph_mode && as >= 0 && as < s->n_attn_trunk && s->d_debug_qsa_cur) {
        PcArg adbg[5] = {
            a_int(hp->n_embd),
            a_int((int64_t)(n_tokens - 1) * hp->n_embd),
            a_int((int64_t)as * hp->n_embd),
            a_view(d_cur_in, 0, (int64_t)n_tokens * hp->n_embd),
            a_view(s->d_debug_qsa_cur, 0, (int64_t)s->n_attn_trunk * hp->n_embd)
        };
        if (q4_call(s, Q4K_COPY_F32, hp->n_embd, 5, adbg)) return 1;
    }

    PcArg aprep[25] = {
        a_int(prep_n_head), a_int(n_head_kv), a_int(hd), a_int(rope_dim), a_int(s1), a_int(s2),
        a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
        a_int(q_stride), a_int(k_stride), a_int(k_off), a_int(v_stride), a_int(v_off),
        a_int(past_arg), a_int(s->kv_mode),
        a_view(s->d_qkv_buf, 0, (int64_t)n_tokens * q_stride),
        a_view(k_src, 0, (int64_t)n_tokens * k_stride),
        a_view(v_src, 0, (int64_t)n_tokens * v_stride),
        a_view(L->attn_q_norm, 0, hd),
        a_view(L->attn_k_norm, 0, hd),
        a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
        a_view(s->d_attn_q, 0, (int64_t)n_tokens * n_head * hd),
        a_view(s->d_attn_gate, 0, (int64_t)n_tokens * n_head * hd),
        a_view(s->d_kv_k[as], 0, kv_cap_elems),
        a_view(s->d_kv_v[as], 0, kv_cap_elems)
    };
    if (q4_call(s, Q4K_ATTN_PREP_QKV, (int64_t)n_tokens * (prep_n_head + n_head_kv), 25, aprep)) return 1;

    if (can_aux_idx) {
        if (q4_join_aux(s)) return 1;
    } else {
        if (L->indexer_k_proj.present) {
            if (q4_launch_mm(s, &L->indexer_k_proj, d_cur_in, 0, s->d_idx_k_raw_in, 0, n_tokens, 1.0f, 0)) return 1;
            int write_pos = (as == 0 || as == s->n_attn_trunk) ? 1 : 0;
            int64_t st_tot = (int64_t)n_tokens * idx_dim;
            PcArg astore[8] = {
                a_int(st_tot), a_int(idx_dim), a_int(past_arg), a_int(write_pos),
                a_view(s->d_idx_k_raw_in, 0, st_tot),
                a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
                a_view(s->d_idx_k_raw[as], 0, iraw_cap_elems),
                a_view(d_cell_pos, 0, cpos_cap_elems)
            };
            if (q4_call(s, Q4K_QSA_STORE_K, st_tot, 8, astore)) return 1;

            if (dyn_graph_mode) {
                int max_new = (n_tokens + 3) / 4;
                if (max_new < 1) max_new = 1;
                PcArg apool[12] = {
                    a_int(-(int64_t)n_tokens), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                    a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                    a_view(s->d_idx_k_raw[as], 0, iraw_cap_elems),
                    a_view(L->indexer_k_norm, 0, idx_dim),
                    a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
                    a_view(d_cell_pos, 0, cpos_cap_elems),
                    a_view(s->d_idx_k_pool[as], 0, ipool_cap_elems)
                };
                if (q4_call(s, Q4K_QSA_POOL_BLOCKS, max_new, 12, apool)) return 1;
            } else {
                int b0 = past_len / 4;
                int b1 = (past_len + n_tokens) / 4;
                int n_new = b1 - b0;
                if (n_new > 0) {
                    PcArg apool[12] = {
                        a_int(b0), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                        a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                        a_view(s->d_idx_k_raw[as], 0, iraw_cap_elems),
                        a_view(L->indexer_k_norm, 0, idx_dim),
                        a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
                        a_view(d_cell_pos, 0, cpos_cap_elems),
                        a_view(s->d_idx_k_pool[as], 0, ipool_cap_elems)
                    };
                    if (q4_call(s, Q4K_QSA_POOL_BLOCKS, n_new, 12, apool)) return 1;
                }
            }
        }

        if (kv_only) return 0;

        if (need_sparse) {
            if (q4_launch_mm(s, &L->indexer_q_proj, d_cur_in, 0, s->d_idx_q_raw, 0, n_tokens, 1.0f, 0)) return 1;
            PcArg aqp[11] = {
                a_int(idx_heads), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                a_view(s->d_idx_q_raw, 0, (int64_t)n_tokens * idx_heads * idx_dim),
                a_view(L->indexer_q_norm, 0, idx_dim),
                a_view(s->d_pos3d, 0, (int64_t)n_tokens * 3 + 4),
                a_view(s->d_idx_q_rot, 0, (int64_t)n_tokens * idx_heads * idx_dim)
            };
            if (q4_call(s, Q4K_QSA_PREP_Q, (int64_t)n_tokens * idx_heads, 11, aqp)) return 1;

            for (int t0 = 0; t0 < n_tokens; t0 += Q4_QSA_SCR_BATCH) {
                int sub_q = (n_tokens - t0 > Q4_QSA_SCR_BATCH) ? Q4_QSA_SCR_BATCH : (n_tokens - t0);
                int64_t sub_past = dyn_graph_mode ? past_arg : (int64_t)(past_len + t0);
                int sub_max_blocks = (past_len + t0 + sub_q) / 4;
                int btiles = dyn_graph_mode ? graph_btiles : ((sub_max_blocks + 3) / 4);
                if (btiles < 1) btiles = 1;
                if (dyn_graph_mode || (past_len + t0 + sub_q > max_keep_blocks * 4 + 3)) {
                    if (!dyn_graph_mode) {
                        int qtiles16 = (sub_q + 15) / 16;
                        PcArg ascore16[9] = {
                            a_int(sub_q), a_int(btiles), a_int(s->score_stride), a_int(past_len + t0),
                            a_int(idx_heads), a_int(idx_dim),
                            a_view(s->d_idx_q_rot, (uint64_t)t0 * (uint64_t)(idx_heads * idx_dim) * sizeof(float), (int64_t)sub_q * idx_heads * idx_dim),
                            a_view(s->d_idx_k_pool[as], 0, ipool_cap_elems),
                            a_view(s->d_qsa_scores, 0, (int64_t)sub_q * s->score_stride)
                        };
                        if (q4_call(s, Q4K_QSA_SCORE_BLOCKS_NB16, (int64_t)qtiles16 * btiles, 9, ascore16)) return 1;
                    } else {
                        PcArg ascore[9] = {
                            a_int(btiles), a_int(s->score_stride), a_int(sub_past), a_int(idx_heads), a_int(idx_dim),
                            a_view(s->d_idx_q_rot, (uint64_t)t0 * (uint64_t)(idx_heads * idx_dim) * sizeof(float), (int64_t)sub_q * idx_heads * idx_dim),
                            a_view(s->d_pos3d, (uint64_t)t0 * 3ULL * sizeof(int32_t), (int64_t)(n_tokens - t0) * 3 + 4),
                            a_view(s->d_idx_k_pool[as], 0, ipool_cap_elems),
                            a_view(s->d_qsa_scores, 0, (int64_t)sub_q * s->score_stride)
                        };
                        if (q4_call(s, Q4K_QSA_SCORE_BLOCKS, (int64_t)sub_q * btiles, 9, ascore)) return 1;
                    }
                }
                PcArg asel[9] = {
                    a_int(sub_past), a_int(0), a_int(max_keep_blocks),
                    a_int(s->score_stride), a_int(s->sel_stride),
                    a_view(s->d_pos3d, (uint64_t)t0 * 3ULL * sizeof(int32_t), (int64_t)(n_tokens - t0) * 3 + 4),
                    a_view(s->d_qsa_scores, 0, (int64_t)sub_q * s->score_stride),
                    a_view(s->d_sel_indices, (uint64_t)t0 * (uint64_t)s->sel_stride * sizeof(int32_t), (int64_t)sub_q * s->sel_stride),
                    a_view(s->d_sel_counts,  (uint64_t)t0 * sizeof(int32_t), sub_q)
                };
                if (q4_call(s, Q4K_QSA_SELECT_TOPK, sub_q, 9, asel)) return 1;
            }
        }
    }

    int use_tree_mask = (s->trunk_has_tree && as < s->n_attn_trunk && s->d_tree_masks) ? 1 : 0;
    int dense_flash   = (force_dense || !need_sparse) ? 1 : 0;
    int can_fa4       = ((s->use_sm120_fa4 || (s->use_sm90_fa3 && s->kv_mode != 0 && s->kernels[Q4K_SM120_FA4_QSA])) &&
                         !dyn_graph_mode && !use_tree_mask && n_tokens >= 16 &&
                         n_head_kv > 0 && (n_head % n_head_kv) == 0 && (n_head / n_head_kv) <= 8 &&
                         (hd == 256 || hd == 128)) ? 1 : 0;
    int can_fa3       = (!can_fa4 && s->use_sm90_fa3 && !dyn_graph_mode && !use_tree_mask && n_tokens >= 16 &&
                         n_head == n_head_kv * 8 && (hd == 256 || hd == 128)) ? 1 : 0;
    int can_flash4    = (!can_fa4 && !can_fa3 && !dyn_graph_mode && !use_tree_mask && n_tokens >= 16 &&
                         n_head == 16 && n_head_kv == 2 && hd == 256) ? 1 : 0;
    if (s->d_attn_cur == s->x_bf16_ready_buf)  s->x_bf16_ready_buf  = 0;
    if (s->d_attn_cur == s->x_fp8_ready_buf)   s->x_fp8_ready_buf   = 0;
    if (s->d_attn_cur == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_attn_cur == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->d_attn_cur == s->x_q8_ready_buf)    s->x_q8_ready_buf    = 0;
    if (s->d_attn_cur == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_attn_cur == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;

    if (can_fa4) {
        int n_qg = (n_tokens + 3) / 4;
        int gqa_r = (int)(n_head / n_head_kv);
        if (!dense_flash) {
            PcArg auni[8] = {
                a_int(n_tokens), a_int(past_len), a_int(s->sel_stride), a_int(Q4_UNION_STRIDE),
                a_view(s->d_sel_indices,  0, (int64_t)n_tokens * s->sel_stride),
                a_view(s->d_sel_counts,   0, n_tokens),
                a_view(s->d_union_blocks, 0, (int64_t)n_qg * Q4_UNION_STRIDE),
                a_view(s->d_union_counts, 0, n_qg)
            };
            if (q4_call(s, Q4K_QSA_UNION4, n_qg, 8, auni)) return 1;
        }
        PcArg afa4[16] = {
            a_int(n_tokens), a_int(past_len), a_int(dense_flash), a_int(Q4_UNION_STRIDE),
            a_int(s->kv_mode), a_int(hd), a_int(n_head_kv), a_int(gqa_r), a_int(1),
            a_view(s->d_attn_q,       0, (int64_t)n_tokens * n_head * hd),
            a_view(s->d_attn_gate,    0, (int64_t)n_tokens * n_head * hd),
            a_view(s->d_kv_k[as],     0, kv_cap_elems),
            a_view(s->d_kv_v[as],     0, kv_cap_elems),
            a_view(s->d_union_blocks, 0, (int64_t)n_qg * Q4_UNION_STRIDE),
            a_view(s->d_union_counts, 0, n_qg),
            a_view(s->d_attn_cur,     0, (int64_t)n_tokens * n_head * hd)
        };
        if (q4_call(s, Q4K_SM120_FA4_QSA, (int64_t)n_qg * n_head_kv, 16, afa4)) return 1;
    } else if (can_fa3) {
        int n_qg = dense_flash ? ((n_tokens + 7) / 8) : ((n_tokens + 3) / 4);
        if (!dense_flash) {
            PcArg auni[8] = {
                a_int(n_tokens), a_int(past_len), a_int(s->sel_stride), a_int(Q4_UNION_STRIDE),
                a_view(s->d_sel_indices,  0, (int64_t)n_tokens * s->sel_stride),
                a_view(s->d_sel_counts,   0, n_tokens),
                a_view(s->d_union_blocks, 0, (int64_t)n_qg * Q4_UNION_STRIDE),
                a_view(s->d_union_counts, 0, n_qg)
            };
            if (q4_call(s, Q4K_QSA_UNION4, n_qg, 8, auni)) return 1;
        }
        PcArg afa3[17] = {
            a_int(n_tokens), a_int(past_len), a_int(dense_flash), a_int(Q4_UNION_STRIDE),
            a_int(s->kv_mode), a_int(hd), a_int(n_head_kv), a_int(0),
            a_view(s->d_grids,        0, 1),
            a_view(s->d_grids,        0, 1),
            a_view(s->d_attn_q,       0, (int64_t)n_tokens * n_head * hd),
            a_view(s->d_attn_gate,    0, (int64_t)n_tokens * n_head * hd),
            a_view(s->d_kv_k[as],     0, kv_cap_elems),
            a_view(s->d_kv_v[as],     0, kv_cap_elems),
            a_view(s->d_union_blocks, 0, (int64_t)n_qg * Q4_UNION_STRIDE),
            a_view(s->d_union_counts, 0, n_qg),
            a_view(s->d_attn_cur,     0, (int64_t)n_tokens * n_head * hd)
        };
        if (q4_call(s, Q4K_SM90_FA3_QSA, (int64_t)n_qg * n_head_kv, 17, afa3)) return 1;
    } else if (can_flash4) {
        int n_qg = (n_tokens + 3) / 4;
        if (!dense_flash) {
            PcArg auni[8] = {
                a_int(n_tokens), a_int(past_len), a_int(s->sel_stride), a_int(Q4_UNION_STRIDE),
                a_view(s->d_sel_indices,  0, (int64_t)n_tokens * s->sel_stride),
                a_view(s->d_sel_counts,   0, n_tokens),
                a_view(s->d_union_blocks, 0, (int64_t)n_qg * Q4_UNION_STRIDE),
                a_view(s->d_union_counts, 0, n_qg)
            };
            if (q4_call(s, Q4K_QSA_UNION4, n_qg, 8, auni)) return 1;
        }
        PcArg afl[12] = {
            a_int(n_tokens), a_int(past_len), a_int(dense_flash), a_int(Q4_UNION_STRIDE), a_int(s->kv_mode),
            a_view(s->d_attn_q,       0, (int64_t)n_tokens * n_head * hd),
            a_view(s->d_attn_gate,    0, (int64_t)n_tokens * n_head * hd),
            a_view(s->d_kv_k[as],     0, kv_cap_elems),
            a_view(s->d_kv_v[as],     0, kv_cap_elems),
            a_view(s->d_union_blocks, 0, (int64_t)n_qg * Q4_UNION_STRIDE),
            a_view(s->d_union_counts, 0, n_qg),
            a_view(s->d_attn_cur,     0, (int64_t)n_tokens * n_head * hd)
        };
        if (q4_call(s, Q4K_QSA_FLASH_TILE4, (int64_t)n_qg * n_head_kv, 12, afl)) return 1;
    } else {
        int n_splits = (n_tokens <= Q4_VERIFY_SLOTS) ? Q4_ATTN_SPLITS : 4;
        int do_attn_q8_all = ((!s->use_mma_bf16 || n_tokens < 16) &&
                              n_tokens <= Q4_SK_BATCH && ((n_head * hd) & 31) == 0 && (hd & 31) == 0) ? 1 : 0;
        for (int t0 = 0; t0 < n_tokens; t0 += Q4_SK_BATCH) {
            int sub_a = (n_tokens - t0 > Q4_SK_BATCH) ? Q4_SK_BATCH : (n_tokens - t0);
            uint64_t q_off_b = (uint64_t)t0 * (uint64_t)(n_head * hd) * sizeof(float);
            PcArg ask[20] = {
                a_int(n_head), a_int(n_head_kv), a_int(hd), a_int(n_splits), a_int(s->sel_stride),
                a_int(s->kv_mode), a_int(dyn_graph_mode ? 0 : (past_len + t0)),
                a_int(dyn_graph_mode ? n_tokens : 0), a_int(dense_flash), a_int(use_tree_mask),
                a_view(s->d_attn_q, q_off_b, (int64_t)sub_a * n_head * hd),
                a_view(s->d_kv_k[as], 0, kv_cap_elems),
                a_view(s->d_kv_v[as], 0, kv_cap_elems),
                a_view(s->d_pos3d, (uint64_t)t0 * 3ULL * sizeof(int32_t), (int64_t)(n_tokens - t0) * 3 + 4),
                a_view(s->d_sel_indices, (uint64_t)t0 * (uint64_t)s->sel_stride * sizeof(int32_t), (int64_t)sub_a * s->sel_stride),
                a_view(s->d_sel_counts,  (uint64_t)t0 * sizeof(int32_t), sub_a),
                a_view(s->d_tree_masks,  0, 16),
                a_view(s->d_sk_max, 0, (int64_t)sub_a * n_head * n_splits),
                a_view(s->d_sk_sum, 0, (int64_t)sub_a * n_head * n_splits),
                a_view(s->d_sk_out, 0, (int64_t)sub_a * n_head * n_splits * hd)
            };
            if (q4_call(s, Q4K_ATTN_GQA_SK, (int64_t)sub_a * n_head * n_splits, 20, ask)) return 1;

            int do_q8 = (do_attn_q8_all && t0 == 0) ? 1 : 0;
            int64_t out_blks = do_q8 ? ((int64_t)sub_a * ((n_head * hd) >> 5)) : 1;
            PcArg ared[11] = {
                a_int(hd), a_int(n_splits), a_int(s->kv_mode), a_int(do_q8),
                a_view(s->d_sk_max, 0, (int64_t)sub_a * n_head * n_splits),
                a_view(s->d_sk_sum, 0, (int64_t)sub_a * n_head * n_splits),
                a_view(s->d_sk_out, 0, (int64_t)sub_a * n_head * n_splits * hd),
                a_view(s->d_attn_gate, q_off_b, (int64_t)sub_a * n_head * hd),
                a_view(s->d_attn_cur,  q_off_b, (int64_t)sub_a * n_head * hd),
                a_view(s->d_x_q8_qs, 0, out_blks * 8),
                a_view(s->d_x_q8_dm, 0, out_blks)
            };
            if (q4_call(s, Q4K_ATTN_SK_REDUCE, (int64_t)sub_a * n_head, 11, ared)) return 1;
        }
        if (do_attn_q8_all) {
            s->x_q8_ready_buf  = s->d_attn_cur;
            s->x_q8_ready_off  = 0;
            s->x_q8_ready_ntok = n_tokens;
            s->x_q8_ready_cols = n_head * hd;
        }
    }

    if (d_res_hc && d_inj && out_did_gr_write && n_tokens <= 8 && hc == 4 &&
        L->attn_output.rows == n_embd && !q4_sgmv_hooks_active(s) && !find_cuda_2d_lora_bind(s, &L->attn_output) &&
        s->cur_gate_ctrl == s->d_always_one) {
        int tc_m = (s->use_sm90_fp8 && L->attn_output.is_fp8 && L->attn_output.is_swizzle64b) ? 10 :
                   ((s->use_sm120_nvfp4 && L->attn_output.is_mxfp8 && L->attn_output.is_swizzle64b) ? 11 :
                    ((s->use_sm120_nvfp4 && L->attn_output.is_nvfp4 && L->attn_output.is_swizzle64b) ? 12 : 0));
        if (tc_m >= 10 && (L->attn_output.cols & 127) == 0) {
            uint32_t gsb = 0; memcpy(&gsb, &L->attn_output.nvfp4_gscale, 4);
            int64_t neg_off = -(int64_t)(((uint64_t)gsb << 8) | (uint32_t)tc_m);
            PcBuffer wd = (tc_m == 10) ? L->attn_output.fp8_dev : ((tc_m == 11) ? L->attn_output.mxfp8_dev : L->attn_output.nvfp4_dev);
            PcBuffer ws = (tc_m == 10) ? L->attn_output.fp8_scales : ((tc_m == 11) ? L->attn_output.mxfp8_scales : L->attn_output.nvfp4_scales);
            int64_t w_cnt = L->attn_output.rows * ((tc_m == 12) ? (L->attn_output.cols >> 3) : (L->attn_output.cols >> 2));
            int64_t s_cnt = L->attn_output.rows * ((tc_m == 12) ? (L->attn_output.cols >> 5) : (L->attn_output.cols >> 6));
            PcArg agrt[10] = {
                a_int(L->attn_output.rows), a_int(L->attn_output.cols), a_int(n_tokens), a_int(neg_off),
                a_view(wd, 0, w_cnt), a_view(ws, 0, s_cnt),
                a_view(s->d_attn_cur, 0, (int64_t)n_tokens * L->attn_output.cols),
                a_view(L->attn_output.nvfp4_inv_pqs ? L->attn_output.nvfp4_inv_pqs : s->d_always_one, 0, L->attn_output.nvfp4_inv_pqs ? L->attn_output.cols : 1),
                a_view(d_inj, 0, (int64_t)n_tokens * hc), a_view(d_res_hc, 0, (int64_t)n_tokens * hc_dim)
            };
            if (q4_call(s, Q4K_DP4A_Q8S_GR_WRITE, (L->attn_output.rows + 7) >> 3, 10, agrt)) return 1;
            *out_did_gr_write = 1;
            return 0;
        }
    }
    if (d_res_hc && d_inj && out_did_gr_write && n_tokens <= 8 && hc == 4 &&
        L->attn_output.rows == n_embd && !q4_sgmv_hooks_active(s) && !find_cuda_2d_lora_bind(s, &L->attn_output) &&
        s->cur_gate_ctrl == s->d_always_one &&
        ((L->attn_output.qtype == QWEN4_GGML_Q4_S4 && L->attn_output.dev && (L->attn_output.cols & 255) == 0) ||
         (L->attn_output.is_q8s == 1 && (L->attn_output.cols & 511) == 0 && !(s->use_sm90_fp8 && L->attn_output.is_fp8)))) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, s->d_attn_cur, 0, L->attn_output.cols, n_tokens, &x_blk_base) == 0) {
            int64_t sb = (int64_t)n_tokens * (L->attn_output.cols >> 5);
            if (L->attn_output.is_q8s == 1) {
                PcArg agr8[10] = {
                    a_int(L->attn_output.rows), a_int(L->attn_output.cols), a_int(n_tokens), a_int(L->attn_output.q8s_blk_off),
                    a_view(s->d_hc_q8s_qs, 0, s->hc_q8s_blocks * 8),
                    a_view(s->d_hc_q8s_ds, 0, s->hc_q8s_blocks),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)n_tokens * hc),
                    a_view(d_res_hc, 0, (int64_t)n_tokens * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q8S_GR_WRITE, (L->attn_output.rows + 3) / 4, 10, agr8)) return 1;
            } else {
                PcArg agr[8] = {
                    a_int(L->attn_output.rows), a_int(L->attn_output.cols), a_int(n_tokens),
                    a_view(L->attn_output.dev, 0, (int64_t)(L->attn_output.nbytes / 4)),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)n_tokens * hc),
                    a_view(d_res_hc, 0, (int64_t)n_tokens * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q4S4_GR_WRITE, (L->attn_output.rows + 7) / 8, 8, agr)) return 1;
            }
            *out_did_gr_write = 1;
            return 0;
        }
    }

    if (q4_launch_mm(s, &L->attn_output, s->d_attn_cur, 0, d_out, 0, n_tokens, 1.0f, 0)) return 1;
    if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
        if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_OUTPUT, s->d_attn_cur, 0, d_out, 0,
                                n_tokens, (int)(n_head * hd), (int)n_embd, (int)n_embd, 0, 1, 1.0f)) return 1;
    }
    return 0;
}

static int q4_run_qsa_layer(Qwen4Session *s, const Q4CudaLayer *L, int il, int n_tokens,
                            int past_len, int dyn_graph_mode, int graph_btiles,
                            PcBuffer d_cell_pos, PcBuffer d_cur_in, PcBuffer d_out,
                            PcBuffer d_inj, PcBuffer d_res_hc, int *out_did_gr_write) {
    return q4_run_qsa_layer_ex(s, L, il, n_tokens, past_len, dyn_graph_mode, graph_btiles, 0,
                               d_cell_pos, d_cur_in, d_out, d_inj, d_res_hc, out_did_gr_write);
}

static const Q4CudaLoraBind *find_cuda_moe_lora_bind(const Qwen4Session *s, const Q4GpuTensor *w) {
    if (!s || s->n_lora_binds <= 0 || !s->lora_binds || !s->d_lora_r || !w || !w->present) return NULL;
    const Q4CudaLoraBind *binds = (const Q4CudaLoraBind *)s->lora_binds;
    for (int i = 0; i < s->n_lora_binds; i++) {
        if ((binds[i].target == w || (size_t)((const char *)w - (const char *)s) == binds[i].target_off) && binds[i].ndims == 3) return &binds[i];
    }
    return NULL;
}

static int q4_launch_moe_lora_gu(Qwen4Session *s, const Q4CudaLoraBind *b_gu,
                                 const Q4CudaLoraBind *b_g, const Q4CudaLoraBind *b_u,
                                 PcBuffer d_ids, uint64_t ids_off,
                                 PcBuffer d_x, uint64_t x_off,
                                 PcBuffer d_gu_out, int n_tokens, int n_used, int n_embd, int n_ff_ex) {
    int total_slots = n_tokens * n_used;
    int64_t gu_tot = (int64_t)total_slots * 2 * n_ff_ex;
    if (pc_fill(d_gu_out, 0, (size_t)gu_tot, s->stream) != PC_OK) return 1;
    if (b_gu) {
        int64_t r_cnt = (int64_t)total_slots * b_gu->rank_pad;
        PcArg aa[9] = {
            a_int(total_slots), a_int(n_used), a_int(b_gu->rank_pad), a_int(b_gu->in_dim), a_int(1),
            a_view(d_ids, ids_off, total_slots),
            a_view(b_gu->w_a.dev, 0, (int64_t)(b_gu->w_a.nbytes / 4)),
            a_view(d_x, x_off, (int64_t)n_tokens * n_embd),
            a_view(s->d_lora_r, 0, r_cnt)
        };
        if (q4_call(s, Q4K_MOE_LORA_A, r_cnt, 9, aa)) return 1;
        PcArg ab[10] = {
            a_int(total_slots), a_int(b_gu->out_dim), a_int(b_gu->rank_pad), a_int(2 * n_ff_ex), a_int(0), a_int(0),
            a_view(d_ids, ids_off, total_slots),
            a_view(b_gu->w_b.dev, 0, (int64_t)(b_gu->w_b.nbytes / 4)),
            a_view(s->d_lora_r, 0, r_cnt),
            a_view(d_gu_out, 0, gu_tot)
        };
        if (q4_call(s, Q4K_MOE_LORA_B, (int64_t)total_slots * b_gu->out_dim, 10, ab)) return 1;
    } else {
        if (b_g) {
            int64_t r_cnt = (int64_t)total_slots * b_g->rank_pad;
            PcArg aa[9] = {
                a_int(total_slots), a_int(n_used), a_int(b_g->rank_pad), a_int(b_g->in_dim), a_int(1),
                a_view(d_ids, ids_off, total_slots),
                a_view(b_g->w_a.dev, 0, (int64_t)(b_g->w_a.nbytes / 4)),
                a_view(d_x, x_off, (int64_t)n_tokens * n_embd),
                a_view(s->d_lora_r, 0, r_cnt)
            };
            if (q4_call(s, Q4K_MOE_LORA_A, r_cnt, 9, aa)) return 1;
            PcArg ab[10] = {
                a_int(total_slots), a_int(n_ff_ex), a_int(b_g->rank_pad), a_int(2 * n_ff_ex), a_int(0), a_int(0),
                a_view(d_ids, ids_off, total_slots),
                a_view(b_g->w_b.dev, 0, (int64_t)(b_g->w_b.nbytes / 4)),
                a_view(s->d_lora_r, 0, r_cnt),
                a_view(d_gu_out, 0, gu_tot)
            };
            if (q4_call(s, Q4K_MOE_LORA_B, (int64_t)total_slots * n_ff_ex, 10, ab)) return 1;
        }
        if (b_u) {
            int64_t r_cnt = (int64_t)total_slots * b_u->rank_pad;
            PcArg aa[9] = {
                a_int(total_slots), a_int(n_used), a_int(b_u->rank_pad), a_int(b_u->in_dim), a_int(1),
                a_view(d_ids, ids_off, total_slots),
                a_view(b_u->w_a.dev, 0, (int64_t)(b_u->w_a.nbytes / 4)),
                a_view(d_x, x_off, (int64_t)n_tokens * n_embd),
                a_view(s->d_lora_r, 0, r_cnt)
            };
            if (q4_call(s, Q4K_MOE_LORA_A, r_cnt, 9, aa)) return 1;
            PcArg ab[10] = {
                a_int(total_slots), a_int(n_ff_ex), a_int(b_u->rank_pad), a_int(2 * n_ff_ex), a_int(n_ff_ex), a_int(0),
                a_view(d_ids, ids_off, total_slots),
                a_view(b_u->w_b.dev, 0, (int64_t)(b_u->w_b.nbytes / 4)),
                a_view(s->d_lora_r, 0, r_cnt),
                a_view(d_gu_out, 0, gu_tot)
            };
            if (q4_call(s, Q4K_MOE_LORA_B, (int64_t)total_slots * n_ff_ex, 10, ab)) return 1;
        }
    }
    return 0;
}

static int q4_launch_moe_lora_down(Qwen4Session *s, const Q4CudaLoraBind *b_d,
                                   PcBuffer d_ids, uint64_t ids_off,
                                   PcBuffer d_wts, uint64_t wts_off,
                                   PcBuffer d_hid, uint64_t hid_off,
                                   PcBuffer d_out, uint64_t out_off,
                                   int n_tokens, int n_used, int n_embd, int n_ff_ex) {
    if (!b_d) return 0;
    int total_slots = n_tokens * n_used;
    int64_t r_cnt = (int64_t)total_slots * b_d->rank_pad;
    PcArg aa[9] = {
        a_int(total_slots), a_int(n_used), a_int(b_d->rank_pad), a_int(b_d->in_dim), a_int(0),
        a_view(d_ids, ids_off, total_slots),
        a_view(b_d->w_a.dev, 0, (int64_t)(b_d->w_a.nbytes / 4)),
        a_view(d_hid, hid_off, (int64_t)total_slots * n_ff_ex),
        a_view(s->d_lora_r, 0, r_cnt)
    };
    if (q4_call(s, Q4K_MOE_LORA_A, r_cnt, 9, aa)) return 1;
    PcArg ab[9] = {
        a_int(n_tokens), a_int(n_used), a_int(n_embd), a_int(b_d->rank_pad),
        a_view(d_ids, ids_off, total_slots),
        a_view(d_wts, wts_off, total_slots),
        a_view(b_d->w_b.dev, 0, (int64_t)(b_d->w_b.nbytes / 4)),
        a_view(s->d_lora_r, 0, r_cnt),
        a_view(d_out, out_off, (int64_t)n_tokens * n_embd)
    };
    return q4_call(s, Q4K_MOE_LORA_B_DOWN, (int64_t)n_tokens * n_embd, 9, ab);
}

static int q4_run_moe_layer(Qwen4Session *s, const Q4CudaLayer *L, int il, int n_tokens,
                            PcBuffer d_cur_in, PcBuffer d_out) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;

    /* Dense FFN fallback if n_expert == 0 */
    if (!L->ffn_gate_inp.present) {
        int64_t n_ff = L->ffn_gate.rows;
        if (q4_launch_mm(s, &L->ffn_gate, d_cur_in, 0, s->d_shexp_gate, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_launch_mm(s, &L->ffn_up, d_cur_in, 0, s->d_shexp_up, 0, n_tokens, 1.0f, 0)) return 1;
        int64_t tot = (int64_t)n_tokens * n_ff;
        PcArg asw[4] = {
            a_int(tot),
            a_view(s->d_shexp_gate, 0, tot),
            a_view(s->d_shexp_up, 0, tot),
            a_view(s->d_shexp_mid, 0, tot)
        };
        if (q4_call(s, Q4K_SWIGLU_MUL, tot, 4, asw)) return 1;
        return q4_launch_mm(s, &L->ffn_down, s->d_shexp_mid, 0, d_out, 0, n_tokens, 1.0f, 0);
    }

    int64_t n_exp   = hp->n_expert;
    int64_t n_used  = hp->n_expert_used;
    int64_t n_ff_ex = (hp->n_ff_exp_arr[il] > 0) ? hp->n_ff_exp_arr[il] : hp->n_ff_exp;
    float   w_scale = hp->has_expert_weights_scale ? hp->expert_weights_scale : 1.0f;

    if (q4_launch_mm(s, &L->ffn_gate_inp, d_cur_in, 0, s->d_moe_logits, 0, n_tokens, 1.0f, 0)) return 1;

    PcArg aroute[6] = {
        a_int(n_exp), a_int(n_used), a_f32(w_scale),
        a_view(s->d_moe_logits, 0, (int64_t)n_tokens * n_exp),
        a_view(s->d_moe_ids, 0, (int64_t)n_tokens * n_used),
        a_view(s->d_moe_wts, 0, (int64_t)n_tokens * n_used)
    };
    if (q4_call(s, Q4K_MOE_ROUTER, n_tokens, 6, aroute)) return 1;

    int has_shexp = L->ffn_up_shexp.present ? 1 : 0;
    if (has_shexp) {
        int64_t n_ff_sh = L->ffn_up_shexp.rows;
        if (q4_launch_mm(s, &L->ffn_gate_shexp, d_cur_in, 0, s->d_shexp_gate, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_launch_mm(s, &L->ffn_up_shexp, d_cur_in, 0, s->d_shexp_up, 0, n_tokens, 1.0f, 0)) return 1;
        int64_t tot_sh = (int64_t)n_tokens * n_ff_sh;
        PcArg asw[4] = {
            a_int(tot_sh),
            a_view(s->d_shexp_gate, 0, tot_sh),
            a_view(s->d_shexp_up, 0, tot_sh),
            a_view(s->d_shexp_mid, 0, tot_sh)
        };
        if (q4_call(s, Q4K_SWIGLU_MUL, tot_sh, 4, asw)) return 1;
        if (q4_launch_mm(s, &L->ffn_down_shexp, s->d_shexp_mid, 0, s->d_shexp_out, 0, n_tokens, 1.0f, 0)) return 1;
        if (q4_launch_mm(s, &L->ffn_gate_inp_shexp, d_cur_in, 0, s->d_shexp_inpg, 0, n_tokens, 1.0f, 0)) return 1;
    }

    int merged_gu = L->ffn_gate_up_exps.present ? 1 : 0;
    const Q4GpuTensor *g_ten = merged_gu ? &L->ffn_gate_up_exps : &L->ffn_gate_exps;
    const Q4GpuTensor *u_ten = merged_gu ? &L->ffn_gate_up_exps : &L->ffn_up_exps;
    const Q4GpuTensor *d_ten = &L->ffn_down_exps;

    int64_t gu_groups   = (int64_t)n_tokens * n_used * ((n_ff_ex + 15) / 16);
    int64_t down_groups = (int64_t)n_tokens * ((n_embd + 15) / 16);
    int64_t grid_cnt    = (int64_t)QWEN4_GRID_TOTAL_U32;
    const Q4CudaLoraBind *b_gu = merged_gu ? find_cuda_moe_lora_bind(s, &L->ffn_gate_up_exps) : NULL;
    const Q4CudaLoraBind *b_g  = merged_gu ? NULL : find_cuda_moe_lora_bind(s, &L->ffn_gate_exps);
    const Q4CudaLoraBind *b_u  = merged_gu ? NULL : find_cuda_moe_lora_bind(s, &L->ffn_up_exps);
    const Q4CudaLoraBind *b_d  = find_cuda_moe_lora_bind(s, &L->ffn_down_exps);
    const int has_gu_lora = (b_gu != NULL || b_g != NULL || b_u != NULL);
    PcBuffer d_gu_lora = s->d_lora_r + (uint64_t)Q4_MAX_BATCH * 8ULL * 256ULL * sizeof(float);

    if (!d_ten->host_offload) {
        /* 100% GPU-resident MoE fast path */
        if (has_gu_lora) {
            if (q4_launch_moe_lora_gu(s, b_gu, b_g, b_u, s->d_moe_ids, 0, d_cur_in, 0,
                                      d_gu_lora, n_tokens, (int)n_used, (int)n_embd, (int)n_ff_ex)) return 1;
            PcArg agu[15] = {
                a_int(n_used), a_int(n_embd), a_int(n_ff_ex), a_int(merged_gu),
                a_int((int64_t)g_ten->qtype), a_int(g_ten->row_bytes),
                a_int((int64_t)u_ten->qtype), a_int(u_ten->row_bytes),
                a_view(g_ten->dev, 0, g_ten->u16_count),
                a_view(u_ten->dev, 0, u_ten->u16_count),
                a_view(s->d_grids, 0, grid_cnt),
                a_view(s->d_moe_ids, 0, (int64_t)n_tokens * n_used),
                a_view(d_cur_in, 0, (int64_t)n_tokens * n_embd),
                a_view(d_gu_lora, 0, (int64_t)n_tokens * n_used * 2 * n_ff_ex),
                a_view(s->d_moe_hidden, 0, (int64_t)n_tokens * n_used * n_ff_ex)
            };
            if (q4_call(s, Q4K_MOE_UP_GATE_LORA, gu_groups, 15, agu)) return 1;
        } else {
            PcArg agu[14] = {
                a_int(n_used), a_int(n_embd), a_int(n_ff_ex), a_int(merged_gu),
                a_int((int64_t)g_ten->qtype), a_int(g_ten->row_bytes),
                a_int((int64_t)u_ten->qtype), a_int(u_ten->row_bytes),
                a_view(g_ten->dev, 0, g_ten->u16_count),
                a_view(u_ten->dev, 0, u_ten->u16_count),
                a_view(s->d_grids, 0, grid_cnt),
                a_view(s->d_moe_ids, 0, (int64_t)n_tokens * n_used),
                a_view(d_cur_in, 0, (int64_t)n_tokens * n_embd),
                a_view(s->d_moe_hidden, 0, (int64_t)n_tokens * n_used * n_ff_ex)
            };
            if (q4_call(s, Q4K_MOE_UP_GATE, gu_groups, 14, agu)) return 1;
        }

        PcArg adown[14] = {
            a_int(n_used), a_int(n_embd), a_int(n_ff_ex),
            a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes), a_int(has_shexp),
            a_view(d_ten->dev, 0, d_ten->u16_count),
            a_view(s->d_grids, 0, grid_cnt),
            a_view(s->d_moe_ids, 0, (int64_t)n_tokens * n_used),
            a_view(s->d_moe_wts, 0, (int64_t)n_tokens * n_used),
            a_view(s->d_moe_hidden, 0, (int64_t)n_tokens * n_used * n_ff_ex),
            a_view(s->d_shexp_out, 0, (int64_t)n_tokens * n_embd),
            a_view(s->d_shexp_inpg, 0, n_tokens),
            a_view(d_out, 0, (int64_t)n_tokens * n_embd)
        };
        if (q4_call(s, Q4K_MOE_DOWN_ACCUM, down_groups, 14, adown)) return 1;
        if (b_d && q4_launch_moe_lora_down(s, b_d, s->d_moe_ids, 0, s->d_moe_wts, 0,
                                           s->d_moe_hidden, 0, d_out, 0,
                                           n_tokens, (int)n_used, (int)n_embd, (int)n_ff_ex)) return 1;
        return 0;
    }

    /* Hybrid host-mmap MoE streaming path (zero OOM on 16 GB / 24 GB VRAM!) */
    if (n_tokens <= 4) {
        /* Active-expert gather: transfer ONLY the 8*T selected experts (~3% of layer bytes!) */
        int n_sel = n_tokens * (int)n_used;
        if (pc_download(s->h_exp_ids_pinned, s->d_moe_ids, (size_t)n_sel * sizeof(int32_t), s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) {
            q4_sess_err(s, "hybrid MoE router ID download failed: %s", pc_log());
            return 1;
        }
        size_t g_exp_b = (size_t)(merged_gu ? (2 * n_ff_ex) : n_ff_ex) * (size_t)g_ten->row_bytes;
        size_t u_exp_b = merged_gu ? 0 : ((size_t)n_ff_ex * (size_t)u_ten->row_bytes);
        size_t d_exp_b = (size_t)n_embd * (size_t)d_ten->row_bytes;

        uint8_t *hg = s->h_exp_stage_pinned;
        uint8_t *hu = hg + s->exp_stage_cap_bytes;
        uint8_t *hd = hu + s->exp_stage_cap_bytes;

        for (int i = 0; i < n_sel; i++) {
            int eid = s->h_exp_ids_pinned[i];
            if (eid < 0 || eid >= (int)n_exp) eid = 0;
            memcpy(hg + (size_t)i * g_exp_b, g_ten->host_ptr + (size_t)eid * g_exp_b, g_exp_b);
            if (!merged_gu) {
                memcpy(hu + (size_t)i * u_exp_b, u_ten->host_ptr + (size_t)eid * u_exp_b, u_exp_b);
            }
            memcpy(hd + (size_t)i * d_exp_b, d_ten->host_ptr + (size_t)eid * d_exp_b, d_exp_b);
        }

        if (pc_upload(s->d_exp_stage_gu, hg, (size_t)n_sel * g_exp_b, s->stream) != PC_OK ||
            (!merged_gu && pc_upload(s->d_exp_stage_up, hu, (size_t)n_sel * u_exp_b, s->stream) != PC_OK) ||
            pc_upload(s->d_exp_stage_down, hd, (size_t)n_sel * d_exp_b, s->stream) != PC_OK) {
            q4_sess_err(s, "hybrid MoE active-expert upload failed: %s", pc_log());
            return 1;
        }

        PcBuffer u_buf = merged_gu ? s->d_exp_stage_gu : s->d_exp_stage_up;
        int64_t  u_cnt = (int64_t)((merged_gu ? ((size_t)n_sel * g_exp_b) : ((size_t)n_sel * u_exp_b)) / 2);

        PcArg agu[14] = {
            a_int(n_used), a_int(n_embd), a_int(n_ff_ex), a_int(merged_gu),
            a_int((int64_t)g_ten->qtype), a_int(g_ten->row_bytes),
            a_int((int64_t)u_ten->qtype), a_int(u_ten->row_bytes),
            a_view(s->d_exp_stage_gu, 0, (int64_t)(((size_t)n_sel * g_exp_b) / 2)),
            a_view(u_buf, 0, u_cnt),
            a_view(s->d_grids, 0, grid_cnt),
            a_view(s->d_exp_remap_ids, 0, n_sel),
            a_view(d_cur_in, 0, (int64_t)n_tokens * n_embd),
            a_view(s->d_moe_hidden, 0, (int64_t)n_tokens * n_used * n_ff_ex)
        };
        if (q4_call(s, Q4K_MOE_UP_GATE, gu_groups, 14, agu)) return 1;

        PcArg adown[14] = {
            a_int(n_used), a_int(n_embd), a_int(n_ff_ex),
            a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes), a_int(has_shexp),
            a_view(s->d_exp_stage_down, 0, (int64_t)(((size_t)n_sel * d_exp_b) / 2)),
            a_view(s->d_grids, 0, grid_cnt),
            a_view(s->d_exp_remap_ids, 0, n_sel),
            a_view(s->d_moe_wts, 0, (int64_t)n_tokens * n_used),
            a_view(s->d_moe_hidden, 0, (int64_t)n_tokens * n_used * n_ff_ex),
            a_view(s->d_shexp_out, 0, (int64_t)n_tokens * n_embd),
            a_view(s->d_shexp_inpg, 0, n_tokens),
            a_view(d_out, 0, (int64_t)n_tokens * n_embd)
        };
        return q4_call(s, Q4K_MOE_DOWN_ACCUM, down_groups, 14, adown);
    }

    /* Batched prefill (T > 4) on offloaded layer: stage matrices through d_moe_full_stage + d_exp_stage */
    if (merged_gu) {
        if (pc_upload(s->d_moe_full_stage, g_ten->host_ptr, (size_t)g_ten->nbytes, s->stream) != PC_OK) return 1;
        PcArg agu[14] = {
            a_int(n_used), a_int(n_embd), a_int(n_ff_ex), a_int(1),
            a_int((int64_t)g_ten->qtype), a_int(g_ten->row_bytes),
            a_int((int64_t)g_ten->qtype), a_int(g_ten->row_bytes),
            a_view(s->d_moe_full_stage, 0, g_ten->u16_count),
            a_view(s->d_moe_full_stage, 0, g_ten->u16_count),
            a_view(s->d_grids, 0, grid_cnt),
            a_view(s->d_moe_ids, 0, (int64_t)n_tokens * n_used),
            a_view(d_cur_in, 0, (int64_t)n_tokens * n_embd),
            a_view(s->d_moe_hidden, 0, (int64_t)n_tokens * n_used * n_ff_ex)
        };
        if (q4_call(s, Q4K_MOE_UP_GATE, gu_groups, 14, agu)) return 1;
    } else {
        /* Split T > 4 into chunks of 4 tokens using active-expert gather so zero extra VRAM is needed! */
        for (int t0 = 0; t0 < n_tokens; t0 += 4) {
            int sub_t = (t0 + 4 <= n_tokens) ? 4 : (n_tokens - t0);
            int n_sel = sub_t * (int)n_used;
            if (pc_download(s->h_exp_ids_pinned, s->d_moe_ids + (uint64_t)(t0 * n_used * 4),
                            (size_t)n_sel * sizeof(int32_t), s->stream) != PC_OK ||
                pc_sync_stream(s->stream) != PC_OK) return 1;

            size_t g_exp_b = (size_t)n_ff_ex * (size_t)g_ten->row_bytes;
            size_t u_exp_b = (size_t)n_ff_ex * (size_t)u_ten->row_bytes;
            size_t d_exp_b = (size_t)n_embd * (size_t)d_ten->row_bytes;
            uint8_t *hg = s->h_exp_stage_pinned;
            uint8_t *hu = hg + s->exp_stage_cap_bytes;
            uint8_t *hd = hu + s->exp_stage_cap_bytes;
            for (int i = 0; i < n_sel; i++) {
                int eid = s->h_exp_ids_pinned[i];
                if (eid < 0 || eid >= (int)n_exp) eid = 0;
                memcpy(hg + (size_t)i * g_exp_b, g_ten->host_ptr + (size_t)eid * g_exp_b, g_exp_b);
                memcpy(hu + (size_t)i * u_exp_b, u_ten->host_ptr + (size_t)eid * u_exp_b, u_exp_b);
                memcpy(hd + (size_t)i * d_exp_b, d_ten->host_ptr + (size_t)eid * d_exp_b, d_exp_b);
            }
            if (pc_upload(s->d_exp_stage_gu, hg, (size_t)n_sel * g_exp_b, s->stream) != PC_OK ||
                pc_upload(s->d_exp_stage_up, hu, (size_t)n_sel * u_exp_b, s->stream) != PC_OK ||
                pc_upload(s->d_exp_stage_down, hd, (size_t)n_sel * d_exp_b, s->stream) != PC_OK) return 1;

            PcArg agu[14] = {
                a_int(n_used), a_int(n_embd), a_int(n_ff_ex), a_int(0),
                a_int((int64_t)g_ten->qtype), a_int(g_ten->row_bytes),
                a_int((int64_t)u_ten->qtype), a_int(u_ten->row_bytes),
                a_view(s->d_exp_stage_gu, 0, (int64_t)(((size_t)n_sel * g_exp_b) / 2)),
                a_view(s->d_exp_stage_up, 0, (int64_t)(((size_t)n_sel * u_exp_b) / 2)),
                a_view(s->d_grids, 0, grid_cnt),
                a_view(s->d_exp_remap_ids, 0, n_sel),
                a_view(d_cur_in, (uint64_t)t0 * (uint64_t)n_embd * 4ULL, (int64_t)sub_t * n_embd),
                a_view(s->d_moe_hidden, (uint64_t)t0 * (uint64_t)(n_used * n_ff_ex) * 4ULL, (int64_t)sub_t * n_used * n_ff_ex)
            };
            if (q4_call(s, Q4K_MOE_UP_GATE, (int64_t)sub_t * n_used * ((n_ff_ex + 15) / 16), 14, agu)) return 1;

            PcArg adown[14] = {
                a_int(n_used), a_int(n_embd), a_int(n_ff_ex),
                a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes), a_int(has_shexp),
                a_view(s->d_exp_stage_down, 0, (int64_t)(((size_t)n_sel * d_exp_b) / 2)),
                a_view(s->d_grids, 0, grid_cnt),
                a_view(s->d_exp_remap_ids, 0, n_sel),
                a_view(s->d_moe_wts, (uint64_t)t0 * (uint64_t)n_used * 4ULL, (int64_t)sub_t * n_used),
                a_view(s->d_moe_hidden, (uint64_t)t0 * (uint64_t)(n_used * n_ff_ex) * 4ULL, (int64_t)sub_t * n_used * n_ff_ex),
                a_view(s->d_shexp_out, (uint64_t)t0 * (uint64_t)n_embd * 4ULL, (int64_t)sub_t * n_embd),
                a_view(s->d_shexp_inpg, (uint64_t)t0 * 4ULL, sub_t),
                a_view(d_out, (uint64_t)t0 * (uint64_t)n_embd * 4ULL, (int64_t)sub_t * n_embd)
            };
            if (q4_call(s, Q4K_MOE_DOWN_ACCUM, (int64_t)sub_t * ((n_embd + 15) / 16), 14, adown)) return 1;
        }
        return 0;
    }

    if (pc_upload(s->d_moe_full_stage, d_ten->host_ptr, (size_t)d_ten->nbytes, s->stream) != PC_OK) return 1;
    PcArg adown[14] = {
        a_int(n_used), a_int(n_embd), a_int(n_ff_ex),
        a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes), a_int(has_shexp),
        a_view(s->d_moe_full_stage, 0, d_ten->u16_count),
        a_view(s->d_grids, 0, grid_cnt),
        a_view(s->d_moe_ids, 0, (int64_t)n_tokens * n_used),
        a_view(s->d_moe_wts, 0, (int64_t)n_tokens * n_used),
        a_view(s->d_moe_hidden, 0, (int64_t)n_tokens * n_used * n_ff_ex),
        a_view(s->d_shexp_out, 0, (int64_t)n_tokens * n_embd),
        a_view(s->d_shexp_inpg, 0, n_tokens),
        a_view(d_out, 0, (int64_t)n_tokens * n_embd)
    };
    return q4_call(s, Q4K_MOE_DOWN_ACCUM, down_groups, 14, adown);
}

static int q4_launch_merged_router(Qwen4Session *s, const Q4CudaLayer *L, int64_t r_stride, int64_t n_embd,
                                   PcBuffer d_cur_in, int n_tokens) {
    if (L->has_q8s_router) {
        return q4_launch_proj_q8s(s, r_stride, n_embd, L->router_q8s_blk_off,
                                  s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                  d_cur_in, 0, s->d_moe_logits, 0, n_tokens, 1.0f);
    }
    return q4_launch_proj_bf16_u32(s, L->router_rows, n_embd, L->router_u32_off,
                                   d_cur_in, 0, s->d_moe_logits, 0, n_tokens);
}

static int q4_run_moe_layer_hc(Qwen4Session *s, const Q4GpuTensor *L_unused, const Q4CudaLayer *L,
                               int il, int n_tokens, int defer_combine, int save_ring_hc,
                               PcBuffer d_cur_in, PcBuffer d_inj_ffn,
                               PcBuffer *io_res_cur, PcBuffer *io_res_alt) {
    (void)L_unused;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd  = hp->n_embd;
    int64_t hc      = hp->hc_count;
    int64_t hc_dim  = hp->hc_dim;
    int64_t n_exp   = hp->n_expert;
    int64_t n_used  = hp->n_expert_used;
    int64_t n_ff_ex = (hp->n_ff_exp_arr[il] > 0) ? hp->n_ff_exp_arr[il] : hp->n_ff_exp;
    float   w_scale = hp->has_expert_weights_scale ? hp->expert_weights_scale : 1.0f;

    const Q4GpuTensor *d_ten = &L->ffn_down_exps;
    const int has_moe_lora = (s->n_lora_binds > 0 &&
                              (find_cuda_moe_lora_bind(s, &L->ffn_gate_up_exps) != NULL ||
                               find_cuda_moe_lora_bind(s, &L->ffn_gate_exps) != NULL ||
                               find_cuda_moe_lora_bind(s, &L->ffn_up_exps) != NULL ||
                               find_cuda_moe_lora_bind(s, &L->ffn_down_exps) != NULL));
    const int has_router_lora = (s->n_lora_binds > 0 &&
                                 (find_cuda_2d_lora_bind(s, &L->ffn_gate_inp) != NULL ||
                                  find_cuda_2d_lora_bind(s, &L->ffn_gate_inp_shexp) != NULL));
    const int has_shexp_lora = (s->n_lora_binds > 0 &&
                                (find_cuda_2d_lora_bind(s, &L->ffn_gate_shexp) != NULL ||
                                 find_cuda_2d_lora_bind(s, &L->ffn_up_shexp) != NULL ||
                                 find_cuda_2d_lora_bind(s, &L->ffn_down_shexp) != NULL));
    if (!has_moe_lora && !has_router_lora && L->has_merged_router && !d_ten->host_offload && n_exp == 256 && n_used == 8 &&
        (n_embd & 7) == 0 && (n_ff_ex & 7) == 0) {
        int merged_gu = L->ffn_gate_up_exps.present ? 1 : 0;
        const Q4GpuTensor *g_ten = merged_gu ? &L->ffn_gate_up_exps : &L->ffn_gate_exps;
        const Q4GpuTensor *u_ten = merged_gu ? &L->ffn_gate_up_exps : &L->ffn_up_exps;
        int has_shexp = L->ffn_up_shexp.present ? 1 : 0;
        int scale_is_prob = (L->router_rows >= 257) ? 1 : 0;
        int64_t r_stride = L->router_rows;
        int64_t grid_cnt = (int64_t)QWEN4_GRID_TOTAL_U32;
        PcBuffer res_cur = *io_res_cur;

        int can_gu_dp4a = (g_ten->dev && u_ten->dev && (n_embd & 255) == 0 && (g_ten->row_bytes & 1) == 0 && (u_ten->row_bytes & 1) == 0 &&
                           q4_qtype_any_dp4a_supported(g_ten->qtype) && q4_qtype_any_dp4a_supported(u_ten->qtype)) ? 1 : 0;
        int can_dn_dp4a = (d_ten->dev && (n_ff_ex & 255) == 0 && (d_ten->row_bytes & 1) == 0 &&
                           q4_qtype_any_dp4a_supported(d_ten->qtype)) ? 1 : 0;

        /* Blackwell sm_120a native block-scaled NVFP4 Grouped-MoE (m16n8k64) + 512-bit warp-ballot dedup + PDL path! */
        if (s->use_sm120_nvfp4 && g_ten->is_nvfp4 && u_ten->is_nvfp4 && d_ten->is_nvfp4 &&
            (n_embd & 63) == 0 && (n_ff_ex & 63) == 0) {
            int sm120_moe_gemm_min = Q4_VERIFY_SLOTS + 1; /* default 9: keeps DFlash2 B=8 on hoisted warp-ballot dedup SMALL */
            const char *env_mgm120 = getenv("QWEN4_SM120_GEMM_MIN");
            if (env_mgm120 && atoi(env_mgm120) >= 8) sm120_moe_gemm_min = atoi(env_mgm120);
            int64_t g_tot_rows = g_ten->rows * (g_ten->depth > 1 ? g_ten->depth : 1);
            int64_t u_tot_rows = u_ten->rows * (u_ten->depth > 1 ? u_ten->depth : 1);
            int64_t d_tot_rows = d_ten->rows * (d_ten->depth > 1 ? d_ten->depth : 1);
            int64_t n_embd_gu  = g_ten->is_swizzle64b ? -n_embd : n_embd;
            int64_t n_embd_dn  = d_ten->is_swizzle64b ? -n_embd : n_embd;
            if (n_tokens >= sm120_moe_gemm_min && s->cur_gate_ctrl == s->d_always_one) {
                int64_t total_slots = (int64_t)n_tokens * 8;
                int64_t n_chunks    = (total_slots + 255) >> 8;
                int64_t max_mma     = (total_slots < (256 + (total_slots >> 5))) ? total_slots : (256 + (total_slots >> 5));
                int64_t max_dp      = (total_slots < 256) ? total_slots : 256;

                if (q4_launch_merged_router(s, L, r_stride, n_embd, d_cur_in, n_tokens)) return 1;

                PcArg arb[7] = {
                    a_int(n_tokens), a_int(r_stride), a_f32(w_scale),
                    a_view(s->d_moe_logits, 0, (int64_t)n_tokens * r_stride),
                    a_view(s->d_moe_ids,    0, total_slots),
                    a_view(s->d_moe_wts,    0, total_slots),
                    a_view(s->d_shexp_inpg, 0, n_tokens)
                };
                if (q4_call(s, Q4K_MOE_ROUTE_BATCH, (n_tokens + 7) >> 3, 7, arb)) return 1;

                PcArg ahist[3] = {
                    a_int(total_slots),
                    a_view(s->d_moe_ids,       0, total_slots),
                    a_view(s->d_moe_tile_hist, 0, n_chunks * 256)
                };
                if (q4_call(s, Q4K_MOE_HIST, n_chunks, 3, ahist)) return 1;

                PcArg ascan[5] = {
                    a_int(n_chunks),
                    a_view(s->d_moe_tile_hist,  0, n_chunks * 256),
                    a_view(s->d_moe_active_exp, 0, max_dp),
                    a_view(s->d_moe_mma_tiles,  0, max_mma),
                    a_view(s->d_moe_n_active,   0, 4)
                };
                if (q4_call(s, Q4K_MOE_SCAN, 1, 5, ascan)) return 1;

                PcArg aplace[5] = {
                    a_int(total_slots),
                    a_view(s->d_moe_ids,          0, total_slots),
                    a_view(s->d_moe_tile_hist,    0, n_chunks * 256),
                    a_view(s->d_moe_gather_tok,   0, total_slots),
                    a_view(s->d_moe_scatter_slot, 0, total_slots)
                };
                if (q4_call(s, Q4K_MOE_PLACE, n_chunks, 5, aplace)) return 1;

                if (has_shexp) {
                    if (!scale_is_prob && L->ffn_gate_inp_shexp.present) {
                        if (q4_launch_mm(s, &L->ffn_gate_inp_shexp, d_cur_in, 0, s->d_shexp_inpg, 0, n_tokens, 1.0f, 0)) return 1;
                    }
                    int64_t tot_sh = (int64_t)n_tokens * L->ffn_up_shexp.rows;
                    if (s->d_shexp_mid == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
                    if (s->d_shexp_mid == s->x_fp8_ready_buf)   s->x_fp8_ready_buf   = 0;
                    if (s->d_shexp_mid == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
                    if (s->d_shexp_mid == s->x_bf16_ready_buf)  s->x_bf16_ready_buf  = 0;
                    if (s->d_shexp_mid == s->x_q8_ready_buf)    s->x_q8_ready_buf    = 0;
                    if (L->ffn_gate_up_shexp.present && !has_shexp_lora) {
                        if (q4_launch_mm(s, &L->ffn_gate_up_shexp, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
                        PcArg asw[4] = {
                            a_int((n_tokens == 1) ? tot_sh : -tot_sh),
                            a_view(s->d_qkv_buf, 0, 2 * tot_sh),
                            a_view(s->d_qkv_buf, (uint64_t)L->ffn_up_shexp.rows * sizeof(float), 2 * tot_sh - L->ffn_up_shexp.rows),
                            a_view(s->d_shexp_mid, 0, tot_sh)
                        };
                        if (q4_call(s, Q4K_SWIGLU_MUL, tot_sh, 4, asw)) return 1;
                    } else {
                        if (q4_launch_mm(s, &L->ffn_gate_shexp, d_cur_in, 0, s->d_shexp_gate, 0, n_tokens, 1.0f, 0)) return 1;
                        if (q4_launch_mm(s, &L->ffn_up_shexp,   d_cur_in, 0, s->d_shexp_up,   0, n_tokens, 1.0f, 0)) return 1;
                        PcArg asw[4] = { a_int(tot_sh), a_view(s->d_shexp_gate, 0, tot_sh), a_view(s->d_shexp_up, 0, tot_sh), a_view(s->d_shexp_mid, 0, tot_sh) };
                        if (q4_call(s, Q4K_SWIGLU_MUL, tot_sh, 4, asw)) return 1;
                    }
                    if (q4_launch_mm(s, &L->ffn_down_shexp, s->d_shexp_mid, 0, s->d_shexp_out, 0, n_tokens, 1.0f, 0)) return 1;
                }

                PcBuffer dx_gu = d_cur_in;
                uint64_t xoff_gu = 0;
                if (g_ten->nvfp4_inv_pqs && q4_apply_nvfp4_prescale(s, g_ten->nvfp4_inv_pqs, d_cur_in, 0, n_embd, n_tokens, &dx_gu, &xoff_gu) != 0) return 1;
                int64_t tok_off = 0;
                if (q4_ensure_x_nvfp4(s, dx_gu, xoff_gu, n_embd, n_tokens, &tok_off) != 0) return 1;

                int64_t gu_grp = max_mma * ((n_ff_ex + 63) >> 6);
                if (s->use_persist_moe) gu_grp = -gu_grp;
                PcArg agun[15] = {
                    a_int(n_embd_gu), a_int(n_ff_ex), a_int(merged_gu),
                    a_f32(g_ten->nvfp4_gscale * Q4_SM120_NVFP4_X_GSCALE),
                    a_f32(u_ten->nvfp4_gscale * Q4_SM120_NVFP4_X_GSCALE),
                    a_view(g_ten->nvfp4_dev,    0, g_tot_rows * (n_embd >> 3)),
                    a_view(g_ten->nvfp4_scales, 0, g_tot_rows * (n_embd >> 6)),
                    a_view(u_ten->nvfp4_dev,    0, u_tot_rows * (n_embd >> 3)),
                    a_view(u_ten->nvfp4_scales, 0, u_tot_rows * (n_embd >> 6)),
                    a_view(s->d_moe_mma_tiles,  0, max_mma),
                    a_view(s->d_moe_n_active,   0, 4),
                    a_view(s->d_moe_gather_tok, 0, total_slots),
                    a_view(s->d_x_nvfp4, (uint64_t)(tok_off * (n_embd >> 3)) * sizeof(uint32_t), (int64_t)n_tokens * (n_embd >> 3)),
                    a_view(s->d_x_nvfp4_scales, (uint64_t)(tok_off * (n_embd >> 6)) * sizeof(uint32_t), (int64_t)n_tokens * (n_embd >> 6)),
                    a_view(s->d_moe_hidden, 0, total_slots * n_ff_ex)
                };
                if (q4_call(s, Q4K_SM120_NVFP4_MOE_GU, gu_grp, 15, agun)) return 1;

                PcBuffer dh_dn = s->d_moe_hidden;
                uint64_t hoff_dn = 0;
                if (d_ten->nvfp4_inv_pqs && q4_apply_nvfp4_prescale(s, d_ten->nvfp4_inv_pqs, s->d_moe_hidden, 0, n_ff_ex, (int)total_slots, &dh_dn, &hoff_dn) != 0) return 1;
                if (q4_quant_nvfp4_act_into(s, dh_dn, hoff_dn, n_ff_ex, (int)total_slots,
                                            Q4_SM120_NVFP4_X_GSCALE,
                                            s->d_moe_h_nvfp4, s->d_moe_h_nvfp4_scales)) return 1;

                int64_t dn_grp = max_mma * ((n_embd + 63) >> 6);
                if (s->use_persist_moe) dn_grp = -dn_grp;
                PcArg adnn[11] = {
                    a_int(n_embd_dn), a_int(n_ff_ex),
                    a_f32(d_ten->nvfp4_gscale * Q4_SM120_NVFP4_X_GSCALE),
                    a_view(d_ten->nvfp4_dev,      0, d_tot_rows * (n_ff_ex >> 3)),
                    a_view(d_ten->nvfp4_scales,   0, d_tot_rows * (n_ff_ex >> 6)),
                    a_view(s->d_moe_mma_tiles,    0, max_mma),
                    a_view(s->d_moe_n_active,     0, 4),
                    a_view(s->d_moe_scatter_slot, 0, total_slots),
                    a_view(s->d_moe_h_nvfp4,        0, total_slots * (n_ff_ex >> 3)),
                    a_view(s->d_moe_h_nvfp4_scales, 0, total_slots * (n_ff_ex >> 6)),
                    a_view(s->d_moe_slot_out,       0, total_slots * n_embd)
                };
                if (q4_call(s, Q4K_SM120_NVFP4_MOE_DN, dn_grp, 11, adnn)) return 1;

                int do_ring_comb = (save_ring_hc && s->d_ring_trunk_hc != 0) ? 1 : 0;
                if (defer_combine) {
                    s->pend_moe_comb.active = 1; s->pend_moe_comb.n_tokens = n_tokens;
                    s->pend_moe_comb.has_shexp = has_shexp; s->pend_moe_comb.scale_is_prob = scale_is_prob;
                    s->pend_moe_comb.save_ring_hc = do_ring_comb; s->pend_moe_comb.d_sh_out = 0; s->pend_moe_comb.sh_boff = 0;
                    s->pend_moe_comb.d_inj_ffn = d_inj_ffn; s->pend_moe_comb.d_res_cur = res_cur;
                    return 0;
                }
                int64_t comb_groups = (int64_t)n_tokens * ((n_embd + 255) / 256);
                if (do_ring_comb) {
                    PcArg acr[12] = {
                        a_int(n_tokens), a_int(n_embd), a_int(has_shexp), a_int(scale_is_prob), a_int(do_ring_comb),
                        a_view(s->d_moe_wts,      0, total_slots),
                        a_view(s->d_moe_slot_out, 0, total_slots * n_embd),
                        a_view(s->d_shexp_inpg,   0, n_tokens),
                        a_view(s->d_shexp_out,    0, (int64_t)n_tokens * n_embd),
                        a_view(d_inj_ffn,         0, (int64_t)n_tokens * hc),
                        a_view(res_cur,           0, (int64_t)n_tokens * hc_dim),
                        a_view(s->d_ring_trunk_hc, 0, (int64_t)Q4_VERIFY_SLOTS * hc_dim)
                    };
                    if (q4_call(s, Q4K_MOE_HC_COMBINE_RING, comb_groups, 12, acr)) return 1;
                    s->ring_hc_written = 1;
                    return 0;
                }
                PcArg acomb[12] = {
                    a_int(n_tokens), a_int(n_embd), a_int(n_used), a_int(hc),
                    a_int(has_shexp), a_int(scale_is_prob),
                    a_view(s->d_moe_wts,      0, total_slots),
                    a_view(s->d_moe_slot_out, 0, total_slots * n_embd),
                    a_view(s->d_shexp_inpg,   0, n_tokens),
                    a_view(s->d_shexp_out,    0, (int64_t)n_tokens * n_embd),
                    a_view(d_inj_ffn,         0, (int64_t)n_tokens * hc),
                    a_view(res_cur,           0, (int64_t)n_tokens * hc_dim)
                };
                return q4_call(s, Q4K_MOE_HC_COMBINE, comb_groups, 12, acomb);
            } else {
                /* Small-batch (T = 1..12) high-BW coalesced NVFP4 MoE path (x_f32 precision, + PDL). */
                int64_t max_act = (int64_t)n_tokens * 8;
                if (q4_launch_merged_router(s, L, r_stride, n_embd, d_cur_in, n_tokens)) return 1;
                if (n_tokens <= 12 && s->kernels[Q4K_WB_MOE_DEDUP_512]) {
                    /* 512-bit Warp-Ballot MoE Expert Dedup (ps_wb_moe_dedup_512) for ALL T=1..12:
                       identical Q4K_MOE_ROUTE_BATCH softmax reduction + unsplit ce<=12 single weight load! */
                    PcArg arb[7] = {
                        a_int(n_tokens), a_int(r_stride), a_f32(w_scale),
                        a_view(s->d_moe_logits, 0, (int64_t)n_tokens * r_stride),
                        a_view(s->d_moe_ids,    0, max_act),
                        a_view(s->d_moe_wts,    0, max_act),
                        a_view(s->d_shexp_inpg, 0, n_tokens)
                    };
                    if (q4_call(s, Q4K_MOE_ROUTE_BATCH, (n_tokens + 7) >> 3, 7, arb)) return 1;
                    PcArg awb[8] = {
                        a_int(n_tokens), a_int(n_used), a_int(n_exp),
                        a_view(s->d_moe_ids,          0, max_act),
                        a_view(s->d_moe_gather_tok,   0, max_act),
                        a_view(s->d_moe_scatter_slot, 0, max_act),
                        a_view(s->d_moe_active_exp,   0, max_act),
                        a_view(s->d_moe_n_active,     0, 4)
                    };
                    if (q4_call(s, Q4K_WB_MOE_DEDUP_512, 1, 8, awb)) return 1;
                } else if (n_tokens == 1) {
                    PcArg ar1[10] = {
                        a_int(r_stride), a_f32(w_scale),
                        a_view(s->d_moe_logits,       0, r_stride),
                        a_view(s->d_moe_ids,          0, 8),
                        a_view(s->d_moe_wts,          0, 8),
                        a_view(s->d_shexp_inpg,       0, 1),
                        a_view(s->d_moe_gather_tok,   0, 8),
                        a_view(s->d_moe_scatter_slot, 0, 8),
                        a_view(s->d_moe_active_exp,   0, 8),
                        a_view(s->d_moe_n_active,     0, 1)
                    };
                    if (q4_call(s, Q4K_MOE_ROUTE_1, 1, 10, ar1)) return 1;
                } else {
                    PcArg arnb[11] = {
                        a_int(n_tokens), a_int(r_stride), a_f32(w_scale),
                        a_view(s->d_moe_logits,       0, (int64_t)n_tokens * r_stride),
                        a_view(s->d_moe_ids,          0, max_act),
                        a_view(s->d_moe_wts,          0, max_act),
                        a_view(s->d_shexp_inpg,       0, n_tokens),
                        a_view(s->d_moe_gather_tok,   0, max_act),
                        a_view(s->d_moe_scatter_slot, 0, max_act),
                        a_view(s->d_moe_active_exp,   0, max_act),
                        a_view(s->d_moe_n_active,     0, 1)
                    };
                    if (q4_call(s, Q4K_MOE_ROUTE_NB, 1, 11, arnb)) return 1;
                }
                if (has_shexp) {
                    if (!scale_is_prob && L->ffn_gate_inp_shexp.present) {
                        if (q4_launch_mm(s, &L->ffn_gate_inp_shexp, d_cur_in, 0, s->d_shexp_inpg, 0, n_tokens, 1.0f, 0)) return 1;
                    }
                    int64_t tot_sh = (int64_t)n_tokens * L->ffn_up_shexp.rows;
                    if (s->d_shexp_mid == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
                    if (s->d_shexp_mid == s->x_fp8_ready_buf)   s->x_fp8_ready_buf   = 0;
                    if (s->d_shexp_mid == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
                    if (s->d_shexp_mid == s->x_bf16_ready_buf)  s->x_bf16_ready_buf  = 0;
                    if (s->d_shexp_mid == s->x_q8_ready_buf)    s->x_q8_ready_buf    = 0;
                    if (L->ffn_gate_up_shexp.present && !has_shexp_lora) {
                        if (q4_launch_mm(s, &L->ffn_gate_up_shexp, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
                        PcArg asw[4] = {
                            a_int((n_tokens == 1) ? tot_sh : -tot_sh),
                            a_view(s->d_qkv_buf, 0, 2 * tot_sh),
                            a_view(s->d_qkv_buf, (uint64_t)L->ffn_up_shexp.rows * sizeof(float), 2 * tot_sh - L->ffn_up_shexp.rows),
                            a_view(s->d_shexp_mid, 0, tot_sh)
                        };
                        if (q4_call(s, Q4K_SWIGLU_MUL, tot_sh, 4, asw)) return 1;
                    } else {
                        if (q4_launch_mm(s, &L->ffn_gate_shexp, d_cur_in, 0, s->d_shexp_gate, 0, n_tokens, 1.0f, 0)) return 1;
                        if (q4_launch_mm(s, &L->ffn_up_shexp,   d_cur_in, 0, s->d_shexp_up,   0, n_tokens, 1.0f, 0)) return 1;
                        PcArg asw[4] = { a_int(tot_sh), a_view(s->d_shexp_gate, 0, tot_sh), a_view(s->d_shexp_up, 0, tot_sh), a_view(s->d_shexp_mid, 0, tot_sh) };
                        if (q4_call(s, Q4K_SWIGLU_MUL, tot_sh, 4, asw)) return 1;
                    }
                    if (q4_launch_mm(s, &L->ffn_down_shexp, s->d_shexp_mid, 0, s->d_shexp_out, 0, n_tokens, 1.0f, 0)) return 1;
                }
                PcBuffer dx_gu = d_cur_in;
                uint64_t xoff_gu = 0;
                if (g_ten->nvfp4_inv_pqs && q4_apply_nvfp4_prescale(s, g_ten->nvfp4_inv_pqs, d_cur_in, 0, n_embd, n_tokens, &dx_gu, &xoff_gu) != 0) return 1;
                PcArg agus[14] = {
                    a_int(n_embd_gu), a_int(n_ff_ex), a_int(merged_gu),
                    a_f32(g_ten->nvfp4_gscale), a_f32(u_ten->nvfp4_gscale),
                    a_view(g_ten->nvfp4_dev,    0, g_tot_rows * (n_embd >> 3)),
                    a_view(g_ten->nvfp4_scales, 0, g_tot_rows * (n_embd >> 6)),
                    a_view(u_ten->nvfp4_dev,    0, u_tot_rows * (n_embd >> 3)),
                    a_view(u_ten->nvfp4_scales, 0, u_tot_rows * (n_embd >> 6)),
                    a_view(s->d_moe_active_exp, 0, max_act),
                    a_view(s->d_moe_n_active,   0, 1),
                    a_view(s->d_moe_gather_tok, 0, max_act),
                    a_view(dx_gu, xoff_gu, (int64_t)n_tokens * n_embd),
                    a_view(s->d_moe_hidden, 0, max_act * n_ff_ex)
                };
                if (q4_call(s, Q4K_SM120_NVFP4_MOE_GU_SMALL, max_act * ((n_ff_ex + 15) >> 4), 14, agus)) return 1;
                PcBuffer dh_dn = s->d_moe_hidden;
                uint64_t hoff_dn = 0;
                if (d_ten->nvfp4_inv_pqs && q4_apply_nvfp4_prescale(s, d_ten->nvfp4_inv_pqs, s->d_moe_hidden, 0, n_ff_ex, (int)max_act, &dh_dn, &hoff_dn) != 0) return 1;
                PcArg adns[10] = {
                    a_int(n_embd_dn), a_int(n_ff_ex),
                    a_f32(d_ten->nvfp4_gscale),
                    a_view(d_ten->nvfp4_dev,      0, d_tot_rows * (n_ff_ex >> 3)),
                    a_view(d_ten->nvfp4_scales,   0, d_tot_rows * (n_ff_ex >> 6)),
                    a_view(s->d_moe_active_exp,   0, max_act),
                    a_view(s->d_moe_n_active,     0, 1),
                    a_view(s->d_moe_scatter_slot, 0, max_act),
                    a_view(dh_dn, hoff_dn,        max_act * n_ff_ex),
                    a_view(s->d_moe_slot_out,     0, max_act * n_embd)
                };
                if (q4_call(s, Q4K_SM120_NVFP4_MOE_DN_SMALL, max_act * ((n_embd + 63) >> 6), 10, adns)) return 1;
                int do_ring_comb = (save_ring_hc && s->d_ring_trunk_hc != 0) ? 1 : 0;
                if (defer_combine) {
                    s->pend_moe_comb.active = 1; s->pend_moe_comb.n_tokens = n_tokens;
                    s->pend_moe_comb.has_shexp = has_shexp; s->pend_moe_comb.scale_is_prob = scale_is_prob;
                    s->pend_moe_comb.save_ring_hc = do_ring_comb; s->pend_moe_comb.d_sh_out = 0; s->pend_moe_comb.sh_boff = 0;
                    s->pend_moe_comb.d_inj_ffn = d_inj_ffn; s->pend_moe_comb.d_res_cur = res_cur;
                    return 0;
                }
                PcBuffer ring_v  = do_ring_comb ? s->d_ring_trunk_hc : res_cur;
                int64_t  ring_c  = do_ring_comb ? ((int64_t)Q4_VERIFY_SLOTS * hc_dim) : ((int64_t)n_tokens * hc_dim);
                if (do_ring_comb) {
                    PcArg acr[12] = {
                        a_int(n_tokens), a_int(n_embd), a_int(has_shexp), a_int(scale_is_prob), a_int(do_ring_comb),
                        a_view(s->d_moe_wts,      0, max_act),
                        a_view(s->d_moe_slot_out, 0, max_act * n_embd),
                        a_view(s->d_shexp_inpg,   0, n_tokens),
                        a_view(s->d_shexp_out,    0, (int64_t)n_tokens * n_embd),
                        a_view(d_inj_ffn,         0, (int64_t)n_tokens * hc),
                        a_view(res_cur,           0, (int64_t)n_tokens * hc_dim),
                        a_view(ring_v,            0, ring_c)
                    };
                    if (q4_call(s, Q4K_MOE_HC_COMBINE_RING, (int64_t)n_tokens * ((n_embd + 255) / 256), 12, acr)) return 1;
                    s->ring_hc_written = 1;
                    return 0;
                }
                PcArg acomb[12] = {
                    a_int(n_tokens), a_int(n_embd), a_int(n_used), a_int(hc),
                    a_int(has_shexp), a_int(scale_is_prob),
                    a_view(s->d_moe_wts,      0, max_act),
                    a_view(s->d_moe_slot_out, 0, max_act * n_embd),
                    a_view(s->d_shexp_inpg,   0, n_tokens),
                    a_view(s->d_shexp_out,    0, (int64_t)n_tokens * n_embd),
                    a_view(d_inj_ffn,         0, (int64_t)n_tokens * hc),
                    a_view(res_cur,           0, (int64_t)n_tokens * hc_dim)
                };
                return q4_call(s, Q4K_MOE_HC_COMBINE, (int64_t)n_tokens * ((n_embd + 255) / 256), 12, acomb);
            }
        }

        /* Hopper sm_90a native FP8 E4M3FN Grouped-MoE wgmma + 3D TMA path (keep T=1..8 on SMALL for DFlash2 B=8 parity)! */
        if (s->use_sm90_fp8 && g_ten->is_fp8 && u_ten->is_fp8 && d_ten->is_fp8 &&
            (n_embd & 127) == 0 && (n_ff_ex & 127) == 0) {
            int sm90_moe_gemm_min = Q4_VERIFY_SLOTS + 1;
            const char *env_mgm = getenv("QWEN4_SM90_FP8_GEMM_MIN");
            if (env_mgm && atoi(env_mgm) >= 8) sm90_moe_gemm_min = atoi(env_mgm);
            int64_t n_embd_gu = g_ten->is_swizzle64b ? -n_embd : n_embd;
            int64_t n_embd_dn = d_ten->is_swizzle64b ? -n_embd : n_embd;
            if (n_tokens >= sm90_moe_gemm_min && s->cur_gate_ctrl == s->d_always_one) {
                int64_t total_slots = (int64_t)n_tokens * 8;
                int64_t n_chunks    = (total_slots + 255) >> 8;
                int64_t max_mma     = (total_slots < (256 + (total_slots >> 5))) ? total_slots : (256 + (total_slots >> 5));
                int64_t max_dp      = (total_slots < 256) ? total_slots : 256;

                if (q4_launch_merged_router(s, L, r_stride, n_embd, d_cur_in, n_tokens)) return 1;

                PcArg arb[7] = {
                    a_int(n_tokens), a_int(r_stride), a_f32(w_scale),
                    a_view(s->d_moe_logits, 0, (int64_t)n_tokens * r_stride),
                    a_view(s->d_moe_ids,    0, total_slots),
                    a_view(s->d_moe_wts,    0, total_slots),
                    a_view(s->d_shexp_inpg, 0, n_tokens)
                };
                if (q4_call(s, Q4K_MOE_ROUTE_BATCH, (n_tokens + 7) >> 3, 7, arb)) return 1;

                PcArg ahist[3] = {
                    a_int(total_slots),
                    a_view(s->d_moe_ids,       0, total_slots),
                    a_view(s->d_moe_tile_hist, 0, n_chunks * 256)
                };
                if (q4_call(s, Q4K_MOE_HIST, n_chunks, 3, ahist)) return 1;

                PcArg ascan[5] = {
                    a_int(n_chunks),
                    a_view(s->d_moe_tile_hist,  0, n_chunks * 256),
                    a_view(s->d_moe_active_exp, 0, max_dp),
                    a_view(s->d_moe_mma_tiles,  0, max_mma),
                    a_view(s->d_moe_n_active,   0, 4)
                };
                if (q4_call(s, Q4K_MOE_SCAN, 1, 5, ascan)) return 1;

                PcArg aplace[5] = {
                    a_int(total_slots),
                    a_view(s->d_moe_ids,          0, total_slots),
                    a_view(s->d_moe_tile_hist,    0, n_chunks * 256),
                    a_view(s->d_moe_gather_tok,   0, total_slots),
                    a_view(s->d_moe_scatter_slot, 0, total_slots)
                };
                if (q4_call(s, Q4K_MOE_PLACE, n_chunks, 5, aplace)) return 1;

                if (has_shexp) {
                    if (!scale_is_prob && L->ffn_gate_inp_shexp.present) {
                        if (q4_launch_mm(s, &L->ffn_gate_inp_shexp, d_cur_in, 0, s->d_shexp_inpg, 0, n_tokens, 1.0f, 0)) return 1;
                    }
                    int64_t tot_sh = (int64_t)n_tokens * L->ffn_up_shexp.rows;
                    if (s->d_shexp_mid == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
                    if (s->d_shexp_mid == s->x_fp8_ready_buf)   s->x_fp8_ready_buf   = 0;
                    if (s->d_shexp_mid == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
                    if (s->d_shexp_mid == s->x_bf16_ready_buf)  s->x_bf16_ready_buf  = 0;
                    if (s->d_shexp_mid == s->x_q8_ready_buf)    s->x_q8_ready_buf    = 0;
                    if (L->ffn_gate_up_shexp.present && !has_shexp_lora) {
                        if (q4_launch_mm(s, &L->ffn_gate_up_shexp, d_cur_in, 0, s->d_qkv_buf, 0, n_tokens, 1.0f, 0)) return 1;
                        PcArg asw[4] = {
                            a_int((n_tokens == 1) ? tot_sh : -tot_sh),
                            a_view(s->d_qkv_buf, 0, 2 * tot_sh),
                            a_view(s->d_qkv_buf, (uint64_t)L->ffn_up_shexp.rows * sizeof(float), 2 * tot_sh - L->ffn_up_shexp.rows),
                            a_view(s->d_shexp_mid, 0, tot_sh)
                        };
                        if (q4_call(s, Q4K_SWIGLU_MUL, tot_sh, 4, asw)) return 1;
                    } else {
                        if (q4_launch_mm(s, &L->ffn_gate_shexp, d_cur_in, 0, s->d_shexp_gate, 0, n_tokens, 1.0f, 0)) return 1;
                        if (q4_launch_mm(s, &L->ffn_up_shexp,   d_cur_in, 0, s->d_shexp_up,   0, n_tokens, 1.0f, 0)) return 1;
                        PcArg asw[4] = { a_int(tot_sh), a_view(s->d_shexp_gate, 0, tot_sh), a_view(s->d_shexp_up, 0, tot_sh), a_view(s->d_shexp_mid, 0, tot_sh) };
                        if (q4_call(s, Q4K_SWIGLU_MUL, tot_sh, 4, asw)) return 1;
                    }
                    if (q4_launch_mm(s, &L->ffn_down_shexp, s->d_shexp_mid, 0, s->d_shexp_out, 0, n_tokens, 1.0f, 0)) return 1;
                }

                int64_t tok_off = 0;
                if (q4_ensure_x_fp8(s, d_cur_in, 0, n_embd, n_tokens, &tok_off) != 0) return 1;

                int64_t g_tot_rows = g_ten->rows * (g_ten->depth > 1 ? g_ten->depth : 1);
                int64_t u_tot_rows = u_ten->rows * (u_ten->depth > 1 ? u_ten->depth : 1);
                int64_t d_tot_rows = d_ten->rows * (d_ten->depth > 1 ? d_ten->depth : 1);
                int gu_tma = (!g_ten->is_swizzle64b && g_ten->fp8_has_tma && g_ten->fp8_tmap && (merged_gu || (u_ten->fp8_has_tma && u_ten->fp8_tmap))) ? 1 : 0;
                PcBuffer tmg = gu_tma ? g_ten->fp8_tmap : s->d_grids;
                PcBuffer tmu = gu_tma ? (merged_gu ? g_ten->fp8_tmap : u_ten->fp8_tmap) : s->d_grids;
                int64_t gu_grp = max_mma * ((n_ff_ex + 63) >> 6);
                if (s->use_persist_moe) gu_grp = -gu_grp;
                PcArg aguf[16] = {
                    a_int(n_embd_gu), a_int(n_ff_ex), a_int(merged_gu), a_int(gu_tma),
                    a_view(tmg, 0, gu_tma ? 32 : 1),
                    a_view(tmu, 0, gu_tma ? 32 : 1),
                    a_view(g_ten->fp8_dev,    0, g_tot_rows * (n_embd >> 2)),
                    a_view(g_ten->fp8_scales, 0, g_tot_rows * (n_embd >> 7)),
                    a_view(u_ten->fp8_dev,    0, u_tot_rows * (n_embd >> 2)),
                    a_view(u_ten->fp8_scales, 0, u_tot_rows * (n_embd >> 7)),
                    a_view(s->d_moe_mma_tiles,  0, max_mma),
                    a_view(s->d_moe_n_active,   0, 4),
                    a_view(s->d_moe_gather_tok, 0, total_slots),
                    a_view(s->d_x_fp8, (uint64_t)(tok_off * (n_embd >> 2)) * sizeof(uint32_t), (int64_t)n_tokens * (n_embd >> 2)),
                    a_view(s->d_x_fp8_scales, (uint64_t)(tok_off * (n_embd >> 7)) * sizeof(float), (int64_t)n_tokens * (n_embd >> 7)),
                    a_view(s->d_moe_hidden, 0, total_slots * n_ff_ex)
                };
                if (q4_call(s, Q4K_SM90_FP8_MOE_GU, gu_grp, 16, aguf)) return 1;

                if (q4_quant_fp8_act_into(s, s->d_moe_hidden, 0, n_ff_ex, (int)total_slots,
                                          s->d_moe_h_fp8, s->d_moe_h_fp8_scales)) return 1;

                int has_d_tma = (!d_ten->is_swizzle64b && d_ten->fp8_has_tma && d_ten->fp8_tmap) ? 1 : 0;
                int dn_tma = has_d_tma ? (s->d_moe_h_fp8_tmap ? 2 : 1) : 0;
                PcBuffer tmd = has_d_tma ? d_ten->fp8_tmap : s->d_grids;
                PcBuffer tmh = (dn_tma >= 2) ? s->d_moe_h_fp8_tmap : s->d_grids;
                int64_t dn_grp = max_mma * ((n_embd + 63) >> 6);
                if (s->use_persist_moe) dn_grp = -dn_grp;
                PcArg adnf[13] = {
                    a_int(n_embd_dn), a_int(n_ff_ex), a_int(dn_tma),
                    a_view(tmd, 0, has_d_tma ? 32 : 1),
                    a_view(tmh, 0, (dn_tma >= 2) ? 32 : 1),
                    a_view(d_ten->fp8_dev,    0, d_tot_rows * (n_ff_ex >> 2)),
                    a_view(d_ten->fp8_scales, 0, d_tot_rows * (n_ff_ex >> 7)),
                    a_view(s->d_moe_mma_tiles,    0, max_mma),
                    a_view(s->d_moe_n_active,     0, 4),
                    a_view(s->d_moe_scatter_slot, 0, total_slots),
                    a_view(s->d_moe_h_fp8,        0, total_slots * (n_ff_ex >> 2)),
                    a_view(s->d_moe_h_fp8_scales, 0, total_slots * (n_ff_ex >> 7)),
                    a_view(s->d_moe_slot_out,     0, total_slots * n_embd)
                };
                if (q4_call(s, Q4K_SM90_FP8_MOE_DN, dn_grp, 13, adnf)) return 1;

                int do_ring_comb = (save_ring_hc && s->d_ring_trunk_hc != 0) ? 1 : 0;
                if (defer_combine) {
                    s->pend_moe_comb.active = 1; s->pend_moe_comb.n_tokens = n_tokens;
                    s->pend_moe_comb.has_shexp = has_shexp; s->pend_moe_comb.scale_is_prob = scale_is_prob;
                    s->pend_moe_comb.save_ring_hc = do_ring_comb; s->pend_moe_comb.d_sh_out = 0; s->pend_moe_comb.sh_boff = 0;
                    s->pend_moe_comb.d_inj_ffn = d_inj_ffn; s->pend_moe_comb.d_res_cur = res_cur;
                    return 0;
                }
                int64_t comb_groups = (int64_t)n_tokens * ((n_embd + 255) / 256);
                if (do_ring_comb) {
                    PcArg acr[12] = {
                        a_int(n_tokens), a_int(n_embd), a_int(has_shexp), a_int(scale_is_prob), a_int(do_ring_comb),
                        a_view(s->d_moe_wts,      0, total_slots),
                        a_view(s->d_moe_slot_out, 0, total_slots * n_embd),
                        a_view(s->d_shexp_inpg,   0, n_tokens),
                        a_view(s->d_shexp_out,    0, (int64_t)n_tokens * n_embd),
                        a_view(d_inj_ffn,         0, (int64_t)n_tokens * hc),
                        a_view(res_cur,           0, (int64_t)n_tokens * hc_dim),
                        a_view(s->d_ring_trunk_hc, 0, (int64_t)Q4_VERIFY_SLOTS * hc_dim)
                    };
                    if (q4_call(s, Q4K_MOE_HC_COMBINE_RING, comb_groups, 12, acr)) return 1;
                    s->ring_hc_written = 1;
                    return 0;
                }
                PcArg acomb[12] = {
                    a_int(n_tokens), a_int(n_embd), a_int(n_used), a_int(hc),
                    a_int(has_shexp), a_int(scale_is_prob),
                    a_view(s->d_moe_wts,      0, total_slots),
                    a_view(s->d_moe_slot_out, 0, total_slots * n_embd),
                    a_view(s->d_shexp_inpg,   0, n_tokens),
                    a_view(s->d_shexp_out,    0, (int64_t)n_tokens * n_embd),
                    a_view(d_inj_ffn,         0, (int64_t)n_tokens * hc),
                    a_view(res_cur,           0, (int64_t)n_tokens * hc_dim)
                };
                return q4_call(s, Q4K_MOE_HC_COMBINE, comb_groups, 12, acomb);
            } else if (!d_ten->dev) {
                /* Small-batch (T = 1..12) coalesced FP8 E4M3FN MoE path (+ folded Shared Expert #256). */
                static int fold_sh_env = -1;
                if (fold_sh_env < 0) {
                    const char *evs = getenv("QWEN4_FOLD_SHEXP");
                    fold_sh_env = (!evs || atoi(evs) != 0) ? 1 : 0;
                }
                int fold_sh256 = (fold_sh_env && has_shexp && n_tokens <= 12 &&
                                  g_ten->depth == 257 && u_ten->depth == 257 && d_ten->depth == 257 &&
                                  s->kernels[Q4K_WB_MOE_DEDUP_512]) ? 1 : 0;
                int64_t max_act = (int64_t)n_tokens * 8;
                int64_t max_act_eff = fold_sh256 ? ((int64_t)n_tokens * 9) : max_act;
                if (q4_launch_merged_router(s, L, r_stride, n_embd, d_cur_in, n_tokens)) return 1;
                if (n_tokens <= 12 && s->kernels[Q4K_WB_MOE_DEDUP_512]) {
                    PcArg arb[7] = {
                        a_int(n_tokens), a_int(r_stride), a_f32(w_scale),
                        a_view(s->d_moe_logits, 0, (int64_t)n_tokens * r_stride),
                        a_view(s->d_moe_ids,    0, max_act),
                        a_view(s->d_moe_wts,    0, max_act),
                        a_view(s->d_shexp_inpg, 0, n_tokens)
                    };
                    if (q4_call(s, Q4K_MOE_ROUTE_BATCH, (n_tokens + 7) >> 3, 7, arb)) return 1;
                    PcArg awb[8] = {
                        a_int(n_tokens), a_int(n_used), a_int(fold_sh256 ? -n_exp : n_exp),
                        a_view(s->d_moe_ids,          0, max_act),
                        a_view(s->d_moe_gather_tok,   0, max_act_eff),
                        a_view(s->d_moe_scatter_slot, 0, max_act_eff),
                        a_view(s->d_moe_active_exp,   0, max_act_eff),
                        a_view(s->d_moe_n_active,     0, 4)
                    };
                    if (q4_call(s, Q4K_WB_MOE_DEDUP_512, 1, 8, awb)) return 1;
                } else if (n_tokens == 1) {
                    PcArg ar1[10] = {
                        a_int(r_stride), a_f32(w_scale),
                        a_view(s->d_moe_logits,       0, r_stride),
                        a_view(s->d_moe_ids,          0, 8),
                        a_view(s->d_moe_wts,          0, 8),
                        a_view(s->d_shexp_inpg,       0, 1),
                        a_view(s->d_moe_gather_tok,   0, 8),
                        a_view(s->d_moe_scatter_slot, 0, 8),
                        a_view(s->d_moe_active_exp,   0, 8),
                        a_view(s->d_moe_n_active,     0, 1)
                    };
                    if (q4_call(s, Q4K_MOE_ROUTE_1, 1, 10, ar1)) return 1;
                } else {
                    PcArg arnb[11] = {
                        a_int(n_tokens), a_int(r_stride), a_f32(w_scale),
                        a_view(s->d_moe_logits,       0, (int64_t)n_tokens * r_stride),
                        a_view(s->d_moe_ids,          0, max_act),
                        a_view(s->d_moe_wts,          0, max_act),
                        a_view(s->d_shexp_inpg,       0, n_tokens),
                        a_view(s->d_moe_gather_tok,   0, max_act),
                        a_view(s->d_moe_scatter_slot, 0, max_act),
                        a_view(s->d_moe_active_exp,   0, max_act),
                        a_view(s->d_moe_n_active,     0, 1)
                    };
                    if (q4_call(s, Q4K_MOE_ROUTE_NB, 1, 11, arnb)) return 1;
                }
                if (has_shexp) {
                    if (!scale_is_prob && L->ffn_gate_inp_shexp.present) {
                        if (q4_launch_mm(s, &L->ffn_gate_inp_shexp, d_cur_in, 0, s->d_shexp_inpg, 0, n_tokens, 1.0f, 0)) return 1;
                    }
                    if (!fold_sh256) {
                        int sh_q8 = 0;
                        int want_sh_q8 = (L->ffn_down_shexp.is_q8s == 1 && !L->ffn_down_shexp.is_nvfp4 && !L->ffn_down_shexp.is_mxfp8 &&
                                          !(s->use_sm90_fp8 && L->ffn_down_shexp.is_fp8)) ? 1 : 0;
                        if (q4_launch_shexp_gu(s, &L->ffn_gate_shexp, &L->ffn_up_shexp, d_cur_in, 0, s->d_shexp_mid,
                                               want_sh_q8, s->d_sh_q8_qs, s->d_sh_q8_dm, &sh_q8, n_tokens)) return 1;
                        if (sh_q8) {
                            if (q4_launch_proj_q8s_q8(s, L->ffn_down_shexp.rows, L->ffn_down_shexp.cols,
                                                      L->ffn_down_shexp.q8s_blk_off,
                                                      s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                                      s->d_sh_q8_qs, s->d_sh_q8_dm, 0, s->d_shexp_out, 0, n_tokens)) return 1;
                        } else {
                            if (q4_launch_mm(s, &L->ffn_down_shexp, s->d_shexp_mid, 0, s->d_shexp_out, 0, n_tokens, 1.0f, 0)) return 1;
                        }
                    }
                }
                int64_t g_tot_rows = g_ten->rows * (g_ten->depth > 1 ? g_ten->depth : 1);
                int64_t u_tot_rows = u_ten->rows * (u_ten->depth > 1 ? u_ten->depth : 1);
                int64_t d_tot_rows = d_ten->rows * (d_ten->depth > 1 ? d_ten->depth : 1);
                if (s->kernels[Q4K_WB_MOE_GU_FP8] && s->kernels[Q4K_WB_MOE_DN_FP8]) {
                    PcArg aguwb[12] = {
                        a_int(n_embd_gu), a_int(n_ff_ex), a_int(merged_gu),
                        a_view(g_ten->fp8_dev,    0, g_tot_rows * (n_embd >> 2)),
                        a_view(g_ten->fp8_scales, 0, g_tot_rows * (n_embd >> 7)),
                        a_view(u_ten->fp8_dev,    0, u_tot_rows * (n_embd >> 2)),
                        a_view(u_ten->fp8_scales, 0, u_tot_rows * (n_embd >> 7)),
                        a_view(s->d_moe_active_exp, 0, max_act_eff),
                        a_view(s->d_moe_n_active,   0, 1),
                        a_view(s->d_moe_gather_tok, 0, max_act_eff),
                        a_view(d_cur_in, 0, (int64_t)n_tokens * n_embd),
                        a_view(s->d_moe_hidden, 0, max_act_eff * n_ff_ex)
                    };
                    if (q4_call(s, Q4K_WB_MOE_GU_FP8, max_act_eff * ((n_ff_ex + 15) >> 4), 12, aguwb)) return 1;
                    PcArg adnwb[9] = {
                        a_int(n_embd_dn), a_int(n_ff_ex),
                        a_view(d_ten->fp8_dev,    0, d_tot_rows * (n_ff_ex >> 2)),
                        a_view(d_ten->fp8_scales, 0, d_tot_rows * (n_ff_ex >> 7)),
                        a_view(s->d_moe_active_exp,   0, max_act_eff),
                        a_view(s->d_moe_n_active,     0, 1),
                        a_view(s->d_moe_scatter_slot, 0, max_act_eff),
                        a_view(s->d_moe_hidden,       0, max_act_eff * n_ff_ex),
                        a_view(s->d_moe_slot_out,     0, max_act_eff * n_embd)
                    };
                    if (q4_call(s, Q4K_WB_MOE_DN_FP8, max_act_eff * ((n_embd + 31) >> 5), 9, adnwb)) return 1;
                } else {
                    int64_t tok_off = 0;
                    if (q4_ensure_x_fp8(s, d_cur_in, 0, n_embd, n_tokens, &tok_off) != 0) return 1;
                    PcArg agus[13] = {
                        a_int(n_embd_gu), a_int(n_ff_ex), a_int(merged_gu),
                        a_view(g_ten->fp8_dev,    0, g_tot_rows * (n_embd >> 2)),
                        a_view(g_ten->fp8_scales, 0, g_tot_rows * (n_embd >> 7)),
                        a_view(u_ten->fp8_dev,    0, u_tot_rows * (n_embd >> 2)),
                        a_view(u_ten->fp8_scales, 0, u_tot_rows * (n_embd >> 7)),
                        a_view(s->d_moe_active_exp, 0, max_act_eff),
                        a_view(s->d_moe_n_active,   0, 1),
                        a_view(s->d_moe_gather_tok, 0, max_act_eff),
                        a_view(s->d_x_fp8, (uint64_t)(tok_off * (n_embd >> 2)) * sizeof(uint32_t), (int64_t)n_tokens * (n_embd >> 2)),
                        a_view(s->d_x_fp8_scales, (uint64_t)(tok_off * (n_embd >> 7)) * sizeof(float), (int64_t)n_tokens * (n_embd >> 7)),
                        a_view(s->d_moe_hidden, 0, max_act_eff * n_ff_ex)
                    };
                    if (q4_call(s, Q4K_SM90_FP8_MOE_GU_SMALL, max_act_eff * ((n_ff_ex + 7) >> 3), 13, agus)) return 1;
                    if (q4_quant_fp8_act_into(s, s->d_moe_hidden, 0, n_ff_ex, (int)max_act_eff,
                                              s->d_moe_h_fp8, s->d_moe_h_fp8_scales)) return 1;
                    PcArg adns[10] = {
                        a_int(n_embd_dn), a_int(n_ff_ex),
                        a_view(d_ten->fp8_dev,    0, d_tot_rows * (n_ff_ex >> 2)),
                        a_view(d_ten->fp8_scales, 0, d_tot_rows * (n_ff_ex >> 7)),
                        a_view(s->d_moe_active_exp,   0, max_act_eff),
                        a_view(s->d_moe_n_active,     0, 1),
                        a_view(s->d_moe_scatter_slot, 0, max_act_eff),
                        a_view(s->d_moe_h_fp8,        0, max_act_eff * (n_ff_ex >> 2)),
                        a_view(s->d_moe_h_fp8_scales, 0, max_act_eff * (n_ff_ex >> 7)),
                        a_view(s->d_moe_slot_out,     0, max_act_eff * n_embd)
                    };
                    if (q4_call(s, Q4K_SM90_FP8_MOE_DN_SMALL, max_act_eff * ((n_embd + 7) >> 3), 10, adns)) return 1;
                }
                PcBuffer d_sh_out = fold_sh256 ? s->d_moe_slot_out : s->d_shexp_out;
                uint64_t sh_out_boff = fold_sh256 ? ((uint64_t)(max_act * n_embd) * sizeof(float)) : 0ULL;
                int do_ring_comb = (save_ring_hc && s->d_ring_trunk_hc != 0) ? 1 : 0;
                if (defer_combine) {
                    s->pend_moe_comb.active = 1; s->pend_moe_comb.n_tokens = n_tokens;
                    s->pend_moe_comb.has_shexp = has_shexp; s->pend_moe_comb.scale_is_prob = scale_is_prob;
                    s->pend_moe_comb.save_ring_hc = do_ring_comb; s->pend_moe_comb.d_sh_out = d_sh_out; s->pend_moe_comb.sh_boff = sh_out_boff;
                    s->pend_moe_comb.d_inj_ffn = d_inj_ffn; s->pend_moe_comb.d_res_cur = res_cur;
                    return 0;
                }
                PcBuffer ring_v  = do_ring_comb ? s->d_ring_trunk_hc : res_cur;
                int64_t  ring_c  = do_ring_comb ? ((int64_t)Q4_VERIFY_SLOTS * hc_dim) : ((int64_t)n_tokens * hc_dim);
                if (do_ring_comb) {
                    PcArg acr[12] = {
                        a_int(n_tokens), a_int(n_embd), a_int(has_shexp), a_int(scale_is_prob), a_int(do_ring_comb),
                        a_view(s->d_moe_wts,      0, max_act),
                        a_view(s->d_moe_slot_out, 0, max_act * n_embd),
                        a_view(s->d_shexp_inpg,   0, n_tokens),
                        a_view(d_sh_out, sh_out_boff, (int64_t)n_tokens * n_embd),
                        a_view(d_inj_ffn,         0, (int64_t)n_tokens * hc),
                        a_view(res_cur,           0, (int64_t)n_tokens * hc_dim),
                        a_view(ring_v,            0, ring_c)
                    };
                    if (q4_call(s, Q4K_MOE_HC_COMBINE_RING, (int64_t)n_tokens * ((n_embd + 255) / 256), 12, acr)) return 1;
                    s->ring_hc_written = 1;
                    return 0;
                }
                PcArg acomb[12] = {
                    a_int(n_tokens), a_int(n_embd), a_int(n_used), a_int(hc),
                    a_int(has_shexp), a_int(scale_is_prob),
                    a_view(s->d_moe_wts,      0, max_act),
                    a_view(s->d_moe_slot_out, 0, max_act * n_embd),
                    a_view(s->d_shexp_inpg,   0, n_tokens),
                    a_view(d_sh_out, sh_out_boff, (int64_t)n_tokens * n_embd),
                    a_view(d_inj_ffn,         0, (int64_t)n_tokens * hc),
                    a_view(res_cur,           0, (int64_t)n_tokens * hc_dim)
                };
                return q4_call(s, Q4K_MOE_HC_COMBINE, (int64_t)n_tokens * ((n_embd + 255) / 256), 12, acomb);
            }
        }

        if (s->use_mma_bf16 && n_tokens >= 48 && s->cur_gate_ctrl == s->d_always_one &&
            g_ten->dev && u_ten->dev && d_ten->dev &&
            (n_embd & 31) == 0 && (n_ff_ex & 31) == 0 &&
            q4_qtype_mma_supported(g_ten->qtype) && q4_qtype_mma_supported(u_ten->qtype) &&
            q4_qtype_mma_supported(d_ten->qtype)) {
            int64_t total_slots = (int64_t)n_tokens * 8;
            int64_t n_chunks    = (total_slots + 255) >> 8;
            int64_t max_mma     = (total_slots < (256 + (total_slots >> 5))) ? total_slots : (256 + (total_slots >> 5));
            int64_t max_dp      = (total_slots < 256) ? total_slots : 256;

            if (q4_launch_proj_q8s(s, r_stride, n_embd, L->router_q8s_blk_off,
                                   s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                   d_cur_in, 0, s->d_moe_logits, 0, n_tokens, 1.0f)) return 1;

            PcArg arb[7] = {
                a_int(n_tokens), a_int(r_stride), a_f32(w_scale),
                a_view(s->d_moe_logits, 0, (int64_t)n_tokens * r_stride),
                a_view(s->d_moe_ids,    0, total_slots),
                a_view(s->d_moe_wts,    0, total_slots),
                a_view(s->d_shexp_inpg, 0, n_tokens)
            };
            if (q4_call(s, Q4K_MOE_ROUTE_BATCH, (n_tokens + 7) >> 3, 7, arb)) return 1;

            PcArg ahist[3] = {
                a_int(total_slots),
                a_view(s->d_moe_ids,       0, total_slots),
                a_view(s->d_moe_tile_hist, 0, n_chunks * 256)
            };
            if (q4_call(s, Q4K_MOE_HIST, n_chunks, 3, ahist)) return 1;

            PcArg ascan[5] = {
                a_int(n_chunks),
                a_view(s->d_moe_tile_hist,  0, n_chunks * 256),
                a_view(s->d_moe_active_exp, 0, max_dp),
                a_view(s->d_moe_mma_tiles,  0, max_mma),
                a_view(s->d_moe_n_active,   0, 2)
            };
            if (q4_call(s, Q4K_MOE_SCAN, 1, 5, ascan)) return 1;

            PcArg aplace[5] = {
                a_int(total_slots),
                a_view(s->d_moe_ids,          0, total_slots),
                a_view(s->d_moe_tile_hist,    0, n_chunks * 256),
                a_view(s->d_moe_gather_tok,   0, total_slots),
                a_view(s->d_moe_scatter_slot, 0, total_slots)
            };
            if (q4_call(s, Q4K_MOE_PLACE, n_chunks, 5, aplace)) return 1;

            if (has_shexp) {
                if (!scale_is_prob && L->ffn_gate_inp_shexp.present) {
                    if (q4_launch_mm(s, &L->ffn_gate_inp_shexp, d_cur_in, 0, s->d_shexp_inpg, 0, n_tokens, 1.0f, 0)) return 1;
                }
                int64_t tot_sh = (int64_t)n_tokens * L->ffn_up_shexp.rows;
                if (q4_launch_mm(s, &L->ffn_gate_shexp, d_cur_in, 0, s->d_shexp_gate, 0, n_tokens, 1.0f, 0)) return 1;
                if (q4_launch_mm(s, &L->ffn_up_shexp,   d_cur_in, 0, s->d_shexp_up,   0, n_tokens, 1.0f, 0)) return 1;
                PcArg asw[4] = { a_int(tot_sh), a_view(s->d_shexp_gate, 0, tot_sh), a_view(s->d_shexp_up, 0, tot_sh), a_view(s->d_shexp_mid, 0, tot_sh) };
                if (q4_call(s, Q4K_SWIGLU_MUL, tot_sh, 4, asw)) return 1;
                if (q4_launch_mm(s, &L->ffn_down_shexp, s->d_shexp_mid, 0, s->d_shexp_out, 0, n_tokens, 1.0f, 0)) return 1;
            }

            /* Re-ensure `d_cur_in` is in `d_x_bf16` (in case `ffn_down_shexp` overwrote `d_x_bf16`) */
            int64_t x_u32_base = 0;
            if (q4_ensure_x_bf16(s, d_cur_in, 0, n_embd, n_tokens, &x_u32_base) != 0) return 1;

            int64_t gu_mma_grp = max_mma * ((n_ff_ex + 63) >> 6);
            PcArg agum[15] = {
                a_int(n_embd), a_int(n_ff_ex), a_int(merged_gu),
                a_int((int64_t)g_ten->qtype), a_int(g_ten->row_bytes),
                a_int((int64_t)u_ten->qtype), a_int(u_ten->row_bytes),
                a_view(g_ten->dev,          0, g_ten->u16_count),
                a_view(u_ten->dev,          0, u_ten->u16_count),
                a_view(s->d_grids,          0, grid_cnt),
                a_view(s->d_moe_mma_tiles,  0, max_mma),
                a_view(s->d_moe_n_active,   0, 2),
                a_view(s->d_moe_gather_tok, 0, total_slots),
                a_view(s->d_x_bf16,         (uint64_t)x_u32_base * sizeof(uint32_t), (int64_t)n_tokens * (n_embd >> 1)),
                a_view(s->d_moe_hidden,     0, total_slots * n_ff_ex)
            };
            if (q4_call(s, Q4K_MOE_GU_MMA, gu_mma_grp, 15, agum)) return 1;

            if (q4_pack_bf16_into(s, s->d_moe_hidden, 0, n_ff_ex, (int)total_slots, s->d_moe_h_bf16)) return 1;

            int64_t dn_mma_grp = max_mma * ((n_embd + 63) >> 6);
            PcArg adnm[11] = {
                a_int(n_embd), a_int(n_ff_ex), a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes),
                a_view(d_ten->dev,            0, d_ten->u16_count),
                a_view(s->d_grids,            0, grid_cnt),
                a_view(s->d_moe_mma_tiles,    0, max_mma),
                a_view(s->d_moe_n_active,     0, 2),
                a_view(s->d_moe_scatter_slot, 0, total_slots),
                a_view(s->d_moe_h_bf16,       0, total_slots * (n_ff_ex >> 1)),
                a_view(s->d_moe_slot_out,     0, total_slots * n_embd)
            };
            if (q4_call(s, Q4K_MOE_DN_MMA, dn_mma_grp, 11, adnm)) return 1;

            int64_t comb_groups = (int64_t)n_tokens * ((n_embd + 255) / 256);
            PcArg acomb[12] = {
                a_int(n_tokens), a_int(n_embd), a_int(n_used), a_int(hc),
                a_int(has_shexp), a_int(scale_is_prob),
                a_view(s->d_moe_wts,      0, total_slots),
                a_view(s->d_moe_slot_out, 0, total_slots * n_embd),
                a_view(s->d_shexp_inpg,   0, n_tokens),
                a_view(s->d_shexp_out,    0, (int64_t)n_tokens * n_embd),
                a_view(d_inj_ffn,         0, (int64_t)n_tokens * hc),
                a_view(res_cur,           0, (int64_t)n_tokens * hc_dim)
            };
            return q4_call(s, Q4K_MOE_HC_COMBINE, comb_groups, 12, acomb);
        }

        for (int t0 = 0; t0 < n_tokens; t0 += 8) {
            int sub_t = (n_tokens - t0 > 8) ? 8 : (n_tokens - t0);
            uint64_t x_off   = (uint64_t)t0 * (uint64_t)n_embd * sizeof(float);
            uint64_t inj_off = (uint64_t)t0 * (uint64_t)hc * sizeof(float);
            uint64_t res_off = (uint64_t)t0 * (uint64_t)hc_dim * sizeof(float);

            int64_t max_act        = (int64_t)sub_t * 8;
            int64_t gu_groups      = max_act * ((n_ff_ex + 3) / 4);
            int64_t dn_groups      = max_act * ((n_embd + 3) / 4);
            int64_t gu_dp4a_groups = max_act * ((n_ff_ex + 31) / 32);
            int64_t dn_dp4a_groups = max_act * ((n_embd + 31) / 32);
            int64_t h_blks         = max_act * (n_ff_ex >> 5);
            int     do_moe_h_q8    = (can_dn_dp4a && (n_ff_ex & 31) == 0) ? 1 : 0;
            int     moe_h_q8_ready = 0;

            int64_t x_blk_base = 0;
            int have_x_q8 = ((n_embd & 31) == 0 &&
                             q4_ensure_x_q8(s, d_cur_in, x_off, n_embd, sub_t, &x_blk_base) == 0) ? 1 : 0;

            int can_aux_sh = 0;
            int shexp_q8_emitted = 0;
            int sh_is_q8s = (has_shexp && L->ffn_down_shexp.is_q8s && (L->ffn_down_shexp.cols & 255) == 0 && !has_shexp_lora) ? 1 : 0;
            Q4KId sh_dp_chk = (has_shexp && !sh_is_q8s) ? q4_dp4a_kid_for_qtype(L->ffn_down_shexp.qtype) : Q4K_COUNT;
            int want_sh_q8 = (has_shexp && (sh_is_q8s || (sh_dp_chk != Q4K_COUNT && (L->ffn_down_shexp.cols & 255) == 0 &&
                              (L->ffn_down_shexp.row_bytes & 1) == 0 && !has_shexp_lora))) ? 1 : 0;

            if (has_shexp && scale_is_prob && have_x_q8 && want_sh_q8 &&
                (L->ffn_up_shexp.cols & 255) == 0 && L->ffn_up_shexp.cols == n_embd) {
                can_aux_sh = q4_fork_aux(s);
            }

            if (can_aux_sh) {
                int shrc = q4_launch_shexp_gu(s, &L->ffn_gate_shexp, &L->ffn_up_shexp, d_cur_in, x_off,
                                              s->d_shexp_mid, 1, s->d_sh_q8_qs, s->d_sh_q8_dm,
                                              &shexp_q8_emitted, sub_t);
                if (!shrc && !shexp_q8_emitted) {
                    shrc = q4_quantize_q8_into(s, s->d_shexp_mid, 0, L->ffn_down_shexp.cols, sub_t,
                                               s->d_sh_q8_qs, s->d_sh_q8_dm);
                }
                if (!shrc) {
                    if (sh_is_q8s) {
                        shrc = q4_launch_proj_q8s_q8(s, L->ffn_down_shexp.rows, L->ffn_down_shexp.cols,
                                                     L->ffn_down_shexp.q8s_blk_off,
                                                     s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                                     s->d_sh_q8_qs, s->d_sh_q8_dm, 0,
                                                     s->d_shexp_out, 0, sub_t);
                    } else {
                        shrc = q4_launch_dp4a_with_q8(s, sh_dp_chk, &L->ffn_down_shexp,
                                                      s->d_sh_q8_qs, s->d_sh_q8_dm, 0,
                                                      s->d_shexp_out, 0, sub_t, 1.0f, 0);
                    }
                }
                if (q4_switch_main_from_aux(s) || shrc) return 1;
            }

            if (have_x_q8) {
                int64_t sb = (int64_t)sub_t * (n_embd >> 5);
                if (q4_launch_proj_q8s_q8(s, r_stride, n_embd, L->router_q8s_blk_off,
                                          s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                          s->d_x_q8_qs, s->d_x_q8_dm, x_blk_base,
                                          s->d_moe_logits, 0, sub_t)) return 1;
                PcArg arf[12] = {
                    a_int(sub_t), a_int(r_stride), a_f32(w_scale),
                    a_view(s->d_x_q8_dm,          (uint64_t)x_blk_base * sizeof(uint32_t), sb),
                    a_view(s->d_moe_logits,       0, (int64_t)sub_t * r_stride),
                    a_view(s->d_moe_ids,          0, max_act),
                    a_view(s->d_moe_wts,          0, max_act),
                    a_view(s->d_shexp_inpg,       0, sub_t),
                    a_view(s->d_moe_gather_tok,   0, max_act),
                    a_view(s->d_moe_scatter_slot, 0, max_act),
                    a_view(s->d_moe_active_exp,   0, max_act),
                    a_view(s->d_moe_n_active,     0, 1)
                };
                if (q4_call(s, Q4K_MOE_ROUTE_FAST, 1, 12, arf)) return 1;
            } else {
                if (q4_launch_proj_q8s(s, r_stride, n_embd, L->router_q8s_blk_off,
                                       s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                       d_cur_in, x_off, s->d_moe_logits, 0, sub_t, 1.0f)) return 1;
                if (sub_t == 1) {
                    PcArg ar1[10] = {
                        a_int(r_stride), a_f32(w_scale),
                        a_view(s->d_moe_logits,       0, r_stride),
                        a_view(s->d_moe_ids,          0, 8),
                        a_view(s->d_moe_wts,          0, 8),
                        a_view(s->d_shexp_inpg,       0, 1),
                        a_view(s->d_moe_gather_tok,   0, 8),
                        a_view(s->d_moe_scatter_slot, 0, 8),
                        a_view(s->d_moe_active_exp,   0, 8),
                        a_view(s->d_moe_n_active,     0, 1)
                    };
                    if (q4_call(s, Q4K_MOE_ROUTE_1, 1, 10, ar1)) return 1;
                } else {
                    PcArg arnb[11] = {
                        a_int(sub_t), a_int(r_stride), a_f32(w_scale),
                        a_view(s->d_moe_logits,       0, (int64_t)sub_t * r_stride),
                        a_view(s->d_moe_ids,          0, max_act),
                        a_view(s->d_moe_wts,          0, max_act),
                        a_view(s->d_shexp_inpg,       0, sub_t),
                        a_view(s->d_moe_gather_tok,   0, max_act),
                        a_view(s->d_moe_scatter_slot, 0, max_act),
                        a_view(s->d_moe_active_exp,   0, max_act),
                        a_view(s->d_moe_n_active,     0, 1)
                    };
                    if (q4_call(s, Q4K_MOE_ROUTE_NB, 1, 11, arnb)) return 1;
                }
            }

            if (has_shexp && !can_aux_sh) {
                if (!scale_is_prob && L->ffn_gate_inp_shexp.present) {
                    if (q4_launch_mm(s, &L->ffn_gate_inp_shexp, d_cur_in, x_off, s->d_shexp_inpg, 0, sub_t, 1.0f, 0)) return 1;
                }
                if (!has_shexp_lora && (L->ffn_up_shexp.cols & 7) == 0) {
                    if (q4_launch_shexp_gu(s, &L->ffn_gate_shexp, &L->ffn_up_shexp, d_cur_in, x_off, s->d_shexp_mid,
                                           want_sh_q8, s->d_sh_q8_qs, s->d_sh_q8_dm, &shexp_q8_emitted, sub_t)) return 1;
                } else {
                    int64_t tot_sh = (int64_t)sub_t * L->ffn_up_shexp.rows;
                    if (q4_launch_mm(s, &L->ffn_gate_shexp, d_cur_in, x_off, s->d_shexp_gate, 0, sub_t, 1.0f, 0)) return 1;
                    if (q4_launch_mm(s, &L->ffn_up_shexp,   d_cur_in, x_off, s->d_shexp_up,   0, sub_t, 1.0f, 0)) return 1;
                    PcArg asw[4] = { a_int(tot_sh), a_view(s->d_shexp_gate, 0, tot_sh), a_view(s->d_shexp_up, 0, tot_sh), a_view(s->d_shexp_mid, 0, tot_sh) };
                    if (q4_call(s, Q4K_SWIGLU_MUL, tot_sh, 4, asw)) return 1;
                }
            }

            if (can_gu_dp4a && have_x_q8) {
                int64_t bpr = n_embd >> 5;
                int64_t sb  = (int64_t)sub_t * bpr;
                int64_t hb  = do_moe_h_q8 ? h_blks : 1;
                int same_gu = (g_ten->qtype == u_ten->qtype && g_ten->row_bytes == u_ten->row_bytes) ? 1 : 0;
                if (same_gu && (g_ten->qtype == QWEN4_GGML_Q4_K || g_ten->qtype == QWEN4_GGML_Q4_0)) {
                    PcArg agu[16] = {
                        a_int(n_embd), a_int(n_ff_ex), a_int(merged_gu), a_int(do_moe_h_q8), a_int((int64_t)g_ten->qtype), a_int(g_ten->row_bytes),
                        a_view(g_ten->dev,          0, g_ten->u16_count),
                        a_view(u_ten->dev,          0, u_ten->u16_count),
                        a_view(s->d_moe_active_exp, 0, max_act),
                        a_view(s->d_moe_n_active,   0, 1),
                        a_view(s->d_moe_gather_tok, 0, max_act),
                        a_view(s->d_x_q8_qs,        (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                        a_view(s->d_x_q8_dm,        (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                        a_view(s->d_moe_hidden,     0, max_act * n_ff_ex),
                        a_view(s->d_moe_h_q8_qs,    0, hb * 8),
                        a_view(s->d_moe_h_q8_dm,    0, hb)
                    };
                    if (q4_call(s, Q4K_MOE_GU_Q4_DP4A, gu_dp4a_groups, 16, agu)) return 1;
                } else if (same_gu && sub_t == 1 && n_embd <= 2048 && g_ten->qtype == QWEN4_GGML_IQ2_S) {
                    PcArg agu1[15] = {
                        a_int(n_embd), a_int(n_ff_ex), a_int(merged_gu), a_int(do_moe_h_q8), a_int(g_ten->row_bytes),
                        a_view(g_ten->dev,          0, g_ten->u16_count),
                        a_view(u_ten->dev,          0, u_ten->u16_count),
                        a_view(s->d_grids,          0, grid_cnt),
                        a_view(s->d_moe_active_exp, 0, max_act),
                        a_view(s->d_moe_n_active,   0, 1),
                        a_view(s->d_x_q8_qs,        (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                        a_view(s->d_x_q8_dm,        (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                        a_view(s->d_moe_hidden,     0, max_act * n_ff_ex),
                        a_view(s->d_moe_h_q8_qs,    0, hb * 8),
                        a_view(s->d_moe_h_q8_dm,    0, hb)
                    };
                    if (q4_call(s, Q4K_MOE_GU_1_IQ2_S_DP4A, gu_dp4a_groups, 15, agu1)) return 1;
                } else if (same_gu && (g_ten->qtype == QWEN4_GGML_IQ2_XS || g_ten->qtype == QWEN4_GGML_IQ2_S ||
                                       g_ten->qtype == QWEN4_GGML_IQ3_XXS)) {
                    Q4KId gu_kid = (g_ten->qtype == QWEN4_GGML_IQ2_XS) ? Q4K_MOE_GU_IQ2_XS_DP4A :
                                   ((g_ten->qtype == QWEN4_GGML_IQ2_S) ? Q4K_MOE_GU_IQ2_S_DP4A : Q4K_MOE_GU_IQ3_XXS_DP4A);
                    PcArg agu[16] = {
                        a_int(n_embd), a_int(n_ff_ex), a_int(merged_gu), a_int(do_moe_h_q8), a_int(g_ten->row_bytes),
                        a_view(g_ten->dev,          0, g_ten->u16_count),
                        a_view(u_ten->dev,          0, u_ten->u16_count),
                        a_view(s->d_grids,          0, grid_cnt),
                        a_view(s->d_moe_active_exp, 0, max_act),
                        a_view(s->d_moe_n_active,   0, 1),
                        a_view(s->d_moe_gather_tok, 0, max_act),
                        a_view(s->d_x_q8_qs,        (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                        a_view(s->d_x_q8_dm,        (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                        a_view(s->d_moe_hidden,     0, max_act * n_ff_ex),
                        a_view(s->d_moe_h_q8_qs,    0, hb * 8),
                        a_view(s->d_moe_h_q8_dm,    0, hb)
                    };
                    if (q4_call(s, gu_kid, gu_dp4a_groups, 16, agu)) return 1;
                } else {
                    PcArg agua[19] = {
                        a_int(n_embd), a_int(n_ff_ex), a_int(merged_gu), a_int(do_moe_h_q8),
                        a_int((int64_t)g_ten->qtype), a_int(g_ten->row_bytes),
                        a_int((int64_t)u_ten->qtype), a_int(u_ten->row_bytes),
                        a_view(g_ten->dev,          0, g_ten->u16_count),
                        a_view(u_ten->dev,          0, u_ten->u16_count),
                        a_view(s->d_grids,          0, grid_cnt),
                        a_view(s->d_moe_active_exp, 0, max_act),
                        a_view(s->d_moe_n_active,   0, 1),
                        a_view(s->d_moe_gather_tok, 0, max_act),
                        a_view(s->d_x_q8_qs,        (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                        a_view(s->d_x_q8_dm,        (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                        a_view(s->d_moe_hidden,     0, max_act * n_ff_ex),
                        a_view(s->d_moe_h_q8_qs,    0, hb * 8),
                        a_view(s->d_moe_h_q8_dm,    0, hb)
                    };
                    if (q4_call(s, Q4K_MOE_GU_ANY_DP4A, gu_dp4a_groups, 19, agua)) return 1;
                }
                moe_h_q8_ready = do_moe_h_q8;
            } else {
                PcArg agu[15] = {
                    a_int(n_embd), a_int(n_ff_ex), a_int(merged_gu),
                    a_int((int64_t)g_ten->qtype), a_int(g_ten->row_bytes),
                    a_int((int64_t)u_ten->qtype), a_int(u_ten->row_bytes),
                    a_view(g_ten->dev,              0, g_ten->u16_count),
                    a_view(u_ten->dev,              0, u_ten->u16_count),
                    a_view(s->d_grids,              0, grid_cnt),
                    a_view(s->d_moe_active_exp,     0, max_act),
                    a_view(s->d_moe_n_active,       0, 1),
                    a_view(s->d_moe_gather_tok,     0, max_act),
                    a_view(d_cur_in,                x_off, (int64_t)sub_t * n_embd),
                    a_view(s->d_moe_hidden,         0, max_act * n_ff_ex)
                };
                if (q4_call(s, Q4K_MOE_GU_DEDUP, gu_groups, 15, agu)) return 1;
            }

            if (can_aux_sh) {
                if (q4_join_aux(s)) return 1;
            } else if (has_shexp) {
                if (sh_is_q8s) {
                    if (!shexp_q8_emitted) {
                        if (q4_quantize_q8_into(s, s->d_shexp_mid, 0, L->ffn_down_shexp.cols, sub_t,
                                                s->d_sh_q8_qs, s->d_sh_q8_dm)) return 1;
                    }
                    if (q4_launch_proj_q8s_q8(s, L->ffn_down_shexp.rows, L->ffn_down_shexp.cols,
                                              L->ffn_down_shexp.q8s_blk_off,
                                              s->d_hc_q8s_qs, s->d_hc_q8s_ds, s->hc_q8s_blocks,
                                              s->d_sh_q8_qs, s->d_sh_q8_dm, 0,
                                              s->d_shexp_out, 0, sub_t)) return 1;
                } else if (sh_dp_chk != Q4K_COUNT && (L->ffn_down_shexp.cols & 255) == 0 && (L->ffn_down_shexp.row_bytes & 1) == 0 &&
                    !has_shexp_lora) {
                    if (!shexp_q8_emitted) {
                        if (q4_quantize_q8_into(s, s->d_shexp_mid, 0, L->ffn_down_shexp.cols, sub_t,
                                                s->d_sh_q8_qs, s->d_sh_q8_dm)) return 1;
                    }
                    if (q4_launch_dp4a_with_q8(s, sh_dp_chk, &L->ffn_down_shexp,
                                               s->d_sh_q8_qs, s->d_sh_q8_dm, 0,
                                               s->d_shexp_out, 0, sub_t, 1.0f, 0)) return 1;
                } else {
                    if (q4_launch_mm(s, &L->ffn_down_shexp, s->d_shexp_mid, 0, s->d_shexp_out, 0, sub_t, 1.0f, 0)) return 1;
                }
            }

            if (can_dn_dp4a) {
                if (!moe_h_q8_ready) {
                    if (q4_quantize_q8_into(s, s->d_moe_hidden, 0, n_ff_ex, (int)max_act,
                                            s->d_moe_h_q8_qs, s->d_moe_h_q8_dm)) return 1;
                }
                if (hc == 4 && n_embd == 2048 && s->cur_gate_ctrl == s->d_always_one) {
                    int do_ring_comb = (save_ring_hc && t0 == 0 && sub_t == n_tokens && s->d_ring_trunk_hc != 0) ? 1 : 0;
                    PcBuffer ring_v = do_ring_comb ? s->d_ring_trunk_hc : res_cur;
                    int64_t  ring_c = do_ring_comb ? ((int64_t)Q4_VERIFY_SLOTS * hc_dim) : ((int64_t)sub_t * hc_dim);
                    if (sub_t == 1) {
                        if (d_ten->qtype == QWEN4_GGML_IQ2_S || d_ten->qtype == QWEN4_GGML_IQ3_XXS) {
                            Q4KId dc1_kid = (d_ten->qtype == QWEN4_GGML_IQ2_S) ? Q4K_MOE_DN_COMBINE_1_IQ2_S : Q4K_MOE_DN_COMBINE_1_IQ3_XXS;
                            PcArg adc1[18] = {
                                a_int(n_embd), a_int(n_ff_ex),
                                a_int(has_shexp), a_int(scale_is_prob), a_int(do_ring_comb), a_int(d_ten->row_bytes),
                                a_view(d_ten->dev,            0, d_ten->u16_count),
                                a_view(s->d_grids,            0, grid_cnt),
                                a_view(s->d_moe_active_exp,   0, max_act),
                                a_view(s->d_moe_n_active,     0, 1),
                                a_view(s->d_moe_wts,          0, max_act),
                                a_view(s->d_moe_h_q8_qs,      0, h_blks * 8),
                                a_view(s->d_moe_h_q8_dm,      0, h_blks),
                                a_view(s->d_shexp_inpg,       0, 1),
                                a_view(s->d_shexp_out,        0, n_embd),
                                a_view(d_inj_ffn,             inj_off, hc),
                                a_view(res_cur,               res_off, hc_dim),
                                a_view(ring_v,                0, ring_c)
                            };
                            if (q4_call(s, dc1_kid, (n_embd + 7) / 8, 18, adc1)) return 1;
                        } else {
                            PcArg adc1a[19] = {
                                a_int(n_embd), a_int(n_ff_ex),
                                a_int(has_shexp), a_int(scale_is_prob), a_int(do_ring_comb),
                                a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes),
                                a_view(d_ten->dev,            0, d_ten->u16_count),
                                a_view(s->d_grids,            0, grid_cnt),
                                a_view(s->d_moe_active_exp,   0, max_act),
                                a_view(s->d_moe_n_active,     0, 1),
                                a_view(s->d_moe_wts,          0, max_act),
                                a_view(s->d_moe_h_q8_qs,      0, h_blks * 8),
                                a_view(s->d_moe_h_q8_dm,      0, h_blks),
                                a_view(s->d_shexp_inpg,       0, 1),
                                a_view(s->d_shexp_out,        0, n_embd),
                                a_view(d_inj_ffn,             inj_off, hc),
                                a_view(res_cur,               res_off, hc_dim),
                                a_view(ring_v,                0, ring_c)
                            };
                            if (q4_call(s, Q4K_MOE_DN_COMBINE_1_ANY, (n_embd + 7) / 8, 19, adc1a)) return 1;
                        }
                    } else {
                        if (d_ten->qtype == QWEN4_GGML_Q4_K || d_ten->qtype == QWEN4_GGML_Q4_0) {
                            PcArg adn[11] = {
                                a_int(n_embd), a_int(n_ff_ex), a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes),
                                a_view(d_ten->dev,            0, d_ten->u16_count),
                                a_view(s->d_moe_active_exp,   0, max_act),
                                a_view(s->d_moe_n_active,     0, 1),
                                a_view(s->d_moe_scatter_slot, 0, max_act),
                                a_view(s->d_moe_h_q8_qs,      0, h_blks * 8),
                                a_view(s->d_moe_h_q8_dm,      0, h_blks),
                                a_view(s->d_moe_slot_out,     0, max_act * n_embd)
                            };
                            if (q4_call(s, Q4K_MOE_DN_Q4_DP4A, dn_dp4a_groups, 11, adn)) return 1;
                        } else if (d_ten->qtype == QWEN4_GGML_IQ2_S || d_ten->qtype == QWEN4_GGML_IQ3_XXS ||
                                   d_ten->qtype == QWEN4_GGML_IQ2_XS) {
                            Q4KId dn_kid = (d_ten->qtype == QWEN4_GGML_IQ2_S) ? Q4K_MOE_DN_IQ2_S_DP4A :
                                           ((d_ten->qtype == QWEN4_GGML_IQ3_XXS) ? Q4K_MOE_DN_IQ3_XXS_DP4A : Q4K_MOE_DN_IQ2_XS_DP4A);
                            PcArg adn[11] = {
                                a_int(n_embd), a_int(n_ff_ex), a_int(d_ten->row_bytes),
                                a_view(d_ten->dev,            0, d_ten->u16_count),
                                a_view(s->d_grids,            0, grid_cnt),
                                a_view(s->d_moe_active_exp,   0, max_act),
                                a_view(s->d_moe_n_active,     0, 1),
                                a_view(s->d_moe_scatter_slot, 0, max_act),
                                a_view(s->d_moe_h_q8_qs,      0, h_blks * 8),
                                a_view(s->d_moe_h_q8_dm,      0, h_blks),
                                a_view(s->d_moe_slot_out,     0, max_act * n_embd)
                            };
                            if (q4_call(s, dn_kid, dn_dp4a_groups, 11, adn)) return 1;
                        } else {
                            PcArg adna[12] = {
                                a_int(n_embd), a_int(n_ff_ex), a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes),
                                a_view(d_ten->dev,            0, d_ten->u16_count),
                                a_view(s->d_grids,            0, grid_cnt),
                                a_view(s->d_moe_active_exp,   0, max_act),
                                a_view(s->d_moe_n_active,     0, 1),
                                a_view(s->d_moe_scatter_slot, 0, max_act),
                                a_view(s->d_moe_h_q8_qs,      0, h_blks * 8),
                                a_view(s->d_moe_h_q8_dm,      0, h_blks),
                                a_view(s->d_moe_slot_out,     0, max_act * n_embd)
                            };
                            if (q4_call(s, Q4K_MOE_DN_ANY_DP4A, dn_dp4a_groups, 12, adna)) return 1;
                        }
                        PcArg acr[12] = {
                            a_int(sub_t), a_int(n_embd), a_int(has_shexp), a_int(scale_is_prob), a_int(do_ring_comb),
                            a_view(s->d_moe_wts,      0, max_act),
                            a_view(s->d_moe_slot_out, 0, max_act * n_embd),
                            a_view(s->d_shexp_inpg,   0, sub_t),
                            a_view(s->d_shexp_out,    0, (int64_t)sub_t * n_embd),
                            a_view(d_inj_ffn,         inj_off, (int64_t)sub_t * hc),
                            a_view(res_cur,           res_off, (int64_t)sub_t * hc_dim),
                            a_view(ring_v,            0, ring_c)
                        };
                        if (q4_call(s, Q4K_MOE_HC_COMBINE_RING, (int64_t)sub_t * ((n_embd + 255) / 256), 12, acr)) return 1;
                    }
                    s->pend_moe_comb.active = 0;
                    if (do_ring_comb) s->ring_hc_written = 1;
                    continue;
                }
                if (d_ten->qtype == QWEN4_GGML_Q4_K || d_ten->qtype == QWEN4_GGML_Q4_0) {
                    PcArg adn[11] = {
                        a_int(n_embd), a_int(n_ff_ex), a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes),
                        a_view(d_ten->dev,              0, d_ten->u16_count),
                        a_view(s->d_moe_active_exp,     0, max_act),
                        a_view(s->d_moe_n_active,       0, 1),
                        a_view(s->d_moe_scatter_slot,   0, max_act),
                        a_view(s->d_moe_h_q8_qs,        0, h_blks * 8),
                        a_view(s->d_moe_h_q8_dm,        0, h_blks),
                        a_view(s->d_moe_slot_out,       0, max_act * n_embd)
                    };
                    if (q4_call(s, Q4K_MOE_DN_Q4_DP4A, dn_dp4a_groups, 11, adn)) return 1;
                } else if (d_ten->qtype == QWEN4_GGML_IQ2_S || d_ten->qtype == QWEN4_GGML_IQ3_XXS ||
                           d_ten->qtype == QWEN4_GGML_IQ2_XS) {
                    Q4KId dn_kid = (d_ten->qtype == QWEN4_GGML_IQ2_S) ? Q4K_MOE_DN_IQ2_S_DP4A :
                                   ((d_ten->qtype == QWEN4_GGML_IQ3_XXS) ? Q4K_MOE_DN_IQ3_XXS_DP4A : Q4K_MOE_DN_IQ2_XS_DP4A);
                    PcArg adn[11] = {
                        a_int(n_embd), a_int(n_ff_ex), a_int(d_ten->row_bytes),
                        a_view(d_ten->dev,              0, d_ten->u16_count),
                        a_view(s->d_grids,              0, grid_cnt),
                        a_view(s->d_moe_active_exp,     0, max_act),
                        a_view(s->d_moe_n_active,       0, 1),
                        a_view(s->d_moe_scatter_slot,   0, max_act),
                        a_view(s->d_moe_h_q8_qs,        0, h_blks * 8),
                        a_view(s->d_moe_h_q8_dm,        0, h_blks),
                        a_view(s->d_moe_slot_out,       0, max_act * n_embd)
                    };
                    if (q4_call(s, dn_kid, dn_dp4a_groups, 11, adn)) return 1;
                } else {
                    PcArg adna[12] = {
                        a_int(n_embd), a_int(n_ff_ex), a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes),
                        a_view(d_ten->dev,              0, d_ten->u16_count),
                        a_view(s->d_grids,              0, grid_cnt),
                        a_view(s->d_moe_active_exp,     0, max_act),
                        a_view(s->d_moe_n_active,       0, 1),
                        a_view(s->d_moe_scatter_slot,   0, max_act),
                        a_view(s->d_moe_h_q8_qs,        0, h_blks * 8),
                        a_view(s->d_moe_h_q8_dm,        0, h_blks),
                        a_view(s->d_moe_slot_out,       0, max_act * n_embd)
                    };
                    if (q4_call(s, Q4K_MOE_DN_ANY_DP4A, dn_dp4a_groups, 12, adna)) return 1;
                }
            } else {
                PcArg adn[11] = {
                    a_int(n_embd), a_int(n_ff_ex),
                    a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes),
                    a_view(d_ten->dev,              0, d_ten->u16_count),
                    a_view(s->d_grids,              0, grid_cnt),
                    a_view(s->d_moe_active_exp,     0, max_act),
                    a_view(s->d_moe_n_active,       0, 1),
                    a_view(s->d_moe_scatter_slot,   0, max_act),
                    a_view(s->d_moe_hidden,         0, max_act * n_ff_ex),
                    a_view(s->d_moe_slot_out,       0, max_act * n_embd)
                };
                if (q4_call(s, Q4K_MOE_DN_DEDUP, dn_groups, 11, adn)) return 1;
            }

            if (defer_combine && n_tokens <= 8) {
                s->pend_moe_comb.active        = 1;
                s->pend_moe_comb.n_tokens      = sub_t;
                s->pend_moe_comb.has_shexp     = has_shexp;
                s->pend_moe_comb.scale_is_prob = scale_is_prob;
                s->pend_moe_comb.save_ring_hc  = save_ring_hc;
                s->pend_moe_comb.d_sh_out      = 0;
                s->pend_moe_comb.sh_boff       = 0;
                s->pend_moe_comb.d_inj_ffn     = d_inj_ffn;
                s->pend_moe_comb.d_res_cur     = res_cur;
            } else {
                int64_t comb_groups = (int64_t)sub_t * ((n_embd + 255) / 256);
                PcArg acomb[12] = {
                    a_int(sub_t), a_int(n_embd), a_int(n_used), a_int(hc),
                    a_int(has_shexp), a_int(scale_is_prob),
                    a_view(s->d_moe_wts,      0,       max_act),
                    a_view(s->d_moe_slot_out, 0,       max_act * n_embd),
                    a_view(s->d_shexp_inpg,   0,       sub_t),
                    a_view(s->d_shexp_out,    0,       (int64_t)sub_t * n_embd),
                    a_view(d_inj_ffn,         inj_off, (int64_t)sub_t * hc),
                    a_view(res_cur,           res_off, (int64_t)sub_t * hc_dim)
                };
                if (q4_call(s, Q4K_MOE_HC_COMBINE, comb_groups, 12, acomb)) return 1;
            }
        }
        return 0;
    }

    if (s->pend_moe_comb.active && q4_flush_pending_moe_combine(s)) return 1;
    if (q4_run_moe_layer(s, L, il, n_tokens, d_cur_in, s->d_sub_out)) return 1;
    if (q4_run_hc_combine(s, n_tokens, *io_res_cur, d_inj_ffn, s->d_sub_out, *io_res_alt)) return 1;
    PcBuffer sw = *io_res_cur;
    *io_res_cur = *io_res_alt;
    *io_res_alt = sw;
    return 0;
}

static void q4_df_note_tokens(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !s->dflash_ready || !tokens || n_tokens <= 0 || !s->dflash_in_dv || !s->dflash_supp_stamp) return;
    const int V = (int)s->gguf.hp.n_vocab;
    coax_v_t_DfSupplement vs = { &s->dflash_supp, 1 };
    coax_v_u8  vdv = { s->dflash_in_dv, V };
    coax_v_u32 vst = { s->dflash_supp_stamp, V };
    coax_v_s32 vt  = { (int32_t *)tokens, n_tokens };
    (void)q4_dflash_supp_note_tokens(vs, V, QWEN4_DFLASH_MAX_SUPP, vdv, vst, vt);
}

static int q4_df_sync_supplement_gpu(Qwen4Session *s) {
    if (!s || !s->dflash_ready || !s->dflash_supp.dirty) return 0;
    const Qwen4Tensor *out_w = s->gguf.output.present ? &s->gguf.output : &s->gguf.tok_embd;
    int n = (int)s->dflash_supp.count;
    if (n > QWEN4_DFLASH_MAX_SUPP) n = QWEN4_DFLASH_MAX_SUPP;
    uint32_t row_qs[64 * 8];
    uint16_t row_ds[64];
    int ids_changed = 0;
    for (int i = 0; i < n; i++) {
        int32_t tid = s->dflash_supp.ids.e[i];
        if (tid >= 0 && s->dflash_supp_gpu_ids[i] != tid) {
            qwen4_dflash_quantize_output_row_q8s(out_w, tid, row_qs, row_ds);
            if (pc_upload(s->d_df_supp_qs + (uint64_t)i * 64ULL * 32ULL, row_qs, sizeof row_qs, s->stream) != PC_OK ||
                pc_upload(s->d_df_supp_ds + (uint64_t)i * 64ULL * 2ULL,  row_ds, sizeof row_ds, s->stream) != PC_OK) {
                return 1;
            }
            s->dflash_supp_gpu_ids[i] = tid;
            ids_changed = 1;
        }
    }
    if (ids_changed && n > 0) {
        if (pc_upload(s->d_df_supp_ids, s->dflash_supp_gpu_ids, (size_t)n * sizeof(int32_t), s->stream) != PC_OK) {
            return 1;
        }
    }
    s->dflash_supp.dirty = 0;
    return 0;
}

static int q4_launch_df_mma_q8s(Qwen4Session *s, int rows, int cols, int n_tok,
                                PcBuffer qs_buf, int64_t q_blk_off, PcBuffer ds_buf, int64_t tot_blks,
                                PcBuffer x_bf16_buf, uint64_t x_byte_off,
                                PcBuffer out_buf, uint64_t out_byte_off) {
    int half_m   = (rows <= 512) ? 1 : 0;
    int64_t rtiles = half_m ? ((rows + 7) >> 3) : ((rows + 15) >> 4);
    int64_t items = (int64_t)((n_tok + 7) >> 3) * rtiles;
    int64_t r_arg = (int64_t)(half_m ? -(rows + 1000000) : -rows);
    PcArg am[8] = {
        a_int(r_arg), a_int(cols), a_int(n_tok), a_int(q_blk_off),
        a_view(qs_buf, 0, tot_blks * 8),
        a_view(ds_buf, 0, tot_blks),
        a_view(x_bf16_buf, x_byte_off, (int64_t)n_tok * (cols >> 1)),
        a_view(out_buf, out_byte_off, (int64_t)n_tok * rows)
    };
    return q4_call(s, Q4K_DF_MMA_Q8S_B8, items, 8, am);
}

static int q4_emit_dflash_context_kv_pass(Qwen4Session *s, int feat_row_off, int n_rows) {
    s->active_stream = s->stream;
    if (q4_launch_df_mma_q8s(s, 2048, 10240, n_rows,
                             s->d_df_q8s_qs, 0, s->d_df_q8s_ds, DF_Q8S_TOTAL_BLKS,
                             s->d_df_feat, (uint64_t)feat_row_off * 10240ULL * 2ULL,
                             s->d_df_f32_scr, 0)) return 1;

    PcArg an[6] = {
        a_int(n_rows), a_int(DF_BF16_HNORM_OFF), a_f32(s->dflash_eps),
        a_view(s->d_df_f32_scr, 0, (int64_t)n_rows * 2048),
        a_view(s->d_df_bf16, 0, DF_BF16_TOTAL_U16),
        a_view(s->d_df_ctx, 0, (int64_t)n_rows * 2048)
    };
    if (q4_call(s, Q4K_DF_RMSNORM_BF16, n_rows, 6, an)) return 1;

    for (int l = 0; l < QWEN4_DFLASH_LAYERS; l++) {
        int64_t kv_blk = DF_Q8S_FC_BLKS + (int64_t)l * DF_Q8S_LAYER_STRIDE + DF_Q8S_KV_OFF;
        int kn_u16 = DF_BF16_LN_BASE + l * DF_BF16_LN_STRIDE + 4224;
        if (q4_launch_df_mma_q8s(s, 512, 2048, n_rows,
                                 s->d_df_q8s_qs, kv_blk, s->d_df_q8s_ds, DF_Q8S_TOTAL_BLKS,
                                 s->d_df_ctx, 0, s->d_df_f32_scr, 0)) return 1;
        PcArg akv[10] = {
            a_int(n_rows), a_int(l * QWEN4_DFLASH_RING_CAP * 256), a_int(kn_u16), a_f32(s->dflash_eps),
            a_view(s->d_df_ctx_ctrl, 0, 8),
            a_view(s->d_df_f32_scr, 0, (int64_t)n_rows * 512),
            a_view(s->d_df_bf16, 0, DF_BF16_TOTAL_U16),
            a_view(s->d_df_inv_freq, 0, 128),
            a_view(s->d_df_k_ring, 0, 5 * 2048 * 256),
            a_view(s->d_df_v_ring, 0, 5 * 2048 * 256)
        };
        if (q4_call(s, Q4K_DF_CTX_KV_WRITE, (int64_t)n_rows * 2, 10, akv)) return 1;
    }
    return 0;
}

static int q4_capture_dflash_ctx_graph(Qwen4Session *s, int n_rows) {
    if (!s || !s->dflash_ready || n_rows < 1 || n_rows > Q4_VERIFY_SLOTS) return 1;
    if (pc_capture_begin(s->stream) != PC_OK) return 1;
    s->graph_captured_this_step = 1;
    int cerr = q4_emit_dflash_context_kv_pass(s, 0, n_rows);
    s->active_stream = s->stream;
    if (!cerr && pc_capture_end(s->stream, &s->dflash_ctx_graphs[n_rows]) == PC_OK) return 0;
    PcGraph dummy = NULL;
    pc_capture_end(s->stream, &dummy);
    if (dummy) pc_graph_free(dummy);
    s->dflash_ctx_graphs[n_rows] = NULL;
    return 1;
}

static int q4_launch_dflash_context_kv(Qwen4Session *s, int feat_row_off, int pos0, int n_rows) {
    if (!s || !s->dflash_ready || n_rows <= 0) return 0;
    int32_t *cslot = s->h_df_pinned->ctx_ctrl_ring[(s->dflash_ctx_ring_cursor++) & 255u];
    memset(cslot, 0, 32ULL);
    cslot[5] = pos0;
    cslot[6] = n_rows;
    if (pc_upload(s->d_df_ctx_ctrl, cslot, 32ULL, s->stream) != PC_OK) return 1;

    int can_graph = (feat_row_off == 0 && n_rows <= Q4_VERIFY_SLOTS &&
                     s->use_cuda_graph && !pc_prof_active() && !s->has_legacy_lora_binds) ? 1 : 0;
    if (can_graph && !s->dflash_ctx_graphs[n_rows]) {
        if (q4_capture_dflash_ctx_graph(s, n_rows) != 0) can_graph = 0;
        else if (s->shared_weights) s->shared_weights->cuda_graph_captures_total++;
    }
    if (can_graph && s->dflash_ctx_graphs[n_rows]) {
        if (pc_replay(s->dflash_ctx_graphs[n_rows], s->stream) != PC_OK) return 1;
        if (s->shared_weights) s->shared_weights->cuda_graph_launches_total++;
    } else {
        if (q4_emit_dflash_context_kv_pass(s, feat_row_off, n_rows) != 0) return 1;
    }
    s->dflash_pos = pos0 + n_rows;
    return 0;
}

static int q4_emit_gpu_ple_gather(Qwen4Session *s, int n_items) {
    if (!s || !s->ple_table_gpu.present || !s->ple_table_gpu.dev || !s->d_ple_row_ids || n_items <= 0) return 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_rows   = (int64_t)n_items * hp->ple_n_heads;
    int64_t head_dim = hp->ple_head_dim;
    if (n_rows <= 0 || head_dim <= 0) return 0;
    float scale = s->gguf.per_layer_tok_embd_scale.present ? hp->ple_embd_scale : 1.0f;
    if (s->d_ple_emb == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
    if (s->d_ple_emb == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
    if (s->d_ple_emb == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
    if (s->d_ple_emb == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_ple_emb == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    PcArg aple[9] = {
        a_int(n_rows), a_int(head_dim), a_int((int64_t)s->ple_table_gpu.qtype),
        a_int(s->ple_table_gpu.row_bytes), a_f32(scale),
        a_view(s->d_ple_row_ids,     0, n_rows),
        a_view(s->ple_table_gpu.dev, 0, s->ple_table_gpu.u16_count),
        a_view(s->d_grids,           0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_ple_emb,         0, n_rows * head_dim)
    };
    return q4_call(s, Q4K_PLE_GATHER_DEQUANT, n_rows, 9, aple);
}

static int q4_dense_coop_mode(const Qwen4Session *s, const Q4GpuTensor *w) {
    if (!w || !w->present) return 0;
    if (s->use_sm90_fp8 && w->is_fp8 && w->is_swizzle64b && (w->cols & 127) == 0) return 10;
    if (s->use_sm120_nvfp4 && w->is_mxfp8 && w->is_swizzle64b && (w->cols & 127) == 0) return 11;
    if (w->qtype == QWEN4_GGML_Q4_S4 && w->dev && (w->cols & 255) == 0) return 1;
    if (w->is_q8s == 1 && (w->cols & 511) == 0) return 2;
    return 0;
}

static int q4_small_coop_mode(const Q4GpuTensor *w) {
    if (!w || !w->present) return 0;
    if (w->is_q8s == 1 && (w->cols & 511) == 0) return 2;
    if (w->dev && (w->row_bytes & 1) == 0 && (w->cols & 255) == 0) return 3;
    return 0;
}

/* Returns 1 if cooperative GDN ran, 0 if ineligible, -1 on CUDA error. */
static int q4_try_run_hc_gdn_coop_1(Qwen4Session *s, const Q4CudaLayer *L, int il,
                                    int apply_prev_combine, PcBuffer d_prev_inj, PcBuffer d_prev_blk_out,
                                    int save_ring, PcBuffer *io_res_cur, int *out_did_gr_write) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    if (s->coop_ctas_gdn < 32 || !s->d_coop_sync || save_ring || s->trunk_has_tree ||
        s->cur_gate_ctrl != s->d_always_one || s->pend_moe_comb.active ||
        s->has_legacy_lora_binds || q4_sgmv_hooks_active(s) ||
        hp->n_embd != 2048 || hp->hc_count != 4 || hp->hc_lowrank != 256 ||
        hp->ssm_group_count != 16 || hp->ssm_dt_rank != 32 || hp->ssm_state_size != 128) {
        return 0;
    }
    int merged_down = (L->hc_attn_down_inject.present && L->hc_attn_down_inject.is_q8s == 1 &&
                       L->hc_attn_down_inject.rows == 260) ? 1 : 0;
    int split_inj   = (!merged_down && L->hc_attn_down.present && L->hc_attn_down.is_q8s == 1 &&
                       L->hc_attn_down.rows == 256 && L->hc_attn_inject.present && L->hc_attn_inject.is_q8s == 1) ? 1 : 0;
    if ((!merged_down && !split_inj) || !L->hc_attn_up.present || L->hc_attn_up.is_q8s != 2) return 0;

    int qkv_merged = L->attn_qkv_gate.present ? 1 : 0;
    const Q4GpuTensor *wq = qkv_merged ? &L->attn_qkv_gate : &L->attn_qkv;
    int qkv_mode  = q4_dense_coop_mode(s, wq);
    int gate_mode = qkv_merged ? 1 : q4_dense_coop_mode(s, &L->attn_gate);
    if (!qkv_mode || !gate_mode || wq->rows != (qkv_merged ? 12288 : 8192) || wq->cols != 2048) return 0;
    if (qkv_mode >= 10 && !qkv_merged) return 0;
    if (!qkv_merged && (L->attn_gate.rows != 4096 || L->attn_gate.cols != 2048)) return 0;

    int ba_merged  = L->ssm_beta_alpha.present ? 1 : 0;
    const Q4GpuTensor *wba = ba_merged ? &L->ssm_beta_alpha : &L->ssm_beta;
    int ba_mode    = q4_small_coop_mode(wba);
    int alpha_mode = ba_merged ? 2 : q4_small_coop_mode(&L->ssm_alpha);
    if (!ba_mode || !alpha_mode || wba->rows != (ba_merged ? 64 : 32) || wba->cols != 2048) return 0;
    if (!ba_merged && (L->ssm_alpha.rows != 32 || L->ssm_alpha.cols != 2048)) return 0;

    int out_mode = q4_dense_coop_mode(s, &L->ssm_out);
    if (!out_mode || L->ssm_out.rows != 2048 || L->ssm_out.cols != 4096) return 0;
    if ((s->dev_info.major == 9 || s->dev_info.major == 12) && (qkv_mode < 10 || out_mode < 10 || ba_mode != 2 || alpha_mode != 2)) return 0;

    int rs = L->recr_slot;
    uint64_t ch_elems = 8192ULL * 3ULL;
    uint64_t st_elems = 32ULL * 128ULL * 128ULL;
    size_t st_elem_b  = s->gdn_use_bf16 ? sizeof(uint16_t) : sizeof(float);
    PcBuffer d_hist   = s->d_gdn_conv_hist + (uint64_t)rs * ch_elems * sizeof(float);
    PcBuffer d_state  = s->d_gdn_state + (uint64_t)rs * st_elems * (uint64_t)st_elem_b;
    PcBuffer inj_in   = apply_prev_combine ? d_prev_inj     : s->d_hc_inject;
    PcBuffer blk_in   = apply_prev_combine ? d_prev_blk_out : s->d_sub_out;
    int64_t d_boff    = merged_down ? L->hc_attn_down_inject.q8s_blk_off : L->hc_attn_down.q8s_blk_off;
    int64_t i_boff    = split_inj ? L->hc_attn_inject.q8s_blk_off : 0;
    int64_t qkv_stride = qkv_merged ? 12288 : 8192;
    int64_t ba_stride  = ba_merged ? 64 : 32;

    PcArg agdn[61] = {
        a_int(s->coop_ctas_gdn), a_int(apply_prev_combine ? 1 : 0), a_int(merged_down), a_int(split_inj),
        a_int(d_boff), a_int(i_boff), a_int(L->hc_attn_up.q8s_blk_off),
        a_int(qkv_merged), a_int(qkv_mode), a_int(wq->q8s_blk_off),
        a_int(gate_mode), a_int(qkv_merged ? 0 : L->attn_gate.q8s_blk_off),
        a_int(ba_merged), a_int(ba_mode), a_int((int64_t)wba->qtype), a_int(wba->row_bytes), a_int(wba->q8s_blk_off),
        a_int(alpha_mode), a_int(ba_merged ? 0 : (int64_t)L->ssm_alpha.qtype),
        a_int(ba_merged ? 0 : L->ssm_alpha.row_bytes), a_int(ba_merged ? 0 : L->ssm_alpha.q8s_blk_off),
        a_int(out_mode), a_int(L->ssm_out.q8s_blk_off), a_int((s->gdn_use_bf16 ? 1 : 0) | (s->gdn_kv_grouped ? 2 : 0)), a_f32(hp->rms_eps),
        a_view(s->d_coop_sync,   0, 16),
        a_view(inj_in,           0, 4),
        a_view(blk_in,           0, 2048),
        a_view(*io_res_cur,      0, 8192),
        a_view(L->hc_attn_norm,  0, 8192),
        a_view(s->d_hc_xn,       0, 8192),
        a_view(s->d_xn_q8_qs,    0, 256 * 8),
        a_view(s->d_xn_q8_dm,    0, 256),
        a_view(s->d_hc_q8s_qs,   0, s->hc_q8s_blocks * 8),
        a_view(s->d_hc_q8s_ds,   0, s->hc_q8s_blocks),
        a_view(s->d_hc_down_buf, 0, merged_down ? 260 : 256),
        a_view(s->d_hc_lo,       0, 4),
        a_view(s->d_hc_inject,   0, 4),
        a_view(s->d_cur,         0, 2048),
        a_view(s->d_x_q8_qs,     0, 128 * 8),
        a_view(s->d_x_q8_dm,     0, 128),
        (qkv_mode >= 10) ? a_view((qkv_mode == 10) ? wq->fp8_dev : wq->mxfp8_dev, 0, wq->rows * (wq->cols >> 2)) : q4_view_u32_or_dummy(wq, s->d_always_one),
        (qkv_mode >= 10) ? a_view((qkv_mode == 10) ? wq->fp8_scales : wq->mxfp8_scales, 0, wq->rows * (wq->cols >> 7)) : q4_view_u32_or_dummy(qkv_merged ? NULL : &L->attn_gate, s->d_always_one),
        q4_view_u16_or_dummy(wba, s->d_always_one),
        q4_view_u16_or_dummy(ba_merged ? NULL : &L->ssm_alpha, s->d_always_one),
        (out_mode >= 10) ? a_view((out_mode == 10) ? L->ssm_out.fp8_dev : L->ssm_out.mxfp8_dev, 0, L->ssm_out.rows * (L->ssm_out.cols >> 2)) : q4_view_u32_or_dummy(&L->ssm_out, s->d_always_one),
        (out_mode >= 10) ? a_view((out_mode == 10) ? L->ssm_out.fp8_scales : L->ssm_out.mxfp8_scales, 0, L->ssm_out.rows * (L->ssm_out.cols >> 7)) : a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_qkv_buf,     0, qkv_stride),
        a_view(s->d_z_buf,       0, 4096),
        a_view(s->d_ba_buf,      0, ba_stride),
        a_view(s->d_alpha_buf,   0, 32),
        a_view(L->ssm_conv1d,    0, 8192 * 4),
        a_view(d_hist,           0, (int64_t)ch_elems),
        a_view(s->d_conv_out,    0, 8192),
        a_view(L->ssm_a,         0, 32),
        a_view(L->ssm_dt_bias,   0, 32),
        a_view(L->ssm_norm,      0, 128),
        a_view(d_state,          0, s->gdn_use_bf16 ? (int64_t)st_elems : 1),
        a_view(d_state,          0, s->gdn_use_bf16 ? 1 : (int64_t)st_elems),
        a_view(s->d_gdn_raw_ho,  0, 4096),
        a_view(s->d_gdn_out,     0, 4096)
    };
    if (q4_call_coop(s, Q4K_HC_GDN_COOP_1, 61, agdn) != 0) return -1;
    s->x_q8_ready_buf   = 0;
    s->x_bf16_ready_buf = 0;
    s->x_fp8_ready_buf  = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    if (s->dflash_ready && il >= 0 && il < QWEN4_MAX_LAYERS && s->dflash_tap_slot[il] >= 0) {
        PcArg atap[5] = {
            a_int(1), a_int(0), a_int(s->dflash_tap_slot[il]),
            a_view(s->d_cur, 0, 2048),
            a_view(s->d_df_feat, 0, 10240LL)
        };
        if (q4_call(s, Q4K_DF_CAPTURE_TAP, 1, 5, atap)) return -1;
    }
    if (out_did_gr_write) *out_did_gr_write = 1;
    return 1;
}

/* Returns 1 if cooperative QSA prep + attention + GR_WRITE ran, 0 if ineligible, -1 on CUDA error. */
static int q4_try_run_hc_qsa_coop_1(Qwen4Session *s, const Q4CudaLayer *L, int il,
                                    int apply_prev_combine, PcBuffer d_prev_inj, PcBuffer d_prev_blk_out,
                                    int past_len, int dyn_graph_mode, int graph_btiles,
                                    PcBuffer d_cell_pos, PcBuffer *io_res_cur, int *out_did_gr_write) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    if (s->coop_ctas_qsa < 32 || !s->d_coop_sync || s->trunk_has_tree || s->capture_debug_qsa ||
        s->cur_gate_ctrl != s->d_always_one || s->pend_moe_comb.active ||
        s->has_legacy_lora_binds || q4_sgmv_hooks_active(s) ||
        hp->n_embd != 2048 || hp->hc_count != 4 || hp->hc_lowrank != 256 ||
        hp->n_head != 16 || hp->n_head_kv != 2 || hp->key_length != 256 || hp->value_length != 256) {
        return 0;
    }
    int merged_down = (L->hc_attn_down_inject.present && L->hc_attn_down_inject.is_q8s == 1 &&
                       L->hc_attn_down_inject.rows == 260) ? 1 : 0;
    int split_inj   = (!merged_down && L->hc_attn_down.present && L->hc_attn_down.is_q8s == 1 &&
                       L->hc_attn_down.rows == 256 && L->hc_attn_inject.present && L->hc_attn_inject.is_q8s == 1) ? 1 : 0;
    if ((!merged_down && !split_inj) || !L->hc_attn_up.present || L->hc_attn_up.is_q8s != 2) return 0;

    int qkv_merged = L->attn_qkv.present ? 1 : 0;
    const Q4GpuTensor *wq = qkv_merged ? &L->attn_qkv : &L->attn_q;
    int q_mode = q4_dense_coop_mode(s, wq);
    int k_mode = qkv_merged ? 1 : q4_dense_coop_mode(s, &L->attn_k);
    int v_mode = qkv_merged ? 1 : q4_dense_coop_mode(s, &L->attn_v);
    if (!q_mode || !k_mode || !v_mode || wq->rows != (qkv_merged ? 9216 : 8192) || wq->cols != 2048) return 0;
    if (q_mode >= 10 && !qkv_merged) return 0;
    if ((s->dev_info.major == 9 || s->dev_info.major == 12) && q_mode < 10) return 0;
    if (!qkv_merged && (L->attn_k.rows != 512 || L->attn_k.cols != 2048 ||
                        L->attn_v.rows != 512 || L->attn_v.cols != 2048)) return 0;

    int compress_ratio  = (int)hp->compress_ratios[il];
    int force_dense     = (s->disable_qsa || compress_ratio <= 1) ? 1 : 0;
    int max_keep_blocks = (int)(hp->indexer_top_k / 4);
    int need_sparse     = (!force_dense && L->indexer_q_proj.present &&
                           (dyn_graph_mode ? (graph_btiles > 0) : (((past_len + 1) / 4) > max_keep_blocks))) ? 1 : 0;
    int has_idx_k = L->indexer_k_proj.present ? 1 : 0;
    int ik_mode = has_idx_k ? q4_small_coop_mode(&L->indexer_k_proj) : 2;
    int iq_mode = need_sparse ? q4_small_coop_mode(&L->indexer_q_proj) : 2;
    if (!ik_mode || !iq_mode) return 0;
    if ((s->dev_info.major == 9 || s->dev_info.major == 12) && (ik_mode != 2 || iq_mode != 2)) return 0;
    if (has_idx_k && (hp->indexer_key_length != 128 || L->indexer_k_proj.rows != 128 || L->indexer_k_proj.cols != 2048)) return 0;
    if (need_sparse && (hp->indexer_head_count != 4 || hp->indexer_key_length != 128 ||
                        L->indexer_q_proj.rows != 512 || L->indexer_q_proj.cols != 2048)) return 0;

    int as = L->attn_slot;
    int write_pos = (as == 0 || as == s->n_attn_trunk) ? 1 : 0;
    int64_t kv_head_u16     = (int64_t)q4_kv_head_u16s(s->kv_mode, 256);
    int64_t kv_cap_elems    = (int64_t)(s->kv_cap + Q4_KV_SLACK) * 2LL * kv_head_u16;
    int64_t iraw_cap_elems  = (int64_t)(s->kv_cap + Q4_KV_SLACK) * 128LL;
    int64_t ipool_cap_elems = (int64_t)((s->kv_cap + Q4_KV_SLACK) / 4 + 4) * 128LL;
    int64_t cpos_cap_elems  = (int64_t)(s->kv_cap + Q4_KV_SLACK) * 3LL;
    int64_t past_arg        = dyn_graph_mode ? -1LL : (int64_t)past_len;
    int64_t d_boff          = merged_down ? L->hc_attn_down_inject.q8s_blk_off : L->hc_attn_down.q8s_blk_off;
    int64_t i_boff          = split_inj ? L->hc_attn_inject.q8s_blk_off : 0;
    PcBuffer inj_in         = apply_prev_combine ? d_prev_inj     : s->d_hc_inject;
    PcBuffer blk_in         = apply_prev_combine ? d_prev_blk_out : s->d_sub_out;
    PcBuffer ik_norm_v      = L->indexer_k_norm ? L->indexer_k_norm : L->attn_q_norm;
    PcBuffer iq_norm_v      = L->indexer_q_norm ? L->indexer_q_norm : L->attn_q_norm;
    PcBuffer iraw_v         = s->d_idx_k_raw[as]  ? s->d_idx_k_raw[as]  : s->d_kv_k[as];
    PcBuffer ipool_v        = s->d_idx_k_pool[as] ? s->d_idx_k_pool[as] : s->d_kv_k[as];

    PcArg aqsa[72] = {
        a_int(s->coop_ctas_qsa), a_int(apply_prev_combine ? 1 : 0), a_int(merged_down), a_int(split_inj),
        a_int(d_boff), a_int(i_boff), a_int(L->hc_attn_up.q8s_blk_off),
        a_int(qkv_merged), a_int(q_mode), a_int(wq->q8s_blk_off),
        a_int(k_mode), a_int(qkv_merged ? 0 : L->attn_k.q8s_blk_off),
        a_int(v_mode), a_int(qkv_merged ? 0 : L->attn_v.q8s_blk_off),
        a_int(has_idx_k), a_int(ik_mode), a_int(has_idx_k ? (int64_t)L->indexer_k_proj.qtype : 0),
        a_int(has_idx_k ? L->indexer_k_proj.row_bytes : 0), a_int(has_idx_k ? L->indexer_k_proj.q8s_blk_off : 0),
        a_int(write_pos), a_int(need_sparse),
        a_int(iq_mode), a_int(need_sparse ? (int64_t)L->indexer_q_proj.qtype : 0),
        a_int(need_sparse ? L->indexer_q_proj.row_bytes : 0), a_int(need_sparse ? L->indexer_q_proj.q8s_blk_off : 0),
        a_int(past_arg), a_int(s->kv_mode), a_int(hp->rope_dim), a_int(hp->rope_sections[1]), a_int(hp->rope_sections[2]),
        a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
        a_view(s->d_coop_sync,   0, 16),
        a_view(inj_in,           0, 4),
        a_view(blk_in,           0, 2048),
        a_view(*io_res_cur,      0, 8192),
        a_view(L->hc_attn_norm,  0, 8192),
        a_view(s->d_hc_xn,       0, 8192),
        a_view(s->d_xn_q8_qs,    0, 256 * 8),
        a_view(s->d_xn_q8_dm,    0, 256),
        a_view(s->d_hc_q8s_qs,   0, s->hc_q8s_blocks * 8),
        a_view(s->d_hc_q8s_ds,   0, s->hc_q8s_blocks),
        a_view(s->d_hc_down_buf, 0, merged_down ? 260 : 256),
        a_view(s->d_hc_lo,       0, 4),
        a_view(s->d_hc_inject,   0, 4),
        a_view(s->d_cur,         0, 2048),
        a_view(s->d_x_q8_qs,     0, 64 * 8),
        a_view(s->d_x_q8_dm,     0, 64),
        (q_mode >= 10) ? a_view((q_mode == 10) ? wq->fp8_dev : wq->mxfp8_dev, 0, wq->rows * (wq->cols >> 2)) : q4_view_u32_or_dummy(wq, s->d_always_one),
        (q_mode >= 10) ? a_view((q_mode == 10) ? wq->fp8_scales : wq->mxfp8_scales, 0, wq->rows * (wq->cols >> 7)) : q4_view_u32_or_dummy(qkv_merged ? NULL : &L->attn_k, s->d_always_one),
        q4_view_u32_or_dummy(qkv_merged ? NULL : &L->attn_v, s->d_always_one),
        q4_view_u16_or_dummy(has_idx_k ? &L->indexer_k_proj : NULL, s->d_always_one),
        q4_view_u16_or_dummy(need_sparse ? &L->indexer_q_proj : NULL, s->d_always_one),
        a_view(s->d_grids,       0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_qkv_buf,     0, qkv_merged ? 9216 : 8192),
        a_view(s->d_attn_k_in,   0, 512),
        a_view(s->d_attn_v_in,   0, 512),
        a_view(s->d_idx_k_raw_in,0, 128),
        a_view(s->d_idx_q_raw,   0, 512),
        a_view(L->attn_q_norm,   0, 256),
        a_view(L->attn_k_norm,   0, 256),
        a_view(ik_norm_v,        0, has_idx_k ? 128 : 256),
        a_view(iq_norm_v,        0, need_sparse ? 128 : 256),
        a_view(s->d_pos3d,       0, 7),
        a_view(s->d_attn_q,      0, 4096),
        a_view(s->d_attn_gate,   0, 4096),
        a_view(s->d_kv_k[as],    0, kv_cap_elems),
        a_view(s->d_kv_v[as],    0, kv_cap_elems),
        a_view(iraw_v,           0, has_idx_k ? iraw_cap_elems : 1),
        a_view(d_cell_pos,       0, cpos_cap_elems),
        a_view(ipool_v,          0, has_idx_k ? ipool_cap_elems : 1),
        a_view(s->d_idx_q_rot,   0, 512)
    };
    if (q4_call_coop(s, Q4K_HC_QSA_PREP_COOP_1, 72, aqsa) != 0) return -1;

    if (s->dflash_ready && il >= 0 && il < QWEN4_MAX_LAYERS && s->dflash_tap_slot[il] >= 0) {
        PcArg atap[5] = {
            a_int(1), a_int(0), a_int(s->dflash_tap_slot[il]),
            a_view(s->d_cur, 0, 2048),
            a_view(s->d_df_feat, 0, 10240LL)
        };
        if (q4_call(s, Q4K_DF_CAPTURE_TAP, 1, 5, atap)) return -1;
    }

    if (need_sparse) {
        int btiles = dyn_graph_mode ? graph_btiles : ((((past_len + 1) / 4) + 3) / 4);
        if (btiles < 1) btiles = 1;
        if (!dyn_graph_mode) {
            PcArg ascore16[9] = {
                a_int(1), a_int(btiles), a_int(s->score_stride), a_int(past_len),
                a_int(4), a_int(128),
                a_view(s->d_idx_q_rot,     0, 512),
                a_view(s->d_idx_k_pool[as],0, ipool_cap_elems),
                a_view(s->d_qsa_scores,    0, s->score_stride)
            };
            if (q4_call(s, Q4K_QSA_SCORE_BLOCKS_NB16, btiles, 9, ascore16)) return -1;
        } else {
            PcArg ascore[9] = {
                a_int(btiles), a_int(s->score_stride), a_int(past_arg), a_int(4), a_int(128),
                a_view(s->d_idx_q_rot,     0, 512),
                a_view(s->d_pos3d,         0, 7),
                a_view(s->d_idx_k_pool[as],0, ipool_cap_elems),
                a_view(s->d_qsa_scores,    0, s->score_stride)
            };
            if (q4_call(s, Q4K_QSA_SCORE_BLOCKS, btiles, 9, ascore)) return -1;
        }
        PcArg asel[9] = {
            a_int(past_arg), a_int(0), a_int(max_keep_blocks),
            a_int(s->score_stride), a_int(s->sel_stride),
            a_view(s->d_pos3d,       0, 7),
            a_view(s->d_qsa_scores,  0, s->score_stride),
            a_view(s->d_sel_indices, 0, s->sel_stride),
            a_view(s->d_sel_counts,  0, 1)
        };
        if (q4_call(s, Q4K_QSA_SELECT_TOPK, 1, 9, asel)) return -1;
    }

    int dense_flash = (force_dense || !need_sparse) ? 1 : 0;
    int n_splits = Q4_ATTN_SPLITS;
    PcArg ask[20] = {
        a_int(16), a_int(2), a_int(256), a_int(n_splits), a_int(s->sel_stride),
        a_int(s->kv_mode), a_int(dyn_graph_mode ? 0 : past_len),
        a_int(dyn_graph_mode ? 1 : 0), a_int(dense_flash), a_int(0),
        a_view(s->d_attn_q,      0, 4096),
        a_view(s->d_kv_k[as],    0, kv_cap_elems),
        a_view(s->d_kv_v[as],    0, kv_cap_elems),
        a_view(s->d_pos3d,       0, 7),
        a_view(s->d_sel_indices, 0, s->sel_stride),
        a_view(s->d_sel_counts,  0, 1),
        a_view(s->d_tree_masks,  0, 16),
        a_view(s->d_sk_max,      0, 16 * n_splits),
        a_view(s->d_sk_sum,      0, 16 * n_splits),
        a_view(s->d_sk_out,      0, 16 * n_splits * 256)
    };
    if (q4_call(s, Q4K_ATTN_GQA_SK, 16 * n_splits, 20, ask)) return -1;

    PcArg ared[11] = {
        a_int(256), a_int(n_splits), a_int(s->kv_mode), a_int(1),
        a_view(s->d_sk_max,    0, 16 * n_splits),
        a_view(s->d_sk_sum,    0, 16 * n_splits),
        a_view(s->d_sk_out,    0, 16 * n_splits * 256),
        a_view(s->d_attn_gate, 0, 4096),
        a_view(s->d_attn_cur,  0, 4096),
        a_view(s->d_x_q8_qs,   0, 128 * 8),
        a_view(s->d_x_q8_dm,   0, 128)
    };
    if (q4_call(s, Q4K_ATTN_SK_REDUCE, 16, 11, ared)) return -1;
    s->x_q8_ready_buf   = s->d_attn_cur;
    s->x_q8_ready_off   = 0;
    s->x_q8_ready_ntok  = 1;
    s->x_q8_ready_cols  = 4096;
    s->x_bf16_ready_buf = 0;
    s->x_fp8_ready_buf  = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;

    if (out_did_gr_write && L->attn_output.rows == 2048 && L->attn_output.cols == 4096) {
        int tc_m = q4_dense_coop_mode(s, &L->attn_output);
        if (tc_m >= 10) {
            int64_t neg_off = -(int64_t)tc_m;
            PcBuffer wd = (tc_m == 10) ? L->attn_output.fp8_dev : L->attn_output.mxfp8_dev;
            PcBuffer ws = (tc_m == 10) ? L->attn_output.fp8_scales : L->attn_output.mxfp8_scales;
            PcArg agrt[10] = {
                a_int(2048), a_int(4096), a_int(1), a_int(neg_off),
                a_view(wd, 0, 2048 * 1024), a_view(ws, 0, 2048 * 64),
                a_view(s->d_attn_cur, 0, 4096), a_view(s->d_always_one, 0, 1),
                a_view(s->d_hc_inject, 0, 4), a_view(*io_res_cur, 0, 8192)
            };
            if (q4_call(s, Q4K_DP4A_Q8S_GR_WRITE, 2048 / 8, 10, agrt)) return -1;
            *out_did_gr_write = 1;
            return 1;
        }
        if (L->attn_output.is_q8s == 1) {
            PcArg agr8[10] = {
                a_int(2048), a_int(4096), a_int(1), a_int(L->attn_output.q8s_blk_off),
                a_view(s->d_hc_q8s_qs, 0, s->hc_q8s_blocks * 8),
                a_view(s->d_hc_q8s_ds, 0, s->hc_q8s_blocks),
                a_view(s->d_x_q8_qs,   0, 128 * 8),
                a_view(s->d_x_q8_dm,   0, 128),
                a_view(s->d_hc_inject, 0, 4),
                a_view(*io_res_cur,    0, 8192)
            };
            if (q4_call(s, Q4K_DP4A_Q8S_GR_WRITE, 2048 / 4, 10, agr8)) return -1;
            *out_did_gr_write = 1;
            return 1;
        }
        if (L->attn_output.qtype == QWEN4_GGML_Q4_S4 && L->attn_output.dev) {
            PcArg agr4[8] = {
                a_int(2048), a_int(4096), a_int(1),
                a_view(L->attn_output.dev, 0, (int64_t)(L->attn_output.nbytes / 4)),
                a_view(s->d_x_q8_qs,       0, 128 * 8),
                a_view(s->d_x_q8_dm,       0, 128),
                a_view(s->d_hc_inject,     0, 4),
                a_view(*io_res_cur,        0, 8192)
            };
            if (q4_call(s, Q4K_DP4A_Q4S4_GR_WRITE, 2048 / 8, 8, agr4)) return -1;
            *out_did_gr_write = 1;
            return 1;
        }
    }
    if (q4_launch_mm(s, &L->attn_output, s->d_attn_cur, 0, s->d_sub_out, 0, 1, 1.0f, 0)) return -1;
    if (out_did_gr_write) *out_did_gr_write = 0;
    return 1;
}

/* Returns 1 if cooperative HC_FFN + MoE + combine_1 ran, 0 if ineligible, -1 on CUDA error. */
static int q4_try_run_hc_moe_coop_1(Qwen4Session *s, const Q4CudaLayer *L, int il,
                                    int apply_prev_combine, PcBuffer d_prev_inj, PcBuffer d_prev_blk_out,
                                    int save_ring_hc, PcBuffer *io_res_cur) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_ff_ex = (hp->n_ff_exp_arr[il] > 0) ? hp->n_ff_exp_arr[il] : hp->n_ff_exp;
    const Q4GpuTensor *d_ten = &L->ffn_down_exps;
    if (s->coop_ctas_moe < 32 || !s->d_coop_sync || s->cur_gate_ctrl != s->d_always_one ||
        s->pend_moe_comb.active || s->has_legacy_lora_binds || !L->has_q8s_router || !L->has_merged_router ||
        d_ten->host_offload || hp->n_embd != 2048 || hp->hc_count != 4 || hp->hc_lowrank != 256 ||
        hp->n_expert != 256 || hp->n_expert_used != 8 || (n_ff_ex & 255) != 0 || n_ff_ex < 256 || n_ff_ex > 4096) {
        return 0;
    }
    int merged_down = (L->hc_ffn_down_inject.present && L->hc_ffn_down_inject.is_q8s == 1 &&
                       L->hc_ffn_down_inject.rows == 260) ? 1 : 0;
    int split_inj   = (!merged_down && L->hc_ffn_down.present && L->hc_ffn_down.is_q8s == 1 &&
                       L->hc_ffn_down.rows == 256 && L->hc_ffn_inject.present && L->hc_ffn_inject.is_q8s == 1) ? 1 : 0;
    if ((!merged_down && !split_inj) || !L->hc_ffn_up.present || L->hc_ffn_up.is_q8s != 2) return 0;

    int merged_gu = L->ffn_gate_up_exps.present ? 1 : 0;
    const Q4GpuTensor *g_ten = merged_gu ? &L->ffn_gate_up_exps : &L->ffn_gate_exps;
    const Q4GpuTensor *u_ten = merged_gu ? &L->ffn_gate_up_exps : &L->ffn_up_exps;
    int has_shexp     = L->ffn_up_shexp.present ? 1 : 0;
    int scale_is_prob = (L->router_rows >= 257) ? 1 : 0;
    int is_hp_coop = (!q4_sgmv_hooks_active(s) && s->use_sm90_fp8 && merged_gu &&
                      g_ten->is_fp8 && g_ten->is_swizzle64b && d_ten->is_fp8 && d_ten->is_swizzle64b &&
                      (!has_shexp || (scale_is_prob && g_ten->depth == 257 && d_ten->depth == 257))) ? 1 : 0;
    int is_bw_coop = (!is_hp_coop && !q4_sgmv_hooks_active(s) && s->use_sm120_nvfp4 && merged_gu &&
                      g_ten->is_nvfp4 && g_ten->is_swizzle64b && d_ten->is_nvfp4 && d_ten->is_swizzle64b &&
                      (!has_shexp || (scale_is_prob && L->ffn_gate_up_shexp.present &&
                                      L->ffn_gate_up_shexp.is_mxfp8 && L->ffn_gate_up_shexp.is_swizzle64b &&
                                      L->ffn_down_shexp.is_mxfp8 && L->ffn_down_shexp.is_swizzle64b))) ? 1 : 0;
    if (!is_hp_coop && !is_bw_coop) {
        if (s->dev_info.major == 9 || s->dev_info.major == 12) return 0;
        if (!g_ten->dev || !u_ten->dev || !d_ten->dev ||
            (g_ten->row_bytes & 1) != 0 || (u_ten->row_bytes & 1) != 0 || (d_ten->row_bytes & 1) != 0 ||
            !q4_qtype_any_dp4a_supported(g_ten->qtype) || !q4_qtype_any_dp4a_supported(u_ten->qtype) ||
            !q4_qtype_any_dp4a_supported(d_ten->qtype)) {
            return 0;
        }
    }

    int sh_gu_mode    = is_hp_coop ? (has_shexp ? 10 : 0) : (is_bw_coop ? (has_shexp ? 11 : 0) : 0);
    int sh_dn_mode    = 0;
    if (has_shexp && !is_hp_coop && !is_bw_coop) {
        if (!scale_is_prob || L->ffn_gate_shexp.rows != n_ff_ex || L->ffn_up_shexp.rows != n_ff_ex ||
            L->ffn_gate_shexp.cols != 2048 || L->ffn_up_shexp.cols != 2048 ||
            L->ffn_down_shexp.rows != 2048 || L->ffn_down_shexp.cols != n_ff_ex) {
            return 0;
        }
        if (L->ffn_gate_shexp.qtype == QWEN4_GGML_Q4_S4 && L->ffn_up_shexp.qtype == QWEN4_GGML_Q4_S4 &&
            L->ffn_gate_shexp.dev && L->ffn_up_shexp.dev) {
            sh_gu_mode = 1;
        } else if (L->ffn_gate_shexp.is_q8s == 1 && L->ffn_up_shexp.is_q8s == 1) {
            sh_gu_mode = 2;
        } else if (L->ffn_gate_shexp.dev && L->ffn_up_shexp.dev &&
                   (L->ffn_gate_shexp.row_bytes & 1) == 0 && (L->ffn_up_shexp.row_bytes & 1) == 0 &&
                   q4_qtype_any_dp4a_supported(L->ffn_gate_shexp.qtype) &&
                   q4_qtype_any_dp4a_supported(L->ffn_up_shexp.qtype)) {
            sh_gu_mode = 3;
        } else {
            return 0;
        }
        if (L->ffn_down_shexp.qtype == QWEN4_GGML_Q4_S4 && L->ffn_down_shexp.dev) {
            sh_dn_mode = 1;
        } else if (L->ffn_down_shexp.is_q8s == 1 && (n_ff_ex & 511) == 0) {
            sh_dn_mode = 2;
        } else if (L->ffn_down_shexp.dev && (L->ffn_down_shexp.row_bytes & 1) == 0 &&
                   q4_qtype_any_dp4a_supported(L->ffn_down_shexp.qtype)) {
            sh_dn_mode = 3;
        } else {
            return 0;
        }
    }

    float w_scale     = hp->has_expert_weights_scale ? hp->expert_weights_scale : 1.0f;
    int do_ring_comb  = (save_ring_hc && s->d_ring_trunk_hc != 0) ? 1 : 0;
    PcBuffer ring_v   = do_ring_comb ? s->d_ring_trunk_hc : *io_res_cur;
    int64_t  ring_c   = do_ring_comb ? ((int64_t)Q4_VERIFY_SLOTS * 8192LL) : 8192LL;
    int64_t  d_boff   = merged_down ? L->hc_ffn_down_inject.q8s_blk_off : L->hc_ffn_down.q8s_blk_off;
    int64_t  i_boff   = split_inj ? L->hc_ffn_inject.q8s_blk_off : 0;
    int64_t  sh_blks  = n_ff_ex >> 5;
    int64_t  h_blks   = 8LL * sh_blks;
    PcBuffer inj_in   = apply_prev_combine ? d_prev_inj     : s->d_hc_inject;
    PcBuffer blk_in   = apply_prev_combine ? d_prev_blk_out : s->d_sub_out;

    int is_tc_coop = (is_hp_coop || is_bw_coop) ? 1 : 0;
    uint32_t g_sc_b = 0, u_sc_b = 0, d_sc_b = 0;
    if (is_bw_coop) {
        memcpy(&g_sc_b, &g_ten->nvfp4_gscale, 4);
        memcpy(&u_sc_b, &u_ten->nvfp4_gscale, 4);
        memcpy(&d_sc_b, &d_ten->nvfp4_gscale, 4);
    }
    int64_t g_tot_r = g_ten->rows * (g_ten->depth > 1 ? g_ten->depth : 1);
    int64_t d_tot_r = d_ten->rows * (d_ten->depth > 1 ? d_ten->depth : 1);
    int64_t act_cap = (is_hp_coop && has_shexp) ? 9 : 8;

    PcArg amoe[75] = {
        a_int(s->coop_ctas_moe), a_int(apply_prev_combine ? 1 : 0), a_int(merged_down), a_int(split_inj),
        a_int(d_boff), a_int(i_boff), a_int(L->hc_ffn_up.q8s_blk_off),
        a_int(L->router_rows), a_int(L->router_q8s_blk_off), a_int(is_tc_coop ? 0 : has_shexp), a_int(scale_is_prob),
        a_int(sh_gu_mode),
        a_int(has_shexp ? (int64_t)L->ffn_gate_shexp.qtype : 0),
        a_int(has_shexp ? L->ffn_gate_shexp.row_bytes : 0),
        a_int(is_bw_coop ? (int64_t)g_sc_b : (has_shexp ? L->ffn_gate_shexp.q8s_blk_off : 0)),
        a_int(has_shexp ? (int64_t)L->ffn_up_shexp.qtype : 0),
        a_int(has_shexp ? L->ffn_up_shexp.row_bytes : 0),
        a_int(is_bw_coop ? (int64_t)u_sc_b : (has_shexp ? L->ffn_up_shexp.q8s_blk_off : 0)),
        a_int(sh_dn_mode),
        a_int(has_shexp ? (int64_t)L->ffn_down_shexp.qtype : 0),
        a_int(has_shexp ? L->ffn_down_shexp.row_bytes : 0),
        a_int(is_bw_coop ? (int64_t)d_sc_b : (has_shexp ? L->ffn_down_shexp.q8s_blk_off : 0)),
        a_int(n_ff_ex), a_int(merged_gu),
        a_int(is_hp_coop ? 1000 : (is_bw_coop ? 1001 : (int64_t)g_ten->qtype)), a_int(g_ten->row_bytes),
        a_int((int64_t)u_ten->qtype), a_int(u_ten->row_bytes),
        a_int((int64_t)d_ten->qtype), a_int(d_ten->row_bytes),
        a_int(do_ring_comb), a_f32(w_scale), a_f32(hp->rms_eps),
        a_view(s->d_coop_sync,        0, 16),
        a_view(inj_in,                0, 4),
        a_view(blk_in,                0, 2048),
        a_view(*io_res_cur,           0, 8192),
        a_view(ring_v,                0, ring_c),
        a_view(L->hc_ffn_norm,        0, 8192),
        a_view(s->d_hc_xn,            0, 8192),
        a_view(s->d_xn_q8_qs,         0, 256 * 8),
        a_view(s->d_xn_q8_dm,         0, 256),
        a_view(s->d_hc_q8s_qs,        0, s->hc_q8s_blocks * 8),
        a_view(s->d_hc_q8s_ds,        0, s->hc_q8s_blocks),
        a_view(s->d_hc_down_buf,      0, merged_down ? 260 : 256),
        a_view(s->d_hc_lo,            0, 4),
        a_view(s->d_hc_inject_b,      0, 4),
        a_view(s->d_cur,              0, 2048),
        a_view(s->d_x_q8_qs,          0, 64 * 8),
        a_view(s->d_x_q8_dm,          0, 64),
        (is_bw_coop && has_shexp) ? a_view(L->ffn_gate_up_shexp.mxfp8_dev,    0, (2 * n_ff_ex) * 512) : q4_view_u32_or_dummy(has_shexp ? &L->ffn_gate_shexp : NULL, s->d_always_one),
        (is_bw_coop && has_shexp) ? a_view(L->ffn_gate_up_shexp.mxfp8_scales, 0, (2 * n_ff_ex) * 16)  : q4_view_u32_or_dummy(has_shexp ? &L->ffn_up_shexp   : NULL, s->d_always_one),
        (is_bw_coop && has_shexp) ? a_view(L->ffn_down_shexp.mxfp8_dev,       0, 2048 * (n_ff_ex >> 2)) : q4_view_u32_or_dummy(has_shexp ? &L->ffn_down_shexp : NULL, s->d_always_one),
        (is_bw_coop && has_shexp) ? a_view(L->ffn_down_shexp.mxfp8_scales,    0, 2048 * (n_ff_ex >> 6)) : q4_view_u16_or_dummy(has_shexp ? &L->ffn_gate_shexp : NULL, s->d_always_one),
        (is_bw_coop && g_ten->nvfp4_inv_pqs) ? a_view(g_ten->nvfp4_inv_pqs,   0, 4096)          : q4_view_u16_or_dummy(has_shexp ? &L->ffn_up_shexp   : NULL, s->d_always_one),
        (is_bw_coop && d_ten->nvfp4_inv_pqs) ? a_view(d_ten->nvfp4_inv_pqs,   0, 2 * n_ff_ex)   : q4_view_u16_or_dummy(has_shexp ? &L->ffn_down_shexp : NULL, s->d_always_one),
        is_hp_coop ? a_view(g_ten->fp8_dev,    0, g_tot_r * 1024) : (is_bw_coop ? a_view(g_ten->nvfp4_dev,    0, g_tot_r * 512) : a_view(g_ten->dev, 0, g_ten->u16_count)),
        is_hp_coop ? a_view(g_ten->fp8_scales, 0, g_tot_r * 32)   : (is_bw_coop ? a_view(g_ten->nvfp4_scales, 0, g_tot_r * 64)  : a_view(u_ten->dev, 0, u_ten->u16_count)),
        is_hp_coop ? a_view(d_ten->fp8_dev,    0, d_tot_r * (n_ff_ex >> 1)) : (is_bw_coop ? a_view(d_ten->nvfp4_dev,    0, d_tot_r * (n_ff_ex >> 2)) : a_view(d_ten->dev, 0, d_ten->u16_count)),
        is_hp_coop ? a_view(d_ten->fp8_scales, 0, d_tot_r * (n_ff_ex >> 7)) : (is_bw_coop ? a_view(d_ten->nvfp4_scales, 0, d_tot_r * (n_ff_ex >> 6)) : a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32)),
        a_view(s->d_moe_logits,       0, L->router_rows),
        a_view(s->d_moe_ids,          0, 8),
        a_view(s->d_moe_wts,          0, act_cap),
        a_view(s->d_shexp_inpg,       0, 1),
        a_view(s->d_moe_gather_tok,   0, 8),
        a_view(s->d_moe_scatter_slot, 0, 8),
        a_view(s->d_moe_active_exp,   0, act_cap),
        a_view(s->d_moe_n_active,     0, 1),
        a_view(s->d_shexp_mid,        0, n_ff_ex),
        a_view(s->d_sh_q8_qs,         0, sh_blks * 8),
        a_view(s->d_sh_q8_dm,         0, sh_blks),
        a_view(s->d_shexp_out,        0, 2048),
        a_view(s->d_moe_hidden,       0, act_cap * n_ff_ex + 9 * 2048),
        a_view(s->d_moe_h_q8_qs,      0, h_blks * 8),
        a_view(s->d_moe_h_q8_dm,      0, h_blks)
    };
    if (q4_call_coop(s, Q4K_HC_MOE_COOP_1, 75, amoe) != 0) return -1;
    s->pend_moe_comb.active = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    if (do_ring_comb) s->ring_hc_written = 1;
    return 1;
}

static int q4_run_single_trunk_layer(Qwen4Session *s, int il, int n_tokens, int past_len,
                                     int save_ring, int dyn_graph_mode, int graph_btiles,
                                     int defer_moe_comb, int save_ring_on_comb,
                                     PcBuffer *io_res_cur, PcBuffer *io_res_alt) {
    const Q4CudaLayer *L = &s->layers[il];

    if (L->is_ple) {
        if (s->pend_moe_comb.active && q4_flush_pending_moe_combine(s)) return 1;
        if (q4_run_ple_block(s, L, n_tokens, save_ring, *io_res_cur, *io_res_alt)) return 1;
        PcBuffer sw = *io_res_cur; *io_res_cur = *io_res_alt; *io_res_alt = sw;
    }

    int did_gr_write = 0;
    int ran_attn_coop = 0;
    /* Keep T=1 on the exact same GDN/QSA reduction order & DFlash2 tap path as T=2..8 when speculative decoding
       or FP8 MoE is active (prevents Q4K_HC_GDN_COOP_1 fused_1 parity divergence and skipped tap captures). */
    int allow_t1_coop = (n_tokens == 1 && !s->pend_moe_comb.active && !s->dflash_ready && !s->mtp_loaded) ? 1 : 0;
    if (allow_t1_coop) {
        if (L->is_recurrent) {
            int grc = q4_try_run_hc_gdn_coop_1(s, L, il, 0, 0, 0, save_ring, io_res_cur, &did_gr_write);
            if (grc < 0) return 1;
            if (grc > 0) ran_attn_coop = 1;
        } else {
            int qrc = q4_try_run_hc_qsa_coop_1(s, L, il, 0, 0, 0, past_len, dyn_graph_mode, graph_btiles,
                                               s->d_cell_pos3d, io_res_cur, &did_gr_write);
            if (qrc < 0) return 1;
            if (qrc > 0) ran_attn_coop = 1;
        }
    }

    if (!ran_attn_coop) {
        if (q4_run_hc_sublayer(s, n_tokens, 0, 0, 0, io_res_cur, io_res_alt,
                               L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject,
                               &L->hc_attn_up, 1, s->d_cur, s->d_hc_inject)) return 1;

        if (s->dflash_ready && il >= 0 && il < QWEN4_MAX_LAYERS && s->dflash_tap_slot[il] >= 0) {
            int df_row0 = (n_tokens > s->dflash_feat_cap) ? (n_tokens - s->dflash_feat_cap) : 0;
            int df_keep = n_tokens - df_row0;
            PcArg atap[5] = {
                a_int(df_keep), a_int(df_row0), a_int(s->dflash_tap_slot[il]),
                a_view(s->d_cur, 0, (int64_t)n_tokens * s->gguf.hp.n_embd),
                a_view(s->d_df_feat, 0, (int64_t)df_keep * 10240LL)
            };
            if (q4_call(s, Q4K_DF_CAPTURE_TAP, df_keep, 5, atap)) return 1;
        }

        if (L->is_recurrent) {
            if (q4_run_gdn_layer(s, L, n_tokens, save_ring, s->d_cur, s->d_sub_out,
                                 s->d_hc_inject, *io_res_cur, &did_gr_write)) return 1;
        } else {
            if (q4_run_qsa_layer(s, L, il, n_tokens, past_len, dyn_graph_mode, graph_btiles,
                                 s->d_cell_pos3d, s->d_cur, s->d_sub_out,
                                 s->d_hc_inject, *io_res_cur, &did_gr_write)) return 1;
        }
    }

    if (allow_t1_coop) {
        int mrc = q4_try_run_hc_moe_coop_1(s, L, il, did_gr_write ? 0 : 1, s->d_hc_inject, s->d_sub_out,
                                           save_ring_on_comb, io_res_cur);
        if (mrc < 0) return 1;
        if (mrc > 0) return 0;
    }

    /* Fold previous attention HC combine directly into hc_ffn's RMSNorm (unless OutGrWrite already updated res_cur)! */
    if (q4_run_hc_sublayer(s, n_tokens, did_gr_write ? 0 : 1, s->d_hc_inject, s->d_sub_out, io_res_cur, io_res_alt,
                           L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject,
                           &L->hc_ffn_up, 1, s->d_cur, s->d_hc_inject_b)) return 1;

    /* Fold MoE 8-slot weighted sum + shared expert + FFN HC combine into next layer's hc_attn_norm! */
    return q4_run_moe_layer_hc(s, NULL, L, il, n_tokens, defer_moe_comb, save_ring_on_comb,
                               s->d_cur, s->d_hc_inject_b, io_res_cur, io_res_alt);
}

/* Updates rolling PLE predecessor window for `n_tokens` and builds `prev_flat [n_tokens * (ngram - 1)]`. */
static void q4_build_ple_prev_batch(const Qwen4GGUFHParams *hp, int32_t rolling[QWEN4_MAX_PLE_NGRAM],
                                    const int32_t *tokens, const uint8_t *is_embd, int n_tokens,
                                    int32_t *out_prev_flat) {
    int hist_len = (int)hp->ple_ngram_size - 1;
    if (hist_len <= 0) return;
    for (int t = 0; t < n_tokens; t++) {
        for (int k = 0; k < hist_len; k++) {
            out_prev_flat[t * hist_len + k] = rolling[k];
        }
        int32_t cur_tok = (is_embd && is_embd[t]) ? hp->ple_embd_token : tokens[t];
        for (int k = 0; k + 1 < hist_len; k++) rolling[k] = rolling[k + 1];
        rolling[hist_len - 1] = cur_tok;
    }
}

static int q4_capture_verify_graph(Qwen4Session *s, int graph_mode, int n_tokens, int save_ring, int g_btiles) {
    s->graph_captured_this_step = 1;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;
    if (pc_capture_begin(s->stream) != PC_OK) {
        s->use_cuda_graph = 0;
        return 1;
    }
    s->pend_moe_comb.active = 0;
    s->ring_hc_written      = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    s->cur_gate_ctrl        = s->d_always_one;
    int64_t emb_items = (int64_t)n_tokens * (n_embd / 8);
    PcArg aemb_g[13] = {
        a_int(n_tokens), a_int((int64_t)s->tok_embd.qtype), a_int(n_embd), a_int(hc),
        a_int(s->tok_embd.row_bytes), a_int(0),
        a_view(s->d_tok_ids, 0, n_tokens),
        a_view(s->d_has_mask, 0, n_tokens),
        a_view(s->d_overrides, 0, (int64_t)n_tokens * n_embd),
        a_view(s->tok_embd.dev, 0, s->tok_embd.u16_count),
        a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_inp_embd, 0, (int64_t)n_tokens * n_embd),
        a_view(s->d_res_a, 0, (int64_t)n_tokens * hc_dim)
    };
    int cap_err = q4_call(s, Q4K_EMBED_HC_INIT, emb_items, 13, aemb_g);
    if (!cap_err && hp->n_ple > 0 && hp->ple_layer >= 0 && s->ple_table_gpu.present && s->ple_table_gpu.dev) {
        cap_err = q4_emit_gpu_ple_gather(s, n_tokens);
    }
    PcBuffer g_cur = s->d_res_a;
    PcBuffer g_alt = s->d_res_b;
    for (int il = 0; il < (int)hp->n_layer && !cap_err; il++) {
        int next_is_ple = (il + 1 < (int)hp->n_layer && s->layers[il + 1].is_ple) ? 1 : 0;
        int is_last_il  = (il + 1 == (int)hp->n_layer) ? 1 : 0;
        int defer_comb  = next_is_ple ? 0 : 1;
        int ring_comb   = (is_last_il && save_ring) ? 1 : 0;
        cap_err = q4_run_single_trunk_layer(s, il, n_tokens, s->pos, save_ring,
                                            1, g_btiles, defer_comb, ring_comb,
                                            &g_cur, &g_alt);
    }
    int used_comb_ring = s->ring_hc_written || (s->pend_moe_comb.active && s->pend_moe_comb.save_ring_hc);
    if (!cap_err) {
        cap_err = q4_run_hc_sublayer(s, n_tokens, 0, 0, 0, &g_cur, &g_alt, s->output_hc_norm,
                                     NULL, &s->output_hc_down, NULL, &s->output_hc_up,
                                     0, s->d_cur, s->d_hc_inject);
    }
    if (!cap_err && save_ring && !used_comb_ring && s->d_ring_trunk_hc) {
        int64_t tot_hc = (int64_t)n_tokens * hc_dim;
        PcArg acp[5] = {
            a_int(tot_hc), a_int(0), a_int(0),
            a_view(g_cur, 0, tot_hc),
            a_view(s->d_ring_trunk_hc, 0, (int64_t)Q4_VERIFY_SLOTS * hc_dim)
        };
        cap_err = q4_call(s, Q4K_COPY_F32, tot_hc, 5, acp);
    }
    if (!cap_err) {
        const Q4GpuTensor *lm_w = ((graph_mode == 2 || graph_mode == 3) && s->use_dvocab_lm_head)
                                ? &s->dvocab_head : &s->output;
        cap_err = q4_launch_mm(s, lm_w, s->d_cur, 0, s->d_logits, 0, n_tokens, 1.0f, 0);
    }
    s->pend_moe_comb.active = 0;
    s->ring_hc_written      = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    s->cur_gate_ctrl        = s->d_always_one;
    s->active_stream        = s->stream;
    if (!cap_err && pc_capture_end(s->stream, &s->verify_graphs[graph_mode][n_tokens]) == PC_OK) {
        s->verify_graph_res_hc[graph_mode][n_tokens] = g_cur;
        if (s->shared_weights) s->shared_weights->cuda_graph_captures_total++;
        return 0;
    }
    PcGraph dummy = NULL;
    pc_capture_end(s->stream, &dummy);
    if (dummy) pc_graph_free(dummy);
    s->verify_graphs[graph_mode][n_tokens] = NULL;
    s->use_cuda_graph = 0;
    return 1;
}

/* Executes `1 <= n_tokens <= Q4_MAX_BATCH` through the 40-layer trunk.
   `logits_mode`: 0 = skip LM head, 1 = compute ONLY last token's logits into slot 0,
                  2 = compute ALL `n_tokens` logits into slots `0..n_tokens-1` (MTP verify). */
static int q4_run_trunk_batch(Qwen4Session *s, const int32_t *tokens, const uint8_t *has_mask,
                              const float *overrides_dense, const Qwen4MropePos *mrope_pos,
                              int n_tokens, int logits_mode, int save_ring,
                              int32_t (*out_ring_ple_prev)[QWEN4_MAX_PLE_NGRAM],
                              PcBuffer *out_final_res_hc) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;

    if (s->pos + n_tokens > s->max_ctx) {
        q4_sess_err(s, "context limit exceeded (%d + %d > %d)", s->pos, n_tokens, s->max_ctx);
        return 1;
    }
    if (q4_ensure_kv_capacity(s, s->pos + n_tokens) != 0) return 1;
    for (int i = 0; i < n_tokens; i++) {
        if ((!has_mask || !has_mask[i]) && (tokens[i] < 0 || tokens[i] >= (int32_t)hp->n_vocab)) {
            q4_sess_err(s, "token ID %d out of range [0, %lld)", (int)tokens[i], (long long)hp->n_vocab);
            return 1;
        }
    }

    if (s->gdn_rank1_pending_a > 0 && q4_flush_gdn_rank1(s) != 0) return 1;
    s->pend_moe_comb.active = 0;
    s->ring_hc_written      = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    s->cur_gate_ctrl        = s->d_always_one;

    if (q4_ensure_host_batch_scr(s) != 0) return 1;
    int32_t *pos_host = s->h_batch_pos;
    memset(pos_host, 0, (size_t)(n_tokens * 3 + 4) * sizeof(int32_t));
    int next_mr = s->mrope_pos + n_tokens;
    int last_mr = s->mrope_pos + n_tokens - 1;
    if (mrope_pos) {
        int max_c = s->mrope_pos;
        for (int i = 0; i < n_tokens; i++) {
            pos_host[i * 3 + 0] = mrope_pos[i].t;
            pos_host[i * 3 + 1] = mrope_pos[i].h;
            pos_host[i * 3 + 2] = mrope_pos[i].w;
            if (mrope_pos[i].t > max_c) max_c = mrope_pos[i].t;
            if (mrope_pos[i].h > max_c) max_c = mrope_pos[i].h;
            if (mrope_pos[i].w > max_c) max_c = mrope_pos[i].w;
        }
        next_mr = max_c + 1;
        last_mr = mrope_pos[n_tokens - 1].t;
        if (mrope_pos[n_tokens - 1].h > last_mr) last_mr = mrope_pos[n_tokens - 1].h;
        if (mrope_pos[n_tokens - 1].w > last_mr) last_mr = mrope_pos[n_tokens - 1].w;
    } else {
        for (int i = 0; i < n_tokens; i++) {
            int32_t p = (int32_t)(s->mrope_pos + i);
            pos_host[i * 3 + 0] = p;
            pos_host[i * 3 + 1] = p;
            pos_host[i * 3 + 2] = p;
        }
    }
    (void)last_mr;
    /* Dynamic `past_len` slot at `pos3d[n_tokens * 3]` for per-width CUDA Graph replay (`T = 1..7`)! */
    pos_host[n_tokens * 3] = (int32_t)s->pos;

    int has_ov = (has_mask != NULL && overrides_dense != NULL) ? 1 : 0;
    if (pc_upload(s->d_tok_ids, tokens, (size_t)n_tokens * sizeof(int32_t), s->stream) != PC_OK ||
        pc_upload(s->d_pos3d, pos_host, (size_t)(n_tokens * 3 + 4) * sizeof(int32_t), s->stream) != PC_OK) {
        q4_sess_err(s, "failed to upload token/pos batch: %s", pc_log());
        return 1;
    }
    if (has_ov) {
        if (pc_upload(s->d_has_mask, has_mask, (size_t)n_tokens, s->stream) != PC_OK ||
            pc_upload(s->d_overrides, overrides_dense, (size_t)n_tokens * (size_t)n_embd * sizeof(float), s->stream) != PC_OK) {
            q4_sess_err(s, "failed to upload multimodal overrides: %s", pc_log());
            return 1;
        }
    }

    if (q4_sgmv_hooks_active(s)) {
        Qwen4Session *one_slot[1] = { s };
        if (q4_sgmv_sync_tables(s, one_slot, 1) != 0) {
            q4_sess_err(s, "failed to upload SGMV LoRA descriptor table");
            return 1;
        }
    }

    int graph_mode = (logits_mode == 1 && !save_ring && n_tokens == 1) ? 0
                   : ((logits_mode == 2 && save_ring && n_tokens >= 1 && n_tokens <= Q4_VERIFY_SLOTS) ? 1
                   : ((logits_mode == 3 && !save_ring && n_tokens == 1 && s->use_dvocab_lm_head) ? 2
                   : ((logits_mode == 4 && save_ring && n_tokens >= 1 && n_tokens <= Q4_VERIFY_SLOTS && s->use_dvocab_lm_head) ? 3 : -1)));
    int can_graph  = (s->use_cuda_graph && !pc_prof_active() && !s->has_legacy_lora_binds &&
                      !s->capture_debug_qsa && !has_ov && !s->trunk_has_tree && graph_mode >= 0 &&
                      hp->n_layer > 1 && hp->ple_layer == 1) ? 1 : 0;
    int g_max_keep = (int)(hp->indexer_top_k / 4);
    int g_n_blocks = (s->pos + n_tokens) / 4;
    int g_dense    = (s->disable_qsa || g_n_blocks <= g_max_keep) ? 1 : 0;
    int g_btiles   = g_dense ? 0 : (((g_n_blocks + 255) & ~255) / 4);

    /* Fast path (`T = 1` decode & `T = 2..7` MTP verify): pre-stage `8 KB * T` CPU PLE gather + async H2D
       FIRST so `embed + blk.0 .. blk.39 + output_hc + output` ALL replay in ONE `cuGraphLaunch`! */
    if (can_graph) {
        if (hp->n_ple > 0 && hp->ple_layer >= 0) {
            int32_t prev_flat[16 * QWEN4_MAX_PLE_NGRAM];
            int32_t row_idxs[16 * QWEN4_MAX_PLE_HEADS];
            int hist_len = (int)hp->ple_ngram_size - 1;
            if (save_ring && out_ring_ple_prev) {
                int32_t tmp_roll[QWEN4_MAX_PLE_NGRAM];
                memcpy(tmp_roll, s->ple_prev, sizeof tmp_roll);
                for (int t = 0; t < n_tokens; t++) {
                    int32_t one_prev[QWEN4_MAX_PLE_NGRAM];
                    q4_build_ple_prev_batch(hp, tmp_roll, &tokens[t], NULL, 1, one_prev);
                    for (int k = 0; k < hist_len; k++) prev_flat[t * hist_len + k] = one_prev[k];
                    memcpy(out_ring_ple_prev[t], tmp_roll, sizeof tmp_roll);
                }
                memcpy(s->ple_prev, tmp_roll, sizeof tmp_roll);
            } else {
                q4_build_ple_prev_batch(hp, s->ple_prev, tokens, NULL, n_tokens, prev_flat);
            }
            if (qwen4_ple_hash_ngram_rows(&s->gguf, tokens, NULL, (size_t)n_tokens, prev_flat, row_idxs) != 0) {
                q4_sess_err(s, "PLE n-gram row hash failed");
                return 1;
            }
            char ple_err[256] = "";
            size_t n_rows = (size_t)n_tokens * (size_t)hp->ple_n_heads;
            if (s->ple_table_gpu.present && s->ple_table_gpu.dev && s->d_ple_row_ids) {
                if (pc_upload(s->d_ple_row_ids, row_idxs, n_rows * sizeof(int32_t), s->stream) != PC_OK) {
                    q4_sess_err(s, "PLE row ID upload failed: %s", pc_log());
                    return 1;
                }
            } else {
                if (q4_gather_ple_rows_f32(s, row_idxs, n_rows, n_tokens > 1 ? 1 : 0,
                                           s->ple_host_pinned, ple_err, sizeof ple_err) != 0) {
                    q4_sess_err(s, "PLE mmap gather failed: %s", ple_err);
                    return 1;
                }
                size_t ple_bytes = (size_t)n_tokens * (size_t)n_embd * sizeof(float);
                if (pc_upload(s->d_ple_emb, s->ple_host_pinned, ple_bytes, s->stream) != PC_OK) {
                    q4_sess_err(s, "PLE async upload failed: %s", pc_log());
                    return 1;
                }
            }
        }

        if (s->graph_dense_mode != g_dense || s->graph_btiles != g_btiles) {
            int save_md = s->mtp_graph_dense, save_mb = s->mtp_graph_btiles;
            for (int m = 0; m < 4; m++) {
                for (int t = 0; t <= Q4_VERIFY_SLOTS; t++) {
                    if (s->verify_graphs[m][t]) {
                        pc_graph_free(s->verify_graphs[m][t]);
                        s->verify_graphs[m][t] = NULL;
                    }
                    s->verify_graph_res_hc[m][t] = 0;
                }
            }
            s->graph_dense_mode = g_dense;
            s->graph_btiles     = g_btiles;
            s->mtp_graph_dense  = save_md;
            s->mtp_graph_btiles = save_mb;
        }

        if (!s->verify_graphs[graph_mode][n_tokens]) {
            if (q4_capture_verify_graph(s, graph_mode, n_tokens, save_ring, g_btiles) != 0) {
                can_graph = 0;
            }
        }

        if (can_graph && s->verify_graphs[graph_mode][n_tokens]) {
            if (pc_replay(s->verify_graphs[graph_mode][n_tokens], s->stream) != PC_OK) {
                q4_sess_err(s, "CUDA Graph replay failed: %s", pc_log());
                return 1;
            }
            if (s->shared_weights) s->shared_weights->cuda_graph_launches_total++;
            PcBuffer final_hc = s->verify_graph_res_hc[graph_mode][n_tokens]
                              ? s->verify_graph_res_hc[graph_mode][n_tokens] : s->d_res_b;
            if (out_final_res_hc) *out_final_res_hc = final_hc;
            s->logits_valid     = 1;
            s->logits_synced    = 0;
            s->logits_is_dvocab = (logits_mode == 3 || logits_mode == 4) ? 1 : 0;
            s->logits_slot      = (logits_mode == 2 || logits_mode == 4) ? (n_tokens - 1) : 0;
            if (s->live_tokens) {
                memcpy(s->live_tokens + s->pos, tokens, (size_t)n_tokens * sizeof(int32_t));
                s->live_len = s->pos + n_tokens;
            }
            int pos_before = s->pos;
            s->pos += n_tokens;
            s->mrope_pos = next_mr;
            if (!save_ring && s->dflash_ready) {
                q4_df_note_tokens(s, tokens, n_tokens);
                int df_row0 = (n_tokens > s->dflash_feat_cap) ? (n_tokens - s->dflash_feat_cap) : 0;
                int df_keep = n_tokens - df_row0;
                if (q4_launch_dflash_context_kv(s, 0, pos_before + df_row0, df_keep) != 0) return 1;
            }
            return 0;
        }
        /* Note: if graph capture failed mid-turn, row_idxs/ple_host_pinned was already uploaded above! */
        if (hp->n_ple > 0 && hp->ple_layer >= 0 && s->ple_table_gpu.present && s->ple_table_gpu.dev) {
            if (q4_emit_gpu_ple_gather(s, n_tokens) != 0) return 1;
        }
        can_graph = 1; /* mark PLE already prepared so non-graph fallback does not advance ple_prev twice! */
    }

    /* Non-graph path (prefill `T > 7`, `logits_mode == 0`, multimodal `has_ov`, or `PC_PASS_PROF=1`):
       overlap `blk.0` GPU compute with host PLE gather on `ple_stream`! */
    int64_t emb_items = (int64_t)n_tokens * (n_embd / 8);
    PcArg aemb[13] = {
        a_int(n_tokens), a_int((int64_t)s->tok_embd.qtype), a_int(n_embd), a_int(hc),
        a_int(s->tok_embd.row_bytes), a_int(has_ov),
        a_view(s->d_tok_ids, 0, n_tokens),
        a_view(s->d_has_mask, 0, n_tokens),
        a_view(s->d_overrides, 0, (int64_t)n_tokens * n_embd),
        a_view(s->tok_embd.dev, 0, s->tok_embd.u16_count),
        a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_inp_embd, 0, (int64_t)n_tokens * n_embd),
        a_view(s->d_res_a, 0, (int64_t)n_tokens * hc_dim)
    };
    if (q4_call(s, Q4K_EMBED_HC_INIT, emb_items, 13, aemb)) return 1;

    PcBuffer res_cur = s->d_res_a;
    PcBuffer res_alt = s->d_res_b;

    if (hp->n_layer > 0 && hp->ple_layer != 0) {
        int next_ple0 = (1 < (int)hp->n_layer && s->layers[1].is_ple) ? 1 : 0;
        if (q4_run_single_trunk_layer(s, 0, n_tokens, s->pos, save_ring,
                                      0, 0, next_ple0 ? 0 : 1, 0, &res_cur, &res_alt)) return 1;
    }

    if (!can_graph && hp->n_ple > 0 && hp->ple_layer >= 0) {
        int32_t *prev_flat = s->h_batch_ple_prev;
        int32_t *row_idxs  = s->h_batch_ple_rows;
        int hist_len = (int)hp->ple_ngram_size - 1;

        if (save_ring && out_ring_ple_prev) {
            int32_t tmp_roll[QWEN4_MAX_PLE_NGRAM];
            memcpy(tmp_roll, s->ple_prev, sizeof tmp_roll);
            for (int t = 0; t < n_tokens; t++) {
                if (s->trunk_has_tree && t >= 1) {
                    int ps = s->trunk_parent_slots[t];
                    if (ps >= 0 && ps < t) memcpy(tmp_roll, out_ring_ple_prev[ps], sizeof tmp_roll);
                }
                int32_t one_prev[QWEN4_MAX_PLE_NGRAM];
                q4_build_ple_prev_batch(hp, tmp_roll, &tokens[t], has_mask ? &has_mask[t] : NULL, 1, one_prev);
                for (int k = 0; k < hist_len; k++) prev_flat[t * hist_len + k] = one_prev[k];
                memcpy(out_ring_ple_prev[t], tmp_roll, sizeof tmp_roll);
            }
            memcpy(s->ple_prev, tmp_roll, sizeof tmp_roll);
        } else {
            q4_build_ple_prev_batch(hp, s->ple_prev, tokens, has_mask, n_tokens, prev_flat);
        }

        if (qwen4_ple_hash_ngram_rows(&s->gguf, tokens, has_mask, (size_t)n_tokens, prev_flat, row_idxs) != 0) {
            q4_sess_err(s, "PLE n-gram row hash failed");
            return 1;
        }
        char ple_err[256] = "";
        size_t n_rows = (size_t)n_tokens * (size_t)hp->ple_n_heads;
        if (s->ple_table_gpu.present && s->ple_table_gpu.dev && s->d_ple_row_ids) {
            if (pc_upload(s->d_ple_row_ids, row_idxs, n_rows * sizeof(int32_t), s->stream) != PC_OK ||
                q4_emit_gpu_ple_gather(s, n_tokens) != 0) {
                if (!s->error[0]) q4_sess_err(s, "GPU PLE gather failed: %s", pc_log());
                return 1;
            }
        } else {
            if (q4_gather_ple_rows_f32(s, row_idxs, n_rows, n_tokens > 1 ? 1 : 0,
                                       s->ple_host_pinned, ple_err, sizeof ple_err) != 0) {
                q4_sess_err(s, "PLE mmap gather failed: %s", ple_err);
                return 1;
            }
            size_t ple_bytes = (size_t)n_tokens * (size_t)n_embd * sizeof(float);
            if (pc_upload(s->d_ple_emb, s->ple_host_pinned, ple_bytes, s->ple_stream) != PC_OK ||
                pc_record(s->ple_event, s->ple_stream) != PC_OK ||
                pc_wait(s->stream, s->ple_event) != PC_OK) {
                q4_sess_err(s, "PLE async stream sync failed: %s", pc_log());
                return 1;
            }
        }
    }

    int start_il = (hp->n_layer > 0 && hp->ple_layer != 0) ? 1 : 0;
    int can_defer_final = ((logits_mode == 2 && n_tokens <= 8) || (logits_mode == 1 && n_tokens == 1)) ? 1 : 0;

    for (int il = start_il; il < (int)hp->n_layer; il++) {
        int next_is_ple = (il + 1 < (int)hp->n_layer && s->layers[il + 1].is_ple) ? 1 : 0;
        int is_last_il  = (il + 1 == (int)hp->n_layer) ? 1 : 0;
        int defer_comb  = next_is_ple ? 0 : (is_last_il ? can_defer_final : 1);
        int ring_comb   = (is_last_il && can_defer_final && save_ring) ? 1 : 0;
        if (q4_run_single_trunk_layer(s, il, n_tokens, s->pos, save_ring,
                                      0, 0, defer_comb, ring_comb, &res_cur, &res_alt)) return 1;
    }

    int used_comb_ring = (s->ring_hc_written || (s->pend_moe_comb.active && s->pend_moe_comb.save_ring_hc)) ? 1 : 0;
    if (save_ring && !used_comb_ring && s->d_ring_trunk_hc) {
        if (s->pend_moe_comb.active && q4_flush_pending_moe_combine(s)) return 1;
        int64_t tot_hc = (int64_t)n_tokens * hc_dim;
        PcArg acp[5] = {
            a_int(tot_hc), a_int(0), a_int(0),
            a_view(res_cur, 0, tot_hc),
            a_view(s->d_ring_trunk_hc, 0, (int64_t)Q4_VERIFY_SLOTS * hc_dim)
        };
        if (q4_call(s, Q4K_COPY_F32, tot_hc, 5, acp)) return 1;
    }

    if (logits_mode == 1 || logits_mode == 3) {
        int use_dv_lm = (logits_mode == 3 && s->use_dvocab_lm_head) ? 1 : 0;
        uint64_t last_hc_off = (uint64_t)(n_tokens - 1) * (uint64_t)hc_dim * sizeof(float);
        PcBuffer h_one = res_cur + last_hc_off, h_alt = res_alt;
        if (q4_run_hc_sublayer(s, 1, 0, 0, 0, &h_one, &h_alt, s->output_hc_norm,
                               NULL, &s->output_hc_down, NULL, &s->output_hc_up,
                               0, s->d_cur, s->d_hc_inject)) return 1;
        if (n_tokens == 1) { res_cur = h_one; res_alt = h_alt; }
        if (q4_launch_mm(s, use_dv_lm ? &s->dvocab_head : &s->output, s->d_cur, 0, s->d_logits, 0, 1, 1.0f, 0)) return 1;
        s->logits_valid     = 1;
        s->logits_synced    = 0;
        s->logits_is_dvocab = use_dv_lm;
        s->logits_slot      = 0;
    } else if (logits_mode == 2 || logits_mode == 4) {
        int use_dv_lm = (logits_mode == 4 && s->use_dvocab_lm_head) ? 1 : 0;
        if (q4_run_hc_sublayer(s, n_tokens, 0, 0, 0, &res_cur, &res_alt, s->output_hc_norm,
                               NULL, &s->output_hc_down, NULL, &s->output_hc_up,
                               0, s->d_cur, s->d_hc_inject)) return 1;
        if (q4_launch_mm(s, use_dv_lm ? &s->dvocab_head : &s->output, s->d_cur, 0, s->d_logits, 0, n_tokens, 1.0f, 0)) return 1;
        s->logits_valid     = 1;
        s->logits_synced    = 0;
        s->logits_is_dvocab = use_dv_lm;
        s->logits_slot      = n_tokens - 1;
    } else {
        if (s->pend_moe_comb.active) {
            if (q4_flush_pending_moe_combine(s)) return 1;
        }
        s->logits_valid     = 0;
        s->logits_synced    = 0;
        s->logits_is_dvocab = 0;
        s->logits_slot      = 0;
    }

    if (out_final_res_hc) *out_final_res_hc = res_cur;

    if (s->live_tokens) {
        memcpy(s->live_tokens + s->pos, tokens, (size_t)n_tokens * sizeof(int32_t));
        s->live_len = s->pos + n_tokens;
    }
    int pos_before = s->pos;
    s->pos += n_tokens;
    s->mrope_pos = next_mr;
    if (!save_ring && s->dflash_ready) {
        q4_df_note_tokens(s, tokens, n_tokens);
        int df_row0 = (n_tokens > s->dflash_feat_cap) ? (n_tokens - s->dflash_feat_cap) : 0;
        int df_keep = n_tokens - df_row0;
        if (q4_launch_dflash_context_kv(s, 0, pos_before + df_row0, df_keep) != 0) return 1;
    }
    return 0;
}

/* Embeds `n_tokens` token IDs into `s->d_inp_embd` (for MTP priming/drafting). */
static int q4_embed_only(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    if (pc_upload(s->d_tok_ids, tokens, (size_t)n_tokens * sizeof(int32_t), s->stream) != PC_OK) return 1;
    int64_t emb_items = (int64_t)n_tokens * (hp->n_embd / 8);
    PcArg aemb[13] = {
        a_int(n_tokens), a_int((int64_t)s->tok_embd.qtype), a_int(hp->n_embd), a_int(hp->hc_count),
        a_int(s->tok_embd.row_bytes), a_int(0),
        a_view(s->d_tok_ids, 0, n_tokens),
        a_view(s->d_has_mask, 0, n_tokens),
        a_view(s->d_overrides, 0, (int64_t)n_tokens * hp->n_embd),
        a_view(s->tok_embd.dev, 0, s->tok_embd.u16_count),
        a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_inp_embd, 0, (int64_t)n_tokens * hp->n_embd),
        a_view(s->d_res_b, 0, (int64_t)n_tokens * hp->hc_dim)
    };
    return q4_call(s, Q4K_EMBED_HC_INIT, emb_items, 13, aemb);
}

/* Runs `n_tokens` through `blk.40` NextN MTP block starting at explicit `mtp_pos0` / `mtp_mr0`:
   - `d_tok_embd_in`: `[n_tokens, n_embd]` embeddings of shifted tokens `t_{p+1}`
   - `d_h_in` + `h_in_byte_off`: `[n_tokens, hc_dim]` hidden states `h_trunk[p]` or drafted `h_mtp`
   - `d_out_last_h` (optional): receives the last token's post-MTP `res_hc` (`[hc_dim]`)
   - `logits_mode`: 0 = skip LM head, 1 = full `s->output`, 2 = `40,960`-row Q8S `dvocab`! */
static int q4_run_mtp_core(Qwen4Session *s, PcBuffer d_tok_embd_in,
                           PcBuffer d_h_in, uint64_t h_in_byte_off,
                           int mtp_pos0, int n_tokens, int dyn_graph_mode, int graph_btiles,
                           int logits_mode, int logits_slot, PcBuffer *out_res_cur) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int ml = (int)hp->n_layer;
    const Q4CudaLayer *L = &s->layers[ml];
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;

    s->pend_moe_comb.active = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    if (!dyn_graph_mode && q4_ensure_kv_capacity(s, mtp_pos0 + n_tokens) != 0) return 1;
    int kv_only = (logits_mode == 0 && out_res_cur == NULL && !dyn_graph_mode) ? 1 : 0;

    int64_t cat_tot = (int64_t)n_tokens * hc * (2 * n_embd);
    PcArg aprep[10] = {
        a_int(n_tokens), a_int(n_embd), a_int(hc), a_int(hc_dim), a_f32(hp->rms_eps),
        a_view(d_tok_embd_in, 0, (int64_t)n_tokens * n_embd),
        a_view(d_h_in, h_in_byte_off, (int64_t)n_tokens * hc_dim),
        a_view(L->nextn_enorm, 0, n_embd),
        a_view(L->nextn_hnorm, 0, hc_dim),
        a_view(s->d_mtp_eh_cat, 0, cat_tot)
    };
    if (q4_call(s, Q4K_MTP_EH_PREP, (int64_t)n_tokens * hc, 10, aprep)) return 1;

    if (q4_launch_mm(s, &L->nextn_eh_proj, s->d_mtp_eh_cat, 0, s->d_res_a, 0,
                     n_tokens * (int)hc, 1.0f, 0)) return 1;

    PcBuffer res_cur = s->d_res_a;
    PcBuffer res_alt = s->d_res_b;

    int did_gr_write = 0;
    int ran_mtp_qsa_coop = 0;
    if (n_tokens == 1 && !kv_only && !s->pend_moe_comb.active) {
        int qrc = q4_try_run_hc_qsa_coop_1(s, L, ml, 0, 0, 0, mtp_pos0, dyn_graph_mode, graph_btiles,
                                           s->d_mtp_cell_pos3d, &res_cur, &did_gr_write);
        if (qrc < 0) return 1;
        if (qrc > 0) ran_mtp_qsa_coop = 1;
    }
    if (!ran_mtp_qsa_coop) {
        if (q4_run_hc_sublayer(s, n_tokens, 0, 0, 0, &res_cur, &res_alt,
                               L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject,
                               &L->hc_attn_up, 1, s->d_cur, s->d_hc_inject)) return 1;
        if (q4_run_qsa_layer_ex(s, L, ml, n_tokens, mtp_pos0, dyn_graph_mode, graph_btiles, kv_only,
                                s->d_mtp_cell_pos3d, s->d_cur, s->d_sub_out,
                                s->d_hc_inject, res_cur, &did_gr_write)) return 1;
        if (kv_only) return 0;
    }

    int ran_mtp_moe_coop = 0;
    if (n_tokens == 1 && !s->pend_moe_comb.active) {
        int mrc = q4_try_run_hc_moe_coop_1(s, L, ml, did_gr_write ? 0 : 1, s->d_hc_inject, s->d_sub_out,
                                           0, &res_cur);
        if (mrc < 0) return 1;
        if (mrc > 0) ran_mtp_moe_coop = 1;
    }
    if (!ran_mtp_moe_coop) {
        if (q4_run_hc_sublayer(s, n_tokens, did_gr_write ? 0 : 1, s->d_hc_inject, s->d_sub_out, &res_cur, &res_alt,
                               L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject,
                               &L->hc_ffn_up, 1, s->d_cur, s->d_hc_inject_b)) return 1;

        int defer_comb = (logits_mode != 0 && n_tokens == 1) ? 1 : 0;
        if (q4_run_moe_layer_hc(s, NULL, L, ml, n_tokens, defer_comb, 0,
                                s->d_cur, s->d_hc_inject_b, &res_cur, &res_alt)) return 1;
    }

    if (logits_mode != 0) {
        uint64_t last_off = (uint64_t)(n_tokens - 1) * (uint64_t)hc_dim * sizeof(float);
        uint64_t lg_off   = (uint64_t)logits_slot * (uint64_t)hp->n_vocab * sizeof(float);
        PcBuffer h_one = res_cur + last_off, h_alt = res_alt;
        if (q4_run_hc_sublayer(s, 1, 0, 0, 0, &h_one, &h_alt, L->nextn_hc_head_norm,
                               NULL, &L->nextn_hc_head_down, NULL, &L->nextn_hc_head_up,
                               0, s->d_cur, s->d_hc_inject)) return 1;
        if (n_tokens == 1) { res_cur = h_one; res_alt = h_alt; }
        if (logits_mode == 2 && s->mtp_dvocab_ready == 2) {
            int64_t x_blk_base = 0;
            if (q4_ensure_x_q8(s, s->d_cur, 0, n_embd, 1, &x_blk_base) != 0) return 1;
            int64_t bpr    = n_embd >> 5;
            int64_t dv_u32 = ((int64_t)Q4_DVOCAB_SIZE / 4) * (n_embd / 256) * 148LL;
            int64_t lg_cap = (int64_t)Q4_VERIFY_SLOTS * (int64_t)hp->n_vocab;
            PcArg adv1[7] = {
                a_int(Q4_DVOCAB_SIZE), a_int(n_embd), a_int((int64_t)(lg_off / sizeof(float))),
                a_view(s->d_mtp_dvocab_qs, 0, dv_u32),
                a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), bpr * 8),
                a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        bpr),
                a_view(s->d_logits,  0, lg_cap)
            };
            if (s->d_logits == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
            if (s->d_logits == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
            if (s->d_logits == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
            if (s->d_logits == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
            if (s->d_logits == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
            if (q4_call(s, Q4K_DP4A_Q4S4_DVOCAB_1, (Q4_DVOCAB_SIZE + 7) / 8, 7, adv1)) return 1;
        } else if (logits_mode == 2 && s->mtp_dvocab_ready == 1) {
            int64_t dv_blks = (int64_t)Q4_DVOCAB_SIZE * (n_embd / 32);
            if (q4_launch_proj_q8s(s, Q4_DVOCAB_SIZE, n_embd, 0,
                                   s->d_mtp_dvocab_qs, s->d_mtp_dvocab_ds, dv_blks,
                                   s->d_cur, 0, s->d_logits, lg_off, 1, 1.0f)) return 1;
        } else if (logits_mode == 2 && s->mtp_dvocab_ready == 3) {
            if (q4_launch_mm(s, &s->dvocab_head, s->d_cur, 0, s->d_logits, lg_off, 1, 1.0f, 0)) return 1;
        } else {
            if (q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, lg_off, 1, 1.0f, 0)) return 1;
        }
    } else if (s->pend_moe_comb.active) {
        if (q4_flush_pending_moe_combine(s)) return 1;
    }

    if (out_res_cur) *out_res_cur = res_cur;
    return 0;
}

static int q4_run_mtp_batch_ex(Qwen4Session *s, PcBuffer d_tok_embd_in,
                               PcBuffer d_h_in, uint64_t h_in_byte_off,
                               const Qwen4MropePos *mrope_pos, int mtp_pos0, int mtp_mr0, int n_tokens,
                               PcBuffer d_out_last_h, uint64_t out_h_byte_off,
                               int logits_mode, int logits_slot, int *out_next_mr) {
    if (!s->mtp_loaded || n_tokens <= 0) return 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t hc_dim = hp->hc_dim;

    s->cur_gate_ctrl = s->d_always_one;
    if (q4_ensure_host_batch_scr(s) != 0) return 1;
    int32_t *pos_host = s->h_batch_pos;
    memset(pos_host, 0, (size_t)(n_tokens * 3 + 4) * sizeof(int32_t));
    int next_mtp_mr = mtp_mr0 + n_tokens;
    if (mrope_pos) {
        int max_c = mtp_mr0;
        for (int i = 0; i < n_tokens; i++) {
            pos_host[i * 3 + 0] = mrope_pos[i].t;
            pos_host[i * 3 + 1] = mrope_pos[i].h;
            pos_host[i * 3 + 2] = mrope_pos[i].w;
            if (mrope_pos[i].t > max_c) max_c = mrope_pos[i].t;
            if (mrope_pos[i].h > max_c) max_c = mrope_pos[i].h;
            if (mrope_pos[i].w > max_c) max_c = mrope_pos[i].w;
        }
        next_mtp_mr = max_c + 1;
    } else {
        for (int i = 0; i < n_tokens; i++) {
            int32_t p = (int32_t)(mtp_mr0 + i);
            pos_host[i * 3 + 0] = p;
            pos_host[i * 3 + 1] = p;
            pos_host[i * 3 + 2] = p;
        }
    }
    if (pc_upload(s->d_pos3d, pos_host, (size_t)(n_tokens * 3 + 4) * sizeof(int32_t), s->stream) != PC_OK) return 1;

    PcBuffer res_cur = 0;
    if (q4_run_mtp_core(s, d_tok_embd_in, d_h_in, h_in_byte_off, mtp_pos0, n_tokens,
                        0, 0, logits_mode, logits_slot, &res_cur)) return 1;

    if (d_out_last_h) {
        PcArg acp[5] = {
            a_int(hc_dim), a_int((int64_t)(n_tokens - 1) * hc_dim), a_int(0),
            a_view(res_cur, 0, (int64_t)n_tokens * hc_dim),
            a_view(d_out_last_h, out_h_byte_off, hc_dim)
        };
        if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, acp)) return 1;
    }

    if (out_next_mr) *out_next_mr = next_mtp_mr;
    return 0;
}

static int q4_flush_mtp_pending(Qwen4Session *s) {
    if (!s || !s->mtp_loaded || s->mtp_pend_a <= 0) return 0;
    int pa = s->mtp_pend_a;
    s->mtp_pend_a = 0;
    if (q4_embed_only(s, s->mtp_pend_toks, pa) != 0) return 1;
    return q4_run_mtp_batch_ex(s, s->d_inp_embd, s->d_mtp_pend_h, 0,
                               NULL, s->mtp_pend_pos, s->mtp_pend_mrope, pa,
                               0, 0, 0, 0, NULL);
}

static int q4_append_mtp_pending_gpu(Qwen4Session *s, int pos0, int mr0,
                                     const int32_t *toks, PcBuffer d_h_src, int64_t src_elem_off, int count) {
    if (!s || !s->mtp_loaded || count <= 0) return 0;
    if (s->mtp_pend_a > 0 &&
        (s->mtp_pend_pos + s->mtp_pend_a != pos0 || s->mtp_pend_mrope + s->mtp_pend_a != mr0 ||
         s->mtp_pend_a + count > Q4_MTP_PEND_CAP - 2)) {
        if (q4_flush_mtp_pending(s) != 0) return 1;
    }
    int pa = s->mtp_pend_a;
    if (pa == 0) {
        s->mtp_pend_pos   = pos0;
        s->mtp_pend_mrope = mr0;
    }
    int64_t hc_dim  = s->gguf.hp.hc_dim;
    int64_t cp_cnt  = (int64_t)count * hc_dim;
    int64_t dst_off = (int64_t)pa * hc_dim;
    PcArg acp[5] = {
        a_int(cp_cnt), a_int(src_elem_off), a_int(dst_off),
        a_view(d_h_src, 0, src_elem_off + cp_cnt),
        a_view(s->d_mtp_pend_h, 0, (int64_t)Q4_MTP_PEND_CAP * hc_dim)
    };
    if (q4_call(s, Q4K_COPY_F32, cp_cnt, 5, acp)) return 1;
    for (int i = 0; i < count; i++) s->mtp_pend_toks[pa + i] = toks[i];
    s->mtp_pend_a = pa + count;
    return 0;
}

/* ---- Prefix Cache Save & Restore across ALL 5 Stateful Subsystems (Two-Tier G1 VRAM + G2 Pinned RAM) ---- */

static inline size_t q4_align256(size_t x) {
    return (x + 255ULL) & ~255ULL;
}

typedef struct {
    size_t off_gdn_state;    size_t sz_gdn_state;
    size_t off_gdn_conv;     size_t sz_gdn_conv;
    size_t off_ple_conv;     size_t sz_ple_conv;
    size_t off_mtp_h;        size_t sz_mtp_h;
    size_t off_pos3d;        size_t sz_pos3d;
    size_t off_kv_k[32];     size_t sz_kv_k[32];
    size_t off_kv_v[32];     size_t sz_kv_v[32];
    size_t off_idx_raw[32];  size_t sz_idx_raw[32];
    size_t off_idx_pool[32]; size_t sz_idx_pool[32];
    size_t off_df_k;         size_t sz_df_k;
    size_t off_df_v;         size_t sz_df_v;
    size_t total_bytes;
    int    n_attn_all;
    int    has_kv;
    int    has_dflash;
} Q4SnapLayout;

static void q4_compute_snap_layout(const Qwen4Session *s, int n_tokens, int mtp_pos,
                                   int with_kv, int with_dflash, Q4SnapLayout *lay) {
    memset(lay, 0, sizeof(*lay));
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    size_t off = 0;

    size_t gdn_elem_b   = s->gdn_use_bf16 ? sizeof(uint16_t) : sizeof(float);
    size_t gdn_st_elems = (size_t)s->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                          (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size;
    size_t gdn_ch_elems = (size_t)s->n_recr_trunk * 8192ULL * 3ULL;
    size_t ple_ch_elems = (size_t)hp->hc_dim * 9ULL;

    lay->sz_gdn_state = gdn_st_elems * gdn_elem_b;
    if (lay->sz_gdn_state) { lay->off_gdn_state = off; off = q4_align256(off + lay->sz_gdn_state); }

    lay->sz_gdn_conv = gdn_ch_elems * sizeof(float);
    if (lay->sz_gdn_conv) { lay->off_gdn_conv = off; off = q4_align256(off + lay->sz_gdn_conv); }

    lay->sz_ple_conv = (ple_ch_elems && s->d_ple_conv_hist) ? (ple_ch_elems * sizeof(float)) : 0;
    if (lay->sz_ple_conv) { lay->off_ple_conv = off; off = q4_align256(off + lay->sz_ple_conv); }

    lay->sz_mtp_h = (size_t)hp->hc_dim * sizeof(float);
    if (lay->sz_mtp_h) { lay->off_mtp_h = off; off = q4_align256(off + lay->sz_mtp_h); }

    lay->sz_pos3d = (size_t)n_tokens * 3ULL * sizeof(int32_t);
    if (lay->sz_pos3d) { lay->off_pos3d = off; off = q4_align256(off + lay->sz_pos3d); }

    lay->n_attn_all = s->n_attn_all < 32 ? s->n_attn_all : 32;
    lay->has_kv = with_kv ? 1 : 0;
    if (with_kv) {
        size_t kv_elem = (size_t)hp->n_head_kv * q4_kv_head_u16s(s->kv_mode, (int)hp->key_length);
        size_t idx_dim = (size_t)hp->indexer_key_length;
        for (int a = 0; a < lay->n_attn_all; a++) {
            int len_a = (a == s->n_attn_trunk) ? mtp_pos : n_tokens;
            if (len_a < 0) len_a = 0;
            size_t bk = (size_t)len_a * kv_elem * 2ULL;
            size_t br = (size_t)len_a * idx_dim * 2ULL;
            size_t bp = (size_t)(len_a / 4) * idx_dim * 2ULL;
            if (bk) {
                lay->off_kv_k[a] = off; lay->sz_kv_k[a] = bk; off = q4_align256(off + bk);
                lay->off_kv_v[a] = off; lay->sz_kv_v[a] = bk; off = q4_align256(off + bk);
            }
            if (br) {
                lay->off_idx_raw[a] = off; lay->sz_idx_raw[a] = br; off = q4_align256(off + br);
            }
            if (bp) {
                lay->off_idx_pool[a] = off; lay->sz_idx_pool[a] = bp; off = q4_align256(off + bp);
            }
        }
    }

    lay->has_dflash = with_dflash ? 1 : 0;
    if (with_dflash) {
        size_t rb = 5ULL * 2048ULL * 256ULL * sizeof(uint16_t);
        lay->off_df_k = off; lay->sz_df_k = rb; off = q4_align256(off + rb);
        lay->off_df_v = off; lay->sz_df_v = rb; off = q4_align256(off + rb);
    }
    lay->total_bytes = q4_align256(off ? off : 256ULL);
}

static PcStatus q4_snap_pack_d2d(const Qwen4Session *src, const Q4SnapLayout *lay, PcBuffer d_blob, PcStream st) {
    PcStatus rc = PC_OK;
    if (rc == PC_OK && lay->sz_gdn_state) rc = pc_copy_d2d(d_blob + lay->off_gdn_state, src->d_gdn_state, lay->sz_gdn_state, st);
    if (rc == PC_OK && lay->sz_gdn_conv)  rc = pc_copy_d2d(d_blob + lay->off_gdn_conv,  src->d_gdn_conv_hist, lay->sz_gdn_conv, st);
    if (rc == PC_OK && lay->sz_ple_conv)  rc = pc_copy_d2d(d_blob + lay->off_ple_conv,  src->d_ple_conv_hist, lay->sz_ple_conv, st);
    if (rc == PC_OK && lay->sz_mtp_h)     rc = pc_copy_d2d(d_blob + lay->off_mtp_h,     src->d_mtp_h_nextn, lay->sz_mtp_h, st);
    if (rc == PC_OK && lay->sz_pos3d)     rc = pc_copy_d2d(d_blob + lay->off_pos3d,     src->d_cell_pos3d, lay->sz_pos3d, st);
    if (lay->has_kv) {
        for (int a = 0; a < lay->n_attn_all && rc == PC_OK; a++) {
            if (lay->sz_kv_k[a])    rc = pc_copy_d2d(d_blob + lay->off_kv_k[a],    src->d_kv_k[a],       lay->sz_kv_k[a], st);
            if (rc == PC_OK && lay->sz_kv_v[a])    rc = pc_copy_d2d(d_blob + lay->off_kv_v[a],    src->d_kv_v[a],       lay->sz_kv_v[a], st);
            if (rc == PC_OK && lay->sz_idx_raw[a]) rc = pc_copy_d2d(d_blob + lay->off_idx_raw[a], src->d_idx_k_raw[a],  lay->sz_idx_raw[a], st);
            if (rc == PC_OK && lay->sz_idx_pool[a])rc = pc_copy_d2d(d_blob + lay->off_idx_pool[a],src->d_idx_k_pool[a], lay->sz_idx_pool[a], st);
        }
    }
    if (lay->has_dflash) {
        if (rc == PC_OK && lay->sz_df_k) rc = pc_copy_d2d(d_blob + lay->off_df_k, src->d_df_k_ring, lay->sz_df_k, st);
        if (rc == PC_OK && lay->sz_df_v) rc = pc_copy_d2d(d_blob + lay->off_df_v, src->d_df_v_ring, lay->sz_df_v, st);
    }
    return rc;
}

static PcStatus q4_snap_pack_d2h(const Qwen4Session *src, const Q4SnapLayout *lay, void *h_blob, PcStream st) {
    uint8_t *hb = (uint8_t *)h_blob;
    PcStatus rc = PC_OK;
    if (rc == PC_OK && lay->sz_gdn_state) rc = pc_download(hb + lay->off_gdn_state, src->d_gdn_state, lay->sz_gdn_state, st);
    if (rc == PC_OK && lay->sz_gdn_conv)  rc = pc_download(hb + lay->off_gdn_conv,  src->d_gdn_conv_hist, lay->sz_gdn_conv, st);
    if (rc == PC_OK && lay->sz_ple_conv)  rc = pc_download(hb + lay->off_ple_conv,  src->d_ple_conv_hist, lay->sz_ple_conv, st);
    if (rc == PC_OK && lay->sz_mtp_h)     rc = pc_download(hb + lay->off_mtp_h,     src->d_mtp_h_nextn, lay->sz_mtp_h, st);
    if (rc == PC_OK && lay->sz_pos3d)     rc = pc_download(hb + lay->off_pos3d,     src->d_cell_pos3d, lay->sz_pos3d, st);
    if (lay->has_kv) {
        for (int a = 0; a < lay->n_attn_all && rc == PC_OK; a++) {
            if (lay->sz_kv_k[a])    rc = pc_download(hb + lay->off_kv_k[a],    src->d_kv_k[a],       lay->sz_kv_k[a], st);
            if (rc == PC_OK && lay->sz_kv_v[a])    rc = pc_download(hb + lay->off_kv_v[a],    src->d_kv_v[a],       lay->sz_kv_v[a], st);
            if (rc == PC_OK && lay->sz_idx_raw[a]) rc = pc_download(hb + lay->off_idx_raw[a], src->d_idx_k_raw[a],  lay->sz_idx_raw[a], st);
            if (rc == PC_OK && lay->sz_idx_pool[a])rc = pc_download(hb + lay->off_idx_pool[a],src->d_idx_k_pool[a], lay->sz_idx_pool[a], st);
        }
    }
    if (lay->has_dflash) {
        if (rc == PC_OK && lay->sz_df_k) rc = pc_download(hb + lay->off_df_k, src->d_df_k_ring, lay->sz_df_k, st);
        if (rc == PC_OK && lay->sz_df_v) rc = pc_download(hb + lay->off_df_v, src->d_df_v_ring, lay->sz_df_v, st);
    }
    return rc;
}

static PcStatus q4_snap_unpack_d2d(Qwen4Session *dst, const Q4SnapLayout *lay, PcBuffer d_blob,
                                   int mtp_pos, int need_kv_upload, PcStream st) {
    PcStatus rc = PC_OK;
    if (rc == PC_OK && lay->sz_gdn_state) rc = pc_copy_d2d(dst->d_gdn_state,     d_blob + lay->off_gdn_state, lay->sz_gdn_state, st);
    if (rc == PC_OK && lay->sz_gdn_conv)  rc = pc_copy_d2d(dst->d_gdn_conv_hist, d_blob + lay->off_gdn_conv,  lay->sz_gdn_conv, st);
    if (rc == PC_OK && lay->sz_ple_conv)  rc = pc_copy_d2d(dst->d_ple_conv_hist, d_blob + lay->off_ple_conv,  lay->sz_ple_conv, st);
    if (rc == PC_OK && lay->sz_mtp_h)     rc = pc_copy_d2d(dst->d_mtp_h_nextn,   d_blob + lay->off_mtp_h,     lay->sz_mtp_h, st);
    if (rc == PC_OK && lay->sz_pos3d)     rc = pc_copy_d2d(dst->d_cell_pos3d,    d_blob + lay->off_pos3d,     lay->sz_pos3d, st);
    if (rc == PC_OK && dst->mtp_loaded && mtp_pos > 0 && lay->sz_pos3d) {
        size_t mb = (size_t)mtp_pos * 3ULL * sizeof(int32_t);
        if (mb <= lay->sz_pos3d) rc = pc_copy_d2d(dst->d_mtp_cell_pos3d, d_blob + lay->off_pos3d, mb, st);
    }
    if (rc == PC_OK && need_kv_upload && lay->has_kv) {
        for (int a = 0; a < lay->n_attn_all && rc == PC_OK; a++) {
            if (lay->sz_kv_k[a])    rc = pc_copy_d2d(dst->d_kv_k[a],       d_blob + lay->off_kv_k[a],    lay->sz_kv_k[a], st);
            if (rc == PC_OK && lay->sz_kv_v[a])    rc = pc_copy_d2d(dst->d_kv_v[a],       d_blob + lay->off_kv_v[a],    lay->sz_kv_v[a], st);
            if (rc == PC_OK && lay->sz_idx_raw[a]) rc = pc_copy_d2d(dst->d_idx_k_raw[a],  d_blob + lay->off_idx_raw[a], lay->sz_idx_raw[a], st);
            if (rc == PC_OK && lay->sz_idx_pool[a])rc = pc_copy_d2d(dst->d_idx_k_pool[a], d_blob + lay->off_idx_pool[a],lay->sz_idx_pool[a], st);
        }
    }
    if (rc == PC_OK && dst->dflash_ready && lay->has_dflash) {
        if (lay->sz_df_k) rc = pc_copy_d2d(dst->d_df_k_ring, d_blob + lay->off_df_k, lay->sz_df_k, st);
        if (rc == PC_OK && lay->sz_df_v) rc = pc_copy_d2d(dst->d_df_v_ring, d_blob + lay->off_df_v, lay->sz_df_v, st);
    }
    return rc;
}

static PcStatus q4_snap_unpack_h2d(Qwen4Session *dst, const Q4SnapLayout *lay, const void *h_blob,
                                   int mtp_pos, int need_kv_upload, PcStream st) {
    const uint8_t *hb = (const uint8_t *)h_blob;
    PcStatus rc = PC_OK;
    if (rc == PC_OK && lay->sz_gdn_state) rc = pc_upload(dst->d_gdn_state,     hb + lay->off_gdn_state, lay->sz_gdn_state, st);
    if (rc == PC_OK && lay->sz_gdn_conv)  rc = pc_upload(dst->d_gdn_conv_hist, hb + lay->off_gdn_conv,  lay->sz_gdn_conv, st);
    if (rc == PC_OK && lay->sz_ple_conv)  rc = pc_upload(dst->d_ple_conv_hist, hb + lay->off_ple_conv,  lay->sz_ple_conv, st);
    if (rc == PC_OK && lay->sz_mtp_h)     rc = pc_upload(dst->d_mtp_h_nextn,   hb + lay->off_mtp_h,     lay->sz_mtp_h, st);
    if (rc == PC_OK && lay->sz_pos3d)     rc = pc_upload(dst->d_cell_pos3d,    hb + lay->off_pos3d,     lay->sz_pos3d, st);
    if (rc == PC_OK && dst->mtp_loaded && mtp_pos > 0 && lay->sz_pos3d) {
        size_t mb = (size_t)mtp_pos * 3ULL * sizeof(int32_t);
        if (mb <= lay->sz_pos3d) rc = pc_upload(dst->d_mtp_cell_pos3d, hb + lay->off_pos3d, mb, st);
    }
    if (rc == PC_OK && need_kv_upload && lay->has_kv) {
        for (int a = 0; a < lay->n_attn_all && rc == PC_OK; a++) {
            if (lay->sz_kv_k[a])    rc = pc_upload(dst->d_kv_k[a],       hb + lay->off_kv_k[a],    lay->sz_kv_k[a], st);
            if (rc == PC_OK && lay->sz_kv_v[a])    rc = pc_upload(dst->d_kv_v[a],       hb + lay->off_kv_v[a],    lay->sz_kv_v[a], st);
            if (rc == PC_OK && lay->sz_idx_raw[a]) rc = pc_upload(dst->d_idx_k_raw[a],  hb + lay->off_idx_raw[a], lay->sz_idx_raw[a], st);
            if (rc == PC_OK && lay->sz_idx_pool[a])rc = pc_upload(dst->d_idx_k_pool[a], hb + lay->off_idx_pool[a],lay->sz_idx_pool[a], st);
        }
    }
    if (rc == PC_OK && dst->dflash_ready && lay->has_dflash) {
        if (lay->sz_df_k) rc = pc_upload(dst->d_df_k_ring, hb + lay->off_df_k, lay->sz_df_k, st);
        if (rc == PC_OK && lay->sz_df_v) rc = pc_upload(dst->d_df_v_ring, hb + lay->off_df_v, lay->sz_df_v, st);
    }
    return rc;
}

static void *q4_alloc_g2_blob(size_t bytes, int *out_tier) {
    void *p = NULL;
    if (pc_host_alloc(bytes, &p) == PC_OK && p) {
        *out_tier = Q4_SNAP_TIER_G2_PINNED;
        return p;
    }
    p = malloc(bytes);
    if (p) {
        *out_tier = Q4_SNAP_TIER_G2_HEAP;
        return p;
    }
    *out_tier = Q4_SNAP_TIER_NONE;
    return NULL;
}

static int q4_pick_tier_victim(const Qwen4Session *s, int target_tier, int protect_slot) {
    const int n_slots = qwen4_prefix_slot_count(s);
    int victim = -1;
    uint64_t best_score = UINT64_MAX;
    int best_tier = 99;
    int best_expired = 0;
    for (int i = 0; i < n_slots; i++) {
        if (i == protect_slot) continue;
        const Q4PrefixSnap *sn = &s->snaps[i];
        if (!sn->valid) continue;
        int match = (target_tier == Q4_SNAP_TIER_G1)
                  ? (sn->tier == Q4_SNAP_TIER_G1)
                  : (sn->tier == Q4_SNAP_TIER_G2_PINNED || sn->tier == Q4_SNAP_TIER_G2_HEAP);
        if (!match) continue;
        int exp = (sn->expires_at_ms > 0 && s->cur_now_ms >= sn->expires_at_ms) ? 1 : 0;
        /* Weighted LRU: favor retaining high-hit-count & longer prefixes */
        uint64_t score = sn->last_used + sn->hit_count * 4ULL + (uint64_t)(sn->pos / 16384);
        if (victim == -1 ||
            (exp > best_expired) ||
            (exp == best_expired && sn->request_tier < best_tier) ||
            (exp == best_expired && sn->request_tier == best_tier && score < best_score)) {
            victim = i;
            best_expired = exp;
            best_tier = sn->request_tier;
            best_score = score;
        }
    }
    return victim;
}

static void q4_prefix_make_g2_room(Qwen4Session *s, size_t need_bytes, int protect_slot) {
    while (s->prefix_g2_budget_bytes > 0 && s->prefix_g2_used_bytes + need_bytes > s->prefix_g2_budget_bytes) {
        int v = q4_pick_tier_victim(s, Q4_SNAP_TIER_G2_PINNED, protect_slot);
        if (v < 0) break;
        q4_free_snap_s(s, &s->snaps[v], 1);
        s->prefix_evictions++;
    }
}

static int q4_prefix_demote_g1_slot(Qwen4Session *s, int idx) {
    if (!s || idx < 0 || idx >= Q4_MAX_SNAPS) return 0;
    Q4PrefixSnap *sn = &s->snaps[idx];
    if (!sn->valid || sn->tier != Q4_SNAP_TIER_G1 || !sn->d_blob) return 0;
    size_t nb = sn->blob_bytes;
    int exp = (sn->expires_at_ms > 0 && s->cur_now_ms >= sn->expires_at_ms) ? 1 : 0;
    if (exp || s->prefix_g2_budget_bytes == 0 || nb > s->prefix_g2_budget_bytes) {
        q4_free_snap_s(s, sn, 1);
        if (exp) s->prefix_ttl_sweeps++;
        else s->prefix_evictions++;
        return 1;
    }
    q4_prefix_make_g2_room(s, nb, idx);
    int g2_tier = Q4_SNAP_TIER_NONE;
    void *h_new = q4_alloc_g2_blob(nb, &g2_tier);
    if (!h_new) {
        q4_free_snap_s(s, sn, 1);
        s->prefix_evictions++;
        return 1;
    }
    PcStream cst = s->prefix_copy_stream ? s->prefix_copy_stream : s->stream;
    PcStatus rc = pc_download(h_new, sn->d_blob, nb, cst);
    if (rc == PC_OK) rc = pc_sync_stream(cst);
    if (rc != PC_OK) {
        psionic_secure_zero(h_new, nb);
        if (g2_tier == Q4_SNAP_TIER_G2_PINNED) (void)pc_host_free(h_new);
        else free(h_new);
        q4_free_snap_s(s, sn, 1);
        s->prefix_evictions++;
        return 1;
    }
    if (s->prefix_g1_used_bytes >= nb) s->prefix_g1_used_bytes -= nb;
    if (s->zdr_mode && nb >= 4ULL) {
        (void)pc_fill(sn->d_blob, 0, nb / 4ULL, cst);
        (void)pc_sync_stream(cst);
        s->prefix_zdr_zeroings++;
    }
    (void)pc_free(sn->d_blob);
    sn->d_blob = 0;
    sn->h_blob = h_new;
    sn->tier   = g2_tier;
    s->prefix_g2_used_bytes += nb;
    s->prefix_g1_demotions++;
    return 1;
}

static void q4_prefix_make_g1_room(Qwen4Session *s, size_t need_bytes, int protect_slot) {
    while (s->prefix_g1_budget_bytes > 0 && s->prefix_g1_used_bytes + need_bytes > s->prefix_g1_budget_bytes) {
        int v = q4_pick_tier_victim(s, Q4_SNAP_TIER_G1, protect_slot);
        if (v < 0) break;
        if (!q4_prefix_demote_g1_slot(s, v)) break;
    }
}

int qwen4_prefix_slot_count(const Qwen4Session *s) {
    if (!s) return 0;
    return (s->active_snaps > 0 && s->active_snaps <= Q4_MAX_SNAPS) ? s->active_snaps : 4;
}

void qwen4_prefix_pool_stats(const Qwen4Session *s, Qwen4PrefixPoolStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!s) return;
    const int n_slots = qwen4_prefix_slot_count(s);
    int g1_n = 0, g2_n = 0;
    for (int i = 0; i < n_slots; i++) {
        if (!s->snaps[i].valid) continue;
        if (s->snaps[i].tier == Q4_SNAP_TIER_G1) g1_n++;
        else if (s->snaps[i].tier == Q4_SNAP_TIER_G2_PINNED || s->snaps[i].tier == Q4_SNAP_TIER_G2_HEAP) g2_n++;
    }
    out->max_tokens         = s->prefix_max_tokens > 0 ? s->prefix_max_tokens : Q4_SNAP_KV_MAX_TOK;
    out->active_slots       = n_slots;
    out->g1_slots           = g1_n;
    out->g2_slots           = g2_n;
    out->g1_budget_mb       = (int64_t)(s->prefix_g1_budget_bytes >> 20);
    out->g2_budget_mb       = (int64_t)(s->prefix_g2_budget_bytes >> 20);
    out->g1_used_mb         = (int64_t)(s->prefix_g1_used_bytes >> 20);
    out->g2_used_mb         = (int64_t)(s->prefix_g2_used_bytes >> 20);
    out->g1_hits            = s->prefix_g1_hits;
    out->g2_hits            = s->prefix_g2_hits;
    out->g1_demotions       = s->prefix_g1_demotions;
    out->g2_promotions      = s->prefix_g2_promotions;
    out->evictions          = s->prefix_evictions;
    out->ttl_sweeps         = s->prefix_ttl_sweeps;
    out->zdr_zeroings       = s->prefix_zdr_zeroings;
    out->last_g1_restore_ms = s->prefix_last_g1_ms;
    out->last_g2_restore_ms = s->prefix_last_g2_ms;
}

void qwen4_session_set_cache_policy(Qwen4Session *s, uint64_t req_salt_id, int64_t now_ms, int64_t ttl_ms, int zdr_mode) {
    if (!s) return;
    s->cur_salt_id  = req_salt_id;
    s->cur_now_ms   = now_ms;
    s->cache_ttl_ms = (ttl_ms > 0) ? ttl_ms : 0;
    s->zdr_mode     = zdr_mode ? 1 : 0;
    if (s->pos == 0) s->live_salt_id = req_salt_id;
}

void qwen4_session_set_request_tier(Qwen4Session *s, int request_tier, int local_kv_reserve_percent) {
    if (!s) return;
    if (request_tier < 0) request_tier = 0;
    if (request_tier > 2) request_tier = 2;
    if (local_kv_reserve_percent < 0) local_kv_reserve_percent = 0;
    if (local_kv_reserve_percent > 90) local_kv_reserve_percent = 90;
    s->cur_request_tier = request_tier;
    s->local_kv_reserve_percent = local_kv_reserve_percent;
}

int qwen4_prefix_sweep_expired(Qwen4Session *s, int64_t now_ms) {
    if (!s) return 0;
    int64_t eff_now = (now_ms > 0) ? now_ms : s->cur_now_ms;
    if (eff_now <= 0) return 0;
    const int n_slots = qwen4_prefix_slot_count(s);
    int swept = 0;
    for (int i = 0; i < n_slots; i++) {
        Q4PrefixSnap *sn = &s->snaps[i];
        if (!sn->valid) continue;
        coax_t_Q4PrefixSlot m;
        memset(&m, 0, sizeof(m));
        m.valid = 1;
        m.pos = (int64_t)sn->pos;
        m.salt_id = sn->salt_id;
        m.expires_at_ms = sn->expires_at_ms;
        if (q4_slot_expired(m, eff_now)) {
            q4_free_snap_s(s, sn, 1);
            s->prefix_ttl_sweeps++;
            swept++;
        }
    }
    return swept;
}

static void q4_build_prefix_slot_views_ex(const Qwen4Session *cache_owner,
                                          const Qwen4Session *live_sess,
                                          const int32_t *req_tokens, int req_len,
                                          coax_t_Q4PrefixSlot out_slots[Q4_MAX_SNAPS]) {
    const int n_slots = qwen4_prefix_slot_count(cache_owner);
    const coax_rv_s32 req_rv = { req_tokens, (req_tokens && req_len > 0) ? (int64_t)req_len : 0 };
    const coax_rv_s32 live_rv = (live_sess && live_sess->live_tokens && live_sess->live_len > 0)
        ? (coax_rv_s32){ live_sess->live_tokens, (int64_t)live_sess->live_len }
        : (coax_rv_s32){ NULL, 0 };
    for (int i = 0; i < n_slots; i++) {
        const Q4PrefixSnap *sn = &cache_owner->snaps[i];
        coax_t_Q4PrefixSlot m;
        memset(&m, 0, sizeof(m));
        if (sn->valid && sn->pos > 0 && sn->tokens) {
            const coax_rv_s32 sn_rv = { sn->tokens, (int64_t)sn->pos };
            m.valid = 1;
            m.pos = (int64_t)sn->pos;
            m.last_used = (int64_t)sn->last_used;
            m.has_logits = sn->has_logits ? 1 : 0;
            m.has_kv_backup = sn->has_kv_backup ? 1 : 0;
            m.kv_live = (live_sess && live_sess->live_tokens && live_sess->live_len >= sn->pos &&
                         live_sess->live_salt_id == sn->salt_id &&
                         q4_common_prefix_len(live_rv, sn_rv) == (int64_t)sn->pos) ? 1 : 0;
            m.common_prefix = req_tokens ? q4_common_prefix_len(sn_rv, req_rv) : 0;
            m.salt_id = sn->salt_id;
            m.expires_at_ms = sn->expires_at_ms;
            m.request_tier = (int64_t)sn->request_tier;
        }
        out_slots[i] = m;
    }
}

void qwen4_prefix_preserve_resident(Qwen4Session *s) {
    int max_tok = (s && s->prefix_max_tokens > 0) ? s->prefix_max_tokens : Q4_SNAP_KV_MAX_TOK;
    if (!s || s->pos <= 0 || !s->live_tokens || s->live_len < s->pos || s->pos > max_tok) return;
    (void)qwen4_prefix_sweep_expired(s, s->cur_now_ms);
    const int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[Q4_MAX_SNAPS];
    _Bool live_matches[Q4_MAX_SNAPS];
    q4_build_prefix_slot_views_ex(s, s, s->live_tokens, s->pos, slots);
    for (int i = 0; i < n_slots; i++) {
        live_matches[i] = (slots[i].valid && slots[i].common_prefix == slots[i].pos) ? 1 : 0;
    }
    const coax_rv_t_Q4PrefixSlot slots_rv = { slots, (int64_t)n_slots };
    const coax_rv_bool matches_rv = { live_matches, (int64_t)n_slots };
    if (q4_resident_needs_backup_salted(slots_rv, (int64_t)n_slots, (int64_t)s->pos,
                                        s->live_salt_id, s->cur_now_ms, matches_rv)) {
        uint64_t saved_req_salt = s->cur_salt_id;
        s->cur_salt_id = s->live_salt_id;
        qwen4_prefix_save_from(s, s, s->live_tokens, s->pos);
        s->cur_salt_id = saved_req_salt;
    }
}

void qwen4_prefix_save_from(Qwen4Session *cache_owner, Qwen4Session *src, const int32_t *tokens, int n_tokens) {
    if (!cache_owner || !src || !tokens || n_tokens <= 0 || n_tokens != src->pos || n_tokens > src->max_ctx) return;
    if (src->gdn_rank1_pending_a > 0 && q4_flush_gdn_rank1(src) != 0) return;
    if (q4_flush_mtp_pending(src) != 0) return;
    (void)qwen4_prefix_sweep_expired(cache_owner, cache_owner->cur_now_ms);
    const Qwen4GGUFHParams *hp = &src->gguf.hp;

    const int n_slots = qwen4_prefix_slot_count(cache_owner);
    coax_t_Q4PrefixSlot slots[Q4_MAX_SNAPS];
    q4_build_prefix_slot_views_ex(cache_owner, (cache_owner == src) ? src : NULL, tokens, n_tokens, slots);
    const coax_rv_t_Q4PrefixSlot slots_rv = { slots, (int64_t)n_slots };
    int64_t reserve_slots = ((int64_t)n_slots * (int64_t)cache_owner->local_kv_reserve_percent) / 100;
    coax_t_Q4PrefixSavePlan plan = q4_prefix_plan_save_tiered(
        slots_rv, (int64_t)n_slots, (int64_t)n_tokens, (int64_t)src->max_ctx,
        cache_owner->cur_salt_id, cache_owner->cur_now_ms, (int64_t)cache_owner->cur_request_tier, reserve_slots);
    if (plan.action == 0 || plan.slot < 0 || plan.slot >= n_slots) return;
    int slot = (int)plan.slot;

    int max_tok = (cache_owner->prefix_max_tokens > 0) ? cache_owner->prefix_max_tokens : Q4_SNAP_KV_MAX_TOK;
    int want_kv = (plan.save_kv_backup && n_tokens <= max_tok) ? 1 : 0;
    int want_df = src->dflash_ready ? 1 : 0;

    Q4SnapLayout lay;
    q4_compute_snap_layout(src, n_tokens, src->mtp_pos, want_kv, want_df, &lay);
    size_t blob_b = lay.total_bytes;

    /* Free replaced slot first so its G1/G2 bytes are reclaimed before budget checks */
    if (cache_owner->snaps[slot].valid) {
        if (plan.action == 4) cache_owner->prefix_evictions++;
        q4_free_snap_s(cache_owner, &cache_owner->snaps[slot], cache_owner->zdr_mode ? 1 : 0);
    }

    Q4PrefixSnap next_sn;
    memset(&next_sn, 0, sizeof(next_sn));
    next_sn.gdn_is_bf16 = src->gdn_use_bf16;
    next_sn.kv_mode     = src->kv_mode;
    next_sn.tokens      = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    if (!next_sn.tokens) return;
    memcpy(next_sn.tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    memcpy(next_sn.ple_prev, src->ple_prev, sizeof next_sn.ple_prev);

    if (src->logits_valid) {
        next_sn.logits = (float *)malloc((size_t)hp->n_vocab * sizeof(float));
        if (next_sn.logits) {
            next_sn.logits_bytes_alloc = (size_t)hp->n_vocab * sizeof(float);
            const float *lg = qwen4_logits(src);
            if (lg) {
                memcpy(next_sn.logits, lg, next_sn.logits_bytes_alloc);
                next_sn.has_logits = 1;
            }
        }
    }

    PcStream st = src->stream;
    PcStatus rc = PC_MEMORY;

    /* Tier 1 (G1 VRAM): fastest path (~2,977 GB/s D2D) */
    if (cache_owner->prefix_g1_budget_bytes > 0 && blob_b <= cache_owner->prefix_g1_budget_bytes) {
        q4_prefix_make_g1_room(cache_owner, blob_b, slot);
        PcBuffer d_new = 0;
        if (pc_alloc(blob_b, &d_new) == PC_OK && d_new) {
            rc = q4_snap_pack_d2d(src, &lay, d_new, st);
            if (rc == PC_OK) rc = pc_sync_stream(st);
            if (rc == PC_OK) {
                next_sn.tier       = Q4_SNAP_TIER_G1;
                next_sn.d_blob     = d_new;
                next_sn.blob_bytes = blob_b;
                cache_owner->prefix_g1_used_bytes += blob_b;
            } else {
                if (cache_owner->zdr_mode && blob_b >= 4ULL) {
                    (void)pc_fill(d_new, 0, blob_b / 4ULL, st);
                    (void)pc_sync_stream(st);
                }
                (void)pc_free(d_new);
            }
        }
    }

    /* Tier 2 (G2 Pinned Host RAM): fallback when G1 disabled, oversized, or VRAM pressured */
    if (rc != PC_OK && cache_owner->prefix_g2_budget_bytes > 0 && blob_b <= cache_owner->prefix_g2_budget_bytes) {
        q4_prefix_make_g2_room(cache_owner, blob_b, slot);
        int g2_tier = Q4_SNAP_TIER_NONE;
        void *h_new = q4_alloc_g2_blob(blob_b, &g2_tier);
        if (h_new) {
            rc = q4_snap_pack_d2h(src, &lay, h_new, st);
            if (rc == PC_OK) rc = pc_sync_stream(st);
            if (rc == PC_OK) {
                next_sn.tier       = g2_tier;
                next_sn.h_blob     = h_new;
                next_sn.blob_bytes = blob_b;
                cache_owner->prefix_g2_used_bytes += blob_b;
            } else {
                psionic_secure_zero(h_new, blob_b);
                if (g2_tier == Q4_SNAP_TIER_G2_PINNED) (void)pc_host_free(h_new);
                else free(h_new);
            }
        }
    }

    if (rc != PC_OK) {
        q4_free_snap_s(cache_owner, &next_sn, cache_owner->zdr_mode ? 1 : 0);
        return;
    }

    next_sn.has_kv_backup   = want_kv;
    next_sn.has_dflash_ring = want_df;
    if (want_df) {
        next_sn.dflash_pos     = src->dflash_pos;
        next_sn.dflash_min_pos = src->dflash_min_pos;
    }
    next_sn.pos           = n_tokens;
    next_sn.mrope_pos     = src->mrope_pos;
    next_sn.mtp_pos       = src->mtp_pos;
    next_sn.mtp_mrope_pos = src->mtp_mrope_pos;
    next_sn.last_used     = ++cache_owner->snap_clock;
    next_sn.hit_count     = 0;
    next_sn.salt_id       = cache_owner->cur_salt_id;
    next_sn.expires_at_ms = (cache_owner->cache_ttl_ms > 0 && cache_owner->cur_now_ms > 0)
                          ? (cache_owner->cur_now_ms + cache_owner->cache_ttl_ms) : 0;
    next_sn.request_tier  = cache_owner->cur_request_tier;
    next_sn.valid         = 1;
    if (cache_owner == src) cache_owner->live_salt_id = cache_owner->cur_salt_id;

    cache_owner->snaps[slot] = next_sn;
}

void qwen4_prefix_save(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    qwen4_prefix_save_from(s, s, tokens, n_tokens);
}

int qwen4_prefix_query_match(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    if (!s || !tokens || n_tokens <= 0) return 0;
    (void)qwen4_prefix_sweep_expired(s, s->cur_now_ms);
    const int n_slots = qwen4_prefix_slot_count(s);
    coax_t_Q4PrefixSlot slots[Q4_MAX_SNAPS];
    q4_build_prefix_slot_views_ex(s, NULL, tokens, n_tokens, slots);
    const coax_rv_t_Q4PrefixSlot slots_rv = { slots, (int64_t)n_slots };
    coax_t_Q4PrefixRestorePlan plan = q4_prefix_plan_restore_salted(
        slots_rv, (int64_t)n_slots, (int64_t)n_tokens, 64,
        s->cur_salt_id, s->cur_now_ms);
    if (!plan.hit || plan.slot < 0 || plan.slot >= n_slots) return 0;
    return (int)plan.cached_tokens;
}

int qwen4_prefix_restore_into(Qwen4Session *cache_owner, Qwen4Session *dst, const int32_t *tokens, int n_tokens) {
    if (!cache_owner || !dst) return 0;
    (void)qwen4_prefix_sweep_expired(cache_owner, cache_owner->cur_now_ms);
    if (!tokens || n_tokens <= 0) {
        if (cache_owner == dst) qwen4_prefix_preserve_resident(cache_owner);
        qwen4_session_reset(dst);
        return 0;
    }
    const Qwen4GGUFHParams *hp = &dst->gguf.hp;

    const int n_slots = qwen4_prefix_slot_count(cache_owner);
    coax_t_Q4PrefixSlot slots[Q4_MAX_SNAPS];
    q4_build_prefix_slot_views_ex(cache_owner, (cache_owner == dst) ? dst : NULL, tokens, n_tokens, slots);
    const coax_rv_t_Q4PrefixSlot slots_rv = { slots, (int64_t)n_slots };
    coax_t_Q4PrefixRestorePlan plan = q4_prefix_plan_restore_salted(
        slots_rv, (int64_t)n_slots, (int64_t)n_tokens, 1,
        cache_owner->cur_salt_id, cache_owner->cur_now_ms);

    if (!plan.hit || plan.slot < 0 || plan.slot >= n_slots) {
        if (cache_owner == dst && plan.preserve_resident) qwen4_prefix_preserve_resident(cache_owner);
        qwen4_session_reset(dst);
        return 0;
    }

    int best = (int)plan.slot;
    int need_kv_upload = (cache_owner != dst || plan.need_kv_upload) ? 1 : 0;
    cache_owner->snaps[best].last_used = ++cache_owner->snap_clock;
    if (cache_owner == dst && plan.preserve_resident && n_slots > 1) {
        qwen4_prefix_preserve_resident(cache_owner);
    }

    Q4PrefixSnap *sn = &cache_owner->snaps[best];
    int sp = sn->pos;
    if (need_kv_upload && (!sn->has_kv_backup || sn->kv_mode != dst->kv_mode)) {
        qwen4_session_reset(dst);
        return 0;
    }
    if (q4_ensure_kv_capacity(dst, sp) != 0) {
        qwen4_session_reset(dst);
        return 0;
    }

    Q4SnapLayout lay;
    q4_compute_snap_layout(dst, sp, sn->mtp_pos, sn->has_kv_backup, sn->has_dflash_ring, &lay);
    if (lay.total_bytes != sn->blob_bytes) {
        qwen4_session_reset(dst);
        return 0;
    }

    PcStatus rc = PC_OK;
    if (sn->tier == Q4_SNAP_TIER_G1 && sn->d_blob) {
        double t0 = pc_seconds();
        rc = q4_snap_unpack_d2d(dst, &lay, sn->d_blob, sn->mtp_pos, need_kv_upload, dst->stream);
        if (rc == PC_OK) rc = pc_sync_stream(dst->stream);
        if (rc == PC_OK) {
            cache_owner->prefix_last_g1_ms = (pc_seconds() - t0) * 1000.0;
            cache_owner->prefix_g1_hits++;
            sn->hit_count++;
        }
    } else if ((sn->tier == Q4_SNAP_TIER_G2_PINNED || sn->tier == Q4_SNAP_TIER_G2_HEAP) && sn->h_blob) {
        PcStream cst = cache_owner->prefix_copy_stream ? cache_owner->prefix_copy_stream : dst->stream;
        double t0 = pc_seconds();
        int promoted_fast = 0;

        /* Fast path: when G1 already has room, 1 contiguous H2D DMA promotes G2 -> G1 and D2D scatters to dst! */
        if (cache_owner->prefix_g1_budget_bytes > 0 &&
            cache_owner->prefix_g1_used_bytes + sn->blob_bytes <= cache_owner->prefix_g1_budget_bytes) {
            PcBuffer d_new = 0;
            if (pc_alloc(sn->blob_bytes, &d_new) == PC_OK && d_new) {
                rc = pc_upload(d_new, sn->h_blob, sn->blob_bytes, cst);
                if (rc == PC_OK && cst != dst->stream && cache_owner->prefix_copy_ev) {
                    rc = pc_record(cache_owner->prefix_copy_ev, cst);
                    if (rc == PC_OK) rc = pc_wait(dst->stream, cache_owner->prefix_copy_ev);
                }
                if (rc == PC_OK) rc = q4_snap_unpack_d2d(dst, &lay, d_new, sn->mtp_pos, need_kv_upload, dst->stream);
                if (rc == PC_OK) rc = pc_sync_stream(dst->stream);
                if (rc == PC_OK) {
                    cache_owner->prefix_last_g2_ms = (pc_seconds() - t0) * 1000.0;
                    if (cache_owner->prefix_g2_used_bytes >= sn->blob_bytes) cache_owner->prefix_g2_used_bytes -= sn->blob_bytes;
                    if (cache_owner->zdr_mode) {
                        psionic_secure_zero(sn->h_blob, sn->blob_bytes);
                        cache_owner->prefix_zdr_zeroings++;
                    }
                    if (sn->tier == Q4_SNAP_TIER_G2_PINNED) (void)pc_host_free(sn->h_blob);
                    else free(sn->h_blob);
                    sn->h_blob = NULL;
                    sn->d_blob = d_new;
                    sn->tier   = Q4_SNAP_TIER_G1;
                    cache_owner->prefix_g1_used_bytes += sn->blob_bytes;
                    cache_owner->prefix_g2_promotions++;
                    promoted_fast = 1;
                } else {
                    (void)pc_free(d_new);
                }
            }
        }

        if (!promoted_fast) {
            rc = q4_snap_unpack_h2d(dst, &lay, sn->h_blob, sn->mtp_pos, need_kv_upload, cst);
            if (rc == PC_OK && cst != dst->stream && cache_owner->prefix_copy_ev) {
                rc = pc_record(cache_owner->prefix_copy_ev, cst);
                if (rc == PC_OK) rc = pc_wait(dst->stream, cache_owner->prefix_copy_ev);
            }
            if (rc == PC_OK) rc = pc_sync_stream(dst->stream);
            if (rc == PC_OK) {
                cache_owner->prefix_last_g2_ms = (pc_seconds() - t0) * 1000.0;
                /* Promote G2 -> G1 via fast D2D from dst after demoting cold G1 victim */
                if (cache_owner->prefix_g1_budget_bytes > 0 && sn->blob_bytes <= cache_owner->prefix_g1_budget_bytes) {
                    q4_prefix_make_g1_room(cache_owner, sn->blob_bytes, best);
                    PcBuffer d_new = 0;
                    if (pc_alloc(sn->blob_bytes, &d_new) == PC_OK && d_new) {
                        if (q4_snap_pack_d2d(dst, &lay, d_new, dst->stream) == PC_OK &&
                            pc_sync_stream(dst->stream) == PC_OK) {
                            if (cache_owner->prefix_g2_used_bytes >= sn->blob_bytes) cache_owner->prefix_g2_used_bytes -= sn->blob_bytes;
                            if (cache_owner->zdr_mode) {
                                psionic_secure_zero(sn->h_blob, sn->blob_bytes);
                                cache_owner->prefix_zdr_zeroings++;
                            }
                            if (sn->tier == Q4_SNAP_TIER_G2_PINNED) (void)pc_host_free(sn->h_blob);
                            else free(sn->h_blob);
                            sn->h_blob = NULL;
                            sn->d_blob = d_new;
                            sn->tier   = Q4_SNAP_TIER_G1;
                            cache_owner->prefix_g1_used_bytes += sn->blob_bytes;
                            cache_owner->prefix_g2_promotions++;
                        } else {
                            (void)pc_free(d_new);
                        }
                    }
                }
            }
        }
        if (rc == PC_OK) {
            cache_owner->prefix_g2_hits++;
            sn->hit_count++;
        }
    } else {
        rc = PC_ARGUMENT;
    }

    if (rc != PC_OK) {
        qwen4_session_reset(dst);
        return 0;
    }

    memcpy(dst->ple_prev, sn->ple_prev, sizeof dst->ple_prev);
    if (dst->live_tokens) {
        memcpy(dst->live_tokens, sn->tokens, (size_t)sp * sizeof(int32_t));
        dst->live_len = sp;
    }
    if (dst->dflash_ready) {
        q4_df_reset_supplement(dst);
        if (sn->tokens) q4_df_note_tokens(dst, sn->tokens, sp);
        if (sn->has_dflash_ring) {
            dst->dflash_pos     = sn->dflash_pos;
            dst->dflash_min_pos = sn->dflash_min_pos;
        } else {
            dst->dflash_pos     = sp;
            dst->dflash_min_pos = sp;
        }
    }
    dst->pos                 = sp;
    dst->mrope_pos           = sn->mrope_pos;
    dst->mtp_pos             = sn->mtp_pos;
    dst->mtp_mrope_pos       = sn->mtp_mrope_pos;
    dst->mtp_pend_a          = 0;
    dst->gdn_rank1_pending_a = 0;
    dst->pend_moe_comb.active = 0;
    dst->x_q8_ready_buf      = 0;
    dst->suffix_cooldown     = 0;
    dst->live_salt_id        = sn->salt_id;
    sn->last_used            = ++cache_owner->snap_clock;

    if (sp == n_tokens && sn->has_logits && sn->logits) {
        memcpy(dst->h_logits, sn->logits, (size_t)hp->n_vocab * sizeof(float));
        pc_upload(dst->d_logits, sn->logits, (size_t)hp->n_vocab * sizeof(float), dst->stream);
        pc_sync_stream(dst->stream);
        dst->logits_valid  = 1;
        dst->logits_synced = 1;
        dst->logits_slot   = 0;
    } else {
        dst->logits_valid  = 0;
        dst->logits_synced = 0;
        dst->logits_slot   = 0;
    }
    return sp;
}

int qwen4_prefix_restore(Qwen4Session *s, const int32_t *tokens, int n_tokens) {
    return qwen4_prefix_restore_into(s, s, tokens, n_tokens);
}

/* ---- Disk-Backed Prefix Snapshot Serialization & Workspace Drafter Override ---- */

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t gdn_is_bf16;
    int32_t  n_tokens;
    int32_t  mrope_pos;
    int32_t  mtp_pos;
    int32_t  mtp_mrope_pos;
    int32_t  n_recr;
    int32_t  n_attn_all;
    int32_t  has_logits;
    int32_t  n_vocab;
    int32_t  ple_prev[QWEN4_MAX_PLE_NGRAM];
} Q4CudaPrefixFileHdr;

static uint16_t q4_host_f32_to_bf16(float x) {
    uint32_t b = 0;
    memcpy(&b, &x, sizeof b);
    if ((b & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
    return (uint16_t)((b + (0x7fffU + ((b >> 16) & 1U))) >> 16);
}

static float q4_host_bf16_to_f32(uint16_t w) {
    uint32_t b = (uint32_t)w << 16;
    float x = 0.0f;
    memcpy(&x, &b, sizeof x);
    return x;
}

void qwen4_session_set_ws_drafter(Qwen4Session *s, const Qwen4WorkspaceDrafter *d) {
    if (s) s->ws_drafter = d;
}

int qwen4_prefix_save_file(Qwen4Session *s, const int32_t *tokens, int n_tokens, const char *path) {
    if (!s || !tokens || n_tokens <= 0 || n_tokens != s->pos || !path || !path[0]) return -1;
    if (s->gdn_rank1_pending_a > 0 && q4_flush_gdn_rank1(s) != 0) return -1;
    if (q4_flush_mtp_pending(s) != 0) return -1;

    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    size_t gdn_elem_b   = s->gdn_use_bf16 ? sizeof(uint16_t) : sizeof(float);
    size_t gdn_st_elems = (size_t)s->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                          (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size;
    size_t gdn_ch_elems = (size_t)s->n_recr_trunk * 8192ULL * 3ULL;
    size_t ple_ch_elems = (size_t)hp->hc_dim * 9ULL;
    size_t kv_elem      = (size_t)hp->n_head_kv * q4_kv_head_u16s(s->kv_mode, (int)hp->key_length);
    size_t idx_dim      = (size_t)hp->indexer_key_length;

    void    *h_gdn_st = gdn_st_elems ? malloc(gdn_st_elems * gdn_elem_b) : NULL;
    float   *h_gdn_ch = gdn_ch_elems ? (float *)malloc(gdn_ch_elems * sizeof(float)) : NULL;
    float   *h_ple_ch = ple_ch_elems ? (float *)malloc(ple_ch_elems * sizeof(float)) : NULL;
    float   *h_mtp_h  = (float *)malloc((size_t)hp->hc_dim * sizeof(float));
    int32_t *h_cpos   = (int32_t *)malloc((size_t)n_tokens * 3ULL * sizeof(int32_t));
    size_t   max_kv_b = (size_t)n_tokens * (kv_elem > idx_dim ? kv_elem : idx_dim) * 2ULL;
    if (s->dflash_ready && max_kv_b < 5ULL * 2048ULL * 256ULL * 2ULL) max_kv_b = 5ULL * 2048ULL * 256ULL * 2ULL;
    if (max_kv_b < 16) max_kv_b = 16;
    uint8_t *h_kv_tmp = (uint8_t *)malloc(max_kv_b);
    int      ok       = -1;

    if ((gdn_st_elems && !h_gdn_st) || (gdn_ch_elems && !h_gdn_ch) ||
        (ple_ch_elems && !h_ple_ch) || !h_mtp_h || !h_cpos || !h_kv_tmp) {
        goto cleanup_mem;
    }

    const float *lg = s->logits_valid ? qwen4_logits(s) : NULL;
    PcStatus rc = PC_OK;
    if (rc == PC_OK && gdn_st_elems) rc = pc_download(h_gdn_st, s->d_gdn_state, gdn_st_elems * gdn_elem_b, s->stream);
    if (rc == PC_OK && gdn_ch_elems) rc = pc_download(h_gdn_ch, s->d_gdn_conv_hist, gdn_ch_elems * 4, s->stream);
    if (rc == PC_OK && ple_ch_elems && s->d_ple_conv_hist)
        rc = pc_download(h_ple_ch, s->d_ple_conv_hist, ple_ch_elems * 4, s->stream);
    if (rc == PC_OK) rc = pc_download(h_mtp_h, s->d_mtp_h_nextn, (size_t)hp->hc_dim * 4, s->stream);
    if (rc == PC_OK) rc = pc_download(h_cpos, s->d_cell_pos3d, (size_t)n_tokens * 3 * 4, s->stream);
    if (rc == PC_OK) rc = pc_sync_stream(s->stream);
    if (rc != PC_OK) goto cleanup_mem;

    char tmp_path[1088];
#ifdef _WIN32
    int pid_num = (int)GetCurrentProcessId();
#else
    int pid_num = (int)getpid();
#endif
    snprintf(tmp_path, sizeof tmp_path, "%s.tmp.%d", path, pid_num);
    FILE *fp = psionic_fopen_0600_write(tmp_path);
    if (!fp) goto cleanup_mem;

    Q4CudaPrefixFileHdr hdr;
    memset(&hdr, 0, sizeof hdr);
    memcpy(hdr.magic, "Q4CUPS01", 8);
    hdr.version       = 1u;
    hdr.gdn_is_bf16   = (uint32_t)((s->gdn_use_bf16 ? 1u : 0u) |
                                   ((uint32_t)(s->kv_mode & 0xff) << 8) |
                                   (s->dflash_ready ? Q4_CUPS_FLAG_DFLASH : 0u));
    hdr.n_tokens      = n_tokens;
    hdr.mrope_pos     = s->mrope_pos;
    hdr.mtp_pos       = s->mtp_pos;
    hdr.mtp_mrope_pos = s->mtp_mrope_pos;
    hdr.n_recr        = s->n_recr_trunk;
    hdr.n_attn_all    = s->n_attn_all;
    hdr.has_logits    = (lg != NULL) ? 1 : 0;
    hdr.n_vocab       = (int32_t)hp->n_vocab;
    memcpy(hdr.ple_prev, s->ple_prev, sizeof hdr.ple_prev);

    int werr = 0;
    if (fwrite(&hdr, sizeof hdr, 1, fp) != 1) werr = 1;
    if (!werr && fwrite(tokens, sizeof(int32_t), (size_t)n_tokens, fp) != (size_t)n_tokens) werr = 1;
    if (!werr && gdn_st_elems && fwrite(h_gdn_st, gdn_elem_b, gdn_st_elems, fp) != gdn_st_elems) werr = 1;
    if (!werr && gdn_ch_elems && fwrite(h_gdn_ch, sizeof(float), gdn_ch_elems, fp) != gdn_ch_elems) werr = 1;
    if (!werr && ple_ch_elems && fwrite(h_ple_ch, sizeof(float), ple_ch_elems, fp) != ple_ch_elems) werr = 1;
    if (!werr && fwrite(h_mtp_h, sizeof(float), (size_t)hp->hc_dim, fp) != (size_t)hp->hc_dim) werr = 1;
    if (!werr && fwrite(h_cpos, sizeof(int32_t), (size_t)n_tokens * 3ULL, fp) != (size_t)n_tokens * 3ULL) werr = 1;

    for (int a = 0; a < s->n_attn_all && !werr; a++) {
        int len_a = (a == s->n_attn_trunk) ? s->mtp_pos : n_tokens;
        if (len_a < 0) len_a = 0;
        size_t bk = (size_t)len_a * kv_elem * 2ULL;
        size_t br = (size_t)len_a * idx_dim * 2ULL;
        size_t bp = (size_t)(len_a / 4) * idx_dim * 2ULL;
        if (bk) {
            if (pc_download(h_kv_tmp, s->d_kv_k[a], bk, s->stream) != PC_OK || pc_sync_stream(s->stream) != PC_OK ||
                fwrite(h_kv_tmp, 1, bk, fp) != bk) { werr = 1; break; }
            if (pc_download(h_kv_tmp, s->d_kv_v[a], bk, s->stream) != PC_OK || pc_sync_stream(s->stream) != PC_OK ||
                fwrite(h_kv_tmp, 1, bk, fp) != bk) { werr = 1; break; }
        }
        if (br) {
            if (pc_download(h_kv_tmp, s->d_idx_k_raw[a], br, s->stream) != PC_OK || pc_sync_stream(s->stream) != PC_OK ||
                fwrite(h_kv_tmp, 1, br, fp) != br) { werr = 1; break; }
        }
        if (bp) {
            if (pc_download(h_kv_tmp, s->d_idx_k_pool[a], bp, s->stream) != PC_OK || pc_sync_stream(s->stream) != PC_OK ||
                fwrite(h_kv_tmp, 1, bp, fp) != bp) { werr = 1; break; }
        }
    }
    if (!werr && lg && fwrite(lg, sizeof(float), (size_t)hp->n_vocab, fp) != (size_t)hp->n_vocab) werr = 1;
    if (!werr && s->dflash_ready) {
        size_t rb = 5ULL * 2048ULL * 256ULL * sizeof(uint16_t);
        int32_t df_meta[2] = { s->dflash_pos, s->dflash_min_pos };
        if (fwrite(df_meta, sizeof(int32_t), 2, fp) != 2) werr = 1;
        if (!werr && (pc_download(h_kv_tmp, s->d_df_k_ring, rb, s->stream) != PC_OK ||
                      pc_sync_stream(s->stream) != PC_OK || fwrite(h_kv_tmp, 1, rb, fp) != rb)) werr = 1;
        if (!werr && (pc_download(h_kv_tmp, s->d_df_v_ring, rb, s->stream) != PC_OK ||
                      pc_sync_stream(s->stream) != PC_OK || fwrite(h_kv_tmp, 1, rb, fp) != rb)) werr = 1;
    }
    fclose(fp);
    if (werr) {
        remove(tmp_path);
        goto cleanup_mem;
    }
#ifdef _WIN32
    (void)remove(path);
#endif
    if (rename(tmp_path, path) != 0) {
        remove(tmp_path);
        goto cleanup_mem;
    }
#ifndef _WIN32
    (void)chmod(path, 0600);
#endif
    ok = 0;

cleanup_mem:
    free(h_kv_tmp); free(h_cpos); free(h_mtp_h); free(h_ple_ch); free(h_gdn_ch); free(h_gdn_st);
    return ok;
}

int qwen4_prefix_load_bytes(Qwen4Session *s, const uint8_t *base, size_t fsz, int32_t **out_tokens, int *out_n_tokens) {
    if (out_tokens) *out_tokens = NULL;
    if (out_n_tokens) *out_n_tokens = 0;
    if (!s || !base || fsz < sizeof(Q4CudaPrefixFileHdr)) return -1;

    int ret = -1;
    Q4CudaPrefixFileHdr hdr;
    memcpy(&hdr, base, sizeof hdr);
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    if (memcmp(hdr.magic, "Q4CUPS01", 8) != 0 || hdr.version != 1u ||
        hdr.n_tokens <= 0 || hdr.n_tokens > s->max_ctx ||
        hdr.n_recr != s->n_recr_trunk || hdr.n_vocab != (int32_t)hp->n_vocab ||
        hdr.n_attn_all < s->n_attn_trunk) {
        return -1;
    }

    int sp = hdr.n_tokens;
    int file_gdn_bf16   = (int)(hdr.gdn_is_bf16 & 1u);
    int file_kv_mode    = (int)((hdr.gdn_is_bf16 >> 8) & 0xffu);
    if (file_kv_mode != s->kv_mode || q4_ensure_kv_capacity(s, sp) != 0) {
        goto done_load;
    }
    size_t file_gdn_b   = file_gdn_bf16 ? sizeof(uint16_t) : sizeof(float);
    size_t sess_gdn_b   = s->gdn_use_bf16 ? sizeof(uint16_t) : sizeof(float);
    size_t gdn_st_elems = (size_t)s->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                          (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size;
    size_t gdn_ch_elems = (size_t)s->n_recr_trunk * 8192ULL * 3ULL;
    size_t ple_ch_elems = (size_t)hp->hc_dim * 9ULL;
    size_t kv_elem      = (size_t)hp->n_head_kv * q4_kv_head_u16s(s->kv_mode, (int)hp->key_length);
    size_t idx_dim      = (size_t)hp->indexer_key_length;

    size_t cur = sizeof(Q4CudaPrefixFileHdr);
#define Q4_SLICE_PTR(T, nbytes) \
    ((cur + (nbytes) <= fsz) ? (cur += (nbytes), (const T *)(base + cur - (nbytes))) : NULL)

    const int32_t *p_toks   = Q4_SLICE_PTR(int32_t, (size_t)sp * sizeof(int32_t));
    const void    *p_gdn_st = gdn_st_elems ? Q4_SLICE_PTR(void, gdn_st_elems * file_gdn_b) : base;
    const float   *p_gdn_ch = gdn_ch_elems ? Q4_SLICE_PTR(float, gdn_ch_elems * sizeof(float)) : NULL;
    const float   *p_ple_ch = ple_ch_elems ? Q4_SLICE_PTR(float, ple_ch_elems * sizeof(float)) : NULL;
    const float   *p_mtp_h  = Q4_SLICE_PTR(float, (size_t)hp->hc_dim * sizeof(float));
    const int32_t *p_cpos   = Q4_SLICE_PTR(int32_t, (size_t)sp * 3ULL * sizeof(int32_t));
    if (!p_toks || !p_gdn_st || (gdn_ch_elems && !p_gdn_ch) || (ple_ch_elems && !p_ple_ch) || !p_mtp_h || !p_cpos) {
        goto done_load;
    }

    PcStatus rc = PC_OK;
    if (gdn_st_elems) {
        if (file_gdn_bf16 == s->gdn_use_bf16) {
            rc = pc_upload(s->d_gdn_state, p_gdn_st, gdn_st_elems * sess_gdn_b, s->stream);
        } else {
            void *conv_st = malloc(gdn_st_elems * sess_gdn_b);
            if (!conv_st) goto done_load;
            if (s->gdn_use_bf16) {
                const float *src = (const float *)p_gdn_st;
                uint16_t *dst = (uint16_t *)conv_st;
                for (size_t i = 0; i < gdn_st_elems; i++) dst[i] = q4_host_f32_to_bf16(src[i]);
            } else {
                const uint16_t *src = (const uint16_t *)p_gdn_st;
                float *dst = (float *)conv_st;
                for (size_t i = 0; i < gdn_st_elems; i++) dst[i] = q4_host_bf16_to_f32(src[i]);
            }
            rc = pc_upload(s->d_gdn_state, conv_st, gdn_st_elems * sess_gdn_b, s->stream);
            pc_sync_stream(s->stream);
            free(conv_st);
        }
    }
    if (rc == PC_OK && gdn_ch_elems) rc = pc_upload(s->d_gdn_conv_hist, p_gdn_ch, gdn_ch_elems * 4, s->stream);
    if (rc == PC_OK && ple_ch_elems && s->d_ple_conv_hist)
        rc = pc_upload(s->d_ple_conv_hist, p_ple_ch, ple_ch_elems * 4, s->stream);
    if (rc == PC_OK) rc = pc_upload(s->d_mtp_h_nextn, p_mtp_h, (size_t)hp->hc_dim * 4, s->stream);
    if (rc == PC_OK) rc = pc_upload(s->d_cell_pos3d, p_cpos, (size_t)sp * 3 * 4, s->stream);
    if (rc == PC_OK && s->mtp_loaded && hdr.mtp_pos > 0 && hdr.mtp_pos <= sp) {
        rc = pc_upload(s->d_mtp_cell_pos3d, p_cpos, (size_t)hdr.mtp_pos * 3 * 4, s->stream);
    }

    for (int a = 0; a < hdr.n_attn_all && rc == PC_OK; a++) {
        int len_a = (a == s->n_attn_trunk) ? hdr.mtp_pos : sp;
        if (len_a < 0) len_a = 0;
        size_t bk = (size_t)len_a * kv_elem * 2ULL;
        size_t br = (size_t)len_a * idx_dim * 2ULL;
        size_t bp = (size_t)(len_a / 4) * idx_dim * 2ULL;
        const uint8_t *pk = bk ? Q4_SLICE_PTR(uint8_t, bk) : base;
        const uint8_t *pv = bk ? Q4_SLICE_PTR(uint8_t, bk) : base;
        const uint8_t *pr = br ? Q4_SLICE_PTR(uint8_t, br) : base;
        const uint8_t *pp = bp ? Q4_SLICE_PTR(uint8_t, bp) : base;
        if (!pk || !pv || !pr || !pp) { rc = PC_ARGUMENT; break; }
        if (a < s->n_attn_all) {
            if (bk)               rc = pc_upload(s->d_kv_k[a], pk, bk, s->stream);
            if (rc == PC_OK && bk) rc = pc_upload(s->d_kv_v[a], pv, bk, s->stream);
            if (rc == PC_OK && br) rc = pc_upload(s->d_idx_k_raw[a], pr, br, s->stream);
            if (rc == PC_OK && bp) rc = pc_upload(s->d_idx_k_pool[a], pp, bp, s->stream);
        }
    }

    const float *p_lg = hdr.has_logits ? Q4_SLICE_PTR(float, (size_t)hp->n_vocab * sizeof(float)) : NULL;
    if (hdr.has_logits && !p_lg) rc = PC_ARGUMENT;
    int file_has_df = (hdr.gdn_is_bf16 & Q4_CUPS_FLAG_DFLASH) ? 1 : 0;
    int32_t file_df_pos = sp, file_df_min = sp;
    if (rc == PC_OK && file_has_df) {
        size_t rb = 5ULL * 2048ULL * 256ULL * sizeof(uint16_t);
        const int32_t *df_meta = Q4_SLICE_PTR(int32_t, 2ULL * sizeof(int32_t));
        const uint8_t *pk_df   = Q4_SLICE_PTR(uint8_t, rb);
        const uint8_t *pv_df   = Q4_SLICE_PTR(uint8_t, rb);
        if (!df_meta || !pk_df || !pv_df) {
            rc = PC_ARGUMENT;
        } else if (s->dflash_ready) {
            file_df_pos = df_meta[0];
            file_df_min = df_meta[1];
            rc = pc_upload(s->d_df_k_ring, pk_df, rb, s->stream);
            if (rc == PC_OK) rc = pc_upload(s->d_df_v_ring, pv_df, rb, s->stream);
        }
    }
#undef Q4_SLICE_PTR

    if (rc == PC_OK) rc = pc_sync_stream(s->stream);
    if (rc != PC_OK) {
        qwen4_session_reset(s);
        goto done_load;
    }

    memcpy(s->ple_prev, hdr.ple_prev, sizeof s->ple_prev);
    if (s->live_tokens) {
        memcpy(s->live_tokens, p_toks, (size_t)sp * sizeof(int32_t));
        s->live_len = sp;
    }
    if (s->dflash_ready) {
        q4_df_reset_supplement(s);
        q4_df_note_tokens(s, p_toks, sp);
        s->dflash_pos     = file_df_pos;
        s->dflash_min_pos = file_df_min;
    }
    s->pos                  = sp;
    s->live_salt_id         = s->cur_salt_id;
    s->mrope_pos            = hdr.mrope_pos;
    s->mtp_pos              = (s->mtp_loaded && hdr.n_attn_all > s->n_attn_trunk) ? hdr.mtp_pos : 0;
    s->mtp_mrope_pos        = (s->mtp_loaded && hdr.n_attn_all > s->n_attn_trunk) ? hdr.mtp_mrope_pos : 0;
    s->mtp_pend_a           = 0;
    s->gdn_rank1_pending_a  = 0;
    s->pend_moe_comb.active = 0;
    s->x_q8_ready_buf       = 0;
    s->suffix_cooldown      = 0;

    if (hdr.has_logits && p_lg) {
        memcpy(s->h_logits, p_lg, (size_t)hp->n_vocab * sizeof(float));
        pc_upload(s->d_logits, p_lg, (size_t)hp->n_vocab * sizeof(float), s->stream);
        pc_sync_stream(s->stream);
        s->logits_valid  = 1;
        s->logits_synced = 1;
        s->logits_slot   = 0;
    } else {
        s->logits_valid  = 0;
        s->logits_synced = 0;
        s->logits_slot   = 0;
    }

    if (out_tokens) {
        int32_t *dup = (int32_t *)malloc((size_t)sp * sizeof(int32_t));
        if (dup) {
            memcpy(dup, p_toks, (size_t)sp * sizeof(int32_t));
            *out_tokens = dup;
        }
    }
    if (out_n_tokens) *out_n_tokens = sp;
    qwen4_prefix_save(s, p_toks, sp);
    ret = 0;

done_load:
    return ret;
}

int qwen4_prefix_load_mmap(Qwen4Session *s, const char *path, int32_t **out_tokens, int *out_n_tokens) {
    if (out_tokens) *out_tokens = NULL;
    if (out_n_tokens) *out_n_tokens = 0;
    if (!s || !path || !path[0]) return -1;

#ifndef _WIN32
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st_buf;
    if (fstat(fd, &st_buf) != 0 || st_buf.st_size < (off_t)sizeof(Q4CudaPrefixFileHdr)) {
        close(fd);
        return -1;
    }
    size_t fsz = (size_t)st_buf.st_size;
    void *mp = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mp == MAP_FAILED) return -1;
    int ret = qwen4_prefix_load_bytes(s, (const uint8_t *)mp, fsz, out_tokens, out_n_tokens);
    munmap(mp, fsz);
    return ret;
#else
    size_t fsz = 0;
    uint8_t *base = q4_read_file_bytes(path, &fsz);
    if (!base || fsz < sizeof(Q4CudaPrefixFileHdr)) { free(base); return -1; }
    int ret = qwen4_prefix_load_bytes(s, base, fsz, out_tokens, out_n_tokens);
    free(base);
    return ret;
#endif
}

/* ---- Prefill, Multimodal Prefill, Step, & MTP Self-Speculative Step ---- */

int qwen4_prefill_multimodal(Qwen4Session *s,
                             const int32_t *tokens,
                             const uint8_t *has_embd_mask,
                             const float   *embd_overrides,
                             const Qwen4MropePos *mrope_pos,
                             int n_tokens,
                             int compute_last_logits) {
    if (!s) return 1;
    if (n_tokens <= 0) return 0;
    if (!tokens) {
        q4_sess_err(s, "NULL tokens in prefill");
        return 1;
    }
    if (q4_flush_mtp_pending(s) != 0) return 1;

    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc_dim = hp->hc_dim;

    size_t masked_cursor = 0;
    float *dense_ov = NULL;
    const int max_pf_batch = (s->max_batch > 0) ? s->max_batch : 256;
    if (has_embd_mask && embd_overrides) {
        dense_ov = (float *)calloc((size_t)max_pf_batch * (size_t)n_embd, sizeof(float));
        if (!dense_ov) {
            q4_sess_err(s, "out of host memory in multimodal prefill");
            return 1;
        }
    }

    const double t_pf0 = s->prefill_progress_cb ? q4_now_ms() : 0.0;
    int rc = 0;
        for (int i = 0; i < n_tokens && !rc; ) {
        int rem_all = n_tokens - i;
        int chunk = rem_all;
        if (chunk > max_pf_batch) {
            chunk = max_pf_batch;
            if (rem_all - chunk > 0 && rem_all - chunk < 16) chunk = rem_all - 16;
        }
        int is_last = (i + chunk == n_tokens) ? 1 : 0;
        int lg_mode = (is_last && compute_last_logits) ? 1 : 0;

        if (dense_ov) {
            memset(dense_ov, 0, (size_t)chunk * (size_t)n_embd * sizeof(float));
            for (int k = 0; k < chunk; k++) {
                if (has_embd_mask[i + k] == 2) {
                    memcpy(dense_ov + (size_t)k * (size_t)n_embd,
                           embd_overrides + (size_t)(i + k) * (size_t)n_embd,
                           (size_t)n_embd * sizeof(float));
                } else if (has_embd_mask[i + k] != 0) {
                    memcpy(dense_ov + (size_t)k * (size_t)n_embd,
                           embd_overrides + masked_cursor * (size_t)n_embd,
                           (size_t)n_embd * sizeof(float));
                    masked_cursor++;
                }
            }
        }

        /* If MTP is loaded and a previous chunk left `s->mtp_pos == s->pos - 1`,
           advance MTP cell `s->pos - 1` using `(tokens[i], s->d_mtp_h_nextn)` BEFORE overwriting scratch! */
        if (s->mtp_loaded && s->draft_k_default > 0 && !s->dflash_ready && s->pos > 0 && s->mtp_pos == s->pos - 1) {
            Qwen4MropePos mp0;
            const Qwen4MropePos *mp_ptr = NULL;
            if (mrope_pos && i > 0) { mp0 = mrope_pos[i - 1]; mp_ptr = &mp0; }
            if (has_embd_mask && has_embd_mask[i] && dense_ov) {
                if (pc_upload(s->d_inp_embd, dense_ov, (size_t)n_embd * sizeof(float), s->stream) != PC_OK) { rc = 1; break; }
            } else {
                if (q4_embed_only(s, &tokens[i], 1)) { rc = 1; break; }
            }
            int next_mr_tmp = 0;
            if (q4_run_mtp_batch_ex(s, s->d_inp_embd, s->d_mtp_h_nextn, 0,
                                    mp_ptr, s->pos - 1, s->mtp_mrope_pos, 1,
                                    0, 0, 0, 0, &next_mr_tmp)) { rc = 1; break; }
            s->mtp_pos = s->pos;
            s->mtp_mrope_pos = next_mr_tmp;
        }

        int pos0 = s->pos;
        int mr0  = s->mrope_pos;
        PcBuffer final_hc = 0;
        s->capture_debug_qsa = (n_tokens > 1 && is_last) ? 1 : 0;
        rc = q4_run_trunk_batch(s, tokens + i, has_embd_mask ? (has_embd_mask + i) : NULL,
                                dense_ov, mrope_pos ? (mrope_pos + i) : NULL,
                                chunk, lg_mode, 0, NULL, &final_hc);
        s->capture_debug_qsa = 0;
        if (rc) break;

        if (s->mtp_loaded && s->draft_k_default > 0 && !s->dflash_ready && final_hc) {
            /* Prime MTP KV for intra-chunk pairs `(tokens[i+1..i+chunk-1], final_hc[0..chunk-2])` */
            if (chunk > 1) {
                int m_cnt = chunk - 1;
                if (has_embd_mask && dense_ov) {
                    if (q4_embed_only(s, tokens + i + 1, m_cnt)) { rc = 1; break; }
                    for (int k = 0; k < m_cnt; k++) {
                        if (has_embd_mask[i + 1 + k]) {
                            pc_upload(s->d_inp_embd + (uint64_t)k * (uint64_t)n_embd * 4ULL,
                                      dense_ov + (size_t)(k + 1) * (size_t)n_embd,
                                      (size_t)n_embd * sizeof(float), s->stream);
                        }
                    }
                } else {
                    if (q4_embed_only(s, tokens + i + 1, m_cnt)) { rc = 1; break; }
                }
                /* Stash `final_hc[chunk-1]` FIRST before `q4_run_mtp_batch_ex` uses `d_res_a`/`d_res_b`! */
                PcBuffer d_stash = s->d_mtp_draft_h;
                PcArg astash[5] = {
                    a_int(hc_dim), a_int((int64_t)(chunk - 1) * hc_dim), a_int(0),
                    a_view(final_hc, 0, (int64_t)chunk * hc_dim),
                    a_view(d_stash, 0, hc_dim)
                };
                if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, astash)) { rc = 1; break; }

                /* Copy `final_hc[0..m_cnt-1]` into `d_mtp_pend_h` or `d_res_b` if `final_hc == d_res_a`! */
                PcBuffer h_src = final_hc;
                if (h_src == s->d_res_a) {
                    int64_t cp_n = (int64_t)m_cnt * hc_dim;
                    PcArg acp[5] = { a_int(cp_n), a_int(0), a_int(0), a_view(s->d_res_a, 0, cp_n), a_view(s->d_res_b, 0, cp_n) };
                    if (q4_call(s, Q4K_COPY_F32, cp_n, 5, acp)) { rc = 1; break; }
                    h_src = s->d_res_b;
                }

                if (q4_run_mtp_batch_ex(s, s->d_inp_embd, h_src, 0,
                                        mrope_pos ? (mrope_pos + i) : NULL, pos0, mr0, m_cnt,
                                        0, 0, 0, 0, NULL)) {
                    rc = 1; break;
                }
                PcArg arest[5] = { a_int(hc_dim), a_int(0), a_int(0), a_view(d_stash, 0, hc_dim), a_view(s->d_mtp_h_nextn, 0, hc_dim) };
                if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, arest)) { rc = 1; break; }
            } else {
                PcArg acp[5] = {
                    a_int(hc_dim), a_int(0), a_int(0),
                    a_view(final_hc, 0, hc_dim),
                    a_view(s->d_mtp_h_nextn, 0, hc_dim)
                };
                if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, acp)) { rc = 1; break; }
            }
            s->mtp_pos = s->pos - 1;
            if (mrope_pos) {
                const Qwen4MropePos *mlp = &mrope_pos[i + chunk - 1];
                int lmr = mlp->t;
                if (mlp->h > lmr) lmr = mlp->h;
                if (mlp->w > lmr) lmr = mlp->w;
                s->mtp_mrope_pos = lmr;
            } else {
                s->mtp_mrope_pos = s->mrope_pos - 1;
            }
        }
        i += chunk;
        if (s->prefill_progress_cb) {
            if (s->prefill_progress_cb(s->prefill_progress_ctx, i, n_tokens, q4_now_ms() - t_pf0) != 0) {
                q4_sess_err(s, "prefill aborted by caller");
                rc = QWEN4_PREFILL_ABORTED;
                break;
            }
        }
    }

    free(dense_ov);
    if (rc == 0 && s->lookup_ready && s->live_tokens && s->pos >= 2) {
        int32_t dummy_out[1] = {0};
        coax_v_t_Q4PromptLookupState vst = { &s->lookup_state, 1 };
        coax_v_s32 vctx = { s->live_tokens, s->pos };
        coax_v_u64 vk   = { s->lookup_keys, 3LL * Q4_LOOKUP_CAP };
        coax_v_u32 ve   = { s->lookup_ends, 3LL * Q4_LOOKUP_CAP };
        coax_v_s32 vout = { dummy_out, 1 };
        (void)q4_prompt_lookup_propose(vst, vctx, 1, Q4_LOOKUP_CAP, vk, ve, vout);
        s->lookup_state.proposal_window = -1;
        s->lookup_state.proposal_len    = 0;
    }
    if ((rc == 0 || rc == QWEN4_PREFILL_ABORTED) && pc_sync_stream(s->stream) != PC_OK) {
        q4_sess_err(s, "prefill stream sync failed: %s", pc_log());
        rc = 1;
    }
    return rc;
}

void qwen4_set_prefill_progress_cb(Qwen4Session *s, Qwen4PrefillProgressFn cb, void *ctx) {
    if (!s) return;
    s->prefill_progress_cb = cb;
    s->prefill_progress_ctx = ctx;
}

int qwen4_prefill(Qwen4Session *s, const int32_t *tokens, int n_tokens, int compute_last_logits) {
    return qwen4_prefill_multimodal(s, tokens, NULL, NULL, NULL, n_tokens, compute_last_logits);
}

int qwen4_step(Qwen4Session *s, int32_t token_id, int compute_logits) {
    if (!s) return 1;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;

    /* Defer MTP KV synchronization via batched `mtp_pend` when `draft_k_default > 0` */
    if (s->mtp_loaded && s->draft_k_default > 0 && s->pos > 0 && s->mtp_pos == s->pos - 1) {
        if (q4_append_mtp_pending_gpu(s, s->pos - 1, s->mtp_mrope_pos,
                                      &token_id, s->d_mtp_h_nextn, 0, 1)) return 1;
        s->mtp_pos = s->pos;
    } else if (s->mtp_pend_a > 0 && (!s->mtp_loaded || s->draft_k_default <= 0)) {
        if (q4_flush_mtp_pending(s) != 0) return 1;
    }

    PcBuffer final_hc = 0;
    int step_lg_mode = 0;
    if (compute_logits) {
        step_lg_mode = s->use_dvocab_lm_head ? 3 : 1;
    }
    int rc = q4_run_trunk_batch(s, &token_id, NULL, NULL, NULL, 1,
                                step_lg_mode, 0, NULL, &final_hc);
    if (!rc && s->mtp_loaded && final_hc) {
        PcArg acp[5] = {
            a_int(hp->hc_dim), a_int(0), a_int(0),
            a_view(final_hc, 0, hp->hc_dim),
            a_view(s->d_mtp_h_nextn, 0, hp->hc_dim)
        };
        rc = q4_call(s, Q4K_COPY_F32, hp->hc_dim, 5, acp);
        s->mtp_pos       = s->pos - 1;
        s->mtp_mrope_pos = s->mrope_pos - 1;
    }
    return rc;
}

int qwen4_set_external_logits(Qwen4Session *s, const float *logits, int n_vocab) {
    if (!s || !logits || !s->h_logits || !s->d_logits || n_vocab != (int)s->gguf.hp.n_vocab) return -1;
    memcpy(s->h_logits, logits, (size_t)n_vocab * sizeof(float));
    if (pc_upload(s->d_logits, logits, (size_t)n_vocab * sizeof(float), s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) {
        q4_sess_err(s, "qwen4_set_external_logits upload failed: %s", pc_log());
        return -1;
    }
    s->logits_valid     = 1;
    s->logits_synced    = 1;
    s->logits_is_dvocab = 0;
    s->logits_slot      = 0;
    return 0;
}

static int q4_run_trunk_stage_chunk(Qwen4Session *s, const int32_t *tokens, const float *in_res_hc,
                                    int pos_base, int n_tokens, int compute_last_logits, float *out_res_hc) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;
    int l_start = s->layer_start;
    int l_end   = (s->layer_end > 0) ? s->layer_end : (int)hp->n_layer;
    int is_final_stage = (l_end == (int)hp->n_layer) ? 1 : 0;
    int logits_mode = (is_final_stage && compute_last_logits) ? 1 : 0;

    if (l_start == 0) {
        for (int i = 0; i < n_tokens; i++) {
            if (tokens[i] < 0 || tokens[i] >= (int32_t)hp->n_vocab) {
                q4_sess_err(s, "token ID %d out of range [0, %lld)", (int)tokens[i], (long long)hp->n_vocab);
                return -1;
            }
        }
    }

    if (s->gdn_rank1_pending_a > 0 && q4_flush_gdn_rank1(s) != 0) return -1;
    s->pend_moe_comb.active = 0;
    s->ring_hc_written      = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf    = 0;
    s->x_mxfp8_ready_buf    = 0;
    s->cur_gate_ctrl        = s->d_always_one;

    if (q4_ensure_host_batch_scr(s) != 0) return -1;
    int32_t *pos_host = s->h_batch_pos;
    memset(pos_host, 0, (size_t)(n_tokens * 3 + 4) * sizeof(int32_t));
    for (int i = 0; i < n_tokens; i++) {
        int32_t p = (int32_t)(pos_base + i);
        pos_host[i * 3 + 0] = p;
        pos_host[i * 3 + 1] = p;
        pos_host[i * 3 + 2] = p;
    }
    pos_host[n_tokens * 3] = (int32_t)pos_base;
    if (pc_upload(s->d_pos3d, pos_host, (size_t)(n_tokens * 3 + 4) * sizeof(int32_t), s->stream) != PC_OK) {
        q4_sess_err(s, "failed to upload stage pos3d: %s", pc_log());
        return -1;
    }

    if (q4_sgmv_hooks_active(s)) {
        Qwen4Session *one_slot[1] = { s };
        if (q4_sgmv_sync_tables(s, one_slot, 1) != 0) {
            q4_sess_err(s, "failed to upload SGMV LoRA descriptor table");
            return -1;
        }
    }

    if (l_start == 0) {
        if (pc_upload(s->d_tok_ids, tokens, (size_t)n_tokens * sizeof(int32_t), s->stream) != PC_OK) {
            q4_sess_err(s, "failed to upload stage tokens: %s", pc_log());
            return -1;
        }
        int64_t emb_items = (int64_t)n_tokens * (n_embd / 8);
        PcArg aemb[13] = {
            a_int(n_tokens), a_int((int64_t)s->tok_embd.qtype), a_int(n_embd), a_int(hc),
            a_int(s->tok_embd.row_bytes), a_int(0),
            a_view(s->d_tok_ids, 0, n_tokens),
            a_view(s->d_has_mask, 0, n_tokens),
            a_view(s->d_overrides, 0, (int64_t)n_tokens * n_embd),
            a_view(s->tok_embd.dev, 0, s->tok_embd.u16_count),
            a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
            a_view(s->d_inp_embd, 0, (int64_t)n_tokens * n_embd),
            a_view(s->d_res_a, 0, (int64_t)n_tokens * hc_dim)
        };
        if (q4_call(s, Q4K_EMBED_HC_INIT, emb_items, 13, aemb)) return -1;
    } else {
        if (pc_upload(s->d_res_a, in_res_hc, (size_t)n_tokens * (size_t)hc_dim * sizeof(float), s->stream) != PC_OK) {
            q4_sess_err(s, "failed to upload stage in_res_hc: %s", pc_log());
            return -1;
        }
    }

    if (hp->n_ple > 0 && hp->ple_layer >= l_start && hp->ple_layer < l_end) {
        if (!tokens) {
            q4_sess_err(s, "qwen4_forward_stage: PLE layer %d in [%d,%d) requires token IDs",
                        (int)hp->ple_layer, l_start, l_end);
            return -1;
        }
        int32_t *prev_flat = s->h_batch_ple_prev;
        int32_t *row_idxs  = s->h_batch_ple_rows;
        q4_build_ple_prev_batch(hp, s->ple_prev, tokens, NULL, n_tokens, prev_flat);
        if (qwen4_ple_hash_ngram_rows(&s->gguf, tokens, NULL, (size_t)n_tokens, prev_flat, row_idxs) != 0) {
            q4_sess_err(s, "PLE n-gram row hash failed");
            return -1;
        }
        char ple_err[256] = "";
        size_t n_rows = (size_t)n_tokens * (size_t)hp->ple_n_heads;
        if (s->ple_table_gpu.present && s->ple_table_gpu.dev && s->d_ple_row_ids) {
            if (pc_upload(s->d_ple_row_ids, row_idxs, n_rows * sizeof(int32_t), s->stream) != PC_OK ||
                q4_emit_gpu_ple_gather(s, n_tokens) != 0) {
                if (!s->error[0]) q4_sess_err(s, "GPU PLE gather failed: %s", pc_log());
                return -1;
            }
        } else {
            if (q4_gather_ple_rows_f32(s, row_idxs, n_rows, n_tokens > 1 ? 1 : 0,
                                       s->ple_host_pinned, ple_err, sizeof ple_err) != 0) {
                q4_sess_err(s, "PLE mmap gather failed: %s", ple_err);
                return -1;
            }
            size_t ple_bytes = (size_t)n_tokens * (size_t)n_embd * sizeof(float);
            if (pc_upload(s->d_ple_emb, s->ple_host_pinned, ple_bytes, s->stream) != PC_OK) {
                q4_sess_err(s, "PLE upload failed: %s", pc_log());
                return -1;
            }
        }
    }

    PcBuffer res_cur = s->d_res_a;
    PcBuffer res_alt = s->d_res_b;
    int can_defer_final = (is_final_stage && logits_mode == 1 && n_tokens == 1 && out_res_hc == NULL) ? 1 : 0;

    for (int il = l_start; il < l_end; il++) {
        int next_is_ple = (il + 1 < l_end && s->layers[il + 1].is_ple) ? 1 : 0;
        int is_last_il  = (il + 1 == l_end) ? 1 : 0;
        int defer_comb  = next_is_ple ? 0 : (is_last_il ? can_defer_final : 1);
        if (q4_run_single_trunk_layer(s, il, n_tokens, pos_base, 0,
                                      0, 0, defer_comb, 0, &res_cur, &res_alt)) return -1;
    }

    if (out_res_hc != NULL && s->pend_moe_comb.active) {
        if (q4_flush_pending_moe_combine(s)) return -1;
    }

    if (out_res_hc != NULL) {
        if (pc_download(out_res_hc, res_cur, (size_t)n_tokens * (size_t)hc_dim * sizeof(float), s->stream) != PC_OK) {
            q4_sess_err(s, "failed to download stage out_res_hc: %s", pc_log());
            return -1;
        }
    }

    if (logits_mode == 1) {
        uint64_t last_hc_off = (uint64_t)(n_tokens - 1) * (uint64_t)hc_dim * sizeof(float);
        PcBuffer h_one = res_cur + last_hc_off, h_alt = res_alt;
        if (q4_run_hc_sublayer(s, 1, 0, 0, 0, &h_one, &h_alt, s->output_hc_norm,
                               NULL, &s->output_hc_down, NULL, &s->output_hc_up,
                               0, s->d_cur, s->d_hc_inject)) return -1;
        if (q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, 0, 1, 1.0f, 0)) return -1;
        s->logits_valid  = 1;
        s->logits_synced = 0;
        s->logits_slot   = 0;
    } else {
        if (s->pend_moe_comb.active) {
            if (q4_flush_pending_moe_combine(s)) return -1;
        }
        s->logits_valid  = 0;
        s->logits_synced = 0;
        s->logits_slot   = 0;
    }

    if (out_res_hc != NULL) {
        if (pc_sync_stream(s->stream) != PC_OK) {
            q4_sess_err(s, "failed to sync stage stream: %s", pc_log());
            return -1;
        }
    }

    if (s->live_tokens) {
        if (tokens) {
            memcpy(s->live_tokens + pos_base, tokens, (size_t)n_tokens * sizeof(int32_t));
        } else {
            memset(s->live_tokens + pos_base, 0, (size_t)n_tokens * sizeof(int32_t));
        }
        s->live_len = pos_base + n_tokens;
    }
    s->pos = pos_base + n_tokens;
    s->mrope_pos = pos_base + n_tokens;
    return 0;
}

int qwen4_forward_stage(Qwen4Session *s, const int32_t *tokens, const float *in_res_hc,
                        int seq_pos, int n_tokens, int compute_last_logits, float *out_res_hc) {
    if (!s || n_tokens <= 0 || seq_pos < 0) return -1;
    const int l_start = s->layer_start;
    const int64_t hc_dim = s->gguf.hp.hc_dim;
    if (l_start == 0 && !tokens) return -1;
    if (l_start > 0 && !in_res_hc) return -1;
    if (seq_pos == 0 && s->pos != 0) {
        qwen4_session_reset(s);
    }
    if (seq_pos != s->pos) {
        q4_sess_err(s, "qwen4_forward_stage: seq_pos=%d != session pos=%d", seq_pos, s->pos);
        return -1;
    }
    if (seq_pos + n_tokens > s->max_ctx) {
        q4_sess_err(s, "context limit exceeded (%d + %d > %d)", seq_pos, n_tokens, s->max_ctx);
        return -1;
    }
    if (q4_ensure_kv_capacity(s, seq_pos + n_tokens) != 0) return -1;
    if (s->mtp_pend_a > 0 && q4_flush_mtp_pending(s) != 0) return -1;

    for (int off = 0; off < n_tokens; off += Q4_MAX_BATCH) {
        int chunk = (off + Q4_MAX_BATCH <= n_tokens) ? Q4_MAX_BATCH : (n_tokens - off);
        int is_last = (off + chunk == n_tokens);
        if (q4_run_trunk_stage_chunk(s,
                                     tokens ? (tokens + off) : NULL,
                                     in_res_hc ? (in_res_hc + (size_t)off * (size_t)hc_dim) : NULL,
                                     seq_pos + off,
                                     chunk,
                                     (is_last && compute_last_logits) ? 1 : 0,
                                     out_res_hc ? (out_res_hc + (size_t)off * (size_t)hc_dim) : NULL) != 0) {
            return -1;
        }
    }
    return 0;
}

int qwen4_session_open_slot(Qwen4Session *primary, int slot_max_ctx,
                            Qwen4Session **out_slot, char *err, size_t err_bytes) {
    if (out_slot) *out_slot = NULL;
    if (!primary || !out_slot) {
        if (err && err_bytes) snprintf(err, err_bytes, "invalid primary session for CUDA slot open");
        return -1;
    }
    Qwen4Session *sl = (Qwen4Session *)calloc(1, sizeof(Qwen4Session));
    if (!sl) {
        if (err && err_bytes) snprintf(err, err_bytes, "CUDA slot calloc failed");
        return -1;
    }
    *sl = *primary;
    sl->is_slot_clone = 1;
    sl->owns_verify_ring = 0;
    sl->slot_lora_mode = Q4_SLOT_LORA_DEFAULT;
    sl->slot_lora_id[0] = '\0';
    sl->slot_lora_scale = 1.0f;
    sl->max_ctx = (slot_max_ctx > 0 && slot_max_ctx < primary->max_ctx) ? slot_max_ctx : primary->max_ctx;
    sl->use_cuda_graph = primary->use_cuda_graph;
    sl->graph_dense_mode = -1;
    sl->graph_btiles = -1;
    sl->mtp_graph_dense = -1;
    sl->mtp_graph_btiles = -1;
    sl->mtp_graph_chain_max = -1;
    memset(sl->verify_graphs, 0, sizeof(sl->verify_graphs));
    memset(sl->verify_graph_res_hc, 0, sizeof(sl->verify_graph_res_hc));
    memset(sl->mtp_init_graphs, 0, sizeof(sl->mtp_init_graphs));
    memset(sl->draft_graphs, 0, sizeof(sl->draft_graphs));
    if (primary->dflash_ready && !primary->dflash_slot_claimed) {
        sl->dflash_ready = 1;
        primary->dflash_slot_claimed = 1;
    } else {
        sl->dflash_ready = 0;
    }
    sl->dflash_slot_claimed = 0;
    sl->dflash_draft_graph = NULL;
    memset(sl->dflash_ctx_graphs, 0, sizeof(sl->dflash_ctx_graphs));
    sl->mtp_loaded = primary->mtp_loaded;
    sl->draft_k_default = primary->draft_k_default;
    sl->n_attn_all = sl->n_attn_trunk + (sl->mtp_loaded ? 1 : 0);
    sl->lookup_ready = 0;
    sl->lookup_keys = NULL;
    sl->lookup_ends = NULL;
    sl->spec_ctrl = primary->spec_ctrl;
    sl->spec_ctrl_ready = primary->spec_ctrl_ready;
    sl->d_mtp_h_nextn = 0;
    sl->d_mtp_pend_h = 0;
    /* Transient verify ring & rank-1 log are shared with primary (flushed before slot switch) */
    sl->live_tokens = NULL;
    sl->h_batch_pos = NULL;
    sl->h_batch_ple_prev = NULL;
    sl->h_batch_ple_rows = NULL;
    sl->h_logits = NULL;
    sl->d_logits = 0;
    sl->d_gdn_state = 0;
    sl->d_gdn_conv_hist = 0;
    sl->d_ple_conv_hist = 0;
    sl->d_cell_pos3d = 0;
    sl->d_mtp_cell_pos3d = 0;
    sl->active_snaps = 0;
    sl->prefix_g1_used_bytes = 0;
    sl->prefix_g2_used_bytes = 0;
    sl->prefix_copy_stream = NULL;
    sl->prefix_copy_ev = NULL;
    sl->prefill_progress_cb = NULL;
    sl->prefill_progress_ctx = NULL;
    memset(sl->snaps, 0, sizeof(sl->snaps));
    memset(sl->d_kv_k, 0, sizeof(sl->d_kv_k));
    memset(sl->d_kv_v, 0, sizeof(sl->d_kv_v));
    memset(sl->d_idx_k_raw, 0, sizeof(sl->d_idx_k_raw));
    memset(sl->d_idx_k_pool, 0, sizeof(sl->d_idx_k_pool));

    const Qwen4GGUFHParams *hp = &sl->gguf.hp;
    int init_cap = sl->max_ctx < 4096 ? sl->max_ctx : 4096;
    if (init_cap < 256) init_cap = sl->max_ctx;
    sl->kv_cap = init_cap;

    size_t kv_u16 = (size_t)hp->n_head_kv * q4_kv_head_u16s(sl->kv_mode, (int)hp->key_length);
    size_t idx_dim = (size_t)hp->indexer_key_length;
    size_t kv_cnt = (size_t)(init_cap + Q4_KV_SLACK) * kv_u16;
    size_t ir_cnt = (size_t)(init_cap + Q4_KV_SLACK) * idx_dim;
    size_t ip_cnt = (size_t)((init_cap + Q4_KV_SLACK) / 4 + 4) * idx_dim;
    size_t cp_cnt = (size_t)(init_cap + Q4_KV_SLACK) * 3ULL;
    size_t gdn_st_elems = (size_t)sl->n_recr_trunk * (size_t)hp->ssm_dt_rank *
                          (size_t)hp->ssm_state_size * (size_t)hp->ssm_state_size;
    size_t gdn_st_b = gdn_st_elems * (sl->gdn_use_bf16 ? sizeof(uint16_t) : sizeof(float));
    size_t lg_b = (size_t)Q4_VERIFY_SLOTS * (size_t)hp->n_vocab * sizeof(float);

    sl->live_tokens = (int32_t *)calloc((size_t)(sl->max_ctx + Q4_MAX_BATCH), sizeof(int32_t));
    if (!sl->live_tokens ||
        pc_host_alloc(lg_b, (void **)&sl->h_logits) != PC_OK ||
        pc_alloc(lg_b, &sl->d_logits) != PC_OK ||
        (gdn_st_b > 0 && pc_alloc(gdn_st_b, &sl->d_gdn_state) != PC_OK) ||
        (sl->n_recr_trunk > 0 && pc_alloc((size_t)sl->n_recr_trunk * 8192ULL * 3ULL * 4ULL, &sl->d_gdn_conv_hist) != PC_OK) ||
        (hp->n_ple > 0 && pc_alloc((size_t)hp->hc_dim * 9ULL * 4ULL, &sl->d_ple_conv_hist) != PC_OK) ||
        (sl->mtp_loaded && pc_alloc((size_t)hp->hc_dim * sizeof(float), &sl->d_mtp_h_nextn) != PC_OK) ||
        (sl->mtp_loaded && pc_alloc((size_t)Q4_MTP_PEND_CAP * (size_t)hp->hc_dim * sizeof(float), &sl->d_mtp_pend_h) != PC_OK) ||
        pc_alloc(cp_cnt * sizeof(int32_t), &sl->d_cell_pos3d) != PC_OK ||
        pc_alloc(cp_cnt * sizeof(int32_t), &sl->d_mtp_cell_pos3d) != PC_OK) {
        if (err && err_bytes) snprintf(err, err_bytes, "CUDA slot state alloc failed: %s", pc_log());
        qwen4_session_close(sl);
        return -1;
    }
    for (int a = 0; a < sl->n_attn_all; a++) {
        if (pc_alloc(kv_cnt * sizeof(uint16_t), &sl->d_kv_k[a]) != PC_OK ||
            pc_alloc(kv_cnt * sizeof(uint16_t), &sl->d_kv_v[a]) != PC_OK ||
            pc_alloc(ir_cnt * sizeof(uint16_t), &sl->d_idx_k_raw[a]) != PC_OK ||
            pc_alloc(ip_cnt * sizeof(uint16_t), &sl->d_idx_k_pool[a]) != PC_OK) {
            if (err && err_bytes) snprintf(err, err_bytes, "CUDA slot QSA KV alloc failed at %d: %s", a, pc_log());
            qwen4_session_close(sl);
            return -1;
        }
    }
    qwen4_session_reset(sl);
    *out_slot = sl;
    return 0;
}

int qwen4_session_fork_state(Qwen4Session *dst, const Qwen4Session *src) {
    if (!dst || !src || src->pos < 0 || src->pos > dst->max_ctx) return -1;
    if (q4_flush_gdn_rank1((Qwen4Session *)src) != 0) return -1;
    if (src->mtp_pend_a > 0 && q4_flush_mtp_pending((Qwen4Session *)src) != 0) return -1;
    if (q4_ensure_kv_capacity(dst, src->pos) != 0) return -1;
    qwen4_session_reset(dst);
    if (src->pos == 0) return 0;

    const Qwen4GGUFHParams *hp = &src->gguf.hp;
    int64_t gdn_st_elems = (int64_t)src->n_recr_trunk * hp->ssm_dt_rank * hp->ssm_state_size * hp->ssm_state_size;
    int64_t gdn_ch_elems = (int64_t)src->n_recr_trunk * 8192LL * 3LL;
    int64_t ple_ch_elems = (int64_t)hp->hc_dim * 9LL;
    if (gdn_st_elems > 0) {
        if (src->gdn_use_bf16) {
            PcArg a0[5] = { a_int(gdn_st_elems), a_int(0), a_int(0), a_view(src->d_gdn_state, 0, gdn_st_elems), a_view(dst->d_gdn_state, 0, gdn_st_elems) };
            if (q4_call(dst, Q4K_COPY_U16, gdn_st_elems, 5, a0)) return -1;
        } else {
            PcArg a0[5] = { a_int(gdn_st_elems), a_int(0), a_int(0), a_view(src->d_gdn_state, 0, gdn_st_elems), a_view(dst->d_gdn_state, 0, gdn_st_elems) };
            if (q4_call(dst, Q4K_COPY_F32, gdn_st_elems, 5, a0)) return -1;
        }
    }
    if (gdn_ch_elems > 0) {
        PcArg a1[5] = { a_int(gdn_ch_elems), a_int(0), a_int(0), a_view(src->d_gdn_conv_hist, 0, gdn_ch_elems), a_view(dst->d_gdn_conv_hist, 0, gdn_ch_elems) };
        if (q4_call(dst, Q4K_COPY_F32, gdn_ch_elems, 5, a1)) return -1;
    }
    if (ple_ch_elems > 0 && src->d_ple_conv_hist && dst->d_ple_conv_hist) {
        PcArg a2[5] = { a_int(ple_ch_elems), a_int(0), a_int(0), a_view(src->d_ple_conv_hist, 0, ple_ch_elems), a_view(dst->d_ple_conv_hist, 0, ple_ch_elems) };
        if (q4_call(dst, Q4K_COPY_F32, ple_ch_elems, 5, a2)) return -1;
    }
    int64_t cp_pos = (int64_t)src->pos * 3LL;
    PcArg acp[5] = { a_int(cp_pos), a_int(0), a_int(0), a_view(src->d_cell_pos3d, 0, cp_pos), a_view(dst->d_cell_pos3d, 0, cp_pos) };
    if (q4_call(dst, Q4K_COPY_S32, cp_pos, 5, acp)) return -1;

    int64_t kv_u16 = hp->n_head_kv * (int64_t)q4_kv_head_u16s(src->kv_mode, (int)hp->key_length);
    int64_t idx_dim = hp->indexer_key_length;
    int64_t cp_kv = (int64_t)src->pos * kv_u16;
    int64_t cp_ir = (int64_t)src->pos * idx_dim;
    int64_t cp_ip = (int64_t)((src->pos + 3) / 4) * idx_dim;
    for (int a = 0; a < dst->n_attn_trunk; a++) {
        PcArg ak[5] = { a_int(cp_kv), a_int(0), a_int(0), a_view(src->d_kv_k[a], 0, cp_kv), a_view(dst->d_kv_k[a], 0, cp_kv) };
        PcArg av[5] = { a_int(cp_kv), a_int(0), a_int(0), a_view(src->d_kv_v[a], 0, cp_kv), a_view(dst->d_kv_v[a], 0, cp_kv) };
        PcArg ar[5] = { a_int(cp_ir), a_int(0), a_int(0), a_view(src->d_idx_k_raw[a], 0, cp_ir), a_view(dst->d_idx_k_raw[a], 0, cp_ir) };
        if (q4_call(dst, Q4K_COPY_U16, cp_kv, 5, ak) ||
            q4_call(dst, Q4K_COPY_U16, cp_kv, 5, av) ||
            q4_call(dst, Q4K_COPY_U16, cp_ir, 5, ar)) return -1;
        if (cp_ip > 0) {
            PcArg ap[5] = { a_int(cp_ip), a_int(0), a_int(0), a_view(src->d_idx_k_pool[a], 0, cp_ip), a_view(dst->d_idx_k_pool[a], 0, cp_ip) };
            if (q4_call(dst, Q4K_COPY_U16, cp_ip, 5, ap)) return -1;
        }
    }
    if (dst->mtp_loaded && src->mtp_loaded && src->d_mtp_h_nextn && dst->d_mtp_h_nextn &&
        src->mtp_pos == src->pos - 1 && src->pos > 0) {
        int ma = dst->n_attn_trunk;
        int64_t m_kv = (int64_t)src->mtp_pos * kv_u16;
        int64_t m_ir = (int64_t)src->mtp_pos * idx_dim;
        int64_t m_ip = (int64_t)((src->mtp_pos + 3) / 4) * idx_dim;
        int64_t m_cp = (int64_t)src->mtp_pos * 3LL;
        PcArg amh[5] = { a_int(hp->hc_dim), a_int(0), a_int(0), a_view(src->d_mtp_h_nextn, 0, hp->hc_dim), a_view(dst->d_mtp_h_nextn, 0, hp->hc_dim) };
        if (q4_call(dst, Q4K_COPY_F32, hp->hc_dim, 5, amh)) return -1;
        if (m_cp > 0 && src->d_mtp_cell_pos3d && dst->d_mtp_cell_pos3d) {
            PcArg amp[5] = { a_int(m_cp), a_int(0), a_int(0), a_view(src->d_mtp_cell_pos3d, 0, m_cp), a_view(dst->d_mtp_cell_pos3d, 0, m_cp) };
            if (q4_call(dst, Q4K_COPY_S32, m_cp, 5, amp)) return -1;
        }
        if (m_kv > 0 && ma < dst->n_attn_all && ma < src->n_attn_all) {
            PcArg ak[5] = { a_int(m_kv), a_int(0), a_int(0), a_view(src->d_kv_k[ma], 0, m_kv), a_view(dst->d_kv_k[ma], 0, m_kv) };
            PcArg av[5] = { a_int(m_kv), a_int(0), a_int(0), a_view(src->d_kv_v[ma], 0, m_kv), a_view(dst->d_kv_v[ma], 0, m_kv) };
            PcArg ar[5] = { a_int(m_ir), a_int(0), a_int(0), a_view(src->d_idx_k_raw[ma], 0, m_ir), a_view(dst->d_idx_k_raw[ma], 0, m_ir) };
            if (q4_call(dst, Q4K_COPY_U16, m_kv, 5, ak) ||
                q4_call(dst, Q4K_COPY_U16, m_kv, 5, av) ||
                q4_call(dst, Q4K_COPY_U16, m_ir, 5, ar)) return -1;
            if (m_ip > 0) {
                PcArg ap[5] = { a_int(m_ip), a_int(0), a_int(0), a_view(src->d_idx_k_pool[ma], 0, m_ip), a_view(dst->d_idx_k_pool[ma], 0, m_ip) };
                if (q4_call(dst, Q4K_COPY_U16, m_ip, 5, ap)) return -1;
            }
        }
        dst->mtp_pos       = src->mtp_pos;
        dst->mtp_mrope_pos = src->mtp_mrope_pos;
    }
    if (pc_sync_stream(dst->stream) != PC_OK) return -1;
    if (src->live_tokens && dst->live_tokens) {
        memcpy(dst->live_tokens, src->live_tokens, (size_t)src->pos * sizeof(int32_t));
    }
    dst->live_len = src->pos;
    dst->pos = src->pos;
    dst->mrope_pos = src->mrope_pos;
    memcpy(dst->ple_prev, src->ple_prev, sizeof(dst->ple_prev));
    dst->live_salt_id = src->live_salt_id;
    dst->cur_salt_id = src->cur_salt_id;
    return 0;
}

static int q4_run_ple_slots(Qwen4Session *s, const Q4CudaLayer *L, Qwen4Session **slots, int n_slots,
                            PcBuffer d_res_in, PcBuffer d_res_out) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;

    if (q4_launch_mm(s, &L->ple_key, s->d_ple_emb, 0, s->d_ple_key_raw, 0, n_slots, 1.0f, 0)) return 1;
    if (q4_launch_mm(s, &L->ple_value, s->d_ple_emb, 0, s->d_ple_val, 0, n_slots, 1.0f, 0)) return 1;

    PcArg akn[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(s->d_ple_key_raw, 0, (int64_t)n_slots * hc_dim),
        a_view(L->ple_norm_key, 0, hc_dim),
        a_view(s->d_ple_key_norm, 0, (int64_t)n_slots * hc_dim)
    };
    PcArg aqn[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(d_res_in, 0, (int64_t)n_slots * hc_dim),
        a_view(L->ple_norm_query, 0, hc_dim),
        a_view(s->d_ple_q_norm, 0, (int64_t)n_slots * hc_dim)
    };
    if (q4_call(s, Q4K_HC_NORM, (int64_t)n_slots * hc, 6, akn)) return 1;
    if (q4_call(s, Q4K_HC_NORM, (int64_t)n_slots * hc, 6, aqn)) return 1;

    PcArg agate[6] = {
        a_int(n_embd), a_int(hc),
        a_view(s->d_ple_key_norm, 0, (int64_t)n_slots * hc_dim),
        a_view(s->d_ple_q_norm, 0, (int64_t)n_slots * hc_dim),
        a_view(s->d_ple_val, 0, (int64_t)n_slots * n_embd),
        a_view(s->d_ple_gated, 0, (int64_t)n_slots * hc_dim)
    };
    if (q4_call(s, Q4K_PLE_GATE, (int64_t)n_slots * hc, 6, agate)) return 1;

    PcArg acn[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(s->d_ple_gated, 0, (int64_t)n_slots * hc_dim),
        a_view(L->ple_norm_conv, 0, hc_dim),
        a_view(s->d_ple_conv_in, 0, (int64_t)n_slots * hc_dim)
    };
    if (q4_call(s, Q4K_HC_NORM, (int64_t)n_slots * hc, 6, acn)) return 1;

    if (q4_rc03_can_batch_slots(s, slots, n_slots, 0)) {
        return q4_rc03_ple_conv_slots(s, L, n_slots, d_res_in, d_res_out);
    }
    int par_k = q4_fork_slots(s, n_slots);
    for (int j = 0; j < n_slots; j++) {
        if (par_k > 0) s->active_stream = s->slot_streams[j % par_k];
        uint64_t h_off = (uint64_t)j * (uint64_t)hc_dim * sizeof(float);
        PcArg aconv[12] = {
            a_int(hc_dim), a_int(1), a_int(0), a_int(0),
            a_view(s->d_parent_slots, 0, 16),
            a_view(s->d_ple_conv_in, h_off, hc_dim),
            a_view(L->ple_conv1d, 0, hc_dim * 4),
            a_view(slots[j]->d_ple_conv_hist, 0, hc_dim * 9),
            a_view(slots[j]->d_ple_conv_hist, 0, hc_dim * 9),
            a_view(d_res_in, h_off, hc_dim),
            a_view(s->d_ple_gated, h_off, hc_dim),
            a_view(d_res_out, h_off, hc_dim)
        };
        if (q4_call(s, Q4K_PLE_CONV_RESIDUAL, hc_dim, 12, aconv)) {
            s->active_stream = s->stream;
            return 1;
        }
    }
    if (par_k > 0 && q4_join_slots(s, par_k)) return 1;
    return 0;
}

static int q4_run_gdn_slots(Qwen4Session *s, const Q4CudaLayer *L, Qwen4Session **slots, int n_slots,
                            PcBuffer d_cur_in, PcBuffer d_out, PcBuffer d_inj, PcBuffer d_res_hc,
                            int *out_did_gr_write) {
    if (out_did_gr_write) *out_did_gr_write = 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;
    int64_t n_kh = hp->ssm_group_count;
    int64_t n_vh = hp->ssm_dt_rank;
    int64_t hd   = hp->ssm_state_size;
    int64_t key_dim  = n_kh * hd;
    int64_t val_dim  = n_vh * hd;
    int64_t conv_dim = 2 * key_dim + val_dim;

    int qkv_merged = L->attn_qkv_gate.present;
    int64_t qkv_stride = qkv_merged ? (conv_dim + val_dim) : conv_dim;
    PcBuffer z_buf = qkv_merged ? s->d_qkv_buf : s->d_z_buf;
    int64_t z_stride = qkv_merged ? (conv_dim + val_dim) : val_dim;
    int64_t z_off    = qkv_merged ? conv_dim : 0;

    int ba_merged = L->ssm_beta_alpha.present;
    int64_t ba_stride = ba_merged ? (2 * n_vh) : n_vh;
    int64_t alpha_off = ba_merged ? n_vh : 0;

    int il_gdn = (int)(L - s->layers);
    if (qkv_merged) {
        if (q4_launch_mm(s, &L->attn_qkv_gate, d_cur_in, 0, s->d_qkv_buf, 0, n_slots, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s)) {
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_GDN_QKV, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_slots, (int)n_embd, (int)conv_dim, (int)qkv_stride, 0, 0, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_ATTN_GATE, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_slots, (int)n_embd, (int)val_dim, (int)qkv_stride, (int)conv_dim, 0, 1.0f)) return 1;
        }
    } else {
        if (q4_launch_mm(s, &L->attn_qkv, d_cur_in, 0, s->d_qkv_buf, 0, n_slots, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s)) {
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_GDN_QKV, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_slots, (int)n_embd, (int)conv_dim, (int)conv_dim, 0, 0, 1.0f)) return 1;
        }
        if (q4_launch_mm(s, &L->attn_gate, d_cur_in, 0, s->d_z_buf, 0, n_slots, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s)) {
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_ATTN_GATE, d_cur_in, 0, s->d_z_buf, 0,
                                    n_slots, (int)n_embd, (int)val_dim, (int)val_dim, 0, 0, 1.0f)) return 1;
        }
    }
    if (ba_merged) {
        if (q4_launch_mm(s, &L->ssm_beta_alpha, d_cur_in, 0, s->d_ba_buf, 0, n_slots, 1.0f, 0)) return 1;
    } else {
        if (q4_launch_mm(s, &L->ssm_beta, d_cur_in, 0, s->d_ba_buf, 0, n_slots, 1.0f, 0)) return 1;
        if (q4_launch_mm(s, &L->ssm_alpha, d_cur_in, 0, s->d_alpha_buf, 0, n_slots, 1.0f, 0)) return 1;
    }

    int rs = L->recr_slot;
    uint64_t ch_elems = (uint64_t)conv_dim * 3ULL;
    uint64_t st_elems = (uint64_t)n_vh * (uint64_t)hd * (uint64_t)hd;
    size_t st_elem_b = s->gdn_use_bf16 ? sizeof(uint16_t) : sizeof(float);

    int did_fuse_gdn_ng = 0;
    if (q4_rc03_can_batch_slots(s, slots, n_slots, 0)) {
        int ssm_native = ((s->use_sm90_fp8 && L->ssm_out.is_fp8) ||
                          (s->use_sm120_nvfp4 && (L->ssm_out.is_mxfp8 || L->ssm_out.is_nvfp4))) ? 1 : 0;
        int want_ng = (ssm_native && ba_merged && s->gdn_use_bf16 && z_stride >= 4096 &&
                       hp->ssm_state_size == 128 && fabsf(hp->rms_eps - 1e-6f) < 1e-9f) ? 1 : 0;
        if (q4_rc03_gdn_slots(s, L, n_slots, qkv_stride, conv_dim, ba_stride, alpha_off, ba_merged,
                              want_ng, z_buf, z_stride, z_off)) return 1;
        did_fuse_gdn_ng = want_ng;
    } else {
    int par_k = q4_fork_slots(s, n_slots);
    for (int j = 0; j < n_slots; j++) {
        if (par_k > 0) s->active_stream = s->slot_streams[j % par_k];
        Qwen4Session *sj = slots[j];
        PcBuffer d_hist = sj->d_gdn_conv_hist + (uint64_t)rs * ch_elems * sizeof(float);
        PcBuffer d_state = sj->d_gdn_state + (uint64_t)rs * st_elems * (uint64_t)st_elem_b;
        uint64_t qkv_boff = (uint64_t)j * (uint64_t)qkv_stride * sizeof(float);
        uint64_t c_boff   = (uint64_t)j * (uint64_t)conv_dim * sizeof(float);
        uint64_t b_boff   = (uint64_t)j * (uint64_t)ba_stride * sizeof(float);
        uint64_t a_boff   = (uint64_t)j * (uint64_t)n_vh * sizeof(float);
        uint64_t o_boff   = (uint64_t)j * (uint64_t)val_dim * sizeof(float);

        PcArg acl2[11] = {
            a_int(1), a_int(qkv_stride), a_int(0), a_int(0), a_f32(hp->rms_eps),
            a_view(s->d_parent_slots, 0, 16),
            a_view(s->d_qkv_buf, qkv_boff, qkv_stride),
            a_view(L->ssm_conv1d, 0, conv_dim * 4),
            a_view(d_hist, 0, (int64_t)ch_elems),
            a_view(d_hist, 0, (int64_t)ch_elems),
            a_view(s->d_conv_out, c_boff, conv_dim)
        };
        if (q4_call(s, Q4K_GDN_CONV_L2, 64, 11, acl2)) { s->active_stream = s->stream; return 1; }

        int64_t n_kh_arg = s->gdn_kv_grouped ? -n_kh : n_kh;
        PcArg astep[22] = {
            a_int(n_kh_arg), a_int(n_vh), a_int(1),
            a_int(conv_dim), a_int(ba_stride), a_int(alpha_off),
            a_int(sj->gdn_use_bf16), a_int(0), a_int(0), a_int(0),
            a_view(s->d_parent_slots, 0, 16),
            a_view(s->d_tree_masks,   0, 16),
            a_view(s->d_conv_out,  c_boff, conv_dim),
            a_view(s->d_ba_buf,    b_boff, ba_stride),
            a_view(s->d_alpha_buf, a_boff, n_vh),
            a_int(ba_merged ? 0 : 1),
            a_view(L->ssm_a,       0, n_vh),
            a_view(L->ssm_dt_bias, 0, n_vh),
            a_view(d_state,        0, sj->gdn_use_bf16 ? (int64_t)st_elems : 1),
            a_view(d_state,        0, sj->gdn_use_bf16 ? 1 : (int64_t)st_elems),
            a_view(s->d_gdn_raw_ho,0, 1),
            a_view(s->d_gdn_raw_ho,o_boff, val_dim)
        };
        if (q4_call(s, Q4K_GDN_STEP_T, n_vh * 8, 22, astep)) { s->active_stream = s->stream; return 1; }
    }
    if (par_k > 0 && q4_join_slots(s, par_k)) return 1;
    }

    int64_t total_heads = (int64_t)n_slots * n_vh;
    int64_t out_blks    = (int64_t)n_slots * (val_dim >> 5);
    if (s->d_gdn_out == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
    if (s->d_gdn_out == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
    if (s->d_gdn_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_gdn_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->d_gdn_out == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;
    if (!did_fuse_gdn_ng) {
        PcArg anorm[12] = {
            a_int(total_heads), a_int(z_stride), a_int(z_off), a_int(val_dim),
            a_int(1), a_f32(hp->rms_eps),
            a_view(s->d_gdn_raw_ho, 0, (int64_t)n_slots * val_dim),
            a_view(z_buf,           0, (int64_t)n_slots * z_stride),
            a_view(L->ssm_norm,     0, hd),
            a_view(s->d_gdn_out,    0, (int64_t)n_slots * val_dim),
            a_view(s->d_x_q8_qs,    0, out_blks * 8),
            a_view(s->d_x_q8_dm,    0, out_blks)
        };
        if (q4_call(s, Q4K_GDN_RMSNORM_GATE_Q8, (total_heads + 3) / 4, 12, anorm)) return 1;
        s->x_q8_ready_buf  = s->d_gdn_out;
        s->x_q8_ready_off  = 0;
        s->x_q8_ready_ntok = n_slots;
        s->x_q8_ready_cols = val_dim;
    }

    if (d_res_hc && d_inj && out_did_gr_write && n_slots <= 8 && hc == 4 &&
        L->ssm_out.rows == n_embd && !q4_sgmv_hooks_active(s) && !find_cuda_2d_lora_bind(s, &L->ssm_out) &&
        s->cur_gate_ctrl == s->d_always_one &&
        ((L->ssm_out.qtype == QWEN4_GGML_Q4_S4 && L->ssm_out.dev && (L->ssm_out.cols & 255) == 0) ||
         (L->ssm_out.is_q8s == 1 && (L->ssm_out.cols & 511) == 0 && !(s->use_sm90_fp8 && L->ssm_out.is_fp8)))) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, s->d_gdn_out, 0, L->ssm_out.cols, n_slots, &x_blk_base) == 0) {
            int64_t sb = (int64_t)n_slots * (L->ssm_out.cols >> 5);
            if (L->ssm_out.is_q8s == 1) {
                PcArg agr8[10] = {
                    a_int(L->ssm_out.rows), a_int(L->ssm_out.cols), a_int(n_slots), a_int(L->ssm_out.q8s_blk_off),
                    a_view(s->d_hc_q8s_qs, 0, s->hc_q8s_blocks * 8),
                    a_view(s->d_hc_q8s_ds, 0, s->hc_q8s_blocks),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)n_slots * hc),
                    a_view(d_res_hc, 0, (int64_t)n_slots * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q8S_GR_WRITE, (L->ssm_out.rows + 3) / 4, 10, agr8)) return 1;
            } else {
                PcArg agr[8] = {
                    a_int(L->ssm_out.rows), a_int(L->ssm_out.cols), a_int(n_slots),
                    a_view(L->ssm_out.dev, 0, (int64_t)(L->ssm_out.nbytes / 4)),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)n_slots * hc),
                    a_view(d_res_hc, 0, (int64_t)n_slots * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q4S4_GR_WRITE, (L->ssm_out.rows + 7) / 8, 8, agr)) return 1;
            }
            *out_did_gr_write = 1;
            return 0;
        }
    }
    if (q4_launch_mm(s, &L->ssm_out, s->d_gdn_out, 0, d_out, 0, n_slots, 1.0f, 0)) return 1;
    if (q4_sgmv_hooks_active(s)) {
        if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_GDN_OUT, s->d_gdn_out, 0, d_out, 0,
                                n_slots, (int)val_dim, (int)n_embd, (int)n_embd, 0, 0, 1.0f)) return 1;
    }
    return 0;
}

static int q4_run_qsa_slots(Qwen4Session *s, const Q4CudaLayer *L, int il,
                            Qwen4Session **slots, int n_slots,
                            int dyn_graph_mode, uint64_t sparse_lo, uint64_t sparse_hi, int graph_btiles,
                            PcBuffer d_cur_in, PcBuffer d_out,
                            PcBuffer d_inj, PcBuffer d_res_hc, int *out_did_gr_write) {
    if (out_did_gr_write) *out_did_gr_write = 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd    = hp->n_embd;
    int64_t hc        = hp->hc_count;
    int64_t hc_dim    = hp->hc_dim;
    int64_t n_head    = hp->n_head;
    int64_t n_head_kv = hp->n_head_kv;
    int64_t hd        = hp->key_length;
    int64_t rope_dim  = hp->rope_dim;
    int64_t s1        = hp->rope_sections[1];
    int64_t s2        = hp->rope_sections[2];
    int64_t idx_heads = hp->indexer_head_count;
    int64_t idx_dim   = hp->indexer_key_length;
    int64_t q_gate_dim = n_head * 2 * hd;
    int64_t kv_dim     = n_head_kv * hd;

    int qkv_merged = L->attn_qkv.present;
    int64_t q_stride = qkv_merged ? (q_gate_dim + 2 * kv_dim) : q_gate_dim;
    int64_t k_stride = qkv_merged ? q_stride : kv_dim;
    int64_t k_off    = qkv_merged ? q_gate_dim : 0;
    int64_t v_stride = qkv_merged ? q_stride : kv_dim;
    int64_t v_off    = qkv_merged ? (q_gate_dim + kv_dim) : 0;
    PcBuffer k_src   = qkv_merged ? s->d_qkv_buf : s->d_attn_k_in;
    PcBuffer v_src   = qkv_merged ? s->d_qkv_buf : s->d_attn_v_in;

    int as = L->attn_slot;
    int compress_ratio = (int)hp->compress_ratios[il];
    int max_keep_blocks = (int)(hp->indexer_top_k / 4);

    if (qkv_merged) {
        if (q4_launch_mm(s, &L->attn_qkv, d_cur_in, 0, s->d_qkv_buf, 0, n_slots, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_Q, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_slots, (int)n_embd, (int)q_gate_dim, (int)q_stride, 0, 0, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_K, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_slots, (int)n_embd, (int)kv_dim, (int)q_stride, (int)k_off, 0, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_V, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_slots, (int)n_embd, (int)kv_dim, (int)q_stride, (int)v_off, 0, 1.0f)) return 1;
        }
    } else if (n_slots <= 8 && !s->has_legacy_lora_binds &&
               L->attn_q.qtype == QWEN4_GGML_Q4_S4 && L->attn_k.qtype == QWEN4_GGML_Q4_S4 &&
               L->attn_v.qtype == QWEN4_GGML_Q4_S4 &&
               L->attn_q.rows == q_gate_dim && L->attn_k.rows == kv_dim && L->attn_v.rows == kv_dim &&
               L->attn_q.cols == n_embd && (n_embd & 255) == 0) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, d_cur_in, 0, n_embd, n_slots, &x_blk_base) != 0) return 1;
        int64_t sb = (int64_t)n_slots * (n_embd >> 5);
        int64_t qkv_groups = ((q_gate_dim + 7) >> 3) + 2 * ((kv_dim + 7) >> 3);
        PcArg aqkv[12] = {
            a_int(q_gate_dim), a_int(kv_dim), a_int(n_embd), a_int(n_slots),
            a_view(L->attn_q.dev,   0, (int64_t)(L->attn_q.nbytes / 4)),
            a_view(L->attn_k.dev,   0, (int64_t)(L->attn_k.nbytes / 4)),
            a_view(L->attn_v.dev,   0, (int64_t)(L->attn_v.nbytes / 4)),
            a_view(s->d_x_q8_qs,    (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
            a_view(s->d_x_q8_dm,    (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
            a_view(s->d_qkv_buf,    0, (int64_t)n_slots * q_gate_dim),
            a_view(s->d_attn_k_in,  0, (int64_t)n_slots * kv_dim),
            a_view(s->d_attn_v_in,  0, (int64_t)n_slots * kv_dim)
        };
        if (q4_call(s, Q4K_QSA_QKV_Q4S4, qkv_groups, 12, aqkv)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_Q, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_slots, (int)n_embd, (int)q_gate_dim, (int)q_gate_dim, 0, 0, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_K, d_cur_in, 0, s->d_attn_k_in, 0,
                                    n_slots, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 0, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_V, d_cur_in, 0, s->d_attn_v_in, 0,
                                    n_slots, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 0, 1.0f)) return 1;
        }
    } else {
        if (q4_launch_mm(s, &L->attn_q, d_cur_in, 0, s->d_qkv_buf, 0, n_slots, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_Q, d_cur_in, 0, s->d_qkv_buf, 0,
                                    n_slots, (int)n_embd, (int)q_gate_dim, (int)q_gate_dim, 0, 0, 1.0f)) return 1;
        }
        if (q4_launch_mm(s, &L->attn_k, d_cur_in, 0, s->d_attn_k_in, 0, n_slots, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_K, d_cur_in, 0, s->d_attn_k_in, 0,
                                    n_slots, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 0, 1.0f)) return 1;
        }
        if (q4_launch_mm(s, &L->attn_v, d_cur_in, 0, s->d_attn_v_in, 0, n_slots, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_V, d_cur_in, 0, s->d_attn_v_in, 0,
                                    n_slots, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 0, 1.0f)) return 1;
        }
    }

    int any_sparse = 0;
    for (int j = 0; j < n_slots; j++) {
        int fd_j = (slots[j]->disable_qsa || compress_ratio <= 1) ? 1 : 0;
        int sp_bit = (j < 64) ? (int)((sparse_lo >> (unsigned)j) & 1ULL)
                              : (int)((sparse_hi >> (unsigned)(j - 64)) & 1ULL);
        int ns_j = (!fd_j && L->indexer_q_proj.present &&
                    (dyn_graph_mode ? sp_bit : (((slots[j]->pos + 1) / 4) > max_keep_blocks))) ? 1 : 0;
        if (ns_j) any_sparse = 1;
    }
    if (L->indexer_k_proj.present) {
        if (q4_launch_mm(s, &L->indexer_k_proj, d_cur_in, 0, s->d_idx_k_raw_in, 0, n_slots, 1.0f, 0)) return 1;
    }
    if (any_sparse) {
        if (q4_launch_mm(s, &L->indexer_q_proj, d_cur_in, 0, s->d_idx_q_raw, 0, n_slots, 1.0f, 0)) return 1;
    }

    if (s->d_attn_cur == s->x_bf16_ready_buf) s->x_bf16_ready_buf = 0;
    if (s->d_attn_cur == s->x_fp8_ready_buf)  s->x_fp8_ready_buf  = 0;
    if (s->d_attn_cur == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_attn_cur == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->d_attn_cur == s->x_q8_ready_buf)   s->x_q8_ready_buf   = 0;

    if (q4_rc03_can_batch_slots(s, slots, n_slots, (uint64_t)any_sparse)) {
        if (q4_rc03_qsa_slots(s, L, slots, n_slots, q_stride, k_stride, k_off, v_stride, v_off, k_src, v_src)) return 1;
    } else {
    const int n_splits = Q4_ATTN_SPLITS;
    int par_k = q4_fork_slots(s, n_slots);
    for (int j = 0; j < n_slots; j++) {
        int lane = (par_k > 0) ? (j % par_k) : 0;
        if (par_k > 0) s->active_stream = s->slot_streams[lane];
        Qwen4Session *sj = slots[j];
        int past_j = sj->pos;
        int64_t past_arg        = dyn_graph_mode ? -1LL : (int64_t)past_j;
        int64_t kv_head_u16     = (int64_t)q4_kv_head_u16s(sj->kv_mode, (int)hd);
        int64_t kv_cap_elems    = (int64_t)(sj->kv_cap + Q4_KV_SLACK) * n_head_kv * kv_head_u16;
        int64_t iraw_cap_elems  = (int64_t)(sj->kv_cap + Q4_KV_SLACK) * idx_dim;
        int64_t ipool_cap_elems = (int64_t)((sj->kv_cap + Q4_KV_SLACK) / 4 + 4) * idx_dim;
        int64_t cpos_cap_elems  = (int64_t)(sj->kv_cap + Q4_KV_SLACK) * 3;
        uint64_t pos_boff       = (uint64_t)j * 4ULL * sizeof(int32_t);
        uint64_t q_boff         = (uint64_t)j * (uint64_t)(n_head * hd) * sizeof(float);
        uint64_t scr_boff       = (uint64_t)lane * (uint64_t)s->score_stride * sizeof(float);
        uint64_t skm_boff       = (uint64_t)lane * (uint64_t)(n_head * n_splits) * sizeof(float);
        uint64_t sko_boff       = (uint64_t)lane * (uint64_t)(n_head * n_splits * hd) * sizeof(float);

        PcArg aprep[25] = {
            a_int(n_head), a_int(n_head_kv), a_int(hd), a_int(rope_dim), a_int(s1), a_int(s2),
            a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
            a_int(q_stride), a_int(k_stride), a_int(k_off), a_int(v_stride), a_int(v_off),
            a_int(past_arg), a_int(sj->kv_mode),
            a_view(s->d_qkv_buf, (uint64_t)j * (uint64_t)q_stride * sizeof(float), q_stride),
            a_view(k_src, (uint64_t)j * (uint64_t)k_stride * sizeof(float), k_stride),
            a_view(v_src, (uint64_t)j * (uint64_t)v_stride * sizeof(float), v_stride),
            a_view(L->attn_q_norm, 0, hd),
            a_view(L->attn_k_norm, 0, hd),
            a_view(s->d_pos3d, pos_boff, 4),
            a_view(s->d_attn_q, q_boff, n_head * hd),
            a_view(s->d_attn_gate, q_boff, n_head * hd),
            a_view(sj->d_kv_k[as], 0, kv_cap_elems),
            a_view(sj->d_kv_v[as], 0, kv_cap_elems)
        };
        if (q4_call(s, Q4K_ATTN_PREP_QKV, n_head + n_head_kv, 25, aprep)) { s->active_stream = s->stream; return 1; }

        int force_dense = (sj->disable_qsa || compress_ratio <= 1) ? 1 : 0;
        int sp_bit = (j < 64) ? (int)((sparse_lo >> (unsigned)j) & 1ULL)
                              : (int)((sparse_hi >> (unsigned)(j - 64)) & 1ULL);
        int need_sparse = (!force_dense && L->indexer_q_proj.present &&
                           (dyn_graph_mode ? sp_bit : (((past_j + 1) / 4) > max_keep_blocks))) ? 1 : 0;
        if (L->indexer_k_proj.present) {
            int write_pos = (as == 0) ? 1 : 0;
            PcArg astore[8] = {
                a_int(idx_dim), a_int(idx_dim), a_int(past_arg), a_int(write_pos),
                a_view(s->d_idx_k_raw_in, (uint64_t)j * (uint64_t)idx_dim * sizeof(float), idx_dim),
                a_view(s->d_pos3d, pos_boff, 4),
                a_view(sj->d_idx_k_raw[as], 0, iraw_cap_elems),
                a_view(sj->d_cell_pos3d, 0, cpos_cap_elems)
            };
            if (q4_call(s, Q4K_QSA_STORE_K, idx_dim, 8, astore)) { s->active_stream = s->stream; return 1; }
            if (dyn_graph_mode) {
                PcArg apool[12] = {
                    a_int(-1), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                    a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                    a_view(sj->d_idx_k_raw[as], 0, iraw_cap_elems),
                    a_view(L->indexer_k_norm, 0, idx_dim),
                    a_view(s->d_pos3d, pos_boff, 4),
                    a_view(sj->d_cell_pos3d, 0, cpos_cap_elems),
                    a_view(sj->d_idx_k_pool[as], 0, ipool_cap_elems)
                };
                if (q4_call(s, Q4K_QSA_POOL_BLOCKS, 1, 12, apool)) { s->active_stream = s->stream; return 1; }
            } else {
                int b0 = past_j / 4;
                int b1 = (past_j + 1) / 4;
                if (b1 > b0) {
                    PcArg apool[12] = {
                        a_int(b0), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                        a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                        a_view(sj->d_idx_k_raw[as], 0, iraw_cap_elems),
                        a_view(L->indexer_k_norm, 0, idx_dim),
                        a_view(s->d_pos3d, pos_boff, 4),
                        a_view(sj->d_cell_pos3d, 0, cpos_cap_elems),
                        a_view(sj->d_idx_k_pool[as], 0, ipool_cap_elems)
                    };
                    if (q4_call(s, Q4K_QSA_POOL_BLOCKS, b1 - b0, 12, apool)) { s->active_stream = s->stream; return 1; }
                }
            }
            if (need_sparse) {
                uint64_t iq_boff = (uint64_t)j * (uint64_t)(idx_heads * idx_dim) * sizeof(float);
                PcArg aqp[11] = {
                    a_int(idx_heads), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                    a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                    a_view(s->d_idx_q_raw, iq_boff, idx_heads * idx_dim),
                    a_view(L->indexer_q_norm, 0, idx_dim),
                    a_view(s->d_pos3d, pos_boff, 4),
                    a_view(s->d_idx_q_rot, iq_boff, idx_heads * idx_dim)
                };
                if (q4_call(s, Q4K_QSA_PREP_Q, idx_heads, 11, aqp)) { s->active_stream = s->stream; return 1; }
                int btiles = dyn_graph_mode ? graph_btiles : ((((past_j + 1) / 4) + 3) / 4);
                if (btiles < 1) btiles = 1;
                if (dyn_graph_mode) {
                    PcArg ascore[9] = {
                        a_int(btiles), a_int(s->score_stride), a_int(past_arg),
                        a_int(idx_heads), a_int(idx_dim),
                        a_view(s->d_idx_q_rot, iq_boff, idx_heads * idx_dim),
                        a_view(s->d_pos3d, pos_boff, 4),
                        a_view(sj->d_idx_k_pool[as], 0, ipool_cap_elems),
                        a_view(s->d_qsa_scores, scr_boff, s->score_stride)
                    };
                    if (q4_call(s, Q4K_QSA_SCORE_BLOCKS, btiles, 9, ascore)) { s->active_stream = s->stream; return 1; }
                } else {
                    PcArg ascore16[9] = {
                        a_int(1), a_int(btiles), a_int(s->score_stride), a_int(past_j),
                        a_int(idx_heads), a_int(idx_dim),
                        a_view(s->d_idx_q_rot, iq_boff, idx_heads * idx_dim),
                        a_view(sj->d_idx_k_pool[as], 0, ipool_cap_elems),
                        a_view(s->d_qsa_scores, scr_boff, s->score_stride)
                    };
                    if (q4_call(s, Q4K_QSA_SCORE_BLOCKS_NB16, btiles, 9, ascore16)) { s->active_stream = s->stream; return 1; }
                }
                PcArg asel[9] = {
                    a_int(past_arg), a_int(0), a_int(max_keep_blocks),
                    a_int(s->score_stride), a_int(s->sel_stride),
                    a_view(s->d_pos3d, pos_boff, 4),
                    a_view(s->d_qsa_scores, scr_boff, s->score_stride),
                    a_view(s->d_sel_indices, (uint64_t)j * (uint64_t)s->sel_stride * sizeof(int32_t), s->sel_stride),
                    a_view(s->d_sel_counts,  (uint64_t)j * sizeof(int32_t), 1)
                };
                if (q4_call(s, Q4K_QSA_SELECT_TOPK, 1, 9, asel)) { s->active_stream = s->stream; return 1; }
            }
        }

        int dense_flash = (force_dense || !need_sparse) ? 1 : 0;
        PcArg ask[20] = {
            a_int(n_head), a_int(n_head_kv), a_int(hd), a_int(n_splits), a_int(s->sel_stride),
            a_int(sj->kv_mode), a_int(dyn_graph_mode ? 0 : past_j), a_int(dyn_graph_mode ? 1 : 0),
            a_int(dense_flash), a_int(0),
            a_view(s->d_attn_q, q_boff, n_head * hd),
            a_view(sj->d_kv_k[as], 0, kv_cap_elems),
            a_view(sj->d_kv_v[as], 0, kv_cap_elems),
            a_view(s->d_pos3d, pos_boff, 4),
            a_view(s->d_sel_indices, (uint64_t)j * (uint64_t)s->sel_stride * sizeof(int32_t), s->sel_stride),
            a_view(s->d_sel_counts,  (uint64_t)j * sizeof(int32_t), 1),
            a_view(s->d_tree_masks, 0, 16),
            a_view(s->d_sk_max, skm_boff, n_head * n_splits),
            a_view(s->d_sk_sum, skm_boff, n_head * n_splits),
            a_view(s->d_sk_out, sko_boff, n_head * n_splits * hd)
        };
        if (q4_call(s, Q4K_ATTN_GQA_SK, n_head * n_splits, 20, ask)) { s->active_stream = s->stream; return 1; }

        PcArg ared[11] = {
            a_int(hd), a_int(n_splits), a_int(sj->kv_mode), a_int(0),
            a_view(s->d_sk_max, skm_boff, n_head * n_splits),
            a_view(s->d_sk_sum, skm_boff, n_head * n_splits),
            a_view(s->d_sk_out, sko_boff, n_head * n_splits * hd),
            a_view(s->d_attn_gate, q_boff, n_head * hd),
            a_view(s->d_attn_cur,  q_boff, n_head * hd),
            a_view(s->d_x_q8_qs, 0, 8),
            a_view(s->d_x_q8_dm, 0, 1)
        };
        if (q4_call(s, Q4K_ATTN_SK_REDUCE, n_head, 11, ared)) { s->active_stream = s->stream; return 1; }
    }
    if (par_k > 0 && q4_join_slots(s, par_k)) return 1;
    }

    if (d_res_hc && d_inj && out_did_gr_write && n_slots <= 8 && hc == 4 &&
        L->attn_output.rows == n_embd && !q4_sgmv_hooks_active(s) && !find_cuda_2d_lora_bind(s, &L->attn_output) &&
        s->cur_gate_ctrl == s->d_always_one &&
        ((L->attn_output.qtype == QWEN4_GGML_Q4_S4 && L->attn_output.dev && (L->attn_output.cols & 255) == 0) ||
         (L->attn_output.is_q8s == 1 && (L->attn_output.cols & 511) == 0 && !(s->use_sm90_fp8 && L->attn_output.is_fp8)))) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, s->d_attn_cur, 0, L->attn_output.cols, n_slots, &x_blk_base) == 0) {
            int64_t sb = (int64_t)n_slots * (L->attn_output.cols >> 5);
            if (L->attn_output.is_q8s == 1) {
                PcArg agr8[10] = {
                    a_int(L->attn_output.rows), a_int(L->attn_output.cols), a_int(n_slots), a_int(L->attn_output.q8s_blk_off),
                    a_view(s->d_hc_q8s_qs, 0, s->hc_q8s_blocks * 8),
                    a_view(s->d_hc_q8s_ds, 0, s->hc_q8s_blocks),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)n_slots * hc),
                    a_view(d_res_hc, 0, (int64_t)n_slots * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q8S_GR_WRITE, (L->attn_output.rows + 3) / 4, 10, agr8)) return 1;
            } else {
                PcArg agr[8] = {
                    a_int(L->attn_output.rows), a_int(L->attn_output.cols), a_int(n_slots),
                    a_view(L->attn_output.dev, 0, (int64_t)(L->attn_output.nbytes / 4)),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)n_slots * hc),
                    a_view(d_res_hc, 0, (int64_t)n_slots * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q4S4_GR_WRITE, (L->attn_output.rows + 7) / 8, 8, agr)) return 1;
            }
            *out_did_gr_write = 1;
            return 0;
        }
    }
    if (q4_launch_mm(s, &L->attn_output, s->d_attn_cur, 0, d_out, 0, n_slots, 1.0f, 0)) return 1;
    if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
        if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_OUTPUT, s->d_attn_cur, 0, d_out, 0,
                                n_slots, (int)(n_head * hd), (int)n_embd, (int)n_embd, 0, 0, 1.0f)) return 1;
    }
    return 0;
}

#define PSIONIC_QWEN4_CUDA_RC06_TBO
#include "qwen4-cuda-rc06.h"

static int q4_emit_step_slots_body(Qwen4Session *s, Qwen4Session **slots, int n_slots,
                                   int dyn_graph_mode, uint64_t sparse_lo, uint64_t sparse_hi,
                                   int graph_btiles, int enable_tbo) {
    if (enable_tbo && n_slots >= 32 && s->tbo_stream_b && s->tbo_ev_a && s->tbo_ev_b &&
        q4_rc03_can_batch_slots(s, slots, n_slots, sparse_lo | sparse_hi) &&
        !q4_sgmv_hooks_active(s) && !s->has_legacy_lora_binds) {
        return q4_emit_step_slots_tbo(s, slots, n_slots);
    }
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;
    int64_t vocab  = hp->n_vocab;

    s->pend_moe_comb.active = 0;
    s->ring_hc_written      = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    s->cur_gate_ctrl        = s->d_always_one;
    s->trunk_has_tree       = 0;
    s->capture_debug_qsa    = 0;

    int64_t emb_items = (int64_t)n_slots * (n_embd / 8);
    PcArg aemb[13] = {
        a_int(n_slots), a_int((int64_t)s->tok_embd.qtype), a_int(n_embd), a_int(hc),
        a_int(s->tok_embd.row_bytes), a_int(0),
        a_view(s->d_tok_ids, 0, n_slots),
        a_view(s->d_has_mask, 0, n_slots),
        a_view(s->d_overrides, 0, (int64_t)n_slots * n_embd),
        a_view(s->tok_embd.dev, 0, s->tok_embd.u16_count),
        a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_inp_embd, 0, (int64_t)n_slots * n_embd),
        a_view(s->d_res_a, 0, (int64_t)n_slots * hc_dim)
    };
    if (q4_call(s, Q4K_EMBED_HC_INIT, emb_items, 13, aemb)) return -1;
    if (hp->n_ple > 0 && hp->ple_layer >= 0 && s->ple_table_gpu.present && s->ple_table_gpu.dev) {
        if (q4_emit_gpu_ple_gather(s, n_slots)) return -1;
    }

    PcBuffer res_cur = s->d_res_a;
    PcBuffer res_alt = s->d_res_b;
    for (int il = 0; il < (int)hp->n_layer; il++) {
        const Q4CudaLayer *L = &s->layers[il];
        int next_is_ple = (il + 1 < (int)hp->n_layer && s->layers[il + 1].is_ple) ? 1 : 0;
        if (L->is_ple) {
            if (s->pend_moe_comb.active && q4_flush_pending_moe_combine(s)) return -1;
            if (q4_run_ple_slots(s, L, slots, n_slots, res_cur, res_alt)) return -1;
            PcBuffer sw = res_cur; res_cur = res_alt; res_alt = sw;
        }
        if (q4_run_hc_sublayer(s, n_slots, 0, 0, 0, &res_cur, &res_alt,
                               L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject,
                               &L->hc_attn_up, 1, s->d_cur, s->d_hc_inject)) return -1;
        int did_gr = 0;
        if (L->is_recurrent) {
            if (q4_run_gdn_slots(s, L, slots, n_slots, s->d_cur, s->d_sub_out, s->d_hc_inject, res_cur, &did_gr)) return -1;
        } else {
            if (q4_run_qsa_slots(s, L, il, slots, n_slots, dyn_graph_mode, sparse_lo, sparse_hi, graph_btiles,
                                 s->d_cur, s->d_sub_out, s->d_hc_inject, res_cur, &did_gr)) return -1;
        }
        if (q4_run_hc_sublayer(s, n_slots, did_gr ? 0 : 1, s->d_hc_inject, s->d_sub_out, &res_cur, &res_alt,
                               L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject,
                               &L->hc_ffn_up, 1, s->d_cur, s->d_hc_inject_b)) return -1;
        int defer_comb = (!next_is_ple && n_slots <= 8) ? 1 : 0;
        if (q4_run_moe_layer_hc(s, NULL, L, il, n_slots, defer_comb, 0,
                                s->d_cur, s->d_hc_inject_b, &res_cur, &res_alt)) return -1;
    }

    if (q4_run_hc_sublayer(s, n_slots, 0, 0, 0, &res_cur, &res_alt, s->output_hc_norm,
                           NULL, &s->output_hc_down, NULL, &s->output_hc_up,
                           0, s->d_cur, s->d_hc_inject)) return -1;

    /* Single Tensor-Core LM-head GEMM across all n_slots <= 96 (primary s->d_logits holds 96 rows!) */
    if (!s->is_slot_clone) {
        if (q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, 0, n_slots, 1.0f, 0)) return -1;
        if (n_slots > 1 && (vocab & 3) == 0 && q4_rc03_can_batch_slots(s, slots, n_slots, sparse_lo | sparse_hi)) {
            uint64_t lg_boff = (uint64_t)(102 * Q4_RC03_STRIDE) * sizeof(uint64_t);
            PcArg acp[5] = {
                a_int(vocab), a_int(0), a_int(-n_slots),
                a_view(s->d_logits, 0, (int64_t)n_slots * vocab),
                a_view(s->d_slot_ptrs, lg_boff, (int64_t)n_slots * 2LL)
            };
            if (q4_call(s, Q4K_COPY_F32, (int64_t)(n_slots - 1) * (vocab >> 2), 5, acp)) return -1;
        } else {
            for (int j = 1; j < n_slots; j++) {
                PcArg acp[5] = {
                    a_int(vocab), a_int((int64_t)j * vocab), a_int(0),
                    a_view(s->d_logits, 0, (int64_t)n_slots * vocab),
                    a_view(slots[j]->d_logits, 0, vocab)
                };
                if (q4_call(s, Q4K_COPY_F32, vocab, 5, acp)) return -1;
            }
        }
    } else {
        for (int j0 = ((n_slots - 1) / Q4_VERIFY_SLOTS) * Q4_VERIFY_SLOTS; j0 >= 0; j0 -= Q4_VERIFY_SLOTS) {
            int chunk = n_slots - j0;
            if (chunk > Q4_VERIFY_SLOTS) chunk = Q4_VERIFY_SLOTS;
            uint64_t x_off = (uint64_t)j0 * (uint64_t)n_embd * sizeof(float);
            if (q4_launch_mm(s, &s->output, s->d_cur, x_off, s->d_logits, 0, chunk, 1.0f, 0)) return -1;
            int c_start = (j0 == 0) ? 1 : 0;
            for (int c = c_start; c < chunk; c++) {
                PcArg acp[5] = {
                    a_int(vocab), a_int((int64_t)c * vocab), a_int(0),
                    a_view(s->d_logits, 0, (int64_t)chunk * vocab),
                    a_view(slots[j0 + c]->d_logits, 0, vocab)
                };
                if (q4_call(s, Q4K_COPY_F32, vocab, 5, acp)) return -1;
            }
        }
    }

    s->pend_moe_comb.active = 0;
    s->ring_hc_written      = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    s->cur_gate_ctrl        = s->d_always_one;
    s->active_stream        = s->stream;
    return 0;
}

int qwen4_step_slots_ex(Qwen4Session **slots, const int32_t *tokens, int n_slots, int enable_tbo) {
    if (!slots || !tokens || n_slots < 1 || n_slots > Q4_MAX_BATCH_SLOTS) return -1;
    if (n_slots == 1) return qwen4_step(slots[0], tokens[0], 1);

    Qwen4Session *s = slots[0];
    if (!s) return -1;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t vocab  = hp->n_vocab;
    int max_keep_blocks = (int)(hp->indexer_top_k / 4);
    if (enable_tbo < 0) {
        static int env_tbo = -2;
        if (env_tbo == -2) {
            const char *et = getenv("QWEN4_TBO");
            env_tbo = !et ? -1 : (atoi(et) != 0 ? 1 : 0);
        }
        if (env_tbo == 1) enable_tbo = (n_slots >= 32) ? 1 : 0;
        else if (env_tbo == 0) enable_tbo = 0;
        else enable_tbo = (n_slots >= 56 && n_slots <= 64) ? 1 : 0;
    } else {
        enable_tbo = (enable_tbo && n_slots >= 32) ? 1 : 0;
    }

    int32_t pos_host[Q4_MAX_BATCH_SLOTS * 4 + 4];
    memset(pos_host, 0, sizeof(pos_host));
    uint64_t sparse_lo = 0, sparse_hi = 0;
    int max_blocks = 0;
    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        if (!sj || sj->pos + 1 > sj->max_ctx || tokens[j] < 0 || tokens[j] >= (int32_t)vocab) return -1;
        if (sj->mtp_pend_a > 0 && q4_flush_mtp_pending(sj) != 0) return -1;
        if (sj->gdn_rank1_pending_a > 0 && q4_flush_gdn_rank1(sj) != 0) return -1;
        if (q4_ensure_kv_capacity(sj, sj->pos + 1) != 0) return -1;
        int32_t p = (int32_t)sj->mrope_pos;
        pos_host[j * 4 + 0] = p;
        pos_host[j * 4 + 1] = p;
        pos_host[j * 4 + 2] = p;
        pos_host[j * 4 + 3] = (int32_t)sj->pos;
        int nb = (sj->pos + 1) / 4;
        if (!sj->disable_qsa && nb > max_keep_blocks) {
            if (j < 64) sparse_lo |= (1ULL << (unsigned)j);
            else        sparse_hi |= (1ULL << (unsigned)(j - 64));
            if (nb > max_blocks) max_blocks = nb;
        }
    }
    int g_btiles = ((sparse_lo | sparse_hi) == 0ULL) ? 0 : (((max_blocks + 255) & ~255) / 4);

    if (pc_upload(s->d_tok_ids, tokens, (size_t)n_slots * sizeof(int32_t), s->stream) != PC_OK ||
        pc_upload(s->d_pos3d, pos_host, (size_t)(n_slots * 4) * sizeof(int32_t), s->stream) != PC_OK) {
        return -1;
    }
    if (q4_rc03_can_batch_slots(s, slots, n_slots, sparse_lo | sparse_hi)) {
        if (q4_rc03_upload_slot_ptrs(s, slots, n_slots) != 0) return -1;
    }

    if (hp->n_ple > 0 && hp->ple_layer >= 0) {
        int hist_len = (int)hp->ple_ngram_size - 1;
        int32_t prev_flat[Q4_MAX_BATCH_SLOTS * QWEN4_MAX_PLE_NGRAM];
        int32_t row_idxs[Q4_MAX_BATCH_SLOTS * QWEN4_MAX_PLE_HEADS];
        memset(prev_flat, 0, sizeof(prev_flat));
        for (int j = 0; j < n_slots; j++) {
            for (int k = 0; k < hist_len; k++) prev_flat[j * hist_len + k] = slots[j]->ple_prev[k];
        }
        if (qwen4_ple_hash_ngram_rows(&s->gguf, tokens, NULL, (size_t)n_slots, prev_flat, row_idxs) != 0) return -1;
        char ple_err[256] = "";
        size_t n_rows = (size_t)n_slots * (size_t)hp->ple_n_heads;
        if (s->ple_table_gpu.present && s->ple_table_gpu.dev && s->d_ple_row_ids) {
            if (pc_upload(s->d_ple_row_ids, row_idxs, n_rows * sizeof(int32_t), s->stream) != PC_OK) return -1;
        } else {
            if (q4_gather_ple_rows_f32(s, row_idxs, n_rows, 1, s->ple_host_pinned, ple_err, sizeof(ple_err)) != 0) return -1;
            if (pc_upload(s->d_ple_emb, s->ple_host_pinned, (size_t)n_slots * (size_t)n_embd * sizeof(float), s->stream) != PC_OK) return -1;
        }
    }

    if (q4_sgmv_hooks_active(s)) {
        if (q4_sgmv_sync_tables(s, slots, n_slots) != 0) return -1;
    }

    int can_graph = (s->use_cuda_graph && !pc_prof_active() && !s->has_legacy_lora_binds &&
                     s->shared_weights != NULL && hp->n_layer > 1 && hp->ple_layer == 1) ? 1 : 0;
    int replayed = 0;
    if (can_graph) {
        Q4SharedGpuWeights *sw = s->shared_weights;
        int hit = -1;
        for (int i = 0; i < Q4_SLOT_GRAPH_CACHE; i++) {
            Q4SlotGraphEntry *e = &sw->slot_graphs[i];
            if (!e->valid || !e->graph || e->n_slots != n_slots || e->k_ver != 1 ||
                e->sparse_lo != sparse_lo || e->sparse_hi != sparse_hi ||
                e->enable_tbo != enable_tbo || e->g_btiles != g_btiles) continue;
            int match = 1;
            for (int j = 0; j < n_slots; j++) {
                PcBuffer k0 = (slots[j]->n_attn_trunk > 0) ? slots[j]->d_kv_k[0] : 0;
                if (e->slots[j] != slots[j] || e->kv_k0[j] != k0 || e->kv_mode[j] != slots[j]->kv_mode) {
                    match = 0;
                    break;
                }
            }
            if (match) { hit = i; break; }
        }
        if (hit < 0) {
            int victim = 0;
            uint64_t best_lru = UINT64_MAX;
            for (int i = 0; i < Q4_SLOT_GRAPH_CACHE; i++) {
                if (!sw->slot_graphs[i].valid) { victim = i; break; }
                if (sw->slot_graphs[i].last_used < best_lru) {
                    best_lru = sw->slot_graphs[i].last_used;
                    victim = i;
                }
            }
            Q4SlotGraphEntry *e = &sw->slot_graphs[victim];
            if (e->graph) { pc_graph_free(e->graph); e->graph = NULL; }
            e->valid = 0;
            if (pc_capture_begin(s->stream) == PC_OK) {
                int cerr = q4_emit_step_slots_body(s, slots, n_slots, 1, sparse_lo, sparse_hi, g_btiles, enable_tbo);
                if (!cerr && pc_capture_end(s->stream, &e->graph) == PC_OK && e->graph) {
                    e->valid      = 1;
                    e->n_slots    = n_slots;
                    e->k_ver      = 1;
                    e->sparse_lo  = sparse_lo;
                    e->sparse_hi  = sparse_hi;
                    e->enable_tbo = enable_tbo;
                    e->g_btiles   = g_btiles;
                    for (int j = 0; j < n_slots; j++) {
                        e->slots[j]   = slots[j];
                        e->kv_k0[j]   = (slots[j]->n_attn_trunk > 0) ? slots[j]->d_kv_k[0] : 0;
                        e->kv_mode[j] = slots[j]->kv_mode;
                    }
                    sw->cuda_graph_captures_total++;
                    hit = victim;
                } else {
                    PcGraph dummy = NULL;
                    pc_capture_end(s->stream, &dummy);
                    if (dummy) pc_graph_free(dummy);
                    e->graph = NULL;
                }
            }
        }
        if (hit >= 0 && sw->slot_graphs[hit].graph) {
            sw->slot_graphs[hit].last_used = ++sw->slot_graph_clock;
            if (pc_replay(sw->slot_graphs[hit].graph, s->stream) != PC_OK) return -1;
            sw->cuda_graph_launches_total++;
            replayed = 1;
        }
    }
    if (!replayed) {
        if (q4_emit_step_slots_body(s, slots, n_slots, 0, sparse_lo, sparse_hi, g_btiles, enable_tbo) != 0) return -1;
    }

    int did_batch_argmax = 0;
    Q4SampPinned *sp_pin = (Q4SampPinned *)s->h_samp_pinned;
    if (!s->is_slot_clone && sp_pin && n_slots <= Q4_MAX_BATCH_SLOTS) {
        int nbk = Q4_ARGMAX_CHUNKS;
        int64_t lg_cap = (int64_t)Q4_MAX_BATCH_SLOTS * vocab;
        PcArg as1[8] = {
            a_int(n_slots), a_int(vocab), a_int(nbk), a_int(0),
            a_view(s->d_logits, 0, lg_cap),
            a_view(s->d_argmax_vals, 0, (int64_t)n_slots * nbk),
            a_view(s->d_argmax_ids,  0, (int64_t)n_slots * nbk),
            a_view(s->d_argmax_sums, 0, (int64_t)n_slots * nbk)
        };
        PcArg as2[10] = {
            a_int(n_slots), a_int(vocab), a_int(nbk), a_int(0),
            a_view(s->d_argmax_vals, 0, (int64_t)n_slots * nbk),
            a_view(s->d_argmax_ids,  0, (int64_t)n_slots * nbk),
            a_view(s->d_argmax_sums, 0, (int64_t)n_slots * nbk),
            a_view(s->d_grids, 0, 1),
            a_view(s->d_argmax_out,   0, n_slots),
            a_view(s->d_argmax_probs, 0, n_slots)
        };
        if (q4_call(s, Q4K_ARGMAX_CONF_S1, (int64_t)n_slots * nbk, 8, as1) == 0 &&
            q4_call(s, Q4K_ARGMAX_CONF_S2, n_slots, 10, as2) == 0 &&
            pc_download(sp_pin->argmax_out, s->d_argmax_out, (size_t)n_slots * sizeof(int32_t), s->stream) == PC_OK) {
            did_batch_argmax = 1;
        }
    }

    if (pc_sync_stream(s->stream) != PC_OK) return -1;

    int hist_len = (int)hp->ple_ngram_size - 1;
    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        if (hp->n_ple > 0 && hp->ple_layer >= 0 && hist_len > 0) {
            for (int k = 0; k + 1 < hist_len; k++) sj->ple_prev[k] = sj->ple_prev[k + 1];
            sj->ple_prev[hist_len - 1] = tokens[j];
        }
        if (sj->live_tokens) sj->live_tokens[sj->pos] = tokens[j];
        sj->pos += 1;
        sj->live_len = sj->pos;
        sj->mrope_pos += 1;
        sj->mtp_pos = 0;
        sj->logits_slot = 0;
        sj->logits_valid = 1;
        sj->logits_is_dvocab = 0;
        sj->logits_synced = 0;
        sj->cached_greedy_pos = did_batch_argmax ? sj->pos : -1;
        if (did_batch_argmax) sj->cached_greedy_tok = sp_pin->argmax_out[j];
    }
    return 0;
}

int qwen4_step_slots(Qwen4Session **slots, const int32_t *tokens, int n_slots) {
    return qwen4_step_slots_ex(slots, tokens, n_slots, -1);
}

/* ---- GPU Top-64 + Sparse Penalty Sampler, SuffixDrafter, & Lossless MTP ---- */

static double q4_rng_u01(uint64_t *rng_state) {
    uint64_t ls = 0x9e3779b97f4a7c15ULL;
    uint64_t *st = rng_state ? rng_state : &ls;
    uint64_t x = *st ? *st : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    double u = (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    if (u >= 1.0) u = 0.9999999999999999;
    return u;
}

static int q4_is_greedy_params(const Qwen4SampleParams *p) {
    if (!p) return 1;
    return (p->temperature <= 1e-6f || p->top_k == 1) ? 1 : 0;
}

static int q4_has_penalties_ex(const Qwen4SampleParams *p, int n_extra) {
    if (!p) return 0;
    if (fabsf(p->presence_penalty) <= 1e-7f && fabsf(p->frequency_penalty) <= 1e-7f) return 0;
    return ((p->n_recent_tokens > 0 && p->recent_tokens != NULL) || n_extra > 0) ? 1 : 0;
}

/* Builds sparse GPU penalty entries across `n_rows` (`row r` gets `p->recent_tokens` + `extra_base[0..extra_base_len + r - 1]`)
   in `O(n_recent)` CPU time with zero `1 MB` `memset`! Supports `use_dv == 1` via `s->dvocab_rev`!
   Returns `>= 0` entry count on success, or `-1` if `n_uniq > Q4_MAX_PEN_TOKENS` (caller falls back cleanly). */
static int q4_gpu_build_penalties(Qwen4Session *s, int n_rows, int base_slot, int row_vocab, int use_dv,
                                  const Qwen4SampleParams *p, const int32_t *extra_base, int extra_base_len) {
    int max_extra = extra_base ? (extra_base_len + n_rows - 1) : 0;
    if (!q4_has_penalties_ex(p, max_extra)) return 0;

    const int V = (int)s->gguf.hp.n_vocab;
    const float pres_p = p->presence_penalty;
    const float freq_p = p->frequency_penalty;
    Q4SampPinned *sp_pin = (Q4SampPinned *)s->h_samp_pinned;
    int32_t *cnts = s->h_pen_counts;
    int32_t *uniq = s->h_pen_uniq;
    int total_entries = 0;

    for (int r = 0; r < n_rows; r++) {
        int n_u = 0;
        int overflow = 0;
        if (p->recent_tokens && p->n_recent_tokens > 0) {
            for (int i = 0; i < p->n_recent_tokens; i++) {
                int32_t tid = p->recent_tokens[i];
                if (tid >= 0 && tid < V) {
                    if (cnts[tid] == 0) {
                        if (n_u >= Q4_MAX_PEN_TOKENS) { overflow = 1; break; }
                        uniq[n_u++] = tid;
                    }
                    cnts[tid]++;
                }
            }
        }
        int n_ex = extra_base ? (extra_base_len + r) : 0;
        if (!overflow && n_ex > 0) {
            for (int i = 0; i < n_ex; i++) {
                int32_t tid = extra_base[i];
                if (tid >= 0 && tid < V) {
                    if (cnts[tid] == 0) {
                        if (n_u >= Q4_MAX_PEN_TOKENS) { overflow = 1; break; }
                        uniq[n_u++] = tid;
                    }
                    cnts[tid]++;
                }
            }
        }
        int32_t row_off = (int32_t)(base_slot + r) * (int32_t)row_vocab;
        for (int u = 0; u < n_u; u++) {
            int32_t tid = uniq[u];
            int32_t c   = cnts[tid];
            cnts[tid]   = 0;
            if (!overflow) {
                int32_t col = use_dv ? (s->dvocab_rev ? s->dvocab_rev[tid] : -1) : tid;
                if (col >= 0 && col < row_vocab) {
                    sp_pin->pen_idx[total_entries]   = row_off + col;
                    sp_pin->pen_delta[total_entries] = pres_p + (float)c * freq_p;
                    total_entries++;
                }
            }
        }
        if (overflow) return -1;
    }
    return total_entries;
}

static int q4_gpu_apply_penalties(Qwen4Session *s, int n_entries, int64_t logits_total_elems) {
    if (n_entries <= 0) return 0;
    Q4SampPinned *sp_pin = (Q4SampPinned *)s->h_samp_pinned;
    if (pc_upload(s->d_pen_idx,   sp_pin->pen_idx,   (size_t)n_entries * sizeof(int32_t), s->stream) != PC_OK ||
        pc_upload(s->d_pen_delta, sp_pin->pen_delta, (size_t)n_entries * sizeof(float),   s->stream) != PC_OK) {
        return 1;
    }
    PcArg ap[5] = {
        a_int(n_entries),
        a_view(s->d_pen_idx,   0, n_entries),
        a_view(s->d_pen_delta, 0, n_entries),
        a_view(s->d_logits,    0, logits_total_elems),
        a_view(s->d_pen_orig,  0, n_entries)
    };
    return q4_call(s, Q4K_APPLY_PENALTIES, n_entries, 5, ap);
}

static int q4_gpu_restore_penalties(Qwen4Session *s, int n_entries, int64_t logits_total_elems) {
    if (n_entries <= 0) return 0;
    PcArg ar[4] = {
        a_int(n_entries),
        a_view(s->d_pen_idx,  0, n_entries),
        a_view(s->d_pen_orig, 0, n_entries),
        a_view(s->d_logits,   0, logits_total_elems)
    };
    return q4_call(s, Q4K_RESTORE_PENALTIES, n_entries, 4, ar);
}

/* Online-softmax GPU greedy argmax + confidence over `n_rows` (`1..5`), with optional sparse penalties & `dvocab`! */
static int q4_gpu_argmax_rows(Qwen4Session *s, int n_rows, int base_slot, int row_vocab, int use_dv,
                              const Qwen4SampleParams *p, const int32_t *extra_base, int extra_base_len,
                              int32_t *out_ids, float *out_probs) {
    int n_pen = q4_gpu_build_penalties(s, n_rows, base_slot, row_vocab, use_dv, p, extra_base, extra_base_len);
    if (n_pen < 0) return -1;

    int64_t lg_cap = (int64_t)Q4_VERIFY_SLOTS * (int64_t)s->gguf.hp.n_vocab;
    int n_blocks   = use_dv ? 128 : Q4_ARGMAX_CHUNKS;
    int64_t lg_off = (int64_t)base_slot * (int64_t)row_vocab;
    PcBuffer dv_buf = (use_dv && s->d_dvocab_ids) ? s->d_dvocab_ids : s->d_grids;
    int64_t  dv_cnt = (use_dv && s->d_dvocab_ids) ? Q4_DVOCAB_SIZE : 1;

    if (q4_gpu_apply_penalties(s, n_pen, lg_cap)) return -1;

    PcArg as1[8] = {
        a_int(n_rows), a_int(row_vocab), a_int(n_blocks), a_int(lg_off),
        a_view(s->d_logits,      0, lg_cap),
        a_view(s->d_argmax_vals, 0, (int64_t)n_rows * n_blocks),
        a_view(s->d_argmax_ids,  0, (int64_t)n_rows * n_blocks),
        a_view(s->d_argmax_sums, 0, (int64_t)n_rows * n_blocks)
    };
    PcArg as2[10] = {
        a_int(n_rows), a_int(row_vocab), a_int(n_blocks), a_int(use_dv ? 1 : 0),
        a_view(s->d_argmax_vals,  0, (int64_t)n_rows * n_blocks),
        a_view(s->d_argmax_ids,   0, (int64_t)n_rows * n_blocks),
        a_view(s->d_argmax_sums,  0, (int64_t)n_rows * n_blocks),
        a_view(dv_buf,            0, dv_cnt),
        a_view(s->d_argmax_out,   0, n_rows),
        a_view(s->d_argmax_probs, 0, n_rows)
    };
    int err = 0;
    if (q4_call(s, Q4K_ARGMAX_CONF_S1, (int64_t)n_rows * n_blocks, 8, as1)) err = 1;
    if (!err && q4_call(s, Q4K_ARGMAX_CONF_S2, n_rows, 10, as2)) err = 1;
    if (q4_gpu_restore_penalties(s, n_pen, lg_cap)) err = 1;
    if (err) return -1;

    Q4SampPinned *sp_pin = (Q4SampPinned *)s->h_samp_pinned;
    if (pc_download(sp_pin->argmax_out, s->d_argmax_out, (size_t)n_rows * sizeof(int32_t), s->stream) != PC_OK) return -1;
    if (out_probs) {
        if (pc_download(sp_pin->argmax_probs, s->d_argmax_probs, (size_t)n_rows * sizeof(float), s->stream) != PC_OK) return -1;
    }
    if (pc_sync_stream(s->stream) != PC_OK) return -1;

    for (int r = 0; r < n_rows; r++) {
        out_ids[r] = sp_pin->argmax_out[r];
        if (out_probs) out_probs[r] = sp_pin->argmax_probs[r];
    }
    return 0;
}

/* 2-Stage GPU Top-64 (`1 <= top_k <= 64`) reduction over `n_rows` (`1..5`), `< 25 us` total! */
static int q4_gpu_topk_rows(Qwen4Session *s, int n_rows, int base_slot, int row_vocab, int use_dv,
                            int top_k, float inv_temp, const Qwen4SampleParams *p,
                            const int32_t *extra_base, int extra_base_len) {
    if (top_k < 1 || top_k > 64) return -1;
    int n_pen = q4_gpu_build_penalties(s, n_rows, base_slot, row_vocab, use_dv, p, extra_base, extra_base_len);
    if (n_pen < 0) return -1;

    int64_t lg_cap = (int64_t)Q4_VERIFY_SLOTS * (int64_t)s->gguf.hp.n_vocab;
    int64_t lg_off = (int64_t)base_slot * (int64_t)row_vocab;
    PcBuffer dv_buf = (use_dv && s->d_dvocab_ids) ? s->d_dvocab_ids : s->d_grids;
    int64_t  dv_cnt = (use_dv && s->d_dvocab_ids) ? Q4_DVOCAB_SIZE : 1;

    if (q4_gpu_apply_penalties(s, n_pen, lg_cap)) return -1;

    PcArg as1[8] = {
        a_int(n_rows), a_int(row_vocab), a_int(Q4_TOPK_BLOCKS), a_int(top_k), a_int(lg_off),
        a_view(s->d_logits,       0, lg_cap),
        a_view(s->d_topk_s1_vals, 0, (int64_t)n_rows * Q4_TOPK_BLOCKS * 16),
        a_view(s->d_topk_s1_ids,  0, (int64_t)n_rows * Q4_TOPK_BLOCKS * 16)
    };
    PcArg as2[11] = {
        a_int(n_rows), a_int(row_vocab), a_int(Q4_TOPK_BLOCKS), a_int(top_k),
        a_int(use_dv ? 1 : 0), a_f32(inv_temp),
        a_view(s->d_topk_s1_vals, 0, (int64_t)n_rows * Q4_TOPK_BLOCKS * 16),
        a_view(s->d_topk_s1_ids,  0, (int64_t)n_rows * Q4_TOPK_BLOCKS * 16),
        a_view(dv_buf,            0, dv_cnt),
        a_view(s->d_topk_vals,    0, (int64_t)n_rows * 64),
        a_view(s->d_topk_ids,     0, (int64_t)n_rows * 64)
    };
    int err = 0;
    if (q4_call(s, Q4K_TOPK64_S1, (int64_t)n_rows * Q4_TOPK_BLOCKS, 8, as1)) err = 1;
    if (!err && q4_call(s, Q4K_TOPK64_S2, n_rows, 11, as2)) err = 1;
    if (q4_gpu_restore_penalties(s, n_pen, lg_cap)) err = 1;
    if (err) return -1;

    Q4SampPinned *sp_pin = (Q4SampPinned *)s->h_samp_pinned;
    if (pc_download(sp_pin->topk_vals, s->d_topk_vals, (size_t)n_rows * 64ULL * sizeof(float),   s->stream) != PC_OK ||
        pc_download(sp_pin->topk_ids,  s->d_topk_ids,  (size_t)n_rows * 64ULL * sizeof(int32_t), s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) {
        return -1;
    }
    return 0;
}

/* Normalizes GPU-sorted `top_k <= 64` `(val * inv_temp, id)` with exact `top_p` nucleus cutoff,
   optionally samples 1 token (`do_sample != 0`), and emits sparse `(out_ids, out_probs, *out_cut)`. */
static int32_t q4_filter_or_sample_topk64(const float *top_vals, const int32_t *top_ids,
                                          int top_k, float top_p, int do_sample, uint64_t *rng_state,
                                          int32_t *out_ids, float *out_probs, int *out_cut, float *out_chosen_prob) {
    float mx = top_vals[0];
    double ev[64];
    double ksum = 0.0;
    for (int i = 0; i < top_k; i++) {
        double d = (double)(top_vals[i] - mx);
        ev[i] = (d > -80.0) ? exp(d) : 0.0;
        ksum += ev[i];
    }
    int cut = top_k;
    if (top_p > 0.0f && top_p < 1.0f && ksum > 0.0) {
        double psum = 0.0;
        for (int i = 0; i < top_k; i++) {
            psum += ev[i] / ksum;
            if (psum >= (double)top_p) {
                cut = i + 1;
                break;
            }
        }
    }
    double fsum = 0.0;
    for (int i = 0; i < cut; i++) fsum += ev[i];
    double inv_f = (fsum > 0.0) ? (1.0 / fsum) : 0.0;

    if (out_cut) *out_cut = cut;
    for (int i = 0; i < cut; i++) {
        float pv = (float)(ev[i] * inv_f);
        if (out_ids)   out_ids[i]   = top_ids[i];
        if (out_probs) out_probs[i] = pv;
    }
    if (!do_sample) return top_ids[0];

    double u = q4_rng_u01(rng_state);
    double acc = 0.0;
    int chosen_idx = cut - 1;
    for (int i = 0; i < cut; i++) {
        acc += ev[i] * inv_f;
        if (u <= acc) {
            chosen_idx = i;
            break;
        }
    }
    if (out_chosen_prob) *out_chosen_prob = (float)(ev[chosen_idx] * inv_f);
    return top_ids[chosen_idx];
}

/* Linear `O(V)` CPU fallback (zero `qsort`!) used ONLY when `top_k <= 0 || top_k > 64`. */
static void q4_cpu_build_filtered_probs(const float *raw_logits, int V, const Qwen4SampleParams *p,
                                        const int32_t *extra_recent, int n_extra_recent,
                                        float *out_probs, int32_t *work_idx) {
    const float temp = (p && p->temperature > 1e-6f) ? p->temperature : 1.0f;
    const float inv_t = 1.0f / temp;
    const float pres_p = p ? p->presence_penalty : 0.0f;
    const float freq_p = p ? p->frequency_penalty : 0.0f;

    memcpy(out_probs, raw_logits, (size_t)V * sizeof(float));

    if (q4_has_penalties_ex(p, n_extra_recent)) {
        memset(work_idx, 0, (size_t)V * sizeof(int32_t));
        if (p && p->recent_tokens && p->n_recent_tokens > 0) {
            for (int i = 0; i < p->n_recent_tokens; i++) {
                int32_t tid = p->recent_tokens[i];
                if (tid >= 0 && tid < V) work_idx[tid]++;
            }
        }
        for (int i = 0; i < n_extra_recent; i++) {
            int32_t tid = extra_recent[i];
            if (tid >= 0 && tid < V) work_idx[tid]++;
        }
        for (int v = 0; v < V; v++) {
            if (work_idx[v] > 0) {
                out_probs[v] -= pres_p + freq_p * (float)work_idx[v];
            }
        }
    }

    int top_k = (p && p->top_k > 0 && p->top_k < V) ? p->top_k : 0;
    float top_p = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;

    if (top_k == 0 && top_p >= 1.0f) {
        float mx = out_probs[0];
        for (int v = 1; v < V; v++) if (out_probs[v] > mx) mx = out_probs[v];
        double sum = 0.0;
        for (int v = 0; v < V; v++) {
            float d = (out_probs[v] - mx) * inv_t;
            float e = (d > -20.0f) ? expf(d) : 0.0f;
            out_probs[v] = e;
            sum += (double)e;
        }
        float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
        for (int v = 0; v < V; v++) out_probs[v] *= inv_s;
        return;
    }

    int k_cap = top_k > 0 ? (top_k <= 1024 ? top_k : 1024) : (V < 1024 ? V : 1024);
    float mx = -FLT_MAX;
    for (int v = 0; v < V; v++) if (out_probs[v] > mx) mx = out_probs[v];

    for (int i = 0; i < k_cap; i++) work_idx[i] = -1;
    float kth_val = -FLT_MAX;
    int count = 0;
    for (int v = 0; v < V; v++) {
        float lv = out_probs[v];
        if (count == k_cap && lv <= kth_val) continue;
        int ins = (count < k_cap) ? count++ : (k_cap - 1);
        while (ins > 0 && lv > out_probs[work_idx[ins - 1]]) {
            work_idx[ins] = work_idx[ins - 1];
            ins--;
        }
        work_idx[ins] = v;
        kth_val = out_probs[work_idx[count - 1]];
    }

    double full_sum = 0.0;
    if (top_k == 0) {
        for (int v = 0; v < V; v++) {
            float d = (out_probs[v] - mx) * inv_t;
            if (d > -20.0f) full_sum += (double)expf(d);
        }
    }

    double top_sum = 0.0;
    int keep = count;
    for (int i = 0; i < count; i++) {
        double ev = (double)expf((out_probs[work_idx[i]] - mx) * inv_t);
        top_sum += ev;
        if (top_k == 0 && full_sum > 0.0 && (top_sum / full_sum) >= (double)top_p) {
            keep = i + 1;
            break;
        }
    }
    if (top_k > 0 && top_p < 1.0f && top_sum > 0.0) {
        double cum = 0.0;
        for (int i = 0; i < count; i++) {
            cum += (double)expf((out_probs[work_idx[i]] - mx) * inv_t) / top_sum;
            if (cum >= (double)top_p) {
                keep = i + 1;
                break;
            }
        }
    }

    double kept_sum = 0.0;
    float kept_vals[1024];
    for (int i = 0; i < keep; i++) {
        kept_vals[i] = expf((out_probs[work_idx[i]] - mx) * inv_t);
        kept_sum += (double)kept_vals[i];
    }
    memset(out_probs, 0, (size_t)V * sizeof(float));
    float inv_k = (kept_sum > 0.0) ? (float)(1.0 / kept_sum) : 0.0f;
    for (int i = 0; i < keep; i++) {
        out_probs[work_idx[i]] = kept_vals[i] * inv_k;
    }
}

static int q4_materialize_full_logits_slot(Qwen4Session *s) {
    if (!s->logits_is_dvocab) return 0;
    int64_t n_embd = s->gguf.hp.n_embd;
    int64_t vocab  = s->gguf.hp.n_vocab;
    uint64_t x_off = (uint64_t)s->logits_slot * (uint64_t)n_embd * sizeof(float);
    uint64_t l_off = (uint64_t)s->logits_slot * (uint64_t)vocab * sizeof(float);
    s->x_q8_ready_buf = 0; s->x_bf16_ready_buf = 0; s->x_fp8_ready_buf = 0;
    s->x_nvfp4_ready_buf = 0; s->x_mxfp8_ready_buf = 0;
    if (q4_launch_mm(s, &s->output, s->d_cur, x_off, s->d_logits, l_off, 1, 1.0f, 0)) return -1;
    s->logits_is_dvocab = 0;
    s->logits_synced    = 0;
    return 0;
}

const float *qwen4_logits(const Qwen4Session *cs) {
    if (!cs || !cs->logits_valid) return NULL;
    Qwen4Session *s = (Qwen4Session *)cs;
    if (s->logits_is_dvocab && q4_materialize_full_logits_slot(s) != 0) return NULL;
    int vocab = (int)s->gguf.hp.n_vocab;
    if (!s->logits_synced) {
        uint64_t off_b = (uint64_t)s->logits_slot * (uint64_t)vocab * sizeof(float);
        if (pc_download(s->h_logits, s->d_logits + off_b, (size_t)vocab * sizeof(float), s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) {
            return NULL;
        }
        s->logits_synced = 1;
    }
    return s->h_logits;
}

int qwen4_peek_argmax(const Qwen4Session *cs, int32_t *out_tok) {
    if (!cs || !cs->logits_valid || !out_tok) return 0;
    Qwen4Session *s = (Qwen4Session *)cs;
    int vocab = (int)s->gguf.hp.n_vocab;
    int32_t best = 0;
    if (s->logits_is_dvocab) {
        float conf = 0.0f;
        if (q4_gpu_argmax_rows(s, 1, s->logits_slot, Q4_DVOCAB_SIZE, 1, NULL, NULL, 0, &best, &conf) == 0 && conf >= 0.15f) {
            *out_tok = best;
            return 1;
        }
        if (q4_materialize_full_logits_slot(s) != 0) return 0;
    }
    if (q4_gpu_argmax_rows(s, 1, s->logits_slot, vocab, 0, NULL, NULL, 0, &best, NULL) == 0) {
        *out_tok = best;
        return 1;
    }
    return 0;
}

int32_t qwen4_sample(const Qwen4Session *cs, const Qwen4SampleParams *p, uint64_t *rng_state) {
    if (!cs || !cs->logits_valid) return -1;
    Qwen4Session *s = (Qwen4Session *)cs;
    int vocab = (int)s->gguf.hp.n_vocab;

    if (q4_is_greedy_params(p)) {
        if (!s->logits_is_dvocab && s->cached_greedy_pos == s->pos && !q4_has_penalties_ex(p, 0)) {
            return s->cached_greedy_tok;
        }
        int32_t best = 0;
        if (s->logits_is_dvocab) {
            float conf = 0.0f;
            if (q4_gpu_argmax_rows(s, 1, s->logits_slot, Q4_DVOCAB_SIZE, 1, p, NULL, 0, &best, &conf) == 0 && conf >= 0.15f) {
                return best;
            }
            if (q4_materialize_full_logits_slot(s) != 0) return -1;
        }
        if (q4_gpu_argmax_rows(s, 1, s->logits_slot, vocab, 0, p, NULL, 0, &best, NULL) == 0) {
            return best;
        }
    } else if (p && p->top_k >= 1 && p->top_k <= 64) {
        float inv_t = 1.0f / p->temperature;
        float top_p = (p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;
        int use_dv  = s->logits_is_dvocab ? 1 : 0;
        int rv      = use_dv ? Q4_DVOCAB_SIZE : vocab;
        if (q4_gpu_topk_rows(s, 1, s->logits_slot, rv, use_dv, p->top_k, inv_t, p, NULL, 0) == 0) {
            const Q4SampPinned *sp_pin = (const Q4SampPinned *)s->h_samp_pinned;
            return q4_filter_or_sample_topk64(sp_pin->topk_vals, sp_pin->topk_ids,
                                              p->top_k, top_p, 1, rng_state, NULL, NULL, NULL, NULL);
        }
    }

    const float *lg = qwen4_logits(s);
    if (!lg) return -1;

    if (q4_is_greedy_params(p)) {
        const float pres_p = p ? p->presence_penalty : 0.0f;
        const float freq_p = p ? p->frequency_penalty : 0.0f;
        int has_pen = q4_has_penalties_ex(p, 0);
        if (has_pen) {
            memset(s->sample_work_idx, 0, (size_t)vocab * sizeof(int32_t));
            for (int i = 0; i < p->n_recent_tokens; i++) {
                int32_t tid = p->recent_tokens[i];
                if (tid >= 0 && tid < vocab) s->sample_work_idx[tid]++;
            }
        }
        int32_t best = 0;
        float best_v = -FLT_MAX;
        for (int v = 0; v < vocab; v++) {
            float lv = lg[v];
            if (has_pen && s->sample_work_idx[v] > 0) lv -= pres_p + freq_p * (float)s->sample_work_idx[v];
            if (lv > best_v) { best_v = lv; best = v; }
        }
        return best;
    }

    if (!s->mtp_p_target) {
        s->mtp_p_target = (float *)malloc((size_t)Q4_VERIFY_SLOTS * (size_t)vocab * sizeof(float));
        if (!s->mtp_p_target) return -1;
    }
    q4_cpu_build_filtered_probs(lg, vocab, p, NULL, 0, s->mtp_p_target, s->sample_work_idx);
    double u = q4_rng_u01(rng_state);
    double acc = 0.0;
    for (int v = 0; v < vocab - 1; v++) {
        acc += (double)s->mtp_p_target[v];
        if (u < acc) return v;
    }
    return vocab - 1;
}

/* Searches recent live context (`<= 8192` tokens, `< 2 us` in L1/L2) for a >= 4-gram suffix match
   ending at `[live_tokens[P-3], live_tokens[P-2], live_tokens[P-1], current_token]`, returning
   `1..max_k` continuation tokens with 0 GPU MTP launches! */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static int q4_suffix_draft_propose(const Qwen4Session *s, int32_t current_token, int max_k, int32_t *out_draft) {
    if (!s->suffix_enabled || s->suffix_cooldown > 0 || max_k <= 0) return 0;
    const int P = s->pos;
    if (!s->live_tokens || s->live_len < P || P < 3) return 0;
    if (s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, current_token)) return 0;

    const int32_t *lt = s->live_tokens;
    if (s->ws_drafter) {
        int wk = qwen4_ws_drafter_propose(s->ws_drafter, lt, P, current_token, max_k, out_draft);
        if (wk > 0) return wk;
    }
    if (P < 4) return 0;

    const int32_t t0 = current_token;
    const int32_t t1 = lt[P - 1];
    const int32_t t2 = lt[P - 2];
    const int32_t t3 = lt[P - 3];

    int lo = (P > 8192) ? (P - 8192) : 3;
    int best_i = -1;
    int best_len = 0;
    int hits = 0;

    for (int i = P - 2; i >= lo; i--) {
        if (lt[i] == t0 && lt[i - 1] == t1 && lt[i - 2] == t2 && lt[i - 3] == t3) {
            int mlen = 4;
            while (mlen < 32 && i - mlen >= 0 && (P - mlen) >= 0 && lt[i - mlen] == lt[P - mlen]) {
                mlen++;
            }
            if (mlen > best_len) {
                best_len = mlen;
                best_i = i;
                if (mlen >= 12) break;
            }
            if (++hits >= 8) break;
        }
    }
    if (best_i < 0) return 0;

    int k = 0;
    while (k < max_k && (best_i + 1 + k) < P) {
        int32_t cand = lt[best_i + 1 + k];
        if (cand < 0 || cand >= (int)s->gguf.hp.n_vocab) break;
        out_draft[k++] = cand;
        if (s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, cand)) break;
    }
    return k;
}

static int q4_should_use_dvocab_head(const Qwen4Session *s, int32_t current_token) {
    if (!s->mtp_dvocab_ready || !s->dvocab_rev) return 0;
    const int V = (int)s->gguf.hp.n_vocab;
    int misses = (current_token < 0 || current_token >= V || s->dvocab_rev[current_token] < 0) ? 1 : 0;
    int P = s->pos;
    if (s->live_tokens && s->live_len >= P) {
        int start = (P > 15) ? (P - 15) : 0;
        for (int i = start; i < P; i++) {
            int32_t tid = s->live_tokens[i];
            if (tid < 0 || tid >= V || s->dvocab_rev[tid] < 0) {
                if (++misses >= 4) return 0;
            }
        }
    }
    return 1;
}

static int q4_cmp_i32_asc(const void *a, const void *b) {
    int32_t va = *(const int32_t *)a;
    int32_t vb = *(const int32_t *)b;
    return (va > vb) - (va < vb);
}

static int q4_bsearch_u_id(const int32_t *u_ids, int n_u, int32_t target) {
    int lo = 0, hi = n_u - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int32_t mv = u_ids[mid];
        if (mv == target) return mid;
        if (mv < target) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

static int q4_emit_draft_argmax_stop(Qwen4Session *s, int step_idx, int use_dv,
                                     PcBuffer d_res_cur, uint64_t res_byte_off) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int row_vocab  = use_dv ? Q4_DVOCAB_SIZE : (int)hp->n_vocab;
    int n_blocks   = use_dv ? 128 : Q4_ARGMAX_CHUNKS;
    int64_t lg_cap = (int64_t)Q4_VERIFY_SLOTS * (int64_t)hp->n_vocab;
    PcBuffer dv_buf = (use_dv && s->d_dvocab_ids) ? s->d_dvocab_ids : s->d_grids;
    int64_t  dv_cnt = (use_dv && s->d_dvocab_ids) ? Q4_DVOCAB_SIZE : 1;

    PcArg as1[8] = {
        a_int(1), a_int(row_vocab), a_int(n_blocks), a_int(0),
        a_view(s->d_logits,      0, lg_cap),
        a_view(s->d_argmax_vals, 0, 512),
        a_view(s->d_argmax_ids,  0, 512),
        a_view(s->d_argmax_sums, 0, n_blocks)
    };
    PcArg as2[13] = {
        a_int(step_idx), a_int(row_vocab), a_int(n_blocks), a_int(use_dv ? 1 : 0), a_int(hp->hc_dim),
        a_view(s->d_argmax_vals,  0, 512),
        a_view(s->d_argmax_ids,   0, 512),
        a_view(s->d_argmax_sums,  0, n_blocks),
        a_view(dv_buf,            0, dv_cnt),
        a_view(d_res_cur,         res_byte_off, hp->hc_dim),
        a_view(s->d_mtp_draft_h,  0, hp->hc_dim),
        a_view(s->d_draft_ctrl,   0, 24),
        a_view(s->d_draft_fstate, 0, 8)
    };
    if (q4_call(s, Q4K_ARGMAX_CONF_S1, n_blocks, 8, as1)) return 1;
    return q4_call(s, Q4K_ARGMAX_CONF_S2_STOP, 1, 13, as2);
}

static int q4_emit_draft_chain_steps(Qwen4Session *s, int use_dv, int m_btiles, int chain_steps) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int lg_mode  = use_dv ? 2 : 1;
    int64_t n_embd = hp->n_embd;
    int64_t xn_blks = hp->hc_dim >> 5;
    int64_t x_blks  = n_embd >> 5;
    if (chain_steps < 0) chain_steps = 0;
    if (chain_steps > Q4_MTP_CHAIN_MAX) chain_steps = Q4_MTP_CHAIN_MAX;

    s->cur_gate_ctrl = s->d_draft_ctrl;
    for (int step = 0; step < chain_steps; step++) {
        PcArg aprep[12] = {
            a_int(step), a_int((int64_t)s->tok_embd.qtype), a_int(n_embd), a_int(s->tok_embd.row_bytes),
            a_view(s->tok_embd.dev,  0, s->tok_embd.u16_count),
            a_view(s->d_grids,       0, QWEN4_GRID_TOTAL_U32),
            a_view(s->d_draft_ctrl,  0, 16),
            a_view(s->d_pos3d,       0, 8),
            a_view(s->d_moe_n_active,0, 1),
            a_view(s->d_x_q8_dm,     0, x_blks),
            a_view(s->d_xn_q8_dm,    0, xn_blks),
            a_view(s->d_inp_embd,    0, n_embd)
        };
        if (q4_call(s, Q4K_DRAFT_STEP_PREP, 1, 12, aprep)) {
            s->cur_gate_ctrl = s->d_always_one;
            return 1;
        }
        PcBuffer mtp_res = 0;
        if (q4_run_mtp_core(s, s->d_inp_embd, s->d_mtp_draft_h, 0, 0, 1, 1, m_btiles, lg_mode, 0, &mtp_res) ||
            q4_emit_draft_argmax_stop(s, step, use_dv, mtp_res, 0)) {
            s->cur_gate_ctrl = s->d_always_one;
            return 1;
        }
    }
    s->cur_gate_ctrl = s->d_always_one;
    return 0;
}

static int q4_emit_mtp_draft_pass(Qwen4Session *s, int use_dv, int pa, int m_btiles, int cap_k) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;
    int lg_mode    = use_dv ? 2 : 1;
    int chain_steps = (pa > 0) ? (cap_k - 1) : cap_k;
    s->cur_gate_ctrl = s->d_always_one;
    if (pa > 0) {
        int n_init = pa + 1;
        PcArg acp[5] = {
            a_int(hc_dim), a_int(0), a_int((int64_t)pa * hc_dim),
            a_view(s->d_mtp_h_nextn, 0, hc_dim),
            a_view(s->d_mtp_pend_h,  0, (int64_t)Q4_MTP_PEND_CAP * hc_dim)
        };
        int64_t emb_items = (int64_t)n_init * (n_embd / 8);
        PcArg aemb[13] = {
            a_int(n_init), a_int((int64_t)s->tok_embd.qtype), a_int(n_embd), a_int(hc),
            a_int(s->tok_embd.row_bytes), a_int(0),
            a_view(s->d_tok_ids, 0, n_init),
            a_view(s->d_has_mask, 0, n_init),
            a_view(s->d_overrides, 0, (int64_t)n_init * n_embd),
            a_view(s->tok_embd.dev, 0, s->tok_embd.u16_count),
            a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
            a_view(s->d_inp_embd, 0, (int64_t)n_init * n_embd),
            a_view(s->d_res_b, 0, (int64_t)n_init * hc_dim)
        };
        PcBuffer mtp_res = 0;
        if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, acp) ||
            q4_call(s, Q4K_EMBED_HC_INIT, emb_items, 13, aemb) ||
            q4_run_mtp_core(s, s->d_inp_embd, s->d_mtp_pend_h, 0,
                            0, n_init, 1, m_btiles, lg_mode, 0, &mtp_res) ||
            q4_emit_draft_argmax_stop(s, -1, use_dv, mtp_res,
                                      (uint64_t)pa * (uint64_t)hc_dim * sizeof(float))) {
            s->cur_gate_ctrl = s->d_always_one;
            return 1;
        }
    } else {
        PcArg acp[5] = {
            a_int(hc_dim), a_int(0), a_int(0),
            a_view(s->d_mtp_h_nextn, 0, hc_dim),
            a_view(s->d_mtp_draft_h, 0, hc_dim)
        };
        if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, acp)) return 1;
    }
    return q4_emit_draft_chain_steps(s, use_dv, m_btiles, chain_steps);
}

static int q4_capture_mtp_draft_graph(Qwen4Session *s, int use_dv, int pa, int m_btiles, int cap_k) {
    s->graph_captured_this_step = 1;
    if (pc_capture_begin(s->stream) != PC_OK) return 1;
    s->pend_moe_comb.active = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    int cerr = q4_emit_mtp_draft_pass(s, use_dv, pa, m_btiles, cap_k);
    s->pend_moe_comb.active = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf = 0;
    s->x_mxfp8_ready_buf = 0;
    s->cur_gate_ctrl        = s->d_always_one;
    s->active_stream        = s->stream;
    if (!cerr && pc_capture_end(s->stream, &s->mtp_init_graphs[use_dv][pa]) == PC_OK) {
        return 0;
    }
    PcGraph dummy = NULL;
    pc_capture_end(s->stream, &dummy);
    if (dummy) pc_graph_free(dummy);
    s->mtp_init_graphs[use_dv][pa] = NULL;
    return 1;
}

static int q4_emit_dflash_draft_pass(Qwen4Session *s) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    s->active_stream = s->stream;

    PcArg ae[11] = {
        a_int((int64_t)s->tok_embd.qtype), a_int(s->tok_embd.row_bytes), a_int(DF_BF16_LN_BASE), a_f32(s->dflash_eps),
        a_view(s->d_df_in, 0, 16),
        a_view(s->tok_embd.dev, 0, s->tok_embd.u16_count),
        a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_df_bf16, DF_BF16_MASK_OFF * 2ULL, 2048),
        a_view(s->d_df_bf16, 0, DF_BF16_TOTAL_U16),
        a_view(s->d_df_x, 0, 8 * 2048),
        a_view(s->d_df_n, 0, 8 * 2048)
    };
    if (q4_call(s, Q4K_DF_EMBED_BLOCK, 8, 11, ae)) return 1;

    for (int l = 0; l < QWEN4_DFLASH_LAYERS; l++) {
        int64_t l_q8 = DF_Q8S_FC_BLKS + (int64_t)l * DF_Q8S_LAYER_STRIDE;
        int ln_base  = DF_BF16_LN_BASE + l * DF_BF16_LN_STRIDE;

        if (q4_launch_df_mma_q8s(s, 512, 2048, 8, s->d_df_q8s_qs, l_q8 + DF_Q8S_AC_OFF,
                                 s->d_df_q8s_ds, DF_Q8S_TOTAL_BLKS, s->d_df_n, 0, s->d_df_cproj, 0)) return 1;
        PcArg acp[5] = {
            a_int((2 * l + 0) * 8192), a_view(s->d_df_n, 0, 8 * 2048),
            a_view(s->d_df_cproj, 0, 8 * 512),
            a_view(s->d_df_bf16, DF_BF16_BASEK_OFF * 2ULL, 81920),
            a_view(s->d_df_y, 0, 8 * 2048)
        };
        if (q4_call(s, Q4K_DF_CONV_PREPARE, 8, 5, acp)) return 1;

        if (q4_launch_df_mma_q8s(s, 2560, 2048, 8, s->d_df_q8s_qs, l_q8 + DF_Q8S_QKV_OFF,
                                 s->d_df_q8s_ds, DF_Q8S_TOTAL_BLKS, s->d_df_y, 0, s->d_df_f32_scr, 0)) return 1;
        PcArg aqk[10] = {
            a_int(ln_base + 4096), a_int(ln_base + 4224), a_f32(s->dflash_eps),
            a_view(s->d_df_in, 0, 8), a_view(s->d_df_f32_scr, 0, 8 * 2560),
            a_view(s->d_df_bf16, 0, DF_BF16_TOTAL_U16), a_view(s->d_df_inv_freq, 0, 128),
            a_view(s->d_df_q, 0, 8 * 2048), a_view(s->d_df_k, 0, 8 * 256), a_view(s->d_df_v, 0, 8 * 256)
        };
        if (q4_call(s, Q4K_DF_QK_NORM_ROPE, 160, 10, aqk)) return 1;

        PcArg asw[8] = {
            a_int(l * QWEN4_DFLASH_RING_CAP * 256), a_view(s->d_df_in, 0, 8),
            a_view(s->d_df_q, 0, 8 * 2048), a_view(s->d_df_k, 0, 8 * 256),
            a_view(s->d_df_v, 0, 8 * 256), a_view(s->d_df_k_ring, 0, 5 * 2048 * 256),
            a_view(s->d_df_v_ring, 0, 5 * 2048 * 256), a_view(s->d_df_swa_ws, 0, 32 * 128 * 132)
        };
        if (q4_call(s, Q4K_DF_SWA_SPLIT, 256, 8, asw)) return 1;

        PcArg amg[2] = { a_view(s->d_df_swa_ws, 0, 32 * 128 * 132), a_view(s->d_df_y, 0, 8 * 2048) };
        if (q4_call(s, Q4K_DF_SWA_MERGE, 128, 2, amg)) return 1;

        if (q4_launch_df_mma_q8s(s, 2048, 2048, 8, s->d_df_q8s_qs, l_q8 + DF_Q8S_O_OFF,
                                 s->d_df_q8s_ds, DF_Q8S_TOTAL_BLKS, s->d_df_y, 0, s->d_df_f32_scr, 0)) return 1;
        PcArg acf[10] = {
            a_int((2 * l + 0) * 8192), a_int(ln_base + 2048), a_int(0), a_f32(s->dflash_eps),
            a_view(s->d_df_f32_scr, 0, 8 * 2048), a_view(s->d_df_cproj, 0, 8 * 512),
            a_view(s->d_df_bf16, DF_BF16_BASEK_OFF * 2ULL, 81920), a_view(s->d_df_x, 0, 8 * 2048),
            a_view(s->d_df_bf16, 0, DF_BF16_TOTAL_U16), a_view(s->d_df_n, 0, 8 * 2048)
        };
        if (q4_call(s, Q4K_DF_CONV_FINISH_NORM, 8, 10, acf)) return 1;

        if (q4_launch_df_mma_q8s(s, 512, 2048, 8, s->d_df_q8s_qs, l_q8 + DF_Q8S_MC_OFF,
                                 s->d_df_q8s_ds, DF_Q8S_TOTAL_BLKS, s->d_df_n, 0, s->d_df_cproj, 0)) return 1;
        PcArg mcp[5] = {
            a_int((2 * l + 1) * 8192), a_view(s->d_df_n, 0, 8 * 2048),
            a_view(s->d_df_cproj, 0, 8 * 512),
            a_view(s->d_df_bf16, DF_BF16_BASEK_OFF * 2ULL, 81920),
            a_view(s->d_df_y, 0, 8 * 2048)
        };
        if (q4_call(s, Q4K_DF_CONV_PREPARE, 8, 5, mcp)) return 1;

        if (q4_launch_df_mma_q8s(s, 12288, 2048, 8, s->d_df_q8s_qs, l_q8 + DF_Q8S_GU_OFF,
                                 s->d_df_q8s_ds, DF_Q8S_TOTAL_BLKS, s->d_df_y, 0, s->d_df_f32_scr, 0)) return 1;
        PcArg asg[2] = { a_view(s->d_df_f32_scr, 0, 8 * 12288), a_view(s->d_df_mlp_h, 0, 8 * 6144) };
        if (q4_call(s, Q4K_DF_SWIGLU_BF16, 192, 2, asg)) return 1;

        if (q4_launch_df_mma_q8s(s, 2048, 6144, 8, s->d_df_q8s_qs, l_q8 + DF_Q8S_DN_OFF,
                                 s->d_df_q8s_ds, DF_Q8S_TOTAL_BLKS, s->d_df_mlp_h, 0, s->d_df_f32_scr, 0)) return 1;
        int next_nw = (l + 1 < QWEN4_DFLASH_LAYERS) ? (DF_BF16_LN_BASE + (l + 1) * DF_BF16_LN_STRIDE) : DF_BF16_NORM_OFF;
        PcArg mcf[10] = {
            a_int((2 * l + 1) * 8192), a_int(next_nw), a_int((l + 1 < QWEN4_DFLASH_LAYERS) ? 0 : 1), a_f32(s->dflash_eps),
            a_view(s->d_df_f32_scr, 0, 8 * 2048), a_view(s->d_df_cproj, 0, 8 * 512),
            a_view(s->d_df_bf16, DF_BF16_BASEK_OFF * 2ULL, 81920), a_view(s->d_df_x, 0, 8 * 2048),
            a_view(s->d_df_bf16, 0, DF_BF16_TOTAL_U16), a_view(s->d_df_n, 0, 8 * 2048)
        };
        if (q4_call(s, Q4K_DF_CONV_FINISH_NORM, 8, 10, mcf)) return 1;
    }

    if (s->dflash_full_vocab) {
        int64_t n_df_elem = 7LL * 2048LL;
        int64_t full_v    = (int64_t)hp->n_vocab;
        PcArg ab2f[3] = {
            a_int(n_df_elem),
            a_view(s->d_df_n, 0, n_df_elem),
            a_view(s->d_df_f32_scr, 0, n_df_elem)
        };
        if (q4_call(s, Q4K_BF16_TO_F32_VEC, n_df_elem, 3, ab2f)) return 1;
        s->cur_gate_ctrl     = s->d_always_one;
        s->x_q8_ready_buf    = 0;
        s->x_bf16_ready_buf  = 0;
        s->x_fp8_ready_buf   = 0;
        s->x_nvfp4_ready_buf = 0;
        s->x_mxfp8_ready_buf = 0;
        int mm_rc = q4_launch_mm(s, &s->output, s->d_df_f32_scr, 0, s->d_df_logits, 0, 7, 1.0f, 0);
        s->x_q8_ready_buf    = 0;
        s->x_bf16_ready_buf  = 0;
        s->x_fp8_ready_buf   = 0;
        s->x_nvfp4_ready_buf = 0;
        s->x_mxfp8_ready_buf = 0;
        if (mm_rc) return 1;

        PcArg asp[7] = {
            a_int(256), a_int(2048), a_int(7), a_int(DF_BF16_SELPROJ_OFF / 2),
            a_view(s->d_df_bf16, 0, DF_BF16_TOTAL_U16 / 2),
            a_view(s->d_df_n, 0, 7 * 1024),
            a_view(s->d_df_gproj, 0, 7 * 256)
        };
        if (q4_call(s, Q4K_MMA_BF16_U32, 8, 7, asp)) return 1;

        PcArg as1[5] = {
            a_int(full_v), a_view(s->d_df_logits, 0, 7LL * full_v),
            a_view(s->d_grids, 0, 1),
            a_view(s->d_df_s1_vals, 0, 7 * 512), a_view(s->d_df_s1_ids, 0, 7 * 512)
        };
        if (q4_call(s, Q4K_DF_TOPK16_S1, 224, 5, as1)) return 1;
    } else {
        if (s->mtp_dvocab_ready == 2) {
            int64_t dv_u32 = ((int64_t)Q4_DVOCAB_SIZE / 4) * (2048 / 256) * 148LL;
            PcArg adv4[6] = {
                a_int(Q4_DVOCAB_SIZE), a_int(2048), a_int(7),
                a_view(s->d_mtp_dvocab_qs, 0, dv_u32),
                a_view(s->d_df_n, 0, 7 * 1024),
                a_view(s->d_df_logits, 0, 7 * Q4_DVOCAB_SIZE)
            };
            if (q4_call(s, Q4K_DF_MMA_Q4S4_B8, (Q4_DVOCAB_SIZE + 63) >> 6, 6, adv4)) return 1;
        } else if (s->mtp_dvocab_ready == 3) {
            int64_t n_df_elem = 7LL * 2048LL;
            PcArg ab2f[3] = {
                a_int(n_df_elem),
                a_view(s->d_df_n, 0, n_df_elem),
                a_view(s->d_df_f32_scr, 0, n_df_elem)
            };
            if (q4_call(s, Q4K_BF16_TO_F32_VEC, n_df_elem, 3, ab2f)) return 1;
            s->cur_gate_ctrl     = s->d_always_one;
            s->x_q8_ready_buf    = 0;
            s->x_bf16_ready_buf  = 0;
            s->x_fp8_ready_buf   = 0;
            s->x_nvfp4_ready_buf = 0;
            s->x_mxfp8_ready_buf = 0;
            int mm_rc = q4_launch_mm(s, &s->dvocab_head, s->d_df_f32_scr, 0, s->d_df_logits, 0, 7, 1.0f, 0);
            s->x_q8_ready_buf    = 0;
            s->x_bf16_ready_buf  = 0;
            s->x_fp8_ready_buf   = 0;
            s->x_nvfp4_ready_buf = 0;
            s->x_mxfp8_ready_buf = 0;
            if (mm_rc) return 1;
        } else {
            if (q4_launch_df_mma_q8s(s, Q4_DVOCAB_SIZE, 2048, 7, s->d_mtp_dvocab_qs, 0,
                                     s->d_mtp_dvocab_ds, (int64_t)Q4_DVOCAB_SIZE * 64LL,
                                     s->d_df_n, 0, s->d_df_logits, 0)) return 1;
        }

        if (q4_launch_df_mma_q8s(s, QWEN4_DFLASH_MAX_SUPP, 2048, 7, s->d_df_supp_qs, 0,
                                 s->d_df_supp_ds, 512LL * 64LL, s->d_df_n, 0, s->d_df_supp_lg, 0)) return 1;

        PcArg asp[7] = {
            a_int(256), a_int(2048), a_int(7), a_int(DF_BF16_SELPROJ_OFF / 2),
            a_view(s->d_df_bf16, 0, DF_BF16_TOTAL_U16 / 2),
            a_view(s->d_df_n, 0, 7 * 1024),
            a_view(s->d_df_gproj, 0, 7 * 256)
        };
        if (q4_call(s, Q4K_MMA_BF16_U32, 8, 7, asp)) return 1;

        PcArg as1[5] = {
            a_int(Q4_DVOCAB_SIZE), a_view(s->d_df_logits, 0, 7 * Q4_DVOCAB_SIZE),
            a_view(s->d_dvocab_ids, 0, Q4_DVOCAB_SIZE),
            a_view(s->d_df_s1_vals, 0, 7 * 512), a_view(s->d_df_s1_ids, 0, 7 * 512)
        };
        if (q4_call(s, Q4K_DF_TOPK16_S1, 224, 5, as1)) return 1;
    }

    PcArg as2[7] = {
        a_view(s->d_df_in, 0, 8),
        a_view(s->d_df_s1_vals, 0, 7 * 512), a_view(s->d_df_s1_ids, 0, 7 * 512),
        a_view(s->d_df_supp_lg, 0, 7 * 512), a_view(s->d_df_supp_ids, 0, 512),
        a_view(s->d_df_topk_vals, 0, 7 * 16), a_view(s->d_df_topk_ids, 0, 7 * 16)
    };
    if (q4_call(s, Q4K_DF_TOPK16_S2, 7, 7, as2)) return 1;

    PcArg asc[11] = {
        a_view(s->d_df_in, 0, 8),
        a_view(s->d_df_topk_vals, 0, 7 * 16), a_view(s->d_df_topk_ids, 0, 7 * 16),
        a_view(s->d_df_gproj, 0, 7 * 256),
        a_view(s->d_df_pred_cb, 0, (int64_t)hp->n_vocab * 256),
        a_view(s->d_df_succ_cb, 0, (int64_t)hp->n_vocab * 256),
        a_view(s->d_df_in, 64ULL, 8),
        a_view(s->d_df_out, 0, 8), a_view(s->d_df_out, 32ULL, 8),
        a_view(s->d_df_out, 64ULL, 112), a_view(s->d_df_out, 512ULL, 112)
    };
    return q4_call(s, Q4K_DF_SELECT_CANDS, 1, 11, asc);
}

static int q4_capture_dflash_draft_graph(Qwen4Session *s) {
    if (!s || !s->dflash_ready || pc_capture_begin(s->stream) != PC_OK) return 1;
    s->graph_captured_this_step = 1;
    int cerr = q4_emit_dflash_draft_pass(s);
    s->active_stream = s->stream;
    if (!cerr && pc_capture_end(s->stream, &s->dflash_draft_graph) == PC_OK) return 0;
    PcGraph dummy = NULL;
    pc_capture_end(s->stream, &dummy);
    if (dummy) pc_graph_free(dummy);
    s->dflash_draft_graph = NULL;
    return 1;
}

static int q4_run_dflash_draft_block_ex(Qwen4Session *s, int32_t anchor_token, float temp,
                                        int clamp_len, const int32_t *clamp_seeds,
                                        const float u_draws_7[7], int need_dist, double *out_draft_sec) {
    const double t0 = q4_now_ms();
    q4_df_note_tokens(s, &anchor_token, 1);
    if (clamp_len > 0 && clamp_seeds) q4_df_note_tokens(s, clamp_seeds, clamp_len);
    if (q4_df_sync_supplement_gpu(s) != 0) return -1;

    uint32_t tbits = 0;
    if (temp > 1e-6f) memcpy(&tbits, &temp, sizeof tbits);
    if (clamp_len < 0) clamp_len = 0;
    if (clamp_len > 6) clamp_len = 6;
    Q4DFlashPinned *pin = s->h_df_pinned;
    pin->in.ctrl[0] = anchor_token;
    pin->in.ctrl[1] = s->pos;
    pin->in.ctrl[2] = s->dflash_min_pos;
    pin->in.ctrl[3] = (int32_t)tbits;
    pin->in.ctrl[4] = (int32_t)s->dflash_supp.count;
    pin->in.ctrl[5] = s->dflash_pos;
    pin->in.ctrl[6] = (int32_t)((uint32_t)clamp_len | (8u << 8));
    pin->in.ctrl[7] = s->dflash_is_causal;
    for (int c = 0; c < 8; c++) {
        pin->in.ctrl[8 + c] = (c < clamp_len && clamp_seeds) ? clamp_seeds[c] : 0;
    }
    memcpy(pin->in.u_draws, u_draws_7, 7ULL * sizeof(float));
    pin->in.u_draws[7] = 0.0f;

    if (pc_upload(s->d_df_in, &pin->in, sizeof pin->in, s->stream) != PC_OK) return -1;

    int can_graph = (s->use_cuda_graph && !pc_prof_active() && !s->has_legacy_lora_binds) ? 1 : 0;
    if (can_graph && !s->dflash_draft_graph) {
        if (q4_capture_dflash_draft_graph(s) != 0) can_graph = 0;
        else if (s->shared_weights) s->shared_weights->cuda_graph_captures_total++;
    }
    if (can_graph && s->dflash_draft_graph) {
        if (pc_replay(s->dflash_draft_graph, s->stream) != PC_OK) return -1;
        if (s->shared_weights) s->shared_weights->cuda_graph_launches_total++;
    } else {
        if (q4_emit_dflash_draft_pass(s) != 0) return -1;
    }

    size_t dl_b = need_dist ? sizeof(pin->out) : 544ULL;
    if (pc_download(&pin->out, s->d_df_out, dl_b, s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) return -1;
    if (out_draft_sec) *out_draft_sec = (q4_now_ms() - t0) * 1e-3;
    return 0;
}

static void q4_warm_spec_graphs(Qwen4Session *s) {
    if (!s || !s->use_cuda_graph || (!s->mtp_loaded && !s->dflash_ready) || s->has_legacy_lora_binds || pc_prof_active()) return;
    if (s->dflash_ready) {
        int k_lim = (s->draft_k_default > 0) ? s->draft_k_default : Q4_MAX_DRAFT;
        if (k_lim > Q4_MAX_DRAFT) k_lim = Q4_MAX_DRAFT;
        s->graph_dense_mode = 1;
        s->graph_btiles     = 0;
        (void)q4_capture_verify_graph(s, 0, 1, 0, 0);
        if (s->use_dvocab_lm_head) (void)q4_capture_verify_graph(s, 2, 1, 0, 0);
        for (int nt = 2; nt <= k_lim + 1 && nt <= Q4_VERIFY_SLOTS && s->use_cuda_graph; nt++) {
            (void)q4_capture_verify_graph(s, 1, nt, 1, 0);
            if (s->use_dvocab_lm_head && s->use_cuda_graph) (void)q4_capture_verify_graph(s, 3, nt, 1, 0);
        }
        for (int nr = 1; nr <= k_lim + 1 && nr <= Q4_VERIFY_SLOTS && s->use_cuda_graph; nr++) {
            (void)q4_capture_dflash_ctx_graph(s, nr);
        }
        (void)q4_capture_dflash_draft_graph(s);
        return;
    }
    int k_lim = (s->draft_k_default > 0) ? s->draft_k_default : 4;
    if (k_lim > Q4_MTP_CHAIN_MAX) k_lim = Q4_MTP_CHAIN_MAX;
    s->graph_dense_mode    = 1;
    s->graph_btiles        = 0;
    s->mtp_graph_dense     = 1;
    s->mtp_graph_btiles    = 0;
    s->mtp_graph_chain_max = k_lim;
    (void)q4_capture_verify_graph(s, 0, 1, 0, 0);
    if (s->use_dvocab_lm_head) (void)q4_capture_verify_graph(s, 2, 1, 0, 0);
    for (int nt = 2; nt <= k_lim + 1 && nt <= Q4_VERIFY_SLOTS && s->use_cuda_graph; nt++) {
        (void)q4_capture_verify_graph(s, 1, nt, 1, 0);
        if (s->use_dvocab_lm_head && s->use_cuda_graph) (void)q4_capture_verify_graph(s, 3, nt, 1, 0);
    }
    if (s->sm90_fp8_moe_ready || s->sm120_nvfp4_moe_ready) return;
    int dv = s->mtp_dvocab_ready ? 1 : 0;
    for (int pa = 0; pa <= k_lim && pa <= Q4_MAX_DRAFT; pa++) {
        (void)q4_capture_mtp_draft_graph(s, dv, pa, 0, k_lim);
    }
}

static int q4_run_gpu_chained_draft(Qwen4Session *s, int32_t current_token, int K_max, int use_dv,
                                    int32_t *out_draft, int32_t *out_id2, float *out_p1, float *out_p2, int *out_k) {
    if (s->sm90_fp8_moe_ready || s->sm120_nvfp4_moe_ready) return -1;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int P = s->pos;
    const int64_t n_embd = hp->n_embd;
    const int64_t hc     = hp->hc_count;
    const int64_t hc_dim = hp->hc_dim;
    int lg_mode = use_dv ? 2 : 1;

    if (q4_ensure_kv_capacity(s, (P + K_max + 2 <= s->max_ctx) ? (P + K_max + 2) : s->max_ctx) != 0) return -1;

    if (s->mtp_pend_a > 0 &&
        (s->mtp_pend_pos + s->mtp_pend_a != (P - 1) ||
         s->mtp_pend_mrope + s->mtp_pend_a != s->mtp_mrope_pos ||
         s->mtp_pend_a > Q4_MAX_DRAFT)) {
        if (q4_flush_mtp_pending(s) != 0) return -1;
    }

    int pa = s->mtp_pend_a;
    s->mtp_pend_a = 0;

    int ml = (int)hp->n_layer;
    int m_max_keep = (int)(hp->indexer_top_k / 4);
    int m_blocks   = (P + K_max + 4) / 4;
    int m_dense    = (s->disable_qsa || (int)hp->compress_ratios[ml] <= 1 || m_blocks <= m_max_keep) ? 1 : 0;
    int m_btiles   = m_dense ? 0 : (((m_blocks + 255) & ~255) / 4);
    int can_graph  = (s->use_cuda_graph && !pc_prof_active() && !s->has_legacy_lora_binds) ? 1 : 0;

    int cap_k = K_max;
    if (cap_k < 1) cap_k = 1;
    if (cap_k > Q4_MTP_CHAIN_MAX) cap_k = Q4_MTP_CHAIN_MAX;

    if (can_graph && (s->mtp_graph_dense != m_dense || s->mtp_graph_btiles != m_btiles ||
                      s->mtp_graph_chain_max < cap_k)) {
        q4_destroy_mtp_graphs(s);
        s->mtp_graph_dense     = m_dense;
        s->mtp_graph_btiles    = m_btiles;
        s->mtp_graph_chain_max = cap_k;
    }

    float fstate[8] = {
        1.0f, 1.0f, s->mtp_b_step_1, s->mtp_b_step_1,
        use_dv ? s->mtp_b_draft_dv : s->mtp_b_draft_full,
        s->mtp_b_moe_1, 0.0f, 0.0f
    };
    int32_t ctrl[24];
    memset(ctrl, 0, sizeof ctrl);
    ctrl[0] = 1;
    ctrl[1] = 0;
    ctrl[2] = P - 1;
    ctrl[3] = s->mtp_mrope_pos;
    ctrl[4] = (pa > 0) ? (K_max - 1) : K_max;
    ctrl[5] = (pa > 0) ? 1 : 0;
    ctrl[6] = QWEN4_TOK_IM_END;
    ctrl[7] = QWEN4_TOK_ENDOFTEXT;
    ctrl[8] = current_token;
    ctrl[16] = -1;
    ctrl[17] = -1;

    if (pc_upload(s->d_draft_ctrl,   ctrl,   sizeof ctrl,   s->stream) != PC_OK ||
        pc_upload(s->d_draft_fstate, fstate, sizeof fstate, s->stream) != PC_OK) {
        return -1;
    }

    (void)n_embd; (void)hc; (void)hc_dim; (void)lg_mode;
    if (pa > 0) {
        int n_init = pa + 1;
        int32_t fused_toks[Q4_MTP_PEND_CAP + 1];
        for (int m = 0; m < pa; m++) fused_toks[m] = s->mtp_pend_toks[m];
        fused_toks[pa] = current_token;

        int32_t pos_host[(Q4_MTP_PEND_CAP + 2) * 3 + 4];
        memset(pos_host, 0, sizeof pos_host);
        for (int i = 0; i < n_init; i++) {
            int32_t p = (int32_t)(s->mtp_pend_mrope + i);
            pos_host[i * 3 + 0] = p;
            pos_host[i * 3 + 1] = p;
            pos_host[i * 3 + 2] = p;
        }
        pos_host[n_init * 3] = (int32_t)s->mtp_pend_pos;
        if (pc_upload(s->d_tok_ids, fused_toks, (size_t)n_init * sizeof(int32_t), s->stream) != PC_OK ||
            pc_upload(s->d_pos3d, pos_host, (size_t)(n_init * 3 + 4) * sizeof(int32_t), s->stream) != PC_OK) {
            return -1;
        }
    }

    if (can_graph) {
        int g_cap = (s->mtp_graph_chain_max >= cap_k) ? s->mtp_graph_chain_max : cap_k;
        if (!s->mtp_init_graphs[use_dv][pa]) {
            if (q4_capture_mtp_draft_graph(s, use_dv, pa, m_btiles, g_cap) != 0) {
                can_graph = 0;
            } else if (s->shared_weights) {
                s->shared_weights->cuda_graph_captures_total++;
            }
        }
        if (can_graph && s->mtp_init_graphs[use_dv][pa]) {
            if (pc_replay(s->mtp_init_graphs[use_dv][pa], s->stream) != PC_OK) return -1;
            if (s->shared_weights) s->shared_weights->cuda_graph_launches_total++;
        }
    }
    if (!can_graph) {
        if (q4_emit_mtp_draft_pass(s, use_dv, pa, m_btiles, cap_k)) return -1;
    }

    if (pc_download(s->h_step_meta, s->d_draft_ctrl, 24 * sizeof(int32_t), s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) {
        return -1;
    }

    int n_drafted = (int)s->h_step_meta[1];
    if (n_drafted < 1) n_drafted = 1;
    if (n_drafted > K_max) n_drafted = K_max;
    int tok_base = (pa > 0) ? 8 : 9;
    for (int j = 0; j < n_drafted; j++) {
        int32_t cand = s->h_step_meta[tok_base + j];
        if (cand < 0 || cand >= (int)hp->n_vocab) cand = 0;
        out_draft[j] = cand;
    }
    for (int j = 0; j < 2; j++) {
        uint32_t b1 = (uint32_t)s->h_step_meta[18 + j];
        uint32_t b2 = (uint32_t)s->h_step_meta[20 + j];
        float p1 = 0.0f, p2 = 0.0f;
        memcpy(&p1, &b1, sizeof p1);
        memcpy(&p2, &b2, sizeof p2);
        if (out_id2) out_id2[j] = s->h_step_meta[16 + j];
        if (out_p1)  out_p1[j]  = p1;
        if (out_p2)  out_p2[j]  = p2;
    }
    *out_k = n_drafted;
    return 0;
}

static int qwen4_step_mtp_dflash(Qwen4Session *s,
                                 int32_t current_token,
                                 int K_max,
                                 const Qwen4SampleParams *sample_params,
                                 uint64_t *rng_state,
                                 int32_t *out_accepted_tokens,
                                 int32_t *out_bonus_token) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int V = (int)hp->n_vocab;
    if (K_max > Q4_MAX_DRAFT) K_max = Q4_MAX_DRAFT;
    if (K_max <= 0 || s->pos < 1 || s->pos + K_max + 2 > s->max_ctx ||
        (s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, current_token))) {
        if (qwen4_step(s, current_token, 1) != 0) return -1;
        int32_t nxt = qwen4_sample(s, sample_params, rng_state);
        if (nxt < 0) return -1;
        *out_bonus_token = nxt;
        return 0;
    }
    if (q4_ensure_kv_capacity(s, (s->pos + K_max + 4 <= s->max_ctx) ? (s->pos + K_max + 4) : s->max_ctx) != 0) return -1;
    if (s->gdn_rank1_pending_a > 0 && q4_flush_gdn_rank1(s) != 0) return -1;

    const double t_round0 = q4_now_ms();
    const int P      = s->pos;
    const int mr0    = s->mrope_pos;
    const int greedy = q4_is_greedy_params(sample_params);
    const int has_pen = q4_has_penalties_ex(sample_params, K_max + 1);
    const float temp = (sample_params && sample_params->temperature > 1e-6f) ? sample_params->temperature : 1.0f;
    const float inv_temp = 1.0f / temp;
    const int p_topk = sample_params ? sample_params->top_k : 0;
    const float p_topp = (sample_params && sample_params->top_p > 0.0f && sample_params->top_p < 1.0f) ? sample_params->top_p : 1.0f;

    uint64_t local_rng = 0xfeedfacecafebeefULL;
    uint64_t *rp = rng_state ? rng_state : &local_rng;
    int32_t draft_toks[Q4_MAX_DRAFT] = {0};
    int32_t verify_batch[Q4_VERIFY_SLOTS] = {0};
    verify_batch[0] = current_token;

    int K = 0, used_lookup = 0, lookup_win = 0, has_sel_dist = 0;
    int hybrid_m = 0;
    int32_t hybrid_seeds[Q4_MAX_DRAFT + 1] = {0};
    int32_t l_out[Q4_MAX_DRAFT + 1] = {0};
    int32_t full_dist_ids[Q4_MAX_DRAFT * 16] = {0};
    float   full_dist_probs[Q4_MAX_DRAFT * 16] = {0};
    coax_v_t_Q4SpecController vsc = { &s->spec_ctrl, 1 };
    if (s->lookup_ready && s->suffix_enabled && s->live_tokens && s->live_len >= P) {
        s->live_tokens[P] = current_token;
        coax_v_t_Q4PromptLookupState vls = { &s->lookup_state, 1 };
        coax_v_s32 vctx = { s->live_tokens, P + 1 };
        coax_v_u64 vlk  = { s->lookup_keys, 3LL * Q4_LOOKUP_CAP };
        coax_v_u32 vle  = { s->lookup_ends, 3LL * Q4_LOOKUP_CAP };
        coax_v_s32 vlo  = { l_out, Q4_MAX_DRAFT };
        coax_t_Q4PromptLookupProposal lprop = q4_prompt_lookup_propose(vls, vctx, K_max, Q4_LOOKUP_CAP, vlk, vle, vlo);
        coax_t_Q4SpecDecision bdec = q4_spec_ctrl_try_lookup_bypass(vsc, lprop, K_max);
        if (bdec.status == 0 && bdec.bypass_gpu_draft && bdec.k > 0) {
            K = (int)bdec.k;
            if (K > K_max) K = K_max;
            for (int j = 0; j < K; j++) draft_toks[j] = l_out[j];
            s->lookup_state.proposal_len = K;
            used_lookup = 1;
            lookup_win  = (int)lprop.window;
        } else {
            if (lprop.count > 0 && lprop.count < K_max) {
                hybrid_m = (int)lprop.count;
                if (hybrid_m > 6) hybrid_m = 6;
                for (int j = 0; j < hybrid_m; j++) hybrid_seeds[j] = l_out[j];
            }
            s->lookup_state.proposal_window = -1;
            s->lookup_state.proposal_len    = 0;
        }
    }
    if (K <= 0 && s->suffix_enabled && s->suffix_cooldown == 0 && s->ws_drafter &&
        s->live_tokens && s->live_len >= P && P >= 3) {
        int wk = qwen4_ws_drafter_propose(s->ws_drafter, s->live_tokens, P, current_token, K_max, draft_toks);
        if (wk >= K_max) {
            K = K_max;
            used_lookup = 2; lookup_win = 4;
        } else if (wk > 0) {
            hybrid_m = (wk <= 6) ? wk : 6;
            for (int j = 0; j < hybrid_m; j++) hybrid_seeds[j] = draft_toks[j];
        }
    }

    double draft_sec = 0.0;
    if (K <= 0) {
        if (s->suffix_cooldown > 0) s->suffix_cooldown--;
        int df_k_cap = (K_max <= 7) ? K_max : 7;
        int plan_blk = (df_k_cap + 1 < 8) ? 8 : (df_k_cap + 1);
        coax_rv_s32 v_hyb = { hybrid_seeds, hybrid_m };
        coax_t_Q4DFlashNgramHybridPlan hplan = q4_dflash_plan_ngram_hybrid(
            plan_blk, V, s->dflash_ck.mask_token_id, current_token, hybrid_m, v_hyb);
        int eff_clamp = (hplan.status == 0 && !hplan.bypass_dflash && hplan.clamped_ngram_count <= df_k_cap)
                      ? (int)hplan.clamped_ngram_count : 0;
        float u_draws[7];
        for (int j = 0; j < 7; j++) {
            float u = (float)q4_rng_u01(rp);
            if (u >= 1.0f) u = 0.99999994f;
            u_draws[j] = u;
        }
        if (q4_run_dflash_draft_block_ex(s, current_token, (greedy && !has_pen) ? 0.0f : temp,
                                         eff_clamp, hybrid_seeds, u_draws, !greedy, &draft_sec) != 0) return -1;
        if (s->spec_ctrl_ready) (void)q4_spec_ctrl_record_draft(vsc, draft_sec);
        K = df_k_cap;
        if (greedy && !has_pen && K > 1) {
            const char *gm_env = getenv("QWEN4_DFLASH_GAMMA");
            double gamma = (gm_env && gm_env[0]) ? atof(gm_env) : 0.0;
            if (gamma > 0.0) {
                coax_v_f32 vconf = { s->h_df_pinned->out.dist_probs, 7 };
                K = (int)q4_dflash_marginal_k(K, vconf, gamma);
            }
        }
        for (int j = 0; j < K; j++) {
            int32_t cand = (j < eff_clamp) ? hybrid_seeds[j] : s->h_df_pinned->out.drafts[j];
            if (cand < 0 || cand >= V) cand = 0;
            draft_toks[j] = cand;
            if (!greedy) {
                if (j < eff_clamp) {
                    full_dist_ids[j * 16 + 0]   = cand;
                    full_dist_probs[j * 16 + 0] = 1.0f;
                } else {
                    memcpy(&full_dist_ids[j * 16],   &s->h_df_pinned->out.dist_ids[j * 16],   16 * sizeof(int32_t));
                    memcpy(&full_dist_probs[j * 16], &s->h_df_pinned->out.dist_probs[j * 16], 16 * sizeof(float));
                }
            }
        }
        if (K_max > K && s->suffix_enabled && s->live_tokens && s->live_len >= P && P + K + 1 < s->max_ctx + Q4_MAX_BATCH) {
            s->live_tokens[P] = current_token;
            for (int m = 0; m < K; m++) s->live_tokens[P + 1 + m] = draft_toks[m];
            int ext_k = 0;
            if (s->lookup_ready) {
                coax_t_Q4PromptLookupState tmp_ls = s->lookup_state;
                coax_v_t_Q4PromptLookupState vtls = { &tmp_ls, 1 };
                coax_v_s32 vctx_e = { s->live_tokens, P + 1 + K };
                coax_v_u64 vlk_e  = { s->lookup_keys, 3LL * Q4_LOOKUP_CAP };
                coax_v_u32 vle_e  = { s->lookup_ends, 3LL * Q4_LOOKUP_CAP };
                coax_v_s32 vlo_e  = { l_out, Q4_MAX_DRAFT };
                coax_t_Q4PromptLookupProposal ep = q4_prompt_lookup_propose(vtls, vctx_e, K_max - K, Q4_LOOKUP_CAP, vlk_e, vle_e, vlo_e);
                if (ep.count > 0) {
                    ext_k = (int)ep.count;
                    if (K + ext_k > K_max) ext_k = K_max - K;
                    for (int m = 0; m < ext_k; m++) draft_toks[K + m] = l_out[m];
                }
            }
            if (ext_k == 0 && s->suffix_cooldown == 0 && s->ws_drafter && P + K >= 3) {
                ext_k = qwen4_ws_drafter_propose(s->ws_drafter, s->live_tokens, P + K, draft_toks[K - 1], K_max - K, draft_toks + K);
                if (ext_k < 0) ext_k = 0;
                if (K + ext_k > K_max) ext_k = K_max - K;
            }
            for (int m = 0; m < ext_k; m++) {
                int j = K + m;
                if (draft_toks[j] < 0 || draft_toks[j] >= V) draft_toks[j] = 0;
                if (!greedy) {
                    full_dist_ids[j * 16 + 0]   = draft_toks[j];
                    full_dist_probs[j * 16 + 0] = 1.0f;
                }
            }
            K += ext_k;
        }
        has_sel_dist = 1;
    }

    for (int j = 0; j < K; j++) {
        verify_batch[j + 1] = draft_toks[j];
        if (s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, draft_toks[j])) {
            K = j + 1;
            break;
        }
    }

    const int n_nodes = K + 1;
    /* RC-02: Use L2-pinned 40,960 dvocab_head for T=1..8 when greedy or top_k <= 64 and all draft tokens are in dvocab! */
    int use_dv_ver = (s->use_dvocab_lm_head && s->in_dvocab && !has_pen &&
                      (greedy || (p_topk >= 1 && p_topk <= 64))) ? 1 : 0;
    if (use_dv_ver && !greedy) {
        for (int j = 0; j <= K; j++) {
            int32_t tid = verify_batch[j];
            if (tid < 0 || tid >= V || !s->in_dvocab[tid]) { use_dv_ver = 0; break; }
        }
    }
    int ver_row_vocab = use_dv_ver ? Q4_DVOCAB_SIZE : V;
    int dv_full_mask = 0;
    int32_t ring_ple_prev[Q4_VERIFY_SLOTS][QWEN4_MAX_PLE_NGRAM];
    const double t_ver0 = q4_now_ms();
    if (q4_run_trunk_batch(s, verify_batch, NULL, NULL, NULL, n_nodes,
                           use_dv_ver ? 4 : 2, 1, ring_ple_prev, NULL) != 0) return -1;
    const double ver_sec = (q4_now_ms() - t_ver0) * 1e-3;

    coax_v_s32 v_draft = { draft_toks, K };
    coax_t_Q4DFlashAcceptResult vres;
    if (greedy) {
        int32_t targ32[Q4_VERIFY_SLOTS] = {0};
        float conf32[Q4_VERIFY_SLOTS] = {0};
        if (q4_gpu_argmax_rows(s, K + 1, 0, ver_row_vocab, use_dv_ver, sample_params, verify_batch, 1,
                               targ32, use_dv_ver ? conf32 : NULL) == 0) {
            if (use_dv_ver) {
                const int fb_slot = Q4_VERIFY_SLOTS - 1;
                for (int m = 0; m <= K; m++) {
                    if (conf32[m] < 0.15f) {
                        s->x_q8_ready_buf = 0; s->x_bf16_ready_buf = 0; s->x_fp8_ready_buf = 0;
                        s->x_nvfp4_ready_buf = 0; s->x_mxfp8_ready_buf = 0;
                        if (q4_launch_mm(s, &s->output, s->d_cur, (uint64_t)m * (uint64_t)s->gguf.hp.n_embd * sizeof(float),
                                         s->d_logits, (uint64_t)fb_slot * (uint64_t)V * sizeof(float), 1, 1.0f, 0)) return -1;
                        if (q4_gpu_argmax_rows(s, 1, fb_slot, V, 0, sample_params, verify_batch, 1, &targ32[m], NULL) != 0) return -1;
                        dv_full_mask |= (1 << m);
                    }
                    if (m < K && targ32[m] != draft_toks[m]) break;
                }
            }
        } else {
            if (use_dv_ver) return -1;
            if (pc_download(s->h_logits, s->d_logits, (size_t)(K + 1) * (size_t)V * sizeof(float), s->stream) != PC_OK ||
                pc_sync_stream(s->stream) != PC_OK) return -1;
            const float pres_p = sample_params ? sample_params->presence_penalty : 0.0f;
            const float freq_p = sample_params ? sample_params->frequency_penalty : 0.0f;
            for (int m = 0; m <= K; m++) {
                const float *rl = s->h_logits + (size_t)m * (size_t)V;
                int hp_m = q4_has_penalties_ex(sample_params, m + 1);
                if (hp_m) {
                    memset(s->sample_work_idx, 0, (size_t)V * sizeof(int32_t));
                    if (sample_params->recent_tokens) {
                        for (int i = 0; i < sample_params->n_recent_tokens; i++) {
                            int32_t tid = sample_params->recent_tokens[i];
                            if (tid >= 0 && tid < V) s->sample_work_idx[tid]++;
                        }
                    }
                    for (int i = 0; i <= m; i++) {
                        int32_t tid = verify_batch[i];
                        if (tid >= 0 && tid < V) s->sample_work_idx[tid]++;
                    }
                }
                int32_t best = 0;
                float best_v = -FLT_MAX;
                for (int v = 0; v < V; v++) {
                    float lv = rl[v];
                    if (hp_m && s->sample_work_idx[v] > 0) lv -= pres_p + freq_p * (float)s->sample_work_idx[v];
                    if (lv > best_v) { best_v = lv; best = v; }
                }
                targ32[m] = best;
            }
        }
        coax_v_s32 v_targ = { targ32, K + 1 };
        vres = q4_dflash_verify_greedy(K, V, v_draft, v_targ);
    } else {
        int32_t gpu_acc = 0, gpu_bon = 0;
        if (!has_pen && p_topk <= 0 && p_topp >= 0.9999f && !use_dv_ver &&
            q4_rc05_gpu_reject_sample(s, K, V, inv_temp, draft_toks, has_sel_dist,
                                      full_dist_ids, full_dist_probs,
                                      rp, &gpu_acc, &gpu_bon) == 0) {
            /* RC-05: Zero-CPU-download GPU Philox-4x32-10 Gumbel-Max rejection sampling! */
            vres.status         = 0;
            vres.accepted_count = (int64_t)gpu_acc;
            vres.bonus_token    = (int64_t)gpu_bon;
        } else {
        if (p_topk >= 1 && p_topk <= 64 &&
            q4_gpu_topk_rows(s, K + 1, 0, ver_row_vocab, use_dv_ver, p_topk, inv_temp, sample_params, verify_batch, 1) == 0) {
            const Q4SampPinned *sp_pin = (const Q4SampPinned *)s->h_samp_pinned;
            int32_t sp_ids[64]; float sp_pr[64]; int sp_cut = 0;
            int acc_n = 0; int32_t bon_id = 0;
            for (int m = 0; m <= K; m++) {
                q4_filter_or_sample_topk64(sp_pin->topk_vals + m * 64, sp_pin->topk_ids + m * 64,
                                           p_topk, p_topp, 0, NULL, sp_ids, sp_pr, &sp_cut, NULL);
                if (m < K) {
                    int32_t dt = draft_toks[m];
                    double px = 0.0, qx = has_sel_dist ? 0.0 : 1.0;
                    for (int c = 0; c < sp_cut; c++) if (sp_ids[c] == dt) { px = (double)sp_pr[c]; break; }
                    if (has_sel_dist) {
                        for (int c = 0; c < 16; c++) if (full_dist_ids[m * 16 + c] == dt) { qx += (double)full_dist_probs[m * 16 + c]; }
                    }
                    double u_a = q4_rng_u01(rp);
                    if (qx <= 1e-12 ? (px > 0.0) : (u_a * qx <= px)) { acc_n++; continue; }
                    double r_w[64], r_sum = 0.0;
                    for (int c = 0; c < sp_cut; c++) {
                        int32_t cv = sp_ids[c];
                        double qv = (!has_sel_dist && cv == dt) ? 1.0 : 0.0;
                        if (has_sel_dist) {
                            for (int d = 0; d < 16; d++) if (full_dist_ids[m * 16 + d] == cv) qv += (double)full_dist_probs[m * 16 + d];
                        }
                        double diff = (double)sp_pr[c] - qv;
                        r_w[c] = (diff > 0.0) ? diff : 0.0;
                        r_sum += r_w[c];
                    }
                    double u_s = q4_rng_u01(rp);
                    bon_id = (sp_cut > 0) ? sp_ids[0] : 0;
                    if (r_sum > 1e-12) {
                        double thr = u_s * r_sum, cdf = 0.0;
                        bon_id = sp_ids[sp_cut - 1];
                        for (int c = 0; c < sp_cut; c++) { cdf += r_w[c]; if (thr <= cdf && r_w[c] > 0.0) { bon_id = sp_ids[c]; break; } }
                    } else if (sp_cut > 0) {
                        double cdf = 0.0;
                        bon_id = sp_ids[sp_cut - 1];
                        for (int c = 0; c < sp_cut; c++) { cdf += (double)sp_pr[c]; if (u_s <= cdf) { bon_id = sp_ids[c]; break; } }
                    }
                    break;
                } else {
                    double u_s = q4_rng_u01(rp), cdf = 0.0;
                    bon_id = (sp_cut > 0) ? sp_ids[sp_cut - 1] : 0;
                    for (int c = 0; c < sp_cut; c++) { cdf += (double)sp_pr[c]; if (u_s <= cdf) { bon_id = sp_ids[c]; break; } }
                }
            }
            vres.status = 0; vres.accepted_count = acc_n; vres.bonus_token = bon_id;
        } else {
            if (!s->mtp_p_target) {
                s->mtp_p_target = (float *)malloc((size_t)Q4_VERIFY_SLOTS * (size_t)V * sizeof(float));
                if (!s->mtp_p_target) return -1;
            }
            if (pc_download(s->h_logits, s->d_logits, (size_t)(K + 1) * (size_t)V * sizeof(float), s->stream) != PC_OK ||
                pc_sync_stream(s->stream) != PC_OK) return -1;
            for (int m = 0; m <= K; m++) {
                q4_cpu_build_filtered_probs(s->h_logits + (size_t)m * (size_t)V, V, sample_params,
                                            verify_batch, m + 1, s->mtp_p_target + (size_t)m * (size_t)V, s->sample_work_idx);
            }
            double u_acc[Q4_MAX_DRAFT] = {0};
            for (int j = 0; j < K; j++) u_acc[j] = q4_rng_u01(rp);
            double u_smp = q4_rng_u01(rp);
            coax_v_s32 vd_ids   = { full_dist_ids,   has_sel_dist ? (K * 16) : 0 };
            coax_v_f32 vd_probs = { full_dist_probs, has_sel_dist ? (K * 16) : 0 };
            coax_v_f32 vp_targ  = { s->mtp_p_target, (int64_t)(K + 1) * V };
            coax_v_f64 vu_acc   = { u_acc, K };
            vres = q4_dflash_verify_stochastic(K, 16, V, v_draft, has_sel_dist ? 1 : 0,
                                               vd_ids, vd_probs, vp_targ, vu_acc, u_smp, 1e-12);
        }
        }
    }
    if (vres.status != 0) {
        q4_sess_err(s, "q4_dflash_verify failed with status %u", (unsigned)vres.status);
        return -1;
    }
    const int a = (int)vres.accepted_count;
    const int32_t bonus_tok = (int32_t)vres.bonus_token;
    if (used_lookup == 2) s->suffix_cooldown = (a == 0) ? 4 : 0;

    memcpy(s->ple_prev, ring_ple_prev[a], sizeof s->ple_prev);
    s->gdn_rank1_pending_a = (a > 0 && s->d_gdn_rank1_log) ? a : 0;
    if (a < K) {
        int has_ple_buf   = (hp->n_ple > 0 && s->d_ple_conv_hist && s->d_ring_ple_conv_hist) ? 1 : 0;
        int64_t ch_elems  = 8192LL * 3LL;
        int64_t ple_elems = hp->hc_dim * 9LL;
        int64_t tot_commit = (int64_t)s->n_recr_trunk * ch_elems + (has_ple_buf ? ple_elems : 0);
        PcBuffer ple_ring_v = has_ple_buf ? s->d_ring_ple_conv_hist : s->d_mtp_h_nextn;
        PcBuffer ple_out_v  = has_ple_buf ? s->d_ple_conv_hist      : s->d_mtp_h_nextn;
        int64_t  ple_ring_c = has_ple_buf ? ((int64_t)Q4_RING_SLOTS * ple_elems) : 1;
        int64_t  ple_out_c  = has_ple_buf ? ple_elems : 1;
        PcArg acom[21] = {
            a_int(0), a_int(0), a_int(1), a_int(a), a_int(a),
            a_int(s->n_recr_trunk), a_int(Q4_RING_SLOTS), a_int(has_ple_buf),
            a_int(0), a_int(ch_elems), a_int(ple_elems),
            a_view(s->d_ring_trunk_hc, 0, 1), a_view(s->d_mtp_h_nextn, 0, 1),
            a_view(s->d_logits, 0, 1), a_view(s->d_logits, 0, 1),
            a_view(s->d_logits, 0, 1), a_view(s->d_logits, 0, 1),
            a_view(s->d_ring_gdn_conv_hist, 0, (int64_t)s->n_recr_trunk * Q4_RING_SLOTS * ch_elems),
            a_view(s->d_gdn_conv_hist,      0, (int64_t)s->n_recr_trunk * ch_elems),
            a_view(ple_ring_v,              0, ple_ring_c),
            a_view(ple_out_v,               0, ple_out_c)
        };
        if (q4_call(s, Q4K_MTP_COMMIT_STATE, (tot_commit + 1023) / 1024, 21, acom)) return -1;
    }

    if (a > 0) q4_df_note_tokens(s, draft_toks, a);
    if (q4_launch_dflash_context_kv(s, 0, P, a + 1) != 0) return -1;

    s->pos       = P + a + 1;
    s->mrope_pos = mr0 + a + 1;
    if (s->live_tokens) {
        s->live_tokens[P] = current_token;
        for (int m = 0; m < a; m++) s->live_tokens[P + 1 + m] = draft_toks[m];
        s->live_len = s->pos;
    }
    if (s->lookup_ready) {
        int32_t obs_toks[Q4_VERIFY_SLOTS];
        for (int m = 0; m < a; m++) obs_toks[m] = draft_toks[m];
        obs_toks[a] = bonus_tok;
        coax_v_t_Q4PromptLookupState vst = { &s->lookup_state, 1 };
        coax_v_s32 vobs = { obs_toks, a + 1 };
        (void)q4_prompt_lookup_observe(vst, vobs);
    }
    if (s->spec_ctrl_ready && K > 0) {
        double tot_s = (q4_now_ms() - t_round0) * 1e-3;
        double cpu_s = tot_s - draft_sec - ver_sec;
        if (cpu_s < 0.0) cpu_s = 0.0;
        if (!s->graph_captured_this_step) (void)q4_spec_ctrl_record_step(vsc, n_nodes, ver_sec, cpu_s);
        if (used_lookup == 1) (void)q4_spec_ctrl_record_lookup(vsc, lookup_win, K, a);
        else                  (void)q4_spec_ctrl_record_mtp(vsc, K, a);
    }

    s->logits_valid     = 1;
    s->logits_synced    = 0;
    s->logits_slot      = (use_dv_ver && ((dv_full_mask & (1 << a)) != 0)) ? (Q4_VERIFY_SLOTS - 1) : a;
    s->logits_is_dvocab = (use_dv_ver && ((dv_full_mask & (1 << a)) == 0)) ? 1 : 0;
    if (out_accepted_tokens) {
        for (int j = 0; j < a; j++) out_accepted_tokens[j] = draft_toks[j];
    }
    /* Slot clones share primary's transient d_gdn_rank1_log; fold immediately so slot switches stay clean */
    if (s->is_slot_clone && s->gdn_rank1_pending_a > 0) {
        if (q4_flush_gdn_rank1(s) != 0) return -1;
    }
    *out_bonus_token = bonus_tok;
    return a;
}

typedef int (*Qwen4ExecCloseCheckFn)(void *ctx, int slot_idx,
                                     const int32_t *accepted_toks, int accepted_count,
                                     int32_t bonus_tok);

static int q4_ensure_slot_verify_ring(Qwen4Session *s) {
    if (!s) return -1;
    if (!s->is_slot_clone) {
        if (s->d_gdn_rank1_log || s->n_recr_trunk == 0) {
            if (s->d_ring_trunk_hc) return 0;
        }
    } else if (s->owns_verify_ring) {
        return 0;
    }
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    size_t gdn_conv_bytes  = (size_t)s->n_recr_trunk * 8192ULL * 3ULL * sizeof(float);
    size_t ple_conv_bytes  = (hp->n_ple > 0) ? ((size_t)hp->hc_dim * 9ULL * sizeof(float)) : 0ULL;
    size_t rank1_log_bytes = (s->n_recr_trunk > 0)
                           ? ((size_t)s->n_recr_trunk * (size_t)Q4_RING_SLOTS * (size_t)Q4_GDN_RANK1_STRIDE * sizeof(float))
                           : 0ULL;
    PcBuffer r1 = 0, rgc = 0, rpc = 0, rth = 0, mdh = 0;
    if ((rank1_log_bytes && pc_alloc(rank1_log_bytes, &r1) != PC_OK) ||
        (gdn_conv_bytes  && pc_alloc((size_t)Q4_RING_SLOTS * gdn_conv_bytes, &rgc) != PC_OK) ||
        (ple_conv_bytes  && pc_alloc((size_t)Q4_RING_SLOTS * ple_conv_bytes, &rpc) != PC_OK) ||
        pc_alloc((size_t)Q4_VERIFY_SLOTS * (size_t)hp->hc_dim * sizeof(float), &rth) != PC_OK ||
        (s->is_slot_clone && pc_alloc((size_t)hp->hc_dim * sizeof(float), &mdh) != PC_OK)) {
        if (r1)  pc_free(r1);
        if (rgc) pc_free(rgc);
        if (rpc) pc_free(rpc);
        if (rth) pc_free(rth);
        if (mdh) pc_free(mdh);
        return -1;
    }
    if (s->is_slot_clone) {
        q4_destroy_decode_graph(s);
        s->d_gdn_rank1_log      = r1;
        s->d_ring_gdn_conv_hist = rgc;
        s->d_ring_ple_conv_hist = rpc;
        s->d_ring_trunk_hc      = rth;
        s->d_mtp_draft_h        = mdh;
        s->owns_verify_ring     = 1;
    } else {
        q4_destroy_decode_graph(s);
        if (!s->d_gdn_rank1_log)      s->d_gdn_rank1_log      = r1;  else if (r1)  pc_free(r1);
        if (!s->d_ring_gdn_conv_hist) s->d_ring_gdn_conv_hist = rgc; else if (rgc) pc_free(rgc);
        if (!s->d_ring_ple_conv_hist) s->d_ring_ple_conv_hist = rpc; else if (rpc) pc_free(rpc);
        if (!s->d_ring_trunk_hc)      s->d_ring_trunk_hc      = rth; else if (rth) pc_free(rth);
    }
    return 0;
}

/* Extended C=1 speculative step supporting `--drafter auto|mtp|dflash2|ngram|off`,
   external zero-VRAM N-gram/AST/scaffold drafts, and lossless `<exec_call>` truncation!
   drafter_mode: 0=auto, 1=mtp, 2=dflash2, 3=ngram, 4=off.
   out_used_drafter: 0=off, 1=tool_scaffold, 2=ngram_ast, 3=dflash2, 4=mtp. */
int qwen4_step_mtp_ext(Qwen4Session *s,
                       int32_t current_token,
                       int draft_k,
                       int drafter_mode,
                       const int32_t *ext_draft,
                       int ext_draft_len,
                       int ext_is_scaffold,
                       Qwen4ExecCloseCheckFn exec_close_cb,
                       void *exec_close_ctx,
                       const Qwen4SampleParams *sample_params,
                       uint64_t *rng_state,
                       int32_t *out_accepted_tokens,
                       int32_t *out_bonus_token,
                       int *out_drafted_k,
                       int *out_used_drafter) {
    if (out_drafted_k) *out_drafted_k = 0;
    if (out_used_drafter) *out_used_drafter = 0;
    if (!s || !out_bonus_token) return -1;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int V = (int)hp->n_vocab;
    const int64_t hc_dim = hp->hc_dim;

    int K_max = (draft_k > 0) ? draft_k : s->draft_k_default;
    if (K_max > Q4_MAX_DRAFT) K_max = Q4_MAX_DRAFT;
    s->graph_captured_this_step = 0;

    int has_ext = (ext_draft != NULL && ext_draft_len > 0 && drafter_mode != 4) ? 1 : 0;
    if (has_ext && ext_draft_len > Q4_MAX_DRAFT) ext_draft_len = Q4_MAX_DRAFT;
    if (has_ext && ext_draft_len > K_max) K_max = ext_draft_len;

    if (drafter_mode == 4) {
        if (q4_flush_mtp_pending(s) != 0) return -1;
        if (qwen4_step(s, current_token, 1) != 0) return -1;
        int32_t nxt = qwen4_sample(s, sample_params, rng_state);
        if (nxt < 0) return -1;
        *out_bonus_token = nxt;
        return 0;
    }

    /* Ensure cloned slots own dedicated verify ring buffers BEFORE any verify CUDA Graph is captured! */
    if (s->is_slot_clone && q4_ensure_slot_verify_ring(s) != 0) {
        if (has_ext) has_ext = 0;
    }

    if (!has_ext && s->dflash_ready && (drafter_mode == 0 || drafter_mode == 2)) {
        if (out_drafted_k) *out_drafted_k = K_max;
        if (out_used_drafter) *out_used_drafter = 3;
        return qwen4_step_mtp_dflash(s, current_token, K_max, sample_params, rng_state,
                                     out_accepted_tokens, out_bonus_token);
    }
    double t_round0 = q4_now_ms();

    /* External N-gram/AST/scaffold verification works even without blk.40 MTP weights once verify ring exists! */
    if (has_ext && q4_ensure_slot_verify_ring(s) != 0) has_ext = 0;

    int can_mtp = (s->mtp_loaded && drafter_mode != 3 && drafter_mode != 2 &&
                   s->pos >= 1 && s->mtp_pos == s->pos - 1) ? 1 : 0;
    if ((!has_ext && !can_mtp) || K_max <= 0 || s->pos < 1 || s->pos + K_max + 1 > s->max_ctx) {
        if (q4_flush_mtp_pending(s) != 0) return -1;
        if (qwen4_step(s, current_token, 1) != 0) return -1;
        int32_t nxt = qwen4_sample(s, sample_params, rng_state);
        if (nxt < 0) return -1;
        *out_bonus_token = nxt;
        return 0;
    }

    /* Fold previous turn's accepted rank-1 GDN updates asynchronously before drafting! */
    if (s->gdn_rank1_pending_a > 0 && q4_flush_gdn_rank1(s) != 0) return -1;

    const int P      = s->pos;
    const int mr0    = s->mrope_pos;
    const int greedy = q4_is_greedy_params(sample_params);
    const int p_topk = sample_params ? sample_params->top_k : 0;
    const float p_topp = (sample_params && sample_params->top_p > 0.0f && sample_params->top_p < 1.0f)
                         ? sample_params->top_p : 1.0f;
    const float inv_temp = (!greedy && sample_params && sample_params->temperature > 1e-6f)
                           ? (1.0f / sample_params->temperature) : 1.0f;

    uint64_t local_rng = 0xfeedfacecafebeefULL;
    uint64_t *rp = rng_state ? rng_state : &local_rng;

    int32_t draft_toks[Q4_MAX_DRAFT] = {0};
    int32_t draft_id2[Q4_MAX_DRAFT];
    float   draft_p1[Q4_MAX_DRAFT]  = {0};
    float   draft_p2[Q4_MAX_DRAFT]  = {0};
    for (int j = 0; j < Q4_MAX_DRAFT; j++) draft_id2[j] = -1;
    int     have_runner_up = 0;
    int32_t verify_batch[Q4_VERIFY_SLOTS] = {0};
    verify_batch[0] = current_token;

    /* Sparse draft distributions (<= 64 nonzero entries per draft step; 0 heap traffic!) */
    int32_t draft_sp_ids[Q4_MAX_DRAFT][64];
    float   draft_sp_probs[Q4_MAX_DRAFT][64];
    int     draft_sp_cut[Q4_MAX_DRAFT] = {0};
    int     draft_used_full_cpu = 0;

    /* Phase 1A: External `<tool_call>`/`<exec_call>` scaffold or Workspace AST N-gram + PromptLookup! */
    int used_suffix = 0;
    int used_lookup = 0;
    int used_ext    = 0;
    int lookup_win  = 0;
    int K = 0;
    int mtp_k_cap = (K_max > Q4_MTP_CHAIN_MAX) ? Q4_MTP_CHAIN_MAX : K_max;

    if (s->spec_ctrl_ready) {
        s->spec_ctrl.max_mtp    = (mtp_k_cap > 3) ? 3 : mtp_k_cap;
        s->spec_ctrl.max_lookup = K_max;
    }

    if (has_ext) {
        for (int j = 0; j < ext_draft_len && j < K_max; j++) {
            int32_t ct = ext_draft[j];
            if (ct < 0 || ct >= V) break;
            draft_toks[K++] = ct;
            if (s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, ct)) break;
        }
        if (K > 0) used_ext = 1;
    }

    if (K == 0 && drafter_mode != 1 && s->suffix_enabled && s->ws_drafter && s->live_tokens && s->live_len >= P &&
        !(s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, current_token))) {
        K = qwen4_ws_drafter_propose(s->ws_drafter, s->live_tokens, P, current_token, K_max, draft_toks);
    }

    int look_k = 0;
    int32_t look_out[Q4_MAX_DRAFT] = {0};
    float look_prob = 0.0f;
    int64_t look_wlen = 0;
    if (K == 0 && s->suffix_enabled && s->lookup_ready && s->live_tokens && s->live_len >= P &&
        !(s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, current_token))) {
        s->live_tokens[P] = current_token;
        coax_v_t_Q4PromptLookupState vst = { &s->lookup_state, 1 };
        coax_v_s32 vctx = { s->live_tokens, P + 1 };
        coax_v_u64 vk   = { s->lookup_keys, 3LL * Q4_LOOKUP_CAP };
        coax_v_u32 ve   = { s->lookup_ends, 3LL * Q4_LOOKUP_CAP };
        coax_v_s32 vout = { look_out, K_max };
        coax_t_Q4PromptLookupProposal prop = q4_prompt_lookup_propose(vst, vctx, K_max, Q4_LOOKUP_CAP, vk, ve, vout);
        if (s->spec_ctrl_ready) {
            coax_v_t_Q4SpecController vsc_b = { &s->spec_ctrl, 1 };
            coax_t_Q4SpecDecision bdec = q4_spec_ctrl_try_lookup_bypass(vsc_b, prop, K_max);
            if (bdec.status == 0 && bdec.bypass_gpu_draft && bdec.k > 0) {
                int bk = 0;
                while (bk < (int)bdec.k && bk < K_max) {
                    int32_t cand = look_out[bk];
                    if (cand < 0 || cand >= V) break;
                    draft_toks[bk++] = cand;
                    if (s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, cand)) break;
                }
                if (bk > 0) {
                    K = bk;
                    s->lookup_state.proposal_len = K;
                    used_lookup = 1;
                    lookup_win  = (int)prop.window;
                }
            }
        }
        if (K == 0 && prop.status == 0 && prop.count > 0) {
            int lk = 0;
            if (prop.window == 2 && prop.match_len < 3 && s->lookup_state.hits.e[2] <= s->lookup_state.misses.e[2]) {
                lk = 0;
            } else {
                while (lk < (int)prop.count && lk < K_max) {
                    int32_t cand = look_out[lk];
                    if (cand < 0 || cand >= V) break;
                    lk++;
                    if (s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, cand)) break;
                }
            }
            s->lookup_state.proposal_len = lk;
            if (lk > 0) {
                look_k    = lk;
                look_prob = prop.confident ? (float)prop.prob
                          : ((prop.match_len >= 6) ? 0.90f : ((prop.match_len >= 4) ? 0.84f : 0.0f));
                look_wlen = prop.window;
            } else {
                s->lookup_state.proposal_window = -1;
            }
        }
    }

    int K_mtp_req = mtp_k_cap;
    if (K == 0 && s->spec_ctrl_ready) {
        coax_v_t_Q4SpecController vsc = { &s->spec_ctrl, 1 };
        coax_t_Q4SpecDecision dec = q4_spec_ctrl_decide(vsc, mtp_k_cap, look_k, look_prob, look_wlen);
        if (dec.status == 0) {
            if (dec.source == COAX_Q4SpecSource_lookup && dec.k > 0 && dec.k <= look_k) {
                K = (int)dec.k;
                for (int j = 0; j < K; j++) draft_toks[j] = look_out[j];
                s->lookup_state.proposal_len = K;
                used_lookup = 1;
                lookup_win  = (int)look_wlen;
            } else {
                if (look_k > 0) {
                    s->lookup_state.proposal_window = -1;
                    s->lookup_state.proposal_len    = 0;
                }
                if (dec.source == COAX_Q4SpecSource_none) {
                    if (qwen4_step(s, current_token, 1) != 0) return -1;
                    int32_t nxt = qwen4_sample(s, sample_params, rng_state);
                    if (nxt < 0) return -1;
                    double dt_s = (q4_now_ms() - t_round0) * 1e-3;
                    if (dt_s > 0.0) q4_spec_ctrl_record_step(vsc, 1, dt_s, 0.0);
                    q4_spec_ctrl_record_plain(vsc);
                    *out_bonus_token = nxt;
                    return 0;
                }
                if (dec.source == COAX_Q4SpecSource_mtp && dec.k > 0 && dec.k <= mtp_k_cap) {
                    K_mtp_req = (dec.k >= 3 && mtp_k_cap > 3) ? mtp_k_cap : (int)dec.k;
                }
            }
        }
    } else if (K == 0 && look_k > 0 && look_prob >= 0.65f) {
        K = look_k;
        for (int j = 0; j < K; j++) draft_toks[j] = look_out[j];
        used_lookup = 1;
        lookup_win  = (int)look_wlen;
    }

    if (K == 0 && drafter_mode == 3) {
        if (q4_flush_mtp_pending(s) != 0) return -1;
        if (qwen4_step(s, current_token, 1) != 0) return -1;
        int32_t nxt = qwen4_sample(s, sample_params, rng_state);
        if (nxt < 0) return -1;
        *out_bonus_token = nxt;
        return 0;
    }

    int K_mtp_orig = 0;
    if (K > 0) {
        used_suffix = 1;
        for (int j = 0; j < K; j++) {
            verify_batch[j + 1]   = draft_toks[j];
            draft_sp_ids[j][0]    = draft_toks[j];
            draft_sp_probs[j][0]  = 1.0f;
            draft_sp_cut[j]       = 1;
        }
        /* Preserve `(current_token, s->d_mtp_h_nextn)` at MTP cell `P - 1` before trunk verify! */
        if (s->mtp_loaded && s->mtp_pos == P - 1) {
            if (q4_append_mtp_pending_gpu(s, P - 1, s->mtp_mrope_pos,
                                          &current_token, s->d_mtp_h_nextn, 0, 1) != 0) {
                return -1;
            }
        }
    } else {
        if (s->suffix_cooldown > 0) s->suffix_cooldown--;

        int use_dv     = q4_should_use_dvocab_head(s, current_token);
        int lg_mode    = use_dv ? 2 : 1;
        int row_vocab  = use_dv ? Q4_DVOCAB_SIZE : V;
        int draft_topk = (p_topk > 0 && p_topk <= 64) ? p_topk : 64;

        /* Phase 1B Fast Path: Zero-sync GPU-chained `blk.40` CUDA Graph with Optimal Marginal Stopping! */
        if (greedy && !q4_has_penalties_ex(sample_params, K_mtp_req) && (hp->n_embd & 31) == 0 &&
            q4_run_gpu_chained_draft(s, current_token, K_mtp_req, use_dv,
                                     draft_toks, draft_id2, draft_p1, draft_p2, &K) == 0) {
            for (int j = 0; j < K; j++) verify_batch[j + 1] = draft_toks[j];
            K_mtp_orig     = K;
            have_runner_up = 1;
            if (K == 1 && K < K_max && s->suffix_enabled && s->lookup_ready &&
                s->live_tokens && s->live_len >= P &&
                !(s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, draft_toks[0]))) {
                s->live_tokens[P]     = current_token;
                s->live_tokens[P + 1] = draft_toks[0];
                int32_t ext_out[Q4_MAX_DRAFT] = {0};
                int ext_max = K_max - 1;
                coax_v_t_Q4PromptLookupState vst = { &s->lookup_state, 1 };
                coax_v_s32 vctx = { s->live_tokens, P + 2 };
                coax_v_u64 vk   = { s->lookup_keys, 3LL * Q4_LOOKUP_CAP };
                coax_v_u32 ve   = { s->lookup_ends, 3LL * Q4_LOOKUP_CAP };
                coax_v_s32 vout = { ext_out, ext_max };
                coax_t_Q4PromptLookupProposal prop = q4_prompt_lookup_propose(vst, vctx, ext_max, Q4_LOOKUP_CAP, vk, ve, vout);
                s->lookup_state.proposal_window = -1;
                s->lookup_state.proposal_len    = 0;
                if (prop.status == 0 && prop.count > 0 && prop.match_len >= 3) {
                    for (int e = 0; e < (int)prop.count && K < K_max; e++) {
                        int32_t cand = ext_out[e];
                        if (cand < 0 || cand >= V) break;
                        draft_toks[K] = cand;
                        verify_batch[K + 1] = cand;
                        K++;
                        if (s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, cand)) break;
                    }
                }
            }
        } else {
            float p_surv = 1.0f;
            float e_toks = 1.0f;
            float b_draft = use_dv ? s->mtp_b_draft_dv : s->mtp_b_draft_full;
            for (int j = 0; j < K_mtp_req; j++) {
                int32_t in_tok = (j == 0) ? current_token : draft_toks[j - 1];
                if (j == 0 && s->mtp_pend_a > 0) {
                    int pa = s->mtp_pend_a;
                    if (s->mtp_pend_pos + pa == (P - 1) && s->mtp_pend_mrope + pa == s->mtp_mrope_pos &&
                        pa + 1 <= Q4_MTP_PEND_CAP) {
                        s->mtp_pend_a = 0;
                        int32_t fused_toks[Q4_MTP_PEND_CAP + 1];
                        for (int m = 0; m < pa; m++) fused_toks[m] = s->mtp_pend_toks[m];
                        fused_toks[pa] = in_tok;
                        PcArg acp[5] = {
                            a_int(hc_dim), a_int(0), a_int((int64_t)pa * hc_dim),
                            a_view(s->d_mtp_h_nextn, 0, hc_dim),
                            a_view(s->d_mtp_pend_h,  0, (int64_t)Q4_MTP_PEND_CAP * hc_dim)
                        };
                        if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, acp) != 0 ||
                            q4_embed_only(s, fused_toks, pa + 1) != 0 ||
                            q4_run_mtp_batch_ex(s, s->d_inp_embd, s->d_mtp_pend_h, 0,
                                                NULL, s->mtp_pend_pos, s->mtp_pend_mrope, pa + 1,
                                                s->d_mtp_draft_h, 0, lg_mode, 0, NULL) != 0) {
                            return -1;
                        }
                    } else {
                        if (q4_flush_mtp_pending(s) != 0 ||
                            q4_embed_only(s, &in_tok, 1) != 0 ||
                            q4_run_mtp_batch_ex(s, s->d_inp_embd, s->d_mtp_h_nextn, 0,
                                                NULL, P - 1, s->mtp_mrope_pos, 1,
                                                s->d_mtp_draft_h, 0, lg_mode, 0, NULL) != 0) {
                            return -1;
                        }
                    }
                } else {
                    PcBuffer h_src  = (j == 0) ? s->d_mtp_h_nextn : s->d_mtp_draft_h;
                    int mtp_mr_j    = (j == 0) ? s->mtp_mrope_pos : (mr0 + j - 1);
                    if (q4_embed_only(s, &in_tok, 1) != 0 ||
                        q4_run_mtp_batch_ex(s, s->d_inp_embd, h_src, 0,
                                            NULL, (P - 1) + j, mtp_mr_j, 1,
                                            s->d_mtp_draft_h, 0, lg_mode, 0, NULL) != 0) {
                        return -1;
                    }
                }

                float dprob = 1.0f;
                if (greedy) {
                    if (q4_gpu_argmax_rows(s, 1, 0, row_vocab, use_dv, sample_params,
                                           verify_batch, j + 1, &draft_toks[j], &dprob) != 0) {
                        if (use_dv) {
                            if (q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, 0, 1, 1.0f, 0) != 0) return -1;
                        }
                        s->logits_valid  = 1;
                        s->logits_synced = 0;
                        s->logits_slot   = 0;
                        draft_toks[j] = qwen4_sample(s, sample_params, rp);
                        dprob = 1.0f;
                    }
                } else if (q4_gpu_topk_rows(s, 1, 0, row_vocab, use_dv, draft_topk, inv_temp,
                                            sample_params, verify_batch, j + 1) == 0) {
                    const Q4SampPinned *sp_pin = (const Q4SampPinned *)s->h_samp_pinned;
                    draft_toks[j] = q4_filter_or_sample_topk64(sp_pin->topk_vals, sp_pin->topk_ids,
                                                               draft_topk, p_topp, 1, rp,
                                                               draft_sp_ids[j], draft_sp_probs[j],
                                                               &draft_sp_cut[j], &dprob);
                } else {
                    if (!s->mtp_p_draft) {
                        s->mtp_p_draft = (float *)malloc((size_t)Q4_MAX_DRAFT * (size_t)V * sizeof(float));
                        if (!s->mtp_p_draft) return -1;
                    }
                    if (use_dv) {
                        if (q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, 0, 1, 1.0f, 0) != 0) return -1;
                    }
                    if (pc_download(s->h_logits, s->d_logits, (size_t)V * sizeof(float), s->stream) != PC_OK ||
                        pc_sync_stream(s->stream) != PC_OK) return -1;
                    float *pd = s->mtp_p_draft + (size_t)j * (size_t)V;
                    q4_cpu_build_filtered_probs(s->h_logits, V, sample_params, verify_batch, j + 1, pd, s->sample_work_idx);
                    double u = q4_rng_u01(rp);
                    double acc = 0.0;
                    int32_t chosen = V - 1;
                    for (int v = 0; v < V - 1; v++) {
                        acc += (double)pd[v];
                        if (u < acc) { chosen = v; break; }
                    }
                    draft_toks[j] = chosen;
                    dprob = pd[chosen];
                    draft_used_full_cpu = 1;
                }

                if (draft_toks[j] < 0) return -1;
                float b_prev = mtp_cycle_cost_bytes(j, s->mtp_b_step_1, b_draft, s->mtp_b_moe_1);
                int ineq_ok  = mtp_should_continue_draft(j + 1, dprob, p_surv, e_toks, b_prev, b_draft, s->mtp_b_moe_1) ? 1 : 0;
                if (j > 0 && !ineq_ok) {
                    break;
                }
                verify_batch[j + 1] = draft_toks[j];
                K = j + 1;
                p_surv *= dprob;
                e_toks += p_surv;

                float b_cur = mtp_cycle_cost_bytes(j + 1, s->mtp_b_step_1, b_draft, s->mtp_b_moe_1);
                if (j + 1 < K_max &&
                    (!ineq_ok ||
                     !mtp_should_continue_draft(j + 2, 1.0f, p_surv, e_toks, b_cur, b_draft, s->mtp_b_moe_1) ||
                     (s->tok_ready && qwen4_tokenizer_is_stop(&s->tok, draft_toks[j])))) {
                    break;
                }
            }
        }
    }
    int mtp_tentative_kv_len = used_suffix ? (P - 1) : (P + K - 1);

    /* Build Top-2 Hybrid Tree (`K5` / `K7`, up to 8 verify nodes) via `#authority` `mtp_should_branch_top2`! */
    int n_nodes = K + 1;
    int has_tree = 0;
    int64_t parent64[Q4_VERIFY_SLOTS]   = { -1, 0, 1, 2, 3, 4, 5, 6 };
    int64_t tok64[Q4_VERIFY_SLOTS]      = { 0 };
    int     node_depth[Q4_VERIFY_SLOTS] = { 0 };
    uint32_t tmasks[Q4_VERIFY_SLOTS]    = { 0 };

    tok64[0]      = (int64_t)current_token;
    parent64[0]   = -1;
    node_depth[0] = 0;
    for (int j = 0; j < K; j++) {
        tok64[j + 1]      = (int64_t)draft_toks[j];
        parent64[j + 1]   = (int64_t)j;
        node_depth[j + 1] = j + 1;
    }

    const int max_keep_b = (int)(hp->indexer_top_k / 4);
    const int can_tree = (!s->use_cuda_graph && have_runner_up && greedy && !q4_has_penalties_ex(sample_params, K_max + 2) &&
                          (s->disable_qsa || ((P + 8) / 4) <= max_keep_b) &&
                          (P + 8 <= s->max_ctx) && !getenv("QWEN4_NO_MTP_TREE"));
    if (can_tree) {
        int max_nodes = (K + 3 <= Q4_VERIFY_SLOTS) ? (K + 3) : Q4_VERIFY_SLOTS;
        for (int j = 0; j < K && j < 2 && n_nodes < max_nodes; j++) {
            int32_t sib = draft_id2[j];
            if (sib >= 0 && sib < V && sib != draft_toks[j] && draft_p1[j] < 0.72f &&
                mtp_should_branch_top2(draft_p1[j], draft_p2[j], (int64_t)n_nodes, (int64_t)max_nodes, 0.22f)) {
                int dup = 0;
                for (int u = 1; u < n_nodes; u++) {
                    if (parent64[u] == (int64_t)j && tok64[u] == (int64_t)sib) { dup = 1; break; }
                }
                if (!dup) {
                    int u = n_nodes++;
                    verify_batch[u] = sib;
                    tok64[u]        = (int64_t)sib;
                    parent64[u]     = (int64_t)j;
                    node_depth[u]   = j + 1;
                    has_tree        = 1;
                }
            }
        }
    }

    Qwen4MropePos tree_mrope[Q4_VERIFY_SLOTS];
    const Qwen4MropePos *verify_mrope = NULL;
    if (has_tree) {
        coax_v_s64 vp = { parent64, n_nodes };
        coax_v_u32 vm = { tmasks, n_nodes };
        if (!mtp_build_tree_masks(vp, n_nodes, vm)) {
            has_tree = 0;
            n_nodes  = K + 1;
        } else {
            uint32_t tm_host[16] = {0};
            int32_t  ps_host[16] = {0};
            for (int i = 0; i < n_nodes; i++) {
                tm_host[i] = tmasks[i];
                ps_host[i] = (int32_t)(parent64[i] >= 0 ? parent64[i] : 0);
                s->trunk_parent_slots[i] = (int32_t)parent64[i];
                int32_t mp = mr0 + node_depth[i];
                tree_mrope[i].t = mp;
                tree_mrope[i].h = mp;
                tree_mrope[i].w = mp;
            }
            if (pc_upload(s->d_tree_masks,   tm_host, sizeof tm_host, s->stream) != PC_OK ||
                pc_upload(s->d_parent_slots, ps_host, sizeof ps_host, s->stream) != PC_OK) {
                return -1;
            }
            s->trunk_has_tree = 1;
            verify_mrope = tree_mrope;
        }
    }

    /* Phase 2: Verify `n_nodes` (`K + 1` chain or up to `8` Top-2 tree nodes) in ONE batched trunk pass! */
    int mtp_use_dv = (s->use_dvocab_lm_head && !has_tree && greedy && !q4_has_penalties_ex(sample_params, n_nodes)) ? 1 : 0;
    int mtp_ver_v  = mtp_use_dv ? Q4_DVOCAB_SIZE : V;
    int32_t ring_ple_prev[Q4_VERIFY_SLOTS][QWEN4_MAX_PLE_NGRAM];
    int trunk_rc = q4_run_trunk_batch(s, verify_batch, NULL, NULL, verify_mrope, n_nodes,
                                      mtp_use_dv ? 4 : 2, 1, ring_ple_prev, NULL);
    s->trunk_has_tree = 0;
    if (trunk_rc != 0) {
        return -1;
    }

    /* Phase 3: Lossless `#authority` verification (`mtp_verify_tree_greedy` / `q4_mtp_verify_*`) */
    int tree_a = 0;
    int32_t tree_bonus = 0;
    int term_slot = 0;
    int needs_kv_compact = 0;
    int acc_slots[Q4_VERIFY_SLOTS] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t committed_toks[Q4_VERIFY_SLOTS] = {0};

    int64_t draft64[Q4_MAX_DRAFT] = {0};
    for (int j = 0; j < K; j++) draft64[j] = draft_toks[j];
    coax_v_s64 v_draft = { draft64, K };
    coax_t_Qwen4MtpVerifyResult vres;
    memset(&vres, 0, sizeof vres);
    int bonus_mapped_already = 0;
    int32_t mapped_bonus = 0;

    if (has_tree) {
        int32_t targ32[Q4_VERIFY_SLOTS] = {0};
        if (q4_gpu_argmax_rows(s, n_nodes, 0, V, 0, sample_params, verify_batch, 1, targ32, NULL) != 0) {
            if (pc_download(s->h_logits, s->d_logits, (size_t)n_nodes * (size_t)V * sizeof(float), s->stream) != PC_OK ||
                pc_sync_stream(s->stream) != PC_OK) return -1;
            for (int m = 0; m < n_nodes; m++) {
                const float *rl = s->h_logits + (size_t)m * (size_t)V;
                int32_t best = 0;
                float best_v = -FLT_MAX;
                for (int v = 0; v < V; v++) {
                    if (rl[v] > best_v) { best_v = rl[v]; best = v; }
                }
                targ32[m] = best;
            }
        }
        int64_t targ64[Q4_VERIFY_SLOTS] = {0};
        for (int i = 0; i < n_nodes; i++) targ64[i] = (int64_t)targ32[i];
        coax_v_s64 vp = { parent64, n_nodes };
        coax_v_s64 vt = { tok64, n_nodes };
        coax_v_s64 va = { targ64, n_nodes };
        coax_t_Qwen4MtpTreeVerifyResult tres = mtp_verify_tree_greedy(n_nodes, V, vp, vt, va);
        if (tres.status != 0) {
            q4_sess_err(s, "mtp_verify_tree_greedy failed with status %u", (unsigned)tres.status);
            return -1;
        }
        tree_a = (int)tres.accepted_count;
        tree_bonus = (int32_t)tres.next_tok;
        term_slot = (int)tres.terminal_slot;
        needs_kv_compact = tres.needs_kv_compact ? 1 : 0;
        for (int m = 0; m <= tree_a; m++) acc_slots[m] = (int)tres.accepted_slots.e[m];
        for (int m = 0; m < tree_a; m++)  committed_toks[m] = (int32_t)tres.committed_tokens.e[m];
    } else if (greedy) {
        int32_t targ32[Q4_VERIFY_SLOTS] = {0};
        float conf32[Q4_VERIFY_SLOTS] = {0};
        if (q4_gpu_argmax_rows(s, K + 1, 0, mtp_ver_v, mtp_use_dv, sample_params, verify_batch, 1,
                               targ32, mtp_use_dv ? conf32 : NULL) == 0) {
            if (mtp_use_dv) {
                const int fb_slot = Q4_VERIFY_SLOTS - 1;
                for (int m = 0; m <= K; m++) {
                    if (conf32[m] < 0.15f) {
                        s->x_q8_ready_buf = 0; s->x_bf16_ready_buf = 0; s->x_fp8_ready_buf = 0;
                        s->x_nvfp4_ready_buf = 0; s->x_mxfp8_ready_buf = 0;
                        if (q4_launch_mm(s, &s->output, s->d_cur, (uint64_t)m * (uint64_t)s->gguf.hp.n_embd * sizeof(float),
                                         s->d_logits, (uint64_t)fb_slot * (uint64_t)V * sizeof(float), 1, 1.0f, 0)) return -1;
                        if (q4_gpu_argmax_rows(s, 1, fb_slot, V, 0, sample_params, verify_batch, 1, &targ32[m], NULL) != 0) return -1;
                    }
                    if (m < K && targ32[m] != draft_toks[m]) break;
                }
            }
        } else {
            if (mtp_use_dv) return -1;
            if (pc_download(s->h_logits, s->d_logits, (size_t)(K + 1) * (size_t)V * sizeof(float), s->stream) != PC_OK ||
                pc_sync_stream(s->stream) != PC_OK) return -1;
            const float pres_p = sample_params ? sample_params->presence_penalty : 0.0f;
            const float freq_p = sample_params ? sample_params->frequency_penalty : 0.0f;
            for (int m = 0; m <= K; m++) {
                const float *rl = s->h_logits + (size_t)m * (size_t)V;
                int has_pen = q4_has_penalties_ex(sample_params, m + 1);
                if (has_pen) {
                    memset(s->sample_work_idx, 0, (size_t)V * sizeof(int32_t));
                    if (sample_params->recent_tokens) {
                        for (int i = 0; i < sample_params->n_recent_tokens; i++) {
                            int32_t tid = sample_params->recent_tokens[i];
                            if (tid >= 0 && tid < V) s->sample_work_idx[tid]++;
                        }
                    }
                    for (int i = 0; i <= m; i++) {
                        int32_t tid = verify_batch[i];
                        if (tid >= 0 && tid < V) s->sample_work_idx[tid]++;
                    }
                }
                int32_t best = 0;
                float best_v = -FLT_MAX;
                for (int v = 0; v < V; v++) {
                    float lv = rl[v];
                    if (has_pen && s->sample_work_idx[v] > 0) lv -= pres_p + freq_p * (float)s->sample_work_idx[v];
                    if (lv > best_v) { best_v = lv; best = v; }
                }
                targ32[m] = best;
            }
        }
        int64_t targ64[Q4_VERIFY_SLOTS] = {0};
        for (int m = 0; m <= K; m++) targ64[m] = targ32[m];
        coax_v_s64 v_targ = { targ64, K + 1 };
        vres = q4_mtp_verify_greedy(K, V, v_draft, v_targ);
    } else if (!draft_used_full_cpu && p_topk >= 1 && p_topk <= 64 &&
               q4_gpu_topk_rows(s, K + 1, 0, V, 0, p_topk, inv_temp, sample_params, verify_batch, 1) == 0) {
        /* Exact sparse union verification over GPU Top-64 (`U <= 580`, `< 2 us` CPU, 0 full-vocab downloads!) */
        const Q4SampPinned *sp_pin = (const Q4SampPinned *)s->h_samp_pinned;
        int32_t targ_sp_ids[Q4_VERIFY_SLOTS][64];
        float   targ_sp_probs[Q4_VERIFY_SLOTS][64];
        int     targ_sp_cut[Q4_VERIFY_SLOTS] = {0};

        int32_t u_ids[1024];
        int raw_u = 0;
        for (int j = 0; j < K; j++) {
            u_ids[raw_u++] = draft_toks[j];
            for (int c = 0; c < draft_sp_cut[j]; c++) u_ids[raw_u++] = draft_sp_ids[j][c];
        }
        for (int m = 0; m <= K; m++) {
            q4_filter_or_sample_topk64(sp_pin->topk_vals + m * 64, sp_pin->topk_ids + m * 64,
                                       p_topk, p_topp, 0, NULL,
                                       targ_sp_ids[m], targ_sp_probs[m], &targ_sp_cut[m], NULL);
            for (int c = 0; c < targ_sp_cut[m]; c++) u_ids[raw_u++] = targ_sp_ids[m][c];
        }
        qsort(u_ids, (size_t)raw_u, sizeof(int32_t), q4_cmp_i32_asc);
        int U = 0;
        for (int i = 0; i < raw_u; i++) {
            if (i == 0 || u_ids[i] != u_ids[i - 1]) u_ids[U++] = u_ids[i];
        }

        float p_draft_u[Q4_MAX_DRAFT * 1024];
        float p_targ_u[Q4_VERIFY_SLOTS * 1024];
        memset(p_draft_u, 0, (size_t)K * (size_t)U * sizeof(float));
        memset(p_targ_u,  0, (size_t)(K + 1) * (size_t)U * sizeof(float));

        int64_t draft_u64[Q4_MAX_DRAFT] = {0};
        for (int j = 0; j < K; j++) {
            draft_u64[j] = q4_bsearch_u_id(u_ids, U, draft_toks[j]);
            for (int c = 0; c < draft_sp_cut[j]; c++) {
                int ui = q4_bsearch_u_id(u_ids, U, draft_sp_ids[j][c]);
                if (ui >= 0) p_draft_u[j * U + ui] = draft_sp_probs[j][c];
            }
        }
        for (int m = 0; m <= K; m++) {
            for (int c = 0; c < targ_sp_cut[m]; c++) {
                int ui = q4_bsearch_u_id(u_ids, U, targ_sp_ids[m][c]);
                if (ui >= 0) p_targ_u[m * U + ui] = targ_sp_probs[m][c];
            }
        }

        double u_acc[Q4_MAX_DRAFT] = {0};
        for (int j = 0; j < K; j++) u_acc[j] = q4_rng_u01(rp);
        double u_smp = q4_rng_u01(rp);

        coax_v_s64 vd_u = { draft_u64, K };
        coax_v_f32 vp_d = { p_draft_u, (int64_t)K * U };
        coax_v_f32 vp_t = { p_targ_u,  (int64_t)(K + 1) * U };
        coax_v_f64 vu_a = { u_acc, K };
        vres = q4_mtp_verify_stochastic(K, U, vd_u, vp_d, vp_t, vu_a, u_smp, 1e-12);
        if (vres.status == 0 && vres.bonus_token >= 0 && vres.bonus_token < U) {
            mapped_bonus = u_ids[vres.bonus_token];
            bonus_mapped_already = 1;
        }
    } else {
        /* Unbounded `top_k == 0 || top_k > 64` fallback: scatter sparse draft into full `V` + `O(V)` target */
        if (!s->mtp_p_draft)  s->mtp_p_draft  = (float *)malloc((size_t)Q4_MAX_DRAFT * (size_t)V * sizeof(float));
        if (!s->mtp_p_target) s->mtp_p_target = (float *)malloc((size_t)Q4_VERIFY_SLOTS * (size_t)V * sizeof(float));
        if (!s->mtp_p_draft || !s->mtp_p_target) return -1;

        if (!draft_used_full_cpu) {
            memset(s->mtp_p_draft, 0, (size_t)K * (size_t)V * sizeof(float));
            for (int j = 0; j < K; j++) {
                float *pd = s->mtp_p_draft + (size_t)j * (size_t)V;
                for (int c = 0; c < draft_sp_cut[j]; c++) {
                    int32_t tid = draft_sp_ids[j][c];
                    if (tid >= 0 && tid < V) pd[tid] = draft_sp_probs[j][c];
                }
            }
        }
        if (pc_download(s->h_logits, s->d_logits, (size_t)(K + 1) * (size_t)V * sizeof(float), s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) return -1;
        for (int m = 0; m <= K; m++) {
            q4_cpu_build_filtered_probs(s->h_logits + (size_t)m * (size_t)V, V, sample_params,
                                        verify_batch, m + 1,
                                        s->mtp_p_target + (size_t)m * (size_t)V, s->sample_work_idx);
        }
        double u_acc[Q4_MAX_DRAFT] = {0};
        for (int j = 0; j < K; j++) u_acc[j] = q4_rng_u01(rp);
        double u_smp = q4_rng_u01(rp);
        coax_v_f32 vp_draft = { s->mtp_p_draft,  (int64_t)K * V };
        coax_v_f32 vp_targ  = { s->mtp_p_target, (int64_t)(K + 1) * V };
        coax_v_f64 vu_acc   = { u_acc, K };
        vres = q4_mtp_verify_stochastic(K, V, v_draft, vp_draft, vp_targ, vu_acc, u_smp, 1e-12);
    }

    int a = 0;
    int32_t bonus_tok = 0;
    if (has_tree) {
        a = tree_a;
        bonus_tok = tree_bonus;
    } else {
        if (vres.status != 0) {
            q4_sess_err(s, "q4_mtp_verify failed with status %u", (unsigned)vres.status);
            return -1;
        }
        a = (int)vres.accepted_count;
        bonus_tok = bonus_mapped_already ? mapped_bonus : (int32_t)vres.bonus_token;
        term_slot = a;
        for (int m = 0; m < a; m++) committed_toks[m] = draft_toks[m];
    }
    if (used_suffix) {
        s->suffix_cooldown = (a == 0) ? 4 : 0;
    }

    /* Lossless <exec_call> + speculative verification composition (#authority q4_spec_exec_truncate):
       If token j (0 <= j < a) inside the verified block closes </exec_call>, strictly truncate
       at j BEFORE Phase 5 state commit so ZERO post-</exec_call> tokens are emitted or retained in KV/GDN! */
    if (exec_close_cb && a > 0 && !has_tree) {
        int close_idx = exec_close_cb(exec_close_ctx, 0, committed_toks, a, bonus_tok);
        if (close_idx >= 0 && close_idx < a) {
            coax_t_Q4ExecTruncPlan tplan = q4_spec_exec_truncate(P, a, true, close_idx);
            if (tplan.status == COAX_Q4NgramStatus_ok && tplan.closed_exec) {
                bonus_tok = committed_toks[close_idx];
                a         = close_idx;
                term_slot = close_idx;
            }
        }
    }

    /* Phase 4: Consult `#authority` `q4_mtp_rollback_plan` across all 5 stateful subsystems! */
    coax_t_Qwen4MtpRollbackSpec rspec;
    memset(&rspec, 0, sizeof rspec);
    rspec.pos                  = P;
    rspec.context_length       = s->max_ctx;
    rspec.k_draft              = n_nodes - 1;
    rspec.accepted_count       = a;
    rspec.kpool                = s->disable_qsa ? 0 : 4;
    rspec.n_attn_layers        = s->n_attn_trunk;
    rspec.n_recurrent_layers   = s->n_recr_trunk;
    rspec.ssm_conv_history     = (s->n_recr_trunk > 0) ? 3 : 0;
    rspec.ple_enabled          = (hp->n_ple == 1);
    rspec.ple_conv_history     = (hp->n_ple == 1) ? 9 : 0;
    rspec.ring_capacity        = Q4_VERIFY_SLOTS + 2;
    rspec.ring_cursor          = 0;
    rspec.has_verify_ring      = 1;
    if (mtp_tentative_kv_len < P + (n_nodes - 1) - 1) {
        mtp_tentative_kv_len = P + (n_nodes - 1) - 1;
    }
    rspec.mtp_tentative_kv_len = mtp_tentative_kv_len;

    coax_t_Qwen4MtpRollbackPlan rplan = q4_mtp_rollback_plan(rspec);
    if (rplan.status != 0) {
        q4_sess_err(s, "q4_mtp_rollback_plan refused status %u", (unsigned)rplan.status);
        return -1;
    }

    /* Compact non-contiguous winning sibling branch KV + GDN rank-1 journal if needed! */
    if (needs_kv_compact && a >= 1) {
        int64_t kv_u16     = (int64_t)hp->n_head_kv * (int64_t)q4_kv_head_u16s(s->kv_mode, (int)hp->key_length);
        int64_t idx_dim    = hp->indexer_key_length;
        int64_t kv_cap_e   = (int64_t)(s->kv_cap + Q4_KV_SLACK) * kv_u16;
        int64_t iraw_cap_e = (int64_t)(s->kv_cap + Q4_KV_SLACK) * idx_dim;
        int64_t ipool_cap_e= (int64_t)((s->kv_cap + Q4_KV_SLACK) / 4 + 4) * idx_dim;
        int64_t cpos_cap_e = (int64_t)(s->kv_cap + Q4_KV_SLACK) * 3LL;

        for (int m = 1; m <= a; m++) {
            int src_s = acc_slots[m];
            if (src_s != m) {
                PcArg acp3[5] = {
                    a_int(3), a_int((int64_t)(P + src_s) * 3LL), a_int((int64_t)(P + m) * 3LL),
                    a_view(s->d_cell_pos3d, 0, cpos_cap_e), a_view(s->d_cell_pos3d, 0, cpos_cap_e)
                };
                if (q4_call(s, Q4K_COPY_S32, 3, 5, acp3)) return -1;
                for (int as = 0; as < s->n_attn_trunk; as++) {
                    PcArg ack[5] = {
                        a_int(kv_u16), a_int((int64_t)(P + src_s) * kv_u16), a_int((int64_t)(P + m) * kv_u16),
                        a_view(s->d_kv_k[as], 0, kv_cap_e), a_view(s->d_kv_k[as], 0, kv_cap_e)
                    };
                    PcArg acv[5] = {
                        a_int(kv_u16), a_int((int64_t)(P + src_s) * kv_u16), a_int((int64_t)(P + m) * kv_u16),
                        a_view(s->d_kv_v[as], 0, kv_cap_e), a_view(s->d_kv_v[as], 0, kv_cap_e)
                    };
                    PcArg acr[5] = {
                        a_int(idx_dim), a_int((int64_t)(P + src_s) * idx_dim), a_int((int64_t)(P + m) * idx_dim),
                        a_view(s->d_idx_k_raw[as], 0, iraw_cap_e), a_view(s->d_idx_k_raw[as], 0, iraw_cap_e)
                    };
                    if (q4_call(s, Q4K_COPY_U16, kv_u16, 5, ack) ||
                        q4_call(s, Q4K_COPY_U16, kv_u16, 5, acv) ||
                        q4_call(s, Q4K_COPY_U16, idx_dim, 5, acr)) return -1;
                }
                if (s->d_gdn_rank1_log && s->n_recr_trunk > 0) {
                    int64_t r1_tot = (int64_t)s->n_recr_trunk * (int64_t)Q4_RING_SLOTS * (int64_t)Q4_GDN_RANK1_STRIDE;
                    for (int gs = 0; gs < s->n_recr_trunk; gs++) {
                        int64_t lbase = (int64_t)gs * (int64_t)Q4_RING_SLOTS * (int64_t)Q4_GDN_RANK1_STRIDE;
                        PcArg ar1[5] = {
                            a_int(Q4_GDN_RANK1_STRIDE),
                            a_int(lbase + (int64_t)(src_s - 1) * (int64_t)Q4_GDN_RANK1_STRIDE),
                            a_int(lbase + (int64_t)(m - 1)     * (int64_t)Q4_GDN_RANK1_STRIDE),
                            a_view(s->d_gdn_rank1_log, 0, r1_tot),
                            a_view(s->d_gdn_rank1_log, 0, r1_tot)
                        };
                        if (q4_call(s, Q4K_COPY_F32, Q4_GDN_RANK1_STRIDE, 5, ar1)) return -1;
                    }
                }
            }
        }
        int b0_p = P / 4;
        int b1_p = (P + a + 1) / 4;
        if (b1_p > b0_p) {
            for (int il = 0; il < (int)hp->n_layer; il++) {
                const Q4CudaLayer *L = &s->layers[il];
                if (!L->is_recurrent && L->indexer_k_proj.present) {
                    int as = L->attn_slot;
                    PcArg apool[12] = {
                        a_int(b0_p), a_int(idx_dim), a_int(hp->rope_dim),
                        a_int(hp->rope_sections[1]), a_int(hp->rope_sections[2]),
                        a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                        a_view(s->d_idx_k_raw[as], 0, iraw_cap_e),
                        a_view(L->indexer_k_norm, 0, idx_dim),
                        a_view(s->d_pos3d, 0, 4),
                        a_view(s->d_cell_pos3d, 0, cpos_cap_e),
                        a_view(s->d_idx_k_pool[as], 0, ipool_cap_e)
                    };
                    if (q4_call(s, Q4K_QSA_POOL_BLOCKS, b1_p - b0_p, 12, apool)) return -1;
                }
            }
        }
    }

    /* Phase 5: Single-launch `Q4K_MTP_COMMIT_STATE` (conv + PLE + MTP handoff) + lazy rank-1 GDN fold (`0` 300 MiB ring copies!) */
    memcpy(s->ple_prev, ring_ple_prev[term_slot], sizeof s->ple_prev);
    s->gdn_rank1_pending_a = (a > 0 && s->d_gdn_rank1_log) ? a : 0;

    int do_rb        = (term_slot < n_nodes - 1) ? 1 : 0;
    int has_ple_buf  = (hp->n_ple > 0 && s->d_ple_conv_hist && s->d_ring_ple_conv_hist) ? 1 : 0;
    int64_t ch_elems = 8192LL * 3LL;
    int64_t ple_elems = hp->hc_dim * 9LL;
    int64_t hc_copy   = (s->d_mtp_h_nextn != 0 && s->d_ring_trunk_hc != 0) ? hc_dim : 0;
    PcBuffer h_next_v = (s->d_mtp_h_nextn != 0) ? s->d_mtp_h_nextn : s->d_logits;
    PcBuffer r_hc_v   = (s->d_ring_trunk_hc != 0) ? s->d_ring_trunk_hc : s->d_logits;
    int64_t tot_commit = hc_copy + (do_rb ? ((int64_t)s->n_recr_trunk * ch_elems + (has_ple_buf ? ple_elems : 0)) : 0);
    PcBuffer ple_ring_v = has_ple_buf ? s->d_ring_ple_conv_hist : h_next_v;
    PcBuffer ple_out_v  = has_ple_buf ? s->d_ple_conv_hist      : h_next_v;
    int64_t  ple_ring_c = has_ple_buf ? ((int64_t)Q4_RING_SLOTS * ple_elems) : 1;
    int64_t  ple_out_c  = has_ple_buf ? ple_elems : 1;

    if (tot_commit > 0) {
        PcArg acom[21] = {
            a_int(hc_copy), a_int(0), a_int(do_rb), a_int(term_slot), a_int(term_slot),
            a_int(s->n_recr_trunk), a_int(Q4_RING_SLOTS), a_int(has_ple_buf),
            a_int(0), a_int(ch_elems), a_int(ple_elems),
            a_view(r_hc_v,                  0, (hc_copy > 0) ? ((int64_t)Q4_VERIFY_SLOTS * hc_dim) : 1),
            a_view(h_next_v,                0, (hc_copy > 0) ? hc_dim : 1),
            a_view(s->d_logits,             0, 1),
            a_view(s->d_logits,             0, 1),
            a_view(s->d_logits,             0, 1),
            a_view(s->d_logits,             0, 1),
            a_view(s->d_ring_gdn_conv_hist, 0, (int64_t)s->n_recr_trunk * Q4_RING_SLOTS * ch_elems),
            a_view(s->d_gdn_conv_hist,      0, (int64_t)s->n_recr_trunk * ch_elems),
            a_view(ple_ring_v,              0, ple_ring_c),
            a_view(ple_out_v,               0, ple_out_c)
        };
        if (q4_call(s, Q4K_MTP_COMMIT_STATE, (tot_commit + 1023) / 1024, 21, acom)) return -1;
    }

    if (needs_kv_compact && a >= 2) {
        for (int m = 1; m < a; m++) {
            int src_s = acc_slots[m];
            if (src_s != m) {
                PcArg ach[5] = {
                    a_int(hc_dim), a_int((int64_t)src_s * hc_dim), a_int((int64_t)m * hc_dim),
                    a_view(s->d_ring_trunk_hc, 0, (int64_t)Q4_VERIFY_SLOTS * hc_dim),
                    a_view(s->d_ring_trunk_hc, 0, (int64_t)Q4_VERIFY_SLOTS * hc_dim)
                };
                if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, ach)) return -1;
            }
        }
    }

    /* Phase 6: Defer MTP KV catch-up (`P .. P + a - 1`) into `d_mtp_pend_h` (0 extra `blk.40` pass!) */
    if (s->mtp_loaded && s->mtp_pos == P - 1) {
        if (a >= 1) {
            if (q4_append_mtp_pending_gpu(s, P, mr0, committed_toks, s->d_ring_trunk_hc, 0, a) != 0) {
                return -1;
            }
        } else if (!used_suffix) {
            s->mtp_pend_a = 0;
        }
        s->mtp_pos       = P + a;
        s->mtp_mrope_pos = mr0 + a;
    }
    if (s->dflash_ready) {
        if (a > 0) q4_df_note_tokens(s, committed_toks, a);
        if (q4_launch_dflash_context_kv(s, 0, P, a + 1) != 0) return -1;
    }

    s->pos           = (int)rplan.next_pos;
    s->mrope_pos     = mr0 + a + 1;
    if (s->live_tokens) {
        s->live_tokens[P] = current_token;
        for (int m = 0; m < a; m++) s->live_tokens[P + 1 + m] = committed_toks[m];
        s->live_len = s->pos;
    }

    if (used_lookup && s->lookup_ready) {
        int32_t obs_toks[Q4_VERIFY_SLOTS];
        for (int m = 0; m < a; m++) obs_toks[m] = committed_toks[m];
        obs_toks[a] = bonus_tok;
        coax_v_t_Q4PromptLookupState vst = { &s->lookup_state, 1 };
        coax_v_s32 vobs = { obs_toks, a + 1 };
        q4_prompt_lookup_observe(vst, vobs);
    }
    if (s->spec_ctrl_ready && K > 0) {
        coax_v_t_Q4SpecController vsc = { &s->spec_ctrl, 1 };
        double dt_s = (q4_now_ms() - t_round0) * 1e-3;
        if (dt_s > 0.0 && !s->graph_captured_this_step) q4_spec_ctrl_record_step(vsc, n_nodes, dt_s, 0.0);
        if (used_lookup) {
            q4_spec_ctrl_record_lookup(vsc, lookup_win, K, a);
        } else {
            int k_rec = (K_mtp_orig > 0) ? K_mtp_orig : K;
            int a_rec = (a < k_rec) ? a : k_rec;
            q4_spec_ctrl_record_mtp(vsc, k_rec, a_rec);
        }
    }

    s->logits_valid  = 1;
    s->logits_synced = 0;
    s->logits_slot   = term_slot;
    if (out_accepted_tokens) {
        for (int j = 0; j < a; j++) out_accepted_tokens[j] = committed_toks[j];
    }
    if (out_drafted_k) *out_drafted_k = K;
    if (out_used_drafter) {
        if (used_ext) *out_used_drafter = ext_is_scaffold ? 1 : 2;
        else if (used_suffix || used_lookup) *out_used_drafter = 2;
        else *out_used_drafter = 4;
    }
    /* Slot clones that borrow primary's rank1 log fold immediately; ring-owning clones stay lazy */
    if (s->is_slot_clone && !s->owns_verify_ring && s->gdn_rank1_pending_a > 0) {
        if (q4_flush_gdn_rank1(s) != 0) return -1;
    }
    *out_bonus_token = bonus_tok;
    return a;
}

int qwen4_step_mtp(Qwen4Session *s,
                   int32_t current_token,
                   int draft_k,
                   const Qwen4SampleParams *sample_params,
                   uint64_t *rng_state,
                   int32_t *out_accepted_tokens,
                   int32_t *out_bonus_token) {
    return qwen4_step_mtp_ext(s, current_token, draft_k, 0, NULL, 0, 0,
                              NULL, NULL, sample_params, rng_state,
                              out_accepted_tokens, out_bonus_token, NULL, NULL);
}

/* ---- Wave R4-L1 (IE-10 / IE-11): Multi-Slot C=2..4 Batched CUDA-Graphed MTP Verification ---- */

static int q4_run_ple_slots_verify(Qwen4Session *s, const Q4CudaLayer *L,
                                   Qwen4Session **slots, int n_slots, int k_ver,
                                   PcBuffer d_res_in, PcBuffer d_res_out) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;
    int T_tot      = n_slots * k_ver;

    if (q4_launch_mm(s, &L->ple_key,   s->d_ple_emb, 0, s->d_ple_key_raw, 0, T_tot, 1.0f, 0)) return 1;
    if (q4_launch_mm(s, &L->ple_value, s->d_ple_emb, 0, s->d_ple_val,     0, T_tot, 1.0f, 0)) return 1;

    PcArg akn[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(s->d_ple_key_raw,  0, (int64_t)T_tot * hc_dim),
        a_view(L->ple_norm_key,   0, hc_dim),
        a_view(s->d_ple_key_norm, 0, (int64_t)T_tot * hc_dim)
    };
    PcArg aqn[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(d_res_in,          0, (int64_t)T_tot * hc_dim),
        a_view(L->ple_norm_query, 0, hc_dim),
        a_view(s->d_ple_q_norm,   0, (int64_t)T_tot * hc_dim)
    };
    if (q4_call(s, Q4K_HC_NORM, (int64_t)T_tot * hc, 6, akn)) return 1;
    if (q4_call(s, Q4K_HC_NORM, (int64_t)T_tot * hc, 6, aqn)) return 1;

    PcArg agate[6] = {
        a_int(n_embd), a_int(hc),
        a_view(s->d_ple_key_norm, 0, (int64_t)T_tot * hc_dim),
        a_view(s->d_ple_q_norm,   0, (int64_t)T_tot * hc_dim),
        a_view(s->d_ple_val,      0, (int64_t)T_tot * n_embd),
        a_view(s->d_ple_gated,    0, (int64_t)T_tot * hc_dim)
    };
    if (q4_call(s, Q4K_PLE_GATE, (int64_t)T_tot * hc, 6, agate)) return 1;

    PcArg acn[6] = {
        a_int(n_embd), a_int(hc), a_f32(hp->rms_eps),
        a_view(s->d_ple_gated,   0, (int64_t)T_tot * hc_dim),
        a_view(L->ple_norm_conv, 0, hc_dim),
        a_view(s->d_ple_conv_in, 0, (int64_t)T_tot * hc_dim)
    };
    if (q4_call(s, Q4K_HC_NORM, (int64_t)T_tot * hc, 6, acn)) return 1;

    int par_k = q4_fork_slots(s, n_slots);
    for (int j = 0; j < n_slots; j++) {
        if (par_k > 0) s->active_stream = s->slot_streams[j % par_k];
        Qwen4Session *sj = slots[j];
        uint64_t h_off = (uint64_t)(j * k_ver) * (uint64_t)hc_dim * sizeof(float);
        PcArg aconv[12] = {
            a_int(hc_dim), a_int(k_ver), a_int(1), a_int(0),
            a_view(s->d_parent_slots, 0, 16),
            a_view(s->d_ple_conv_in, h_off, (int64_t)k_ver * hc_dim),
            a_view(L->ple_conv1d,    0,     hc_dim * 4),
            a_view(sj->d_ple_conv_hist,      0, hc_dim * 9),
            a_view(sj->d_ring_ple_conv_hist, 0, (int64_t)Q4_RING_SLOTS * hc_dim * 9),
            a_view(d_res_in,         h_off, (int64_t)k_ver * hc_dim),
            a_view(s->d_ple_gated,   h_off, (int64_t)k_ver * hc_dim),
            a_view(d_res_out,        h_off, (int64_t)k_ver * hc_dim)
        };
        if (q4_call(s, Q4K_PLE_CONV_RESIDUAL, hc_dim, 12, aconv)) {
            s->active_stream = s->stream;
            return 1;
        }
    }
    if (par_k > 0 && q4_join_slots(s, par_k)) return 1;
    return 0;
}

static int q4_run_gdn_slots_verify(Qwen4Session *s, const Q4CudaLayer *L,
                                   Qwen4Session **slots, int n_slots, int k_ver,
                                   PcBuffer d_cur_in, PcBuffer d_out, PcBuffer d_inj, PcBuffer d_res_hc,
                                   int *out_did_gr_write) {
    if (out_did_gr_write) *out_did_gr_write = 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd   = hp->n_embd;
    int64_t hc       = hp->hc_count;
    int64_t hc_dim   = hp->hc_dim;
    int64_t n_kh     = hp->ssm_group_count;
    int64_t n_vh     = hp->ssm_dt_rank;
    int64_t hd       = hp->ssm_state_size;
    int64_t key_dim  = n_kh * hd;
    int64_t val_dim  = n_vh * hd;
    int64_t conv_dim = 2 * key_dim + val_dim;
    int T_tot        = n_slots * k_ver;

    int qkv_merged = L->attn_qkv_gate.present;
    int64_t qkv_stride = qkv_merged ? (conv_dim + val_dim) : conv_dim;
    PcBuffer z_buf     = qkv_merged ? s->d_qkv_buf : s->d_z_buf;
    int64_t z_stride   = qkv_merged ? (conv_dim + val_dim) : val_dim;
    int64_t z_off      = qkv_merged ? conv_dim : 0;

    int ba_merged = L->ssm_beta_alpha.present;
    int64_t ba_stride = ba_merged ? (2 * n_vh) : n_vh;
    int64_t alpha_off = ba_merged ? n_vh : 0;

    int il_gdn = (int)(L - s->layers);
    if (qkv_merged) {
        if (q4_launch_mm(s, &L->attn_qkv_gate, d_cur_in, 0, s->d_qkv_buf, 0, T_tot, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s)) {
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_GDN_QKV, d_cur_in, 0, s->d_qkv_buf, 0,
                                    T_tot, (int)n_embd, (int)conv_dim, (int)qkv_stride, 0, 0, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_ATTN_GATE, d_cur_in, 0, s->d_qkv_buf, 0,
                                    T_tot, (int)n_embd, (int)val_dim, (int)qkv_stride, (int)conv_dim, 0, 1.0f)) return 1;
        }
    } else {
        if (q4_launch_mm(s, &L->attn_qkv, d_cur_in, 0, s->d_qkv_buf, 0, T_tot, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s)) {
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_GDN_QKV, d_cur_in, 0, s->d_qkv_buf, 0,
                                    T_tot, (int)n_embd, (int)conv_dim, (int)conv_dim, 0, 0, 1.0f)) return 1;
        }
        if (q4_launch_mm(s, &L->attn_gate, d_cur_in, 0, s->d_z_buf, 0, T_tot, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s)) {
            if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_ATTN_GATE, d_cur_in, 0, s->d_z_buf, 0,
                                    T_tot, (int)n_embd, (int)val_dim, (int)val_dim, 0, 0, 1.0f)) return 1;
        }
    }
    if (ba_merged) {
        if (q4_launch_mm(s, &L->ssm_beta_alpha, d_cur_in, 0, s->d_ba_buf, 0, T_tot, 1.0f, 0)) return 1;
    } else {
        if (q4_launch_mm(s, &L->ssm_beta,  d_cur_in, 0, s->d_ba_buf,    0, T_tot, 1.0f, 0)) return 1;
        if (q4_launch_mm(s, &L->ssm_alpha, d_cur_in, 0, s->d_alpha_buf, 0, T_tot, 1.0f, 0)) return 1;
    }

    int rs = L->recr_slot;
    uint64_t ch_elems = (uint64_t)conv_dim * 3ULL;
    uint64_t st_elems = (uint64_t)n_vh * (uint64_t)hd * (uint64_t)hd;
    size_t st_elem_b  = s->gdn_use_bf16 ? sizeof(uint16_t) : sizeof(float);
    int64_t r1_off    = (int64_t)rs * (int64_t)Q4_RING_SLOTS * (int64_t)Q4_GDN_RANK1_STRIDE;
    int64_t r1_cnt    = (int64_t)s->n_recr_trunk * (int64_t)Q4_RING_SLOTS * (int64_t)Q4_GDN_RANK1_STRIDE;

    int par_k = q4_fork_slots(s, n_slots);
    for (int j = 0; j < n_slots; j++) {
        if (par_k > 0) s->active_stream = s->slot_streams[j % par_k];
        Qwen4Session *sj = slots[j];
        int t0 = j * k_ver;
        PcBuffer d_hist  = sj->d_gdn_conv_hist + (uint64_t)rs * ch_elems * sizeof(float);
        PcBuffer d_rhist = sj->d_ring_gdn_conv_hist + (uint64_t)rs * (uint64_t)Q4_RING_SLOTS * ch_elems * sizeof(float);
        PcBuffer d_state = sj->d_gdn_state + (uint64_t)rs * st_elems * (uint64_t)st_elem_b;
        uint64_t qkv_boff = (uint64_t)t0 * (uint64_t)qkv_stride * sizeof(float);
        uint64_t c_boff   = (uint64_t)t0 * (uint64_t)conv_dim * sizeof(float);
        uint64_t b_boff   = (uint64_t)t0 * (uint64_t)ba_stride * sizeof(float);
        uint64_t a_boff   = (uint64_t)t0 * (uint64_t)n_vh * sizeof(float);
        uint64_t o_boff   = (uint64_t)t0 * (uint64_t)val_dim * sizeof(float);

        PcArg acl2[11] = {
            a_int(k_ver), a_int(qkv_stride), a_int(1), a_int(0), a_f32(hp->rms_eps),
            a_view(s->d_parent_slots, 0, 16),
            a_view(s->d_qkv_buf,  qkv_boff, (int64_t)k_ver * qkv_stride),
            a_view(L->ssm_conv1d, 0,        conv_dim * 4),
            a_view(d_hist,        0,        (int64_t)ch_elems),
            a_view(d_rhist,       0,        (int64_t)Q4_RING_SLOTS * (int64_t)ch_elems),
            a_view(s->d_conv_out, c_boff,   (int64_t)k_ver * conv_dim)
        };
        if (q4_call(s, Q4K_GDN_CONV_L2, 64, 11, acl2)) { s->active_stream = s->stream; return 1; }

        PcArg astep[22] = {
            a_int(n_kh), a_int(n_vh), a_int(k_ver),
            a_int(conv_dim), a_int(ba_stride), a_int(alpha_off),
            a_int(sj->gdn_use_bf16), a_int(1), a_int(r1_off), a_int(0),
            a_view(s->d_parent_slots, 0, 16),
            a_view(s->d_tree_masks,   0, 16),
            a_view(s->d_conv_out,     c_boff, (int64_t)k_ver * conv_dim),
            a_view(s->d_ba_buf,       b_boff, (int64_t)k_ver * ba_stride),
            a_view(s->d_alpha_buf,    a_boff, (int64_t)k_ver * n_vh),
            a_int(ba_merged ? 0 : 1),
            a_view(L->ssm_a,          0, n_vh),
            a_view(L->ssm_dt_bias,    0, n_vh),
            a_view(d_state,           0, sj->gdn_use_bf16 ? (int64_t)st_elems : 1),
            a_view(d_state,           0, sj->gdn_use_bf16 ? 1 : (int64_t)st_elems),
            a_view(sj->d_gdn_rank1_log, 0, r1_cnt),
            a_view(s->d_gdn_raw_ho,   o_boff, (int64_t)k_ver * val_dim)
        };
        if (q4_call(s, Q4K_GDN_STEP_T, n_vh * 8, 22, astep)) { s->active_stream = s->stream; return 1; }
    }
    if (par_k > 0 && q4_join_slots(s, par_k)) return 1;

    int64_t total_heads = (int64_t)T_tot * n_vh;
    int64_t out_blks    = (int64_t)T_tot * (val_dim >> 5);
    if (s->d_gdn_out == s->x_bf16_ready_buf)  s->x_bf16_ready_buf  = 0;
    if (s->d_gdn_out == s->x_fp8_ready_buf)   s->x_fp8_ready_buf   = 0;
    if (s->d_gdn_out == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_gdn_out == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->d_gdn_out == s->x_q8_ready_buf)    s->x_q8_ready_buf    = 0;
    PcArg anorm[12] = {
        a_int(total_heads), a_int(z_stride), a_int(z_off), a_int(val_dim),
        a_int(1), a_f32(hp->rms_eps),
        a_view(s->d_gdn_raw_ho, 0, (int64_t)T_tot * val_dim),
        a_view(z_buf,           0, (int64_t)T_tot * z_stride),
        a_view(L->ssm_norm,     0, hd),
        a_view(s->d_gdn_out,    0, (int64_t)T_tot * val_dim),
        a_view(s->d_x_q8_qs,    0, out_blks * 8),
        a_view(s->d_x_q8_dm,    0, out_blks)
    };
    if (q4_call(s, Q4K_GDN_RMSNORM_GATE_Q8, (total_heads + 3) / 4, 12, anorm)) return 1;
    s->x_q8_ready_buf  = s->d_gdn_out;
    s->x_q8_ready_off  = 0;
    s->x_q8_ready_ntok = T_tot;
    s->x_q8_ready_cols = val_dim;

    if (d_res_hc && d_inj && out_did_gr_write && T_tot <= 8 && hc == 4 &&
        L->ssm_out.rows == n_embd && !q4_sgmv_hooks_active(s) && !find_cuda_2d_lora_bind(s, &L->ssm_out) &&
        s->cur_gate_ctrl == s->d_always_one &&
        ((L->ssm_out.qtype == QWEN4_GGML_Q4_S4 && L->ssm_out.dev && (L->ssm_out.cols & 255) == 0) ||
         (L->ssm_out.is_q8s == 1 && (L->ssm_out.cols & 511) == 0 && !(s->use_sm90_fp8 && L->ssm_out.is_fp8)))) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, s->d_gdn_out, 0, L->ssm_out.cols, T_tot, &x_blk_base) == 0) {
            int64_t sb = (int64_t)T_tot * (L->ssm_out.cols >> 5);
            if (L->ssm_out.is_q8s == 1) {
                PcArg agr8[10] = {
                    a_int(L->ssm_out.rows), a_int(L->ssm_out.cols), a_int(T_tot), a_int(L->ssm_out.q8s_blk_off),
                    a_view(s->d_hc_q8s_qs, 0, s->hc_q8s_blocks * 8),
                    a_view(s->d_hc_q8s_ds, 0, s->hc_q8s_blocks),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)T_tot * hc),
                    a_view(d_res_hc, 0, (int64_t)T_tot * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q8S_GR_WRITE, (L->ssm_out.rows + 3) / 4, 10, agr8)) return 1;
            } else {
                PcArg agr[8] = {
                    a_int(L->ssm_out.rows), a_int(L->ssm_out.cols), a_int(T_tot),
                    a_view(L->ssm_out.dev, 0, (int64_t)(L->ssm_out.nbytes / 4)),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)T_tot * hc),
                    a_view(d_res_hc, 0, (int64_t)T_tot * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q4S4_GR_WRITE, (L->ssm_out.rows + 7) / 8, 8, agr)) return 1;
            }
            *out_did_gr_write = 1;
            return 0;
        }
    }
    if (q4_launch_mm(s, &L->ssm_out, s->d_gdn_out, 0, d_out, 0, T_tot, 1.0f, 0)) return 1;
    if (q4_sgmv_hooks_active(s)) {
        if (q4_sgmv_lora_rank32(s, il_gdn, PS_LORA_SITE_GDN_OUT, s->d_gdn_out, 0, d_out, 0,
                                T_tot, (int)val_dim, (int)n_embd, (int)n_embd, 0, 0, 1.0f)) return 1;
    }
    return 0;
}

static int q4_run_qsa_slots_verify(Qwen4Session *s, const Q4CudaLayer *L, int il,
                                   Qwen4Session **slots, int n_slots, int k_ver,
                                   int dyn_graph_mode, uint32_t sparse_mask, int graph_btiles,
                                   PcBuffer d_cur_in, PcBuffer d_out,
                                   PcBuffer d_inj, PcBuffer d_res_hc, int *out_did_gr_write) {
    if (out_did_gr_write) *out_did_gr_write = 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd     = hp->n_embd;
    int64_t hc         = hp->hc_count;
    int64_t hc_dim     = hp->hc_dim;
    int64_t n_head     = hp->n_head;
    int64_t n_head_kv  = hp->n_head_kv;
    int64_t hd         = hp->key_length;
    int64_t rope_dim   = hp->rope_dim;
    int64_t s1         = hp->rope_sections[1];
    int64_t s2         = hp->rope_sections[2];
    int64_t idx_heads  = hp->indexer_head_count;
    int64_t idx_dim    = hp->indexer_key_length;
    int64_t q_gate_dim = n_head * 2 * hd;
    int64_t kv_dim     = n_head_kv * hd;
    int T_tot          = n_slots * k_ver;

    int qkv_merged     = L->attn_qkv.present;
    int64_t q_stride   = qkv_merged ? (q_gate_dim + 2 * kv_dim) : q_gate_dim;
    int64_t k_stride   = qkv_merged ? q_stride : kv_dim;
    int64_t k_off      = qkv_merged ? q_gate_dim : 0;
    int64_t v_stride   = qkv_merged ? q_stride : kv_dim;
    int64_t v_off      = qkv_merged ? (q_gate_dim + kv_dim) : 0;
    PcBuffer k_src     = qkv_merged ? s->d_qkv_buf : s->d_attn_k_in;
    PcBuffer v_src     = qkv_merged ? s->d_qkv_buf : s->d_attn_v_in;

    int as = L->attn_slot;
    int compress_ratio  = (int)hp->compress_ratios[il];
    int max_keep_blocks = (int)(hp->indexer_top_k / 4);

    if (qkv_merged) {
        if (q4_launch_mm(s, &L->attn_qkv, d_cur_in, 0, s->d_qkv_buf, 0, T_tot, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_Q, d_cur_in, 0, s->d_qkv_buf, 0,
                                    T_tot, (int)n_embd, (int)q_gate_dim, (int)q_stride, 0, 0, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_K, d_cur_in, 0, s->d_qkv_buf, 0,
                                    T_tot, (int)n_embd, (int)kv_dim, (int)q_stride, (int)k_off, 0, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_V, d_cur_in, 0, s->d_qkv_buf, 0,
                                    T_tot, (int)n_embd, (int)kv_dim, (int)q_stride, (int)v_off, 0, 1.0f)) return 1;
        }
    } else if (T_tot <= 8 && !s->has_legacy_lora_binds &&
               L->attn_q.qtype == QWEN4_GGML_Q4_S4 && L->attn_k.qtype == QWEN4_GGML_Q4_S4 &&
               L->attn_v.qtype == QWEN4_GGML_Q4_S4 &&
               L->attn_q.rows == q_gate_dim && L->attn_k.rows == kv_dim && L->attn_v.rows == kv_dim &&
               L->attn_q.cols == n_embd && (n_embd & 255) == 0) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, d_cur_in, 0, n_embd, T_tot, &x_blk_base) != 0) return 1;
        int64_t sb = (int64_t)T_tot * (n_embd >> 5);
        int64_t qkv_groups = ((q_gate_dim + 7) >> 3) + 2 * ((kv_dim + 7) >> 3);
        PcArg aqkv[12] = {
            a_int(q_gate_dim), a_int(kv_dim), a_int(n_embd), a_int(T_tot),
            a_view(L->attn_q.dev,   0, (int64_t)(L->attn_q.nbytes / 4)),
            a_view(L->attn_k.dev,   0, (int64_t)(L->attn_k.nbytes / 4)),
            a_view(L->attn_v.dev,   0, (int64_t)(L->attn_v.nbytes / 4)),
            a_view(s->d_x_q8_qs,    (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
            a_view(s->d_x_q8_dm,    (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
            a_view(s->d_qkv_buf,    0, (int64_t)T_tot * q_gate_dim),
            a_view(s->d_attn_k_in,  0, (int64_t)T_tot * kv_dim),
            a_view(s->d_attn_v_in,  0, (int64_t)T_tot * kv_dim)
        };
        if (q4_call(s, Q4K_QSA_QKV_Q4S4, qkv_groups, 12, aqkv)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_Q, d_cur_in, 0, s->d_qkv_buf, 0,
                                    T_tot, (int)n_embd, (int)q_gate_dim, (int)q_gate_dim, 0, 0, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_K, d_cur_in, 0, s->d_attn_k_in, 0,
                                    T_tot, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 0, 1.0f)) return 1;
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_V, d_cur_in, 0, s->d_attn_v_in, 0,
                                    T_tot, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 0, 1.0f)) return 1;
        }
    } else {
        if (q4_launch_mm(s, &L->attn_q, d_cur_in, 0, s->d_qkv_buf, 0, T_tot, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_Q, d_cur_in, 0, s->d_qkv_buf, 0,
                                    T_tot, (int)n_embd, (int)q_gate_dim, (int)q_gate_dim, 0, 0, 1.0f)) return 1;
        }
        if (q4_launch_mm(s, &L->attn_k, d_cur_in, 0, s->d_attn_k_in, 0, T_tot, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_K, d_cur_in, 0, s->d_attn_k_in, 0,
                                    T_tot, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 0, 1.0f)) return 1;
        }
        if (q4_launch_mm(s, &L->attn_v, d_cur_in, 0, s->d_attn_v_in, 0, T_tot, 1.0f, 0)) return 1;
        if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
            if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_V, d_cur_in, 0, s->d_attn_v_in, 0,
                                    T_tot, (int)n_embd, (int)kv_dim, (int)kv_dim, 0, 0, 1.0f)) return 1;
        }
    }

    int any_sparse = 0;
    for (int j = 0; j < n_slots; j++) {
        int fd_j = (slots[j]->disable_qsa || compress_ratio <= 1) ? 1 : 0;
        int ns_j = (!fd_j && L->indexer_q_proj.present &&
                    (dyn_graph_mode ? (((sparse_mask >> j) & 1u) != 0) : (((slots[j]->pos + k_ver) / 4) > max_keep_blocks))) ? 1 : 0;
        if (ns_j) any_sparse = 1;
    }
    if (L->indexer_k_proj.present) {
        if (q4_launch_mm(s, &L->indexer_k_proj, d_cur_in, 0, s->d_idx_k_raw_in, 0, T_tot, 1.0f, 0)) return 1;
    }
    if (any_sparse) {
        if (q4_launch_mm(s, &L->indexer_q_proj, d_cur_in, 0, s->d_idx_q_raw, 0, T_tot, 1.0f, 0)) return 1;
    }

    if (s->d_attn_cur == s->x_bf16_ready_buf)  s->x_bf16_ready_buf  = 0;
    if (s->d_attn_cur == s->x_fp8_ready_buf)   s->x_fp8_ready_buf   = 0;
    if (s->d_attn_cur == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_attn_cur == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->d_attn_cur == s->x_q8_ready_buf)    s->x_q8_ready_buf    = 0;

    const int n_splits = Q4_ATTN_SPLITS;
    int par_k = q4_fork_slots(s, n_slots);
    for (int j = 0; j < n_slots; j++) {
        int lane = (par_k > 0) ? (j % par_k) : 0;
        if (par_k > 0) s->active_stream = s->slot_streams[lane];
        Qwen4Session *sj = slots[j];
        int t0     = j * k_ver;
        int past_j = sj->pos;
        int64_t past_arg        = dyn_graph_mode ? -(int64_t)k_ver : (int64_t)past_j;
        int64_t kv_head_u16     = (int64_t)q4_kv_head_u16s(sj->kv_mode, (int)hd);
        int64_t kv_cap_elems    = (int64_t)(sj->kv_cap + Q4_KV_SLACK) * n_head_kv * kv_head_u16;
        int64_t iraw_cap_elems  = (int64_t)(sj->kv_cap + Q4_KV_SLACK) * idx_dim;
        int64_t ipool_cap_elems = (int64_t)((sj->kv_cap + Q4_KV_SLACK) / 4 + 4) * idx_dim;
        int64_t cpos_cap_elems  = (int64_t)(sj->kv_cap + Q4_KV_SLACK) * 3;
        uint64_t pos_boff       = (uint64_t)j * 32ULL * sizeof(int32_t);
        int64_t  pos_view_cnt   = (int64_t)k_ver * 3 + 4;
        uint64_t q_boff         = (uint64_t)t0 * (uint64_t)(n_head * hd) * sizeof(float);
        uint64_t scr_boff       = (uint64_t)t0 * (uint64_t)s->score_stride * sizeof(float);
        uint64_t skm_boff       = (uint64_t)t0 * (uint64_t)(n_head * n_splits) * sizeof(float);
        uint64_t sko_boff       = (uint64_t)t0 * (uint64_t)(n_head * n_splits * hd) * sizeof(float);

        PcArg aprep[25] = {
            a_int(n_head), a_int(n_head_kv), a_int(hd), a_int(rope_dim), a_int(s1), a_int(s2),
            a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
            a_int(q_stride), a_int(k_stride), a_int(k_off), a_int(v_stride), a_int(v_off),
            a_int(past_arg), a_int(sj->kv_mode),
            a_view(s->d_qkv_buf, (uint64_t)t0 * (uint64_t)q_stride * sizeof(float), (int64_t)k_ver * q_stride),
            a_view(k_src,        (uint64_t)t0 * (uint64_t)k_stride * sizeof(float), (int64_t)k_ver * k_stride),
            a_view(v_src,        (uint64_t)t0 * (uint64_t)v_stride * sizeof(float), (int64_t)k_ver * v_stride),
            a_view(L->attn_q_norm, 0, hd),
            a_view(L->attn_k_norm, 0, hd),
            a_view(s->d_pos3d, pos_boff, pos_view_cnt),
            a_view(s->d_attn_q,    q_boff, (int64_t)k_ver * n_head * hd),
            a_view(s->d_attn_gate, q_boff, (int64_t)k_ver * n_head * hd),
            a_view(sj->d_kv_k[as], 0, kv_cap_elems),
            a_view(sj->d_kv_v[as], 0, kv_cap_elems)
        };
        if (q4_call(s, Q4K_ATTN_PREP_QKV, (int64_t)k_ver * (n_head + n_head_kv), 25, aprep)) { s->active_stream = s->stream; return 1; }

        int force_dense = (sj->disable_qsa || compress_ratio <= 1) ? 1 : 0;
        int need_sparse = (!force_dense && L->indexer_q_proj.present &&
                           (dyn_graph_mode ? (((sparse_mask >> j) & 1u) != 0) : (((past_j + k_ver) / 4) > max_keep_blocks))) ? 1 : 0;
        if (L->indexer_k_proj.present) {
            int write_pos = (as == 0) ? 1 : 0;
            int64_t st_tot = (int64_t)k_ver * idx_dim;
            PcArg astore[8] = {
                a_int(st_tot), a_int(idx_dim), a_int(past_arg), a_int(write_pos),
                a_view(s->d_idx_k_raw_in, (uint64_t)t0 * (uint64_t)idx_dim * sizeof(float), st_tot),
                a_view(s->d_pos3d, pos_boff, pos_view_cnt),
                a_view(sj->d_idx_k_raw[as], 0, iraw_cap_elems),
                a_view(sj->d_cell_pos3d, 0, cpos_cap_elems)
            };
            if (q4_call(s, Q4K_QSA_STORE_K, st_tot, 8, astore)) { s->active_stream = s->stream; return 1; }
            if (dyn_graph_mode) {
                int max_new = (k_ver + 3) / 4;
                if (max_new < 1) max_new = 1;
                PcArg apool[12] = {
                    a_int(-(int64_t)k_ver), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                    a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                    a_view(sj->d_idx_k_raw[as], 0, iraw_cap_elems),
                    a_view(L->indexer_k_norm, 0, idx_dim),
                    a_view(s->d_pos3d, pos_boff, pos_view_cnt),
                    a_view(sj->d_cell_pos3d, 0, cpos_cap_elems),
                    a_view(sj->d_idx_k_pool[as], 0, ipool_cap_elems)
                };
                if (q4_call(s, Q4K_QSA_POOL_BLOCKS, max_new, 12, apool)) { s->active_stream = s->stream; return 1; }
            } else {
                int b0 = past_j / 4;
                int b1 = (past_j + k_ver) / 4;
                if (b1 > b0) {
                    PcArg apool[12] = {
                        a_int(b0), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                        a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                        a_view(sj->d_idx_k_raw[as], 0, iraw_cap_elems),
                        a_view(L->indexer_k_norm, 0, idx_dim),
                        a_view(s->d_pos3d, pos_boff, pos_view_cnt),
                        a_view(sj->d_cell_pos3d, 0, cpos_cap_elems),
                        a_view(sj->d_idx_k_pool[as], 0, ipool_cap_elems)
                    };
                    if (q4_call(s, Q4K_QSA_POOL_BLOCKS, b1 - b0, 12, apool)) { s->active_stream = s->stream; return 1; }
                }
            }
            if (need_sparse) {
                uint64_t iq_boff = (uint64_t)t0 * (uint64_t)(idx_heads * idx_dim) * sizeof(float);
                PcArg aqp[11] = {
                    a_int(idx_heads), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                    a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                    a_view(s->d_idx_q_raw, iq_boff, (int64_t)k_ver * idx_heads * idx_dim),
                    a_view(L->indexer_q_norm, 0, idx_dim),
                    a_view(s->d_pos3d, pos_boff, pos_view_cnt),
                    a_view(s->d_idx_q_rot, iq_boff, (int64_t)k_ver * idx_heads * idx_dim)
                };
                if (q4_call(s, Q4K_QSA_PREP_Q, (int64_t)k_ver * idx_heads, 11, aqp)) { s->active_stream = s->stream; return 1; }
                int btiles = dyn_graph_mode ? graph_btiles : ((((past_j + k_ver) / 4) + 3) / 4);
                if (btiles < 1) btiles = 1;
                if (dyn_graph_mode) {
                    PcArg ascore[9] = {
                        a_int(btiles), a_int(s->score_stride), a_int(past_arg),
                        a_int(idx_heads), a_int(idx_dim),
                        a_view(s->d_idx_q_rot, iq_boff, (int64_t)k_ver * idx_heads * idx_dim),
                        a_view(s->d_pos3d, pos_boff, pos_view_cnt),
                        a_view(sj->d_idx_k_pool[as], 0, ipool_cap_elems),
                        a_view(s->d_qsa_scores, scr_boff, (int64_t)k_ver * s->score_stride)
                    };
                    if (q4_call(s, Q4K_QSA_SCORE_BLOCKS, (int64_t)k_ver * btiles, 9, ascore)) { s->active_stream = s->stream; return 1; }
                } else {
                    PcArg ascore16[9] = {
                        a_int(k_ver), a_int(btiles), a_int(s->score_stride), a_int(past_j),
                        a_int(idx_heads), a_int(idx_dim),
                        a_view(s->d_idx_q_rot, iq_boff, (int64_t)k_ver * idx_heads * idx_dim),
                        a_view(sj->d_idx_k_pool[as], 0, ipool_cap_elems),
                        a_view(s->d_qsa_scores, scr_boff, (int64_t)k_ver * s->score_stride)
                    };
                    if (q4_call(s, Q4K_QSA_SCORE_BLOCKS_NB16, btiles, 9, ascore16)) { s->active_stream = s->stream; return 1; }
                }
                PcArg asel[9] = {
                    a_int(past_arg), a_int(0), a_int(max_keep_blocks),
                    a_int(s->score_stride), a_int(s->sel_stride),
                    a_view(s->d_pos3d, pos_boff, pos_view_cnt),
                    a_view(s->d_qsa_scores, scr_boff, (int64_t)k_ver * s->score_stride),
                    a_view(s->d_sel_indices, (uint64_t)t0 * (uint64_t)s->sel_stride * sizeof(int32_t), (int64_t)k_ver * s->sel_stride),
                    a_view(s->d_sel_counts,  (uint64_t)t0 * sizeof(int32_t), k_ver)
                };
                if (q4_call(s, Q4K_QSA_SELECT_TOPK, k_ver, 9, asel)) { s->active_stream = s->stream; return 1; }
            }
        }

        int dense_flash = (force_dense || !need_sparse) ? 1 : 0;
        PcArg ask[20] = {
            a_int(n_head), a_int(n_head_kv), a_int(hd), a_int(n_splits), a_int(s->sel_stride),
            a_int(sj->kv_mode), a_int(dyn_graph_mode ? 0 : past_j), a_int(dyn_graph_mode ? k_ver : 0),
            a_int(dense_flash), a_int(0),
            a_view(s->d_attn_q, q_boff, (int64_t)k_ver * n_head * hd),
            a_view(sj->d_kv_k[as], 0, kv_cap_elems),
            a_view(sj->d_kv_v[as], 0, kv_cap_elems),
            a_view(s->d_pos3d, pos_boff, pos_view_cnt),
            a_view(s->d_sel_indices, (uint64_t)t0 * (uint64_t)s->sel_stride * sizeof(int32_t), (int64_t)k_ver * s->sel_stride),
            a_view(s->d_sel_counts,  (uint64_t)t0 * sizeof(int32_t), k_ver),
            a_view(s->d_tree_masks, 0, 16),
            a_view(s->d_sk_max, skm_boff, (int64_t)k_ver * n_head * n_splits),
            a_view(s->d_sk_sum, skm_boff, (int64_t)k_ver * n_head * n_splits),
            a_view(s->d_sk_out, sko_boff, (int64_t)k_ver * n_head * n_splits * hd)
        };
        if (q4_call(s, Q4K_ATTN_GQA_SK, (int64_t)k_ver * n_head * n_splits, 20, ask)) { s->active_stream = s->stream; return 1; }

        PcArg ared[11] = {
            a_int(hd), a_int(n_splits), a_int(sj->kv_mode), a_int(0),
            a_view(s->d_sk_max, skm_boff, (int64_t)k_ver * n_head * n_splits),
            a_view(s->d_sk_sum, skm_boff, (int64_t)k_ver * n_head * n_splits),
            a_view(s->d_sk_out, sko_boff, (int64_t)k_ver * n_head * n_splits * hd),
            a_view(s->d_attn_gate, q_boff, (int64_t)k_ver * n_head * hd),
            a_view(s->d_attn_cur,  q_boff, (int64_t)k_ver * n_head * hd),
            a_view(s->d_x_q8_qs, 0, 8),
            a_view(s->d_x_q8_dm, 0, 1)
        };
        if (q4_call(s, Q4K_ATTN_SK_REDUCE, (int64_t)k_ver * n_head, 11, ared)) { s->active_stream = s->stream; return 1; }
    }
    if (par_k > 0 && q4_join_slots(s, par_k)) return 1;

    if (d_res_hc && d_inj && out_did_gr_write && T_tot <= 8 && hc == 4 &&
        L->attn_output.rows == n_embd && !q4_sgmv_hooks_active(s) && !find_cuda_2d_lora_bind(s, &L->attn_output) &&
        s->cur_gate_ctrl == s->d_always_one &&
        ((L->attn_output.qtype == QWEN4_GGML_Q4_S4 && L->attn_output.dev && (L->attn_output.cols & 255) == 0) ||
         (L->attn_output.is_q8s == 1 && (L->attn_output.cols & 511) == 0 && !(s->use_sm90_fp8 && L->attn_output.is_fp8)))) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, s->d_attn_cur, 0, L->attn_output.cols, T_tot, &x_blk_base) == 0) {
            int64_t sb = (int64_t)T_tot * (L->attn_output.cols >> 5);
            if (L->attn_output.is_q8s == 1) {
                PcArg agr8[10] = {
                    a_int(L->attn_output.rows), a_int(L->attn_output.cols), a_int(T_tot), a_int(L->attn_output.q8s_blk_off),
                    a_view(s->d_hc_q8s_qs, 0, s->hc_q8s_blocks * 8),
                    a_view(s->d_hc_q8s_ds, 0, s->hc_q8s_blocks),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)T_tot * hc),
                    a_view(d_res_hc, 0, (int64_t)T_tot * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q8S_GR_WRITE, (L->attn_output.rows + 3) / 4, 10, agr8)) return 1;
            } else {
                PcArg agr[8] = {
                    a_int(L->attn_output.rows), a_int(L->attn_output.cols), a_int(T_tot),
                    a_view(L->attn_output.dev, 0, (int64_t)(L->attn_output.nbytes / 4)),
                    a_view(s->d_x_q8_qs, (uint64_t)x_blk_base * 8ULL * sizeof(uint32_t), sb * 8),
                    a_view(s->d_x_q8_dm, (uint64_t)x_blk_base * sizeof(uint32_t),        sb),
                    a_view(d_inj,    0, (int64_t)T_tot * hc),
                    a_view(d_res_hc, 0, (int64_t)T_tot * hc_dim)
                };
                if (q4_call(s, Q4K_DP4A_Q4S4_GR_WRITE, (L->attn_output.rows + 7) / 8, 8, agr)) return 1;
            }
            *out_did_gr_write = 1;
            return 0;
        }
    }
    if (q4_launch_mm(s, &L->attn_output, s->d_attn_cur, 0, d_out, 0, T_tot, 1.0f, 0)) return 1;
    if (q4_sgmv_hooks_active(s) && il < (int)hp->n_layer) {
        if (q4_sgmv_lora_rank32(s, il, PS_LORA_SITE_ATTN_OUTPUT, s->d_attn_cur, 0, d_out, 0,
                                T_tot, (int)(n_head * hd), (int)n_embd, (int)n_embd, 0, 0, 1.0f)) return 1;
    }
    return 0;
}

static int q4_emit_verify_slots_body(Qwen4Session *s, Qwen4Session **slots, int n_slots, int k_ver,
                                     int dyn_graph_mode, uint32_t sparse_mask, int graph_btiles) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int64_t n_embd = hp->n_embd;
    int64_t hc     = hp->hc_count;
    int64_t hc_dim = hp->hc_dim;
    int64_t vocab  = hp->n_vocab;
    int T_tot      = n_slots * k_ver;

    s->pend_moe_comb.active = 0;
    s->ring_hc_written      = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf    = 0;
    s->x_mxfp8_ready_buf    = 0;
    s->cur_gate_ctrl        = s->d_always_one;
    s->trunk_has_tree       = 0;
    s->capture_debug_qsa    = 0;

    int64_t emb_items = (int64_t)T_tot * (n_embd / 8);
    PcArg aemb[13] = {
        a_int(T_tot), a_int((int64_t)s->tok_embd.qtype), a_int(n_embd), a_int(hc),
        a_int(s->tok_embd.row_bytes), a_int(0),
        a_view(s->d_tok_ids, 0, T_tot),
        a_view(s->d_has_mask, 0, T_tot),
        a_view(s->d_overrides, 0, (int64_t)T_tot * n_embd),
        a_view(s->tok_embd.dev, 0, s->tok_embd.u16_count),
        a_view(s->d_grids, 0, QWEN4_GRID_TOTAL_U32),
        a_view(s->d_inp_embd, 0, (int64_t)T_tot * n_embd),
        a_view(s->d_res_a, 0, (int64_t)T_tot * hc_dim)
    };
    if (q4_call(s, Q4K_EMBED_HC_INIT, emb_items, 13, aemb)) return -1;
    if (hp->n_ple > 0 && hp->ple_layer >= 0 && s->ple_table_gpu.present && s->ple_table_gpu.dev) {
        if (q4_emit_gpu_ple_gather(s, T_tot)) return -1;
    }

    PcBuffer res_cur = s->d_res_a;
    PcBuffer res_alt = s->d_res_b;
    for (int il = 0; il < (int)hp->n_layer; il++) {
        const Q4CudaLayer *L = &s->layers[il];
        int next_is_ple = (il + 1 < (int)hp->n_layer && s->layers[il + 1].is_ple) ? 1 : 0;
        if (L->is_ple) {
            if (s->pend_moe_comb.active && q4_flush_pending_moe_combine(s)) return -1;
            if (q4_run_ple_slots_verify(s, L, slots, n_slots, k_ver, res_cur, res_alt)) return -1;
            PcBuffer sw = res_cur; res_cur = res_alt; res_alt = sw;
        }
        if (q4_run_hc_sublayer(s, T_tot, 0, 0, 0, &res_cur, &res_alt,
                               L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject,
                               &L->hc_attn_up, 1, s->d_cur, s->d_hc_inject)) return -1;
        int did_gr = 0;
        if (L->is_recurrent) {
            if (q4_run_gdn_slots_verify(s, L, slots, n_slots, k_ver, s->d_cur, s->d_sub_out,
                                        s->d_hc_inject, res_cur, &did_gr)) return -1;
        } else {
            if (q4_run_qsa_slots_verify(s, L, il, slots, n_slots, k_ver, dyn_graph_mode, sparse_mask,
                                        graph_btiles, s->d_cur, s->d_sub_out,
                                        s->d_hc_inject, res_cur, &did_gr)) return -1;
        }
        if (q4_run_hc_sublayer(s, T_tot, did_gr ? 0 : 1, s->d_hc_inject, s->d_sub_out, &res_cur, &res_alt,
                               L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject,
                               &L->hc_ffn_up, 1, s->d_cur, s->d_hc_inject_b)) return -1;
        int defer_comb = (!next_is_ple && T_tot <= 8) ? 1 : 0;
        if (q4_run_moe_layer_hc(s, NULL, L, il, T_tot, defer_comb, 0,
                                s->d_cur, s->d_hc_inject_b, &res_cur, &res_alt)) return -1;
    }

    if (s->pend_moe_comb.active && q4_flush_pending_moe_combine(s)) return -1;

    /* Copy each slot's [k_ver, hc_dim] post-trunk hidden states into its own d_ring_trunk_hc! */
    for (int j = 0; j < n_slots; j++) {
        int64_t cp_cnt = (int64_t)k_ver * hc_dim;
        PcArg arh[5] = {
            a_int(cp_cnt), a_int((int64_t)(j * k_ver) * hc_dim), a_int(0),
            a_view(res_cur, 0, (int64_t)T_tot * hc_dim),
            a_view(slots[j]->d_ring_trunk_hc, 0, (int64_t)Q4_VERIFY_SLOTS * hc_dim)
        };
        if (q4_call(s, Q4K_COPY_F32, cp_cnt, 5, arh)) return -1;
    }

    if (q4_run_hc_sublayer(s, T_tot, 0, 0, 0, &res_cur, &res_alt, s->output_hc_norm,
                           NULL, &s->output_hc_down, NULL, &s->output_hc_up,
                           0, s->d_cur, s->d_hc_inject)) return -1;

    /* Project LM head in chunks of k_ver (or up to Q4_VERIFY_SLOTS = 8); process high slots first,
       slot 0 last so slots[0]->d_logits[0..k_ver-1] stays directly in place without extra copy! */
    int slots_per_chunk = Q4_VERIFY_SLOTS / k_ver;
    if (slots_per_chunk < 1) slots_per_chunk = 1;
    int first_j0 = ((n_slots - 1) / slots_per_chunk) * slots_per_chunk;
    for (int j0 = first_j0; j0 >= 0; j0 -= slots_per_chunk) {
        int sc_n = n_slots - j0;
        if (sc_n > slots_per_chunk) sc_n = slots_per_chunk;
        int chunk_toks = sc_n * k_ver;
        uint64_t x_off = (uint64_t)(j0 * k_ver) * (uint64_t)n_embd * sizeof(float);
        if (q4_launch_mm(s, &s->output, s->d_cur, x_off, s->d_logits, 0, chunk_toks, 1.0f, 0)) return -1;
        int c_start = (j0 == 0) ? 1 : 0;
        for (int c = c_start; c < sc_n; c++) {
            int64_t cp_lg = (int64_t)k_ver * vocab;
            PcArg acp[5] = {
                a_int(cp_lg), a_int((int64_t)(c * k_ver) * vocab), a_int(0),
                a_view(s->d_logits, 0, (int64_t)chunk_toks * vocab),
                a_view(slots[j0 + c]->d_logits, 0, (int64_t)Q4_VERIFY_SLOTS * vocab)
            };
            if (q4_call(s, Q4K_COPY_F32, cp_lg, 5, acp)) return -1;
        }
    }

    s->pend_moe_comb.active = 0;
    s->ring_hc_written      = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf    = 0;
    s->x_mxfp8_ready_buf    = 0;
    s->cur_gate_ctrl        = s->d_always_one;
    s->active_stream        = s->stream;
    return 0;
}

/* Batched single-step blk.40 MTP forward across C=2..4 slots (reads blk.40 weights ONCE!). */
static int q4_run_mtp_slots_step(Qwen4Session *s, Qwen4Session **slots,
                                 const int32_t *in_toks, const PcBuffer *h_srcs,
                                 const int *mtp_pos_arr, const int *mtp_mr_arr,
                                 int n_slots, int use_dv) {
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int ml = (int)hp->n_layer;
    const Q4CudaLayer *L = &s->layers[ml];
    int64_t n_embd     = hp->n_embd;
    int64_t hc         = hp->hc_count;
    int64_t hc_dim     = hp->hc_dim;
    int64_t n_head     = hp->n_head;
    int64_t n_head_kv  = hp->n_head_kv;
    int64_t hd         = hp->key_length;
    int64_t rope_dim   = hp->rope_dim;
    int64_t s1         = hp->rope_sections[1];
    int64_t s2         = hp->rope_sections[2];
    int64_t idx_heads  = hp->indexer_head_count;
    int64_t idx_dim    = hp->indexer_key_length;
    int64_t q_gate_dim = n_head * 2 * hd;
    int64_t kv_dim     = n_head_kv * hd;
    int as             = L->attn_slot;
    int compress_ratio = (int)hp->compress_ratios[ml];
    int max_keep_blocks= (int)(hp->indexer_top_k / 4);

    if (q4_embed_only(s, in_toks, n_slots) != 0) return -1;

    int32_t pos_host[Q4_MAX_BATCH_SLOTS * 4 + 4];
    memset(pos_host, 0, sizeof(pos_host));
    for (int j = 0; j < n_slots; j++) {
        if (q4_ensure_kv_capacity(slots[j], mtp_pos_arr[j] + 1) != 0) return -1;
        pos_host[j * 4 + 0] = (int32_t)mtp_mr_arr[j];
        pos_host[j * 4 + 1] = (int32_t)mtp_mr_arr[j];
        pos_host[j * 4 + 2] = (int32_t)mtp_mr_arr[j];
        pos_host[j * 4 + 3] = (int32_t)mtp_pos_arr[j];
        PcArg ach[5] = {
            a_int(hc_dim), a_int(0), a_int((int64_t)j * hc_dim),
            a_view(h_srcs[j],  0, hc_dim),
            a_view(s->d_res_b, 0, (int64_t)n_slots * hc_dim)
        };
        if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, ach)) return -1;
    }
    if (pc_upload(s->d_pos3d, pos_host, (size_t)(n_slots * 4) * sizeof(int32_t), s->stream) != PC_OK) return -1;

    s->pend_moe_comb.active = 0;
    s->x_q8_ready_buf       = 0;
    s->x_bf16_ready_buf     = 0;
    s->x_fp8_ready_buf      = 0;
    s->x_nvfp4_ready_buf    = 0;
    s->x_mxfp8_ready_buf    = 0;
    s->cur_gate_ctrl        = s->d_always_one;

    int64_t cat_tot = (int64_t)n_slots * hc * (2 * n_embd);
    PcArg aprep[10] = {
        a_int(n_slots), a_int(n_embd), a_int(hc), a_int(hc_dim), a_f32(hp->rms_eps),
        a_view(s->d_inp_embd, 0, (int64_t)n_slots * n_embd),
        a_view(s->d_res_b,    0, (int64_t)n_slots * hc_dim),
        a_view(L->nextn_enorm, 0, n_embd),
        a_view(L->nextn_hnorm, 0, hc_dim),
        a_view(s->d_mtp_eh_cat, 0, cat_tot)
    };
    if (q4_call(s, Q4K_MTP_EH_PREP, (int64_t)n_slots * hc, 10, aprep)) return -1;
    if (q4_launch_mm(s, &L->nextn_eh_proj, s->d_mtp_eh_cat, 0, s->d_res_a, 0, n_slots * (int)hc, 1.0f, 0)) return -1;

    PcBuffer res_cur = s->d_res_a;
    PcBuffer res_alt = s->d_res_b;
    if (q4_run_hc_sublayer(s, n_slots, 0, 0, 0, &res_cur, &res_alt,
                           L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_down, &L->hc_attn_inject,
                           &L->hc_attn_up, 1, s->d_cur, s->d_hc_inject)) return -1;

    int qkv_merged   = L->attn_qkv.present;
    int64_t q_stride = qkv_merged ? (q_gate_dim + 2 * kv_dim) : q_gate_dim;
    int64_t k_stride = qkv_merged ? q_stride : kv_dim;
    int64_t k_off    = qkv_merged ? q_gate_dim : 0;
    int64_t v_stride = qkv_merged ? q_stride : kv_dim;
    int64_t v_off    = qkv_merged ? (q_gate_dim + kv_dim) : 0;
    PcBuffer k_src   = qkv_merged ? s->d_qkv_buf : s->d_attn_k_in;
    PcBuffer v_src   = qkv_merged ? s->d_qkv_buf : s->d_attn_v_in;

    if (qkv_merged) {
        if (q4_launch_mm(s, &L->attn_qkv, s->d_cur, 0, s->d_qkv_buf, 0, n_slots, 1.0f, 0)) return -1;
    } else {
        if (q4_launch_mm(s, &L->attn_q, s->d_cur, 0, s->d_qkv_buf,   0, n_slots, 1.0f, 0)) return -1;
        if (q4_launch_mm(s, &L->attn_k, s->d_cur, 0, s->d_attn_k_in, 0, n_slots, 1.0f, 0)) return -1;
        if (q4_launch_mm(s, &L->attn_v, s->d_cur, 0, s->d_attn_v_in, 0, n_slots, 1.0f, 0)) return -1;
    }

    int any_sparse = 0;
    for (int j = 0; j < n_slots; j++) {
        int fd_j = (slots[j]->disable_qsa || compress_ratio <= 1) ? 1 : 0;
        if (!fd_j && L->indexer_q_proj.present && ((mtp_pos_arr[j] + 1) / 4) > max_keep_blocks) any_sparse = 1;
    }
    if (L->indexer_k_proj.present) {
        if (q4_launch_mm(s, &L->indexer_k_proj, s->d_cur, 0, s->d_idx_k_raw_in, 0, n_slots, 1.0f, 0)) return -1;
    }
    if (any_sparse) {
        if (q4_launch_mm(s, &L->indexer_q_proj, s->d_cur, 0, s->d_idx_q_raw, 0, n_slots, 1.0f, 0)) return -1;
    }

    if (s->d_attn_cur == s->x_bf16_ready_buf)  s->x_bf16_ready_buf  = 0;
    if (s->d_attn_cur == s->x_fp8_ready_buf)   s->x_fp8_ready_buf   = 0;
    if (s->d_attn_cur == s->x_nvfp4_ready_buf) s->x_nvfp4_ready_buf = 0;
    if (s->d_attn_cur == s->x_mxfp8_ready_buf) s->x_mxfp8_ready_buf = 0;
    if (s->d_attn_cur == s->x_q8_ready_buf)    s->x_q8_ready_buf    = 0;

    const int n_splits = Q4_ATTN_SPLITS;
    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        int past_j = mtp_pos_arr[j];
        int64_t kv_head_u16     = (int64_t)q4_kv_head_u16s(sj->kv_mode, (int)hd);
        int64_t kv_cap_elems    = (int64_t)(sj->kv_cap + Q4_KV_SLACK) * n_head_kv * kv_head_u16;
        int64_t iraw_cap_elems  = (int64_t)(sj->kv_cap + Q4_KV_SLACK) * idx_dim;
        int64_t ipool_cap_elems = (int64_t)((sj->kv_cap + Q4_KV_SLACK) / 4 + 4) * idx_dim;
        int64_t cpos_cap_elems  = (int64_t)(sj->kv_cap + Q4_KV_SLACK) * 3;
        uint64_t pos_boff       = (uint64_t)j * 4ULL * sizeof(int32_t);
        uint64_t q_boff         = (uint64_t)j * (uint64_t)(n_head * hd) * sizeof(float);

        PcArg aqp_kv[25] = {
            a_int(n_head), a_int(n_head_kv), a_int(hd), a_int(rope_dim), a_int(s1), a_int(s2),
            a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
            a_int(q_stride), a_int(k_stride), a_int(k_off), a_int(v_stride), a_int(v_off),
            a_int(past_j), a_int(sj->kv_mode),
            a_view(s->d_qkv_buf, (uint64_t)j * (uint64_t)q_stride * sizeof(float), q_stride),
            a_view(k_src,        (uint64_t)j * (uint64_t)k_stride * sizeof(float), k_stride),
            a_view(v_src,        (uint64_t)j * (uint64_t)v_stride * sizeof(float), v_stride),
            a_view(L->attn_q_norm, 0, hd),
            a_view(L->attn_k_norm, 0, hd),
            a_view(s->d_pos3d, pos_boff, 4),
            a_view(s->d_attn_q,    q_boff, n_head * hd),
            a_view(s->d_attn_gate, q_boff, n_head * hd),
            a_view(sj->d_kv_k[as], 0, kv_cap_elems),
            a_view(sj->d_kv_v[as], 0, kv_cap_elems)
        };
        if (q4_call(s, Q4K_ATTN_PREP_QKV, n_head + n_head_kv, 25, aqp_kv)) return -1;

        int force_dense = (sj->disable_qsa || compress_ratio <= 1) ? 1 : 0;
        int need_sparse = (!force_dense && L->indexer_q_proj.present && ((past_j + 1) / 4) > max_keep_blocks) ? 1 : 0;
        if (L->indexer_k_proj.present) {
            PcArg astore[8] = {
                a_int(idx_dim), a_int(idx_dim), a_int(past_j), a_int(1),
                a_view(s->d_idx_k_raw_in, (uint64_t)j * (uint64_t)idx_dim * sizeof(float), idx_dim),
                a_view(s->d_pos3d, pos_boff, 4),
                a_view(sj->d_idx_k_raw[as], 0, iraw_cap_elems),
                a_view(sj->d_mtp_cell_pos3d, 0, cpos_cap_elems)
            };
            if (q4_call(s, Q4K_QSA_STORE_K, idx_dim, 8, astore)) return -1;
            int b0 = past_j / 4, b1 = (past_j + 1) / 4;
            if (b1 > b0) {
                PcArg apool[12] = {
                    a_int(b0), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                    a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                    a_view(sj->d_idx_k_raw[as], 0, iraw_cap_elems),
                    a_view(L->indexer_k_norm, 0, idx_dim),
                    a_view(s->d_pos3d, pos_boff, 4),
                    a_view(sj->d_mtp_cell_pos3d, 0, cpos_cap_elems),
                    a_view(sj->d_idx_k_pool[as], 0, ipool_cap_elems)
                };
                if (q4_call(s, Q4K_QSA_POOL_BLOCKS, b1 - b0, 12, apool)) return -1;
            }
            if (need_sparse) {
                uint64_t iq_boff = (uint64_t)j * (uint64_t)(idx_heads * idx_dim) * sizeof(float);
                PcArg aqp[11] = {
                    a_int(idx_heads), a_int(idx_dim), a_int(rope_dim), a_int(s1), a_int(s2),
                    a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
                    a_view(s->d_idx_q_raw, iq_boff, idx_heads * idx_dim),
                    a_view(L->indexer_q_norm, 0, idx_dim),
                    a_view(s->d_pos3d, pos_boff, 4),
                    a_view(s->d_idx_q_rot, iq_boff, idx_heads * idx_dim)
                };
                if (q4_call(s, Q4K_QSA_PREP_Q, idx_heads, 11, aqp)) return -1;
                int btiles = ((((past_j + 1) / 4) + 3) / 4);
                if (btiles < 1) btiles = 1;
                PcArg ascore16[9] = {
                    a_int(1), a_int(btiles), a_int(s->score_stride), a_int(past_j),
                    a_int(idx_heads), a_int(idx_dim),
                    a_view(s->d_idx_q_rot, iq_boff, idx_heads * idx_dim),
                    a_view(sj->d_idx_k_pool[as], 0, ipool_cap_elems),
                    a_view(s->d_qsa_scores, 0, s->score_stride)
                };
                if (q4_call(s, Q4K_QSA_SCORE_BLOCKS_NB16, btiles, 9, ascore16)) return -1;
                PcArg asel[9] = {
                    a_int(past_j), a_int(0), a_int(max_keep_blocks),
                    a_int(s->score_stride), a_int(s->sel_stride),
                    a_view(s->d_pos3d, pos_boff, 4),
                    a_view(s->d_qsa_scores, 0, s->score_stride),
                    a_view(s->d_sel_indices, (uint64_t)j * (uint64_t)s->sel_stride * sizeof(int32_t), s->sel_stride),
                    a_view(s->d_sel_counts,  (uint64_t)j * sizeof(int32_t), 1)
                };
                if (q4_call(s, Q4K_QSA_SELECT_TOPK, 1, 9, asel)) return -1;
            }
        }

        int dense_flash = (force_dense || !need_sparse) ? 1 : 0;
        PcArg ask[20] = {
            a_int(n_head), a_int(n_head_kv), a_int(hd), a_int(n_splits), a_int(s->sel_stride),
            a_int(sj->kv_mode), a_int(past_j), a_int(0), a_int(dense_flash), a_int(0),
            a_view(s->d_attn_q, q_boff, n_head * hd),
            a_view(sj->d_kv_k[as], 0, kv_cap_elems),
            a_view(sj->d_kv_v[as], 0, kv_cap_elems),
            a_view(s->d_pos3d, pos_boff, 4),
            a_view(s->d_sel_indices, (uint64_t)j * (uint64_t)s->sel_stride * sizeof(int32_t), s->sel_stride),
            a_view(s->d_sel_counts,  (uint64_t)j * sizeof(int32_t), 1),
            a_view(s->d_tree_masks, 0, 16),
            a_view(s->d_sk_max, 0, n_head * n_splits),
            a_view(s->d_sk_sum, 0, n_head * n_splits),
            a_view(s->d_sk_out, 0, n_head * n_splits * hd)
        };
        if (q4_call(s, Q4K_ATTN_GQA_SK, n_head * n_splits, 20, ask)) return -1;
        PcArg ared[11] = {
            a_int(hd), a_int(n_splits), a_int(sj->kv_mode), a_int(0),
            a_view(s->d_sk_max, 0, n_head * n_splits),
            a_view(s->d_sk_sum, 0, n_head * n_splits),
            a_view(s->d_sk_out, 0, n_head * n_splits * hd),
            a_view(s->d_attn_gate, q_boff, n_head * hd),
            a_view(s->d_attn_cur,  q_boff, n_head * hd),
            a_view(s->d_x_q8_qs, 0, 8),
            a_view(s->d_x_q8_dm, 0, 1)
        };
        if (q4_call(s, Q4K_ATTN_SK_REDUCE, n_head, 11, ared)) return -1;
    }

    if (q4_launch_mm(s, &L->attn_output, s->d_attn_cur, 0, s->d_sub_out, 0, n_slots, 1.0f, 0)) return -1;
    if (q4_run_hc_sublayer(s, n_slots, 1, s->d_hc_inject, s->d_sub_out, &res_cur, &res_alt,
                           L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_down, &L->hc_ffn_inject,
                           &L->hc_ffn_up, 1, s->d_cur, s->d_hc_inject_b)) return -1;
    if (q4_run_moe_layer_hc(s, NULL, L, ml, n_slots, 0, 0,
                            s->d_cur, s->d_hc_inject_b, &res_cur, &res_alt)) return -1;

    /* Stash each slot's post-MTP hidden state into sj->d_mtp_draft_h for the next chained draft step! */
    for (int j = 0; j < n_slots; j++) {
        PcArg acp[5] = {
            a_int(hc_dim), a_int((int64_t)j * hc_dim), a_int(0),
            a_view(res_cur, 0, (int64_t)n_slots * hc_dim),
            a_view(slots[j]->d_mtp_draft_h, 0, hc_dim)
        };
        if (q4_call(s, Q4K_COPY_F32, hc_dim, 5, acp)) return -1;
    }

    if (q4_run_hc_sublayer(s, n_slots, 0, 0, 0, &res_cur, &res_alt, L->nextn_hc_head_norm,
                           NULL, &L->nextn_hc_head_down, NULL, &L->nextn_hc_head_up,
                           0, s->d_cur, s->d_hc_inject)) return -1;

    if (use_dv && s->mtp_dvocab_ready == 3) {
        if (q4_launch_mm(s, &s->dvocab_head, s->d_cur, 0, s->d_logits, 0, n_slots, 1.0f, 0)) return -1;
    } else if (use_dv && s->mtp_dvocab_ready == 1) {
        int64_t dv_blks = (int64_t)Q4_DVOCAB_SIZE * (n_embd / 32);
        if (q4_launch_proj_q8s(s, Q4_DVOCAB_SIZE, n_embd, 0,
                               s->d_mtp_dvocab_qs, s->d_mtp_dvocab_ds, dv_blks,
                               s->d_cur, 0, s->d_logits, 0, n_slots, 1.0f)) return -1;
    } else if (use_dv && s->mtp_dvocab_ready == 2) {
        int64_t x_blk_base = 0;
        if (q4_ensure_x_q8(s, s->d_cur, 0, n_embd, n_slots, &x_blk_base) != 0) return -1;
        int64_t bpr    = n_embd >> 5;
        int64_t dv_u32 = ((int64_t)Q4_DVOCAB_SIZE / 4) * (n_embd / 256) * 148LL;
        int64_t lg_cap = (int64_t)Q4_VERIFY_SLOTS * (int64_t)hp->n_vocab;
        for (int j = 0; j < n_slots; j++) {
            PcArg adv1[7] = {
                a_int(Q4_DVOCAB_SIZE), a_int(n_embd), a_int((int64_t)j * (int64_t)Q4_DVOCAB_SIZE),
                a_view(s->d_mtp_dvocab_qs, 0, dv_u32),
                a_view(s->d_x_q8_qs, (uint64_t)(x_blk_base + (int64_t)j * bpr) * 8ULL * sizeof(uint32_t), bpr * 8),
                a_view(s->d_x_q8_dm, (uint64_t)(x_blk_base + (int64_t)j * bpr) * sizeof(uint32_t),        bpr),
                a_view(s->d_logits,  0, lg_cap)
            };
            if (q4_call(s, Q4K_DP4A_Q4S4_DVOCAB_1, (Q4_DVOCAB_SIZE + 7) / 8, 7, adv1)) return -1;
        }
    } else {
        if (q4_launch_mm(s, &s->output, s->d_cur, 0, s->d_logits, 0, n_slots, 1.0f, 0)) return -1;
    }
    return 0;
}

/* Multi-slot C=2..4 batched CUDA-graphed MTP + N-gram/AST/scaffold speculative verification!
   Supports independent per-slot acceptance lengths (0..K), independent rollback of each slot's
   KV/QSA/GDN-rank1/PLE/MTP state, per-slot SGMV LoRA, sm_90a FP8, sm_120a NVFP4, and
   lossless <exec_call> truncation! Returns 0 on success or -1 on error. */
int qwen4_step_mtp_slots(Qwen4Session **slots,
                         const int32_t *cur_tokens,
                         int n_slots,
                         int draft_k,
                         const int32_t (*ext_drafts)[8],
                         const int *ext_draft_lens,
                         Qwen4ExecCloseCheckFn exec_close_cb,
                         void *exec_close_ctx,
                         const Qwen4SampleParams *sample_params_arr,
                         uint64_t *rng_states,
                         int32_t (*out_accepted)[8],
                         int *out_accepted_counts,
                         int32_t *out_bonus_tokens,
                         int *out_drafted_counts,
                         int *out_used_ext) {
    if (!slots || !cur_tokens || n_slots < 1 || n_slots > 4 || !out_accepted_counts || !out_bonus_tokens) return -1;
    if (n_slots == 1) {
        int dk_used = 0, dr_used = 0;
        const int32_t *ed = (ext_drafts && ext_draft_lens && ext_draft_lens[0] > 0) ? ext_drafts[0] : NULL;
        int el = (ed && ext_draft_lens) ? ext_draft_lens[0] : 0;
        int a = qwen4_step_mtp_ext(slots[0], cur_tokens[0], draft_k, 0, ed, el, 0,
                                   exec_close_cb, exec_close_ctx,
                                   sample_params_arr ? &sample_params_arr[0] : NULL,
                                   rng_states ? &rng_states[0] : NULL,
                                   out_accepted ? out_accepted[0] : NULL,
                                   &out_bonus_tokens[0], &dk_used, &dr_used);
        if (a < 0) return -1;
        out_accepted_counts[0] = a;
        if (out_drafted_counts) out_drafted_counts[0] = dk_used;
        if (out_used_ext) out_used_ext[0] = (dr_used == 1 || dr_used == 2) ? 1 : 0;
        return 0;
    }

    int K = draft_k;
    if (K < 1) K = 1;
    if (K > 3) K = 3; /* C=2..4 x (K+1)<=4 -> T_total <= 16 == Q4_SK_BATCH */
    int k_ver = K + 1;
    int T_tot = n_slots * k_ver;

    Qwen4Session *s = slots[0];
    if (!s) return -1;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    const int V = (int)hp->n_vocab;
    const int64_t n_embd = hp->n_embd;
    const int64_t hc_dim = hp->hc_dim;
    int max_keep_blocks  = (int)(hp->indexer_top_k / 4);

    /* Validate all slots & ensure each clone owns an independent verify ring! */
    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        if (!sj || cur_tokens[j] < 0 || cur_tokens[j] >= V ||
            sj->pos < 1 || sj->pos + k_ver > sj->max_ctx) return -1;
        if (q4_ensure_slot_verify_ring(sj) != 0) return -1;
        if (sj->gdn_rank1_pending_a > 0 && q4_flush_gdn_rank1(sj) != 0) return -1;
        if (q4_ensure_kv_capacity(sj, sj->pos + k_ver) != 0) return -1;
    }

    int32_t draft_toks[4][4];
    memset(draft_toks, 0, sizeof(draft_toks));
    int32_t draft_sp_ids[4][4][64];
    float   draft_sp_probs[4][4][64];
    int     draft_sp_cut[4][4];
    memset(draft_sp_cut, 0, sizeof(draft_sp_cut));
    int     slot_used_ext[4] = {0, 0, 0, 0};
    int     need_mtp_idx[4];
    int     n_need_mtp = 0;

    for (int j = 0; j < n_slots; j++) {
        int el = (ext_drafts && ext_draft_lens) ? ext_draft_lens[j] : 0;
        if (el >= K) {
            int ok = 1;
            for (int d = 0; d < K; d++) {
                int32_t ct = ext_drafts[j][d];
                if (ct < 0 || ct >= V) { ok = 0; break; }
                draft_toks[j][d] = ct;
                draft_sp_ids[j][d][0] = ct;
                draft_sp_probs[j][d][0] = 1.0f;
                draft_sp_cut[j][d] = 1;
            }
            if (ok) {
                slot_used_ext[j] = 1;
                if (slots[j]->mtp_loaded && slots[j]->mtp_pos == slots[j]->pos - 1) {
                    if (q4_append_mtp_pending_gpu(slots[j], slots[j]->pos - 1, slots[j]->mtp_mrope_pos,
                                                  &cur_tokens[j], slots[j]->d_mtp_h_nextn, 0, 1) != 0) return -1;
                }
                continue;
            }
        }
        if (!slots[j]->mtp_loaded || slots[j]->mtp_pos != slots[j]->pos - 1) {
            return -1; /* Caller falls back cleanly to qwen4_step_slots */
        }
        if (slots[j]->mtp_pend_a > 0 && q4_flush_mtp_pending(slots[j]) != 0) return -1;
        need_mtp_idx[n_need_mtp++] = j;
    }

    /* Phase 1: Batched blk.40 MTP drafting across all MTP-drafting slots (reads blk.40 weights ONCE per d!) */
    if (n_need_mtp > 0) {
        Qwen4Session *m_slots[4];
        for (int m = 0; m < n_need_mtp; m++) m_slots[m] = slots[need_mtp_idx[m]];

        int all_dv_ok = (s->mtp_dvocab_ready != 0 && s->dvocab_rev != NULL) ? 1 : 0;
        if (all_dv_ok) {
            for (int m = 0; m < n_need_mtp; m++) {
                int j = need_mtp_idx[m];
                if (!q4_should_use_dvocab_head(m_slots[m], cur_tokens[j])) { all_dv_ok = 0; break; }
            }
        }
        int row_vocab = all_dv_ok ? Q4_DVOCAB_SIZE : V;

        for (int d = 0; d < K; d++) {
            int32_t in_toks[4];
            PcBuffer h_srcs[4];
            int m_pos[4], m_mr[4];
            for (int m = 0; m < n_need_mtp; m++) {
                int j = need_mtp_idx[m];
                Qwen4Session *sj = m_slots[m];
                in_toks[m] = (d == 0) ? cur_tokens[j] : draft_toks[j][d - 1];
                h_srcs[m]  = (d == 0) ? sj->d_mtp_h_nextn : sj->d_mtp_draft_h;
                m_pos[m]   = (sj->pos - 1) + d;
                m_mr[m]    = (d == 0) ? sj->mtp_mrope_pos : (sj->mrope_pos + d - 1);
            }
            if (q4_run_mtp_slots_step(s, m_slots, in_toks, h_srcs, m_pos, m_mr, n_need_mtp, all_dv_ok) != 0) return -1;

            int all_greedy = 1;
            for (int m = 0; m < n_need_mtp; m++) {
                int j = need_mtp_idx[m];
                const Qwen4SampleParams *sp = sample_params_arr ? &sample_params_arr[j] : NULL;
                if (!q4_is_greedy_params(sp) || q4_has_penalties_ex(sp, d + 1)) { all_greedy = 0; break; }
            }
            if (all_greedy) {
                int32_t ids_out[4] = {0};
                if (q4_gpu_argmax_rows(s, n_need_mtp, 0, row_vocab, all_dv_ok, NULL, NULL, 0, ids_out, NULL) != 0) return -1;
                for (int m = 0; m < n_need_mtp; m++) {
                    int j = need_mtp_idx[m];
                    draft_toks[j][d] = ids_out[m];
                    draft_sp_ids[j][d][0] = ids_out[m];
                    draft_sp_probs[j][d][0] = 1.0f;
                    draft_sp_cut[j][d] = 1;
                }
            } else {
                for (int m = 0; m < n_need_mtp; m++) {
                    int j = need_mtp_idx[m];
                    const Qwen4SampleParams *sp = sample_params_arr ? &sample_params_arr[j] : NULL;
                    uint64_t local_r = 0xfeedfacecafebeefULL;
                    uint64_t *rp = rng_states ? &rng_states[j] : &local_r;
                    int32_t ex_toks[4];
                    ex_toks[0] = cur_tokens[j];
                    for (int q = 0; q < d; q++) ex_toks[q + 1] = draft_toks[j][q];
                    if (q4_is_greedy_params(sp)) {
                        int32_t tid = 0;
                        if (q4_gpu_argmax_rows(s, 1, m, row_vocab, all_dv_ok, sp, ex_toks, d + 1, &tid, NULL) != 0) return -1;
                        draft_toks[j][d] = tid;
                        draft_sp_ids[j][d][0] = tid;
                        draft_sp_probs[j][d][0] = 1.0f;
                        draft_sp_cut[j][d] = 1;
                    } else {
                        int p_topk = (sp && sp->top_k > 0 && sp->top_k <= 64) ? sp->top_k : 64;
                        float p_topp = (sp && sp->top_p > 0.0f && sp->top_p < 1.0f) ? sp->top_p : 1.0f;
                        float inv_t  = (sp && sp->temperature > 1e-6f) ? (1.0f / sp->temperature) : 1.0f;
                        if (q4_gpu_topk_rows(s, 1, m, row_vocab, all_dv_ok, p_topk, inv_t, sp, ex_toks, d + 1) != 0) return -1;
                        const Q4SampPinned *sp_pin = (const Q4SampPinned *)s->h_samp_pinned;
                        float dprob = 1.0f;
                        draft_toks[j][d] = q4_filter_or_sample_topk64(sp_pin->topk_vals, sp_pin->topk_ids,
                                                                      p_topk, p_topp, 1, rp,
                                                                      draft_sp_ids[j][d], draft_sp_probs[j][d],
                                                                      &draft_sp_cut[j][d], &dprob);
                    }
                }
            }
        }
    }

    /* Phase 2: Pack T_tot = n_slots * k_ver tokens, M-RoPE/past positions, PLE n-gram rows, & SGMV table! */
    int32_t verify_tokens[16];
    int32_t pos_host[4 * 32];
    memset(pos_host, 0, sizeof(pos_host));
    uint32_t sparse_mask = 0;
    int max_blocks = 0;
    int P_before[4], mr0_before[4];
    Qwen4Session *tok_slots[16];

    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        P_before[j]   = sj->pos;
        mr0_before[j] = sj->mrope_pos;
        verify_tokens[j * k_ver + 0] = cur_tokens[j];
        for (int d = 0; d < K; d++) verify_tokens[j * k_ver + 1 + d] = draft_toks[j][d];
        for (int t = 0; t < k_ver; t++) {
            int32_t p = (int32_t)(sj->mrope_pos + t);
            pos_host[j * 32 + t * 3 + 0] = p;
            pos_host[j * 32 + t * 3 + 1] = p;
            pos_host[j * 32 + t * 3 + 2] = p;
            tok_slots[j * k_ver + t]     = sj;
        }
        pos_host[j * 32 + k_ver * 3] = (int32_t)sj->pos;
        int nb = (sj->pos + k_ver) / 4;
        if (!sj->disable_qsa && nb > max_keep_blocks) {
            sparse_mask |= (1u << (unsigned)j);
            if (nb > max_blocks) max_blocks = nb;
        }
    }
    int g_btiles = (sparse_mask == 0) ? 0 : (((max_blocks + 255) & ~255) / 4);

    if (pc_upload(s->d_tok_ids, verify_tokens, (size_t)T_tot * sizeof(int32_t), s->stream) != PC_OK ||
        pc_upload(s->d_pos3d, pos_host, (size_t)(n_slots * 32) * sizeof(int32_t), s->stream) != PC_OK) {
        return -1;
    }

    int32_t ring_ple_prev[4][4][QWEN4_MAX_PLE_NGRAM];
    memset(ring_ple_prev, 0, sizeof(ring_ple_prev));
    if (hp->n_ple > 0 && hp->ple_layer >= 0) {
        int hist_len = (int)hp->ple_ngram_size - 1;
        int32_t prev_flat[16 * QWEN4_MAX_PLE_NGRAM];
        int32_t row_idxs[16 * QWEN4_MAX_PLE_HEADS];
        memset(prev_flat, 0, sizeof(prev_flat));
        for (int j = 0; j < n_slots; j++) {
            int32_t tmp_roll[QWEN4_MAX_PLE_NGRAM];
            memcpy(tmp_roll, slots[j]->ple_prev, sizeof(tmp_roll));
            for (int t = 0; t < k_ver; t++) {
                int32_t one_prev[QWEN4_MAX_PLE_NGRAM];
                q4_build_ple_prev_batch(hp, tmp_roll, &verify_tokens[j * k_ver + t], NULL, 1, one_prev);
                for (int k = 0; k < hist_len; k++) prev_flat[(j * k_ver + t) * hist_len + k] = one_prev[k];
                memcpy(ring_ple_prev[j][t], tmp_roll, sizeof(tmp_roll));
            }
        }
        if (qwen4_ple_hash_ngram_rows(&s->gguf, verify_tokens, NULL, (size_t)T_tot, prev_flat, row_idxs) != 0) return -1;
        char ple_err[256] = "";
        size_t n_rows = (size_t)T_tot * (size_t)hp->ple_n_heads;
        if (s->ple_table_gpu.present && s->ple_table_gpu.dev && s->d_ple_row_ids) {
            if (pc_upload(s->d_ple_row_ids, row_idxs, n_rows * sizeof(int32_t), s->stream) != PC_OK) return -1;
        } else {
            if (q4_gather_ple_rows_f32(s, row_idxs, n_rows, 1, s->ple_host_pinned, ple_err, sizeof(ple_err)) != 0) return -1;
            if (pc_upload(s->d_ple_emb, s->ple_host_pinned, (size_t)T_tot * (size_t)n_embd * sizeof(float), s->stream) != PC_OK) return -1;
        }
    }

    if (q4_sgmv_hooks_active(s)) {
        if (q4_sgmv_sync_tables(s, tok_slots, T_tot) != 0) return -1;
    }

    /* Capture or replay multi-slot (n_slots, k_ver) CUDA Graph! */
    int can_graph = (s->use_cuda_graph && !pc_prof_active() && !s->has_legacy_lora_binds &&
                     s->shared_weights != NULL && hp->n_layer > 1 && hp->ple_layer == 1) ? 1 : 0;
    int replayed = 0;
    if (can_graph) {
        Q4SharedGpuWeights *sw = s->shared_weights;
        int hit = -1;
        for (int i = 0; i < Q4_SLOT_GRAPH_CACHE; i++) {
            Q4SlotGraphEntry *e = &sw->slot_graphs[i];
            if (!e->valid || !e->graph || e->n_slots != n_slots || e->k_ver != k_ver ||
                e->sparse_lo != (uint64_t)sparse_mask || e->sparse_hi != 0ULL || e->g_btiles != g_btiles) continue;
            int match = 1;
            for (int j = 0; j < n_slots; j++) {
                PcBuffer k0 = (slots[j]->n_attn_trunk > 0) ? slots[j]->d_kv_k[0] : 0;
                if (e->slots[j] != slots[j] || e->kv_k0[j] != k0 || e->kv_mode[j] != slots[j]->kv_mode) {
                    match = 0;
                    break;
                }
            }
            if (match) { hit = i; break; }
        }
        if (hit < 0) {
            int victim = 0;
            uint64_t best_lru = UINT64_MAX;
            for (int i = 0; i < Q4_SLOT_GRAPH_CACHE; i++) {
                if (!sw->slot_graphs[i].valid) { victim = i; break; }
                if (sw->slot_graphs[i].last_used < best_lru) {
                    best_lru = sw->slot_graphs[i].last_used;
                    victim = i;
                }
            }
            Q4SlotGraphEntry *e = &sw->slot_graphs[victim];
            if (e->graph) { pc_graph_free(e->graph); e->graph = NULL; }
            e->valid = 0;
            if (pc_capture_begin(s->stream) == PC_OK) {
                int cerr = q4_emit_verify_slots_body(s, slots, n_slots, k_ver, 1, sparse_mask, g_btiles);
                if (!cerr && pc_capture_end(s->stream, &e->graph) == PC_OK && e->graph) {
                    e->valid       = 1;
                    e->n_slots     = n_slots;
                    e->k_ver       = k_ver;
                    e->sparse_lo   = (uint64_t)sparse_mask;
                    e->sparse_hi   = 0ULL;
                    e->enable_tbo  = 0;
                    e->g_btiles    = g_btiles;
                    for (int j = 0; j < n_slots; j++) {
                        e->slots[j]   = slots[j];
                        e->kv_k0[j]   = (slots[j]->n_attn_trunk > 0) ? slots[j]->d_kv_k[0] : 0;
                        e->kv_mode[j] = slots[j]->kv_mode;
                    }
                    sw->cuda_graph_captures_total++;
                    hit = victim;
                } else {
                    PcGraph dummy = NULL;
                    pc_capture_end(s->stream, &dummy);
                    if (dummy) pc_graph_free(dummy);
                    e->graph = NULL;
                }
            }
        }
        if (hit >= 0 && sw->slot_graphs[hit].graph) {
            sw->slot_graphs[hit].last_used = ++sw->slot_graph_clock;
            if (pc_replay(sw->slot_graphs[hit].graph, s->stream) != PC_OK) return -1;
            sw->cuda_graph_launches_total++;
            replayed = 1;
        }
    }
    if (!replayed) {
        if (q4_emit_verify_slots_body(s, slots, n_slots, k_ver, 0, sparse_mask, g_btiles) != 0) return -1;
    }

    /* Phase 3 & 4: Independent per-slot lossless verification, <exec_call> truncation, & 5-subsystem rollback! */
    int64_t ch_elems  = 8192LL * 3LL;
    int64_t ple_elems = hc_dim * 9LL;
    for (int j = 0; j < n_slots; j++) {
        Qwen4Session *sj = slots[j];
        const Qwen4SampleParams *sp = sample_params_arr ? &sample_params_arr[j] : NULL;
        uint64_t local_r = 0xfeedfacecafebeefULL;
        uint64_t *rp = rng_states ? &rng_states[j] : &local_r;
        const int32_t *vb = &verify_tokens[j * k_ver];
        int greedy = q4_is_greedy_params(sp);

        int64_t draft64[4] = {0};
        for (int d = 0; d < K; d++) draft64[d] = (int64_t)draft_toks[j][d];
        coax_v_s64 v_draft = { draft64, K };
        coax_t_Qwen4MtpVerifyResult vres;
        memset(&vres, 0, sizeof(vres));
        int bonus_mapped = 0;
        int32_t mapped_bonus = 0;

        if (greedy) {
            int32_t targ32[4] = {0};
            if (q4_gpu_argmax_rows(sj, k_ver, 0, V, 0, sp, vb, 1, targ32, NULL) != 0) return -1;
            int64_t targ64[4] = {0};
            for (int m = 0; m < k_ver; m++) targ64[m] = (int64_t)targ32[m];
            coax_v_s64 v_targ = { targ64, k_ver };
            vres = q4_mtp_verify_greedy(K, V, v_draft, v_targ);
        } else {
            int p_topk   = (sp && sp->top_k > 0 && sp->top_k <= 64) ? sp->top_k : 64;
            float p_topp = (sp && sp->top_p > 0.0f && sp->top_p < 1.0f) ? sp->top_p : 1.0f;
            float inv_t  = (sp && sp->temperature > 1e-6f) ? (1.0f / sp->temperature) : 1.0f;
            if (q4_gpu_topk_rows(sj, k_ver, 0, V, 0, p_topk, inv_t, sp, vb, 1) != 0) return -1;
            const Q4SampPinned *sp_pin = (const Q4SampPinned *)sj->h_samp_pinned;
            int32_t targ_sp_ids[4][64];
            float   targ_sp_probs[4][64];
            int     targ_sp_cut[4] = {0};
            int32_t u_ids[1024];
            int raw_u = 0;
            for (int d = 0; d < K; d++) {
                u_ids[raw_u++] = draft_toks[j][d];
                for (int c = 0; c < draft_sp_cut[j][d]; c++) u_ids[raw_u++] = draft_sp_ids[j][d][c];
            }
            for (int m = 0; m < k_ver; m++) {
                q4_filter_or_sample_topk64(sp_pin->topk_vals + m * 64, sp_pin->topk_ids + m * 64,
                                           p_topk, p_topp, 0, NULL,
                                           targ_sp_ids[m], targ_sp_probs[m], &targ_sp_cut[m], NULL);
                for (int c = 0; c < targ_sp_cut[m]; c++) u_ids[raw_u++] = targ_sp_ids[m][c];
            }
            qsort(u_ids, (size_t)raw_u, sizeof(int32_t), q4_cmp_i32_asc);
            int U = 0;
            for (int i = 0; i < raw_u; i++) {
                if (i == 0 || u_ids[i] != u_ids[i - 1]) u_ids[U++] = u_ids[i];
            }
            float p_draft_u[4 * 1024];
            float p_targ_u[4 * 1024];
            memset(p_draft_u, 0, (size_t)K * (size_t)U * sizeof(float));
            memset(p_targ_u,  0, (size_t)k_ver * (size_t)U * sizeof(float));
            int64_t draft_u64[4] = {0};
            for (int d = 0; d < K; d++) {
                draft_u64[d] = q4_bsearch_u_id(u_ids, U, draft_toks[j][d]);
                for (int c = 0; c < draft_sp_cut[j][d]; c++) {
                    int ui = q4_bsearch_u_id(u_ids, U, draft_sp_ids[j][d][c]);
                    if (ui >= 0) p_draft_u[d * U + ui] = draft_sp_probs[j][d][c];
                }
            }
            for (int m = 0; m < k_ver; m++) {
                for (int c = 0; c < targ_sp_cut[m]; c++) {
                    int ui = q4_bsearch_u_id(u_ids, U, targ_sp_ids[m][c]);
                    if (ui >= 0) p_targ_u[m * U + ui] = targ_sp_probs[m][c];
                }
            }
            double u_acc[4] = {0};
            for (int d = 0; d < K; d++) u_acc[d] = q4_rng_u01(rp);
            double u_smp = q4_rng_u01(rp);
            coax_v_s64 vd_u = { draft_u64, K };
            coax_v_f32 vp_d = { p_draft_u, (int64_t)K * U };
            coax_v_f32 vp_t = { p_targ_u,  (int64_t)k_ver * U };
            coax_v_f64 vu_a = { u_acc, K };
            vres = q4_mtp_verify_stochastic(K, U, vd_u, vp_d, vp_t, vu_a, u_smp, 1e-12);
            if (vres.status == 0 && vres.bonus_token >= 0 && vres.bonus_token < U) {
                mapped_bonus = u_ids[vres.bonus_token];
                bonus_mapped = 1;
            }
        }
        if (vres.status != 0) return -1;

        int a = (int)vres.accepted_count;
        int32_t bonus_tok = bonus_mapped ? mapped_bonus : (int32_t)vres.bonus_token;
        if (exec_close_cb && a > 0) {
            int close_idx = exec_close_cb(exec_close_ctx, j, draft_toks[j], a, bonus_tok);
            if (close_idx >= 0 && close_idx < a) {
                coax_t_Q4ExecTruncPlan tplan = q4_spec_exec_truncate(P_before[j], a, true, close_idx);
                if (tplan.status == COAX_Q4NgramStatus_ok && tplan.closed_exec) {
                    bonus_tok = draft_toks[j][close_idx];
                    a         = close_idx;
                }
            }
        }

        int term_slot = a;
        coax_t_Qwen4MtpRollbackSpec rspec;
        memset(&rspec, 0, sizeof(rspec));
        rspec.pos                  = P_before[j];
        rspec.context_length       = sj->max_ctx;
        rspec.k_draft              = K;
        rspec.accepted_count       = a;
        rspec.kpool                = sj->disable_qsa ? 0 : 4;
        rspec.n_attn_layers        = sj->n_attn_trunk;
        rspec.n_recurrent_layers   = sj->n_recr_trunk;
        rspec.ssm_conv_history     = (sj->n_recr_trunk > 0) ? 3 : 0;
        rspec.ple_enabled          = (hp->n_ple == 1);
        rspec.ple_conv_history     = (hp->n_ple == 1) ? 9 : 0;
        rspec.ring_capacity        = Q4_VERIFY_SLOTS + 2;
        rspec.ring_cursor          = 0;
        rspec.has_verify_ring      = 1;
        rspec.mtp_tentative_kv_len = P_before[j] + K - 1;
        coax_t_Qwen4MtpRollbackPlan rplan = q4_mtp_rollback_plan(rspec);
        if (rplan.status != 0) return -1;

        memcpy(sj->ple_prev, ring_ple_prev[j][term_slot], sizeof(sj->ple_prev));
        sj->gdn_rank1_pending_a = (a > 0 && sj->d_gdn_rank1_log) ? a : 0;

        int do_rb       = (term_slot < K) ? 1 : 0;
        int has_ple_buf = (hp->n_ple > 0 && sj->d_ple_conv_hist && sj->d_ring_ple_conv_hist) ? 1 : 0;
        int64_t tot_com = hc_dim + (do_rb ? ((int64_t)sj->n_recr_trunk * ch_elems + (has_ple_buf ? ple_elems : 0)) : 0);
        PcBuffer ple_rv = has_ple_buf ? sj->d_ring_ple_conv_hist : sj->d_mtp_h_nextn;
        PcBuffer ple_ov = has_ple_buf ? sj->d_ple_conv_hist      : sj->d_mtp_h_nextn;
        int64_t  ple_rc = has_ple_buf ? ((int64_t)Q4_RING_SLOTS * ple_elems) : 1;
        int64_t  ple_oc = has_ple_buf ? ple_elems : 1;
        PcArg acom[21] = {
            a_int(hc_dim), a_int(0), a_int(do_rb), a_int(term_slot), a_int(term_slot),
            a_int(sj->n_recr_trunk), a_int(Q4_RING_SLOTS), a_int(has_ple_buf),
            a_int(0), a_int(ch_elems), a_int(ple_elems),
            a_view(sj->d_ring_trunk_hc,      0, (int64_t)Q4_VERIFY_SLOTS * hc_dim),
            a_view(sj->d_mtp_h_nextn,        0, hc_dim),
            a_view(sj->d_logits,             0, 1),
            a_view(sj->d_logits,             0, 1),
            a_view(sj->d_logits,             0, 1),
            a_view(sj->d_logits,             0, 1),
            a_view(sj->d_ring_gdn_conv_hist, 0, (int64_t)sj->n_recr_trunk * Q4_RING_SLOTS * ch_elems),
            a_view(sj->d_gdn_conv_hist,      0, (int64_t)sj->n_recr_trunk * ch_elems),
            a_view(ple_rv,                   0, ple_rc),
            a_view(ple_ov,                   0, ple_oc)
        };
        if (q4_call(sj, Q4K_MTP_COMMIT_STATE, (tot_com + 1023) / 1024, 21, acom)) return -1;

        if (sj->mtp_loaded && sj->mtp_pos == P_before[j] - 1) {
            if (a >= 1) {
                if (q4_append_mtp_pending_gpu(sj, P_before[j], mr0_before[j], draft_toks[j],
                                              sj->d_ring_trunk_hc, 0, a) != 0) return -1;
            } else if (!slot_used_ext[j]) {
                sj->mtp_pend_a = 0;
            }
            sj->mtp_pos       = P_before[j] + a;
            sj->mtp_mrope_pos = mr0_before[j] + a;
        }
        sj->pos           = (int)rplan.next_pos;
        sj->mrope_pos     = mr0_before[j] + a + 1;
        if (sj->live_tokens) {
            sj->live_tokens[P_before[j]] = cur_tokens[j];
            for (int m = 0; m < a; m++) sj->live_tokens[P_before[j] + 1 + m] = draft_toks[j][m];
            sj->live_len = sj->pos;
        }
        sj->logits_valid  = 1;
        sj->logits_synced = 0;
        sj->logits_slot   = term_slot;

        if (out_accepted) {
            for (int m = 0; m < a; m++) out_accepted[j][m] = draft_toks[j][m];
        }
        out_accepted_counts[j] = a;
        out_bonus_tokens[j]    = bonus_tok;
        if (out_drafted_counts) out_drafted_counts[j] = K;
        if (out_used_ext)       out_used_ext[j]       = slot_used_ext[j];
    }
    return 0;
}

/* < 200 ms boot self-calibration micro-probe replacing hardcoded RTX 4080 SpecCtrl priors (IE-10).
   Measures real t_decode(C=1) and t_verify(C=1, K=2) on the loaded GPU/quant and resets session cleanly. */
int qwen4_calibrate_spec_roofline(Qwen4Session *s, double *out_base_ms, double *out_gamma_ms) {
    if (!s || !out_base_ms || !out_gamma_ms) return -1;
    if (s->pos != 0) return -1;
    if (q4_ensure_slot_verify_ring(s) != 0) return -1;

    int32_t tok0 = 100;
    int32_t ext2[2] = { 101, 102 };
    int32_t acc[8];
    int32_t bonus = 0;
    Qwen4SampleParams greedy_sp;
    memset(&greedy_sp, 0, sizeof(greedy_sp));
    greedy_sp.temperature = 0.0f;

    /* Warmup 2 steps (captures T=1 and T=3 CUDA Graphs before timing) */
    for (int w = 0; w < 2; w++) {
        if (qwen4_step(s, tok0, 1) != 0) { qwen4_session_reset(s); return -1; }
        (void)qwen4_step_mtp_ext(s, tok0, 2, 3, ext2, 2, 0, NULL, NULL, &greedy_sp, NULL, acc, &bonus, NULL, NULL);
    }
    if (pc_sync_stream(s->stream) != PC_OK) { qwen4_session_reset(s); return -1; }

    /* Measure 2 x T=1 decode steps */
    double t0 = q4_now_ms();
    for (int i = 0; i < 2; i++) {
        if (qwen4_step(s, tok0, 1) != 0) { qwen4_session_reset(s); return -1; }
    }
    if (pc_sync_stream(s->stream) != PC_OK) { qwen4_session_reset(s); return -1; }
    double base_ms = (q4_now_ms() - t0) * 0.5;

    /* Measure 2 x T=3 (K=2) external verify steps */
    double t1 = q4_now_ms();
    for (int i = 0; i < 2; i++) {
        if (qwen4_step_mtp_ext(s, tok0, 2, 3, ext2, 2, 0, NULL, NULL, &greedy_sp, NULL, acc, &bonus, NULL, NULL) < 0) {
            qwen4_session_reset(s);
            return -1;
        }
    }
    if (pc_sync_stream(s->stream) != PC_OK) { qwen4_session_reset(s); return -1; }
    double ver2_ms = (q4_now_ms() - t1) * 0.5;

    double gamma_ms = (ver2_ms - base_ms) * 0.5;
    if (gamma_ms < 0.0) gamma_ms = 0.0;
    if (base_ms < 0.05) base_ms = 0.05;

    if (s->spec_ctrl_ready) {
        s->spec_ctrl.base_seconds = base_ms * 1e-3;
        double ts = (base_ms > 1e-6) ? (gamma_ms / base_ms) : 0.05;
        if (ts < 0.01) ts = 0.01;
        if (ts > 0.50) ts = 0.50;
        s->spec_ctrl.token_share  = ts;
    }

    qwen4_session_reset(s);
    *out_base_ms  = base_ms;
    *out_gamma_ms = gamma_ms;
    return 0;
}

/* ---- QSA Debug / Parity Introspection ---- */

int qwen4_debug_qsa_last_q(const Qwen4Session *cs, int qsa_slot, float *out_q_raw512) {
    if (!cs || qsa_slot < 0 || qsa_slot >= cs->n_attn_trunk || !out_q_raw512 || !cs->d_debug_qsa_cur) return -1;
    Qwen4Session *s = (Qwen4Session *)cs;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int il_found = -1;
    for (int il = 0; il < (int)hp->n_layer; il++) {
        if (s->layers[il].attn_slot == qsa_slot) { il_found = il; break; }
    }
    if (il_found < 0) return -1;
    const Q4CudaLayer *L = &s->layers[il_found];
    int64_t qdim = hp->indexer_head_count * hp->indexer_key_length;
    uint64_t x_off = (uint64_t)qsa_slot * (uint64_t)hp->n_embd * sizeof(float);
    if (q4_launch_mm(s, &L->indexer_q_proj, s->d_debug_qsa_cur, x_off, s->d_idx_q_raw, 0, 1, 1.0f, 0) != 0) return -1;
    if (pc_download(out_q_raw512, s->d_idx_q_raw, (size_t)qdim * sizeof(float), s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) return -1;
    if (!s->gguf.layers[il_found].indexer_q_norm.data && L->indexer_q_norm && hp->indexer_key_length <= 128) {
        if (pc_download(s->debug_iqn_f32, L->indexer_q_norm, (size_t)hp->indexer_key_length * sizeof(float), s->stream) == PC_OK &&
            pc_sync_stream(s->stream) == PC_OK) {
            s->gguf.layers[il_found].indexer_q_norm.present = 1;
            s->gguf.layers[il_found].indexer_q_norm.type    = QWEN4_GGML_F32;
            s->gguf.layers[il_found].indexer_q_norm.data    = s->debug_iqn_f32;
        }
    }
    return 0;
}

const float *qwen4_debug_qsa_kpool(const Qwen4Session *cs, int qsa_slot, int *out_n_pool) {
    if (!cs || qsa_slot < 0 || qsa_slot >= cs->n_attn_trunk) return NULL;
    Qwen4Session *s = (Qwen4Session *)cs;
    int n_pool = s->pos / 4;
    if (out_n_pool) *out_n_pool = n_pool;
    int idx_dim = (int)s->gguf.hp.indexer_key_length;
    size_t cap_elems = (size_t)((s->max_ctx + Q4_MAX_BATCH) / 4 + 4) * (size_t)idx_dim;
    if (!s->debug_kpool_f32) s->debug_kpool_f32 = (float *)calloc(cap_elems, sizeof(float));
    if (!s->debug_kpool_u16) s->debug_kpool_u16 = (uint16_t *)calloc(cap_elems, sizeof(uint16_t));
    if (!s->debug_kpool_f32 || !s->debug_kpool_u16) return NULL;
    size_t need = (size_t)n_pool * (size_t)idx_dim;
    if (need > 0) {
        if (pc_download(s->debug_kpool_u16, s->d_idx_k_pool[qsa_slot], need * sizeof(uint16_t), s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) return NULL;
        for (size_t i = 0; i < need; i++) s->debug_kpool_f32[i] = q4_host_fp16_to_f32(s->debug_kpool_u16[i]);
    }
    return s->debug_kpool_f32;
}

int qwen4_debug_qsa_select(Qwen4Session *s, int qsa_slot, int pos_q, int32_t *out_sel, int max_sel) {
    if (!s || qsa_slot < 0 || qsa_slot >= s->n_attn_trunk || pos_q < 0 || pos_q >= s->pos || !out_sel) return -1;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    int il_found = -1;
    for (int il = 0; il < (int)hp->n_layer; il++) {
        if (s->layers[il].attn_slot == qsa_slot) { il_found = il; break; }
    }
    if (il_found < 0) return -1;
    const Q4CudaLayer *L = &s->layers[il_found];
    int64_t idx_heads = hp->indexer_head_count;
    int64_t idx_dim   = hp->indexer_key_length;
    int64_t ipool_cap = (int64_t)((s->kv_cap + Q4_KV_SLACK) / 4 + 4) * idx_dim;
    int max_keep_blocks = (int)(hp->indexer_top_k / 4);

    uint64_t x_off = (uint64_t)qsa_slot * (uint64_t)hp->n_embd * sizeof(float);
    if (q4_launch_mm(s, &L->indexer_q_proj, s->d_debug_qsa_cur, x_off, s->d_idx_q_raw, 0, 1, 1.0f, 0) != 0) return -1;

    int32_t pos_host[4] = { pos_q, pos_q, pos_q, pos_q };
    if (pc_upload(s->d_pos3d, pos_host, sizeof pos_host, s->stream) != PC_OK) return -1;

    PcArg aqp[11] = {
        a_int(idx_heads), a_int(idx_dim), a_int(hp->rope_dim), a_int(hp->rope_sections[1]), a_int(hp->rope_sections[2]),
        a_f32(hp->rope_freq_base), a_f32(hp->rms_eps),
        a_view(s->d_idx_q_raw, 0, idx_heads * idx_dim),
        a_view(L->indexer_q_norm, 0, idx_dim),
        a_view(s->d_pos3d, 0, 4),
        a_view(s->d_idx_q_rot, 0, idx_heads * idx_dim)
    };
    if (q4_call(s, Q4K_QSA_PREP_Q, idx_heads, 11, aqp) != 0) return -1;

    int n_blocks = (pos_q + 1) / 4;
    if (!s->disable_qsa && n_blocks > max_keep_blocks) {
        int btiles = (n_blocks + 3) / 4;
        PcArg ascore[9] = {
            a_int(btiles), a_int(s->score_stride), a_int(pos_q), a_int(idx_heads), a_int(idx_dim),
            a_view(s->d_idx_q_rot, 0, idx_heads * idx_dim),
            a_view(s->d_pos3d, 0, 4),
            a_view(s->d_idx_k_pool[qsa_slot], 0, ipool_cap),
            a_view(s->d_qsa_scores, 0, s->score_stride)
        };
        if (q4_call(s, Q4K_QSA_SCORE_BLOCKS, btiles, 9, ascore) != 0) return -1;
    }

    PcArg asel[9] = {
        a_int(pos_q), a_int(s->disable_qsa ? 1 : 0), a_int(max_keep_blocks),
        a_int(s->score_stride), a_int(s->sel_stride),
        a_view(s->d_pos3d, 0, 4),
        a_view(s->d_qsa_scores, 0, s->score_stride),
        a_view(s->d_sel_indices, 0, s->sel_stride),
        a_view(s->d_sel_counts, 0, 1)
    };
    int32_t raw_cnt = 0;
    if (q4_call(s, Q4K_QSA_SELECT_TOPK, 1, 9, asel) != 0 ||
        pc_download(&raw_cnt, s->d_sel_counts, sizeof raw_cnt, s->stream) != PC_OK ||
        pc_sync_stream(s->stream) != PC_OK) return -1;

    if (raw_cnt < 0) {
        int cnt = -raw_cnt;
        if (cnt > max_sel) cnt = max_sel;
        for (int i = 0; i < cnt; i++) out_sel[i] = i;
        return cnt;
    }
    int cnt = raw_cnt;
    if (cnt > max_sel) cnt = max_sel;
    if (cnt > 0) {
        if (pc_download(out_sel, s->d_sel_indices, (size_t)cnt * sizeof(int32_t), s->stream) != PC_OK ||
            pc_sync_stream(s->stream) != PC_OK) return -1;
    }
    return cnt;
}

/* ---- Runtime Inference-Only LoRA Overlay ---- */

static const Q4GpuTensor *resolve_cuda_lora_target(const Qwen4Session *s, const char *name) {
    if (strcmp(name, "output.weight") == 0) return &s->output;
    if (strcmp(name, "output_hc_down.weight") == 0) return &s->output_hc_down;
    if (strcmp(name, "output_hc_up.weight") == 0) return &s->output_hc_up;

    if (strncmp(name, "blk.", 4) != 0) return NULL;
    char *ep = NULL;
    long il = strtol(name + 4, &ep, 10);
    if (!ep || *ep != '.' || il < 0 || il >= s->gguf.hp.n_layer_all) return NULL;
    const char *rest = ep + 1;
    const Q4CudaLayer *L = &s->layers[il];

    if      (strcmp(rest, "hc_attn_up.weight") == 0)          return &L->hc_attn_up;
    else if (strcmp(rest, "hc_attn_down_inject.weight") == 0) return &L->hc_attn_down_inject;
    else if (strcmp(rest, "hc_attn_down.weight") == 0)        return &L->hc_attn_down;
    else if (strcmp(rest, "hc_attn_inject.weight") == 0)      return &L->hc_attn_inject;
    else if (strcmp(rest, "hc_ffn_up.weight") == 0)           return &L->hc_ffn_up;
    else if (strcmp(rest, "hc_ffn_down_inject.weight") == 0)  return &L->hc_ffn_down_inject;
    else if (strcmp(rest, "hc_ffn_down.weight") == 0)         return &L->hc_ffn_down;
    else if (strcmp(rest, "hc_ffn_inject.weight") == 0)       return &L->hc_ffn_inject;
    else if (strcmp(rest, "attn_qkv_gate.weight") == 0)       return &L->attn_qkv_gate;
    else if (strcmp(rest, "attn_qkv.weight") == 0)            return &L->attn_qkv;
    else if (strcmp(rest, "attn_gate.weight") == 0)           return &L->attn_gate;
    else if (strcmp(rest, "ssm_beta_alpha.weight") == 0)      return &L->ssm_beta_alpha;
    else if (strcmp(rest, "ssm_beta.weight") == 0)            return &L->ssm_beta;
    else if (strcmp(rest, "ssm_alpha.weight") == 0)           return &L->ssm_alpha;
    else if (strcmp(rest, "ssm_out.weight") == 0)             return &L->ssm_out;
    else if (strcmp(rest, "attn_q.weight") == 0)              return &L->attn_q;
    else if (strcmp(rest, "attn_k.weight") == 0)              return &L->attn_k;
    else if (strcmp(rest, "attn_v.weight") == 0)              return &L->attn_v;
    else if (strcmp(rest, "attn_output.weight") == 0)         return &L->attn_output;
    else if (strcmp(rest, "indexer.q_proj.weight") == 0)      return &L->indexer_q_proj;
    else if (strcmp(rest, "indexer.k_proj.weight") == 0)      return &L->indexer_k_proj;
    else if (strcmp(rest, "ple_key.weight") == 0)             return &L->ple_key;
    else if (strcmp(rest, "ple_value.weight") == 0)           return &L->ple_value;
    else if (strcmp(rest, "ffn_gate_inp.weight") == 0)        return &L->ffn_gate_inp;
    else if (strcmp(rest, "ffn_gate_up_exps.weight") == 0)    return &L->ffn_gate_up_exps;
    else if (strcmp(rest, "ffn_gate_exps.weight") == 0)       return &L->ffn_gate_exps;
    else if (strcmp(rest, "ffn_up_exps.weight") == 0)         return &L->ffn_up_exps;
    else if (strcmp(rest, "ffn_down_exps.weight") == 0)       return &L->ffn_down_exps;
    else if (strcmp(rest, "ffn_gate_shexp.weight") == 0)      return &L->ffn_gate_shexp;
    else if (strcmp(rest, "ffn_up_shexp.weight") == 0)        return &L->ffn_up_shexp;
    else if (strcmp(rest, "ffn_down_shexp.weight") == 0)      return &L->ffn_down_shexp;
    else if (strcmp(rest, "ffn_gate.weight") == 0)            return &L->ffn_gate;
    else if (strcmp(rest, "ffn_up.weight") == 0)              return &L->ffn_up;
    else if (strcmp(rest, "ffn_down.weight") == 0)            return &L->ffn_down;
    else if (strcmp(rest, "nextn.eh_proj.weight") == 0)       return &L->nextn_eh_proj;
    else if (strcmp(rest, "nextn.hc_head_down.weight") == 0)  return &L->nextn_hc_head_down;
    else if (strcmp(rest, "nextn.hc_head_up.weight") == 0)    return &L->nextn_hc_head_up;
    return NULL;
}

static int q4_sgmv_validate_pair_dims(const Qwen4Session *s, const PsLoraPair *pr) {
    if (!s || !pr || pr->n_experts != 1) return 0;
    const Qwen4GGUFHParams *hp = &s->gguf.hp;
    if (pr->layer_idx < 0 || pr->layer_idx >= (int)hp->n_layer) return 0;
    int si = q4_sgmv_site_index(pr->site);
    if (si < 0) return 0;
    const Q4CudaLayer *L = &s->layers[pr->layer_idx];
    int64_t exp_in = 0, exp_out = 0;
    if (L->is_recurrent) {
        int64_t key_dim = hp->ssm_group_count * hp->ssm_state_size;
        int64_t val_dim = hp->ssm_dt_rank * hp->ssm_state_size;
        int64_t conv_dim = 2 * key_dim + val_dim;
        if (pr->site == PS_LORA_SITE_GDN_QKV)        { exp_in = hp->n_embd; exp_out = conv_dim; }
        else if (pr->site == PS_LORA_SITE_ATTN_GATE) { exp_in = hp->n_embd; exp_out = val_dim; }
        else if (pr->site == PS_LORA_SITE_GDN_OUT)   { exp_in = val_dim;    exp_out = hp->n_embd; }
        else return 0;
    } else {
        int64_t q_gate_dim = hp->n_head * 2 * hp->key_length;
        int64_t kv_dim     = hp->n_head_kv * hp->key_length;
        int64_t attn_in    = hp->n_head * hp->key_length;
        if (pr->site == PS_LORA_SITE_ATTN_Q)           { exp_in = hp->n_embd; exp_out = q_gate_dim; }
        else if (pr->site == PS_LORA_SITE_ATTN_K)      { exp_in = hp->n_embd; exp_out = kv_dim; }
        else if (pr->site == PS_LORA_SITE_ATTN_V)      { exp_in = hp->n_embd; exp_out = kv_dim; }
        else if (pr->site == PS_LORA_SITE_ATTN_OUTPUT) { exp_in = attn_in;    exp_out = hp->n_embd; }
        else return 0;
    }
    return (pr->in_dim == (int32_t)exp_in && pr->out_dim == (int32_t)exp_out) ? 1 : 0;
}

/* Returns 0 on success, -2 if adapter contains non-SGMV targets (caller may fall back to legacy path), -1 on error. */
static inline uint16_t q4_f32_to_bf16(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    /* Round-to-nearest-even (exact round-trip for BF16 safetensors weights) */
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static int q4_sgmv_pool_load_internal(Qwen4Session *s, const char *adapter_id, const char *path,
                                      int *out_n_pairs, char *err, size_t err_bytes) {
    if (out_n_pairs) *out_n_pairs = 0;
    if (!s || !s->shared_weights || !s->shared_weights->sgmv_ready || !adapter_id || !adapter_id[0] || !path || !path[0]) {
        return -2;
    }
    Q4SharedGpuWeights *sw = s->shared_weights;
    int pool_idx = -1;
    if (ps_lora_pool_load(&sw->sgmv_pool, adapter_id, path, &pool_idx, err, err_bytes) != 0 || pool_idx < 0) {
        return -1;
    }
    PsLoraAdapter *ad = &sw->sgmv_pool.entries[pool_idx];
    if (ad->n_pairs <= 0) {
        ps_lora_pool_unload(&sw->sgmv_pool, adapter_id);
        return -2;
    }
    for (int i = 0; i < ad->n_pairs; i++) {
        if (!q4_sgmv_validate_pair_dims(s, &ad->pairs[i]) ||
            (ad->pairs[i].in_dim & 1) != 0 || (ad->pairs[i].out_dim & 1) != 0) {
            ps_lora_pool_unload(&sw->sgmv_pool, adapter_id);
            return -2;
        }
    }
    if (sw->sgmv_adapter_len[pool_idx] > 0) {
        /* Already resident on GPU slab (cache hit) */
        int nz_cached = 0;
        for (int i = 0; i < ad->n_pairs; i++) if (ad->pairs[i].a_dev_ptr != 0) nz_cached++;
        if (out_n_pairs) *out_n_pairs = nz_cached > 0 ? nz_cached : ad->n_pairs;
        return 0;
    }

    int *keep = (int *)calloc((size_t)ad->n_pairs, sizeof(int));
    if (!keep) {
        ps_lora_pool_unload(&sw->sgmv_pool, adapter_id);
        return -1;
    }
    size_t total_gpu = 0;
    int max_r = 0;
    int n_nz = 0;
    for (int i = 0; i < ad->n_pairs; i++) {
        const PsLoraPair *pr = &ad->pairs[i];
        size_t b_cnt = (size_t)pr->out_dim * (size_t)pr->rank;
        int nz = 0;
        for (size_t k = 0; k < b_cnt; k++) {
            if (pr->b_f32[k] != 0.0f) { nz = 1; break; }
        }
        keep[i] = nz;
        if (!nz) continue;
        n_nz++;
        size_t ab = ((size_t)pr->rank * (size_t)pr->in_dim * sizeof(uint16_t) + 255u) & ~(size_t)255u;
        size_t bb = ((size_t)pr->out_dim * (size_t)pr->rank * sizeof(uint16_t) + 255u) & ~(size_t)255u;
        total_gpu += ab + bb;
        if (pr->rank > max_r) max_r = pr->rank;
    }
    if (n_nz == 0 && ad->n_pairs > 0) {
        keep[0] = 1;
        n_nz = 1;
        const PsLoraPair *pr = &ad->pairs[0];
        size_t ab = ((size_t)pr->rank * (size_t)pr->in_dim * sizeof(uint16_t) + 255u) & ~(size_t)255u;
        size_t bb = ((size_t)pr->out_dim * (size_t)pr->rank * sizeof(uint16_t) + 255u) & ~(size_t)255u;
        total_gpu = ab + bb;
        max_r = pr->rank;
    }
    if (max_r > Q4_SGMV_R_STRIDE) {
        free(keep);
        ps_lora_pool_unload(&sw->sgmv_pool, adapter_id);
        return -2;
    }

    uint64_t slab_off = 0;
    if (q4_sgmv_slab_alloc_range(sw, total_gpu, &slab_off) != 0) {
        free(keep);
        ps_lora_pool_unload(&sw->sgmv_pool, adapter_id);
        if (err && err_bytes) snprintf(err, err_bytes, "SGMV VRAM slab exhausted (%zu bytes needed)", total_gpu);
        return -1;
    }

    size_t cur = 0;
    uint16_t *bf_tmp = NULL;
    size_t bf_cap = 0;
    for (int i = 0; i < ad->n_pairs; i++) {
        PsLoraPair *pr = &ad->pairs[i];
        if (!keep[i]) {
            pr->a_dev_ptr = 0;
            pr->b_dev_ptr = 0;
            continue;
        }
        size_t a_cnt = (size_t)pr->rank * (size_t)pr->in_dim;
        size_t b_cnt = (size_t)pr->out_dim * (size_t)pr->rank;
        size_t need_cnt = a_cnt > b_cnt ? a_cnt : b_cnt;
        size_t a_raw = a_cnt * sizeof(uint16_t);
        size_t b_raw = b_cnt * sizeof(uint16_t);
        size_t a_al  = (a_raw + 255u) & ~(size_t)255u;
        size_t b_al  = (b_raw + 255u) & ~(size_t)255u;
        if (need_cnt > bf_cap) {
            uint16_t *nb = (uint16_t *)realloc(bf_tmp, need_cnt * sizeof(uint16_t));
            if (!nb) {
                free(bf_tmp); free(keep);
                q4_sgmv_slab_free_range(sw, slab_off, (total_gpu + 255u) & ~(size_t)255u);
                ps_lora_pool_unload(&sw->sgmv_pool, adapter_id);
                return -1;
            }
            bf_tmp = nb;
            bf_cap = need_cnt;
        }
        /* Pack A [rank, in_dim] -> BF16 (2x less HBM3 bandwidth + 2x smaller VRAM) */
        for (size_t k = 0; k < a_cnt; k++) {
            bf_tmp[k] = q4_f32_to_bf16(pr->a_f32[k]);
        }
        PcBuffer da  = sw->d_sgmv_slab + slab_off + cur;
        PcBuffer db  = sw->d_sgmv_slab + slab_off + cur + a_al;
        if (pc_upload(da, bf_tmp, a_raw, s->stream) != PC_OK) {
            free(bf_tmp); free(keep);
            q4_sgmv_slab_free_range(sw, slab_off, (total_gpu + 255u) & ~(size_t)255u);
            ps_lora_pool_unload(&sw->sgmv_pool, adapter_id);
            if (err && err_bytes) snprintf(err, err_bytes, "CUDA upload failed for SGMV LoRA '%s'", adapter_id);
            return -1;
        }
        /* Transpose & pack B [out_dim, rank] -> B^T [rank, out_dim] BF16 for 256-row coalesced expand! */
        for (int o = 0; o < pr->out_dim; o++) {
            const float *src_row = pr->b_f32 + (size_t)o * (size_t)pr->rank;
            for (int r = 0; r < pr->rank; r++) {
                bf_tmp[(size_t)r * (size_t)pr->out_dim + (size_t)o] = q4_f32_to_bf16(src_row[r]);
            }
        }
        if (pc_upload(db, bf_tmp, b_raw, s->stream) != PC_OK) {
            free(bf_tmp); free(keep);
            q4_sgmv_slab_free_range(sw, slab_off, (total_gpu + 255u) & ~(size_t)255u);
            ps_lora_pool_unload(&sw->sgmv_pool, adapter_id);
            if (err && err_bytes) snprintf(err, err_bytes, "CUDA upload failed for SGMV LoRA '%s'", adapter_id);
            return -1;
        }
        pr->a_dev_ptr = (uint64_t)da;
        pr->b_dev_ptr = (uint64_t)db;
        cur += a_al + b_al;
    }
    free(bf_tmp);
    free(keep);
    (void)pc_sync_stream(s->stream);

    sw->sgmv_adapter_off[pool_idx] = slab_off;
    sw->sgmv_adapter_len[pool_idx] = (total_gpu + 255u) & ~(size_t)255u;
    int first_load = !sw->sgmv_ever_loaded;
    sw->sgmv_ever_loaded = 1;
    sw->sgmv_n_loaded++;
    if (first_load || max_r > sw->sgmv_max_rank) {
        if (max_r > sw->sgmv_max_rank) sw->sgmv_max_rank = max_r;
        q4_destroy_slot_graphs(s);
        q4_destroy_decode_graph(s);
    }
    sw->sgmv_table_epoch++;
    if (out_n_pairs) *out_n_pairs = n_nz;
    return 0;
}

int qwen4_sgmv_pool_load(Qwen4Session *s, const char *adapter_id, const char *path,
                         float scale, char *err, size_t err_bytes) {
    (void)scale;
    int np = 0;
    int rc = q4_sgmv_pool_load_internal(s, adapter_id, path, &np, err, err_bytes);
    return (rc == 0) ? 0 : -1;
}

int qwen4_sgmv_pool_unload(Qwen4Session *s, const char *adapter_id) {
    if (!s || !s->shared_weights || !s->shared_weights->sgmv_ready || !adapter_id || !adapter_id[0]) return -1;
    Q4SharedGpuWeights *sw = s->shared_weights;
    if (strcmp(sw->sgmv_default_id, adapter_id) == 0) {
        sw->sgmv_default_id[0] = '\0';
        sw->sgmv_default_scale = 1.0f;
    }
    int rc = ps_lora_pool_unload(&sw->sgmv_pool, adapter_id);
    sw->sgmv_table_epoch++;
    return rc;
}

int qwen4_sgmv_pool_list_warm(Qwen4Session *s, char (*out_ids)[PS_LORA_ID_MAX], int max_out) {
    if (!s || !s->shared_weights || !s->shared_weights->sgmv_ready) return 0;
    return ps_lora_pool_list_warm(&s->shared_weights->sgmv_pool, out_ids, max_out);
}

int qwen4_sgmv_pin_slot(Qwen4Session *s, const char *adapter_id, float scale) {
    if (!s) return -1;
    if (!adapter_id) {
        /* Explicit base model (lora_id == 0 -> scale = 0.0f) */
        s->slot_lora_mode  = Q4_SLOT_LORA_BASE;
        s->slot_lora_id[0] = '\0';
        s->slot_lora_scale = 0.0f;
        return 0;
    }
    if (!adapter_id[0]) {
        /* Inherit server/session default */
        s->slot_lora_mode  = Q4_SLOT_LORA_DEFAULT;
        s->slot_lora_id[0] = '\0';
        s->slot_lora_scale = 1.0f;
        return 0;
    }
    if (!s->shared_weights || !s->shared_weights->sgmv_ready) return -1;
    if (ps_lora_pool_find(&s->shared_weights->sgmv_pool, adapter_id) < 0) return -1;
    s->slot_lora_mode  = Q4_SLOT_LORA_EXPLICIT;
    snprintf(s->slot_lora_id, sizeof s->slot_lora_id, "%s", adapter_id);
    s->slot_lora_scale = (scale > 0.0f) ? scale : 1.0f;
    return 0;
}

const char *qwen4_sgmv_slot_adapter_id(const Qwen4Session *s) {
    if (!s || !s->shared_weights) return NULL;
    return q4_sgmv_effective_slot_id(s->shared_weights, s, NULL);
}

uint64_t qwen4_cuda_graph_launches_total(const Qwen4Session *s) {
    return (s && s->shared_weights) ? s->shared_weights->cuda_graph_launches_total : 0ULL;
}

uint64_t qwen4_cuda_graph_captures_total(const Qwen4Session *s) {
    return (s && s->shared_weights) ? s->shared_weights->cuda_graph_captures_total : 0ULL;
}

void qwen4_session_unload_lora(Qwen4Session *s) {
    if (!s) return;
    int had_legacy = (s->has_legacy_lora_binds || s->d_lora_w != 0 || s->d_lora_r != 0);
    int had_any    = (had_legacy || s->n_lora_binds > 0 ||
                      (s->shared_weights && s->shared_weights->sgmv_default_id[0] != '\0'));
    if (had_legacy) {
        q4_destroy_slot_graphs(s);
        q4_destroy_decode_graph(s);
        if (s->stream) pc_sync_stream(s->stream);
    }
    if (s->shared_weights && s->shared_weights->sgmv_ready) {
        s->shared_weights->sgmv_default_id[0] = '\0';
        s->shared_weights->sgmv_default_scale = 1.0f;
        s->shared_weights->sgmv_table_epoch++;
    }
    s->slot_lora_mode    = Q4_SLOT_LORA_DEFAULT;
    s->slot_lora_id[0]   = '\0';
    s->slot_lora_scale   = 1.0f;
    s->n_lora_binds      = 0;
    s->has_legacy_lora_binds = 0;
    s->lora_in_dispatch  = 0;
    free(s->lora_binds);
    s->lora_binds = NULL;
    if (s->d_lora_w) { pc_free(s->d_lora_w); s->d_lora_w = 0; }
    if (s->d_lora_r) { pc_free(s->d_lora_r); s->d_lora_r = 0; }
    if (s->allocated_gpu_bytes >= s->lora_gpu_bytes) s->allocated_gpu_bytes -= s->lora_gpu_bytes;
    s->lora_gpu_bytes = 0;
    s->active_lora_id[0] = '\0';
    s->active_lora_path[0] = '\0';
    s->active_lora_scale = 0.0f;
    if (had_any) {
        for (int i = 0; i < Q4_MAX_SNAPS; i++) q4_free_snap_s(s, &s->snaps[i], 1);
        qwen4_session_reset(s);
    }
}

int qwen4_session_load_lora(Qwen4Session *s, const char *lora_path, const char *lora_id,
                            float scale, char *err, size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!s || !lora_path || !lora_path[0]) {
        if (err && err_bytes > 0) snprintf(err, err_bytes, "missing session or LoRA path");
        return -1;
    }

    char eff_id[PS_LORA_ID_MAX];
    if (lora_id && lora_id[0]) {
        snprintf(eff_id, sizeof eff_id, "%s", lora_id);
    } else {
        const char *sl = strrchr(lora_path, '/');
        snprintf(eff_id, sizeof eff_id, "%s", sl ? (sl + 1) : lora_path);
    }

    /* Fast CUDA-Graph-safe SGMV path via shared PsLoraAdapterPool (zero graph invalidation!). */
    if (s->shared_weights && s->shared_weights->sgmv_ready) {
        int sgmv_pairs = 0;
        char sgmv_err[256] = {0};
        int src = q4_sgmv_pool_load_internal(s, eff_id, lora_path, &sgmv_pairs, sgmv_err, sizeof sgmv_err);
        if (src == 0) {
            if (s->has_legacy_lora_binds || s->d_lora_w || s->d_lora_r) {
                q4_destroy_slot_graphs(s);
                q4_destroy_decode_graph(s);
                if (s->stream) pc_sync_stream(s->stream);
                free(s->lora_binds);
                s->lora_binds = NULL;
                if (s->d_lora_w) { pc_free(s->d_lora_w); s->d_lora_w = 0; }
                if (s->d_lora_r) { pc_free(s->d_lora_r); s->d_lora_r = 0; }
                if (s->allocated_gpu_bytes >= s->lora_gpu_bytes) s->allocated_gpu_bytes -= s->lora_gpu_bytes;
                s->lora_gpu_bytes = 0;
            }
            s->has_legacy_lora_binds = 0;
            s->n_lora_binds          = sgmv_pairs;
            s->active_lora_scale     = (scale > 0.0f) ? scale : 1.0f;
            snprintf(s->active_lora_path, sizeof s->active_lora_path, "%s", lora_path);
            snprintf(s->active_lora_id,   sizeof s->active_lora_id,   "%s", eff_id);
            snprintf(s->shared_weights->sgmv_default_id, sizeof s->shared_weights->sgmv_default_id, "%s", eff_id);
            s->shared_weights->sgmv_default_scale = s->active_lora_scale;
            s->shared_weights->sgmv_table_epoch++;
            s->slot_lora_mode  = Q4_SLOT_LORA_DEFAULT;
            s->slot_lora_id[0] = '\0';
            s->slot_lora_scale = 1.0f;
            for (int i = 0; i < Q4_MAX_SNAPS; i++) q4_free_snap_s(s, &s->snaps[i], 1);
            qwen4_session_reset(s);
            return 0;
        }
        if (src == -1 && sgmv_err[0]) {
            if (err && err_bytes > 0) snprintf(err, err_bytes, "%s", sgmv_err);
            return -1;
        }
    }

    Qwen4LoraAdapter ad;
    if (qwen4_lora_load_file(lora_path, scale, &s->gguf, &ad, err, err_bytes) != 0) {
        return -1;
    }

    Q4CudaLoraBind *binds = (Q4CudaLoraBind *)calloc((size_t)ad.n_pairs, sizeof(Q4CudaLoraBind));
    if (!binds) {
        qwen4_lora_free(&ad);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "out of memory allocating LoRA bindings");
        return -1;
    }

    size_t total_w_bytes = 0;
    int has_3d_moe = 0;
    size_t max_moe_ff = 0;
    int n_nonzero = 0;
    int *keep_pair = (int *)calloc((size_t)ad.n_pairs, sizeof(int));
    if (!keep_pair) {
        free(binds);
        qwen4_lora_free(&ad);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "out of memory allocating LoRA filter");
        return -1;
    }
    for (int i = 0; i < ad.n_pairs; i++) {
        const Qwen4LoraPair *p = &ad.pairs[i];
        size_t n_exp = (p->ndims == 3) ? (size_t)p->n_experts : 1u;
        size_t b_cnt = n_exp * (size_t)p->out_dim * (size_t)p->rank_pad;
        int nz = 0;
        for (size_t k = 0; k < b_cnt; k++) {
            if (p->b_pad[k] != 0.0f) { nz = 1; break; }
        }
        keep_pair[i] = nz;
        if (nz) n_nonzero++;
    }
    if (n_nonzero == 0 && ad.n_pairs > 0) {
        /* Preserve 1 sentinel zero-B binding so active_lora_id stays observable on zero-B parity tests */
        keep_pair[0] = 1;
        n_nonzero = 1;
    }

    int out_idx = 0;
    for (int i = 0; i < ad.n_pairs; i++) {
        const Qwen4LoraPair *p = &ad.pairs[i];
        const Q4GpuTensor *tgt = resolve_cuda_lora_target(s, p->target_name);
        if (!tgt || !tgt->present || tgt->cols != p->in_dim || tgt->rows != p->out_dim ||
            (p->ndims == 3 && tgt->depth != p->n_experts)) {
            free(keep_pair);
            free(binds);
            qwen4_lora_free(&ad);
            if (err && err_bytes > 0) {
                snprintf(err, err_bytes, "LoRA target '%s' could not bind to active CUDA weight",
                         p->target_name);
            }
            return -1;
        }
        if (!keep_pair[i]) continue;
        binds[out_idx].target = tgt;
        binds[out_idx].target_off = (size_t)((const char *)tgt - (const char *)s);
        binds[out_idx].ndims = p->ndims;
        binds[out_idx].n_experts = p->n_experts;
        binds[out_idx].in_dim = p->in_dim;
        binds[out_idx].out_dim = p->out_dim;
        binds[out_idx].rank_pad = p->rank_pad;
        size_t n_exp = (p->ndims == 3) ? (size_t)p->n_experts : 1u;
        if (p->ndims == 3) {
            has_3d_moe = 1;
            size_t cand_ff = (size_t)(p->out_dim > p->in_dim ? p->out_dim : p->in_dim);
            if (cand_ff > max_moe_ff) max_moe_ff = cand_ff;
        }
        size_t ab = (n_exp * (size_t)p->rank_pad * (size_t)p->in_dim * sizeof(float) + 255u) & ~(size_t)255u;
        size_t bb = (n_exp * (size_t)p->out_dim * (size_t)p->rank_pad * sizeof(float) + 255u) & ~(size_t)255u;
        total_w_bytes += ab + bb;
        out_idx++;
    }

    size_t r_scr_bytes = (size_t)(Q4_MAX_BATCH * 8) * 256u * sizeof(float);
    if (has_3d_moe) {
        r_scr_bytes += (size_t)(Q4_MAX_BATCH * 8) * 2u * max_moe_ff * sizeof(float);
    }
    PcBuffer d_w = 0, d_r = 0;
    if (pc_alloc(total_w_bytes, &d_w) != PC_OK || pc_alloc(r_scr_bytes, &d_r) != PC_OK) {
        if (d_w) pc_free(d_w);
        if (d_r) pc_free(d_r);
        free(keep_pair);
        free(binds);
        qwen4_lora_free(&ad);
        if (err && err_bytes > 0) snprintf(err, err_bytes, "CUDA buffer allocation failed for LoRA adapter");
        return -1;
    }

    size_t cur = 0;
    int up_idx = 0;
    for (int i = 0; i < ad.n_pairs; i++) {
        if (!keep_pair[i]) continue;
        const Qwen4LoraPair *p = &ad.pairs[i];
        size_t n_exp = (p->ndims == 3) ? (size_t)p->n_experts : 1u;
        size_t a_raw = n_exp * (size_t)p->rank_pad * (size_t)p->in_dim * sizeof(float);
        size_t b_raw = n_exp * (size_t)p->out_dim * (size_t)p->rank_pad * sizeof(float);
        size_t a_al = (a_raw + 255u) & ~(size_t)255u;
        size_t b_al = (b_raw + 255u) & ~(size_t)255u;

        if (pc_upload(d_w + cur, p->a_pad, a_raw, s->stream) != PC_OK) {
            pc_free(d_w); pc_free(d_r); free(keep_pair); free(binds); qwen4_lora_free(&ad);
            if (err && err_bytes > 0) snprintf(err, err_bytes, "CUDA upload failed for LoRA A");
            return -1;
        }
        binds[up_idx].w_a.dev = d_w + cur;
        binds[up_idx].w_a.nbytes = a_raw;
        binds[up_idx].w_a.u16_count = (int64_t)(a_raw / 2u);
        binds[up_idx].w_a.qtype = QWEN4_GGML_F32;
        binds[up_idx].w_a.cols = p->in_dim;
        binds[up_idx].w_a.rows = (int64_t)n_exp * p->rank_pad;
        binds[up_idx].w_a.depth = 1;
        binds[up_idx].w_a.row_bytes = (int64_t)p->in_dim * 4;
        binds[up_idx].w_a.present = 1;
        binds[up_idx].w_a.aliased = 1;
        cur += a_al;

        if (pc_upload(d_w + cur, p->b_pad, b_raw, s->stream) != PC_OK) {
            pc_free(d_w); pc_free(d_r); free(keep_pair); free(binds); qwen4_lora_free(&ad);
            if (err && err_bytes > 0) snprintf(err, err_bytes, "CUDA upload failed for LoRA B");
            return -1;
        }
        binds[up_idx].w_b.dev = d_w + cur;
        binds[up_idx].w_b.nbytes = b_raw;
        binds[up_idx].w_b.u16_count = (int64_t)(b_raw / 2u);
        binds[up_idx].w_b.qtype = QWEN4_GGML_F32;
        binds[up_idx].w_b.cols = p->rank_pad;
        binds[up_idx].w_b.rows = (int64_t)n_exp * p->out_dim;
        binds[up_idx].w_b.depth = 1;
        binds[up_idx].w_b.row_bytes = (int64_t)p->rank_pad * 4;
        binds[up_idx].w_b.present = 1;
        binds[up_idx].w_b.aliased = 1;
        cur += b_al;
        up_idx++;
    }
    free(keep_pair);
    (void)pc_sync_stream(s->stream);

    qwen4_session_unload_lora(s);
    q4_destroy_slot_graphs(s);
    q4_destroy_decode_graph(s);
    s->d_lora_w = d_w;
    s->d_lora_r = d_r;
    s->lora_gpu_bytes = (uint64_t)(total_w_bytes + r_scr_bytes);
    s->allocated_gpu_bytes += s->lora_gpu_bytes;
    s->lora_binds = binds;
    s->n_lora_binds = out_idx;
    s->has_legacy_lora_binds = 1;
    s->active_lora_scale = scale;
    snprintf(s->active_lora_path, sizeof(s->active_lora_path), "%s", lora_path);
    snprintf(s->active_lora_id,   sizeof(s->active_lora_id),   "%s", eff_id);
    for (int i = 0; i < Q4_MAX_SNAPS; i++) q4_free_snap_s(s, &s->snaps[i], 1);
    qwen4_session_reset(s);
    qwen4_lora_free(&ad);
    return 0;
}

const char *qwen4_session_active_lora_id(const Qwen4Session *s) {
    return (s && s->n_lora_binds > 0 && s->active_lora_id[0]) ? s->active_lora_id : NULL;
}

const char *qwen4_session_active_lora_path(const Qwen4Session *s) {
    return (s && s->n_lora_binds > 0 && s->active_lora_path[0]) ? s->active_lora_path : NULL;
}

float qwen4_session_active_lora_scale(const Qwen4Session *s) {
    return (s && s->n_lora_binds > 0) ? s->active_lora_scale : 0.0f;
}
